"""Validation-only selection, then frozen paired ROI evaluation with recognition and seed audits."""

import argparse, json, hashlib, sys, runpy
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
from kg_tsrdeblur.data import ROIDataset
from kg_tsrdeblur.utils import load_restorer
from kg_tsrdeblur.classifier import load_classifier
from kg_tsrdeblur.losses import psnr_per_image, ssim_per_image


def aggregate(rows):
    result = {}
    for domain in ["all", "real", "unreal"]:
        part = [r for r in rows if domain == "all" or r["domain"] == domain]
        if not part:
            continue
        metric = dict(
            samples=len(part),
            sources=len({r["source_id"] for r in part}),
            psnr_db=float(np.mean([r["psnr"] for r in part])),
            ssim=float(np.mean([r["ssim"] for r in part])),
            recognition={},
        )
        for seed in part[0]["predictions"]:
            cm = np.zeros((14, 14), dtype=np.int64)
            for r in part:
                cm[r["label"], r["predictions"][seed]] += 1
            tp = cm.diagonal()
            denom = cm.sum(0) + cm.sum(1)
            f1 = np.divide(2 * tp, denom, out=np.zeros(14, dtype=float), where=denom > 0)
            support = cm.sum(1) > 0
            metric["recognition"][seed] = dict(
                top1=float(tp.sum() / cm.sum()),
                macro_f1=float(f1.mean()),
                macro_f1_supported=float(f1[support].mean()),
                configured_classes=14,
                supported_classes=int(support.sum()),
                confusion=cm.tolist(),
            )
        result[domain] = metric
    return result


def cluster_deltas(rows, baseline):
    output = {}
    for domain in ["real", "unreal"]:
        groups = {}
        for r, b in zip(rows, baseline):
            assert (r["source_id"], r["frame_index"], r["label"]) == (
                b["source_id"],
                b["frame_index"],
                b["label"],
            )
            if r["domain"] != domain:
                continue
            v = groups.setdefault(r["source_id"], np.zeros(4))
            v[0] += 1
            v[1] += r["psnr"] - b["psnr"]
            v[2] += r["ssim"] - b["ssim"]
            v[3] += int(r["predictions"]["42"] == r["label"]) - int(
                b["predictions"]["42"] == b["label"]
            )
        a = np.asarray(list(groups.values()))
        rng = np.random.default_rng(42)
        totals = a[rng.integers(len(a), size=(2000, len(a)))].sum(1)
        output[domain] = {
            key: dict(
                delta=float(a[:, i].sum() / a[:, 0].sum()),
                cluster_95_ci=np.percentile(totals[:, i] / totals[:, 0], [2.5, 97.5]).tolist(),
            )
            for key, i in [("psnr_db", 1), ("ssim", 2), ("top1_fraction_classifier42", 3)]
        }
    return output


class Evaluator:
    def __init__(self, root):
        self.root = root
        self.classifiers = {
            str(s): load_classifier(root / f"classifier{s}/best.pt", "cuda") for s in [42, 43, 44]
        }

    @torch.no_grad()
    def measure(
        self,
        manifest,
        checkpoint=None,
        force_zero=False,
        sharp=False,
        all_classifiers=False,
        external=False,
        descriptor_mode="native",
        reliability_mode="native",
    ):
        ds = ROIDataset(manifest)
        model = None
        if external:
            directory = self.root / "external/restormer"
            arch = runpy.run_path(str(directory / "restormer_arch.py"))
            model = arch["Restormer"]().cuda()
            ckpt = torch.load(
                directory / "motion_deblurring.pth", map_location="cpu", weights_only=True
            )
            model.load_state_dict(ckpt["params"])
            model.eval()
        elif checkpoint:
            model, _ = load_restorer(checkpoint, "cuda")
            model.eval()
            if force_zero:
                model.inference_zero_reliability = True
        rows = []
        offset = 0
        classifiers = self.classifiers if all_classifiers else {"42": self.classifiers["42"]}
        for batch in DataLoader(ds, batch_size=2 if external else 8):
            x, gt = batch["blur"].cuda(), batch["sharp"].cuda()
            if sharp:
                y = gt
            elif external:
                y = model(x).clamp(0, 1)
            elif model:
                descriptor = batch["descriptor"].cuda()
                reliability = batch["reliability"].cuda()
                if descriptor_mode == "zero_velocity":
                    descriptor[:, 4:8] = 0
                if descriptor_mode == "zero_uncertainty":
                    descriptor[:, 8:] = 0
                if reliability_mode == "available_one":
                    reliability = (reliability > 0).float()
                y = model(x, descriptor, reliability).clamp(0, 1)
            else:
                y = x
            ps = psnr_per_image(y, gt).cpu().tolist()
            ss = ssim_per_image(y, gt).cpu().tolist()
            preds = {k: c(y).argmax(1).cpu().tolist() for k, c in classifiers.items()}
            for i in range(len(x)):
                r = ds.records[offset + i]
                rows.append(
                    dict(
                        source_id=r["source_id"],
                        frame_index=r["frame_index"],
                        domain=r["domain"],
                        label=r["label"],
                        psnr=ps[i],
                        ssim=ss[i],
                        predictions={k: v[i] for k, v in preds.items()},
                    )
                )
            offset += len(x)
        del model
        torch.cuda.empty_cache()
        return aggregate(rows), rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--initial", type=Path, required=True)
    p.add_argument("--roi-initial", type=Path, required=True)
    a = p.parse_args()
    root = a.root
    output = root / "evaluation"
    output.mkdir(parents=True, exist_ok=True)
    ev = Evaluator(root)
    data = a.data
    initial = a.initial
    selection = (
        json.loads((output / "selection.json").read_text())
        if (output / "selection.json").exists()
        else {}
    )
    methods = {}

    def select(name, candidates, manifest, criterion="psnr", force_zero=False):
        if name in selection:
            return selection[name]["selected"]
        scores = []
        for candidate in candidates:
            metrics, _ = ev.measure(manifest, candidate, force_zero=force_zero)
            m = metrics["all"]
            scores.append(
                dict(
                    checkpoint=str(candidate),
                    psnr=m["psnr_db"],
                    top1=m["recognition"]["42"]["top1"],
                )
            )
        key = (
            (lambda r: (r["psnr"],)) if criterion == "psnr" else (lambda r: (r["top1"], r["psnr"]))
        )
        selected = max(scores, key=key)["checkpoint"]
        selection[name] = dict(criterion=criterion, candidates=scores, selected=selected)
        print("SELECT", name, selected, flush=True)
        return selected

    methods["r0_seed42"] = dict(checkpoint=str(a.roi_initial), manifest=data / "test.jsonl")
    for seed in [43, 44]:
        c = select(
            f"r0_seed{seed}",
            [initial, root / f"restoration{seed}/best_psnr.pt"],
            data / "val.jsonl",
        )
        methods[f"r0_seed{seed}"] = dict(checkpoint=c, manifest=data / "test.jsonl")
    c = select(
        "spatial_only",
        [root / "spatial_initial.pt", root / "spatial42/best_psnr.pt"],
        data / "val.jsonl",
    )
    methods["spatial_only"] = dict(checkpoint=c, manifest=data / "test.jsonl")
    for name in ["recognition_ce", "recognition_control"]:
        candidates = [a.roi_initial, *sorted((root / name).glob("validation_*.pt"))]
        assert len(candidates) == 4
        c = select(name, candidates, data / "val.jsonl", criterion="top1_then_psnr")
        methods[name] = dict(checkpoint=c, manifest=data / "test.jsonl")
    guide = root / "guidance/gap0"
    zero = root / "guidance/zero"
    c = select(
        "guided",
        [root / "guidable_initial.pt", root / "guided42/best_psnr.pt"],
        guide / "val.jsonl",
    )
    methods["guided"] = dict(checkpoint=c, manifest=guide / "test.jsonl")
    methods["guided_same_weight_zero"] = dict(
        checkpoint=c, manifest=guide / "test.jsonl", force_zero=True
    )
    z = select(
        "guidance_retrained_zero",
        [root / "guidable_initial.pt", root / "guidance_control42/best_psnr.pt"],
        zero / "val.jsonl",
        force_zero=True,
    )
    methods["guidance_retrained_zero"] = dict(
        checkpoint=z, manifest=zero / "test.jsonl", force_zero=True
    )
    for gap in [2, 5]:
        methods[f"guided_gap{gap}"] = dict(
            checkpoint=c, manifest=root / f"guidance/gap{gap}/test.jsonl"
        )
    methods["guided_no_velocity"] = dict(
        checkpoint=c, manifest=guide / "test.jsonl", descriptor_mode="zero_velocity"
    )
    methods["guided_no_uncertainty"] = dict(
        checkpoint=c, manifest=guide / "test.jsonl", descriptor_mode="zero_uncertainty"
    )
    methods["guided_fixed_reliability"] = dict(
        checkpoint=c, manifest=guide / "test.jsonl", reliability_mode="available_one"
    )
    # Every new selection is frozen before reading new test outcomes.
    (output / "selection.json").write_text(json.dumps(selection, indent=2))
    (output / "methods.json").write_text(
        json.dumps(
            {
                n: {k: str(v) if isinstance(v, Path) else v for k, v in m.items()}
                for n, m in methods.items()
            },
            indent=2,
        )
    )
    reports = (
        json.loads((output / "results.json").read_text())
        if (output / "results.json").exists()
        else {}
    )
    if (output / "blurred.jsonl").exists():
        baseline = [json.loads(s) for s in (output / "blurred.jsonl").read_text().splitlines()]
        if "blurred" not in reports:
            reports["blurred"] = dict(metrics=aggregate(baseline))
    else:
        metrics, baseline = ev.measure(data / "test.jsonl", all_classifiers=True)
        reports["blurred"] = dict(metrics=metrics)
        (output / "blurred.jsonl").write_text("".join(json.dumps(r) + "\n" for r in baseline))
    for name, kwargs in [
        ("sharp_reference", dict(manifest=data / "test.jsonl", sharp=True)),
        ("static_initial", dict(manifest=data / "test.jsonl", checkpoint=initial)),
        *methods.items(),
        ("restormer_gopro_transfer", dict(manifest=data / "test.jsonl", external=True)),
    ]:
        if name in reports:
            continue
        metric, rows = ev.measure(**kwargs, all_classifiers=True)
        reports[name] = dict(metrics=metric, paired_source_bootstrap=cluster_deltas(rows, baseline))
        (output / (name + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in rows))
        (output / "results.json").write_text(json.dumps(reports, indent=2))
        print(
            "EVAL",
            name,
            json.dumps(
                {
                    d: {
                        "psnr": m["psnr_db"],
                        "ssim": m["ssim"],
                        "top1": m["recognition"]["42"]["top1"],
                    }
                    for d, m in metric.items()
                }
            ),
            flush=True,
        )
    seed_summary = {}
    for domain in ["real", "unreal"]:
        seed_summary[domain] = {}
        for key in ["psnr_db", "ssim"]:
            values = [reports[f"r0_seed{s}"]["metrics"][domain][key] for s in [42, 43, 44]]
            seed_summary[domain][key] = dict(
                values=values, mean=float(np.mean(values)), sample_std=float(np.std(values, ddof=1))
            )
        values = [
            reports[f"r0_seed{s}"]["metrics"][domain]["recognition"]["42"]["top1"]
            for s in [42, 43, 44]
        ]
        seed_summary[domain]["top1"] = dict(
            values=values, mean=float(np.mean(values)), sample_std=float(np.std(values, ddof=1))
        )
    (output / "seed_summary.json").write_text(json.dumps(seed_summary, indent=2))
    (output / "COMPLETED.json").write_text(
        json.dumps(
            dict(
                completed=True,
                scope="Exploratory inspected test subset; all new selection by validation only",
            )
        )
    )


if __name__ == "__main__":
    main()
