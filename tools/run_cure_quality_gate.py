"""Validation-only exploratory follow-up; fresh output directory required."""

import argparse
import json, hashlib
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
from kg_tsrdeblur.data import ROIDataset
from kg_tsrdeblur.utils import load_restorer
from kg_tsrdeblur.classifier import load_classifier
from kg_tsrdeblur.losses import psnr_per_image, ssim_per_image
from tools.evaluate_cure_extension import aggregate


def main():

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    plan = {
        "scope": "Train-source-fitted scalar residual-strength gate; validation selection only; previously inspected test not opened",
        "alpha_grid": [0, 0.25, 0.5, 0.75, 1],
        "ridge_candidates": [1, 10, 100],
        "folds": 3,
        "fold_assignment": "lexically sorted training source IDs modulo3",
        "target": "train sample alpha minimizing MSE + .001 * classifier42 CE",
        "features": "input RGB mean/std, grayscale gradient mean/std, input classifier entropy/max prob, residual absolute mean/std, restored entropy/maxprob, reliability; no GT feature, source/domain/class ID excluded",
        "arms": ["r0", "guided"],
        "selection": "both validation domains Top1 >= input and PSNR >= input-.1; rank mean domain Top1 then mean domain PSNR; input fallback",
        "holdout": "01_05/01_06/01_07/01_08 if officially accessible and not previously evaluated; evaluate once only after frozen selection; do not alter models based on holdout",
        "limits": "single seed; restorers trained on same train sources, gate CV is conditional on frozen restorers, not complete nested backbone refitting",
    }
    (out / "plan.json").write_text(json.dumps(plan, indent=2))
    classifiers = {
        str(s): load_classifier(root / f"classifier{s}/best.pt", "cuda") for s in [42, 43, 44]
    }

    def features(x, y, r):
        gray = x.mean(1)
        dx = (gray[:, :, 1:] - gray[:, :, :-1]).abs().flatten(1)
        dy = (gray[:, 1:, :] - gray[:, :-1, :]).abs().flatten(1)
        p = classifiers["42"](x).softmax(1)
        q = classifiers["42"](y).softmax(1)
        res = (y - x).abs().flatten(1)
        return torch.cat(
            [
                x.mean((2, 3)),
                x.std((2, 3)),
                dx.mean(1)[:, None],
                dx.std(1)[:, None],
                dy.mean(1)[:, None],
                dy.std(1)[:, None],
                (-(p * p.clamp_min(1e-9).log()).sum(1))[:, None],
                p.max(1).values[:, None],
                res.mean(1)[:, None],
                res.std(1)[:, None],
                (-(q * q.clamp_min(1e-9).log()).sum(1))[:, None],
                q.max(1).values[:, None],
                r[:, None],
            ],
            1,
        )

    def ridge_fit(x, t, lam):
        mu = x.mean(0)
        sd = np.maximum(x.std(0), 1e-6)
        z = np.c_[np.ones(len(x)), (x - mu) / sd]
        reg = np.eye(z.shape[1]) * lam
        reg[0, 0] = 0
        coef = np.linalg.solve(z.T @ z + reg, z.T @ t)
        return dict(mean=mu.tolist(), std=sd.tolist(), coef=coef.tolist(), ridge=lam)

    def predict(x, m):
        return np.clip(
            np.c_[np.ones(len(x)), (x - np.array(m["mean"])) / np.array(m["std"])]
            @ np.array(m["coef"]),
            0,
            1,
        )

    @torch.no_grad()
    def cache(arm, split, model):
        ds = ROIDataset(root / f"guidance/gap0/{split}.jsonl")
        path = out / f"{arm}_{split}.npz"
        if path.exists():
            return np.load(path), ds
        fs = []
        loss = []
        for batch in DataLoader(ds, batch_size=16):
            x = batch["blur"].cuda()
            gt = batch["sharp"].cuda()
            r = batch["reliability"].cuda()
            y = model(x, batch["descriptor"].cuda(), r).clamp(0, 1)
            fs.append(features(x, y, r).cpu().numpy())
            ls = []
            for a in plan["alpha_grid"]:
                z = x + a * (y - x)
                mse = (z - gt).square().mean((1, 2, 3))
                ce = torch.nn.functional.cross_entropy(
                    classifiers["42"](z), batch["label"].cuda(), reduction="none"
                )
                ls.append((mse + 0.001 * ce).cpu().numpy())
            loss.append(np.stack(ls, 1))
        np.savez_compressed(path, features=np.concatenate(fs), objective=np.concatenate(loss))
        return np.load(path), ds

    reports = {}
    exports = {}
    for arm, weight in [("r0", "restorer_r0.pt"), ("guided", "restorer.pt")]:
        model, _ = load_restorer(root / "deliverables/weights" / weight, "cuda")
        model.eval()
        train, ds = cache(arm, "train", model)
        x = train["features"]
        target = np.array(plan["alpha_grid"])[train["objective"].argmin(1)]
        sources = np.array([r["source_id"] for r in ds.records])
        ids = sorted(set(sources))
        fold = np.array([ids.index(s) % 3 for s in sources])
        scores = {}
        for lam in plan["ridge_candidates"]:
            pred = np.zeros(len(x))
            for k in range(3):
                pred[fold == k] = predict(
                    x[fold == k], ridge_fit(x[fold != k], target[fold != k], lam)
                )
            scores[str(lam)] = float(np.mean((pred - target) ** 2))
        lam = min(plan["ridge_candidates"], key=lambda v: scores[str(v)])
        gate = ridge_fit(x, target, lam)
        gate.update(
            training_source_cv=scores,
            restorer_sha256=hashlib.sha256(
                (root / "deliverables/weights" / weight).read_bytes()
            ).hexdigest(),
            feature_count=x.shape[1],
        )
        exports[arm] = gate
        (out / f"{arm}_gate.json").write_text(json.dumps(gate, indent=2))
        print("FIT", arm, "ridge", lam, flush=True)
        ds = ROIDataset(root / "guidance/gap0/val.jsonl")
        rows = {f"fixed_{a}": [] for a in plan["alpha_grid"]}
        rows["adaptive"] = []
        offset = 0
        for batch in DataLoader(ds, batch_size=16):
            with torch.no_grad():
                x = batch["blur"].cuda()
                gt = batch["sharp"].cuda()
                r = batch["reliability"].cuda()
                y = model(x, batch["descriptor"].cuda(), r).clamp(0, 1)
                alph = torch.tensor(
                    predict(features(x, y, r).cpu().numpy(), gate), device="cuda", dtype=x.dtype
                )[:, None, None, None]
                for name, a in [(f"fixed_{a}", a) for a in plan["alpha_grid"]] + [
                    ("adaptive", alph)
                ]:
                    z = x + a * (y - x)
                    ps = psnr_per_image(z, gt).cpu().tolist()
                    ss = ssim_per_image(z, gt).cpu().tolist()
                    preds = {s: c(z).argmax(1).cpu().tolist() for s, c in classifiers.items()}
                    for i in range(len(x)):
                        rec = ds.records[offset + i]
                        rows[name].append(
                            dict(
                                source_id=rec["source_id"],
                                frame_index=rec["frame_index"],
                                domain=rec["domain"],
                                label=rec["label"],
                                psnr=ps[i],
                                ssim=ss[i],
                                predictions={s: v[i] for s, v in preds.items()},
                                alpha=float(alph[i].item()) if name == "adaptive" else a,
                            )
                        )
            offset += len(x)
        for name, rs in rows.items():
            reports[arm + "_" + name] = aggregate(rs)
            (out / f"{arm}_{name}_val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
        (out / "validation_results.json").write_text(json.dumps(reports, indent=2))
        print("EVALUATED", arm, flush=True)
    base = reports["r0_fixed_0"]
    eligible = []
    for name, m in reports.items():
        if all(
            m[d]["psnr_db"] >= base[d]["psnr_db"] - 0.1
            and m[d]["recognition"]["42"]["top1"] >= base[d]["recognition"]["42"]["top1"]
            for d in ["real", "unreal"]
        ):
            eligible.append(name)
    selected = max(
        eligible,
        key=lambda n: (
            sum(reports[n][d]["recognition"]["42"]["top1"] for d in ["real", "unreal"]),
            sum(reports[n][d]["psnr_db"] for d in ["real", "unreal"]),
        ),
    )
    (out / "selection.json").write_text(
        json.dumps(
            dict(eligible=eligible, selected=selected, selection_only_validation=True), indent=2
        )
    )
    (out / "COMPLETED.json").write_text(json.dumps(dict(completed=True, test_evaluated=False)))
    print("SELECTED", selected, flush=True)


if __name__ == "__main__":
    main()
