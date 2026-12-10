"""Fixed-candidate pipeline evaluation, retaining missed GT and false detections."""

import argparse, json, os
from pathlib import Path
import numpy as np, torch
from PIL import Image
from kg_tsrdeblur.tracking import MultiObjectTracker
from kg_tsrdeblur.data import crop_roi, image_tensor
from kg_tsrdeblur.classifier import load_classifier
from kg_tsrdeblur.utils import load_restorer
from tools.import_cure_annotations import convert
from tools.cure_detection_metrics import detection_metrics


def paired_source_f1_bootstrap(source_confusions, pairs, sources):
    """Paired source resampling, omitting domains absent from the supplied sources."""
    if not sources:
        raise ValueError("At least one source is required")
    bootstrap = {}

    def micro_f1(values):
        return (
            2 * values[..., 0] / np.maximum(2 * values[..., 0] + values[..., 1] + values[..., 2], 1)
        )

    for domain in ["real", "unreal"]:
        domain_sources = [s for s in sources if s.startswith("01" if domain == "real" else "02")]
        if not domain_sources:
            continue
        indices = np.random.default_rng(42).integers(
            len(domain_sources), size=(2000, len(domain_sources))
        )
        bootstrap[domain] = {}
        for name, (left, right) in pairs.items():
            a = np.asarray([source_confusions[left][s] for s in domain_sources])
            b = np.asarray([source_confusions[right][s] for s in domain_sources])
            delta = micro_f1(a[indices].sum(1)) - micro_f1(b[indices].sum(1))
            bootstrap[domain][name] = dict(
                delta=float(micro_f1(a.sum(0)) - micro_f1(b.sum(0))),
                cluster_95_ci=np.percentile(delta, [2.5, 97.5]).tolist(),
            )
    return bootstrap


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--video-root", type=Path, required=True)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--geometry-json", type=Path, required=True)
    a = p.parse_args()
    root = a.root
    out = root / "pipeline_evaluation"
    out.mkdir(parents=True, exist_ok=False)
    selected = json.loads((root / "evaluation/methods.json").read_text())
    classifier = load_classifier(root / "classifier42/best.pt", "cuda")
    names = [
        "r0_seed42",
        "guided",
        "guided_same_weight_zero",
        "guidance_retrained_zero",
        "recognition_ce",
        "recognition_control",
    ]
    models = {}
    for name in names:
        model, _ = load_restorer(selected[name]["checkpoint"], "cuda")
        model.eval()
        if selected[name].get("force_zero") or name != "guided":
            model.inference_zero_reliability = True
        models[name] = model
    source_rows = [json.loads(x) for x in (a.pairs / "test.jsonl").read_text().splitlines()]
    sources = sorted({r["source_id"] for r in source_rows})
    geometry = {
        r.get("name", r.get("video"))[:5]: (r["width"], r["height"])
        for r in json.loads(a.geometry_json.read_text())
    }
    truth = []
    predictions = {name: [] for name in ["unrestored", *names, "native_detector_top8"]}
    counts = {}
    for source in sources:
        domain = "real" if source.startswith("01") else "unreal"
        w, h = geometry[source]
        ann = convert(
            (a.video_root / (source + ".txt")).read_text(encoding="utf-8-sig"),
            source + "_00_00_00",
            h,
            "top-left",
        )
        det = [
            json.loads(x)
            for x in (root / "guidance/detections" / (source + ".jsonl")).read_text().splitlines()
        ]
        tracker = MultiObjectTracker()
        counts[source] = dict(frames=0, candidates=0, gt=0)
        for index, entry in enumerate(det):
            candidates = tracker.step(entry["detections"], (640, 486), 0.1)[:8]
            if index % 10:
                continue
            key = f"{source}:{index}"
            counts[source]["frames"] += 1
            for ob in ann[index]["annotations"]:
                box = (
                    np.asarray(ob["box"]) * np.array([640 / w, 486 / h, 640 / w, 486 / h])
                ).tolist()
                truth.append(
                    dict(frame_key=key, box=box, label=ob["label"], source_id=source, domain=domain)
                )
                counts[source]["gt"] += 1
            for j in np.argsort([-d[4] for d in entry["detections"]])[:8]:
                d = entry["detections"][j]
                predictions["native_detector_top8"].append(
                    dict(
                        frame_key=key,
                        box=d[:4],
                        label=entry["classes"][j],
                        score=d[4],
                        source_id=source,
                        domain=domain,
                    )
                )
            image = Image.open(root / "observations/images" / source / f"{index:03d}.jpg").convert(
                "RGB"
            )
            valid = []
            patches = []
            for candidate in candidates:
                box = np.clip(candidate["box"], [0, 0, 0, 0], [640, 486, 640, 486]).tolist()
                if box[2] <= box[0] or box[3] <= box[1]:
                    continue
                patches.append(image_tensor(crop_roi(image, box)[0]))
                valid.append(dict(candidate, box=box))
            counts[source]["candidates"] += len(valid)
            if not valid:
                continue
            x = torch.stack(patches).cuda()
            des = torch.tensor(np.stack([c["descriptor"] for c in valid]), device="cuda")
            rel = torch.tensor([c["reliability"] for c in valid], device="cuda")
            for name, model in [("unrestored", None), *models.items()]:
                y = model(x, des, rel).clamp(0, 1) if model else x
                prob = classifier(y).softmax(1)
                confidence, label = prob.max(1)
                for i, c in enumerate(valid):
                    predictions[name].append(
                        dict(
                            frame_key=key,
                            box=c["box"],
                            label=int(label[i]),
                            score=float(c["confidence"] * confidence[i]),
                            source_id=source,
                            domain=domain,
                        )
                    )
        print("PIPELINE " + source, flush=True)
    (out / "ground_truth.jsonl").write_text("".join(json.dumps(r) + "\n" for r in truth))
    report = dict(source_counts=counts, methods={})
    for name, rows in predictions.items():
        (out / (name + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in rows))
        report["methods"][name] = {}
        for domain in ["all", "real", "unreal"]:
            selected_p = [r for r in rows if domain == "all" or r["domain"] == domain]
            selected_g = [r for r in truth if domain == "all" or r["domain"] == domain]
            if selected_p or selected_g:
                report["methods"][name][domain] = detection_metrics(selected_p, selected_g)
    source_confusions = {}
    for name, rows in predictions.items():
        source_confusions[name] = {}
        for source in sources:
            m = detection_metrics(
                [r for r in rows if r["source_id"] == source],
                [r for r in truth if r["source_id"] == source],
            )
            source_confusions[name][source] = [m["tp"], m["fp"], m["fn"]]
    pairs = {name: (name, "unrestored") for name in predictions if name != "unrestored"}
    pairs.update(
        guided_vs_retrained_zero=("guided", "guidance_retrained_zero"),
        guided_vs_same_weight_zero=("guided", "guided_same_weight_zero"),
        ce_vs_control=("recognition_ce", "recognition_control"),
    )
    bootstrap = paired_source_f1_bootstrap(source_confusions, pairs, sources)
    report["source_confusions"] = source_confusions
    report["paired_f1_bootstrap"] = bootstrap
    report["bootstrap_policy"] = (
        "2000 paired source resamples, seed42; unadjusted exploratory F1 intervals, not AP intervals"
    )
    report["scope"] = (
        "Sources in the supplied test manifest, every10th frame; causal tracker updated every frame. Restoration comparisons use identical candidate boxes; false positives and GT misses retained. Native detector reference has different boxes and is not a restoration-only comparison."
    )
    (out / "results.json").write_text(json.dumps(report, indent=2))
    print("DONE pipeline", flush=True)


if __name__ == "__main__":
    main()
