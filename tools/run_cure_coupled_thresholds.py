"""Validation-only detector threshold diagnostic; fresh output required."""

import argparse


def main():
    import json
    from pathlib import Path
    import numpy as np
    from kg_tsrdeblur.tracking import MultiObjectTracker, TrackerConfig, box_iou
    from tools.cache_cure_guidance import attach_prior

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--geometry-json", type=Path, required=True)
    p.add_argument("--reference-guidance", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve()
    base = a.cache.resolve()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    thresholds = [0.01, 0.05, 0.1, 0.25]
    (out / "plan.json").write_text(
        json.dumps(
            {
                "scope": "Validation-only cached-detection sensitivity, detector and tracker thresholds both set to t; separate from detector-only scan; keep all false candidates and missed GT",
                "thresholds": thresholds,
                "selection": "No default adoption or test evaluation; no selection by coverage alone",
                "max_candidates": 8,
                "confirm_hits": 3,
                "source_cache": "confidence_sweep/*_detections.jsonl",
            },
            indent=2,
        )
    )
    (base / "EXECUTION_NOTES.json").write_text(
        json.dumps(
            {
                "tracker_min_confidence": 0.25,
                "clarification": "The first detector-threshold scan kept tracker default .25. Thus prior availability was unchanged. This is retained as a detector-only control, not evidence that thresholds have no effect.",
            },
            indent=2,
        )
    )
    rows = [json.loads(s) for s in (root / "guidance/gap0/val.jsonl").read_text().splitlines()]
    geometry = {
        r.get("name", r.get("video"))[:5]: (r["width"], r["height"])
        for r in json.loads(a.geometry_json.read_text())
    }
    report = {}

    def confusion(boxes, gt):
        used = set()
        tp = 0
        for b in boxes:
            candidates = [
                (box_iou(np.array(b), np.array(g)), j) for j, g in enumerate(gt) if j not in used
            ]
            if candidates:
                iou, j = max(candidates)
                if iou >= 0.5:
                    used.add(j)
                    tp += 1
        return tp, len(boxes) - tp, len(gt) - tp

    for t in thresholds:
        report[str(t)] = {
            d: dict(
                roi_samples=0,
                nonzero=0,
                above005=0,
                reliability_sum=0.0,
                candidate_tp=0,
                candidate_fp=0,
                candidate_fn=0,
            )
            for d in ["real", "unreal"]
        }
        for source in sorted({r["source_id"] for r in rows}):
            domain = "real" if source.startswith("01") else "unreal"
            m = report[str(t)][domain]
            tracker = MultiObjectTracker(TrackerConfig(min_confidence=t))
            cache = {}
            dets = [
                json.loads(s)
                for s in (base / (source + "_detections.jsonl")).read_text().splitlines()
            ]
            for entry in dets:
                i = entry["frame_index"]
                candidates = tracker.step(
                    [d for d in entry["detections"] if d[4] >= t], (640, 486), 0.1
                )[:8]
                cache[i] = candidates
                if i % 10:
                    continue
                gt = []
                for line in (
                    (root / "observations/labels" / source / f"{i:03d}.txt")
                    .read_text()
                    .splitlines()
                ):
                    if not line.strip():
                        continue
                    _, x, y, w, h = map(float, line.split())
                    gt.append(
                        [(x - w / 2) * 640, (y - h / 2) * 486, (x + w / 2) * 640, (y + h / 2) * 486]
                    )
                tp, fp, fn = confusion([c["box"] for c in candidates], gt)
                m["candidate_tp"] += tp
                m["candidate_fp"] += fp
                m["candidate_fn"] += fn
            w, h = geometry[source]
            for r in rows:
                if r["source_id"] != source:
                    continue
                prior = attach_prior(
                    cache[r["frame_index"]],
                    np.array(r["box"]) * np.array([640 / w, 486 / h, 640 / w, 486 / h]),
                )
                rel = prior["reliability"]
                m["roi_samples"] += 1
                m["nonzero"] += rel > 0
                m["above005"] += rel > 0.05
                m["reliability_sum"] += rel
        for d, m in report[str(t)].items():
            m["prior_fraction"] = m["nonzero"] / m["roi_samples"]
            m["above005_fraction"] = m["above005"] / m["roi_samples"]
            m["mean_reliability"] = m["reliability_sum"] / m["roi_samples"]
            tp, fp, fn = [m[k] for k in ["candidate_tp", "candidate_fp", "candidate_fn"]]
            m["candidate_localization_precision"] = tp / max(tp + fp, 1)
            m["candidate_localization_recall"] = tp / max(tp + fn, 1)
            m["candidate_localization_f1"] = 2 * tp / max(2 * tp + fp + fn, 1)
        print("THRESHOLD", t, flush=True)
    reference = [
        json.loads(s) for s in (a.reference_guidance / "gap0/val.jsonl").read_text().splitlines()
    ]
    for domain in ["real", "unreal"]:
        assert report["0.25"][domain]["nonzero"] == sum(
            r["reliability"] > 0 for r in reference if r["domain"] == domain
        )
    (out / "results.json").write_text(
        json.dumps(
            {
                "scope": "Validation-only class-agnostic tracker-candidate localization and GT-ROI matched prior availability; not recognition or restored performance",
                "metrics": report,
            },
            indent=2,
        )
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
