"""Validation-only detector threshold diagnostic; fresh output required."""

import argparse


def main():
    import json, hashlib, os
    from pathlib import Path
    import numpy as np
    from kg_tsrdeblur.tracking import MultiObjectTracker, box_iou
    from tools.cache_cure_guidance import attach_prior

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--geometry-json", type=Path, required=True)
    p.add_argument("--reference-guidance", type=Path, required=True)
    p.add_argument("--detector", type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    thresholds = [0.01, 0.05, 0.1, 0.25]
    (out / "plan.json").write_text(
        json.dumps(
            dict(
                thresholds=thresholds,
                detector_sha256=hashlib.sha256((a.detector).read_bytes()).hexdigest(),
                scope="Validation-only threshold sensitivity; no default replacement or test evaluation; lower thresholds must retain false proposals",
                max_candidates=8,
                iou=0.5,
                selection="no automatic threshold adoption from coverage alone",
            ),
            indent=2,
        )
    )
    os.environ["YOLO_CONFIG_DIR"] = str((root / "yolo_config").resolve())
    from ultralytics import YOLO

    model = YOLO(str(a.detector))
    rows = [json.loads(s) for s in (root / "guidance/gap0/val.jsonl").read_text().splitlines()]
    geometry = {
        r.get("name", r.get("video"))[:5]: (r["width"], r["height"])
        for r in json.loads(a.geometry_json.read_text())
    }
    sources = sorted({r["source_id"] for r in rows})
    records = {
        str(t): {
            "real": {"tp": 0, "fp": 0, "fn": 0, "roi_samples": 0, "positive_prior": 0},
            "unreal": {"tp": 0, "fp": 0, "fn": 0, "roi_samples": 0, "positive_prior": 0},
        }
        for t in thresholds
    }

    def confusion(boxes, gt):
        used = set()
        tp = 0
        for box in boxes:
            candidates = [
                (box_iou(np.array(box), np.array(b)), j) for j, b in enumerate(gt) if j not in used
            ]
            if candidates:
                iou, j = max(candidates)
                if iou >= 0.5:
                    used.add(j)
                    tp += 1
        return tp, len(boxes) - tp, len(gt) - tp

    for source in sources:
        domain = "real" if source.startswith("01") else "unreal"
        paths = [str(root / "observations/images" / source / f"{i:03d}.jpg") for i in range(300)]
        dets = []
        for start in range(0, 300, 16):
            for p in model.predict(
                paths[start : start + 16],
                imgsz=640,
                conf=0.01,
                iou=0.5,
                agnostic_nms=True,
                device=0,
                verbose=False,
            ):
                dets.append(
                    [
                        list(map(float, b)) + [float(c)]
                        for b, c in zip(p.boxes.xyxy.cpu().tolist(), p.boxes.conf.cpu().tolist())
                    ]
                )
        (out / (source + "_detections.jsonl")).write_text(
            "".join(
                json.dumps({"frame_index": i, "detections": d}) + "\n" for i, d in enumerate(dets)
            )
        )
        old = [
            json.loads(s)["detections"]
            for s in (a.reference_guidance / "detections" / (source + ".jsonl"))
            .read_text()
            .splitlines()
        ]
        for new, previous in zip(dets, old):
            filtered = [d for d in new if d[4] >= 0.25]
            assert len(filtered) == len(previous)
            if filtered:
                assert np.allclose(filtered, previous, atol=1e-4)
        for t in thresholds:
            tracker = MultiObjectTracker()
            cache = {}
            m = records[str(t)][domain]
            for index, obs in enumerate(dets):
                filtered = [d for d in obs if d[4] >= t]
                candidates = tracker.step(filtered, (640, 486), 0.1)[:8]
                cache[index] = candidates
                if index % 10:
                    continue
                gt = []
                for line in (
                    (root / "observations/labels" / source / f"{index:03d}.txt")
                    .read_text()
                    .splitlines()
                ):
                    if not line.strip():
                        continue
                    _, x, y, w, h = map(float, line.split())
                    gt.append(
                        [(x - w / 2) * 640, (y - h / 2) * 486, (x + w / 2) * 640, (y + h / 2) * 486]
                    )
                tp, fp, fn = confusion(
                    [d[:4] for d in sorted(filtered, key=lambda d: -d[4])[:8]], gt
                )
                m["tp"] += tp
                m["fp"] += fp
                m["fn"] += fn
            w, h = geometry[source]
            for r in rows:
                if r["source_id"] != source:
                    continue
                b = np.array(r["box"]) * np.array([640 / w, 486 / h, 640 / w, 486 / h])
                prior = attach_prior(cache[r["frame_index"]], b)
                m["roi_samples"] += 1
                m["positive_prior"] += prior["reliability"] > 0
        print("SWEEP", source, flush=True)
    for t, ds in records.items():
        for d, m in ds.items():
            m["localization_precision"] = m["tp"] / max(m["tp"] + m["fp"], 1)
            m["localization_recall"] = m["tp"] / max(m["tp"] + m["fn"], 1)
            m["localization_f1"] = 2 * m["tp"] / max(2 * m["tp"] + m["fp"] + m["fn"], 1)
            m["prior_fraction"] = m["positive_prior"] / m["roi_samples"]
    reference = [
        json.loads(s) for s in (a.reference_guidance / "gap0/val.jsonl").read_text().splitlines()
    ]
    for domain in ["real", "unreal"]:
        assert records["0.25"][domain]["positive_prior"] == sum(
            r["reliability"] > 0 for r in reference if r["domain"] == domain
        )
    (out / "results.json").write_text(
        json.dumps(
            dict(
                scope="Validation localization-only proposals, threshold-specific native top8, IoU.5; not class recognition or restoration performance; GT misses/false proposals included",
                confidence025_consistency_verified=True,
                metrics=records,
            ),
            indent=2,
        )
    )
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
