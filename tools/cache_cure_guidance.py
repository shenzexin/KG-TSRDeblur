"""Causal detector-derived priors attached to fixed GT ROI pairs; GT only matches priors."""

import argparse, hashlib, json, os
from pathlib import Path
import numpy as np
from kg_tsrdeblur.tracking import MultiObjectTracker, TrackerConfig, box_iou


def attach_prior(candidates, box):
    if not candidates:
        return dict(descriptor=[0.0] * 16, reliability=0.0, matched_track_id=None, matched_iou=0.0)
    overlaps = [box_iou(np.asarray(box), np.asarray(c["box"])) for c in candidates]
    index = int(np.argmax(overlaps))
    c = candidates[index]
    if overlaps[index] < 0.5:
        return dict(
            descriptor=[0.0] * 16,
            reliability=0.0,
            matched_track_id=None,
            matched_iou=float(overlaps[index]),
        )
    return dict(
        descriptor=c["descriptor"].tolist(),
        reliability=float(c["reliability"]),
        matched_track_id=c["track_id"],
        matched_iou=float(overlaps[index]),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--observations", type=Path, required=True)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--geometry-json", type=Path, required=True)
    p.add_argument("--detector", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--confidence",
        type=float,
        default=0.25,
        help="Shared detector and tracker confidence threshold",
    )
    p.add_argument(
        "--splits", nargs="+", choices=["train", "val", "test"], default=["train", "val", "test"]
    )
    a = p.parse_args()
    if not 0 <= a.confidence <= 1:
        p.error("--confidence must be in [0,1]")
    a.output.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("YOLO_CONFIG_DIR", str((a.output.parent / "yolo_config").resolve()))
    os.environ.setdefault("MPLCONFIGDIR", str((a.output.parent / "mpl_config").resolve()))
    from ultralytics import YOLO
    from tools.import_cure_annotations import CLASSES

    detector = YOLO(str(a.detector))
    assert [detector.names[i] for i in range(14)] == CLASSES
    geometry = {
        r.get("name", r.get("video"))[:5]: (r["width"], r["height"])
        for r in json.loads(a.geometry_json.read_text())
    }
    bysource = {}
    original = {}
    for split in dict.fromkeys(a.splits):
        rows = [json.loads(x) for x in (a.pairs / (split + ".jsonl")).read_text().splitlines()]
        original[split] = rows
        for r in rows:
            bysource.setdefault(r["source_id"], []).append(r)
    priors = {g: {} for g in [0, 2, 5]}
    det_hash = hashlib.sha256(a.detector.read_bytes()).hexdigest()
    (a.output / "detections").mkdir()
    for source in sorted(bysource):
        paths = [str(a.observations / "images" / source / f"{i:03d}.jpg") for i in range(300)]
        detections = []
        class_ids = []
        for start in range(0, 300, 16):
            predictions = detector.predict(
                paths[start : start + 16],
                imgsz=640,
                conf=a.confidence,
                iou=0.5,
                agnostic_nms=True,
                device=0,
                verbose=False,
            )
            for result in predictions:
                detections.append(
                    [
                        list(map(float, box)) + [float(score)]
                        for box, score in zip(
                            result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist()
                        )
                    ]
                )
                class_ids.append(result.boxes.cls.cpu().int().tolist())
        assert len(detections) == 300
        (a.output / "detections" / (source + ".jsonl")).write_text(
            "".join(
                json.dumps(dict(frame_index=i, detections=d, classes=class_ids[i])) + "\n"
                for i, d in enumerate(detections)
            )
        )
        wanted = {r["frame_index"] for r in bysource[source]}
        for gap in [0, 2, 5]:
            tracker = MultiObjectTracker(TrackerConfig(min_confidence=a.confidence))
            cache = {}
            for index, obs in enumerate(detections):
                # Fixed recurring observation outages; no frame-state jumps.
                missing = gap > 0 and 10 <= index % 30 < 10 + gap
                candidates = tracker.step([] if missing else obs, (640, 486), 0.1)[:8]
                if index in wanted:
                    cache[index] = candidates
            priors[gap][source] = cache
        print("PRIORS " + source, flush=True)
    report = {}
    for gap in [0, 2, 5]:
        directory = a.output / f"gap{gap}"
        directory.mkdir()
        report[str(gap)] = {}
        for split, rows in original.items():
            result = []
            for r in rows:
                source = r["source_id"]
                w, h = geometry[source]
                box = np.asarray(r["box"]) * np.array([640 / w, 486 / h, 640 / w, 486 / h])
                prior = attach_prior(priors[gap][source][r["frame_index"]], box)
                row = dict(
                    r,
                    **prior,
                    motion_input_frame=r["frame_index"],
                    motion_source="detector on degraded full frames, causal Kalman state; GT only matches fixed ROI",
                    detector_sha256=det_hash,
                )
                for key in ["blur", "sharp"]:
                    row[key] = os.path.relpath((a.pairs / r[key]).resolve(), directory.resolve())
                result.append(row)
            (directory / (split + ".jsonl")).write_text(
                "".join(json.dumps(r) + "\n" for r in result)
            )
            values = np.asarray([r["reliability"] for r in result])
            report[str(gap)][split] = dict(
                samples=len(values),
                nonzero=int((values > 0).sum()),
                above_005=int((values > 0.05).sum()),
                mean=float(values.mean()),
                max=float(values.max()),
            )
    (a.output / "coverage.json").write_text(json.dumps(report, indent=2))
    (a.output / "protocol.json").write_text(
        json.dumps(
            dict(
                detector_sha256=det_hash,
                splits=list(original),
                detector_confidence=a.confidence,
                tracker_min_confidence=a.confidence,
                observation_source="degraded frames only",
                tracker_reset="each source",
                max_candidates=8,
                match_iou=0.5,
                gaps=[0, 2, 5],
                gap_rule="drop observations when index modulo30 in [10,10+gap)",
                gt_use="label and fixed ROI matching only; no GT motion or track IDs",
                scope="GT ROI restoration guidance, not end-to-end detection",
            ),
            indent=2,
        )
    )
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
