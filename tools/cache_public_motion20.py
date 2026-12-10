"""Attach actual YOLO/Kalman priors to synthetic20-class sequence ROIs."""

import argparse, hashlib, json, os
from collections import defaultdict
from pathlib import Path
import numpy as np
from kg_tsrdeblur.tracking import MultiObjectTracker, TrackerConfig, box_iou
from tools.cache_cure_guidance import attach_prior


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--detector", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--splits", nargs="+", choices=["train", "val", "test"], default=["train", "val"]
    )
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("YOLO_CONFIG_DIR", str((a.output / "yolo_settings").resolve()))
    from ultralytics import YOLO

    detector = YOLO(str(a.detector))
    classes = json.loads((a.data / "classes.json").read_text())
    if [detector.names[i] for i in range(20)] != classes:
        raise ValueError("Detector label order differs")
    frames = defaultdict(list)
    for line in (a.data / "frames.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["split"] in a.splits:
            frames[row["sequence_id"]].append(row)
    cached = {gap: {} for gap in [0, 3, 5]}
    coverage = {}
    detections_dir = a.output / "detections"
    detections_dir.mkdir()
    recall = {gap: [0, 0] for gap in [0, 3, 5]}
    for sequence, rows in sorted(frames.items()):
        rows.sort(key=lambda r: r["frame_index"])
        assert [r["frame_index"] for r in rows] == list(range(12))
        predictions = detector.predict(
            [str(a.data / r["image"]) for r in rows],
            imgsz=640,
            conf=0.25,
            iou=0.5,
            agnostic_nms=True,
            device=0,
            verbose=False,
        )
        observations = [
            np.c_[r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()].tolist()
            for r in predictions
        ]
        (detections_dir / (sequence + ".json")).write_text(json.dumps(observations))
        for gap in [0, 3, 5]:
            tracker = MultiObjectTracker(TrackerConfig())
            for row, obs in zip(rows, observations):
                index = row["frame_index"]
                withheld = gap > 0 and 7 <= index < 7 + gap
                candidates = tracker.step([] if withheld else obs, (256, 256), 1 / 30)[:8]
                cached[gap][(sequence, index)] = attach_prior(candidates, row["box"])
                recall[gap][0] += int(
                    any(
                        box_iou(np.asarray(c["box"]), np.asarray(row["box"])) >= 0.5
                        for c in candidates
                    )
                )
                recall[gap][1] += 1
        print("CACHED", sequence, flush=True)
    for gap in [0, 3, 5]:
        folder = a.output / f"gap{gap}"
        folder.mkdir()
        coverage[str(gap)] = {}
        for split in a.splits:
            rows = []
            for line in (a.data / (split + ".jsonl")).read_text().splitlines():
                original = json.loads(line)
                row = dict(
                    original, **cached[gap][(original["sequence_id"], original["frame_index"])]
                )
                for field in ["blur", "sharp"]:
                    row[field] = Path(
                        os.path.relpath((a.data / row[field]).resolve(), folder.resolve())
                    ).as_posix()
                rows.append(row)
            (folder / (split + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in rows))
            values = np.array([r["reliability"] for r in rows])
            coverage[str(gap)][split] = dict(
                samples=len(rows), nonzero=int((values > 0).sum()), mean=float(values.mean())
            )
    (a.output / "coverage.json").write_text(json.dumps(coverage, indent=2))
    (a.output / "protocol.json").write_text(
        json.dumps(
            dict(
                detector_sha256=hashlib.sha256(a.detector.read_bytes()).hexdigest(),
                confidence=0.25,
                detector_size=640,
                causal=True,
                gt_use="Fixed ROI matching and evaluation only, never detector/tracker observations",
                gap_rule="Withhold frames7..7+gap-1 after six preceding frames",
                proposal_recall_counts=recall,
                scope="Controlled synthetic selected-sign ROI benchmark, not captured driving or full-frame precision",
            ),
            indent=2,
        )
    )
    print(json.dumps(coverage), flush=True)


if __name__ == "__main__":
    main()
