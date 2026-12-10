"""Causal region pipeline, with a detector-independent API and optional YOLO video CLI."""

import argparse
import json
import os
import time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from .data import crop_roi, image_tensor
from .tracking import MultiObjectTracker, TrackerConfig
from .utils import load_restorer
from .classifier import load_classifier


class PerceptionPipeline:
    def __init__(
        self,
        restorer,
        classifier=None,
        tracker_config=None,
        max_rois=8,
        fixed_reliability=False,
        zero_reliability=False,
    ):
        if type(max_rois) is not int or max_rois <= 0:
            raise ValueError("max_rois must be a positive integer")
        if fixed_reliability and (
            zero_reliability or getattr(restorer, "inference_zero_reliability", False)
        ):
            raise ValueError(
                "Fixed and zero reliability controls are mutually exclusive (including checkpoint policy)"
            )
        self.restorer, self.classifier = restorer.eval(), classifier
        if classifier is not None:
            classifier.eval()
        self.device = next(restorer.parameters()).device
        self.tracker = MultiObjectTracker(tracker_config)
        self.max_rois, self.fixed_reliability = max_rois, fixed_reliability
        self.zero_reliability = zero_reliability or getattr(
            restorer, "inference_zero_reliability", False
        )

    @torch.no_grad()
    def step(self, frame, detections, dt=1 / 30):
        frame = frame.convert("RGB")
        candidates = self.tracker.step(detections, frame.size, dt)[: self.max_rois]
        rendered = frame.copy()
        if not candidates:
            return rendered, []
        images, descriptors, reliabilities, crops = [], [], [], []
        for c in candidates:
            roi, bounds, padding = crop_roi(frame, c["box"])
            images.append(image_tensor(roi))
            descriptors.append(c["descriptor"])
            r = float(c["confirmed"]) if self.fixed_reliability else c["reliability"]
            if self.zero_reliability:
                r = 0.0
            reliabilities.append(r)
            c["effective_reliability"] = r
            crops.append((bounds, padding))
        batch = torch.stack(images).to(self.device)
        desc = torch.from_numpy(np.stack(descriptors)).to(self.device)
        reliability = torch.tensor(reliabilities, device=self.device)
        restored, gates = self.restorer(batch, desc, reliability, return_gate=True)
        restored = restored.clamp(0, 1)
        probabilities = self.classifier(restored).softmax(1).cpu() if self.classifier else None
        records = []
        for i, (c, (bounds, (left, top, nw, nh))) in enumerate(zip(candidates, crops)):
            pixels = (restored[i].permute(1, 2, 0).cpu().numpy() * 255).round().astype("uint8")
            roi = Image.fromarray(pixels).crop((left, top, left + nw, top + nh))
            x1, y1, x2, y2 = bounds
            rendered.paste(roi.resize((x2 - x1, y2 - y1), Image.Resampling.BICUBIC), (x1, y1))
            record = {k: v for k, v in c.items() if k != "descriptor"}
            record.update(mean_gate=gates[i].mean().item(), crop_bounds=list(bounds))
            if probabilities is not None:
                record.update(
                    label=int(probabilities[i].argmax()),
                    class_confidence=float(probabilities[i].max()),
                )
            records.append(record)
        return rendered, records


def withheld_frames(path, sequence_id):
    """Read one contiguous 1-, 3-, or 5-frame gap from evaluation JSONL."""
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    indices = sorted(row["frame_index"] for row in rows if row["sequence_id"] == sequence_id)
    if len(indices) not in (1, 3, 5) or indices != list(
        range(indices[0], indices[0] + len(indices))
    ):
        raise ValueError("Each trial must contain one contiguous gap of 1, 3, or 5 frames")
    if indices[0] < 3:
        raise ValueError("Reserve at least three frames before withholding observations")
    if any(row["gap_length"] != len(indices) for row in rows if row["sequence_id"] == sequence_id):
        raise ValueError("gap_length must agree with the number of withheld frames")
    return set(indices)


def main():
    p = argparse.ArgumentParser(
        description="YOLOv8n -> Kalman -> ROI restoration -> MobileNetV3-Small"
    )
    p.add_argument("--input", required=True)
    p.add_argument(
        "--detector",
        required=True,
        help="Traffic-sign fine-tuned YOLOv8n checkpoint (not generic COCO weights)",
    )
    p.add_argument("--restorer", required=True)
    p.add_argument("--classifier", required=True)
    p.add_argument(
        "--classes",
        help="Expected class-name JSON list; verifies detector order and classifier size",
    )
    p.add_argument("--output", default="runs/video.mp4")
    p.add_argument("--tracker-config")
    p.add_argument("--sequence-id", help="Trial ID used by the observation-gap evaluator")
    p.add_argument("--withheld-frames", help="JSONL with sequence_id, frame_index and gap_length")
    p.add_argument("--fixed-reliability", action="store_true")
    p.add_argument(
        "--zero-reliability",
        action="store_true",
        help="Disable motion conditioning for single-frame-trained checkpoints",
    )
    p.add_argument(
        "--timing-report",
        help="JSON timing summary excluding video decoding, encoding and file writes",
    )
    p.add_argument("--timing-warmup", type=int, default=10)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    if a.fixed_reliability and a.zero_reliability:
        p.error("--fixed-reliability and --zero-reliability are mutually exclusive")
    if a.timing_warmup < 0:
        p.error("Timing warmup must be nonnegative")
    if a.withheld_frames and not a.sequence_id:
        p.error("--withheld-frames requires --sequence-id")
    gaps = withheld_frames(a.withheld_frames, a.sequence_id) if a.withheld_frames else set()
    import cv2

    cache = Path(a.output).resolve().parent / "cache"
    os.environ.setdefault("YOLO_CONFIG_DIR", str(cache / "ultralytics-settings"))
    os.environ.setdefault("MPLCONFIGDIR", str(cache / "matplotlib"))
    from ultralytics import YOLO

    cfg = (
        TrackerConfig(**json.loads(Path(a.tracker_config).read_text()))
        if a.tracker_config
        else TrackerConfig()
    )
    if not 0 <= cfg.min_confidence <= 1 or not 0 <= cfg.nms_iou <= 1:
        p.error("Tracker confidence and NMS thresholds must be in [0,1]")
    pipe = PerceptionPipeline(
        load_restorer(a.restorer, a.device)[0],
        load_classifier(a.classifier, a.device),
        cfg,
        fixed_reliability=a.fixed_reliability,
        zero_reliability=a.zero_reliability,
    )
    detector = YOLO(a.detector)
    names = [detector.names[i] for i in range(len(detector.names))]
    if pipe.classifier.net.classifier[-1].out_features != len(names):
        p.error("Detector and classifier class counts differ")
    if a.classes and json.loads(Path(a.classes).read_text()) != names:
        p.error("Detector class order differs from --classes")
    cap = cv2.VideoCapture(a.input)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video {a.input}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps > 0 else 30
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output = Path(a.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Video encoder unavailable")
    frame_index = 0
    elapsed, roi_counts = [], []

    def sync():
        if pipe.device.type == "cuda":
            torch.cuda.synchronize(pipe.device)

    try:
        with output.with_suffix(".jsonl").open("w", encoding="utf-8") as log:
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                sync()
                start = time.perf_counter()
                if frame_index in gaps:
                    detections = np.empty((0, 5))
                else:
                    prediction = detector.predict(
                        bgr,
                        imgsz=640,
                        conf=cfg.min_confidence,
                        iou=cfg.nms_iou,
                        agnostic_nms=True,
                        device=a.device,
                        verbose=False,
                    )[0]
                    boxes = prediction.boxes
                    detections = np.c_[boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy()]
                frame = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                restored, records = pipe.step(frame, detections, dt=1 / fps)
                sync()
                if frame_index >= a.timing_warmup:
                    elapsed.append(time.perf_counter() - start)
                    roi_counts.append(len(records))
                writer.write(cv2.cvtColor(np.asarray(restored), cv2.COLOR_RGB2BGR))
                record = dict(frame_index=frame_index, candidates=records)
                if a.sequence_id is not None:
                    record["sequence_id"] = a.sequence_id
                log.write(json.dumps(record) + "\n")
                frame_index += 1
    finally:
        cap.release()
        writer.release()
    if gaps and max(gaps) >= frame_index:
        raise ValueError("A withheld frame is outside the decoded video")
    if a.timing_report:
        report = dict(
            scope="detector, tracking, ROI preparation, restorer, classifier and compositing; excludes video I/O and logging",
            measured_frames=len(elapsed),
            warmup_frames=min(frame_index, a.timing_warmup),
            mean_frame_ms=1000 * sum(elapsed) / len(elapsed) if elapsed else None,
            fps=len(elapsed) / sum(elapsed) if elapsed and sum(elapsed) else None,
            mean_roi_count=sum(roi_counts) / len(roi_counts) if roi_counts else None,
            device=str(pipe.device),
            torch=str(torch.__version__),
            threads=torch.get_num_threads(),
        )
        report_path = Path(a.timing_report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
