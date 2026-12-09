"""First prespecified test-source video demo and synchronized complete-pipeline timing."""

import argparse, json, os, time, hashlib
from pathlib import Path
import numpy as np, torch, cv2
from PIL import Image, ImageDraw
from kg_tsrdeblur.pipeline import PerceptionPipeline
from kg_tsrdeblur.utils import load_restorer
from kg_tsrdeblur.classifier import load_classifier


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    root = a.root
    weights = root / "deliverables/weights"
    out = root / "deliverables"
    os.environ.setdefault("YOLO_CONFIG_DIR", str(root / "yolo_config"))
    os.environ.setdefault("MPLCONFIGDIR", str(root / "mpl_config"))
    from ultralytics import YOLO

    classes = json.loads((weights / "classes.json").read_text())
    detector = YOLO(str(weights / "detector.pt"))
    assert [detector.names[i] for i in range(len(detector.names))] == classes
    pipe = PerceptionPipeline(
        load_restorer(weights / "restorer.pt", "cuda")[0],
        load_classifier(weights / "classifier.pt", "cuda"),
    )
    rows = [json.loads(x) for x in (root / "guidance/gap0/test.jsonl").read_text().splitlines()]
    source = sorted({r["source_id"] for r in rows})[0]
    paths = sorted((root / "observations/images" / source).glob("*.jpg"))
    assert len(paths) == 300
    writer = cv2.VideoWriter(
        str(out / "video_demo.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (1280, 526)
    )
    assert writer.isOpened()
    elapsed = []
    counts = []
    logs = []
    try:
        for index, path in enumerate(paths):
            frame = Image.open(path).convert("RGB")
            torch.cuda.synchronize()
            start = time.perf_counter()
            pred = detector.predict(
                str(path), imgsz=640, conf=0.25, iou=0.5, agnostic_nms=True, device=0, verbose=False
            )[0]
            detections = np.c_[pred.boxes.xyxy.cpu().numpy(), pred.boxes.conf.cpu().numpy()]
            restored, records = pipe.step(frame, detections, 0.1)
            torch.cuda.synchronize()
            duration = time.perf_counter() - start
            if index >= 10:
                elapsed.append(duration)
                counts.append(len(records))
            canvas = Image.new("RGB", (1280, 526), "white")
            canvas.paste(frame, (0, 40))
            canvas.paste(restored, (640, 40))
            draw = ImageDraw.Draw(canvas)
            draw.text((6, 10), f"{source} frame {index} | Synthetic exposure input", fill="black")
            draw.text((646, 10), "Guided pipeline output (qualitative demo)", fill="black")
            for r in records:
                b = r["box"]
                box = [b[0] + 640, b[1] + 40, b[2] + 640, b[3] + 40]
                draw.rectangle(box, outline="cyan", width=2)
                draw.text(
                    (max(640, box[0]), max(40, box[1] - 12)),
                    f"{classes[r['label']]} {r['class_confidence']:.2f}",
                    fill="cyan",
                )
            writer.write(cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR))
            logs.append(dict(frame_index=index, candidates=records))
            if index == 80:
                canvas.save(out / "video_demo_cover.png")
    finally:
        writer.release()
    report = dict(
        source_id=source,
        selection="first available test source by lexical ID, not chosen by score",
        frames=300,
        fps=10,
        resolution=[640, 486],
        measured_frames=len(elapsed),
        warmup=10,
        mean_ms=1000 * float(np.mean(elapsed)),
        p50_ms=1000 * float(np.median(elapsed)),
        p95_ms=1000 * float(np.percentile(elapsed, 95)),
        fps_model=1 / float(np.mean(elapsed)),
        mean_rois=float(np.mean(counts)),
        scope="synchronized detector+tracking+ROI preparation+restorer+classifier+compositing; excludes file decoding, annotation drawing, encoding and logging",
        gpu=torch.cuda.get_device_name(0),
        torch=str(torch.__version__),
        threads=torch.get_num_threads(),
        limitation="640x486 synthetic-exposure subset demo, not manuscript latency or natural-blur evidence",
        weights_sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in weights.glob("*.pt")
            if p.name in ["restorer.pt", "classifier.pt", "detector.pt"]
        },
    )
    (out / "video_demo_predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in logs))
    (out / "pipeline_timing.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
