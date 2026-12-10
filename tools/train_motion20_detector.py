"""Fit a20-class proposal detector using train/val only; no mosaic or sign-flipping."""

import argparse, json, os
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--initial", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error("Use a fresh detector output")
    os.environ.setdefault("YOLO_CONFIG_DIR", str((a.output.parent / "yolo_settings").resolve()))
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer
    from kg_tsrdeblur.train_detector import configure_paper_adam

    class Trainer(DetectionTrainer):
        def build_optimizer(self, *args, **kwargs):
            return configure_paper_adam(super().build_optimizer(*args, **kwargs))

    YOLO(a.initial).train(
        trainer=Trainer,
        data=str(Path(a.data).resolve()),
        epochs=10,
        imgsz=640,
        batch=8,
        device=0,
        workers=0,
        seed=42,
        deterministic=True,
        optimizer="Adam",
        lr0=0.001,
        lrf=0.001,
        momentum=0.9,
        weight_decay=0,
        cos_lr=True,
        mosaic=0,
        close_mosaic=0,
        fliplr=0,
        flipud=0,
        degrees=0,
        translate=0,
        scale=0,
        hsv_h=0,
        hsv_s=0,
        hsv_v=0,
        patience=0,
        amp=False,
        plots=False,
        project=str(a.output.parent.resolve()),
        name=a.output.name,
        exist_ok=False,
    )
    (a.output / "COMPLETED.json").write_text(
        json.dumps(
            dict(
                epochs=10,
                selection="validation mAP",
                test_used=False,
                initial_training="Published two-epoch20-class detector; new10 epochs are additional",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
