"""Train the prespecified 14-class CURE detector; validation selects best checkpoint."""

import argparse, os, json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--initial", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--no-mosaic",
        action="store_true",
        help="Explicitly disable mosaic throughout, matching the old 10-epoch run which closed mosaic at epoch zero",
    )
    a = p.parse_args()
    if a.epochs < 1:
        p.error("--epochs must be positive")
    if a.output.exists() and any(a.output.iterdir()):
        p.error("Use a fresh output directory; refusing to mix detector runs")
    os.environ.setdefault("YOLO_CONFIG_DIR", str((a.output.parent / "yolo_config").resolve()))
    os.environ.setdefault("MPLCONFIGDIR", str((a.output.parent / "mpl_config").resolve()))
    from ultralytics import YOLO

    model = YOLO(a.initial)
    augmentation = {"mosaic": 0.0, "close_mosaic": 0} if a.no_mosaic else {}
    model.train(
        data=str(Path(a.data).resolve()),
        epochs=a.epochs,
        imgsz=640,
        batch=8,
        device=0,
        workers=0,
        seed=a.seed,
        deterministic=True,
        project=str(a.output.parent.resolve()),
        name=a.output.name,
        exist_ok=False,
        pretrained=True,
        plots=False,
        fliplr=0,
        flipud=0,
        patience=0,
        amp=False,
        **augmentation,
    )
    (a.output / "COMPLETED.json").write_text(
        json.dumps(dict(epochs=a.epochs, seed=a.seed, selection="validation mAP", test_used=False))
    )


if __name__ == "__main__":
    main()
