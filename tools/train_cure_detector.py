"""Train the prespecified 14-class CURE detector; validation selects best checkpoint."""

import argparse, os, json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--initial", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    os.environ.setdefault("YOLO_CONFIG_DIR", str((a.output.parent / "yolo_config").resolve()))
    os.environ.setdefault("MPLCONFIGDIR", str((a.output.parent / "mpl_config").resolve()))
    from ultralytics import YOLO

    model = YOLO(a.initial)
    model.train(
        data=str(Path(a.data).resolve()),
        epochs=10,
        imgsz=640,
        batch=8,
        device=0,
        workers=0,
        seed=42,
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
    )
    (a.output / "COMPLETED.json").write_text(
        json.dumps(dict(epochs=10, selection="validation mAP", test_used=False))
    )


if __name__ == "__main__":
    main()
