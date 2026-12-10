"""Project every mapped visible source box into controlled motion frames for detector fitting."""

import argparse, csv, json
from pathlib import Path
import numpy as np
from PIL import Image


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--labels", type=Path)
    p.add_argument("--mapping", type=Path)
    p.add_argument(
        "--projection-manifest",
        type=Path,
        help="Replay public projected labels without original YOLO annotations",
    )
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    if a.projection_manifest:
        lists = {s: [] for s in ["train", "val"]}
        registry = {}
        for line in (a.data / "frames.jsonl").read_text().splitlines():
            frame = json.loads(line)
            registry[frame["image"].replace("\\", "/")] = frame
        seen = set()
        for line in a.projection_manifest.read_text().splitlines():
            row = json.loads(line)
            if row["split"] not in lists:
                raise ValueError("Only train/validation projected labels are allowed")
            relative = row["image"].replace("\\", "/")
            frame = registry.get(relative)
            if (
                frame is None
                or relative in seen
                or any(
                    row[field] != frame[field]
                    for field in ["split", "source_id", "sequence_id", "frame_index"]
                )
            ):
                raise ValueError(
                    "Projected annotations do not match unique source/split/frame registry"
                )
            seen.add(relative)
            image = (a.data / row["image"].replace("\\", "/")).resolve()
            if not image.is_relative_to(a.data.resolve()) or not image.is_file():
                raise ValueError("Projected image path escapes data or is missing")
            for label in row["labels"]:
                fields = label.split()
                category = int(fields[0])
                values = np.asarray(list(map(float, fields[1:])))
                if (
                    len(fields) != 5
                    or not 0 <= category < 20
                    or not np.isfinite(values).all()
                    or (values < 0).any()
                    or (values > 1).any()
                    or min(values[2:]) <= 0
                ):
                    raise ValueError("Invalid projected detector annotation")
            image.with_suffix(".txt").write_text("\n".join(row["labels"]) + "\n")
            lists[row["split"]].append(str(image))
        for split, rows in lists.items():
            (a.output / (split + ".txt")).write_text("\n".join(rows) + "\n")
        (a.output / "dataset.yaml").write_text(
            json.dumps(
                dict(
                    path=str(a.output.resolve()),
                    train=str((a.output / "train.txt").resolve()),
                    val=str((a.output / "val.txt").resolve()),
                    names=json.loads((a.data / "classes.json").read_text()),
                ),
                indent=2,
            )
        )
        return
    if not a.labels or not a.mapping:
        p.error("Provide labels/mapping or a frozen projection manifest")
    mapping = {
        int(r["original_yolo_id"]): int(r["class_id"]) for r in csv.DictReader(a.mapping.open())
    }
    sources = {r["source_id"]: r for r in json.loads((a.data / "source_manifest.json").read_text())}
    boxes = {}
    for key, source in sources.items():
        if source["split"] == "test":
            continue
        with Image.open(source["image"]) as im:
            w, h = im.size
        primary = np.array(source["annotation"]["box"])
        center = (primary[:2] + primary[2:]) / 2
        side = max(primary[2:] - primary[:2]) * 4
        objects = []
        for line in (a.labels / source["split"] / (key + ".txt")).read_text().splitlines():
            old, cx, cy, bw, bh = map(float, line.split())
            if int(old) not in mapping:
                continue
            native = np.array(
                [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]
            )
            objects.append((mapping[int(old)], (native - np.tile(center, 2)) * 256 / side + 128))
        boxes[key] = (objects, (primary - np.tile(center, 2)) * 256 / side + 128)
    lists = {s: [] for s in ["train", "val"]}
    for line in (a.data / "frames.jsonl").read_text().splitlines():
        row = json.loads(line)
        split = row["split"]
        if split == "test" or row["frame_index"] % 3:
            continue
        image = (a.data / row["image"]).resolve()
        objects, primary = boxes[row["source_id"]]
        shift = np.array(row["box"]) - primary
        labels = []
        for category, box in objects:
            b = (box + shift).clip(0, 256)
            size = b[2:] - b[:2]
            if min(size) < 1:
                continue
            labels.append(
                f"{category} {((b[0]+b[2])/512):.9f} {((b[1]+b[3])/512):.9f} {size[0]/256:.9f} {size[1]/256:.9f}"
            )
        # Ultralytics expects labels adjacent to this image path when no /images/ component exists.
        image.with_suffix(".txt").write_text("\n".join(labels) + "\n")
        lists[split].append(str(image))
    for split, rows in lists.items():
        (a.output / (split + ".txt")).write_text("\n".join(rows) + "\n")
    (a.output / "dataset.yaml").write_text(
        json.dumps(
            dict(
                path=str(a.output.resolve()),
                train=str((a.output / "train.txt").resolve()),
                val=str((a.output / "val.txt").resolve()),
                names=json.loads((a.data / "classes.json").read_text()),
            ),
            indent=2,
        )
    )
    (a.output / "protocol.json").write_text(
        json.dumps(
            dict(
                frames={s: len(r) for s, r in lists.items()},
                targets="Every visible mapped20-class box, clipped to view; not only the primary ROI",
                test_used=False,
                stride=3,
            ),
            indent=2,
        )
    )
    print({s: len(r) for s, r in lists.items()})


if __name__ == "__main__":
    main()
