"""Controlled 20-class synthetic ROI-video benchmark from supplied YOLO images.

Not captured driving video. Source-image groups stay disjoint across partitions.
"""

import argparse, csv, hashlib, json, math
import io
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from kg_tsrdeblur.data import crop_roi
from kg_tsrdeblur.utils import ensure_split_disjoint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--labels", type=Path)
    p.add_argument(
        "--source-manifest",
        type=Path,
        help="Replay frozen source identities/boxes rather than selecting again",
    )
    p.add_argument("--mapping", type=Path, required=True, help="Frozen existing20-class CSV")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if not a.labels and not a.source_manifest:
        p.error("Provide labels or a frozen source manifest")
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    mapping = list(csv.DictReader(a.mapping.open(encoding="utf-8")))
    if len(mapping) != 20 or [int(r["class_id"]) for r in mapping] != list(range(20)):
        raise ValueError("Expected frozen20-class ordered mapping")
    lookup = {int(r["original_yolo_id"]): int(r["class_id"]) for r in mapping}
    (out / "classes.json").write_text(json.dumps([r["tt100k_code"] for r in mapping], indent=2))
    with (out / "classes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["class_id", "tt100k_code", "synthetic_video_label", "english_identifier"]
        )
        writer.writeheader()
        writer.writerows(
            dict(
                class_id=r["class_id"],
                tt100k_code=r["tt100k_code"],
                synthetic_video_label=r["class_id"],
                english_identifier="TT100K category " + r["tt100k_code"],
            )
            for r in mapping
        )
    plan = dict(
        scope="New public reconstruction, synthetic20-class ROI video; not120 captured private sequences or recovered author mapping",
        source_split="Preserve supplied local YOLO partitions, not claimed verified official TT100K split",
        frames=12,
        fps=30,
        canvas=256,
        primary_sign_max_side=64,
        exposure=0.8,
        exposure_samples=9,
        profiles=[dict(speed=8, acceleration=0), dict(speed=12, acceleration=1.2)],
        selection="8/3/3 unique images per category in train/val/test, rare categories allocated first; hash order, no model scoring",
        minimum_native_side=12,
        gt_use="Crop and label only; detector observations must be predicted separately on degraded pixels",
        reference="Original JPEG and affine midpoint are sharp proxies, not certified sharp camera exposures",
    )
    (out / "plan.json").write_text(json.dumps(plan, indent=2))
    sources = []
    seen_ids = set()
    seen_hashes = set()
    for split, quota in [] if a.source_manifest else [("test", 3), ("val", 3), ("train", 8)]:
        candidates = defaultdict(list)
        for label in sorted((a.labels / split).glob("*.txt")):
            if label.name == "classes.txt":
                continue
            image = next(
                (
                    a.images / split / (label.stem + ext)
                    for ext in [".jpg", ".png", ".jpeg"]
                    if (a.images / split / (label.stem + ext)).exists()
                ),
                None,
            )
            if image is None:
                continue
            with Image.open(image) as im:
                w, h = im.size
            annotations = []
            for index, line in enumerate(label.read_text().splitlines()):
                values = line.split()
                if len(values) != 5:
                    raise ValueError("Invalid YOLO label")
                old = int(values[0])
                cx, cy, bw, bh = map(float, values[1:])
                if old in lookup:
                    box = [
                        (cx - bw / 2) * w,
                        (cy - bh / 2) * h,
                        (cx + bw / 2) * w,
                        (cy + bh / 2) * h,
                    ]
                    if min(bw * w, bh * h) >= 12:
                        annotations.append(dict(label=lookup[old], box=box, index=index))
            if annotations:
                digest = hashlib.sha256(image.read_bytes()).hexdigest()
                for ann in annotations:
                    candidates[ann["label"]].append(
                        dict(
                            source_id=image.stem,
                            source_sha256=digest,
                            image=str(image.resolve()),
                            split=split,
                            annotation=ann,
                        )
                    )
        for category in sorted(range(20), key=lambda k: (len(candidates[k]), k)):
            selected = []
            for row in sorted(
                candidates[category],
                key=lambda r: hashlib.sha256(
                    (r["source_sha256"] + str(r["annotation"]["index"])).encode()
                ).hexdigest(),
            ):
                if row["source_id"] in seen_ids or row["source_sha256"] in seen_hashes:
                    continue
                selected.append(row)
                seen_ids.add(row["source_id"])
                seen_hashes.add(row["source_sha256"])
                if len(selected) == quota:
                    break
            if len(selected) != quota:
                raise ValueError(f"Insufficient unique eligible sources for {split}/{category}")
            sources += selected
    if a.source_manifest:
        for item in json.loads(a.source_manifest.read_text()):
            row = dict(item)
            image = (
                a.images
                / row["split"]
                / (row["source_id"] + Path(row["image"].replace("\\", "/")).suffix)
            )
            if hashlib.sha256(image.read_bytes()).hexdigest() != row["source_sha256"]:
                raise ValueError("Frozen source image hash differs")
            if row["source_id"] in seen_ids or row["source_sha256"] in seen_hashes:
                raise ValueError("Duplicate frozen source")
            seen_ids.add(row["source_id"])
            seen_hashes.add(row["source_sha256"])
            row["image"] = str(image.resolve())
            sources.append(row)
    # Save identity and all choices before pixel generation or detector inference.
    (out / "source_manifest.json").write_text(json.dumps(sources, indent=2))
    lut = np.arange(256, dtype=np.float32) / 255
    lut = np.where(lut <= 0.04045, lut / 12.92, ((lut + 0.055) / 1.055) ** 2.4)

    def generate(source):
        box = np.array(source["annotation"]["box"])
        center = (box[:2] + box[2:]) / 2
        side = max(box[2:] - box[:2]) * 4
        # Fixed square context; black fill outside the original image is explicit.
        blob = Path(source["image"]).read_bytes()
        if hashlib.sha256(blob).hexdigest() != source["source_sha256"]:
            raise ValueError("Source changed after inventory")
        with Image.open(io.BytesIO(blob)) as image:
            image = image.convert("RGB")
            patch = image.transform(
                (256, 256),
                Image.Transform.AFFINE,
                (side / 256, 0, center[0] - side / 2, 0, side / 256, center[1] - side / 2),
                resample=Image.Resampling.BILINEAR,
            )
        initial_box = (box - np.tile(center, 2)) * 256 / side + 128
        rows = []
        frames = []
        for variant, profile in enumerate(plan["profiles"]):
            sequence = f"motion20_{source['source_id']}_v{variant}"
            folder = out / source["split"] / sequence
            folder.mkdir(parents=True)
            angle = (int(source["source_sha256"][:8], 16) % 180) * math.pi / 180
            direction = np.array([math.cos(angle), math.sin(angle)])
            perpendicular = np.array([-direction[1], direction[0]])

            def translation(t):
                t = t - 5.5
                return (
                    profile["speed"] * t * direction
                    + 0.5 * profile["acceleration"] * (t * t - 12) * perpendicular
                )

            def warp(t):
                dx, dy = translation(t)
                return patch.transform(
                    (256, 256),
                    Image.Transform.AFFINE,
                    (1, 0, -dx, 0, 1, -dy),
                    resample=Image.Resampling.BILINEAR,
                )

            for index in range(12):
                offsets = 0.8 * ((np.arange(9) + 0.5) / 9 - 0.5)
                linear = np.mean(
                    [lut[np.asarray(warp(index + offset))] for offset in offsets], axis=0
                )
                srgb = np.where(
                    linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055
                )
                blur = Image.fromarray(np.rint(srgb.clip(0, 1) * 255).astype(np.uint8))
                sharp = warp(index)
                b = initial_box + np.tile(translation(index), 2)
                if min(b[:2]) < 0 or max(b[2:]) > 256:
                    raise ValueError("Primary box leaves view")
                blur_path = folder / f"{index:03d}_frame.png"
                blur.save(blur_path)
                bp, sp = folder / f"{index:03d}_blur.png", folder / f"{index:03d}_sharp.png"
                crop_roi(blur, b)[0].save(bp)
                crop_roi(sharp, b)[0].save(sp)
                row = dict(
                    blur=bp.relative_to(out).as_posix(),
                    sharp=sp.relative_to(out).as_posix(),
                    source_id=source["source_id"],
                    source_sha256=source["source_sha256"],
                    group_id=source["source_id"],
                    sequence_id=sequence,
                    frame_index=index,
                    label=source["annotation"]["label"],
                    box=b.tolist(),
                    reliability=0,
                    domain="synthetic",
                    profile=variant,
                )
                rows.append(row)
                frames.append(
                    dict(
                        sequence_id=sequence,
                        source_id=source["source_id"],
                        frame_index=index,
                        image=blur_path.relative_to(out).as_posix(),
                        box=b.tolist(),
                        label=row["label"],
                        split=source["split"],
                        width=256,
                        height=256,
                    )
                )
        return rows, frames

    allrows = {s: [] for s in ["train", "val", "test"]}
    allframes = []
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for source, (rows, frames) in zip(sources, pool.map(generate, sources)):
            allrows[source["split"]] += rows
            allframes += frames
            print("GENERATED", source["split"], source["source_id"], flush=True)
    for split, rows in allrows.items():
        (out / (split + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in allframes))
    for x, y in [("train", "val"), ("train", "test"), ("val", "test")]:
        ensure_split_disjoint(out / (x + ".jsonl"), out / (y + ".jsonl"))
    (out / "summary.json").write_text(
        json.dumps(
            {
                s: dict(
                    sources=len({r["source_id"] for r in rows}),
                    sequences=len({r["sequence_id"] for r in rows}),
                    rois=len(rows),
                )
                for s, rows in allrows.items()
            },
            indent=2,
        )
    )
    print("COMPLETED", flush=True)


if __name__ == "__main__":
    main()
