"""Full-frame degraded observations and source-disjoint 14-class detector data."""

import argparse, collections, json, hashlib, os
from pathlib import Path
import cv2, numpy as np
from PIL import Image
from tools.import_cure_annotations import convert, CLASSES


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video-root", type=Path, required=True)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    source_split = {}
    for split in ["train", "val", "test"]:
        for r in map(json.loads, (a.pairs / (split + ".jsonl")).read_text().splitlines()):
            if r["source_id"] in source_split and source_split[r["source_id"]] != split:
                raise ValueError("Source overlap")
            source_split[r["source_id"]] = split
    lists = {s: [] for s in ["train", "val", "test"]}
    lut = np.arange(256, dtype=np.float32) / 255
    lut = np.where(lut <= 0.04045, lut / 12.92, ((lut + 0.055) / 1.055) ** 2.4)
    inventory = []
    for base, split in sorted(source_split.items()):
        video = a.video_root / (base + "_00_00_00.mp4")
        cap = cv2.VideoCapture(str(video))
        w, h = int(cap.get(3)), int(cap.get(4))
        ann = convert(
            (a.video_root / (base + ".txt")).read_text(encoding="utf-8-sig"),
            video.stem,
            h,
            "top-left",
        )
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(
                cv2.cvtColor(
                    cv2.resize(f, (640, 486), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
                )
            )
        cap.release()
        if len(frames) != 300:
            raise ValueError("Incomplete video " + base)
        imdir = a.output / "images" / base
        ldir = a.output / "labels" / base
        imdir.mkdir(parents=True)
        ldir.mkdir(parents=True)
        for index in range(300):
            linear = np.mean(
                [lut[frames[j]] for j in [max(0, index - 1), index, min(299, index + 1)]], axis=0
            )
            srgb = np.where(
                linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055
            )
            image = np.rint(srgb.clip(0, 1) * 255).astype(np.uint8)
            ip = imdir / f"{index:03d}.jpg"
            Image.fromarray(image).save(ip, quality=95)
            labels = []
            for ob in ann[index]["annotations"]:
                x1, y1, x2, y2 = ob["box"]
                x1, x2 = np.clip([x1, x2], 0, w)
                y1, y2 = np.clip([y1, y2], 0, h)
                if x2 <= x1 or y2 <= y1:
                    continue
                labels.append(
                    f"{ob['label']} {(x1+x2)/(2*w):.8f} {(y1+y2)/(2*h):.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}"
                )
            (ldir / f"{index:03d}.txt").write_text("\n".join(labels) + "\n")
            if index % 10 == 0:
                lists[split].append(str(ip.resolve()))
        inventory.append(
            dict(
                source_id=base,
                split=split,
                frames=300,
                source_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
            )
        )
        print(base, split, flush=True)
    for split, paths in lists.items():
        (a.output / (split + ".txt")).write_text("\n".join(paths) + "\n")
    (a.output / "dataset.yaml").write_text(
        json.dumps(
            dict(
                path=str(a.output.resolve()),
                train="train.txt",
                val="val.txt",
                test="test.txt",
                names=CLASSES,
            ),
            indent=2,
        )
    )
    (a.output / "inventory.json").write_text(json.dumps(inventory, indent=2))
    (a.output / "protocol.json").write_text(
        json.dumps(
            dict(
                formation="resize full frames to 640x486, linear average t-1,t,t+1, clamped boundary indices, JPEG95; only degraded images enter detector/tracker",
                detector_sampling="every 10th frame; annotations supervise detector training only",
                source_split=source_split,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
