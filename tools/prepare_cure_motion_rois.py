"""Prepare GT sign ROIs with three-frame exposure proxies, partitioned by source video."""

import argparse, json, hashlib, collections, subprocess, sys, os
from pathlib import Path
import cv2, numpy as np
from PIL import Image
from tools.import_cure_annotations import convert, REAL_TEST, UNREAL_TEST, CLASSES
from kg_tsrdeblur.data import crop_roi
from kg_tsrdeblur.utils import ensure_split_disjoint


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--source-ids",
        nargs="+",
        help="Optional explicit source-ID subset, e.g. 02_41; record the subset in protocol",
    )
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    # Fixed before model fitting; official test sources are never validation candidates.
    val = {1: {2, 10, 17, 30, 42}, 2: {3, 8, 15, 23, 35}}
    protocol = dict(
        scope="GT traffic-sign ROI restoration; synthetic exposure proxy; no detector or learned motion guidance",
        coordinates="top-left, verified by overlay",
        formation="Crop same center-frame GT box from t-1,t,t+1 with 10% expansion; letterbox each to 128; average in linear light; target center frame",
        stride=5,
        minimum_box_side=8,
        validation_sources={str(k): sorted(v) for k, v in val.items()},
        budget_steps=3000,
        validation_every=500,
        selection="highest validation PSNR, test evaluated only after selection",
        initialization="existing static-data reconstruction.pt, not the single-video pilot",
        limitations=[
            "10fps integration is a coarse exposure proxy with possible ghosting",
            "No certified blur-free reference",
            "GT ROI, not end-to-end detection",
            "Reliability zero; motion/KF benefit not established",
            "Single seed exploratory run",
        ],
    )
    protocol["requested_source_ids"] = sorted(a.source_ids) if a.source_ids else None
    (a.output / "protocol.json").write_text(json.dumps(protocol, indent=2))
    handles = {
        s: (a.output / (s + ".jsonl")).open("w", encoding="utf-8") for s in ["train", "val", "test"]
    }
    inventory = []
    audits = []
    lut = np.arange(256, dtype=np.float32) / 255
    lut = np.where(lut <= 0.04045, lut / 12.92, ((lut + 0.055) / 1.055) ** 2.4)
    try:
        for video in sorted(a.input.glob("0[12]_??_00_00_00.mp4")):
            base = video.stem[:5]
            if a.source_ids and base not in a.source_ids:
                continue
            kind, num = map(int, base.split("_"))
            label = a.input / (base + ".txt")
            if not label.exists():
                continue
            code = "import cv2,sys;c=cv2.VideoCapture(sys.argv[1]);n=0\nwhile True:\n ok,f=c.read()\n if not ok:break\n n+=1\nc.release();print(n)"
            env = os.environ.copy()
            env["OPENCV_FFMPEG_THREADS"] = "1"
            check = subprocess.run(
                [sys.executable, "-c", code, str(video)], capture_output=True, env=env
            )
            audit = dict(
                video=video.name,
                frames=int(check.stdout.strip() or 0),
                stderr=check.stderr.decode(errors="replace"),
                returncode=check.returncode,
                sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
            )
            audits.append(audit)
            if audit["returncode"] or audit["frames"] != 300 or audit["stderr"]:
                print("INTEGRITY EXCLUSION " + json.dumps(audit), flush=True)
                continue
            split = (
                "test"
                if num in (REAL_TEST if kind == 1 else UNREAL_TEST)
                else ("val" if num in val[kind] else "train")
            )
            cap = cv2.VideoCapture(str(video))
            height = int(cap.get(4))
            width = int(cap.get(3))
            fps = cap.get(5)
            anns = convert(label.read_text(encoding="utf-8-sig"), video.stem, height, "top-left")
            (a.output / split / base).mkdir(parents=True)
            window = collections.deque(maxlen=3)
            decoded = 0
            count = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                window.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                decoded += 1
                if len(window) < 3:
                    continue
                center = decoded - 2
                if center % 5 or center >= len(anns):
                    continue
                for j, ann in enumerate(anns[center]["annotations"]):
                    box = ann["box"]
                    if min(box[2] - box[0], box[3] - box[1]) < 8:
                        continue
                    patches = [np.asarray(crop_roi(im, box)[0]) for im in window]
                    linear = np.mean([lut[patch] for patch in patches], axis=0)
                    srgb = np.where(
                        linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055
                    )
                    prefix = f"{split}/{base}/{center:03d}_{j:02d}"
                    bp, sp = prefix + "_blur.png", prefix + "_sharp.png"
                    Image.fromarray(np.rint(srgb.clip(0, 1) * 255).astype(np.uint8)).save(
                        a.output / bp
                    )
                    Image.fromarray(patches[1]).save(a.output / sp)
                    row = dict(
                        blur=bp,
                        sharp=sp,
                        label=ann["label"],
                        reliability=0,
                        source_id=base,
                        group_id=base,
                        sequence_id=video.stem,
                        frame_index=center,
                        exposure_frames=[center - 1, center, center + 1],
                        box=box,
                        domain="real" if kind == 1 else "unreal",
                    )
                    handles[split].write(json.dumps(row) + "\n")
                    count += 1
            cap.release()
            if decoded != 300:
                raise ValueError(f"{video.name}: decoded {decoded}, expected 300")
            inventory.append(
                dict(
                    video=video.name,
                    sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
                    annotations_sha256=hashlib.sha256(label.read_bytes()).hexdigest(),
                    split=split,
                    frames=decoded,
                    fps=fps,
                    samples=count,
                    width=width,
                    height=height,
                )
            )
            # A completed source must have durable rows before being announced.
            for handle in handles.values():
                handle.flush()
            (a.output / "inventory.json").write_text(json.dumps(inventory, indent=2))
            print(json.dumps(inventory[-1]), flush=True)
    finally:
        for f in handles.values():
            f.close()
    for left, right in [("train", "val"), ("train", "test"), ("val", "test")]:
        ensure_split_disjoint(a.output / (left + ".jsonl"), a.output / (right + ".jsonl"))
    (a.output / "inventory.json").write_text(json.dumps(inventory, indent=2))
    (a.output / "decode_audit.json").write_text(json.dumps(audits, indent=2))
    protocol["decode_policy"] = (
        "Separate-process single-thread full decode; exclude stderr warnings or non-300 frame count before fitting"
    )
    protocol["integrity_exclusions"] = [
        r["video"] for r in audits if r["stderr"] or r["returncode"] or r["frames"] != 300
    ]
    (a.output / "protocol.json").write_text(json.dumps(protocol, indent=2))
    (a.output / "classes.json").write_text(json.dumps(CLASSES, indent=2))
    print(
        "COUNTS",
        json.dumps({s: sum(r["samples"] for r in inventory if r["split"] == s) for s in handles}),
        flush=True,
    )


if __name__ == "__main__":
    main()
