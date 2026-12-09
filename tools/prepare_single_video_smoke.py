"""Three-frame linear-light exposure proxy for a within-video restoration pilot.

At 10fps this is coarse temporal integration with possible ghosting, not a
verified physical exposure or a motion-kernel benchmark. No sign labels/KF GT.
"""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    import cv2
    import numpy as np
    from PIL import Image

    cap = cv2.VideoCapture(str(a.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.cvtColor(
                cv2.resize(frame, (640, 486), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
            )
            frames.append(frame)
    finally:
        cap.release()
    if len(frames) < 251:
        raise ValueError("Pilot needs at least 251 decoded frames")
    a.output.mkdir(parents=True, exist_ok=False)
    lut = np.arange(256, dtype=np.float32) / 255
    lut = np.where(lut <= 0.04045, lut / 12.92, ((lut + 0.055) / 1.055) ** 2.4)
    crops = [(64, 120), (256, 120), (448, 120), (256, 300)]
    for split, centers in [("train", range(10, 120, 5)), ("val", range(200, 250, 5))]:
        (a.output / split).mkdir()
        rows = []
        for index in centers:
            support = [index - 1, index, index + 1]
            linear = np.mean([lut[frames[i]] for i in support], axis=0)
            srgb = np.where(
                linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055
            )
            blur = np.rint(srgb.clip(0, 1) * 255).astype(np.uint8)
            for patch, (x, y) in enumerate(crops):
                prefix = f"{split}/{index:04d}_{patch}"
                bp, sp = prefix + "_blur.png", prefix + "_sharp.png"
                Image.fromarray(blur[y : y + 128, x : x + 128]).save(a.output / bp)
                Image.fromarray(frames[index][y : y + 128, x : x + 128]).save(a.output / sp)
                rows.append(
                    dict(
                        blur=bp,
                        sharp=sp,
                        label=-1,
                        reliability=0,
                        source_id=a.video.stem,
                        sequence_id=a.video.stem,
                        frame_index=index,
                        exposure_frames=support,
                        patch_xy=[x, y],
                        experiment_scope="single_video_smoke",
                    )
                )
        (a.output / f"{split}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
        )
    metadata = dict(
        source_file=a.video.name,
        sha256=hashlib.sha256(a.video.read_bytes()).hexdigest(),
        fps=fps,
        decoded_frames=len(frames),
        resize=[640, 486],
        patch_size=128,
        formation="linear-light average of frames t-1,t,t+1; reference is t",
        scope="Single-source full-scene patches, not independent sign/video evaluation",
        causal_note="Future frames are used only offline to form training pairs; model sees one blurred patch.",
        train_centers=list(range(10, 120, 5)),
        holdout_centers=list(range(200, 250, 5)),
        limitations=[
            "No traffic-sign annotations or recognition metrics",
            "No trained motion guidance",
            "10fps exposure proxy may contain ghosting",
            "Reference video is not certified blur-free",
        ],
    )
    (a.output / "protocol.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(
        "Prepared 88 training and 40 temporal-holdout patches; shared source explicitly retained."
    )


if __name__ == "__main__":
    main()
