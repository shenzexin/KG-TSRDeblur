"""Deterministic first ROI from each of the first three test sources per domain."""

import argparse, json
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageDraw
from kg_tsrdeblur.utils import load_restorer
from kg_tsrdeblur.data import image_tensor
from kg_tsrdeblur.losses import psnr_per_image


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--initial", required=True)
    p.add_argument("--selected", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    models = [load_restorer(c, "cuda")[0].eval() for c in [a.initial, a.selected]]
    rows = [json.loads(s) for s in (a.data / "test.jsonl").read_text().splitlines()]
    chosen = []
    for domain in ["real", "unreal"]:
        seen = set()
        for r in rows:
            if r["domain"] != domain or r["source_id"] in seen:
                continue
            seen.add(r["source_id"])
            chosen.append(r)
            if len(seen) == 3:
                break
    canvas = Image.new("RGB", (640, 32 + len(chosen) * 164), "white")
    draw = ImageDraw.Draw(canvas)
    for j, t in enumerate(
        ["Blurred", "Static initialization", "Video fine-tuned", "Reference proxy"]
    ):
        draw.text((j * 160 + 4, 8), t, fill="black")
    with torch.no_grad():
        for i, r in enumerate(chosen):
            x = image_tensor(Image.open(a.data / r["blur"]))[None].cuda()
            gt = image_tensor(Image.open(a.data / r["sharp"]))[None].cuda()
            ys = [x, *[m(x).clamp(0, 1) for m in models], gt]
            top = 32 + i * 164
            for j, y in enumerate(ys):
                im = Image.fromarray(
                    (y[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
                )
                canvas.paste(im, (j * 160, top))
                score = psnr_per_image(y, gt).item()
                draw.text(
                    (j * 160 + 3, top + 130),
                    ("Reference" if j == 3 else f"{score:.2f} dB"),
                    fill="black",
                )
            draw.text(
                (3, top + 145),
                f"{r['domain']} {r['source_id']} frame {r['frame_index']} class {r['label']}",
                fill="black",
            )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(a.output)
    (a.output.with_suffix(".json")).write_text(json.dumps(chosen, indent=2))


if __name__ == "__main__":
    main()
