"""Fixed first ROI from each of three test sources per domain; no score-based selection."""

import argparse, json, runpy
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageDraw
from kg_tsrdeblur.utils import load_restorer
from kg_tsrdeblur.classifier import load_classifier
from kg_tsrdeblur.data import image_tensor
from kg_tsrdeblur.losses import psnr_per_image


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--pairs", type=Path, required=True)
    a = p.parse_args()
    root = a.root
    out = root / "deliverables"
    w = out / "weights"
    classifier = load_classifier(w / "classifier.pt", "cuda")
    classes = json.loads((w / "classes.json").read_text())
    models = {
        n: load_restorer(w / f, "cuda")[0].eval()
        for n, f in [
            ("R0", "restorer_r0.pt"),
            ("Recognition CE", "restorer_recognition.pt"),
            ("Guided", "restorer.pt"),
        ]
    }
    external = root / "external/restormer"
    restormer = runpy.run_path(str(external / "restormer_arch.py"))["Restormer"]().cuda()
    restormer.load_state_dict(
        torch.load(external / "motion_deblurring.pth", map_location="cpu", weights_only=True)[
            "params"
        ]
    )
    restormer.eval()
    rows = [json.loads(s) for s in (a.pairs / "test.jsonl").read_text().splitlines()]
    guided = [json.loads(s) for s in (root / "guidance/gap0/test.jsonl").read_text().splitlines()]
    prior = {(r["source_id"], Path(r["blur"]).name): r for r in guided}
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
    titles = ["Input", "R0", "CE (init retained)", "Guided", "Restormer transfer", "Reference"]
    canvas = Image.new("RGB", (960, 32 + len(chosen) * 172), "white")
    draw = ImageDraw.Draw(canvas)
    for i, title in enumerate(titles):
        draw.text((i * 160 + 3, 8), title, fill="black")
    for i, r in enumerate(chosen):
        x = image_tensor(Image.open(a.pairs / r["blur"]))[None].cuda()
        gt = image_tensor(Image.open(a.pairs / r["sharp"]))[None].cuda()
        g = prior[(r["source_id"], Path(r["blur"]).name)]
        desc = torch.tensor(g["descriptor"], device="cuda")[None]
        rel = torch.tensor([g["reliability"]], device="cuda")
        ys = [
            x,
            models["R0"](x).clamp(0, 1),
            models["Recognition CE"](x).clamp(0, 1),
            models["Guided"](x, desc, rel).clamp(0, 1),
            restormer(x).clamp(0, 1),
            gt,
        ]
        top = 32 + i * 172
        for j, y in enumerate(ys):
            img = Image.fromarray(
                (y[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
            )
            canvas.paste(img, (j * 160, top))
            score = psnr_per_image(y, gt).item()
            label = int(classifier(y).argmax(1))
            draw.text(
                (j * 160 + 3, top + 130), "Reference" if j == 5 else f"{score:.2f} dB", fill="black"
            )
            draw.text(
                (j * 160 + 3, top + 142),
                ("GT: " if j == 5 else "Pred: ") + classes[r["label"] if j == 5 else label],
                fill="black",
            )
        draw.text(
            (3, top + 157),
            f"{r['domain']} {r['source_id']} frame {r['frame_index']}, detector-derived r={g['reliability']:.3f}",
            fill="black",
        )
    canvas.save(out / "roi_preview.png")
    (out / "roi_preview_selection.json").write_text(json.dumps(chosen, indent=2))
    print("Preview saved")


if __name__ == "__main__":
    main()
