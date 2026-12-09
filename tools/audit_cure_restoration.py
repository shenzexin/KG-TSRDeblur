"""Paired restoration metrics and source-video cluster uncertainty for a frozen model."""

import argparse, json
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
from kg_tsrdeblur.utils import load_restorer
from kg_tsrdeblur.data import ROIDataset
from kg_tsrdeblur.losses import psnr_per_image, ssim_per_image


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    ds = ROIDataset(a.manifest)
    model, _ = load_restorer(a.checkpoint, "cuda")
    model.eval()
    records = []
    offset = 0
    with torch.no_grad():
        for b in DataLoader(ds, batch_size=8):
            x, gt = b["blur"].cuda(), b["sharp"].cuda()
            y = model(x, b["descriptor"].cuda(), b["reliability"].cuda()).clamp(0, 1)
            ps = [psnr_per_image(t, gt).cpu().tolist() for t in [x, y]]
            ss = [ssim_per_image(t, gt).cpu().tolist() for t in [x, y]]
            for i in range(len(x)):
                r = ds.records[offset + i]
                records.append(
                    dict(
                        source_id=r["source_id"],
                        domain=r["domain"],
                        frame_index=r["frame_index"],
                        blurred_psnr=ps[0][i],
                        restored_psnr=ps[1][i],
                        blurred_ssim=ss[0][i],
                        restored_ssim=ss[1][i],
                    )
                )
            offset += len(x)
    summary = {}
    for domain in ["real", "unreal"]:
        groups = {}
        for r in records:
            if r["domain"] != domain:
                continue
            v = groups.setdefault(r["source_id"], [0, 0.0, 0.0])
            v[0] += 1
            v[1] += r["restored_psnr"] - r["blurred_psnr"]
            v[2] += r["restored_ssim"] - r["blurred_ssim"]
        v = np.array(list(groups.values()))
        rng = np.random.default_rng(42)
        ix = rng.integers(len(v), size=(2000, len(v)))
        sums = v[ix].sum(1)
        summary[domain] = dict(
            sources=len(v),
            samples=int(v[:, 0].sum()),
            psnr_gain_db=float(v[:, 1].sum() / v[:, 0].sum()),
            psnr_gain_cluster_95_ci=np.percentile(sums[:, 1] / sums[:, 0], [2.5, 97.5]).tolist(),
            ssim_gain=float(v[:, 2].sum() / v[:, 0].sum()),
            ssim_gain_cluster_95_ci=np.percentile(sums[:, 2] / sums[:, 0], [2.5, 97.5]).tolist(),
            equal_source_mean_psnr_gain=float((v[:, 1] / v[:, 0]).mean()),
            groups=groups,
        )
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / "per_roi.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (a.output / "audit.json").write_text(
        json.dumps(
            dict(
                metrics=summary,
                repeats=2000,
                seed=42,
                scope="Frozen selected model, source-video cluster bootstrap; exploratory single training seed, sample uncertainty only",
            ),
            indent=2,
        )
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
