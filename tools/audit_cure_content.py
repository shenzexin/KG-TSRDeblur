"""Validation-only exploratory follow-up; fresh output directory required."""

import argparse
import json, math
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
from kg_tsrdeblur.data import ROIDataset
from kg_tsrdeblur.utils import load_restorer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--geometry-json", type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    ds = ROIDataset(root / "guidance/gap0/val.jsonl")
    geom = {
        r.get("name", r.get("video"))[:5]: (r["width"], r["height"])
        for r in json.loads(a.geometry_json.read_text())
    }
    models = {
        n: load_restorer(root / "deliverables/weights" / f, "cuda")[0].eval()
        for n, f in [("r0", "restorer_r0.pt"), ("guided", "restorer.pt")]
    }
    rows = []
    offset = 0
    with torch.no_grad():
        for b in DataLoader(ds, batch_size=16):
            x = b["blur"].cuda()
            gt = b["sharp"].cuda()
            ys = {
                "input": x,
                **{
                    n: m(x, b["descriptor"].cuda(), b["reliability"].cuda()).clamp(0, 1)
                    for n, m in models.items()
                },
            }
            for i in range(len(x)):
                rec = ds.records[offset + i]
                w, h = geom[rec["source_id"]]
                x1, y1, x2, y2 = rec["box"]
                dx = (x2 - x1) * 0.05
                dy = (y2 - y1) * 0.05
                bw = min(w, math.ceil(x2 + dx)) - max(0, math.floor(x1 - dx))
                bh = min(h, math.ceil(y2 + dy)) - max(0, math.floor(y1 - dy))
                scale = 128 / max(bw, bh)
                nw = max(1, round(bw * scale))
                nh = max(1, round(bh * scale))
                left = (128 - nw) // 2
                top = (128 - nh) // 2
                # The exact preparation padding must be zero in the stored reference.
                mask = torch.zeros(128, 128, device="cuda", dtype=torch.bool)
                mask[top : top + nh, left : left + nw] = True
                assert not gt[i][:, ~mask].count_nonzero()
                row = dict(
                    source_id=rec["source_id"],
                    frame_index=rec["frame_index"],
                    domain=rec["domain"],
                    content_fraction=nw * nh / (128 * 128),
                )
                for n, y in ys.items():
                    mse = (y[i] - gt[i]).square()
                    row[n + "_content_psnr"] = float(
                        -10 * torch.log10(mse[:, mask].mean().clamp_min(1e-12))
                    )
                    row[n + "_full_psnr"] = float(-10 * torch.log10(mse.mean().clamp_min(1e-12)))
                rows.append(row)
            offset += len(x)
    summary = {}
    for d in ["real", "unreal"]:
        part = [r for r in rows if r["domain"] == d]
        summary[d] = {
            "samples": len(part),
            "mean_content_fraction": float(np.mean([r["content_fraction"] for r in part])),
        }
        for n in ["input", "r0", "guided"]:
            for kind in ["content", "full"]:
                summary[d][n + "_" + kind + "_psnr"] = float(
                    np.mean([r[n + "_" + kind + "_psnr"] for r in part])
                )
    (out / "content_metric_audit.json").write_text(
        json.dumps(
            dict(
                scope="Validation-only padding audit; exact crop-derived rectangular content masks; reference padding explicitly verified zero; not manuscript metric",
                metrics=summary,
            ),
            indent=2,
        )
    )
    (out / "content_metric_rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
