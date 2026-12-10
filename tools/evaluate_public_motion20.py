"""Frozen20-class ROI evaluation; no manuscript scores or14-class assumptions."""

import hashlib, json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from kg_tsrdeblur.data import ROIDataset
from kg_tsrdeblur.classifier import load_classifier
from kg_tsrdeblur.utils import load_restorer
from kg_tsrdeblur.losses import psnr_per_image, ssim_per_image
from kg_tsrdeblur.evaluate import recognition_metrics


def aggregate(rows):
    result = {}
    for group in ["all", "profile0", "profile1"]:
        part = [r for r in rows if group == "all" or r["profile"] == int(group[-1])]
        if not part:
            continue
        cm = torch.zeros(20, 20, dtype=torch.int64)
        for r in part:
            cm[r["label"], r["prediction"]] += 1
        result[group] = dict(
            samples=len(part),
            sources=len({r["source_id"] for r in part}),
            sequences=len({r["sequence_id"] for r in part}),
            psnr_db=float(np.mean([r["psnr"] for r in part])),
            ssim=float(np.mean([r["ssim"] for r in part])),
            **recognition_metrics(cm)
        )
    return result


class Evaluator:
    def __init__(self, classifier):
        self.classifier = load_classifier(classifier, "cuda")

    @torch.no_grad()
    def measure(self, manifest, checkpoint=None, zero=False, fixed=False, zero_velocity=False):
        data = ROIDataset(manifest)
        model = load_restorer(checkpoint, "cuda")[0].eval() if checkpoint else None
        rows = []
        offset = 0
        for batch in DataLoader(data, batch_size=8):
            x, gt = batch["blur"].cuda(), batch["sharp"].cuda()
            descriptor = batch["descriptor"].cuda().clone()
            r = batch["reliability"].cuda()
            if zero:
                r = torch.zeros_like(r)
            if fixed:
                r = (r > 0).float()
            if zero_velocity:
                descriptor[:, 4:8] = 0
            if model:
                y, gate = model(x, descriptor, r, return_gate=True)
            else:
                y, gate = x, torch.zeros(len(x), 1, 1, 1, device=x.device)
            y = y.clamp(0, 1)
            probability = self.classifier(y).softmax(1)
            predictions = probability.argmax(1).tolist()
            ps = psnr_per_image(y, gt).tolist()
            ss = ssim_per_image(y, gt).tolist()
            for j in range(len(x)):
                item = data.records[offset + j]
                rows.append(
                    dict(
                        source_id=item["source_id"],
                        sequence_id=item["sequence_id"],
                        frame_index=item["frame_index"],
                        profile=item["profile"],
                        label=item["label"],
                        prediction=predictions[j],
                        psnr=ps[j],
                        ssim=ss[j],
                        correct_class_probability=float(probability[j, item["label"]]),
                        reliability=float(r[j]),
                        mean_gate=float(gate[j].mean()),
                    )
                )
            offset += len(x)
        del model
        torch.cuda.empty_cache()
        return aggregate(rows), rows


def cluster_deltas(rows, baseline):
    groups = {}
    for r, b in zip(rows, baseline, strict=True):
        if (r["source_id"], r["sequence_id"], r["frame_index"], r["label"], r["profile"]) != (
            b["source_id"],
            b["sequence_id"],
            b["frame_index"],
            b["label"],
            b["profile"],
        ):
            raise ValueError("Paired ROI identities differ")
        value = groups.setdefault(r["source_id"], np.zeros(3))
        value += np.array(
            [
                1,
                r["psnr"] - b["psnr"],
                int(r["prediction"] == r["label"]) - int(b["prediction"] == b["label"]),
            ]
        )
    array = np.asarray(list(groups.values()))
    rng = np.random.default_rng(42)
    sums = array[rng.integers(len(array), size=(2000, len(array)))].sum(1)
    return {
        k: dict(
            delta=float(array[:, i].sum() / array[:, 0].sum()),
            source_bootstrap95=np.percentile(sums[:, i] / sums[:, 0], [2.5, 97.5]).tolist(),
        )
        for k, i in [("psnr_db", 1), ("top1_fraction", 2)]
    }
