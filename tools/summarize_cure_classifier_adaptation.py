"""Summarize paired classifier adaptation records without selecting on test scores."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    root = a.root
    results = json.loads((root / "results.json").read_text())
    table = []
    pairs = {}
    for split, methods in results.items():
        records = {
            m: [json.loads(s) for s in (root / f"{split}_{m}.jsonl").read_text().splitlines()]
            for m in methods
        }
        for method, domains in methods.items():
            for domain, metrics in domains.items():
                for arm in ["original", "sharp_control", "mixed_blur"]:
                    heads = (
                        ["original"] if arm == "original" else [f"{arm}_{s}" for s in [42, 43, 44]]
                    )
                    top1 = [metrics["recognition"][h]["top1"] * 100 for h in heads]
                    table.append(
                        dict(
                            split=split,
                            method=method,
                            domain=domain,
                            samples=metrics["samples"],
                            sources=metrics["sources"],
                            classifier=arm,
                            top1_mean=float(np.mean(top1)),
                            adaptation_seed_sd=(
                                float(np.std(top1, ddof=1)) if len(top1) > 1 else 0.0
                            ),
                        )
                    )
        # Source-cluster uncertainty, each adapted head compared with the same head on input.
        for domain in ["all", "real", "unreal"]:
            baseline = [r for r in records["input"] if domain == "all" or r["domain"] == domain]
            if not baseline:
                continue
            sources = sorted({r["source_id"] for r in baseline})
            draws = np.random.default_rng(42).integers(len(sources), size=(2000, len(sources)))
            for comparator in ["original", "sharp_control"]:
                groups = {s: [0, 0.0] for s in sources}
                for row in baseline:
                    label = row["label"]
                    preds = row["predictions"]
                    mixed = np.mean([preds[f"mixed_blur_{s}"] == label for s in [42, 43, 44]])
                    control = (
                        float(preds["original"] == label)
                        if comparator == "original"
                        else np.mean([preds[f"sharp_control_{s}"] == label for s in [42, 43, 44]])
                    )
                    groups[row["source_id"]][0] += 1
                    groups[row["source_id"]][1] += mixed - control
                values = np.array(list(groups.values()))
                sums = values[draws].sum(1)
                pairs["/".join([split, domain, "input_mixed_vs_" + comparator])] = dict(
                    delta_percentage_points=float(values[:, 1].sum() / values[:, 0].sum() * 100),
                    source_bootstrap95_percentage_points=np.percentile(
                        sums[:, 1] / sums[:, 0] * 100, [2.5, 97.5]
                    ).tolist(),
                    sources=len(sources),
                    scope="Mean correctness across three shared-initialization adaptation seeds; conditional on frozen selected heads",
                )
            for method in ["r0", "guided"]:
                rows = [r for r in records[method] if domain == "all" or r["domain"] == domain]
                for head in baseline[0]["predictions"]:
                    groups = {s: [0, 0] for s in sources}
                    for row, base in zip(rows, baseline, strict=True):
                        assert (row["source_id"], row["frame_index"], row["label"]) == (
                            base["source_id"],
                            base["frame_index"],
                            base["label"],
                        )
                        g = groups[row["source_id"]]
                        g[0] += 1
                        g[1] += int(row["predictions"][head] == row["label"]) - int(
                            base["predictions"][head] == base["label"]
                        )
                    values = np.array(list(groups.values()))
                    sums = values[draws].sum(1)
                    pairs["/".join([split, domain, method, head])] = dict(
                        delta_percentage_points=float(
                            values[:, 1].sum() / values[:, 0].sum() * 100
                        ),
                        source_bootstrap95_percentage_points=np.percentile(
                            sums[:, 1] / sums[:, 0] * 100, [2.5, 97.5]
                        ).tolist(),
                        sources=len(sources),
                    )
    with (root / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    (root / "paired_restoration_deltas.json").write_text(json.dumps(pairs, indent=2))
    print(
        json.dumps(
            [r for r in table if r["split"] != "validation" and r["domain"] in ["all", "real"]],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
