"""Summarize all validation candidates, AMP budgets and frozen test outcomes."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from tools.evaluate_cure_extension import aggregate


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--uniform", type=Path, required=True)
    p.add_argument("--balanced", type=Path, required=True)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    train = [json.loads(s) for s in (a.pairs / "train.jsonl").read_text().splitlines()]
    validation = []
    test = []
    budget = []
    deltas = {}
    for phase, root in [("uniform", a.uniform), ("balanced", a.balanced)]:
        selections = json.loads((root / "SELECTION_FROZEN.json").read_text())
        candidates = json.loads((root / "validation_candidates.json").read_text())
        for arm, rows in candidates.items():
            for row in rows:
                for domain, m in row["metrics"].items():
                    validation.append(
                        dict(
                            sampling=phase,
                            arm=arm,
                            step=row["step"],
                            eligible=row["eligible"],
                            selected=selections[arm]["step"] == row["step"],
                            domain=domain,
                            samples=m["samples"],
                            sources=m["sources"],
                            psnr_db=m["psnr_db"],
                            ssim=m["ssim"],
                            **{
                                f"top1_seed{s}_percent": m["recognition"][str(s)]["top1"] * 100
                                for s in [42, 43, 44]
                            },
                        )
                    )
            checkpoint = torch.load(root / arm / "latest.pt", map_location="cpu", weights_only=True)
            sampler = checkpoint["runtime_state"]["sampler"]
            counts = Counter(train[int(i)]["domain"] for i in sampler["order"][: sampler["cursor"]])
            budget.append(
                dict(
                    sampling=phase,
                    arm=arm,
                    attempted_iterations=checkpoint["step"],
                    successful_updates=checkpoint["scheduler"]["last_epoch"],
                    amp_skipped_updates=checkpoint["step"] - checkpoint["scheduler"]["last_epoch"],
                    attempted_real_examples=counts["real"],
                    attempted_virtual_examples=counts["unreal"],
                    selected_step=selections[arm]["step"],
                )
            )
        result = json.loads((root / "results.json").read_text())
        records = {
            split: {
                method: [
                    json.loads(s)
                    for s in (root / f"{split}_{method}.jsonl").read_text().splitlines()
                ]
                for method in methods
            }
            for split, methods in result.items()
        }
        records["full_official_test"] = {
            method: records["previously_inspected"][method] + records["reserved_01_04"][method]
            for method in result["previously_inspected"]
        }
        result["full_official_test"] = {
            method: aggregate(rows) for method, rows in records["full_official_test"].items()
        }
        for split, methods in result.items():
            for method, domains in methods.items():
                for domain, m in domains.items():
                    test.append(
                        dict(
                            sampling=phase,
                            split=split,
                            method=method,
                            domain=domain,
                            samples=m["samples"],
                            sources=m["sources"],
                            psnr_db=m["psnr_db"],
                            ssim=m["ssim"],
                            **{
                                f"top1_seed{s}_percent": m["recognition"][str(s)]["top1"] * 100
                                for s in [42, 43, 44]
                            },
                        )
                    )
            # Old R0 remains a frozen reference. Never choose a new default on test.
            base = records[split]["input"]
            reference = records[split]["old_r0"]
            for domain in ["real", "unreal"]:
                groups = {}
                for row, b in zip(reference, base, strict=True):
                    assert (row["source_id"], row["frame_index"], row["label"]) == (
                        b["source_id"],
                        b["frame_index"],
                        b["label"],
                    )
                    if row["domain"] != domain:
                        continue
                    group = groups.setdefault(row["source_id"], np.zeros(3))
                    group += np.array(
                        [
                            1,
                            row["psnr"] - b["psnr"],
                            int(row["predictions"]["42"] == row["label"])
                            - int(b["predictions"]["42"] == b["label"]),
                        ]
                    )
                if not groups:
                    continue
                array = np.array(list(groups.values()))
                data = dict(
                    sources=len(array),
                    psnr_delta=float(array[:, 1].sum() / array[:, 0].sum()),
                    top1_delta_percentage_points=float(array[:, 2].sum() / array[:, 0].sum() * 100),
                )
                if len(array) > 1:
                    sums = array[
                        np.random.default_rng(42).integers(len(array), size=(2000, len(array)))
                    ].sum(1)
                    data.update(
                        psnr_source_bootstrap95=np.percentile(
                            sums[:, 1] / sums[:, 0], [2.5, 97.5]
                        ).tolist(),
                        top1_source_bootstrap95_percentage_points=np.percentile(
                            sums[:, 2] / sums[:, 0] * 100, [2.5, 97.5]
                        ).tolist(),
                    )
                else:
                    data["uncertainty"] = "One source: no source-bootstrap interval reported"
                deltas["/".join([phase, split, domain])] = data
    write_csv(a.output / "validation_candidates.csv", validation)
    write_csv(a.output / "test_results.csv", test)
    write_csv(a.output / "training_budget.csv", budget)
    (a.output / "old_r0_paired_deltas.json").write_text(json.dumps(deltas, indent=2))
    summary = dict(
        training_runs=len(budget),
        attempted_iterations=sum(r["attempted_iterations"] for r in budget),
        successful_updates=sum(r["successful_updates"] for r in budget),
        identity_fallback_runs=sum(r["selected_step"] == 0 for r in budget),
        new_source="01_04,29 ROIs; single-source evidence only",
        primary_classifier=42,
        default_weights_replaced=False,
    )
    (a.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(
        json.dumps(
            [
                r
                for r in test
                if r["sampling"] == "uniform"
                and r["method"] in ["input", "old_r0"]
                and r["domain"] == "real"
            ],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
