"""Validation-only exploratory follow-up; fresh output directory required."""

import argparse
import copy, json, subprocess, sys, hashlib
from pathlib import Path
from tools.evaluate_cure_extension import Evaluator


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    plan = {
        "scope": "Validation-only exploratory identity-preservation pilot; no test evaluation",
        "arms": ["zero_blur", "zero_identity", "guided_identity"],
        "steps_per_arm": 500,
        "seed": 42,
        "lr": 0.0001,
        "batch_size": 8,
        "validation_every": 250,
        "identity_fraction": 0.5,
        "initial": "shared guidable_initial.pt",
        "selection": "retain input unless both domains PSNR >= input-0.1dB and primary Top1 >= input; eligible candidates ranked by mean domain Top1, then mean domain PSNR; validation only",
        "limitation": "Identity arms receive half as many degraded examples at fixed optimizer budget; not equal degraded-data exposure; single seed pilot",
    }
    (out / "plan.json").write_text(json.dumps(plan, indent=2))
    for arm in plan["arms"]:
        folder = out / arm
        folder.mkdir(exist_ok=True)
        for split in ["train", "val"]:
            base = root / "guidance/gap0"
            rows = [json.loads(s) for s in (base / (split + ".jsonl")).read_text().splitlines()]
            for r in rows:
                for k in ["blur", "sharp"]:
                    r[k] = str((base / r[k]).resolve())
                if arm.startswith("zero"):
                    r["reliability"] = 0.0
                    r["descriptor"] = [0.0] * 16
            if split == "train":
                extra = copy.deepcopy(rows)
                if "identity" in arm:
                    for r in extra:
                        r.update(blur=r["sharp"], reliability=0.0, descriptor=[0.0] * 16)
                rows += extra
            (folder / (split + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in rows))
        training = folder / "training"
        if training.exists():
            raise RuntimeError("Refuse to mix training runs")
        args = [
            sys.executable,
            "-m",
            "kg_tsrdeblur.train",
            "--manifest",
            str(folder / "train.jsonl"),
            "--val-manifest",
            str(folder / "val.jsonl"),
            "--init-checkpoint",
            str(root / "guidable_initial.pt"),
            "--stage",
            "init",
            "--steps",
            "500",
            "--batch-size",
            "8",
            "--amp",
            "--learning-rate",
            "0.0001",
            "--validate-every",
            "250",
            "--save-validation-checkpoints",
            "--seed",
            "42",
            "--device",
            "cuda",
            "--output",
            str(training),
        ]
        print("START", arm, flush=True)
        with (folder / "training.log").open("w") as f:
            subprocess.run(args, stdout=f, stderr=subprocess.STDOUT, check=True)
        print("DONE", arm, flush=True)
    ev = Evaluator(root)
    reports = {}
    manifest = root / "guidance/gap0/val.jsonl"
    baseline, _ = ev.measure(manifest, all_classifiers=True)
    reports["input"] = baseline
    for arm in plan["arms"]:
        reports[arm] = {}
        for step in [250, 500]:
            p = out / arm / "training" / f"validation_{step:06d}.pt"
            m, rows = ev.measure(
                manifest, checkpoint=p, force_zero=arm.startswith("zero"), all_classifiers=True
            )
            reports[arm][str(step)] = m
            (out / f"{arm}_{step}_validation.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows)
            )
            (out / "validation_results.json").write_text(json.dumps(reports, indent=2))
            print("MEASURED", arm, step, flush=True)
    selected = {}
    for arm in plan["arms"]:
        eligible = []
        for step, m in reports[arm].items():
            if all(
                m[d]["psnr_db"] >= baseline[d]["psnr_db"] - 0.1
                and m[d]["recognition"]["42"]["top1"] >= baseline[d]["recognition"]["42"]["top1"]
                for d in ["real", "unreal"]
            ):
                eligible.append(step)
        if eligible:
            best = max(
                eligible,
                key=lambda s: (
                    sum(
                        reports[arm][s][d]["recognition"]["42"]["top1"] for d in ["real", "unreal"]
                    ),
                    sum(reports[arm][s][d]["psnr_db"] for d in ["real", "unreal"]),
                ),
            )
        else:
            best = "input"
        selected[arm] = {"eligible_steps": eligible, "selected": best}
    (out / "selection.json").write_text(json.dumps(selected, indent=2))
    (out / "COMPLETED.json").write_text(json.dumps({"completed": True, "test_read": False}))
    print("SELECTION", json.dumps(selected), flush=True)


if __name__ == "__main__":
    main()
