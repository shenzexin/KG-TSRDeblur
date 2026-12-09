"""Detector observation caching and matched guidance/no-guidance training."""

import argparse, json, subprocess, sys, time, os
from pathlib import Path
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--geometry-json", type=Path, required=True)
    p.add_argument("--initial", type=Path, required=True)
    a = p.parse_args()
    root = a.root

    def run(args, name):
        if (root / (name + ".done.json")).exists():
            return
        if "--output" in args:
            stage_path = Path(args[args.index("--output") + 1])
            if stage_path.exists() and any(stage_path.iterdir()):
                raise RuntimeError(
                    "Incomplete stage output exists; resume explicitly or use a fresh output: "
                    + str(stage_path)
                )
        print("START " + name, flush=True)
        with (root / (name + ".log")).open("w", encoding="utf-8") as f:
            subprocess.run(
                [sys.executable, *map(str, args)], stdout=f, stderr=subprocess.STDOUT, check=True
            )
        (root / (name + ".done.json")).write_text(
            json.dumps(dict(command=list(map(str, args)), completed=True))
        )
        print("DONE " + name, flush=True)

    for i in range(720):
        if (root / "PHASE1_DONE.json").exists():
            break
        time.sleep(5)
    if not (root / "PHASE1_DONE.json").exists():
        raise RuntimeError("Phase1 incomplete")
    run(
        [
            "-m",
            "tools.cache_cure_guidance",
            "--observations",
            root / "observations",
            "--pairs",
            a.data,
            "--geometry-json",
            a.geometry_json,
            "--detector",
            root / "detector/weights/best.pt",
            "--output",
            root / "guidance",
        ],
        "guidance_cache",
    )
    initial = torch.load(a.initial, map_location="cpu", weights_only=True)
    initial["inference_policy"] = {"zero_reliability": False}
    initial["scope"] = (
        "Shared initialization for learned causal guidance and matched zero-reliability control"
    )
    torch.save(initial, root / "guidable_initial.pt")
    original = root / "guidance/gap0"
    zero = root / "guidance/zero"
    zero.mkdir(exist_ok=True)
    for split in ["train", "val", "test"]:
        rows = [json.loads(x) for x in (original / (split + ".jsonl")).read_text().splitlines()]
        for row in rows:
            row["reliability"] = 0
            for key in ["blur", "sharp"]:
                row[key] = os.path.relpath((original / row[key]).resolve(), zero.resolve())
        (zero / (split + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in rows))
    for name, data in [("guided42", original), ("guidance_control42", zero)]:
        run(
            [
                "-m",
                "kg_tsrdeblur.train",
                "--manifest",
                data / "train.jsonl",
                "--val-manifest",
                data / "val.jsonl",
                "--device",
                "cuda",
                "--stage",
                "init",
                "--init-checkpoint",
                root / "guidable_initial.pt",
                "--steps",
                3000,
                "--batch-size",
                8,
                "--amp",
                "--learning-rate",
                0.0001,
                "--validate-every",
                500,
                "--seed",
                42,
                "--output",
                root / name,
            ],
            name,
        )
    (root / "PHASE2_DONE.json").write_text(json.dumps(dict(completed=True)))


if __name__ == "__main__":
    main()
