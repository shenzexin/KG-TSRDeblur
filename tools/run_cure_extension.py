"""Fixed-budget non-guided extension stages; logs retain unsuccessful outcomes."""

import argparse, json, sys, subprocess, time
from pathlib import Path
import torch
from kg_tsrdeblur.model import KGTSRDeblur, ModelConfig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--initial", type=Path, required=True)
    p.add_argument("--roi-initial", type=Path, required=True)
    p.add_argument("--coco-initial", type=Path, required=True)
    a = p.parse_args()
    root = a.root
    root.mkdir(parents=True, exist_ok=True)
    data = a.data
    initial = a.initial
    common = [
        "--manifest",
        data / "train.jsonl",
        "--val-manifest",
        data / "val.jsonl",
        "--device",
        "cuda",
    ]

    def run(args, name):
        marker = root / (name + ".done.json")
        if marker.exists():
            return
        if "--output" in args:
            stage_path = Path(args[args.index("--output") + 1])
            if stage_path.exists() and any(stage_path.iterdir()):
                raise RuntimeError(
                    "Incomplete stage output exists; resume explicitly or use a fresh output: "
                    + str(stage_path)
                )
        print("START " + name, flush=True)
        with (root / (name + ".log")).open("w", encoding="utf-8") as log:
            subprocess.run(
                [sys.executable, *map(str, args)], stdout=log, stderr=subprocess.STDOUT, check=True
            )
        marker.write_text(json.dumps(dict(command=list(map(str, args)), completed=True)))
        print("DONE " + name, flush=True)

    for seed in [42, 43, 44]:
        run(
            [
                "-m",
                "kg_tsrdeblur.train_classifier",
                *common,
                "--classes",
                14,
                "--epochs",
                20,
                "--batch-size",
                64,
                "--seed",
                seed,
                "--output",
                root / f"classifier{seed}",
            ],
            f"classifier{seed}",
        )
    for seed in [43, 44]:
        run(
            [
                "-m",
                "kg_tsrdeblur.train",
                *common,
                "--stage",
                "init",
                "--init-checkpoint",
                initial,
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
                seed,
                "--output",
                root / f"restoration{seed}",
            ],
            f"restoration{seed}",
        )
    ckpt = torch.load(initial, map_location="cpu", weights_only=True)
    cfg = ModelConfig(**dict(ckpt["model_config"], spatial_only=True))
    model = KGTSRDeblur(cfg)
    state = {
        k: v
        for k, v in ckpt["model"].items()
        if not k.startswith(("refine.spectral.", "refine.fusion."))
    }
    model.load_state_dict(state)
    spatial = dict(
        kind="restorer",
        model=model.state_dict(),
        model_config=dict(ckpt["model_config"], spatial_only=True),
        inference_policy={"zero_reliability": True},
        scope="shared static initialization with spectral branch removed",
    )
    torch.save(spatial, root / "spatial_initial.pt")
    run(
        [
            "-m",
            "kg_tsrdeblur.train",
            *common,
            "--stage",
            "init",
            "--init-checkpoint",
            root / "spatial_initial.pt",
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
            root / "spatial42",
        ],
        "spatial42",
    )
    for name, use_ce in [("recognition_ce", True), ("recognition_control", False)]:
        args = [
            "-m",
            "kg_tsrdeblur.train",
            *common,
            "--stage",
            "joint",
            "--init-checkpoint",
            a.roi_initial,
            "--steps",
            1500,
            "--batch-size",
            8,
            "--amp",
            "--learning-rate",
            0.00005,
            "--validate-every",
            500,
            "--save-validation-checkpoints",
            "--seed",
            42,
            "--output",
            root / name,
        ]
        args += (
            ["--classifier", root / "classifier42/best.pt", "--clamp-recognition-input"]
            if use_ce
            else ["--no-recognition-loss"]
        )
        run(args, name)
    for i in range(120):
        if (root / "observations/inventory.json").exists():
            break
        time.sleep(5)
    if not (root / "observations/inventory.json").exists():
        raise RuntimeError("Observation preparation incomplete")
    run(
        [
            "-m",
            "tools.train_cure_detector",
            "--data",
            root / "observations/dataset.yaml",
            "--initial",
            a.coco_initial,
            "--output",
            root / "detector",
        ],
        "detector",
    )
    (root / "PHASE1_DONE.json").write_text(json.dumps(dict(completed=True)))


if __name__ == "__main__":
    main()
