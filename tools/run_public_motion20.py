"""Matched zero/native-guidance training on the fully specified public reconstruction."""

import argparse, hashlib, json, subprocess, sys
from pathlib import Path
import torch
from kg_tsrdeblur.utils import load_restorer, ensure_split_disjoint
from tools.evaluate_public_motion20 import Evaluator, cluster_deltas


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_fingerprint(path):
    rows = [
        {k: v for k, v in row.items() if k != "image"} for row in json.loads(Path(path).read_text())
    ]
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--fit-priors", type=Path)
    p.add_argument("--test-priors", type=Path)
    p.add_argument("--initial", type=Path, required=True)
    p.add_argument("--classifier", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--evaluate-only", action="store_true")
    a = p.parse_args()
    if not a.evaluate_only and a.fit_priors is None:
        p.error("Training requires --fit-priors; evaluation-only does not use fitting priors")
    out = a.output.resolve()
    for x, y in [("train", "val"), ("train", "test"), ("val", "test")]:
        ensure_split_disjoint(a.data / (x + ".jsonl"), a.data / (y + ".jsonl"))
    if not a.evaluate_only:
        out.mkdir(parents=True, exist_ok=False)
        plan = dict(
            scope="New public reconstruction: controlled synthetic20-class ROI sequences; not recovered9.1M/private-video experiment",
            seeds=[42, 43, 44],
            primary_seed=42,
            arms=["zero", "guided"],
            steps=800,
            batch=8,
            lr=0.0001,
            validation_steps=[0, 400, 800],
            loss="Both arms L1+0.1SSIM+0.01complexFFT+0.1CE; same frozen20-class sharp classifier",
            initialization="Same published static reconstruction backbone; final motion-correction projection zero-initialized in both arms; RGB head unchanged",
            selection="Validation Top1, then PSNR, earliest tie; initialization included",
            classifier_sha256=sha(a.classifier),
            initial_sha256=sha(a.initial),
            source_manifest_sha256=sha(a.data / "source_manifest.json"),
            classes_sha256=sha(a.data / "classes.csv"),
            fit_prior_protocol=json.loads((a.fit_priors / "protocol.json").read_text()),
            test_status="Source-image test partition was inspected in earlier static experiments; new motion protocol frozen before any test inference; exploratory, not untouched-source confirmation",
            success_rule="A stable recognition gain requires positive guided-minus-trained-zero Top1 in all three seeds and a positive primary-seed42 paired source-bootstrap95 lower bound. Motion-use support additionally requires positive same-guided-checkpoint native-minus-zero effect. Reliability-outage controls are reported separately, never used to choose the model.",
            limitations=[
                "Shared pretraining, not three independent complete training runs",
                "Original JPEGs are reference proxies",
                "GT primary ROIs; not whole-road detection performance",
                "No original captured private data or original20-class mapping is claimed",
            ],
        )
        plan["source_content_sha256"] = source_fingerprint(a.data / "source_manifest.json")
        plan["success_rule"] = (
            "Stable recognition: all three guided-minus-trained-zero Top1 deltas positive, primary42 paired source-bootstrap95 lower>0. Motion use: all three same-guided-checkpoint native-minus-zero deltas positive, primary42 lower>0. Gap/fixed/no-velocity controls are secondary; no test selection."
        )
        plan["controls"] = (
            "Zero-trained and guided all3 seeds at gaps0/3/5; same-weight zero all3 at gap0 and primary42 at gaps3/5; fixed reliability primary42 all gaps; zero velocity primary42 gap0"
        )
        (out / "plan.json").write_text(json.dumps(plan, indent=2))
        model, checkpoint = load_restorer(a.initial, "cpu")
        torch.nn.init.zeros_(model.motion.correction[-1].weight)
        torch.nn.init.zeros_(model.motion.correction[-1].bias)
        torch.save(
            dict(
                kind="restorer",
                model=model.state_dict(),
                model_config=checkpoint["model_config"],
                provenance=plan["initialization"],
            ),
            out / "shared_initial.pt",
        )
        manifests = {}
        for arm in plan["arms"]:
            folder = out / (arm + "_data")
            folder.mkdir()
            manifests[arm] = folder
            for split in ["train", "val"]:
                root = a.fit_priors / "gap0"
                rows = [json.loads(s) for s in (root / (split + ".jsonl")).read_text().splitlines()]
                for row in rows:
                    for field in ["blur", "sharp"]:
                        row[field] = str((root / row[field]).resolve())
                    if arm == "zero":
                        row.update(reliability=0.0, descriptor=[0.0] * 16)
                (folder / (split + ".jsonl")).write_text(
                    "".join(json.dumps(r) + "\n" for r in rows)
                )
        selected = {}
        for seed in plan["seeds"]:
            for arm in plan["arms"]:
                key = f"{arm}_{seed}"
                folder = out / key
                command = [
                    sys.executable,
                    "-m",
                    "kg_tsrdeblur.train",
                    "--manifest",
                    str(manifests[arm] / "train.jsonl"),
                    "--val-manifest",
                    str(manifests[arm] / "val.jsonl"),
                    "--init-checkpoint",
                    str(out / "shared_initial.pt"),
                    "--stage",
                    "joint",
                    "--classifier",
                    str(a.classifier.resolve()),
                    "--steps",
                    "800",
                    "--batch-size",
                    "8",
                    "--learning-rate",
                    "0.0001",
                    "--validate-every",
                    "400",
                    "--save-validation-checkpoints",
                    "--seed",
                    str(seed),
                    "--amp",
                    "--device",
                    "cuda",
                    "--output",
                    str(folder),
                ]
                print("START", key, flush=True)
                with (out / (key + ".log")).open("w") as log:
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
                records = [
                    json.loads(s) for s in (folder / "validation.jsonl").read_text().splitlines()
                ]
                winner = max(records, key=lambda r: (r["top1"], r["psnr"]))
                source = folder / f"validation_{winner['step']:06d}.pt"
                fitted = torch.load(source, map_location="cpu", weights_only=True)
                target = out / "weights" / (key + ".pt")
                target.parent.mkdir(exist_ok=True)
                torch.save(
                    dict(
                        kind="restorer",
                        model=fitted["model"],
                        model_config=fitted["model_config"],
                        inference_policy=dict(zero_reliability=arm == "zero"),
                        selected_step=winner["step"],
                        provenance="New public motion20 reconstruction; selected only on validation",
                    ),
                    target,
                )
                motion_delta = sum(
                    float((fitted["model"][name] - checkpoint["model"][name]).abs().sum())
                    for name in fitted["model"]
                    if name.startswith("motion.encoder.")
                )
                selected[key] = dict(
                    step=winner["step"],
                    validation=winner,
                    candidates=records,
                    sha256=sha(target),
                    motion_encoder_delta_l1=motion_delta,
                )
                (out / "selection.json").write_text(json.dumps(selected, indent=2))
                print("SELECTED", key, selected[key]["step"], flush=True)
        (out / "SELECTION_FROZEN.json").write_text(json.dumps(selected, indent=2))
        return
    if a.test_priors is None:
        p.error("Evaluation requires --test-priors after all choices are frozen")
    if (out / "results.json").exists() or list(out.glob("test_*.jsonl")):
        raise ValueError(
            "Evaluation output already contains predictions; stage frozen selections in a fresh folder"
        )
    plan = json.loads((out / "plan.json").read_text())
    selected = json.loads((out / "SELECTION_FROZEN.json").read_text())
    if (
        sha(a.classifier) != plan["classifier_sha256"]
        or source_fingerprint(a.data / "source_manifest.json") != plan["source_content_sha256"]
    ):
        raise ValueError("Frozen inputs changed")
    evaluator = Evaluator(a.classifier)
    results = {}
    allrows = {}
    for gap in [0, 3, 5]:
        manifest = a.test_priors / f"gap{gap}/test.jsonl"
        reports = {}
        rows_by_method = {}
        methods = [("input", None, {})]
        for seed in plan["seeds"]:
            for arm in ["zero", "guided"]:
                key = f"{arm}_{seed}"
                path = out / "weights" / (key + ".pt")
                if sha(path) != selected[key]["sha256"]:
                    raise ValueError("Selected checkpoint changed")
                methods.append((key, path, dict(zero=arm == "zero")))
            path = out / "weights" / f"guided_{seed}.pt"
            if gap == 0 or seed == 42:
                methods.append((f"guided_{seed}_same_zero", path, dict(zero=True)))
            if seed == 42:
                methods.append((f"guided_{seed}_fixed", path, dict(fixed=True)))
            if seed == 42 and gap == 0:
                methods.append((f"guided_{seed}_no_velocity", path, dict(zero_velocity=True)))
        for name, path, options in methods:
            metrics, rows = evaluator.measure(manifest, path, **options)
            reports[name] = metrics
            rows_by_method[name] = rows
            (out / f"test_gap{gap}_{name}.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows)
            )
            results[str(gap)] = reports
            (out / "results.json").write_text(json.dumps(results, indent=2))
            print("TEST", gap, name, flush=True)
        allrows[str(gap)] = rows_by_method
    paired = {}
    for gap, methods in allrows.items():
        for seed in [42, 43, 44]:
            key = f"guided_{seed}"
            for control in [
                f"zero_{seed}",
                f"guided_{seed}_same_zero",
                f"guided_{seed}_fixed",
                f"guided_{seed}_no_velocity",
                "input",
            ]:
                if control in methods:
                    paired[f"gap{gap}/{key}-vs-{control}"] = cluster_deltas(
                        methods[key], methods[control]
                    )
    (out / "paired_deltas.json").write_text(json.dumps(paired, indent=2))
    deltas = [
        results["0"][f"guided_{s}"]["all"]["top1"] - results["0"][f"zero_{s}"]["all"]["top1"]
        for s in [42, 43, 44]
    ]
    stable = (
        all(x > 0 for x in deltas)
        and paired["gap0/guided_42-vs-zero_42"]["top1_fraction"]["source_bootstrap95"][0] > 0
    )
    motion_use = (
        all(
            paired[f"gap0/guided_{s}-vs-guided_{s}_same_zero"]["top1_fraction"]["delta"] > 0
            for s in [42, 43, 44]
        )
        and paired["gap0/guided_42-vs-guided_42_same_zero"]["top1_fraction"]["source_bootstrap95"][
            0
        ]
        > 0
    )
    verdict = dict(
        stable_recognition_gain=stable,
        motion_use_positive=motion_use,
        all_seed_top1_deltas=deltas,
        scope="Controlled synthetic public benchmark only; no real-driving universal claim",
        test_used_for_selection=False,
    )
    (out / "VERDICT.json").write_text(json.dumps(verdict, indent=2))
    print(json.dumps(verdict), flush=True)


if __name__ == "__main__":
    main()
