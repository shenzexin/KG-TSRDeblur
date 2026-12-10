"""Expanded-data identity warm-start diagnostic, not an exact manuscript reproduction."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch

from kg_tsrdeblur.utils import load_restorer, ensure_split_disjoint
from tools.evaluate_cure_extension import Evaluator


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def zero_mode_model_fingerprint(path):
    """Only for forced-zero evaluation: ignore training metadata, retain every layer tensor."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    h = hashlib.sha256(json.dumps(checkpoint["model_config"], sort_keys=True).encode())
    for name, tensor in sorted(checkpoint["model"].items()):
        h.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
        h.update(tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--reference-root", type=Path, required=True)
    p.add_argument("--initial", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--balance-domains",
        action="store_true",
        help="Additional validation-motivated domain-balanced sampling variant",
    )
    p.add_argument(
        "--fit-only",
        action="store_true",
        help="Stop after all validation choices, before test inference",
    )
    p.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Evaluate a completed frozen selection without fitting",
    )
    a = p.parse_args()
    if a.fit_only and a.evaluate_only:
        p.error("Choose one phase")
    pairs, reference, initial, out = [
        v.resolve() for v in [a.pairs, a.reference_root, a.initial, a.output]
    ]
    for x, y in [("train", "val"), ("train", "test"), ("val", "test")]:
        ensure_split_disjoint(pairs / (x + ".jsonl"), pairs / (y + ".jsonl"))
    ev = Evaluator(reference)
    if not a.evaluate_only:
        out.mkdir(parents=True, exist_ok=False)
        plan = dict(
            scope="Exploratory identity-RGB-head warm-start with expanded official-split CURE base; 14 classes, synthetic exposure proxy, zero motion reliability. Not a manuscript-table reproduction.",
            seeds=[42, 43, 44],
            arms=["reconstruction", "recognition"],
            steps=500,
            batch_size=8,
            learning_rate=0.0001,
            validate_every=250,
            initial_sha256=sha(initial),
            initialization="Reuse published R0 backbone, explicitly zero the residual RGB head in both arms. Initial output equals input. This changes initialization relative to manuscript staged training.",
            classifier="Published sharp classifier42 frozen for CE; classifier43/44 are secondary unsupervised scoring heads, not new datasets",
            classifier_sha256={
                str(s): sha(reference / f"classifier{s}/best.pt") for s in [42, 43, 44]
            },
            losses="Paper Eq11: L1 +0.1*(1-SSIM)+0.01*complexFFT; recognition arm adds0.1*CE on raw restored RGB, without clamping (paper-compatible default)",
            selection="All candidates0/250/500 scored on validation. Eligible only if both real/unreal PSNR>=input and primary Top1>=input. Rank eligible by equal-domain primary Top1, then equal-domain PSNR; earliest tie. Identity candidate guarantees fallback; no test selection.",
            manifest_sha256={s: sha(pairs / (s + ".jsonl")) for s in ["train", "val", "test"]},
            integrity_exclusion="02_40 decoder warnings; all source exclusions fixed before fitting",
            test_status="29 official test sources previously inspected; 01_04 has not previously received model inference and is reported separately. A single new source cannot establish broad generalization.",
            no_motion_claim=True,
            no_full_budget_claim=True,
            sampling=(
                "inverse-domain-frequency draws with replacement"
                if a.balance_domains
                else "uniform shuffled epochs"
            ),
            mixed_precision_budget="500 attempted iterations per run; successful updates may differ after AMP overflow and are recorded from scheduler state",
        )
        (out / "plan.json").write_text(json.dumps(plan, indent=2))
        model, ckpt = load_restorer(initial, "cpu")
        torch.nn.init.zeros_(model.head.weight)
        torch.nn.init.zeros_(model.head.bias)
        torch.save(
            dict(
                kind="restorer",
                model=model.state_dict(),
                model_config=ckpt["model_config"],
                provenance=plan["initialization"],
            ),
            out / "identity_initial.pt",
        )
        baseline, rs = ev.measure(pairs / "val.jsonl", all_classifiers=True)
        (out / "validation_input.json").write_text(json.dumps(baseline, indent=2))
        selections = {}
        validations = {}
        for seed in plan["seeds"]:
            for arm in plan["arms"]:
                key = f"{arm}_{seed}"
                folder = out / key
                command = [
                    sys.executable,
                    "-m",
                    "kg_tsrdeblur.train",
                    "--manifest",
                    str(pairs / "train.jsonl"),
                    "--val-manifest",
                    str(pairs / "val.jsonl"),
                    "--init-checkpoint",
                    str(out / "identity_initial.pt"),
                    "--stage",
                    "joint",
                    "--classifier",
                    str(reference / "classifier42/best.pt"),
                    "--steps",
                    "500",
                    "--batch-size",
                    "8",
                    "--learning-rate",
                    "0.0001",
                    "--validate-every",
                    "250",
                    "--save-validation-checkpoints",
                    "--seed",
                    str(seed),
                    "--device",
                    "cuda",
                    "--amp",
                    "--output",
                    str(folder),
                ]
                if arm == "reconstruction":
                    command.append("--no-recognition-loss")
                if a.balance_domains:
                    command.append("--balance-domains")
                print("START", key, flush=True)
                with (out / (key + ".log")).open("w") as log:
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
                candidates = []
                for step in [0, 250, 500]:
                    path = folder / f"validation_{step:06d}.pt"
                    m, rows = ev.measure(
                        pairs / "val.jsonl", checkpoint=path, force_zero=True, all_classifiers=True
                    )
                    eligible = all(
                        m[d]["psnr_db"] >= baseline[d]["psnr_db"] - 1e-7
                        and m[d]["recognition"]["42"]["top1"]
                        >= baseline[d]["recognition"]["42"]["top1"]
                        for d in ["real", "unreal"]
                    )
                    candidates.append(dict(step=step, eligible=eligible, metrics=m, path=str(path)))
                    (out / f"{key}_val_{step}.jsonl").write_text(
                        "".join(json.dumps(r) + "\n" for r in rows)
                    )
                valid = [r for r in candidates if r["eligible"]]
                winner = max(
                    valid,
                    key=lambda r: (
                        sum(
                            r["metrics"][d]["recognition"]["42"]["top1"] for d in ["real", "unreal"]
                        ),
                        sum(r["metrics"][d]["psnr_db"] for d in ["real", "unreal"]),
                    ),
                )
                exported = out / "weights" / (key + ".pt")
                exported.parent.mkdir(exist_ok=True)
                # Inference-only export, excluding optimizer/RNG state and local paths.
                fitted = torch.load(winner["path"], map_location="cpu", weights_only=True)
                torch.save(
                    dict(
                        kind="restorer",
                        model=fitted["model"],
                        model_config=fitted["model_config"],
                        inference_policy=dict(zero_reliability=True),
                        provenance="expanded CURE identity warm-start diagnostic",
                        selected_step=winner["step"],
                    ),
                    exported,
                )
                selections[key] = dict(
                    step=winner["step"], sha256=sha(exported), identity_fallback=winner["step"] == 0
                )
                validations[key] = candidates
                (out / "validation_candidates.json").write_text(json.dumps(validations, indent=2))
                (out / "selection.json").write_text(json.dumps(selections, indent=2))
                print("SELECTED", key, selections[key], flush=True)
        (out / "SELECTION_FROZEN.json").write_text(json.dumps(selections, indent=2))
        if a.fit_only:
            return
    plan = json.loads((out / "plan.json").read_text())
    selections = json.loads((out / "SELECTION_FROZEN.json").read_text())
    if sha(initial) != plan["initial_sha256"]:
        raise ValueError("Initial baseline weights changed after protocol freeze")
    if {s: sha(pairs / (s + ".jsonl")) for s in ["train", "val", "test"]} != plan[
        "manifest_sha256"
    ]:
        raise ValueError("Manifests changed after protocol freeze")
    for s, digest in plan["classifier_sha256"].items():
        if sha(reference / f"classifier{s}/best.pt") != digest:
            raise ValueError("Scoring classifier changed after protocol freeze")
    # Do not expose the reserved source to fitting or checkpoint selection.
    rows = [json.loads(s) for s in (pairs / "test.jsonl").read_text().splitlines()]
    for split, predicate in [
        ("previously_inspected", lambda r: r["source_id"] != "01_04"),
        ("reserved_01_04", lambda r: r["source_id"] == "01_04"),
    ]:
        part = []
        for row in rows:
            if predicate(row):
                row = dict(row)
                for field in ["blur", "sharp"]:
                    row[field] = str((pairs / row[field]).resolve())
                part.append(row)
        manifest = out / (split + ".jsonl")
        manifest.write_text("".join(json.dumps(r) + "\n" for r in part))
    results = {}
    for split in ["previously_inspected", "reserved_01_04"]:
        results[split] = {}
        measured = {}
        manifest = out / (split + ".jsonl")
        for name, path in [
            ("input", None),
            ("old_r0", initial),
            *[(k, out / "weights" / (k + ".pt")) for k in selections],
        ]:
            if name in selections and sha(path) != selections[name]["sha256"]:
                raise ValueError("Selected weight changed after freeze")
            key = zero_mode_model_fingerprint(path) if path is not None else "input"
            if key not in measured:
                measured[key] = ev.measure(
                    manifest, checkpoint=path, force_zero=True, all_classifiers=True
                )
            metrics, rs = measured[key]
            results[split][name] = metrics
            (out / f"{split}_{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
            (out / "results.json").write_text(json.dumps(results, indent=2))
            print("TEST", split, name, flush=True)
    (out / "COMPLETED.json").write_text(
        json.dumps(dict(no_test_selection=True, fit_runs=6, expanded_data=True), indent=2)
    )


if __name__ == "__main__":
    main()
