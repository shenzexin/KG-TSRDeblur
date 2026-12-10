"""Reproduce the archived four-source benchmark with hash-locked inputs and weights."""

import argparse, os


def main():
    import json, hashlib, shutil, subprocess, sys, itertools
    from pathlib import Path
    import numpy as np
    from tools.evaluate_cure_extension import Evaluator, aggregate

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--preservation-weights", type=Path, required=True)
    p.add_argument("--detector30", type=Path, required=True)
    a = p.parse_args()
    root = a.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    exp = root / "experiment"
    exp.mkdir()
    weights = a.weights.resolve()
    preservation = a.preservation_weights.resolve()
    detector30 = a.detector30.resolve()
    out = root / "evaluation"
    out.mkdir()
    (root / "raw").mkdir()
    archive = Path(__file__).resolve().parents[1] / "experiments/cure_fresh_holdout"
    plan = json.loads((archive / "plan.json").read_text())
    for row in json.loads((archive / "source_hashes.json").read_text()):
        source = a.input / row["file"]
        b = source.read_bytes()
        if hashlib.sha256(b).hexdigest() != row["sha256"]:
            raise ValueError("Source file differs from archived fresh holdout: " + row["file"])
        shutil.copy2(source, root / "raw" / row["file"])
    for name, digest in plan["weights_sha256"].items():
        if hashlib.sha256((weights / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Weights differ from frozen benchmark: " + name)
    frozen = json.loads((archive / "frozen_inputs.json").read_text())
    if hashlib.sha256(detector30.read_bytes()).hexdigest() != frozen["secondary_detector_sha256"]:
        raise ValueError("Detector30 differs from frozen benchmark")
    for name, digest in frozen["preservation_sha256"].items():
        if hashlib.sha256((preservation / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Preservation weights differ")
    shutil.copy2(archive / "plan.json", root / "analysis_plan.json")
    shutil.copy2(archive / "source_hashes.json", root / "download_verified.json")
    os.environ.setdefault("OPENCV_FFMPEG_THREADS", "1")
    for label, args in [
        (
            "preparation",
            [
                "-m",
                "tools.prepare_cure_motion_rois",
                "--input",
                root / "raw",
                "--output",
                root / "pairs",
            ],
        ),
        (
            "observations",
            [
                "-m",
                "tools.prepare_cure_observations",
                "--video-root",
                root / "raw",
                "--pairs",
                root / "pairs",
                "--output",
                exp / "observations",
            ],
        ),
    ]:
        with (root / (label + ".log")).open("w") as f:
            subprocess.run(
                [sys.executable, *map(str, args)], stdout=f, stderr=subprocess.STDOUT, check=True
            )
    (exp / "evaluation").mkdir()

    for s in [42, 43, 44]:
        p = exp / f"classifier{s}"
        p.mkdir(exist_ok=True)
        shutil.copy2(
            weights / ("classifier.pt" if s == 42 else f"classifier_seed{s}.pt"), p / "best.pt"
        )
    methods = {
        name: dict(checkpoint=str(weights / file), force_zero=name != "guided")
        for name, file in [
            ("r0_seed42", "restorer_r0.pt"),
            ("guided", "restorer.pt"),
            ("guided_same_weight_zero", "restorer_guided_zero.pt"),
            ("guidance_retrained_zero", "restorer_r0_retrained.pt"),
            ("recognition_ce", "restorer_recognition.pt"),
            ("recognition_control", "restorer_recognition_control.pt"),
        ]
    }
    (exp / "evaluation/methods.json").write_text(json.dumps(methods, indent=2))
    frozen = {
        "protocol_commit": "a8f36badee6d8550a564df72c482160589109288",
        "secondary_detector_sha256": hashlib.sha256((detector30).read_bytes()).hexdigest(),
        "preservation_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (preservation).glob("*.pt")
        },
        "no_fitting": True,
    }
    (root / "FROZEN_INPUTS.json").write_text(json.dumps(frozen, indent=2))

    def run(args, name):
        print("START", name, flush=True)
        with (root / (name + ".log")).open("w") as f:
            subprocess.run(
                [sys.executable, *map(str, args)], stdout=f, stderr=subprocess.STDOUT, check=True
            )
        print("DONE", name, flush=True)

    for label, detector, folder in [
        ("old10", weights / "detector.pt", exp / "guidance"),
        ("new30", detector30, exp / "guidance30"),
    ]:
        run(
            [
                "-m",
                "tools.cache_cure_guidance",
                "--observations",
                exp / "observations",
                "--pairs",
                root / "pairs",
                "--geometry-json",
                root / "pairs/inventory.json",
                "--detector",
                detector,
                "--output",
                folder,
                "--splits",
                "test",
                "--confidence",
                ".25",
            ],
            "cache_" + label,
        )
    ev = Evaluator(exp)
    manifest = exp / "guidance/gap0/test.jsonl"
    reports = {}
    allrows = {}
    model_arms = [
        ("input", {}),
        ("reference", dict(sharp=True)),
        ("r0_seed42", dict(checkpoint=weights / "restorer_r0.pt")),
        ("r0_seed43", dict(checkpoint=weights / "restorer_seed43.pt")),
        ("r0_seed44", dict(checkpoint=weights / "restorer_seed44.pt")),
        ("guided", dict(checkpoint=weights / "restorer.pt")),
        ("guided_same_weight_zero", dict(checkpoint=weights / "restorer.pt", force_zero=True)),
        ("preservation_zero", dict(checkpoint=preservation / "zero_identity.pt")),
        ("preservation_guided", dict(checkpoint=preservation / "guided_identity.pt")),
    ]
    for name, kw in model_arms:
        m, rs = ev.measure(manifest, all_classifiers=True, **kw)
        reports[name] = m
        allrows[name] = rs
        (out / (name + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in rs))
        (out / "results.json").write_text(json.dumps(reports, indent=2))
        print(
            "ROI",
            name,
            json.dumps(
                {
                    k: {"psnr": v["psnr_db"], "top1": v["recognition"]["42"]["top1"]}
                    for k, v in m.items()
                }
            ),
            flush=True,
        )
    source_ids = sorted({r["source_id"] for r in allrows["input"]})
    assert source_ids == ["01_05", "01_06", "01_07", "01_08"]
    resamples = np.array(list(itertools.product(range(4), repeat=4)))
    paired = {}
    by_source = {}
    for name, rs in allrows.items():
        by_source[name] = {
            s: aggregate([r for r in rs if r["source_id"] == s])["real"] for s in source_ids
        }
        if name == "input":
            continue
        groups = {s: np.zeros(4) for s in source_ids}
        for r, b in zip(rs, allrows["input"]):
            assert (r["source_id"], r["frame_index"], r["label"]) == (
                b["source_id"],
                b["frame_index"],
                b["label"],
            )
            g = groups[r["source_id"]]
            g[0] += 1
            g[1] += r["psnr"] - b["psnr"]
            g[2] += r["ssim"] - b["ssim"]
            g[3] += int(r["predictions"]["42"] == r["label"]) - int(
                b["predictions"]["42"] == b["label"]
            )
        a = np.array(list(groups.values()))
        sums = a[resamples].sum(1)
        paired[name] = {
            k: dict(
                delta=float(a[:, i].sum() / a[:, 0].sum()),
                source_bootstrap95=np.percentile(sums[:, i] / sums[:, 0], [2.5, 97.5]).tolist(),
            )
            for k, i in [("psnr_db", 1), ("ssim", 2), ("top1_fraction", 3)]
        }
    (out / "paired_deltas.json").write_text(
        json.dumps(
            dict(
                scope="All256 paired bootstrap source draws from four source IDs; few clusters, conditional on frozen model, not broad generalization evidence",
                methods=paired,
            ),
            indent=2,
        )
    )
    (out / "per_source.json").write_text(json.dumps(by_source, indent=2))
    run(
        [
            "-m",
            "tools.evaluate_cure_pipeline",
            "--root",
            exp,
            "--video-root",
            root / "raw",
            "--pairs",
            root / "pairs",
            "--geometry-json",
            root / "pairs/inventory.json",
        ],
        "pipeline",
    )
    from tools.summarize_cure_fresh_holdout import summarize

    summarize(root)
    print("COMPLETED_FRESH_EVALUATION", flush=True)


if __name__ == "__main__":
    main()
