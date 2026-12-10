"""Evaluate frozen public20 restorers with independent CURE14 classifier heads."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from tools.evaluate_cure_extension import Evaluator, cluster_deltas


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifests", type=Path, nargs="+")
    p.add_argument("--frozen-priors", type=Path)
    p.add_argument("--pairs", type=Path)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument(
        "--classifiers",
        type=Path,
        required=True,
        help="Contains classifier42/best.pt, classifier43/best.pt, classifier44/best.pt",
    )
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if bool(a.manifests) == bool(a.frozen_priors) or (a.frozen_priors and not a.pairs):
        p.error("Use --manifests OR --frozen-priors with --pairs")
    a.output.mkdir(parents=True, exist_ok=False)
    rows = []
    seen = set()
    manifests = a.manifests or []
    if a.frozen_priors:

        def key(row):
            return (row["source_id"], row["frame_index"], row["label"], tuple(row["box"]))

        prepared = {
            key(r): r
            for r in [json.loads(l) for l in (a.pairs / "test.jsonl").read_text().splitlines()]
        }
        with gzip.open(a.frozen_priors, "rt") as f:
            for line in f:
                prior = json.loads(line)
                original = prepared[key(prior)]
                for field in ["blur", "sharp"]:
                    path = (a.pairs / original[field]).resolve()
                    if hashlib.sha256(path.read_bytes()).hexdigest() != prior[field + "_sha256"]:
                        raise ValueError("CURE image hash changed: " + str(path))
                    prior[field] = str(path)
                rows.append(prior)
        if len({key(r) for r in rows}) != len(rows):
            raise ValueError("Duplicate frozen CURE ROI")
    for manifest in manifests:
        for line in manifest.read_text().splitlines():
            row = json.loads(line)
            key = (row["source_id"], row["frame_index"], tuple(row["box"]))
            if key in seen:
                raise ValueError("Duplicate CURE evaluation ROI")
            seen.add(key)
            for field in ["blur", "sharp"]:
                row[field] = str((manifest.parent / row[field]).resolve())
            rows.append(row)
    assert len(rows) == 2250 and len({r["source_id"] for r in rows}) == 30
    combined = a.output / "combined.jsonl"
    combined.write_text("".join(json.dumps(r) + "\n" for r in rows))
    if a.prepare_only:
        print("Verified2250 paired CURE inputs and frozen priors", flush=True)
        return
    ev = Evaluator(a.classifiers)
    methods = {
        "input": {},
        "motion20_zero42": dict(checkpoint=a.weights / "zero_42.pt"),
        "motion20_guided42_native": dict(checkpoint=a.weights / "guided_42.pt"),
        "motion20_guided42_same_zero": dict(checkpoint=a.weights / "guided_42.pt", force_zero=True),
    }
    results, predictions = {}, {}
    for name, options in methods.items():
        results[name], predictions[name] = ev.measure(combined, all_classifiers=True, **options)
        (a.output / (name + ".jsonl")).write_text(
            "".join(json.dumps(r) + "\n" for r in predictions[name])
        )
        (a.output / "results.json").write_text(json.dumps(results, indent=2))
        print(name, results[name]["all"], flush=True)
    pairs = {
        name + "-vs-input": cluster_deltas(predictions[name], predictions["input"])
        for name in methods
        if name != "input"
    }
    pairs["guided-vs-trained-zero"] = cluster_deltas(
        predictions["motion20_guided42_native"], predictions["motion20_zero42"]
    )
    pairs["guided-vs-same-zero"] = cluster_deltas(
        predictions["motion20_guided42_native"], predictions["motion20_guided42_same_zero"]
    )
    (a.output / "paired_deltas.json").write_text(json.dumps(pairs, indent=2))


if __name__ == "__main__":
    main()
