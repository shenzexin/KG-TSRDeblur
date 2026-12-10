"""Recompute class-sensitive and localization-only metrics from public cached records."""

import argparse
import gzip
import json
from pathlib import Path
from tools.cure_detection_metrics import detection_metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    opener = gzip.open if a.records.suffix == ".gz" else open
    with opener(a.records, "rt", encoding="utf-8") as f:
        rows = [json.loads(s) for s in f if s.strip()]
    truth = [r for r in rows if r["method"] == "native_ground_truth"]
    if not truth:
        p.error("No native_ground_truth records")
    result = dict(
        scope="Confidence-truncated cached native proposals, score>=.25, max8, explicit101point AP; not full Ultralytics mAP, restoration or class recognition for localization-only mode",
        methods={},
    )
    for method in sorted({r["method"] for r in rows} - {"native_ground_truth"}):
        predictions = [r for r in rows if r["method"] == method]
        if any(r["score"] < 0.25 for r in predictions):
            p.error("These cached records require score>=.25")
        result["methods"][method] = {}
        for mode in ["class_sensitive", "localization_only"]:
            result["methods"][method][mode] = {}
            for domain in ["all", "real", "unreal"]:
                pred = [r for r in predictions if domain == "all" or r["domain"] == domain]
                gt = [r for r in truth if domain == "all" or r["domain"] == domain]
                if mode == "localization_only":
                    pred, gt = [[dict(r, label=0) for r in part] for part in [pred, gt]]
                result["methods"][method][mode][domain] = detection_metrics(
                    pred, gt, classes=1 if mode == "localization_only" else 14
                )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(dict(methods=len(result["methods"]), gt_objects=len(truth))))


if __name__ == "__main__":
    main()
