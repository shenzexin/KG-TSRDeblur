"""Explicit class-wise, 101-recall-point AP on fixed detector/tracker candidates."""

import numpy as np
from kg_tsrdeblur.tracking import box_iou


def detection_metrics(predictions, ground_truth, classes=14):
    # Entries carry frame_key, box, label, and (for predictions) score.
    if any(not 0 <= r["label"] < classes for r in [*predictions, *ground_truth]):
        raise ValueError("Class label outside configured mapping")
    aps = []
    details = []
    for threshold in np.arange(0.5, 0.951, 0.05):
        perclass = []
        for label in range(classes):
            gt = {}
            for r in ground_truth:
                if r["label"] == label:
                    gt.setdefault(r["frame_key"], []).append(r["box"])
            n = sum(map(len, gt.values()))
            preds = sorted(
                [r for r in predictions if r["label"] == label], key=lambda r: -r["score"]
            )
            if not n:
                if threshold == 0.5:
                    details.append(
                        dict(
                            label=label,
                            gt=0,
                            tp=0,
                            fp=sum(r["score"] >= 0.25 for r in preds),
                            fn=0,
                            ap50=None,
                        )
                    )
                continue
            used = {k: set() for k in gt}
            tp = []
            fp = []
            for r in preds:
                boxes = gt.get(r["frame_key"], [])
                overlaps = [
                    (
                        box_iou(np.array(r["box"]), np.array(b))
                        if j not in used.get(r["frame_key"], set())
                        else -1
                    )
                    for j, b in enumerate(boxes)
                ]
                j = int(np.argmax(overlaps)) if overlaps else -1
                hit = j >= 0 and overlaps[j] >= threshold
                if hit:
                    used[r["frame_key"]].add(j)
                tp.append(int(hit))
                fp.append(int(not hit))
            t = np.cumsum(tp)
            f = np.cumsum(fp)
            rec = t / n
            prec = t / np.maximum(t + f, 1)
            ap = float(
                np.mean(
                    [
                        prec[rec >= x].max() if np.any(rec >= x) else 0
                        for x in np.linspace(0, 1, 101)
                    ]
                )
            )
            perclass.append(ap)
            if threshold == 0.5:
                keep = [i for i, r in enumerate(preds) if r["score"] >= 0.25]
                nt = sum(tp[i] for i in keep)
                nf = sum(fp[i] for i in keep)
                details.append(dict(label=label, gt=n, tp=nt, fp=nf, fn=n - nt, ap50=ap))
        aps.append(float(np.mean(perclass)) if perclass else 0.0)
    tp = sum(r["tp"] for r in details)
    fp = sum(r["fp"] for r in details)
    fn = sum(r["fn"] for r in details)
    return dict(
        ap50=aps[0],
        ap50_95=float(np.mean(aps)),
        precision_at_025=tp / max(tp + fp, 1),
        recall_at_025=tp / max(tp + fn, 1),
        f1_at_025=2 * tp / max(2 * tp + fp + fn, 1),
        tp=tp,
        fp=fp,
        fn=fn,
        gt=sum(r["gt"] for r in details),
        per_class=details,
        policy="101 recall points, mean over GT-present classes; fixed top8 tracker candidates from detector conf>=0.25; classification score=detector confidence*class probability; no COCO area/ignore/maxDet conventions claimed",
    )
