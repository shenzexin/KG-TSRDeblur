"""CURE-TSD quadrilateral annotations to canonical JSONL.

Require explicit coordinate convention; inspect overlay on actual data before use.
No detector observations or synthetic track identities are generated from GT.
"""

import argparse
import json
from pathlib import Path

CLASSES = [
    "speed_limit",
    "goods_vehicles",
    "no_overtaking",
    "no_stopping",
    "no_parking",
    "stop",
    "bicycle",
    "hump",
    "no_left",
    "no_right",
    "priority_to",
    "no_entry",
    "yield",
    "parking",
]
REAL_TEST = {4, 5, 6, 7, 8, 18, 19, 21, 24, 26, 31, 38, 39, 41, 47}
UNREAL_TEST = {2, 4, 6, 9, 12, 13, 16, 17, 18, 20, 22, 28, 31, 32, 36}


def convert(text, sequence_id, height, origin):
    kind, number = map(int, sequence_id.split("_")[:2])
    if kind not in (1, 2) or not 1 <= number <= 49:
        raise ValueError("Invalid official sequence ID")
    by_frame = {i: [] for i in range(300)}
    for line in text.splitlines():
        if not line.strip():
            continue
        if line.strip().lower().startswith("framenumber_signtype_"):
            continue
        fields = line.replace(",", " ").replace("_", " ").split()
        if len(fields) != 10:
            raise ValueError("Expected frame,class and eight quadrilateral coordinates")
        frame, category = map(int, fields[:2])
        xy = list(map(float, fields[2:]))
        if not 1 <= frame <= 300 or not 1 <= category <= 14:
            raise ValueError("Invalid frame or class")
        xs, ys = xy[::2], xy[1::2]
        if origin == "bottom-left":
            ys = [height - y for y in ys]
        box = [min(xs), min(ys), max(xs), max(ys)]
        import math

        if not all(map(math.isfinite, box)) or box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError("Invalid box")
        by_frame[frame - 1].append(dict(box=box, label=category - 1))
    base = f"{kind:02}_{number:02}"
    return [
        dict(
            sequence_id=sequence_id,
            source_id=base,
            group_id=base,
            frame_index=i,
            annotations=by_frame[i],
        )
        for i in range(300)
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--sequence-id", required=True, help="Full degraded video stem")
    p.add_argument("--height", type=int, required=True)
    p.add_argument("--coordinates", choices=["top-left", "bottom-left"], required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    rows = convert(a.annotations.read_text(), a.sequence_id, a.height, a.coordinates)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (a.output.parent / "cure_classes.json").write_text(json.dumps(CLASSES, indent=2))
    kind, number = map(int, a.sequence_id.split("_")[:2])
    test = number in (REAL_TEST if kind == 1 else UNREAL_TEST)
    print(
        "Official test source"
        if test
        else "Official training source; select validation by source ID before training"
    )


if __name__ == "__main__":
    main()
