"""Merge source-disjoint ROI caches after source/protocol/duplicate-content checks."""

import argparse
import hashlib
import json
from pathlib import Path

from kg_tsrdeblur.utils import ensure_split_disjoint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--inventory", type=Path, required=True, help="Complete base decode/source-hash audit"
    )
    p.add_argument("--caches", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    audit = json.loads(a.inventory.read_text())
    allowed = {
        r["source_id"]: r
        for r in audit
        if not r["decode_stderr"] and r["decode_returncode"] == 0 and r["frames"] == 300
    }
    chosen = {}
    reference_protocol = None
    proof = []
    for cache in a.caches:
        cache = cache.resolve()
        protocol = json.loads((cache / "protocol.json").read_text())
        core = {
            k: protocol[k]
            for k in [
                "formation",
                "stride",
                "minimum_box_side",
                "validation_sources",
                "coordinates",
            ]
        }
        if reference_protocol is None:
            reference_protocol = core
        if core != reference_protocol:
            raise ValueError("Cache formation protocol differs: " + str(cache))
        inventory = {r["video"][:5]: r for r in json.loads((cache / "inventory.json").read_text())}
        by_source = {s: [] for s in inventory}
        for split in ["train", "val", "test"]:
            for line in (cache / (split + ".jsonl")).read_text().splitlines():
                row = json.loads(line)
                source = row["source_id"]
                if source not in inventory:
                    # An interrupted preparation may leave an incomplete final source.
                    # Its rows are never reused without a completed inventory entry.
                    continue
                if inventory[source]["split"] != split:
                    raise ValueError("Cache source crosses split")
                row = dict(row)
                for field in ["blur", "sharp"]:
                    row[field] = str((cache / row[field]).resolve())
                by_source[source].append(row)
        for source, inv in inventory.items():
            if source not in allowed:
                raise ValueError("Source not in clean decode audit: " + source)
            original = allowed[source]
            if (
                inv["sha256"] != original["video_sha256"]
                or inv["annotations_sha256"] != original["annotation_sha256"]
            ):
                raise ValueError("Cache source/annotation hash differs: " + source)
            rows = by_source[source]
            if len(rows) != inv["samples"]:
                raise ValueError("Incomplete source cache: " + source)
            content = hashlib.sha256()
            for row in rows:
                content.update(
                    json.dumps(
                        {k: v for k, v in row.items() if k not in ["blur", "sharp"]}, sort_keys=True
                    ).encode()
                )
                for field in ["blur", "sharp"]:
                    content.update(hashlib.sha256(Path(row[field]).read_bytes()).digest())
            fingerprint = content.hexdigest()
            if source in chosen and chosen[source]["fingerprint"] != fingerprint:
                raise ValueError("Duplicate source caches have different pixels/records: " + source)
            if source not in chosen:
                chosen[source] = dict(rows=rows, inventory=inv, fingerprint=fingerprint)
            proof.append(
                dict(
                    source_id=source,
                    records_and_image_sha256=fingerprint,
                    cache_manifest_sha256={
                        s: hashlib.sha256((cache / (s + ".jsonl")).read_bytes()).hexdigest()
                        for s in ["train", "val", "test"]
                    },
                )
            )
    if set(chosen) != set(allowed):
        raise ValueError(
            "Incomplete base caches; missing: " + ",".join(sorted(set(allowed) - set(chosen)))
        )
    a.output.mkdir(parents=True, exist_ok=False)
    for split in ["train", "val", "test"]:
        rows = [
            r
            for s in sorted(chosen)
            if chosen[s]["inventory"]["split"] == split
            for r in chosen[s]["rows"]
        ]
        (a.output / (split + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in rows))
    for x, y in [("train", "val"), ("train", "test"), ("val", "test")]:
        ensure_split_disjoint(a.output / (x + ".jsonl"), a.output / (y + ".jsonl"))
    (a.output / "protocol.json").write_text(
        json.dumps(
            dict(
                **reference_protocol,
                scope="Complete clean base, merged verified caches; zero-guidance GT ROI proxy"
            ),
            indent=2,
        )
    )
    (a.output / "inventory.json").write_text(
        json.dumps([chosen[s]["inventory"] for s in sorted(chosen)], indent=2)
    )
    (a.output / "cache_verification.json").write_text(json.dumps(proof, indent=2))
    print(
        json.dumps(
            {
                split: dict(
                    samples=sum(
                        len(x["rows"]) for x in chosen.values() if x["inventory"]["split"] == split
                    ),
                    sources=sum(
                        bool(x["rows"]) for x in chosen.values() if x["inventory"]["split"] == split
                    ),
                )
                for split in ["train", "val", "test"]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
