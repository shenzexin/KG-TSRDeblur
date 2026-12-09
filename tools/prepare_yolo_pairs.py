"""Convert local YOLO signs to paired ROI manifests; single-frame, r=0.

This synthetic line-blur protocol is not the manuscript's video protocol.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images', type=Path, required=True)
    p.add_argument('--labels', type=Path, required=True)
    p.add_argument('--classes', type=Path, required=True)
    p.add_argument('--top-k', type=int, default=20)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    import numpy as np
    from PIL import Image
    from kg_tsrdeblur.data import crop_roi
    from kg_tsrdeblur.prepare import motion_blur
    names = [s.strip() for s in a.classes.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    def annotations(path):
        if not path.exists():
            return []
        result = []
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 5:
                raise ValueError(f'Expected YOLO detection label: {path}')
            old = int(parts[0])
            values = list(map(float, parts[1:]))
            if not 0 <= old < len(names) or not np.isfinite(values).all() or min(values[2:]) <= 0:
                raise ValueError(f'Invalid annotation: {path}')
            result.append((old, *values))
        return result
    inventory = {}
    seen_hash, seen_stem = set(), set()
    skipped = []
    # Test first: preserve held-out examples; remove their duplicates from training.
    for split in ['test', 'val', 'train']:
        inventory[split] = []
        for path in sorted((a.images/split).glob('*')):
            if path.suffix.lower() not in {'.jpg','.jpeg','.png'}:
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen_hash or path.stem in seen_stem:
                skipped.append(dict(split=split, path=str(path), reason='duplicate source hash or ID'))
                continue
            seen_hash.add(digest)
            seen_stem.add(path.stem)
            rows = annotations(a.labels/split/(path.stem+'.txt'))
            inventory[split].append((path, digest, rows))
    frequency = Counter(int(row[0]) for _,_,rows in inventory['train'] for row in rows)
    selected = sorted(frequency, key=lambda x:(-frequency[x],x))[:a.top_k]
    if len(selected) != a.top_k:
        raise ValueError('Not enough categories')
    mapping = {old:new for new,old in enumerate(selected)}
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out/'classes.json').write_text(json.dumps([names[i] for i in selected], indent=2), encoding='utf-8')
    (out/'classes.csv').write_text('class_id,original_yolo_id,tt100k_code\n'+''.join(
        f'{new},{old},{names[old]}\n' for old,new in mapping.items()), encoding='utf-8')
    source_counts, roi_counts = {}, {}
    for split in ['train','val','test']:
        (out/split).mkdir()
        def convert(item):
            path, digest, rows = item
            rng = np.random.default_rng(int(digest[:16],16)^a.seed)
            records = []
            with Image.open(path) as source:
                image = source.convert('RGB')
            w,h = image.size
            for index,(old,cx,cy,bw,bh) in enumerate(rows):
                if old not in mapping:
                    continue
                box = [(cx-bw/2)*w,(cy-bh/2)*h,(cx+bw/2)*w,(cy+bh/2)*h]
                if box[2] <= 0 or box[3] <= 0 or box[0] >= w or box[1] >= h:
                    continue
                roi,_,_ = crop_roi(image, box)
                length, angle = int(rng.integers(3,26)), float(rng.uniform(0,180))
                prefix = f'{split}/{path.stem}_{index}'
                sharp, blur = prefix+'_sharp.png', prefix+'_blur.png'
                roi.save(out/sharp)
                motion_blur(roi,length,angle).save(out/blur)
                records.append(dict(sharp=sharp,blur=blur,label=mapping[old],source_id=path.stem,
                    source_sha256=digest,reliability=0,blur_length=length,blur_angle=angle))
            return records
        records = []
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            for i, rows in enumerate(pool.map(convert,inventory[split]),1):
                records.extend(rows)
                if i%500 == 0:
                    print(f'{split}: {i} images, {len(records)} ROIs',flush=True)
        (out/f'{split}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records),encoding='utf-8')
        source_counts[split],roi_counts[split]=len(inventory[split]),len(records)
    report=dict(protocol='local YOLO top-K, line-blurred padded ROIs, zero motion reliability',seed=a.seed,
        images=str(a.images.resolve()),labels=str(a.labels.resolve()),sources=source_counts,rois=roi_counts,
        removed_duplicates=skipped,training_frequencies={names[i]:frequency[i] for i in selected},
        limitation='Source JPEGs treated as sharp proxies; no real temporal or private-video reproduction.')
    (out/'preparation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
