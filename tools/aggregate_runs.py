"""Equal dataset weighting within seed; then sample mean/std across seeds.

Input: [{"seed":42,"dataset":"tt100k","metrics":"path/to/metrics.json"}, ...]
"""
import argparse
import json
from pathlib import Path
import statistics


def aggregate(rows, seeds, datasets):
    indexed = {}
    for row in rows:
        key = (row['seed'], row['dataset'])
        if key in indexed:
            raise ValueError(f'Duplicate seed/dataset: {key}')
        indexed[key] = row['values']
    expected = {(s,d) for s in seeds for d in datasets}
    if set(indexed) != expected:
        raise ValueError(f'Unexpected or missing runs: {set(indexed) ^ expected}')
    keys = set.intersection(*(set(v) for v in indexed.values())) & {'psnr_db','ssim','top1','macro_f1','recall'}
    if not keys:
        raise ValueError('No shared supported metrics')
    output = {}
    for metric in sorted(keys):
        means = [statistics.mean(indexed[s,d][metric] for d in datasets) for s in seeds]
        output[metric] = dict(mean=statistics.mean(means),
            sample_std=statistics.stdev(means) if len(means)>1 else None,
            seed_means=dict(zip(map(str,seeds),means)))
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index',type=Path,required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    p.add_argument('--datasets',nargs='+',default=['tt100k','driving_video'])
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args()
    rows = json.loads(a.index.read_text(encoding='utf-8'))
    for row in rows:
        row['values'] = json.loads((a.index.parent/row['metrics']).read_text(encoding='utf-8'))
    result = aggregate(rows,a.seeds,a.datasets)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2),encoding='utf-8')


if __name__ == '__main__':
    main()
