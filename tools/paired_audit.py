"""Frozen-model paired audit with source-image cluster bootstrap intervals.

Intervals describe test-sample variability, not training-seed variability.
"""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def cluster_intervals(groups, repeats=2000, seed=42):
    import numpy as np
    values=np.asarray(list(groups.values()),dtype=np.float64)
    rng=np.random.default_rng(seed)
    sampled=rng.integers(len(values),size=(repeats,len(values)))
    totals=values[sampled].sum(axis=1)
    return {name:dict(delta=float(values[:,column].sum()/values[:,0].sum()),
        percentile_95_ci=np.percentile(totals[:,column]/totals[:,0],[2.5,97.5]).tolist())
        for name,column in [('top1_fraction',1),('psnr_db',2)]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--classifier',type=Path,required=True)
    p.add_argument('--device',default='cpu')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    import torch
    from torch.utils.data import DataLoader
    from kg_tsrdeblur.data import ROIDataset
    from kg_tsrdeblur.classifier import load_classifier
    from kg_tsrdeblur.utils import load_restorer
    from kg_tsrdeblur.losses import psnr_per_image
    dataset=ROIDataset(a.manifest)
    model,_=load_restorer(a.checkpoint,a.device)
    model.eval()
    classifier=load_classifier(a.classifier,a.device)
    groups={}
    rows=[]
    offset=0
    with torch.no_grad():
        for batch in DataLoader(dataset,batch_size=8):
            x,gt=batch['blur'].to(a.device),batch['sharp'].to(a.device)
            y=model(x,batch['descriptor'].to(a.device),batch['reliability'].to(a.device)).clamp(0,1)
            before=classifier(x).argmax(1).cpu()
            after=classifier(y).argmax(1).cpu()
            difference=(psnr_per_image(y,gt)-psnr_per_image(x,gt)).cpu()
            for i,label in enumerate(batch['label']):
                row=dataset.records[offset+i]
                group=row.get('source_id') or row.get('source_image')
                if group is None:
                    raise ValueError('Source-image identifiers required for grouped audit')
                b,c=int(before[i]==label),int(after[i]==label)
                entry=groups.setdefault(str(group),[0,0,0.])
                entry[0]+=1
                entry[1]+=c-b
                entry[2]+=float(difference[i])
                rows.append(dict(index=offset+i,source_id=group,label=int(label),
                    before=int(before[i]),after=int(after[i]),psnr_delta_db=float(difference[i])))
            offset+=len(x)
    report=dict(samples=len(rows),source_groups=len(groups),bootstrap_repeats=2000,bootstrap_seed=42,
        metrics=cluster_intervals(groups),
        scope='Exploratory paired audit of a frozen model; source-image cluster resampling.',
        limitations='Assumes source groups are independent; no training-seed interval or temporal evidence.')
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (a.output/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
