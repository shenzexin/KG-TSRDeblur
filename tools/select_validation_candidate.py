"""Implement the recorded validation Top-1 -> PSNR -> earlier-step selection."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def choose(candidates):
    if not candidates:
        raise ValueError('No validation candidates')
    for row in candidates:
        if not all(math.isfinite(row[k]) for k in ['top1','psnr']) or not 0<=row['top1']<=1:
            raise ValueError('Invalid candidate metrics')
    return max(candidates,key=lambda row:(row['top1'],row['psnr'],-row['step']))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reconstruction-checkpoint',type=Path,required=True)
    p.add_argument('--reconstruction-metrics',type=Path,required=True)
    p.add_argument('--joint-dir',type=Path,required=True)
    p.add_argument('--clamped-joint-dir',type=Path,help='Recorded classifier-domain consistency follow-up')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    base=json.loads(a.reconstruction_metrics.read_text())
    if base.get('role')!='validation' or base.get('manifest_file')!='val.jsonl':
        raise ValueError('Explicit validation-role metrics from val.jsonl required; never supply test metrics')
    candidates=[dict(kind='reconstruction',checkpoint=str(a.reconstruction_checkpoint),step=0,
                     top1=base['top1'],psnr=base['psnr_db'],ssim=base['ssim'])]
    directories=[('recognition_refinement',a.joint_dir)]
    if a.clamped_joint_dir:
        directories.append(('clamped_recognition_refinement',a.clamped_joint_dir))
    for kind,directory in directories:
        seen=set()
        for line in (directory/'validation.jsonl').read_text().splitlines():
            row=json.loads(line)
            if row['step'] in seen or row['samples']!=base['samples']:
                raise ValueError('Duplicate steps or inconsistent validation sample counts')
            seen.add(row['step'])
            candidates.append(dict(kind=kind,step=row['step'],top1=row['top1'],
                psnr=row['psnr'],ssim=row['ssim'],checkpoint=str(directory/f"validation_{row['step']:06d}.pt")))
        if seen!={250,500,750,1000}:
            raise ValueError('Expected the four candidates fixed in selection_policy.json')
    for row in candidates:
        if not Path(row['checkpoint']).is_file():
            raise ValueError('Candidate checkpoint missing')
    selected=choose(candidates)
    report=dict(selection='validation Top-1, then validation PSNR, then earlier step',
        validation_manifest_sha256=base['manifest_sha256'],candidates=candidates,selected=selected,
        selected_checkpoint_sha256=hashlib.sha256(Path(selected['checkpoint']).read_bytes()).hexdigest())
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(selected,indent=2))


if __name__=='__main__':
    main()
