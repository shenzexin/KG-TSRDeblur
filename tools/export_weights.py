"""Export inference checkpoints with explicit single-frame training provenance."""
import argparse
import hashlib
import json
from pathlib import Path
import torch


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--classes',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--restorer-checkpoint',type=Path,help='Explicit validation-selected static-image candidate')
    p.add_argument('--scope',default='local pilot, not manuscript checkpoints')
    a=p.parse_args()
    out=a.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    records={}
    for name,source in [('classifier',a.run/'classifier/best.pt'),('restorer',a.restorer_checkpoint or a.run/'joint/best_psnr.pt')]:
        checkpoint=torch.load(source,map_location='cpu',weights_only=True)
        for key in ['optimizer','scheduler','scaler']:
            checkpoint.pop(key,None)
        checkpoint['args']={k:v for k,v in checkpoint.get('args',{}).items()
                            if k in {'epochs','steps','batch_size','seed','stage','classes','amp','learning_rate','early_stop_patience','minimum_improvement','clamp_recognition_input'}}
        checkpoint['provenance']='local static TT100K-format images; synthetic line blur; '+a.scope
        if name=='restorer':
            checkpoint['inference_policy']={'zero_reliability':True,'reason':'Motion branch not trained on static ROIs'}
        target=out/(name+'.pt')
        torch.save(checkpoint,target)
        try:
            source_label=str(source.relative_to(a.run))
        except ValueError:
            source_label=source.name
        records[name]=dict(path=target.name,sha256=hashlib.sha256(target.read_bytes()).hexdigest(),source=source_label,
                          source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    (out/'classes.json').write_bytes(a.classes.read_bytes())
    (out/'WEIGHTS.json').write_text(json.dumps(dict(scope=a.scope,
        classes_sha256=hashlib.sha256(a.classes.read_bytes()).hexdigest(),weights=records),indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
