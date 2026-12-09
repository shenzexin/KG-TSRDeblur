"""Export a trusted, locally trained Ultralytics detector without training paths."""
import argparse
import os
from pathlib import Path
import shutil


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--completed-epochs',type=int,required=True)
    a=p.parse_args()
    if a.output.exists() or a.output.resolve()==a.checkpoint.resolve():
        p.error('Use a new output path and preserve the training checkpoint')
    root=Path(__file__).resolve().parents[1]
    os.environ.setdefault('YOLO_CONFIG_DIR',str(root/'runs/ultralytics-settings'))
    os.environ.setdefault('MPLCONFIGDIR',str(root/'runs/matplotlib-cache'))
    import torch
    from ultralytics.utils.torch_utils import strip_optimizer
    a.output.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(a.checkpoint,a.output)
    strip_optimizer(a.output)
    checkpoint=torch.load(a.output,map_location='cpu',weights_only=False)
    safe={k:v for k,v in checkpoint.get('train_args',{}).items()
          if k in {'epochs','batch','imgsz','optimizer','lr0','seed'}}
    safe['task']='detect'
    model=checkpoint['model']
    model.args=dict(safe)
    for field in ['pt_path','yaml_file']:
        value=getattr(model,field,None)
        if value is not None:
            setattr(model,field,str(value).replace('\\','/').rsplit('/',1)[-1])
    if hasattr(model,'save_dir'):
        model.save_dir=None
    if isinstance(getattr(model,'yaml',None),dict) and 'yaml_file' in model.yaml:
        model.yaml['yaml_file']=str(model.yaml['yaml_file']).replace('\\','/').rsplit('/',1)[-1]
    clean=dict(model=model,ema=None,epoch=-1,train_args=safe,completed_epochs=a.completed_epochs,
        provenance='Local traffic-sign fine-tuning; integration checkpoint, not manuscript weights')
    for field in ['version','license','docs']:
        if field in checkpoint:
            clean[field]=checkpoint[field]
    torch.save(clean,a.output)
    print(a.output)


if __name__=='__main__':
    main()
