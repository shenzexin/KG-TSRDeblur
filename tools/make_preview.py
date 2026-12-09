"""First six test ROIs, in manifest order; no selection by restoration score."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cpu')
    a=p.parse_args()
    import numpy as np
    from PIL import Image,ImageDraw
    import torch
    from kg_tsrdeblur.utils import load_restorer
    from kg_tsrdeblur.classifier import load_classifier
    from kg_tsrdeblur.data import image_tensor
    classes=json.loads((a.weights/'classes.json').read_text())
    model,_=load_restorer(a.weights/'restorer.pt',a.device)
    model.eval()
    classifier=load_classifier(a.weights/'classifier.pt',a.device)
    rows=[json.loads(s) for s in (a.data/'test.jsonl').read_text().splitlines()[:6]]
    canvas=Image.new('RGB',(512, len(rows)*158+28),'white')
    draw=ImageDraw.Draw(canvas)
    for x,title in [(0,'Blurred'),(170,'Restored'),(340,'Reference JPEG')]:
        draw.text((x+3,5),title,fill='black')
    with torch.no_grad():
        for i,row in enumerate(rows):
            blur=Image.open(a.data/row['blur']).convert('RGB')
            ref=Image.open(a.data/row['sharp']).convert('RGB')
            x=image_tensor(blur)[None].to(a.device)
            y=model(x).clamp(0,1)
            before=int(classifier(x).argmax(1))
            after=int(classifier(y).argmax(1))
            restored=Image.fromarray((y[0].permute(1,2,0).cpu().numpy()*255).round().astype(np.uint8))
            top=28+i*158
            for offset,img,label in [(0,blur,classes[before]),(170,restored,classes[after]),(340,ref,classes[row['label']])]:
                canvas.paste(img,(offset,top))
                draw.text((offset+3,top+132),label,fill='black')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    canvas.save(a.output)


if __name__=='__main__':
    main()
