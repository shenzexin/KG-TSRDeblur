"""Run trained detector -> restoration -> classification on a full image."""
import argparse
import json
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--detector',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--device',default='cpu')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    cache=Path(__file__).resolve().parents[1]/'runs'
    os.environ.setdefault('YOLO_CONFIG_DIR',str(cache/'ultralytics-settings'))
    os.environ.setdefault('MPLCONFIGDIR',str(cache/'matplotlib-cache'))
    import numpy as np
    from PIL import Image,ImageDraw
    from ultralytics import YOLO
    from kg_tsrdeblur.pipeline import PerceptionPipeline
    from kg_tsrdeblur.utils import load_restorer
    from kg_tsrdeblur.classifier import load_classifier
    classes=json.loads((a.weights/'classes.json').read_text())
    detector=YOLO(str(a.detector))
    if [detector.names[i] for i in range(len(detector.names))]!=classes:
        raise ValueError('Detector and classifier class maps differ')
    image=Image.open(a.input).convert('RGB')
    detected=detector.predict(np.asarray(image),imgsz=640,conf=.25,device=a.device,verbose=False)[0]
    boxes=detected.boxes
    detections=np.c_[boxes.xyxy.cpu().numpy(),boxes.conf.cpu().numpy()]
    model,checkpoint=load_restorer(a.weights/'restorer.pt',a.device)
    pipe=PerceptionPipeline(model,load_classifier(a.weights/'classifier.pt',a.device),zero_reliability=True)
    restored,records=pipe.step(image,detections)
    a.output.mkdir(parents=True,exist_ok=True)
    restored.save(a.output/'restored.png')
    annotated=restored.copy()
    draw=ImageDraw.Draw(annotated)
    for row in records:
        draw.rectangle(row['box'],outline='red',width=3)
        draw.text(row['box'][:2],classes[row['label']],fill='red')
    annotated.save(a.output/'annotated.png')
    report=dict(input=str(a.input.resolve()),candidates=records,
        detector=str(a.detector.resolve()),restorer_policy=checkpoint.get('inference_policy'),
        scope='single image pipeline demonstration, not paper evaluation')
    (a.output/'prediction.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(dict(detections=len(detections),restored_rois=len(records))))


if __name__=='__main__':
    main()
