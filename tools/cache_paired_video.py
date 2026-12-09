"""Causal detector observations from aligned video pairs, then Kalman ROI cache.

Annotations are canonical JSONL (e.g. import_cure_annotations.py output).
Require a detector trained with exactly the supplied dataset class order.
"""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['blur','sharp','annotations','classes','detector','output']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--device',default='cpu')
    a=p.parse_args()
    import cv2
    from PIL import Image
    from ultralytics import YOLO
    from kg_tsrdeblur.prepare import cache_sequence
    names=json.loads(a.classes.read_text())
    detector=YOLO(str(a.detector))
    if [detector.names[i] for i in range(len(detector.names))]!=names:
        raise ValueError('Detector labels do not match dataset classes; train the appropriate detector first')
    labels=[json.loads(line) for line in a.annotations.read_text().splitlines() if line.strip()]
    if [r['frame_index'] for r in labels]!=list(range(len(labels))):
        raise ValueError('Annotations must include every frame from index zero')
    if len({r['sequence_id'] for r in labels})!=1:
        raise ValueError('One sequence per invocation')
    a.output.mkdir(parents=True,exist_ok=False)
    frames=a.output/'frames'
    frames.mkdir()
    blur,sharp=cv2.VideoCapture(str(a.blur)),cv2.VideoCapture(str(a.sharp))
    rows=[]
    try:
        if not blur.isOpened() or not sharp.isOpened():
            raise ValueError('Cannot open video pair')
        fps=blur.get(cv2.CAP_PROP_FPS)
        if fps<=0 or abs(fps-sharp.get(cv2.CAP_PROP_FPS))>.01:
            raise ValueError('Paired video FPS mismatch')
        for index,row in enumerate(labels):
            ok_b,b=blur.read()
            ok_s,s=sharp.read()
            if not ok_b or not ok_s or b.shape!=s.shape:
                raise ValueError(f'Frame pair missing/misaligned at index {index}')
            bp,sp=f'{index:06d}_blur.png',f'{index:06d}_sharp.png'
            Image.fromarray(cv2.cvtColor(b,cv2.COLOR_BGR2RGB)).save(frames/bp)
            Image.fromarray(cv2.cvtColor(s,cv2.COLOR_BGR2RGB)).save(frames/sp)
            prediction=detector.predict(b,imgsz=640,conf=.25,device=a.device,verbose=False)[0]
            detections=[[*box,float(score)] for box,score in zip(
                prediction.boxes.xyxy.cpu().tolist(),prediction.boxes.conf.cpu().tolist())]
            rows.append(dict(row,blur=bp,sharp=sp,detections=detections))
        if blur.read()[0] or sharp.read()[0]:
            raise ValueError('Annotations do not cover the complete videos')
    finally:
        blur.release()
        sharp.release()
    manifest=frames/'frames.jsonl'
    manifest.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    cache_sequence(SimpleNamespace(frames=manifest,output=a.output/'rois',fps=fps))
    (a.output/'provenance.json').write_text(json.dumps(dict(blur=str(a.blur.resolve()),sharp=str(a.sharp.resolve()),
        detector=str(a.detector.resolve()),fps=fps,frames=len(rows),
        observation_source='blurred frames only; GT only for ROI labels',
        synchronization='index/FPS checked; visual geometric alignment still requires inspection'),indent=2))


if __name__=='__main__':
    main()
