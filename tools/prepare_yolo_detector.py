"""Remap detector labels to the same class order as the paired ROI data."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images',type=Path,required=True)
    p.add_argument('--labels',type=Path,required=True)
    p.add_argument('--pairs',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    from PIL import Image
    mapping={int(r['original_yolo_id']):int(r['class_id']) for r in csv.DictReader(
        (a.pairs/'classes.csv').read_text().splitlines())}
    out=a.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    names=json.loads((a.pairs/'classes.json').read_text())
    for split in ['train','val','test']:
        ids=sorted({json.loads(line)['source_id'] for line in (a.pairs/f'{split}.jsonl').read_text().splitlines()})
        for sub in ['images','labels']:
            (out/sub/split).mkdir(parents=True)
        def convert(source):
            path=a.images/split/(source+'.jpg')
            with Image.open(path) as image:
                image=image.convert('RGB')
                image.thumbnail((640,640),Image.Resampling.LANCZOS)
                image.save(out/'images'/split/(source+'.jpg'),quality=95)
            rows=[]
            for line in (a.labels/split/(source+'.txt')).read_text().splitlines():
                fields=line.split()
                if fields and int(fields[0]) in mapping:
                    rows.append(str(mapping[int(fields[0])])+' '+' '.join(fields[1:]))
            (out/'labels'/split/(source+'.txt')).write_text('\n'.join(rows)+'\n')
        with ThreadPoolExecutor(max_workers=4) as pool:
            for i,_ in enumerate(pool.map(convert,ids),1):
                if i%500==0:
                    print(f'{split}: {i}/{len(ids)}',flush=True)
    # JSON is valid YAML, avoiding a separate YAML dependency for preparation.
    (out/'dataset.yaml').write_text(json.dumps(dict(path=str(out),train='images/train',val='images/val',
        test='images/test',names=names),indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
