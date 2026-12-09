"""Plot the recorded local validation chain; never inserts manuscript scores."""
import argparse
import json
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    os.environ.setdefault('MPLCONFIGDIR',str(a.root.resolve()/'runs/matplotlib-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=[]
    for offset,relative in [(0,'runs/local_pilot/init/validation.jsonl'),
                            (1000,'runs/validation_extension_amp/validation.jsonl'),
                            (6000,'runs/validation_convergence/validation.jsonl')]:
        path=a.root/relative
        if path.exists():
            for line in path.read_text().splitlines():
                row=json.loads(line)
                rows.append((offset+row['step'],row['psnr'],row['ssim']))
    baseline=json.loads((a.root/'runs/validation_baseline.json').read_text())
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),constrained_layout=True)
    for axis,column,label,base in [(axes[0],1,'PSNR (dB)',baseline['psnr_db']),
                                    (axes[1],2,'SSIM',baseline['ssim'])]:
        axis.plot([r[0] for r in rows],[r[column] for r in rows],marker='o',color='#126782',label='Validation checkpoint')
        axis.axhline(base,color='#b35c32',linestyle='--',label='Blurred input')
        axis.set(xlabel='Cumulative reconstruction iterations',ylabel=label)
        axis.grid(alpha=.2)
        axis.legend(fontsize=8)
    fig.suptitle('Local static-image protocol: validation only, fixed data and corruption')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(a.output,dpi=160)
    plt.close(fig)


if __name__=='__main__':
    main()
