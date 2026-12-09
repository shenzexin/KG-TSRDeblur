"""Auditable training runner. Demo weights are NOT manuscript checkpoints."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--demo', action='store_true')
    p.add_argument('--data', type=Path, help='Directory with train/val/test.jsonl')
    p.add_argument('--config', default='configs/paper_reference.json')
    p.add_argument('--classes', type=int, default=20)
    p.add_argument('--epochs', type=int)
    p.add_argument('--init-steps', type=int)
    p.add_argument('--joint-steps', type=int)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cpu')
    p.add_argument('--amp', action='store_true', help='CUDA mixed precision for restoration stages')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    out = a.output.resolve()
    data = a.data.resolve() if a.data else out/'data'
    if out.exists() and any(out.iterdir()):
        p.error('Output must be empty; use a new directory to preserve previous runs')
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(root)
    env = os.environ.copy()
    env['OMP_NUM_THREADS'] = '2'
    # Also supports the portable embedded interpreter used for local validation.
    env['PYTHONPATH'] = str(root)
    commands = []
    def run(module, *args):
        cmd = [sys.executable, '-m', 'kg_tsrdeblur.' + module, *map(str, args)]
        commands.append(cmd)
        (out/'commands.json').write_text(json.dumps(commands, indent=2), encoding='utf-8')
        with (out/'execution.log').open('a', encoding='utf-8') as log:
            result = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'{module} failed: see {out / "execution.log"}')
        print(f'Completed {module}', flush=True)
    if a.demo:
        if a.data:
            p.error('--demo creates its own data; do not supply --data')
        run('prepare', 'toy', '--output', data)
        a.classes = 2
    elif not a.data:
        p.error('Supply --data or --demo')
    from kg_tsrdeblur.utils import ensure_split_disjoint
    for left, right in [('train','val'), ('train','test'), ('val','test')]:
        ensure_split_disjoint(data/f'{left}.jsonl', data/f'{right}.jsonl')
    common = ['--manifest', data/'train.jsonl', '--val-manifest', data/'val.jsonl',
              '--device', a.device, '--seed', a.seed]
    started = time.time()
    run('train_classifier', *common, '--classes', a.classes, '--epochs', a.epochs or (3 if a.demo else 100),
        '--batch-size', a.batch_size, '--output', out/'classifier')
    run('train', *common, '--config', a.config, '--stage', 'init',
        *(['--amp'] if a.amp else []),
        '--steps', a.init_steps or (30 if a.demo else 100000), '--batch-size', a.batch_size,
        '--validate-every', 10 if a.demo else 1000, '--output', out/'init')
    run('train', *common, '--stage', 'joint', '--init-checkpoint', out/'init/best_psnr.pt',
        *(['--amp'] if a.amp else []),
        '--classifier', out/'classifier/best.pt', '--steps', a.joint_steps or (20 if a.demo else 50000),
        '--batch-size', a.batch_size, '--validate-every', 10 if a.demo else 1000, '--output', out/'joint')
    evaluate = ['--manifest', data/'test.jsonl', '--classifier', out/'classifier/best.pt',
                '--classes', a.classes, '--device', a.device, '--batch-size', a.batch_size, '--role', 'test']
    run('evaluate', *evaluate, '--blurred-baseline', '--output', out/'baseline.json')
    run('evaluate', *evaluate, '--checkpoint', out/'joint/best_psnr.pt', '--output', out/'restored.json')
    row = json.loads((data/'test.jsonl').read_text(encoding='utf-8').splitlines()[0])
    run('infer', '--input', data/row['blur'], '--checkpoint', out/'joint/best_psnr.pt',
        '--device', a.device, '--output', out/'example_restored.png')
    run('benchmark', '--checkpoint', out/'joint/best_psnr.pt', '--device', a.device,
        '--iterations', 3, '--warmup', 1, '--output', out/'benchmark.json')
    def sha(path):
        digest = hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda: f.read(1024*1024), b''):
                digest.update(chunk)
        return digest.hexdigest()
    artifacts = {str(f.relative_to(out)): sha(f) for f in out.rglob('*.pt')}
    import torch
    report = dict(scope='synthetic software demonstration' if a.demo else 'user-data training; not automatically manuscript reproduction',
        source_commit='45b1259', arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
        seconds=time.time()-started, python=sys.version, torch=str(torch.__version__),
        cuda=torch.version.cuda, checkpoint_sha256=artifacts,
        manifest_sha256={s:sha(data/f'{s}.jsonl') for s in ['train','val','test']},
        baseline=json.loads((out/'baseline.json').read_text()),
        restored=json.loads((out/'restored.json').read_text()))
    (out/'run_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'Done: {out / "run_report.json"}', flush=True)


if __name__ == '__main__':
    main()
