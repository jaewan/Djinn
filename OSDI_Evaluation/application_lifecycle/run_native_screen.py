#!/usr/bin/env python3
"""Record sequential native SAM2 acquisitions without changing shared assets."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--assets', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--mode', choices=['diagnostic', 'latency'], required=True)
    p.add_argument('--arms', nargs='+', choices=['resident', 'offload', 'phase', 'offload_phase', 'offload_drop_cache'], required=True)
    p.add_argument('--repeat', type=int, default=1)
    p.add_argument('--frames', type=int, default=200)
    p.add_argument('--correction-frame', type=int, default=150)
    p.add_argument('--synchronize-offload-consolidation', action='store_true')
    p.add_argument('--scenario', choices=['late_correction', 'same_frame_refinement'], default='late_correction')
    a = p.parse_args()
    if a.scenario == 'same_frame_refinement':
        a.frames, a.correction_frame = 1, 0
    a.out.mkdir(parents=True, exist_ok=False)
    here = Path(__file__).resolve().parent
    source = a.out / 'source'
    source.mkdir()
    hashes = {}
    for f in sorted(here.glob('*.py')):
        data = f.read_bytes()
        (source / f.name).write_bytes(data)
        hashes[f.name] = hashlib.sha256(data).hexdigest()
    (a.out / 'source_hashes.json').write_text(json.dumps(hashes, indent=2)+'\n')
    env = dict(os.environ, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', PYTHONDONTWRITEBYTECODE='1')
    for rep in range(a.repeat):
        arms = a.arms if rep % 2 == 0 else list(reversed(a.arms))
        for arm in arms:
            name = f'{rep:02d}_{arm}'
            cmd = [sys.executable, str(source / 'sam2_native.py'),
                   '--sam2-repo', str(a.assets/'sam2'), '--model-config', 'configs/sam2.1/sam2.1_hiera_t.yaml',
                   '--checkpoint', str(a.assets/'checkpoints/sam2.1_hiera_tiny.pt'),
                   '--video', str(a.assets/'videos/bedroom'), '--output', str(a.out/f'{name}.json'),
                   '--mode', a.mode, '--initial-point', '210', '350', '1',
                   '--correction-frame', str(a.correction_frame), '--correction-point', '82', '410', '0',
                   '--frame-count', str(a.frames)]
            if a.scenario == 'same_frame_refinement':
                point = cmd.index('--correction-point')
                cmd[point+1:point+4] = ['210', '350', '1']
                cmd += ['--correction-point', '250', '220', '1']
            if arm in ('offload', 'offload_phase', 'offload_drop_cache'):
                cmd.append('--offload-state')
            if arm == 'offload_drop_cache':
                cmd.append('--drop-idle-cache')
            if arm in ('phase', 'offload_phase'):
                cmd.append('--phase-park')
            if a.synchronize_offload_consolidation:
                cmd.append('--synchronize-offload-consolidation')
            record = {'command': cmd, 'env_overrides': {k:env[k] for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','PYTHONDONTWRITEBYTECODE']}, 'start':time.time()}
            path = a.out/f'{name}.command.json'
            path.write_text(json.dumps(record,indent=2)+'\n')
            print(f'RUN {name}', flush=True)
            with (a.out/f'{name}.log').open('w') as log:
                proc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
            record.update(returncode=proc.returncode, end=time.time())
            path.write_text(json.dumps(record,indent=2)+'\n')
            print(f'END {name} rc={proc.returncode}',flush=True)
            if proc.returncode:
                raise SystemExit(proc.returncode)


if __name__ == '__main__':
    main()
