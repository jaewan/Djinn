"""Single-stage R9-U acquisition; no implicit next stage, repeat or matrix."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
FLEET = HERE.parent
QUICK = FLEET/'quick_pilot'
sys.path[:0] = [str(HERE), str(FLEET), str(QUICK)]
from fleet_common import REPO, capture, digest, seal, verify, write_json

QWEN_SOURCE = Path(sys.prefix)/'lib/python3.11/site-packages/transformers/models/qwen2/modeling_qwen2.py'
TESTS = [
    'tests/test_generation_projection.py',
    'tests/test_generation_projection_plumbing.py',
    'tests/test_generation_workspace.py',
    'tests/test_generation_boundary_contract.py',
    'tests/test_generation_eos_accounting.py',
    'tests/test_generation_input_scope.py',
    'tests/test_generation_option_refusal.py',
    'tests/test_gpu_reservation.py',
    'tests/test_hybrid_executor_kv_residency.py',
]


def sources():
    return sorted(set([*HERE.glob('*.py'), *HERE.glob('*.md'),
        *QUICK.glob('*.py'), *FLEET.glob('*.py'), *(REPO/'djinn').rglob('*.py'),
        *[REPO/p for p in TESTS], QWEN_SOURCE]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('cpu','smoke'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cpu-gate', type=Path)
    args = parser.parse_args()
    frozen = {str(p):digest(p) for p in sources()}
    out = capture(args.out.resolve(), extra=sources())
    try:
        if args.stage == 'cpu':
            command = [sys.executable,'-B','-m','pytest','-q','-p','no:cacheprovider',str(HERE),
                       str(QUICK/'test_monitor.py'), *TESTS]
            with (out/'tests.log').open('x') as log:
                result = subprocess.run(command,cwd=REPO,stdout=log,stderr=subprocess.STDOUT,
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',
                        MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'))
            write_json(out/'result.json',dict(stage='cpu',command=command,returncode=result.returncode,
                passed=result.returncode==0,frozen_sources=frozen))
            return result.returncode
        if args.cpu_gate is None:
            raise ValueError('GPU smoke requires a current captured CPU gate')
        verify(args.cpu_gate)
        gate=json.loads((args.cpu_gate/'result.json').read_text())
        if gate.get('passed') is not True or gate['frozen_sources'] != frozen:
            raise ValueError('CPU gate failed/stale; no GPU launched')
        from monitor import Config, run
        reference=REPO/'artifacts/resubmission/20260908_r9s/native_workload_8192_v2'
        verify(reference)
        command=[sys.executable,'-B',str(HERE/'public_smoke.py'),'run',
                 '--out',str(out/'acquisition'),'--reference',str(reference)]
        observed=run(command,out/'worker.log',config=Config(timeout=900),
            extra_env=dict(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                           PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1'))
        write_json(out/'result.json',dict(stage='smoke',command=command,monitor=observed,
            acquisition_completed=observed['valid_capture'],qualification_inferred=False,
            frozen_sources=frozen,cpu_gate=str(args.cpu_gate.resolve()),
            cpu_gate_manifest=digest(args.cpu_gate/'manifest.json')))
        return 0 if observed['valid_capture'] else 2
    except BaseException as exc:
        write_json(out/'failure.json',dict(error=repr(exc)))
        raise
    finally:
        now={str(p):digest(p) for p in sources()}
        changed=sorted(p for p in set(frozen)|set(now) if frozen.get(p)!=now.get(p))
        write_json(out/'source_check.json',dict(unchanged=not changed,changed=changed))
        seal(out)
        if changed:
            raise RuntimeError('sources changed during acquisition: '+repr(changed))


if __name__ == '__main__':
    raise SystemExit(main())
