#!/usr/bin/env python3
"""Run selected CPU tests against exactly one source tree per subprocess.

The three trees remain independent implementations, not an integrated runtime.
This is a CPU correctness gate, not GPU or application qualification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SUITES = {
    'serving': ('', [
        'tests/test_completion_safe_launch.py',
        'tests/test_stale_lease_containment.py',
        'tests/test_nsdi_n1_runtime_contract.py',
    ]),
    'v4': ('research_sources/v4', [
        'tests/test_v4_transaction_contract.py',
        'tests/test_v4_authority_publication.py',
        'tests/test_v4_effect_once_journal.py',
    ]),
    'fabric': ('research_sources/fabric', [
        'tests/fabric/test_production_adapter_v1.py',
        'tests/fabric/test_transfer_adapter_v1.py',
        'tests/test_nsdi_execution_replay.py',
        'tests/test_nsdi_session_epoch.py',
    ]),
}
CHILD = '''
import json,pathlib,sys
root=pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root))
import torch,pytest
assert not torch.cuda.is_initialized()
class Counts:
    passed=0
    skipped=0
    def pytest_runtest_logreport(self,report):
        self.passed += report.when == 'call' and report.passed
        self.skipped += report.skipped
counts=Counts()
rc=pytest.main(['-q','-p','no:cacheprovider','--import-mode=importlib']+json.loads(sys.argv[2]),plugins=[counts])
checked=0
for name,module in tuple(sys.modules.items()):
    if name.split('.')[0] in {'djinn','tests','experiments'}:
        filename=getattr(module,'__file__',None)
        if filename:
            assert pathlib.Path(filename).resolve().is_relative_to(root), 'source import escaped: '+name
            checked+=1
assert not torch.cuda.is_initialized(), 'CPU smoke initialized CUDA'
assert counts.passed > 0 and counts.skipped == 0, 'CPU gate skipped tests or executed none'
print(json.dumps({'project_imports_checked':checked,'torch':torch.__version__,
                  'cuda_initialized':False,'passed':counts.passed}))
raise SystemExit(rc)
'''


def identity(base: Path) -> dict:
    result = {}
    for folder in ('djinn', 'tests', 'experiments'):
        for path in (base / folder).rglob('*.py'):
            if path.is_symlink() or not path.resolve().is_relative_to(base):
                raise ValueError('source escapes selected tree: ' + str(path))
            result[path.relative_to(base).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def run(source: str) -> None:
    rel, tests = SUITES[source]
    base = ROOT / rel
    before = identity(base)
    for test in tests:
        if test not in before:
            raise ValueError('missing CPU test: ' + test)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               PYTEST_DISABLE_PLUGIN_AUTOLOAD='1', PYTEST_PLUGINS='pytest_asyncio.plugin')
    for name in ('PYTHONPATH', 'HF_TOKEN', 'HUGGINGFACE_HUB_TOKEN', 'HUGGINGFACE_API_KEY'):
        env.pop(name, None)
    print('CPU source: ' + source, flush=True)
    completed = subprocess.run(
        [sys.executable, '-I', '-B', '-c', CHILD, str(base), json.dumps(tests)],
        cwd=base, env=env, timeout=180,
    )
    if identity(base) != before:
        raise RuntimeError('source changed during CPU gate')
    completed.check_returncode()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', choices=['all', *SUITES], default='all')
    args = parser.parse_args()
    for source in SUITES if args.source == 'all' else [args.source]:
        run(source)


if __name__ == '__main__':
    main()
