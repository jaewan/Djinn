"""Print or execute a frozen native/public qualification; never retry an arm."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

try:
    from .acquisition_contract import REPO, load, verify_checkpoint, verify_sources
except ImportError:
    from acquisition_contract import REPO, load, verify_checkpoint, verify_sources


def plan(args, contract):
    base = Path(__file__).resolve().parent
    root = Path(args.out_root).resolve()
    common = ['--snapshot', str(Path(args.snapshot).resolve()), '--model', contract['model']['id'],
              '--revision', contract['model']['revision'], '--tokens', str(contract['endpoint']['generated_tokens']),
              '--verified-checkpoint', str(Path(args.checkpoint_receipt).resolve())]
    binding = ['--contract', str(Path(args.contract).resolve()), '--contract-sha256', args.contract_sha256]
    guard = [sys.executable, '-B', str(base/'guard.py'), *binding,
             '--timeout-s', str(contract['guard']['timeout_s']), '--limit-mode', contract['guard']['mode']]
    if contract['guard']['mode'] == 'committed':
        guard += ['--committed-limit-gib', str(contract['guard']['limit_bytes'] / 2**30)]
    p = contract['placement']
    jobs = [dict(label='native', argv=[*guard, '--runner', 'native', '--log-dir', str(root/'native_guard'), '--',
        *common, '--gpu-gib', str(p['native_gpu_bytes']/2**30), '--cpu-gib', str(p['native_cpu_bytes']/2**30),
        '--out', str(root/'native')])]
    for mode in args.modes:
        if mode not in contract['public_modes']:
            raise ValueError('requested mode is outside the frozen contract')
        flags = ['--physical-use'] if mode == 'physical' else (['--service-profile'] if mode == 'profile' else [])
        public = root/('public_' + mode)
        public_guard = root/('public_' + mode + '_guard')
        jobs.append(dict(label=mode, argv=[*guard, '--runner', 'public', '--log-dir', str(public_guard), '--',
            *common, '--ring-gib', str(p['ring_bytes']/2**30), '--host-backing', p['host_backing'],
            '--resident-aliases', p['resident_aliases'], *flags, '--out', str(public)]))
        jobs.append(dict(label=mode + '_reduce', argv=[sys.executable, '-B', str(base/'public_reduce.py'),
            *binding, '--schema', '5', '--snapshot', str(Path(args.snapshot).resolve()),
            '--public', str(public), '--native', str(root/'native'), '--public-guard', str(public_guard),
            '--native-guard', str(root/'native_guard'), '--out', str(root/(mode + '_comparison_v5.json'))]))
    return jobs


def main(argv=None):
    p = argparse.ArgumentParser()
    for key in ('contract', 'contract-sha256', 'snapshot', 'checkpoint-receipt', 'out-root'):
        p.add_argument('--' + key, required=True)
    p.add_argument('--modes', nargs='+', choices=['normal', 'physical', 'profile'], default=['normal', 'physical'])
    p.add_argument('--execute', action='store_true', help='launch sequential guarded GPU acquisitions; otherwise print commands only')
    args = p.parse_args(argv)
    if len(args.modes) != len(set(args.modes)):
        raise ValueError('duplicate modes would overwrite/retry a capture')
    contract = load(args.contract, args.contract_sha256)
    verify_checkpoint(contract, json.loads(Path(args.checkpoint_receipt).read_text()))
    jobs = plan(args, contract)
    if not args.execute:
        print(json.dumps(dict(execute=False, contract_sha256=args.contract_sha256, jobs=jobs), indent=2))
        return 0
    for role in ('public', 'native'):
        verify_sources(contract, role)
    root = Path(args.out_root); root.mkdir(parents=True, exist_ok=False)
    (root/'commands.json').write_text(json.dumps(jobs, indent=2))
    env = dict(os.environ, PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE='1')
    results = []
    for job in jobs:
        with (root/(job['label'] + '_launch.log')).open('x') as output:
            result = subprocess.run(job['argv'], cwd=REPO, env=env, stdout=output, stderr=subprocess.STDOUT)
        results.append(dict(label=job['label'], returncode=result.returncode))
        (root/'execution_results.json').write_text(json.dumps(results, indent=2))
        if result.returncode:
            print(json.dumps(dict(status='STOPPED_NO_RETRY', failed_job=job['label'])))
            return result.returncode
    print(json.dumps(dict(status='QUALIFIED_UNDER_CONTRACT', results=results)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
