"""Fresh source-bound R9-Y CPU gate/acquisitions; no automatic reruns."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
FLEET = HERE.parent
sys.path.insert(0, str(FLEET))
from small_matched import run as xrun
from small_matched import compare as xcompare
from fleet_common import REPO, capture, digest, identity, seal, verify, write_json

ROOT = REPO / 'artifacts/resubmission/20260909_r9y'
ARMS = ('djinn_park', 'incumbent_lmcache')
LOCAL_FILES = ('run.py', 'test_run.py', 'audit.py', 'test_audit.py',
    'sink.py', 'test_sink.py', 'public_arm.py', 'test_public_arm.py',
    'incumbent.py', 'test_incumbent.py', 'reduce.py', 'test_reduce.py')
NATIVE, ORACLE = xrun.NATIVE, xrun.ORACLE
SCORE_EXTENSION = xrun.ROOT / 'lmcache_score_extension_v1'
read, require, source_bound, device_record = xrun.read, xrun.require, xrun.source_bound, xrun.device_record


def sources():
    return sorted(set(xrun.sources() + [HERE / name for name in LOCAL_FILES]
        + [HERE / 'PROTOCOL_R9Y.md', xrun.HERE / 'CLOSURE_R9X_20260909.json',
           xrun.HERE / 'extend_scores.py', xrun.HERE / 'test_extend_scores.py']))


def freeze():
    return {str(path): digest(path) for path in sources()}


def prior_x():
    """Recompute the qualified X block; performance is NEVER a Y observation."""
    audits = [xrun.ROOT / name for name in ('djinn_audit_v3', 'lmcache_audit_v2', 'none_audit_v1')]
    result = xcompare.reduce_audit_captures(audits, selected_root=xrun.ROOT, expected_frozen=xrun.freeze())
    require(result['qualified'] is True, 'unchanged qualified R9-X prerequisite required')
    closed = read(xrun.HERE / 'CLOSURE_R9X_20260909.json')
    require(closed.get('packet') == 'R9-X' and closed.get('backup_verified') is True
        and closed.get('copy_only') is True and closed.get('scope', {}).get('all_runtime_unchanged') is True,
        'R9-X custody receipt missing/failed')
    verify(SCORE_EXTENSION)
    from resource_lifecycle.audit import monitor_facts
    require(read(SCORE_EXTENSION / 'result.json').get('qualified') is True
        and not (SCORE_EXTENSION / 'failure.json').exists(), 'score-extension parent failed')
    status = read(SCORE_EXTENSION / 'oracle.status.json')
    events = [json.loads(row) for row in (SCORE_EXTENSION / 'oracle.events.jsonl').read_text().splitlines() if row]
    require(monitor_facts(status, events)['monitor_valid'], 'score-extension parent monitor failed')
    copied = [row for row in closed['captures'] if row['source'] == str(SCORE_EXTENSION)]
    require(len(copied) == 1 and copied[0]['manifest_sha256'] == digest(SCORE_EXTENSION / 'manifest.json'),
        'score-extension selection/monitor parent missing from custody')
    return dict(qualified=True, source_lock_sha256=identity(xrun.freeze()),
        evidence=result['verified_manifests'], closure_sha256=digest(xrun.HERE / 'CLOSURE_R9X_20260909.json'),
        extension_parent_sha256=digest(SCORE_EXTENSION / 'manifest.json'),
        scope='prior correctness/custody only; no R9-X timing imported')


def cpu_gate(path, frozen):
    checked = xrun.cpu_gate(path, frozen)
    result = read(Path(checked['capture']) / 'result.json')
    require(result.get('packet') == 'R9-Y', 'R9-Y CPU gate required')
    return checked


def previous_gate(path, arm, frozen):
    require(arm in ARMS, 'unknown R9-Y arm')
    if arm == ARMS[0]:
        require(path is None, 'first arm cannot import a prior timing')
        return None
    require(path is not None, 'new qualified Djinn audit required')
    path = Path(path)
    require(not path.is_symlink() and path.absolute() == path.resolve()
        and path.parent == ROOT, 'fresh R9-Y predecessor required')
    verify(path)
    result = read(path / 'reduction.json')
    require(result.get('schema') == 'r9y-cell-audit/1' and result.get('arm') == ARMS[0]
        and result.get('qualified') is True and result.get('failures') == []
        and result.get('source_manifests_verified') is True and result.get('frozen_sources') == frozen,
        'unqualified or stale R9-Y predecessor')
    source_bound(path, frozen)
    source = Path(result['source_capture'])
    require(source.parent == ROOT and not source.is_symlink() and source.absolute() == source.resolve(),
        'predecessor is not a fresh R9-Y acquisition')
    verify(source)
    require(digest(source / 'manifest.json') == result.get('source_manifest_sha256'), 'predecessor seal differs')
    original, attempt = read(source / 'result.json'), read(source / 'attempt.json')
    require(original.get('packet') == 'R9-Y' and original.get('arm') == original.get('stage') == ARMS[0]
        and original.get('frozen_sources') == frozen and attempt == result.get('attempt')
        and attempt.get('capture_id') == attempt.get('run_id') == source.name
        and attempt.get('command') == original.get('command')
        and attempt.get('source_lock_sha256') == identity(frozen)
        and attempt.get('timings_reused_from', 'missing') is None
        and read(source / 'source_check.json') == {'unchanged': True, 'changed': []}
        and not (source / 'failure.json').exists(), 'predecessor acquisition mismatch/failure')
    source_bound(source, frozen)
    require(cpu_gate(Path(original['cpu_gate']['capture']), frozen) == original['cpu_gate'], 'prior CPU binding differs')
    expected = {'monitor', 'output', 'lifecycle', 'execution', 'shutdown', 'owner_files', 'processes', 'endpoints', 'evidence'}
    parts = result.get('parts', {})
    require(set(parts) == expected and all(p.get('valid', p.get('monitor_valid', False)) is True for p in parts.values()),
        'predecessor missing independent obligation')
    for location, sha in result['source_manifests'].items():
        verify(Path(location))
        require(digest(Path(location) / 'manifest.json') == sha, 'predecessor bound evidence changed')
    from resource_lifecycle.audit import monitor_facts
    status = read(source / 'worker.status.json')
    events = [json.loads(row) for row in (source / 'worker.events.jsonl').read_text().splitlines() if row]
    require(status == original['monitor'] and monitor_facts(status, events)['monitor_valid'], 'predecessor monitoring failed')
    return dict(audit=str(path), audit_manifest_sha256=digest(path / 'manifest.json'),
        capture=str(source), manifest_sha256=digest(source / 'manifest.json'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prework', 'cpu', *ARMS))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cpu-gate', type=Path)
    parser.add_argument('--gate', type=Path)
    args = parser.parse_args()
    require(not args.out.is_symlink() and args.out.absolute() == args.out.resolve()
        and args.out.parent == ROOT, 'fresh canonical selected R9-Y root required')
    if args.stage == 'prework':
        out = capture(args.out, extra=[*xrun.sources(), *xrun.HERE.glob('*.py'), *xrun.HERE.glob('*.md'),
            xrun.HERE / 'CLOSURE_R9X_20260909.json'])
        seal(out)
        print(json.dumps({'prework': str(out), 'manifest_sha256': digest(out / 'manifest.json')}))
        return 0
    frozen = freeze()
    out = capture(args.out, extra=sources())
    try:
        prerequisites = prior_x()
        write_json(out / 'prerequisites.json', prerequisites)
        source_bound(out, frozen)
        if args.stage == 'cpu':
            command = [sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--import-mode=importlib',
                str(HERE), str(xrun.HERE), str(FLEET / 'public_resource_gate'),
                str(FLEET / 'quick_pilot/test_monitor.py')]
            with (out / 'tests.log').open('x') as log:
                returned = subprocess.run(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
                        OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')).returncode
            write_json(out / 'result.json', dict(packet='R9-Y', stage='cpu', passed=returned == 0,
                returncode=returned, command=command, frozen_sources=frozen, prerequisites=prerequisites))
            return returned
        cpu = cpu_gate(args.cpu_gate, frozen)
        preceding = previous_gate(args.gate, args.stage, frozen)
        from quick_pilot.monitor import Config, run
        if args.stage == 'djinn_park':
            command = [sys.executable, '-B', str(HERE / 'public_arm.py'), 'run', '--out', str(out / 'acquisition'),
                '--reference', str(NATIVE), '--oracle', str(ORACLE)]
        else:
            command = [sys.executable, '-B', str(HERE / 'incumbent.py'), 'run', '--out', str(out / 'acquisition'),
                '--fixture', str(NATIVE / 'fixture.json'), '--connector', 'lmcache']
        write_json(out / 'attempt.json', dict(arm=args.stage, packet='R9-Y', capture_id=out.name, run_id=out.name,
            started_ns=time.monotonic_ns(), clock_host=socket.gethostname(),
            clock_boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            device_identity=device_record(), command=command, source_lock_sha256=identity(frozen), timings_reused_from=None))
        status = run(command, out / 'worker.log', config=Config(timeout=1500),
            extra_env=dict(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1',
                OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1'))
        write_json(out / 'result.json', dict(packet='R9-Y', stage=args.stage, arm=args.stage, command=command,
            monitor=status, acquisition_completed=status['valid_capture'], qualification_inferred=False,
            frozen_sources=frozen, cpu_gate=cpu, prerequisite=preceding, prerequisites=prerequisites,
            protocol_sha256=digest(HERE / 'PROTOCOL_R9Y.md'), fixture_sha256=identity(read(NATIVE / 'fixture.json')),
            reference_manifest_sha256=digest(NATIVE / 'manifest.json'), oracle_manifest_sha256=digest(ORACLE / 'manifest.json')))
        return 0 if status['valid_capture'] else 2
    except BaseException as exc:
        write_json(out / 'failure.json', dict(error=repr(exc)))
        raise
    finally:
        after = freeze()
        changed = sorted(k for k in set(frozen) | set(after) if frozen.get(k) != after.get(k))
        write_json(out / 'source_check.json', dict(unchanged=not changed, changed=changed))
        seal(out)
        if changed:
            raise RuntimeError('source changed during packet: ' + repr(changed))


if __name__ == '__main__':
    raise SystemExit(main())
