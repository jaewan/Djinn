"""Source-bound CPU gate and one selected R9-X acquisition; no automatic reruns."""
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
sys.path[:0] = [str(HERE), str(FLEET)]
from fleet_common import REPO, capture, digest, identity, seal, verify, write_json
from incumbent import installed_sources
from public_resource_gate.run import TESTS, EXTERNAL, NATIVE, ORACLE

ROOT = REPO / 'artifacts/resubmission/20260909_r9x'
ARMS = ('djinn_park', 'incumbent_lmcache', 'incumbent_none')
LOCAL_FILES = ('run.py', 'audit.py', 'reduce.py', 'public_arm.py', 'incumbent.py', 'lineage.py',
    'compare.py', 'test_compare.py', 'test_run.py', 'test_audit.py', 'test_reduce.py',
    'test_public_arm.py', 'test_incumbent.py', 'test_lineage.py')
# One explicitly selected audit-only revision. The child serving arms, model,
# runtime, dependency sources, protocol and monitor are NOT in this allowlist.
VERIFICATION_REVISION_FILES = {str(HERE / name) for name in (
    'run.py', 'test_run.py', 'audit.py', 'test_audit.py',
    'reduce.py', 'test_reduce.py', 'compare.py', 'test_compare.py')}
# Populated only after review of the concrete named-observer repair. Exact
# before/after identities, not permission for arbitrary baseline edits. The old
# Djinn capture never ran the baseline worker; an old baseline cannot use this.
BASELINE_OBSERVER_REVISION = {
    str(HERE / 'incumbent.py'): (
        '429288d4ddbd9312971359bbf7554d1ae37f82cc7177e97db08c276e80ea24d9',
        'bfc52f810012349a2d11fed075de18e2de36a37c5a44fa47ac3bb35138796df9'),
    str(HERE / 'test_incumbent.py'): (
        '77a3f22effde55735e90c72e7a5d8ccc04d8a1c8a89c1aa2506cdf7ff6dd055d',
        '67dbabd573ceeab5e14ddccd3f007339addb8262c2df5c64c3ebb42d5e16270c'),
}
BASELINE_OBSERVER_ADDITIONS = {
    '/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-r7-incumbent-complete-py311/lib/python3.11/site-packages/vllm/v1/serial_utils.py':
        'd75c17a098231b2398cbdb7da6f9983e5b9229c0ba138b2874934d45fafd1f28',
    '/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-r7-incumbent-complete-py311/lib/python3.11/site-packages/vllm/utils/import_utils.py':
        '2fcdf700b98ccc749d8c27958701d69481466d5941fd6e43f169e921b009e841',
}


def read(path):
    from r9s_stage_gate import read_json
    return read_json(path)


def sources():
    paths = [*[HERE / name for name in LOCAL_FILES], HERE / 'PROTOCOL_R9X.md', *FLEET.glob('*.py'),
             *(REPO / 'djinn').rglob('*.py'), *[REPO / p for p in TESTS],
             *EXTERNAL, *installed_sources(),
             REPO / 'OSDI_Evaluation/resubmission_continuation/evidence.py']
    for folder in ('quick_pilot', 'service_projection', 'resource_lifecycle', 'public_resource_gate'):
        paths.extend((FLEET / folder).glob('*.py'))
    paths.append(FLEET / 'pressure/reduce_cell.py')
    return sorted(set(p.resolve() for p in paths))


def freeze():
    return {str(p): digest(p) for p in sources()}


def require(value, message):
    if not value:
        raise ValueError(message)


def source_bound(root, frozen):
    rows = read(root / 'source_manifest.json')['files']
    require(len({r['original'] for r in rows}) == len(rows), 'duplicate original source')
    indexed = {r['original']: r for r in rows}
    for path, sha in frozen.items():
        row = indexed.get(path, {})
        name = row.get('file')
        require(type(name) is str and (root / name).resolve().is_relative_to(root.resolve()),
                'missing/unsafe captured source: ' + path)
        require(row.get('sha256') == sha == digest(root / name), 'source freeze not bound: ' + path)
    return True


def source_compatibility(original, current, *, acquisition_arm=None):
    """Preserve original execution identity while separately qualifying readers."""
    require(type(original) is dict and bool(original) and type(current) is dict,
        'source inventory changed across auditor revision')
    added, removed = set(current) - set(original), set(original) - set(current)
    require(not removed, 'source inventory removed across revision')
    changed = {name for name in original if original[name] != current[name]}
    non_reader = changed - VERIFICATION_REVISION_FILES
    baseline_revision = bool(non_reader or added)
    if baseline_revision:
        require(acquisition_arm == 'djinn_park' and bool(BASELINE_OBSERVER_REVISION)
            and bool(BASELINE_OBSERVER_ADDITIONS), 'non-auditor/execution source or inventory changed')
        require(non_reader == set(BASELINE_OBSERVER_REVISION)
            and added == set(BASELINE_OBSERVER_ADDITIONS),
            'non-auditor/execution source or inventory changed: not the reviewed baseline observer revision')
        require(all((original[name], current[name]) == pair for name, pair in BASELINE_OBSERVER_REVISION.items())
            and all(current[name] == sha for name, sha in BASELINE_OBSERVER_ADDITIONS.items()),
            'baseline observer revision differs from exact reviewed bytes')
    result = {'valid': True, 'changed_verification_paths': sorted(changed & VERIFICATION_REVISION_FILES),
        'original_source_lock_sha256': identity(original), 'current_source_lock_sha256': identity(current),
        'inner_arms_runtime_protocol_monitor_dependencies_unchanged': not baseline_revision,
        'scope': 'R9-X audit-only revision; not identity of the whole executed checkout'}
    if baseline_revision:
        result['scope'] = ('Original Djinn public execution preserved; separately reviewed baseline-observer '
            'repair and two baseline dependency captures. Not a whole-checkout identity claim.')
        result['nonexecuted_baseline_revision'] = {
            'original_acquisition_arm': acquisition_arm,
            'exact_changed_paths': sorted(non_reader), 'exact_added_paths': sorted(added),
            'reason': 'named allocator observation instead of rejected callable serialization; no serving-policy change'}
    return result


def runner_body_unchanged(root):
    """Only named verification helpers may change, not the launch environment.

    Comparing just ``main`` would miss a changed import or module constant used
    by that same body. Protect the complete remaining module, including source
    selection, CPU qualification, and the ``__main__`` entry point.
    """
    import ast
    original = str(HERE / 'run.py')
    rows = [r for r in read(root / 'source_manifest.json')['files'] if r['original'] == original]
    require(len(rows) == 1, 'original runner missing')
    def bodies(text):
        tree = ast.parse(text)
        gate_helpers = {'source_compatibility', 'runner_body_unchanged', 'previous_gate'}
        def verification_only(node):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return node.name in gate_helpers
            return (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in {'VERIFICATION_REVISION_FILES',
                    'BASELINE_OBSERVER_REVISION', 'BASELINE_OBSERVER_ADDITIONS'})
        tree.body = [node for node in tree.body if not verification_only(node)]
        return ast.dump(tree, include_attributes=False)
    require(bodies((root / rows[0]['file']).read_text()) == bodies(Path(original).read_text()),
            'runner acquisition/environment/source-selection body changed')
    return True


def cpu_gate(path, frozen):
    require(path is not None, 'matching CPU capture required')
    path = path.resolve()
    verify(path)
    result = read(path / 'result.json')
    require(result.get('stage') == 'cpu' and result.get('returncode') == 0
        and type(result.get('returncode')) is int and result.get('passed') is True
        and result.get('frozen_sources') == frozen and not (path / 'failure.json').exists()
        and read(path / 'source_check.json') == {'unchanged': True, 'changed': []},
        'CPU capture failed or stale')
    source_bound(path, frozen)
    require(result.get('prerequisites', {}).get('qualified') is True, 'CPU prerequisite check failed')
    return {'capture': str(path), 'manifest_sha256': digest(path / 'manifest.json')}


def previous_gate(path, arm, frozen):
    if arm == ARMS[0]:
        require(path is None, 'first arm cannot import a prior timing')
        return None
    require(path is not None, 'qualified immediately preceding new arm required')
    path = path.resolve()
    verify(path)
    result = read(path / 'reduction.json')
    require(result.get('qualified') is True and result.get('arm') == ARMS[ARMS.index(arm) - 1]
        and result.get('source_manifests_verified') is True
        and result.get('frozen_sources') == frozen, 'wrong/unqualified/stale predecessor')
    source = Path(result['source_capture']).resolve()
    require(source.parent == ROOT, 'predecessor is not a new R9-X acquisition')
    verify(source)
    require(digest(source / 'manifest.json') == result['source_manifest_sha256'], 'predecessor seal mismatch')
    original = read(source / 'result.json')
    previous_frozen = original.get('frozen_sources')
    source_compatibility(previous_frozen, frozen, acquisition_arm=result['arm'])
    source_bound(source, previous_frozen)
    runner_body_unchanged(source)
    require(original.get('arm') == original.get('stage') == result['arm']
        and result.get('acquisition_frozen_sources') == previous_frozen
        and read(source / 'source_check.json') == {'unchanged': True, 'changed': []}
        and not (source / 'failure.json').exists(), 'predecessor acquisition failed or differs')
    from resource_lifecycle.audit import monitor_facts
    status = read(source / 'worker.status.json')
    events = [json.loads(line) for line in (source / 'worker.events.jsonl').read_text().splitlines() if line]
    require(status == original.get('monitor') and monitor_facts(status, events)['monitor_valid'],
            'predecessor external monitor does not qualify')
    return {'audit': str(path), 'audit_manifest_sha256': digest(path / 'manifest.json'),
            'capture': str(source), 'manifest_sha256': result['source_manifest_sha256']}


def device_record():
    command = ['nvidia-smi', '--query-gpu=name,uuid,memory.total', '--format=csv,noheader,nounits']
    raw = subprocess.check_output(command, text=True, timeout=5)
    rows = [line.split(',') for line in raw.splitlines() if line.strip()]
    require(len(rows) == 1 and len(rows[0]) == 3, 'selected single A40 only')
    name, uuid, total = [v.strip() for v in rows[0]]
    require(name == 'NVIDIA A40', 'wrong selected GPU')
    return {'name': name, 'uuid': uuid, 'total_bytes': int(float(total) * 2**20),
            'reported_unit': 'MiB', 'identity_source': command}


def imported_cpu(out):
    """Reproduce the55 na1 checks plus the previously unavailable Torch check.

    Execute only the unchanged CPU exports, no imported launch path. No caches
    or temporary files are written into the sealed import.
    """
    parent = ROOT / 'na1_handoff_v1'
    verify(parent)
    before = digest(parent / 'manifest.json')
    packet = parent / 'na1_packet'
    command = [sys.executable, '-B', '-m', 'unittest', '-v', 'test_preflight',
        'test_mutations', 'test_score_extension', 'test_r9s_oracle', 'test_r9s_histories', 'test_reduce_cell']
    with (out / 'imported_cpu.log').open('x') as log:
        result = subprocess.run(command, cwd=packet / 'package', stdout=log, stderr=subprocess.STDOUT,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
                OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                PYTHONPATH=os.pathsep.join(map(str, (packet / 'package',
                    packet / 'sources/OSDI_Evaluation/resubmission_fleet',
                    packet / 'sources/OSDI_Evaluation/resubmission_fleet/pressure')))))
    verify(parent)
    require(before == digest(parent / 'manifest.json'), 'sealed na1 import changed during CPU reproduction')
    return {'command': command, 'returncode': result.returncode, 'passed': result.returncode == 0,
            'import_manifest_sha256': before, 'scope': 'CPU only; no launch authority inferred'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('cpu', *ARMS))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cpu-gate', type=Path)
    parser.add_argument('--gate', type=Path)
    args = parser.parse_args()
    require(args.out.resolve().parent == ROOT and not args.out.is_symlink(), 'selected fresh R9-X root only')
    frozen = freeze()
    out = capture(args.out.resolve(), extra=sources())
    try:
        from lineage import prior_lineage
        prerequisites = prior_lineage()
        write_json(out / 'prerequisites.json', prerequisites)
        require(prerequisites.get('qualified') is True, 'role-specific prerequisites do not qualify')
        source_bound(out, frozen)
        if args.stage == 'cpu':
            command = [sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--import-mode=importlib',
                str(HERE), str(FLEET / 'public_resource_gate'),
                str(FLEET / 'quick_pilot/test_monitor.py'), *TESTS]
            with (out / 'tests.log').open('x') as log:
                status = subprocess.run(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
                        OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1'))
            imported = imported_cpu(out)
            returned = status.returncode or imported['returncode']
            write_json(out / 'result.json', dict(stage='cpu', passed=returned == 0,
                returncode=returned, command=command, main_returncode=status.returncode, frozen_sources=frozen,
                prerequisites=prerequisites, imported_cpu=imported))
            return returned
        cpu = cpu_gate(args.cpu_gate, frozen)
        preceding = previous_gate(args.gate, args.stage, frozen)
        for root in (NATIVE, ORACLE):
            verify(root)
        from quick_pilot.monitor import Config, run
        if args.stage == 'djinn_park':
            command = [sys.executable, '-B', str(HERE / 'public_arm.py'), 'run', '--out', str(out / 'acquisition'),
                       '--reference', str(NATIVE), '--oracle', str(ORACLE)]
        else:
            command = [sys.executable, '-B', str(HERE / 'incumbent.py'), 'run', '--out', str(out / 'acquisition'),
                       '--fixture', str(NATIVE / 'fixture.json'), '--connector', args.stage.removeprefix('incumbent_')]
        write_json(out / 'attempt.json', {'arm': args.stage, 'capture_id': out.name,
            'run_id': out.name, 'started_ns': time.monotonic_ns(), 'clock_host': socket.gethostname(),
            'clock_boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            'device_identity': device_record(), 'command': command,
            'source_lock_sha256': identity(frozen), 'timings_reused_from': None})
        status = run(command, out / 'worker.log', config=Config(timeout=1500),
            extra_env=dict(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1',
                OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1'))
        write_json(out / 'result.json', dict(stage=args.stage, arm=args.stage, command=command, monitor=status,
            acquisition_completed=status['valid_capture'], qualification_inferred=False, frozen_sources=frozen,
            cpu_gate=cpu, prerequisite=preceding, prerequisites=prerequisites,
            protocol_sha256=digest(HERE / 'PROTOCOL_R9X.md'),
            fixture_sha256=identity(read(NATIVE / 'fixture.json')),
            reference_manifest_sha256=digest(NATIVE / 'manifest.json'),
            oracle_manifest_sha256=digest(ORACLE / 'manifest.json')))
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
            raise RuntimeError('source changed during packet stage: ' + repr(changed))


if __name__ == '__main__':
    raise SystemExit(main())
