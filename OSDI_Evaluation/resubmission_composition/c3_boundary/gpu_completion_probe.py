"""Tiny real-CUDA failure-fence control, not a workload/performance experiment.

Positive calls the live production method. The counterfactual loads only the
pre-repair execute_state_program function from its sealed source copy, using
current globals and the current pure executor. It is not a historical full build.
The controlled sleep makes already-queued work observable, not representative.
Existing borrow events protect cleanup even in the pre-fence control.
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(REPO), str(HERE), str(REPO / 'OSDI_Evaluation/resubmission_continuation')]
from evidence import digest, verify, write_json

PREWORK = REPO / 'artifacts/resubmission/20260909_c3_repair/prework_v1'
PREWORK_SHA256 = '804117ab19b89bfae7d9ba00f1eb40d9ba5077be0d66ca6dade53d766f83167e'
PREFENCE_SHA256 = '090aeba797325b676076b38e6b1f0757c247856774532b58540ba0118303eeb1'
CYCLES = 600_000_000


def prefence_function():
    from djinn.server import state_program_executor as live
    if digest(PREWORK / 'manifest.json') != PREWORK_SHA256:
        raise ValueError('pre-repair source capture identity changed')
    verify(PREWORK)
    path = PREWORK / 'executed_source/djinn/server/state_program_executor.py'
    entries = json.loads((PREWORK / 'source_manifest.json').read_text())['files']
    entry, = [e for e in entries if e['file'] == str(path.relative_to(PREWORK))]
    if digest(path) != entry['sha256'] or entry['sha256'] != PREFENCE_SHA256:
        raise ValueError('copied pre-fence source drift')
    tree = ast.parse(path.read_text(), filename=str(path))
    node, = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'execute_state_program']
    namespace = dict(vars(live))
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['execute_state_program'], entry['sha256']


def collect():
    import torch
    from probe import request_for
    from djinn.server.state_program_executor import execute_state_program, InvalidStateProgram
    from djinn.server.persistent_state_store import PersistentStateStore
    from djinn.server.subgraph_executor import SubgraphExecutor

    if not torch.cuda.is_available():
        raise RuntimeError('a real CUDA device is required, not a skipped qualification')
    torch.set_num_threads(1)
    store = PersistentStateStore(device=torch.device('cuda:0'), session_manager=None)
    store.persist(state_id='a', session_id='A', tensor=torch.tensor([1., 2.]))
    store.persist(state_id='unrelated', session_id='B', tensor=torch.tensor([7.]))
    executor = SubgraphExecutor(0)
    stream = torch.cuda.Stream()
    old, old_sha = prefence_function()
    pure = request_for('pure_failure')
    report = dict(schema='c3-completion-probe/1', cycles=CYCLES,
        device=torch.cuda.get_device_name(0), torch=torch.__version__,
        prefence_source_sha256=old_sha, prework_manifest_sha256=PREWORK_SHA256,
        control_scope='copied pre-fence function, current globals and pure executor',
        mutation_cases=[], completion_cases=[], cleaned=False)
    try:
        for name in ('inplace_failure', 'view_inplace_failure'):
            error = None
            try:
                execute_state_program(store=store, executor=executor, request=request_for(name))
            except InvalidStateProgram as exc:
                error = dict(type=type(exc).__name__, message=str(exc))
            value, version = store.read_versioned(state_id='a', session_id='A')
            report['mutation_cases'].append(dict(case=name, error=error,
                value=value.tolist(), version=version, receipts=len(store._transition_receipts),
                subgraphs=executor.stats['subgraphs_executed']))
        # Warm exactly the pure add -> invalid-view path before the delay control.
        for function in (old, execute_state_program):
            try:
                function(store=store, executor=executor, request=pure)
            except RuntimeError as exc:
                if "shape '[3]' is invalid" not in str(exc):
                    raise
            else:
                raise AssertionError('pure failure control did not fail')
        torch.cuda.synchronize()
        for name, function in (('prefence_control', old), ('applied_runtime', execute_state_program)):
            error = None
            with torch.cuda.stream(stream):
                marker = torch.cuda.Event()
                torch.cuda._sleep(CYCLES)
                marker.record(stream)
                pending_before = not marker.query()
                try:
                    function(store=store, executor=executor, request=pure)
                except RuntimeError as exc:
                    error = dict(type=type(exc).__name__, message=str(exc))
                # Observe before any tensor readback or cleanup can synchronize.
                completed_at_return = marker.query()
            stream.synchronize()  # Both arms always drain before inspection/close.
            value, version = store.read_versioned(state_id='a', session_id='A')
            other, other_version = store.read_versioned(state_id='unrelated', session_id='B')
            report['completion_cases'].append(dict(case=name, error=error,
                pending_before=pending_before, completed_at_return=completed_at_return,
                value=value.tolist(), version=version, other=other.tolist(),
                other_version=other_version, receipts=len(store._transition_receipts),
                active_borrows=store._entries['a'].active_borrows))
    finally:
        stream.synchronize()
        store.release_session('A')
        store.release_session('B')
        report.update(entries_after_close=store.stats()['entries'], cleaned=True)
    return report


def assess(report):
    checks = {'schema': report.get('schema') == 'c3-completion-probe/1',
        'fixed_source': report.get('prework_manifest_sha256') == PREWORK_SHA256,
        'fixed_function': report.get('prefence_source_sha256') == PREFENCE_SHA256,
        'fixed_delay': report.get('cycles') == CYCLES,
        'cleaned': report.get('cleaned') is True and report.get('entries_after_close') == 0}
    mutations, cases = report.get('mutation_cases', []), report.get('completion_cases', [])
    checks['mutation_inventory'] = [r.get('case') for r in mutations] == ['inplace_failure', 'view_inplace_failure']
    checks['completion_inventory'] = [r.get('case') for r in cases] == ['prefence_control', 'applied_runtime']
    for row in mutations:
        error = row.get('error') or {}
        checks[row.get('case', 'missing')] = (error.get('type') == 'InvalidStateProgram'
            and 'state_program_pure_v1' in error.get('message', '')
            and row.get('value') == [1., 2.] and row.get('version') == 0
            and row.get('receipts') == 0 and row.get('subgraphs') == 0)
    for row in cases:
        name, error = row.get('case'), row.get('error') or {}
        checks[str(name)] = (error.get('type') == 'RuntimeError'
            and "shape '[3]' is invalid" in error.get('message', '')
            and row.get('pending_before') is True
            and row.get('completed_at_return') is (name == 'applied_runtime')
            and row.get('value') == [1., 2.] and row.get('version') == 0
            and row.get('other') == [7.] and row.get('other_version') == 0
            and row.get('receipts') == 0 and row.get('active_borrows') == 0)
    return dict(schema='c3-completion-verdict/1', qualified=all(checks.values()), checks=checks,
        scope='two tiny actual-CUDA pure failure controls and mutation refusal; no public path, task value or speedup')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('collect', 'audit'))
    parser.add_argument('--observation', type=Path, required=True)
    parser.add_argument('--verdict', type=Path)
    args = parser.parse_args()
    if args.mode == 'collect':
        write_json(args.observation, collect())
        return 0
    if args.verdict is None:
        parser.error('audit requires fresh --verdict')
    result = assess(json.loads(args.observation.read_text()))
    write_json(args.verdict, result)
    print(json.dumps(result))
    return 0 if result['qualified'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
