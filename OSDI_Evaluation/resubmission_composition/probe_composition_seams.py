"""Reproduce three known composition seams on CPU; not a correctness PASS.

Only this packet and fresh evidence artifacts are written. No production edits,
weights, network, GPU work, installation or general application qualification.
"""
import argparse
import ast
import asyncio
import inspect
import io
import json
import os
from pathlib import Path
import sys
import threading
import traceback
import unittest
from types import SimpleNamespace
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'OSDI_Evaluation/resubmission_continuation'))
import evidence


def capture_version(forwards):
    import torch
    from djinn.core import persistent_state as frontend
    from djinn.frontend.core.activation_patch import ActivationCapture
    from djinn.server.activation_hooks import ActivationSession
    from djinn.server.persistent_state_store import PersistentStateStore, StateVersionConflict

    store = PersistentStateStore(device=torch.device('cpu'), session_manager=None)
    model = torch.nn.Sequential(torch.nn.Identity())
    directive = {'module': '0', 'state_id': 'capture', 'session_id': 'A'}
    result = {'forwards': forwards}
    try:
        with ActivationSession(model, {'capture': [directive]}, store=store) as session:
            for index in range(forwards):
                model(torch.full((1, 2, 3), float(index)))
        value, version = store.read_versioned(state_id='capture', session_id='A')
        signature = inspect.signature(frontend.adopt_remote_state)
        adopted = {}

        def observe_adoption(**kwargs):
            bound = signature.bind(**kwargs)
            bound.apply_defaults()
            adopted.update(bound.arguments)
            return SimpleNamespace(version=bound.arguments['version'])

        capture = ActivationCapture(**directive, name=None, positions=None, output_index=0)
        with patch.object(frontend, 'adopt_remote_state', observe_adoption):
            capture._settle(session.captures[-1])
        rejected = False
        try:
            with store.borrow_many_for_execution(
                session_id='A', expected_versions={'capture': adopted['version']}
            ):
                pass
        except StateVersionConflict:
            rejected = True
        result.update(store_version=version, adoption_version_argument=adopted['version'],
                      reports=len(session.captures),
                      report_versions=[r.get('version') for r in session.captures],
                      stored_mean=value.mean().item(), stale_borrow_rejected=rejected,
                      hooks_after_context=len(model[0]._forward_hooks))
    finally:
        store.release_session('A')
    result['entries_after_close'] = store.stats()['entries']
    return result


def capture_failure(after_capture):
    import torch
    from djinn.server.activation_hooks import ActivationSession
    from djinn.server.persistent_state_store import PersistentStateStore

    class Fail(torch.nn.Module):
        def forward(self, value):
            raise RuntimeError('r9q-deliberate-forward-failure')

    store = PersistentStateStore(device=torch.device('cpu'), session_manager=None)
    model = torch.nn.Sequential(torch.nn.Identity(), Fail()) if after_capture else torch.nn.Sequential(Fail(), torch.nn.Identity())
    site = '0' if after_capture else '1'
    result = {'failure_after_capture': after_capture, 'expected_exception_observed': False}
    try:
        try:
            with ActivationSession(model, {'capture': [dict(module=site, state_id='c', session_id='A')]}, store=store):
                model(torch.zeros(1, 2, 3))
        except RuntimeError as error:
            if str(error) != 'r9q-deliberate-forward-failure':
                raise
            result['expected_exception_observed'] = True
        result.update(entries_before_close=store.stats()['entries'],
                      hooks_after_context=len(model.get_submodule(site)._forward_hooks))
    finally:
        store.release_session('A')
    result['entries_after_close'] = store.stats()['entries']
    return result


def load_actual_handler():
    path = REPO / 'djinn/server/server.py'
    root = ast.parse(path.read_text())
    cls = next(n for n in root.body if isinstance(n, ast.ClassDef) and n.name == 'DjinnServer')
    method = next(n for n in cls.body if isinstance(n, ast.AsyncFunctionDef)
                  and n.name == '_handle_execute_state_program')
    namespace = {'__name__': 'djinn.server._r9q_probe', '__package__': 'djinn.server',
                 'Dict': dict, 'asyncio': asyncio, 'get_session_manager': lambda: object()}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['_handle_execute_state_program']


async def handler_case(cancel):
    from djinn.server import gpu_serialization as gs, state_program_executor as spe
    from djinn.server import persistent_state_store as stores

    handler = load_actual_handler()
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    worker_timed_out = threading.Event()

    def worker(**kwargs):
        started.set()
        try:
            if not release.wait(10):
                worker_timed_out.set()
                raise RuntimeError('r9q worker timeout')
            return {'status': 'success'}
        finally:
            finished.set()

    fake = SimpleNamespace(_accept_request_epoch=lambda r, s: None,
                           _get_subgraph_executor=lambda: object())
    result = {'cancel_requested': cancel}
    with patch.object(spe, 'execute_state_program', worker), patch.object(
        stores, 'get_persistent_state_store', lambda: object()
    ):
        task = asyncio.create_task(handler(fake, {'session_id': 'A', 'epoch': 0}))
        try:
            if not await asyncio.to_thread(started.wait, 2):
                raise RuntimeError('actual handler did not enter compute')
            result['guard_held_during_compute'] = gs.get_gpu_execution_lock().locked()
            if cancel:
                task.cancel()
                # The thread cannot finish before release except for its recorded timeout.
                # A repaired cancellation fence may legitimately keep the task pending.
                await asyncio.wait({task}, timeout=0.25)
            else:
                release.set()
                await asyncio.wait_for(asyncio.shield(task), timeout=2)
            result.update(handler_done_before_release=task.done() and not release.is_set(),
                          worker_done_at_observation=finished.is_set(),
                          guard_locked_at_observation=gs.get_gpu_execution_lock().locked(),
                          second_guard_before_worker_finish=False)
            if not gs.get_gpu_execution_lock().locked():
                async with gs.gpu_execution_guard(phase='r9q-second-command', timeout_seconds=1):
                    result['second_guard_before_worker_finish'] = not finished.is_set()
        finally:
            release.set()
            if not await asyncio.to_thread(finished.wait, 2):
                raise RuntimeError('probe worker failed to finish')
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=2)
            except asyncio.CancelledError:
                pass
        result.update(worker_finished_at_cleanup=finished.is_set(), worker_timed_out=worker_timed_out.is_set(),
                      guard_free_after_cleanup=not gs.get_gpu_execution_lock().locked())
    return result


async def handler_cases():
    return {'normal': await handler_case(False), 'cancelled': await handler_case(True)}


def assess(data):
    """Confirm specific known observations. Missing data is an error, never PASS."""
    one, two = data['capture']['one'], data['capture']['two']
    before, after = data['failure']['before'], data['failure']['after']
    normal, cancelled = data['handler']['normal'], data['handler']['cancelled']
    controls = (not data['cuda_initialized'] and data['executor_shutdown_complete']
                and one['store_version'] == one['adoption_version_argument'] == 0
                and one['reports'] == 1 and one['stored_mean'] == 0.0
                and not one['stale_borrow_rejected']
                and before['entries_before_close'] == 0
                and all(r['expected_exception_observed'] for r in (before, after))
                and all(r['entries_after_close'] == 0 and r['hooks_after_context'] == 0
                        for r in (one, two, before, after))
                and all(r['guard_held_during_compute'] and r['worker_finished_at_cleanup']
                        and not r['worker_timed_out'] and r['guard_free_after_cleanup']
                        for r in (normal, cancelled))
                and normal['worker_done_at_observation']
                and not normal['second_guard_before_worker_finish'])
    findings = {
        'capture_adoption_version_gap': (two['reports'] == 2 and two['report_versions'] == [None, None]
            and two['store_version'] == 1 and two['adoption_version_argument'] == 0
            and two['stored_mean'] == 1.0 and two['stale_borrow_rejected']),
        'failed_capture_retains_state_until_close': after['entries_before_close'] == 1,
        'cancelled_handler_releases_guard_before_thread_finishes': (
            cancelled['handler_done_before_release'] and not cancelled['worker_done_at_observation']
            and not cancelled['guard_locked_at_observation'] and cancelled['second_guard_before_worker_finish']),
    }
    return {'controls_valid': bool(controls), 'known_findings_reproduced': findings,
            'diagnostic_confirmation': bool(controls and all(findings.values())),
            'runtime_correctness_qualified': False, 'application_or_gpu_qualified': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or os.environ.get('DJINN_SERIALIZE_GPU_EXECUTION', '1') in ('0', 'false', 'False'):
        parser.error('requires CUDA_VISIBLE_DEVICES empty and GPU serialization enabled')
    sources = [REPO / p for p in (
        'djinn/frontend/core/activation_patch.py', 'djinn/server/activation_hooks.py',
        'djinn/core/persistent_state.py', 'djinn/core/state_transition.py',
        'djinn/server/state_program_executor.py', 'djinn/server/subgraph_executor.py',
        'djinn/core/session_lease.py', 'djinn/server/session_manager.py')]
    out = evidence.snapshot(args.out, extra=[*HERE.glob('*.py'), *HERE.glob('*.md'), *sources])
    try:
        import torch
        torch.set_num_threads(1)
        data = {'schema': 'r9q-cpu-seams/2', 'python': sys.version, 'torch': torch.__version__,
                'capture': {'one': capture_version(1), 'two': capture_version(2)},
                'failure': {'before': capture_failure(False), 'after': capture_failure(True)},
                'handler': asyncio.run(handler_cases()), 'executor_shutdown_complete': True,
                'cuda_initialized': torch.cuda.is_initialized()}
        evidence.write_json(out / 'observations.json', data)
        verdict = assess(data)
        evidence.write_json(out / 'verdict.json', verdict)
        test_output = io.StringIO()
        suite = unittest.defaultTestLoader.discover(str(HERE), pattern='test_*.py')
        checks = unittest.TextTestRunner(stream=test_output, verbosity=2).run(suite)
        with (out / 'reducer_tests.txt').open('x') as stream:
            stream.write(test_output.getvalue())
        evidence.write_json(out / 'reducer_tests.json', {
            'tests': checks.testsRun, 'failures': len(checks.failures),
            'errors': len(checks.errors), 'success': checks.wasSuccessful()})
    except BaseException:
        evidence.write_json(out / 'error.json', {'traceback': traceback.format_exc()})
        raise
    finally:
        evidence.seal(out)
        evidence.verify(out)
    print(json.dumps({'capture': str(out), **verdict}, sort_keys=True))
    return 0 if verdict['diagnostic_confirmation'] and checks.wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(main())
