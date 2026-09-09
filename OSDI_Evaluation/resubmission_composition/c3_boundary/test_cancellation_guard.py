"""Applied-source handler/guard CPU tests, not socket or GPU integration.

The positive arm requires the repair in the actual server source and AST-loads
that handler without applying or overlaying any patch. The checked-in patch is
used only to check presence and reconstruct the explicitly labeled legacy
negative control in memory. Compute/store/session authority are substituted;
the process-wide GPU guard and handler control flow are real. CPU threads are
bounded and always joined. No transport, GPU, immediate-abort, transactional-
publication, or application-value qualification follows.
"""
from __future__ import annotations

import ast
import asyncio
from contextlib import nullcontext
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SERVER = REPO / 'djinn/server/server.py'
PATCH = HERE / 'cancellation_guard.patch'
sys.path.insert(0, str(REPO))


def patch_versions():
    """Require the applied hunk; only reconstruct the legacy negative in memory."""
    lines = PATCH.read_text().splitlines(keepends=True)
    assert lines[:3] == [
        'diff --git a/djinn/server/server.py b/djinn/server/server.py\n',
        '--- a/djinn/server/server.py\n', '+++ b/djinn/server/server.py\n']
    assert lines[3].startswith('@@ ') and sum(line.startswith('@@ ') for line in lines) == 1
    body = lines[4:]
    assert all(line[:1] in (' ', '+', '-') for line in body)
    old = ''.join(line[1:] for line in body if line[0] in (' ', '-'))
    new = ''.join(line[1:] for line in body if line[0] in (' ', '+'))
    source = SERVER.read_text()
    assert source.count(new) == 1 and old not in source, (
        'cancellation repair is not applied to actual runtime source; no positive-arm overlay is allowed')
    return source.replace(new, old, 1), source


def handler_source(variant='actual'):
    old, source = patch_versions()
    if variant == 'legacy':
        source = old
    elif variant == 'unshielded_worker':
        source = source.replace('return await asyncio.shield(worker)', 'return await worker', 1)
    elif variant == 'single_join_attempt':
        source = source.replace('while not joined.done():', 'if not joined.done():', 1)
    elif variant == 'swallowed_cancellation':
        source = source.replace('raise cancellation', 'return joined.result()[0]', 1)
    elif variant == 'replaced_cancellation':
        source = source.replace('raise cancellation', "raise asyncio.CancelledError('replacement')", 1)
    else:
        assert variant == 'actual'
    return source


def load_handler(variant='actual'):
    module = ast.parse(handler_source(variant), filename=str(SERVER))
    cls = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == 'DjinnServer')
    method = next(node for node in cls.body if isinstance(node, ast.AsyncFunctionDef)
        and node.name == '_handle_execute_state_program')
    manager = SimpleNamespace(publication_guard=lambda session_id, epoch: nullcontext())
    namespace = {'__name__': 'djinn.server._c3_cancellation_test', '__package__': 'djinn.server',
        'Dict': dict, 'asyncio': asyncio, 'get_session_manager': lambda: manager}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(SERVER), 'exec'), namespace)
    return namespace['_handle_execute_state_program']


async def case(*, variant='actual', cancellations=0, fail=False, batch=False):
    import torch
    from djinn.server import gpu_serialization as gs
    from djinn.server import persistent_state_store as stores
    from djinn.server import state_program_executor as programs

    assert not torch.cuda.is_initialized(), 'this packet qualifies CPU control flow only'

    entered, release, finished, timed_out = (threading.Event() for _ in range(4))
    events, selected, waiter_entered, cancellation_args = [], [], [], []
    observations = []
    store, executor = object(), object()
    request = {'session_id': 'A', 'epoch': 7}
    if batch:
        request['steps'] = [{'cpu_control': True}]

    def work(kind, **kwargs):
        assert kwargs['store'] is store and kwargs['executor'] is executor
        assert kwargs['request'] is request and callable(kwargs['publication_guard'])
        selected.append(kind)
        events.append('worker_started')
        entered.set()
        try:
            if not release.wait(5):
                timed_out.set()
                raise RuntimeError('bounded CPU worker timed out')
            if fail:
                raise programs.InvalidStateProgram('controlled-program-failure')
            return {'status': 'success', 'selected': kind}
        finally:
            events.append('worker_finished')
            finished.set()

    fake = SimpleNamespace(_accept_request_epoch=lambda req, sid: None,
        _get_subgraph_executor=lambda: executor)
    waiters_ready = [asyncio.Event(), asyncio.Event()]

    async def waiter(index):
        waiters_ready[index].set()
        async with gs.gpu_execution_guard(phase=('next_execution', 'owner_cleanup')[index], timeout_seconds=2):
            waiter_entered.append((index, finished.is_set()))
            events.append(('next_execution', 'owner_cleanup')[index])
            await asyncio.sleep(0)

    handler = load_handler(variant)

    async def invoke():
        # gather(return_exceptions=True) can discard a cancelled task's message.
        # Observe the real handler's exception before that cleanup-only gathering.
        try:
            return await handler(fake, request)
        except asyncio.CancelledError as exc:
            cancellation_args.append(exc.args)
            raise

    with patch.object(gs, '_lock', None), patch.dict(os.environ, {'DJINN_SERIALIZE_GPU_EXECUTION': '1'}), \
            patch.object(stores, 'get_persistent_state_store', lambda: store), \
            patch.object(programs, 'execute_state_program', lambda **kw: work('single', **kw)), \
            patch.object(programs, 'execute_state_program_batch', lambda **kw: work('batch', **kw)):
        task = asyncio.create_task(invoke())
        waiters = []
        outcome = None
        try:
            assert await asyncio.to_thread(entered.wait, 2), 'actual handler did not start the worker'
            waiters = [asyncio.create_task(waiter(index)) for index in range(2)]
            await asyncio.gather(*(event.wait() for event in waiters_ready))
            for _ in range(4):
                await asyncio.sleep(0)
            observations.append(dict(guard_held=gs.get_gpu_execution_lock().locked(),
                handler_pending=not task.done(), no_waiter_entered=not waiter_entered,
                worker_pending=not finished.is_set()))
            for index in range(cancellations):
                task.cancel('first-cancellation' if index == 0 else 'later-cancellation')
                # wait() observes without cancelling the handler or its join task.
                await asyncio.wait({task}, timeout=.025)
                observations.append(dict(guard_held=gs.get_gpu_execution_lock().locked(),
                    handler_pending=not task.done(), no_waiter_entered=not waiter_entered,
                    worker_pending=not finished.is_set()))
        finally:
            release.set()
            assert await asyncio.to_thread(finished.wait, 2), 'CPU worker failed to leave'
            result = (await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 2))[0]
            if isinstance(result, BaseException):
                outcome = {'exception': type(result).__name__, 'args': result.args}
            else:
                outcome = {'response': result}
            if waiters:
                await asyncio.wait_for(asyncio.gather(*waiters), 2)
            guard_free = not gs.get_gpu_execution_lock().locked()
    assert not torch.cuda.is_initialized(), 'the CPU control initialized CUDA'
    return dict(observations=observations, outcome=outcome, events=events,
        selected=selected, waiter_entered=waiter_entered, guard_free=guard_free,
        worker_finished=finished.is_set(), worker_timed_out=timed_out.is_set(),
        cancellation_args=cancellation_args)


def obligations(result, *, cancellations, fail, batch):
    expected = 'batch' if batch else 'single'
    outcome = result['outcome']
    if cancellations:
        correct_outcome = (outcome.get('exception') == 'CancelledError'
            and result['cancellation_args'] == [('first-cancellation',)])
    elif fail:
        correct_outcome = outcome.get('response') == {
            'status': 'error', 'code': 'INVALID_STATE_PROGRAM',
            'reason': 'invalid_program', 'message': 'controlled-program-failure'}
    else:
        correct_outcome = outcome.get('response') == {'status': 'success', 'selected': expected}
    return (all(all(row.values()) for row in result['observations']) and correct_outcome
        and result['selected'] == [expected] and result['worker_finished']
        and not result['worker_timed_out'] and result['guard_free']
        and sorted(result['waiter_entered']) == [(0, True), (1, True)]
        and result['events'].index('worker_finished') < result['events'].index('next_execution')
        and result['events'].index('worker_finished') < result['events'].index('owner_cleanup'))


@pytest.mark.parametrize('cancellations', [0, 1, 2])
@pytest.mark.parametrize('fail', [False, True])
@pytest.mark.parametrize('batch', [False, True])
def test_actual_handler_completion_precedes_guard_release(cancellations, fail, batch):
    result = asyncio.run(case(cancellations=cancellations, fail=fail, batch=batch))
    assert obligations(result, cancellations=cancellations, fail=fail, batch=batch), result


@pytest.mark.parametrize('variant', ['legacy', 'unshielded_worker', 'single_join_attempt',
    'swallowed_cancellation', 'replaced_cancellation'])
def test_reverting_and_incomplete_repairs_do_not_meet_obligations(variant):
    result = asyncio.run(case(variant=variant, cancellations=2))
    assert not obligations(result, cancellations=2, fail=False, batch=False), result
    assert result['worker_finished'] and not result['worker_timed_out'] and result['guard_free']


def test_positive_source_is_actual_without_overlay():
    assert handler_source() == SERVER.read_text()


def test_positive_loader_refuses_unapplied_source(monkeypatch):
    legacy, _actual = patch_versions()
    monkeypatch.setitem(globals(), 'SERVER', SimpleNamespace(read_text=lambda: legacy))
    with pytest.raises(AssertionError, match='not applied to actual runtime'):
        load_handler()


def test_legacy_reversal_changes_only_one_handler_not_other_runtime_definitions():
    old, actual = (ast.parse(source) for source in patch_versions())
    for module in (old, actual):
        server = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == 'DjinnServer')
        selected = [node for node in server.body if isinstance(node, ast.AsyncFunctionDef)
                    and node.name == '_handle_execute_state_program']
        assert len(selected) == 1
        server.body.remove(selected[0])
    assert ast.dump(old, include_attributes=False) == ast.dump(actual, include_attributes=False)
