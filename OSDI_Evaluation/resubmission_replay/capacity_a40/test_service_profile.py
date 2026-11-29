"""CPU controls for profiling without new execution waits or readbacks."""
import asyncio
import json
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

from OSDI_Evaluation.resubmission_replay.capacity_a40 import service_profile as profile


def test_profile_source_adaptation_preserves_complete_endpoint(tmp_path):
    from OSDI_Evaluation.capacity_rebase import djinn_public_arm as arm
    from OSDI_Evaluation.resubmission_replay.capacity_a40.public_qualification import adapted_sources
    client, server = profile.adapted_profile_sources(*adapted_sources(arm), tmp_path)
    assert 'output_record(_res)' in client
    assert 'client_start_ns = time.monotonic_ns()' in client
    assert 'client_end_ns = time.monotonic_ns()' in client
    assert 'profile_request_id' in client
    assert '_service_profile.start_loop()' in server
    assert 'physical_use import install_observer' not in server
    compile(client, '<client>', 'exec')
    compile(server, '<server>', 'exec')


def test_cpu_span_preserves_return_error_and_request_context(tmp_path):
    sink = profile.ServiceProfile(tmp_path)
    token = sink.request.set('a')
    result = object()
    assert sink.cpu_wrap(lambda: result, 'positive')() is result
    failure = ValueError('original')
    def fail():
        raise failure
    with pytest.raises(ValueError) as caught:
        sink.cpu_wrap(fail, 'failure')()
    assert caught.value is failure
    sink.request.reset(token)
    assert all(row['request_id'] == 'a' and row['end_ns'] >= row['start_ns']
               for row in sink.rows)
    assert sink.cpu_wrap(lambda: result, 'outside')() is result
    assert len(sink.rows) == 2


def test_row_limit_is_explicit(tmp_path, monkeypatch):
    sink = profile.ServiceProfile(tmp_path)
    monkeypatch.setattr(profile, 'MAX_ROWS', 1)
    sink.row('first')
    with pytest.raises(RuntimeError, match='ROW_LIMIT'):
        sink.row('overflow')


@pytest.mark.parametrize('device_context', [False, True])
def test_copy_observer_counts_real_operations_once_under_default_device_dispatch(tmp_path, monkeypatch, device_context):
    import torch
    from contextlib import nullcontext
    sink = profile.ServiceProfile(tmp_path)
    cuda_was_initialized = torch.cuda.is_initialized()
    destination, source = torch.zeros(8), torch.arange(8.)
    # Real CPU copy and real Torch default-device dispatch. Only the observer's
    # CUDA eligibility and event objects are replaced; no CUDA is initialized.
    monkeypatch.setattr(torch.Tensor, 'is_cuda', property(lambda self: True))
    stamps = iter(range(100))
    monkeypatch.setattr(sink, 'event', lambda: Event(next(stamps)))
    sink.request.set('request')
    sink.prefetch.set(dict(fingerprint='model', block='weights', block_idx=0, pass_id=1, bytes=32))
    sink.install()
    try:
        with torch.device('cpu') if device_context else nullcontext():
            destination.copy_(source)
            destination.copy_(source)
            with pytest.raises(RuntimeError):
                destination.copy_(torch.ones(3))
            assert not sink.copying.get()
            destination.copy_(source)
        assert torch.equal(destination, source)
        assert len(sink.gpu) == 4  # three successes and the attempted bad copy
        assert all(row[0]['kind'] == 'weight_h2d' and row[2] is not None for row in sink.gpu)
        assert sum(row[0]['bytes'] for row in sink.gpu) == 128
        assert not sink.copying.get()
        assert torch.cuda.is_initialized() == cuda_was_initialized
    finally:
        sink.stack.close()


def test_copy_observer_reentry_state_resets_when_event_creation_fails(tmp_path, monkeypatch):
    import torch
    sink = profile.ServiceProfile(tmp_path)
    cuda_was_initialized = torch.cuda.is_initialized()
    destination, source = torch.zeros(8), torch.arange(8.)
    monkeypatch.setattr(torch.Tensor, 'is_cuda', property(lambda self: True))
    def failed_event():
        raise RuntimeError('injected observer event failure')
    monkeypatch.setattr(sink, 'event', failed_event)
    sink.request.set('request')
    sink.prefetch.set(dict(fingerprint='model', block='weights', block_idx=0, pass_id=1, bytes=32))
    sink.install()
    try:
        with torch.device('cpu'):
            with pytest.raises(RuntimeError, match='injected observer event failure'):
                destination.copy_(source)
            assert not sink.copying.get() and sink.gpu == []
            monkeypatch.setattr(sink, 'event', lambda: Event(1))
            destination.copy_(source)
        assert len(sink.gpu) == 1 and torch.equal(destination, source)
        assert not sink.copying.get()
        assert torch.cuda.is_initialized() == cuda_was_initialized
    finally:
        sink.stack.close()


class Event:
    def __init__(self, stamp, ready=True):
        self.stamp, self.ready = stamp, ready
    def query(self):
        return self.ready
    def elapsed_time(self, other):
        return other.stamp - self.stamp
    def synchronize(self):
        pytest.fail('profiler must not add a CUDA wait')


def test_flush_reads_only_completed_events_and_never_waits(tmp_path):
    sink = profile.ServiceProfile(tmp_path)
    sink.requests = ['a', 'b']
    sink.anchor = Event(10.)
    sink.gpu = [[{'kind': 'weight_h2d', 'request_id': 'a'}, Event(12.), Event(15.)]]
    sink.flush()
    value = json.loads((tmp_path/'service_profile.json').read_text())
    assert value['gpu_intervals'][0] == dict(kind='weight_h2d', request_id='a',
                                           start_ms=2., end_ms=5., duration_ms=3.)
    assert sink.finished


@pytest.mark.parametrize('pending', ['start', 'end', 'anchor', 'missing'])
def test_incomplete_gpu_events_refuse_without_synchronizing(tmp_path, pending):
    sink = profile.ServiceProfile(tmp_path)
    sink.anchor = Event(0, pending != 'anchor')
    sink.gpu = [[{}, Event(1, pending != 'start'),
                 None if pending == 'missing' else Event(2, pending != 'end')]]
    with pytest.raises(RuntimeError, match='EVENTS_INCOMPLETE'):
        sink.flush()
    assert not (tmp_path/'service_profile.json').exists()


def test_active_request_cannot_flush(tmp_path):
    sink = profile.ServiceProfile(tmp_path)
    sink.active.add('a')
    with pytest.raises(RuntimeError, match='NOT_QUIESCENT'):
        sink.flush()


def test_collection_failure_and_timeout_are_bounded(tmp_path):
    with pytest.raises(TimeoutError):
        profile.collect_profile(tmp_path, timeout_s=0.001)
    (tmp_path/'service_profile.collect').unlink()
    (tmp_path/'service_profile.error.json').write_text('{"error":"incomplete"}')
    with pytest.raises(RuntimeError, match='incomplete'):
        profile.collect_profile(tmp_path)


@pytest.mark.asyncio
async def test_loop_tick_captures_lag_and_cancels_on_collection(tmp_path):
    sink = profile.ServiceProfile(tmp_path)
    sink.requests = ['a', 'b']
    sink.start_loop()
    # No sleep-based synthetic cost: force an explicitly late logical deadline.
    sink.timer.cancel()
    sink._tick(0)
    row = sink.rows[-1]
    assert row['kind'] == 'loop_tick' and row['start_ns'] > row['due_ns']
    (tmp_path/'service_profile.collect').touch()
    sink.timer.cancel()
    sink._tick(0)
    assert sink.finished and sink.timer.cancelled()
    assert json.loads((tmp_path/'service_profile.json').read_text())['status'] == 'COMPLETE'


@pytest.mark.asyncio
async def test_request_and_gpu_guard_wrappers_preserve_cancellation(tmp_path, monkeypatch):
    from contextlib import asynccontextmanager
    from djinn.server.server import DjinnServer
    from djinn.server import gpu_serialization
    entered, cancelled = asyncio.Event(), asyncio.Event()
    history = []
    @asynccontextmanager
    async def fake_guard(*args, **kwargs):
        history.append('acquired')
        try:
            yield
        finally:
            history.append('released')
    async def execute(server, request):
        async with gpu_serialization.gpu_execution_guard(phase='probe'):
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise
    monkeypatch.setattr(gpu_serialization, 'gpu_execution_guard', fake_guard)
    monkeypatch.setattr(DjinnServer, '_handle_execute_model', execute)
    sink = profile.ServiceProfile(tmp_path).install()
    try:
        task = asyncio.create_task(DjinnServer._handle_execute_model(None, {'session_id': 'a'}))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert cancelled.is_set() and history == ['acquired', 'released']
        assert not sink.active and sink.request.get() is None
        assert all(row['end_ns'] is not None for row in sink.rows)
    finally:
        sink.stack.close()


def summary_fixture(out):
    rows, gpu, results, envelopes = [], [], [], []
    for index, rid in enumerate(('a', 'b')):
        base = index * 20
        results.append(dict(profile_request_id=rid, requested=1,
                            client_start_ns=base+2, client_end_ns=base+8))
        envelopes.append(dict(label=('first', 'repeat')[index], start_ns=base+1, end_ns=base+9))
        rows += [dict(kind='server_handler', request_id=rid, start_ns=base+3, end_ns=base+7, success=True),
                 dict(kind='host_stage', request_id=rid, start_ns=base+4, end_ns=base+6, bytes=4)]
        for block, kind, nbytes in [('resident', 'block_compute', 8), ('streamed', 'block_compute', 4),
                                   ('streamed', 'weight_h2d', 4)]:
            gpu.append(dict(kind=kind, request_id=rid, fingerprint='fp', block=block,
                            pass_id=1, bytes=nbytes, start_ms=1., end_ms=2., duration_ms=1.))
    values = {
        'service_profile.json': dict(schema=profile.SCHEMA, status='COMPLETE', observer_sha256='hash',
                                    requests=['a', 'b'], cpu_spans=rows, gpu_intervals=gpu, limitations=[]),
        'request_envelopes.json': envelopes,
        'result.json': results[0], 'result_repeat.json': results[1],
        'worker_observations.json': [dict(fingerprint='fp', physical_blocks=[
            dict(name='resident', bytes=8, resident=True), dict(name='streamed', bytes=4, resident=False)])],
        'source_manifest.json': {'OSDI_Evaluation/resubmission_replay/capacity_a40/service_profile.py': 'hash'},
        'scope.json': {'host_backing': 'bounded'},
    }
    for name, value in values.items():
        (out/name).write_text(json.dumps(value))
    return values


def test_profile_summary_requires_actual_compute_transfer_and_source_coverage(tmp_path):
    values = summary_fixture(tmp_path)
    good = profile.summarize_profile(tmp_path)
    assert good['status'] == 'PROFILE_CONSISTENT'
    assert good['performance_qualified'] is False
    values['service_profile.json']['gpu_intervals'][2]['bytes'] = 1
    (tmp_path/'service_profile.json').write_text(json.dumps(values['service_profile.json']))
    bad = profile.summarize_profile(tmp_path)
    assert bad['status'] == 'NOT_ESTABLISHED'
    assert bad['checks']['request0_h2d_bytes'] is False


def test_pinned_profile_requires_same_dma_coverage_without_host_staging(tmp_path):
    values = summary_fixture(tmp_path)
    values['scope.json']['host_backing'] = 'pinned'
    (tmp_path/'scope.json').write_text(json.dumps(values['scope.json']))
    # Changing only the policy cannot relabel a bounded trace as pinned.
    assert profile.summarize_profile(tmp_path)['status'] == 'NOT_ESTABLISHED'
    values['service_profile.json']['cpu_spans'] = [r for r in values['service_profile.json']['cpu_spans']
                                                  if r['kind'] != 'host_stage']
    (tmp_path/'service_profile.json').write_text(json.dumps(values['service_profile.json']))
    result = profile.summarize_profile(tmp_path)
    assert result['status'] == 'PROFILE_CONSISTENT' and result['host_backing'] == 'pinned'
    assert all(r['host_stage_inclusive_ms'] == 0 for r in result['requests'])
    values['service_profile.json']['gpu_intervals'].pop()
    (tmp_path/'service_profile.json').write_text(json.dumps(values['service_profile.json']))
    assert profile.summarize_profile(tmp_path)['status'] == 'NOT_ESTABLISHED'


def test_missing_host_policy_does_not_infer_pinned_from_no_staging(tmp_path):
    values = summary_fixture(tmp_path)
    (tmp_path/'scope.json').write_text('{}')
    assert profile.summarize_profile(tmp_path)['status'] == 'NOT_ESTABLISHED'


@pytest.mark.parametrize('mutation', ['source', 'identity', 'missing_block', 'client_time'])
def test_profile_summary_mutations_refuse(tmp_path, mutation):
    values = summary_fixture(tmp_path)
    if mutation == 'source':
        values['service_profile.json']['observer_sha256'] = 'different'
    elif mutation == 'identity':
        values['service_profile.json']['gpu_intervals'][0]['fingerprint'] = 'other'
    elif mutation == 'missing_block':
        values['service_profile.json']['gpu_intervals'].pop(0)
    else:
        values['result.json']['client_end_ns'] = 100
    for name, value in values.items():
        (tmp_path/name).write_text(json.dumps(value))
    assert profile.summarize_profile(tmp_path)['status'] == 'NOT_ESTABLISHED'


# `torch.cuda.is_initialized()` is process-global, so the two tests above can only
# assert that the observer did not CHANGE it. That is the right in-process check,
# but when an earlier test in the same process has already initialised CUDA the
# comparison is satisfied vacuously and proves nothing about the observer.
#
# The property actually worth holding -- that recording a copy never forces a CUDA
# context into existence -- is only testable where CUDA starts uninitialised, so it
# runs in its own process.
_ISOLATED = textwrap.dedent("""
    import torch
    from OSDI_Evaluation.resubmission_replay.capacity_a40 import service_profile as profile

    assert not torch.cuda.is_initialized(), "fresh process must start uninitialised"
    import tempfile
    sink = profile.ServiceProfile(tempfile.mkdtemp())

    # Same injected timing source the in-process tests use. Without it the
    # observer builds a real torch.cuda.Event, which initialises CUDA by itself
    # -- so the property under test is "given an injected event source, recording
    # a copy adds no CUDA work", not "the observer never touches CUDA at all".
    class Event:
        def __init__(self, stamp, ready=True):
            self.stamp, self.ready = stamp, ready
        def query(self):
            return self.ready
        def elapsed_time(self, other):
            return other.stamp - self.stamp
        def synchronize(self):
            raise AssertionError("profiler must not add a CUDA wait")

    stamps = iter(range(1, 1000))
    sink.event = lambda: Event(next(stamps))
    torch.Tensor.is_cuda = property(lambda self: True)
    sink.request.set("request")
    sink.prefetch.set(dict(fingerprint="m", block="w", block_idx=0, pass_id=1, bytes=32))
    sink.install()
    try:
        destination, source = torch.zeros(8), torch.arange(8.)
        with torch.device("cpu"):
            destination.copy_(source)
        assert torch.equal(destination, source)
    finally:
        sink.stack.close()
    assert not torch.cuda.is_initialized(), "observer initialised CUDA"
    print("OK")
""")


def test_copy_observer_never_initializes_cuda_in_a_fresh_process():
    """The non-vacuous form of the assertion the two tests above can only approximate."""
    root = Path(__file__).resolve().parents[3]
    result = subprocess.run([sys.executable, "-c", _ISOLATED], capture_output=True, text=True,
                            cwd=str(root), timeout=300)
    assert result.returncode == 0, (
        f"isolated observer check failed:\n{result.stdout}\n{result.stderr[-2000:]}")
    assert "OK" in result.stdout
