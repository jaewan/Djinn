"""CPU-only checks of diagnostic delegation, custody and complete wire output."""
import socket
import threading
import weakref

import pytest
import torch

from .tracing import Recorder, SocketProxy, profile_tracing, _wrapper
from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing import wire, retained


def test_complete_socket_roundtrip_preserves_values_and_restores():
    recorder = Recorder('client')
    left, right = socket.socketpair()
    original = wire.send_packet
    tensor = torch.arange(32, dtype=torch.float32).reshape(1, 4, 8)
    errors = []
    try:
        with profile_tracing(recorder, 'client', 'retained'):
            def send():
                try:
                    wire.send_packet(left, {'kind': 'full_cpu_tensor'}, tensor)
                except BaseException as exc:
                    errors.append(exc)
            thread = threading.Thread(target=send)
            thread.start()
            metadata, output = wire.recv_packet(right)
            thread.join(timeout=3)
            assert not thread.is_alive() and not errors
            assert metadata == {'kind': 'full_cpu_tensor'}
            torch.testing.assert_close(output, tensor, rtol=0, atol=0)
        assert wire.send_packet is original
        assert all(row['exact_original_restored'] and not row['foreign_change'] for row in recorder.restoration)
        names = {row['name'] for row in recorder.events}
        assert {'client_wire_send_packet', 'client_wire_recv_packet', 'client_socket_sendall',
                'client_wire_read_into'} <= names
        assert sum(row.get('bytes', 0) for row in recorder.events if row['name']=='client_socket_sendall') > tensor.numel()*4
        for row in recorder.events:
            assert row['process_cpu_end_ns'] >= row['process_cpu_start_ns']
            assert row['thread_cpu_end_ns'] >= row['thread_cpu_start_ns']
            assert all(value is None or type(value) in (str, int, bool, float) for value in row.values())
    finally:
        left.close()
        right.close()


def test_socket_proxy_delegates_exact_payload_and_return():
    payload = bytearray(b'unchanged')
    sentinel = object()
    class Fake:
        def sendall(self, data, flags):
            assert data is payload and flags == 7
            return sentinel
    assert SocketProxy(Fake(), Recorder('worker'), 'worker').sendall(payload, 7) is sentinel


def test_worker_metadata_is_scalar_and_no_result_retained():
    recorder = Recorder('worker')
    value = torch.ones(1)
    reference = weakref.ref(value)
    metadata = dict(worker_start_ns=10, model_returned_ns=20, cpu_materialized_ns=30,
                    output_materialization='blocking_cpu_contiguous_no_dtype_cast')
    def original(*args, **kwargs):
        return args[0], metadata
    measured = _wrapper(recorder, 'worker', 'baseline_execute_cpu_completed', original)
    result = measured(value, 'owner-A', op='capture', cut=1, role='recipient')
    assert result[0] is value and result[1] is metadata
    assert recorder.events[0]['model_returned_ns'] == 20
    assert recorder.events[0]['owner'] == 'owner-A'
    assert recorder.events[0]['op'] == 'capture'
    assert recorder.events[0]['request_role'] == 'recipient'
    del result, value
    assert reference() is None


def test_worker_installs_and_records_real_callable_chain():
    recorder = Recorder('worker')
    original = retained.Service._execute_timing
    with profile_tracing(recorder, 'worker', 'recompute'):
        actual = retained._callable_identity(retained.Service._execute_timing)
        assert actual['source_file'].endswith('/h100_profile/tracing.py')
        assert actual['unwrapped_body']['source_file'] == retained._callable_identity(original)['source_file']
    assert retained.Service._execute_timing is original
    assert len(recorder.sources) == len(recorder.restoration) == 8


def test_exceptions_restore_and_preserve_identity():
    recorder = Recorder('client')
    original = wire.send_packet
    failure = RuntimeError('deliberate test failure')
    with pytest.raises(RuntimeError) as caught:
        with profile_tracing(recorder, 'client', 'retained'):
            raise failure
    assert caught.value is failure
    assert wire.send_packet is original
    assert all(row['exact_original_restored'] for row in recorder.restoration)


def test_foreign_patch_and_nested_installs_refuse():
    recorder = Recorder('client')
    original = wire.send_packet
    with pytest.raises(RuntimeError, match='state changed'):
        with profile_tracing(recorder, 'client', 'retained'):
            with pytest.raises(RuntimeError, match='already installed'):
                with profile_tracing(Recorder('worker'), 'worker', 'recompute'):
                    pass
            wire.send_packet = lambda *a, **k: None
    assert wire.send_packet is original
    assert any(row['foreign_change'] for row in recorder.restoration)


def test_djinn_composes_existing_sources_and_restoration():
    recorder = Recorder('client')
    with profile_tracing(recorder, 'client', 'djinn'):
        pass
    assert {'serialize_execute_response','frame_payload_sha256','open_connection'} <= {r['name'] for r in recorder.sources}
    assert len(recorder.restoration) == 6
    assert all(row['exact_original_restored'] for row in recorder.restoration)


def test_cpu_recorder_records_exception_type_only():
    recorder = Recorder('client')
    with pytest.raises(ValueError):
        with recorder.span('failing'):
            raise ValueError('secret payload not recorded')
    assert recorder.events[0]['error'] == 'builtins.ValueError'
    assert 'secret' not in str(recorder.events)


def test_recv_chunk_count_does_not_grow_event_count():
    recorder = Recorder('client', max_events=4)
    class FragmentedSocket:
        def recv_into(self, buffer):
            buffer[0] = 7
            return 1
    proxy = SocketProxy(FragmentedSocket(), recorder, 'client')
    buffer = bytearray(20000)
    with profile_tracing(recorder, 'client', 'retained'):
        wire._read_into(proxy, buffer)
    assert len(recorder.events) == 1
    row = recorder.events[0]
    assert row['recv_calls'] == row['recv_bytes'] == row['requested_bytes'] == 20000
    assert row['recv_wall_ns'] > 0 and row['recv_thread_cpu_ns'] > 0
    assert row['recv_process_cpu_ns'] > 0
    assert buffer == bytearray([7])*20000


def test_recv_failure_reports_partial_aggregate_without_payload():
    recorder = Recorder('client')
    class InterruptedSocket:
        calls = 0
        def recv_into(self, buffer):
            self.calls += 1
            if self.calls == 2:
                raise ConnectionResetError('payload must not be logged')
            return 1
    proxy = SocketProxy(InterruptedSocket(), recorder, 'client')
    with profile_tracing(recorder, 'client', 'recompute'):
        with pytest.raises(ConnectionResetError):
            wire._read_into(proxy, bytearray(8))
    row = recorder.events[0]
    assert row['recv_calls'] == 2 and row['recv_bytes'] == 1
    assert row['error'] == 'builtins.ConnectionResetError'
    assert 'payload must' not in str(row)


def test_heavy_profiler_selects_only_identity_and_defers_export(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import torch.profiler
    calls = []
    event = SimpleNamespace(device_type='DeviceType.CUDA', device_index=0,
                            name='Memcpy DtoH', time_range=SimpleNamespace(elapsed_us=lambda: 12.5))
    class Profiler:
        def __enter__(self):
            calls.append('enter')
        def __exit__(self, *args):
            calls.append('exit')
        def events(self):
            calls.append('events')
            return [event]
        def export_chrome_trace(self, path):
            calls.append('export')
            from pathlib import Path
            Path(path).write_text('{}')
    def factory(**kwargs):
        calls.append(kwargs)
        return Profiler()
    monkeypatch.setattr(torch.profiler, 'profile', factory)
    recorder = Recorder('worker', kernel_owner='selected')
    with profile_tracing(recorder, 'worker', 'retained'):
        for owner in ['warmup', 'selected', 'selected', 'other', 'selected', 'selected', 'selected']:
            with recorder.span('baseline_execute_cpu_completed', owner=owner):
                assert 'export' not in calls
        with pytest.raises(RuntimeError, match='restoration'):
            recorder.export_kernel_profile(tmp_path)
    assert len([v for v in calls if isinstance(v, dict)]) == 1
    assert calls[1:] == ['enter', 'exit']
    assert not calls[0]['record_shapes'] and not calls[0]['profile_memory'] and not calls[0]['with_stack']
    summary = recorder.export_kernel_profile(tmp_path)
    assert summary['selection']['ordinal'] == 2
    assert summary['matching_owner_calls'] == 5
    assert summary['event_kinds']['memcpy']['inclusive_duration_us'] == 12.5
    assert summary['performance_comparison'] is False
    assert calls[-2:] == ['events', 'export']
    with pytest.raises(RuntimeError, match='already exported|never completed'):
        recorder.export_kernel_profile(tmp_path)


def test_heavy_missing_selection_refuses_and_light_never_profiles(monkeypatch, tmp_path):
    import torch.profiler
    monkeypatch.setattr(torch.profiler, 'profile', lambda **kwargs: pytest.fail('unexpected profiler'))
    light = Recorder('worker')
    for _ in range(4):
        with light.span('executor_cpu_completed', owner='selected'):
            pass
    assert light.export_kernel_profile(tmp_path) is None
    missing = Recorder('worker', kernel_owner='selected')
    with missing.span('executor_cpu_completed', owner='other'):
        pass
    with pytest.raises(RuntimeError, match='never completed'):
        missing.export_kernel_profile(tmp_path)
