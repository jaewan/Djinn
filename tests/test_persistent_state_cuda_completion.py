"""CPU fault controls for completed backing publication and borrow custody."""
from contextlib import contextmanager, nullcontext

import pytest
import torch

from djinn.server import completion_safe_launch as completion
from djinn.server.persistent_state_store import PersistentStateStore


class TensorDouble:
    def __init__(self, device, calls):
        self.device = torch.device(device)
        self.calls = calls
        self.target = None

    def detach(self):
        return self

    @property
    def is_cuda(self):
        return self.device.type == 'cuda'

    def is_pinned(self):
        return self.device.type == 'cpu'

    def copy_(self, source, *, non_blocking):
        self.calls.append(('copy', self.device, source.device, non_blocking))
        return self

    def record_stream(self, stream):
        self.calls.append(('record_stream', self.device))

    def clone(self, *, memory_format):
        self.calls.append(('clone', self.device, memory_format))
        return self.target

    def to(self, device, *, memory_format):
        self.calls.append(('to', device, memory_format))
        return self.target


@pytest.fixture
def cuda_doubles(monkeypatch):
    calls = []
    @contextmanager
    def device_scope(device):
        calls.append(('enter', device))
        yield
        calls.append(('exit', device))

    class StreamDouble:
        error = None
        def wait_stream(self, other):
            calls.append(('wait_stream',))
        def synchronize(self):
            calls.append(('stream_join',))
            if self.error is not None:
                raise self.error

    stream = StreamDouble()
    def current_stream(device):
        calls.append(('current_stream', device))
        return stream

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device', device_scope)
    monkeypatch.setattr(torch.cuda, 'current_stream', current_stream)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda device: calls.append(('device_join', device)))
    monkeypatch.setattr(completion, '_completion_fault', None)
    monkeypatch.setattr(completion, '_quarantine', [])
    return calls, stream


def test_cpu_store_never_queries_or_joins_cuda(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('CPU store touched CUDA execution state')
    for name in ('current_device', 'current_stream', 'Stream', 'Event', 'synchronize'):
        monkeypatch.setattr(torch.cuda, name, forbidden)
    store = PersistentStateStore(device='cpu', host_capacity_bytes=64)
    store.persist(state_id='x', session_id='s', tensor=torch.ones(4))
    store.write(state_id='x', session_id='s', tensor=torch.full((4,), 2.))
    store.compare_and_swap_many(session_id='s', updates={'x': (1, torch.full((4,), 3.))})
    with store.borrow_for_execution(state_id='x', session_id='s') as value:
        assert torch.equal(value, torch.full((4,), 3.))
    assert torch.equal(store.read(state_id='x', session_id='s'), torch.full((4,), 3.))
    assert store.release_session('s') == 1


def test_implicit_cuda_store_pins_one_device_without_creating_stream(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 7)
    def forbidden(*args, **kwargs):
        pytest.fail('store construction created CUDA work or a copy stream')
    monkeypatch.setattr(torch.cuda, 'Stream', forbidden)
    store = PersistentStateStore(device='cuda', host_capacity_bytes=64)
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 3)
    assert store.device == torch.device('cuda:7')


@pytest.mark.parametrize('source_device, operation', [('cuda:7', 'clone'), ('cuda:3', 'to')])
def test_cuda_backing_copy_joins_selected_stream_before_return(cuda_doubles, source_device, operation):
    calls, _ = cuda_doubles
    store = PersistentStateStore(device='cpu', host_capacity_bytes=64)
    store.device = torch.device('cuda:7')
    source = TensorDouble(source_device, calls)
    target = source.target = TensorDouble('cuda:7', calls)
    assert store._copy_to_device_unchecked(source) is target
    assert calls == [
        ('enter', store.device), ('current_stream', store.device),
        ((operation, source.device, torch.contiguous_format) if operation == 'clone' else
         (operation, store.device, torch.contiguous_format)),
        ('stream_join',), ('exit', store.device),
    ]


def test_failed_stream_join_uses_fallback_before_discarding_target(cuda_doubles):
    calls, stream = cuda_doubles
    store = PersistentStateStore(device='cpu', host_capacity_bytes=64)
    store.device = torch.device('cuda:7')
    source = TensorDouble('cuda:7', calls)
    source.target = TensorDouble('cuda:7', calls)
    stream.error = RuntimeError('stream join failed')
    with pytest.raises(RuntimeError, match='stream join failed'):
        store._copy_to_device_unchecked(source)
    assert calls[-1] == ('device_join', store.device)
    completion.assert_gpu_completion_known()
    assert not completion._quarantine


@pytest.mark.parametrize('operation', ['persist', 'write', 'cas'])
def test_unknown_copy_completion_keeps_owners_and_prior_value(cuda_doubles, monkeypatch, operation):
    calls, stream = cuda_doubles
    store = PersistentStateStore(device='cpu', host_capacity_bytes=64)
    entry = store.persist(state_id='x', session_id='s', tensor=torch.ones(4))
    old = entry.device_tensor
    store.device = torch.device('cuda:7')
    source = TensorDouble('cuda:7', calls)
    target = source.target = TensorDouble('cuda:7', calls)
    stream.error = RuntimeError('stream join failed')
    def failed_join(device):
        raise RuntimeError('fallback join failed')
    monkeypatch.setattr(torch.cuda, 'synchronize', failed_join)
    monkeypatch.setattr(store, '_copy_to_device', lambda value: store._copy_to_device_unchecked(source))
    with pytest.raises(completion.GpuCompletionUnknown):
        if operation == 'persist':
            store.persist(state_id='x', session_id='s', tensor=torch.zeros(4))
        elif operation == 'write':
            store.write(state_id='x', session_id='s', tensor=torch.zeros(4))
        else:
            store.compare_and_swap_many(session_id='s', updates={'x': (0, torch.zeros(4))})
    assert store._entries['x'] is entry and entry.device_tensor is old and entry.version == 0
    owners, error = completion._quarantine[-1]
    assert owners[:4] == (store, source, source, target)
    assert str(owners[-1]) == 'stream join failed'
    assert str(error) == 'fallback join failed'
    with pytest.raises(completion.GpuCompletionUnknown):
        completion.assert_gpu_completion_known()


@pytest.mark.parametrize('fallback_fails', [False, True])
def test_borrow_event_failure_retains_pin_if_fallback_cannot_join(cuda_doubles, monkeypatch, fallback_fails):
    calls, _ = cuda_doubles
    store = PersistentStateStore(device='cpu', host_capacity_bytes=64)
    entry = store.persist(state_id='x', session_id='s', tensor=torch.ones(4))
    entry.active_borrows = 1
    tensor = TensorDouble('cuda:7', calls)
    def fail_event():
        raise RuntimeError('event failed')
    def join(device):
        assert device == tensor.device
        if fallback_fails:
            raise RuntimeError('fallback join failed')
    monkeypatch.setattr(torch.cuda, 'Event', fail_event)
    monkeypatch.setattr(torch.cuda, 'synchronize', join)
    with entry.lock:
        if fallback_fails:
            with pytest.raises(completion.GpuCompletionUnknown):
                store._finish_borrow_locked(entry, tensor)
        else:
            store._finish_borrow_locked(entry, tensor)
    assert entry.active_borrows == (1 if fallback_fails else 0)
    if fallback_fails:
        owners, _ = completion._quarantine[-1]
        assert owners[:2] == (entry, tensor)
        with pytest.raises(completion.GpuCompletionUnknown):
            completion.assert_gpu_completion_known()
    else:
        completion.assert_gpu_completion_known()


@pytest.mark.parametrize('direction', ['h2d', 'd2h', 'd2h_foreign', 'cuda_to_cpu_store'])
@pytest.mark.parametrize('failure_phase', ['record', 'join'])
@pytest.mark.parametrize('fallback_fails', [False, True])
def test_dma_leaf_failure_joins_or_quarantines_every_buffer(
        cuda_doubles, monkeypatch, direction, failure_phase, fallback_fails):
    calls, stream = cuda_doubles
    store = PersistentStateStore(device='cpu', host_capacity_bytes=64)
    if direction != 'cuda_to_cpu_store':
        store.device = torch.device('cuda:7')
    source = TensorDouble('cpu' if direction == 'h2d' else
                          'cuda:3' if direction == 'd2h_foreign' else 'cuda:7', calls)
    target = TensorDouble('cuda:7' if direction == 'h2d' else 'cpu', calls)
    monkeypatch.setattr(torch, 'empty_like', lambda *args, **kwargs: target)
    monkeypatch.setattr(torch.cuda, 'stream', lambda selected: nullcontext())
    def new_stream(*, device):
        assert device == source.device
        calls.append(('new_stream', device))
        return stream
    monkeypatch.setattr(torch.cuda, 'Stream', new_stream)
    monkeypatch.setattr(store, '_get_copy_stream', lambda: stream)
    class EventDouble:
        def record(self, selected):
            assert selected is stream
            if failure_phase == 'record':
                raise RuntimeError('copy event failed')
        def synchronize(self):
            raise RuntimeError('copy event failed')
    monkeypatch.setattr(torch.cuda, 'Event', EventDouble)
    joined = []
    def fallback(device):
        joined.append(device)
        if fallback_fails:
            raise RuntimeError('fallback join failed')
    monkeypatch.setattr(torch.cuda, 'synchronize', fallback)
    with pytest.raises(completion.GpuCompletionUnknown if fallback_fails else RuntimeError):
        if direction in {'h2d', 'cuda_to_cpu_store'}:
            store._copy_to_device_unchecked(source)
        else:
            store._copy_to_host(source)
    assert joined == [store.device if direction == 'h2d' else source.device]
    assert any(call[0] == 'new_stream' for call in calls) == (direction in {'d2h_foreign', 'cuda_to_cpu_store'})
    assert any(call[0] == 'copy' for call in calls), 'fault must follow copy enqueue'
    if fallback_fails:
        owners, _ = completion._quarantine[-1]
        assert owners[:4] == (store, source, source, target)
        with pytest.raises(completion.GpuCompletionUnknown):
            store._copy_to_host(source) if source.is_cuda else store._copy_to_device_unchecked(source)
    else:
        completion.assert_gpu_completion_known()


@pytest.mark.parametrize('operation', ['park', 'parked_write'])
def test_unknown_dma_completion_preserves_host_charge_and_blocks_release(
        cuda_doubles, monkeypatch, operation):
    from djinn.backend.runtime.host_memory import HostMemoryBudget
    store = PersistentStateStore(device='cpu', host_capacity_bytes=64, host_budget=HostMemoryBudget())
    entry = store.persist(state_id='x', session_id='s', tensor=torch.ones(4))
    if operation == 'parked_write':
        assert store.park_session('s')['failed_states'] == 0
    old = entry.device_tensor if operation == 'park' else entry.host_tensor
    store.device = torch.device('cuda:7')
    def failed_join(device):
        raise RuntimeError('fallback join failed')
    monkeypatch.setattr(torch.cuda, 'synchronize', failed_join)
    def failed_copy(source):
        store._join_failed_copy(RuntimeError('copy event failed'), device=store.device, owners=(source,))
    monkeypatch.setattr(store, '_copy_to_host', failed_copy)
    with pytest.raises(completion.GpuCompletionUnknown):
        if operation == 'park':
            store.park_session('s')
        else:
            store.write(state_id='x', session_id='s', tensor=torch.zeros(4))
    assert (entry.device_tensor if operation == 'park' else entry.host_tensor) is old
    expected_charge = 16 if operation == 'park' else 32
    assert store.stats()['host_reserved_bytes'] == expected_charge
    with pytest.raises(completion.GpuCompletionUnknown):
        store.release_session('s')
    assert store._entries['x'] is entry and not entry.draining
    assert store.stats()['host_reserved_bytes'] == expected_charge


def test_resident_cuda_read_uses_joined_host_copy(monkeypatch):
    store = PersistentStateStore(device='cpu', host_capacity_bytes=64)
    entry = store.persist(state_id='x', session_id='s', tensor=torch.ones(4))
    source = TensorDouble('cuda:7', [])
    entry.device_tensor = source
    result = torch.full((4,), 2.)
    copied = []
    def copy_to_host(value):
        copied.append(value)
        return result
    monkeypatch.setattr(store, '_copy_to_host', copy_to_host)
    snapshot, version = store.read_versioned(state_id='x', session_id='s')
    assert snapshot is result and version == 0
    assert copied == [source]


@pytest.mark.parametrize('operation', ['park', 'release', 'adopted_park', 'adopted_restore'])
@pytest.mark.parametrize('fallback_fails', [False, True])
def test_pending_borrow_event_failure_keeps_authority_until_fenced(
        cuda_doubles, monkeypatch, operation, fallback_fails):
    from djinn.backend.runtime.host_memory import HostMemoryBudget
    store = PersistentStateStore(device='cpu', host_capacity_bytes=64, host_budget=HostMemoryBudget())
    entry = store.persist(state_id='x', session_id='s', tensor=torch.ones(4))
    old = entry.device_tensor
    store.device = torch.device('cuda:7')
    class FailedEvent:
        def synchronize(self):
            raise RuntimeError('borrow event failed')
    event = FailedEvent()
    entry.pending_borrow_events.append(event)
    joins = []
    def fallback(device):
        joins.append(device)
        if fallback_fails:
            raise RuntimeError('fallback join failed')
    monkeypatch.setattr(torch.cuda, 'synchronize', fallback)
    monkeypatch.setattr(store, '_copy_to_host', lambda source: source.clone())
    def retire():
        if operation == 'park':
            return store.park_session('s')
        if operation == 'release':
            return store.release_session('s')
        if operation == 'adopted_park':
            return store._park_adopted_backing(state_id='x', session_id='s', install_placement=lambda: None)
        return store._restore_adopted_backing(
            state_id='x', session_id='s', prepare_placement=lambda resident: lambda: None)
    if fallback_fails:
        with pytest.raises(completion.GpuCompletionUnknown):
            retire()
        assert store._entries['x'] is entry and entry.device_tensor is old
        assert entry.pending_borrow_events == [event]
        assert store.stats()['host_reserved_bytes'] == 0
        owners, _ = completion._quarantine[-1]
        assert owners[:3] == (store, entry, event)
    else:
        retire()
        assert not entry.pending_borrow_events
        completion.assert_gpu_completion_known()
    assert joins == [store.device]
