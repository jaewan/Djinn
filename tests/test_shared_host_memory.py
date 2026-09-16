"""Cross-owner admission, storage sharing and completion-boundary controls."""
import gc
import threading

import pytest
import torch

from djinn.backend.runtime.host_memory import HostMemoryBudget, HostMemoryRejected


def test_pending_owners_share_one_limit_and_abort_releases():
    budget = HostMemoryBudget(64)
    loader = budget.reserve('model:a', 'loader', 48)
    with pytest.raises(HostMemoryRejected):
        budget.reserve('session:b', 'private_state', 32)
    assert budget.snapshot()['reserved_bytes'] == 48
    loader.release()
    with budget.reserve('session:b', 'private_state', 32):
        assert budget.snapshot()['reserved_bytes'] == 32
    assert budget.snapshot()['reserved_bytes'] == 0


def test_shared_storage_owner_transfer_counts_full_storage_once():
    budget = HostMemoryBudget(64)
    tensor = torch.zeros(64, dtype=torch.uint8)
    loader = budget.reserve('a', 'loader', 64).commit([tensor])
    stream = budget.retain('a', 'stream_sources', [tensor[:2], tensor[3:5]])
    assert budget.snapshot()['unique_storage_bytes'] == 64
    loader.release()
    assert budget.snapshot()['reserved_bytes'] == 64
    stream.release()
    assert budget.snapshot()['reserved_bytes'] == 0


def test_unadmitted_larger_storage_refuses_and_keeps_reservation():
    budget = HostMemoryBudget(64)
    lease = budget.reserve('a', 'staging', 16)
    with pytest.raises(HostMemoryRejected):
        lease.commit([torch.zeros(64, dtype=torch.uint8)[:16]])
    assert budget.snapshot()['reserved_bytes'] == 16
    lease.release()


def test_old_and_new_backing_remain_charged_until_replacement_finishes():
    budget = HostMemoryBudget(96)
    old = budget.reserve('a', 'staging', 64).commit([torch.zeros(64, dtype=torch.uint8)])
    with pytest.raises(HostMemoryRejected):
        budget.reserve('b', 'staging', 64)
    assert budget.snapshot()['reserved_bytes'] == 64
    replacement = budget.reserve('b', 'staging', 32).commit([torch.zeros(32, dtype=torch.uint8)])
    assert budget.snapshot()['peak_reserved_bytes'] == 96
    old.release()
    assert budget.snapshot()['reserved_bytes'] == 32
    replacement.release()


def test_failed_completion_keeps_backing_and_charge():
    budget = HostMemoryBudget(16)
    lease = budget.reserve('a', 'staging', 16).commit([torch.zeros(16, dtype=torch.uint8)])
    class Event:
        failed = True
        def synchronize(self):
            if self.failed:
                raise RuntimeError('injected DMA failure')
    event = Event()
    lease.record_event(event)
    with pytest.raises(RuntimeError, match='DMA failure'):
        lease.release()
    assert budget.snapshot()['unique_storage_bytes'] == 16
    event.failed = False
    lease.release()
    lease.release()
    assert budget.snapshot()['reserved_bytes'] == 0


def test_quota_store_and_storage_pool_contend_and_report_distinct_counts():
    budget = HostMemoryBudget(64)
    state = budget.quota_account('state-store', 'private_state')
    state.reserve(40)
    with pytest.raises(HostMemoryRejected):
        budget.reserve('weight-pool', 'model_swap', 32)
    state.release(16)
    lease = budget.reserve('weight-pool', 'model_swap', 32).commit([torch.zeros(32, dtype=torch.uint8)])
    observed = budget.snapshot()
    assert observed['reserved_bytes'] == 56
    assert observed['quota_reserved_bytes'] == 24
    assert observed['unique_storage_bytes'] == 32
    state.release(24)
    lease.release()
    with pytest.raises(RuntimeError, match='exceeds ownership'):
        state.release(1)


def test_parallel_admission_has_one_winner():
    budget = HostMemoryBudget(16)
    barrier = threading.Barrier(2)
    accepted, rejected = [], []
    def reserve():
        barrier.wait()
        try:
            accepted.append(budget.reserve('caller', 'staging', 16))
        except HostMemoryRejected:
            rejected.append(True)
    threads = [threading.Thread(target=reserve) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5)
        assert not thread.is_alive()
    assert len(accepted) == len(rejected) == 1
    accepted[0].release()


def test_disposed_owner_releases_and_commit_is_single_use():
    budget = HostMemoryBudget(16)
    lease = budget.reserve('caller', 'staging', 16).commit([torch.zeros(16, dtype=torch.uint8)])
    with pytest.raises(RuntimeError, match='twice'):
        lease.commit([])
    del lease
    gc.collect()
    assert budget.snapshot()['reserved_bytes'] == 0


@pytest.mark.parametrize('value', [-1, True, 1.0])
def test_invalid_capacity_refuses(value):
    with pytest.raises(ValueError):
        HostMemoryBudget(value)


def test_private_store_and_real_model_swap_share_admission(monkeypatch):
    from djinn.server.persistent_state_store import PersistentStateStore
    from djinn.server.model_weight_swap_pool import ModelWeightSwapPool
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    budget = HostMemoryBudget(32)
    store = PersistentStateStore(device='cpu', host_capacity_bytes=32, host_budget=budget)
    pool = ModelWeightSwapPool(pool_size_gb=32 / 1024**3, host_budget=budget)
    store.persist(state_id='a', session_id='s', tensor=torch.ones(5))
    assert store.park_session('s')['moved_bytes'] == 20
    assert pool.evict_model_to_host('b', {'w': torch.ones(4)}) == 0
    assert budget.snapshot()['reserved_bytes'] == 20
    store.release_session('s')
    assert pool.evict_model_to_host('b', {'w': torch.ones(4)}) == 16
    assert budget.snapshot()['reserved_bytes'] == 16
    pool.clear()
    assert budget.snapshot()['reserved_bytes'] == 0


def test_immutable_weights_keep_original_storage_after_parameter_rebinding():
    from djinn.backend.runtime.host_weights import ImmutableHostWeights
    from djinn.server.model_cache_v23 import digest_state_dict
    model = torch.nn.Linear(2, 2, bias=False)
    expected = model.weight.detach().clone()
    state = model.state_dict()
    budget = HostMemoryBudget(16)
    source = ImmutableHostWeights(digest_state_dict(state, 'full'), state,
                                 digest_mode='full', budget=budget)
    model.weight.data = torch.zeros_like(model.weight)
    source.validate(verify_bytes=True)
    assert torch.equal(source.tensors['weight'], expected)
    assert not torch.equal(model.weight, expected)
    assert budget.snapshot()['unique_storage_bytes'] == 16


def test_immutable_weights_detect_raw_data_mutation():
    from djinn.backend.runtime.host_weights import ImmutableHostWeights
    from djinn.server.model_cache_v23 import digest_state_dict
    state = {'w': torch.ones(4)}
    source = ImmutableHostWeights(digest_state_dict(state, 'full'), state,
                                 digest_mode='full', budget=HostMemoryBudget(16))
    source.tensors['w'].data[0] = 9
    with pytest.raises(RuntimeError, match='content changed'):
        source.validate(verify_bytes=True)


def test_loader_refuses_header_payload_before_invoking_model_factory(tmp_path, monkeypatch):
    from safetensors.torch import save_file
    from djinn.backend.runtime import host_memory
    from djinn.server.host_load_admission import load_with_host_admission
    save_file({'w': torch.ones(16)}, str(tmp_path/'model.safetensors'))
    budget = HostMemoryBudget(32)
    monkeypatch.setattr(host_memory, '_budget', budget)
    monkeypatch.setenv('DJINN_HOST_LOAD_BUFFER_ALLOWANCE_BYTES', '0')
    called = []
    with pytest.raises(HostMemoryRejected):
        load_with_host_admission(lambda *args: called.append(True), str(tmp_path))
    assert called == []
    assert budget.snapshot()['reserved_bytes'] == 0


@pytest.mark.parametrize('host_backing', ['bounded', 'pinned'])
def test_stream_source_normalization_is_admitted_before_copy(monkeypatch, host_backing):
    from djinn.backend.runtime import host_memory
    from djinn.backend.runtime.ring_buffer import WeightRingBuffer
    state = {f'layers.{i}.weight': torch.ones(16, 16).t() for i in range(4)}
    budget = HostMemoryBudget(0)
    monkeypatch.setattr(host_memory, '_budget', budget)
    ring = WeightRingBuffer(3072, 'cpu', streaming_slots=2, slot_sizing='exact',
                           host_backing=host_backing)
    original = torch.Tensor.contiguous
    original_flatten = torch.Tensor.flatten
    copies = []
    def observe(tensor, *args, **kwargs):
        if not tensor.is_contiguous():
            copies.append(tensor.numel() * tensor.element_size())
        return original(tensor, *args, **kwargs)
    monkeypatch.setattr(torch.Tensor, 'contiguous', observe)
    def observe_flatten(tensor, *args, **kwargs):
        result = original_flatten(tensor, *args, **kwargs)
        if result.untyped_storage()._cdata != tensor.untyped_storage()._cdata:
            copies.append(result.untyped_storage().nbytes())
        return result
    monkeypatch.setattr(torch.Tensor, 'flatten', observe_flatten)
    with pytest.raises(HostMemoryRejected):
        ring.register_model('unadmitted', state)
    assert copies == []
    assert budget.snapshot()['reserved_bytes'] == 0


@pytest.mark.parametrize('host_backing', ['bounded', 'pinned'])
def test_normalization_charge_transfers_to_final_backing(monkeypatch, host_backing):
    from djinn.backend.runtime import host_memory
    from djinn.backend.runtime.ring_buffer import WeightRingBuffer
    state = {f'layers.{i}.weight': torch.ones(16, 16).t() for i in range(4)}
    budget = HostMemoryBudget(8192)
    monkeypatch.setattr(host_memory, '_budget', budget)
    ring = WeightRingBuffer(3072, 'cpu', streaming_slots=2, slot_sizing='exact',
                           host_backing=host_backing)
    original = torch.Tensor.contiguous
    copies = []
    def observe(tensor, *args, **kwargs):
        if not tensor.is_contiguous():
            nbytes = tensor.numel() * tensor.element_size()
            assert budget.snapshot()['pending_bytes'] >= nbytes
            copies.append(nbytes)
        return original(tensor, *args, **kwargs)
    monkeypatch.setattr(torch.Tensor, 'contiguous', observe)
    registration = ring.register_model('admitted', state)
    streamed = [b for b in registration.blocks if not b.is_resident]
    assert copies and sum(copies) == sum(b.total_bytes for b in streamed)
    current = budget.snapshot()
    assert current['reserved_bytes'] == sum(b.total_bytes for b in streamed)
    assert current['pending_bytes'] == 0
    assert current['categories'].get('source_normalization', {}).get('leases', 0) == 0


def test_loader_handoff_keeps_nonpersistent_cpu_buffer_charged(monkeypatch):
    from djinn.backend.runtime import host_memory
    from djinn.backend.runtime.ring_buffer import WeightRingBuffer
    from djinn.backend.runtime.weight_streamer import WeightStreamer
    from djinn.server.ring_buffer_model_cache import _register_and_attach_ring_model
    from djinn.server.host_load_admission import finish_host_load
    budget = HostMemoryBudget(1 << 20)
    monkeypatch.setattr(host_memory, '_budget', budget)
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Linear(16, 16, bias=False) for _ in range(4)])
    model.register_buffer('extra', torch.ones(1024, dtype=torch.uint8), persistent=False)
    identity = model.extra.untyped_storage()._cdata
    model._djinn_host_load_lease = budget.retain('loader', 'loader',
        list(model.parameters()) + list(model.buffers()))
    ring = WeightRingBuffer(3072, 'cpu', streaming_slots=2, slot_sizing='exact', host_backing='bounded')
    streamer = WeightStreamer(ring, torch.device('cpu'))
    _register_and_attach_ring_model(ring=ring, streamer=streamer, model=model, fingerprint='buffer',
                                  state_dict=model.state_dict(), content_digest=None)
    finish_host_load(model, published=True)
    assert model.extra.sum().item() == 1024
    assert identity in budget._storages
    assert budget._storages[identity]['owners']
