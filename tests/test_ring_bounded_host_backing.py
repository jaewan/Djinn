"""Bounded host backing: same weights, without pinning the whole model.

Under the default "pinned" policy every streamed block gets its own
concatenated, pinned host copy, so pinned host memory scales with the streamed
payload -- about 98 GiB for Llama-2-70B against a 34 GiB ring, unswappable and
irreclaimable. Measured on this A40, that host cost is roughly 2.2x the card's
own HBM, which is what the oversized-execution claim actually costs the host.

"bounded" keeps the checkpoint's own slices (normally mmap views, so the bytes
stay reclaimable page cache) and stages transfers through a fixed pinned pool
sized by the ring's slot geometry rather than by the model. It buys that with
one host copy per block per pass.

The contract these tests hold to: identical bytes and identical outputs under
either policy, a staging pool that does not grow with the model, and refusals
rather than silent partial transfers when a block's sources cannot reconstruct
it exactly.
"""
import copy

import pytest
import torch
import torch.nn as nn

from djinn.backend.runtime.ring_buffer import WeightRingBuffer
from djinn.backend.runtime.weight_hooks import RingBufferHookManager
from djinn.backend.runtime.weight_streamer import RingPrefetchError, WeightStreamer

RING_BYTES = 3072


class Blocks(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(
            [nn.Linear(16, 16, bias=False) for _ in range(4)]
        )

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


def build(policy, model, device="cpu", capacity=RING_BYTES):
    ring = WeightRingBuffer(capacity, device, streaming_slots=2,
                            slot_sizing="exact", host_backing=policy)
    registration = ring.register_model("m", model.state_dict())
    streamer = WeightStreamer(ring_buffer=ring, device=torch.device(device))
    hooks = RingBufferHookManager(model=model, ring_buffer=ring, model_id="m",
                                  streamer=streamer,
                                  layer_names=registration.layer_names)
    hooks.install_hooks()
    return ring, registration, streamer, hooks


def test_policy_must_be_recognised():
    with pytest.raises(ValueError):
        WeightRingBuffer(RING_BYTES, "cpu", host_backing="whatever")


def test_default_policy_is_unchanged():
    """Every qualified capture so far used pinned backing; keep it the default."""
    assert WeightRingBuffer(RING_BYTES, "cpu").host_backing == "pinned"


def test_bounded_does_not_build_a_per_block_host_copy():
    torch.manual_seed(11)
    ring, registration, _, _ = build("bounded", Blocks().eval())
    streamed = [b for b in registration.blocks if not b.is_resident]
    assert streamed
    for block in streamed:
        assert block.host_buffer is None
        assert set(block.host_sources) == set(block.param_offsets)


def test_pinned_policy_still_builds_one(monkeypatch):
    torch.manual_seed(11)
    ring, registration, _, _ = build("pinned", Blocks().eval())
    streamed = [b for b in registration.blocks if not b.is_resident]
    for block in streamed:
        assert block.host_buffer is not None
        assert block.host_sources == {}


def test_ledger_reports_the_host_cost_of_each_policy():
    """The device ledger never showed what the placement costs the host."""
    torch.manual_seed(11)
    model = Blocks().eval()
    pinned, _, _, _ = build("pinned", copy.deepcopy(model))
    bounded, breg, _, _ = build("bounded", copy.deepcopy(model))

    p = pinned.registrations["m"].streaming_layout
    b = breg.streaming_layout
    assert p["host_backing_policy"] == "pinned"
    assert b["host_backing_policy"] == "bounded"
    # Bounded retains the same payload, but as source slices rather than a
    # second pinned copy of it.
    assert b["host_source_bytes"] == p["streamed_weight_bytes_per_pass"]
    assert b["pinned_host_bytes"] == 0


def test_both_policies_produce_identical_output():
    """The whole change is a memory-placement decision, not a numerical one."""
    torch.manual_seed(4242)
    model = Blocks().eval()
    oracle = copy.deepcopy(model)
    x = torch.randn(3, 16)
    with torch.no_grad():
        expected = oracle(x)

    outputs = []
    for policy in ("pinned", "bounded"):
        candidate = copy.deepcopy(model)
        build(policy, candidate)
        with torch.no_grad():
            outputs.append(candidate(x))
    assert torch.equal(outputs[0], expected)
    assert torch.equal(outputs[1], expected)
    assert torch.equal(outputs[0], outputs[1])


def test_bounded_survives_repeated_passes_through_reused_slots():
    """Slot reuse is where a staging-buffer lifetime error would show up."""
    torch.manual_seed(99)
    model = Blocks().eval()
    oracle = copy.deepcopy(model)
    build("bounded", model)
    x = torch.randn(2, 16)
    with torch.no_grad():
        expected = oracle(x)
        for _ in range(5):
            assert torch.equal(model(x), expected)


def test_staging_pool_is_bounded_by_slot_geometry_not_model_size():
    torch.manual_seed(7)
    model = Blocks().eval()
    ring, registration, streamer, _ = build("bounded", model)
    with torch.no_grad():
        model(torch.randn(1, 16))
    pool = streamer._staging_pool
    slot_capacity = registration.streaming_slots[0].capacity_bytes
    assert len(pool) == WeightStreamer.STAGING_BUFFERS
    assert all(buffer.numel() == slot_capacity for buffer in pool)
    streamed_bytes = registration.streamed_bytes
    assert sum(b.numel() for b in pool) < streamed_bytes


def test_staging_pool_is_not_reallocated_after_first_use():
    """Regrowing it would free buffers an in-flight copy is still reading."""
    torch.manual_seed(7)
    model = Blocks().eval()
    _, _, streamer, _ = build("bounded", model)
    with torch.no_grad():
        model(torch.randn(1, 16))
    first = [b.data_ptr() for b in streamer._staging_pool]
    with torch.no_grad():
        model(torch.randn(1, 16))
    assert [b.data_ptr() for b in streamer._staging_pool] == first


@pytest.mark.parametrize("defect", ["missing", "short", "noncontiguous"])
def test_unreconstructable_sources_are_refused(defect):
    torch.manual_seed(7)
    model = Blocks().eval()
    ring, registration, streamer, _ = build("bounded", model)
    block = next(b for b in registration.blocks if not b.is_resident)
    name = next(iter(block.param_offsets))
    if defect == "missing":
        del block.host_sources[name]
    elif defect == "short":
        block.host_sources[name] = block.host_sources[name][:2]
    else:
        block.host_sources[name] = block.host_sources[name].view(-1, 2).t()

    with torch.no_grad(), pytest.raises(RingPrefetchError):
        model(torch.randn(1, 16))


def test_block_larger_than_the_staging_pool_is_refused():
    """The pool is fixed at first use, so an oversized block must refuse.

    It cannot be grown to fit: reallocating would drop buffers that an
    in-flight, non-blocking H2D copy is still reading.
    """
    torch.manual_seed(7)
    model = Blocks().eval()
    ring, registration, _, _ = build("bounded", model)
    block = next(b for b in registration.blocks if not b.is_resident)

    fresh = WeightStreamer(ring_buffer=ring, device=torch.device("cpu"))
    fresh._staging_buffer(block.total_bytes - 1)
    with pytest.raises(RingPrefetchError):
        fresh._stage_block(block, block.total_bytes - 1)


# --------------------------------------------------------------------------
# The staging pool's event discipline only exists on a real stream: on CPU
# there is no prefetch stream, so none of the reuse hazards above are
# reachable. These run the same contract against actual pinned memory,
# asynchronous H2D copies and slot reuse.
# --------------------------------------------------------------------------

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(),
                                   reason="requires CUDA")


@requires_cuda
@pytest.mark.gpu
def test_gpu_bounded_matches_pinned_and_the_unstreamed_model():
    torch.manual_seed(31337)
    model = Blocks().eval()
    oracle = copy.deepcopy(model).cuda()
    x = torch.randn(3, 16, device="cuda")
    with torch.no_grad():
        expected = oracle(x)

    results = {}
    for policy in ("pinned", "bounded"):
        candidate = copy.deepcopy(model)
        build(policy, candidate, device="cuda:0")
        with torch.no_grad():
            results[policy] = candidate(x)
    assert torch.equal(results["pinned"], expected)
    assert torch.equal(results["bounded"], expected)


@requires_cuda
@pytest.mark.gpu
def test_gpu_bounded_staging_is_pinned_bounded_and_reused_safely():
    torch.manual_seed(1234)
    model = Blocks().eval()
    oracle = copy.deepcopy(model).cuda()
    ring, registration, streamer, _ = build("bounded", model, device="cuda:0")
    x = torch.randn(2, 16, device="cuda")
    with torch.no_grad():
        expected = oracle(x)
        # Many passes over two slots and two staging buffers: a missing event
        # wait would let a refill race an in-flight copy and corrupt weights.
        for _ in range(25):
            assert torch.equal(model(x), expected)

    pool = streamer._staging_pool
    assert all(buffer.is_pinned() for buffer in pool)
    assert len(pool) == WeightStreamer.STAGING_BUFFERS
    assert sum(b.numel() for b in pool) < registration.streamed_bytes
    assert registration.streaming_layout["pinned_host_bytes"] == 0
    assert streamer.stats["staged_host_bytes"] > 0


class Wide(nn.Module):
    """Blocks big enough that an H2D copy is still in flight at the next refill."""

    def __init__(self, n=8, d=2048):
        super().__init__()
        self.layers = nn.ModuleList(
            [nn.Linear(d, d, bias=False) for _ in range(n)]
        )
        with torch.no_grad():
            for i, layer in enumerate(self.layers):
                layer.weight.fill_(float(i + 1) / 100.0)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


@requires_cuda
@pytest.mark.gpu
def test_gpu_staging_reuse_waits_for_the_transfer_it_would_overwrite():
    """The staging event is load-bearing, and this is the case that shows it.

    With two staging buffers and two slots the two indices advance in lockstep,
    so a buffer is only refilled after compute has already read the slot it fed
    -- the wait is redundant and its absence is invisible. At the default THREE
    slots the indices desynchronise, and refilling a buffer whose H2D copy is
    still in flight silently hands one block another block's bytes.

    Measured with the wait removed: 28 of 30 passes returned wrong values.
    """
    torch.manual_seed(5)
    model = Wide().eval()
    oracle = copy.deepcopy(model).cuda()
    x = torch.randn(1, 2048, device="cuda")
    with torch.no_grad():
        expected = oracle(x)

    ring = WeightRingBuffer(64 * 2**20, "cuda:0", streaming_slots=3,
                            slot_sizing="exact", host_backing="bounded")
    registration = ring.register_model("m", model.state_dict())
    streamer = WeightStreamer(ring_buffer=ring, device=torch.device("cuda:0"))
    hooks = RingBufferHookManager(model=model, ring_buffer=ring, model_id="m",
                                  streamer=streamer,
                                  layer_names=registration.layer_names)
    hooks.install_hooks()
    assert len(registration.streaming_slots) == 3
    assert WeightStreamer.STAGING_BUFFERS != len(registration.streaming_slots)

    with torch.no_grad():
        for _ in range(10):
            assert torch.equal(model(x), expected)


def test_staging_is_reserved_at_install_not_mid_decode():
    """A declared resource is acquired when it is declared.

    Lazy allocation put a pinned reservation inside the first decode and left
    it invisible to any observation taken before the first request.
    """
    torch.manual_seed(7)
    model = Blocks().eval()
    ring, registration, streamer, _ = build("bounded", model)
    assert getattr(streamer, "_staging_pool", None), "pool should exist before any forward"
    slot_capacity = registration.streaming_slots[0].capacity_bytes
    assert all(b.numel() == slot_capacity for b in streamer._staging_pool)


def test_pinned_policy_reserves_no_staging_pool():
    torch.manual_seed(7)
    _, _, streamer, _ = build("pinned", Blocks().eval())
    assert getattr(streamer, "_staging_pool", None) is None


class MultiParamBlocks(nn.Module):
    """Blocks holding SEVERAL equal-sized parameters, as real layers do.

    A block with one parameter cannot express a mis-pairing at all, so a
    single-parameter fixture silently proves nothing about it.
    """

    def __init__(self, n=4):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "q": nn.Linear(16, 16, bias=False),
                "k": nn.Linear(16, 16, bias=False),
                "o": nn.Linear(16, 16, bias=False),
            }) for _ in range(n)
        ])

    def forward(self, x):
        for layer in self.layers:
            x = layer["o"](layer["k"](layer["q"](x)))
        return x


def test_every_bounded_source_holds_its_own_parameter_bytes():
    """Content, not just length: equal-sized parameters would hide a mis-pairing.

    `host_sources` used to be built by zipping `param_offsets` against a
    separately accumulated tensor list, so the mapping was positional. On Llama
    `q_proj` and `o_proj` are both 8192x8192 and `k_proj`/`v_proj` both
    8192x1024, so a swap between them passes every byte-length check and yields
    silently wrong weights.
    """
    torch.manual_seed(17)
    model = MultiParamBlocks().eval()
    expected = {k: v.clone() for k, v in model.state_dict().items()}
    ring, registration, _, _ = build("bounded", model, capacity=8192)

    multi = [b for b in registration.blocks if len(b.host_sources) > 1]
    assert multi, "fixture must produce blocks holding several parameters"

    checked = 0
    for block in registration.blocks:
        for name, source in block.host_sources.items():
            allocation = registration.layer_allocations[name]
            recovered = source.view(allocation.dtype).view(allocation.shape)
            assert torch.equal(recovered, expected[name]), name
            checked += 1
    assert checked, "expected streamed blocks with sources"


def test_bounded_sources_are_distinct_storages_per_parameter():
    """A mis-pairing can also show up as two names sharing one source."""
    torch.manual_seed(17)
    model = MultiParamBlocks().eval()
    ring, registration, _, _ = build("bounded", model, capacity=8192)
    seen = {}
    for block in registration.blocks:
        for name, source in block.host_sources.items():
            key = (source.data_ptr(), source.numel())
            assert key not in seen, f"{name} shares backing with {seen.get(key)}"
            seen[key] = name


# --------------------------------------------------------------------------
# Retirement reconstructs a streamed parameter's authoritative host weights.
# Under `pinned` it reads them out of the concatenated copy; under `bounded`
# there is no such copy and it must use the checkpoint's own slice. That branch
# was added with this policy and had no test exercising the actual protocol.
# --------------------------------------------------------------------------

def test_bounded_retirement_restores_the_original_checkpoint_weights():
    import copy as _copy
    from types import SimpleNamespace
    from djinn.server.model_cache_v23 import ModelCacheV23
    from djinn.server import ring_buffer_model_cache as attachment

    torch.manual_seed(921)
    model = Blocks().eval()
    expected = _copy.deepcopy(model).eval()
    ring = WeightRingBuffer(RING_BYTES, "cpu", streaming_slots=2,
                            slot_sizing="exact", host_backing="bounded")
    streamer = WeightStreamer(ring_buffer=ring, device=torch.device("cpu"))
    registration = ring.register_model("a", model.state_dict())
    manager = RingBufferHookManager(model=model, ring_buffer=ring, model_id="a",
                                    streamer=streamer,
                                    layer_names=registration.layer_names)
    manager.install_hooks()
    model._djinn_ring_streaming = manager

    cache = ModelCacheV23(vmu=SimpleNamespace(device=torch.device("cpu")))
    from djinn.server.model_cache_v23 import digest_state_dict
    cache._digests['a'] = digest_state_dict(expected.state_dict(), 'full')
    with cache.lock:
        cache._publish_model_locked('a', model)
    saved = dict(attachment._SHARED_RING)
    attachment._SHARED_RING[0] = (ring, streamer)
    try:
        assert any(not b.is_resident for b in registration.blocks)
        value = torch.randn(3, 16)
        with torch.no_grad():
            assert torch.equal(model(value), expected(value))

        with cache.ring_turnover_scope("a", assert_quiescent=lambda: None) as permit:
            receipt = cache.retire_ring_model("a", permit=permit)
        assert receipt["host_detached"]

        storage = ring.buffer.untyped_storage()._cdata
        for name, tensor in model.state_dict().items():
            assert torch.equal(tensor, expected.state_dict()[name]), name
            assert tensor.untyped_storage()._cdata != storage
        with pytest.raises(RuntimeError, match="RING_MODEL_RETIRED"):
            model(value)
    finally:
        attachment._SHARED_RING.clear()
        attachment._SHARED_RING.update(saved)


def test_staging_pool_refuses_a_larger_slot_geometry_at_install():
    """Reported by external review: installation reported streaming active while
    retaining a pool sized for the previous, smaller registration, and the
    failure surfaced in the first forward instead.
    """
    torch.manual_seed(3)
    ring = WeightRingBuffer(RING_BYTES, "cpu", streaming_slots=2,
                            slot_sizing="exact", host_backing="bounded")
    streamer = WeightStreamer(ring_buffer=ring, device=torch.device("cpu"))

    small = Blocks().eval()
    r1 = ring.register_model("small", small.state_dict())
    assert r1.streaming_slots, "fixture must stream"
    m1 = RingBufferHookManager(model=small, ring_buffer=ring, model_id="small",
                               streamer=streamer, layer_names=r1.layer_names)
    m1.install_hooks()
    pool_before = [b.numel() for b in streamer._staging_pool]

    class Wider(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList(
                [nn.Linear(24, 24, bias=False) for _ in range(4)])

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

    m1.remove_hooks()
    del ring.registrations["small"]
    wider = Wider().eval()
    r2 = ring.register_model("wide", wider.state_dict())
    assert r2.streaming_slots[0].capacity_bytes > pool_before[0]
    m2 = RingBufferHookManager(model=wider, ring_buffer=ring, model_id="wide",
                               streamer=streamer, layer_names=r2.layer_names)
    with pytest.raises(RingPrefetchError, match="RING_STAGING_TOO_SMALL"):
        m2.install_hooks()
    assert not m2.streaming_active


# --------------------------------------------------------------------------
# External review: "bounded backing only bounds its staging pool: its retained
# sources are reclaimable checkpoint mappings only when the loader actually
# provides that backing." A GPU input or a noncontiguous tensor is copied to
# host during registration, and the resulting anonymous memory is not
# reclaimable -- the opposite of the policy's central property.
# --------------------------------------------------------------------------

def test_bounded_records_which_sources_are_views_and_which_are_copies():
    torch.manual_seed(5)
    model = Blocks().eval()
    ring, registration, _, _ = build("bounded", model)
    layout = registration.streaming_layout
    assert layout['host_source_copied_bytes'] == 0, "contiguous CPU sources are views"
    assert layout['host_source_view_bytes'] == layout['host_source_bytes']


def test_noncontiguous_sources_are_reported_as_copies_not_mappings():
    """`.contiguous()` materialises anonymous memory; the ledger must say so."""
    torch.manual_seed(5)
    model = Blocks().eval()
    state = model.state_dict()
    # A transposed view of each weight: same bytes, not contiguous.
    state = {k: v.t() for k, v in state.items()}

    ring = WeightRingBuffer(RING_BYTES, "cpu", streaming_slots=2,
                            slot_sizing="exact", host_backing="bounded")
    registration = ring.register_model("m", state)
    layout = registration.streaming_layout
    assert layout['host_source_copied_bytes'] > 0
    assert layout['host_source_view_bytes'] == 0
    # The claim that bounded's host cost is reclaimable does not hold here.
    assert layout['host_source_copied_bytes'] == layout['host_source_bytes']


def test_anonymous_views_do_not_become_checkpoint_or_reclaimable_bytes():
    _, registration, _, _ = build('bounded', Blocks().eval())
    observed = registration.streaming_layout['host_source_provenance']
    total = registration.streamed_bytes
    assert observed['flatten_view_bytes'] == total
    assert observed['retained_bytes_by_backing']['anonymous'] == total
    assert observed['retained_bytes_by_backing']['file_mapping'] == 0
    assert observed['reclaimable_bytes'] is None
    assert observed['physical_resident_bytes'] is None
    assert observed['checkpoint_identity_verified'] is False


def test_real_file_mapping_offsets_aliases_and_storage_owners(tmp_path):
    from djinn.backend.runtime.host_source_provenance import describe_host_sources
    path = tmp_path / 'weights.bin'
    torch.arange(1024, dtype=torch.float32).numpy().tofile(path)
    mapped = torch.from_file(str(path), shared=False, size=1024, dtype=torch.float32)
    sources = dict(a=mapped[16:272], alias=mapped[16:272], b=mapped[272:528])
    observed = describe_host_sources(sources, {})
    assert observed['retained_bytes_by_backing']['file_mapping'] == 3072
    assert observed['unique_storage_extent_bytes'] == 4096
    assert observed['unique_tensor_span_bytes'] == 2048
    assert observed['aliased_logical_bytes'] == 1024
    assert observed['sources']['a']['mapping']['tensor_file_offset'] == 64
    assert observed['sources']['b']['mapping']['tensor_file_offset'] == 1088
    assert observed['sources']['a']['mapping']['path'] == str(path)
    # Private mapped writes may create anonymous COW pages. File VMA identity
    # survives that write, so neither mapping nor view counts imply reclaimability.
    mapped[16] = -1
    assert describe_host_sources(sources, {})['reclaimable_bytes'] is None

    model = Blocks().eval()
    state = {k: mapped[:256].view(16, 16) for k in model.state_dict()}
    ring = WeightRingBuffer(RING_BYTES, 'cpu', streaming_slots=2,
                            slot_sizing='exact', host_backing='bounded')
    registration = ring.register_model('mapped', state)
    del mapped, state, sources
    # The retained tensors, including their storage owners, outlive the loader.
    streamer = WeightStreamer(ring, torch.device('cpu'))
    streamer.prepare_staging(registration)
    block = next(b for b in registration.blocks if not b.is_resident)
    _, staged = streamer._stage_block(block, registration.streaming_slots[0].capacity_bytes)
    assert staged.view(torch.float32)[16].item() == -1
    assert registration.streaming_layout['host_source_provenance']['retained_bytes_by_backing']['file_mapping'] == registration.streamed_bytes


def test_noncontiguous_file_sources_become_anonymous(tmp_path):
    path = tmp_path / 'weights.bin'
    torch.ones(256).numpy().tofile(path)
    mapped = torch.from_file(str(path), size=256).view(16, 16).t()
    state = {k: mapped for k in Blocks().state_dict()}
    ring = WeightRingBuffer(RING_BYTES, 'cpu', streaming_slots=2,
                            slot_sizing='exact', host_backing='bounded')
    registration = ring.register_model('copy', state)
    observed = registration.streaming_layout['host_source_provenance']
    assert observed['flatten_copy_bytes'] == registration.streamed_bytes
    assert observed['retained_bytes_by_backing']['anonymous'] == registration.streamed_bytes
    assert observed['retained_bytes_by_backing']['file_mapping'] == 0


def test_missing_mapping_observation_is_unknown(monkeypatch):
    import djinn.backend.runtime.host_source_provenance as provenance
    monkeypatch.setattr(provenance, 'read_process_mappings', lambda: [])
    _, registration, _, _ = build('bounded', Blocks().eval())
    observed = registration.streaming_layout['host_source_provenance']
    assert observed['retained_bytes_by_backing']['unknown'] == registration.streamed_bytes
    assert observed['reclaimable_bytes'] is None


def test_packed_policy_counts_actual_retained_copy():
    _, registration, _, _ = build('pinned', Blocks().eval())
    observed = registration.streaming_layout['host_source_provenance']
    assert observed['additional_backing_copy_bytes'] == registration.streamed_bytes
    assert observed['retained_logical_bytes'] == registration.streamed_bytes
    assert observed['retained_bytes_by_backing']['anonymous'] == registration.streamed_bytes


@pytest.mark.skipif(not torch.cuda.is_available(), reason='GPU-origin provenance gate')
def test_gpu_origin_normalization_is_separate_from_flattening():
    model = Blocks().eval().cuda()
    ring = WeightRingBuffer(RING_BYTES, 'cpu', streaming_slots=2,
                            slot_sizing='exact', host_backing='bounded')
    registration = ring.register_model('gpu-origin', model.state_dict())
    observed = registration.streaming_layout['host_source_provenance']
    assert observed['device_to_host_copy_bytes'] == registration.streamed_bytes
    assert observed['flatten_view_bytes'] == registration.streamed_bytes
    assert observed['retained_bytes_by_backing']['anonymous'] == registration.streamed_bytes
    assert observed['retained_bytes_by_backing']['file_mapping'] == 0


@requires_cuda
@pytest.mark.gpu
def test_gpu_delayed_dma_keeps_staging_source_alive_until_copy_finishes():
    """Make the reuse hazard explicit instead of relying on host/DMA speed.

    The first DMA is queued behind a short GPU delay. Cycling the two-buffer
    pool before it runs must wait for that DMA to consume its original bytes.
    Removing the fence yields the third block's bytes in the first destination.
    """
    from types import SimpleNamespace
    ring = WeightRingBuffer(8192, 'cuda:0', host_backing='bounded')
    streamer = WeightStreamer(ring, torch.device('cuda:0'))
    def block(value):
        return SimpleNamespace(total_bytes=4096, param_offsets={'p': (0, 4096)},
                               host_sources={'p': torch.full((4096,), value, dtype=torch.uint8)})
    _, original = streamer._stage_block(block(1), 4096)
    destination = torch.empty(4096, dtype=torch.uint8, device='cuda:0')
    delayed = torch.cuda.Stream()
    with torch.cuda.stream(delayed):
        torch.cuda._sleep(50_000_000)
        destination.copy_(original, non_blocking=True)
        streamer._staging_events[0].record(delayed)
    streamer._stage_block(block(2), 4096)
    streamer._stage_block(block(3), 4096)
    delayed.synchronize()
    assert torch.equal(destination.cpu(), torch.ones(4096, dtype=torch.uint8))
