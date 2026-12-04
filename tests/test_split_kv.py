"""Independent checks for divergent split writers and charged host snapshots."""
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.cache_utils import DynamicCache

from djinn.server.split_kv import SplitForward, SplitKV, compatible, dense_span, profile
from djinn.server.state_publication import state_tensors


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_divergent_exact_writers_and_single_scratch(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is checked in the GPU run")
    torch.manual_seed(173)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, attn_implementation="sdpa",
        max_position_embeddings=512,
    )).to(device=device, dtype=torch.float16).eval()
    assert compatible(model)
    def ids(n):
        return torch.randint(0, 97, (1, n), device=device)
    with torch.inference_mode():
        prefix = model(ids(111), use_cache=True).past_key_values
        witness = tuple(t.clone() for pair in prefix for t in pair)
        opening = SimpleNamespace(cache=prefix, length=111)
        versions = [SplitKV(opening, ()), SplitKV(opening, ())]
        references = [DynamicCache.from_legacy_cache(prefix) for _ in versions]
        for index, count in ((0, 256), (1, 7), (0, 1), (1, 3)):
            inputs = ids(count)
            old = versions[index]
            forward = SplitForward(old, count, False)
            plan = profile(model, 111, old.get_seq_length() - 111, count)
            with forward.retain_until_complete():
                actual = model(inputs, use_cache=True, past_key_values=forward)
                if device == "cuda":
                    torch.cuda.current_stream().synchronize()
                versions[index] = forward.seal()
                assert sum(t.nbytes for t in forward.scratch) == plan.transient
            assert forward.scratch is None and not forward.tail
            assert versions[index].tail_bytes == plan.persistent
            expected = model(inputs, use_cache=True, past_key_values=references[index])
            assert torch.equal(actual.logits, expected.logits)
            references[index] = expected.past_key_values
            assert all(
                torch.equal(torch.cat((base, tail), dim=-2), ref)
                for pair in zip(prefix, versions[index].tail, references[index].to_legacy_cache())
                for base, tail, ref in zip(*pair))
        assert all(torch.equal(t, ref) for t, ref in zip(state_tensors(prefix), witness))
        assert set(t.data_ptr() for pair in versions[0].tail for t in pair).isdisjoint(
            t.data_ptr() for pair in versions[1].tail for t in pair)


def test_dense_physical_span_accepts_permutation_and_rejects_holes():
    value = torch.arange(16).view(1, 2, 4, 2).transpose(1, 2)
    assert torch.equal(dense_span(value).as_strided(value.shape, value.stride()), value)
    with pytest.raises(ValueError, match="non-dense"):
        dense_span(value[:, :, :, ::2])


@pytest.mark.parametrize("slab_bytes,host_stage", [(0, False), (512, True), (1 << 20, False), (0, True)])
def test_split_park_packs_exact_history_in_host_pool(monkeypatch, slab_bytes, host_stage):
    if not torch.cuda.is_available():
        pytest.skip("real pinned CUDA copy")
    from djinn.server.host_swap_pool_v2 import HostSwapPool
    from djinn.server.pinned_kv_slab import PinnedKVSlab

    monkeypatch.setenv("DJINN_KV_HOST_PREPIN_STRICT", "0")
    monkeypatch.setenv("DJINN_KV_HOST_PREPIN", "0")
    pool = HostSwapPool(pool_size_gb=0.01)
    pool._slab = PinnedKVSlab(slab_bytes) if slab_bytes else None
    prefix = tuple(tuple(torch.randn((1, 7, 2, 8), device="cuda").transpose(1, 2)
                         for _ in range(2)) for _ in range(3))
    tail = tuple(tuple(torch.randn((1, 2, 3, 8), device="cuda")
                       for _ in range(2)) for _ in prefix)
    state = SplitKV(SimpleNamespace(cache=prefix, length=7), tail)
    expected = tuple(tuple(torch.cat((p, t), dim=-2).cpu() for p, t in zip(a, b))
                     for a, b in zip(prefix, tail))
    if host_stage:
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *args: (0, 0))
    assert pool.allocate_and_swap("split", state, 0) == sum(
        t.nbytes for pair in expected for t in pair)
    image = pool.get_swapped_data("split")
    torch.cuda.synchronize()
    assert all(torch.equal(x, y) for a, b in zip(image, expected) for x, y in zip(a, b))
    restored = pool.restore_and_copy("split", 0)
    torch.cuda.synchronize()
    assert all(torch.equal(x.cpu(), y) for a, b in zip(restored, expected) for x, y in zip(a, b))


def test_failed_fence_quarantines_split_storage(monkeypatch):
    from djinn.server import completion_safe_launch as completion
    from djinn.server.completion_safe_launch import GpuCompletionUnknown

    monkeypatch.setattr(completion, "_completion_fault", None)
    monkeypatch.setattr(completion, "_quarantine", [])
    opening = SimpleNamespace(cache=((torch.zeros((1, 2, 3, 4)),) * 2,), length=3)
    forward = SplitForward(SplitKV(opening, ()), 1, False)
    new = torch.ones((1, 2, 1, 4))
    with pytest.raises(GpuCompletionUnknown):
        with forward.retain_until_complete():
            forward.update(new, new, 0)
            completion.mark_gpu_completion_unknown(RuntimeError("indeterminate terminal event"))
    assert forward in completion._quarantine
    assert forward.scratch and forward.tail
    with pytest.raises(GpuCompletionUnknown):
        completion.assert_gpu_completion_known()


def test_cancelled_joined_candidate_drops_unpublished_buffers():
    from asyncio import CancelledError

    base = torch.zeros((1, 2, 3, 4))
    opening = SimpleNamespace(cache=((base, base.clone()),), length=3)
    old = SplitKV(opening, ())
    forward = SplitForward(old, 1, False)
    new = torch.ones((1, 2, 1, 4))
    with pytest.raises(CancelledError):
        with forward.retain_until_complete():
            forward.update(new, new, 0)
            raise CancelledError
    assert forward.scratch is None and not forward.tail
    assert old.get_seq_length() == 3 and torch.count_nonzero(base) == 0


@pytest.mark.asyncio
async def test_shared_base_retirement_keeps_live_split_writer():
    from djinn.server.multi_tenant.kv_session_manager import KVSessionManager
    from djinn.server.public_prefix import ResidentOpening
    from djinn.server.state_publication import CompletedState, StateCompletion

    manager = KVSessionManager()
    cache = ((torch.zeros(1, 2, 3, 4), torch.ones(1, 2, 3, 4)),)
    base = ResidentOpening(("public",), {
        "past_key_values": cache, "logits": torch.zeros(1, 1, 8)}, None, 3)

    async def publish(owner, value):
        identity = await manager.capture_publication_identity(owner)
        proof = CompletedState.capture(identity, value, owner=value,
                                       completion=StateCompletion.cpu(), store_owned=True)
        return await manager.update_kv(
            owner, value, expected_identity=identity, completed_state=proof, public_opening=base)

    for name in ("reader", "writer"):
        await manager.get_or_create(name, -1)
        await publish(name, cache)
    state = SplitKV(base, ((torch.ones(1, 2, 1, 4), torch.zeros(1, 2, 1, 4)),))
    writer = await publish("writer", state)
    assert writer.content_version == 2 and manager.stats["kv_bytes_pinned"] == base.size + state.tail_bytes
    forward = SplitForward(state, 1, True)
    await manager.close_session("reader")
    assert base.owners == 1 and writer.kv_cache is state
    with forward.retain_until_complete():
        new = torch.zeros(1, 2, 1, 4)
        actual, _ = forward.update(new, new, 0)
        assert torch.equal(actual, torch.cat((cache[0][0], state.tail[0][0], new), dim=-2))
    await manager.close_session("writer")
    assert base.owners == 0 and manager.stats["kv_bytes_pinned"] == 0


def test_dense_restore_preview_uses_same_repriced_turn():
    from djinn.server.gpu_reservation import GpuReservationController
    from djinn.server.multi_tenant.kv_session_manager import KVSessionManager

    manager = KVSessionManager()
    controller = GpuReservationController(safety_margin_bytes=1024)
    controller.note_session_step("writer", "prefill", 16, 24)
    image = ((torch.zeros(1, 2, 24, 4), torch.zeros(1, 2, 24, 4)),)
    pool = SimpleNamespace(get_swapped_data=lambda sid: image)
    state = SimpleNamespace(session_id="writer", parked_split_priced=True)
    next_turn, dense = manager.restore_turn_profile(state, pool, controller, 24, None)
    ordinary = controller.preview_restore("writer", 1536, 24)
    repriced = controller.preview_restore("writer", 1536, 24, next_turn=next_turn)
    assert repriced["next_turn"] == next_turn
    assert dense.peak > 0 and repriced["demand_bytes"] >= ordinary["demand_bytes"]
    alias, growth = manager.restore_turn_profile(state, pool, controller, 24, object())
    assert alias == ordinary["next_turn"] and growth is None


def test_legacy_kv_geometry_does_not_require_transformers(monkeypatch):
    import builtins

    from djinn.server.kv_append import kv_tokens
    from djinn.server.multi_tenant.kv_session_manager import KVSessionManager

    original = builtins.__import__

    def no_transformers(name, *args, **kwargs):
        if name == "transformers" or name.startswith("transformers."):
            raise ModuleNotFoundError(name)
        return original(name, *args, **kwargs)

    tensor = torch.zeros(1, 2, 8, 4)
    monkeypatch.setattr(builtins, "__import__", no_transformers)
    assert kv_tokens(((tensor, tensor),)) == 8
    assert KVSessionManager()._estimate_size_bytes(tensor) == tensor.nbytes
