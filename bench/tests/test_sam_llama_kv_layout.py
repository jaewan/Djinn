"""The mixed adapters use a reserved tail only for the exact 512-token publication."""

from contextlib import contextmanager

import pytest
import torch
from transformers import DynamicCache, LlamaConfig, LlamaForCausalLM

from djinn.backend.runtime.host_memory import HostMemoryBudget
from djinn.server import gpu_serialization
from djinn.server.gpu_reservation import GpuReservationRejected
from experiments.llama_phase_placement.qualify import TOKENS, logits_digest
from experiments.sam_llama_placement import kv_layout
from experiments.sam_llama_placement.device_owner import Authority, DeviceOwner
from experiments.sam_llama_placement.llama_adapter import LlamaAdapter
from experiments.sam_llama_placement.native_adapter import NativeLlamaAdapter


class Controller:
    def __init__(self):
        self.charges = []
        self.refuse = False

    @contextmanager
    def reservation(self, *, phase, required_bytes, persistent_bytes, **kwargs):
        self.charges.append((phase, required_bytes, persistent_bytes))
        kwargs["restore_trace"].update(destination_bytes=persistent_bytes, current_workspace_bytes=required_bytes)
        if self.refuse:
            raise GpuReservationRejected(phase=phase, required_bytes=required_bytes, free_bytes=0,
                                         safety_margin_bytes=0)
        yield


@pytest.fixture
def model(monkeypatch):
    torch.manual_seed(247)
    config = LlamaConfig(vocab_size=2048, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024)
    config._attn_implementation = "sdpa"
    net = LlamaForCausalLM(config).eval()
    token_bytes = 2 * 2 * 2 * 16 * next(net.parameters()).element_size()
    monkeypatch.setattr(kv_layout, "TOKEN_BYTES", token_bytes)
    monkeypatch.setenv("DJINN_SERIALIZE_GPU_EXECUTION", "1")
    monkeypatch.setattr(gpu_serialization, "_lock", None)
    return net


def adapter_for(arm, mode, model):
    ctrl = Controller()
    owner = DeviceOwner(ctrl, HostMemoryBudget(2 << 20), lambda *args, **kwargs: None)
    constructor = LlamaAdapter if arm == "djinn" else NativeLlamaAdapter
    adapter = constructor(model, owner, incarnation="test", kv_layout=mode, device="cpu")
    return adapter, ctrl


def cache_tensors(cache):
    return cache.key_cache + cache.value_cache


def backings(cache):
    return {tensor.untyped_storage()._cdata for tensor in cache_tensors(cache)}


@torch.no_grad()
def oracle(model, adapter):
    prefix = model.model(input_ids=adapter.tokens, past_key_values=DynamicCache(), use_cache=True).past_key_values
    output = model(input_ids=adapter.next_token, past_key_values=DynamicCache.from_legacy_cache(prefix.to_legacy_cache()),
                   use_cache=True)
    return prefix, output


@pytest.mark.asyncio
async def test_native_spare_preserves_dense_attention_dispatch(model):
    adapter, _ = adapter_for("native", "spare", model)
    await adapter.seed()
    seen = []
    def observe(module, args, kwargs):
        logical = kwargs["past_key_values"]
        seen.append((isinstance(logical, DynamicCache), logical.get_seq_length()))
    handle = model.register_forward_pre_hook(observe, with_kwargs=True)
    try:
        await adapter.decode(Authority("test", "llama", 1, 1, "decode"))
        assert seen == [(True, TOKENS)]
    finally:
        handle.remove()
        await adapter.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("arm", ["native", "djinn"])
@pytest.mark.parametrize("mode", ["dense", "spare"])
async def test_real_adapter_publishes_exactly_once_at_the_charged_size(arm, mode, model):
    adapter, ctrl = adapter_for(arm, mode, model)
    prefix, expected = oracle(model, adapter)
    await adapter.seed()
    try:
        old = adapter.session.kv_cache
        original = backings(old)
        setup = (TOKENS + int(mode == "spare")) * kv_layout.TOKEN_BYTES
        destination = 0 if mode == "spare" else kv_layout.dense_bytes()
        assert sum(t.untyped_storage().nbytes() for t in cache_tensors(old)) == setup
        assert ctrl.charges[-1] == ("prefill", (384 << 20) + (TOKENS * kv_layout.TOKEN_BYTES if mode == "spare" else 0), setup)
        assert adapter.next_bytes == destination
        authority = Authority("test", "llama", 1, 1, "decode")
        action = await adapter.decode(authority)
        assert ctrl.charges[-1] == ("decode", adapter.workspace, destination)
        assert action.reply["logit_sha256"] == logits_digest(expected.logits[:, -1])
        assert action.reply["seq_length"] == 513 and adapter.session.content_version == 2
        published = adapter.session.kv_cache
        assert all(torch.equal(x,y) for x,y in zip(cache_tensors(published), cache_tensors(expected.past_key_values)))
        if mode == "spare":
            assert backings(published) == original
        else:
            assert backings(published).isdisjoint(original)
        assert old.get_seq_length() == 512
        assert all(torch.equal(x,y) for x,y in zip(cache_tensors(old), cache_tensors(prefix)))
        replay = await adapter.decode(authority)
        assert replay.reply == action.reply and replay.published_version is None and len(ctrl.charges) == 2
    finally:
        await adapter.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("arm", ["djinn", "native"])
async def test_refusal_preserves_spare_but_failed_write_requires_dense_retry(arm, model):
    adapter, ctrl = adapter_for(arm, "spare", model)
    prefix, expected = oracle(model, adapter)
    authority = Authority("test", "llama", 1, 1, "decode")
    await adapter.seed()
    try:
        ctrl.refuse = True
        with pytest.raises(GpuReservationRejected):
            await adapter.decode(authority)
        ctrl.refuse = False
        assert adapter.next_bytes == 0

        def interrupt_after_forward(*args):
            raise RuntimeError("after tail write")

        hook = model.register_forward_hook(interrupt_after_forward)
        try:
            with pytest.raises(RuntimeError, match="after tail write"):
                await adapter.decode(authority)
        finally:
            hook.remove()
        assert adapter.session.content_version == 1 and adapter.session.kv_cache.get_seq_length() == 512
        assert all(torch.equal(x,y) for x,y in zip(cache_tensors(adapter.session.kv_cache), cache_tensors(prefix)))
        assert adapter.next_bytes == kv_layout.dense_bytes()
        reply = (await adapter.decode(authority)).reply
        assert ctrl.charges[-1] == ("decode", adapter.workspace, kv_layout.dense_bytes())
        assert reply["logit_sha256"] == logits_digest(expected.logits[:, -1])
    finally:
        await adapter.close()


@pytest.mark.asyncio
async def test_borrowed_prefix_keeps_its_exact_storage_and_blocks_the_writer(model):
    from time import monotonic

    adapter, ctrl = adapter_for("djinn", "spare", model)
    await adapter.seed()
    peer = adapter.leases.admit_request("llama", 1, "peer", monotonic() + 60, uses_vmu_arena=False)
    try:
        source = adapter.session.kv_cache
        active = backings(source)
        assert adapter.next_bytes == kv_layout.dense_bytes()
        with pytest.raises(RuntimeError, match="REQUEST_LIFETIME_SESSION_BUSY"):
            await adapter.decode(Authority("test", "llama", 1, 1, "decode"))
        assert ctrl.charges[-1][2] == kv_layout.dense_bytes()
        assert backings(adapter.session.kv_cache) == active and source.get_seq_length() == 512
        assert adapter.session.content_version == 1 and adapter.reply is None
    finally:
        adapter.leases.release_request_hold(peer)
        await adapter.close()


@pytest.mark.asyncio
async def test_lost_extent_cannot_regrow_inside_a_zero_byte_reservation(model):
    from djinn.server import kv_append

    adapter, ctrl = adapter_for("djinn", "spare", model)
    _, expected = oracle(model, adapter)
    await adapter.seed()
    source = adapter.session.kv_cache
    original = backings(source)

    def earlier_writer(*unused):
        # The quote has already been admitted. A fork wins the first layer's value slot.
        kv_append.buffer_record(source.value_cache[0]).extent = TOKENS + 1

    hook = model.register_forward_pre_hook(earlier_writer)
    try:
        out = await adapter.decode(Authority("test", "llama", 1, 1, "decode"))
        assert [growth for phase, _, growth in ctrl.charges if phase == "decode"] == [0, kv_layout.dense_bytes()]
        assert backings(adapter.session.kv_cache).isdisjoint(original)
        assert source.get_seq_length() == 512 and adapter.session.content_version == 2
        assert out.reply["logit_sha256"] == logits_digest(expected.logits[:, -1])
    finally:
        hook.remove()
        await adapter.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("arm", ["native", "djinn"])
@pytest.mark.parametrize("mode,refuse", [("spare", False), ("dense", False), ("dense", True)])
async def test_resident_probe_uses_verified_reply_without_reclaim(arm, mode, refuse, model, monkeypatch):
    from time import monotonic_ns
    from types import SimpleNamespace
    from experiments.sam_llama_placement import kv_layout_probe
    from experiments.sam_llama_placement.campaign import Trial

    adapter, ctrl = adapter_for(arm, mode, model)
    _, expected = oracle(model, adapter)
    trace = []
    adapter.owner.record = lambda event, **row: trace.append(dict(event=event, ns=monotonic_ns(), **row))
    trial = Trial(arm, None, adapter.owner, SimpleNamespace(logits=[]), trace)
    trial.llama, trial.incarnation, trial.revision = adapter, "test", 1
    trial.sam = SimpleNamespace(placement=lambda: "gpu:original")
    monkeypatch.setattr(kv_layout_probe, "memory", lambda: {"allocated": 0, "reserved": 0, "driver_free": 100})
    peak = adapter.workspace + kv_layout.dense_bytes() + 1 if arm == "native" and mode == "dense" and not refuse else 0
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: peak)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: peak)
    await adapter.seed()
    try:
        ctrl.refuse = refuse
        digest = logits_digest(expected.logits[:, -1])
        sample = await kv_layout_probe.measure_resident(trial, digest, 2_000_000_000, mode)
        assert sample["admitted"] == sample["on_time"] == (not refuse)
        assert sample["within_decode_quote"] == (peak <= sample["quoted_peak_growth_bytes"])
        assert sample["quoted_peak_growth_bytes"] == adapter.workspace + sample["destination_bytes"]
        if refuse:
            assert sample["receipt"]["reason"] == "physical_hbm_reservation"
        assert sample["destination_bytes"] == (0 if mode == "spare" else kv_layout.dense_bytes())
        assert sample["new_kv_backing_bytes"] == (kv_layout.dense_bytes() if mode == "dense" and not refuse else 0)
        assert len([row for row in sample["actions"] if row["event"] == "settled"]) == 1
    finally:
        await adapter.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("arm", ["djinn", "native"])
async def test_rewrapped_prefix_needs_a_new_admission_even_with_identical_tensors(arm, model):
    adapter, ctrl = adapter_for(arm, "spare", model)
    _, expected = oracle(model, adapter)
    await adapter.seed()
    try:
        original = adapter.session.kv_cache
        replacement = DynamicCache.from_legacy_cache(original.to_legacy_cache())
        # A new wrapper cannot inherit the exact publication's private slot.
        replacement._study_decode_slot = original._study_decode_slot
        adapter.session.kv_cache = replacement
        assert backings(replacement) == backings(original)
        assert adapter.next_bytes == kv_layout.dense_bytes()
        reply = (await adapter.decode(Authority("test", "llama", 1, 1, "decode"))).reply
        assert ctrl.charges[-1] == ("decode", adapter.workspace, kv_layout.dense_bytes())
        assert backings(adapter.session.kv_cache).isdisjoint(backings(original))
        assert original.get_seq_length() == TOKENS
        assert reply["logit_sha256"] == logits_digest(expected.logits[:, -1])
    finally:
        await adapter.close()



def test_four_block_pilot_grades_matched_admission_separately_from_deadlines(tmp_path):
    import json
    from hashlib import sha256
    from experiments.sam_llama_placement.run_kv_layout_probe import cells, summarize

    size = (64 << 20) + (128 << 10)
    ws = 11 << 20
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(deadlines_ns=dict(decode=10), execution_profile=dict(decode_workspace_bytes=ws),
                                        baseline=dict(llama_oracle_sha256="digest"))))
    identity = sha256(manifest.read_bytes()).hexdigest()
    schedule = list(cells())
    assert len(set(schedule)) == len(schedule) == 64
    for block, cap, arm, layout, warm in schedule:
        name = f"block-{block}-{cap}-{arm}-{layout}-{'warm' if warm else 'cold'}.json"
        record = dict(block=block, cap_gib=cap, arm=arm, kv_layout=layout, prewarmed=warm,
                      live_prefixes=11, manifest_sha256=identity)
        dense = layout == "dense"
        ok = not dense or cap == 19.5
        within_deadline = ok and (dense or block != 3)
        destination = size if dense else 0
        reply = dict(status="ok", logits=["digest"], revision=2, seq_length=513) if ok else dict(
            status="error", reason="physical_hbm_reservation")
        reply["received_ns"] = 9 if within_deadline else 12
        sample = dict(receipt=reply, deadline_ns=10, admitted=ok, on_time=within_deadline,
                      prefill_kv_bytes=(64 << 20) if dense else size, destination_bytes=destination,
                      new_kv_backing_bytes=destination if ok else 0, initial_memory=dict(allocated=0),
                      peak_allocated=destination if ok else 0, quoted_peak_growth_bytes=destination + ws,
                      peak_reserved=size, within_decode_quote=True)
        record.update(status="complete", exact_sam_resume=True, sample=sample)
        if arm == "native" and block == 2 and dense:
            record.update(status="setup_refused", stage="setup", refusal=dict(code="RESOURCE_EXHAUSTED"))
            record.pop("sample")
        (tmp_path / name).write_text(json.dumps(record))

    groups = summarize(tmp_path, manifest)
    assert len(groups) == 8
    for group in groups:
        matched = 3 if group["arm"] == "native" else 4
        tight = group["cap_gib"] == 16.5
        assert (group["matched"], group["setup_refused"]) == (matched, 4 - matched)
        assert group["admission_gains"] == (matched if tight else 0)
        assert group["deadline_gains"] == (matched - 1 if tight else 0)
        assert group["deadline_losses"] == int(not tight)
    target = tmp_path / "block-0-16.5-djinn-spare-warm.json"
    wrong = json.loads(target.read_bytes())
    wrong["sample"]["receipt"]["logits"] = ["wrong"]
    target.write_text(json.dumps(wrong))
    with pytest.raises(ValueError, match="inconsistent measurements"):
        summarize(tmp_path, manifest)


def test_mixed_qualification_uses_device_specific_references():
    from experiments.sam_llama_placement.qualify import check_oracle_device

    a40 = {"gpu": "NVIDIA A40"}
    h100 = {"gpu": "NVIDIA H100 80GB HBM3"}
    check_oracle_device(a40["gpu"], {}, a40)  # Original A40 SAM image predates the GPU field.
    check_oracle_device(h100["gpu"], h100, h100)
    for sam, llama in (({}, a40), (a40, h100), (h100, a40)):
        with pytest.raises(ValueError, match="isolated references"):
            check_oracle_device(h100["gpu"], sam, llama)
