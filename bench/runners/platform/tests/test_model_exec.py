"""The per-tenant code path on CPU: KV kept across turns equals re-prefilling; prefix reuse equals recompute."""
import torch

from conftest import TINY
from model_exec import AgentSession, TensorSession, estimate_weight_bytes, is_oom, load_model


def greedy_reference(model, ids, n):
    """Full re-prefill greedy decode without a cache (the semantics the kept KV must reproduce)."""
    ids = list(ids)
    out = []
    with torch.no_grad():
        for _ in range(n):
            tok = int(model(input_ids=torch.tensor([ids]), use_cache=False).logits[0, -1].argmax())
            out.append(tok)
            ids.append(tok)
    return out, ids


def test_agent_kv_kept_across_turns_matches_reprefill():
    model = load_model(TINY, "cpu", torch.float32)
    s2 = AgentSession(model, "cpu")
    gen = []
    orig_forward = s2._forward

    def spy(ids):
        logits = orig_forward(ids)
        gen.append(int(logits.argmax()))
        return logits
    s2._forward = spy
    s2.turn(list(range(10, 30)), 3)
    ref, _ = greedy_reference(model, list(range(10, 30)), 3)
    assert gen == ref
    gen.clear()
    s2.turn(list(range(40, 48)), 4)
    ref2, _ = greedy_reference(model, list(range(10, 30)) + ref + list(range(40, 48)), 4)
    assert gen == ref2
    assert s2.length() == 20 + 3 + 8 + 3  # last generated token is pending, not yet in the KV


def test_agent_rollback_on_error():
    model = load_model(TINY, "cpu", torch.float32)
    s = AgentSession(model, "cpu")
    s.turn(list(range(10, 20)), 2)
    n0, p0 = s.length(), s.pending
    calls = {"n": 0}
    orig = s._forward

    def failing(ids):
        calls["n"] += 1
        if calls["n"] == 3:
            raise torch.OutOfMemoryError("CUDA out of memory (fake)")
        return orig(ids)
    s._forward = failing
    try:
        s.turn(list(range(30, 35)), 5)
    except torch.OutOfMemoryError as exc:
        assert is_oom(exc)
    else:
        raise AssertionError("expected OOM")
    assert s.length() == n0 and s.pending == p0


def test_tensor_step_capture_and_stateful_prefix():
    model = load_model(TINY, "cpu", torch.float32)
    t = TensorSession(model, "cpu")
    prefix, ids = list(range(5, 17)), list(range(100, 108))
    out1 = t.step(ids, 2, prefix)
    out2 = t.step(ids, 2, prefix)  # reuses the kept prefix
    assert out1.shape == (1, 8, 64) and out1.device.type == "cpu"
    assert t.prefix_cache.get_seq_length() == 12  # cropped back to the prefix
    # reference: one full forward over prefix + ids, layer-2 output rows of ids
    cap = []
    h = model.model.layers[2].register_forward_hook(lambda _m, _a, o: cap.append(o[0]))
    with torch.no_grad():
        model(input_ids=torch.tensor([prefix + ids]), use_cache=False)
    h.remove()
    torch.testing.assert_close(out1, cap[0][:, 12:], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(out2, out1, rtol=1e-5, atol=1e-5)
    last = TensorSession(model, "cpu", capture_rows="last").step(ids, 0)
    assert last.shape == (1, 1, 64)


def test_weight_estimate_tiny():
    model = load_model(TINY, "cpu", torch.float16)
    real = sum(p.numel() * p.element_size() for p in model.parameters())
    assert abs(estimate_weight_bytes(TINY) - real) / real < 0.05


def test_patch_replaces_hooked_positions_with_client_value():
    """Patch = replace the hook layer's output on the step positions with the seeded client value
    (the same draw as the Djinn and NDIF-style runners); prefix positions untouched; logits match a
    no-cache forward over prefix + ids with the same replacement."""
    from trace_io import int_seed, patch_value
    model = load_model(TINY, "cpu", torch.float32)
    ten = {"rng_seed": 42}
    prefix, ids = list(range(5, 17)), list(range(100, 108))
    value = patch_value(ten, 3, len(ids), 64)
    g = torch.Generator().manual_seed(int_seed(42, "patch", 3) % (1 << 31))
    assert torch.equal(value, (0.01 * torch.randn(1, 8, 64, generator=g)).half())
    seen = []
    pre = model.model.layers[2].register_forward_pre_hook(lambda m, a: seen.append(a[0].clone()))
    t = TensorSession(model, "cpu")
    logits = t.step(ids, 1, prefix, patch=value)  # layer 1's output feeds layer 2
    pre.remove()
    assert logits.shape == (1, 512)
    assert torch.equal(seen[-1], value.float())  # step forward covers only the new positions
    assert seen[0].shape[1] == 12  # the prefix forward ran unpatched

    def ref_hook(_m, _a, out):
        h = out[0].clone()
        h[:, 12:] = value.float()
        return (h,) + tuple(out[1:])
    h = model.model.layers[1].register_forward_hook(ref_hook)
    with torch.no_grad():
        ref = model(input_ids=torch.tensor([prefix + ids]), use_cache=False).logits[:, -1]
    h.remove()
    torch.testing.assert_close(logits, ref, rtol=1e-4, atol=1e-4)
    # second step reuses the kept prefix and gives the same result
    torch.testing.assert_close(t.step(ids, 1, prefix, patch=value), logits, rtol=1e-5, atol=1e-5)
    assert t.layer(5) is model.model.layers[1]  # hook_layer modulo the layer count, as other runners
