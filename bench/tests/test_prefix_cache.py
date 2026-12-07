"""statetenant_20261130 baselines: the hook service's per-tenant prefix-KV cache (CPU, tiny model)."""
import pytest
import torch

from runners.base import Unit
from runners.hf import tiny_llama
from runners.ndif_style.runner import NdifStyleRunner, PrefixCache, _kv_bytes, _prefill_kv


class Svc(NdifStyleRunner):
    def __init__(self, mode, capacity=0):
        self.device, self.clock = "cpu", lambda: 0.0
        self.models = {"llama3-8b": tiny_llama("llama3-8b")}
        self.prefix_cache = PrefixCache(mode, capacity, "cpu")
        self.out = []

    def complete(self, unit, status, end, **kw):
        self.out.append(status)


def _unit(tid, step, capture="output", prefix=24):
    tenant = {"tenant": tid, "model": "llama3-8b", "context_tokens": prefix, "rng_seed": hash(tid) % 1000}
    line = {"kind": "step", "tenant": tid, "step": step, "input_tokens": 8, "hook_layer": 1,
            "capture": capture, "stateful_prefix_tokens": prefix}
    return Unit(line, tenant, 0.0)


def _captured(svc, unit):
    """Run one step and return what the hook captured (patch: last-position logits)."""
    seen = []
    real = torch.Tensor.to

    def spy(t, *a, **k):
        out = real(t, *a, **k)
        if a and a[0] == "cpu" and t.dim() >= 2:
            seen.append(out)
        return out
    torch.Tensor.to = spy
    try:
        with torch.no_grad():
            svc.tensor_step(unit)
    finally:
        torch.Tensor.to = real
    return seen[-1]


@pytest.mark.parametrize("capture", ["output", "patch"])
@pytest.mark.parametrize("mode", ["drop", "host"])
def test_cached_prefix_gives_the_same_step_result_as_recomputing_it(mode, capture):
    stateless, cached = Svc("none"), Svc(mode)
    for step in range(3):
        a = _captured(stateless, _unit("t0", step, capture))
        b = _captured(cached, _unit("t0", step, capture))
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)
    assert cached.prefix_cache.stats["computed"] == 1 and cached.prefix_cache.stats["hits"] == 2
    assert stateless.out == cached.out == ["ok"] * 3


def test_lru_drop_recomputes_and_host_restores_under_a_device_budget():
    model = tiny_llama("llama3-8b")
    one = _kv_bytes(_prefill_kv(model, list(range(3, 27)), "cpu"))
    for mode, refill in (("drop", "computed"), ("host", "restored")):
        svc = Svc(mode, capacity=2 * one)                 # room for two tenants' prefixes
        for tid in ("t0", "t1", "t2", "t0"):              # t2 evicts t0; t0 comes back
            _captured(svc, _unit(tid, 0))
        st = svc.prefix_cache.stats
        assert len(svc.prefix_cache.gpu) == 2
        if mode == "drop":
            assert st["computed"] == 4 and st["dropped"] == 2 and st["restored"] == 0
        else:
            assert st["computed"] == 3 and st["restored"] == 1 and st["offloaded"] == 2


def test_cached_kv_is_not_mutated_by_steps():
    svc = Svc("drop")
    _captured(svc, _unit("t0", 0))
    kv = svc.prefix_cache.gpu["t0"]
    before = [(k.clone(), v.clone(), k.shape[-2]) for k, v in kv]
    for step in range(1, 4):
        _captured(svc, _unit("t0", step, "patch"))
    assert all(torch.equal(k, k0) and torch.equal(v, v0) and k.shape[-2] == n
               for (k, v), (k0, v0, n) in zip(svc.prefix_cache.gpu["t0"], before))


def test_host_mode_restored_prefix_gives_the_stateless_result_and_is_written_through():
    model_one = _kv_bytes(_prefill_kv(tiny_llama("llama3-8b"), list(range(3, 27)), "cpu"))
    stateless, svc = Svc("none"), Svc("host", capacity=model_one)        # room for one prefix only
    for k, tid in enumerate(["t0", "t1", "t0", "t1", "t0"]):
        a = _captured(stateless, _unit(tid, k, "patch"))
        b = _captured(svc, _unit(tid, k, "patch"))
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)
    st = svc.prefix_cache.stats
    assert st["computed"] == 2 and st["restored"] == 3
    assert st["offloaded"] == 2                      # each prefix copied to host once, then only dropped


def test_oversize_prefix_is_used_but_not_cached():
    svc = Svc("drop", capacity=1)
    _captured(svc, _unit("t0", 0))
    assert not svc.prefix_cache.gpu and svc.prefix_cache.stats["uncached_oversize"] == 1


def test_bounded_run_requires_a_cache_capacity(tmp_path):
    from workload.generate import generate, write
    trace = tmp_path / "t.jsonl"
    write(generate("A", 1, 1, {"duration_s": 1.0, "warmup_s": 0.0}, isolated="tensor_stateful:llama3-8b"), trace)
    r = NdifStyleRunner(trace, tmp_path / "r.jsonl", {"device": "cpu", "tiny": True, "prefix_cache": "host",
                                                      "budget_bytes": 1 << 30})
    with pytest.raises(ValueError, match="prefix-cache-gb"):
        r.setup()


def test_a_miss_evicts_before_computing_the_new_prefix():
    """Red team R3: computing first held capacity + one prefix + prefill activations at once."""
    model_one = _kv_bytes(_prefill_kv(tiny_llama("llama3-8b"), list(range(3, 27)), "cpu"))
    svc = Svc("drop", capacity=2 * model_one)
    _captured(svc, _unit("t0", 0)); _captured(svc, _unit("t1", 0))
    seen = []
    real = svc.prefix_cache._make_room

    def spy(need):
        seen.append(("evict", len(svc.prefix_cache.gpu)))
        return real(need)
    svc.prefix_cache._make_room = spy
    import runners.ndif_style.runner as mod
    real_compute = mod._prefill_kv

    def compute(*a, **k):
        seen.append(("compute", len(svc.prefix_cache.gpu)))
        return real_compute(*a, **k)
    mod._prefill_kv = compute
    try:
        _captured(svc, _unit("t2", 0))
    finally:
        mod._prefill_kv = real_compute
    assert seen[:2] == [("evict", 2), ("compute", 1)], seen   # room made before the prefill
    assert len(svc.prefix_cache.gpu) == 2 and "t2" in svc.prefix_cache.gpu
