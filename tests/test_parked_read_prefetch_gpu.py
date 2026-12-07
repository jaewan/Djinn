"""Pipelined parked read (DJINN_PARKED_READ_PREFETCH=1) on a real CUDA device:
the next layer's prefix is copied on a side stream into alternating buffers and
the suffix written in place. Logits must equal, bit for bit, the stock
concatenating read and the forward over a resident prefix."""
import pytest
import torch

from djinn.server.probe_kv import HostProbeKV, PrefetchHostProbeKV, prepare_probe_kv
from tests.test_probe_kv import make_model

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _pinned(pairs, layout="contiguous"):
    def host(t):
        if layout == "hf":
            # A parked HF image: [B, H, L, D] view over [B, L, H, D] memory.
            t = t.transpose(1, 2).contiguous().transpose(1, 2)
            out = torch.empty_strided(t.shape, t.stride(), dtype=t.dtype, pin_memory=True)
        else:
            out = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
        return out.copy_(t)
    return tuple(tuple(host(t) for t in pair) for pair in pairs)


@pytest.mark.parametrize("tokens", [1, 7])
@pytest.mark.parametrize("pitched", [False, True])
@pytest.mark.parametrize("layout", ["contiguous", "hf"])
def test_prefetch_matches_stock_read_and_resident_forward(monkeypatch, tokens, pitched, layout):
    model = make_model("sdpa").to("cuda", torch.float16)
    ids = torch.arange(3, 3 + 40, device="cuda")[None]
    suffix = torch.arange(50, 50 + tokens, device="cuda")[None]
    with torch.inference_mode():
        resident = tuple(model.model(input_ids=ids, use_cache=True).past_key_values)
        expected = model(input_ids=suffix, past_key_values=tuple(
            tuple(t.clone() for t in pair) for pair in resident)).logits
        host = _pinned(resident, layout)
        assert layout != "hf" or not host[0][0].is_contiguous()
        saved = tuple(tuple(t.clone() for t in pair) for pair in host)
        if not pitched:
            monkeypatch.setenv("DJINN_KV_COPY2D", "0")
        monkeypatch.delenv("DJINN_PARKED_READ_PREFETCH", raising=False)
        stock = prepare_probe_kv(model, host, tokens, device="cuda", host_backed=True)
        assert type(stock) is HostProbeKV
        stock_logits = model(input_ids=suffix, past_key_values=stock).logits
        monkeypatch.setenv("DJINN_PARKED_READ_PREFETCH", "1")
        for _ in range(3):   # reuse: buffers and the host image are untouched
            fast = prepare_probe_kv(model, host, tokens, device="cuda", host_backed=True)
            assert type(fast) is PrefetchHostProbeKV
            logits = model(input_ids=suffix, past_key_values=fast).logits
            torch.cuda.synchronize()
            assert torch.equal(logits, stock_logits)
            assert torch.equal(logits, expected)
            assert fast.next_layer == len(host) and not fast.ready
        assert all(torch.equal(a, b) for x, y in zip(host, saved) for a, b in zip(x, y))


def test_prefetch_scratch_is_two_combined_pairs_and_two_staging_pairs():
    model = make_model("sdpa").to("cuda", torch.float16)
    with torch.inference_mode():
        resident = tuple(model.model(input_ids=torch.arange(10, device="cuda")[None],
                                     use_cache=True).past_key_values)
    host = _pinned(resident)
    k = host[0][0]
    fast = PrefetchHostProbeKV(host, 3, "cuda")
    assert fast.scratch_bytes() == (2 * 2 * k.shape[1] * (10 + 3) * k.shape[-1] * k.element_size()
                                    + 4 * k.nbytes)


def test_slab_registers_exactly_its_capacity():
    """The KV slab page-locks exactly its size (no power-of-two rounding)."""
    from djinn.server.pinned_kv_slab import PinnedKVSlab
    slab = PinnedKVSlab((3 << 20) + 4096)
    assert slab._base.is_pinned() and slab._base.numel() == slab.capacity == (3 << 20) + 4096
    region = slab.allocate(1 << 20)
    window = region.tensor_like(torch.empty(256, 1024, dtype=torch.uint8, device="meta"), 0)
    device = torch.arange(256 * 1024, device="cuda").to(torch.uint8).view(256, 1024)
    window.copy_(device, non_blocking=True)
    torch.cuda.synchronize()
    assert torch.equal(window, device.cpu())
