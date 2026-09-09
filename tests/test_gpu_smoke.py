"""WS-0c: GPU lane smoke test.

Proves the `-m gpu` lane works end-to-end and that compute-sanitizer
finds no errors on a clean CUDA workload. Real Class-B concurrency
tests (lease-drain, KV-swap UAF, stack-lock) are added in Phase 2b.
"""
import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)


@pytest.mark.gpu
def test_cuda_available():
    assert torch.cuda.is_available()
    assert torch.cuda.device_count() >= 1


@pytest.mark.gpu
def test_matmul_roundtrip():
    x = torch.randn(512, 512, device="cuda")
    y = (x @ x.T).cpu()
    assert y.shape == (512, 512)
    assert torch.isfinite(y).all()


@pytest.mark.gpu
def test_bf16_gpu_roundtrip():
    """bf16 must survive a GPU->CPU->GPU trip (WS-SEC-2 on-device check)."""
    original = torch.randn(64, 64, dtype=torch.bfloat16, device="cuda")
    host = original.cpu().view(torch.uint16).numpy().copy()
    restored = torch.from_numpy(host).view(torch.bfloat16).cuda()
    assert torch.equal(original, restored)


@pytest.mark.gpu
@pytest.mark.concurrency
def test_multistream_no_race():
    """Minimal two-stream workload — the canonical shape the Class-B
    concurrency fixes must not regress. Runs under racecheck/synccheck."""
    s1 = torch.cuda.Stream()
    s2 = torch.cuda.Stream()
    a = torch.randn(256, 256, device="cuda")
    b = torch.randn(256, 256, device="cuda")
    with torch.cuda.stream(s1):
        c = a @ a
    with torch.cuda.stream(s2):
        d = b @ b
    torch.cuda.synchronize()
    assert torch.isfinite(c).all() and torch.isfinite(d).all()
