"""Pitched host<->device copies for KV prefix views (djinn.server.copy2d)."""
import pytest
import torch

from djinn.server import copy2d, kv_append


def test_rows_describe_prefix_views_and_reject_other_layouts(monkeypatch):
    monkeypatch.setenv(kv_append.ENV, "4")
    view = kv_append.allocate_prefix((1, 2, 5, 3), torch.float16, "cpu")      # capacity 9
    assert copy2d.rows(view) == (5 * 3 * 2, 9 * 3 * 2, 2)
    dense = torch.zeros(2, 2, 5, 3, dtype=torch.float16)
    assert copy2d.rows(dense) == (5 * 3 * 2, 5 * 3 * 2, 4)
    assert copy2d.rows(torch.zeros(1, 5, 2, 3).transpose(1, 2)) is None      # projection view
    assert copy2d.rows(torch.zeros(2, 2, 9, 3)[:, :, :5][:, :, :, :2]) is None


def test_descriptor_requires_pinned_host_and_matching_rows(monkeypatch):
    monkeypatch.setenv(kv_append.ENV, "4")
    view = kv_append.allocate_prefix((1, 2, 5, 3), torch.float16, "cpu")
    host = torch.zeros(1, 2, 5, 3, dtype=torch.float16)
    assert copy2d.descriptor(view, host) is None                             # cpu<->cpu
    assert copy2d.copy_2d(view, host) is False                               # falls back


def test_disabled_by_environment(monkeypatch):
    monkeypatch.setenv("DJINN_KV_COPY2D", "0")
    assert copy2d.copy_2d(torch.zeros(1), torch.zeros(1)) is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("batch", [1, 2])
def test_gpu_pitched_copy_is_bitwise_identical_both_ways(monkeypatch, batch):
    monkeypatch.setenv(kv_append.ENV, "7")
    shape = (batch, 4, 33, 16)
    source = torch.randn(shape, dtype=torch.float16).pin_memory()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        view = kv_append.allocate_prefix(shape, torch.float16, "cuda")
        view.untyped_storage().fill_(0)
        assert copy2d.copy_2d(view, source)                                  # H2D into prefix view
        back = torch.empty(shape, dtype=torch.float16).pin_memory()
        assert copy2d.copy_2d(back, view)                                     # D2H out of it
    stream.synchronize()
    assert torch.equal(view.cpu(), source) and torch.equal(back, source)
    capacity = kv_append.prefix_capacity(view)
    full = view.as_strided((batch, 4, capacity, 16), view.stride(), 0)
    assert torch.count_nonzero(full[:, :, 33:]).item() == 0                  # slack untouched


def test_cross_device_copies_are_not_pitched(monkeypatch):
    class Fake:
        def __init__(self, index):
            self.shape, self.dtype = (1, 1, 2, 2), torch.float16
            self.device = torch.device("cuda", index)
    assert copy2d.descriptor(Fake(0), Fake(1)) is None


def test_driver_failure_falls_back_and_is_counted(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(copy2d, "descriptor", lambda dst, src: copy2d._Memcpy2D())
    monkeypatch.setattr(copy2d, "_load_driver", lambda: (lambda desc, stream: 201))

    class Stream:
        cuda_stream = 0

        def query(self):
            return True
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: Stream())
    monkeypatch.setattr(torch.cuda, "device", lambda *_: __import__("contextlib").nullcontext())
    strided = torch.zeros(1, 2, 8, 3)[:, :, :5]
    before = copy2d.STATS["fallback"].get("cuda_error_201", 0)
    assert copy2d.copy_2d(strided, torch.zeros(1, 2, 5, 3)) is False
    assert copy2d.STATS["fallback"]["cuda_error_201"] == before + 1
