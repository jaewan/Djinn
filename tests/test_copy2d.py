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
