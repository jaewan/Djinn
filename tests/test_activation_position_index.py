"""Hook position indexing selects exactly what list indexing selected, without host waits."""
import pytest
import torch

from djinn.server.activation_hooks import _position_index


CASES = [[0, 1, 2, 3], [5, 6, 7], [3], [0, 2, 4], [7, 1, 4], [6, 5]]


@pytest.mark.parametrize("positions", CASES)
def test_reads_and_writes_match_list_indexing(positions):
    g = torch.Generator().manual_seed(0)
    act = torch.randn(2, 8, 4, generator=g)
    src = torch.randn(2, len(positions), 4, generator=g)
    idx = _position_index(positions, act.device)
    assert torch.equal(act[:, idx, :], act[:, positions, :])
    a, b = act.clone(), act.clone()
    a[:, positions, :] = src
    b[:, idx, :] = src
    assert torch.equal(a, b)


def test_contiguous_runs_are_slices_and_others_are_index_tensors():
    assert _position_index([2, 3, 4], torch.device("cpu")) == slice(2, 5)
    assert torch.is_tensor(_position_index([4, 3], torch.device("cpu")))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("positions", CASES)
def test_cuda_matches_list_indexing(positions):
    act = torch.randn(1, 8, 16, device="cuda")
    src = torch.randn(1, len(positions), 16, device="cuda")
    idx = _position_index(positions, act.device)
    a, b = act.clone(), act.clone()
    a[:, positions, :] = src
    b[:, idx, :] = src
    assert torch.equal(a, b) and torch.equal(act[:, idx, :], act[:, positions, :])
