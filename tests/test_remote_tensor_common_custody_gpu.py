"""Actual pending CUDA work gates common custody retirement on repaired code."""
import pytest

from tests.test_remote_tensor_rpc import worker  # noqa: F401
from tests.test_remote_tensor_phase_retain_gpu import _cuda_worker
from tests.test_remote_tensor_common_custody import CANCEL_ROUTES, _cancelled_route


@pytest.mark.gpu
@pytest.mark.parametrize("route", CANCEL_ROUTES)
def test_pending_cuda_cancel_retires_private_and_closed_originals(worker, monkeypatch, route):
    _cuda_worker(worker)
    _cancelled_route(worker, monkeypatch, route, cuda=True)
