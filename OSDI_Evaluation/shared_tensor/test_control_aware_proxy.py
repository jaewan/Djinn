import pytest

from OSDI_Evaluation.shared_tensor.control_aware_proxy import PortPool


def test_port_pool_is_bounded_round_robin():
    pool = PortPool([7, 8])
    assert [pool.next() for _ in range(5)] == [7, 8, 7, 8, 7]


def test_port_pool_refuses_empty_configuration():
    with pytest.raises(ValueError, match="cannot be empty"):
        PortPool([])
