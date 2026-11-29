import pytest
from OSDI_Evaluation.shared_tensor.pressure import usable_bytes


def test_common_reserve_is_subtracted_once():
    assert usable_bytes(1024, 64) == 960 * 1024**2
    assert usable_bytes(256, 0) == 256 * 1024**2


@pytest.mark.parametrize("budget,reserve", [(64, 64), (32, 64), (1024, -1), (-1, 0), (True, 0), (1024, 1.5)])
def test_invalid_physical_envelopes_are_refused(budget, reserve):
    with pytest.raises(ValueError):
        usable_bytes(budget, reserve)


def test_pressure_rejects_invalid_gpu_before_launch(tmp_path):
    from OSDI_Evaluation.shared_tensor.pressure import physical_pressure
    with pytest.raises(ValueError, match="GPU index"):
        with physical_pressure(tmp_path, 1024, 64, gpu=-1):
            pass


def test_frozen_matrix_has_resident_idle_and_boundary_controls():
    from OSDI_Evaluation.shared_tensor.campaign import matrix
    cells = matrix()
    assert len({c["name"] for c in cells}) == len(cells)
    assert any(c["budget"] == 256 for c in cells)
    for clients in (1, 2, 4, 8):
        assert {c["idle"] for c in cells if c["clients"] == clients and c["budget"] == 1024} >= {0, clients}


def test_payload_matrix_separates_residency_and_return_regimes():
    from OSDI_Evaluation.shared_tensor.payload_campaign import matrix
    cells = matrix()
    assert len({cell["name"] for cell in cells}) == len(cells)
    assert {cell["size"] for cell in cells} == {4096, 5792}
    assert {cell["regime"] for cell in cells} == {"resident", "burst", "sparse"}
    large = [cell for cell in cells if cell["clients"] == 8 and cell["size"] == 5792]
    assert {cell["regime"] for cell in large} == {"resident", "burst", "sparse"}


@pytest.mark.parametrize("clients,period", [(4, 12), (8, 24)])
def test_payload_sparse_schedule_does_not_alias_turns(clients, period):
    from OSDI_Evaluation.shared_tensor.payload_campaign import sparse_timing

    actual_period, stagger = sparse_timing(clients)
    assert actual_period == period
    due = [turn * actual_period + client * stagger
           for turn in range(2) for client in range(clients)]
    assert len(due) == len(set(due))
