import pytest
import torch
from OSDI_Evaluation.resubmission_replay.capacity_a40.djinn_readiness import layout


def state():
    return {f'model.layers.{i}.weight': torch.empty(512, device='meta', dtype=torch.float16)
            for i in range(4)}


def test_real_selection_without_allocation():
    before = torch.cuda.is_initialized()
    row = layout(state(), 3072, slots=2)
    assert row['slot_reserve_bytes'] == 2048
    assert row['resident_blocks'] == 1 and row['streamed_blocks'] == 3
    assert row['pinned_streamed_weight_bytes'] == 3072
    assert row['gpu_launch_authorized'] is False and row['registration_peak_rss_bytes'] is None
    assert torch.cuda.is_initialized() == before


@pytest.mark.parametrize('cap,slots,sizing', [(0,2,'exact'),(100,2,'exact'),(True,2,'exact'),
    (3072,True,'exact'),(3072,4,'exact'),(3072,2,'unknown')])
def test_refuses_invalid_layout(cap,slots,sizing):
    with pytest.raises(ValueError): layout(state(),cap,slots,sizing)


def test_refuses_materialized_weights():
    with pytest.raises(ValueError): layout({'x':torch.zeros(2,dtype=torch.float16)},3072)


def test_refuses_fully_resident_layout():
    with pytest.raises(ValueError, match='fractional residency'):
        layout(state(), 16384)
