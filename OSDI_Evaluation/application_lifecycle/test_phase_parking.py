from collections import OrderedDict

import pytest
import torch

from OSDI_Evaluation.application_lifecycle.phase_parking import (
    UnsupportedState,
    _roundtrip_cpu_for_test,
    park_cuda_state,
    restore_cuda_state,
)


def test_cpu_control_preserves_values_views_and_shared_objects():
    base = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    view = base[1:, 1::2]
    shared_list = [base, view, view]
    state = {"left": shared_list, "right": shared_list, "meta": torch.device("cuda:3")}

    restored = _roundtrip_cpu_for_test(state)

    assert restored["left"] is restored["right"]
    assert restored["left"][1] is restored["left"][2]
    assert restored["left"][0].untyped_storage()._cdata == restored["left"][1].untyped_storage()._cdata
    assert restored["left"][1].storage_offset() == view.storage_offset()
    assert restored["left"][1].stride() == view.stride()
    assert torch.equal(restored["left"][1], view)
    assert restored["meta"] == torch.device("cuda:3")


def test_cpu_control_preserves_cycles_and_ordered_dict():
    cycle = []
    cycle.append(cycle)
    state = OrderedDict((('tensor', torch.tensor([1, 2])), ('cycle', cycle)))
    restored = _roundtrip_cpu_for_test(state)
    assert isinstance(restored, OrderedDict)
    assert restored["cycle"][0] is restored["cycle"]


def test_park_leaves_cpu_tensors_and_metadata_unchanged():
    cpu = torch.tensor([1.0])
    state = {"cpu": cpu, "storage_device": torch.device("cuda:0")}
    parked = park_cuda_state(state)
    assert parked.state["cpu"] is cpu
    assert parked.state["storage_device"] == torch.device("cuda:0")
    assert parked.moved_tensor_count == 0
    restored = restore_cuda_state(parked)
    assert restored["cpu"] is cpu


def test_restore_is_one_shot():
    parked = park_cuda_state({"cpu": torch.tensor(1)})
    restore_cuda_state(parked)
    with pytest.raises(RuntimeError, match="only once"):
        restore_cuda_state(parked)


@pytest.mark.parametrize("bad", [{1, 2}, object(), {"x": torch.ones(2, requires_grad=True)}])
def test_fails_closed_on_unsupported_state(bad):
    with pytest.raises(UnsupportedState):
        park_cuda_state(bad)


def test_fails_closed_on_tensor_and_composite_mapping_keys():
    for key in (torch.tensor(1), ("composite", 1)):
        with pytest.raises(UnsupportedState, match="mapping key"):
            park_cuda_state({key: "hidden"})


def test_fails_closed_on_conjugate_view_bit():
    unresolved = torch.tensor([1 + 2j]).conj()
    assert unresolved.is_conj()
    with pytest.raises(UnsupportedState, match="conjugate"):
        park_cuda_state({"tensor": unresolved})


def test_fails_closed_on_negative_view_bit_when_supported():
    base = torch.tensor([1.0])
    unresolved = torch._neg_view(base)
    assert unresolved.is_neg()
    with pytest.raises(UnsupportedState, match="negative"):
        park_cuda_state({"tensor": unresolved})
