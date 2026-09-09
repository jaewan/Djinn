"""Batching the transfers must not merge the storages.

`torch.cat` on the build path and `torch._foreach_copy_` on the restore path
batch *operations*. The failure mode they introduce is batching *memory*: a
restore that filled every storage from one shared allocation would be faster
still, would pass a value comparison, and would silently destroy the storage
topology the continuation identity binds.

F10 compares the alias signature of two arms, which catches this only if the two
arms are not wrong in the same way. These tests check the property directly:
distinct storage ids get distinct backing allocations, deliberate sharing keeps
sharing, and a write through one restored tensor is visible in exactly the
tensors that shared its storage and no others.
"""

from __future__ import annotations

import pytest
import torch

from djinn.core.continuation_bundle import build_continuation, restore_continuation


def _ptr(tensor: torch.Tensor) -> int:
    return tensor.untyped_storage().data_ptr()


DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_many_storages_stay_distinct_allocations(device):
    """The batched-fill regression: 64 independent storages must stay 64."""
    tensors = {
        f"t{i}": torch.full((32,), float(i), dtype=torch.float32, device=device)
        for i in range(64)
    }
    bundle = build_continuation(session_id="s", continuation_id="c", tensors=tensors)
    assert len(bundle.storages) == 64

    restored, _ = restore_continuation(bundle, device=device)
    pointers = {name: _ptr(t) for name, t in restored.items()}
    assert len(set(pointers.values())) == 64, (
        "restored storages share allocations; the fill was batched into one buffer"
    )
    for name, tensor in restored.items():
        assert torch.equal(tensor, tensors[name])


@pytest.mark.parametrize("device", DEVICES)
def test_writes_do_not_leak_between_restored_storages(device):
    """Distinct pointers are necessary, not sufficient -- prove isolation."""
    tensors = {
        f"t{i}": torch.zeros(16, dtype=torch.float32, device=device) for i in range(32)
    }
    bundle = build_continuation(session_id="s", continuation_id="c", tensors=tensors)
    restored, _ = restore_continuation(bundle, device=device)

    restored["t7"].fill_(99.0)
    for name, tensor in restored.items():
        expected = 99.0 if name == "t7" else 0.0
        assert float(tensor.sum()) == expected * tensor.numel(), f"{name} leaked"


@pytest.mark.parametrize("device", DEVICES)
def test_deliberate_sharing_still_shares_after_batched_restore(device):
    """The other direction: batching must not *lose* sharing either."""
    base = torch.arange(64, dtype=torch.float32, device=device)
    tensors = {"left": base[:32], "right": base[32:], "loner": torch.ones(8, device=device)}
    bundle = build_continuation(session_id="s", continuation_id="c", tensors=tensors)
    assert len(bundle.storages) == 2

    restored, _ = restore_continuation(bundle, device=device)
    assert _ptr(restored["left"]) == _ptr(restored["right"])
    assert _ptr(restored["loner"]) != _ptr(restored["left"])

    restored["left"][0] = 7.0
    whole = torch.empty(0, dtype=torch.float32, device=device)
    whole.set_(restored["left"].untyped_storage(), 0, (64,), (1,))
    assert float(whole[0]) == 7.0


@pytest.mark.parametrize("device", DEVICES)
def test_zero_byte_storages_survive_batching(device):
    """Empty storages are skipped by both batched paths; they must still exist."""
    tensors = {
        "empty_a": torch.empty(0, dtype=torch.float32, device=device),
        "real": torch.arange(8, dtype=torch.float32, device=device),
        "empty_b": torch.empty(0, dtype=torch.int64, device=device),
    }
    bundle = build_continuation(session_id="s", continuation_id="c", tensors=tensors)
    assert len(bundle.storages) == 3

    restored, _ = restore_continuation(bundle, device=device)
    assert restored["empty_a"].numel() == 0 and restored["empty_b"].numel() == 0
    assert restored["empty_a"].dtype == torch.float32
    assert restored["empty_b"].dtype == torch.int64
    assert torch.equal(restored["real"], tensors["real"])


@pytest.mark.gpu
def test_mixed_device_bundle_round_trips():
    """The cat fast path only applies to a contiguous single-device run; a
    mixed bundle must take the fallback and still be exactly right."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    tensors = {
        "host_a": torch.arange(16, dtype=torch.float32),
        "dev_a": torch.arange(16, 32, dtype=torch.float32, device="cuda:0"),
        "host_b": torch.arange(32, 48, dtype=torch.float32),
        "dev_b": torch.arange(48, 64, dtype=torch.float32, device="cuda:0"),
    }
    bundle = build_continuation(session_id="s", continuation_id="c", tensors=tensors)
    assert len(bundle.storages) == 4

    # Collapsing device classes is refused unless asked for -- that is the
    # contract, not an accident, so it is asserted before the flattened case.
    from djinn.core.continuation_bundle import InvalidContinuationBundle

    with pytest.raises(InvalidContinuationBundle, match="spans device classes"):
        restore_continuation(bundle, device="cpu")

    restored, _ = restore_continuation(
        bundle, device="cpu", allow_device_flattening=True
    )
    assert len({_ptr(t) for t in restored.values()}) == 4
    for name, tensor in restored.items():
        assert torch.equal(tensor, tensors[name].cpu())

    # And restoring each storage where it was recorded keeps both devices.
    in_place, _ = restore_continuation(bundle)
    assert {t.device.type for t in in_place.values()} == {"cpu", "cuda"}
    assert len({(t.device.type, _ptr(t)) for t in in_place.values()}) == 4


@pytest.mark.gpu
def test_large_storage_count_round_trips_on_device():
    """At the real Emformer multiplicity, where the batching actually fires."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    tensors = {
        f"t{i}": torch.full((512,), float(i), dtype=torch.float32, device="cuda:0")
        for i in range(146)
    }
    bundle = build_continuation(session_id="s", continuation_id="c", tensors=tensors)
    restored, _ = restore_continuation(bundle, device="cuda:0")
    assert len({_ptr(t) for t in restored.values()}) == 146
    for name, tensor in restored.items():
        assert torch.equal(tensor, tensors[name])
