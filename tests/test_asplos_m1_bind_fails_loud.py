"""ASPLOS M1 integrity: the ring-buffer parameter-binding path must fail LOUDLY.

Regression gate for a swallowed-correctness defect. When a streamed transformer
block is entered, its pre-hook rebinds every parameter of the block to a view
into the freshly-streamed ring-buffer slot. If a rebind fails (shape/offset/dtype
mismatch, a param missing from the model, or no allocation), the parameter keeps
its previous ``.data`` -- the stale contents of the reused slot or the 1-element
streaming placeholder -- and the forward pass completes WITHOUT error but with
garbage weights. That is a silent output-correctness failure.

Before the M1 fix the pre-hook logged "Failed to bind param ..." and continued,
so this test's ``pytest.raises`` would find nothing raised and FAIL. After the
fix the pre-hook raises a diagnosable RuntimeError and the forward aborts.

CPU-only: the ring buffer is mocked with a CPU tensor and ``ready_event=None`` so
no CUDA is required (run with ``CUDA_VISIBLE_DEVICES=""``).
"""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from djinn.backend.runtime.weight_hooks import RingBufferHookManager


def _make_manager_with_streamed_block(bad_shape):
    """Build a RingBufferHookManager over a tiny model plus a mocked ring buffer
    whose single streamed block declares an allocation shape that does NOT match
    the bytes handed to it, so the ``.view(shape)`` rebind raises."""
    model = nn.Linear(4, 4)  # params: "weight" [4,4], "bias" [4]

    # 64 raw bytes -> 32 float16 elements available in the slice below.
    buffer = torch.zeros(64, dtype=torch.uint8)

    # Allocation claims `bad_shape`; if its numel != 16 (the elements in a
    # 32-byte fp16 slice) the .view() raises -> the bind must not be swallowed.
    allocation = SimpleNamespace(dtype=torch.float16, shape=torch.Size(bad_shape))

    slot = SimpleNamespace(offset=0, ready_event=None, current_block_idx=0)

    block = SimpleNamespace(
        block_idx=0,
        block_name="model.layers.0",
        is_resident=False,                 # force the streamed-bind path
        param_offsets={"weight": (0, 32)},  # 32-byte slice -> 16 fp16 elems
    )

    registration = SimpleNamespace(
        blocks=[block],
        block_to_slot={0: 0},
        streaming_slots=[slot],
        layer_allocations={"weight": allocation},
    )

    ring_buffer = SimpleNamespace(
        buffer=buffer,
        registrations={"m": registration},
        # Production rings publish poisoned registrations here so every
        # already-installed execution hook fails closed after attachment.
        _poisoned_model_ids=set(),
        tied_weights={},
        set_tied_weights=lambda *a, **k: None,
    )

    # streamer=None so the pre-hook takes no CUDA prefetch path.
    mgr = RingBufferHookManager(model=model, ring_buffer=ring_buffer,
                                model_id="m", streamer=None,
                                layer_names=["<none>"])
    return mgr


def test_bind_shape_mismatch_raises_not_swallowed():
    """A rebind whose declared shape mismatches the slot bytes must RAISE."""
    mgr = _make_manager_with_streamed_block(bad_shape=(8, 4))  # 32 elems != 16
    pre_hook = mgr._create_block_pre_hook(0)
    with pytest.raises(RuntimeError, match=r"Ring-buffer bind failed for param 'weight'"):
        pre_hook(mgr.model, (torch.zeros(1, 4),))


def test_missing_allocation_raises():
    """A streamed param with no recorded allocation must RAISE, not skip."""
    mgr = _make_manager_with_streamed_block(bad_shape=(4, 4))
    # Drop the allocation so the bind cannot resolve it.
    mgr.ring_buffer.registrations["m"].layer_allocations.clear()
    pre_hook = mgr._create_block_pre_hook(0)
    with pytest.raises(RuntimeError, match=r"no allocation recorded"):
        pre_hook(mgr.model, (torch.zeros(1, 4),))


def test_missing_param_raises():
    """A block declaring a param absent from the model must RAISE, not skip."""
    mgr = _make_manager_with_streamed_block(bad_shape=(4, 4))
    reg = mgr.ring_buffer.registrations["m"]
    reg.blocks[0].param_offsets = {"does.not.exist": (0, 32)}
    reg.layer_allocations = {
        "does.not.exist": SimpleNamespace(dtype=torch.float16, shape=torch.Size((4, 4)))
    }
    pre_hook = mgr._create_block_pre_hook(0)
    with pytest.raises(RuntimeError, match=r"not present in the model"):
        pre_hook(mgr.model, (torch.zeros(1, 4),))


def test_correct_bind_succeeds():
    """Control: a matching shape rebinds cleanly and points param.data at the
    slot view (no exception)."""
    mgr = _make_manager_with_streamed_block(bad_shape=(4, 4))  # 16 elems == 16
    pre_hook = mgr._create_block_pre_hook(0)
    pre_hook(mgr.model, (torch.zeros(1, 4),))
    # weight now views the (zeroed) buffer slice.
    assert mgr.model.weight.data.shape == (4, 4)
    assert torch.count_nonzero(mgr.model.weight.data) == 0
