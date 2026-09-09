"""A transition that clones its outputs must be caught, not discovered later.

This defect has occurred **twice** in this project and was written up both times:

* the DQN v3 adapter did `state.detach().cpu().clone()`, severing
  `memory[i].next_state is memory[i+1].state` before the bytes were written;
* the F11 word-LM transition returned `p.detach().clone()`, giving each of an
  `nn.LSTM`'s eight parameters its own storage.

Both times every value was bit-identical and the storage topology was destroyed.
Outputs matched, final state matched, state digests matched — only the alias axis
separated a correct continuation from a broken one.

The lesson lived in a memo both times, and a memo does not execute. It lives here
now. `DJINN_IMPROVEMENT_PLAN.md` P4: recurring defect classes become checks.

The point of these tests is not that cloning is forbidden. It is that **the
system detects it**, so an adapter author gets a failure instead of a silently
wrong topology.
"""

from __future__ import annotations

import pytest
import torch

from djinn.core.continuation_bundle import build_continuation, restore_continuation
from djinn.server.persistent_state_store import PersistentStateStore
from djinn.core.transition_registry import TransitionRegistry
from djinn.server.registered_transition import (
    execute_registered_transition,
    read_continuation,
    seed_continuation,
)


def _shared_storage_tensors() -> dict[str, torch.Tensor]:
    """Eight views over one buffer — the cuDNN flat-weight shape, on CPU."""
    flat = torch.arange(8 * 16, dtype=torch.float32)
    out = {}
    for index in range(8):
        piece = torch.empty(0, dtype=torch.float32)
        piece.set_(flat.untyped_storage(), index * 16, (16,), (1,))
        out[f"w{index}"] = piece
    return out


def _partition(tensors: dict[str, torch.Tensor]) -> list[tuple[str, ...]]:
    groups: dict[int, list[str]] = {}
    for name in sorted(tensors):
        groups.setdefault(tensors[name].untyped_storage().data_ptr(), []).append(name)
    return sorted(tuple(sorted(v)) for v in groups.values())


# The two transitions differ by exactly one `.clone()`. Module level, because the
# registry refuses a nested function.


def preserving_transition(*, tensors, metadata, inputs):
    return {"tensors": {k: v.detach() for k, v in tensors.items()},
            "metadata": metadata, "outputs": {}}


def severing_transition(*, tensors, metadata, inputs):
    """The defect, planted. Values identical, topology destroyed."""
    return {"tensors": {k: v.detach().clone() for k, v in tensors.items()},
            "metadata": metadata, "outputs": {}}


def _round_trip(implementation, name):
    store = PersistentStateStore(device=torch.device("cpu"))
    registry = TransitionRegistry()
    spec = registry.register(name=name, implementation=implementation,
                             input_schema={}, output_schema={})
    tensors = _shared_storage_tensors()
    bundle = build_continuation(session_id="s", continuation_id="c",
                                tensors=tensors, metadata={"step": 0})
    ids, versions = seed_continuation(store, session_id="s", bundle=bundle)
    receipt = execute_registered_transition(
        store=store, registry=registry,
        request={"session_id": "s", "continuation_id": "c", "transition_id": "t0",
                 "transition_digest": spec.digest,
                 "schema_version": spec.schema_version,
                 "continuation_states": ids, "expected_versions": versions,
                 "inputs": {}},
    )
    assert receipt is not None
    final = read_continuation(store, session_id="s", state_ids=ids)
    restored, _ = restore_continuation(final)
    return tensors, restored


def test_a_preserving_transition_keeps_the_storage_partition():
    native, restored = _round_trip(preserving_transition, "preserving")
    assert _partition(native) == [tuple(f"w{i}" for i in range(8))]
    assert _partition(restored) == _partition(native), (
        "a transition that returns views must round-trip with sharing intact"
    )
    for name, tensor in restored.items():
        assert torch.equal(tensor, native[name])


def test_a_cloning_transition_is_detected_by_the_partition():
    """The planted defect. Every value equal, topology destroyed, and the
    partition is what separates them.

    If this test ever stops failing to detect the clone, the alias axis has lost
    its teeth and every admission decision that relied on it is suspect.
    """
    native, restored = _round_trip(severing_transition, "severing")

    # Values are indistinguishable -- this is why the defect survived twice.
    for name, tensor in restored.items():
        assert torch.equal(tensor, native[name]), "values must match; that is the trap"

    native_partition, restored_partition = _partition(native), _partition(restored)
    assert native_partition == [tuple(f"w{i}" for i in range(8))]
    assert restored_partition == [(f"w{i}",) for i in range(8)]
    assert restored_partition != native_partition, (
        "the clone was not detected: eight parameters sharing one storage came "
        "back as eight storages and the partition comparison did not notice"
    )


def test_writes_propagate_only_under_the_preserving_transition():
    """Partitions are a proxy; this checks the property they stand for."""
    _, preserved = _round_trip(preserving_transition, "preserving_w")
    preserved["w0"][0] = 99.0
    whole = torch.empty(0, dtype=torch.float32)
    whole.set_(preserved["w0"].untyped_storage(), 0, (8 * 16,), (1,))
    assert whole[0].item() == 99.0
    assert preserved["w1"].untyped_storage().data_ptr() == \
        preserved["w0"].untyped_storage().data_ptr()

    _, severed = _round_trip(severing_transition, "severing_w")
    severed["w0"][0] = 99.0
    assert severed["w1"][0].item() != 99.0, "cloned storages must be independent"


@pytest.mark.gpu
def test_lstm_flat_weights_survive_a_registered_transition():
    """The real shape the defect appeared in, on the device it appears on."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    lstm = torch.nn.LSTM(64, 64, num_layers=2).to("cuda:0")
    lstm.flatten_parameters()
    params = {name: p.detach() for name, p in lstm.named_parameters()}
    assert len(_partition(params)) == 1, "precondition: cuDNN flat weights"

    store = PersistentStateStore(device=torch.device("cuda:0"))
    registry = TransitionRegistry()
    spec = registry.register(name="lstm_preserving",
                             implementation=preserving_transition,
                             input_schema={}, output_schema={})
    bundle = build_continuation(session_id="s", continuation_id="c",
                                tensors=params, metadata={"step": 0})
    ids, versions = seed_continuation(store, session_id="s", bundle=bundle)
    execute_registered_transition(
        store=store, registry=registry,
        request={"session_id": "s", "continuation_id": "c", "transition_id": "t0",
                 "transition_digest": spec.digest,
                 "schema_version": spec.schema_version,
                 "continuation_states": ids, "expected_versions": versions,
                 "inputs": {}},
    )
    final = read_continuation(store, session_id="s", state_ids=ids)
    restored, _ = restore_continuation(final, device="cuda:0")
    assert len(_partition(restored)) == 1, (
        "eight LSTM parameters in one cuDNN buffer came back as separate "
        "storages; this is the F11 defect"
    )
