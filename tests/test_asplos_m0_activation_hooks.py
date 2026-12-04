"""Worker-side oracles for activation capture and patching.

M0 requirement 4 wants a tensor-level task a completion endpoint cannot express.
The mechanism it rests on is here: hook a named module, snapshot its activation
into the worker's persistent-state store, and substitute that stored value back
into a later forward pass without the tensor ever reaching the client.

These run on CPU against a real ``PersistentStateStore`` and real
``register_forward_hook`` machinery, so what they check is the actual mechanism
rather than a description of it. The end-to-end oracle against a real model on
the production worker is ``scripts/asplos_m0_activation_patching.py``.
"""

import pytest
import torch
import torch.nn as nn

from djinn.server.activation_hooks import (
    ActivationHookConflict,
    ActivationDirectiveError,
    ActivationSession,
    directives_from_inputs,
)
from djinn.server.persistent_state_store import (
    PersistentStateStore,
    StateOwnershipViolation,
)

SESSION = "tenant-a"


class _Block(nn.Module):
    """Shaped like a transformer block: tuple output, residual stream first."""

    def __init__(self, bias: float) -> None:
        super().__init__()
        self.bias = bias

    def forward(self, hidden):  # noqa: D102 - test double
        return (hidden + self.bias, "unused-cache-slot")


class _Tiny(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.h = nn.ModuleList([_Block(1.0), _Block(10.0), _Block(100.0)])

    def forward(self, hidden):  # noqa: D102 - test double
        for block in self.h:
            hidden = block(hidden)[0]
        return hidden


def _store():
    return PersistentStateStore(
        device=torch.device("cpu"), host_capacity_bytes=8 * 1024 * 1024
    )


def _hidden(batch=1, seq=4, width=3):
    # Distinct value per (position, channel) so a misplaced patch cannot pass.
    return torch.arange(batch * seq * width, dtype=torch.float32).reshape(
        batch, seq, width
    )


def test_capture_snapshots_the_named_activation():
    """The store must hold what the module actually produced."""
    model = _Tiny()
    store = _store()
    hidden = _hidden()

    directives = {
        "capture": [
            {"module": "h.1", "state_id": "s1", "session_id": SESSION, "name": "mid"}
        ]
    }
    with ActivationSession(model, directives, store=store) as session:
        model(hidden)

    # h.0 adds 1, h.1 adds 10, so the capture is hidden + 11.
    stored = store.read(state_id="s1", session_id=SESSION)
    assert torch.equal(stored, hidden + 11.0)

    (report,) = session.captures
    assert report["module"] == "h.1"
    assert report["shape"] == list(hidden.shape)
    assert report["dtype"] == "torch.float32"
    assert report["nbytes"] == hidden.numel() * hidden.element_size()


def test_capture_does_not_change_the_forward_result():
    """Observation must not perturb what it observes."""
    model = _Tiny()
    hidden = _hidden()
    unhooked = model(hidden).clone()

    with ActivationSession(
        model,
        {"capture": [{"module": "h.1", "state_id": "s1", "session_id": SESSION}]},
        store=_store(),
    ):
        hooked = model(hidden)

    assert torch.equal(hooked, unhooked)


def test_capture_is_a_snapshot_not_an_alias():
    """A later in-place change to the live buffer must not reach the store."""
    model = _Tiny()
    store = _store()
    hidden = _hidden()

    with ActivationSession(
        model,
        {"capture": [{"module": "h.1", "state_id": "s1", "session_id": SESSION}]},
        store=store,
    ):
        model(hidden)

    expected = hidden + 11.0
    # Whatever the forward pass did with its buffers afterwards, the stored value
    # is independent.
    model(hidden * 1000)
    assert torch.equal(store.read(state_id="s1", session_id=SESSION), expected)


@pytest.mark.parametrize("shape", [(), (3,), (2, 3), (1, 2, 3), (1, 2, 3, 4)])
def test_whole_capture_precedes_downstream_in_place_mutation(shape):
    model = nn.Sequential(nn.Identity(), nn.ReLU(inplace=True))
    store = _store()
    before = torch.full(shape, -2.)
    directives = {"capture": [{"module": "0", "state_id": "row", "session_id": SESSION}]}
    with ActivationSession(model, directives, store=store):
        output = model(before.clone())
        assert not store.has_session_entries(SESSION)
    assert torch.equal(output, torch.zeros_like(before))
    assert torch.equal(store.read(state_id="row", session_id=SESSION), before)


@pytest.mark.parametrize("shape", [(2, 3), (1, 2, 3, 4)])
def test_positions_require_batch_sequence_hidden_capture(shape):
    model = nn.Sequential(nn.Identity())
    store = _store()
    directive = dict(module="0", state_id="row", session_id=SESSION, positions=[1])
    with pytest.raises(ActivationDirectiveError, match="batch, sequence, hidden"):
        with ActivationSession(model, {"capture": [directive]}, store=store):
            model(torch.ones(shape))
    assert not store.has_session_entries(SESSION)


@pytest.mark.parametrize("operation", ["capture", "patch"])
@pytest.mark.parametrize("positions", [[1.5], [True], ["1"], [1, 1], [-1, 3]])
def test_raw_token_positions_reject_ambiguous_rows(operation, positions):
    model = nn.Sequential(nn.Identity())
    store = _store()
    directive = dict(module="0", state_id="row", session_id=SESSION, positions=positions)
    with pytest.raises(ActivationDirectiveError, match="integer|duplicate"):
        with ActivationSession(model, {operation: [directive]}, store=store):
            model(torch.zeros(1, 4, 3))
    assert not store.has_session_entries(SESSION)
    assert not model[0]._forward_hooks


def test_negative_positions_preserve_order_in_capture_and_patch():
    model = nn.Sequential(nn.Identity())
    store = _store()
    original = torch.arange(12.).reshape(1, 4, 3)
    directive = dict(module="0", state_id="row", session_id=SESSION, positions=[-1, 0])
    with ActivationSession(model, {"capture": [directive]}, store=store) as session:
        model(original)
    assert session.captures[0]["positions"] == [3, 0]
    assert torch.equal(store.read(state_id="row", session_id=SESSION), original[:, [3, 0]])
    with ActivationSession(model, {"patch": [directive]}, store=store):
        patched = model(torch.zeros_like(original))
    reference = torch.zeros_like(original)
    reference[:, [3, 0]] = original[:, [3, 0]]
    assert torch.equal(patched, reference)


def test_identity_patch_reproduces_the_unpatched_output_exactly():
    """The strongest available oracle: it needs no tolerance.

    Substituting an activation captured from the same input must be a no-op, so
    any discrepancy is the mechanism's own error rather than numerics.
    """
    model = _Tiny()
    store = _store()
    hidden = _hidden()
    baseline = model(hidden).clone()

    with ActivationSession(
        model,
        {"capture": [{"module": "h.1", "state_id": "s1", "session_id": SESSION}]},
        store=store,
    ):
        model(hidden)

    with ActivationSession(
        model,
        {"patch": [{"module": "h.1", "state_id": "s1", "session_id": SESSION}]},
        store=store,
    ):
        patched = model(hidden)

    assert torch.equal(patched, baseline)


def test_patch_replaces_only_the_named_positions():
    """A patch that leaked into other positions would still look plausible."""
    model = _Tiny()
    store = _store()
    clean = _hidden()
    corrupt = clean + 1000.0

    with ActivationSession(
        model,
        {"capture": [{"module": "h.1", "state_id": "s1", "session_id": SESSION}]},
        store=store,
    ):
        model(clean)

    with ActivationSession(
        model,
        {
            "patch": [
                {
                    "module": "h.1",
                    "state_id": "s1",
                    "session_id": SESSION,
                    "positions": [2],
                }
            ]
        },
        store=store,
    ):
        patched = model(corrupt)

    # h.2 adds 100 after the patched point, so the expected output is
    # element-wise: position 2 comes from the clean run, everything else corrupt.
    expected = (corrupt + 111.0).clone()
    expected[:, 2, :] = (clean + 111.0)[:, 2, :]
    assert torch.equal(patched, expected)
    # And it genuinely differs from both unpatched runs.
    assert not torch.equal(patched, corrupt + 111.0)
    assert not torch.equal(patched, clean + 111.0)


def test_patch_accepts_state_holding_only_the_patched_slice():
    """Capturing just the positions to be patched is the cheap form."""
    model = _Tiny()
    store = _store()
    clean = _hidden()
    corrupt = clean + 1000.0

    with ActivationSession(
        model,
        {
            "capture": [
                {
                    "module": "h.1",
                    "state_id": "s1",
                    "session_id": SESSION,
                    "positions": [2],
                }
            ]
        },
        store=store,
    ):
        model(clean)

    stored = store.read(state_id="s1", session_id=SESSION)
    assert list(stored.shape) == [1, 1, 3]

    with ActivationSession(
        model,
        {
            "patch": [
                {
                    "module": "h.1",
                    "state_id": "s1",
                    "session_id": SESSION,
                    "positions": [2],
                }
            ]
        },
        store=store,
    ):
        patched = model(corrupt)

    expected = (corrupt + 111.0).clone()
    expected[:, 2, :] = (clean + 111.0)[:, 2, :]
    assert torch.equal(patched, expected)


def test_patch_refuses_another_sessions_state():
    """Cross-tenant patching must be refused by the store, not by obscurity."""
    model = _Tiny()
    store = _store()

    with ActivationSession(
        model,
        {"capture": [{"module": "h.1", "state_id": "s1", "session_id": SESSION}]},
        store=store,
    ):
        model(_hidden())

    with pytest.raises((StateOwnershipViolation, KeyError)):
        with ActivationSession(
            model,
            {"patch": [{"module": "h.1", "state_id": "s1", "session_id": "tenant-b"}]},
            store=store,
        ):
            model(_hidden())


def test_capture_and_patch_on_one_module_is_refused():
    """Both orderings are defensible, so neither is chosen silently."""
    model = _Tiny()
    with pytest.raises(ActivationDirectiveError, match="same module"):
        with ActivationSession(
            model,
            {
                "capture": [
                    {"module": "h.1", "state_id": "s1", "session_id": SESSION}
                ],
                "patch": [{"module": "h.1", "state_id": "s2", "session_id": SESSION}],
            },
            store=_store(),
        ):
            pass


def test_unknown_module_path_is_refused_before_execution():
    model = _Tiny()
    with pytest.raises(ActivationDirectiveError, match="no submodule"):
        with ActivationSession(
            model,
            {"capture": [{"module": "h.99", "state_id": "s1", "session_id": SESSION}]},
            store=_store(),
        ):
            pass


def test_dtype_mismatch_is_refused_rather_than_cast():
    """A silent cast would disguise a precision change as a modelling result."""
    model = _Tiny()
    store = _store()
    store.persist(
        state_id="s1",
        session_id=SESSION,
        tensor=torch.zeros(1, 4, 3, dtype=torch.float64),
    )

    with pytest.raises(ActivationDirectiveError, match="casting"):
        with ActivationSession(
            model,
            {"patch": [{"module": "h.1", "state_id": "s1", "session_id": SESSION}]},
            store=store,
        ):
            model(_hidden())


def test_hidden_size_mismatch_is_refused():
    model = _Tiny()
    store = _store()
    store.persist(state_id="s1", session_id=SESSION, tensor=torch.zeros(1, 4, 7))

    with pytest.raises(ActivationDirectiveError, match="hidden size"):
        with ActivationSession(
            model,
            {"patch": [{"module": "h.1", "state_id": "s1", "session_id": SESSION}]},
            store=store,
        ):
            model(_hidden())


def test_out_of_range_position_is_refused_not_clamped():
    """A patch that quietly lands elsewhere is worse than a failed request."""
    model = _Tiny()
    store = _store()
    store.persist(state_id="s1", session_id=SESSION, tensor=torch.zeros(1, 4, 3))

    with pytest.raises(ActivationDirectiveError, match="outside the sequence length"):
        with ActivationSession(
            model,
            {
                "patch": [
                    {
                        "module": "h.1",
                        "state_id": "s1",
                        "session_id": SESSION,
                        "positions": [9],
                    }
                ]
            },
            store=store,
        ):
            model(_hidden())


@pytest.mark.parametrize("fail_during_forward", [False, True])
def test_hooks_are_removed_on_every_exit_path(fail_during_forward):
    """A leaked hook would corrupt every later request for this cached model."""
    model = _Tiny()
    store = _store()
    directives = {
        "capture": [{"module": "h.1", "state_id": "s1", "session_id": SESSION}]
    }

    if fail_during_forward:
        with pytest.raises(RuntimeError, match="deliberate"):
            with ActivationSession(model, directives, store=store):
                raise RuntimeError("deliberate failure inside the forward region")
    else:
        with ActivationSession(model, directives, store=store):
            model(_hidden())

    assert model.h[1]._forward_hooks == {}
    # Provable by use: a later forward is unaffected and stores nothing new.
    before = store.stats()["entries"]
    model(_hidden())
    assert store.stats()["entries"] == before


def test_inactive_session_installs_nothing():
    """The common path -- no directives -- must add no hooks and no cost."""
    model = _Tiny()
    session = ActivationSession(model, None)
    assert session.active is False
    with session:
        model(_hidden())
    assert model.h[1]._forward_hooks == {}
    assert session.captures == []


def test_a_second_owner_cannot_hook_the_same_module():
    """Cross-tenant activation access must be refused, not layered.

    Hooks are installed on the cached model *object*, which two tenants share
    whenever they share a fingerprint. Today nothing interleaves, because the
    executor's hooked region contains no await -- but that is a property of another
    module, and offloading the forward to a thread (the obvious fix for it blocking
    the whole worker loop) would silently make one tenant's capture read another's
    activations. So the invariant is enforced here rather than assumed.
    """
    model = _Tiny()
    store = _store()
    tenant_a = {
        "capture": [{"module": "h.1", "state_id": "a1", "session_id": "tenant-a"}]
    }
    tenant_b = {
        "patch": [{"module": "h.1", "state_id": "b1", "session_id": "tenant-b"}]
    }

    with ActivationSession(model, tenant_a, store=store):
        with pytest.raises(ActivationHookConflict, match="tenant-a"):
            with ActivationSession(model, tenant_b, store=store):
                pass

    # The claim is released on exit, so the next request is served normally.
    with ActivationSession(model, tenant_b, store=store) as session:
        assert session.active is True


def test_a_conflict_leaves_no_hooks_behind():
    """A refused session must not half-install, nor strand the claim."""
    model = _Tiny()
    store = _store()
    first = {"capture": [{"module": "h.0", "state_id": "s0", "session_id": "a"}]}
    # h.0 collides with `first`; h.2 does not. Claiming happens before any hook is
    # installed, so neither module may end up hooked.
    second = {
        "capture": [
            {"module": "h.2", "state_id": "s2", "session_id": "b"},
            {"module": "h.0", "state_id": "s0b", "session_id": "b"},
        ]
    }

    with ActivationSession(model, first, store=store):
        with pytest.raises(ActivationHookConflict):
            with ActivationSession(model, second, store=store):
                pass
        assert model.h[2]._forward_hooks == {}

    assert model.h[0]._forward_hooks == {}
    # And h.2 is claimable afterwards, so the failed claim was released.
    with ActivationSession(model, {"capture": [
        {"module": "h.2", "state_id": "s2", "session_id": "c"}
    ]}, store=store):
        model(_hidden())
    assert store.read(state_id="s2", session_id="c") is not None


def test_claims_are_released_when_the_forward_raises():
    """A transient fault must not permanently wedge a shared model."""
    model = _Tiny()
    store = _store()
    directives = {
        "capture": [{"module": "h.1", "state_id": "s1", "session_id": "a"}]
    }
    with pytest.raises(RuntimeError, match="deliberate"):
        with ActivationSession(model, directives, store=store):
            raise RuntimeError("deliberate failure inside the forward region")

    # Provable by use: another owner can claim the same module immediately.
    with ActivationSession(
        model,
        {"capture": [{"module": "h.1", "state_id": "s2", "session_id": "b"}]},
        store=store,
    ):
        model(_hidden())
    assert store.read(state_id="s2", session_id="b") is not None


def test_an_inactive_session_claims_nothing():
    """The common no-directive path must not serialize anything."""
    model = _Tiny()
    with ActivationSession(model, None):
        # A real request with directives must still be admissible concurrently.
        with ActivationSession(
            model,
            {"capture": [{"module": "h.1", "state_id": "s1", "session_id": "a"}]},
            store=_store(),
        ) as inner:
            assert inner.active is True


def test_directives_are_popped_out_of_the_input_dict():
    """Left in place they would reach the model as an unexpected keyword."""
    inputs = {"input_ids": torch.zeros(1, 2), "_activation_directives": {"capture": []}}
    directives = directives_from_inputs(inputs)
    assert directives == {"capture": []}
    assert "_activation_directives" not in inputs
    assert directives_from_inputs(inputs) is None


def test_malformed_directives_are_refused():
    with pytest.raises(ActivationDirectiveError, match="must be a dict"):
        directives_from_inputs({"_activation_directives": ["not", "a", "dict"]})
