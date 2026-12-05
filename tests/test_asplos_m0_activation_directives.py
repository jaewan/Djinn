"""Client-side oracles for the activation-patching contract.

The worker half is covered by ``test_asplos_m0_activation_hooks.py``. This pins
the client's obligations: a bad module path fails where the application wrote it
rather than inside the worker, directives scope to their ``with`` block and nest
without clobbering each other, and an incomplete capture refuses to hand out a
handle instead of returning something that looks usable.
"""

import threading
from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn

import djinn
from djinn.frontend.core.activation_patch import (
    CAPTURES_METRICS_KEY,
    DIRECTIVES_HINT_KEY,
    ActivationPatchError,
    active_directive_count,
    pending_directives,
    settle_captures,
    verify_patch_reads,
)


class _Block(nn.Module):
    def forward(self, hidden):  # noqa: D102 - test double
        return (hidden, None)


class _Ghost(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.h = nn.ModuleList([_Block(), _Block()])


class _Wrapper(nn.Module):
    """Stands in for DjinnModelWrapper: paths resolve on the wrapped ghost."""

    def __init__(self) -> None:
        super().__init__()
        self.model = _Ghost()
        self._is_ghost_model = True


class _FakeHandle:
    def __init__(self, state_id="state-1", session_id="tenant-a", closed=False):
        self.state_id = state_id
        self.session_id = session_id
        self.is_closed = closed


def test_module_paths_resolve_through_the_ghost_wrapper():
    """The path must mean the same thing here and on the unwrapped worker model."""
    wrapper = _Wrapper()
    # 'h.0' exists on the ghost, not on the wrapper, and must be accepted.
    with djinn.capture_activation(wrapper, "h.0") as capture:
        assert capture.module == "h.0"
        directives = pending_directives()
    assert directives["capture"][0]["module"] == "h.0"


def test_unknown_module_path_fails_against_a_real_module_tree():
    """When the tree is inspectable, a typo must not reach the worker."""
    wrapper = _Wrapper()
    with pytest.raises(ActivationPatchError, match="no submodule"):
        with djinn.capture_activation(wrapper, "h.7"):
            pass
    with pytest.raises(ActivationPatchError, match="no submodule"):
        with djinn.patch_activation(wrapper, "nope", _FakeHandle()):
            pass


class _GhostWrapper(nn.Module):
    """Stands in for the real thing: metadata only, no module tree at all."""

    def __init__(self, n_layer=6) -> None:
        super().__init__()
        self.model = _MetadataGhost(n_layer)
        self._is_ghost_model = True


class _MetadataGhost(nn.Module):
    def __init__(self, n_layer) -> None:
        super().__init__()
        self.model_id = "distilgpt2"
        self.config = {"n_layer": n_layer, "model_type": "gpt2"}
        self._djinn_ghost_metadata = {"ghost": True, "model_id": "distilgpt2"}


def test_ghost_accepts_a_path_it_cannot_resolve():
    """The worker owns the module tree; the client must not refuse a real path."""
    ghost = _GhostWrapper()
    with djinn.capture_activation(ghost, "transformer.h.3") as capture:
        assert capture.module == "transformer.h.3"


def test_ghost_refuses_an_out_of_range_layer_index():
    """The one thing the config does prove, checked at the call site."""
    ghost = _GhostWrapper(n_layer=6)
    with pytest.raises(ActivationPatchError, match="valid indices 0-5"):
        with djinn.capture_activation(ghost, "transformer.h.9"):
            pass
    with pytest.raises(ActivationPatchError, match="valid indices 0-5"):
        with djinn.patch_activation(ghost, "transformer.h.6", _FakeHandle()):
            pass


def test_directives_are_scoped_to_their_block():
    wrapper = _Wrapper()
    assert pending_directives() is None
    with djinn.capture_activation(wrapper, "h.0"):
        assert len(pending_directives()["capture"]) == 1
    assert pending_directives() is None
    assert active_directive_count() == 0


def test_nested_contexts_compose_and_unwind_independently():
    """Exiting the inner block must not remove the outer block's directive."""
    wrapper = _Wrapper()
    with djinn.capture_activation(wrapper, "h.0"):
        with djinn.patch_activation(wrapper, "h.1", _FakeHandle()):
            directives = pending_directives()
            assert len(directives["capture"]) == 1
            assert len(directives["patch"]) == 1
        remaining = pending_directives()
        assert len(remaining["capture"]) == 1
        assert remaining["patch"] == []
    assert pending_directives() is None


def test_two_captures_get_distinct_state_ids():
    """Sharing an id would make the second capture overwrite the first."""
    wrapper = _Wrapper()
    with djinn.capture_activation(wrapper, "h.0") as first:
        with djinn.capture_activation(wrapper, "h.1") as second:
            assert first.state_id != second.state_id


def test_handle_before_any_forward_pass_raises():
    """Returning None would let a silent miss look like a normal result."""
    wrapper = _Wrapper()
    with djinn.capture_activation(wrapper, "h.0") as capture:
        assert capture.completed is False
        with pytest.raises(ActivationPatchError, match="no activation was captured"):
            capture.handle


def test_capture_stays_incomplete_when_the_worker_reports_nothing():
    wrapper = _Wrapper()
    with djinn.capture_activation(wrapper, "h.0") as capture:
        settle_captures({"duration_ms": 1.0})
        assert capture.completed is False
        # A report for a different state id must not be adopted by this capture.
        settle_captures({"activation_captures": [{"state_id": "someone-else"}]})
        assert capture.completed is False


@pytest.fixture
def local_capture_client(monkeypatch):
    """Use real handles while substituting for the coordinator and lease service."""
    monkeypatch.setattr("djinn.core.persistent_state._require_coordinator", Mock())
    monkeypatch.setattr("djinn.core.session_lease.get_session_lease_renewer", Mock())


def test_capture_adopts_a_legacy_worker_report(local_capture_client):
    wrapper = _Wrapper()
    with djinn.capture_activation(wrapper, "h.0", name="mid") as capture:
        settle_captures(
            {
                "activation_captures": [
                    {
                        "state_id": capture.state_id,
                        "shape": [1, 5, 768],
                        "dtype": "torch.float16",
                        "nbytes": 7680,
                    }
                ]
            }
        )
        assert capture.completed is True
        assert capture.handle.state_id == capture.state_id
        assert capture.handle.shape == torch.Size([1, 5, 768])
        assert capture.handle.dtype is torch.float16
        assert capture.handle.version == 0
        assert "version" not in capture.worker_report
        assert capture.worker_report["nbytes"] == 7680
    with djinn.patch_activation(wrapper, "h.0", capture):
        assert pending_directives()["patch"][0]["expected_version"] == 0


def test_two_forwards_pin_the_observed_version_on_each_handle(
    local_capture_client, monkeypatch
):
    from djinn.frontend.core.model_loader_interceptor import DjinnModelWrapper
    from djinn.server.activation_hooks import ActivationSession
    from djinn.server.persistent_state_store import PersistentStateStore, StateVersionConflict

    store = PersistentStateStore(device="cpu")
    report_reads = True

    async def execute_locally(model, inputs, *, model_id, hints, return_metrics):
        with ActivationSession(model, (hints or {}).get(DIRECTIVES_HINT_KEY), store=store) as hooks:
            result = model(inputs["input_ids"])
        metrics = {CAPTURES_METRICS_KEY: hooks.captures}
        if report_reads:
            metrics["activation_reads"] = hooks.reads
        return result, metrics

    manager = Mock(execute_model=execute_locally)
    monkeypatch.setattr(
        "djinn.core.enhanced_model_manager.get_model_manager", lambda: manager
    )
    model = DjinnModelWrapper(nn.Sequential(nn.Identity()), "capture-test")
    with djinn.capture_activation(model, "0") as capture:
        model(torch.full((1, 1, 1), 17.0))
        original = capture.handle
        assert original.version == capture.worker_report["version"] == 0
        model(torch.full((1, 1, 1), 29.0))
        assert capture.handle.state_id == original.state_id
        assert capture.handle.version == capture.worker_report["version"] == 1

    assert original.version == 0
    with djinn.patch_activation(model, "0", original), pytest.raises(StateVersionConflict) as err:
        model(torch.zeros(1, 1, 1))
    assert (err.value.state_id, err.value.expected, err.value.actual) == (capture.state_id, 0, 1)
    for source in (capture, capture.handle):
        with djinn.patch_activation(model, "0", source):
            assert model(torch.zeros(1, 1, 1)).item() == 29.0
    report_reads = False
    with djinn.patch_activation(model, "0", capture), pytest.raises(ActivationPatchError, match="receipts"):
        model(torch.zeros(1, 1, 1))
    assert model(torch.zeros(1, 1, 1)).item() == 0.0


@pytest.mark.parametrize("receipts", [
    None, [], [{"state_id": "donor", "version": True}],
    [{"state_id": "donor", "version": 0}], [{"state_id": "other", "version": 1}],
    [{"state_id": "donor", "version": 1}] * 2,
])
def test_unconfirmed_versioned_patch_cannot_return_a_result(receipts):
    directives = {"patch": [{"state_id": "donor", "expected_version": 1}]}
    metrics = {} if receipts is None else {"activation_reads": receipts}
    with pytest.raises(ActivationPatchError, match="read receipts"):
        verify_patch_reads(directives, metrics)


def test_version_receipts_may_follow_model_order_and_repeat_a_donor():
    patches = [{"state_id": state, "expected_version": 0} for state in ("b", "a", "b")]
    reads = [{"state_id": state, "version": 0} for state in ("a", "b", "b")]
    verify_patch_reads({"patch": patches}, {"activation_reads": reads})


def test_legacy_name_only_patch_stays_unconditional():
    with djinn.patch_activation(_Wrapper(), "h.0", _FakeHandle()):
        directives = pending_directives()
        assert "expected_version" not in directives["patch"][0]
        verify_patch_reads(directives, {})


@pytest.mark.parametrize("version", [None, False, -1, 1.5, "1"])
def test_invalid_patch_handle_version_is_refused(version):
    handle = _FakeHandle()
    handle.version = version
    with pytest.raises(ActivationPatchError, match="invalid activation handle version"):
        with djinn.patch_activation(_Wrapper(), "h.0", handle):
            pytest.fail("invalid generation reached the forward")


def test_versioned_patch_uses_the_handle_epoch_at_every_forward(local_capture_client):
    with djinn.session(session_id="lab", epoch=1):
        with djinn.capture_activation(_Wrapper(), "h.0") as capture:
            settle_captures({CAPTURES_METRICS_KEY: [
                {"state_id": capture.state_id, "shape": [1, 1, 1], "dtype": "float32", "version": 0}
            ]})
        with djinn.patch_activation(_Wrapper(), "h.0", capture.handle):
            assert pending_directives()["patch"][0]["expected_version"] == 0
            for owner, epoch in (("lab", 2), ("another", 1), ("lab", None)):
                with djinn.session(session_id=owner, epoch=epoch), pytest.raises(ActivationPatchError, match="epoch"):
                    pending_directives()
            assert pending_directives()["patch"][0]["expected_version"] == 0


@pytest.mark.parametrize("invalid_version", [None, False, -1, 1.5, "1"])
def test_invalid_capture_version_preserves_last_observation(
    local_capture_client, invalid_version
):
    with djinn.capture_activation(_Wrapper(), "h.0") as capture:
        report = {
            "state_id": capture.state_id, "shape": [1], "dtype": "float32", "version": 0
        }
        settle_captures({"activation_captures": [report]})
        original = capture.handle
        with pytest.raises(ActivationPatchError, match="version"):
            settle_captures(
                {"activation_captures": [{**report, "version": invalid_version}]}
            )
        assert capture.handle is original
        assert capture.worker_report == report


def test_unknown_reported_dtype_is_refused(monkeypatch):
    wrapper = _Wrapper()
    with djinn.capture_activation(wrapper, "h.0") as capture:
        with pytest.raises(ActivationPatchError, match="unknown activation dtype"):
            settle_captures(
                {
                    "activation_captures": [
                        {
                            "state_id": capture.state_id,
                            "shape": [1, 2, 3],
                            "dtype": "torch.notatype",
                        }
                    ]
                }
            )


def test_patching_from_a_closed_handle_is_refused():
    """The close destroyed the remote state, so the patch could never work."""
    wrapper = _Wrapper()
    with pytest.raises(ActivationPatchError, match="was closed"):
        with djinn.patch_activation(wrapper, "h.0", _FakeHandle(closed=True)):
            pass


def test_patch_source_must_be_a_handle():
    wrapper = _Wrapper()
    with pytest.raises(ActivationPatchError, match="must be a PersistentTensor"):
        with djinn.patch_activation(wrapper, "h.0", torch.zeros(3)):
            pass


@pytest.mark.parametrize(
    "positions,expected",
    [(None, None), (3, [3]), ([1, 2], [1, 2]), ((0,), [0])],
)
def test_positions_accept_the_documented_forms(positions, expected):
    wrapper = _Wrapper()
    with djinn.patch_activation(wrapper, "h.0", _FakeHandle(), positions=positions):
        assert pending_directives()["patch"][0]["positions"] == expected


def test_empty_positions_is_refused_rather_than_meaning_all():
    """`None` means every position; an empty list is a mistake, not a synonym."""
    wrapper = _Wrapper()
    with pytest.raises(ActivationPatchError, match="positions is empty"):
        with djinn.patch_activation(wrapper, "h.0", _FakeHandle(), positions=[]):
            pass


@pytest.mark.parametrize("positions", [True, 1.5, [False], [1.5], ["1"], [1, 1]])
@pytest.mark.parametrize("operation", ["capture", "patch"])
def test_client_refuses_ambiguous_token_positions(operation, positions):
    if operation == "capture":
        call = djinn.capture_activation(_Wrapper(), "h.0", positions=positions)
    else:
        call = djinn.patch_activation(_Wrapper(), "h.0", _FakeHandle(), positions=positions)
    with pytest.raises(ActivationPatchError, match="integer|duplicate"):
        with call:
            pytest.fail("invalid token positions reached the model")
    assert pending_directives() is None


def test_directives_do_not_leak_across_threads():
    """Two threads may patch different models; neither may see the other's."""
    wrapper = _Wrapper()
    seen = {}

    def worker():
        seen["other_thread"] = pending_directives()

    with djinn.capture_activation(wrapper, "h.0"):
        thread = threading.Thread(target=worker)
        thread.start()
        thread.join()
        assert pending_directives() is not None

    assert seen["other_thread"] is None
