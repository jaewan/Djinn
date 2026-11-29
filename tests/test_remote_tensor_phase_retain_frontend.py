"""Client negotiation, alias retirement and outcome controls for retain phases."""
import copy

import pytest
import torch

from djinn.core.deployment_profile import configured_profile, configure_launch_profile
from djinn.core.remote_tensor_contract import OUTCOME_SCHEMA, PHASE_RETAIN_SCHEMA, validate_outcome
from djinn.frontend.core import remote_tensor_rpc as rpc
from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error
from tests.test_remote_tensor_rpc import worker  # noqa: F401


def _retain_outcome(*, retire=True, placement_state="unchanged"):
    request = dict(op="phase", session_id="s", epoch=1, sequence=3,
                   phase_retain_schema=PHASE_RETAIN_SCHEMA,
                   terminal_placement="retain", retire_outputs=retire)
    response = dict(
        status="success", outcome_schema=OUTCOME_SCHEMA,
        outcome_identity=dict(session_id="s", epoch=1, sequence=3, worker_epoch="w"),
        commit_state="committed", completion_state="completed",
        placement_state=placement_state, request_consumed=True, worker_health="usable",
        phase_retain_schema=PHASE_RETAIN_SCHEMA, terminal_placement="retain",
        retire_outputs=retire,
        placement=dict(phase="retained", moved_storages=[], failed_storages=[]),
    )
    return request, response


@pytest.mark.parametrize("retire", [False, True])
@pytest.mark.parametrize("placement_state", ["unchanged", "completed"])
def test_retain_outcome_preserves_actual_dependency_restore_fact(retire, placement_state):
    request, response = _retain_outcome(retire=retire, placement_state=placement_state)
    validate_outcome(response, request, "w")


@pytest.mark.parametrize("field,value", [
    ("phase_retain_schema", None), ("terminal_placement", "park"),
    ("retire_outputs", 1), ("retire_outputs", False),
    ("placement_state", "partial"), ("placement_state", "unknown"),
    ("completion_state", "not_launched"),
    ("placement", dict(phase="idle", moved_storages=[], failed_storages=[])),
    ("placement", dict(phase="retained", moved_storages=["x"], failed_storages=[])),
    ("placement", dict(phase="retained", moved_storages=[], failed_storages=["x"])),
])
def test_retain_outcome_refuses_fabricated_terminal_placement(field, value):
    request, response = _retain_outcome()
    response[field] = value
    with pytest.raises(ValueError):
        validate_outcome(response, request, "w")


def test_retain_manifest_advertises_schema_and_all_new_retirement():
    env = {}
    configure_launch_profile("managed-tensor-v1", env)
    remote = configured_profile(env).manifest()["remote_tensor"]
    assert remote["phase_retain_schema"] == PHASE_RETAIN_SCHEMA
    assert remote["phase_terminal_placements"] == ["park", "retain"]
    assert remote["phase_retire_outputs"] == "all_new"


@pytest.mark.parametrize("retire", [False, True])
def test_unsupported_worker_refused_before_capture_rpc_or_sequence(worker, monkeypatch, retire):
    exchange = rpc._exchange

    def old_worker(*args, **kwargs):
        response, sent, received = exchange(*args, **kwargs)
        response.pop("phase_retain_schema", None)
        return response, sent, received

    monkeypatch.setattr(rpc, "_exchange", old_worker)
    with rpc.RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(4))
        sequence, traffic = session._sequence, session.traffic_snapshot()
        views, versions = dict(session._views), dict(session._versions)
        with pytest.raises(RemoteTensorV2Error, match="did not negotiate retained phase"):
            with session.phase(x, terminal_placement="retain", retire_outputs=retire):
                pytest.fail("unsupported feature entered capture")
        with pytest.raises(RemoteTensorV2Error, match="did not negotiate retained phase"):
            session._call("phase", terminal_placement="retain", retire_outputs=retire,
                          phase_retain_schema=PHASE_RETAIN_SCHEMA)
        assert session._sequence == sequence
        assert session.traffic_snapshot() == traffic
        assert session._views == views and session._versions == versions
        assert session._group is None and not session._ambiguous
        # An old worker's default phase contract remains usable.
        with session.phase(x) as phase:
            x.add_(1)
        assert torch.equal(phase.materialized, torch.full((4,), 2.0))
        assert phase.placement["phase"] == "idle"


@pytest.mark.parametrize("terminal,retire", [
    ("", False), (None, False), (False, False), ("resident", False),
    ("retain", 1), ("retain", None), ("retain", "all"), ("park", True),
])
def test_phase_options_fail_without_consuming_request(worker, terminal, retire):
    with rpc.RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(4))
        sequence = session._sequence
        with pytest.raises(RemoteTensorV2Error):
            session.phase(x, terminal_placement=terminal, retire_outputs=retire)
        assert session._sequence == sequence
        assert session._group is None and not session._ambiguous


def test_retire_all_keeps_original_aliases_and_inplace_identity(worker):
    with rpc.RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.arange(8.0))
        original_view = x.view(2, 4)
        unrelated = session.tensor(torch.ones(8))
        session.park()
        original_views = copy.deepcopy(session._views)
        expected_versions = dict(session._versions)
        expected_versions[x.storage_id] += 1
        with session.phase(x, terminal_placement="retain", retire_outputs=True) as phase:
            assert x.add_(1) is x
            new_alias = x.view(4, 2)
            temporary = x + 3
            assert temporary.add_(2) is temporary
            temporary_alias = temporary.view(2, 4)
        assert torch.equal(phase.materialized, torch.arange(8.0) + 1)
        assert phase.placement == dict(phase="retained", moved_storages=[], failed_storages=[])
        assert session._views == original_views
        assert session._versions == expected_versions
        assert original_view.remote_view.version == x.remote_view.version == 1
        assert unrelated.remote_view.version == 0
        for value in (new_alias, temporary, temporary_alias):
            with pytest.raises(RemoteTensorV2Error, match="stale"):
                _ = value.remote_view
            with pytest.raises(RemoteTensorV2Error, match="stale"):
                value.materialize()
        assert torch.equal(original_view.materialize(), (torch.arange(8.0) + 1).reshape(2, 4))
        stats = session.stats()
        assert stats["resident_tensor_bytes"] == 32
        assert stats["parked_tensor_bytes"] == 32
        assert set(worker.runtime.sessions[session.session_id].handles) == set(original_views)


def test_retain_without_retirement_publishes_new_wrappers(worker):
    with rpc.RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.arange(8.0))
        with session.phase(x, terminal_placement="retain") as phase:
            x.add_(1)
            temporary = x.clone()
            view = temporary.view(2, 4)
        assert torch.equal(phase.materialized, torch.arange(8.0) + 1)
        assert view.storage_id == temporary.storage_id
        assert torch.equal(view.materialize(), (torch.arange(8.0) + 1).reshape(2, 4))
        stats = session.stats()
        assert stats["resident_tensor_bytes"] == 64
        assert stats["parked_tensor_bytes"] == 0


@pytest.mark.parametrize("corruption", [
    "missing_retired", "reordered_retired", "duplicate_retired", "bindings",
    "missing_version", "extra_version", "wrong_version", "bool_version", "dtype",
])
def test_malformed_retirement_acknowledgement_fences_client(worker, monkeypatch, corruption):
    with rpc.RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(4))
        original_views = copy.deepcopy(session._views)
        original_versions = dict(session._versions)
        exchange = rpc._exchange

        def corrupt(*args, **kwargs):
            response, sent, received = exchange(*args, **kwargs)
            if response.get("terminal_placement") == "retain":
                if corruption == "missing_retired":
                    response.pop("retired_outputs")
                elif corruption == "reordered_retired":
                    response["retired_outputs"] = list(reversed(response["retired_outputs"]))
                elif corruption == "duplicate_retired":
                    response["retired_outputs"].append(response["retired_outputs"][0])
                elif corruption == "bindings":
                    response["bindings"] = {"extra": {}}
                elif corruption == "missing_version":
                    response["versions"].pop(x.storage_id)
                elif corruption == "extra_version":
                    response["versions"]["extra"] = 0
                elif corruption == "wrong_version":
                    response["versions"][x.storage_id] = 9
                elif corruption == "bool_version":
                    response["versions"][x.storage_id] = True
                elif corruption == "dtype":
                    response["dtype"] = "torch.int64"
            return response, sent, received

        monkeypatch.setattr(rpc, "_exchange", corrupt)
        phase = session.phase(x, terminal_placement="retain", retire_outputs=True)
        with pytest.raises((RemoteTensorV2Error, ValueError)):
            with phase:
                x.add_(1)
                x.clone()
                captured_ids = [(w.handle_id, w.storage_id) for w in phase.wrappers]
        assert session._ambiguous
        assert session._views == original_views
        assert session._versions == original_versions
        assert [(w.handle_id, w.storage_id) for w in phase.wrappers] == captured_ids
        assert phase.materialized is None and phase.placement is None
        with pytest.raises(RemoteTensorV2Error, match="ambiguous"):
            x.add_(1)


@pytest.mark.parametrize("retire", [False, True])
@pytest.mark.parametrize("corruption", ["data", "dtype", "shape", "placement"])
def test_bad_phase_snapshot_preserves_local_metadata_after_remote_commit(
        worker, monkeypatch, retire, corruption):
    with rpc.RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(4))
        original_views = copy.deepcopy(session._views)
        original_versions = dict(session._versions)
        exchange = rpc._exchange

        def corrupt(*args, **kwargs):
            response, sent, received = exchange(*args, **kwargs)
            if response.get("terminal_placement") == "retain":
                if corruption == "data":
                    response["data"] = bytes(response["data"])[:-1]
                elif corruption == "dtype":
                    response["dtype"] = "torch.int64"
                elif corruption == "shape":
                    response["shape"] = [2, 2]
                elif corruption == "placement":
                    response["placement"]["phase"] = "idle"
            return response, sent, received

        monkeypatch.setattr(rpc, "_exchange", corrupt)
        phase = session.phase(x, terminal_placement="retain", retire_outputs=retire)
        with pytest.raises((RemoteTensorV2Error, ValueError)):
            with phase:
                x.add_(1)
                x.clone()
                captured_ids = [(w.handle_id, w.storage_id) for w in phase.wrappers]
        assert session._ambiguous
        assert session._views is phase.saved_views
        assert session._versions is phase.saved_versions
        assert session._views == original_views
        assert session._versions == original_versions
        assert [(w.handle_id, w.storage_id) for w in phase.wrappers] == captured_ids
        assert phase.materialized is None and phase.placement is None
        # The worker committed; preserving local metadata never restores remote
        # values or grants permission to replay the mutation.
        actual = worker.runtime.sessions[session.session_id].handles[x.handle_id][1]
        assert torch.equal(actual, torch.full((4,), 2.0))
        with pytest.raises(RemoteTensorV2Error, match="ambiguous"):
            x.add_(1)
