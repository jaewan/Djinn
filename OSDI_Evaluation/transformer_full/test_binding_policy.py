"""Semantic controls for the online reuse alternative, including changed results."""
import pytest

from .binding_policy import update_binding


class Session:
    def __init__(self):
        self.events = []
        self.fail = None

    def tensor(self, value):
        self.events.append(("upload", value))
        if self.fail == "upload":
            raise RuntimeError("upload failed")
        return ("handle", len(self.events))

    def release(self, value):
        self.events.append(("release", value))
        if self.fail == "release":
            raise RuntimeError("release failed")


@pytest.mark.parametrize("policy", ["replace", "reuse_unchanged"])
def test_first_observed_selection_replaces_cold_mask(policy):
    session = Session()
    handle, key, changed = update_binding(session, "cold", None, [[0, 1]], lambda: "mask", policy)
    assert changed and handle != "cold" and key == ((0, 1),)
    assert session.events == [("upload", "mask"), ("release", "cold")]


def test_online_reuse_does_not_construct_or_upload_unchanged_mask():
    session = Session()
    def forbidden():
        pytest.fail("unchanged mask was rebuilt")
    assert update_binding(session, "live", ((0, 1),), [[0, 1]], forbidden,
                          "reuse_unchanged") == ("live", ((0, 1),), False)
    assert session.events == []


def test_change_and_return_to_old_selection_never_reuses_retired_handle():
    session = Session()
    current, key = "cold", None
    handles, replaced = [], []
    for sites in ([[0, 1]], [[0, 1]], [[2, 3]], [[0, 1]]):
        current, key, changed = update_binding(session, current, key, sites,
                                               lambda: tuple(map(tuple, sites)), "reuse_unchanged")
        handles.append(current)
        replaced.append(changed)
    assert replaced == [True, False, True, True]
    assert handles[0] == handles[1]
    assert len({handles[0], handles[2], handles[3]}) == 3
    assert len(session.events) == 6


def test_replace_policy_keeps_original_lifetime_exercise():
    session = Session()
    _, _, changed = update_binding(session, "live", ((0, 1),), [[0, 1]],
                                    lambda: "mask", "replace")
    assert changed and len(session.events) == 2


@pytest.mark.parametrize("failure", ["upload", "release"])
def test_failure_propagates_without_retry(failure):
    session = Session()
    session.fail = failure
    with pytest.raises(RuntimeError):
        update_binding(session, "live", ((0, 1),), [[2, 3]], lambda: "mask", "reuse_unchanged")
    assert len(session.events) == (1 if failure == "upload" else 2)


def test_invalid_policy_fails_before_remote_work():
    session = Session()
    with pytest.raises(ValueError):
        update_binding(session, "live", None, [[0, 1]], lambda: "mask", "unknown")
    assert not session.events


@pytest.mark.parametrize("arm", ["djinn", "central"])
def test_reader_reconstructs_changed_selection_and_actual_calls(arm):
    from .online_binding_control import validate_bindings
    record = dict(arm=arm, binding_policy="reuse_unchanged", rows=[
        dict(selection=sites, binding_replaced=replaced)
        for sites, replaced in (([[0, 1]], True), ([[0, 1]], False),
                                ([[2, 3]], True), ([[0, 1]], True))
    ], measured_rpc_calls=dict(upload=3, release=3))
    record["measured_rpc_calls"].update(dict(observe_many=4, observe=4) if arm == "djinn" else dict(invoke=8))
    assert validate_bindings(record, "reuse_unchanged") == dict(replacements=3, reuses=1, measured_rpcs=14)
    record["rows"][2]["binding_replaced"] = False
    with pytest.raises(ValueError, match="newly observed"):
        validate_bindings(record, "reuse_unchanged")


@pytest.mark.parametrize("defect", ["cold_reuse", "extra_rpc", "policy_drift", "truthy_flag"])
def test_reader_rejects_false_reuse_evidence(defect):
    from .online_binding_control import validate_bindings
    record = dict(arm="djinn", binding_policy="reuse_unchanged",
                  rows=[dict(selection=[[0, 1]], binding_replaced=True)],
                  measured_rpc_calls=dict(observe_many=1, observe=1, upload=1, release=1))
    if defect == "cold_reuse":
        record["rows"][0]["binding_replaced"] = False
    elif defect == "extra_rpc":
        record["measured_rpc_calls"]["stats"] = 1
    elif defect == "policy_drift":
        record["binding_policy"] = "replace"
    else:
        record["rows"][0]["binding_replaced"] = 1
    with pytest.raises(ValueError):
        validate_bindings(record, "reuse_unchanged")
