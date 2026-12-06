"""Fault cuts preserve exact immutable ownership and count shared-only backing."""
from types import SimpleNamespace

import pytest
import torch

from djinn.server.completion_safe_launch import GpuCompletionUnknown
from djinn.server.remote_tensor_runtime import TensorSession
from djinn.server.remote_tensor_transaction import TensorPublication, install_publication
from tests.test_remote_tensor_rpc import worker  # noqa: F401


class InsertThenFail(dict):
    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        raise MemoryError("fault after actual insertion")


@pytest.mark.parametrize("cut", ["owners", "membership"])
def test_membership_cut_after_mutation_recovers_existing_identity(worker, cut):
    class AddThenFail(set):
        def add(self, owner):
            super().add(owner)
            raise MemoryError("after owner membership insertion")

    class MembershipCut(TensorSession):
        armed = False
        def __setattr__(self, name, value):
            super().__setattr__(name, value)
            if name == "shared" and self.armed:
                self.armed = False
                raise MemoryError("after record membership assignment")

    runtime = worker.runtime
    survivor, candidate = TensorSession(SimpleNamespace()), MembershipCut(SimpleNamespace())
    key, value = "shared:membership", torch.ones(8)
    capability = runtime.install_shared_owner(survivor, key, value)
    if cut == "owners":
        runtime.shared[key] = (value, AddThenFail(runtime.shared[key][1]))
    else:
        candidate.armed = True
    entry, old_memberships = runtime.shared[key], candidate.shared
    with pytest.raises(MemoryError):
        with runtime.shared_owner_publication(candidate, key, value):
            pytest.fail("membership fault did not execute")
    assert runtime.shared[key] is entry
    assert entry[1] == {id(survivor.lease)}
    assert candidate.shared is old_memberships
    assert runtime.shared_capability_by_storage[key] == capability["token"]
    assert runtime.shared_capabilities[capability["token"]] == key


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("cut", ["shared", "by_storage", "capabilities", "membership"])
def test_shared_partial_install_recovers_exact_attempt(worker, existing, cut):
    runtime = worker.runtime
    candidate, survivor = TensorSession(SimpleNamespace()), TensorSession(SimpleNamespace())
    key, value = "shared:fault", torch.arange(8.)
    original = None
    if existing:
        runtime.install_shared_owner(survivor, key, value)
        original = runtime.shared[key]
    old_token = runtime.shared_capability_by_storage.get(key)
    old_membership = candidate.shared
    if cut == "shared":
        if existing:
            # Existing backing is never reinserted. Exercise the next actual
            # membership boundary while checking that precise entry survives.
            cut = "membership"
        else:
            runtime.shared = InsertThenFail(runtime.shared)
    elif cut == "by_storage":
        runtime.shared_capability_by_storage = InsertThenFail(runtime.shared_capability_by_storage)
        if existing:
            # Token metadata already exists; this cut must not be reached.
            cut = "membership"
    elif cut == "capabilities":
        runtime.shared_capabilities = InsertThenFail(runtime.shared_capabilities)
        if existing:
            cut = "membership"
    with pytest.raises(MemoryError):
        with runtime.shared_owner_publication(candidate, key, value):
            if cut == "membership":
                assert key in candidate.shared and id(candidate.lease) in runtime.shared[key][1]
                raise MemoryError("after owner and membership before handle publication")
    assert candidate.shared is old_membership
    assert not candidate.shared
    if existing:
        assert runtime.shared[key] is original
        assert original[1] == {id(survivor.lease)}
        assert runtime.shared_capability_by_storage[key] == old_token
        assert runtime.shared_capabilities[old_token] == key
        assert runtime.resident_bytes() == 32
    else:
        assert not runtime.shared
        assert not runtime.shared_capability_by_storage
        assert not runtime.shared_capabilities
        assert runtime.resident_bytes() == 0


@pytest.mark.parametrize("same_owner", [False, True])
@pytest.mark.parametrize("unknown", [False, True])
def test_existing_capability_identity_survives_peer_fault(worker, same_owner, unknown):
    runtime = worker.runtime
    survivor = TensorSession(SimpleNamespace())
    candidate = survivor if same_owner else TensorSession(SimpleNamespace())
    key, value = "shared:existing", torch.ones(8)
    capability = runtime.install_shared_owner(survivor, key, value)
    entry = runtime.shared[key]
    old_owners, old_membership = set(entry[1]), candidate.shared
    with pytest.raises(RuntimeError):
        with runtime.shared_owner_publication(candidate, key, value):
            if unknown:
                raise RuntimeError("wrapped unknown") from GpuCompletionUnknown("unjoined inner work")
            raise RuntimeError("known metadata failure")
    assert runtime.shared[key] is entry
    assert runtime.shared_capability_by_storage[key] == capability["token"]
    assert runtime.shared_capabilities[capability["token"]] == key
    assert id(survivor.lease) in entry[1]
    if unknown:
        assert id(candidate.lease) in entry[1] and key in candidate.shared
    else:
        assert entry[1] == old_owners and candidate.shared is old_membership


def test_token_failure_precedes_shared_insertion(worker, monkeypatch):
    import djinn.server.remote_tensor_runtime as module
    runtime = worker.runtime
    record = TensorSession(SimpleNamespace())
    def fail(_):
        raise MemoryError("capability preparation failed")
    monkeypatch.setattr(module.secrets, "token_urlsafe", fail)
    publication = TensorPublication({"h": ("shared:new", torch.ones(8))}, {}, {},
                                    shared=("shared:new", torch.ones(8)))
    with pytest.raises(MemoryError):
        install_publication(runtime, record, publication)
    assert not record.handles and not record.shared
    assert not runtime.shared and not runtime.shared_capabilities


@pytest.mark.parametrize("after_swap", [False, True])
def test_publication_swap_determines_shared_recovery(worker, after_swap):
    runtime = worker.runtime
    record = TensorSession(SimpleNamespace())
    key, value = "shared:swap", torch.ones(8)
    original = record.handles
    with pytest.raises(RuntimeError):
        with runtime.shared_owner_publication(record, key, value):
            if after_swap:
                record.handles = {"h": (key, value)}
            raise RuntimeError("at handle publication boundary")
    if after_swap:
        assert record.handles is not original
        assert key in record.shared and id(record.lease) in runtime.shared[key][1]
        assert runtime.resident_bytes() == 32
    else:
        assert record.handles is original and not record.shared and not runtime.shared


def test_shared_only_census_counts_and_deduplicates_with_session_alias(worker):
    runtime = worker.runtime
    value = torch.arange(8.)
    runtime.shared["shared:orphan"] = (value, set())
    assert runtime.resident_bytes() == 32
    record = TensorSession(SimpleNamespace(), handles={"h": ("shared:orphan", value.view(2, 4))})
    runtime.sessions["synthetic"] = record
    try:
        assert runtime.resident_bytes() == 32
    finally:
        runtime.sessions.pop("synthetic")


def test_resident_census_reuses_exact_objects_without_merging_stale_backing(worker, monkeypatch):
    runtime = worker.runtime
    key = "shared:overlap"
    shared = torch.ones(8)
    alias = shared.view(4, 2)
    stale = shared.clone()
    parked = torch.empty(128, device="meta")
    # A failed placement can leave two physical allocations under the same
    # logical storage ID. Exact objects and views of one allocation still dedup.
    with monkeypatch.context() as patch:
        patch.setattr(runtime, "shared", {key: (shared, set())})
        patch.setattr(runtime, "sessions", {
            "first": TensorSession(SimpleNamespace(), handles={"attached": (key, shared),
                                                               "alias": (key, alias)}),
            "second": TensorSession(SimpleNamespace(), handles={"attached": (key, shared),
                                                                "stale": (key, stale),
                                                                "parked": ("parked", parked)}),
        })
        storage_reads = []
        untyped_storage = torch.Tensor.untyped_storage

        def counted(value):
            storage_reads.append(id(value))
            return untyped_storage(value)

        patch.setattr(torch.Tensor, "untyped_storage", counted)
        assert runtime.resident_bytes() == 64
        assert sorted(storage_reads) == sorted(map(id, (shared, alias, stale)))
