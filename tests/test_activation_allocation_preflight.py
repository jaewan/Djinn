"""Real capture/patch/store operations must reach their allocation-site checks."""
from contextlib import contextmanager

import pytest
import torch

from djinn.server.activation_hooks import ActivationSession
from djinn.server.persistent_state_store import PersistentStateStore, Residency


@pytest.mark.parametrize("operation", ["persist", "implicit_restore", "write"])
def test_store_refusal_precedes_copy_and_preserves_authority(monkeypatch, operation):
    import djinn.server.gpu_reservation as admission
    store = PersistentStateStore(device="cpu")
    tensor = torch.ones(1, 4, 4)
    entry = None
    if operation != "persist":
        entry = store.persist(state_id="a", session_id="s", tensor=tensor)
    if operation == "implicit_restore":
        store.park_session("s")
    before = store.stats()
    copies = []
    @contextmanager
    def refuse(device, nbytes, *, phase, persistent_bytes=0):
        # The stored copy outlives the call: priced as persistent (step 4).
        assert (nbytes, persistent_bytes) == (0, 64)
        assert phase == "persistent_state_copy"
        raise RuntimeError("test admission refusal")
        yield
    monkeypatch.setattr(admission, "device_allocation_preflight", refuse)
    monkeypatch.setattr(store, "_copy_to_device_unchecked", lambda tensor: copies.append(tensor))
    with pytest.raises(RuntimeError, match="test admission refusal"):
        if operation == "persist":
            store.persist(state_id="a", session_id="s", tensor=tensor)
        elif operation == "write":
            store.write(state_id="a", session_id="s", tensor=tensor)
        else:
            with store.borrow_for_execution(state_id="a", session_id="s"):
                pytest.fail("refused restore was borrowed")
    assert copies == []
    assert store.stats() == before
    if operation == "implicit_restore":
        assert entry.residency is Residency.PARKED
        assert entry.active_borrows == 0


@pytest.mark.parametrize("positions,expected", [(None, 128), ([1], 32)])
def test_capture_prices_hook_snapshot_and_durable_copy(monkeypatch, positions, expected):
    import djinn.server.activation_hooks as hooks
    model = torch.nn.Sequential(torch.nn.Identity())
    store = PersistentStateStore(device="cpu")
    observed, persisted = [], []
    @contextmanager
    def inspect(device, nbytes, *, phase, persistent_bytes=0):
        observed.append((phase, nbytes + persistent_bytes))
        persisted.append(persistent_bytes)
        yield
    monkeypatch.setattr(hooks, "device_allocation_preflight", inspect)
    value = torch.arange(16.).reshape(1, 4, 4)
    directives = {"capture": [{"module": "0", "state_id": "a", "session_id": "s",
                               "positions": positions}]}
    with ActivationSession(model, directives, store=store):
        assert torch.equal(model(value), value)
    assert observed == [("activation_capture", expected)]
    expected_tensor = value if positions is None else value[:, positions, :]
    # The store's copy is persistent; the hook snapshot is transient.
    assert persisted == [expected_tensor.numel() * expected_tensor.element_size()]
    assert torch.equal(store.read(state_id="a", session_id="s"), expected_tensor)


@pytest.mark.parametrize("sliced_source,expected", [(False, 80), (True, 64)])
def test_patch_prices_result_and_source_indexing(monkeypatch, sliced_source, expected):
    import djinn.server.activation_hooks as hooks
    model = torch.nn.Sequential(torch.nn.Identity())
    store = PersistentStateStore(device="cpu")
    value = torch.arange(16.).reshape(1, 4, 4)
    source = torch.ones(1, 1 if sliced_source else 4, 4)
    store.persist(state_id="a", session_id="s", tensor=source)
    observed = []
    @contextmanager
    def inspect(device, nbytes, *, phase):
        observed.append((phase, nbytes))
        yield
    monkeypatch.setattr(hooks, "device_allocation_preflight", inspect)
    directives = {"patch": [{"module": "0", "state_id": "a", "session_id": "s",
                             "positions": [1]}]}
    with ActivationSession(model, directives, store=store):
        result = model(value)
    assert observed == [("activation_patch", expected)]
    assert torch.equal(result[:, 1, :], torch.ones(1, 4))
    assert torch.equal(value, torch.arange(16.).reshape(1, 4, 4))


def test_capture_refusal_removes_hooks_without_publishing_state(monkeypatch):
    import djinn.server.activation_hooks as hooks
    model = torch.nn.Sequential(torch.nn.Identity())
    store = PersistentStateStore(device="cpu")
    @contextmanager
    def refuse(*args, **kwargs):
        raise RuntimeError("capture denied")
        yield
    monkeypatch.setattr(hooks, "device_allocation_preflight", refuse)
    directives = {"capture": [{"module": "0", "state_id": "a", "session_id": "s"}]}
    with pytest.raises(RuntimeError, match="capture denied"):
        with ActivationSession(model, directives, store=store):
            model(torch.ones(1, 4, 4))
    assert store.stats()["entries"] == 0
    assert not model[0]._forward_hooks
