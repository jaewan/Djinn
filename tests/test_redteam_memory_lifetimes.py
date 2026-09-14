"""Capacity must count owned storage, not just logical model/state entries."""
import threading
from types import SimpleNamespace

import pytest
import torch

from djinn.backend.runtime.unified_vmu import TextSegment
from djinn.server.model_cache_v23 import ModelCacheV23
from djinn.server.persistent_state_store import PersistentStateStore, Residency


def test_text_free_space_excludes_unloaded_regions_and_reserved_tail(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    segment = TextSegment(1024, torch.device("cpu"))
    segment.reserve_tail(256, name="ring")
    for i in range(3):
        segment.load_model_weights(str(i), {"w": torch.ones(64)})
        assert segment.unload_model(str(i))
        stats = segment.get_stats()
        assert stats["loaded_bytes"] == 0
        assert stats["free_bytes"] == 768 - (i + 1) * 256
        assert stats["owned_bytes"] == (i + 1) * 256 + 256
        assert stats["reclamation_supported"] is False
    with pytest.raises(RuntimeError, match="out of memory"):
        segment.load_model_weights("full", {"w": torch.ones(64)})


@pytest.mark.parametrize("clear", [False, True])
def test_ring_cache_retirement_refused_before_metadata_loss(clear):
    # Invoke the actual cache methods without allocating a GPU VMU.
    cache = ModelCacheV23.__new__(ModelCacheV23)
    cache.lock = threading.RLock()
    model = SimpleNamespace(_djinn_ring_streaming=object())
    cache.models = {"m": model, "plain": object()}
    cache._digests = {"m": "digest"}
    cache._text_keys = {}
    # The placement ledger the retirement path consults. Empty here on purpose:
    # with no lease outstanding, retirement must still refuse for the RING
    # reason, which is what this test pins -- the refusal has to come before any
    # metadata is mutated, not after.
    cache._placements = {}
    cache._placement_borrows = {}
    with pytest.raises(RuntimeError, match="RING_RETIREMENT_UNSUPPORTED"):
        cache.clear() if clear else cache.unregister_model("m")
    assert cache.models["m"] is model
    assert "plain" in cache.models
    assert cache._digests == {"m": "digest"}


def test_park_with_active_borrow_does_not_publish_reclaimed_bytes():
    store = PersistentStateStore(device="cpu", host_capacity_bytes=1024)
    entry = store.persist(state_id="a", session_id="s", tensor=torch.ones(64))
    with store.borrow_for_execution(state_id="a", session_id="s") as borrowed:
        result = store.park_session("s")
        assert result["moved_bytes"] == 0
        assert result["failed_states"] == 1
        assert entry.residency is Residency.RESIDENT
        assert entry.device_tensor is borrowed
        assert store.stats()["host_reserved_bytes"] == 0
    assert store.park_session("s")["moved_bytes"] == 256


def test_park_drains_completed_borrow_gpu_events_before_copy(monkeypatch):
    store = PersistentStateStore(device="cpu", host_capacity_bytes=1024)
    entry = store.persist(state_id="a", session_id="s", tensor=torch.ones(64))
    order = []
    entry.pending_borrow_events.append(SimpleNamespace(synchronize=lambda: order.append("event")))
    original = store._copy_to_host
    def copy_after_event(tensor):
        order.append("copy")
        assert order == ["event", "copy"]
        return original(tensor)
    monkeypatch.setattr(store, "_copy_to_host", copy_after_event)
    assert store.park_session("s")["moved_bytes"] == 256
    assert not entry.pending_borrow_events


def test_failed_borrow_event_preserves_authoritative_device_state():
    store = PersistentStateStore(device="cpu", host_capacity_bytes=1024)
    entry = store.persist(state_id="a", session_id="s", tensor=torch.ones(64))
    def failure():
        raise RuntimeError("event failed")
    entry.pending_borrow_events.append(SimpleNamespace(synchronize=failure))
    result = store.park_session("s")
    assert result["failed_states"] == 1
    assert result["moved_bytes"] == 0
    assert entry.residency is Residency.RESIDENT
    assert store.stats()["host_reserved_bytes"] == 0
