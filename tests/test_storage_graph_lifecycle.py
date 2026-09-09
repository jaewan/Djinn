"""Lease lifecycle plants for the public StorageGraph TCP frontend."""

from __future__ import annotations

import time

import pytest
import torch

from djinn.frontend.core.storage_graph_session import StorageGraphCompiledSession
from djinn.server.storage_graph_m0 import StorageGraphM0Worker
from djinn.server.storage_graph_m0_rpc import (
    StorageGraphM0Client,
    StorageGraphM0Server,
    StorageGraphRPCError,
)


def _wait_until(predicate, timeout: float = 1.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.01)
    raise AssertionError("condition did not become true before timeout")


def test_automatic_heartbeat_keeps_idle_graph_alive_and_close_reclaims_it():
    worker = StorageGraphM0Worker(
        device="cpu", worker_generation=40,
        heartbeat_timeout_secs=.12, monitor_interval_secs=.02,
    )
    server = StorageGraphM0Server(worker)
    server.start()
    client = StorageGraphM0Client(*server.address, persistent=True)
    runtime = StorageGraphCompiledSession(
        worker=worker, client=client, session_id="heartbeat-live", epoch=3,
        publication_mode="storage_native", heartbeat_interval_secs=.025,
    )
    try:
        state = runtime.bind({"x": torch.arange(8.0)}, continuation_id="idle-state")
        graph_id = state.description["graph_id"]
        time.sleep(.35)  # nearly three lease timeouts
        assert graph_id in worker._graphs
        assert runtime.heartbeat_error is None
        runtime.close()
        assert graph_id not in worker._graphs
        assert worker.sessions.sessions["heartbeat-live"].state.value == "cleaned"
    finally:
        client.close()
        server.close()
        worker.close()


def test_missing_heartbeat_expires_and_reclaims_storage_native_graph():
    worker = StorageGraphM0Worker(
        device="cpu", worker_generation=41,
        heartbeat_timeout_secs=.08, monitor_interval_secs=.015,
    )
    server = StorageGraphM0Server(worker)
    server.start()
    client = StorageGraphM0Client(*server.address, persistent=True)
    runtime = StorageGraphCompiledSession(
        worker=worker, client=client, session_id="heartbeat-missing", epoch=1,
        publication_mode="storage_native",
    )
    try:
        state = runtime.bind({"x": torch.arange(8.0)}, continuation_id="idle-state")
        graph_id = state.description["graph_id"]
        _wait_until(lambda: graph_id not in worker._graphs)
        assert worker.sessions.sessions["heartbeat-missing"].state.value == "cleaned"
    finally:
        client.close()
        server.close()
        worker.close()


def test_stale_epoch_cannot_heartbeat_or_close_newer_incarnation():
    worker = StorageGraphM0Worker(device="cpu", worker_generation=42)
    server = StorageGraphM0Server(worker)
    server.start()
    stale_client = StorageGraphM0Client(*server.address, persistent=True)
    current_client = StorageGraphM0Client(*server.address, persistent=True)
    stale = StorageGraphCompiledSession(
        worker=worker, client=stale_client, session_id="epoch-lifecycle", epoch=1,
        publication_mode="storage_native",
    )
    try:
        current_client.open_session(session_id="epoch-lifecycle", epoch=2)
        with pytest.raises(StorageGraphRPCError, match="StaleEpochError"):
            stale_client.heartbeat(session_id="epoch-lifecycle", epoch=1)
        with pytest.raises(StorageGraphRPCError, match="StaleEpochError"):
            stale.close()
        assert worker.sessions.sessions["epoch-lifecycle"].state.value == "active"
        current_client.close_session(session_id="epoch-lifecycle", epoch=2)
        assert worker.sessions.sessions["epoch-lifecycle"].state.value == "cleaned"
    finally:
        stale_client.close()
        current_client.close()
        server.close()
        worker.close()
