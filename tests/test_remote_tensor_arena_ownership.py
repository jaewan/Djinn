"""Storage policy follows the exact lease; tensor-only clients consume no VMU arena."""
import time
from contextlib import ExitStack

import pytest
import torch

from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
from djinn.server.session_manager import SessionManager, SessionState, StaleEpochError
from tests.test_remote_tensor_rpc import worker


class Arena:
    def __init__(self):
        self.calls = []

    def reserve_session_arena(self, sid, size):
        self.calls.append(("reserve", sid, size))

    def protect_session_data(self, sid, authority):
        self.calls.append(("protect", sid, authority))

    def free_session_data(self, sid, **kwargs):
        self.calls.append(("free", sid, kwargs))


def test_remote_wire_uses_lease_without_vmu_arena(worker):
    arena = Arena()
    worker.manager.vmu = arena
    worker.manager._default_session_bytes = 64 * 1024**2
    with ExitStack() as stack:
        sessions = [stack.enter_context(RemoteTensorSession(worker.address)) for _ in range(8)]
        tensors = [s.tensor(torch.ones(4)) for s in sessions]
        for x in tensors:
            x.add_(2)
            assert torch.equal(x.materialize(), torch.full((4,), 3.))
        assert all(lease.protected_v1 and not lease.uses_vmu_arena
                   for lease in worker.manager.sessions.values())
    assert arena.calls == []
    assert all(lease.state is SessionState.CLEANED for lease in worker.manager.sessions.values())
    assert worker.runtime.stats()["unique_tensor_bytes"] == 0


@pytest.mark.parametrize("uses_arena", [True, False])
def test_storage_policy_cannot_change_live_incarnation(uses_arena):
    arena = Arena()
    manager = SessionManager(vmu=arena, monitor_interval_secs=60)
    manager._default_session_bytes = 64 * 1024**2
    try:
        hold = manager.admit_request("s", 1, "r", time.monotonic()+10,
                                     uses_vmu_arena=uses_arena)
        hold.release()
        with pytest.raises(RuntimeError, match="storage ownership mismatch"):
            manager.admit_request("s", 1, "other", time.monotonic()+10,
                                  uses_vmu_arena=not uses_arena)
        with pytest.raises(RuntimeError, match="storage ownership mismatch"):
            manager.create_session(session_id="s", uses_vmu_arena=not uses_arena)
        assert hold.lease.resource_borrows == 0
        assert hold.lease.uses_vmu_arena is uses_arena
        manager.kill_session("s")
        assert [call[0] for call in arena.calls] == (["reserve", "protect", "free"] if uses_arena else [])
        with pytest.raises(StaleEpochError):
            manager.admit_request("s", 1, "stale", time.monotonic()+10,
                                  uses_vmu_arena=not uses_arena)
        new = manager.admit_request("s", 2, "new", time.monotonic()+10,
                                     uses_vmu_arena=not uses_arena)
        assert new.lease is not hold.lease
        assert new.lease.uses_vmu_arena is not uses_arena
        new.release()
    finally:
        manager.close()


def test_default_arena_admission_still_refuses_and_rolls_back():
    class FullArena(Arena):
        def reserve_session_arena(self, sid, size):
            raise MemoryError("arena full")
    arena = FullArena()
    manager = SessionManager(vmu=arena, monitor_interval_secs=60)
    manager._default_session_bytes = 64 * 1024**2
    try:
        with pytest.raises(MemoryError, match="arena full"):
            manager.admit_request("s", 1, "r", time.monotonic()+10)
        assert manager.sessions["s"].state is SessionState.CLEANED
        assert arena.calls[0][0] == "free"
    finally:
        manager.close()


def test_external_storage_close_still_waits_for_hold_and_terminal_outcome():
    import threading
    arena = Arena()
    manager = SessionManager(vmu=arena, monitor_interval_secs=60)
    manager._default_session_bytes = 64 * 1024**2
    acknowledged = threading.Event()
    def cleanup(ticket):
        acknowledged.set()
        ticket.acknowledge()
    manager.register_acknowledged_cleanup_callback(cleanup)
    hold = manager.admit_request("s", 1, "r", time.monotonic()+10, uses_vmu_arena=False)
    hold.grant_started()
    manager.register_terminal_obligation(hold)
    killer = threading.Thread(target=manager.kill_session, args=("s",))
    killer.start()
    try:
        deadline = time.monotonic()+2
        while hold.lease.state is SessionState.ACTIVE and time.monotonic() < deadline:
            time.sleep(.001)
        assert hold.lease.state is SessionState.CLOSE_DRAINING
        assert not acknowledged.is_set()
        hold.release()
        assert acknowledged.wait(2)
        deadline = time.monotonic()+2
        while hold.lease.state is not SessionState.STATE_DRAINED and time.monotonic() < deadline:
            time.sleep(.001)
        assert hold.lease.state is SessionState.STATE_DRAINED
        with pytest.raises(RuntimeError):
            manager.admit_request("s", 2, "new", time.monotonic()+10, uses_vmu_arena=False)
        assert arena.calls == []
    finally:
        hold.release()
        manager.discharge_terminal_obligation(hold)
        killer.join(2)
        manager.close()
    assert not killer.is_alive()
    assert hold.lease.state is SessionState.CLEANED
