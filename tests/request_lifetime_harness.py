"""Real-wiring harness for the opt-in request/session lifetime profile.

The acceptance contract in ``docs/REQUEST_LEASE_LIFETIME_DECISION_20260914.md``
§4 is explicit that controls which stub ``_close_session_resources_impl`` or run
with ``vmu=None`` cannot qualify arena lifetime.  This module supplies the other
half: an arena-tracking fake VMU plus a ``DjinnServer`` whose close coordinator,
QoS path and cleanup loop are the real implementations.  Only leaf I/O (the KV
manager, persistent-state store, activity tracker, tenant policy) and the model
call itself are replaced, and the model call is replaced by a deterministic CPU
barrier exactly as the contract allows.

The rule of thumb when extending this file: never fake the component whose
ordering the schedule is testing.

Known limit, stated because it cost real defects: every schedule here supplies
``_execute_model_impl``. That method is where the hold meets session selection,
KV binding, the publication guard and the restore task, so the rule above is
*not* met for it, and a fall-through that allocated a second anonymous session
per ordinary forward was invisible to this entire suite. Controls that need the
real method live in ``tests/test_request_lease_review_findings_v1.py``, which
drives it directly and fails a leaf lookup once the branch under test has run.
"""

from __future__ import annotations

import asyncio
import queue
import threading
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import djinn.server.server as server_module
import djinn.server.session_manager as lease_module


class ArenaUseAfterFree(RuntimeError):
    """A request touched session storage after its arena was reclaimed.

    This is the H1 incident's signature: execution continued roughly 648.5 s
    after the arena was freed and then published KV/activity and a success
    response.  Any schedule that raises this has reproduced the defect the whole
    package exists to prevent.
    """


@dataclass
class LifetimeTrace:
    """Ordered, thread-safe record of lifecycle linearization points.

    Both the lease monitor thread and the server event loop append here, so the
    lock is load-bearing rather than decorative.
    """

    events: List[tuple] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def record(self, op: str, session_id: str = "", **fields: Any) -> None:
        with self._lock:
            self.events.append((op, session_id, fields, time.monotonic()))

    def ops(self) -> List[str]:
        with self._lock:
            return [event[0] for event in self.events]

    def index(self, op: str) -> int:
        """Position of the first ``op``; -1 when it never happened."""
        ops = self.ops()
        return ops.index(op) if op in ops else -1

    def happened_before(self, first: str, second: str) -> bool:
        """True when both occurred and ``first`` strictly precedes ``second``."""
        left, right = self.index(first), self.index(second)
        return left >= 0 and right >= 0 and left < right

    def count(self, op: str) -> int:
        return self.ops().count(op)


@dataclass
class _Arena:
    session_id: str
    generation: int
    size_bytes: int
    freed: bool = False
    freed_by: Optional[int] = None


class ArenaVMU:
    """Fake VMU that tracks actual arena ownership and incarnation identity.

    It deliberately mirrors the two properties of ``UnifiedVMU`` that the close
    coordinator depends on: a session id maps to one arena whose reuse requires a
    real free, and a protected arena refuses release without the exact lease
    authority.  Everything else -- segments, slabs, CUDA streams -- is absent
    because no schedule here depends on it.
    """

    default_session_arena_bytes = 1 << 20

    def __init__(self, trace: Optional[LifetimeTrace] = None):
        self.trace = trace or LifetimeTrace()
        self.arenas: Dict[str, _Arena] = {}
        self._protected_session_data: Dict[str, object] = {}
        self._generation = 0
        self.lock = threading.Lock()

    # -- allocation -------------------------------------------------------
    def reserve_session_arena(self, session_id: str, size_bytes: int):
        with self.lock:
            live = self.arenas.get(session_id)
            if live is not None and not live.freed:
                # Same message shape as DataSegment, because SessionManager.close
                # documents this exact string as the leak symptom.
                raise RuntimeError(f"Session {session_id} already exists")
            self._generation += 1
            arena = _Arena(session_id, self._generation, size_bytes)
            self.arenas[session_id] = arena
        self.trace.record("arena_reserve", session_id, generation=arena.generation)
        return arena

    def protect_session_data(self, session_id: str, authority: object) -> None:
        with self.lock:
            self._protected_session_data[session_id] = authority
        self.trace.record("arena_protect", session_id, authority=id(authority))

    def free_session_data(self, session_id: str, stream=None, *, authority=None) -> bool:
        with self.lock:
            expected = self._protected_session_data.get(session_id)
            if expected is not None and authority is not expected:
                self.trace.record("arena_free_refused", session_id)
                raise RuntimeError(
                    "REQUEST_LIFETIME_ARENA_PROTECTED: exact cleanup authority required")
            arena = self.arenas.get(session_id)
            if arena is None:
                return False
            if arena.freed:
                # Double free is never benign here: the second caller believes it
                # reclaimed storage a third party may already have re-reserved.
                self.trace.record("arena_double_free", session_id,
                                  generation=arena.generation)
                raise RuntimeError(f"arena for {session_id} was already freed")
            arena.freed = True
            arena.freed_by = id(authority)
            if expected is not None:
                self._protected_session_data.pop(session_id, None)
        self.trace.record("arena_free", session_id, generation=arena.generation,
                          authority=id(authority))
        return True

    # -- use --------------------------------------------------------------
    def touch(self, session_id: str, who: str = "request"):
        """Simulate one session-storage access from executing work."""
        with self.lock:
            arena = self.arenas.get(session_id)
            if arena is None:
                raise ArenaUseAfterFree(f"{who} touched unreserved arena {session_id}")
            if arena.freed:
                self.trace.record("arena_use_after_free", session_id, who=who,
                                  generation=arena.generation)
                raise ArenaUseAfterFree(
                    f"{who} touched arena {session_id} generation "
                    f"{arena.generation} after it was freed")
            self.trace.record("arena_touch", session_id, who=who,
                              generation=arena.generation)
            return arena.generation

    def live_generations(self) -> Dict[str, int]:
        with self.lock:
            return {sid: arena.generation
                    for sid, arena in self.arenas.items() if not arena.freed}

    def get_metrics(self):  # pragma: no cover - only reached when metrics are on
        return SimpleNamespace(
            data_reserved_bytes=0, text_used_bytes=0, text_capacity_bytes=0,
            data_capacity_bytes=0, data_internal_waste_bytes=0,
            data_external_gap_bytes=0, stack_allocated_bytes=0,
            stack_capacity_bytes=0, stack_reset_count=0,
            active_sessions=len(self.live_generations()), models_loaded=0)


class FakeKvSessionManager:
    def __init__(self, trace: LifetimeTrace):
        self.trace = trace
        self.closed: List[str] = []

    async def close_session(self, session_id: str) -> int:
        self.trace.record("kv_close", session_id)
        self.closed.append(session_id)
        return 0

    async def cleanup_orphaned_resources(self) -> None:
        return None


class FakePersistentStateStore:
    _continuation_executor = None

    def __init__(self, trace: LifetimeTrace):
        self.trace = trace

    def release_session(self, session_id: str) -> int:
        self.trace.record("persistent_release", session_id)
        return 0


class FakeActivityTracker:
    def __init__(self, trace: LifetimeTrace):
        self.trace = trace

    def unregister_session(self, session_id: str) -> None:
        self.trace.record("activity_unregister", session_id)


class RecordingTenantPolicy:
    """Tenant policy that accounts reservations so leaks are observable.

    ``_run_with_qos`` reserves a VRAM estimate and releases it in its joined
    finalizer, and the V1 output path takes a second, independently retained
    charge.  Keeping a real running total is what lets a schedule assert there is
    no uncharged interval and no permanent leak.
    """

    def __init__(self, trace: LifetimeTrace, capacity_gb: float = 1024.0):
        self.trace = trace
        self.capacity_gb = capacity_gb
        self.reserved_gb: Dict[str, float] = {}
        self.refuse_next = False

    def usage(self, tenant_id: str = "default") -> float:
        return self.reserved_gb.get(tenant_id, 0.0)

    async def admit_and_reserve(self, tenant_id, amount_gb, live_free_vram_gb=None):
        if self.refuse_next:
            self.refuse_next = False
            return False, "injected tenant refusal"
        current = self.reserved_gb.get(tenant_id, 0.0)
        if current + amount_gb > self.capacity_gb:
            return False, "tenant capacity exhausted"
        self.reserved_gb[tenant_id] = current + amount_gb
        self.trace.record("tenant_reserve", tenant_id, amount_gb=amount_gb)
        return True, "ok"

    async def release_resources(self, tenant_id, amount_gb):
        self.reserved_gb[tenant_id] = max(
            0.0, self.reserved_gb.get(tenant_id, 0.0) - amount_gb)
        self.trace.record("tenant_release", tenant_id, amount_gb=amount_gb)

    async def get_current_usage(self, tenant_id):
        return {"vram_used_gb": self.reserved_gb.get(tenant_id, 0.0)}


@dataclass
class LifetimeHarness:
    """One wired worker: real manager, real server close path, fake leaf I/O."""

    trace: LifetimeTrace
    vmu: ArenaVMU
    manager: "lease_module.SessionManager"
    server: Any
    kv: FakeKvSessionManager
    store: FakePersistentStateStore
    tracker: FakeActivityTracker
    tenant: RecordingTenantPolicy

    def shutdown(self) -> None:
        """Tear down without a spurious cleanup timeout.

        Once the cleanup loop is stopped nothing can acknowledge a ticket, so a
        manager close that still had the callback registered would block for the
        whole cleanup budget and log a failure that is an artifact of teardown
        rather than anything the schedule proved.
        """
        self.manager.unregister_acknowledged_cleanup_callback(
            self.server._lease_cleanup_callback)
        self.manager.close(timeout=2.0)

    def expire(self, session_id: str) -> None:
        """Age the lease past its heartbeat timeout without touching the clock."""
        lease = self.manager.sessions[session_id]
        lease.last_heartbeat_monotonic = time.monotonic() - lease.timeout_secs - 1

    def kill_in_thread(self, session_id: str, **kwargs) -> threading.Thread:
        """Run one monitor-equivalent kill off the event loop, as production does."""
        thread = threading.Thread(
            target=self.manager.kill_session,
            args=(session_id,), kwargs=kwargs, daemon=True,
            name=f"kill-{session_id}")
        thread.start()
        return thread

    async def join_thread(self, thread: threading.Thread, timeout: float = 3.0) -> bool:
        """Join without blocking the loop.

        A plain ``Thread.join`` here would stall the event loop, and the cleanup
        loop that must acknowledge the kill runs *on* that loop -- so the join
        would deadlock against the very work it is waiting for.  That is the
        same shape as an inline model blocking the loop in production.
        """
        deadline = time.monotonic() + timeout
        while thread.is_alive() and time.monotonic() < deadline:
            await asyncio.sleep(0.005)
        return not thread.is_alive()

    async def wait_state(self, session_id: str, state, timeout: float = 2.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            lease = self.manager.sessions.get(session_id)
            if lease is not None and lease.state == state:
                return True
            await asyncio.sleep(0.005)
        return False

    async def start_cleanup_loop(self) -> None:
        self.server._lease_cleanup_task = asyncio.create_task(
            self.server._lease_cleanup_loop())

    async def stop_cleanup_loop(self) -> None:
        task = getattr(self.server, "_lease_cleanup_task", None)
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            self.server._lease_cleanup_task = None


def build_harness(monkeypatch, *, heartbeat_timeout_secs: float = 10.0,
                  monitor_interval_secs: float = 60.0,
                  retention_seconds: float = 0.05) -> LifetimeHarness:
    """Wire one worker whose lifecycle components are the real implementations."""
    monkeypatch.setenv("DJINN_REQUEST_LIFETIME_V1", "1")
    # The 120 s production cleanup budget is correct for a real worker and
    # useless in a control: a schedule that deadlocks should say so in seconds.
    monkeypatch.setenv("DJINN_REQUEST_CLEANUP_TIMEOUT_SECONDS", "3")
    monkeypatch.setenv("DJINN_REQUEST_SHUTDOWN_TIMEOUT_SECONDS", "3")
    monkeypatch.setattr(lease_module, "get_memory_metrics", lambda: None)

    trace = LifetimeTrace()
    vmu = ArenaVMU(trace)
    manager = lease_module.SessionManager(
        vmu=vmu, heartbeat_timeout_secs=heartbeat_timeout_secs,
        monitor_interval_secs=monitor_interval_secs)
    # SessionManager._record forwards every linearization point it already
    # instruments (admit/started/release/kill/epoch) to this recorder.
    manager.history = trace
    monkeypatch.setattr(server_module, "get_session_manager", lambda: manager)

    kv = FakeKvSessionManager(trace)
    store = FakePersistentStateStore(trace)
    tracker = FakeActivityTracker(trace)
    tenant = RecordingTenantPolicy(trace)

    import djinn.server.multi_tenant.kv_session_manager as kv_module
    import djinn.server.persistent_state_store as store_module
    import djinn.server.semantic_idle_detector as idle_module
    monkeypatch.setattr(kv_module, "get_kv_session_manager", lambda: kv)
    monkeypatch.setattr(kv_module, "_global_kv_session_manager", kv)
    monkeypatch.setattr(server_module, "get_kv_session_manager", lambda: kv,
                        raising=False)
    monkeypatch.setattr(store_module, "get_persistent_state_store", lambda: store)
    monkeypatch.setattr(store_module, "_store", store)
    monkeypatch.setattr(idle_module, "get_activity_tracker", lambda: tracker)
    monkeypatch.setattr(idle_module, "_global_activity_tracker", tracker)

    server = server_module.DjinnServer.__new__(server_module.DjinnServer)
    server.node_id = "harness-worker"
    server._task_lock = asyncio.Lock()
    server._pending_tasks = {}
    server._task_results = {}
    server._execution_tombstones = {}
    server._v1_requests = {}
    server._v1_output_charges = {}
    server.execution_result_retention_seconds = retention_seconds
    server.tenant_resource_policy = tenant
    # A real QoS class is required even without a scheduler: _run_with_qos
    # publishes ``qos_class.value`` on the inline route too.
    from djinn.server.qos import QoSClass

    server.qos_scheduler = None
    server._default_qos_class = QoSClass.INTERACTIVE
    server._classify_qos = lambda request: QoSClass.INTERACTIVE
    server._estimate_vram_usage = lambda fingerprint, inputs: 0.01
    server._lease_cleanup_queue = queue.SimpleQueue()
    server._lease_cleanup_callback = server._lease_cleanup_queue.put
    server._lease_cleanup_task = None
    server.is_running = True
    manager.register_acknowledged_cleanup_callback(server._lease_cleanup_callback)

    return LifetimeHarness(trace=trace, vmu=vmu, manager=manager, server=server,
                           kv=kv, store=store, tracker=tracker, tenant=tenant)


def enable_real_scheduler(harness: LifetimeHarness, max_concurrent: int = 1) -> None:
    """Swap in the actual BasicQosScheduler, which owns child/slot joining."""
    from djinn.server.qos import BasicQosScheduler, QoSClass

    harness.server.qos_scheduler = BasicQosScheduler(max_concurrent)
    harness.server._default_qos_class = QoSClass.INTERACTIVE
    harness.server._classify_qos = lambda request: QoSClass.INTERACTIVE


def barrier_body(harness: LifetimeHarness, *, entered: asyncio.Event,
                 release: asyncio.Event, session_id: str,
                 result: Any = "ok", touch_after_release: bool = True):
    """Deterministic stand-in for ``_execute_model_impl``.

    It grants STARTED through the real hold, announces entry, blocks on an
    explicit release, and then touches the arena.  The trailing touch is the
    point of the whole harness: if the coordinator reclaimed storage while this
    request was still owned, the touch raises ``ArenaUseAfterFree``.
    """

    async def body(request: Dict) -> Dict:
        hold = request.get("_v1_hold")
        if hold is not None:
            hold.grant_started()
        harness.vmu.touch(session_id, who="model_entry")
        entered.set()
        await release.wait()
        if touch_after_release:
            harness.vmu.touch(session_id, who="model_publish")
        return {"status": "success", "result": result}

    return body
