"""Physical-HBM preflight for serialized GPU operations.

Callers must hold ``gpu_execution_guard`` when sharing the worker. This check
does not allocate a reservation or predict arbitrary future model workspace.
Exact copy sizes and historical forward high-waters are distinct evidence.
Under pressure only, return unused allocator blocks to the driver and recheck
actual free bytes; reserved-minus-allocated is not guaranteed reusable capacity.
"""

from __future__ import annotations

import collections
import contextlib
import contextvars
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, Iterator, Optional

import torch


MIB = 1024**2


class GpuReservationRejected(RuntimeError):
    """The operation was refused before allocation because HBM was insufficient."""

    code = "RESOURCE_EXHAUSTED"

    def __init__(
        self,
        *,
        phase: str,
        required_bytes: int,
        free_bytes: int,
        safety_margin_bytes: int,
        reason: str = "physical_hbm_reservation",
    ) -> None:
        self.phase = phase
        self.required_bytes = int(required_bytes)
        self.free_bytes = int(free_bytes)
        self.safety_margin_bytes = int(safety_margin_bytes)
        self.reason = reason
        super().__init__(
            f"RESOURCE_EXHAUSTED: {phase} requires {self.required_bytes} bytes "
            f"plus {self.safety_margin_bytes} safety bytes, but only "
            f"{self.free_bytes} GPU bytes are free"
        )

    def response(self) -> Dict[str, object]:
        return {
            "status": "error",
            "code": self.code,
            "reason": self.reason,
            "message": str(self),
            "metrics": {
                "required_bytes": self.required_bytes,
                "free_bytes": self.free_bytes,
                "safety_margin_bytes": self.safety_margin_bytes,
                "phase": self.phase,
            },
        }


class GpuQueueRejected(GpuReservationRejected):
    """The serialized GPU execution queue could not meet its deadline."""

    def __init__(self, *, phase: str, deadline_seconds: float, waited_seconds: float):
        self.phase = phase
        self.deadline_seconds = float(deadline_seconds)
        self.waited_seconds = float(waited_seconds)
        self.required_bytes = 0
        self.free_bytes = 0
        self.safety_margin_bytes = 0
        self.reason = "gpu_queue_deadline"
        RuntimeError.__init__(
            self,
            f"RESOURCE_EXHAUSTED: {phase} waited {self.waited_seconds:.6f}s "
            f"for the GPU execution queue (deadline {self.deadline_seconds:.6f}s)",
        )

    def response(self) -> Dict[str, object]:
        return {
            "status": "error",
            "code": self.code,
            "reason": self.reason,
            "message": str(self),
            "metrics": {
                "phase": self.phase,
                "queue_wait_seconds": self.waited_seconds,
                "queue_deadline_seconds": self.deadline_seconds,
            },
        }


@dataclass(frozen=True)
class ReservationSample:
    phase: str
    required_bytes: int
    free_bytes: int
    safety_margin_bytes: int


class GpuReservationController:
    """Preflight ledger, not a proof that every admitted forward fits.

    ``reservation`` must be entered while the caller holds the process-wide GPU
    guard. This excludes cooperating worker operations, not external processes
    or direct callers that bypass the guard. Unknown shapes and workspace can
    still fail during execution; an observed high-water is not an upper bound.
    """

    def __init__(self, safety_margin_bytes: Optional[int] = None) -> None:
        if safety_margin_bytes is None:
            safety_margin_bytes = int(
                os.environ.get(
                    "DJINN_HBM_SAFETY_MARGIN_BYTES",
                    int(2.5 * 1024**3),
                )
            )
        self.safety_margin_bytes = max(0, int(safety_margin_bytes))
        # Bumped whenever state read by step-admission planning changes
        # (workspace estimates, floors, session shapes and turn history), so a
        # plan computed before the GPU guard can be reused under it only if
        # nothing it read has changed since.
        self._plan_version = 0
        default_workspace = int(
            os.environ.get("DJINN_DEFAULT_FORWARD_WORKSPACE_BYTES", 768 * MIB)
        )
        self._workspace_highwater: Dict[str, int] = {
            "prefill": default_workspace,
            "decode": default_workspace,
            "unknown": default_workspace,
        }
        # Shape-bucketed peak: (phase, token bucket, context bucket) -> high-water
        # of the full measured forward peak. The peak includes KV and can overlap
        # the separate KV estimate; retaining both is deliberately conservative.
        self._bucketed: Dict[tuple, int] = {}
        # Sessions whose KV is on the device: session -> (last prefill tokens,
        # context tokens). Persistent admissions keep room for the largest
        # next-step workspace among them (steps are serialized by the guard).
        self._resident_sessions: Dict[str, tuple] = {}
        # Preserve learned request shape across a park without treating that
        # parked session as a device resident.  Close forgets both entries.
        self._session_shapes: Dict[str, tuple] = {}
        self._session_next_kv: Dict[str, int] = {}
        # Forward output may remain live while its KV publication awaits. Keep
        # its headroom visible without committing the session's shape early.
        self._pending_steps: Dict[object, tuple] = {}
        # Next-turn forecast: lengths (tokens) of completed continuation turns
        # (context growth between consecutive prefills, excluding the first
        # turn), and the context at which the current turn started. Updated
        # only when a step commits.
        self._turn_history: Dict[str, list] = {}
        self._turn_start: Dict[str, int] = {}
        # Geometry floors for unseen step shapes, keyed by model; the maximum
        # over registered models is used (conservative for multi-model workers).
        self._workspace_floors: Dict[str, object] = {}
        # Admission ledger: guaranteed residents -> reserved cost of their next
        # turn, (transient, persistent growth). Invariant kept by every
        # acquisition: free - margin >= max transient + sum of growth.
        # Each entry: (T, G, kv_transient, turn_tokens): the turn's transient and
        # growth, plus its KV-only transient and token size (consumption is
        # judged on these, not on a workspace estimate that may have drifted).
        self._guaranteed: Dict[str, tuple] = {}
        self._session_next_growth: Dict[str, int] = {}
        self._session_next_steps: Dict[str, int] = {}
        self._last_prefill: Dict[str, int] = {}
        # Re-reservations are queued (commit happens outside the GPU guard) and
        # settled at the start of the next guarded reservation, when no other
        # step is in flight.
        self._rereserve: Dict[str, int] = {}
        self._lock = threading.Lock()
        self._telemetry_local = threading.local()
        self._admitted = 0
        self._rejected = 0
        self._active = 0
        self._max_active = 0
        self._last_sample: Optional[ReservationSample] = None
        self._peak_allocated_bytes = 0
        self._peak_reserved_bytes = 0
        self._minimum_free_bytes: Optional[int] = None
        self._telemetry_errors = 0
        self._interval_peak_allocated_bytes = 0
        self._interval_peak_reserved_bytes = 0
        self._interval_minimum_free_bytes: Optional[int] = None
        self._interval_telemetry_errors = 0
        self._interval_admitted = 0
        self._interval_rejected = 0
        self._cache_reclaim_attempts = 0
        self._cache_reclaim_errors = 0
        self._cache_reclaim_skipped = 0
        # Why recent admissions were refused (bounded; observability only).
        self._refusal_log = collections.deque(maxlen=200)
        # Free bytes recent admissions needed (idle parking's target; read only).
        self._demand_log = collections.deque(maxlen=64)

    @staticmethod
    def normalize_phase(phase: Optional[str]) -> str:
        value = (phase or "unknown").lower()
        if value in {"prefill", "llm_prefill"}:
            return "prefill"
        if value == "probe":
            # Step 4c probes learn their own workspace: a short hooked step on a
            # long context must neither inherit nor raise a prefill's peak.
            return "probe"
        if value in {"decode", "llm_decode", "restore", "compute"}:
            return "decode" if value != "restore" else "restore"
        return "unknown"

    def plan_version(self) -> int:
        with self._lock:
            return self._plan_version

    def has_stateful_commitments(self) -> bool:
        """Whether speculative private allocations could consume a stateful turn's capacity."""
        with self._lock:
            return bool(self._resident_sessions or self._guaranteed or self._pending_steps or self._rereserve)

    def workspace_bytes(self, phase: Optional[str]) -> int:
        key = self.normalize_phase(phase)
        with self._lock:
            return self._workspace_highwater.get(
                key, self._workspace_highwater["unknown"]
            )

    @staticmethod
    def _bucket(value) -> int:
        value = max(1, int(value or 1))
        return 1 << (value - 1).bit_length()

    def register_workspace_floor(self, name: str, floor) -> None:
        """Register ``floor(tokens, context) -> bytes or None`` for a model."""
        with self._lock:
            if self._workspace_floors.get(str(name)) is floor:
                return
            self._workspace_floors[str(name)] = floor
            self._plan_version += 1

    def workspace_floor(self, tokens: Optional[int], context: Optional[int]) -> Optional[int]:
        """Largest registered geometry floor for this shape, or None if none applies."""
        if tokens is None:
            return None
        with self._lock:
            floors = list(self._workspace_floors.values())
        values = []
        for floor in floors:
            try:
                value = floor(int(tokens), int(context or 0))
            except Exception:
                value = None
            if value is not None:
                values.append(int(value))
        return max(values) if values else None

    def workspace_estimate(self, phase: Optional[str], tokens: Optional[int] = None,
                           context: Optional[int] = None) -> int:
        """Transient workspace for a step of this shape (bytes).

        The exact observed bucket, else the tightest observed bucket that
        dominates this shape (larger or equal in both dimensions), each raised
        to the geometry floor when one applies. With no such observation: the
        geometry floor if one applies, else the phase-wide high-water. The
        high-water of smaller shapes is not a bound for a larger shape (eager
        attention grows with tokens x context), and it grossly over-reserves a
        small step on a long context; the floor scales with the shape.
        """
        key = self.normalize_phase(phase)
        if tokens is None:
            return self.workspace_bytes(phase)
        floor = self.workspace_floor(tokens, context)
        tb, cb = self._bucket(tokens), self._bucket(context)
        with self._lock:
            exact = self._bucketed.get((key, tb, cb))
            if exact is not None:
                return max(exact, floor or 0)
            dominating = [v for (k, t, c), v in self._bucketed.items()
                          if k == key and t >= tb and c >= cb]
            if dominating:
                return max(min(dominating), floor or 0)
            if floor is not None:
                return floor
            return self._workspace_highwater.get(key, self._workspace_highwater["unknown"])

    def observe_workspace_shape(self, phase: Optional[str], tokens: int, context: int,
                                transient_bytes: Optional[int]) -> None:
        key = self.normalize_phase(phase)
        if key == "restore" or transient_bytes is None:
            return
        measured = max(0, int(transient_bytes))
        bucket = (key, self._bucket(tokens), self._bucket(context))
        with self._lock:
            if measured > self._bucketed.get(bucket, -1):
                self._bucketed[bucket] = measured
                self._plan_version += 1
            if measured > self._workspace_highwater.get(key, 0):
                self._workspace_highwater[key] = measured
                self._plan_version += 1

    def note_session_step(self, session_id: Optional[str], phase: Optional[str],
                          tokens: int, context: int, next_kv_bytes: int = 0) -> None:
        """The session's KV is on the device after a step of this shape."""
        if not session_id:
            return
        with self._lock:
            self._plan_version += 1
            last_prefill = self._session_shapes.get(session_id, (1, 0))[0]
            if self.normalize_phase(phase) == "prefill":
                last_prefill = max(1, int(tokens))
            shape = (last_prefill, int(context))
            self._session_shapes[session_id] = shape
            self._resident_sessions[session_id] = shape
            self._session_next_kv[session_id] = max(0, int(next_kv_bytes))
            self._session_next_growth[session_id] = max(0, int(next_kv_bytes))
            if self.normalize_phase(phase) == 'prefill':
                self._last_prefill[session_id] = max(1, int(tokens))
            self._rereserve[session_id] = 0

    def next_prefill_tokens(self, session_id: Optional[str], phase: Optional[str],
                            tokens: int) -> int:
        """Forecast a repeat of the last observed prefill, not an upper bound."""
        if self.normalize_phase(phase) == 'prefill' and tokens > 0:
            return int(tokens)
        with self._lock:
            return self._session_shapes.get(session_id, (1, 0))[0]

    TURN_WINDOW = 8

    def _turn_sample(self, session_id, phase, context) -> Optional[int]:
        """Length of the turn that a prefill at ``context`` completes (caller holds lock)."""
        if self.normalize_phase(phase) != 'prefill' or not context:
            return None
        start = self._turn_start.get(session_id)
        if start is None or start <= 0 or context <= start:
            return None                      # the first turn is not a continuation turn
        return int(context) - int(start)

    def next_turn_tokens(self, session_id: Optional[str], phase: Optional[str],
                         tokens: int, context: int) -> int:
        """Forecast the tokens a session's next turn adds (prefill delta + decodes).

        The maximum over the last TURN_WINDOW completed continuation turns,
        including the turn this step completes, floored by
        DJINN_NEXT_TURN_TOKENS_DEFAULT when the deployment declares one. With
        no continuation history: the declared size, else a repeat of the last
        prefill (the conservative previous behaviour). A
        forecast is not a bound: a larger turn is admitted or refused by its
        own per-step check, never assumed to fit.
        """
        with self._lock:
            window = list(self._turn_history.get(session_id, ()))
            sample = self._turn_sample(session_id, phase, context)
            last_prefill = self._last_prefill.get(session_id, 1)
        if sample is not None:
            window = (window + [sample])[-self.TURN_WINDOW:]
        declared = None
        try:
            declared = max(1, int(os.environ.get('DJINN_NEXT_TURN_TOKENS_DEFAULT', '')))
        except ValueError:
            pass
        if window:
            # A declared turn size is a deployment promise: it floors the
            # observed forecast, so a turn within it stays within reservation.
            return max(max(window), declared or 0)
        if declared:
            return declared
        if self.normalize_phase(phase) == 'prefill' and tokens > 0:
            return int(tokens)
        return int(last_prefill)

    def _record_turn(self, session_id, phase, context) -> None:
        """Commit-time update of the turn history (caller holds lock)."""
        if self.normalize_phase(phase) != 'prefill':
            return
        sample = self._turn_sample(session_id, phase, context)
        if sample is not None:
            history = self._turn_history.setdefault(session_id, [])
            history.append(sample)
            del history[:-self.TURN_WINDOW]
        self._turn_start[session_id] = int(context)

    def begin_session_step(self, session_id: str, phase: Optional[str], tokens: int,
                           context: int, next_kv_bytes: int = 0,
                           next_tokens: Optional[int] = None, step_context: Optional[int] = None,
                           next_growth_bytes: Optional[int] = None, device: int = 0,
                           generation_steps: int = 1):
        """Account for live, uncommitted output without changing session state.

        ``context`` is the KV length after the step; ``step_context`` the length
        before it (the turn boundary a prefill marks). ``next_tokens`` is the
        forecast size of the session's next turn; the shape kept for headroom
        is (next_tokens, context). Without it, the last prefill is repeated.
        """
        token = object()
        with self._lock:
            last_prefill = self._session_shapes.get(session_id, (1, 0))[0]
            if self.normalize_phase(phase) == 'prefill':
                last_prefill = max(1, int(tokens))
            forecast = max(1, int(next_tokens)) if next_tokens is not None else last_prefill
            growth = (max(0, int(next_growth_bytes)) if next_growth_bytes is not None
                      else max(0, int(next_kv_bytes)))
            self._pending_steps[token] = (session_id, (forecast, int(context)),
                                          max(0, int(next_kv_bytes)),
                                          (phase, step_context), growth, device,
                                          max(1, int(generation_steps)), int(tokens))
        return token

    def commit_session_step(self, token) -> bool:
        with self._lock:
            pending = self._pending_steps.pop(token, None)
            if pending is None:
                return False
            session_id, shape, next_kv = pending[:3]
            self._plan_version += 1
            self._session_shapes[session_id] = shape
            self._resident_sessions[session_id] = shape
            self._session_next_kv[session_id] = next_kv
            growth, device = (pending[4], pending[5]) if len(pending) > 5 else (next_kv, 0)
            self._session_next_growth[session_id] = growth
            if len(pending) > 7:
                self._session_next_steps[session_id] = pending[6]
            if len(pending) > 3:
                phase, step_context = pending[3]
                if self.normalize_phase(phase) == 'prefill' and len(pending) > 7:
                    self._last_prefill[session_id] = max(1, pending[7])
                if step_context is not None:
                    self._record_turn(session_id, phase, step_context)
            # Re-reserve against the post-step state at the next guarded entry.
            self._rereserve[session_id] = device
        return True

    def abort_session_step(self, token) -> None:
        with self._lock:
            pending = self._pending_steps.pop(token, None)
        if pending is not None:
            self.drop_if_not_resident(pending[0])

    def drop_if_not_resident(self, session_id: Optional[str]) -> None:
        """Remove a guarantee whose session never became resident (no commit)."""
        if session_id:
            with self._lock:
                if session_id not in self._resident_sessions:
                    self._guaranteed.pop(session_id, None)
                    self._rereserve.pop(session_id, None)

    def record_restored_kv_profile(self, session_id, growth):
        """Replace the parked split forecast when ordinary dense KV is published."""
        with self._lock:
            self._session_next_kv[session_id] = growth.peak
            self._session_next_growth[session_id] = growth.persistent

    def note_session_resident(self, session_id: str, context: int, device: int = 0) -> None:
        with self._lock:
            self._plan_version += 1
            last_prefill = self._session_shapes.get(session_id, (1, 0))[0]
            shape = (last_prefill, int(context))
            self._session_shapes[session_id] = shape
            self._resident_sessions[session_id] = shape
            if session_id not in self._guaranteed:
                self._rereserve[session_id] = device

    def session_released(self, session_id: Optional[str]) -> None:
        """The session's KV left the device; retain shape while parked."""
        if session_id:
            with self._lock:
                self._resident_sessions.pop(session_id, None)
                self._guaranteed.pop(session_id, None)
                self._rereserve.pop(session_id, None)
                self._pending_steps = {t: s for t, s in self._pending_steps.items()
                                       if s[0] != session_id}
                # Freed memory may let residents that lost their guarantee re-acquire.
                for sid in self._resident_sessions:
                    if sid not in self._guaranteed:
                        self._rereserve.setdefault(sid, 0)
            from .memory_wait import notify_memory_released
            notify_memory_released()

    def session_closed(self, session_id: Optional[str]) -> None:
        """Forget both residency and shape for a retired session."""
        if session_id:
            with self._lock:
                self._plan_version += 1
                self._resident_sessions.pop(session_id, None)
                self._session_shapes.pop(session_id, None)
                self._session_next_kv.pop(session_id, None)
                self._session_next_growth.pop(session_id, None)
                self._session_next_steps.pop(session_id, None)
                self._last_prefill.pop(session_id, None)
                self._rereserve.pop(session_id, None)
                self._guaranteed.pop(session_id, None)
                self._turn_history.pop(session_id, None)
                self._turn_start.pop(session_id, None)
                self._pending_steps = {t: s for t, s in self._pending_steps.items()
                                       if s[0] != session_id}
            from .memory_wait import notify_memory_released
            notify_memory_released()

    def _shape_turn_workspace(self, prefill: int, context: int, next_kv: int) -> int:
        return next_kv + max(self.workspace_estimate("decode", 1, context),
                             self.workspace_estimate("prefill", prefill, context))

    def turn_workspace(self, session_id: Optional[str], context: Optional[int] = None) -> int:
        """Largest transient this session's next step may need."""
        with self._lock:
            last_prefill, ctx = self._session_shapes.get(session_id, (1, context or 0))
            next_kv = self._session_next_kv.get(session_id, 0)
        ctx = ctx if context is None else context
        return self._shape_turn_workspace(last_prefill, ctx, next_kv)

    def max_active_turn_workspace(self, exclude: Optional[str] = None) -> int:
        with self._lock:
            sessions = [(shape, self._session_next_kv.get(sid, 0))
                        for sid, shape in self._resident_sessions.items() if sid != exclude]
            sessions.extend((item[1], item[2]) for item in self._pending_steps.values()
                            if item[0] != exclude)
        return max((self._shape_turn_workspace(prefill, ctx, kv)
                    for (prefill, ctx), kv in sessions), default=0)

    def turn_reservation(self, session_id: Optional[str], context: Optional[int] = None) -> tuple:
        """(T, G, kv_transient, turn_tokens) of this session's forecast next turn.

        T: the turn's workspace plus any copy kept beside its source (next-turn
        KV peak minus net growth); G: the net growth. The next-turn KV profile
        was replayed with the session's generation steps by the server.
        """
        with self._lock:
            forecast, ctx = self._session_shapes.get(session_id, (1, context or 0))
            peak = self._session_next_kv.get(session_id, 0)
            growth = self._session_next_growth.get(session_id, peak)
            steps = self._session_next_steps.get(session_id, 1)
        ctx = ctx if context is None else context
        workspace = max(self.workspace_estimate("decode", 1, ctx),
                        self.workspace_estimate("prefill", forecast, ctx))
        kv_transient = max(0, peak - growth)
        # Tokens a turn of this forecast appends: its prompt plus generation forwards.
        return (workspace + kv_transient, max(0, growth), kv_transient,
                int(forecast) + max(1, int(steps)) - 1)

    def turn_cost(self, session_id: Optional[str], context: Optional[int] = None) -> tuple:
        """(transient, persistent) cost of this session's forecast next turn."""
        return self.turn_reservation(session_id, context)[:2]

    def _ledger(self, exclude: Optional[str] = None) -> tuple:
        """(max transient, sum of growth) over guaranteed residents except one."""
        with self._lock:
            costs = [cost for sid, cost in self._guaranteed.items() if sid != exclude]
        return (max((c[0] for c in costs), default=0), sum(c[1] for c in costs))

    def _post_growth_headroom(self, session_id, next_turn):
        max_t, sum_g = self._ledger(exclude=session_id)
        if next_turn is None:
            return max_t + sum_g
        transient, growth = (max(0, int(v)) for v in next_turn[:2])
        return max(max_t, transient) + sum_g + growth

    def preview_restore(self, session_id, destination, context, *, next_turn=None):
        """Read the current ledger without settling, granting or recording demand."""
        turn = next_turn if next_turn is not None else self.turn_reservation(session_id, context)
        own = self.guaranteed(session_id)
        headroom = (0 if own is not None and destination <= own[1] else
                    self._post_growth_headroom(session_id, turn))
        return dict(destination_bytes=destination, next_turn=turn, headroom_bytes=headroom,
                    margin_bytes=self.safety_margin_bytes,
                    demand_bytes=destination + headroom + self.safety_margin_bytes)

    def can_retain_idle(self, device, preparation_bytes):
        """An idle placement hint. Keeping a resident image earns no release credit."""
        free = self._free_bytes(device, reclaim=False)
        if free is None:
            return False
        transient, growth = self._ledger()
        needed = self.safety_margin_bytes + transient + growth + preparation_bytes
        if free >= needed:
            return True
        # Keeping existing storage allocates nothing. Whole inactive allocator
        # blocks can serve later work. Do not count live, awaiting-free or split
        # bytes. The physical admission path still checks actual driver headroom.
        try:
            stats = torch.cuda.memory_stats(device)
            reusable = (stats["reserved_bytes.all.current"] - stats["active_bytes.all.current"]
                        - stats["inactive_split_bytes.all.current"])
        except (KeyError, RuntimeError):
            return False
        return free + max(0, reusable) >= needed

    def settle_reservations(self) -> None:
        """Renew resident turns at a quiescent entry under the GPU guard."""
        with self._lock:
            # A nested allocation can hold the guard while another operation's
            # temporaries are live, including the suspended prefill during a loan.
            # Leave renewals queued until that outer CUDA reservation has exited.
            if self._active:
                return
            queued, self._rereserve = self._rereserve, {}
        for sid, device in queued.items():
            self.reserve_next_turn(sid, device=device)

    def guaranteed(self, session_id: Optional[str]) -> Optional[tuple]:
        with self._lock:
            return self._guaranteed.get(session_id)

    def _free_bytes(self, device: int, reclaim: bool) -> Optional[int]:
        if not torch.cuda.is_available():
            return None
        try:
            if reclaim:
                with torch.cuda.device(device):
                    torch.cuda.empty_cache()
            return int(torch.cuda.mem_get_info(device)[0])
        except Exception:
            return None

    def reserve_next_turn(self, session_id: Optional[str], device: int = 0) -> bool:
        """Acquire a guarantee for the session's next turn if the invariant allows.

        Never refuses anything: a session that cannot be guaranteed simply
        leaves the guaranteed set, and its next step is admitted as an
        ordinary acquisition (typed refusal if it does not fit).
        """
        if not session_id:
            return False
        with self._lock:
            resident = session_id in self._resident_sessions
        if not resident:
            return False
        reservation = self.turn_reservation(session_id)
        transient, growth = reservation[:2]
        max_t, sum_g = self._ledger(exclude=session_id)
        need = max(max_t, transient) + sum_g + growth + self.safety_margin_bytes
        free = self._free_bytes(device, reclaim=False)
        ok = free is None or free >= need
        with self._lock:
            if ok and session_id in self._resident_sessions:
                self._guaranteed[session_id] = reservation
            else:
                self._guaranteed.pop(session_id, None)
        return ok

    def observe_workspace(self, phase: Optional[str], measured_bytes: int) -> None:
        key = self.normalize_phase(phase)
        measured = max(0, int(measured_bytes))
        if key == "restore":
            return
        with self._lock:
            current = self._workspace_highwater.get(
                key, self._workspace_highwater["unknown"]
            )
            if measured > current:
                self._workspace_highwater[key] = measured
                self._plan_version += 1

    @contextmanager
    def reservation(
        self,
        *,
        phase: str,
        required_bytes: Optional[int] = None,
        device: int = 0,
        persistent_bytes: int = 0,
        session_id: Optional[str] = None,
        own_turn_workspace: int = 0,
        next_context: Optional[int] = None,
        next_turn: Optional[tuple] = None,
        require_next: bool = False,
        step_shape: Optional[tuple] = None,
        durable_bytes: int = 0,
        restore_trace: Optional[dict] = None,
        borrowed_read: bool = False,
    ) -> Iterator[ReservationSample]:
        """Admit an operation needing ``required_bytes`` transient plus
        ``persistent_bytes`` that stay allocated afterwards (a restore, KV growth).

        Admission ledger (banker-style). Guaranteed residents hold a reservation
        (transient T, growth G) for their next turn, and every acquisition keeps
        free - margin >= max T + sum G over them.
        * A guaranteed session's step within its reservation is a consumption:
          only its own physical fit is checked (the invariant already covers
          it and keeps the others' guarantees).
        * Any other step must fit; if it grows persistently, it must also keep
          the invariant for the others after that growth.
        * With ``require_next`` (a new session or a restore), the session's own
          ``next_turn`` (T, G) must also fit the invariant; on success the
          session becomes guaranteed.
        ``own_turn_workspace`` (legacy) is read as a next turn of (value, 0)
        with ``require_next``. Estimates are empirical: they cannot guarantee
        progress for unobserved shapes, other allocators or external workloads.
        """
        if required_bytes is None:
            required_bytes = self.workspace_bytes(phase)
        persistent = max(0, int(persistent_bytes))
        # Durable growth (activation captures): stays allocated, is never part
        # of a session's next-turn guarantee and never consumes one; it must
        # leave EVERY guaranteed session covered, the requester's own included.
        durable = max(0, int(durable_bytes))
        transient = max(0, int(required_bytes))
        required = transient + persistent + durable
        if next_turn is None and own_turn_workspace:
            next_turn, require_next = (int(own_turn_workspace), 0), True
        if borrowed_read:
            if persistent or durable or require_next:
                raise ValueError("a borrowed read cannot publish or reserve durable state")
        else:
            self.settle_reservations()
        own = self.guaranteed(session_id) if session_id else None
        if own is not None and step_shape is not None and len(own) >= 4:
            # Judge consumption on the KV profile and size the reservation was
            # made for; workspace drift is covered by the physical fit check.
            kv_transient, tokens = step_shape
            consume = (persistent <= own[1] and int(kv_transient) <= own[2]
                       and int(tokens) <= own[3])
        else:
            consume = own is not None and transient <= own[0] and persistent <= own[1]
        need_after = None                    # bytes that must remain after the growth
        if not consume and (persistent or (require_next and next_turn is not None)):
            # A step without persistent growth leaves the post-step state as it
            # was (steps are serialized), so it only has to fit physically.
            need_after = self._post_growth_headroom(session_id, next_turn if require_next else None)

        acquired = False
        if require_next and next_turn is not None and session_id and not consume:
            with self._lock:
                acquired = session_id not in self._guaranteed

        def guarantee():
            if acquired:
                values = [max(0, int(v)) for v in next_turn]
                if len(values) < 4:            # legacy (T, G): no KV/size breakdown
                    values = values[:2] + [values[0], 1 << 62]
                with self._lock:
                    self._guaranteed[session_id] = tuple(values)

        need_all = None
        if durable:
            all_t, all_g = self._ledger()
            need_all = all_t + all_g
        # The free bytes this admission needs (the bound insufficient() checks).
        # Logged only once admitted (a refused or impossible request must not pin
        # idle parking's target); it changes no decision here.
        required_free = max(required, persistent + durable + max(need_after or 0, need_all or 0))
        demand = required_free + self.safety_margin_bytes

        if not torch.cuda.is_available():
            sample = ReservationSample(phase, required, 0, 0)
            self._demand_log.append(demand)
            guarantee()
            try:
                yield sample
            except BaseException:
                if acquired:
                    with self._lock:
                        self._guaranteed.pop(session_id, None)
                raise
            return

        free_bytes, _ = torch.cuda.mem_get_info(device)
        if restore_trace is not None:
            restore_trace.update(destination_bytes=persistent, next_turn=next_turn,
                                 consumes_grant=consume, step_shape=step_shape,
                                 current_workspace_bytes=transient,
                                 headroom_bytes=need_after, margin_bytes=self.safety_margin_bytes,
                                 demand_bytes=demand, free_before=int(free_bytes),
                                 shortfall_bytes=max(0, demand - int(free_bytes)), flush_ms=0.,
                                 driver_bytes_returned=0)
            restore_trace["reserved_before"] = torch.cuda.memory_reserved(device)
            restore_trace["allocated_before"] = torch.cuda.memory_allocated(device)
            restore_trace["cached_before"] = restore_trace["reserved_before"] - restore_trace["allocated_before"]

        def insufficient(free):
            return int(free) < demand

        def flush_could_help(free):
            # A flush returns at most the allocator's cached-but-unused bytes.
            # Used only as an upper bound to skip a flush that cannot make the
            # request fit (it synchronizes the device and drops the cached
            # forward workspace before a certain refusal); admission itself
            # still counts observed driver bytes only. Unobservable -> flush.
            try:
                if not torch.cuda.is_initialized():
                    return True
                cached = int(torch.cuda.memory_reserved(device)) - int(torch.cuda.memory_allocated(device))
            except Exception:
                return True
            return not insufficient(int(free) + max(0, cached))

        refusal = None
        if insufficient(free_bytes):
            # Built only on the refusal path: the admitted fast path is unchanged.
            refusal = {"phase": phase, "required": int(required), "persistent": int(persistent),
                       "durable": int(durable), "need_after": need_after, "need_all": need_all,
                       "free_before": int(free_bytes), "cached_before": None, "flushed": False}
            try:
                refusal["cached_before"] = (int(torch.cuda.memory_reserved(device))
                                            - int(torch.cuda.memory_allocated(device)))
            except Exception:
                pass
        if insufficient(free_bytes) and not flush_could_help(free_bytes):
            # Still one reclaim attempt per short admission (evaluation audits
            # count attempts per refusal); the skipped subset is counted apart.
            with self._lock:
                self._cache_reclaim_attempts += 1
                self._cache_reclaim_skipped += 1
        elif insufficient(free_bytes):
            # The live state may have been parked into PyTorch's unused cache.
            # Do not flush on ordinary requests and do not count fragmented,
            # graph-private or pending-stream blocks as available optimistically.
            with self._lock:
                self._cache_reclaim_attempts += 1
            try:
                with torch.cuda.device(device):
                    if restore_trace is not None:
                        restore_trace["flush_start"] = time.monotonic()
                    torch.cuda.empty_cache()
                    if restore_trace is not None:
                        restore_trace["flush_ms"] = 1000 * (time.monotonic() - restore_trace["flush_start"])
                free_bytes, _ = torch.cuda.mem_get_info(device)
                if restore_trace is not None:
                    restore_trace["driver_bytes_returned"] = int(free_bytes) - restore_trace["free_before"]
                refusal["flushed"] = True
            except Exception:
                with self._lock:
                    self._cache_reclaim_errors += 1
                # Keep the original insufficient observation and refuse below.
        if restore_trace is not None:
            restore_trace.update(free_after=int(free_bytes), admission_end=time.monotonic())
        sample = ReservationSample(
            phase=phase,
            required_bytes=required,
            free_bytes=int(free_bytes),
            safety_margin_bytes=self.safety_margin_bytes,
        )
        with self._lock:
            self._last_sample = sample
            if insufficient(free_bytes):
                if refusal is not None:
                    refusal.update(free_after=int(free_bytes), safety_margin=self.safety_margin_bytes)
                    self._refusal_log.append(refusal)
                self._rejected += 1
                self._interval_rejected += 1
                error = GpuReservationRejected(
                    phase=phase,
                    required_bytes=required_free,
                    free_bytes=int(free_bytes),
                    safety_margin_bytes=self.safety_margin_bytes,
                )
                if os.environ.get("DJINN_KV_PHYSICAL_PLACEMENT") == "1":
                    from .kv_placement_policy import ParkDemand
                    error.park_demand = ParkDemand.snapshot(
                        int(free_bytes) - self.safety_margin_bytes, required, persistent + durable,
                        self._guaranteed, session_id, next_turn if require_next else None,
                        need_after is not None, need_all is not None)
                raise error
            self._admitted += 1
            self._interval_admitted += 1
            self._active += 1
            self._max_active = max(self._max_active, self._active)
            self._demand_log.append(demand)
        guarantee()
        try:
            yield sample
        except BaseException:
            if acquired:
                with self._lock:
                    self._guaranteed.pop(session_id, None)
            raise
        finally:
            from .completion_safe_launch import quarantine_if_completion_unknown
            completion_unknown = quarantine_if_completion_unknown((self, sample))
            pending = getattr(self._telemetry_local, "pending", None)
            if pending is None:
                self._observe_boundary(device, free_bytes, completion_unknown)
            else:
                pending[device] = min(pending.get(device, int(free_bytes)), int(free_bytes))
            with self._lock:
                if not completion_unknown:
                    self._active = max(0, self._active - 1)
            if not completion_unknown:
                from .memory_wait import notify_memory_released
                notify_memory_released()

    @contextmanager
    def region_telemetry(self):
        """Amortize observations, never admission or reservation custody.

        Synchronous and thread-local: use inside one joined, serialized region.
        Free-memory minima cover node entries and region exit, not every node
        exit. Allocator peaks remain cumulative; resetting them inside a region
        is unsupported. Nested scopes share the outer finally-flush.
        """
        if getattr(self._telemetry_local, "pending", None) is not None:
            yield
            return
        pending = {}
        self._telemetry_local.pending = pending
        try:
            yield
        finally:
            del self._telemetry_local.pending
            from .completion_safe_launch import quarantine_if_completion_unknown
            unknown = quarantine_if_completion_unknown((self, pending)) if pending else False
            for device, free_before in pending.items():
                self._observe_boundary(device, free_before, unknown)

    def observe_handoff_cut(self, device, free_at_cut):
        """Preserve the frozen opener segment in the worker's allocator high-water."""
        self._observe_boundary(device, free_at_cut, False)

    def _observe_boundary(self, device, free_before, completion_unknown):
        allocated = reserved = free_after = None
        try:
            if not completion_unknown:
                from .cuda_memory_snapshot import allocator_counters
                counters = allocator_counters(device)
                allocated, reserved = counters.peak_allocated, counters.peak_reserved
                free_after, _ = torch.cuda.mem_get_info(device)
        except Exception:
            pass  # Observational failure must not mask execution failure.
        with self._lock:
            if allocated is None or reserved is None or free_after is None:
                self._telemetry_errors += 1
                self._interval_telemetry_errors += 1
            else:
                self._peak_allocated_bytes = max(self._peak_allocated_bytes, allocated)
                self._peak_reserved_bytes = max(self._peak_reserved_bytes, reserved)
                observed_free = min(int(free_before), int(free_after))
                self._minimum_free_bytes = (
                    observed_free if self._minimum_free_bytes is None
                    else min(self._minimum_free_bytes, observed_free)
                )
                self._interval_peak_allocated_bytes = max(self._interval_peak_allocated_bytes, allocated)
                self._interval_peak_reserved_bytes = max(self._interval_peak_reserved_bytes, reserved)
                self._interval_minimum_free_bytes = (
                    observed_free if self._interval_minimum_free_bytes is None
                    else min(self._interval_minimum_free_bytes, observed_free)
                )

    def drain_interval_stats(self) -> Dict[str, object]:
        """Return/reset intrinsic boundary telemetry since the previous drain."""
        with self._lock:
            result = {
                "admitted": self._interval_admitted,
                "rejected": self._interval_rejected,
                "peak_allocated_bytes": self._interval_peak_allocated_bytes,
                "peak_reserved_bytes": self._interval_peak_reserved_bytes,
                "minimum_free_bytes_at_boundaries": (
                    self._interval_minimum_free_bytes
                ),
                "telemetry_errors": self._interval_telemetry_errors,
                "retry_count": 0,
            }
            self._interval_admitted = 0
            self._interval_rejected = 0
            self._interval_peak_allocated_bytes = 0
            self._interval_peak_reserved_bytes = 0
            self._interval_minimum_free_bytes = None
            self._interval_telemetry_errors = 0
            return result

    def recent_demand(self) -> int:
        """Largest free-byte need among the last 64 admissions (0 if none)."""
        return max(tuple(self._demand_log), default=0)

    def refusal_log(self) -> list:
        """The most recent refusals (oldest first) with what admission saw."""
        with self._lock:
            return [dict(entry) for entry in getattr(self, "_refusal_log", ())]

    def stats(self) -> Dict[str, object]:
        with self._lock:
            last = self._last_sample
            return {
                "admitted": self._admitted,
                "rejected": self._rejected,
                "active": self._active,
                "max_active": self._max_active,
                "safety_margin_bytes": self.safety_margin_bytes,
                "workspace_highwater_bytes": dict(self._workspace_highwater),
                "peak_allocated_bytes": self._peak_allocated_bytes,
                "peak_reserved_bytes": self._peak_reserved_bytes,
                "minimum_free_bytes_at_boundaries": self._minimum_free_bytes,
                "retry_count": 0,
                "telemetry_errors": self._telemetry_errors,
                "cache_reclaim_attempts": self._cache_reclaim_attempts,
                "cache_reclaim_errors": self._cache_reclaim_errors,
                "cache_reclaim_skipped": self._cache_reclaim_skipped,
                "last_sample": (
                    {
                        "phase": last.phase,
                        "required_bytes": last.required_bytes,
                        "free_bytes": last.free_bytes,
                        "safety_margin_bytes": last.safety_margin_bytes,
                    }
                    if last
                    else None
                ),
            }


_controller: Optional[GpuReservationController] = None
_controller_lock = threading.Lock()


def get_gpu_reservation_controller() -> GpuReservationController:
    global _controller
    with _controller_lock:
        if _controller is None:
            _controller = GpuReservationController()
        return _controller


def reset_gpu_reservation_controller_for_tests() -> None:
    global _controller
    with _controller_lock:
        _controller = None


_PERSISTENT_ADMITTED = contextvars.ContextVar("djinn_persistent_admitted", default=False)


@contextlib.contextmanager
def persistent_growth_admitted():
    """Scope in which persistent growth was already admitted by the enclosing step.

    The V1 step admission counts the request's capture bytes as persistent
    growth (consuming the session's own guarantee). Allocation-site checks
    inside the scope then check the allocation physically only, instead of
    re-admitting it without the session against memory the step itself uses.
    """
    token = _PERSISTENT_ADMITTED.set(True)
    try:
        yield
    finally:
        _PERSISTENT_ADMITTED.reset(token)


@contextmanager
def device_allocation_preflight(device, nbytes: int, *, phase: str, persistent_bytes: int = 0):
    """Check one known additional allocation at its allocation site.

    ``nbytes`` is transient (freed when the operation ends); ``persistent_bytes``
    stay allocated afterwards (persisted state, activation captures). Persistent
    bytes are admitted like any persistent growth: they must fit physically AND
    leave every guaranteed session's next turn covered (I3), so a tensor-level
    tenant's captures cannot consume an agent's guaranteed headroom.

    CPU composition stays CUDA-free. On the served CUDA path the enclosing
    execution/phase guard supplies serialization; this helper is not a new lock
    or a total-workspace admission model. Nested checks inspect current free
    bytes, so earlier allocations in the same forward are already reflected.
    """
    device = torch.device(device)
    if device.type != "cuda":
        yield
        return
    if not torch.cuda.is_available():
        raise RuntimeError(f"cannot allocate on unavailable {device}")
    index = device.index if device.index is not None else torch.cuda.current_device()
    if _PERSISTENT_ADMITTED.get():
        nbytes, persistent_bytes = int(nbytes) + max(0, int(persistent_bytes)), 0
    with get_gpu_reservation_controller().reservation(
        phase=phase, required_bytes=nbytes, device=index,
        persistent_bytes=max(0, int(persistent_bytes)),
    ):
        yield
