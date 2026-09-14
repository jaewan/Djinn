"""Append-only history of state-machine events, and an executable checker.

Section 9 blockers 6 and 7 of the integration decision memo: the implementation
must record histories suitable for an executable reference checker and
formal-model refinement, and the fence/close/lease/publication paths must refine
one declared state machine.

Two deliberate design choices:

* **Recording is an observer, default off.** The store calls `record` only when a
  recorder is attached, so the concurrency core's behaviour is identical when it
  is not. A checker that changes what it observes is not a checker.
* **The model is declared here, in one place, and is executable.** It consumes a
  history and reports violations. It does not read the store's internals, so it
  can disagree with the implementation — which is the entire point.

What the model covers today is stated in `ReferenceModel.COVERAGE`. It is not
yet a complete refinement proof for migration or CUDA completion ordering, and
this module does not claim to be one.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional


@dataclass(frozen=True)
class Event:
    """One observed state-machine transition."""

    seq: int
    thread: int
    op: str
    session: str
    state_id: Optional[str] = None
    version: Optional[int] = None
    transition_id: Optional[str] = None
    digest: Optional[str] = None
    detail: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "seq": self.seq, "thread": self.thread, "op": self.op,
            "session": self.session, "state_id": self.state_id,
            "version": self.version, "transition_id": self.transition_id,
            "digest": self.digest, "detail": dict(self.detail),
        }


class HistoryRecorder:
    """Thread-safe append-only event log."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: list[Event] = []
        self._seq = 0

    def record(self, op: str, session: str, **fields: Any) -> None:
        with self._lock:
            self._seq += 1
            self._events.append(
                Event(
                    seq=self._seq,
                    thread=threading.get_ident(),
                    op=op,
                    session=session,
                    state_id=fields.pop("state_id", None),
                    version=fields.pop("version", None),
                    transition_id=fields.pop("transition_id", None),
                    digest=fields.pop("digest", None),
                    detail=fields,
                )
            )

    @property
    def events(self) -> tuple[Event, ...]:
        with self._lock:
            return tuple(self._events)

    def as_list(self) -> list[dict]:
        return [event.as_dict() for event in self.events]

    def __len__(self) -> int:
        return len(self.events)


@dataclass
class Violation:
    seq: int
    op: str
    rule: str
    detail: str

    def __str__(self) -> str:
        return f"seq {self.seq} [{self.op}] violates {self.rule}: {self.detail}"


class ReferenceModel:
    """Executable model a recorded history must refine.

    The model tracks, per state: whether it exists, its committed version, and
    its outstanding borrow count. Per session it tracks published transition
    receipts. It knows nothing about the store's implementation.
    """

    #: Changing a rule or the covered event set requires a new version and a
    #: fresh refinement run. The model is frozen at this version.
    MODEL_VERSION = 1

    COVERAGE = (
        "persist, write, borrow begin/end, borrow-time and publication-time "
        "version conflict, compare-and-swap publication, replay, park, restore, "
        "release, session close, lease renewal and expiry, epoch accept/reject, "
        "publication fencing, export prepare/commit/abort, import commit, and "
        "the CUDA completion barrier's ordering relative to publication."
    )

    #: Stated so the model is never cited beyond its reach.
    LIMITS = (
        "The CUDA rule checks that a recorded completion barrier precedes the "
        "publication it guards; it does not prove a barrier was *required*, "
        "because the store does not record whether a given staging path was "
        "already synchronous. Cross-worker durability is out of scope: nothing "
        "here observes a second process."
    )

    def __init__(self) -> None:
        self.versions: dict[tuple[str, str], int] = {}
        self.released: set[tuple[str, str]] = set()
        self.borrows: dict[tuple[str, str], int] = {}
        self.receipts: dict[tuple[str, str], str] = {}
        self.epochs: dict[str, int] = {}
        self.killed: set[str] = set()
        self.expired: set[str] = set()
        self.exporting: dict[str, str] = {}
        self.commits: dict[str, int] = {}
        self.synced: set[tuple[str, str]] = set()
        self.stale_fence: dict[int, bool] = {}

    def check(self, events: Iterable[Event]) -> list[Violation]:
        events = list(events)
        violations: list[Violation] = []
        # Which transitions recorded a completion barrier anywhere in the
        # history. Without this a forward pass cannot tell "no barrier was
        # needed" from "the barrier came too late".
        barriered = {
            (e.session, e.transition_id or "")
            for e in events
            if e.op == "cuda_sync"
        }

        def fail(event: Event, rule: str, detail: str) -> None:
            violations.append(Violation(event.seq, event.op, rule, detail))

        for event in events:
            key = (event.session, event.state_id or "")
            if event.op == "persist":
                # A fresh incarnation reopens a closed or expired session.
                self.killed.discard(event.session)
                self.expired.discard(event.session)
                if key in self.released:
                    self.released.discard(key)  # a new incarnation is legal
                self.versions[key] = int(event.version or 0)
                self.borrows.setdefault(key, 0)

            elif event.op in ("write", "publish"):
                if event.session in self.killed:
                    fail(event, "no-publish-after-close",
                         "published after the session was closed or killed")
                    continue
                if event.session in self.expired:
                    fail(event, "no-publish-after-lease-expiry",
                         "published after the lease expired without renewal")
                    continue
                if event.session in self.exporting:
                    fail(event, "export-freezes-state",
                         "published while a state export was prepared")
                    continue
                if self.stale_fence.get(event.thread):
                    fail(event, "stale-epoch-never-publishes",
                         "published after this thread's fence was refused")
                    continue
                transition_key = (event.session, event.transition_id or "")
                if (
                    event.op == "publish"
                    and transition_key in barriered
                    and transition_key not in self.synced
                ):
                    fail(event, "cuda-completion-precedes-publication",
                         "published before the completion barrier it recorded")
                if key in self.released:
                    fail(event, "no-publish-after-release",
                         "published to a released state")
                    continue
                if key not in self.versions:
                    fail(event, "existence", "published to a state that never existed")
                    continue
                expected = self.versions[key] + 1
                if int(event.version or -1) != expected:
                    fail(event, "version-monotonicity",
                         f"version jumped to {event.version}, expected {expected}")
                self.versions[key] = int(event.version or expected)
                if event.op == "publish" and event.transition_id:
                    receipt_key = (event.session, event.transition_id)
                    prior = self.receipts.get(receipt_key)
                    if prior is not None and prior != event.digest:
                        fail(event, "operation-identity",
                             f"operation {event.transition_id} published twice with "
                             f"different request digests")
                    self.receipts[receipt_key] = event.digest or ""

            elif event.op == "borrow_begin":
                if key in self.released:
                    fail(event, "no-borrow-after-release", "borrowed a released state")
                self.borrows[key] = self.borrows.get(key, 0) + 1

            elif event.op == "borrow_end":
                outstanding = self.borrows.get(key, 0)
                if outstanding <= 0:
                    fail(event, "balanced-borrows", "borrow ended without a begin")
                else:
                    self.borrows[key] = outstanding - 1

            elif event.op in ("cas_conflict", "borrow_conflict"):
                # A refused publication must leave the version untouched.
                observed = event.detail.get("actual")
                if observed is not None and self.versions.get(key) != observed:
                    fail(event, "conflict-is-effect-free",
                         f"model has {self.versions.get(key)}, store reported {observed}")

            elif event.op == "replay":
                receipt_key = (event.session, event.transition_id or "")
                prior = self.receipts.get(receipt_key)
                if prior is None:
                    fail(event, "replay-requires-publication",
                         "replayed an operation that was never published")
                elif event.digest and prior != event.digest:
                    fail(event, "replay-identity",
                         "replayed an operation under a different request digest")

            elif event.op == "epoch_accept":
                epoch = int(event.detail.get("epoch", 0))
                current = self.epochs.get(event.session)
                if current is not None and epoch < current:
                    fail(event, "epoch-monotonicity",
                         f"accepted epoch {epoch} below current {current}")
                self.epochs[event.session] = max(epoch, current or 0)
                self.stale_fence[event.thread] = False

            elif event.op == "epoch_reject":
                epoch = int(event.detail.get("epoch", 0))
                current = self.epochs.get(event.session)
                if current is not None and epoch >= current:
                    fail(event, "epoch-rejection-is-justified",
                         f"rejected epoch {epoch} which is not below current {current}")

            elif event.op == "fence_hold":
                self.stale_fence[event.thread] = False

            elif event.op == "fence_reject":
                self.stale_fence[event.thread] = True

            elif event.op == "session_kill":
                self.killed.add(event.session)

            elif event.op == "lease_expired":
                self.expired.add(event.session)

            elif event.op == "lease_renew":
                self.expired.discard(event.session)

            elif event.op == "close_session":
                self.killed.add(event.session)

            elif event.op == "export_prepare":
                self.exporting[event.session] = event.digest or ""

            elif event.op in ("export_commit", "export_abort"):
                if event.op == "export_commit":
                    digest = event.digest or ""
                    seen = self.commits.get(digest, 0)
                    if seen and not event.detail.get("replayed"):
                        fail(event, "commit-is-idempotent",
                             "second commit of one export digest was not a replay")
                    self.commits[digest] = seen + 1
                self.exporting.pop(event.session, None)

            elif event.op == "cuda_sync":
                self.synced.add((event.session, event.transition_id or ""))

            elif event.op == "release":
                if self.borrows.get(key, 0) > 0:
                    fail(event, "drain-before-release",
                         f"released with {self.borrows[key]} outstanding borrow(s)")
                self.released.add(key)
                self.versions.pop(key, None)

            elif event.op in ("park", "restore"):
                if key in self.released:
                    fail(event, "no-tiering-after-release",
                         f"{event.op} on a released state")

        for key, outstanding in self.borrows.items():
            if outstanding > 0 and key not in self.released:
                violations.append(
                    Violation(-1, "end-of-history", "balanced-borrows",
                              f"{key} still holds {outstanding} borrow(s)")
                )
        return violations


def check_history(recorder: HistoryRecorder) -> list[Violation]:
    """Replay a recorded history against the reference model."""
    return ReferenceModel().check(recorder.events)
