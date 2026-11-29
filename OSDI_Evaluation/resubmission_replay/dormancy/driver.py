"""Drive one cell: N sessions, K turns each, think time T, and collect the result.

Two design points decide whether the numbers mean anything.

**Already-due turns are dispatched in batches, not one at a time.** Continuous batching is
vLLM's central strength; a driver that handed it one request at a time would
measure a crippled engine and hand Djinn a win it did not earn. Turns that come
already due are offered together, and an arm may serve them
however it likes. The default implementation loops, so an arm only overrides
`turn_batch` if batching actually helps it.

**Sessions are staggered, not released in lockstep.** Releasing N sessions at
once measures a thundering herd; staggering them across one think period
measures a duty cycle, which is the workload the claim is about.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import time
from typing import Callable, List, Optional, Sequence, Tuple

from .arms import ArmFailure, TurnOutcome
from .workload import CellResult, TurnResult, Workload

class Clock:
    """Real time. Injected so the driver is testable without waiting for it."""

    def now(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            time.sleep(seconds)


@dataclass(order=True)
class _Due:
    at: float
    session: int
    turn: int


# Only these reach the result file. A whitelist, not a blacklist: the arm's
# detail dict carries whatever the server chose to send back, and a result
# artifact is not the place to discover that a server started echoing paths.
_RESUME_KEYS = ("status", "kv_action", "action", "reason", "code")
# vLLM reaches its verdict from counters rather than from a server reply. They
# are whitelisted too: an arm whose evidence is dropped cannot be audited, and
# the two arms have to be equally auditable to be compared. A reduction bug
# that scored a 99.8% prefix hit as a miss was invisible in the artifacts for
# exactly this reason.
_COUNTER_KEYS = ("cached_tokens", "prior_prefix", "block_size", "connector_hit", "batch")


def _resume_detail(detail) -> dict:
    detail = detail or {}
    kept = {k: detail[k] for k in _COUNTER_KEYS if k in detail}
    # How the state left is as much evidence as how it came back. A turn that
    # reports no_kv_state after a park that said "no_resident_kv" is a
    # different finding from one after a park that said "evicted".
    park = detail.get("park")
    if isinstance(park, dict):
        kept.update({"park_" + k: park[k] for k in _RESUME_KEYS if k in park})
    elif park is not None:
        kept["park_type"] = type(park).__name__
    resume = detail.get("resume")
    if isinstance(resume, dict):
        kept.update({k: resume[k] for k in _RESUME_KEYS if k in resume})
    elif resume is not None:
        # Not a dict means the arm could not observe a resume answer at all --
        # record what it was, so an unknown is diagnosable rather than silent.
        kept["resume_type"] = type(resume).__name__
    return kept


def turn_batch(arm, requests: Sequence[Tuple[object, int, List[int]]]) -> List[TurnOutcome]:
    """Offer several due turns at once, letting the arm batch if it can."""
    batched = getattr(arm, "turn_batch", None)
    if batched is not None:
        return list(batched(requests))
    return [arm.turn(handle, turn, ids) for handle, turn, ids in requests]


def session_prompt(work: Workload, base_ids: List[int], session: int) -> List[int]:
    """`base_ids` with a head that belongs to this session alone.

    Every session otherwise sends byte-identical prompts, and under greedy
    decoding generates byte-identical continuations, so an engine with a shared
    prefix cache serves all N sessions out of ONE session's state: vLLM ran to
    N=94 on prompts that cost it a single session of KV, while Djinn, which
    holds state per session, paid for all of them. That is a measurement of
    prefix deduplication, not of capacity.

    The marker is drawn FROM base_ids, so every token is one the tokenizer
    already produced and is in vocabulary by construction, and the prompt keeps
    its exact length and shape.
    """
    ids = list(base_ids)
    marker = min(work.session_marker_tokens, len(ids))
    for k in range(marker):
        ids[k] = base_ids[((session + 1) * 7919 + k * 104729) % len(base_ids)]
    return ids


def turn_suffix(work: Workload, base_ids: List[int]) -> List[int]:
    """The fixed continuation appended after each turn's output.

    Drawn from base_ids so every token is one the tokenizer already produced.
    The previous version used ids 0..7, which are whatever those ids happen to
    mean in the model's vocabulary.
    """
    if not base_ids:
        return []
    return [base_ids[(k * 2654435761) % len(base_ids)] for k in range(work.suffix_tokens)]


def next_prompt(work: Workload, base_ids: List[int], history: List[int]) -> List[int]:
    """Turn i+1 submits everything turn i submitted, plus what it produced.

    `history` ACCUMULATES: it is the whole conversation tail, not just the last
    turn's output. It used to be overwritten each turn, so turn 2 sent
    base + gen1 + suffix while turn 1 had sent base + gen0 + suffix -- the two
    diverged immediately after base, and no engine could reuse a prefix that
    was not there. Every arm scored state_survival 0.5 for that reason and for
    no other: turn 1 matched on base and every later turn missed.

    Accumulating makes turn i+1's prompt a strict extension of turn i's, which
    is what "the session's prior state" has to mean for the reduction to be
    measuring anything. It is also the shape make_plan already assumed when it
    sized the context window as prompt + turns x (generated + suffix); the
    validator was right and the driver was not.
    """
    return list(base_ids) + list(history)


def run_cell(arm, work: Workload, base_ids: List[int], *, clock: Optional[Clock] = None,
             on_event: Optional[Callable[[str, dict], None]] = None) -> CellResult:
    """Run one (arm, N, T) cell to completion or to its first failure."""
    clock = clock or Clock()
    result = CellResult(arm=getattr(arm, "name", "?"), workload_identity=work.identity(),
                        sessions=work.sessions, think_seconds=work.think_seconds)
    # A synchronous arm reports one return boundary for the entire offered
    # batch. Preserve that limitation; this is not per-request engine completion.
    import hashlib
    import json
    result.notes.update(timing_endpoint='synchronous_batch_return',
                        expected_turns=work.sessions * work.turns,
                        base_ids_sha256=hashlib.sha256(json.dumps(
                            base_ids, separators=(',', ':')).encode()).hexdigest())
    emit = on_event or (lambda kind, detail: None)

    try:
        arm.setup(work)
    except Exception as exc:
        result.failure = f"setup: {exc!r}"
        # Setup can fail HALFWAY -- the worker started, then registration threw --
        # and returning here would leak whatever it had already brought up. A
        # leaked worker holds the whole device and makes the NEXT arm refuse for
        # a foreign process, so a failure in one cell poisons the following one.
        try:
            result.notes.update(arm.teardown() or {})
        except Exception as teardown_exc:
            result.notes["teardown_error"] = repr(teardown_exc)
        return result

    handles, generated, schedule = {}, {}, []
    try:
        start = clock.now()
        for session, offset in enumerate(work.start_offsets()):
            handles[session] = arm.open_session(session)
            generated[session] = []
            heapq.heappush(schedule, _Due(start + offset, session, 0))

        idle_sampled = False
        idle_sessions = set()
        while schedule:
            head = schedule[0]
            clock.sleep(head.at - clock.now())
            # Everything already due, so an arm that batches gets the chance to.
            now = clock.now()
            due = []
            while schedule and schedule[0].at <= now:
                due.append(heapq.heappop(schedule))

            # The clock starts BEFORE the wake. `wake` is where the declared
            # Djinn arm signals COMPUTE and restores its parked KV -- real work
            # the client waits through. Starting it afterwards excluded Djinn's
            # restore from every latency this campaign has reported, which is
            # precisely the cost the experiment exists to weigh against vLLM's
            # recompute.
            dispatched = clock.now()
            for item in due:
                idle_sessions.discard(item.session)
                waker = getattr(arm, "wake", None)
                if waker is not None and item.turn > 0:
                    waker(handles[item.session])

            requests = [(handles[i.session], i.turn,
                         next_prompt(work, session_prompt(work, base_ids, i.session),
                                     generated[i.session])) for i in due]
            outcomes = turn_batch(arm, requests)
            completed = clock.now()
            if len(outcomes) != len(due):
                raise ArmFailure(f"arm returned {len(outcomes)} outcomes for {len(due)} turns")

            for item, outcome in zip(due, outcomes):
                generated[item.session].extend(list(outcome.generated_ids)
                                               + turn_suffix(work, base_ids))
                result.turns.append(TurnResult(
                    # Response time, from when the turn became DUE. A turn held
                    # behind an overrunning batch waited, and a client cannot
                    # tell queueing from service; measuring from dispatch hid
                    # exactly the delay a capacity experiment must surface as
                    # load rises.
                    session=item.session, turn=item.turn, submitted_at=item.at,
                    dispatched_at=dispatched,
                    completed_at=completed, generated_ids=list(outcome.generated_ids),
                    reused_state=outcome.reused_state,
                    detail=_resume_detail(outcome.detail)))
                emit("turn", dict(session=item.session, turn=item.turn,
                                  reused=outcome.reused_state))
                think = work.think_for(item.session, item.turn)
                if item.turn + 1 < work.turns:
                    idler = getattr(arm, "go_idle", None)
                    if idler is not None:
                        idler(handles[item.session], think)
                    if think > 0:
                        idle_sessions.add(item.session)
                    heapq.heappush(schedule,
                                   _Due(completed + think, item.session, item.turn + 1))

            # Sample idle bytes once, while every session is inside a think period.
            if (not idle_sampled and len(idle_sessions) == work.sessions
                    and not due_now(schedule, clock.now())):
                result.gpu_bytes_idle = arm.idle_gpu_bytes()
                idle_sampled = True
    except Exception as exc:
        result.failure = repr(exc)
    finally:
        try:
            result.notes.update(arm.teardown() or {})
        except Exception as exc:
            result.notes["teardown_error"] = repr(exc)
    return result


def due_now(schedule, now: float) -> bool:
    return bool(schedule) and schedule[0].at <= now
