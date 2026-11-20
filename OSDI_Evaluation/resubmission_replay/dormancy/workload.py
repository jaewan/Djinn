"""The dormancy workload: N sessions, K turns each, think time T between turns.

Arm-independent on purpose. Every arm receives exactly this object, so no arm
can quietly get different prompts, different token counts or a different think
time -- the failure mode that makes capacity comparisons meaningless.

Sessions are staggered across one think period rather than released in lockstep.
Lockstep would make every session return at the same instant, which measures a
thundering herd rather than a duty cycle, and would let one arm's batching look
like a capacity advantage.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import List, Optional


@dataclass(frozen=True)
class Workload:
    sessions: int                     # N
    turns: int = 5                    # K
    think_seconds: float = 600.0      # T
    prompt_tokens: int = 8192
    generated_tokens: int = 32        # G
    model: str = "mistralai/Mistral-7B-v0.1"
    revision: str = "27d67f1b5f57dc0953326b2601d68371d40ea8da"
    dtype: str = "float16"
    suffix_tokens: int = 8            # fixed continuation suffix, as in B1
    # Fraction by which each think period varies, deterministically per
    # (session, turn). With one shared think time every session comes back at
    # the same instant, so N prefills batch into one step and the arms are
    # measured on a synchronised spike no agent workload produces.
    think_jitter: float = 0.25
    # Tokens at the head of each prompt replaced by a session-specific pattern.
    # Without this every session is byte-identical -- same base prompt, and
    # greedy decoding then generates the same continuation -- so a shared prefix
    # cache serves all N sessions from ONE session's state. vLLM reached N=94
    # that way while Djinn, which keeps state per session, paid the real cost.
    session_marker_tokens: int = 32

    def identity(self) -> str:
        """Fingerprint of everything an arm could vary. Reported with results."""
        payload = json.dumps(self.__dict__, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def start_offsets(self) -> List[float]:
        """Stagger session starts uniformly across one think period."""
        if self.sessions <= 1:
            return [0.0]
        step = self.think_seconds / self.sessions
        return [i * step for i in range(self.sessions)]

    def think_for(self, session: int, turn: int) -> float:
        """This session's think time for this turn.

        Deterministic, so both arms face exactly the same schedule: a workload
        that differed between arms would not be a comparison. Derived from the
        indices rather than drawn from a stream, so it does not depend on how
        many turns have run or in what order.
        """
        if not self.think_jitter:
            return self.think_seconds
        mixed = ((session + 1) * 1315423911 ^ (turn + 1) * 2654435761) & 0xFFFFFFFF
        spread = (mixed / 0xFFFFFFFF) * 2.0 - 1.0          # -1 .. +1
        return max(0.0, self.think_seconds * (1.0 + self.think_jitter * spread))

    def expected_wall_seconds(self) -> float:
        """Rough cell duration, so a sweep can be costed before it is scheduled."""
        return self.think_seconds + (self.turns - 1) * self.think_seconds + self.think_seconds


@dataclass
class TurnResult:
    session: int
    turn: int
    submitted_at: float                   # when the turn became DUE (arrival)
    dispatched_at: Optional[float] = None  # when the arm was actually called
    first_token_at: Optional[float] = None
    completed_at: Optional[float] = None
    generated_ids: List[int] = field(default_factory=list)
    reused_state: Optional[bool] = None   # True=restored/cached, False=recomputed
    error: Optional[str] = None
    # Whatever the arm learned reuse FROM. An unknown reuse is only actionable
    # if the raw answer that produced it is visible.
    detail: dict = field(default_factory=dict)

    @property
    def latency(self) -> Optional[float]:
        if self.completed_at is None:
            return None
        return self.completed_at - self.submitted_at

    @property
    def ok(self) -> bool:
        return self.error is None and self.completed_at is not None


def percentile(values, q):
    """Nearest-rank percentile. No interpolation, so p99 of a short run is a
    value that actually occurred rather than one that did not."""
    ordered = sorted(v for v in values if v is not None)
    if not ordered:
        return None
    index = min(len(ordered) - 1, max(0, math.ceil(q / 100.0 * len(ordered)) - 1))
    return ordered[index]


@dataclass
class CellResult:
    arm: str
    workload_identity: str
    sessions: int
    think_seconds: float
    turns: List[TurnResult] = field(default_factory=list)
    failure: Optional[str] = None
    gpu_bytes_idle: Optional[int] = None
    notes: dict = field(default_factory=dict)

    def complete(self, expected_turns: int) -> bool:
        if (self.failure is not None or self.sessions < 1 or expected_turns < 1
                or expected_turns % self.sessions or len(self.turns) != expected_turns
                or not all(t.ok for t in self.turns)):
            return False
        expected = {(session, turn) for session in range(self.sessions)
                    for turn in range(expected_turns // self.sessions)}
        return {(t.session, t.turn) for t in self.turns} == expected

    def p99(self):
        return percentile([t.latency for t in self.turns if t.ok], 99)

    def p50(self):
        return percentile([t.latency for t in self.turns if t.ok], 50)

    def _resumable(self):
        """Turns that had something to resume onto. Turn 0 never does."""
        return [t for t in self.turns if t.turn > 0 and t.ok]

    def state_survival(self):
        """Fraction of resumed turns that reused persisted state.

        Turn 0 is excluded: it has nothing to resume, so counting it would
        flatter every arm equally and hide the difference this measures.

        Computed over turns whose answer is KNOWN. Read it with
        state_survival_coverage(), never alone: one known reuse among a hundred
        unknowns also reads 1.0, and that is a claim about one turn wearing the
        clothes of a claim about a hundred.
        """
        known = [t for t in self._resumable() if t.reused_state is not None]
        if not known:
            return None
        return sum(1 for t in known if t.reused_state) / len(known)

    def state_survival_coverage(self):
        """Fraction of resumable turns that actually reported an answer.

        Below 1.0, state_survival is computed from a subset and is not a
        statement about the cell. None when there was nothing to resume.
        """
        resumable = self._resumable()
        if not resumable:
            return None
        return sum(1 for t in resumable if t.reused_state is not None) / len(resumable)

    def output_digest(self) -> Optional[str]:
        """One digest over every turn's tokens, in a fixed order.

        Two arms running the same workload must produce the same tokens. A
        digest makes that comparable in one field without shipping every id
        into a summary, and it is order-fixed so a difference means a different
        output rather than a different traversal.
        """
        import hashlib

        if self.failure is not None:
            return None
        material = []
        for turn in sorted(self.turns, key=lambda t: (t.session, t.turn)):
            if turn.error:
                return None          # an incomplete cell has nothing to compare
            material.append(f"{turn.session}:{turn.turn}:"
                            + ",".join(str(int(i)) for i in turn.generated_ids))
        if not material:
            return None
        return hashlib.sha256("|".join(material).encode()).hexdigest()

    def to_json(self) -> dict:
        return dict(arm=self.arm, workload=self.workload_identity, sessions=self.sessions,
                    think_seconds=self.think_seconds, failure=self.failure,
                    completed_turns=sum(1 for t in self.turns if t.ok),
                    total_turns=len(self.turns), p50=self.p50(), p99=self.p99(),
                    state_survival=self.state_survival(),
                    state_survival_coverage=self.state_survival_coverage(),
                    gpu_bytes_idle=self.gpu_bytes_idle,
                    notes=self.notes,
                    # generated_ids are SAVED, and the digest alongside them is
                    # what makes an output-equivalence gate possible at all.
                    # Without them a cell records that a turn was fast and
                    # reused state, and says nothing about whether it produced
                    # the right tokens -- which is exactly how a continuation
                    # defect that returned plausible-length wrong output
                    # survived a whole campaign.
                    turns=[dict(session=t.session, turn=t.turn, latency=t.latency,
                                queued_for=(None if t.dispatched_at is None
                                            else t.dispatched_at - t.submitted_at),
                                reused_state=t.reused_state, error=t.error,
                                generated_ids=list(t.generated_ids),
                                detail=t.detail) for t in self.turns],
                    output_digest=self.output_digest())


def write_cell(out: Path, result: CellResult) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{result.arm}_N{result.sessions}_T{int(result.think_seconds)}.json"
    path.write_text(json.dumps(result.to_json(), indent=2))
    return path
