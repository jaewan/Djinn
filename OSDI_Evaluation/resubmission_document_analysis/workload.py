#!/usr/bin/env python3
"""CPU-only workload/replay layer for the document-analysis workflow.

Scope: pre-G0 preparation. This validates and enumerates the intended public
operation sequence so the shape of the workload can be reviewed before any
runtime work is authorized. It is stdlib-only and imports neither Djinn, torch
nor transformers, so it cannot initialise CUDA, start a server or load weights.

What this IS:
  * a schema and event-order validator for the session/visit/tool sequence
  * a real local retrieval tool -- it selects and returns actual document text
    from the fixture corpus by term overlap, it does not sleep in place of work
  * a dry-run enumerator that prints the exact public operations a later,
    separately approved runtime packet would issue

What this is NOT, and must never be reported as:
  * evidence about the real server's lifetime semantics. This is a state
    machine over a hand-authored fixture; the server's actual KV binding,
    admission and restore behaviour live in djinn/server and are unverified here.
  * a performance result. There are no timings, and benchmark mode refuses.
  * an autonomous agent. Tool choice in the fixture is SCRIPTED and labelled so.
  * a production trace. The fixture is synthetic correctness data.

Dry run (no CUDA, no server, no downloads, writes nothing):

    CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
      /home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python \
      OSDI_Evaluation/resubmission_document_analysis/workload.py \
      --fixture OSDI_Evaluation/resubmission_document_analysis/fixture.json --dry-run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "document-analysis/1"

# Public operations a later runtime packet would issue. Names mirror the wire
# message types in djinn/server/server.py so the mapping is reviewable, but
# nothing here sends anything.
OP_OPEN = "OPEN_SESSION"
OP_VISIT = "EXECUTE_MODEL"
OP_TOOL_START = "TOOL_START"    # client-side; never reaches the worker
OP_TOOL_END = "TOOL_END"        # completion is a separate observation
OP_SIGNAL = "SIGNAL_PHASE"
OP_CLOSE = "CLOSE_SESSION"

PHASE_IO_WAIT = "IO_WAIT"
PHASE_COMPUTE = "COMPUTE"


class FixtureError(ValueError):
    """The fixture is malformed or describes an impossible sequence."""


class ApprovalError(RuntimeError):
    """A mode was requested that requires an approval the fixture does not carry."""


# --------------------------------------------------------------------------
# Retrieval: a real tool, not a placeholder
# --------------------------------------------------------------------------

_WORD = re.compile(r"[a-z0-9]+")


def _terms(text: str) -> List[str]:
    return _WORD.findall(text.lower())


def retrieve(corpus: Sequence[Dict[str, str]], query: str, top_k: int = 1
             ) -> List[Dict[str, Any]]:
    """Select documents by term overlap and return their ACTUAL text.

    Deliberately simple and deterministic: ties break on document id so a
    fixture always produces the same selection. The point is that a tool result
    is real selected content -- a later runtime packet appends these exact
    tokens to the session -- not that the ranking is good.
    """
    q = set(_terms(query))
    if not q:
        raise FixtureError("tool query has no searchable terms")
    scored: List[Tuple[int, str, Dict[str, str]]] = []
    for doc in corpus:
        overlap = len(q & set(_terms(doc["text"])))
        if overlap:
            scored.append((-overlap, doc["doc_id"], doc))
    scored.sort(key=lambda t: (t[0], t[1]))
    return [{"doc_id": d["doc_id"], "text": d["text"], "overlap": -s}
            for s, _, d in scored[:top_k]]


# --------------------------------------------------------------------------
# Fixture model
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Visit:
    visit_id: str
    session_id: str
    prompt: str
    max_new_tokens: int
    requires_tool_result: Optional[str]   # tool_call id whose output must precede
    emits_tool_call: Optional[str]


@dataclass
class Fixture:
    schema: str
    corpus: List[Dict[str, str]]
    sessions: List[str]
    visits: List[Visit]
    tool_calls: Dict[str, Dict[str, Any]]
    order: List[str]                       # visit_id / tool_call id sequence
    phase_ack_ms: Optional[float]
    service_objective: Optional[Dict[str, Any]]   # None until an owner sets it
    notes: Dict[str, Any] = field(default_factory=dict)

    @property
    def identity(self) -> str:
        """Stable content hash. Changing any field changes this."""
        payload = json.dumps({
            "schema": self.schema, "corpus": self.corpus, "sessions": self.sessions,
            "visits": [v.__dict__ for v in self.visits],
            "tool_calls": self.tool_calls, "order": self.order,
            "phase_ack_ms": self.phase_ack_ms,
            "service_objective": self.service_objective,
        }, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()


_REQUIRED_TOP = ("schema", "corpus", "sessions", "visits", "tool_calls", "order")


def load_fixture(path: Path) -> Fixture:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise FixtureError(f"fixture is not valid JSON: {exc}") from exc
    missing = [k for k in _REQUIRED_TOP if k not in raw]
    if missing:
        raise FixtureError(f"fixture missing required field(s): {sorted(missing)}")
    if raw["schema"] != SCHEMA_VERSION:
        raise FixtureError(
            f"fixture schema {raw['schema']!r} != supported {SCHEMA_VERSION!r}")
    for i, doc in enumerate(raw["corpus"]):
        if "doc_id" not in doc or "text" not in doc:
            raise FixtureError(f"corpus[{i}] needs doc_id and text")
    visits = []
    seen_ids = set()
    for i, v in enumerate(raw["visits"]):
        if v.get("visit_id") in seen_ids:
            raise FixtureError(f"duplicate visit_id {v.get('visit_id')!r}")
        seen_ids.add(v.get("visit_id"))
        for k in ("visit_id", "session_id", "prompt", "max_new_tokens"):
            if k not in v:
                raise FixtureError(f"visits[{i}] missing {k!r}")
        if v["session_id"] not in raw["sessions"]:
            raise FixtureError(
                f"visit {v['visit_id']!r} names unknown session {v['session_id']!r}")
        if not isinstance(v["max_new_tokens"], int) or v["max_new_tokens"] <= 0:
            raise FixtureError(f"visit {v['visit_id']!r} needs a positive max_new_tokens")
        visits.append(Visit(
            visit_id=v["visit_id"], session_id=v["session_id"], prompt=v["prompt"],
            max_new_tokens=v["max_new_tokens"],
            requires_tool_result=v.get("requires_tool_result"),
            emits_tool_call=v.get("emits_tool_call"),
        ))
    return Fixture(
        schema=raw["schema"], corpus=raw["corpus"], sessions=list(raw["sessions"]),
        visits=visits, tool_calls=raw["tool_calls"], order=list(raw["order"]),
        phase_ack_ms=raw.get("phase_ack_ms"),
        service_objective=raw.get("service_objective"),
        notes=raw.get("notes", {}),
    )


# --------------------------------------------------------------------------
# Event enumeration and validation
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Event:
    op: str
    session_id: str
    detail: Dict[str, Any]

    def __str__(self) -> str:
        bits = " ".join(f"{k}={v}" for k, v in self.detail.items()
                        if k not in ("tool_text",))
        return f"{self.op:<14s} {self.session_id:<10s} {bits}"


def _resolve_pending_tool(v, fx, started, produced, events) -> None:
    """Complete the tool this visit depends on, emitting TOOL_END.

    Called before the resume signal so the ordering is
    visit -> IO_WAIT(ack) -> TOOL_START -> [B runs] -> TOOL_END -> COMPUTE.
    B holds the device for the whole TOOL_START..TOOL_END interval, which is the
    interleaving the workflow exists to exercise.
    """
    tc = getattr(v, "requires_tool_result", None)
    if tc is None or tc in produced:
        return
    if tc not in started:
        raise FixtureError(
            f"visit {v.visit_id!r} requires tool result {tc!r} that was never started")
    spec = fx.tool_calls[tc]
    hits = retrieve(fx.corpus, spec["query"], int(spec.get("top_k", 1)))
    if not hits:
        raise FixtureError(
            f"tool call {tc!r} produced no output; a visit that depends on it "
            "cannot proceed")
    text = "\n".join(h["text"] for h in hits)
    produced[tc] = {"session_id": started[tc], "text": text,
                    "doc_ids": [h["doc_id"] for h in hits]}
    events.append(Event(OP_TOOL_END, started[tc], {
        "tool_call": tc, "doc_ids": ",".join(produced[tc]["doc_ids"]),
        "chars": len(text), "tool_text": text}))


def enumerate_events(fx: Fixture) -> List[Event]:
    """Expand the fixture into the exact public operation order.

    Enforces the sequence the workflow depends on:
      open -> visit -> (tool call) -> IO_WAIT (+ack) -> other session runs ->
      COMPUTE -> dependent visit -> close
    A tool result is appended exactly once, to its own session, and only after
    the tool has actually produced output.
    """
    by_visit = {v.visit_id: v for v in fx.visits}
    events: List[Event] = []
    opened: set = set()
    closed: set = set()
    parked: set = set()
    produced: Dict[str, Dict[str, Any]] = {}   # tool_call id -> result
    started: Dict[str, str] = {}               # tool_call id -> owning session
    consumed: set = set()
    executed: set = set()                      # visit ids already run

    for item in fx.order:
        if item in by_visit:
            v = by_visit[item]
            if v.visit_id in executed:
                raise FixtureError(
                    f"visit {v.visit_id!r} appears more than once in order; a "
                    "declared visit executes exactly once. This is a fixture "
                    "rule for authoring correctness -- it says nothing about "
                    "whether the server retries requests.")
            executed.add(v.visit_id)
            if v.session_id in closed:
                raise FixtureError(
                    f"visit {v.visit_id!r} follows CLOSE_SESSION for {v.session_id!r}")
            if v.session_id not in opened:
                events.append(Event(OP_OPEN, v.session_id, {"reason": "first visit"}))
                opened.add(v.session_id)
            # The tool must COMPLETE before the session is asked to resume:
            # resuming is what ends the idle interval, and a tool still running
            # past it would mean the session was never really parked for the
            # tool's duration.
            _resolve_pending_tool(v, fx, started, produced, events)

            if v.session_id in parked:
                events.append(Event(OP_SIGNAL, v.session_id, {"phase": PHASE_COMPUTE}))
                parked.discard(v.session_id)

            if v.requires_tool_result is not None:
                tc = v.requires_tool_result
                if tc not in started:
                    raise FixtureError(
                        f"visit {v.visit_id!r} requires tool result {tc!r} "
                        "that was never started")
                if tc not in produced:
                    raise FixtureError(
                        f"tool result {tc!r} was not completed before the visit "
                        "that consumes it")
                if produced[tc]["session_id"] != v.session_id:
                    raise FixtureError(
                        f"tool result {tc!r} belongs to session "
                        f"{produced[tc]['session_id']!r}, not {v.session_id!r}")
                if tc in consumed:
                    raise FixtureError(
                        f"tool result {tc!r} would be appended more than once")
                consumed.add(tc)
                events.append(Event(OP_VISIT, v.session_id, {
                    "visit": v.visit_id, "appends_tool_result": tc,
                    "max_new_tokens": v.max_new_tokens,
                    "tool_text": produced[tc]["text"]}))
            else:
                events.append(Event(OP_VISIT, v.session_id, {
                    "visit": v.visit_id, "max_new_tokens": v.max_new_tokens}))

            if v.emits_tool_call is not None:
                tc = v.emits_tool_call
                if tc not in fx.tool_calls:
                    raise FixtureError(f"visit {v.visit_id!r} emits unknown tool call {tc!r}")
                if tc in produced or tc in started:
                    raise FixtureError(
                        f"tool call {tc!r} is emitted more than once; a tool-call "
                        "identity is produced and consumed exactly once in this "
                        "fixture")
                spec = fx.tool_calls[tc]
                if spec.get("session_id") != v.session_id:
                    raise FixtureError(
                        f"tool call {tc!r} is declared for session "
                        f"{spec.get('session_id')!r} but emitted by {v.session_id!r}")

                # Ordering, corrected 2026-09-06. The tool must not begin until
                # the visit's GPU work has completed AND the idle phase has been
                # acknowledged -- parking is what frees the device for B, so a
                # tool that ran before the ACK would not be exercising the
                # workflow under test at all. Earlier revisions completed
                # retrieval first and signalled idle afterwards.
                events.append(Event(OP_SIGNAL, v.session_id, {
                    "phase": PHASE_IO_WAIT,
                    "ack_wait_ms": fx.phase_ack_ms if fx.phase_ack_ms is not None else "unset"}))
                parked.add(v.session_id)
                events.append(Event(OP_TOOL_START, v.session_id, {
                    "tool_call": tc, "scripted": True,
                    "after": "IO_WAIT ack"}))
                started[tc] = v.session_id
        elif item in fx.tool_calls:
            raise FixtureError(
                f"order lists tool call {item!r} directly; tool calls are emitted "
                "by a visit via emits_tool_call so that GPU work provably completes first")
        else:
            raise FixtureError(f"order item {item!r} is neither a visit nor a tool call")

    for sid in fx.sessions:
        if sid in opened:
            events.append(Event(OP_CLOSE, sid, {"releases": "owned session resources"}))
            closed.add(sid)

    unconsumed = sorted(set(started) - consumed)
    if unconsumed:
        raise FixtureError(
            f"tool call(s) {unconsumed} started but never appended to a visit")
    return events


def check_coverage(fx: Fixture, events: Sequence[Event]) -> None:
    """The fixture must actually exercise the workflow it claims to describe."""
    if len(fx.sessions) < 2:
        raise FixtureError("workflow needs at least two sessions")
    a = fx.sessions[0]
    a_visits = [e for e in events if e.op == OP_VISIT and e.session_id == a]
    if len(a_visits) < 2:
        raise FixtureError(f"session {a!r} needs at least two visits")
    first, last = events.index(a_visits[0]), events.index(a_visits[-1])
    between = {e.session_id for e in events[first + 1:last]
               if e.op == OP_VISIT and e.session_id != a}
    if not between:
        raise FixtureError(
            "another session must execute between the first and last visit of "
            f"{a!r}; that interleaving is the workflow under test")
    if not any(e.detail.get("appends_tool_result") for e in a_visits):
        raise FixtureError(f"a follow-up visit of {a!r} must consume a tool result")


def require_service_objective(fx: Fixture) -> Dict[str, Any]:
    if not fx.service_objective:
        raise ApprovalError(
            "benchmark mode needs an approved client-visible response objective "
            "(service_objective), and the fixture carries none. The master plan's "
            "section 7.2 leaves it UNSET and it is the owner's to set: it must "
            "come from an application requirement or an explicitly chosen "
            "engineering target, never invented here.")
    return fx.service_objective


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fixture", required=True, type=Path)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true",
                      help="validate and print the public operation order")
    mode.add_argument("--benchmark", action="store_true",
                      help="refuses: requires approvals that do not exist yet")
    a = ap.parse_args(argv)

    try:
        fx = load_fixture(a.fixture)
        events = enumerate_events(fx)
        check_coverage(fx, events)
    except FixtureError as exc:
        print(f"FIXTURE ERROR: {exc}", file=sys.stderr)
        return 2

    if a.benchmark:
        try:
            require_service_objective(fx)
        except ApprovalError as exc:
            print(f"REFUSED: {exc}", file=sys.stderr)
            return 3
        print("REFUSED: benchmark mode is not implemented in this preparation "
              "packet. Timing requires GPU authorization and approved comparators.",
              file=sys.stderr)
        return 3

    print(f"fixture      {a.fixture}")
    print(f"identity     {fx.identity[:16]}  (sha256 of normalised content)")
    print(f"sessions     {', '.join(fx.sessions)}")
    print(f"corpus       {len(fx.corpus)} documents")
    print(f"objective    {fx.service_objective or 'UNSET (owner decision; benchmark refuses)'}")
    print(f"phase ack    {fx.phase_ack_ms if fx.phase_ack_ms is not None else 'unset'} ms")
    print("\npublic operation order (SCRIPTED tool choice; synthetic fixture):")
    for i, e in enumerate(events, 1):
        print(f"  {i:2d}. {e}")
    tool_events = [e for e in events if e.op == OP_TOOL_END]
    print(f"\n{len(events)} operations, {len(tool_events)} tool call(s) returning "
          f"real selected document text.")
    print("This is a validated plan, not an execution. No model was loaded and no "
          "GPU was touched.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
