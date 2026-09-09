"""Reproduce every failing Section 9 blocker of the integration decision memo.

Run this before and after a Phase A repair. Each probe deliberately performs the
unsafe operation and reports whether the contract refused it. A blocker is
repaired when its verdict flips to PASS here *and* a regression test pins it.

    CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python scripts/djinn_section9_blocker_probe.py
"""
import json
import sys

import torch

from djinn.core.continuation_bundle import build_continuation
from djinn.core.transition_registry import TransitionRegistry
from djinn.server.persistent_state_store import PersistentStateStore
from djinn.server.registered_transition import (
    execute_registered_transition, join_continuation, read_continuation,
    seed_continuation, split_continuation,
)

R = {}
IN = {"delta": "float"}
OUT = {"applied": "float"}


def bump(*, tensors, metadata, inputs):
    delta = float(inputs["delta"])
    for v in tensors.values():
        v.add_(delta)
    meta = dict(metadata or {})
    meta["step"] = int(meta.get("step", 0)) + 1
    return {"tensors": tensors, "metadata": meta, "outputs": {"applied": delta}}


def _setup(session="sess-1", cont="cont-1"):
    store = PersistentStateStore(device=torch.device("cpu"))
    reg = TransitionRegistry()
    spec = reg.register(name="bump", implementation=bump,
                        input_schema=IN, output_schema=OUT)
    base = torch.zeros(8, dtype=torch.float32)
    bundle = build_continuation(session_id=session, continuation_id=cont,
                                tensors={"l": base[:4], "r": base[4:]},
                                metadata={"step": 0})
    ids, vers = seed_continuation(store, session_id=session, bundle=bundle)
    return store, reg, spec, ids, vers


def req(spec, ids, vers, tid, delta, session="sess-1", cont="cont-1"):
    return {"session_id": session, "continuation_id": cont, "transition_id": tid,
            "transition_digest": spec.digest, "schema_version": spec.schema_version,
            "continuation_states": ids, "expected_versions": vers,
            "inputs": {"delta": delta}}


# ---- Blocker 1: replay must bind the complete request, not just the transition
def blocker1():
    store, reg, spec, ids, vers = _setup()
    r1 = execute_registered_transition(store=store, registry=reg,
                                       request=req(spec, ids, vers, "op-1", 1.0))
    # Same session + same operation ID, DIFFERENT input. A correct contract must
    # reject this as a collision; replaying the first outcome is the blocker.
    collided, replayed, outputs = False, None, None
    try:
        r2 = execute_registered_transition(store=store, registry=reg,
                                           request=req(spec, ids, vers, "op-1", 999.0))
        replayed, outputs = r2.get("replayed"), r2.get("outputs")
    except Exception as exc:
        collided = type(exc).__name__ == "StateTransitionCollision"
        outputs = f"{type(exc).__name__}: {str(exc)[:90]}"
    # An identical resubmission must still replay, or retries break.
    r3 = execute_registered_transition(store=store, registry=reg,
                                       request=req(spec, ids, vers, "op-1", 1.0))
    return {
        "different_input_rejected_as_collision": collided,
        "different_input_silently_replayed": bool(replayed),
        "detail": outputs,
        "identical_resubmission_still_replays": bool(r3.get("replayed")),
        "verdict": "PASS" if (collided and r3.get("replayed")) else "FAIL",
    }


# ---- Blocker 2: stored bundle must bind request/session/continuation identity
def blocker2():
    store, reg, spec, ids, vers = _setup(session="sess-1", cont="cont-1")
    # Overwrite the stored continuation with a bundle that claims a DIFFERENT
    # session and continuation, then execute as sess-1.
    other = build_continuation(session_id="ATTACKER", continuation_id="OTHER",
                               tensors={"l": torch.zeros(4), "r": torch.zeros(4)},
                               metadata={"step": 0})
    from djinn.server.registered_transition import continuation_state_values
    vals = continuation_state_values(other, device=store.device)
    for key, sid in ids.items():
        store.write(state_id=sid, session_id="sess-1", tensor=vals[key])
    v2 = {sid: store.read_versioned(state_id=sid, session_id="sess-1")[1]
          for sid in ids.values()}
    try:
        execute_registered_transition(store=store, registry=reg,
                                      request=req(spec, ids, v2, "op-2", 1.0))
        accepted, err = True, None
    except Exception as exc:
        accepted, err = False, f"{type(exc).__name__}: {str(exc)[:140]}"
    # The refusal must be about identity, not an unrelated missing field.
    identity_refusal = (not accepted) and "declares session" in (err or "")
    return {
        "foreign_identity_bundle_accepted": accepted,
        "error": err,
        "refused_for_identity_mismatch": identity_refusal,
        "verdict": "PASS" if identity_refusal else "FAIL",
    }


# ---- Blocker 5: arm separation where nested mutable state is shared
def blocker5():
    sys.path.insert(0, "scripts")
    from djinn_six_natural_workloads_v2 import ArmRecord, run_oracle, rng_snapshot
    shared_child = torch.nn.Linear(4, 4)

    class Wrapper(torch.nn.Module):
        def __init__(self, child):
            super().__init__()
            self.child = child

    a, b = Wrapper(shared_child), Wrapper(shared_child)  # distinct roots, shared child
    snap = rng_snapshot()
    oracle = run_oracle(
        ArmRecord(roots={"m": a}, outputs=[1.0], rng=snap, metadata={}),
        ArmRecord(roots={"m": b}, outputs=[1.0], rng=snap, metadata={}),
    )
    return {
        "roots_are_distinct_objects": a is not b,
        "nested_child_is_shared": a.child is b.child,
        "arm_independence": oracle["arm_independence"],
        "oracle_passed": oracle["passed"],
        "verdict": "FAIL" if oracle["passed"] else "PASS",
    }


# ---- Blocker 8: bounds must apply before hostile parsing/allocation
def blocker8():
    bundle = build_continuation(session_id="s", continuation_id="c",
                                tensors={"x": torch.zeros(4)})
    manifest, payload = split_continuation(bundle)
    # A hostile manifest is fully json.loads()-ed before any size bound applies.
    hostile = b'{"a":' + b"[" * 200000 + b"]" * 200000 + b"}"
    # Judge behaviour, not source order: a bounded refusal is the requirement,
    # a parser blowing its stack is the failure.
    bounded = False
    try:
        join_continuation(hostile, payload)
        outcome = "accepted (no bound at all)"
    except RecursionError:
        outcome = "RecursionError from the parser, not a bound"
    except Exception as exc:
        outcome = f"{type(exc).__name__}: {str(exc)[:90]}"
        bounded = type(exc).__name__ == "InvalidContinuationBundle"
    # An oversized manifest must also be refused before it is parsed.
    oversized_bounded = False
    try:
        join_continuation(b"{" + b" " * (64 * 1024 * 1024 + 1), payload)
    except Exception as exc:
        oversized_bounded = type(exc).__name__ == "InvalidContinuationBundle"
    return {
        "hostile_manifest_bytes": len(hostile),
        "nesting_outcome": outcome,
        "nesting_refused_by_a_bound": bounded,
        "oversize_refused_by_a_bound": oversized_bounded,
        "verdict": "PASS" if (bounded and oversized_bounded) else "FAIL",
    }


for name, fn in [("blocker1_request_identity", blocker1),
                 ("blocker2_bundle_session_binding", blocker2),
                 ("blocker5_nested_arm_sharing", blocker5),
                 ("blocker8_bounds_before_parsing", blocker8)]:
    try:
        R[name] = fn()
    except Exception as exc:
        R[name] = {"probe_error": f"{type(exc).__name__}: {exc}", "verdict": "NOT TESTED"}

json.dump(R, sys.stdout, indent=2, default=str)
print()
