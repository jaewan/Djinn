"""G3: does composing DCP + a content hash + an idempotency key leave a seam?

Implements `experiments/djinn_g3_composed_seam_v1.md`.

The composed baseline gets **every individual defence** from F14, and on the
state axis it gets the strongest option G1 found (`torch.save` in a single call,
which preserves aliasing). The question is whether having the three properties
*separately* is the same as having them *jointly*.

Two seams:

* **S1** the idempotency key does not cover which state the request expected;
* **S2** the model hash validates the model and the checkpoint validates the
  state, and nothing ties them to each other.

S2 is written to be able to fail **against Djinn**. Nothing obvious binds a
continuation to the transition that produced it, so Djinn may well accept a
continuation executed under a differently-bound transition. If so that is a gap
in Djinn and is recorded as one.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from djinn.core.continuation_bundle import build_continuation, restore_continuation
from djinn.core.transition_registry import TransitionRegistry
from djinn.server.persistent_state_store import PersistentStateStore
from djinn.server.registered_transition import (
    execute_registered_transition,
    read_continuation,
    seed_continuation,
)

SEED = 2026081521
_MODEL_SCALE = 1.0


# --------------------------------------------------------- composed baseline


class ComposedBaseline:
    """State + identity + execution, assembled from three ordinary mechanisms."""

    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}
        self.model_hashes: dict[str, str] = {}
        self.idempotency: dict[str, Any] = {}   # key -> stored result

    # -- state: torch.save in ONE call, the strongest option G1 found --
    def save_state(self, name: str, structure: dict[str, torch.Tensor]) -> None:
        buffer = io.BytesIO()
        torch.save(structure, buffer)
        self.blobs[name] = buffer.getvalue()

    def load_state(self, name: str) -> dict[str, torch.Tensor]:
        return torch.load(io.BytesIO(self.blobs[name]))

    # -- identity: a content hash of the weights, checked before serving --
    @staticmethod
    def hash_model(state_dict: dict[str, torch.Tensor]) -> str:
        hasher = hashlib.sha256()
        for key in sorted(state_dict):
            value = state_dict[key].detach().cpu().contiguous()
            hasher.update(key.encode())
            hasher.update(value.numpy().tobytes())
        return hasher.hexdigest()

    def register_model(self, name: str, state_dict) -> None:
        self.model_hashes[name] = self.hash_model(state_dict)

    def verify_model(self, name: str, state_dict) -> bool:
        return self.model_hashes[name] == self.hash_model(state_dict)

    # -- execution: an idempotency key so a retry does not re-execute --
    def submit(self, key: str, compute) -> tuple[Any, bool]:
        if key in self.idempotency:
            return self.idempotency[key], True     # replayed
        result = compute()
        self.idempotency[key] = result
        return result, False


# --------------------------------------------------------------- S1


def seam_s1() -> dict[str, Any]:
    """Same idempotency key, genuinely different request."""
    baseline = ComposedBaseline()
    state = {"w": torch.zeros(4)}

    # The key is the operation id -- the ordinary choice, and the one this
    # project itself made (Section 9 blocker 1).
    first, replayed_1 = baseline.submit(
        "step-47", lambda: {"applied_delta": 1.0, "w": state["w"] - 1.0})
    # A retry of "step-47" whose inputs legitimately differ: the batch was
    # resampled, a hyperparameter moved, the caller recomputed the delta.
    second, replayed_2 = baseline.submit(
        "step-47", lambda: {"applied_delta": 99.0, "w": state["w"] - 99.0})

    baseline_wrong = replayed_2 and second["applied_delta"] != 99.0

    # --- Djinn: the receipt is keyed on the COMPLETE request ---
    device = torch.device("cpu")
    store = PersistentStateStore(device=device)
    registry = TransitionRegistry()
    spec = registry.register(name="g3_step", implementation=g3_delta_transition,
                             input_schema={"delta": "float"},
                             output_schema={"applied_delta": "float"})
    bundle = build_continuation(session_id="g3", continuation_id="c",
                                tensors={"w": torch.zeros(4)}, metadata={"step": 0})
    ids, versions = seed_continuation(store, session_id="g3", bundle=bundle)
    base_request = {"session_id": "g3", "continuation_id": "c",
                    "transition_id": "step-47", "transition_digest": spec.digest,
                    "schema_version": spec.schema_version,
                    "continuation_states": ids, "expected_versions": versions}
    execute_registered_transition(store=store, registry=registry,
                                  request={**base_request, "inputs": {"delta": 1.0}})
    try:
        execute_registered_transition(
            store=store, registry=registry,
            request={**base_request, "inputs": {"delta": 99.0}})
        djinn_outcome = "ACCEPTED (no collision raised)"
        djinn_refused = False
    except Exception as exc:
        djinn_outcome = f"{type(exc).__name__}: {str(exc)[:140]}"
        djinn_refused = True

    return {
        "seam": "S1 idempotency key does not cover the request",
        "baseline_replayed_a_different_request": bool(baseline_wrong),
        "baseline_returned_delta": second["applied_delta"],
        "baseline_requested_delta": 99.0,
        "baseline_silent": bool(baseline_wrong),
        "djinn_outcome": djinn_outcome,
        "djinn_refused": djinn_refused,
        "seam_counts": bool(baseline_wrong and djinn_refused),
    }


def g3_delta_transition(*, tensors, metadata, inputs):
    delta = float(inputs["delta"])
    return {"tensors": {"w": tensors["w"] - delta},
            "metadata": {"step": int(metadata["step"]) + 1},
            "outputs": {"applied_delta": delta}}


# --------------------------------------------------------------- S2


def g3_model_transition(*, tensors, metadata, inputs):
    """Scales by a bound module-level constant -- the 'model' for this test."""
    return {"tensors": {"w": tensors["w"] * _MODEL_SCALE},
            "metadata": {"step": int(metadata["step"]) + 1},
            "outputs": {"scale": float(_MODEL_SCALE)}}


def seam_s2() -> dict[str, Any]:
    """State produced under model M1, restored into a path running M2.

    Both local checks pass: the model is what it claims to be, and the checkpoint
    is a valid checkpoint. Nothing checks the pairing.
    """
    global _MODEL_SCALE
    torch.manual_seed(SEED)
    m1 = torch.nn.Linear(4, 4)
    torch.manual_seed(SEED + 1)
    m2 = torch.nn.Linear(4, 4)

    baseline = ComposedBaseline()
    baseline.register_model("M1", m1.state_dict())
    baseline.register_model("M2", m2.state_dict())

    # state produced while running M1
    state_under_m1 = {"w": torch.ones(4) * 3.0, "produced_by": torch.tensor([1.0])}
    baseline.save_state("ckpt", state_under_m1)

    # later: a serving path running M2 loads that checkpoint.
    m2_ok = baseline.verify_model("M2", m2.state_dict())      # the model is M2: true
    loaded = baseline.load_state("ckpt")                       # a valid checkpoint
    loaded_ok = torch.equal(loaded["w"], state_under_m1["w"])  # loads correctly
    baseline_accepted = m2_ok and loaded_ok                    # both checks pass

    # --- Djinn: is a continuation bound to the transition that produced it? ---
    device = torch.device("cpu")
    store = PersistentStateStore(device=device)
    registry = TransitionRegistry()
    _MODEL_SCALE = 2.0
    spec_m1 = registry.register(name="g3_model", implementation=g3_model_transition,
                                input_schema={}, output_schema={"scale": "float"},
                                binds={"model": "M1"})
    bundle = build_continuation(session_id="g3s2", continuation_id="c",
                                tensors={"w": torch.ones(4) * 3.0},
                                metadata={"step": 0})
    ids, versions = seed_continuation(store, session_id="g3s2", bundle=bundle)
    receipt = execute_registered_transition(
        store=store, registry=registry,
        request={"session_id": "g3s2", "continuation_id": "c",
                 "transition_id": "t0", "transition_digest": spec_m1.digest,
                 "schema_version": spec_m1.schema_version,
                 "continuation_states": ids, "expected_versions": versions,
                 "inputs": {}})
    versions = {s: receipt["versions"][s] for s in ids.values()}

    # a DIFFERENT transition, bound to a different model, over the SAME state
    registry_2 = TransitionRegistry()
    spec_m2 = registry_2.register(name="g3_model", implementation=g3_model_transition,
                                  input_schema={}, output_schema={"scale": "float"},
                                  binds={"model": "M2"})
    digests_differ = spec_m1.digest != spec_m2.digest
    try:
        execute_registered_transition(
            store=store, registry=registry_2,
            request={"session_id": "g3s2", "continuation_id": "c",
                     "transition_id": "t1", "transition_digest": spec_m2.digest,
                     "schema_version": spec_m2.schema_version,
                     "continuation_states": ids, "expected_versions": versions,
                     "inputs": {}})
        djinn_outcome = "ACCEPTED - the continuation is not bound to the transition that produced it"
        djinn_refused = False
    except Exception as exc:
        djinn_outcome = f"{type(exc).__name__}: {str(exc)[:140]}"
        djinn_refused = True

    return {
        "seam": "S2 state and identity each valid, mutually inconsistent",
        "baseline_model_check_passed": bool(m2_ok),
        "baseline_checkpoint_load_passed": bool(loaded_ok),
        "baseline_accepted_the_pairing": bool(baseline_accepted),
        "baseline_silent": bool(baseline_accepted),
        "djinn_transition_digests_differ": bool(digests_differ),
        "djinn_outcome": djinn_outcome,
        "djinn_refused": djinn_refused,
        "seam_counts": bool(baseline_accepted and djinn_refused),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    seams = [seam_s1(), seam_s2()]
    counted = sum(1 for s in seams if s["seam_counts"])
    if counted == 2:
        verdict = "conjunction is necessary: composition is not equivalent"
    elif counted == 1:
        verdict = ("partial: one seam only; the contribution is narrower than "
                   "'correct state migration' and must be stated as such")
    else:
        verdict = "composition suffices for both seams; C3 is not a contribution here"

    record = {
        "schema": "djinn-g3-composed-seam-v1",
        "protocol": "experiments/djinn_g3_composed_seam_v1.md",
        "baseline": "torch.save single call + sha256 weight hash + idempotency key",
        "seams": seams, "counted": counted, "of": len(seams), "verdict": verdict,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2, sort_keys=True, default=str))

    for s in seams:
        print(f"--- {s['seam']}")
        print(f"    baseline accepted silently : {s['baseline_silent']}")
        print(f"    djinn refused              : {s['djinn_refused']}")
        print(f"      {s['djinn_outcome'][:150]}")
        print(f"    counts                     : {s['seam_counts']}")
    print(f"\n{counted} of {len(seams)} seams counted")
    print(f"VERDICT: {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
