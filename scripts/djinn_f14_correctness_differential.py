"""F14: does the contract prevent failures conventional checkpointing produces?

Implements `experiments/djinn_f14_correctness_differential_v1.md`.

Three defect classes, each one this project actually encountered and recorded:

* **D1** silent alias-topology loss on restore;
* **D2** wrong weights served under a name-keyed model cache;
* **D3** a training step applied twice when an acknowledgement is lost.

The baseline is `torch.save` / `load_state_dict` plus ordinary session handling,
written the way a competent engineer would write it under deadline. It is **not**
a strawman: D1's baseline saves the live objects in one file, which `torch.save`
records with shared storages intact; D2's cache keys on name *and* revision;
D3's client retries because that is what an at-least-once channel does.

What each baseline lacks is the specific defence under test, because a baseline
with that defence bolted on is just Djinn with extra steps. **The claim is about
what the default path gets you, and whether the failure is silent** — not about
what a sufficiently careful engineer could achieve.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import warnings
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


def _partition(tensors: dict[str, torch.Tensor]) -> list[tuple[str, ...]]:
    groups: dict[int, list[str]] = {}
    for name in sorted(tensors):
        storage = tensors[name].untyped_storage()
        if storage.nbytes() == 0:
            continue
        groups.setdefault(storage.data_ptr(), []).append(name)
    return sorted(tuple(sorted(v)) for v in groups.values())


# ------------------------------------------------------------------ D1


def d1_identity_transition(*, tensors, metadata, inputs):
    return {"tensors": {k: v.detach() for k, v in tensors.items()},
            "metadata": metadata, "outputs": {}}


def differential_d1(device: torch.device) -> dict[str, Any]:
    """Alias topology across a checkpoint/restore, in two shapes.

    **D1a, intra-module.** An `nn.LSTM`'s eight parameters share one cuDNN flat
    buffer. Saved as a `state_dict` and reloaded into a fresh module, the sharing
    survives -- because a fresh `nn.LSTM` builds its *own* flat buffer and
    `load_state_dict` copies values into it. Topology here is a property of
    module construction, not of the checkpoint. **This is not a differential and
    is reported as such**; my initial premise that it would be was wrong.

    **D1b, cross-component.** The aliases this project actually lost span
    *objects*: in a replay buffer, `memory[i].next_state` IS `memory[i+1].state`,
    and the agent's current state IS `memory[-1].next_state`. No single
    `state_dict` covers that, and the ordinary idiom -- separate components,
    moved or saved separately -- gives each its own memo and severs the sharing.
    That is verbatim the v3 DQN defect (memo O1).
    """
    torch.manual_seed(SEED)

    # ---- D1a: intra-module ----
    lstm = torch.nn.LSTM(64, 64, num_layers=2).to(device)
    if device.type == "cuda":
        lstm.flatten_parameters()
    native_a = {n: p.detach() for n, p in lstm.named_parameters()}
    buffer = io.BytesIO()
    torch.save(lstm.state_dict(), buffer)
    buffer.seek(0)
    fresh = torch.nn.LSTM(64, 64, num_layers=2).to(device)
    fresh.load_state_dict(torch.load(buffer, map_location=device))
    conv_a = {n: p.detach() for n, p in fresh.named_parameters()}
    d1a_failed = _partition(conv_a) != _partition(native_a)

    # ---- D1b: cross-component, on CPU so the device move is the ordinary one ----
    chain = [torch.full((4,), float(i)) for i in range(6)]
    # transition i holds (state=chain[i], next_state=chain[i+1]); the agent's
    # current state IS the last next_state -- one object, two owners.
    memory = [{"state": chain[i], "next_state": chain[i + 1]} for i in range(5)]
    current = chain[5]
    native_b = {f"mem.{i}.{k}": v for i, t in enumerate(memory) for k, v in t.items()}
    native_b["current"] = current
    native_b_partition = _partition(native_b)

    # conventional: components saved and restored separately. Two files for a
    # replay buffer and the agent state is entirely ordinary in RL codebases.
    buf_io, state_io = io.BytesIO(), io.BytesIO()
    torch.save(memory, buf_io)
    torch.save({"current": current}, state_io)
    buf_io.seek(0); state_io.seek(0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r_memory = torch.load(buf_io)
        r_current = torch.load(state_io)["current"]
        conv_warned = [str(w.message) for w in caught]
    conv_b = {f"mem.{i}.{k}": v for i, t in enumerate(r_memory) for k, v in t.items()}
    conv_b["current"] = r_current
    conv_b_partition = _partition(conv_b)
    conv_b_values_equal = all(torch.equal(conv_b[n], native_b[n]) for n in native_b)
    d1b_failed = conv_b_partition != native_b_partition

    # Djinn: one continuation over the whole structure.
    store = PersistentStateStore(device=torch.device("cpu"))
    registry = TransitionRegistry()
    spec = registry.register(name="d1_identity", implementation=d1_identity_transition,
                             input_schema={}, output_schema={})
    bundle = build_continuation(session_id="d1", continuation_id="c",
                                tensors=native_b, metadata={"step": 0})
    ids, versions = seed_continuation(store, session_id="d1", bundle=bundle)
    execute_registered_transition(
        store=store, registry=registry,
        request={"session_id": "d1", "continuation_id": "c", "transition_id": "t0",
                 "transition_digest": spec.digest, "schema_version": spec.schema_version,
                 "continuation_states": ids, "expected_versions": versions, "inputs": {}})
    djinn_b, _ = restore_continuation(
        read_continuation(store, session_id="d1", state_ids=ids))
    djinn_b_partition = _partition(djinn_b)

    return {
        "differential": "D1 alias topology across checkpoint/restore",
        "D1a_intra_module": {
            "note": "state_dict into a fresh module; topology comes from module "
                    "construction, so sharing survives",
            "native_groups": len(_partition(native_a)),
            "conventional_groups": len(conv_a and _partition(conv_a)),
            "conventional_failed": d1a_failed,
            "counts_as_differential": False,
        },
        "D1b_cross_component": {
            "note": "aliases spanning objects; components saved separately, the "
                    "ordinary idiom, gives each its own memo",
            "native_groups": len(native_b_partition),
            "conventional_groups": len(conv_b_partition),
            "conventional_values_identical": conv_b_values_equal,
            "conventional_failed": d1b_failed,
            "conventional_silent": d1b_failed and not conv_warned,
            "conventional_warnings": conv_warned,
            "djinn_groups": len(djinn_b_partition),
            "djinn_preserved": djinn_b_partition == native_b_partition,
        },
        "conventional_failed": d1b_failed,
        "conventional_silent": d1b_failed and not conv_warned,
        "djinn_preserved": djinn_b_partition == native_b_partition,
        "counts_as_differential": bool(
            d1b_failed and not conv_warned
            and djinn_b_partition == native_b_partition),
    }


# ------------------------------------------------------------------ D2


def differential_d2(device: torch.device) -> dict[str, Any]:
    """Two models, same name and revision, different weights."""
    torch.manual_seed(SEED)
    model_a = torch.nn.Linear(32, 32).to(device)
    torch.manual_seed(SEED + 1)
    model_b = torch.nn.Linear(32, 32).to(device)
    assert not torch.equal(model_a.weight, model_b.weight)

    # --- conventional arm: a cache keyed on (name, revision). This is the
    # ordinary idiom -- it is how HF-style hubs are addressed -- and it is not
    # obviously wrong until two artefacts share a coordinate.
    # The realistic shape: weights are updated in place -- a fine-tune, a merged
    # adapter, a re-pushed tag -- while the coordinate stays the same. A cache
    # keyed on (name, revision) has no way to notice, and serves the stale copy.
    cache: dict[tuple[str, str], torch.nn.Module] = {}
    key = ("acme/model", "v1")
    cache[key] = model_a                       # warmed with the old weights
    current_weights = model_b.state_dict()     # the artefact was updated in place
    served = cache[key]                        # a later request at the same coordinate
    wrong_served = not torch.equal(served.weight, current_weights["weight"])

    # --- Djinn arm: content-addressed identity ---
    from djinn.server.model_cache_v23 import digest_state_dict

    digest_a = digest_state_dict(model_a.state_dict())
    digest_b = digest_state_dict(current_weights)
    separates = digest_a != digest_b
    identical_still_collides = digest_a == digest_state_dict(model_a.state_dict())

    return {
        "differential": "D2 wrong weights under a name-keyed cache",
        "same_coordinate": list(key),
        "conventional_served_wrong_weights": wrong_served,
        "conventional_failed": wrong_served,
        "conventional_silent": wrong_served,  # a dict lookup cannot warn
        "djinn_digest_separates": separates,
        "djinn_identical_content_still_shares": identical_still_collides,
        "counts_as_differential": bool(wrong_served and separates),
    }


# ------------------------------------------------------------------ D3

_D3_LR = 0.5


def d3_sgd_transition(*, tensors, metadata, inputs):
    """One in-place SGD step. Deterministic, so a double application is visible."""
    weight = tensors["weight"]
    grad = torch.ones_like(weight)
    return {"tensors": {"weight": weight - _D3_LR * grad},
            "metadata": {"step": int(metadata["step"]) + 1},
            "outputs": {"step": int(metadata["step"]) + 1}}


def differential_d3(device: torch.device) -> dict[str, Any]:
    """The client's acknowledgement is lost and it retries. Once, or twice?"""
    start = torch.zeros(8, device=device)
    expected_once = start - _D3_LR   # exactly one step

    # --- conventional arm: apply, lose the ack, retry. There is no server-side
    # record of what was already applied, so the retry re-executes.
    conventional = start.clone()
    for _attempt in range(2):        # first attempt + retry after a lost ack
        conventional = conventional - _D3_LR * torch.ones_like(conventional)
    conventional_double = not torch.allclose(conventional, expected_once)

    # --- Djinn arm: the same request submitted twice ---
    store = PersistentStateStore(device=device)
    registry = TransitionRegistry()
    spec = registry.register(name="d3_sgd", implementation=d3_sgd_transition,
                             input_schema={}, output_schema={"step": "int"})
    bundle = build_continuation(session_id="d3", continuation_id="c",
                               tensors={"weight": start}, metadata={"step": 0})
    ids, versions = seed_continuation(store, session_id="d3", bundle=bundle)
    request = {"session_id": "d3", "continuation_id": "c", "transition_id": "t0",
               "transition_digest": spec.digest, "schema_version": spec.schema_version,
               "continuation_states": ids, "expected_versions": versions, "inputs": {}}
    first = execute_registered_transition(store=store, registry=registry, request=request)
    second = execute_registered_transition(store=store, registry=registry, request=request)
    djinn_tensors, djinn_meta = restore_continuation(
        read_continuation(store, session_id="d3", state_ids=ids), device=device)
    djinn_once = torch.allclose(djinn_tensors["weight"], expected_once)

    return {
        "differential": "D3 double-applied step under retry",
        "expected_after_one_step": float(expected_once[0]),
        "conventional_result": float(conventional[0]),
        "conventional_double_applied": conventional_double,
        "conventional_failed": conventional_double,
        "conventional_silent": conventional_double,  # nothing raises
        "djinn_result": float(djinn_tensors["weight"][0]),
        "djinn_step_metadata": int(djinn_meta["step"]),
        "djinn_applied_once": djinn_once,
        "djinn_replayed_receipt": first["outputs"] == second["outputs"],
        "counts_as_differential": bool(conventional_double and djinn_once),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    results = [differential_d1(device), differential_d2(device), differential_d3(device)]
    record = {
        "schema": "djinn-f14-correctness-differential-v1",
        "protocol": "experiments/djinn_f14_correctness_differential_v1.md",
        "device": str(device), "torch": torch.__version__,
        "fairness_note": (
            "baselines are ordinary idioms, not strawmen; the claim is about what "
            "the default path yields and whether the failure is silent, never that "
            "conventional tooling cannot be made correct by hand"),
        "differentials": results,
        "counted": sum(1 for r in results if r["counts_as_differential"]),
        "of": len(results),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2, sort_keys=True, default=str))

    for r in results:
        print(f"--- {r['differential']}")
        print(f"    conventional failed : {r['conventional_failed']}")
        print(f"    silent              : {r['conventional_silent']}")
        djinn_key = next(k for k in r if k.startswith("djinn_") and isinstance(r[k], bool))
        print(f"    djinn                : {djinn_key}={r[djinn_key]}")
        print(f"    counts               : {r['counts_as_differential']}")
    print(f"\n{record['counted']} of {record['of']} differentials counted")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
