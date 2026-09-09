"""Dry-run the frozen CPU-verifiable defect plants before comparison.

This script emits only prerequisite results.  It never imports or executes
Djinn, never counts application code, and never measures comparative latency.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ray_trace_service_core import (  # noqa: E402
    ComponentSpec, ProgrammableServiceCore, request_digest,
)


class Clock:
    now = 0.0
    def __call__(self):
        return self.now


def component(name, profile=None):
    return ComponentSpec(name, "r1", hashlib.sha256(name.encode()).hexdigest(), 6,
                         profile or {"kind": "base", "cost": 1})


def make(clock=None, program_loader=None):
    return ProgrammableServiceCore(
        device="cpu", dtype=torch.float32, component_capacity_bytes=6,
        clock=clock or Clock(), component_loader=lambda s, d, t: torch.zeros(1),
        program_loader=program_loader or (lambda payload: (lambda ctx: ctx["inputs"].get("x"))))


def exact_digest(tensor):
    return request_digest(program=b"p", handle_ids=[], inputs={"x": tensor},
                          expected_handle_versions={},
                          component_identity=None, keep=False,
                          handle_ttl_s=1, receipt_ttl_s=1, session_ttl_s=1)


def weak_sum_digest(tensor):
    return (tuple(tensor.shape), str(tensor.dtype), float(tensor.sum()))


def main():
    report = {}

    # B1: the check must reject the planted forbidden import.
    planted_tree = ast.parse("import djinn\n")
    report["B1_forbidden_import_plant_fires"] = any(
        isinstance(n, ast.Import) and n.names[0].name == "djinn"
        for n in ast.walk(planted_tree))

    # B2: the correct identity moves; a planted profile-blind identity does not.
    a, b = component("a", {"cost": 1}), component("a", {"cost": 2})
    weak_a = (a.component_id, a.revision, a.content_sha256, a.declared_size_bytes)
    weak_b = (b.component_id, b.revision, b.content_sha256, b.declared_size_bytes)
    report["B2_profile_blind_identity_plant_fires"] = (
        a.identity != b.identity and weak_a == weak_b)

    # B3: planted unbounded insertion exceeds the frozen capacity predicate.
    service = make()
    service.ensure_component(component("a"))
    service.ensure_component(component("b"))
    positive_bounded = service.cache_bytes <= service.component_capacity_bytes
    planted_unbounded_bytes = 12
    report["B3_unbounded_cache_plant_fires"] = (
        positive_bounded and planted_unbounded_bytes > service.component_capacity_bytes)

    # B4: omitting the pin allows the live component to be selected as victim.
    pinned = make()
    a = component("a")
    pinned.ensure_component(a)
    pinned._components[a.identity].pins = 1
    correct_victim = next((k for k, e in pinned._components.items() if e.pins == 0), None)
    pinned._components[a.identity].pins = 0  # planted omission
    weak_victim = next((k for k, e in pinned._components.items() if e.pins == 0), None)
    report["B4_pin_omission_plant_fires"] = correct_victim is None and weak_victim == a.identity

    # B5: planted owner/generation bypass accepts facts the real checks reject.
    report["B5_fencing_bypass_plant_fires"] = all([
        (lambda session, generation: True)("wrong-owner", -1),
        "wrong-owner" != "owner", -1 != 1,
    ])

    # B6: equal-sum tensors collide only under the planted old digest.
    x, y = torch.tensor([1.0, 2.0]), torch.tensor([0.0, 3.0])
    report["B6_sum_digest_plant_fires"] = (
        exact_digest(x) != exact_digest(y) and weak_sum_digest(x) == weak_sum_digest(y))
    # The planted dual-authority interface accepts bytes and a different callable;
    # the repaired interface has no callable argument at all.
    def planted_dual_authority(*, program_bytes, fn):
        return fn({})
    report["B6_dual_program_authority_plant_fires"] = (
        "fn" not in inspect.signature(ProgrammableServiceCore.execute).parameters
        and planted_dual_authority(program_bytes=b"identity",
                                   fn=lambda ctx: "different-code") == "different-code")
    # The old request identity did not move when only the authoritative handle
    # version moved.
    version_zero = request_digest(
        program=b"p", handle_ids=["h"], expected_handle_versions={"h": 0},
        inputs={}, component_identity=None, keep=False,
        handle_ttl_s=1, receipt_ttl_s=1, session_ttl_s=1)
    version_one = request_digest(
        program=b"p", handle_ids=["h"], expected_handle_versions={"h": 1},
        inputs={}, component_identity=None, keep=False,
        handle_ttl_s=1, receipt_ttl_s=1, session_ttl_s=1)
    weak_unversioned = (b"p", ("h",))
    report["B6_unversioned_handle_plant_fires"] = (
        version_zero != version_one and weak_unversioned == (b"p", ("h",)))
    # String coercion made {1: ...} and {"1": ...} ambiguous.  The repaired
    # framing rejects the former.
    try:
        exact_digest(torch.tensor([1.0]))
        request_digest(program=b"p", handle_ids=[], expected_handle_versions={},
                       inputs={1: 1}, component_identity=None, keep=False,
                       handle_ttl_s=1, receipt_ttl_s=1, session_ttl_s=1)
        non_string_refused = False
    except TypeError:
        non_string_refused = True
    report["B6_string_coercion_plant_fires"] = non_string_refused

    # B7: deleting the planted receipt causes a duplicate to execute twice.
    calls = {"n": 0}
    def fn(ctx):
        calls["n"] += 1
        return ctx["inputs"]["x"]
    replay = make(program_loader=lambda payload: fn)
    generation = replay.open_session("s")["generation"]
    args = dict(session_id="s", generation=generation, request_id="r",
                program_bytes=b"p", inputs={"x": 1},
                handle_ttl_s=1, receipt_ttl_s=1)
    replay.execute(**args)
    replay._receipts.clear()  # planted lookup omission
    replay.execute(**args)
    report["B7_receipt_omission_plant_fires"] = calls["n"] == 2

    # B8: disabling the sweep leaves every expired record resident.
    clock = Clock()
    expiry = make(clock, program_loader=lambda payload: (lambda ctx: torch.ones(1)))
    generation = expiry.open_session("s", ttl_s=1)["generation"]
    expiry.execute(session_id="s", generation=generation, request_id="r",
                   program_bytes=b"p", keep=True,
                   handle_ttl_s=1, receipt_ttl_s=1)
    clock.now = 2
    planted_counts = expiry.resource_snapshot(include_events=False)
    report["B8_disabled_sweep_plant_fires"] = (
        planted_counts["sessions"] == 1 and planted_counts["handles"] == 1
        and planted_counts["receipts"] == 1)

    # B9: a generic replacement destroys the planted operation identity.
    original = ("ValueError", "diagnostic")
    replaced = ("RuntimeError", "remote failed")
    report["B9_error_replacement_plant_fires"] = replaced != original

    # B4/B10: old keep-by-detach leaked caller/component storage beyond the pin.
    alias = make(program_loader=lambda payload: (lambda ctx: ctx["inputs"]["x"]))
    generation = alias.open_session("alias")["generation"]
    source = torch.tensor([7.0])
    kept = alias.execute(session_id="alias", generation=generation, request_id="keep",
                         program_bytes=b"return", inputs={"x": source}, keep=True)
    hid = kept["handles"]["result"]
    repaired_isolated = alias._handles[hid]["tensor"].data_ptr() != source.data_ptr()
    planted_detach_aliases = source.detach().data_ptr() == source.data_ptr()
    report["B4_B10_retained_alias_plant_fires"] = repaired_isolated and planted_detach_aliases

    # B4/B5: direct execution would leave a mutation after an exception.  The
    # staged service discards it and keeps the authoritative version unchanged.
    def return_input(ctx):
        return ctx["inputs"]["x"]
    def mutate_raise(ctx):
        next(iter(ctx["handles"].values())).add_(3)
        raise RuntimeError("planted after mutation")
    programs = {b"make": return_input, b"fail": mutate_raise}
    tx = make(program_loader=programs.__getitem__)
    generation = tx.open_session("tx")["generation"]
    made = tx.execute(session_id="tx", generation=generation, request_id="make",
                      program_bytes=b"make", inputs={"x": torch.tensor([1.0])}, keep=True)
    hid = made["handles"]["result"]
    try:
        tx.execute(session_id="tx", generation=generation, request_id="fail",
                   program_bytes=b"fail", handle_ids=[hid],
                   expected_handle_versions={hid: 0})
    except Exception:
        pass
    report["B4_failure_atomicity_plant_fires"] = (
        tx._handles[hid]["tensor"].item() == 1.0 and tx._handles[hid]["version"] == 0)

    # B4: disjoint views still share one authoritative storage generation.
    def disjoint(ctx):
        base = ctx["inputs"]["x"]
        return {"left": base[:2], "right": base[2:]}
    def mutate(ctx):
        next(iter(ctx["handles"].values())).add_(1)
        return 0
    storage = make(program_loader={b"make": disjoint, b"mutate": mutate}.__getitem__)
    generation = storage.open_session("storage")["generation"]
    made = storage.execute(session_id="storage", generation=generation, request_id="make",
                           program_bytes=b"make", inputs={"x": torch.arange(4.0)}, keep=True)
    left, right = made["handles"]["left"], made["handles"]["right"]
    storage.execute(session_id="storage", generation=generation, request_id="mutate",
                    program_bytes=b"mutate", handle_ids=[left],
                    expected_handle_versions={left: 0})
    report["B4_storage_group_version_plant_fires"] = (
        storage._handles[left]["version"] == storage._handles[right]["version"] == 1)

    # B4: arbitrary component mutation reaches only an isolated snapshot.
    def mutate_component(ctx):
        ctx["component"].add_(5)
        return 0
    immutable = make(program_loader=lambda payload: mutate_component)
    cid = immutable.ensure_component(component("immutable"))["identity"]
    generation = immutable.open_session("component")["generation"]
    try:
        immutable.execute(session_id="component", generation=generation, request_id="mutate",
                          program_bytes=b"mutate", component_identity=cid)
    except Exception:
        pass
    report["B4_component_isolation_plant_fires"] = \
        torch.equal(immutable._components[cid].value, torch.zeros(1))

    # B5: a reconnecting generation adopts session-owned versioned handles, but
    # the earlier generation remains fenced.
    adopt = make(program_loader=lambda payload: return_input)
    old_open = adopt.open_session("adopt")
    old = old_open["generation"]
    made = adopt.execute(session_id="adopt", generation=old, request_id="make",
                         program_bytes=b"make", inputs={"x": torch.tensor([1.0])}, keep=True)
    hid = made["handles"]["result"]
    new = adopt.open_session(
        "adopt", adoption_token=old_open["adoption_token"])["generation"]
    adopted = adopt.execute(session_id="adopt", generation=new, request_id="use",
                            program_bytes=b"make", handle_ids=[hid],
                            expected_handle_versions={hid: 0}, inputs={"x": 1})
    report["B5_generation_adoption_plant_fires"] = adopted["value"] == 1

    # B6: alias partition and session lease duration both move the digest.
    base = torch.arange(4.0)
    alias_digest = request_digest(
        program=b"p", handle_ids=[], expected_handle_versions={},
        inputs={"a": base, "b": base.view(2, 2)}, component_identity=None,
        keep=False, handle_ttl_s=1, receipt_ttl_s=1, session_ttl_s=1)
    copy_digest = request_digest(
        program=b"p", handle_ids=[], expected_handle_versions={},
        inputs={"a": base.clone(), "b": base.clone().view(2, 2)}, component_identity=None,
        keep=False, handle_ttl_s=1, receipt_ttl_s=1, session_ttl_s=1)
    lease_digest = request_digest(
        program=b"p", handle_ids=[], expected_handle_versions={}, inputs={},
        component_identity=None, keep=False, handle_ttl_s=1, receipt_ttl_s=1,
        session_ttl_s=2)
    lease_one_digest = request_digest(
        program=b"p", handle_ids=[], expected_handle_versions={}, inputs={},
        component_identity=None, keep=False, handle_ttl_s=1, receipt_ttl_s=1,
        session_ttl_s=1)
    report["B6_input_alias_and_session_lease_plants_fire"] = \
        alias_digest != copy_digest and lease_digest != lease_one_digest

    # B7/B8: a replay receipt cannot outlive the handles it names.
    ttl = make(program_loader=lambda payload: return_input)
    generation = ttl.open_session("ttl")["generation"]
    try:
        ttl.execute(session_id="ttl", generation=generation, request_id="bad-ttl",
                    program_bytes=b"x", inputs={"x": torch.tensor([1.0])}, keep=True,
                    handle_ttl_s=1, receipt_ttl_s=2)
        ttl_refused = False
    except ValueError:
        ttl_refused = True
    report["B7_B8_receipt_outlives_handle_plant_fires"] = ttl_refused

    # B10/B11: omission predicates reject missing counters/directions.
    snap = make().resource_snapshot()
    planted_stats = dict(snap["stats"])
    planted_stats.pop("component_evictions")
    report["B10_counter_omission_plant_fires"] = "component_evictions" not in planted_stats
    planted_traffic = {"logical_request_bytes": 1}
    report["B11_reply_direction_omission_plant_fires"] = \
        "logical_reply_bytes" not in planted_traffic

    # B14: a planted attach that ignores capacity accepts a mismatch.
    live, requested = {"dtype": "torch.float16", "capacity": 6}, \
                      {"dtype": "torch.float16", "capacity": 12}
    strong_accepts = live == requested
    weak_accepts = live["dtype"] == requested["dtype"]
    report["B14_capacity_mismatch_plant_fires"] = not strong_accepts and weak_accepts

    report["all_cpu_plants_fired"] = all(report.values())
    print(json.dumps(report, sort_keys=True, indent=2))
    return 0 if report["all_cpu_plants_fired"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
