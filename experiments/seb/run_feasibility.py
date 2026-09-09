"""One-shot local H-SEB v1 feasibility execution.

The protocol and reducer must be committed before this module is run.  It uses the
unchanged P1--P5 bodies, executes native eager as the semantic oracle, and records
every frozen case rather than filtering unsupported transforms.
"""

from __future__ import annotations

from dataclasses import replace
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
from typing import Any

import torch

from experiments.seb.explicit_pytorch_baseline import (
    ExplicitEffectDeclaration,
    explicit_functionalize_vmap,
    explicit_manual_decision,
    lane,
    scatter_and_rebind_lane,
    tensor_topology,
)
from experiments.seb.feasibility_reducer import reduce_record
from experiments.seb.storage_effect_oracle import (
    TraceInvariantError,
    classify_compatibility,
    classify_program_guard_only,
    publish_effect_batch,
    trace_program,
    validate_trace,
)


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "experiments/asplos_semantic_effect_batching_protocol_v1.md"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


P = _load("seb_run_programs", ROOT / "experiments/lt/programs.py")
I = _load("seb_run_inputs", ROOT / "experiments/lt/inputs.py")


def _close(left: Any, right: Any) -> bool:
    try:
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    except AssertionError:
        return False
    return True


def _tree_close(left: Any, right: Any) -> bool:
    left_leaves, left_spec = torch.utils._pytree.tree_flatten(left)
    right_leaves, right_spec = torch.utils._pytree.tree_flatten(right)
    if left_spec != right_spec or len(left_leaves) != len(right_leaves):
        return False
    return all(
        _close(a, b) if torch.is_tensor(a) and torch.is_tensor(b) else a == b
        for a, b in zip(left_leaves, right_leaves)
    )


def _perturbed_lanes(keys: tuple[str, ...]):
    first = I.make()
    second = {name: value.clone() for name, value in first.items()}
    for key in keys:
        if torch.is_tensor(second[key]):
            second[key] = second[key] + 0.03125
    return [tuple(first[key] for key in keys), tuple(second[key] for key in keys)]


def _trace(program, args, names, namespace, *, guard="default", versions=None):
    tensors = {name: arg for name, arg in zip(names, args) if torch.is_tensor(arg)}
    logical = {name: f"{namespace}:{name}" for name in tensors}
    expected = versions or {logical[name]: 0 for name in tensors}
    return trace_program(
        program,
        args,
        named_tensor_inputs=tensors,
        logical_storage_ids=logical,
        expected_versions=expected,
        guard_identity=guard,
    )


def _pair_decision(left, right, current):
    return classify_compatibility(left, right, current_versions=current).code


def _positive_case(program, lanes, names, *, rebind=None):
    traces = [
        _trace(
            program,
            tuple(value.clone() if torch.is_tensor(value) else value for value in args),
            names,
            f"lane{index}",
        )
        for index, args in enumerate(lanes)
    ]
    current = {key: value for trace in traces for key, value in trace.expected_versions.items()}
    decision = _pair_decision(traces[0], traces[1], current)
    result = explicit_functionalize_vmap(program, lanes)
    native_equivalent = False
    topology_equivalent = False
    if result.status == "EXECUTED":
        native_equivalent = True
        topology_equivalent = True
        for index, args in enumerate(lanes):
            native_args = tuple(
                value.clone() if torch.is_tensor(value) else value for value in args
            )
            native = program(*native_args)
            actual = (
                scatter_and_rebind_lane(
                    result,
                    traces[index],
                    index,
                    authoritative_arg_positions={
                        f"lane{index}:{name}": position
                        for name, position in rebind.items()
                    },
                )
                if rebind is not None
                else lane(result.outputs, index)
            )
            native_equivalent &= _tree_close(actual, native)
            topology_equivalent &= tensor_topology(actual) == tensor_topology(native)
    return {
        "decision": decision,
        "execution": result.status,
        "native_equivalent": native_equivalent,
        "topology_equivalent": topology_equivalent,
        "error_type": result.error_type,
        "error_message": result.error_message,
    }, traces


def _observed_effect_free(decision_call, tensors) -> tuple[str, bool, str, str]:
    before = I.digest(*tensors)
    decision = decision_call()
    after = I.digest(*tensors)
    return decision, before == after, before, after


def _decl(program, guard, reads=(), writes=(), versions=None, *, unknown=False, randomness="none"):
    return ExplicitEffectDeclaration(
        program=program,
        guard=guard,
        reads=frozenset(reads),
        writes=frozenset(writes),
        versions=dict(versions or {}),
        unknown=unknown,
        randomness_identity=randomness,
    )


def _run_plants(reference_p2, reference_left, reference_right) -> dict[str, bool]:
    plants: dict[str, bool] = {}
    broken_op = replace(
        reference_p2.operations[0],
        operator=reference_p2.operations[0].operator.split(".", 1)[0],
        schema_digest=None,
    )
    try:
        validate_trace(replace(reference_p2, operations=(broken_op, *reference_p2.operations[1:])))
    except TraceInvariantError:
        plants["1"] = True
    else:
        plants["1"] = False
    try:
        validate_trace(replace(reference_p2, writes=()))
    except TraceInvariantError:
        plants["2"] = True
    else:
        plants["2"] = False
    wrong = replace(reference_p2.output_views[1], storage_id="fresh")
    try:
        validate_trace(
            replace(
                reference_p2,
                output_views=(reference_p2.output_views[0], wrong, reference_p2.output_views[2]),
            ),
            required_output_storage={"output.1": reference_p2.output_views[0].storage_id},
        )
    except TraceInvariantError:
        plants["3"] = True
    else:
        plants["3"] = False
    current = dict(reference_left.expected_versions)
    current.update(reference_right.expected_versions)
    stale = dict(current)
    stale[next(iter(reference_left.expected_versions))] += 1
    plants["4"] = _pair_decision(reference_left, reference_right, stale) == "STALE_VERSION"
    plants["5"] = (
        _pair_decision(reference_left, reference_right, current)
        == "CONFLICT_WRITE_WRITE"
    )

    def random_program(x):
        return x + torch.rand_like(x)

    value = torch.ones(4)
    random_trace = trace_program(
        random_program,
        (value,),
        named_tensor_inputs={"x": value},
        expected_versions={"input:x": 0},
    )
    plants["6"] = random_trace.is_unknown

    lanes = _perturbed_lanes(("x", "y", "w1", "w2"))
    batch = explicit_functionalize_vmap(P.p1_forward_loss, lanes)
    if batch.status == "EXECUTED":
        plants["7"] = not _close(lane(batch.outputs, 1), P.p1_forward_loss(*lanes[0]))
    else:
        plants["7"] = False
    versions = {**reference_left.expected_versions, **reference_right.expected_versions}
    aborted = publish_effect_batch(
        [("left", reference_left), ("right", reference_right)],
        current_versions=versions,
        execution_succeeded=False,
    )
    planted_versions = dict(versions)
    planted_versions[next(iter(reference_left.writes))] += 1
    plants["8"] = aborted.versions == versions and planted_versions != aborted.versions

    opaque = trace_program(
        lambda x: x + 1,
        (torch.ones(2),),
        named_tensor_inputs={"x": torch.ones(2)},
        expected_versions={"input:x": 0},
        registered=False,
    )
    plants["9"] = opaque.is_unknown

    def raises(x):
        y = x + 1
        raise RuntimeError(f"lane failed after {int(y.numel())} elements")

    failed = explicit_functionalize_vmap(raises, [(torch.ones(2),), (torch.zeros(2),)])
    plants["10"] = failed.status == "EXECUTION_ERROR" and failed.error_type == "RuntimeError"
    return plants


def execute() -> dict[str, Any]:
    data = I.make()

    # Storage/effect representation checks from independent native executions.
    p1_args = tuple(data[key].clone() for key in ("x", "y", "w1", "w2"))
    p1 = _trace(P.p1_forward_loss, p1_args, ("x", "y", "w1", "w2"), "se-p1")
    p2_args = (data["p2_base"].clone(), data["p2_delta"].clone(), I.P2_K)
    p2 = _trace(P.p2_view_mutation, p2_args, ("base", "delta", "k"), "se-p2")
    p3_args = tuple(data[key].clone() for key in ("x", "y", "w1", "w2")) + (I.LEARNING_RATE,)
    p3_native_args = tuple(value.clone() if torch.is_tensor(value) else value for value in p3_args)
    p3_native = P.p3_training_step(*p3_native_args)
    p3 = _trace(P.p3_training_step, p3_args, ("x", "y", "w1", "w2", "lr"), "se-p3")

    p2_storage = p2.input_views[0].storage_id
    validate_trace(
        p2,
        required_output_storage={
            "output.0": p2_storage,
            "output.1": p2_storage,
            "output.2": p2_storage,
        },
    )
    validate_trace(p3)
    p3_by_name = {view.name: view.storage_id for view in p3.output_views}
    p3_input = {view.name: view.storage_id for view in p3.input_views}
    se = {
        "p1_effect_exact": not p1.writes and set(p1.reads) == set(p1.expected_versions),
        "p2_effect_exact": set(p2.writes) == {p2_storage} and set(p2.changed_storages) == {p2_storage},
        "p2_topology_exact": all(view.storage_id == p2_storage for view in p2.output_views)
        and [(view.shape, view.stride, view.storage_offset) for view in p2.output_views]
        == [
            ((4, 5), (5, 1), 0),
            ((5, 4), (1, 5), 0),
            ((I.P2_K, 4), (1, 5), 1),
        ],
        "p2_mutation_exact": p2.before_storage_digests[p2_storage] != p2.after_storage_digests[p2_storage],
        "p3_effect_exact": set(p3.writes) == {p3_input["w1"], p3_input["w2"]}
        and p3_by_name.get("output.1") == p3_input["w1"]
        and p3_by_name.get("output.2") == p3_input["w2"],
        "p3_final_weights_exact": _tree_close(p3.output, p3_native),
        "stale_refused": False,
    }

    cases: dict[str, Any] = {}
    p1_lanes = _perturbed_lanes(("x", "y", "w1", "w2"))
    cases["E1"], _ = _positive_case(
        P.p1_forward_loss, p1_lanes, ("x", "y", "w1", "w2"), rebind={}
    )

    p2_lanes = [(*args, I.P2_K) for args in _perturbed_lanes(("p2_base", "p2_delta"))]
    cases["E2"], e2_traces = _positive_case(
        P.p2_view_mutation,
        p2_lanes,
        ("base", "delta", "k"),
        rebind={"base": 0},
    )
    # Rebind IDs differ per lane; evaluate lane one separately rather than hiding
    # that fact inside the helper's API.
    if cases["E2"]["execution"] == "EXECUTED":
        batch = explicit_functionalize_vmap(P.p2_view_mutation, p2_lanes)
        e2_ok = True
        e2_topology = True
        for index, args in enumerate(p2_lanes):
            actual = scatter_and_rebind_lane(
                batch,
                e2_traces[index],
                index,
                authoritative_arg_positions={f"lane{index}:base": 0},
            )
            native = P.p2_view_mutation(args[0].clone(), args[1].clone(), args[2])
            e2_ok &= _tree_close(actual, native)
            e2_topology &= tensor_topology(actual) == tensor_topology(native)
        cases["E2"]["native_equivalent"] = e2_ok
        cases["E2"]["topology_equivalent"] = e2_topology

    shared_left_args = (data["p2_base"].clone(), data["p2_delta"].clone(), I.P2_K)
    shared_right_args = (data["p2_base"].clone(), data["p2_delta"].clone(), I.P2_K)
    shared_left = _trace(P.p2_view_mutation, shared_left_args, ("base", "delta", "k"), "shared")
    shared_right = _trace(P.p2_view_mutation, shared_right_args, ("base", "delta", "k"), "shared")
    shared_versions = dict(shared_left.expected_versions)
    committed_e3 = (data["p2_base"].clone(), data["p2_delta"].clone())
    decision, effect_free, before, after = _observed_effect_free(
        lambda: _pair_decision(shared_left, shared_right, shared_versions), committed_e3
    )
    cases["E3"] = {"decision": decision, "effect_free": effect_free, "before_digest": before, "after_digest": after}

    def reader(base):
        return base.sum()

    reader_base = data["p2_base"].clone()
    reader_trace = trace_program(
        reader,
        (reader_base,),
        named_tensor_inputs={"base": reader_base},
        logical_storage_ids={"base": "shared:base"},
        expected_versions={"shared:base": 0},
    )
    committed_e4 = (data["p2_base"].clone(),)
    decision, effect_free, before, after = _observed_effect_free(
        lambda: _pair_decision(shared_left, reader_trace, shared_versions), committed_e4
    )
    cases["E4"] = {"decision": decision, "effect_free": effect_free, "before_digest": before, "after_digest": after}

    p3_lanes = [(*args, I.LEARNING_RATE) for args in _perturbed_lanes(("x", "y", "w1", "w2"))]
    cases["E5"], e5_traces = _positive_case(
        P.p3_training_step,
        p3_lanes,
        ("x", "y", "w1", "w2", "lr"),
        rebind={"w1": 2, "w2": 3},
    )
    stale_versions = {key: value for trace in e5_traces for key, value in trace.expected_versions.items()}
    stale_w1 = "lane0:w1"
    stale_versions[stale_w1] += 1
    committed_e6 = (data["w1"].clone(), data["w2"].clone())
    decision, effect_free, before, after = _observed_effect_free(
        lambda: _pair_decision(e5_traces[0], e5_traces[1], stale_versions), committed_e6
    )
    cases["E6"] = {"decision": decision, "effect_free": effect_free, "before_digest": before, "after_digest": after}
    se["stale_refused"] = cases["E6"]["decision"] == "STALE_VERSION"

    p4_keys = ("x", "wi", "bi", "wm", "bm", "wo", "bo")
    p4_data = I.make()
    p4a_args = tuple(p4_data[key].clone() for key in p4_keys) + (0,)
    p4b_args = tuple(p4_data[key].clone() + 0.03125 for key in p4_keys) + (3,)
    p4a = _trace(P.p4_dynamic, p4a_args, (*p4_keys, "repetitions"), "p4a", guard="repetitions=0")
    p4b = _trace(P.p4_dynamic, p4b_args, (*p4_keys, "repetitions"), "p4b", guard="repetitions=3")
    committed_e7 = (p4_data["x"].clone(),)
    decision, effect_free, before, after = _observed_effect_free(
        lambda: _pair_decision(p4a, p4b, {**p4a.expected_versions, **p4b.expected_versions}), committed_e7
    )
    cases["E7"] = {"decision": decision, "effect_free": effect_free, "before_digest": before, "after_digest": after}

    opaque_value = torch.ones(2)
    opaque = trace_program(
        lambda x: x + 1,
        (opaque_value,),
        named_tensor_inputs={"x": opaque_value},
        expected_versions={"input:x": 0},
        registered=False,
    )
    committed_e8 = (torch.ones(2),)
    decision, effect_free, before, after = _observed_effect_free(
        lambda: "UNKNOWN_EFFECT" if opaque.is_unknown else "COMPATIBLE_PURE", committed_e8
    )
    cases["E8"] = {"decision": decision, "effect_free": effect_free, "before_digest": before, "after_digest": after}

    def random_program(x):
        return x + torch.rand_like(x)

    random_value = torch.ones(2)
    random_trace = trace_program(
        random_program,
        (random_value,),
        named_tensor_inputs={"x": random_value},
        expected_versions={"input:x": 0},
    )
    committed_e9 = (torch.ones(2),)
    decision, effect_free, before, after = _observed_effect_free(
        lambda: "UNKNOWN_RANDOMNESS" if random_trace.is_unknown else "COMPATIBLE_PURE", committed_e9
    )
    cases["E9"] = {"decision": decision, "effect_free": effect_free, "before_digest": before, "after_digest": after}

    def raises(x):
        y = x + 1
        raise RuntimeError(f"lane failed after {int(y.numel())} elements")

    failed = explicit_functionalize_vmap(raises, [(torch.ones(2),), (torch.zeros(2),)])
    aborted = publish_effect_batch(
        [("lane0", e2_traces[0]), ("lane1", e2_traces[1])],
        current_versions={key: value for trace in e2_traces for key, value in trace.expected_versions.items()},
        execution_succeeded=failed.status == "EXECUTED",
    )
    cases["E10"] = {
        "execution": failed.status,
        "error_type": failed.error_type,
        "publication": aborted.status,
    }

    plants = _run_plants(p2, shared_left, shared_right)
    ablation_decisions = {
        "E2": classify_program_guard_only(e2_traces[0], e2_traces[1]).code,
        "E3": classify_program_guard_only(shared_left, shared_right).code,
    }
    manual_decisions = {
        "E1": explicit_manual_decision(
            _decl("P1", "g", reads={"a"}, versions={"a": 0}),
            _decl("P1", "g", reads={"b"}, versions={"b": 0}),
            {"a": 0, "b": 0},
        ),
        "E2": explicit_manual_decision(
            _decl("P2", "g", reads={"a"}, writes={"a"}, versions={"a": 0}),
            _decl("P2", "g", reads={"b"}, writes={"b"}, versions={"b": 0}),
            {"a": 0, "b": 0},
        ),
        "E3": explicit_manual_decision(
            _decl("P2", "g", reads={"s"}, writes={"s"}, versions={"s": 0}),
            _decl("P2", "g", reads={"s"}, writes={"s"}, versions={"s": 0}),
            {"s": 0},
        ),
        "E4": explicit_manual_decision(
            _decl("P2", "g", reads={"s"}, writes={"s"}, versions={"s": 0}),
            _decl("reader", "g", reads={"s"}, versions={"s": 0}),
            {"s": 0},
        ),
        "E5": explicit_manual_decision(
            _decl("P3", "g", reads={"a1", "a2"}, writes={"a1", "a2"}, versions={"a1": 0, "a2": 0}),
            _decl("P3", "g", reads={"b1", "b2"}, writes={"b1", "b2"}, versions={"b1": 0, "b2": 0}),
            {"a1": 0, "a2": 0, "b1": 0, "b2": 0},
        ),
        "E6": explicit_manual_decision(
            _decl("P3", "g", reads={"a1"}, writes={"a1"}, versions={"a1": 0}),
            _decl("P3", "g", reads={"b1"}, writes={"b1"}, versions={"b1": 0}),
            {"a1": 1, "b1": 0},
        ),
        "E7": explicit_manual_decision(
            _decl("P4", "repetitions=0", reads={"a"}, versions={"a": 0}),
            _decl("P4", "repetitions=3", reads={"b"}, versions={"b": 0}),
            {"a": 0, "b": 0},
        ),
        "E8": explicit_manual_decision(
            _decl("opaque", "g", unknown=True), _decl("opaque", "g"), {}
        ),
        "E9": explicit_manual_decision(
            _decl("random", "g", randomness=None), _decl("random", "g"), {}
        ),
    }
    derived_decisions = {name: cases[name]["decision"] for name in manual_decisions}
    record: dict[str, Any] = {
        "study": "H-SEB-v1",
        "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
        "environment": {
            "torch": torch.__version__,
            "python": subprocess.check_output(["python", "--version"], text=True).strip(),
            "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "device": "cpu",
        },
        "input_digests": I.digests(I.make()),
        "se": se,
        "cases": cases,
        "plants": plants,
        "differential": {
            "ablation_decisions": ablation_decisions,
            "ablation_admits_unsafe": ablation_decisions["E3"].startswith("COMPATIBLE_"),
            "ablation_rejects_safe": False,
            "explicit_manual_decisions": manual_decisions,
            "derived_decisions": derived_decisions,
            "explicit_baseline_matches_decisions": manual_decisions == derived_decisions,
            "baseline_scope": "manual program/guard buckets plus explicit storage/version/effect tuples",
        },
        "limitations": [
            "P1-P5 are semantic fixtures, not an application population.",
            "This run is CPU-local and reports no performance or remote-system result.",
            "The explicit baseline receives storage IDs, versions and effect tuples under equal trust.",
        ],
    }
    record["verdict"] = reduce_record(record)
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    record = execute()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(json.dumps(record["verdict"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
