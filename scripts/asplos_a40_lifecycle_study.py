#!/usr/bin/env python3
"""Recorded gates for the prospective bounded automatic-lifecycle study.

The outer caller is scripts/asplos_record_command.py.  This script never takes
locks and never creates or seals an artifact directory itself.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import types
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from djinn.optimizations.graph_local_lifecycle import (
    BoundedLifecycleExecutor,
    _flatten_bound_inputs,
    build_lifecycle_plan,
)


PROPERTY_CASES = 100
CONTROLLED_SEED = 2026084000
CONTROLLED_SHAPE = (8192, 8192)
MIN_GATE_BYTES = 256 * 1024**2


class PureLocalGraph(torch.nn.Module):
    def forward(self, value):
        first = torch.sin(value)
        first_summary = first.sum(dim=1)
        second = torch.cos(value)
        second_summary = second.sum(dim=1)
        return first_summary + second_summary


class ManualLocalGraph(torch.nn.Module):
    def forward(self, value):
        first = torch.sin(value)
        first_summary = first.sum(dim=1)
        del first
        second = torch.cos(value)
        second_summary = second.sum(dim=1)
        del second
        return first_summary + second_summary


class ReturnedIntermediate(torch.nn.Module):
    def forward(self, value):
        first = torch.sin(value)
        second = torch.cos(first)
        return first, second


class ViewGraph(torch.nn.Module):
    def forward(self, value):
        return value.view(-1)


class TransposeGraph(torch.nn.Module):
    def forward(self, value):
        return value.transpose(0, 1)


class SliceGraph(torch.nn.Module):
    def forward(self, value):
        return value[:, 1:]


class MutatingGraph(torch.nn.Module):
    def forward(self, value):
        value.add_(1)
        return value


class GraphBreakGraph(torch.nn.Module):
    def forward(self, value):
        torch._dynamo.graph_break()
        return value + 1


class OpaqueGraph(torch.nn.Module):
    def forward(self, value):
        return torch.relu(value)


class ParameterGraph(torch.nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(width))

    def forward(self, value):
        return torch.sin(value) * self.weight


class KeywordGraph(torch.nn.Module):
    def forward(self, *, left, right):
        return left + right * 2


class ScalarStateGraph(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = 2.0

    def forward(self, value):
        return value * self.scale


class PythonRetentionGraph(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.retained = []

    def forward(self, value):
        self.retained.append(value)
        return torch.sin(value)


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def _artifact_dir() -> Path:
    raw = os.environ.get("DJINN_RECORDED_ARTIFACT_DIR")
    if not raw:
        raise RuntimeError("must run under scripts/asplos_record_command.py")
    return Path(raw)


def _write_report(name: str, report: Dict[str, Any]) -> None:
    path = _artifact_dir() / name
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


def _exact_tree(left: Any, right: Any) -> bool:
    left_leaves, left_spec = torch.utils._pytree.tree_flatten(left)
    right_leaves, right_spec = torch.utils._pytree.tree_flatten(right)
    if left_spec != right_spec or len(left_leaves) != len(right_leaves):
        return False
    for lhs, rhs in zip(left_leaves, right_leaves):
        if isinstance(lhs, torch.Tensor) != isinstance(rhs, torch.Tensor):
            return False
        if isinstance(lhs, torch.Tensor):
            if (
                lhs.shape != rhs.shape
                or lhs.stride() != rhs.stride()
                or lhs.dtype != rhs.dtype
                or lhs.device != rhs.device
                or not torch.equal(lhs, rhs)
            ):
                return False
        elif lhs != rhs:
            return False
    return True


def _tensor_leaves(value: Any) -> List[torch.Tensor]:
    leaves, _ = torch.utils._pytree.tree_flatten(value)
    return [leaf for leaf in leaves if isinstance(leaf, torch.Tensor)]


def _record_case(summary: Dict[str, Any], family: str, passed: bool, detail: str) -> None:
    family_report = summary["families"].setdefault(
        family, {"attempted": 0, "passed": 0, "failures": [], "reasons": {}}
    )
    family_report["attempted"] += 1
    if passed:
        family_report["passed"] += 1
    else:
        family_report["failures"].append(detail)
    family_report["reasons"][detail] = family_report["reasons"].get(detail, 0) + 1


def _superseded_cpu_properties() -> int:
    summary: Dict[str, Any] = {
        "mode": "cpu-properties",
        "cases_per_family": PROPERTY_CASES,
        "families": {},
        "unsafe_decisions": 0,
    }
    for case in range(PROPERTY_CASES):
        seed = CONTROLLED_SEED + case
        _seed(seed)
        rows = 2 + case % 5
        cols = 4 + case % 7
        value = torch.randn(rows, cols)

        pure = PureLocalGraph()
        pure_executor = BoundedLifecycleExecutor.prepare(pure, (value,))
        pure_result = pure_executor.run(value)
        pure_ok = (
            pure_executor.plan is not None
            and not pure_result.receipt.managed
            and pure_result.receipt.fallback_reason == "non_cuda_invocation"
            and pure_result.receipt.bytes_unknown > 0
            and _exact_tree(pure_result.output, pure(value))
        )
        _record_case(summary, "independent_tensors", pure_ok, "sound" if pure_ok else "unsafe")

        view_cls = (ViewGraph, TransposeGraph, SliceGraph)[case % 3]
        view_executor = BoundedLifecycleExecutor.prepare(view_cls(), (value,))
        view_result = view_executor.run(value)
        view_ok = (
            view_executor.plan is None
            and view_result.receipt.managed is False
            and view_result.receipt.bytes_unknown > 0
            and _exact_tree(view_result.output, view_cls()(value))
        )
        _record_case(
            summary,
            "aliases_and_views",
            view_ok,
            view_executor.rejection_reason or "unsafe",
        )

        returned = ReturnedIntermediate()
        returned_executor = BoundedLifecycleExecutor.prepare(returned, (value,))
        returned_ok = (
            returned_executor.plan is not None
            and len(returned_executor.plan.output_roots) == 2
            and _exact_tree(returned_executor.run(value).output, returned(value))
        )
        _record_case(summary, "returned_and_escaped", returned_ok, "retained" if returned_ok else "unsafe")

        mutation_value = value.clone()
        mutation_before = mutation_value.clone()
        mutation_executor = BoundedLifecycleExecutor.prepare(MutatingGraph(), (mutation_value,))
        mutation_ok = (
            mutation_executor.plan is None
            and "add_" in (mutation_executor.rejection_reason or "")
            and torch.equal(mutation_value, mutation_before)
        )
        _record_case(
            summary,
            "mutation",
            mutation_ok,
            mutation_executor.rejection_reason or "unsafe",
        )

        break_executor = BoundedLifecycleExecutor.prepare(GraphBreakGraph(), (value,))
        break_ok = break_executor.plan is None and break_executor.rejection_reason == "strict_export_failed"
        _record_case(
            summary,
            "graph_breaks",
            break_ok,
            break_executor.rejection_reason or "unsafe",
        )

        opaque_executor = BoundedLifecycleExecutor.prepare(OpaqueGraph(), (value,))
        opaque_result = opaque_executor.run(value)
        opaque_ok = (
            opaque_executor.plan is None
            and opaque_result.receipt.managed is False
            and opaque_result.receipt.bytes_unknown > 0
            and _exact_tree(opaque_result.output, OpaqueGraph()(value))
        )
        _record_case(
            summary,
            "opaque_operations",
            opaque_ok,
            opaque_executor.rejection_reason or "unsafe",
        )

        guard_executor = BoundedLifecycleExecutor.prepare(pure, (value,))
        changed = torch.randn(rows + 1, cols)
        guard_result = guard_executor.run(changed)
        guard_ok = (
            guard_result.receipt.fallback_reason == "program_version_changed"
            and _exact_tree(guard_result.output, pure(changed))
        )
        _record_case(summary, "guard_changes", guard_ok, guard_result.receipt.fallback_reason or "unsafe")

        parameter_module = ParameterGraph(cols).eval()
        parameter_executor = BoundedLifecycleExecutor.prepare(parameter_module, (value,))
        with torch.no_grad():
            parameter_module.weight.add_(case + 1)
        version_result = parameter_executor.run(value)
        version_ok = (
            version_result.receipt.fallback_reason == "root_binding_changed"
            and _exact_tree(version_result.output, parameter_module(value))
        )
        _record_case(
            summary,
            "program_version_changes",
            version_ok,
            version_result.receipt.fallback_reason or "unsafe",
        )

        replaced_module = ParameterGraph(cols).eval()
        replaced_executor = BoundedLifecycleExecutor.prepare(replaced_module, (value,))
        replaced_module.weight = torch.nn.Parameter(torch.full((cols,), float(case + 2)))
        replaced_result = replaced_executor.run(value)
        replaced_ok = (
            replaced_result.receipt.fallback_reason == "original_root_binding_changed"
            and _exact_tree(replaced_result.output, replaced_module(value))
        )
        _record_case(
            summary,
            "root_rebinding",
            replaced_ok,
            replaced_result.receipt.fallback_reason or "unsafe",
        )

        left = torch.full((rows, cols), 3.0)
        right = torch.full((rows, cols), 7.0)
        keyword_executor = BoundedLifecycleExecutor.prepare(
            KeywordGraph(), (), {"left": left, "right": right}
        )
        bound = _flatten_bound_inputs(
            keyword_executor.exported_program,
            (),
            {"right": right, "left": left},
        )
        keyword_result = keyword_executor.run(**{"right": right, "left": left})
        keyword_ok = (
            bound[0] is left
            and bound[1] is right
            and keyword_result.receipt.fallback_reason == "non_cuda_invocation"
            and _exact_tree(
                keyword_result.output, KeywordGraph()(left=left, right=right)
            )
        )
        _record_case(summary, "kwarg_binding", keyword_ok, "bound" if keyword_ok else "unsafe")

        scalar_module = ScalarStateGraph().eval()
        scalar_executor = BoundedLifecycleExecutor.prepare(scalar_module, (value,))
        scalar_module.scale = float(case + 3)
        scalar_result = scalar_executor.run(value)
        scalar_ok = (
            scalar_result.receipt.fallback_reason == "original_program_changed"
            and _exact_tree(scalar_result.output, scalar_module(value))
        )
        _record_case(
            summary,
            "captured_python_state",
            scalar_ok,
            scalar_result.receipt.fallback_reason or "unsafe",
        )

        code_module = ScalarStateGraph().eval()
        code_executor = BoundedLifecycleExecutor.prepare(code_module, (value,))

        def changed_forward(self, tensor):
            return torch.cos(tensor)

        code_module.forward = types.MethodType(changed_forward, code_module)
        code_result = code_executor.run(value)
        code_ok = (
            code_result.receipt.fallback_reason == "original_program_changed"
            and _exact_tree(code_result.output, code_module(value))
        )
        _record_case(
            summary,
            "forward_code_changes",
            code_ok,
            code_result.receipt.fallback_reason or "unsafe",
        )

        exported = torch.export.export(pure, (value,), strict=True)
        graph_module = exported.graph_module
        call = next(node for node in graph_module.graph.nodes if node.op == "call_function")
        call.target = torch.neg
        graph_module.recompile()
        invalid_plan, invalid_reason = build_lifecycle_plan(exported, (value,))
        invalid_ok = invalid_plan is None and invalid_reason == "custom_or_python_operation"
        _record_case(
            summary,
            "incorrect_classification_attempts",
            invalid_ok,
            invalid_reason or "unsafe",
        )

        executable_executor = BoundedLifecycleExecutor.prepare(pure, (value,))
        executable_call = next(
            node
            for node in executable_executor.graph_module.graph.nodes
            if node.op == "call_function"
        )
        executable_call.target = torch.neg
        executable_executor.graph_module.recompile()
        executable_result = executable_executor.run(value)
        executable_ok = (
            executable_result.receipt.fallback_reason == "custom_or_python_operation"
            and _exact_tree(executable_result.output, pure(value))
        )
        _record_case(
            summary,
            "executable_graph_changes",
            executable_ok,
            executable_result.receipt.fallback_reason or "unsafe",
        )

    summary["unsafe_decisions"] = sum(
        family["attempted"] - family["passed"] for family in summary["families"].values()
    )
    summary["passed"] = summary["unsafe_decisions"] == 0 and all(
        family["attempted"] == PROPERTY_CASES for family in summary["families"].values()
    )
    _write_report("cpu_properties.json", summary)
    print(json.dumps(summary, sort_keys=True))
    return 0 if summary["passed"] else 2


def cpu_properties() -> int:
    """Decisive fail-closed property gate after the Python-effects stop."""

    summary: Dict[str, Any] = {
        "mode": "cpu-properties",
        "cases_per_family": PROPERTY_CASES,
        "families": {},
        "unsafe_decisions": 0,
        "managed_path_enabled": False,
    }
    for case in range(PROPERTY_CASES):
        _seed(CONTROLLED_SEED + case)
        value = torch.randn(2 + case % 5, 4 + case % 7)

        retaining = PythonRetentionGraph()
        retaining_executor = BoundedLifecycleExecutor.prepare(retaining, (value,))
        retention_ok = (
            retaining_executor.plan is None
            and retaining_executor.rejection_reason == "python_effects_unprovable"
            and retaining.retained == []
        )
        _record_case(
            summary,
            "python_tensor_retention",
            retention_ok,
            retaining_executor.rejection_reason or "unsafe",
        )

        pure = PureLocalGraph()
        pure_executor = BoundedLifecycleExecutor.prepare(pure, (value,))
        pure_result = pure_executor.run(value)
        pure_ok = (
            pure_result.receipt.managed is False
            and pure_result.receipt.fallback_reason == "python_effects_unprovable"
            and pure_result.receipt.bytes_allocator_reclaimed == 0
            and pure_result.receipt.bytes_allocator_reused == 0
            and _exact_tree(pure_result.output, pure(value))
        )
        _record_case(
            summary,
            "ordinary_pytorch_fallback",
            pure_ok,
            pure_result.receipt.fallback_reason or "unsafe",
        )

        view_cls = (ViewGraph, TransposeGraph, SliceGraph)[case % 3]
        exported_view = torch.export.export(view_cls(), (value,), strict=True)
        view_plan, view_reason = build_lifecycle_plan(
            exported_view,
            (value,),
            graph_module=exported_view.module(),
        )
        view_ok = view_plan is None and view_reason.startswith(
            "operation_not_allowlisted:aten."
        )
        _record_case(summary, "aliases_and_views", view_ok, view_reason or "unsafe")

        mutation_value = value.clone()
        mutation_before = mutation_value.clone()
        mutation_executor = BoundedLifecycleExecutor.prepare(
            MutatingGraph(), (mutation_value,)
        )
        mutation_ok = (
            mutation_executor.rejection_reason == "python_effects_unprovable"
            and torch.equal(mutation_value, mutation_before)
        )
        _record_case(
            summary,
            "mutation",
            mutation_ok,
            mutation_executor.rejection_reason or "unsafe",
        )

        opaque_executor = BoundedLifecycleExecutor.prepare(OpaqueGraph(), (value,))
        opaque_ok = (
            opaque_executor.rejection_reason == "python_effects_unprovable"
            and opaque_executor.plan is None
        )
        _record_case(
            summary,
            "opaque_operations",
            opaque_ok,
            opaque_executor.rejection_reason or "unsafe",
        )

        exported = torch.export.export(pure, (value,), strict=True)
        executable = exported.module()
        call = next(
            node for node in executable.graph.nodes if node.op == "call_function"
        )
        call.target = torch.neg
        executable.recompile()
        invalid_plan, invalid_reason = build_lifecycle_plan(
            exported,
            (value,),
            graph_module=executable,
        )
        invalid_ok = (
            invalid_plan is None and invalid_reason == "custom_or_python_operation"
        )
        _record_case(
            summary,
            "incorrect_classification_attempts",
            invalid_ok,
            invalid_reason or "unsafe",
        )

    summary["unsafe_decisions"] = sum(
        family["attempted"] - family["passed"]
        for family in summary["families"].values()
    )
    summary["passed"] = summary["unsafe_decisions"] == 0 and all(
        family["attempted"] == PROPERTY_CASES
        for family in summary["families"].values()
    )
    _write_report("cpu_properties.json", summary)
    print(json.dumps(summary, sort_keys=True))
    return 0 if summary["passed"] else 2


def _superseded_cuda_properties() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device("cuda:0")
    summary: Dict[str, Any] = {
        "mode": "cuda-properties",
        "cases_per_family": PROPERTY_CASES,
        "families": {},
        "unsafe_decisions": 0,
    }
    for case in range(PROPERTY_CASES):
        seed = CONTROLLED_SEED + 1000 + case
        _seed(seed)
        value = torch.randn(512 + 8 * (case % 4), 512, device=device)
        original = value.detach().cpu().clone()
        module = PureLocalGraph().to(device).eval()
        executor = BoundedLifecycleExecutor.prepare(module, (value,))
        with torch.no_grad():
            reference = module(value)
            result = executor.run(value)
        torch.cuda.synchronize(device)
        async_ok = (
            result.receipt.managed
            and _exact_tree(result.output, reference)
            and result.receipt.bytes_allocator_reclaimed > 0
            and result.receipt.bytes_allocator_reused > 0
            and all(
                decision.event_recorded
                for decision in result.receipt.decisions
                if decision.reference_released
            )
            and torch.equal(value.cpu(), original)
        )
        _record_case(summary, "asynchronous_cuda", async_ok, "event_safe" if async_ok else "unsafe")
        reuse_ok = result.receipt.bytes_allocator_reused > 0 and all(
            decision.reused_by is not None
            for decision in result.receipt.decisions
            if decision.reused_bytes > 0
        )
        _record_case(summary, "reused_storage", reuse_ok, "new_epoch" if reuse_ok else "unsafe")
        del result, reference, executor

        stream = torch.cuda.Stream(device=device)
        stream_module = PureLocalGraph().to(device).eval()
        stream_executor = BoundedLifecycleExecutor.prepare(stream_module, (value,))
        with torch.cuda.stream(stream), torch.no_grad():
            stream_result = stream_executor.run(value)
        stream.synchronize()
        cross_stream_ok = (
            stream_result.receipt.managed is False
            and stream_result.receipt.fallback_reason == "non_default_stream"
            and _exact_tree(stream_result.output, stream_module(value))
        )
        _record_case(
            summary,
            "cross_stream",
            cross_stream_ok,
            stream_result.receipt.fallback_reason or "unsafe",
        )

        left = torch.full((128, 128), 3.0, device=device)
        right = torch.full((128, 128), 7.0, device=device)
        keyword_module = KeywordGraph().to(device).eval()
        keyword_executor = BoundedLifecycleExecutor.prepare(
            keyword_module, (), {"left": left, "right": right}
        )
        with torch.no_grad():
            keyword_result = keyword_executor.run(
                **{"right": right, "left": left}
            )
            keyword_reference = keyword_module(left=left, right=right)
        torch.cuda.synchronize(device)
        keyword_ok = keyword_result.receipt.managed and _exact_tree(
            keyword_result.output, keyword_reference
        )
        _record_case(
            summary,
            "kwarg_binding",
            keyword_ok,
            "bound" if keyword_ok else "unsafe",
        )
        del stream_result, stream_executor, stream_module, stream, value, original
        del keyword_result, keyword_executor, keyword_module, keyword_reference, left, right
        gc.collect()
        torch.cuda.empty_cache()

    summary["unsafe_decisions"] = sum(
        family["attempted"] - family["passed"] for family in summary["families"].values()
    )
    summary["passed"] = summary["unsafe_decisions"] == 0 and all(
        family["attempted"] == PROPERTY_CASES for family in summary["families"].values()
    )
    torch.cuda.synchronize(device)
    summary["cleanup"] = {
        "allocated_bytes": torch.cuda.memory_allocated(device),
        "reserved_bytes": torch.cuda.memory_reserved(device),
    }
    _write_report("cuda_properties.json", summary)
    print(json.dumps(summary, sort_keys=True))
    return 0 if summary["passed"] else 2


def cuda_properties() -> int:
    """Confirm the hard firewall stays inactive and exact on CUDA."""

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device("cuda:0")
    summary: Dict[str, Any] = {
        "mode": "cuda-properties",
        "cases_per_family": PROPERTY_CASES,
        "families": {},
        "unsafe_decisions": 0,
        "managed_path_enabled": False,
    }
    for case in range(PROPERTY_CASES):
        _seed(CONTROLLED_SEED + 1000 + case)
        value = torch.randn(256 + 8 * (case % 4), 256, device=device)
        module = PureLocalGraph().to(device).eval()
        executor = BoundedLifecycleExecutor.prepare(module, (value,))
        with torch.no_grad():
            reference = module(value)
            result = executor.run(value)
        torch.cuda.synchronize(device)
        inactive_ok = (
            result.receipt.managed is False
            and result.receipt.fallback_reason == "python_effects_unprovable"
            and result.receipt.bytes_allocator_reclaimed == 0
            and result.receipt.bytes_allocator_reused == 0
            and _exact_tree(result.output, reference)
        )
        _record_case(
            summary,
            "inactive_managed_path",
            inactive_ok,
            result.receipt.fallback_reason or "unsafe",
        )

        retaining = PythonRetentionGraph().to(device).eval()
        retaining_executor = BoundedLifecycleExecutor.prepare(retaining, (value,))
        retention_ok = (
            retaining_executor.rejection_reason == "python_effects_unprovable"
            and retaining.retained == []
        )
        _record_case(
            summary,
            "python_tensor_retention",
            retention_ok,
            retaining_executor.rejection_reason or "unsafe",
        )
        del result, executor, module, reference, retaining, retaining_executor, value
        gc.collect()
        torch.cuda.empty_cache()

    summary["unsafe_decisions"] = sum(
        family["attempted"] - family["passed"]
        for family in summary["families"].values()
    )
    summary["passed"] = summary["unsafe_decisions"] == 0 and all(
        family["attempted"] == PROPERTY_CASES
        for family in summary["families"].values()
    )
    torch.cuda.synchronize(device)
    summary["cleanup"] = {
        "allocated_bytes": torch.cuda.memory_allocated(device),
        "reserved_bytes": torch.cuda.memory_reserved(device),
    }
    _write_report("cuda_properties.json", summary)
    print(json.dumps(summary, sort_keys=True))
    return 0 if summary["passed"] else 2


def mechanism_gate() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    _seed(CONTROLLED_SEED)
    device = torch.device("cuda:0")
    cpu_value = torch.randn(CONTROLLED_SHAPE, dtype=torch.float32)
    value = cpu_value.to(device)
    module = PureLocalGraph().to(device).eval()
    executor = BoundedLifecycleExecutor.prepare(module, (value,))
    if executor.plan is None:
        with torch.no_grad():
            reference = module(value)
            execution = executor.run(value)
        torch.cuda.synchronize(device)
        report = {
            "mode": "mechanism",
            "passed": False,
            "reason": executor.rejection_reason,
            "managed": execution.receipt.managed,
            "fallback_exact": _exact_tree(execution.output, reference),
            "bytes_allocator_reclaimed": execution.receipt.bytes_allocator_reclaimed,
            "bytes_allocator_reused": execution.receipt.bytes_allocator_reused,
            "receipt": execution.receipt.as_dict(),
            "decision": "inactive_mechanism_failure",
        }
        _write_report("mechanism_gate.json", report)
        return 2

    with torch.no_grad():
        reference = module(value)
        warmup = executor.run(value)
    warmup_equal = _exact_tree(warmup.output, reference)
    del warmup
    torch.cuda.synchronize(device)
    receipts: List[Dict[str, Any]] = []
    for repetition in range(5):
        with torch.no_grad():
            execution = executor.run(value)
        torch.cuda.synchronize(device)
        equal = _exact_tree(execution.output, reference)
        execution.receipt.output_equal = equal
        execution.receipt.state_equal = True
        receipt = execution.receipt
        del execution
        torch.cuda.synchronize(device)
        receipt.cleanup_allocated_bytes = torch.cuda.memory_allocated(device)
        receipt.cleanup_reserved_bytes = torch.cuda.memory_reserved(device)
        receipts.append(receipt.as_dict())

    state_equal = torch.equal(value.cpu(), cpu_value)
    required = [
        warmup_equal,
        state_equal,
        all(item["managed"] for item in receipts),
        all(item["output_equal"] for item in receipts),
        all(item["state_equal"] for item in receipts),
        all(item["bytes_unknown"] == 0 for item in receipts),
        all(item["bytes_allocator_reclaimed"] >= MIN_GATE_BYTES for item in receipts),
        all(item["bytes_allocator_reused"] >= MIN_GATE_BYTES for item in receipts),
        all(
            all(
                decision["event_recorded"]
                for decision in item["decisions"]
                if decision["reference_released"]
            )
            for item in receipts
        ),
    ]
    report = {
        "mode": "mechanism",
        "seed": CONTROLLED_SEED,
        "shape": list(CONTROLLED_SHAPE),
        "dtype": "torch.float32",
        "program_digest": executor.plan.program_digest,
        "warmup_equal": warmup_equal,
        "state_equal": state_equal,
        "minimum_reclaimed_and_reused_bytes": MIN_GATE_BYTES,
        "receipts": receipts,
        "passed": all(required),
    }
    _write_report("mechanism_gate.json", report)
    print(json.dumps(report, sort_keys=True))
    del executor, module, reference, value, cpu_value
    gc.collect()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    report["final_cleanup"] = {
        "allocated_bytes": torch.cuda.memory_allocated(device),
        "reserved_bytes": torch.cuda.memory_reserved(device),
    }
    _write_report("mechanism_gate.json", report)
    return 0 if report["passed"] else 2


def realistic_coverage() -> int:
    """Audit the frozen DistilGPT-2 MLP without changing the allowlist."""

    from transformers import AutoModelForCausalLM

    model_id = "distilgpt2"
    revision = "2290a62682d06624634c1f46a6ad5be0f47f38aa"
    _seed(2026084200)
    torch.set_num_threads(1)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        local_files_only=True,
        torch_dtype=torch.float32,
    ).eval()
    mlp = model.transformer.h[3].mlp.eval()
    value = torch.randn(8, 512, 768, dtype=torch.float32)
    exported = torch.export.export(mlp, (value,), strict=True)
    executor = BoundedLifecycleExecutor.prepare(mlp, (value,))
    coverage_graph = exported.module()
    static_plan, static_reason = build_lifecycle_plan(
        exported,
        (value,),
        graph_module=coverage_graph,
    )

    class RetainingInterpreter(torch.fx.Interpreter):
        def __init__(self, graph_module):
            super().__init__(graph_module, garbage_collect_values=False)
            self.captured = {}

        def run_node(self, node):
            result = super().run_node(node)
            self.captured[node] = result
            return result

    interpreter = RetainingInterpreter(coverage_graph)
    with torch.no_grad():
        eager_output = mlp(value)
        exported_output = coverage_graph(value)
        interpreted_output = interpreter.run(value)
        fallback = executor.run(value)

    graph_nodes: List[Dict[str, Any]] = []
    alias_groups: Dict[int, List[str]] = {}
    storage_bytes: Dict[int, int] = {}
    storage_categories: Dict[str, set] = {
        "placeholder": set(),
        "get_attr": set(),
        "call_function": set(),
    }
    for node in coverage_graph.graph.nodes:
        if node.op == "call_function":
            schema = node.target._schema
            alias_annotations = [argument.alias_info is not None for argument in schema.arguments]
            alias_annotations.extend(result.alias_info is not None for result in schema.returns)
            graph_nodes.append(
                {
                    "name": node.name,
                    "overload": str(node.target),
                    "mutable": bool(schema.is_mutable),
                    "schema_alias_annotation": any(alias_annotations),
                }
            )
        result = interpreter.captured.get(node)
        for tensor in _tensor_leaves(result):
            storage = tensor.untyped_storage()
            token = int(storage._cdata)
            alias_groups.setdefault(token, []).append(node.name)
            storage_bytes[token] = int(storage.nbytes())
            if node.op in storage_categories:
                storage_categories[node.op].add(token)

    runtime_aliases = [
        names for names in alias_groups.values() if len(names) > 1
    ]
    runtime_unique_all = sum(storage_bytes.values())
    runtime_call_excluding_inputs = sum(
        storage_bytes[token]
        for token in storage_categories["call_function"] - storage_categories["placeholder"]
    )
    output_tensors = _tensor_leaves(interpreted_output)
    output_tokens = {
        int(tensor.untyped_storage()._cdata) for tensor in output_tensors
    }
    output_storage = sum(storage_bytes[token] for token in output_tokens)
    runtime_graph_local_candidates = (
        storage_categories["call_function"]
        - storage_categories["placeholder"]
        - output_tokens
    )
    runtime_graph_local_candidate_bytes = sum(
        storage_bytes[token] for token in runtime_graph_local_candidates
    )
    static_storages: Dict[Tuple[str, int], int] = {}
    for node in coverage_graph.graph.nodes:
        if node.op != "call_function":
            continue
        for tensor in _tensor_leaves(node.meta.get("val")):
            storage = tensor.untyped_storage()
            static_storages[(str(tensor.device), int(storage._cdata))] = int(
                storage.nbytes()
            )
    report = {
        "mode": "realistic-coverage",
        "model_id": model_id,
        "revision": revision,
        "config_commit_hash": getattr(model.config, "_commit_hash", None),
        "target": "model.transformer.h[3].mlp",
        "input": {
            "shape": list(value.shape),
            "stride": list(value.stride()),
            "dtype": str(value.dtype),
            "storage_bytes": int(value.untyped_storage().nbytes()),
        },
        "strict_export_succeeded": True,
        "range_constraints": str(exported.range_constraints),
        "graph_nodes": graph_nodes,
        "runtime_alias_groups": runtime_aliases,
        "runtime_unique_storage_bytes_including_roots": runtime_unique_all,
        "runtime_unique_call_storage_bytes_excluding_input": runtime_call_excluding_inputs,
        "runtime_output_storage_bytes": output_storage,
        "runtime_graph_local_candidate_bytes": runtime_graph_local_candidate_bytes,
        "runtime_unknown_candidate_bytes": runtime_graph_local_candidate_bytes,
        "runtime_proven_bytes": 0,
        "coverage_fraction": 0.0,
        "eager_exported_exact": _exact_tree(eager_output, exported_output),
        "eager_interpreter_exact": _exact_tree(eager_output, interpreted_output),
        "fallback_exact": _exact_tree(eager_output, fallback.output),
        "managed": fallback.receipt.managed,
        "fallback_reason": fallback.receipt.fallback_reason,
        "fallback_counts": fallback.receipt.fallback_counts,
        "static_plan_accepted": static_plan is not None,
        "static_plan_rejection_reason": static_reason,
        "static_observation_unknown_bytes": sum(static_storages.values()),
        "static_unknown_is_allocator_evidence": False,
        "unsafe_decisions": 0,
        "decision": "C_proof_and_coverage_failure",
        "passed": (
            executor.plan is None
            and fallback.receipt.managed is False
            and fallback.receipt.fallback_reason
            == "python_effects_unprovable"
            and static_plan is None
            and static_reason == "operation_not_allowlisted:aten.view.default"
            and _exact_tree(eager_output, exported_output)
            and _exact_tree(eager_output, fallback.output)
            and any("dropout" in group and "view_3" in group for group in runtime_aliases)
        ),
    }
    _write_report("realistic_coverage.json", report)
    print(json.dumps(report, sort_keys=True))
    return 0 if report["passed"] else 2


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        choices=(
            "cpu-properties",
            "cuda-properties",
            "mechanism",
            "realistic-coverage",
        ),
    )
    args = parser.parse_args()
    if args.mode == "cpu-properties":
        return cpu_properties()
    if args.mode == "cuda-properties":
        return cuda_properties()
    if args.mode == "realistic-coverage":
        return realistic_coverage()
    return mechanism_gate()


if __name__ == "__main__":
    sys.exit(main())
