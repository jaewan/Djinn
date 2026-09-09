#!/usr/bin/env python3
"""Executable structural audit for LazyTensor view/mutation semantics.

This is deliberately not an H-LT1 rerun and does not contact a worker.  It asks
whether the client IR can make a write reachable when a pre-existing alias is
materialized, and whether the symbolic metadata describes a transpose.  These
are prerequisites for a correct remote implementation, independent of operator
execution on the worker.
"""

from __future__ import annotations

import json

import torch

from djinn.frontend.core.lazy_tensor import LazyTensor
from djinn.frontend.graph.subgraph_builder import SubgraphBuilder
from djinn.wire.transport.protocol import STATE_REF_OPERATION


def _leaf(name: str, shape: tuple[int, ...]) -> LazyTensor:
    return LazyTensor(
        operation=STATE_REF_OPERATION,
        inputs=[],
        kwargs={"state_id": name, "session_id": "alias-audit"},
        shape=torch.Size(shape),
        dtype=torch.float32,
        device="remote_accelerator:0",
    )


def _node(operation: str, inputs: list, shape: tuple[int, ...]) -> LazyTensor:
    return LazyTensor(
        operation=operation,
        inputs=inputs,
        kwargs={},
        shape=torch.Size(shape),
        dtype=torch.float32,
        device="remote_accelerator:0",
    )


def _ops(target: LazyTensor) -> list[str]:
    graph = SubgraphBuilder().build_remote_subgraph(target)
    return [node.operation for node in graph.operations]


def main() -> int:
    base = _leaf("base", (4, 5))
    delta = _leaf("delta", (2, 4))
    view = _node("aten::transpose", [base, 0, 1], (5, 4))
    subview = _node("aten::narrow", [view, 0, 1, 2], (2, 4))
    write = _node("aten::add_", [subview, delta], (2, 4))

    native = torch.empty(4, 5).transpose(0, 1)
    report = {
        "schema": "djinn-alias-mutation-structural-audit-v1",
        "base_materialization_operations_after_write_capture": _ops(base),
        "view_materialization_operations_after_write_capture": _ops(view),
        "write_materialization_operations": _ops(write),
        "lazy_view": {
            "is_contiguous": view.is_contiguous(),
            "stride": list(view.stride()),
        },
        "native_view": {
            "is_contiguous": native.is_contiguous(),
            "stride": list(native.stride()),
        },
    }
    report["write_reachable_from_base"] = "aten::add_" in report[
        "base_materialization_operations_after_write_capture"
    ]
    report["metadata_matches_native"] = report["lazy_view"] == report["native_view"]
    report["architectural_gap_observed"] = (
        not report["write_reachable_from_base"]
        and not report["metadata_matches_native"]
        and report["write_materialization_operations"][-1:] == ["aten::add_"]
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["architectural_gap_observed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
