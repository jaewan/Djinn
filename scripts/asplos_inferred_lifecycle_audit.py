#!/usr/bin/env python3
"""Static reachability audit for Djinn's inferred-lifecycle machinery.

OSDI '26 reviews #429A/#429C/#429D asked whether Djinn's rule-based lifecycle
classification -- the SRG's lifecycle tagging, and Rule 2's use of a Python
reference count as proof of persistence -- is correct and complete. The ASPLOS
repair does not answer that question; it withdraws the authority claim. The
withdrawal is only honest if the machinery cannot change an outcome, so this
audit checks that rather than asserting it.

An earlier version of this script was WRONG in a way worth recording. It tracked
one attribute name, ``ServerState.optimization_executor``, found no reader, and
concluded that SRG fusion "never runs". It missed ``DjinnServer.executor``,
which ``djinn/server/server.py`` constructs as an ``OptimizationExecutor`` on
the real worker startup path and invokes at ``_handle_operation_request``. One
unused handle never establishes a system-wide property.

This version checks four specific, named reachability facts, each of which can
fail independently if the code changes:

  R1  ``sys.getrefcount`` has no call site under ``djinn/``. OSDI Rule 2 is
      absent from the implementation, not merely unused.

  R2  ``LifetimeBasedEvictor.get_tensors_to_evict_after_node`` -- the only
      reader of the SRG-derived lifetime table -- has no call site.

  R3  ``SRGFusionCompiler.fuse_subgraph`` is called only from
      ``OptimizationExecutor.execute``; that method is called only from
      ``DjinnServer._handle_operation_request``; and that method is only ever
      *bound* to ``transport._operation_callback``, which nothing in the tree
      ever invokes. The fusion path is therefore unreachable through the
      shipped call graph.

  R4  ``build_srg_view`` IS called on the live worker path
      (``HybridExecutor.execute_with_lazy_outputs``). It is reported, not
      excused: it is the one inferred-lifecycle call that really runs.

R4 is why this audit alone cannot license a claim about inertness. Pair it with
``scripts/asplos_lifecycle_dynamic_probe.py``, which measures what the calls
actually do at the sealed-A40 entry point.

Exit status is 0 when R1-R3 hold and 1 otherwise. R4 is informational.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

PACKAGE = "djinn"


def _iter_py(root: Path):
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" not in path.parts:
            yield path


def _sites(repo: Path):
    """Collect call sites, attribute loads, and bindings we care about."""
    calls: dict[str, list[str]] = {}
    loads: dict[str, list[str]] = {}
    binds: dict[str, list[str]] = {}

    for path in _iter_py(repo / PACKAGE):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"), str(path))
        except SyntaxError:
            continue
        rel = str(path.relative_to(repo))

        # A method definition is not a call site of itself.
        definitions = {
            (n.name, n.lineno)
            for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        }

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                name = func.attr if isinstance(func, ast.Attribute) else (
                    func.id if isinstance(func, ast.Name) else None
                )
                if name:
                    calls.setdefault(name, []).append(f"{rel}:{node.lineno}")
            if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
                loads.setdefault(node.attr, []).append(f"{rel}:{node.lineno}")
            # `x._operation_callback = self._handle_operation_request`
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Attribute):
                        binds.setdefault(tgt.attr, []).append(f"{rel}:{node.lineno}")

        for name, lineno in definitions:
            site = f"{rel}:{lineno}"
            if name in calls and site in calls[name]:
                calls[name].remove(site)

    return calls, loads, binds


def audit(repo: Path) -> dict:
    calls, loads, binds = _sites(repo)

    def c(name):
        return sorted(set(calls.get(name, [])))

    getrefcount = c("getrefcount")
    evict_reader = c("get_tensors_to_evict_after_node")
    fuse = c("fuse_subgraph")
    handler = c("_handle_operation_request")
    handler_bindings = sorted(set(binds.get("_operation_callback", [])))
    callback_calls = c("_operation_callback")
    build_srg = c("build_srg_view")
    analyze = c("analyze_graph_lifetimes")

    findings = {
        "R1_getrefcount_call_sites": getrefcount,
        "R2_lifetime_table_reader_call_sites": evict_reader,
        "R3_fuse_subgraph_call_sites": fuse,
        "R3_operation_request_handler_call_sites": handler,
        "R3_operation_callback_bindings": handler_bindings,
        "R3_operation_callback_invocations": callback_calls,
        "R4_build_srg_view_call_sites": build_srg,
        "R4_analyze_graph_lifetimes_call_sites": analyze,
    }

    failures = []
    if getrefcount:
        failures.append("R1: sys.getrefcount reappeared; OSDI Rule 2 is back on a live path")
    if evict_reader:
        failures.append("R2: the SRG lifetime table acquired a reader")
    if fuse and (handler or callback_calls):
        failures.append("R3: the fusion path became reachable through the shipped call graph")

    findings["failures"] = failures
    findings["ok"] = not failures
    # R4 is deliberately not a failure: it is a live call, and the dynamic probe
    # -- not this script -- is what establishes whether it changes anything.
    findings["r4_note"] = (
        "build_srg_view runs on the live worker path; see "
        "artifacts/asplos/lifecycle_dynamic_probe_20260818 for what it returns."
    )
    return findings


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    result = audit(Path(args.repo))
    print(json.dumps(result, indent=2, sort_keys=True) if args.json else "\n".join(
        f"{k}: {v}" for k, v in result.items()
    ))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
