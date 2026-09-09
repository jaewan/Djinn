"""Measure the contract-facing adapter cost of each admitted RTT workload.

H-TC1 requires "at least 50% less workload-specific remote/server adapter code
than the strongest practical alternative". That ratio has never been computed,
and the *numerator* had never been measured either. This measures the numerator
and the one denominator available without building a new baseline: the same
workload's own native transition in the same file.

## Definition, stated before the numbers

**Contract-facing workload-specific code** is code that exists only because the
workload runs through the continuation contract:

* the registered transition function;
* capture of native objects into contract tensors/metadata;
* reconstruction of native objects from carried metadata.

Explicitly **not** counted: the native workload, the experiment harness, the
oracle, arm/comparison logic, seeding, and reporting. Those are experiment cost,
not adapter cost, and counting them would inflate the numerator.

## The honest denominator problem

The transition body is largely a *re-expression* of work the native arm also
does, so the absolute line count overstates the burden. Where a file contains
both an RTT transition and a native equivalent, the **delta** is reported, and it
is the delta -- not the absolute -- that bears on H-TC1.

This is still not H-TC1's denominator. "The strongest practical alternative" is a
competent Ray actor plus a transactional metadata service, which does not exist
here. Until it does, these numbers bound the numerator and nothing more.

Spans are declared by function name and resolved from the AST, so they cannot
drift silently as the files change.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import Any

# workload -> (file, contract-facing functions, native-equivalent functions)
DECLARED: dict[str, tuple[str, list[str], list[str]]] = {
    "rnn_word_lm": (
        "scripts/djinn_word_lm_rtt_gate.py",
        ["word_lm_train_step", "_state_tensors"],
        ["native_transition"],
    ),
    "dqn_cartpole": (
        "scripts/djinn_f13_dqn_rtt_gate.py",
        ["dqn_train_step", "_capture", "_env_metadata", "_restore_env"],
        ["native_step"],
    ),
}


def _functions(path: Path) -> dict[str, ast.AST]:
    tree = ast.parse(path.read_text())
    found: dict[str, ast.AST] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # Later definitions of a duplicated name would be ambiguous; refuse.
            if node.name in found:
                raise SystemExit(f"{path}: duplicate function name {node.name!r}")
            found[node.name] = node
    return found


def _sloc(path: Path, node: ast.AST) -> int:
    """Non-blank, non-comment, non-docstring source lines of one function."""
    lines = path.read_text().splitlines()
    body = node.body
    if (body and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)):
        start = body[0].end_lineno + 1          # skip the docstring
    else:
        start = node.body[0].lineno
    span = lines[start - 1:node.end_lineno]
    return sum(1 for l in span if l.strip() and not l.strip().startswith("#"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    results: dict[str, Any] = {}

    for workload, (rel, contract_fns, native_fns) in DECLARED.items():
        path = root / rel
        fns = _functions(path)
        missing = [n for n in contract_fns + native_fns if n not in fns]
        if missing:
            raise SystemExit(f"{rel}: declared functions absent: {missing}")

        contract = {n: _sloc(path, fns[n]) for n in contract_fns}
        native = {n: _sloc(path, fns[n]) for n in native_fns}
        c_tot, n_tot = sum(contract.values()), sum(native.values())
        results[workload] = {
            "file": rel,
            "contract_facing_sloc": contract,
            "contract_facing_total": c_tot,
            "native_equivalent_sloc": native,
            "native_equivalent_total": n_tot,
            "delta_sloc": c_tot - n_tot,
            "ratio_to_native": round(c_tot / n_tot, 2) if n_tot else None,
        }

    record = {
        "schema": "djinn-adapter-cost-v1",
        "definition": ("contract-facing = registered transition + capture into "
                       "contract form + reconstruction from carried metadata; "
                       "excludes native workload, harness, oracle, arms, seeding"),
        "denominator_caveat": ("native-equivalent is the same file's own native "
                               "transition, NOT H-TC1's 'strongest practical "
                               "alternative' (a Ray actor plus transactional "
                               "metadata service), which does not exist here"),
        "workloads": results,
    }

    print(f"{'workload':<16}{'contract':>10}{'native':>9}{'delta':>8}{'ratio':>8}")
    for w, r in results.items():
        print(f"{w:<16}{r['contract_facing_total']:>10}{r['native_equivalent_total']:>9}"
              f"{r['delta_sloc']:>8}{r['ratio_to_native']:>8}")
    print("\nper-function contract-facing breakdown:")
    for w, r in results.items():
        for fn, n in r["contract_facing_sloc"].items():
            print(f"  {w:<16}{fn:<22}{n:>5}")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(record, indent=2, sort_keys=True))
        print(f"\nwrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
