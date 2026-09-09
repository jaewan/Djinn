"""G4 §5 code accounting: marginal, shared, total, amortised, both arms.

The counting *rule* is not reimplemented here. `_functions` and `_sloc` are
imported from `scripts/djinn_adapter_cost_measure.py`, the harness that produced
the numbers in `DJINN_ADAPTER_COST_RESULTS_V1.md`, so a change to the rule changes
both records or neither.

What this adds over v1 is the figures G4 v2 §5 requires, because a single
per-workload number can be gamed by moving workload-specific code into a helper
that two workloads happen to call:

    marginal_i                       per-workload trusted SLOC  <-- the §8 variable
    shared                           arm-wide infrastructure written on top of the
                                     chosen framework
    total(k=1) = marginal_i + shared
    total(k=2) = sum(marginal) + shared
    amortised(k)                     k=10 is labelled a projection
    declaration                      per-workload schema/bound/identity declarations
    project_maintained_framework     framework code the PROJECT must maintain

**Classification is by semantics, not reuse count.** A span is `shared` only if it
names nothing about any workload. Every classification carries its reason in the
output and the same test is applied to both arms.

Three figures beyond v1's marginal count, all declared before any Arm R code was
measured, all reported whichever way they fall:

* **declaration** is reported *separately* rather than folded in. §3 counts
  per-workload bound and schema declarations, but §3.1 froze Arm D's marginal spans
  without them (the F11 gate declares its schema and binds inside `main()`, which
  the v1 numerator excluded as harness). Rather than silently pick one reading,
  both are reported: the frozen marginal figure decides §8, and the declaration
  bucket shows whether the choice would have changed the answer.
* **whole-file shared counting.** Arm R's shared layer is one file; Arm D's is two.
  Both are counted as whole files under the same line rule, minus a named list of
  harness hooks that exist only for the oracle and the planted defects. The
  exclusion list and its reason are in the output for both arms.
* **project_maintained_framework** is the figure the marginal count cannot show.
  Neither arm counts its framework's internals -- Arm R does not count Ray, SQLite
  or `torch.save`. But Arm R's frameworks are third-party and maintained elsewhere,
  while Djinn's are this project's to maintain. That asymmetry is real, is not part
  of the §8 decision variable, and is reported explicitly rather than left for a
  reader to notice.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _load_v1_rule():
    """Import the v1 measurement rule by path; `scripts/` is not a package."""
    spec = importlib.util.spec_from_file_location(
        "djinn_adapter_cost_measure", ROOT / "scripts" / "djinn_adapter_cost_measure.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._functions, module._sloc


_functions, _sloc = _load_v1_rule()


def _docstring_lines(tree: ast.AST) -> set[int]:
    """Line numbers occupied by module, class and function docstrings.

    Excluding them is what makes whole-file counting the same rule as the
    per-function rule in `_sloc`, rather than a second, looser one.
    """
    lines: set[int] = set()
    nodes = [tree] + [n for n in ast.walk(tree)
                      if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef,
                                        ast.ClassDef))]
    for node in nodes:
        body = getattr(node, "body", None)
        if (body and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            lines.update(range(body[0].lineno, body[0].end_lineno + 1))
    return lines


def _module_sloc(path: Path, exclude: list[str] | None = None) -> tuple[int, dict]:
    """Whole-file SLOC under the same line rule, minus named excluded functions."""
    text = path.read_text()
    tree = ast.parse(text)
    skip = set(_docstring_lines(tree))
    excluded_counts: dict[str, int] = {}
    if exclude:
        # `_functions` refuses any duplicate name, which a whole file legitimately
        # has (`__init__` in two classes). Collect by name here and refuse only if
        # an EXCLUDED name is ambiguous, so an exclusion can never silently remove
        # the wrong span.
        found: dict[str, list] = {}

        def collect(node, prefix=""):
            for child in getattr(node, "body", []):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    found.setdefault(child.name, []).append(child)
                    if prefix:
                        found.setdefault(f"{prefix}.{child.name}", []).append(child)
                elif isinstance(child, ast.ClassDef):
                    collect(child, child.name)
        collect(tree)
        for name in exclude:
            nodes = found.get(name, [])
            if len(nodes) != 1:
                raise SystemExit(
                    f"{path}: excluded function {name!r} appears {len(nodes)} times; "
                    "an ambiguous exclusion could remove the wrong span")
            node = nodes[0]
            skip.update(range(node.lineno, node.end_lineno + 1))
            excluded_counts[name] = _sloc(path, node)
    total = 0
    for number, line in enumerate(text.splitlines(), start=1):
        if number in skip:
            continue
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            total += 1
    return total, excluded_counts


# ---------------------------------------------------------------------------
# Declared spans. Arm D's marginal spans are frozen by G4 v2 §3.1.
# ---------------------------------------------------------------------------

ARM_D_MARGINAL: dict[str, dict[str, Any]] = {
    "rnn_word_lm": {
        "file": "scripts/djinn_word_lm_rtt_gate.py",
        "fns": ["word_lm_train_step", "_state_tensors"],
        "why": "both name word-LM state: parameter dict keys and the LSTM hidden pair",
    },
    "emformer_online_asr": {
        "file": "scripts/djinn_emformer_rtt_gate.py",
        "fns": ["emformer_stream_step", "encode_continuation_state",
                "decode_continuation_state"],
        "why": "all three name Emformer structure: the streaming state and the "
               "four-field beam hypothesis tuple",
    },
}

ARM_D_SHARED: list[dict[str, Any]] = [
    {
        "file": "scripts/djinn_emformer_rtt_gate.py",
        "fns": ["to_refs"],
        "why": "workload-agnostic recursive tensor -> TensorRef walker; names "
               "nothing about any workload. Classified shared AGAINST Djinn's "
               "interest, per G4 v2 section 3.1.",
    },
    {
        "file": "experiments/g4/arm_d.py",
        "whole_file": True,
        "exclude": ["poison", "corrupt"],
        "why": "client-side request/receipt loop and process transport for Arm D. "
               "Harness hooks that exist only for the oracle and the plants are "
               "excluded by name, the same treatment Arm R's file gets.",
    },
    {
        "file": "experiments/g4/arm_d_worker.py",
        "whole_file": True,
        "exclude": ["poison", "corrupt", "read_state", "_plain"],
        "why": "the Arm D worker: store, registry, wire-form restore. `read_state` "
               "and `_plain` are oracle observation; `poison`/`corrupt` are plant "
               "hooks. `_unplain` is kept because the restore path needs it.",
    },
]

ARM_D_DECLARATION: dict[str, dict[str, Any]] = {
    "rnn_word_lm": {
        "file": "experiments/g4/arm_d_worker.py",
        "fns": ["_setup_word_lm"],
        "why": "the registry.register() call: name, implementation, input/output "
               "schema, dependencies, binds. Includes ~4 lines of model wiring, "
               "which INFLATES Arm D's declaration bucket rather than deflating it.",
    },
    "emformer_online_asr": {
        "file": "experiments/g4/arm_d_worker.py",
        "fns": ["_setup_emformer"],
        "why": "same, for Emformer",
    },
}

ARM_R_MARGINAL: dict[str, dict[str, Any]] = {
    "rnn_word_lm": {
        "file": "experiments/g4/arm_r_word_lm.py",
        "fns": ["step", "capture", "restore"],
        "why": "the step body, and capture/restore that name word-LM state",
    },
    "emformer_online_asr": {
        "file": "experiments/g4/arm_r_emformer.py",
        "fns": ["step", "capture", "restore"],
        "why": "the step body, and capture/restore that name Emformer structure",
    },
}

ARM_R_SHARED: list[dict[str, Any]] = [
    {
        "file": "experiments/g4/ray_transactional.py",
        "whole_file": True,
        "exclude": ["StateActorBody.poison", "StateActorBody.observe",
                    "published_state", "RayArm.poison", "RayArm.corrupt",
                    "djinn_modules"],
        "why": "the transactional metadata service and two-phase actor: versions, "
               "CAS, epochs, receipts, provenance, digests, bounds, identity. Names "
               "no workload. `observe`/`published_state` are oracle observation, "
               "`poison`/`corrupt` are plant hooks, `djinn_modules` is the §9.6 "
               "self-check -- all excluded, same treatment as Arm D's files.",
    },
]

ARM_R_DECLARATION: dict[str, dict[str, Any]] = {
    "rnn_word_lm": {
        "file": "experiments/g4/arm_r_word_lm.py",
        "fns": ["declare", "step_digest"],
        "why": "the per-workload identity declaration: dependencies and binds",
    },
    "emformer_online_asr": {
        "file": "experiments/g4/arm_r_emformer.py",
        "fns": ["declare", "step_digest"],
        "why": "same, for Emformer",
    },
}

# Framework internals the PROJECT must maintain. Not part of the §8 decision
# variable; reported because the marginal count cannot show it.
ARM_D_FRAMEWORK = [
    "djinn/core/continuation_bundle.py",
    "djinn/core/transition_registry.py",
    "djinn/server/registered_transition.py",
]
ARM_R_FRAMEWORK: list[str] = []          # ray, sqlite3, torch.save: third party


def _count(entry: dict[str, Any]) -> dict[str, Any]:
    path = ROOT / entry["file"]
    if entry.get("whole_file"):
        total, excluded = _module_sloc(path, entry.get("exclude"))
        return {"file": entry["file"], "why": entry["why"], "whole_file": True,
                "excluded_functions": excluded, "total": total}
    fns = _functions(path)
    missing = [n for n in entry["fns"] if n not in fns]
    if missing:
        raise SystemExit(f"{entry['file']}: declared functions absent: {missing}")
    per = {n: _sloc(path, fns[n]) for n in entry["fns"]}
    return {"file": entry["file"], "why": entry["why"], "per_function": per,
            "total": sum(per.values())}


def _arm(marginal: dict, shared: list, declaration: dict,
         framework: list[str]) -> dict[str, Any]:
    m = {w: _count(e) for w, e in marginal.items()}
    s = [_count(e) for e in shared]
    d = {w: _count(e) for w, e in declaration.items()}
    shared_total = sum(e["total"] for e in s)
    marginal_sum = sum(e["total"] for e in m.values())
    n = len(m) or 1
    mean_marginal = marginal_sum / n
    framework_sloc = {p: _module_sloc(ROOT / p)[0] for p in framework}
    return {
        "marginal": m,
        "shared": s,
        "shared_total": shared_total,
        "declaration": d,
        "declaration_total": sum(e["total"] for e in d.values()),
        "marginal_sum": marginal_sum,
        "total_k1": {w: e["total"] + shared_total for w, e in m.items()},
        "total_k2": marginal_sum + shared_total,
        "amortised_per_workload": {
            "k1": round(mean_marginal + shared_total, 2),
            "k2": round(mean_marginal + shared_total / 2, 2),
            "k10_PROJECTION": round(mean_marginal + shared_total / 10, 2),
        },
        "projection_caveat": (
            "k10 assumes the eleventh workload costs the measured mean marginal "
            "SLOC. Nothing here supports that; it is a projection, not a result."
        ),
        "project_maintained_framework": framework_sloc,
        "project_maintained_framework_total": sum(framework_sloc.values()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["numerator", "full"], default="full")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    record: dict[str, Any] = {
        "schema": "djinn-g4-code-accounting-v2",
        "protocol": "experiments/djinn_g4_ray_substitution_accounting_v2.md",
        "rule_source": "scripts/djinn_adapter_cost_measure.py (_functions, _sloc imported)",
        "stage": args.stage,
        "decision_variable": "marginal SLOC per workload (protocol §8.1)",
        "arm_d": _arm(ARM_D_MARGINAL, ARM_D_SHARED, ARM_D_DECLARATION,
                      ARM_D_FRAMEWORK),
    }
    if args.stage == "numerator":
        record["note"] = (
            "Arm D only. Sealed before any line of Arm R existed, so the Djinn "
            "numerator for both G4 workloads is on the record before the "
            "denominator could influence it.")
    else:
        record["arm_r"] = _arm(ARM_R_MARGINAL, ARM_R_SHARED, ARM_R_DECLARATION,
                               ARM_R_FRAMEWORK)
        d, r = record["arm_d"], record["arm_r"]
        verdicts = {}
        for workload in d["marginal"]:
            c_d = d["marginal"][workload]["total"]
            c_r = r["marginal"].get(workload, {}).get("total")
            if c_r is None:
                verdicts[workload] = {"outcome": "not_implemented"}
                continue
            if c_d <= 0.5 * c_r:
                outcome = "survives_code_condition"
            elif c_r <= 1.25 * c_d:
                outcome = "defeated_code_condition"
            else:
                outcome = "indeterminate_code_condition"
            with_declaration_d = c_d + d["declaration"][workload]["total"]
            with_declaration_r = c_r + r["declaration"][workload]["total"]
            if with_declaration_d <= 0.5 * with_declaration_r:
                sensitivity = "survives_code_condition"
            elif with_declaration_r <= 1.25 * with_declaration_d:
                sensitivity = "defeated_code_condition"
            else:
                sensitivity = "indeterminate_code_condition"
            verdicts[workload] = {
                "C_D": c_d, "C_R": c_r,
                "ratio_R_over_D": round(c_r / c_d, 3) if c_d else None,
                "outcome": outcome,
                "with_declarations": {"C_D": with_declaration_d,
                                      "C_R": with_declaration_r,
                                      "outcome": sensitivity},
                "note": "code condition only; the §8.1 verdict also requires equal "
                        "load-bearing coverage and demonstrated non-vacuity",
            }
        record["per_workload_code_condition"] = verdicts

    for arm in ("arm_d", "arm_r"):
        if arm not in record:
            continue
        a = record[arm]
        print(f"\n=== {arm} ===")
        for workload, entry in a["marginal"].items():
            print(f"  marginal    {workload:<22}{entry['total']:>5}  "
                  f"{entry.get('per_function', '')}")
        for workload, entry in a["declaration"].items():
            print(f"  declaration {workload:<22}{entry['total']:>5}")
        print(f"  shared{'':<24}{a['shared_total']:>5}  "
              f"{[e['file'].split('/')[-1] + ':' + str(e['total']) for e in a['shared']]}")
        print(f"  total k=1 {a['total_k1']}   k=2 {a['total_k2']}")
        print(f"  amortised {a['amortised_per_workload']}")
        print(f"  project-maintained framework {a['project_maintained_framework_total']}"
              f"  {a['project_maintained_framework']}")
    if "per_workload_code_condition" in record:
        print("\n=== code condition (§8.1, code axis only) ===")
        for workload, verdict in record["per_workload_code_condition"].items():
            print(f"  {workload:24} {verdict}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2, sort_keys=True))
    print(f"\nwrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
