"""Run ONE dormancy cell in this interpreter, and write its result as JSON.

Each arm needs its own virtualenv -- vLLM and Djinn cannot share a process, and
loading two torch builds into one interpreter is undefined behaviour rather than
merely awkward. So a cell is a subprocess launched with that arm's python, and
this is its entry point.

A fresh process per cell is also what the campaign contract already requires,
and it is better science than reusing one: no warmed allocator, no cached pinned
blocks, no leftover CUDA context carried from the previous N.

  python -m ...dormancy.cell <spec.json> <out.json>

The spec carries explicit prompt token ids. Arms must never tokenize: two venvs
tokenizing independently is how two arms quietly stop running the same workload.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

from .arms import ArmFailure, assert_device_clean
from .driver import run_cell
from .workload import Workload, write_cell


def build_arm(spec: dict):
    kind = spec["arm"]
    if kind in ("djinn_declared", "djinn_inferred"):
        from .arm_djinn import DjinnArm
        return DjinnArm(declare=kind == "djinn_declared",
                        host_swap_pool_gb=spec.get("host_swap_pool_gb"),
                        ring_buffer_gb=spec.get("ring_buffer_gb"),
                        prefetch=spec.get("prefetch", True),
                        lease_timeout_seconds=spec.get("lease_timeout_seconds"),
                        attention=spec.get("attention", "sdpa"),
                        generation_projection=spec.get("generation_projection"))
    if kind in ("process_per_session", "process_per_session_mps"):
        # Arm A / A'. No options: the whole point is that it has none -- a
        # private process per session, nothing shared, nothing tunable.
        from .arm_process import ProcessArm
        return ProcessArm(mps=kind.endswith("_mps"))
    if kind.startswith("vllm"):
        # "vllm_kv_<name>" selects a connector when the spec does not name one.
        if kind.startswith("vllm_kv_") and not spec.get("connector"):
            spec = dict(spec, connector=kind[len("vllm_kv_"):])
        from .arm_vllm import VllmArm
        return VllmArm(connector=spec.get("connector"),
                       gpu_memory_utilization=spec.get("gpu_memory_utilization", 0.90),
                       host_tier_gb=spec.get("host_tier_gb"))
    raise ArmFailure(f"unknown arm {kind!r}")


def main(argv):
    spec = json.loads(Path(argv[1]).read_text())
    out = Path(argv[2]).resolve()
    work = Workload(**spec["workload"])
    if work.identity() != spec["workload_identity"]:
        raise ArmFailure(
            f"workload identity {work.identity()} does not match the plan's "
            f"{spec['workload_identity']}; the arms are not running the same workload")
    base_ids = spec["base_ids"]
    if not base_ids:
        raise ArmFailure("the plan must supply explicit prompt ids; an arm must not tokenize")

    try:
        assert_device_clean()
    except ArmFailure as exc:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"arm": spec["arm"], "sessions": work.sessions,
                                   "think_seconds": work.think_seconds,
                                   "failure": repr(exc)}, indent=2))
        return 3

    result = run_cell(build_arm(spec), work, base_ids)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.to_json(), indent=2))
    print(json.dumps({"arm": result.arm, "sessions": result.sessions,
                      "completed": result.complete(work.sessions * work.turns),
                      "p99": result.p99(), "state_survival": result.state_survival(),
                      "failure": result.failure}))
    return 0 if result.failure is None else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
