"""Orchestrate the dormancy pilot across arms that cannot share a process.

vLLM and Djinn live in different virtualenvs, so each cell is a subprocess run
with that arm's own python. This module is venv-agnostic: it launches cells,
reads their JSON back, and drives the N_max search over them.

  python pilot.py <plan.json> <out_dir>

The plan names, per arm, the python to use. It also supplies the prompt token
ids once, for every arm, because two venvs tokenizing independently is how two
arms quietly stop running the same workload.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from typing import List, Optional

from .search import Budget, SearchRefused, calibrate, find_n_max
from .workload import CellResult, TurnResult, Workload

MODULE = "OSDI_Evaluation.resubmission_replay.dormancy.cell"


def load_cell(path: Path) -> CellResult:
    """Rebuild a CellResult from a cell subprocess's JSON."""
    raw = json.loads(path.read_text())
    result = CellResult(arm=raw.get("arm", "?"), workload_identity=raw.get("workload", ""),
                        sessions=raw.get("sessions", 0),
                        think_seconds=raw.get("think_seconds", 0.0),
                        failure=raw.get("failure"))
    result.gpu_bytes_idle = raw.get("gpu_bytes_idle")
    result.notes = raw.get("notes") or {}
    for row in raw.get("turns") or []:
        latency = row.get("latency")
        result.turns.append(TurnResult(
            session=row.get("session", 0), turn=row.get("turn", 0), submitted_at=0.0,
            completed_at=None if latency is None else latency,
            reused_state=row.get("reused_state"), error=row.get("error")))
    return result


class SubprocessArm:
    """Runs cells for one arm, each in a fresh process with that arm's python."""

    def __init__(self, arm: str, python: str, out: Path, base_ids: List[int],
                 repo: Path, *, connector: Optional[str] = None, extra_env=None):
        self.arm, self.python, self.out = arm, python, out
        self.base_ids, self.repo = base_ids, repo
        self.connector, self.extra_env = connector, dict(extra_env or {})

    def __call__(self, work: Workload) -> CellResult:
        import os
        tag = f"{self.arm}_N{work.sessions}_T{int(work.think_seconds)}"
        spec_path = self.out / f"{tag}.spec.json"
        result_path = self.out / f"{tag}.json"
        self.out.mkdir(parents=True, exist_ok=True)
        spec_path.write_text(json.dumps({
            "arm": self.arm, "connector": self.connector,
            "workload": work.__dict__, "workload_identity": work.identity(),
            "base_ids": self.base_ids}, indent=2))

        env = dict(os.environ, PYTHONPATH=str(self.repo), PYTHONDONTWRITEBYTECODE="1")
        env.update(self.extra_env)
        try:
            proc = subprocess.run(
                [self.python, "-B", "-m", MODULE, str(spec_path), str(result_path)],
                cwd=str(self.repo), env=env, capture_output=True, text=True)
        except OSError as exc:
            # A misconfigured interpreter for ONE arm must fail that arm, not the
            # whole pilot: the other arms' results are still worth having, and a
            # crash here would discard them.
            return CellResult(arm=self.arm, workload_identity=work.identity(),
                              sessions=work.sessions, think_seconds=work.think_seconds,
                              failure=f"cannot launch {self.python!r}: {exc!r}")
        if not result_path.is_file():
            # A cell that produced nothing is a failure of the cell, not a capacity.
            result = CellResult(arm=self.arm, workload_identity=work.identity(),
                                sessions=work.sessions, think_seconds=work.think_seconds,
                                failure=f"cell produced no result (rc={proc.returncode}): "
                                        f"{proc.stderr.strip()[-400:]}")
            return result
        result = load_cell(result_path)
        if result.workload_identity and result.workload_identity != work.identity():
            raise SearchRefused(
                f"{self.arm} ran workload {result.workload_identity}, plan says "
                f"{work.identity()}; the arms are not comparable")
        return result


def run_pilot(plan_path: Path, out: Path) -> dict:
    plan = json.loads(plan_path.read_text())
    repo = Path(plan.get("repo", Path(__file__).resolve().parents[3])).resolve()
    base_ids = plan["base_ids"]
    base = Workload(**plan["workload"])
    budget = Budget(**plan.get("budget", {}))
    summary = {"workload_identity": base.identity(), "think_seconds": base.think_seconds,
               "arms": {}}

    for entry in plan["arms"]:
        name = entry["arm"]
        runner = SubprocessArm(name, entry["python"], out / name, base_ids, repo,
                               connector=entry.get("connector"),
                               extra_env=entry.get("env"))
        record = {"python": entry["python"], "connector": entry.get("connector")}
        try:
            slo = calibrate(runner, base)
            record["slo_seconds"] = slo
            n_max, n_abs, cells = find_n_max(
                runner, base, slo_seconds=slo,
                absolute_slo_seconds=plan.get("absolute_slo_seconds"), budget=budget)
            record.update(n_max=n_max, n_max_absolute=n_abs,
                          cells=[dict(sessions=c.sessions, complete=c.complete(
                              base.turns * c.sessions), p99=c.p99(),
                              state_survival=c.state_survival(),
                              gpu_bytes_idle=c.gpu_bytes_idle, failure=c.failure)
                              for c in cells])
        except SearchRefused as exc:
            record["refused"] = str(exc)
        summary["arms"][name] = record
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main(argv):
    if len(argv) != 3:
        print(__doc__)
        return 2
    summary = run_pilot(Path(argv[1]).resolve(), Path(argv[2]).resolve())
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "cells"}
                      for k, v in summary["arms"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
