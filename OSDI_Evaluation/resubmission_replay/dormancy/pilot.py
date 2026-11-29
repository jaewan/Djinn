"""Orchestrate the dormancy pilot across arms that cannot share a process.

vLLM and Djinn live in different virtualenvs, so each cell is a subprocess run
with that arm's own python. This module is venv-agnostic: it launches cells,
reads their JSON back, and drives the N_max search over them.

  python -m OSDI_Evaluation.resubmission_replay.dormancy.pilot <plan.json> <out_dir>

Run as a MODULE, not a script: the package uses relative imports.

The plan names, per arm, the python to use. It also supplies the prompt token
ids once, for every arm, because two venvs tokenizing independently is how two
arms quietly stop running the same workload.
"""
from __future__ import annotations

import json
import math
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
            dispatched_at=row.get('queued_for'),
            completed_at=None if latency is None else latency,
            generated_ids=row.get('generated_ids') or [], detail=row.get('detail') or {},
            reused_state=row.get("reused_state"), error=row.get("error")))
    return result


class SubprocessArm:
    """Runs cells for one arm, each in a fresh process with that arm's python."""

    def __init__(self, arm: str, python: str, out: Path, base_ids: List[int],
                 repo: Path, *, connector: Optional[str] = None, extra_env=None,
                 host_tier_gb: Optional[float] = None,
                 host_swap_pool_gb: Optional[float] = None,
                 ring_buffer_gb: Optional[float] = None,
                 prefetch: bool = True,
                 lease_timeout_seconds: Optional[float] = None,
                 gpu_memory_utilization: float = 0.90):
        self.arm, self.python, self.out = arm, python, out
        self.base_ids, self.repo = base_ids, repo
        self.connector, self.extra_env = connector, dict(extra_env or {})
        self.host_tier_gb = host_tier_gb
        self.host_swap_pool_gb = host_swap_pool_gb
        self.ring_buffer_gb = ring_buffer_gb
        self.prefetch = prefetch
        self.lease_timeout_seconds = lease_timeout_seconds
        self.gpu_memory_utilization = gpu_memory_utilization

    def __call__(self, work: Workload) -> CellResult:
        import os
        tag = f"{self.arm}_N{work.sessions}_T{int(work.think_seconds)}"
        spec_path = self.out / f"{tag}.spec.json"
        result_path = self.out / f"{tag}.json"
        self.out.mkdir(parents=True, exist_ok=True)
        spec_path.write_text(json.dumps({
            "arm": self.arm, "connector": self.connector,
            "host_tier_gb": self.host_tier_gb,
            "host_swap_pool_gb": self.host_swap_pool_gb,
            "ring_buffer_gb": self.ring_buffer_gb,
            "prefetch": self.prefetch,
            "lease_timeout_seconds": self.lease_timeout_seconds,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "workload": work.__dict__, "workload_identity": work.identity(),
            "base_ids": self.base_ids}, indent=2))

        # Put the arm interpreter's own bin/ first on PATH. Running a venv's
        # python by absolute path does NOT activate the venv, so its console
        # scripts stay invisible -- vLLM's flashinfer backend shells out to
        # `ninja` to JIT its attention kernels, the venv HAS ninja in bin/, and
        # the engine still died with "No such file or directory: 'ninja'",
        # surfacing only as "Engine core initialization failed" with an empty
        # failed-process list. Setting PATH here fixes it for this subprocess
        # alone; nothing about the venv or anyone else's environment changes.
        # NOT resolve(): a venv's bin/python is a symlink to the real
        # interpreter elsewhere, so resolving it walks out of the venv entirely
        # and names a bin/ that holds none of the venv's console scripts.
        bindir = str(Path(self.python).parent)
        env = dict(os.environ, PYTHONPATH=str(self.repo), PYTHONDONTWRITEBYTECODE="1",
                   PATH=bindir + os.pathsep + os.environ.get("PATH", ""))
        # ...and its CUDA headers. flashinfer JIT-compiles kernels at engine
        # start and the compiler cannot find curand.h: the headers ship inside
        # the venv as pip nvidia-* packages, which nothing puts on the include
        # path. Without this the engine dies compiling its sampling kernels.
        includes = _cuda_include_dirs(self.python)
        if includes:
            env["CPATH"] = os.pathsep.join(includes + [os.environ.get("CPATH", "")]).rstrip(os.pathsep)
        links = _cuda_link_dirs(self.python, self.out)
        if links:
            env["LIBRARY_PATH"] = os.pathsep.join(
                links + [os.environ.get("LIBRARY_PATH", "")]).rstrip(os.pathsep)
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
        # Keep the cell's own output whenever it says anything. A failure
        # INSIDE the arm is recorded by the arm as an exception message, and the
        # root cause it refers to ("See root cause above") went to this
        # subprocess's stderr and was dropped -- which is how a vLLM engine
        # failure read as the same opaque line three runs running.
        keep = os.environ.get("DORMANCY_LOG_DIR")
        if keep and (proc.stdout or proc.stderr):
            sink = Path(keep) / f"{tag}.cell.log"
            sink.parent.mkdir(parents=True, exist_ok=True)
            sink.write_text((proc.stdout or "") + "\n--- stderr ---\n" + (proc.stderr or ""))

        if not result_path.is_file():
            # A cell that produced nothing is a failure of the cell, not a capacity.
            result = CellResult(arm=self.arm, workload_identity=work.identity(),
                                sessions=work.sessions, think_seconds=work.think_seconds,
                                failure=f"cell produced no result (rc={proc.returncode}): "
                                        f"{proc.stderr.strip()[-400:]}")
            return result
        if not wait_for_device_drain():
            # Returning the result anyway would hand the next cell an occupied
            # card, which it correctly refuses -- so the real failure gets
            # attributed to the innocent arm that ran next.
            holders = device_holders()
            return CellResult(arm=self.arm, workload_identity=work.identity(),
                              sessions=work.sessions, think_seconds=work.think_seconds,
                              failure=f"device did not drain after this cell; still held by "
                                      f"{holders}. The next arm would refuse for a foreign "
                                      f"process it did not create.")
        result = load_cell(result_path)
        if result.workload_identity and result.workload_identity != work.identity():
            raise SearchRefused(
                f"{self.arm} ran workload {result.workload_identity}, plan says "
                f"{work.identity()}; the arms are not comparable")
        return result


def wait_for_device_drain(timeout: float = 180.0, poll: float = 2.0) -> bool:
    """Block until no compute process holds the GPU.

    A cell's subprocess can exit before the driver has released its device
    memory, so the next arm starts against a card that is still occupied. That
    is how the first smoke run failed: vLLM reported "Engine core initialization
    failed" because Djinn's worker had not finished letting go. Checking
    exclusivity only at plan start is not enough -- it has to hold between cells.
    """
    import time
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=30).stdout
        except (subprocess.SubprocessError, OSError):
            return False
        if not out.strip():
            return True
        time.sleep(poll)
    return False


def _holder_rows():
    """(pid, used_memory, owner) for every compute process on the device."""
    import os
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                              "--format=csv,noheader"], capture_output=True, text=True,
                             timeout=30).stdout
    except (subprocess.SubprocessError, OSError):
        return None
    rows = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 2 or not parts[0].isdigit():
            continue
        try:
            owner = os.stat(f"/proc/{parts[0]}").st_uid
        except OSError:
            owner = None
        rows.append((int(parts[0]), parts[1], owner))
    return rows


def device_holders():
    """Pids still holding the device, for a failure message that names names."""
    import os
    rows = _holder_rows()
    if rows is None:
        return "unknown"
    if not rows:
        return "none"
    me = os.getuid()
    return "; ".join(f"{pid}, {mem}, {'ours' if uid == me else 'ANOTHER USER'}"
                     for pid, mem, uid in rows)


def foreign_holders():
    """Device holders belonging to somebody else. Never ours to clean up."""
    import os
    rows = _holder_rows() or []
    me = os.getuid()
    return [(pid, mem) for pid, mem, uid in rows if uid is not None and uid != me]


def _cuda_include_dirs(python: str) -> list:
    """Include directories of the pip nvidia-* packages in this interpreter's venv."""
    root = Path(python).parent.parent / "lib"     # see bindir: never resolve()
    found = []
    for site in root.glob("python3.*/site-packages/nvidia"):
        found.extend(str(d) for d in sorted(site.glob("*/include")) if d.is_dir())
    return found


def _cuda_link_dirs(python: str, out: Path) -> list:
    """Where the linker can find the CUDA libraries this JIT needs.

    flashinfer builds with whatever c++ is on PATH, and here that is conda's
    toolchain, which links with conda's own ld and its own sysroot: it passes
    -L<conda>/lib64 and -L<conda>/lib64/stubs and does NOT search
    /usr/lib/x86_64-linux-gnu, so `-lcuda` fails even though the driver library
    is installed there. (System gcc finds it, which is why a shell test of the
    same link succeeded while the cell kept failing.)

    The driver library gets a directory of its OWN holding a single symlink,
    rather than putting all of /usr/lib/x86_64-linux-gnu on the link path: that
    would also offer conda's linker a second copy of every system library it
    deliberately does not use.
    """
    dirs = []
    root = Path(python).parent.parent / "lib"
    for site in root.glob("python3.*/site-packages/nvidia"):
        dirs.extend(str(d) for d in sorted(site.glob("*/lib")) if d.is_dir())
    for candidate in ("/usr/lib/x86_64-linux-gnu/libcuda.so", "/usr/lib64/libcuda.so"):
        if Path(candidate).exists():
            private = out / ".cudalink"
            private.mkdir(parents=True, exist_ok=True)
            link = private / "libcuda.so"
            if not link.exists():
                link.symlink_to(candidate)
            dirs.append(str(private))
            break
    return dirs


class DeviceNotAvailable(RuntimeError):
    """The card is not exclusively available, so no cell may start."""


def run_pilot(plan_path: Path, out: Path, *,
              require_exclusive_device: bool = True) -> dict:
    plan = json.loads(plan_path.read_text())
    repo = Path(plan.get("repo", Path(__file__).resolve().parents[3])).resolve()
    base_ids = plan["base_ids"]
    base = Workload(**plan["workload"])
    if plan.get("absolute_slo_seconds") is None:
        # search.py's own contract: the per-arm SLO "isolates capacity from raw
        # speed, and it has a cost -- arms are then held to different absolute
        # latencies -- so an absolute SLO is reported alongside it rather than
        # instead of it." The T600 pilot omitted it, and the result was an arm
        # comparison in which Djinn was judged against 18.68 s and vLLM against
        # 4.64 s purely because Djinn was slower at N=1. A reader cannot tell
        # capacity from slowness in that table. The safeguard is therefore
        # required rather than documented: choose the number before the arms
        # run, and record it in the plan.
        raise SystemExit(
            "plan must set absolute_slo_seconds: the per-arm SLO holds each arm "
            "to its own N=1 latency, so without a fixed SLO alongside it a "
            "slower arm is handed a larger budget and its N_max is not "
            "comparable. Pick one absolute bound for every arm and record it.")
    budget = Budget(**plan.get("budget", {}))
    limit = plan['absolute_slo_seconds']
    if type(limit) not in (int, float) or not math.isfinite(limit) or limit <= 0:
        raise SystemExit('absolute_slo_seconds must be finite and positive')
    if not isinstance(plan.get('reference_cells', {}), dict):
        raise SystemExit('reference_cells must map workload identities to frozen files')
    summary = {"workload_identity": base.identity(), "think_seconds": base.think_seconds,
               "arms": {}}

    # Refuse before the first cell, not after the first confusing result. An
    # occupied card makes every arm's number meaningless, and the drain gate
    # between cells would blame whichever arm happened to run next. A holder
    # belonging to another user is never ours to clean up -- we stop and say so.
    foreign = foreign_holders() if require_exclusive_device else []
    if foreign:
        raise DeviceNotAvailable(
            f"device is held by another user's process(es): {foreign}. "
            f"Not ours to terminate; the pilot needs the card exclusively.")
    if require_exclusive_device and not wait_for_device_drain(timeout=60.0):
        raise DeviceNotAvailable(
            f"device still occupied at pilot start: {device_holders()}")

    for entry in plan["arms"]:
        name = entry["arm"]
        runner = SubprocessArm(name, entry["python"], out / name, base_ids, repo,
                               connector=entry.get("connector"),
                               extra_env=entry.get("env"),
                               host_tier_gb=entry.get("host_tier_gb"),
                               host_swap_pool_gb=entry.get("host_swap_pool_gb"),
                               ring_buffer_gb=entry.get("ring_buffer_gb"),
                               prefetch=entry.get("prefetch", True),
                               lease_timeout_seconds=entry.get("lease_timeout_seconds"),
                               gpu_memory_utilization=entry.get("gpu_memory_utilization", 0.90))
        record = {"python": entry["python"], "connector": entry.get("connector"),
                  "host_tier_gb": entry.get("host_tier_gb"),
                  "host_swap_pool_gb": entry.get("host_swap_pool_gb")}
        references = plan.get('reference_cells') or {}
        record['output_validation'] = 'reference_required' if references else 'unvalidated_diagnostic'
        record['timing_endpoint'] = 'synchronous_batch_return'
        def checked(work):
            reference = None
            if references:
                from .output_validation import validate_reference
                import hashlib
                descriptor = references.get(work.identity())
                if not isinstance(descriptor, dict):
                    raise SearchRefused(f'missing frozen output reference for {work.identity()}')
                path = plan_path.parent / descriptor.get('path', '')
                if (not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()
                        != descriptor.get('sha256')):
                    raise SearchRefused('output reference file is missing or its SHA256 changed')
                reference = load_cell(path)
                validate_reference(reference, work, base_ids)
            result = runner(work)
            if reference is not None and result.complete(work.sessions * work.turns):
                from .output_validation import validate_outputs
                validate_outputs(result, reference, work, base_ids)
            return result
        try:
            slo = calibrate(checked, base)
            record["slo_seconds"] = slo
            n_max, n_abs, cells = find_n_max(
                checked, base, slo_seconds=slo,
                absolute_slo_seconds=plan.get("absolute_slo_seconds"), budget=budget)
            # A latency/completion pilot with no oracle may still diagnose the
            # engine, but must not publish an output-qualified capacity claim.
            record.update({('n_max' if references else 'diagnostic_n_max'): n_max,
                           ('n_max_absolute' if references else 'diagnostic_n_max_absolute'): n_abs})
            record['output_validation'] = 'matched_reference' if references else 'unvalidated_diagnostic'
            record.update(cells=[dict(sessions=c.sessions, complete=c.complete(
                              base.turns * c.sessions), p99=c.p99(),
                              state_survival=c.state_survival(),
                              state_survival_coverage=c.state_survival_coverage(),
                              gpu_bytes_idle=c.gpu_bytes_idle, failure=c.failure)
                              for c in cells])
        except SearchRefused as exc:
            record["refused"] = str(exc)
        summary["arms"][name] = record
    # Reference refusal can happen before any subprocess creates its directory.
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main(argv):
    if len(argv) != 3:
        print(__doc__)
        return 2
    try:
        summary = run_pilot(Path(argv[1]).resolve(), Path(argv[2]).resolve())
    except DeviceNotAvailable as exc:
        print(json.dumps({"refused": str(exc)}, indent=2))
        return 3
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "cells"}
                      for k, v in summary["arms"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
