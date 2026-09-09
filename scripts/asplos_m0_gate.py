"""Run every M0 requirement's oracle in one sitting and decide the gate.

Until now each requirement had its own oracle and they were run at different
times, on different trees, sometimes under a bounded VMU footprint because another
tenant held the GPU. "M0 is green" was therefore a claim assembled from memory
across sessions rather than something checkable. Worse, three requirements -- the
greater-than-ten-minute idle interval, parked-while-another-progresses, and bounded
cleanup after a client is killed -- are covered only by harness scripts that no
pytest test drives, so a full test run never touched them.

This runs all of them back to back against one tree and writes a single
requirement-to-evidence matrix. It exits non-zero if any requirement is unproven,
so the gate is a command rather than a recollection.

What each requirement is decided by (numbering from the work-session prompt):

1.  CPU-only PyTorch wheel, no usable /dev/nvidia*, nvidia-smi cannot run
        -> real-worker oracle driven through scripts/asplos_cpu_only_client.sh
2.  Standard Hugging Face model through ordinary PyTorch, one enablement call
3.  No coordinator/RPC/registration calls in application code
5.  Capture, submission, execution, reconstruction and materialization all on the
    public path with zero djinn.server imports
        -> the real-worker oracle
4.  A tensor-level task a completion endpoint cannot express
        -> activation patching, with an identity-substitution exactness check
6.  A private tensor survives 0 s, 1 s, 60 s and >10 minutes idle
        -> the parking oracle, once per interval
7.  Two independently owned clients interleave; one makes progress while the
    other is parked
        -> the interleave oracle (concurrency + isolation) and the parking oracle
           (progress while parked)
8.  Different model contents under one public name do not alias
        -> two real distilgpt2 checkpoints published as two revisions
9.  Killing one parked client causes bounded cleanup without corrupting the other
        -> the client-death oracle
10. Every user-visible output matches a separate fully resident local reference
        -> asserted inside the real-worker, activation-patching and
           checkpoint-identity oracles

Each sub-oracle already writes its own artifact and returns 0 only when its own
assertions hold; this composes them and does not re-judge their internals.

Resource protocol: the gate itself holds the canonical shared host-performance
lock and exclusive GPU lock for the whole run and records their identities and
acquisition/release times in the sealed artifact.

Expect roughly 25-40 minutes, dominated by the >10 minute idle interval.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from asplos_experiment import (
    ArtifactRun,
    ResourceLocks,
    huggingface_snapshot_facts,
    resource_census,
    utc_now,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

# Long enough for the previous sub-oracle's listening socket to clear, so a
# sequential run cannot look like a port collision.
SETTLE_SECONDS = 5.0
DEFAULT_MODEL_REVISION = "2290a62682d06624634c1f46a6ad5be0f47f38aa"


def _steps(
    server_cuda: str,
    report: Path,
    cpu_client: bool,
    quick: bool,
    model_revision: str,
):
    """The ordered list of sub-oracles.

    Cheapest first, so an early break costs minutes rather than the whole window.
    The long idle interval runs last for the same reason.
    """
    python = sys.executable
    scripts = REPO_ROOT / "scripts"

    idle_intervals = [0.0, 1.0, 60.0, 620.0]
    if quick:
        # Smoke shape of the same matrix: proves every oracle still runs and the
        # composition is wired, without holding a GPU for 40 minutes. It does NOT
        # decide requirement 6, which is why the summary records the mode.
        idle_intervals = [0.0, 1.0]

    steps = [
        {
            "name": "real_worker",
            "requirements": [2, 3, 5, 10],
            "argv": [
                python, str(scripts / "asplos_m0_real_worker.py"),
                "--server-cuda", server_cuda,
                "--model-revision", model_revision,
                "--report", str(report / "real_worker"),
            ],
            "timeout": 1800,
        },
        {
            "name": "activation_patching",
            "requirements": [4, 10],
            "argv": [
                python, str(scripts / "asplos_m0_activation_patching.py"),
                "--server-cuda", server_cuda,
                "--model-revision", model_revision,
                "--report", str(report / "activation_patching"),
            ],
            "timeout": 1800,
        },
        {
            "name": "checkpoint_identity",
            "requirements": [8, 10],
            "argv": [
                python, str(scripts / "asplos_m0_checkpoint_identity.py"),
                "--server-cuda", server_cuda,
                "--source-revision", model_revision,
                "--report", str(report / "checkpoint_identity"),
            ],
            "timeout": 3600,
        },
        {
            "name": "two_client_interleave",
            "requirements": [7],
            "argv": [
                python, str(scripts / "asplos_m0_two_client_interleave.py"),
                "--server-cuda", server_cuda,
                "--report", str(report / "interleave"),
            ],
            "timeout": 1800,
        },
        {
            "name": "client_death_cleanup",
            "requirements": [9],
            "argv": [
                python, str(scripts / "asplos_m0_client_death_cleanup.py"),
                "--server-cuda", server_cuda,
                "--report", str(report / "client_death"),
            ],
            "timeout": 1800,
        },
    ]

    if cpu_client:
        steps.insert(1, {
            "name": "cpu_only_wheel_client",
            "requirements": [1],
            "argv": [
                python, str(scripts / "asplos_m0_real_worker.py"),
                "--server-cuda", server_cuda,
                "--model-revision", model_revision,
                "--client-python", str(scripts / "asplos_cpu_only_client.sh"),
                "--report", str(report / "cpu_only_client"),
            ],
            "timeout": 1800,
        })

    for interval in idle_intervals:
        steps.append({
            "name": f"parking_idle_{interval:g}s",
            "requirements": [6, 7],
            "argv": [
                python, str(scripts / "asplos_m0_persistent_parking.py"),
                "--server-cuda", server_cuda,
                "--park-hold-seconds", str(interval),
                "--report", str(report / f"parking_{interval:g}s"),
            ],
            # Generous headroom beyond the idle interval itself.
            "timeout": int(interval) + 1800,
        })

    return steps


def _cpu_only_python():
    """The decisive requirement-1 interpreter, or None.

    Returns the path rather than a bool because the wrapper script reads
    ``DJINN_CPU_CLIENT_PYTHON`` from its environment and exits if it is unset. The
    pytest wrapper for this oracle sets it, so the harness worked there and nowhere
    else -- the same caller-dependency that made the real-worker oracle need its
    test to supply a cache root.
    """
    candidate = os.environ.get(
        "DJINN_CPU_CLIENT_PYTHON",
        str(REPO_ROOT.parent / ".venv-a40-cpu-client-py311/bin/python"),
    )
    if not candidate or not Path(candidate).exists():
        return None
    try:
        probe = subprocess.run(
            [candidate, "-c", "import torch; print(torch.version.cuda)"],
            capture_output=True, text=True, timeout=300,
        )
    except Exception:
        return None
    if probe.returncode != 0 or probe.stdout.strip() != "None":
        return None
    return candidate


def _run_gate(args, report: Path) -> tuple[int, dict]:
    cpu_client_python = _cpu_only_python()
    cpu_client = cpu_client_python is not None
    steps = _steps(
        args.server_cuda, report, cpu_client, args.quick, args.model_revision
    )
    summary: dict = {
        "server_cuda_visible_devices": args.server_cuda,
        "quick_mode": bool(args.quick),
        "cpu_only_client_available": cpu_client,
        "cpu_only_client_python": cpu_client_python,
        "model_revision": args.model_revision,
        "started_utc": utc_now(),
        "steps": [],
    }
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["PYTHONUNBUFFERED"] = "1"
    if cpu_client_python:
        env["DJINN_CPU_CLIENT_PYTHON"] = cpu_client_python
        for filename, command in (
            ("cpu-client-pip-freeze.txt", [cpu_client_python, "-m", "pip", "freeze", "--all"]),
            ("cpu-client-pip-inspect.json", [cpu_client_python, "-m", "pip", "inspect"]),
        ):
            result = subprocess.run(
                command, capture_output=True, text=True, timeout=300, cwd=str(REPO_ROOT)
            )
            (report / filename).write_text(result.stdout)

    started = time.time()
    for index, step in enumerate(steps):
        print(
            f"[{index + 1}/{len(steps)}] {step['name']} "
            f"(requirements {step['requirements']}) ...",
            flush=True,
        )
        step_started = time.time()
        step_started_utc = utc_now()
        try:
            completed = subprocess.run(
                step["argv"], capture_output=True, text=True,
                timeout=step["timeout"], env=env, cwd=str(REPO_ROOT),
            )
            returncode = completed.returncode
            stdout, stderr = completed.stdout, completed.stderr
        except subprocess.TimeoutExpired as exc:
            returncode = 124
            stdout = exc.stdout or ""
            stderr = exc.stderr or ""
            if isinstance(stdout, bytes):
                stdout = stdout.decode(errors="replace")
            if isinstance(stderr, bytes):
                stderr = stderr.decode(errors="replace")
            stderr += f"\ntimed out after {step['timeout']}s\n"

        stdout_path = report / f"{step['name']}.stdout.log"
        stderr_path = report / f"{step['name']}.stderr.log"
        stdout_path.write_text(stdout)
        stderr_path.write_text(stderr)
        elapsed = time.time() - step_started
        record = {
            "name": step["name"],
            "requirements": step["requirements"],
            "returncode": returncode,
            "passed": returncode == 0,
            "elapsed_seconds": round(elapsed, 1),
            "argv": step["argv"],
            "started_utc": step_started_utc,
            "ended_utc": utc_now(),
            "stdout_log": stdout_path.name,
            "stderr_log": stderr_path.name,
        }
        if returncode != 0:
            record["stdout_tail"] = stdout[-2500:]
            record["stderr_tail"] = stderr[-2500:]
        summary["steps"].append(record)
        print(
            f"    -> {'PASS' if returncode == 0 else f'FAIL rc={returncode}'} "
            f"in {elapsed:.1f}s",
            flush=True,
        )
        (report / "summary.json").write_text(
            json.dumps(summary, indent=2, default=str)
        )
        if index + 1 < len(steps):
            time.sleep(SETTLE_SECONDS)

    summary["total_seconds"] = round(time.time() - started, 1)
    summary["ended_utc"] = utc_now()
    requirements = {}
    for record in summary["steps"]:
        for requirement in record["requirements"]:
            entry = requirements.setdefault(
                requirement, {"proven": True, "oracles": []}
            )
            entry["oracles"].append(
                {"name": record["name"], "passed": record["passed"]}
            )
            if not record["passed"]:
                entry["proven"] = False
    if not cpu_client:
        requirements[1] = {
            "proven": False,
            "oracles": [],
            "note": "no CPU-only-wheel interpreter was available",
        }
    if args.quick:
        requirements[6] = {
            "proven": False,
            "oracles": requirements.get(6, {}).get("oracles", []),
            "note": "quick mode: the >10 minute idle interval was not run",
        }
    summary["requirements"] = {
        str(key): requirements[key] for key in sorted(requirements)
    }
    expected = set(range(1, 11))
    summary["requirements_without_an_oracle"] = sorted(expected - set(requirements))
    summary["m0_green"] = (
        not summary["requirements_without_an_oracle"]
        and all(entry["proven"] for entry in requirements.values())
    )
    (report / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str)
    )
    print()
    print(f"{'req':>4}  {'proven':>7}  oracles")
    for key in sorted(requirements):
        entry = requirements[key]
        names = ", ".join(
            f"{oracle['name']}{'' if oracle['passed'] else '(FAIL)'}"
            for oracle in entry["oracles"]
        ) or entry.get("note", "-")
        print(f"{key:>4}  {str(entry['proven']):>7}  {names}")
    print()
    print(f"total {summary['total_seconds']:.0f}s   M0 GREEN: {summary['m0_green']}")
    return (0 if summary["m0_green"] else 1), summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-cuda", default="0")
    parser.add_argument("--report", default=None)
    parser.add_argument("--model-revision", default=DEFAULT_MODEL_REVISION)
    parser.add_argument(
        "--quick", action="store_true",
        help="run only 0 s and 1 s idle intervals; does not prove requirement 6",
    )
    args = parser.parse_args()
    if not args.server_cuda.isdigit():
        parser.error("--server-cuda must name one physical device index")
    final_report = (
        Path(args.report) if args.report
        else REPO_ROOT / "artifacts/asplos/m0_gate_scratch"
    )
    artifact = ArtifactRun(final_report, REPO_ROOT, sys.argv)
    report = artifact.begin()
    locks = None
    cleanup_while_locked = None
    try:
        with ResourceLocks(args.server_cuda) as locks:
            artifact.write_initial_provenance({
                "locks": locks.records,
                "model": {
                    **huggingface_snapshot_facts(
                        "distilgpt2", args.model_revision
                    ),
                    "network_policy": "offline-cache-only",
                },
                "rng": {
                    "seeds": [],
                    "complete": True,
                    "note": "M0 sub-oracles contain no stochastic workload operations.",
                },
            })
            returncode, _summary = _run_gate(args, report)
            cleanup_while_locked = resource_census()
        published = artifact.finalize(returncode, {
            "locks": locks.records,
            "cleanup": cleanup_while_locked,
            "cleanup_captured_while_locked": True,
        })
    except BaseException as exc:
        try:
            if artifact.stage.exists():
                (artifact.stage / "fatal_error.txt").write_text(repr(exc) + "\n")
                published = artifact.finalize(
                    70,
                    {
                        "locks": locks.records if locks else [],
                        "fatal_error": repr(exc),
                    },
                )
                print(f"failed artifact written to {published}", file=sys.stderr)
            else:
                artifact.abandon_reservation()
        except Exception as finalize_exc:
            print(f"could not finalize failed artifact: {finalize_exc}", file=sys.stderr)
        raise
    print(f"sealed artifact written to {published}")
    return returncode


if __name__ == "__main__":
    sys.exit(main())
