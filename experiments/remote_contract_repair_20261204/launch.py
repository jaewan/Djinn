"""Launch a single budgeted development measurement and retain every attempt."""

import argparse
from contextlib import ExitStack
import datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUNTIME = HERE.parents[1]
HARNESS = (
    ROOT
    / "eval_shared_state_gate_20261204/OSDI_Evaluation/resubmission_continuation/pause_share_20261128/eval_harness_20261130"
)
CPU = "/home/anna_yoon/djinn_transactional_20260912_0ncvlf/venv-cpu/bin/python"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o", "ExitOnForwardFailure=yes"]
ENV = dict(
    OMP_NUM_THREADS="2",
    OPENBLAS_NUM_THREADS="2",
    MKL_NUM_THREADS="2",
    TOKENIZERS_PARALLELISM="false",
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    PYTHONDONTWRITEBYTECODE="1",
)
SNAPSHOT = (
    Path.home() / ".cache/huggingface/hub/models--NousResearch--Meta-Llama-3-8B/snapshots"
    / "315b20096dc791d381d514deb5f8bd9c8d6d3061"
)


def stage(out):
    pointer = out / "remote-path"
    if not pointer.exists():
        remote = subprocess.check_output(
            [*SSH, "na1", "mktemp -d /tmp/djinn-owner-gate.XXXXXXXX"], text=True
        ).strip()
        pointer.write_text(remote + "\n")
    remote = (
        pointer.read_text().strip()
        + "/eval/OSDI_Evaluation/resubmission_continuation/pause_share_20261128/eval_harness_20261130"
    )
    subprocess.run([*SSH, "na1", f"mkdir -p {shlex.quote(remote)}/inputs"], check=True)
    src = [
        *HERE.glob("*.py"),
        RUNTIME / "djinn",
        *(HARNESS / d for d in ("runners", "workload", "factual_patch")),
    ]
    subprocess.run(
        ["rsync", "-a", "--exclude=__pycache__", *map(str, src), "na1:" + remote + "/"], check=True
    )
    subprocess.run(
        ["rsync", "-a", *map(str, (HERE / "inputs").glob("*.json")), "na1:" + remote + "/inputs/"],
        check=True,
    )
    for f in ("quality-protocol.json", "quality-power-protocol.json"):
        if (out / f).exists():
            subprocess.run(["rsync", "-a", str(out / f), "na1:" + remote + "/inputs/"], check=True)
    return remote


def ledger(out, row):
    with (out / "gpu-time.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())


def cleanup(p, group=False):
    if p.poll() is None:
        if group:
            os.killpg(p.pid, signal.SIGTERM)
        else:
            p.terminate()
        try:
            p.wait(timeout=15)
        except subprocess.TimeoutExpired:
            if group:
                os.killpg(p.pid, signal.SIGKILL)
            else:
                p.kill()
            p.wait()
    if group:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("action", choices=("quality", "guardrails", "qualification", "dispatch", "witness",
                                      "calibration", "prototype"))
    p.add_argument("arm", choices=("djinn", "hf"))
    p.add_argument("--budget", choices=("24", "full"), default="24")
    p.add_argument("--variant", default="")
    p.add_argument("--stage", choices=("features", "dispatch", "prototype"), default="features")
    a = p.parse_args()
    out = a.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    if socket.gethostname().split(".")[0] != "a402":
        raise RuntimeError("worker host is not a402")
    subprocess.run(['sha256sum', '-c', 'inputs/SHA256SUMS'], cwd=HERE,
                   stdout=subprocess.DEVNULL, check=True)
    remote = stage(out)
    run = out / (
        datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        + "-"
        + a.action
        + "-"
        + a.arm
        + "-"
        + a.budget
    )
    run.mkdir()
    source_dir = out / "source-versions"
    source_dir.mkdir(exist_ok=True)
    hashes = {}
    for path in sorted(HERE.glob("*.py")):
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        obj = source_dir / digest
        if not obj.exists():
            obj.write_bytes(data)
        hashes[path.name] = digest
    changed = subprocess.check_output(
        ["git", "-C", str(RUNTIME), "diff", "--name-only", "HEAD"], text=True
    ).splitlines()
    changed += subprocess.check_output(
        ["git", "-C", str(RUNTIME), "ls-files", "--others", "--exclude-standard"], text=True
    ).splitlines()
    runtime = {}
    for name in sorted(set(changed)):
        if not name.startswith(("djinn/", "tests/", "docs/")) or not (RUNTIME / name).is_file():
            continue
        data = (RUNTIME / name).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        obj = source_dir / digest
        if not obj.exists():
            obj.write_bytes(data)
        runtime[name] = digest
    (run / "runtime-source.json").write_text(json.dumps(dict(
        base=subprocess.check_output(["git", "-C", str(RUNTIME), "rev-parse", "HEAD"], text=True).strip(),
        files=runtime,
    ), indent=2) + "\n")
    (run / "source.json").write_text(json.dumps(hashes, indent=2) + "\n")
    os.environ.update(ENV, PYTHONPATH=os.pathsep.join(map(str, (RUNTIME, HARNESS))))
    sys.path[:0] = [str(HARNESS), str(RUNTIME), str(ROOT / "workload_validation_20261203/baselines_a40")]
    from campaign import lock_gpu, gpu_processes
    from runners import ballast
    from runners.djinn.runner import DjinnRunner
    from unittest.mock import patch
    import runners.djinn.runner as runner

    with ExitStack() as locks:
        lock_gpu(locks)
        old = (
            [json.loads(line) for line in (out / "gpu-time.jsonl").read_text().splitlines()]
            if (out / "gpu-time.jsonl").exists()
            else []
        )
        if {r["run"] for r in old if r["event"] == "start"} != {
            r["run"] for r in old if r["event"] == "end"
        }:
            raise RuntimeError("unclosed ledger entry requires reconciliation")
        used = sum(r.get("seconds", 0) for r in old)
        stage_used = sum(r.get("seconds", 0) for r in old if r.get("stage") == a.stage)
        if a.action == 'prototype':
            selection = json.loads((out / 'handoff-selection.json').read_text())
            if a.stage != 'prototype' or str(selection['selected_group_layers']) != a.variant:
                raise RuntimeError('prototype replay requires the frozen calibrated interval')
        remaining = min(60 * 60 - used,
                        {"features": 25 * 60, "dispatch": 15 * 60, "prototype": 20 * 60}[a.stage] - stage_used)
        if remaining < 45:
            raise RuntimeError("development GPU budget exhausted")
        start = time.monotonic()
        status = "failed"

        def expired(*_):
            raise TimeoutError("development GPU budget reached")

        signal.signal(signal.SIGALRM, expired)
        signal.alarm(int(remaining - 20))
        ledger(
            out,
            dict(
                event="start",
                run=run.name,
                utc=time.time(),
                arm=a.arm,
                action=a.action,
                budget=a.budget,
                host=socket.gethostname(),
                phase="development",
                stage=a.stage,
                variant=a.variant,
                remaining_s=remaining,
            ),
        )
        try:
            with ExitStack() as owned:
                total = (
                    int(
                        subprocess.check_output(
                            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                            text=True,
                        ).strip()
                    )
                    << 20
                )
                budget = (24 << 30) if a.budget == "24" else None
                if a.arm == "djinn":
                    trace = run / "header.jsonl"
                    trace.write_text(
                        json.dumps(dict(kind="header", duration_s=1, models={"llama3-8b": str(SNAPSHOT)}))
                        + "\n"
                    )
                    dj = DjinnRunner(
                        trace,
                        run / "unused.jsonl",
                        dict(
                            source=str(RUNTIME),
                            host_pool_gb=16,
                            budget_bytes=budget,
                            text_cap_gb=15.05,
                            hbm_margin_gb=1,
                            launch_thread=a.action in ("dispatch", "calibration", "prototype"),
                            worker_launcher=str(HERE / "worker_probe.py"),
                            public_prefix_manifest=HERE
                            / "inputs"
                            / ("witness-allowlist.json" if a.action in ("guardrails", "witness") else "allowlist.json"),
                            last_position_head=True,
                        ),
                    )
                    original = runner.worker_environment

                    def settings(*args, **kw):
                        return {
                            **original(*args, **kw),
                            "DJINN_KV_PHYSICAL_PLACEMENT": "1",
                            "TENSOR_STUDY_OBSERVATIONS": str(int(a.stage == "features")),
                            "DJINN_REMOTE_PATH_QUALIFY": str(int(a.action == "qualification")),
                            "DJINN_REMOTE_PATH_TRACE": str(int(a.action == "qualification")),
                            "DJINN_STEP_ADMISSION_TRACE": str(int(a.action in ("dispatch", "calibration", "prototype"))),
                            "DJINN_KV_RETAIN_SHARED_IDLE": str(int(a.variant != "baseline")),
                            "DJINN_STUDY_DISPATCH": str(int(a.action in ("dispatch", "calibration", "prototype"))),
                            "DJINN_STUDY_WITNESS": str(int(a.action == "witness")),
                            **({"DJINN_IDLE_PARK": "0"} if a.action == "witness" else {}),
                            **({"PILOT_REQUEST_LOG": "", "PILOT_LOOP_LAG": ""}
                               if a.action in ("dispatch", "calibration", "prototype") else {}),
                            **({"DJINN_PREFILL_HANDOFF": "1", "DJINN_EXACT_READ_HANDOFF": "1",
                                "DJINN_PREFILL_HANDOFF_GROUP": a.variant,
                                "DJINN_PROBE_LAYER_KV": "1",
                                "DJINN_EXACT_HANDOFF_WORKSPACE_BYTES": str(512 << 20)}
                               if a.stage == "prototype" else {}),
                        }

                    # Also tear down a partially initialized runner.
                    def stop_djinn():
                        if hasattr(dj, "thread"):
                            dj.teardown()
                        else:
                            if getattr(dj, "worker", None):
                                cleanup(dj.worker)
                            if getattr(dj, "_ballast", None):
                                ballast.stop(dj._ballast)

                    owned.callback(stop_djinn)
                    with patch.object(runner, "worker_environment", settings):
                        dj.setup()
                    port = dj.port
                else:
                    held = total - (budget or total) + (1 << 30)
                    if held:
                        owned.callback(ballast.stop, ballast.start(held, cwd=HARNESS))
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0",
                               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                               DJINN_STUDY_DISPATCH=str(int(a.action in ("dispatch", "calibration", "prototype"))),
                               DJINN_PREFILL_HANDOFF_GROUP=a.variant,
                               DJINN_EXACT_HANDOFF_WORKSPACE_BYTES=str(512 << 20))
                    log = owned.enter_context((run / "worker.log").open("x"))
                    worker = subprocess.Popen(
                        [
                            "taskset",
                            "-c",
                            "8-11",
                            sys.executable,
                            "-Bu",
                            HERE / ("native_handoff_worker.py" if a.stage == "prototype" else "native_worker.py"),
                            a.arm,
                            run,
                            str(budget or total),
                            str(SNAPSHOT),
                        ],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        env=env,
                        start_new_session=True,
                    )
                    owned.callback(cleanup, worker, True)
                    ready = run / "ready.json"
                    deadline = time.monotonic() + 160
                    while not ready.exists():
                        if worker.poll() is not None or time.monotonic() > deadline:
                            raise RuntimeError(f"worker startup failed: {log.name}")
                        time.sleep(0.1)
                    port = json.loads(ready.read_text())["port"]
                env = {
                    "GATE_EVIDENCE": remote + "/traces/" + run.name,
                    "PYTHONPATH": remote,
                    "CUDA_VISIBLE_DEVICES": "",
                    "PYTHONDONTWRITEBYTECODE": "1",
                    **ENV,
                }
                command = [
                    "env",
                    *(k + "=" + v for k, v in env.items()),
                    CPU,
                    "-Bu",
                    "wire.py",
                    a.action,
                    a.arm,
                    a.budget,
                    a.variant,
                ]
                with (run / "client.jsonl").open("x") as log, (run / "client.stderr").open("x") as errors:
                    subprocess.run(
                        [
                            *SSH,
                            "-R",
                            f"127.0.0.1:27553:127.0.0.1:{port}",
                            "na1",
                            "cd " + shlex.quote(remote) + " && exec " + shlex.join(command),
                        ],
                        stdout=log,
                        stderr=errors,
                        check=True,
                    )
            status = "ok"
        finally:
            signal.alarm(0)
            owners = gpu_processes()
            ledger(
                out,
                dict(
                    event="end",
                    run=run.name,
                    utc=time.time(),
                    seconds=time.monotonic() - start,
                    status=status,
                    stage=a.stage,
                    owners=owners,
                ),
            )
            if owners:
                raise RuntimeError(f"GPU compute owners after teardown: {owners}")


if __name__ == "__main__":
    main()
