"""End-to-end replays on CPU (tiny random Llama, one worker process per tenant)."""
import os
import stat
import subprocess
from pathlib import Path

import pytest

from conftest import PLAT, base_args, read_results, run_orch, steps, turns, write_trace

REQ_TURN = {"kind", "system", "tenant", "turn", "ready", "first", "end", "tokens_out", "status", "detail"}
REQ_STEP = {"kind", "system", "tenant", "step", "ready", "end", "status"}


def units_of(rows):
    return [r for r in rows if r["kind"] in ("turn", "step")]


def check_schema(rows, system):
    assert rows[0]["kind"] == "run" and rows[-1]["kind"] == "run_end"
    for k in ("system", "trace", "trace_sha256", "gpu", "budget_bytes", "start", "stop", "config"):
        assert k in rows[0]
    assert rows[0]["system"] == system
    for r in units_of(rows):
        assert (REQ_TURN if r["kind"] == "turn" else REQ_STEP) <= set(r)
        assert r["status"] in ("ok", "refused", "error", "unfinished", "oom")
        assert r["system"] == system


def test_timeslice_all_units_ok(mixed_trace, tmp_path):
    run = tmp_path / "run"
    assert run_orch(base_args(mixed_trace, run, "timeslice")) == 0
    rows = read_results(run / "results.jsonl")
    check_schema(rows, "platform-timeslice")
    us = units_of(rows)
    assert len(us) == 12 and all(u["status"] == "ok" for u in us), us
    t0 = rows[0]["start"]
    for tid in ("t00", "t01"):
        ts = sorted((u for u in us if u["tenant"] == tid), key=lambda u: u["turn"])
        assert all(u["ready"] <= u["first"] <= u["end"] and u["tokens_out"] == 4 for u in ts)
        for prev, cur in zip(ts, ts[1:]):  # closed loop: ready = previous end + pause
            assert abs(cur["ready"] - (prev["end"] + 0.05)) < 1e-6
        assert ts[0]["diag"]["ctx_len"] < ts[-1]["diag"]["ctx_len"]  # KV kept across turns
    t01 = min((u for u in us if u["tenant"] == "t01"), key=lambda u: u["turn"])
    assert abs(t01["ready"] - (t0 + 0.1)) < 1e-6  # first turn at start_s
    steps_ = [u for u in us if u["tenant"] == "t02"]
    assert all(u["diag"]["captured"] == [1, 8, 64] for u in steps_)
    end = rows[-1]
    assert all(w["outcome"] in ("done", "stopped_idle") for w in end["workers"].values())
    # each worker ran on its own core
    cores = [tuple(w["ready"]["cores"]) for w in end["workers"].values()]
    assert len(set(cores)) == 4


def test_failures_are_data(tmp_path):
    trace = write_trace(tmp_path / "trace.jsonl", [
        ("crash", "agent", 0.0, 0, turns("crash", 4, pause=0.1)),
        ("oom", "agent", 0.0, 0, turns("oom", 3)),
        ("hang", "tensor", 0.0, 0, steps("hang", 3)),
        ("nolo", "agent", 0.0, 0, turns("nolo", 2)),
        ("ok", "agent", 0.0, 0, turns("ok", 2)),
    ], duration_s=3.0)
    run = tmp_path / "run"
    run_orch(base_args(trace, run, "timeslice", "--grace-s", "1",
                       "--fault", "crash=crash@1", "--fault", "oom=oom@1", "--fault", "hang=hang@1",
                       "--fault", "nolo=loadfail"))
    rows = read_results(run / "results.jsonl")
    by = {}
    for u in units_of(rows):
        by.setdefault(u["tenant"], {})[u.get("turn", u.get("step"))] = u
    assert by["crash"][0]["status"] == "ok"
    assert by["crash"][1]["status"] == "error" and "died during the unit" in by["crash"][1]["detail"]
    assert all(by["crash"][i]["status"] == "error" for i in (2, 3))  # remaining units are misses
    assert [by["oom"][i]["status"] for i in range(3)] == ["ok", "oom", "ok"]  # survives its OOM
    assert by["hang"][1]["status"] == "unfinished" and by["hang"][1]["end"] is None
    assert 2 not in by["hang"]  # never became ready
    assert [by["nolo"][i]["status"] for i in range(2)] == ["error", "error"]
    assert "injected load failure" in by["nolo"][0]["detail"]
    assert all(u["status"] == "ok" for u in by["ok"].values())
    w = rows[-1]["workers"]
    assert w["crash"]["outcome"] == "crashed" and w["hang"]["outcome"] == "killed_at_run_end"
    assert w["nolo"]["outcome"] == "load_failed"


def test_unit_timeout_kills_hung_worker(tmp_path):
    trace = write_trace(tmp_path / "trace.jsonl", [("h", "agent", 0.0, 0, turns("h", 4, pause=0.05))],
                        duration_s=20.0)
    run = tmp_path / "run"
    run_orch(base_args(trace, run, "timeslice", "--unit-timeout-s", "1", "--fault", "h=hang@1"))
    us = {u["turn"]: u for u in units_of(read_results(run / "results.jsonl"))}
    assert us[0]["status"] == "ok" and us[1]["status"] == "unfinished" and "hang" in us[1]["detail"]
    assert us[2]["status"] == "error" and us[3]["status"] == "error"


def test_ckpt_lru_with_signal_fake(tmp_path):
    trace = write_trace(tmp_path / "trace.jsonl", [
        (f"t{i}", "agent", 0.05 * i, 0, turns(f"t{i}", 3, pause=0.2)) for i in range(3)], duration_s=6.0)
    run = tmp_path / "run"
    # budget fits one tenant (100 MB footprint + 600 MB ctx overhead + headroom) at a time
    assert run_orch(base_args(trace, run, "ckpt", "--budget-bytes", str(1000 << 20), "--tool", "state-fake",
                              "--fake-footprint", str(100 << 20), "--fake-toggle-delay-s", "0.05",
                              "--default-headroom-bytes", str(50 << 20))) == 0
    rows = read_results(run / "results.jsonl")
    check_schema(rows, "platform-ckpt-lru")
    us = units_of(rows)
    assert len(us) == 9 and all(u["status"] == "ok" for u in us), us
    resumed = [u for u in us if u["diag"]["resumed"]]
    assert resumed and all(u["diag"]["swap_wait_s"] >= 0.05 for u in resumed)
    for u in resumed:  # the wait for the resume is inside the latency
        assert u["first"] - u["ready"] >= 0.05
    sw = rows[0]["config"]["swapper"]
    assert sw["suspends"] >= 3 and sw["max_charged_bytes"] <= 1000 << 20 and sw["toggle_failures"] == 0
    log = (run / "swap_log.jsonl").read_text().splitlines()
    assert log


def test_ckpt_refuses_tenant_larger_than_budget(tmp_path):
    trace = write_trace(tmp_path / "trace.jsonl", [("big", "agent", 0.0, 0, turns("big", 2))], duration_s=2)
    run = tmp_path / "run"
    run_orch(base_args(trace, run, "ckpt", "--budget-bytes", str(100 << 20), "--tool", "state-fake",
                       "--fake-footprint", str(500 << 20)))
    us = units_of(read_results(run / "results.jsonl"))
    assert [u["status"] for u in us] == ["refused", "refused"]


def fake_mps_control(tmp_path):
    log = tmp_path / "mps_calls.log"
    script = tmp_path / "fake-mps-control"
    script.write_text(f"""#!/bin/bash
echo "$@ pipe=$CUDA_MPS_PIPE_DIRECTORY stdin=$( [ "$1" = "-d" ] || cat )" >> {log}
""")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script, log


def test_mps_daemon_env_limits_and_always_stopped(mixed_trace, tmp_path):
    script, log = fake_mps_control(tmp_path)
    run = tmp_path / "run"
    assert run_orch(base_args(mixed_trace, run, "mps", "--mps-control", script, "--mps-limits",
                              "--mps-thread-pct", "25")) == 0
    rows = read_results(run / "results.jsonl")
    check_schema(rows, "platform-mps-limits")
    calls = log.read_text().splitlines()
    assert calls[0].startswith("-d pipe=/tmp/djmps-") and "quit" in calls[-1]
    pipe = rows[0]["config"]["mps"]["pipe_dir"]
    assert len(pipe) < 40 and not os.path.exists(pipe)  # private, short, removed
    assert rows[0]["config"]["mps"]["client_mem_limit_bytes"] == (1 << 30) // 4
    # the workers really got the client environment
    import mps
    env = mps.client_env({"CUDA_MPS_PIPE_DIRECTORY": pipe}, (1 << 30) // 4, 25)
    assert env["CUDA_MPS_PINNED_DEVICE_MEM_LIMIT"] == "0=256M" and env["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] == "25"


def test_mps_stopped_even_when_run_fails(tmp_path, mixed_trace):
    script, log = fake_mps_control(tmp_path)
    run = tmp_path / "run"
    rc = run_orch(base_args(mixed_trace, run, "mps", "--mps-control", script, "--python", "/nonexistent/py"))
    assert rc == 1
    assert "quit" in log.read_text().splitlines()[-1]
    rows = read_results(run / "results.jsonl")
    assert units_of(rows) and all(u["status"] == "error" for u in units_of(rows))


def test_uvm_shim_builds_and_exports():
    r = subprocess.run([str(PLAT / "uvm" / "build.sh")], capture_output=True, text=True)
    if r.returncode != 0 and "cuda.h" in r.stderr:
        pytest.skip("CUDA headers absent")
    assert r.returncode == 0, r.stderr
    syms = subprocess.run(["nm", "-D", str(PLAT / "uvm" / "libuvm_shim.so")], capture_output=True,
                          text=True).stdout
    for s in ("uvm_alloc", "uvm_free", "uvm_shim_bytes_in_use", "uvm_shim_peak_bytes", "uvm_shim_reset_peak"):
        assert f" T {s}" in syms
    assert "cuMemAllocManaged" in syms


def test_uvm_mode_cpu_refuses_missing_shim(mixed_trace, tmp_path):
    run = tmp_path / "run"
    assert run_orch(base_args(mixed_trace, run, "uvm", "--uvm-so", tmp_path / "missing.so")) == 1
    rows = read_results(run / "results.jsonl")
    assert "UVM shim missing" in rows[-1]["errors"][0]


def test_ballast_plan():
    import ballast
    G = 1 << 30
    assert ballast.plan(45 * G, 46 * G, 24 * G) == 21 * G
    assert ballast.plan(20 * G, 46 * G, 24 * G) is None


def test_cap_fraction_recorded(mixed_trace, tmp_path):
    run = tmp_path / "run"
    assert run_orch(base_args(mixed_trace, run, "timeslice", "--cap", "--total-bytes", str(8 << 30))) == 0
    rows = read_results(run / "results.jsonl")
    assert rows[0]["system"] == "platform-timeslice-cap"
    assert abs(rows[0]["config"]["mem_fraction"] - (1 / 4) / 8) < 1e-9


def test_reader_matches_b1_convention():
    import trace_io
    t = {"tenant": "x", "context_tokens": 5, "rng_seed": 7}
    u = {"kind": "turn", "turn": 2, "new_input_tokens": 4}
    assert trace_io.unit_ids(t, u, 1000) == trace_io.synth_ids("7-turn-2", 4, 1000)
    assert trace_io.prefix_ids(t, 3, 1000) == trace_io.context_ids(t, 1000)[:3]


def test_patch_steps_in_replay(tmp_path):
    ps = steps("p", 3, prefix=12)
    for s in ps:
        s["capture"] = "patch"
    trace = write_trace(tmp_path / "trace.jsonl", [("p", "tensor", 0.0, 12, ps)], duration_s=3.0)
    run = tmp_path / "run"
    assert run_orch(base_args(trace, run, "timeslice")) == 0
    us = units_of(read_results(run / "results.jsonl"))
    assert len(us) == 3 and all(u["status"] == "ok" and u["diag"]["logits"] == [1, 512] for u in us)
