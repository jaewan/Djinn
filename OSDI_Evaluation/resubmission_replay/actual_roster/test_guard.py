"""Fail-closed launcher controls; no real subprocess or GPU is launched."""
import copy
import json
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from . import guard as g, protocol as p
from .test_protocol import receipt_fixture


def observations():
    gpu = dict(name="NVIDIA A40",uuid="test_gpu",free_bytes=44*p.GIB,processes=[])
    groups = dict(own=[],peers=[],own_gpu_bytes=0)
    host = dict(host_total_bytes=126*p.GIB,host_available_bytes=120*p.GIB,
                host_processes=[],own_host_rss_bytes=0)
    return gpu, groups, host


@pytest.mark.parametrize("mutation", ["foreign","gpu","gpu_free","host","host_free","device"])
def test_observation_limits_catch_mutations(tmp_path, mutation):
    spec = p.make_scope(receipt_fixture(tmp_path))
    gpu, groups, host = observations()
    g.check_limits(spec,gpu,groups,host,initial=True)
    if mutation == "foreign": groups["peers"]=[dict(pid=42,memory_bytes=1)]
    elif mutation == "gpu": groups["own_gpu_bytes"]=37*p.GIB
    elif mutation == "gpu_free": gpu["free_bytes"]=3*p.GIB
    elif mutation == "host": host["own_host_rss_bytes"]=97*p.GIB
    elif mutation == "host_free": host["host_available_bytes"]=15*p.GIB
    elif mutation == "device": gpu["name"]="NVIDIA H100"
    with pytest.raises(RuntimeError): g.check_limits(spec,gpu,groups,host)


def test_guard_command_is_bound_not_arbitrary(tmp_path, monkeypatch):
    spec = p.make_scope(receipt_fixture(tmp_path))
    path = tmp_path/"scope.json"
    path.write_text(json.dumps(spec))
    monkeypatch.setattr(p,"load_scope",lambda path:spec)
    cmd=[sys.executable,"-B","-m",g.MODULE,"reference","--scope",str(path),
         "--out",str(tmp_path/"out"),"--i-have-gpu-approval"]
    assert g.validate_launch(path,cmd)[1]["role"] == "reference"
    for i, value in ((0,"/bin/sh"),(3,"evil"),(4,"worker"),(6,"elsewhere"),(9,"--unchecked")):
        mutated=list(cmd);mutated[i]=value
        with pytest.raises(ValueError):g.validate_launch(path,mutated)


def test_child_environment_removes_network_credentials(tmp_path,monkeypatch):
    spec=p.make_scope(receipt_fixture(tmp_path))
    monkeypatch.setenv("HUGGINGFACE_API_KEY","never_log_this")
    monkeypatch.setenv("HF_TOKEN","also_not_for_child")
    env=g.child_environment(spec)
    assert "HUGGINGFACE_API_KEY" not in env and "HF_TOKEN" not in env
    assert env["HF_HUB_OFFLINE"]=="1" and env["R9AI_GUARD"]==p.fingerprint(spec)
    assert env["HF_HUB_CACHE"]==p.cache_root(spec)


@pytest.mark.parametrize("fault", [None,"foreign","uuid","cleanup","nonzero"])
def test_execute_preserves_failures_and_only_cleans_owned_group(tmp_path,monkeypatch,fault):
    spec=p.make_scope(receipt_fixture(tmp_path))
    path=tmp_path/"scope.json";path.write_text(json.dumps(spec))
    binding=dict(scope_path=str(path),scope_file_sha256=p.file_sha(path),scope_sha256=p.fingerprint(spec),role="reference")
    gpu,groups,host=observations()
    calls=[]
    def snapshot(query_timeout_s, *, previous_completed_ns=None, active_deadline_ns=None):
        assert query_timeout_s == 30
        calls.append(1)
        value=copy.deepcopy(gpu)
        value["snapshot_end_ns"] = g.time.monotonic_ns()
        if len(calls)==2 and fault=="uuid":value["uuid"]="changed"
        return value
    def classify(snapshot,pid):
        assert pid==12345
        result=copy.deepcopy(groups)
        if fault=="foreign" and len(calls)==2:result["peers"]=[dict(pid=77,memory_bytes=1)]
        return result
    child=SimpleNamespace(pid=12345,returncode=3 if fault=="nonzero" else 0,poll=lambda:0)
    cleaned=[]
    def stop(value):
        assert value is child;cleaned.append(value.pid)
        return dict(cleanup_complete=fault!="cleanup",active_remaining=[] if fault!="cleanup" else [12345])
    monkeypatch.setattr(g,"gpu_snapshot",snapshot)
    monkeypatch.setattr(g,"classify",classify)
    monkeypatch.setattr(g,"host_snapshot",lambda pgid=None:copy.deepcopy(host))
    monkeypatch.setattr(g,"ports_available",lambda spec:None)
    monkeypatch.setattr(g.subprocess,"Popen",lambda *a,**kw:child)
    monkeypatch.setattr(g,"stop_owned_group",stop)
    monkeypatch.setattr(p,"load_scope",lambda path:spec)
    result=g.execute(spec,binding,["not_executed"],tmp_path/"guard.log")
    assert cleaned==[12345] and result["peer_termination_attempts"]==0
    assert result["failure"] is None if fault in (None,"nonzero") else result["failure"] is not None
    assert result["returncode"]==(3 if fault=="nonzero" else 0)
    assert (tmp_path/"guard.status.json").is_file() and (tmp_path/"guard.census.jsonl").is_file()


SUMMARY = "GPU-test, NVIDIA A40, 560.35.03, 46080, 45056, 0\n"


def test_both_queries_use_frozen_timeout_and_preserve_actual_elapsed(monkeypatch):
    ticks = iter([1, 2, 6, 7, 12, 13])
    monkeypatch.setattr(g.time, "monotonic_ns", lambda: next(ticks) * 1_000_000_000)
    calls = []
    def output(command, **kwargs):
        calls.append((command, kwargs))
        return SUMMARY if len(calls) == 1 else "123, 1024\n456, 0\n"
    monkeypatch.setattr(g.subprocess, "check_output", output)
    row = g.gpu_snapshot(30, previous_completed_ns=500_000_000)
    assert len(calls) == 2
    assert calls[0][0][1].startswith("--query-gpu=")
    assert calls[1][0][1] == "--query-compute-apps=pid,used_gpu_memory"
    assert all(kwargs == dict(text=True, stderr=subprocess.PIPE, timeout=30.0) for _, kwargs in calls)
    assert row["processes"] == [{"pid": 123, "memory_bytes": p.GIB}, {"pid": 456, "memory_bytes": 0}]
    assert row["gpu_summary_duration_s"] == 4.0
    assert row["gpu_processes_duration_s"] == 5.0
    assert row["snapshot_duration_s"] == 12.0
    assert row["monotonic_ns"] == row["snapshot_end_ns"] == 13_000_000_000
    assert row["interval_since_previous_completed_sample_s"] == 12.5
    assert all(type(row[key]) is float and math.isfinite(row[key]) and row[key] >= 0 for key in
               ("gpu_summary_duration_s", "gpu_processes_duration_s", "snapshot_duration_s"))


def test_each_query_is_capped_by_remaining_active_deadline(monkeypatch):
    ticks = iter([1, 2, 20, 21, 23, 24])
    monkeypatch.setattr(g.time, "monotonic_ns", lambda: next(ticks) * 1_000_000_000)
    timeouts = []
    def output(command, **kwargs):
        timeouts.append(kwargs["timeout"])
        return SUMMARY if command[1].startswith("--query-gpu=") else ""
    monkeypatch.setattr(g.subprocess, "check_output", output)
    row = g.gpu_snapshot(30, active_deadline_ns=35_000_000_000)
    assert timeouts == [30.0, 14.0]
    assert row["gpu_summary_effective_timeout_s"] == 30.0
    assert row["gpu_processes_effective_timeout_s"] == 14.0
    assert row["snapshot_active_deadline_ns"] == 35_000_000_000
    assert row["interval_since_previous_completed_sample_s"] is None


@pytest.mark.parametrize("timeout", [None, True, 0, -1, 3, 29, 31, 30.0, float("inf"), float("nan")])
def test_query_timeout_is_not_a_widenable_or_missing_option(monkeypatch, timeout):
    monkeypatch.setattr(g.subprocess, "check_output", lambda *a, **kw: pytest.fail("unexpected query"))
    with pytest.raises(ValueError, match="frozen 30-second"):
        g.gpu_snapshot(timeout)


@pytest.mark.parametrize("summary,processes", [
    ("", ""), (SUMMARY + SUMMARY, ""), ("GPU-test,NVIDIA A40,560,1,2,0", ""),
    ("GPU-test,NVIDIA A40,560,46080,45056,101", ""), (SUMMARY, "12,N/A"),
    (SUMMARY, "12,1,extra"), (SUMMARY, "12,1\n12,2"), (SUMMARY, "0,1"),
    (SUMMARY, "12,-1"), ("GPU-test,NVIDIA A40,N/A,46080,45056,0", "")])
def test_complete_query_parsing_fails_closed(monkeypatch, summary, processes):
    calls = []
    def output(command, **kwargs):
        calls.append(command)
        return summary if len(calls) == 1 else processes
    monkeypatch.setattr(g.subprocess, "check_output", output)
    with pytest.raises((ValueError, RuntimeError)) as caught:
        g.gpu_snapshot(30)
    assert len(calls) == 2  # Empty process set must come from an actual query.
    assert caught.value.r9ai_monitor_record["failed_stage"] == "parse"


@pytest.mark.parametrize("failed_query", [1, 2])
def test_timeout_propagates_and_retains_prior_successful_query_timing(monkeypatch, failed_query):
    calls = []
    def output(command, **kwargs):
        calls.append(command)
        if len(calls) == failed_query:
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        return SUMMARY
    monkeypatch.setattr(g.subprocess, "check_output", output)
    with pytest.raises(subprocess.TimeoutExpired) as caught:
        g.gpu_snapshot(30)
    record = caught.value.r9ai_monitor_record
    assert len(calls) == failed_query
    assert record["failed_stage"] == ("gpu_summary" if failed_query == 1 else "gpu_processes")
    if failed_query == 2:
        assert record["gpu_summary_duration_s"] >= 0
        assert record["gpu_summary_end_ns"] <= record["gpu_processes_start_ns"]


def test_expired_active_deadline_does_not_issue_an_unbounded_second_query(monkeypatch):
    ticks = iter([1, 2, 4, 5, 6])
    monkeypatch.setattr(g.time, "monotonic_ns", lambda: next(ticks) * 1_000_000_000)
    calls = []
    def output(command, **kwargs):
        calls.append(kwargs["timeout"])
        return SUMMARY
    monkeypatch.setattr(g.subprocess, "check_output", output)
    with pytest.raises(TimeoutError, match="before monitor query") as caught:
        g.gpu_snapshot(30, active_deadline_ns=5_000_000_000)
    assert calls == [3.0]
    assert caught.value.r9ai_monitor_record["gpu_summary_duration_s"] == 2.0


def test_successful_process_return_cannot_hide_excessive_query_wall_time(monkeypatch):
    ticks = iter([1, 2, 33, 34])
    monkeypatch.setattr(g.time, "monotonic_ns", lambda: next(ticks) * 1_000_000_000)
    monkeypatch.setattr(g.subprocess, "check_output", lambda *a, **kw: SUMMARY)
    with pytest.raises(RuntimeError, match="elapsed-time budget") as caught:
        g.gpu_snapshot(30)
    assert caught.value.r9ai_monitor_record["gpu_summary_duration_s"] == 31.0


def execution_fixture(tmp_path, monkeypatch, *, fail_query=None, expire_during_host=False):
    spec = p.make_scope(receipt_fixture(tmp_path))
    path = tmp_path / "scope.json"
    path.write_text(json.dumps(spec))
    binding = dict(scope_path=str(path), scope_file_sha256=p.file_sha(path),
                   scope_sha256=p.fingerprint(spec), role="reference")
    _, groups, host = observations()
    clock, calls, hosts, polls = [1_000_000_000], [], [], []
    def nanos():
        clock[0] += 1000
        return clock[0]
    def output(command, **kwargs):
        calls.append((command, kwargs))
        if len(calls) == fail_query:
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        clock[0] += (4 if command[1].startswith("--query-gpu=") else 3) * 1_000_000_000
        return SUMMARY if command[1].startswith("--query-gpu=") else ""
    def observed_host(pgid=None):
        hosts.append(pgid)
        if expire_during_host and len(hosts) == 2:
            clock[0] += (spec["deadline_s"] + 1) * 1_000_000_000
        return copy.deepcopy(host)
    child = SimpleNamespace(pid=12345, returncode=0,
        poll=lambda: polls.append("poll") or 0)
    def stop(value):
        assert value is child
        clock[0] += 4 * 1_000_000_000
        return dict(cleanup_complete=True, active_remaining=[])
    monkeypatch.setattr(g.time, "monotonic_ns", nanos)
    monkeypatch.setattr(g.time, "monotonic", lambda: clock[0] / 1e9)
    monkeypatch.setattr(g.subprocess, "check_output", output)
    monkeypatch.setattr(g.subprocess, "Popen", lambda *a, **kw: child)
    monkeypatch.setattr(g, "classify", lambda *a: copy.deepcopy(groups))
    monkeypatch.setattr(g, "host_snapshot", observed_host)
    monkeypatch.setattr(g, "ports_available", lambda spec: None)
    monkeypatch.setattr(g, "stop_owned_group", stop)
    monkeypatch.setattr(p, "load_scope", lambda path: spec)
    result = g.execute(spec, binding, ["not_executed"], tmp_path / "guard.log")
    rows = [json.loads(line) for line in (tmp_path / "guard.census.jsonl").read_text().splitlines()]
    return spec, result, rows, calls, polls


def test_execute_preserves_actual_query_latency_and_completed_sample_gaps(tmp_path, monkeypatch):
    spec, result, rows, calls, polls = execution_fixture(tmp_path, monkeypatch)
    assert result["schema"] == "r9ai-exclusive-functional-guard/2"
    assert result["failure"] is None and result["monitor_failures"] == []
    assert len(calls) == 6 and len(rows) == 1 and polls == ["poll"]
    assert all(call[1]["timeout"] == 30.0 for call in calls)
    assert result["initial"]["interval_since_previous_completed_sample_s"] is None
    observations = [result["initial"], *rows, result["final"]]
    for before, after in zip(observations, observations[1:]):
        assert after["interval_since_previous_completed_sample_s"] == (
            after["snapshot_end_ns"] - before["snapshot_end_ns"]) / 1e9
        assert after["interval_since_previous_completed_sample_s"] > spec["monitor_nominal_period_s"]
    for row in observations:
        assert row["gpu_summary_duration_s"] > 4 and row["gpu_processes_duration_s"] > 3
        assert row["snapshot_duration_s"] > 7
    assert result["initial"]["snapshot_active_deadline_ns"] is result["final"]["snapshot_active_deadline_ns"] is None
    assert rows[0]["snapshot_active_deadline_ns"] == result["active_deadline_ns"]
    assert result["initial"]["snapshot_end_ns"] <= result["active_start_ns"] <= rows[0]["snapshot_start_ns"]
    assert result["active_deadline_ns"] == result["active_start_ns"] + spec["deadline_s"] * 1_000_000_000
    assert rows[0]["snapshot_end_ns"] <= result["active_end_ns"] <= result["active_deadline_ns"]
    assert result["active_end_ns"] <= result["final"]["snapshot_start_ns"]


@pytest.mark.parametrize("failed_query,phase", [(1, "initial"), (3, "sample"), (4, "sample"),
                                                (5, "final"), (6, "final")])
def test_any_timeout_invalidates_execute_even_when_cleanup_is_empty(tmp_path, monkeypatch, failed_query, phase):
    _, result, _, calls, _ = execution_fixture(tmp_path, monkeypatch, fail_query=failed_query)
    assert result["failure"] is not None and "timed out" in result["failure"]
    assert len(result["monitor_failures"]) == 1
    failure = result["monitor_failures"][0]
    assert failure["phase"] == phase
    assert failure["query_record"]["failure"].startswith("TimeoutExpired:")
    assert result["returncode"] in {None, 0}  # A good child cannot launder a failed monitor.
    assert len(calls) >= failed_query


def test_active_deadline_is_checked_before_successful_child_poll(tmp_path, monkeypatch):
    _, result, rows, _, polls = execution_fixture(tmp_path, monkeypatch, expire_during_host=True)
    assert rows and result["failure"] is not None and "deadline" in result["failure"]
    assert polls == []
    assert result["active_end_ns"] > result["active_deadline_ns"]
