"""Complete invented CPU histories and discriminating saved-data controls."""
import copy
import json
import sys
from unittest.mock import patch

import pytest
import torch

from OSDI_Evaluation.resubmission_replay.actual_roster import test_reduce as fixtures
from . import protocol as p, reduce as r
from .test_protocol import scope_fixture


def raw_fixture(tmp_path, stage="control12"):
    """Extend the inherited invented fixture, never an acquired old scope."""
    spec = scope_fixture(tmp_path, stage)
    with patch.object(p.actual, "make_scope", return_value=spec):
        raw, outputs = fixtures.g50_raw_fixture(tmp_path)
    public, baseline, worker = (raw[name] for name in ("public", "baseline", "worker"))
    public["schema"] = p.SCHEMA
    public["initial"] = copy.deepcopy(public["setup"][0]["before"])
    public["initial"]["monotonic_ns"] = 1
    events = []
    def copies(key, action, start, *, cold=False):
        direction = "h2d" if action in {"register", "reactivate"} else "d2h"
        for index, (kind, field) in enumerate((("weight", "expected_weight_bytes"), ("buffer", "expected_aux_bytes"))):
            if cold and kind == "buffer":
                continue
            events.append({"role": kind, "direction": direction, "bytes": spec["models"][key][field],
                "source_device": "cpu" if direction == "h2d" else "cuda:0",
                "target_device": "cuda:0" if direction == "h2d" else "cpu",
                "start_ns": start + 1 + index * 2, "end_ns": start + 2 + index * 2,
                "operation": "Tensor.copy_", "completion": "API issuance; enclosing fence"})
    for index, row in enumerate(public["setup"]):
        row["start_ns"] = 2 + index * 20
        row["before"]["monotonic_ns"] = row["start_ns"] - 1
        row["registration_end_ns"] = row["registered"]["monotonic_ns"] - 1
        row["retirement"]["role"] = "setup"
        copies(row["model"], "register", row["start_ns"], cold=True)
        copies(row["model"], "retire", row["retirement"]["start_ns"], cold=True)
    for row in public["requests"]:
        fresh = row["after"]["copy_events"][row["before"]["copy_count"]:]
        for event in fresh:
            event.update(operation="Tensor.copy_", completion="API issuance; enclosing fence")
        cursor = 0
        for op in row["operations"]:
            if op["kind"] in {"retire", "reactivate"}:
                group = fresh[cursor:cursor + 2]
                op["end_ns"] = group[-1]["end_ns"] + 1
                cursor += 2
        events.extend(fresh)
    final_start = public["requests"][-1]["service_cycle_end_ns"] + 100
    terminal_events = worker["lifecycle"][-len(public["final_retirements"]):]
    for index, (op, event) in enumerate(zip(public["final_retirements"], terminal_events)):
        start = final_start + index * 10
        op.update(role="terminal_cleanup", start_ns=start, end_ns=start + 7)
        event.update(start_ns=start + 1, end_ns=start + 6)
        copies(op["model"], "retire", start)
    public["trace_end"] = public["requests"][-1]["after"]
    public["final"].update(monotonic_ns=final_start + 100, forward_count=len(spec["trace"]))
    worker["copies"] = events
    for obs in r.observations(public):
        prefix = [event for event in events if event["end_ns"] <= obs["monotonic_ns"]]
        obs.update(copy_count=len(prefix), copy_events=prefix,
                   copy_totals={key: sum(event["bytes"] for event in prefix
                       if event["role"] + "_" + event["direction"] + "_bytes" == key) for key in r.COPY_KEYS})
        host = {}
        for model_index, model in enumerate(obs["models"].values()):
            for index, part in enumerate(model["parameters"] + model["buffers"]):
                part.setdefault("storage", 10000000 + model_index * 100000 + index)
                part["storage_bytes"] = part["bytes"]
                if part["device"] == "cpu":
                    host[part["storage"]] = part["storage_bytes"]
        for reg in obs["registrations"].values():
            reg.update(host_weights=[], block_host_buffers=[])
        obs["known_model_host_storage_bytes"] = sum(host.values())
    native_events = []
    for row in baseline["requests"]:
        new_ops, clock = [], row["request_start_ns"] + 1
        for key in row["evicted"]:
            new_ops.append({"kind": "retire", "role": "victim_retirement", "model": key,
                            "start_ns": clock, "end_ns": clock + 8})
            clock += 10
        if not row["hit"]:
            for index, transfer in enumerate(row["transfers"]):
                transfer.update(start_ns=clock + 2 + index * 2, end_ns=clock + 3 + index * 2)
            new_ops.append({"kind": "h2d", "role": "activation", "model": row["model"],
                            "start_ns": clock, "end_ns": clock + 8})
        for op in new_ops:
            model = spec["models"][op["model"]]
            activate = op["kind"] == "h2d"
            native_events.append({"action": "activate" if activate else "retire", "name": model["model_id"],
                "revision": model["revision"], "weight_bytes": model["expected_weight_bytes"], "buffer_bytes": model["expected_aux_bytes"],
                "start_ns": op["start_ns"] + 1, "end_ns": op["end_ns"] - 1, "success": True,
                "resident_before": not activate, "resident_after": activate,
                "result": row["transfers"] if activate else {"weight_d2h_bytes": 0, "buffer_d2h_bytes": 0}})
        row["operations"] = new_ops + [op for op in row["operations"] if op["kind"] in {"forward", "close"}]
    baseline["final"].update(start_ns=final_start, end_ns=final_start + 100)
    for index, key in enumerate(baseline["requests"][-1]["resident_lru_order"]):
        model = spec["models"][key]
        native_events.append({"action": "retire", "name": model["model_id"], "revision": model["revision"],
            "weight_bytes": model["expected_weight_bytes"], "buffer_bytes": model["expected_aux_bytes"],
            "start_ns": final_start + 1 + index * 10, "end_ns": final_start + 2 + index * 10,
            "success": True, "resident_before": True, "resident_after": False,
            "result": {"weight_d2h_bytes": 0, "buffer_d2h_bytes": 0}})
    raw["native_lifecycle"] = {"schema": "r9aj-native-image-lifecycle/1", "adapters_restored": True, "events": native_events}
    return raw, outputs


def evaluate_raw(raw, outputs):
    return r.audit(**raw, load=lambda role, name: outputs[(role, name)])


@pytest.mark.parametrize("stage", ["control12", "full200pilot"])
def test_complete_exact_history_is_audited_without_gpu(tmp_path, stage):
    raw, outputs = raw_fixture(tmp_path, stage)
    result = evaluate_raw(raw, outputs)
    assert result["qualified"], [row for row in result["checks"] if not row["passed"]]
    count = len(raw["spec"]["trace"])
    assert len([row for row in result["checks"] if ".request_" in row["name"]]) == 2 * count
    assert result["policy_histories"]["public"]["requests"] == count
    assert result["summaries"]["public"]["movement"]["all_copy_api_bytes"]["weight_h2d_bytes"] > 0
    lifecycle = next(row for row in result["checks"] if row["name"] == "setup_custody_and_actual_worker_lifecycle")
    assert lifecycle["detail"]["worker_execute_calls"] == count


@pytest.fixture
def valid_raw(tmp_path):
    return raw_fixture(tmp_path)


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "owner", "revision", "full_logits", "tokens", "wire_logits",
    "close", "resident", "counter_unknown", "prefix_missing", "prefix_replay", "setup_copy", "terminal_copy",
    "terminal_release", "operation_phase", "host_bytes", "copy_outside", "scope"])
def test_discriminating_corruptions_refuse(valid_raw, mutation):
    raw, outputs = valid_raw
    pub, worker = raw["public"], raw["worker"]
    row = pub["requests"][2]
    if mutation == "missing": pub["requests"].pop()
    elif mutation == "duplicate": pub["requests"].append(pub["requests"][-1])
    elif mutation == "owner": row["owner"] = "foreign"
    elif mutation == "revision": row["revision"] = "f" * 40
    elif mutation == "full_logits":
        name = ("public", row["logits_file"])
        outputs[name] = outputs[name].clone()
        outputs[name][0, 0, -1] += 1
    elif mutation == "tokens": row["generated_ids"] = [0] * 50
    elif mutation == "wire_logits":
        name = ("public", row["complete_decoded_response"]["result"]["tensor_file"])
        outputs[name] = outputs[name][..., :128]
    elif mutation == "close": row["close"]["status"] = "error"
    elif mutation == "resident": row["offset"] += 16
    elif mutation == "counter_unknown": row["weight_h2d_bytes"] = None
    elif mutation == "prefix_missing": row["after"]["copy_events"] = row["after"]["copy_events"][:-1]
    elif mutation == "prefix_replay":
        miss = pub["requests"][0]
        assert miss["after"]["copy_count"] > miss["before"]["copy_count"]
        miss["after"]["copy_events"] = miss["before"]["copy_events"]
    elif mutation == "setup_copy": worker["copies"][0]["bytes"] += 16
    elif mutation == "terminal_copy": worker["copies"].pop()
    elif mutation == "terminal_release": raw["native_lifecycle"]["events"].pop()
    elif mutation == "operation_phase": pub["final_retirements"][0]["role"] = "setup"
    elif mutation == "host_bytes": row["after"]["known_model_host_storage_bytes"] = None
    elif mutation == "copy_outside": worker["copies"][0]["start_ns"] = 1
    elif mutation == "scope": raw["spec"]["trace"] = raw["spec"]["trace"][:-1]
    assert not evaluate_raw(raw, outputs)["qualified"], mutation


def test_reader_scope_adapter_restores_even_on_error():
    original = r.actual.validate_scope, r.actual.SCOPE_SCHEMA
    with pytest.raises(RuntimeError):
        with r.reader_profile():
            assert r.actual.SCOPE_SCHEMA == p.SCHEMA
            raise RuntimeError("reader error")
    assert original == (r.actual.validate_scope, r.actual.SCOPE_SCHEMA)


def test_missing_guard_never_qualifies(tmp_path):
    with pytest.raises(FileNotFoundError):
        r.guard_check(tmp_path / "absent.status.json", tmp_path / "capture", scope_fixture(tmp_path), "public")


@pytest.mark.parametrize("key", p.KEYS)
def test_every_actual_last_logit_and_all_50_ids_are_required(tmp_path, key):
    spec = scope_fixture(tmp_path)
    shape = spec["models"][key]["g50_logits_shape"]
    full = torch.zeros(shape, dtype=torch.float32)
    altered = full.clone()
    altered[0, 0, -1] = 1
    with pytest.raises(ValueError): r.actual.equal(full, altered, shape)
    with pytest.raises(ValueError): r.actual.tensor(full[..., :128], shape)
    with pytest.raises(ValueError): r.actual.tokens([0] * 49, shape[-1])
    with pytest.raises(ValueError): r.actual.tokens([shape[-1]] * 50, shape[-1])


def test_timing_endpoints_keep_close_and_evidence_separate(valid_raw):
    raw, _ = valid_raw
    measured = r.timings(raw["spec"], raw["public"], public=True)
    assert measured["endpoint"] == "complete_wire_response_to_CPU_client"
    assert measured["trace_episode_ns"] == measured["totals_ns"]["service_cycle_ns"] + measured["between_request_observation_and_capture_ns"]
    assert measured["totals_ns"]["service_cycle_ns"] > measured["totals_ns"]["response_ns"]
    assert measured["totals_ns"]["response_to_close_ack_ns"] > measured["totals_ns"]["close_ns"]


def test_missing_and_replayed_ledger_frames_refuse():
    encoder, decoder = r.ledger.Encoder(), r.ledger.Decoder()
    obs = {"worker_pid": 1, "worker_start_ticks": 2, "copy_count": 0,
           "copy_events": [], "copy_totals": dict.fromkeys(r.ledger.TOTAL_KEYS, 0)}
    first, second = encoder.snapshot(obs), encoder.snapshot(obs)
    with pytest.raises(ValueError): decoder.snapshot(second)
    decoder.snapshot(first)
    with pytest.raises(ValueError): decoder.snapshot(first)
    decoder.snapshot(second)


def test_consistent_but_stale_setup_prefix_is_rejected(valid_raw):
    raw, _ = valid_raw
    r.copy_history(raw["spec"], raw["public"], raw["worker"])
    row = raw["public"]["setup"][0]
    registered, before = row["registered"], row["before"]
    assert registered["copy_count"] > before["copy_count"]
    for field in ("copy_count", "copy_events", "copy_totals"):
        registered[field] = copy.deepcopy(before[field])
    with pytest.raises(ValueError, match="stale prefix"):
        r.copy_history(raw["spec"], raw["public"], raw["worker"])


def guard_fixture(tmp_path):
    spec = scope_fixture(tmp_path)
    scope, capture = tmp_path / "scope.json", tmp_path / "capture"
    scope.write_text(json.dumps(spec))
    capture.mkdir()
    (capture / "status.json").write_text(json.dumps({"environment": {"executable": sys.executable}}))
    log, census, path = tmp_path / "public.log", tmp_path / "public.census.jsonl", tmp_path / "public.status.json"
    log.write_text("invented guard record, no GPU executed\n")
    gpu = {"uuid": "test-gpu", "name": "NVIDIA A40", "driver": "test-driver", "free_bytes": 44 * p.GIB, "processes": []}
    host = {"host_available_bytes": 200 * p.GIB, "host_processes": [], "own_host_rss_bytes": 0}
    first = {**gpu, **fixtures.monitor_metadata(10**9)}
    start = first["snapshot_end_ns"] + 1000
    deadline = start + spec["deadline_s"] * 10**9
    observed = {**gpu, **host, **fixtures.monitor_metadata(start + 10**9, first["snapshot_end_ns"], active_deadline_ns=deadline),
        "peers": [], "own": [{"pid": 123, "memory_bytes": 100}], "own_gpu_bytes": 100,
        "processes": [{"pid": 123, "memory_bytes": 100}]}
    final = {**gpu, **fixtures.monitor_metadata(observed["snapshot_end_ns"] + 10**9, observed["snapshot_end_ns"])}
    census.write_text(json.dumps(observed) + "\n")
    state = {"schema": "r9ai-exclusive-functional-guard/2", "returncode": 0, "failure": None,
        "execution_profile": "exclusive_functional", "performance_comparison": False,
        "scope_and_checkpoints_unchanged": True, "monitor_query_timeout_s": 30,
        "monitor_nominal_period_s": 1.0, "monitor_failures": [], "elapsed_s": 5.0,
        "active_start_ns": start, "active_deadline_ns": deadline, "active_end_ns": observed["snapshot_end_ns"] + 1000,
        "scope_binding": {"lane": "switching", "guard_adapter": r.GUARD, "role": "public", "out": str(capture),
            "profile": spec["profile"], "scope_sha256": p.fingerprint(spec), "scope_path": str(scope), "scope_file_sha256": r.digest(scope)},
        "command": [sys.executable, "-B", "-m", r.MODULE, "public", "--scope", str(scope), "--out", str(capture), "--i-have-gpu-approval"],
        "group_cleanup": {"cleanup_complete": True, "active_remaining": [], "observation_error": None,
                          "created_pgid": 123, "signals": []},
        "owned_process_group": 123, "final_own": [], "peer_termination_attempts": 0, "sampled_not_enforced": True,
        "own_limit_bytes": spec["device_limit_bytes"], "headroom_bytes": spec["device_headroom_bytes"],
        "host_limit_bytes": spec["host_budget_bytes"], "host_headroom_bytes": spec["host_headroom_bytes"],
        "initial": first, "final": final, "initial_host": host, "final_host": host,
        "census_file": census.name, "census_sha256": r.digest(census), "log_file": log.name, "log_sha256": r.digest(log)}
    path.write_text(json.dumps(state))
    return path, capture, spec, state, census, observed


@pytest.mark.parametrize("mutation", [None, "module", "lane", "role", "scope", "guard_adapter", "driver", "cleanup",
    "monitor_period", "unknown_elapsed", "foreign", "unknown_gpu", "unknown_host", "unknown_query", "scope_file"])
def test_new_guard_reader_binds_exact_launch_and_resources(tmp_path, mutation):
    path, capture, spec, state, census, observed = guard_fixture(tmp_path)
    assert r.guard_check(path, capture, spec, "public")["samples"] == 1
    if mutation is None:
        return
    if mutation == "module": state["command"][3] = "OSDI_Evaluation.resubmission_replay.actual_roster.service"
    elif mutation == "lane": state["scope_binding"]["lane"] = "forward"
    elif mutation == "role": state["scope_binding"]["role"] = "reference"
    elif mutation == "scope": state["scope_binding"]["scope_sha256"] = "0" * 64
    elif mutation == "guard_adapter": del state["scope_binding"]["guard_adapter"]
    elif mutation == "driver": state["final"]["driver"] = "changed-driver"
    elif mutation == "cleanup": state["group_cleanup"]["cleanup_complete"] = False
    elif mutation == "monitor_period": state["monitor_nominal_period_s"] = True
    elif mutation == "unknown_elapsed": state["elapsed_s"] = None
    elif mutation == "foreign": observed["peers"] = [{"pid": 456, "memory_bytes": 100}]
    elif mutation == "unknown_gpu": observed["own_gpu_bytes"] = None
    elif mutation == "unknown_host": observed["own_host_rss_bytes"] = None
    elif mutation == "unknown_query": observed["gpu_summary_duration_s"] = None
    elif mutation == "scope_file": (tmp_path / "scope.json").write_text("{}")
    census.write_text(json.dumps(observed) + "\n")
    state["census_sha256"] = r.digest(census)
    path.write_text(json.dumps(state))
    with pytest.raises((ValueError, KeyError, TypeError)):
        r.guard_check(path, capture, spec, "public")
