"""Offline evidence checks. No torch, Djinn, actor, or endpoint imports."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from .contract import (EvidenceFailure, require, read_frozen_contract, file_sha256,
                       read_frozen_oracle, verify_source_archive)


def validate_probe(step, report, expected_value=None):
    require(isinstance(report, dict), "missing probe report")
    require(report.get("close_confirmed") is True, "probe close not confirmed")
    events = report.get("events", [])
    require(isinstance(events, list) and events, "missing probe events")
    by_name = {}
    for event in events:
        require(isinstance(event, dict), "invalid event record")
        name, timestamp = event.get("name"), event.get("t_ns")
        require(type(name) is str and type(timestamp) is int and timestamp >= 0, "invalid event identity/time")
        require(type(event.get("pid")) is int and event["pid"] > 0, "event missing process identity")
        by_name.setdefault(name, []).append(timestamp)

    def at(name):
        values = by_name.get(name, [])
        require(len(values) == 1, f"missing/duplicate required event {name}")
        return values[0]

    def before(*names):
        times = [at(name) for name in names]
        require(all(a < b for a, b in zip(times, times[1:])), f"invalid event order: {names}")

    if step["op"] == "close_during_mutation":
        pre = report.get("pre_release", {})
        require(pre.get("close_pending") is True, "close not pending during issued use")
        require(pre.get("cleanup_terminal") is False, "early cleanup")
        before("work_issued", "close_submitted", "barrier_released", "completion_known",
               "custody_released", "cleanup_terminal")
        before("close_submitted", "close_accepted", "cleanup_terminal")
        if report.get("outcome") == "success":
            before("completion_known", "commit", "close_accepted")
            require(not by_name.get("known_uncommitted"), "success plus uncommitted outcome")
        elif report.get("outcome") == "revoked_known_uncommitted":
            before("close_accepted", "known_uncommitted", "cleanup_terminal")
            require(not by_name.get("commit"), "revoked request committed")
        else:
            raise EvidenceFailure("illegal normal close-race outcome")
    else:
        before("response_custody_acquired", "close_submitted", "barrier_released", "response_terminal")
        before("close_submitted", "cleanup_terminal")
        require(type(report.get("response_charged_at_pause")) is int and
                report["response_charged_at_pause"] > 0, "no real response charge at pause")
        require(report.get("response_charged_after") == 0, "response charge did not drain")
        if at("cleanup_terminal") < at("barrier_released"):
            held = report.get("response_charged_after_close_while_paused")
            require(type(held) is int and held > 0, "no custody proof after early close")
        if step.get("abandon", False):
            require(report.get("outcome") == "delivery_abandoned", "abandonment outcome")
            require(report.get("delivered") is None, "abandoned delivery reported a value")
        else:
            require(report.get("outcome") == "success", "delivery failed")
            require(expected_value is not None and report.get("delivered") == expected_value,
                    "delivered snapshot differs from independent pre-close oracle")


def validate_history(history, expected, result):
    require(result.get("history") == history.get("id", history.get("history")), "history identity")
    records = result.get("steps", [])
    require(len(records) == len(history["steps"]), "missing/extra history steps")
    observations = {}
    for index, (step, record) in enumerate(zip(history["steps"], records), 1):
        require(record.get("index") == index and record.get("request") == step, "step identity/order drift")
        require(record.get("outcome") == step.get("expect_error", "success"),
                f"unexpected outcome at step {index}: {record.get('outcome')}")
        if step.get("fault") == "after_write":
            evidence = record.get("fault_evidence", {})
            require(bool(evidence.get("fault_id")), "fault missing operation identity")
            sequence = evidence.get("events", [])
            times = []
            for name in ("tentative_write", "fault_injected", "completion_known"):
                selected = [event for event in sequence if event.get("name") == name]
                require(len(selected) == 1, f"missing/duplicate actual fault event {name}")
                require(type(selected[0].get("pid")) is int and selected[0]["pid"] > 0, "fault event process")
                times.append(selected[0].get("t_ns"))
            require(all(type(t) is int for t in times) and times[0] < times[1] < times[2], "fault not after actual write/before completion")
        op = step["op"]
        label = step.get("observation")
        if op in ("observe", "check"):
            require(record.get("value") == expected["observations"][label], f"wrong exact observation {label}")
        elif op == "metadata":
            for key, value in expected["geometry"][label].items():
                require(record.get("value", {}).get(key) == value, f"wrong remote geometry {label}:{key}")
        elif op in ("close_during_mutation", "delivery_during_close"):
            validate_probe(step, record.get("value"), expected.get("probe_values", {}).get(label))
        if op in ("metadata", "inventory"):
            observations[label] = record["value"]
    for assertion in history.get("assertions", []):
        field = assertion["field"]
        if assertion["kind"] == "field_equal":
            value = observations[assertion["observation"]].get(field)
            wanted = assertion["value"]
        elif assertion["kind"] == "fields_equal":
            left = observations[assertion["left_observation"]]
            right = observations[assertion["right_observation"]]
            require(field in left and field in right, "missing relational field")
            value, wanted = left[field], right[field]
        else:
            raise EvidenceFailure("unknown assertion kind")
        require(type(value) is type(wanted) and value == wanted, f"assertion failed: {assertion}")
    require(result.get("status") == "passed", "history not completed successfully")
    return {"history": result["history"], "steps": len(records), "valid": True}


def validate_runtime_evidence(run, arm, row):
    run = Path(run).resolve()
    records = row.get("runtime_evidence", {})
    require(set(records) == {"before_history", "after_history"}, "runtime provenance boundaries missing")
    identity = None
    for record in records.values():
        path = (run / record["path"]).resolve()
        require(path.is_relative_to(run) and path.is_file(), "runtime provenance path missing/foreign")
        require(file_sha256(path) == record["sha256"], "runtime provenance drift")
        report = json.loads(path.read_text())
        roles = ("driver", "worker") if arm == "actor" else ("driver", "worker", "supervisor")
        pids = []
        for role in roles:
            process = report.get(role, {})
            pid = process.get("pid")
            require(type(pid) is int and pid > 0, "runtime process identity missing")
            require(process.get("cuda_initialized") is False, "CPU runtime initialized CUDA")
            require(bool(process.get("module_origins")) and bool(process.get("executable")),
                    "runtime module/interpreter origins missing")
            if arm == "djinn":
                require(process.get("wrong_checkout") == [], "managed runtime imported foreign checkout")
            pids.append(pid)
        require(len(set(pids)) == len(roles), "runtime roles are not separate processes")
        require(identity is None or identity == pids, "runtime process changed within history")
        identity = pids
        if arm == "actor":
            require(report["worker"].get("imported_djinn_modules") == [], "actor imported Djinn runtime")
            require(not any(name == "djinn" or name.startswith("djinn.")
                            for name in report["worker"]["module_origins"]), "actor worker imports contradict independence")


def validate_run(contract, run, commitment_path):
    args = SimpleNamespace(contract=Path(contract), run=Path(run), commitment=Path(commitment_path))
    read_frozen_contract(args.contract)
    acquisition = json.loads((args.run / "ACQUISITION.json").read_text())
    commitment = json.loads(args.commitment.read_text())
    require(acquisition["run_commitment_sha256"] == file_sha256(args.commitment), "run commitment identity")
    require(commitment["arm"] == acquisition["arm"] and commitment["histories"] == acquisition["histories"], "run selection drift")
    require(commitment.get("negative_controls") == acquisition.get("negative_controls"), "negative-control selection drift")
    require(commitment["contract_sha256"] == file_sha256(args.contract), "committed contract drift")
    require(commitment["oracle_commitment_sha256"] == file_sha256(args.contract.parent / "ORACLE_COMMITMENT.json"), "oracle commitment drift")
    require(acquisition["contract_sha256"] == file_sha256(args.contract), "contract identity changed")
    require(acquisition.get("cuda_client_initialized") is False, "client initialized CUDA")
    histories = json.loads((args.contract.parent / "HISTORIES_PUBLIC.json").read_text())["histories"]
    h4 = json.loads((args.contract.parent / "H4.json").read_text())
    histories.append(h4)
    by_name = {h.get("id", h.get("history")): h for h in histories}
    expected = json.loads((args.run / "EXPECTED.json").read_text())
    frozen_expected, _ = read_frozen_oracle(args.contract)
    require(expected == {name: frozen_expected[name] for name in commitment["histories"]}, "result-local expected values differ from frozen oracle")
    require(file_sha256(args.run / "EXPECTED.json") == acquisition["expected_sha256"], "oracle artifact drift")
    before_source = json.loads((args.run / "SOURCE_BEFORE.json").read_text())
    after_source = json.loads((args.run / "SOURCE_AFTER.json").read_text())
    require(file_sha256(args.run / "SOURCE_BEFORE.json") == commitment["source_manifest_sha256"], "source commitment drift")
    require(before_source == after_source, "source changed during acquisition")
    if "H4" in commitment["histories"]:
        freeze_path = Path(commitment["both_arm_freeze"])
        require(file_sha256(freeze_path) == commitment["both_arm_freeze_sha256"], "both-arm freeze drift")
        require(json.loads(freeze_path.read_text()) == before_source, "H4 source differs from complete both-arm freeze")
    require(file_sha256(args.run / "SOURCE.tar.gz") == commitment["source_archive_sha256"], "source archive commitment drift")
    verify_source_archive(args.run / "SOURCE.tar.gz", before_source, both_arms="H4" in commitment["histories"])
    rows = json.loads((args.run / "RESULTS.json").read_text())
    offered = acquisition["histories"]
    require(len(offered) == len(set(offered)) and [r["history"] for r in rows] == offered, "missing/duplicate/reordered results")
    checks = [validate_history(by_name[r["history"]], expected[r["history"]], r) for r in rows]
    for row in rows:
        validate_runtime_evidence(args.run, acquisition["arm"], row)
    if commitment.get("negative_controls"):
        negative = json.loads((args.run / "NEGATIVE_CONTROLS.json").read_text())
        require(negative.get("status") == "passed" and negative.get("checks") == [
            "shared_write_refused_unchanged", "stale_version_refused_unchanged"], "negative controls not completed")
        initial = {"shape": [4, 4], "dtype": "torch.float32", "values": list(range(16))}
        updated = dict(initial, values=list(range(1, 17)))
        require(negative.get("shared_value") == initial and negative.get("private_value") == updated,
                "negative controls produced wrong values")
        require(negative.get("shared_refusal", {}).get("category") == "known_uncommitted" and
                negative.get("stale_refusal", {}).get("outcome") == "known_uncommitted", "backend refusal missing")
        for field in ("owners", "handles", "backings", "resident_bytes", "parked_bytes", "pending_response_bytes"):
            require(negative.get("final", {}).get(field) == 0, f"negative controls retained {field}")
        validate_runtime_evidence(args.run, acquisition["arm"], negative)
    return {"valid": True, "arm": acquisition["arm"], "histories": checks,
            "negative_controls": commitment.get("negative_controls", False),
            "source_manifest_sha256": commitment["source_manifest_sha256"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--commitment", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(validate_run(args.contract, args.run, args.commitment), indent=2))


if __name__ == "__main__":
    main()
