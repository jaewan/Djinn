"""Frozen-history CPU acquisition through actual worker endpoints."""
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
import uuid

import torch

from .contract import (BackendFailure, EvidenceFailure, require, read_frozen_contract, file_sha256,
                       read_frozen_oracle, capture_source_manifest, verify_source_manifest,
                       archive_source)
from .oracle import native_reference, tensor_record
from .validate import validate_history


def execute_history(backend, history, expected=None):
    expected = expected or native_reference(history)
    handles, caps, retained, records = {}, {}, {}, []
    base = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    result = {"history": history.get("id", history.get("history")), "steps": records, "status": "running"}
    try:
        for index, step in enumerate(history["steps"], 1):
            op, owner, label = step["op"], step.get("owner"), step.get("observation")
            record = {"index": index, "request": step, "started_ns": time.monotonic_ns()}
            records.append(record)
            try:
                if op == "open":
                    backend.open(owner)
                elif op == "publish_shared":
                    handle, capability = backend.publish_shared(owner, base)
                    handles[step["name"]], caps[step["capability"]] = handle, capability
                elif op == "attach":
                    handles[step["name"]] = backend.attach(owner, caps[step["capability"]])
                elif op == "private_clone":
                    handles[step["name"]] = backend.private_clone(owner, handles[step["source"]])
                elif op == "view":
                    handles[step["name"]] = backend.view(owner, handles[step["source"]], step["kind"],
                                                         start=step.get("start"), stop=step.get("stop"))
                elif op == "mutate":
                    backend.mutate(owner, [(handles[w["handle"]], w["delta"]) for w in step["writes"]],
                                   fault=step.get("fault"))
                elif op == "observe":
                    value = backend.observe(owner, handles[step["source"]])
                    record["outcome"] = "success"
                    record["value"] = tensor_record(value)
                    require(record["value"] == expected["observations"][label], f"wrong value at {label}")
                    if step.get("retain", False):
                        retained[label] = value
                    del value
                elif op == "check":
                    record["outcome"] = "success"
                    record["value"] = tensor_record(retained[label])
                    require(record["value"] == expected["observations"][label], f"snapshot changed: {label}")
                elif op == "drop_snapshot":
                    del retained[label]
                elif op == "metadata":
                    record["value"] = backend.metadata(owner, handles[step["source"]])
                elif op == "inventory":
                    record["value"] = backend.inventory()
                elif op == "park":
                    record["value"] = backend.park(owner)
                elif op == "release":
                    backend.release(owner, handles.pop(step["source"]))
                elif op == "close":
                    backend.close(owner)
                elif op in ("close_during_mutation", "delivery_during_close"):
                    args = {"abandon": step.get("abandon", False)} if op == "delivery_during_close" else {}
                    probe = getattr(backend, op)(owner, handles[step["source"]], **args)
                    if type(probe.get("delivered")) is torch.Tensor:
                        probe["delivered"] = tensor_record(probe["delivered"])
                    record["value"] = probe
                else:
                    raise EvidenceFailure(f"unsupported harness operation {op}")
                record["outcome"] = "success"
            except BackendFailure as error:
                record.update(outcome=error.category, backend_code=error.code, detail=error.detail)
                if step.get("fault") == "after_write":
                    record["fault_evidence"] = backend.fault_evidence()
                if step.get("expect_error") != error.category:
                    raise
            except EvidenceFailure as error:
                record.setdefault("outcome", "evidence_failed")
                record["evidence_failure"] = str(error)
                raise
            except Exception as error:
                record.setdefault("outcome", "unexpected_exception")
                record["exception_type"] = type(error).__name__
                raise
            finally:
                record["finished_ns"] = time.monotonic_ns()
            require(record["outcome"] == step.get("expect_error", "success"), "required failure was not observed")
        require(not retained, "driver snapshots not drained")
        result["status"] = "passed"
        validate_history(history, expected, result)
    except Exception as error:
        result.update(status="failed", failure={"type": type(error).__name__, "detail": str(error),
                                               "traceback": traceback.format_exc()})
    finally:
        retained.clear()
        handles.clear()
        result["counts"] = {
            "offered_steps": len(records),
            "successful_steps": sum(r.get("outcome") == "success" for r in records),
            "known_refusal_steps": sum(r.get("outcome") in ("known_uncommitted", "revoked_known_uncommitted") for r in records),
            "unexpected_exception_steps": sum(r.get("outcome") == "unexpected_exception" for r in records),
            "evidence_failed_steps": sum("evidence_failure" in r for r in records),
            "expected_steps": len(history["steps"]),
        }
    return result


def execute_negative_controls(backend):
    """Real backend refusals; checks use native values, never facade prediction."""
    base = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    result = {"status": "running", "checks": []}
    try:
        backend.open("negative")
        shared, _ = backend.publish_shared("negative", base)
        shared_before = backend.metadata("negative", shared)
        try:
            backend.mutate("negative", [(shared, 1)])
        except BackendFailure as error:
            result["shared_refusal"] = dict(category=error.category, code=error.code)
            require(error.category == "known_uncommitted", "shared write outcome not known-uncommitted")
        else:
            raise EvidenceFailure("shared write was accepted")
        shared_after = backend.metadata("negative", shared)
        result["shared_value"] = tensor_record(backend.observe("negative", shared))
        require(result["shared_value"] == tensor_record(base), "shared refusal changed value")
        require(shared_before["version"] == shared_after["version"], "shared refusal changed version")
        result["checks"].append("shared_write_refused_unchanged")
        private = backend.private_clone("negative", shared)
        old = backend.metadata("negative", private)["version"]
        backend.mutate("negative", [(private, 1)])
        current = backend.metadata("negative", private)["version"]
        require(current != old, "successful write did not advance validity")
        try:
            report = backend.stale_mutation("negative", private, old, delta=1)
            require(report.get("outcome") == "known_uncommitted", "stale call not refused")
            result["stale_refusal"] = report
        except BackendFailure as error:
            result["stale_refusal"] = dict(outcome=error.category, code=error.code)
            require(error.category == "known_uncommitted", "stale call outcome")
        result["private_value"] = tensor_record(backend.observe("negative", private))
        require(result["private_value"] == tensor_record(base + 1), "stale call changed value")
        require(backend.metadata("negative", private)["version"] == current, "stale call changed validity")
        result["checks"].append("stale_version_refused_unchanged")
        backend.close("negative")
        result["final"] = backend.inventory()
        for field in ("owners", "handles", "backings", "resident_bytes", "parked_bytes", "pending_response_bytes"):
            require(result["final"].get(field) == 0, f"negative-control drain: {field}")
        result["status"] = "passed"
    except Exception as error:
        result.update(status="failed", failure={"type": type(error).__name__, "detail": str(error),
                                               "traceback": traceback.format_exc()})
    return result


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def runtime_evidence(backend, label, run_root):
    """Persist passive import evidence; never supply backend state semantics."""
    observer = getattr(backend, "runtime_evidence", None) or getattr(backend, "evidence")
    evidence = observer(label)
    path = backend.work_dir / f"runtime-evidence-{label}.json"
    dump(path, evidence)
    return {"path": str(path.resolve().relative_to(Path(run_root).resolve())), "sha256": file_sha256(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--arm", required=True, choices=("actor", "djinn"))
    parser.add_argument("--histories", default="H1,H2,H3a,H3b_delivered,H3b_abandoned")
    parser.add_argument("--source-freeze", type=Path)
    parser.add_argument("--negative-controls", action="store_true")
    args = parser.parse_args()
    contract = read_frozen_contract(args.contract)
    require(not torch.cuda.is_initialized() and torch.cuda.device_count() == 0, "CPU driver must be GPU-free")
    torch.set_num_threads(1)
    histories = json.loads((args.contract.parent / "HISTORIES_PUBLIC.json").read_text())["histories"]
    names = args.histories.split(",")
    require(len(names) == len(set(names)), "duplicate selected history")
    if "H4" in names:
        require(args.source_freeze is not None, "H4 requires frozen both-arm implementation")
        freeze = json.loads(args.source_freeze.read_text())
        verify_source_manifest(freeze, Path(__file__).resolve().parents[2], both_arms=True)
        histories.append(json.loads((args.contract.parent / "H4.json").read_text()))
    by_name = {h.get("id", h.get("history")): h for h in histories}
    require(all(name in by_name for name in names), "unknown selected history")
    args.output.mkdir(parents=True, exist_ok=False)
    all_expected, _ = read_frozen_oracle(args.contract)
    expected = {name: all_expected[name] for name in names}
    require(expected == {name: native_reference(by_name[name]) for name in names}, "native oracle differs from precommitment")
    dump(args.output / "EXPECTED.json", expected)
    root = Path(__file__).resolve().parents[2]
    source_before = capture_source_manifest(root)
    verify_source_manifest(source_before, root, both_arms="H4" in names)
    if "H4" in names:
        require(source_before == freeze, "H4 requires the complete preregistered both-arm source manifest")
    dump(args.output / "SOURCE_BEFORE.json", source_before)
    archive_source(root, source_before, args.output / "SOURCE.tar.gz")
    commit_dir = args.contract.parent / "run_commitments"
    commit_dir.mkdir(exist_ok=True)
    commit_path = commit_dir / (uuid.uuid4().hex + ".json")
    commit = {"arm": args.arm, "histories": names, "negative_controls": args.negative_controls,
              "contract_sha256": file_sha256(args.contract),
              "oracle_commitment_sha256": file_sha256(args.contract.parent / "ORACLE_COMMITMENT.json"),
              "source_manifest_sha256": file_sha256(args.output / "SOURCE_BEFORE.json"),
              "source_archive_sha256": file_sha256(args.output / "SOURCE.tar.gz"),
              "created_ns": time.monotonic_ns()}
    if "H4" in names:
        commit.update(both_arm_freeze=str(args.source_freeze.resolve()),
                      both_arm_freeze_sha256=file_sha256(args.source_freeze))
    with commit_path.open("x") as stream:
        stream.write(json.dumps(commit, indent=2) + "\n")
    acquisition = {"schema": "djinn.actor_substitution.acquisition/v1", "arm": args.arm,
                   "histories": names, "contract_sha256": file_sha256(args.contract),
                   "expected_sha256": file_sha256(args.output / "EXPECTED.json"),
                   "cuda_client_initialized": torch.cuda.is_initialized(), "pid": os.getpid(),
                   "executable": sys.executable, "device": "cpu", "source_freeze": str(args.source_freeze),
                   "negative_controls": args.negative_controls,
                   "run_commitment": str(commit_path), "run_commitment_sha256": file_sha256(commit_path)}
    dump(args.output / "ACQUISITION.json", acquisition)
    print(json.dumps({"commitment": str(commit_path), "sha256": file_sha256(commit_path)}), flush=True)
    module = importlib.import_module(f"OSDI_Evaluation.actor_substitution.adapters.{args.arm}")
    cls = getattr(module, "ActorAdapter" if args.arm == "actor" else "DjinnAdapter")
    results = []
    negative = None
    if args.negative_controls:
        backend = None
        try:
            backend = cls(device="cpu", work_dir=args.output / "negative_controls", timeout=contract["endpoint"]["watchdog_seconds"])
            before_evidence = runtime_evidence(backend, "before_history", args.output)
            negative = execute_negative_controls(backend)
            negative["runtime_evidence"] = {"before_history": before_evidence}
            negative["runtime_evidence"]["after_history"] = runtime_evidence(backend, "after_history", args.output)
        except Exception as error:
            negative = negative or {}
            negative.update(status="failed", failure={"type": type(error).__name__, "detail": str(error)})
        finally:
            if backend is not None:
                try:
                    backend.shutdown()
                except Exception as error:
                    negative.update(status="failed", shutdown_failure=str(error))
        dump(args.output / "NEGATIVE_CONTROLS.json", negative)
    for name in names:
        backend = None
        row = None
        try:
            backend = cls(device="cpu", work_dir=args.output / name, timeout=contract["endpoint"]["watchdog_seconds"])
            before_evidence = runtime_evidence(backend, "before_history", args.output)
            row = execute_history(backend, by_name[name], expected[name])
            row["runtime_evidence"] = {"before_history": before_evidence}
            row["runtime_evidence"]["after_history"] = runtime_evidence(backend, "after_history", args.output)
        except Exception as error:
            row = row or {"history": name, "steps": []}
            row.update(status="failed", failure={"type": type(error).__name__, "detail": str(error)})
        finally:
            if backend is not None:
                try:
                    backend.shutdown()
                except Exception as error:
                    row.update(status="failed", shutdown_failure=str(error))
        results.append(row)
        dump(args.output / "RESULTS.json", results)
        print(json.dumps({"arm": args.arm, "history": name, "status": row["status"],
                          "failure": row.get("failure")}), flush=True)
    acquisition["cuda_client_initialized"] = torch.cuda.is_initialized()
    acquisition["completed_histories"] = sum(r["status"] == "passed" for r in results)
    source_after = capture_source_manifest(root)
    dump(args.output / "SOURCE_AFTER.json", source_after)
    acquisition["source_unchanged"] = source_after == source_before
    dump(args.output / "ACQUISITION.json", acquisition)
    require(acquisition["source_unchanged"], "source changed during acquisition")
    require(negative is None or negative["status"] == "passed", "negative backend controls failed")
    require(acquisition["completed_histories"] == len(names), "one or more required histories failed")


if __name__ == "__main__":
    main()
