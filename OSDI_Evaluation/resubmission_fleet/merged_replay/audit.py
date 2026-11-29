"""Fresh binding of inherited small-gate obligations; no historical source exemption."""
import argparse
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
FLEET = HERE.parent
sys.path[:0] = [str(FLEET), str(FLEET / "quick_pilot"), str(FLEET / "service_projection")]
from fleet_common import capture, digest, seal, verify, write_json
from public_resource_gate.audit import reduce_stage, _plain_equal


def read(p):
    return json.loads(Path(p).read_text())


def lines(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x]


def source_bound(root):
    rows = read(root / "source_manifest.json")["files"]
    if not rows or len({r["file"] for r in rows}) != len(rows):
        return False
    names = {Path(r["original"]).name for r in rows}
    if not {"observer.py", "small.py", "acquire.py", "audit.py", "owned_capture.py"} <= names:
        return False
    for r in rows:
        path = root / r["file"]
        if (not path.resolve().is_relative_to(root.resolve()) or not path.is_file()
                or digest(path) != r["sha256"] or digest(r["original"]) != r["sha256"]):
            return False
    return True


def identity_checks(scope, inputs, command, status):
    return dict(references_bound=inputs.get("reference_manifest_sha256") == scope.get("native_manifest_sha256"),
        reference_paths_bound=inputs.get("reference") == scope.get("native") and inputs.get("oracle") == scope.get("oracle")
            and inputs.get("oracle_manifest_sha256") == scope.get("oracle_manifest_sha256"),
        command_bound=status.get("command") == command,
        resource_bounds=all(type(status.get("bounds", {}).get(k)) in (int, float)
            and status["bounds"][k] == v for k, v in {"timeout": 1500, "host_rss_gib": 96, "min_available_gib": 8}.items()),
        explicit_observer=scope.get("observer_schema") == "merged-fleet-owned-decoded/1"
            and scope.get("receive_hashing") is True and scope.get("performance_comparison") is False)


def canonical_command(command, outer, scope):
    return (isinstance(command, list) and len(command) == 10
        and isinstance(command[0], str) and Path(command[0]).is_absolute()
        and command[1:] == ["-B", str(HERE / "small.py"), "run", "--out",
            str(outer / "acquisition"), "--reference", scope["native"], "--oracle", scope["oracle"]])


def evaluate(outer):
    import torch
    verify(outer)
    scope, acquisition = read(outer / "scope.json"), outer / "acquisition"
    if scope["schema"] != "merged-fleet-small/1" or scope["stage"] != "small":
        raise ValueError("wrong prospective small scope")
    native, oracle = Path(scope["native"]), Path(scope["oracle"])
    for root, expected in ((native, scope["native_manifest_sha256"]), (oracle, scope["oracle_manifest_sha256"])):
        verify(root)
        if digest(root / "manifest.json") != expected:
            raise ValueError("reference manifest differs")
    verify(acquisition)
    public = read(acquisition / "client_report.json")
    def loader(root):
        return lambda name: torch.load(root / name, map_location="cpu", weights_only=True)
    shutdown = read(acquisition / "shutdown/result.json")
    result = reduce_stage(public, loader(acquisition), read(native / "reference.json"), loader(native),
        read(oracle / "scores.json"), input_record=read(acquisition / "input.json"),
        worker_final=read(acquisition / "worker_final.json"), shutdown=shutdown,
        execution_receipts=read(acquisition / "execution_receipts.json"),
        monitor_status=read(outer / "worker.status.json"), monitor_events=lines(outer / "worker.events.jsonl"),
        child_events=lines(outer / "worker.child_events.jsonl"), exit_record=read(acquisition / "exit.json"),
        protocol=read(acquisition / "protocol.json"))
    owners = {}
    for row in shutdown["owner_observations"]:
        path = acquisition / "shutdown" / row["file"]
        if not path.resolve().is_relative_to((acquisition / "shutdown").resolve()):
            raise ValueError("owner path escapes")
        stamp = row["monotonic_ns"]
        if stamp in owners:
            raise ValueError("duplicate owner observation")
        owners[stamp] = read(path)
    observed = [x.get("resource_gate", {}).get("shutdown") for x in public["observations"].values()]
    observed += [shutdown.get(k) for k in ("owners_before_stop", "owners_after_stop", "owners_after_loop")]
    checks = dict(owner_files_bound=bool(owners) and all(_plain_equal(x, owners.get(x["monotonic_ns"]))
        for x in observed if isinstance(x, dict)),
        fresh_source_unchanged=read(outer / "result.json")["source_changed"] == [],
        acquisition_completed=read(outer / "result.json")["acquisition_completed"] is True,
        owning_receipts=all(r.get("observer_schema") == scope["observer_schema"] and r.get("receive_hashing") is True
            for row in public["rows"] for r in row["decoded_responses"]))
    checks.update(identity_checks(scope, read(acquisition / "input.json"), read(outer / "command.json"),
        read(outer / "worker.status.json")))
    checks["selected_command"] = canonical_command(read(outer / "command.json"), outer, scope)
    checks["source_copies_bound"] = source_bound(outer)
    for root in (outer, acquisition, native, oracle):
        verify(root)
    result.update(schema="merged-fleet-small-audit/1", binding_checks=checks, performance_comparison=False,
        source_manifests_verified=all(checks.values()))
    result["qualified"] &= all(checks.values())
    result["selected_next_stage_flags"] = {"allow_comparison_preparation": result["qualified"], "allow_full_acquisition": False}
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--capture", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("reader must hide CUDA")
    outer = a.capture.resolve()
    out = capture(a.out.resolve(), extra=list(FLEET.rglob("*.py")) + [
        FLEET.parents[1] / "OSDI_Evaluation/resubmission_replay/campaign_readiness/retirement/owned_capture.py"])
    try:
        result = evaluate(outer)
    except Exception as exc:
        result = dict(schema="merged-fleet-small-audit/1", qualified=False, error=repr(exc))
    if not source_bound(out):
        result.update(qualified=False, reader_source_bound=False)
    write_json(out / "reduction.json", result)
    seal(out)
    print(json.dumps(result))
    return 0 if result["qualified"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
