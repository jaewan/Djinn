"""Independent, CPU-only audit of a complete prospective qualification packet.

Counts and timing are reconstructed from client ledgers, never inferred from a
successful subset of REPORT.json. Exact-output digests are joined to the native
oracle. Inline acquisition checks remain the source of tolerance/alias evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import tarfile


DEFAULT_WORKLOAD_MODULE = "OSDI_Evaluation.transformer_full.qualification_workload"
FIXED_RESOURCE_PROFILE = dict(retained_and_wire_bytes=512*1024**2, worker_backing_bytes=1024**3,
                              worker_host_bytes=1024**3, host_payload_bytes=1024**3,
                              gpu_reserve_mib=64)


class AuditError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise AuditError(message)


def read(path):
    return json.loads(Path(path).read_text())


def finite(value, name, *, positive=False):
    require(type(value) in (int, float) and math.isfinite(value)
            and (value > 0 if positive else value >= 0), f"invalid {name}")
    return value


def close(left, right, name):
    finite(left, name)
    finite(right, name)
    require(math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-7), f"inconsistent {name}")


def check_observation(value, oracle_digest, name):
    for flag in ("tolerance_pass", "full_logits_bitwise_exact", "repeated_result_identity"):
        require(value.get(flag) is True, f"{name}: missing or failed {flag}")
    require(value.get("full_logits_sha256") == oracle_digest,
            f"{name}: composite digest differs from independent oracle")
    finite(value["max_abs_error"], f"{name} max error")


def audit_sources(root):
    manifest = read(root / "SOURCE_MANIFEST.json")
    require(type(manifest) is dict and bool(manifest), "empty source seal")
    with tarfile.open(root / "source.tar.gz", "r:gz") as archive:
        members = [member for member in archive.getmembers() if member.isfile()]
        require(len(members) == len(manifest)
                and {member.name for member in members} == set(manifest),
                "source archive membership differs from seal")
        for member in members:
            stream = archive.extractfile(member)
            require(hashlib.sha256(stream.read()).hexdigest() == manifest[member.name],
                    f"source archive digest mismatch: {member.name}")
    inputs = read(root / "INPUT_MANIFEST.json")
    require(type(inputs) is dict and bool(inputs), "empty input identity")
    require(any(Path(name).name == "head_patching_protocol.json" for name in inputs),
            "application protocol is not sealed")
    require(any(Path(name).suffix in (".bin", ".safetensors") for name in inputs),
            "model weights are not sealed")
    for name, identity in inputs.items():
        require(type(identity.get("bytes")) is int and identity["bytes"] > 0
                and type(identity.get("sha256")) is str and len(identity["sha256"]) == 64,
                f"invalid input identity: {name}")
        path = Path(name)
        require(path.is_file() and path.stat().st_size == identity["bytes"],
                f"sealed input unavailable or changed size: {name}")
        hasher = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
                hasher.update(chunk)
        require(hasher.hexdigest() == identity["sha256"], f"sealed input changed: {name}")
    environment = read(root / "ENVIRONMENT.json")
    require(all(environment.get("packages", {}).get(name)
                for name in ("torch", "transformers", "numpy", "psutil")),
            "dependency identity incomplete")
    return {"source_files": len(manifest), "input_files": len(inputs)}


def audit_postfreeze_proof(root, workload_module):
    """Verify original record bytes; their later copy time is not evidence."""
    before_path, after_path = root / "WORKER_SOURCE_BEFORE.json", root / "CLIENT_SOURCE_AFTER.json"
    if not before_path.exists() and not after_path.exists():
        return None
    require(before_path.is_file() and after_path.is_file(), "post-freeze evidence pair is incomplete")
    before, after = read(before_path), read(after_path)
    baseline_path = Path(before["frozen_cohort_manifest"])
    require(hashlib.sha256(baseline_path.read_bytes()).hexdigest() == before["frozen_cohort_manifest_sha256"],
            "post-freeze baseline manifest digest changed")
    baseline, current = read(baseline_path), read(root / "SOURCE_MANIFEST.json")
    worker_names = {name for name in baseline if name.startswith("djinn/") or name in (
        "OSDI_Evaluation/transformer_full/central_generic.py",
        "OSDI_Evaluation/transformer_full/central_protocol.py",
        "OSDI_Evaluation/transformer_full/acquire.py")}
    recorded_workers = before["worker_sources"]
    require(bool(worker_names) and set(recorded_workers) == worker_names
            and before["worker_file_count"] == len(worker_names),
            "post-freeze proof omits worker dependencies")
    require(all(recorded_workers[name] == baseline[name] == current.get(name) for name in worker_names),
            "worker source changed between original freeze and held-out acquisition")
    require(before.get("client_module_existed") is False, "new client program predates worker freeze proof")
    require(hashlib.sha256(before_path.read_bytes()).hexdigest() == after["before_record_sha256"],
            "after record does not bind the original before record")
    module_path = workload_module.replace(".", "/") + ".py"
    require(module_path not in baseline, "claimed new client module was already in the baseline freeze")
    require(str(after["module"]).endswith("/" + module_path)
            and after["module"] == before["new_client_module"], "post-freeze client module identity mismatch")
    require(after["module_sha256"] == current.get(module_path), "post-freeze client source changed")
    times = (before.get("recorded_unix_ns"), after.get("module_mtime_ns"), after.get("recorded_unix_ns"))
    if any(value is not None for value in times):
        require(all(type(value) is int and value > 0 for value in times)
                and times[0] < times[1] <= times[2], "post-freeze creation timestamps are out of order")
        if before.get("cohort_manifest_mtime_ns") is not None:
            require(before["cohort_manifest_mtime_ns"] <= times[0], "baseline seal postdates before record")
    return {"verified": True, "unchanged_worker_files": len(worker_names),
            "baseline_manifest_sha256": before["frozen_cohort_manifest_sha256"],
            "client_module": module_path, "client_module_sha256": after["module_sha256"],
            "timestamp_order_verified": all(value is not None for value in times),
            "scope": "original record bytes and source identities; record copy time is not a freeze claim"}


def audit_pressure(directory, budget_mib, reserve_mib):
    if not budget_mib:
        return None
    initial, final = read(directory / "pressure_initial.json"), read(directory / "pressure.json")
    target = (budget_mib - reserve_mib) * 1024**2
    tolerance = 2 * 1024**2
    require(initial.get("target_free_bytes") == target, "physical pressure target changed")
    require(target <= initial["calibrated_free_bytes"] <= target + tolerance,
            "physical pressure calibration outside common envelope")
    require(final.get("ballast_held") is True and not final.get("error"),
            "physical pressure fixture failed")
    require(final.get("target_free_bytes") == target
            and final.get("calibrated_free_bytes") == initial["calibrated_free_bytes"],
            "physical pressure identity changed")
    samples = final["samples"]
    require(bool(samples), "physical pressure has no samples")
    frees = [finite(row["free_bytes"], "pressure free bytes") for row in samples]
    times = [finite(row["time"], "pressure timestamp") for row in samples]
    require(times == sorted(times), "physical pressure samples out of order")
    require(max(frees) <= initial["calibrated_free_bytes"] + tolerance,
            "physical pressure envelope drifted")
    require(final.get("min_sampled_free_bytes") == min(frees)
            and final.get("max_sampled_free_bytes") == max(frees),
            "physical pressure summary differs from samples")
    return {"target_free_bytes": target, "calibrated_free_bytes": initial["calibrated_free_bytes"]}


def ledger_counts(directory, count):
    """Preserve denominators even when a refused/crashed cell lacks final files."""
    offers, completed = 0, 0
    errors = []
    for offer in (directory / "coordination").glob("offers-*.jsonl"):
        if offer.name not in {f"offers-{i}.jsonl" for i in range(count)}:
            errors.append(f"unexpected client offer ledger: {offer.name}")
        for line in offer.read_text().splitlines():
            try:
                item = json.loads(line)
                require(type(item.get("iteration")) is int, "invalid offer")
                offers += 1
            except (ValueError, TypeError) as error:
                errors.append(f"{offer.name}: {error}")
    for progress in (directory / "coordination").glob("progress-*.json"):
        if progress.name not in {f"progress-{i}.json" for i in range(count)}:
            errors.append(f"unexpected client completion ledger: {progress.name}")
        try:
            completed += len(read(progress)["rows"])
        except (ValueError, TypeError, KeyError) as error:
            errors.append(f"{progress.name}: {error}")
    return offers, completed, errors


def audit_cell(directory, *, arm, count, iterations, variants, oracle, budget_mib,
               batch_heads=6, workload_module=DEFAULT_WORKLOAD_MODULE,
               explicit_workload_fields=(), region_temporary_bytes=None,
               retained_and_wire_bytes=None, lifecycle_timing=False, resource_profile=None):
    result, config = read(directory / "RESULT.json"), read(directory / "config.json")
    require(result.get("passed") is True and not result.get("error"), "cell acquisition failed")
    require(result.get("source_unchanged") is True, "source drift during cell")
    for record in (config, result):
        require(record.get("arm") == arm and record.get("clients") == count, "cell identity changed")
    require(config.get("iterations") == iterations and config.get("variants") == variants,
            "client workload differs from campaign contract")
    require(config.get("gpu_budget_mib") == budget_mib, "physical budget differs from contract")
    for field, expected, legacy_default in (
        ("batch_heads", batch_heads, 6),
        ("workload_module", workload_module, DEFAULT_WORKLOAD_MODULE),
    ):
        require(field not in explicit_workload_fields or field in config,
                f"explicit contract field missing from cell: {field}")
        require(config.get(field, legacy_default) == expected,
                f"cell {field} differs from campaign contract")
    if region_temporary_bytes is not None:
        require(config.get("region_temporary_bytes") == (region_temporary_bytes if arm == "djinn" else 0),
                "cell temporary allowance differs from contract")
        if arm == "djinn":
            require(config.get("worker_environment", {}).get("DJINN_REMOTE_REGION_TEMPORARY_BYTES")
                    == str(region_temporary_bytes), "worker temporary allowance differs from contract")
    if resource_profile is not None:
        require(config.get("gpu_reserve_mib") == resource_profile["gpu_reserve_mib"]
                and config.get("worker_backing_bytes") == resource_profile["worker_backing_bytes"],
                "fixed worker capacity or GPU reserve changed")
        environment = config.get("worker_environment", {})
        for variable, field in (
                ("DJINN_REMOTE_TENSOR_MAX_BYTES", "retained_and_wire_bytes"),
                ("DJINN_REMOTE_TENSOR_WORKER_BYTES", "worker_backing_bytes"),
                ("DJINN_REMOTE_TENSOR_HOST_BYTES", "worker_host_bytes"),
                ("DJINN_HOST_PAYLOAD_LIMIT_BYTES", "host_payload_bytes")):
            require(environment.get(variable) == str(resource_profile[field]),
                    f"fixed worker resource environment differs: {variable}")
    offers_count, completion_count, ledger_errors = ledger_counts(directory, count)
    require(not ledger_errors, f"damaged partial ledgers: {ledger_errors}")
    expected_count = count * iterations
    require({path.name for path in directory.glob("client-*.json")} ==
            {f"client-{i}.json" for i in range(count)}, "client result membership differs from contract")
    require(offers_count == completion_count == expected_count, "offered or completed cohort is incomplete")
    for name in ("planned_offers", "offers", "recorded_completions", "completions"):
        require(result.get(name) == expected_count, f"incorrect {name} denominator")
    require(result.get("incomplete_offers") == 0, "refused or incomplete offers were suppressed")
    require(result.get("survivor_checks") == count, "survivor count differs from cohort")
    returncodes = result.get("process_returncodes")
    require(type(returncodes) is list and len(returncodes) == count + (2 if arm == "djinn" else 1)
            and all(type(code) is int for code in returncodes), "owned processes were not all reaped")
    require(all(code == 0 for code in returncodes[1:]), "client or publisher exited unsuccessfully")

    all_turns, clients = [], []
    previous_closed = None
    if arm == "djinn":
        publisher = read(directory / "coordination" / "publisher-closed.json")
        previous_closed = finite(publisher["closed_ns"], "publisher close timestamp", positive=True)
        require(read(directory / "capabilities.json").get("cuda_initialized") is False,
                "publisher initialized CUDA")
    for identity in range(count):
        client = read(directory / f"client-{identity}.json")
        require(client.get("arm") == arm and client.get("client_id") == identity
                and client.get("participants") == count and client.get("variant") == variants[identity],
                "client identity/workload mismatch")
        require(client.get("cuda_initialized") is False, "client initialized CUDA")
        if region_temporary_bytes is not None and arm == "djinn":
            negotiated = client.get("negotiated_profile")
            require(type(negotiated) is dict
                    and type(negotiated.get("region_temporary_bytes")) is int
                    and negotiated["region_temporary_bytes"] == region_temporary_bytes
                    and type(negotiated.get("max_bytes")) is int
                    and negotiated["max_bytes"] == retained_and_wire_bytes,
                    "client did not negotiate the declared budget profile")
            if region_temporary_bytes:
                require(negotiated.get("region_budget_schema") == "djinn.remote-region-budget/1",
                        "client temporary budget schema differs")
        rows = client["rows"]
        require(client.get("count") == iterations and len(rows) == iterations,
                "final client turn count mismatch")
        for name in ("progress", "measured"):
            require(read(directory / "coordination" / f"{name}-{identity}.json")["rows"] == rows,
                    f"{name}/final turn join mismatch")
        offers = [json.loads(line) for line in
                  (directory / "coordination" / f"offers-{identity}.jsonl").read_text().splitlines()]
        require([entry["iteration"] for entry in offers] == list(range(iterations)),
                "duplicate, reordered or missing offers")
        digest = oracle["full_logits_sha256"][variants[identity]]
        selection = oracle["selections"][variants[identity]]
        check_observation(client["cold_check"], digest, "cold observation")
        check_observation(client["survivor_check"], digest, "survivor observation")
        prior_received = 0
        for iteration, (row, offered) in enumerate(zip(rows, offers)):
            require(row.get("iteration") == iteration and row.get("selection") == selection,
                    "turn identity or oracle selection mismatch")
            require(row.get("exploration_match") is True, "exploration numerical check missing/failed")
            require(row.get("baseline_match") is True, "baseline numerical check missing/failed")
            finite(row["baseline_max_abs_error"], "baseline error")
            finite(row["exploration_max_abs_error"], "exploration error")
            check_observation(row, digest, "warm observation")
            started = finite(row["started_ns"], "turn start", positive=True)
            received = finite(row["received_ns"], "turn completion", positive=True)
            require(prior_received <= offered["monotonic_ns"] <= started < received,
                    "offer/turn timestamps are inconsistent")
            close(row["turn_ms"], (received - started) / 1e6, "turn latency")
            close(sum(finite(row[name], name) for name in
                      ("exploration_ms", "decision_and_binding_ms", "composite_ms")),
                  row["turn_ms"], "turn phase sum")
            finite(row["validation_ms"], "validation latency")
            prior_received = received
        start_survival = finite(client["survivor_started_ns"], "survivor start", positive=True)
        end_survival = finite(client["survivor_ended_ns"], "survivor completion", positive=True)
        close_started = finite(client["close_started_ns"], "close start", positive=True)
        closed = finite(client["close_completed_ns"], "client close completion", positive=True)
        require(prior_received <= start_survival < end_survival <= closed,
                "survivor is not after measured work and before close")
        require(end_survival <= close_started <= closed, "close precedes survivor completion")
        require(client["lifecycle_started_ns"] <= client["ready_ns"] < rows[0]["started_ns"],
                "measured work precedes completed client preparation")
        close(client["close_ms"], (closed - close_started) / 1e6, "close latency")
        close(client["lifecycle_wall_ms"], (closed - client["lifecycle_started_ns"]) / 1e6,
              "complete client lifecycle")
        if previous_closed is not None:
            require(previous_closed < start_survival, "survivor ran before preceding owner closed")
        previous_closed = closed
        for name in ("client_model_preparation_ms", "model_attach_ms", "input_capture_certification_ms",
                     "close_ms", "lifecycle_wall_ms"):
            finite(client[name], name)
        require(client["lifecycle_includes_coordination_wait"] is True, "lifecycle timing scope is missing")
        close(client["median_ms"], statistics.median(row["turn_ms"] for row in rows), "client median")
        close(client["max_ms"], max(row["turn_ms"] for row in rows), "client maximum")
        clients.append(client)
        all_turns.extend(rows)

    drain = read(directory / "drain.json")
    if arm == "djinn":
        require(drain.get("cuda_initialized") is False, "drain observer initialized CUDA")
        stats = drain["stats"]
        names = ("handles", "unique_tensor_bytes", "resident_tensor_bytes",
                 "parked_tensor_bytes", "host_reserved_bytes", "shared_storages")
    else:
        stats = drain
        names = ("sessions", "handles", "plans", "private_tensor_bytes")
        require(stats.get("unique_tensor_bytes") == stats.get("model_bytes")
                and stats.get("model_bytes", 0) > 0, "central retained model accounting differs")
        if resource_profile is not None:
            require(stats.get("worker_bytes") == resource_profile["worker_backing_bytes"]
                    and stats.get("host_bytes") == resource_profile["worker_host_bytes"],
                    "central actual resource profile differs")
    require(all(stats.get(name) == 0 for name in names), "final ownership/backing did not drain")
    window = (max(row["received_ns"] for row in all_turns)
              - min(row["started_ns"] for row in all_turns)) / 1e6
    close(result["measured_turn_window_ms"], window, "cohort measurement window")
    close(result["useful_turns_per_second"], len(all_turns) * 1000 / window, "useful throughput")
    close(result["median_ms"], statistics.median(row["turn_ms"] for row in all_turns), "cohort median")
    close(result["max_ms"], max(row["turn_ms"] for row in all_turns), "cohort maximum")
    require(result["per_client_median_ms"] == [client["median_ms"] for client in clients],
            "per-client median join mismatch")
    require(result["cohort_acquisition_ms"] >= window, "acquisition window excludes measured work")
    lifecycle_ms = None
    if lifecycle_timing:
        worker_started = finite(result["worker_started_ns"], "worker start", positive=True)
        model_ready = finite(result["model_ready_ns"], "model readiness", positive=True)
        require(worker_started < model_ready < min(client["ready_ns"] for client in clients),
                "worker/model/client lifecycle order differs")
        close(result["worker_and_model_onboarding_ms"], (model_ready-worker_started)/1e6,
              "model onboarding")
        lifecycle_ms = (max(client["close_completed_ns"] for client in clients)-worker_started)/1e6
        close(result["lifecycle_to_last_close_ms"], lifecycle_ms, "cohort lifecycle")
        require(result.get("lifecycle_scope") ==
                "worker launch through last client close; includes imports, setup, validation, coordination and survivor checks; excludes ballast/oracle/final inspector",
                "cohort lifecycle scope differs")
    pressure = audit_pressure(directory, budget_mib, config["gpu_reserve_mib"])
    return {"arm": arm, "clients": count, "completions": len(all_turns),
            "batch_heads": batch_heads, "workload_module": workload_module,
            "median_ms": statistics.median(row["turn_ms"] for row in all_turns),
            "max_ms": max(row["turn_ms"] for row in all_turns),
            "measured_turn_window_ms": window, "useful_turns_per_second": len(all_turns) * 1000 / window,
            "lifecycle_to_last_close_ms": lifecycle_ms,
            "pressure": pressure}


def audit_campaign(root):
    root = Path(root)
    contract, oracle = read(root / "CONTRACT.json"), read(root / "oracle.json")
    counts, repeats, iterations = contract["counts"], contract["repeats"], contract["iterations"]
    require(type(counts) is list and bool(counts) and len(set(counts)) == len(counts)
            and all(type(n) is int and n > 0 for n in counts)
            and type(repeats) is int and repeats > 0
            and type(iterations) is int and iterations > 0, "invalid campaign denominator")
    arms = contract.get("arms", ["djinn", "central"])
    require(type(arms) is list and bool(arms)
            and all(type(arm) is str and arm in ("djinn", "central") for arm in arms)
            and len(set(arms)) == len(arms), "invalid or duplicate campaign arms")
    batch_heads = contract.get("batch_heads", 6)
    require(type(batch_heads) is int and batch_heads in (1, 2, 3, 4, 6, 12, 144),
            "invalid campaign exploration batch size")
    batches = contract.get("batch_heads_by_arm", {arm:batch_heads for arm in arms})
    require(type(batches) is dict and set(batches) == set(arms)
            and all(type(value) is int and value in (1, 2, 3, 4, 6, 12, 144)
                    for value in batches.values()), "invalid per-arm exploration batch sizes")
    temporary = contract.get("region_temporary_bytes")
    retained = contract.get("retained_and_wire_bytes")
    if temporary is not None:
        require(type(temporary) is int and 0 <= temporary <= 1024**3,
                "invalid campaign temporary allowance")
        require(type(retained) is int and retained == 512*1024**2,
                "campaign changed retained/wire profile")
    lifecycle_timing = "lifecycle_timing" in contract
    if lifecycle_timing:
        require(contract["lifecycle_timing"] == "worker launch through last client close",
                "invalid lifecycle timing contract")
    resource_profile = contract.get("resource_profile")
    if resource_profile is not None:
        require(resource_profile == FIXED_RESOURCE_PROFILE
                and all(type(value) is int for value in resource_profile.values()),
                "fixed campaign resource profile changed")
    workload_module = contract.get("workload_module", DEFAULT_WORKLOAD_MODULE)
    require(type(workload_module) is str and bool(workload_module)
            and all(part.isidentifier() for part in workload_module.split(".")),
            "invalid campaign workload module")
    explicit_workload_fields = tuple(name for name in ("batch_heads", "workload_module") if name in contract)
    variants = contract["variants"]
    require(type(variants) is list and bool(variants) and len(set(variants)) == len(variants),
            "invalid composition set")
    require(set(oracle["selections"]) == set(oracle["full_logits_sha256"]) == set(variants),
            "oracle variant coverage differs from contract")
    errors, cells = [], []
    offered_total = completed_total = 0
    try:
        sources = audit_sources(root)
    except (OSError, ValueError, KeyError, TypeError, tarfile.TarError) as error:
        sources = None
        errors.append(f"source/input identity: {error}")
    try:
        postfreeze = audit_postfreeze_proof(root, workload_module)
    except (OSError, ValueError, KeyError, TypeError) as error:
        postfreeze = None
        errors.append(f"post-freeze identity: {error}")
    expected_cells = set()
    for repeat in range(repeats):
        for count in counts:
            selected = [variants[(identity + repeat) % len(variants)] for identity in range(count)]
            for arm in arms:
                name = f"r{repeat}-n{count}-{arm}"
                expected_cells.add(name)
                directory = root / name
                offers, completed, ledger_errors = ledger_counts(directory, count)
                offered_total += offers
                completed_total += completed
                entry = {"cell": name, "planned_offers": count * iterations,
                         "offers": offers, "recorded_completions": completed, "passed": False}
                try:
                    require(not ledger_errors, f"damaged ledgers: {ledger_errors}")
                    entry.update(audit_cell(directory, arm=arm, count=count, iterations=iterations,
                                            variants=selected, oracle=oracle,
                                            budget_mib=contract["gpu_budget_mib"], batch_heads=batches[arm],
                                            workload_module=workload_module,
                                            explicit_workload_fields=explicit_workload_fields,
                                            region_temporary_bytes=temporary, retained_and_wire_bytes=retained,
                                            lifecycle_timing=lifecycle_timing,
                                            resource_profile=resource_profile), passed=True)
                except (OSError, ValueError, KeyError, TypeError) as error:
                    entry["error"] = str(error)
                    errors.append(f"{name}: {error}")
                cells.append(entry)
    actual_cells = {path.name for path in root.glob("r*-n*-*") if path.is_dir()}
    if actual_cells != expected_cells:
        errors.append(f"acquisition matrix mismatch: missing={sorted(expected_cells - actual_cells)}, "
                      f"extra={sorted(actual_cells - expected_cells)}")
    planned = len(arms) * repeats * iterations * sum(counts)
    return {"schema": "djinn.generic-qualification-audit/1", "passed": not errors,
            "arms": arms, "batch_heads": batch_heads, "workload_module": workload_module,
            "batch_heads_by_arm": batches, "region_temporary_bytes": temporary,
            "source_identity": sources, "expected_cells": len(expected_cells),
            "postfreeze_identity": postfreeze,
            "validated_cells": sum(entry["passed"] for entry in cells),
            "planned_offers": planned, "offers": offered_total,
            "recorded_completions": completed_total,
            "validated_completions": sum(entry.get("completions", 0) for entry in cells if entry["passed"]),
            "unoffered_planned_turns": planned - offered_total,
            "incomplete_offers": offered_total - completed_total,
            "cells": cells, "errors": errors,
            "scope": "warm turns; onboarding/cleanup separate; inline tolerance and alias assertions source-sealed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit_campaign(args.directory)
    output = args.output or args.directory / "AUDIT.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in
                      ("passed", "validated_cells", "expected_cells", "planned_offers", "offers",
                       "recorded_completions", "errors")}, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
