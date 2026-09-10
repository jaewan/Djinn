"""Independent descriptive AB/BA comparison of four accepted full AG pilots.

This reader verifies saved audits, captures and qualification admissions. It
does not load model weights, tensors, a service, or any Djinn runtime module.
Exactly two observations per variant and cut do not establish significance.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import traceback

from OSDI_Evaluation.resubmission_continuation import evidence
from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual import reduce as prior
from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing import reduce as ag
from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing import support


ORDER = ("A1", "B1", "B2", "A2")
VARIANTS = ("original", "bounded_response", "bounded_response", "original")
CHANGED = {"djinn/core/coordinator.py", "djinn/server/server.py"}
ADDED = {"djinn/wire/response_framing.py"}
READER_PATH = "OSDI_Evaluation/resubmission_replay/whitebox_13b_timing/reduce.py"
PRIOR_PATH = "OSDI_Evaluation/resubmission_replay/whitebox_13b_actual/reduce.py"
require, same, fingerprint = ag.require, ag.same, ag.fingerprint


def expected_checks(mode):
    """The frozen AG gate names, including complete custody, total 74."""
    require(mode in {"qualify", "pilot"}, "unknown AG audit mode")
    names = ["scope_and_completion", "complete_episode_history", "setup_model_and_service",
             "complete_worker_ledger", "final_resources_and_cleanup"]
    cases = ([(10, True)] if mode == "pilot" else []) + [(cut, False) for cut in ag.CUTS]
    for cut, warmup in cases:
        prefix = ("warmup" if warmup else "case") + f".cut-{cut:02d}."
        names.extend(prefix + name for name in ("identity", "clocks", "client_resources", "mode", "independent_reference"))
        names.extend(prefix + "output." + stage for stage in ag.STAGES)
        names.extend(prefix + name for name in (("physical_state_and_cleanup", "actual_execution")
                     if mode == "qualify" else ("no_intrusive_state_observer",)))
    names.append("complete_control_history")
    if mode == "qualify":
        names.extend(f"control.cut-{cut:02d}" for cut in ag.CUTS)
        names.append("every_worker_event_accounted")
    names.extend(("distinct_complete_output_files", "capture_custody"))
    return names


def accepted_audit(done, reduced, mode):
    require(done.get("accepted") is True and done.get("source_unchanged") is True
            and done.get("failure") is None and done.get("gpu_executed") is False
            and done.get("arm") == "djinn" and done.get("mode") == mode,
            "accepted, unchanged CPU Djinn audit in required mode is missing")
    require(reduced.get("schema") == "r9ag-reduction/1" and reduced.get("accepted") is True
            and reduced.get("arm") == "djinn" and reduced.get("mode") == mode
            and reduced.get("capture_custody_qualified") is True
            and reduced.get("common_endpoint_qualified") is True
            and reduced.get("actual13b_qualified") is True
            and reduced.get("statistical_significance") is False,
            "complete actual-13B output/capture qualification is missing")
    checks = reduced.get("checks")
    require(type(checks) is list and len(checks) == 74
            and [row.get("name") for row in checks] == expected_checks(mode)
            and all(row.get("passed") is True for row in checks),
            "all 74 frozen independent AG gates must pass")
    require(done.get("reader_sha256") == evidence.digest(ag.__file__),
            "accepted audit used a different frozen AG reader")


def runtime_inventory(source):
    """Normalize copied paths, never compare worktree-specific absolute roots.

    Compare every captured Python source, including producers and libraries;
    per-acquisition admission/scope JSON paths intentionally are not code.
    """
    require(source.get("schema") == "r9af-source/1", "unknown source snapshot")
    origin = Path(source["root"])
    require(origin.is_absolute(), "source root must be absolute")
    files, originals, inventory = set(), set(), {}
    for row in source["files"]:
        original = Path(row["original"])
        name = PurePosixPath(row["file"])
        require(original.is_absolute() and original.name != ".api.json"
                and not name.is_absolute() and ".." not in name.parts
                and name.parts[0] == "executed_source", "unsafe source identity")
        relative = original.relative_to(origin) if original.is_relative_to(origin) else Path("external") / str(original).lstrip("/")
        require(row["file"] == "executed_source/" + relative.as_posix()
                and row["file"] not in files and row["original"] not in originals,
                "source original/copied path mapping is missing or duplicated")
        require(type(row["sha256"]) is str and ag.HEX.fullmatch(row["sha256"])
                and ag.integer(row["bytes"], minimum=1), "invalid source file identity")
        files.add(row["file"])
        originals.add(row["original"])
        if name.suffix == ".py":
            inventory[str(name.relative_to("executed_source"))] = row["sha256"]
    require(CHANGED | {READER_PATH, PRIOR_PATH} <= set(inventory), "required executable source inventory missing")
    require(inventory[READER_PATH] == evidence.digest(ag.__file__)
            and inventory[PRIOR_PATH] == evidence.digest(prior.__file__), "frozen reader implementation changed")
    environment = source["environment"]
    require(environment.get("cuda_initialized") is False
            and environment.get("torch") == "2.8.0+cu128"
            and environment.get("transformers") == "4.44.2", "captured runtime environment differs")
    return inventory


def episode_rows(report, reduced, mode):
    spec = report["spec"]
    geometry = ag.scope_geometry(spec)
    require(not geometry["small"] and geometry["shape"] == [1, 2048, 32000]
            and spec["base_scope"]["model"]["revision"] == "5c31dfb671ce7cfe2d7bb7c04375e44c55e815b1",
            "pinned actual 13B complete-output scope required")
    require(report.get("schema") == "r9ag-client-report/1" and report.get("arm") == "djinn"
            and report.get("completed") is True and not report.get("failure") and spec["mode"] == mode
            and not report.get("diagnostic_schema") and not report.get("diagnostic_instrumented"),
            "uninstrumented complete Djinn AG report required")
    require(report.get("scope_sha256") == reduced.get("scope_sha256") == fingerprint(spec)
            and reduced.get("base_scope_sha256") == fingerprint(spec["base_scope"]), "report/reduction scope binding differs")
    expected = ag.expected_episodes(spec)
    require(type(report["episodes"]) is list and len(report["episodes"]) == len(expected)
            and len(reduced["episodes"]) == len(expected), "missing or extra cut/warmup episode")
    rows, previous_end = [], None
    for episode, want, saved in zip(report["episodes"], expected, reduced["episodes"]):
        ag.episode_identity(episode, want)
        require(episode.get("completed") is True and not episode.get("error"), "incomplete episode")
        if previous_end is not None:
            require(episode["start_ns"] >= previous_end, "episode/evidence chronology overlaps")
        previous_end = episode["durable_after_close_ns"]
        if mode == "pilot":
            require(episode["states"] == {}, "intrusive state observations entered pilot")
        row = {"cut_count": want[0], "warmup": want[1], **ag.episode_clocks(episode)}
        require(same(row, saved), "saved reduction differs from complete raw request clocks")
        rows.append(row)
    require([row["cut_count"] for row in report["qualification"]["controls"]]
            == ([] if mode == "pilot" else list(ag.CUTS)), "qualification control history changed")
    return rows


def qualification_record(record, pilot_spec, pilot_inventory):
    qualified = record["qualification"]
    done, reduced, report, source, gate = (qualified[key] for key in
                                         ("completion", "reduction", "report", "source", "admission"))
    accepted_audit(done, reduced, "qualify")
    want = deepcopy(pilot_spec)
    want.update(mode="qualify", warmup_cuts=[])
    require(same(report["spec"], want) and done["scope_sha256"] == fingerprint(want),
            "qualification is for a different pilot contract")
    rows = episode_rows(report, reduced, "qualify")
    require(gate.get("schema") == "r9ag-pilot-admission/1" and gate.get("accepted") is True
            and gate.get("arm") == "djinn" and gate.get("mode") == "qualify"
            and gate.get("base_scope_sha256") == fingerprint(want["base_scope"])
            and gate.get("qualification_spec_sha256") == fingerprint(want)
            and gate.get("qualification_capture") == done["capture"]
            and gate.get("qualification_manifest_sha256") == done["capture_manifest_sha256"],
            "captured qualification admission binding differs")
    source_rows = gate.get("sources")
    expected = {row["original"]: row["sha256"] for row in source["files"]}
    require(type(source_rows) is list and len(source_rows) == len(expected)
            and {row["original"]: row["sha256"] for row in source_rows} == expected,
            "admission omitted or changed qualified sources")
    require(runtime_inventory(source) == pilot_inventory, "pilot runtime differs from its qualified source inventory")
    require(report["episodes"][-1]["durable_after_close_ns"] < record["report"]["episodes"][0]["start_ns"],
            "qualification did not precede the pilot")
    return {"audit": qualified["audit"], "capture": done["capture"],
            "capture_manifest_sha256": done["capture_manifest_sha256"], "checks": len(reduced["checks"]),
            "cuts": [row["cut_count"] for row in rows]}


def metric(original, candidate):
    require(len(original) == len(candidate) == 2 and all(type(v) in (int, float)
            and math.isfinite(v) and v > 0 for v in original + candidate), "two finite positive observations required")
    a, b = math.fsum(original) / 2, math.fsum(candidate) / 2
    ratios = [candidate[0] / original[0], candidate[1] / original[1]]
    return {"original": original, "candidate": candidate, "original_mean": a, "candidate_mean": b,
            "B1_over_A1": ratios[0], "B2_over_A2": ratios[1],
            "candidate_over_original_ratio_of_means": b / a,
            "candidate_over_original_mean_of_pair_ratios": math.fsum(ratios) / 2}


def reduce_records(records):
    """Pure metadata reduction; callers additionally verify every artifact seal."""
    require(type(records) is list and len(records) == 4
            and [row["label"] for row in records] == list(ORDER), "prospective A1/B1/B2/A2 order required")
    spec, previous_end, common_environment, hardware = None, None, None, None
    inventories, rows, qualifications = {}, {}, {}
    for label, variant, record in zip(ORDER, VARIANTS, records):
        accepted_audit(record["completion"], record["reduction"], "pilot")
        report = record["report"]
        if spec is None:
            spec = report["spec"]
        require(same(spec, report["spec"]) and record["completion"]["scope_sha256"] == fingerprint(spec),
                "four-block common AG scope differs")
        rows[label] = episode_rows(report, record["reduction"], "pilot")
        inventory = runtime_inventory(record["source"])
        if variant in inventories:
            require(inventories[variant] == inventory, "same-variant captured executable inventory changed")
        else:
            inventories[variant] = inventory
        environment = record["source"]["environment"]
        if common_environment is None:
            common_environment = environment
        require(same(environment, common_environment), "resolved capture environments differ")
        device = record["device"]
        require(type(device) is dict and "H100" in device.get("name", "")
                and device.get("mig") == "Disabled" and device.get("uuid"), "exclusive unpartitioned H100 identity required")
        if hardware is None:
            hardware = device
        require(same(device, hardware), "hardware identity/profile changed across blocks")
        start, end = report["episodes"][0]["start_ns"], report["episodes"][-1]["durable_after_close_ns"]
        if previous_end is not None:
            require(start > previous_end, "A1/B1/B2/A2 complete-episode chronology overlaps or reorders")
        previous_end = end
        qualifications[label] = qualification_record(record, spec, inventory)
    original, candidate = inventories["original"], inventories["bounded_response"]
    changed = {name for name in original.keys() & candidate.keys() if original[name] != candidate[name]}
    added, removed = candidate.keys() - original.keys(), original.keys() - candidate.keys()
    require(changed == CHANGED and added == ADDED and not removed,
            "cross-variant source changes exceed or omit the two repairs and new framing helper")
    require(qualifications["A1"]["audit"] == qualifications["A2"]["audit"]
            and qualifications["B1"]["audit"] == qualifications["B2"]["audit"]
            and qualifications["A1"]["audit"] != qualifications["B1"]["audit"],
            "exactly one distinct accepted qualification per variant required")
    cells = []
    for index, cut in enumerate(ag.CUTS, 1):
        a = [rows[label][index] for label in ("A1", "A2")]
        b = [rows[label][index] for label in ("B1", "B2")]
        cells.append({"cut_count": cut, "original": a, "candidate": b,
            **{name: metric([row[name] for row in a], [row[name] for row in b])
               for name in ("episode_ms", "request_sum_ms", "restore_inclusive_first_ms")},
            "operation_ms": {name: metric([row["operation_ms"][name] for row in a],
                                           [row["operation_ms"][name] for row in b]) for name in ag.OPERATIONS}})
    return {"schema": "h100-response-optimization-comparison/1", "accepted": True, "order": list(ORDER),
            "observations_per_variant_and_cut": 2, "spec": spec, "device": hardware,
            "environment": common_environment, "cells": cells,
            "warmup": {label: rows[label][0] for label in ORDER}, "qualifications": qualifications,
            "source_difference": {"changed": sorted(changed), "added": sorted(added), "removed": sorted(removed)},
            "runtime_inventories": inventories, "statistical_significance": False,
            "optimized_baseline_comparison": False, "application_benefit_established": False,
            "scope": "descriptive AB/BA change control; two observations per variant/cut; warmups excluded from ratios",
            "chronology_scope": "all six complete episodes and durable output evidence per block; not worker startup attribution"}


def _argument(invocation, flag):
    require(type(invocation) is list and invocation.count(flag) == 1, "missing/duplicate captured " + flag)
    index = invocation.index(flag)
    require(index + 1 < len(invocation) and type(invocation[index + 1]) is str
            and Path(invocation[index + 1]).is_absolute(), "absolute captured argument required: " + flag)
    return invocation[index + 1]


def _copied(root, source, original):
    entries = [row for row in source["files"] if row["original"] == original]
    require(len(entries) == 1, "required captured source/input missing: " + original)
    path = prior.contained(root, entries[0]["file"])
    require(evidence.digest(path) == entries[0]["sha256"], "copied source/input changed")
    return path


def _load_audit(path, mode, verified):
    path = Path(path).resolve()
    if path not in verified:
        evidence.verify(path)
        verified.add(path)
    done, reduced = (support.read_json(path / name) for name in ("completion.json", "reduction.json"))
    accepted_audit(done, reduced, mode)
    root = Path(done["capture"])
    require(root.is_absolute(), "absolute audited capture required")
    root = root.resolve()
    if root not in verified:
        evidence.verify(root)
        verified.add(root)
    require(evidence.digest(root / "manifest.json") == done["capture_manifest_sha256"], "audited capture manifest mutated")
    source, audit_source = (support.read_json(p / "source_manifest.json") for p in (root, path))
    report = support.read_json(root / "report.json")
    require(same(support.read_json(root / "scope.json"), report["spec"]), "saved specification changed")
    detail = reduced["checks"][-1]["detail"]
    require(detail["status"] == done["guard"], "guard audit binding differs")
    guard_copy = _copied(path, audit_source, done["guard"])
    census_copy = _copied(path, audit_source, detail["census"])
    require(evidence.digest(guard_copy) == detail["status_sha256"]
            and evidence.digest(census_copy) == detail["census_sha256"], "accepted guard/census identity changed")
    guard = support.read_json(guard_copy)
    require(guard["exclusive_host"] is True and guard["returncode"] == 0 and guard["failure"] is None
            and guard["final_gpu_census"] == [] and guard["peer_termination_attempts"] == 0
            and same(guard["initial_device"], guard["final_device"])
            and guard["group_cleanup"]["cleanup_complete"] is True
            and guard["group_cleanup"]["active_remaining"] == [], "exclusive guard cleanup failed")
    return {"audit": str(path), "completion": done, "reduction": reduced, "report": report,
            "source": source, "device": guard["initial_device"],
            "audit_manifest_sha256": evidence.digest(path / "manifest.json")}


def evaluate(audits):
    require(len(audits) == 4 and len({str(Path(p).resolve()) for p in audits}) == 4, "four distinct audits required")
    records, verified = [], set()
    for label, path in zip(ORDER, audits):
        record = _load_audit(path, "pilot", verified)
        record["label"] = label
        original = _argument(record["source"]["invocation"], "--qualification")
        require(Path(original).name == "admission.json", "sealed qualification admission required")
        copy = _copied(Path(record["completion"]["capture"]), record["source"], original)
        qualified = _load_audit(Path(original).parent, "qualify", verified)
        require(evidence.digest(copy) == evidence.digest(original), "qualification admission changed since pilot")
        qualified["admission"] = support.read_json(copy)
        record["qualification"] = qualified
        records.append(record)
    result = reduce_records(records)
    result["blocks"] = {record["label"]: {
        "audit": record["audit"], "audit_manifest_sha256": record["audit_manifest_sha256"],
        "capture": record["completion"]["capture"],
        "capture_manifest_sha256": record["completion"]["capture_manifest_sha256"],
        "captured_head": record["source"].get("head"),
        "qualification_audit_manifest_sha256": record["qualification"]["audit_manifest_sha256"],
        "first_episode_start_ns": record["report"]["episodes"][0]["start_ns"],
        "last_evidence_durable_ns": record["report"]["episodes"][-1]["durable_after_close_ns"],
    } for record in records}
    return result, sorted(verified)


def compare(audits, out):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and sys.dont_write_bytecode,
            "saved-data comparison requires hidden CUDA and -B")
    out = Path(out).resolve()
    sources = [Path(__file__), Path(__file__).with_name("test_compare.py")]
    sources.extend(Path(p).resolve() / "manifest.json" for p in audits)
    support.snapshot(out, extra=sources)
    result = {"schema": "h100-response-optimization-comparison/1", "accepted": False,
              "statistical_significance": False, "failure": None}
    try:
        result, verified = evaluate(audits)
        result["failure"] = None
        directory = out / "accepted_input_manifests"
        directory.mkdir()
        result["input_manifests"] = []
        for index, path in enumerate(verified):
            original = path / "manifest.json"
            target = directory / f"{index:02d}.manifest.json"
            digest = evidence.digest(original)
            shutil.copyfile(original, target)
            require(evidence.digest(target) == evidence.digest(original) == digest, "input manifest changed during copy")
            result["input_manifests"].append({"capture": str(path), "file": str(target.relative_to(out)), "sha256": digest})
    except BaseException as exc:
        result.update(accepted=False, failure={"error": repr(exc), "traceback": traceback.format_exc()})
    boundary = support.source_boundary(out)
    support.write_json(out / "source_boundary.json", boundary)
    result["source_unchanged"] = boundary["unchanged"]
    result["accepted"] &= boundary["unchanged"]
    support.write_json(out / "comparison.json", result)
    evidence.seal(out)
    evidence.verify(out)
    print(json.dumps({"accepted": result["accepted"], "failure": result.get("failure"),
                      "out": str(out), "statistical_significance": False}), flush=True)
    return 0 if result["accepted"] else 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audits", nargs=4, type=Path, required=True, metavar=("A1", "B1", "B2", "A2"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(compare(args.audits, args.out))
