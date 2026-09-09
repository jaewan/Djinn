"""Read-only historical re-reduction. Writes only a fresh output directory.

This checks saved reports/digests, not the original tensor computations. It does
not infer application usefulness, current-runtime correctness, or novelty.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

REPO = Path(__file__).resolve().parents[2]
PLOT_SOURCES = [
    ("fleet_fanout_staggered_v2", {16, 24, 32, 40, 48}),
    ("fleet_fanout_staggered_v3", {40, 48}),
    ("fleet_fanout_staggered_v4", {56}),
    ("fleet_fanout_crossover_v5", {64, 80, 96, 112, 128}),
    ("discard_sweep", set(range(16, 129))),
]


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def digest(data):
    return hashlib.sha256(data).hexdigest()


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def percentile95(values):
    if not values:
        return None
    values = sorted(values)
    index = (len(values) - 1) * .95
    lo, hi = math.floor(index), math.ceil(index)
    return values[lo] + (values[hi] - values[lo]) * (index - lo)


def signatures_match(actual, expected, required_steps):
    if not isinstance(actual, dict) or not isinstance(expected, dict):
        return False
    if not required_steps or set(actual) != required_steps or set(expected) != required_steps:
        return False
    for key in required_steps:
        a, b = actual[key], expected[key]
        if not isinstance(a, dict) or not isinstance(b, dict):
            return False
        h = b.get("sha256")
        if not isinstance(h, str) or len(h) != 64 or any(c not in "0123456789abcdef" for c in h):
            return False
        if not b.get("shape") or a.get("sha256") != h or a.get("shape") != b["shape"]:
            return False
    return True


def reduce_cohort(cohort, reports, config, references=None):
    n, turns, slo = cohort["n"], config["turns"], config["slo_ms"]
    if not isinstance(n, int) or n < 1 or not isinstance(turns, int) or turns < 1:
        raise ValueError("positive cohort and turn counts required")
    if not number(slo) or slo <= 0:
        raise ValueError("finite positive declared SLO required")
    expected_labels = {f"c{i:02d}" for i in range(n)}
    if set(reports) - expected_labels:
        raise ValueError("unexpected client labels")
    missing = sorted(expected_labels - set(reports))
    all_latencies, completed, deadline_clients, oracle_clients, checkpoints = [], 0, 0, 0, 0
    malformed, failed = [], []
    required_steps = {"prefill", "finalize"} | {f"turn{t}_tool" for t in range(turns)}
    required_steps |= {f"turn{t}_decode{g}" for t in range(turns)
                       for g in range(config.get("reason_tokens", 0))}
    for label, report in reports.items():
        latencies = report.get("turn_latencies_ms", [])
        good_latency = (isinstance(latencies, list) and len(latencies) <= turns
                        and all(number(t) and t >= 0 for t in latencies))
        good_identity = report.get("label") == label and report.get("arm") == cohort["arm"]
        if not good_latency or not good_identity:
            malformed.append(label)
            continue
        all_latencies.extend(latencies)
        process = cohort.get("clients", {}).get(label, {})
        success = (report.get("completed") is True and not report.get("errors")
                   and process.get("returncode") == 0 and len(latencies) == turns)
        if not success:
            failed.append(label)
            continue
        completed += 1
        deadline_clients += int(all(t <= slo for t in latencies))
        if references is not None:
            expected = references.get(str(report.get("seed")))
            if signatures_match(report.get("output_signatures"), expected, required_steps):
                oracle_clients += 1
                checkpoints += len(required_steps)
    p95 = percentile95(all_latencies)
    window = cohort.get("window")
    duration = (window[1] - window[0] if isinstance(window, list) and len(window) == 2
                and all(number(v) for v in window) else None)
    if duration is not None and duration <= 0:
        raise ValueError("nonpositive cohort measurement window")
    return {
        "arm": cohort["arm"], "n": n, "slo_ms": slo,
        "historical_plot_completed_clients": n - cohort["n_failed"],
        "reported_completed_validated": completed,
        "clients_with_every_recorded_turn_within_slo": deadline_clients,
        "missing_clients": missing, "malformed_clients": malformed, "failed_clients": failed,
        "turn_p95_ms_recomputed": p95, "turn_p95_ms_recorded": cohort.get("turn_p95_ms"),
        "cohort_sustained_under_declared_p95_slo": bool(completed == n and p95 is not None and p95 <= slo),
        "window_seconds": duration,
        "observed_completed_clients_per_window_second": completed / duration if duration else None,
        "oracle_qualified_clients": oracle_clients if references is not None else None,
        "matched_output_checkpoints": checkpoints if references is not None else None,
        "correct_useful_application_goodput": None,
        "limitations": "saved records only; per-client all-turn threshold differs from cohort p95 criterion; no application-quality grade",
    }


class Capture:
    def __init__(self, repo, out):
        self.repo, self.out = repo.resolve(), out
        self.entries = {}

    def read(self, path):
        path = path.resolve()
        rel = path.relative_to(self.repo)
        data = path.read_bytes()
        key = str(rel)
        if key in self.entries and self.entries[key]["sha256"] != digest(data):
            raise RuntimeError(f"source changed during capture: {key}")
        target = self.out / "inputs" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        self.entries[key] = {"path": key, "bytes": len(data), "sha256": digest(data)}
        return data

    def json(self, path):
        return json.loads(self.read(path), object_pairs_hook=unique_pairs)

    def seal(self):
        for rel, entry in self.entries.items():
            if digest((self.repo / rel).read_bytes()) != entry["sha256"]:
                raise RuntimeError(f"input drift: {rel}")
            if digest((self.out / "inputs" / rel).read_bytes()) != entry["sha256"]:
                raise RuntimeError(f"copy mismatch: {rel}")
        return sorted(self.entries.values(), key=lambda x: x["path"])


def verify_historical_manifest(root):
    """Verify original seals in place; do not re-seal or repair historical data."""
    path = root / "manifest.sha256"
    if not path.is_file():
        return {"present": False, "verified": False}
    declared, errors = set(), []
    for line in path.read_text().splitlines():
        expected, name = line.split(None, 1)
        name = name.lstrip(" *")
        item = root / name
        if item.resolve().is_relative_to(root.resolve()) is False or name in declared:
            errors.append("invalid or duplicate path: " + name)
            continue
        declared.add(name)
        if not item.is_file() or digest(item.read_bytes()) != expected:
            errors.append(name)
    actual = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()
              and p != path}
    return {"present": True, "verified": bool(declared) and not errors and declared == actual,
            "files": len(declared), "mismatched": errors,
            "missing": sorted(declared - actual), "extra": sorted(actual - declared)}


def saved_report_mutations(cohort, reports, config, references):
    """Change copies of an acquired clean cohort; never touch original artifacts."""
    baseline = reduce_cohort(cohort, reports, config, references)
    label = sorted(reports)[0]
    outcomes = []
    for name in ("late_turn", "wrong_output_hash", "missing_checkpoint", "missing_client", "client_crash"):
        c, rs = copy.deepcopy(cohort), copy.deepcopy(reports)
        if name == "late_turn":
            rs[label]["turn_latencies_ms"][-1] = config["slo_ms"] * 2
        elif name == "wrong_output_hash":
            rs[label]["output_signatures"]["finalize"]["sha256"] = "0" * 64
        elif name == "missing_checkpoint":
            rs[label]["output_signatures"].pop("finalize")
        elif name == "missing_client":
            rs.pop(label)
        else:
            c["clients"][label]["returncode"] = -9
        changed = reduce_cohort(c, rs, config, references)
        field = ("clients_with_every_recorded_turn_within_slo" if name == "late_turn"
                 else "oracle_qualified_clients")
        outcomes.append({"mutation": name, "field": field, "before": baseline[field],
                         "after": changed[field], "detected": changed[field] < baseline[field]})
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=REPO)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    repo = args.repo.resolve()
    capture = Capture(repo, args.out)
    base = repo / "artifacts/asplos"

    def acquire_cohort(summary_path, cohort, config, references=None):
        reports = {}
        for path in sorted((summary_path.parent / f"{cohort['arm']}_n{cohort['n']}").glob("report_c*.json")):
            report = capture.json(path)
            label = path.stem.removeprefix("report_")
            reports[label] = report
        row = reduce_cohort(cohort, reports, config, references)
        row["source"] = str(summary_path.relative_to(repo))
        return row

    legacy = []
    for folder, valid in PLOT_SOURCES:
        path = base / folder / "summary.json"
        summary = capture.json(path)
        for cohort in summary["cohorts"]:
            if cohort["n"] in valid:
                legacy.append(acquire_cohort(path, cohort, summary["config"]))
    duplicated = Counter((row["arm"], row["n"]) for row in legacy)

    ref_root = base / "a40_job2v7_campaign_reference_n680_20260811_83d844b"
    reference = capture.json(ref_root / "reference/summary.json")
    fleet, seals, mutations = [], [], []
    roots = sorted(base.glob("a40_job2v7_sustained_n034_t*_83d844b"))
    if len(roots) != 20:
        raise ValueError(f"expected preserved 20-trial Job 2 set, found {len(roots)}")
    for root in [ref_root, *roots]:
        capture.read(root / "manifest.sha256")
        seals.append({"source": str(root.relative_to(repo)), **verify_historical_manifest(root)})
    for root in roots:
        path = root / "run/summary.json"
        summary = capture.json(path)
        for field in ("model_id", "model_revision", "prompt_tokens", "reason_tokens", "tool_tokens", "turns"):
            if summary["config"][field] != reference[field]:
                raise ValueError(f"reference configuration mismatch: {field}")
        for cohort in summary["cohorts"]:
            row = acquire_cohort(path, cohort, summary["config"], reference["signatures"])
            row["recorded_final_session_count"] = summary.get("final_session_count")
            row["recorded_final_parked_host_bytes"] = summary.get("final_parked_host_bytes")
            row["recorded_trial_classification"] = cohort.get("trial_classification")
            row["recorded_worker_generation"] = cohort.get("server_info", {}).get("worker_generation_uuid")
            fleet.append(row)
            if not mutations:
                reports = {p.stem.removeprefix("report_"): capture.json(p) for p in
                           sorted((path.parent / f"{cohort['arm']}_n{cohort['n']}").glob("report_c*.json"))}
                mutations = saved_report_mutations(cohort, reports, summary["config"], reference["signatures"])

    states = []
    roots = sorted(base.glob("a40_state_evidence_repair_v3_20260815_c95822f_b*"))
    if len(roots) != 20:
        raise ValueError(f"expected preserved 20-trial state set, found {len(roots)}")
    for root in roots:
        capture.read(root / "manifest.sha256")
        seals.append({"source": str(root.relative_to(repo)), **verify_historical_manifest(root)})
        data = capture.json(root / "application/summary.json")
        for arm, values in data["arms"].items():
            report = values["report"]
            rounds = report["rounds"]
            hashes_ok = (len(rounds) == data["rounds"]
                         and [r["round"] for r in rounds] == list(range(data["rounds"]))
                         and all(r["result"]["sha256"] == data["local_reference"]["sha256"] for r in rounds)
                         and report["final_state"]["sha256"] == data["local_state_reference"]["sha256"])
            traffic = data["traffic"]
            traffic_ok = (traffic["client_sent"] == traffic["server_received"]
                          and traffic["server_sent"] == traffic["client_received"]
                          and not any(traffic["duplicate_receipts"].values()))
            states.append({"source": str(root.relative_to(repo)), "arm": arm,
                           "saved_result_hashes_match": hashes_ok,
                           "application_frames_reconcile": traffic_ok,
                           "returncode": values["returncode"],
                           "restore_ms_trial_median": statistics.median(r["restore_ms"] for r in rounds),
                           "resume_ms_trial_median": statistics.median(r["resume_ms"] for r in rounds)})

    for path in (Path(__file__), repo / "scripts/asplos_goodput_vs_load_plot.py",
                 repo / "scripts/asplos_fleet_fanout.py"):
        capture.read(path)
    result = {
        "schema": "r6-historical-rereduction/1", "invocation": sys.argv,
        "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
        "legacy_plot_cohorts": legacy,
        "duplicate_arm_n_in_plot_sources": [{"arm": a, "n": n, "observations": count}
                                             for (a, n), count in duplicated.items() if count > 1],
        "a40_job2_trials": fleet, "a40_static_state_trials": states,
        "saved_report_mutation_checks": mutations,
        "historical_manifest_checks": seals,
        "inputs": capture.seal(),
        "scope": "historical report/digest/manifest revalidation only; not regenerated outputs or current service performance",
    }
    result["bounded_reconciliation_checks_pass"] = (
        all(s["verified"] for s in seals) and all(m["detected"] for m in mutations)
        and all(r["oracle_qualified_clients"] == r["n"]
                and r["cohort_sustained_under_declared_p95_slo"]
                and r["recorded_final_session_count"] == 0
                and r["recorded_final_parked_host_bytes"] == 0 for r in fleet)
        and all(r["saved_result_hashes_match"] and r["application_frames_reconcile"]
                and r["returncode"] == 0 for r in states))
    for name, command in (("tracked.patch", ["git", "diff", "HEAD", "--binary"]),
                          ("worktree_status.txt", ["git", "status", "--short"])):
        data = subprocess.check_output(command, cwd=repo)
        (args.out / name).write_bytes(data)
        result[name] = {"sha256": digest(data), "bytes": len(data)}
    (args.out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"legacy_cohorts_retained": len(legacy), "job2_trials": len(fleet),
                      "job2_oracle_clients": sum(r["oracle_qualified_clients"] for r in fleet),
                      "job2_matched_checkpoints": sum(r["matched_output_checkpoints"] for r in fleet),
                      "static_state_trials": len(states),
                      "historical_seals_pass": sum(s["verified"] for s in seals),
                      "historical_seals_total": len(seals)}, indent=2))
    return 0 if result["bounded_reconciliation_checks_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
