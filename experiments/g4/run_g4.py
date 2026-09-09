"""G4 runner: both arms, one oracle, the frozen rule applied at the end.

Implements `experiments/djinn_g4_ray_substitution_accounting_v2.md`. Everything it
reports is produced here; nothing is transcribed by hand.

Phases, in the order the protocol requires:

1. environment receipt;
2. native reference runs, per workload;
3. correctness and adversarial suites, both arms, both workloads, plus the
   decoder suite per arm;
4. planted defects -- one child process per plant, each asserting that the cases
   the plant should break actually break;
5. code accounting, by the frozen AST rule;
6. performance, warm boundaries only, paired and interleaved;
7. the §8 verdict.

Each plant and each measured arm runs in a **child process**: monkeypatches are
global, and a plant that leaked into the clean run would silently invalidate
everything after it. `--child` is that mode.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for path in (str(HERE), str(REPO), str(REPO / "scripts")):
    if path not in sys.path:
        sys.path.insert(0, path)

import harness      # noqa: E402
import plants       # noqa: E402

BOUNDARIES = 10
WARMUP = 3
TRIALS = 30
REPEATS = 5
BOOTSTRAP_SEED = 2026081721
BOOTSTRAP_RESAMPLES = 10_000
WORKLOADS = ("rnn_word_lm", "emformer_online_asr")
ARMS = ("ray", "djinn")          # Arm R first, per protocol §5

SUITE_OF_CASE = {
    "equivalence": {"native_equivalence_outputs", "alias_topology",
                    "value_equivalence", "tensor_names_equal",
                    "pause_restore_executes", "arm_r_imports_no_djinn"},
    "adversarial": {"producer_absent_refused", "ack_loss_replay",
                    "duplicate_delivery", "same_id_different_request",
                    "stale_version_refused", "concurrent_writers",
                    "wrong_session_refused", "wrong_continuation_refused",
                    "wrong_step_digest_refused", "wrong_producer_refused",
                    "crash_before_publish", "usable_after_crash",
                    "caller_isolation", "store_corruption_refused",
                    "stale_epoch_refused", "successor_can_publish",
                    "ack_loss_injected", "first_boundary_outputs"},
    "decoder": {"oversized_state_refused", "over_nested_state_refused",
                "decoder_type_closure", "non_finite_metadata_refused",
                "rng_declared_refused", "changed_bind_changes_identity"},
}


def suites_for(cases: list[str]) -> list[str]:
    needed = []
    for suite, names in SUITE_OF_CASE.items():
        if any(case in names for case in cases):
            needed.append(suite)
    return needed


# ------------------------------------------------------------------ child mode


def child(args) -> int:
    if args.arm == "ray":
        import ray_transactional as rt
        rt.init_ray(num_cpus=8, num_gpus=1)
    suite = harness.Suite()
    device = torch.device("cuda:0")
    db_dir = Path(args.db_dir)
    db_dir.mkdir(parents=True, exist_ok=True)
    record: dict = {"arm": args.arm, "workload": args.workload,
                    "plant": args.plant, "suites": args.suites}

    native = None
    if {"equivalence", "adversarial", "performance"} & set(args.suites):
        native = harness.native_reference(args.workload, device, BOUNDARIES)
        record["native"] = {
            "outputs": native["outputs"],
            "alias": native["observation"]["alias"],
            "value_digest": native["observation"]["value_digest"],
            "tensor_count": native["observation"]["tensor_count"],
        }
    if "equivalence" in args.suites:
        transport = harness.run_equivalence(
            args.arm, args.workload, native, BOUNDARIES, db_dir, suite,
            plant=args.plant)
        record["equivalence_bytes"] = transport
    if "adversarial" in args.suites:
        harness.run_adversarial(args.arm, args.workload, native, db_dir, suite,
                                plant=args.plant)
    if "decoder" in args.suites:
        harness.run_decoder(args.arm, suite, plant=args.plant)
    if "performance" in args.suites:
        record["performance"] = measure(args.arm, args.workload, native, db_dir)

    record["cases"] = [r.as_dict() for r in suite.results]
    Path(args.out).write_text(json.dumps(record, indent=2, sort_keys=True, default=str))
    if args.arm == "ray":
        import ray
        ray.shutdown()
    return 0


# ------------------------------------------------------------------ performance


def measure(kind: str, workload: str, native: dict, db_dir: Path) -> dict:
    """Warm per-boundary latency and transport bytes for one arm, one repeat."""
    features = native.get("features")
    startup_started = time.perf_counter_ns()
    arm = harness.make_arm(kind, workload, db_dir=db_dir, tag="perf")
    arm.seed()
    startup_ns = time.perf_counter_ns() - startup_started

    cold = None
    samples: list[float] = []
    total = WARMUP + TRIALS
    for boundary in range(1, total + 1):
        inputs = harness.arm_inputs(
            workload, ((boundary - 1) % (len(features) if features else 1)) + 1,
            features)
        started = time.perf_counter_ns()
        arm.execute(op_id=f"perf{boundary}", inputs=inputs)
        elapsed = (time.perf_counter_ns() - started) / 1e6
        if boundary == 1:
            cold = elapsed
        if boundary > WARMUP:
            samples.append(elapsed)
    result = {
        "startup_ms": startup_ns / 1e6,
        "cold_ms": cold,
        "warm_ms": samples,
        "p50_ms": statistics.median(samples),
        "p95_ms": sorted(samples)[int(0.95 * len(samples)) - 1],
        "transport_bytes_median": statistics.median(arm.bytes_moved[WARMUP:]),
        "capture_bytes_median": statistics.median(arm.capture_bytes[WARMUP:]),
    }
    if kind == "ray":
        commits = arm.metadata.commit_ns[WARMUP:]
        result["metadata_commit_ms_median"] = statistics.median(commits) / 1e6
    arm.stop()
    return result


# ------------------------------------------------------------------ parent mode


def spawn(*, arm: str, workload: str, suites: list[str], plant: str | None,
          out: Path, db_dir: Path, label: str) -> dict:
    command = [sys.executable, str(HERE / "run_g4.py"), "--child",
               "--arm", arm, "--workload", workload, "--out", str(out),
               "--db-dir", str(db_dir), "--suites", *suites]
    if plant:
        command += ["--plant", plant]
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8", RAY_DEDUP_LOGS="0")
    started = time.perf_counter()
    completed = subprocess.run(command, cwd=str(REPO), env=env,
                               capture_output=True, text=True, timeout=3600)
    elapsed = time.perf_counter() - started
    print(f"  [{elapsed:6.1f}s] {label}"
          f"{'' if completed.returncode == 0 else '  <-- EXIT ' + str(completed.returncode)}")
    if completed.returncode != 0 or not out.exists():
        return {"failed": True, "returncode": completed.returncode,
                "stderr": completed.stderr[-4000:], "label": label}
    return json.loads(out.read_text())


def bootstrap_ci(differences: list[float]) -> dict:
    rng = random.Random(BOOTSTRAP_SEED)
    n = len(differences)
    medians = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        sample = [differences[rng.randrange(n)] for _ in range(n)]
        medians.append(statistics.median(sample))
    medians.sort()
    return {"median": statistics.median(differences),
            "ci95_low": medians[int(0.025 * BOOTSTRAP_RESAMPLES)],
            "ci95_high": medians[int(0.975 * BOOTSTRAP_RESAMPLES) - 1],
            "n_repeats": n, "resamples": BOOTSTRAP_RESAMPLES,
            "seed": BOOTSTRAP_SEED}


def parent(args) -> int:
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch = out_dir / "raw"
    scratch.mkdir(exist_ok=True)
    db_dir = Path(args.db_dir)
    db_dir.mkdir(parents=True, exist_ok=True)
    record: dict = {"schema": "djinn-g4-v1",
                    "protocol": "experiments/djinn_g4_ray_substitution_accounting_v2.md",
                    "boundaries": BOUNDARIES, "warmup": WARMUP, "trials": TRIALS,
                    "repeats": REPEATS, "arms": list(ARMS),
                    "workloads": list(WORKLOADS)}

    # -- 3. correctness -----------------------------------------------------
    print("phase 3: correctness and adversarial suites")
    clean: dict = {}
    for arm in ARMS:
        for workload in WORKLOADS:
            label = f"clean {arm}/{workload}"
            clean[f"{arm}|{workload}"] = spawn(
                arm=arm, workload=workload, suites=["equivalence", "adversarial"],
                plant=None, out=scratch / f"clean_{arm}_{workload}.json",
                db_dir=db_dir, label=label)
        clean[f"{arm}|decoder"] = spawn(
            arm=arm, workload="rnn_word_lm", suites=["decoder"], plant=None,
            out=scratch / f"clean_{arm}_decoder.json", db_dir=db_dir,
            label=f"clean {arm}/decoder")
    record["clean"] = clean

    # -- 4. planted defects -------------------------------------------------
    if not args.skip_plants:
        print("phase 4: planted defects")
        catalogue = plants.catalogue()
        planted: dict = {}
        for name, entry in catalogue.items():
            needed = suites_for(entry["must_fail"])
            result = spawn(arm=entry["arm"], workload="rnn_word_lm", suites=needed,
                           plant=name, out=scratch / f"plant_{name}.json",
                           db_dir=db_dir, label=f"plant {name} (rows {entry['rows']})")
            if result.get("failed"):
                planted[name] = {**entry, "outcome": "child_failed",
                                 "detail": result.get("stderr", "")[-1200:]}
                continue
            by_name = {c["name"]: c for c in result["cases"]}
            broke = {}
            for case in entry["must_fail"]:
                observed = by_name.get(case)
                broke[case] = ("absent" if observed is None
                               else ("still_passed" if observed["passed"] else "failed"))
            planted[name] = {
                **entry,
                "outcome": ("non_vacuous" if all(v == "failed" for v in broke.values())
                            else "VACUOUS_OR_ABSENT"),
                "cases": broke,
            }
        record["planted"] = planted
        record["arm_d_cited_non_vacuity"] = plants.ARM_D_CITED_NON_VACUITY
    else:
        record["planted"] = {"skipped": True}

    # -- 5. code accounting -------------------------------------------------
    print("phase 5: code accounting")
    accounting = out_dir / "code_accounting.json"
    subprocess.run([sys.executable, str(REPO / "scripts" / "djinn_g4_code_accounting.py"),
                    "--stage", "full", "--output", str(accounting)],
                   cwd=str(REPO), check=True, capture_output=True)
    record["code_accounting"] = json.loads(accounting.read_text())

    # -- 6. performance -----------------------------------------------------
    if not args.skip_performance:
        print("phase 6: performance, paired and interleaved")
        order = []
        for repeat in range(REPEATS):
            pair = list(ARMS) if repeat % 2 == 0 else list(reversed(ARMS))
            order.extend((repeat, arm) for arm in pair)
        performance: dict = {w: {a: [] for a in ARMS} for w in WORKLOADS}
        for workload in WORKLOADS:
            for repeat, arm in order:
                result = spawn(
                    arm=arm, workload=workload, suites=["performance"], plant=None,
                    out=scratch / f"perf_{workload}_{arm}_{repeat}.json",
                    db_dir=db_dir, label=f"perf {workload}/{arm} repeat {repeat}")
                if not result.get("failed"):
                    performance[workload][arm].append(result["performance"])
        record["performance"] = performance
        record["performance_paired"] = {}
        for workload in WORKLOADS:
            djinn = [r["p50_ms"] for r in performance[workload]["djinn"]]
            ray_ = [r["p50_ms"] for r in performance[workload]["ray"]]
            if len(djinn) == len(ray_) and djinn:
                record["performance_paired"][workload] = {
                    "djinn_p50_by_repeat": djinn, "ray_p50_by_repeat": ray_,
                    "paired_difference_djinn_minus_ray":
                        bootstrap_ci([d - r for d, r in zip(djinn, ray_)]),
                }
    else:
        record["performance"] = {"skipped": True}

    (out_dir / "g4.json").write_text(
        json.dumps(record, indent=2, sort_keys=True, default=str))
    print(f"\nwrote {out_dir / 'g4.json'}")
    summarise(record)
    return 0


def summarise(record: dict) -> None:
    print("\n=== correctness ===")
    for key, block in record["clean"].items():
        if block.get("failed"):
            print(f"  {key:34} CHILD FAILED rc={block['returncode']}")
            continue
        cases = block["cases"]
        passed = sum(1 for c in cases if c["passed"] is True)
        failed = [c["name"] for c in cases if c["passed"] is False]
        na = [c["name"] for c in cases if c["passed"] is None]
        print(f"  {key:34} {passed} pass, {len(failed)} fail, {len(na)} n/a")
        for name in failed:
            print(f"      FAIL {name}")
        for name in na:
            print(f"      n/a  {name}")
    if not record["planted"].get("skipped"):
        print("\n=== planted defects ===")
        for name, entry in record["planted"].items():
            print(f"  {name:32} rows {str(entry['rows']):>10}  {entry['outcome']}")
    print("\n=== code accounting ===")
    accounting = record["code_accounting"]
    for workload, verdict in accounting.get("per_workload_code_condition", {}).items():
        print(f"  {workload:24} {verdict}")
    for arm in ("arm_d", "arm_r"):
        block = accounting[arm]
        print(f"  {arm}: marginal="
              f"{ {w: e['total'] for w, e in block['marginal'].items()} } "
              f"shared={block['shared_total']} total_k2={block['total_k2']}")
    if not record["performance"].get("skipped"):
        print("\n=== performance (warm p50, ms) ===")
        for workload, block in record.get("performance_paired", {}).items():
            diff = block["paired_difference_djinn_minus_ray"]
            print(f"  {workload:24} djinn={[round(v,2) for v in block['djinn_p50_by_repeat']]}")
            print(f"  {'':24} ray  ={[round(v,2) for v in block['ray_p50_by_repeat']]}")
            print(f"  {'':24} paired median diff (D-R) = {diff['median']:.2f} ms "
                  f"[{diff['ci95_low']:.2f}, {diff['ci95_high']:.2f}]")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--workload", choices=WORKLOADS)
    parser.add_argument("--suites", nargs="*", default=[])
    parser.add_argument("--plant")
    parser.add_argument("--out")
    parser.add_argument("--db-dir", default="/tmp/g4_db")
    parser.add_argument("--output")
    parser.add_argument("--skip-plants", action="store_true")
    parser.add_argument("--skip-performance", action="store_true")
    args = parser.parse_args()
    return child(args) if args.child else parent(args)


if __name__ == "__main__":
    raise SystemExit(main())
