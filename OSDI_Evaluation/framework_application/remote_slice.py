"""Bounded two-client Djinn activation-analysis arithmetic experiment.

This is deliberately a remote-tensor slice, not remote transformer execution and
not a measurement of a causal intervention effect.  Client 0 publishes the
immutable projection weight and block-head mask; both clients retain private
donor and recipient activations and choose a different head from materialized
diagnostic scores.
"""

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
import traceback


DEFAULT_FIXTURE = Path("artifacts/framework_application_20260921/capture_v1/fixture.pt")


def _max_error(torch, actual, expected):
    return float((actual - expected).abs().max().item())


def _traffic_delta(after, before):
    return {key: after[key] - before[key]
            for key in ("bytes_sent", "bytes_received")}


def _release(session, values):
    live = [value for value in values if value is not None]
    return session.release(*live) if live else 0


def _episode(torch, session, number, donor, recipient, mask, weight,
             reference_scores, reference_output, selected_expected, park, plans=None):
    from OSDI_Evaluation.framework_application.program import diagnose, apply_selected

    traffic_before = session.traffic_snapshot()
    calls_before = session._study_rpc_count
    observe = plans is not None and plans["observe"]
    started = time.perf_counter_ns()
    if plans is None:
        with session.group():
            scores, diagnostic_intermediates = diagnose(
                torch, donor, recipient, mask, weight
            )
    else:
        execute = plans["diagnose"].observe if observe else plans["diagnose"].run
        scores = execute(session, donor, recipient, mask, weight)
        diagnostic_intermediates = []
    diagnosis_committed = time.perf_counter_ns()
    host_scores = scores if observe else scores.materialize()
    materialized = time.perf_counter_ns()
    ranked = sorted(range(12), key=lambda index: (-float(host_scores[index]), index))
    selected = ranked[number]
    if selected != selected_expected:
        raise AssertionError(f"client {number}: selected {selected}, expected {selected_expected}")
    score_close = torch.allclose(host_scores, reference_scores, rtol=1e-4, atol=1e-5)
    score_equal = torch.equal(host_scores, reference_scores)
    score_max_error = _max_error(torch, host_scores, reference_scores)
    released_diagnostic = 0 if observe else _release(session, [scores, *diagnostic_intermediates])
    diagnosis_cleaned = time.perf_counter_ns()

    park_result = restore_result = None
    if park:
        park_result = session.park()
        restore_result = session.restore()
    restored = time.perf_counter_ns()

    selection_capture_ms = 0.0
    if plans is None:
        with session.group():
            output, application_intermediates = apply_selected(
                torch, donor, recipient, weight, selected
            )
    else:
        from djinn.frontend.core.remote_tensor_plan import RemoteTensorPlan
        if selected not in plans["apply"]:
            capture_started = time.perf_counter_ns()
            plans["apply"][selected] = RemoteTensorPlan.capture(
                session, lambda d, r, w: apply_selected(torch, d, r, w, selected)[0],
                donor, recipient, weight)
            selection_capture_ms = (time.perf_counter_ns() - capture_started) / 1e6
        execute = plans["apply"][selected].observe if observe else plans["apply"][selected].run
        output = execute(session, donor, recipient, weight)
        application_intermediates = []
    application_committed = time.perf_counter_ns()
    host_output = output if observe else output.materialize()
    output_materialized = time.perf_counter_ns()
    output_close = torch.allclose(host_output, reference_output, rtol=1e-4, atol=1e-5)
    output_equal = torch.equal(host_output, reference_output)
    output_max_error = _max_error(torch, host_output, reference_output)
    released_application = 0 if observe else _release(session, [output, *application_intermediates])
    cleanup_finished = time.perf_counter_ns()
    episode_traffic = _traffic_delta(session.traffic_snapshot(), traffic_before)
    if not score_close or not output_close:
        raise AssertionError(
            f"client {number}: numerical mismatch scores={score_max_error} "
            f"output={output_max_error}"
        )
    milliseconds = lambda end, begin: (end - begin) / 1e6
    return {
        "selected_head": selected,
        "application_rpc_count": session._study_rpc_count - calls_before,
        "selection_capture_ms": selection_capture_ms,
        "score_allclose": bool(score_close),
        "score_equal": bool(score_equal),
        "score_max_abs_error": score_max_error,
        "output_allclose": bool(output_close),
        "output_equal": bool(output_equal),
        "output_max_abs_error": output_max_error,
        "diagnosis_group_ms": milliseconds(diagnosis_committed, started),
        "score_materialize_ms": milliseconds(materialized, diagnosis_committed),
        "diagnosis_release_ms": milliseconds(diagnosis_cleaned, materialized),
        "park_restore_ms": milliseconds(restored, diagnosis_cleaned),
        "application_group_ms": milliseconds(application_committed, restored),
        "output_materialize_ms": milliseconds(output_materialized, application_committed),
        "complete_episode_ms": milliseconds(output_materialized, started),
        "release_cleanup_ms": milliseconds(cleanup_finished, output_materialized),
        "released_handles": released_diagnostic + released_application,
        "application_traffic": episode_traffic,
        "park": park_result,
        "restore": restore_result,
    }


def _client(address, fixture_path, number, iterations, warmup, timeout,
            capabilities, shared_ready, episode_barrier, publisher_closed, results, execution):
    # Set this before importing torch: application clients never acquire CUDA.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    session = None
    try:
        import torch
        from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession

        torch.set_num_threads(1)
        fixture = torch.load(fixture_path, map_location="cpu", weights_only=True)
        donor_cpu = fixture["donor"].contiguous()
        recipient_cpu = fixture["recipient"].contiguous()
        weight_cpu = fixture["weight"].contiguous()
        mask_cpu = fixture["mask"].contiguous()
        reference_scores = fixture["reference_scores"].contiguous()
        reference_output = fixture["reference_outputs"][number].contiguous()
        selected_expected = int(fixture["selected_heads"][number])

        session = RemoteTensorSession(address, timeout=timeout)
        session._study_rpc_count = 0
        original_call = session._call
        def counted_call(op, **fields):
            session._study_rpc_count += 1
            return original_call(op, **fields)
        session._call = counted_call
        donor = session.tensor(donor_cpu)
        recipient = session.tensor(recipient_cpu)
        if number == 0:
            weight, weight_capability = session.publish_immutable(weight_cpu)
            mask, mask_capability = session.publish_immutable(mask_cpu)
            capabilities.put((weight_capability, mask_capability))
        else:
            weight_capability, mask_capability = capabilities.get(timeout=timeout)
            weight = session.attach_shared(weight_capability)
            mask = session.attach_shared(mask_capability)
        shared_ready.wait(timeout)

        # A view must keep its storage usable after both Python base deletion and
        # explicit retirement of the base handle.
        with session.group():
            alias_base = recipient.clone()
            alias = alias_base.view(12, 64)
        session.release(alias_base)
        del alias_base
        lifecycle_park = session.park()
        lifecycle_started = time.perf_counter_ns()
        alias_value = alias.materialize()
        lifecycle_restore_ms = (time.perf_counter_ns() - lifecycle_started) / 1e6
        alias_ok = torch.allclose(
            alias_value, recipient_cpu.view(12, 64), rtol=1e-4, atol=1e-5
        )
        alias_max_error = _max_error(torch, alias_value, recipient_cpu.view(12, 64))
        session.release(alias)
        if not alias_ok:
            raise AssertionError("alias did not survive base handle retirement")

        plans = None
        diagnosis_capture_ms = 0.0
        if execution != "group":
            from djinn.frontend.core.remote_tensor_plan import RemoteTensorPlan
            from OSDI_Evaluation.framework_application.program import diagnose
            capture_started = time.perf_counter_ns()
            plans = {"diagnose": RemoteTensorPlan.capture(
                session, lambda d, r, m, w: diagnose(torch, d, r, m, w)[0],
                donor, recipient, mask, weight), "apply": {}, "observe": execution in ("observe", "cached")}
            diagnosis_capture_ms = (time.perf_counter_ns() - capture_started) / 1e6

        episode_barrier.wait(timeout)
        steady_stats_before = session.stats()
        onboarding_traffic = session.traffic_snapshot()

        episodes = []
        warmup_episodes = []
        handle_samples = []
        measured_traffic_before = None
        for index in range(warmup + iterations):
            if os.environ.get("DJINN_REMOTE_TENSOR_PROFILE_DIR"):
                os.environ["DJINN_REMOTE_TENSOR_PROFILE_TAG"] = "warmup" if index < warmup else "measured"
            if index == warmup:
                measured_traffic_before = session.traffic_snapshot()
            episode_barrier.wait(timeout)
            row = _episode(
                torch, session, number, donor, recipient, mask, weight,
                reference_scores, reference_output, selected_expected, park=False,
                plans=plans,
            )
            episode_barrier.wait(timeout)
            sample = session.stats()
            handle_samples.append(sample.get("handles"))
            if sample.get("handles") != steady_stats_before.get("handles"):
                raise AssertionError(
                    f"handle growth at episode {index}: "
                    f"{steady_stats_before.get('handles')} -> {sample.get('handles')}"
                )
            if index >= warmup:
                row["iteration"] = index - warmup
                episodes.append(row)
            else:
                warmup_episodes.append(row)

        measured_traffic_after = session.traffic_snapshot()
        if os.environ.get("DJINN_REMOTE_TENSOR_PROFILE_DIR"):
            os.environ["DJINN_REMOTE_TENSOR_PROFILE_TAG"] = "cleanup"
        donor_unchanged = torch.allclose(
            donor.materialize(), donor_cpu, rtol=1e-4, atol=1e-5
        )
        recipient_unchanged = torch.allclose(
            recipient.materialize(), recipient_cpu, rtol=1e-4, atol=1e-5
        )
        if not donor_unchanged or not recipient_unchanged:
            raise AssertionError("retained source activation mutated")
        episode_barrier.wait(timeout)
        final_stats = session.stats()
        if final_stats.get("handles") != steady_stats_before.get("handles"):
            raise AssertionError(
                f"handle growth: {steady_stats_before.get('handles')} -> "
                f"{final_stats.get('handles')}"
            )
        episode_barrier.wait(timeout)
        traffic_before_close = session.traffic_snapshot()
        shared_survival = None
        if number == 0:
            session.close()
            publisher_closed.set()
        else:
            if not publisher_closed.wait(timeout):
                raise TimeoutError("publisher did not close")
            # Read each backing after its publishing owner has closed.
            shared_survival = {
                "weight": torch.allclose(weight.materialize(), weight_cpu,
                                           rtol=1e-4, atol=1e-5),
                "mask": torch.allclose(mask.materialize(), mask_cpu,
                                         rtol=1e-4, atol=1e-5),
            }
            if not all(shared_survival.values()):
                raise AssertionError("shared backing failed after publisher close")
            final_stats = session.stats()
            session.close()
        results.put({
            "client": number,
            "pid": os.getpid(),
            "cuda_initialized": torch.cuda.is_initialized(),
            "selected_expected": selected_expected,
            "alias_survived_base_release": bool(alias_ok),
            "alias_max_abs_error": alias_max_error,
            "lifecycle_park": lifecycle_park,
            "lifecycle_dependency_restore_ms": lifecycle_restore_ms,
            "shared_storage_ids": {"weight": weight.storage_id, "mask": mask.storage_id},
            "episodes": episodes,
            "warmup_episodes": warmup_episodes,
            "diagnosis_capture_ms": diagnosis_capture_ms,
            "captured_apply_heads": sorted(plans["apply"]) if plans is not None else [],
            "handle_samples": handle_samples,
            "retained_inputs_unchanged": {
                "donor": bool(donor_unchanged), "recipient": bool(recipient_unchanged)
            },
            "steady_stats_before": steady_stats_before,
            "onboarding_traffic": onboarding_traffic,
            "final_stats": final_stats,
            "measured_traffic": _traffic_delta(
                measured_traffic_after, measured_traffic_before
            ),
            "traffic_before_close": traffic_before_close,
            "shared_survival_after_publisher_close": shared_survival,
        })
    except BaseException:
        results.put({"client": number, "error": traceback.format_exc()})
        raise
    finally:
        if session is not None:
            try:
                session.close()
            except BaseException:
                pass


def _run(address, fixture, output, iterations, warmup, timeout, execution="group"):
    ctx = mp.get_context("spawn")
    capabilities = ctx.Queue()
    results = ctx.Queue()
    shared_ready = ctx.Barrier(2)
    episode_barrier = ctx.Barrier(2)
    publisher_closed = ctx.Event()
    processes = [ctx.Process(
        target=_client,
        args=(address, str(fixture), number, iterations, warmup, timeout,
              capabilities, shared_ready, episode_barrier, publisher_closed, results, execution),
        name=f"framework-remote-client-{number}",
    ) for number in range(2)]
    started = time.perf_counter()
    for process in processes:
        process.start()
    rows = []
    try:
        rows = [results.get(timeout=timeout * (iterations + warmup + 2))
                for _ in processes]
        for process in processes:
            process.join(timeout)
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(5)
    rows.sort(key=lambda row: row["client"])
    from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
    with RemoteTensorSession(address, timeout=timeout) as observer:
        cleanup_stats = observer.stats()
    cleanup_clear = (cleanup_stats.get("handles") == 0
                     and cleanup_stats.get("shared_storages") == 0)
    shared_ids_match = (len(rows) == 2 and all("shared_storage_ids" in row for row in rows)
                        and rows[0]["shared_storage_ids"] == rows[1]["shared_storage_ids"])
    passed = (all(process.exitcode == 0 for process in processes)
              and all("error" not in row for row in rows)
              and all(not row.get("cuda_initialized", True) for row in rows)
              and shared_ids_match and cleanup_clear)
    report = {
        "schema": "djinn-framework-remote-slice/v1",
        "execution": execution,
        "scope": "activation-analysis arithmetic; no remote transformer or causal-effect claim",
        "passed": passed,
        "fixture": str(fixture.resolve()),
        "address": address,
        "warmup": warmup,
        "iterations": iterations,
        "wall_seconds": time.perf_counter() - started,
        "clients": rows,
        "exitcodes": [process.exitcode for process in processes],
        "shared_storage_ids_match": shared_ids_match,
        "cleanup_stats": cleanup_stats,
        "cleanup_clear": cleanup_clear,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--address", help="use an already-running Djinn worker")
    parser.add_argument("--profile", action="store_true", help="Separate diagnostic acquisition; not primary latency")
    parser.add_argument("--execution", choices=("group", "plan", "observe", "cached"), default="group")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--timeout", type=float, default=90)
    parser.add_argument("--session-bytes", type=int, default=64 * 1024**2)
    parser.add_argument("--worker-bytes", type=int, default=256 * 1024**2)
    parser.add_argument("--host-bytes", type=int, default=256 * 1024**2)
    args = parser.parse_args()
    if args.warmup < 0 or args.iterations <= 0:
        parser.error("warmup must be nonnegative and iterations must be positive")
    if not args.fixture.is_file():
        parser.error(f"missing fixture: {args.fixture}")
    args.output.mkdir(parents=True, exist_ok=False)
    if args.profile:
        os.environ["DJINN_REMOTE_TENSOR_PROFILE_DIR"] = str((args.output / "profile").resolve())
        os.environ["DJINN_REMOTE_TENSOR_PROFILE_TAG"] = "setup"
    try:
        if args.address:
            report = _run(args.address, args.fixture, args.output,
                          args.iterations, args.warmup, args.timeout, args.execution)
        else:
            from OSDI_Evaluation.shared_tensor.run import worker
            worker_config = {
                "session_bytes": args.session_bytes,
                "worker_bytes": args.worker_bytes,
                "host_bytes": args.host_bytes,
                "lease_seconds": max(60, int(args.timeout * 3)),
                "lease_monitor_seconds": 1,
                "profile": args.profile,
                "gpu_budget_mib": 0,
                "lazy_vmu_text": True,
            }
            with worker(args.output, worker_config) as address:
                report = _run(address, args.fixture, args.output,
                              args.iterations, args.warmup, args.timeout, args.execution)
    except BaseException:
        (args.output / "failure.json").write_text(json.dumps({
            "error": traceback.format_exc()
        }, indent=2) + "\n")
        raise
    print(json.dumps({"passed": report["passed"], "output": str(args.output)}))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
