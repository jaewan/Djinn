"""Prospective generic-composition and shared-state qualification on one A40.

This harness separates initial model ownership, client setup, warm application
turns, survivor checks and final cleanup. GPU campaigns are sequential. Sources
are sealed before acquisition and checked before and after every arm.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import importlib.metadata
import importlib
import json
import os
from pathlib import Path
import signal
import socket
import statistics
import subprocess
import sys
import tarfile
import time

from .acquire import MAX_BYTES, SNAPSHOT, inspect, wait_worker, write_json
from .managed_episode import load_case, REFERENCE
from .qualification_workload import VARIANTS, compare, composition, mixture, observations, select_sites
from .workflow import LAYERS, HEADS, capture_donors, exploration_mask_batches, exploration_masks, ordinary_scores, patched_forward
from .binding_policy import POLICIES, update_binding


ROOT = Path(__file__).resolve().parents[2]
PYTHON = sys.executable


def batch_heads_for_arm(arm):
    return int(os.environ.get(
        "DJINN_EVAL_CENTRAL_BATCH_HEADS" if arm == "central" else "DJINN_EVAL_BATCH_HEADS",
        os.environ.get("DJINN_EVAL_BATCH_HEADS", "6"),
    ))


def configure_workload(name):
    """Load client/oracle code only; neither worker imports this harness."""
    global VARIANTS, select_sites, mixture, observations, composition
    module = importlib.import_module(name)
    VARIANTS = tuple(module.VARIANTS)
    if not VARIANTS or any(type(value) is not str for value in VARIANTS):
        raise ValueError("invalid explicit workload variants")
    select_sites, mixture = module.select_sites, module.mixture
    observations, composition = module.observations, module.composition


if os.environ.get("DJINN_EVAL_WORKLOAD_MODULE"):
    configure_workload(os.environ["DJINN_EVAL_WORKLOAD_MODULE"])


def wait_file(path, timeout=600):
    deadline = time.monotonic() + timeout
    while not path.exists():
        if time.monotonic() > deadline:
            raise TimeoutError(f"waiting for {path}")
        time.sleep(0.02)


def selection_masks(torch, sequence, selection):
    """Build a last-token mask for any bounded client-selected head set."""
    if type(sequence) is not int or sequence < 1:
        raise ValueError("sequence length must be a positive integer")
    if (type(selection) not in (list, tuple)
            or not 1 <= len(selection) <= LAYERS * HEADS
            or any(type(site) not in (list, tuple) or len(site) != 2
                   or any(type(value) is not int for value in site)
                   for site in selection)):
        raise ValueError("selection must contain bounded integer layer/head sites")
    sites = tuple(tuple(site) for site in selection)
    if (len(set(sites)) != len(sites)
            or any(not 0 <= layer < LAYERS or not 0 <= head < HEADS
                   for layer, head in sites)):
        raise ValueError("invalid or duplicate layer/head selection")
    masks = torch.zeros((LAYERS, 1, sequence, HEADS, 1), dtype=torch.bool)
    for layer, head in sites:
        masks[layer, 0, -1, head, 0] = True
    return masks


def reference(output):
    import torch
    import transformers
    sys.path.insert(0, str(REFERENCE))
    from head_patching_screen import native_capture, native_patch

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, case, clean, corrupt, answers = load_case(torch, transformers)
    model = model.cuda()
    clean, corrupt = clean.cuda(), corrupt.cuda()
    started = time.perf_counter_ns()
    _, donors = native_capture(model, clean)
    original, recipients = native_capture(model, corrupt)
    baseline = original[:, -1, :].index_select(1, answers)[0]
    scores = torch.stack([
        native_patch(model, corrupt, donors, [(layer, head)])[0, -1, answers]
        for layer in range(LAYERS) for head in range(HEADS)
    ])
    variants = {}
    for variant in VARIANTS:
        sites = select_sites(baseline, scores, variant)
        mixed = dict(enumerate(mixture(
            tuple(donors.values()), tuple(recipients.values()), variant,
        )))
        logits = native_patch(model, corrupt, mixed, sites)[:, -1, :]
        variants[variant] = dict(selection=sites, output=observations(torch, logits, answers, variant))
    torch.cuda.synchronize()
    torch.save(dict(case=case, baseline=baseline, scores=scores, variants=variants), output.with_suffix(".pt"))
    write_json(output, dict(
        case=case, selections={key: value["selection"] for key, value in variants.items()},
        full_logits_sha256={key:hashlib.sha256(value["output"]["full_logits"].contiguous().numpy().tobytes()).hexdigest()
                            for key,value in variants.items()},
        native_reference_ms=(time.perf_counter_ns()-started)/1e6,
        numerical_contract="exploration rtol=1e-4 atol=1e-5; composite full logits bitwise exact",
        oracle="independent native_capture/native_patch full replay; no generic worker helper",
    ))


def publisher(address, output, coordination):
    import torch
    import transformers
    from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession

    torch.set_num_threads(1)
    started = time.perf_counter_ns()
    model, _case, _clean, _corrupt, _answers = load_case(torch, transformers)
    values = {**dict(model.named_parameters()), **dict(model.named_buffers())}
    with RemoteTensorSession(address, timeout=600, expected_max_bytes=MAX_BYTES) as session:
        capabilities = []
        for name, value in values.items():
            _, capability = session.publish_immutable(value.detach().contiguous())
            capabilities.append(dict(name=name, capability=capability.to_dict()))
        write_json(output, dict(
            entries=capabilities, model_onboarding_ms=(time.perf_counter_ns()-started)/1e6,
            traffic=session.traffic_snapshot(), cuda_initialized=torch.cuda.is_initialized(),
        ))
        wait_file(coordination / "publisher-close")
        before_close = session.stats()
        closing = time.perf_counter_ns()
    write_json(coordination / "publisher-closed.json", dict(
        close_ms=(time.perf_counter_ns()-closing)/1e6, before_close=before_close,
        closed_ns=time.perf_counter_ns(),
    ))


def client(arm, address, reference_path, output, coordination, identity, participants,
           iterations, capability_path, variant):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    import transformers
    from djinn.frontend.core.remote_tensor_plan import RemoteTensorPlan
    from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession

    torch.set_num_threads(1)
    life_start = time.perf_counter_ns()
    model, case, clean_cpu, corrupt_cpu, answers_cpu = load_case(torch, transformers)
    expected = torch.load(reference_path, map_location="cpu", weights_only=True)
    if expected["case"] != case:
        raise ValueError("oracle application case changed")
    names = tuple({**dict(model.named_parameters()), **dict(model.named_buffers())})
    prepared_at = time.perf_counter_ns()
    if arm == "djinn":
        session = RemoteTensorSession(
            address, timeout=600, expected_max_bytes=MAX_BYTES,
            region_temporary_bytes=int(os.environ.get("DJINN_EVAL_REGION_TEMPORARY_BYTES", "0")),
        )
        caps = json.loads(capability_path.read_text())["entries"]
        if tuple(row["name"] for row in caps) != names:
            raise ValueError("model capability order mismatch")
        remote_state = tuple(session.attach_shared(row["capability"]) for row in caps)
        capture = lambda function, *values: RemoteTensorPlan.capture(session, function, *values)
    else:
        from .central_generic import CentralSession
        session = CentralSession(address, timeout=600)
        if tuple(session.model_names) != names:
            raise ValueError("central model state order mismatch")
        remote_state = tuple(session.model_state)
        capture = session.capture
    attached_at = time.perf_counter_ns()
    try:
        clean = session.tensor(clean_cpu)
        corrupt = session.tensor(corrupt_cpu)
        answers = session.tensor(answers_cpu)
        sequence = corrupt_cpu.shape[1]
        batch_heads = batch_heads_for_arm(arm)
        if batch_heads not in (1, 2, 3, 4, 6, 12, 144):
            raise ValueError("unsupported exploration batching")
        explore_ids = session.tensor(corrupt_cpu.expand(batch_heads, -1).clone())
        mask_values = ([exploration_masks(torch, sequence)] if batch_heads == 144
                       else exploration_mask_batches(torch, sequence, batch_heads))
        masks = tuple(session.tensor(value) for value in mask_values)
        selected_mask = session.tensor(selection_masks(
            torch, sequence, expected["variants"][variant]["selection"],
        ))
        donor_plan = capture(lambda ids, *values: capture_donors(torch, model, ids, *values), clean, *remote_state)
        donors = donor_plan.run(session, clean, *remote_state)
        recipients = donor_plan.run(session, corrupt, *remote_state)
        baseline_plan = capture(
            lambda ids, answer, *values: ordinary_scores(torch, model, ids, answer, *values),
            corrupt, answers, *remote_state,
        )
        baseline = baseline_plan.observe(session, corrupt, answers, *remote_state)[0]
        if not torch.allclose(baseline, expected["baseline"], rtol=1e-4, atol=1e-5):
            raise AssertionError("baseline differs from native oracle")
        baseline_error = float((baseline-expected["baseline"]).abs().max())
        explore_plan = capture(
            lambda ids, mask, answer, *values: patched_forward(
                torch, model, ids, mask, answer, values[:LAYERS], values[LAYERS:], selected_only=True),
            explore_ids, masks[0], answers, *donors, *remote_state,
        )
        explore_plan.observe(session, explore_ids, masks[0], answers, *donors, *remote_state)
        composite_plan = capture(
            composition(torch, model, variant), corrupt, selected_mask, answers,
            *donors, *recipients, *remote_state,
        )
        cold = composite_plan.observe(session, corrupt, selected_mask, answers,
                                      *donors, *recipients, *remote_state)
        cold_check = compare(torch, cold, expected["variants"][variant]["output"])
        ready_at = time.perf_counter_ns()
        write_json(coordination / f"ready-{identity}.json", dict(
            arm=arm, identity=identity, stats=session.stats(),
            prepared_at=prepared_at, attached_at=attached_at, ready_at=ready_at,
        ))
        wait_file(coordination / "go")
        rows = []
        binding_policy = os.environ.get("DJINN_EVAL_BINDING_POLICY", "replace")
        if binding_policy not in POLICIES:
            raise ValueError("invalid evaluation binding policy")
        previous_selection = None  # First actual result must replace the cold/oracle mask.
        from collections import Counter
        measured_calls = Counter()
        original_call = session._call
        def counted_call(op, *args, **kwargs):
            measured_calls[op] += 1
            return original_call(op, *args, **kwargs)
        session._call = counted_call
        profile_turns = bool(os.environ.get("DJINN_REMOTE_TENSOR_PROFILE_DIR"))
        prior_profile_tag = os.environ.get("DJINN_REMOTE_TENSOR_PROFILE_TAG")
        if profile_turns:
            os.environ["DJINN_REMOTE_TENSOR_PROFILE_TAG"] = "measured"
        for iteration in range(iterations):
            with (coordination / f"offers-{identity}.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(iteration=iteration, monotonic_ns=time.perf_counter_ns())) + "\n")
            started = time.perf_counter_ns()
            sets = [(explore_ids, mask, answers, *donors, *remote_state) for mask in masks]
            values = []
            for offset in range(0, len(sets), 8):
                values.extend(explore_plan.observe_many(session, sets[offset:offset+8]))
            scores = torch.cat(values, dim=0)
            explored_at = time.perf_counter_ns()
            sites = select_sites(baseline, scores, variant)
            if tuple(sites) != tuple(expected["variants"][variant]["selection"]):
                raise AssertionError("result-dependent selection disagrees with native oracle")
            selected_mask, previous_selection, binding_replaced = update_binding(
                session, selected_mask, previous_selection, sites,
                lambda: selection_masks(torch, sequence, sites), binding_policy,
            )
            selected_at = time.perf_counter_ns()
            actual = composite_plan.observe(session, corrupt, selected_mask, answers,
                                            *donors, *recipients, *remote_state)
            received_at = time.perf_counter_ns()
            if not torch.allclose(scores, expected["scores"], rtol=1e-4, atol=1e-5):
                raise AssertionError("exploration differs from native oracle")
            checks = compare(torch, actual, expected["variants"][variant]["output"])
            rows.append(dict(
                iteration=iteration, started_ns=started, received_ns=received_at,
                turn_ms=(received_at-started)/1e6,
                exploration_ms=(explored_at-started)/1e6,
                decision_and_binding_ms=(selected_at-explored_at)/1e6,
                composite_ms=(received_at-selected_at)/1e6,
                validation_ms=(time.perf_counter_ns()-received_at)/1e6,
                selection=sites, binding_replaced=binding_replaced,
                baseline_match=True, baseline_max_abs_error=baseline_error,
                exploration_match=True,
                exploration_max_abs_error=float((scores-expected["scores"]).abs().max()), **checks,
            ))
            write_json(coordination / f"progress-{identity}.json", dict(rows=rows))
        del session._call  # Restore the class descriptor without a self-cycle.
        if profile_turns:
            if prior_profile_tag is None:
                os.environ.pop("DJINN_REMOTE_TENSOR_PROFILE_TAG", None)
            else:
                os.environ["DJINN_REMOTE_TENSOR_PROFILE_TAG"] = prior_profile_tag
        write_json(coordination / f"measured-{identity}.json", dict(rows=rows))
        wait_file(coordination / f"finish-{identity}")
        survivor_started = time.perf_counter_ns()
        survivor = composite_plan.observe(session, corrupt, selected_mask, answers,
                                          *donors, *recipients, *remote_state)
        survivor_check = compare(torch, survivor, expected["variants"][variant]["output"])
        survivor_ended = time.perf_counter_ns()
        before_close = session.stats()
        traffic = session.traffic_snapshot() if arm == "djinn" else dict(
            bytes_sent=session.bytes_sent, bytes_received=session.bytes_received)
        close_start = time.perf_counter_ns()
    finally:
        session.close()
    ended = time.perf_counter_ns()
    if torch.cuda.is_initialized():
        raise AssertionError("client initialized CUDA")
    write_json(output, dict(
        arm=arm, variant=variant, client_id=identity, participants=participants,
        count=len(rows), rows=rows, binding_policy=binding_policy,
        measured_rpc_calls=dict(measured_calls),
        median_ms=statistics.median(row["turn_ms"] for row in rows),
        max_ms=max(row["turn_ms"] for row in rows),
        client_model_preparation_ms=(prepared_at-life_start)/1e6,
        model_attach_ms=(attached_at-prepared_at)/1e6,
        input_capture_certification_ms=(ready_at-attached_at)/1e6,
        close_ms=(ended-close_start)/1e6, lifecycle_wall_ms=(ended-life_start)/1e6,
        lifecycle_started_ns=life_start, ready_ns=ready_at,
        survivor_started_ns=survivor_started, survivor_ended_ns=survivor_ended,
        close_started_ns=close_start, close_completed_ns=ended,
        negotiated_profile=(dict(max_bytes=session.max_bytes,
            region_temporary_bytes=session.region_temporary_bytes,
            region_budget_schema=session.region_budget_schema) if arm == "djinn" else None),
        lifecycle_includes_coordination_wait=True, cold_check=cold_check,
        survivor_check=survivor_check, before_close=before_close, traffic=traffic,
        cuda_initialized=False,
    ))


def stop(process):
    if process is None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=5)
    # A process-group child can outlive an exited leader. The group was created
    # specifically for this acquisition; never target unrelated GPU processes.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def seal(output):
    files = sorted((ROOT / "djinn").rglob("*.py"))
    for directory in ("transformer_full", "shared_tensor", "resubmission_continuation"):
        files.extend(path for path in sorted((ROOT / "OSDI_Evaluation" / directory).glob("*.py"))
                     if not path.name.startswith("test_") and path.name != "audit_qualification.py")
    manifest = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in files}
    write_json(output / "SOURCE_MANIFEST.json", manifest)
    with tarfile.open(output / "source.tar.gz", "w:gz") as archive:
        for path in files:
            archive.add(path, arcname=str(path.relative_to(ROOT)))
    inputs = list(SNAPSHOT.glob("*"))
    inputs.append(REFERENCE / "head_patching_protocol.json")
    identity = {}
    for path in inputs:
        if path.is_file():
            hasher = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(4*1024**2), b""):
                    hasher.update(chunk)
            identity[str(path)] = dict(bytes=path.stat().st_size, sha256=hasher.hexdigest())
    write_json(output / "INPUT_MANIFEST.json", identity)
    write_json(output / "ENVIRONMENT.json", dict(
        python=sys.version, executable=sys.executable, hostname=socket.gethostname(),
        affinity=sorted(os.sched_getaffinity(0)),
        packages={name:importlib.metadata.version(name) for name in ("torch", "transformers", "numpy", "psutil")},
        gpu=subprocess.run(["nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total",
                            "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout,
    ))
    return manifest


def verify(manifest):
    changed = [name for name, digest in manifest.items()
               if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest]
    if changed:
        raise AssertionError(f"source changed during acquisition: {changed}")


def cell(output, arm, count, iterations, reference_path, gpu_budget_mib, manifest, repeat):
    from OSDI_Evaluation.shared_tensor.pressure import physical_pressure
    from OSDI_Evaluation.shared_tensor.memory_observer import observe_process_memory

    output.mkdir(parents=True, exist_ok=False)
    coordination = output / "coordination"
    coordination.mkdir()
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    address = f"127.0.0.1:{port}"
    environment = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1",
                       OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NVIDIA_TF32_OVERRIDE="0")
    worker_env = dict(environment,
        DJINN_REMOTE_TENSOR="1", DJINN_REQUEST_LIFETIME_V1="1",
        DJINN_SERIALIZE_GPU_EXECUTION="1", DJINN_REMOTE_TENSOR_MAX_BYTES=str(MAX_BYTES),
        DJINN_REMOTE_TENSOR_WORKER_BYTES=str(1024**3),
        DJINN_REMOTE_TENSOR_HOST_BYTES=str(1024**3),
        DJINN_HOST_PAYLOAD_LIMIT_BYTES=str(1024**3),
        DJINN_REMOTE_REGION_EXECUTOR="fx", DJINN_REMOTE_REGION_PLAN_CACHE_BYTES=str(32*1024**2),
        DJINN_REMOTE_REGION_TEMPORARY_BYTES=os.environ.get("DJINN_EVAL_REGION_TEMPORARY_BYTES", "0"),
        GENIE_VMU_LAZY_TEXT_BACKING="true", GENIE_VMU_TEXT_CAP_GB="0.25",
        DJINN_SESSION_LEASE_TIMEOUT_SECONDS="30", DJINN_SESSION_LEASE_MONITOR_INTERVAL_SECONDS="2",
        DJINN_OWNED_QUALIFICATION=str(output),
    )
    if gpu_budget_mib:
        worker_env.update(DJINN_HBM_SAFETY_MARGIN_BYTES="0", GENIE_VMU_MIN_VIABLE_GB="0.25",
                          GENIE_VMU_SAFETY_MARGIN_GB="0")
    common = [PYTHON, "-B", "-m", "OSDI_Evaluation.transformer_full.qualify"]
    worker_command = ([PYTHON, "-B", "-m", "djinn.server.server_main", "--host", "127.0.0.1",
                       "--port", str(port), "--gpu", "0"] if arm == "djinn" else
                      [PYTHON, "-B", "-m", "OSDI_Evaluation.transformer_full.central_generic", "serve",
                       "--host", "127.0.0.1", "--port", str(port), "--output", str(output / "server"),
                       "--worker-bytes", str(1024**3), "--host-bytes", str(1024**3)])
    write_json(output / "config.json", dict(arm=arm, clients=count, iterations=iterations,
        binding_policy=os.environ.get("DJINN_EVAL_BINDING_POLICY", "replace"),
        gpu_budget_mib=gpu_budget_mib, gpu_reserve_mib=64, worker_backing_bytes=1024**3,
        worker_command=worker_command, worker_environment={key:value for key,value in worker_env.items()
            if key.startswith(("DJINN_", "GENIE_", "NVIDIA_"))},
        variants=[VARIANTS[(i+repeat)%len(VARIANTS)] for i in range(count)],
        batch_heads=batch_heads_for_arm(arm),
        region_temporary_bytes=(int(os.environ.get("DJINN_EVAL_REGION_TEMPORARY_BYTES", "0"))
                                if arm == "djinn" else 0),
        workload_module=os.environ.get("DJINN_EVAL_WORKLOAD_MODULE", "OSDI_Evaluation.transformer_full.qualification_workload"),
        semantics="warm exploration-decision-composite; onboarding and close separately reported"))
    processes = []
    logs = []
    worker = bootstrap = None
    result = dict(passed=False, arm=arm, clients=count, planned_offers=count*iterations)
    try:
        with ExitStack() as stack:
            stack.enter_context(physical_pressure(output, gpu_budget_mib, 64))
            log = (output / "worker.log").open("w")
            logs.append(log)
            started = time.perf_counter_ns()
            worker = subprocess.Popen(worker_command, cwd=ROOT, env=worker_env, stdout=log,
                                      stderr=subprocess.STDOUT, start_new_session=True)
            processes.append(worker)
            stack.callback(stop, worker)
            stack.enter_context(observe_process_memory(output / "rss.json", worker.pid))
            wait_worker(worker, port, output / "worker.log")
            hidden = dict(environment, CUDA_VISIBLE_DEVICES="")
            capabilities = output / "capabilities.json"
            if arm == "djinn":
                log = (output / "publisher.log").open("w")
                logs.append(log)
                bootstrap = subprocess.Popen(common + ["publisher", "--address", address,
                    "--output", str(capabilities), "--coordination", str(coordination)],
                    cwd=ROOT, env=hidden, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                processes.append(bootstrap)
                stack.callback(stop, bootstrap)
                deadline = time.monotonic()+600
                while not capabilities.exists():
                    if bootstrap.poll() is not None:
                        raise RuntimeError("publisher exited before delegation; inspect publisher.log")
                    if time.monotonic() > deadline:
                        raise TimeoutError("publisher delegation")
                    time.sleep(0.02)
            model_ready = time.perf_counter_ns()
            clients = []
            for i in range(count):
                log = (output / f"client-{i}.log").open("w")
                logs.append(log)
                command = common + ["client", "--arm", arm, "--address", address,
                    "--reference", str(reference_path), "--output", str(output / f"client-{i}.json"),
                    "--coordination", str(coordination), "--identity", str(i), "--participants", str(count),
                    "--iterations", str(iterations), "--capabilities", str(capabilities),
                    "--variant", VARIANTS[(i+repeat)%len(VARIANTS)]]
                process = subprocess.Popen(command, cwd=ROOT, env=hidden, stdout=log,
                                           stderr=subprocess.STDOUT, start_new_session=True)
                clients.append(process)
                processes.append(process)
                stack.callback(stop, process)
            def wait_clients(prefix):
                deadline = time.monotonic()+600
                while not all((coordination / f"{prefix}-{i}.json").exists() for i in range(count)):
                    if any(process.poll() is not None for process in clients):
                        raise RuntimeError(f"client exited before {prefix}; inspect client logs")
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"client cohort {prefix}")
                    time.sleep(0.02)
            wait_clients("ready")
            if bootstrap is not None:
                (coordination / "publisher-close").touch()
                bootstrap.wait(timeout=60)
                if bootstrap.returncode:
                    raise RuntimeError("publisher close failed")
            cohort_started = time.perf_counter_ns()
            (coordination / "go").touch()
            wait_clients("measured")
            cohort_finished = time.perf_counter_ns()
            for i, process in enumerate(clients):
                (coordination / f"finish-{i}").touch()
                process.wait(timeout=120)
                if process.returncode:
                    raise RuntimeError(f"client {i} survivor/close failed")
            if arm == "djinn":
                command = [PYTHON, "-B", "-m", "OSDI_Evaluation.transformer_full.acquire", "inspect",
                           "--address", address, "--output", str(output / "drain.json")]
                checked = subprocess.run(command, env=hidden, cwd=ROOT, capture_output=True, text=True, timeout=60)
                (output / "drain.log").write_text(checked.stdout+checked.stderr)
                if checked.returncode:
                    raise RuntimeError("final managed backing did not drain")
            else:
                from .central_generic import CentralSession
                with CentralSession(address) as observer:
                    drained = observer.stats()
                drained = observer.close_stats
                write_json(output / "drain.json", drained)
                if (drained.get("private_tensor_bytes") != 0
                        or drained.get("sessions") != 0 or drained.get("handles") != 0):
                    raise AssertionError("central private backing did not drain")
            rows = [json.loads((output / f"client-{i}.json").read_text()) for i in range(count)]
            all_turns = [turn for client_row in rows for turn in client_row["rows"]]
            actual_window_ns = max(row["received_ns"] for row in all_turns)-min(row["started_ns"] for row in all_turns)
            result.update(passed=True, completions=len(all_turns),
                worker_started_ns=started, model_ready_ns=model_ready,
                lifecycle_to_last_close_ms=(max(row["close_completed_ns"] for row in rows)-started)/1e6,
                lifecycle_scope="worker launch through last client close; includes imports, setup, validation, coordination and survivor checks; excludes ballast/oracle/final inspector",
                worker_and_model_onboarding_ms=(model_ready-started)/1e6,
                cohort_acquisition_ms=(cohort_finished-cohort_started)/1e6,
                measured_turn_window_ms=actual_window_ns/1e6,
                useful_turns_per_second=len(all_turns)/(actual_window_ns/1e9),
                median_ms=statistics.median(row["turn_ms"] for row in all_turns),
                max_ms=max(row["turn_ms"] for row in all_turns),
                per_client_median_ms=[row["median_ms"] for row in rows],
                all_composite_outputs_bitwise_exact=all(row["full_logits_bitwise_exact"] for row in all_turns),
                survivor_checks=len(rows),
            )
            # Stop owned worker before releasing the physical-pressure fixture.
            stop(worker)
    except BaseException as error:
        result["error"] = repr(error)
        raise
    finally:
        for process in reversed(processes):
            stop(process)
        for log in logs:
            log.close()
        result["source_unchanged"] = all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == value
                                         for name,value in manifest.items())
        result["offers"] = sum(len(path.read_text().splitlines())
                               for path in coordination.glob("offers-*.jsonl"))
        result["recorded_completions"] = sum(len(json.loads(path.read_text())["rows"])
                                              for path in coordination.glob("progress-*.json"))
        result["incomplete_offers"] = result["offers"]-result["recorded_completions"]
        result["process_returncodes"] = [process.poll() for process in processes]
        write_json(output / "RESULT.json", result)
    verify(manifest)
    return result


def campaign(output, counts, iterations, repeats, gpu_budget_mib, arms=("djinn", "central")):
    output.mkdir(parents=True, exist_ok=False)
    manifest = seal(output)
    write_json(output / "CONTRACT.json", dict(
        binding_policy=os.environ.get("DJINN_EVAL_BINDING_POLICY", "replace"),
        counts=counts, iterations=iterations, repeats=repeats, gpu_budget_mib=gpu_budget_mib,
        order="djinn-central then central-djinn", variants=VARIANTS,
        arms=list(arms), batch_heads=int(os.environ.get("DJINN_EVAL_BATCH_HEADS", "6")),
        batch_heads_by_arm={arm:batch_heads_for_arm(arm) for arm in arms},
        region_temporary_bytes=int(os.environ.get("DJINN_EVAL_REGION_TEMPORARY_BYTES", "0")),
        retained_and_wire_bytes=MAX_BYTES,
        resource_profile=dict(retained_and_wire_bytes=MAX_BYTES, worker_backing_bytes=1024**3,
                              worker_host_bytes=1024**3, host_payload_bytes=1024**3,
                              gpu_reserve_mib=64),
        lifecycle_timing="worker launch through last client close",
        workload_module=os.environ.get("DJINN_EVAL_WORKLOAD_MODULE", "OSDI_Evaluation.transformer_full.qualification_workload"),
        numerical="exploration tolerance 1e-4/1e-5; full composite logits bitwise exact",
        source_seal="prospective; every arm checked before/after", checkpoint=str(SNAPSHOT),
        scope="constructed unseen region compositions on a frozen generic worker; no broad transparency claim",
    ))
    env = dict(os.environ, PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NVIDIA_TF32_OVERRIDE="0")
    oracle = subprocess.run([PYTHON, "-B", "-m", "OSDI_Evaluation.transformer_full.qualify", "reference",
        "--output", str(output / "oracle.json")], cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    (output / "oracle.log").write_text(oracle.stdout+oracle.stderr)
    if oracle.returncode:
        raise RuntimeError("independent native oracle failed")
    results = []
    for repeat in range(repeats):
        order = tuple(arms) if repeat % 2 == 0 else tuple(reversed(arms))
        for count in counts:
            for arm in order:
                verify(manifest)
                result = cell(output / f"r{repeat}-n{count}-{arm}", arm, count, iterations,
                              output / "oracle.pt", gpu_budget_mib, manifest, repeat)
                results.append(result)
                write_json(output / "REPORT.json", dict(cells=results, source_unchanged=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    ref = modes.add_parser("reference")
    ref.add_argument("--output", required=True, type=Path)
    pub = modes.add_parser("publisher")
    cli = modes.add_parser("client")
    for sub in (pub, cli):
        sub.add_argument("--address", required=True)
        sub.add_argument("--output", required=True, type=Path)
        sub.add_argument("--coordination", required=True, type=Path)
    cli.add_argument("--arm", choices=("djinn", "central"), required=True)
    cli.add_argument("--reference", required=True, type=Path)
    cli.add_argument("--capabilities", type=Path)
    cli.add_argument("--identity", type=int, default=0)
    cli.add_argument("--participants", type=int, default=1)
    cli.add_argument("--iterations", type=int, default=16)
    cli.add_argument("--variant", required=True)
    camp = modes.add_parser("campaign")
    camp.add_argument("--output", required=True, type=Path)
    camp.add_argument("--counts", type=int, nargs="+", default=[1, 2, 4])
    camp.add_argument("--iterations", type=int, default=16)
    camp.add_argument("--repeats", type=int, default=2)
    camp.add_argument("--gpu-budget-mib", type=int, default=2048)
    camp.add_argument("--arms", choices=("djinn", "central"), nargs="+", default=["djinn", "central"])
    camp.add_argument("--batch-heads", type=int, choices=(1, 2, 3, 4, 6, 12, 144), default=6)
    camp.add_argument("--central-batch-heads", type=int, choices=(1, 2, 3, 4, 6, 12, 144))
    camp.add_argument("--region-temporary-bytes", type=int, default=0)
    camp.add_argument("--workload-module", default="OSDI_Evaluation.transformer_full.qualification_workload")
    camp.add_argument("--binding-policy", choices=POLICIES, default="replace")
    args = parser.parse_args()
    if args.mode == "reference":
        reference(args.output)
    elif args.mode == "publisher":
        publisher(args.address, args.output, args.coordination)
    elif args.mode == "client":
        client(args.arm, args.address, args.reference, args.output, args.coordination,
               args.identity, args.participants, args.iterations, args.capabilities, args.variant)
    else:
        if min(args.counts + [args.iterations, args.repeats]) <= 0:
            parser.error("cohort sizes and repetitions must be positive")
        if len(set(args.arms)) != len(args.arms):
            parser.error("arms must be unique")
        if not 0 <= args.region_temporary_bytes <= 1024**3:
            parser.error("region temporary allowance must be between 0 and 1 GiB")
        os.environ["DJINN_EVAL_BATCH_HEADS"] = str(args.batch_heads)
        os.environ["DJINN_EVAL_CENTRAL_BATCH_HEADS"] = str(
            args.batch_heads if args.central_batch_heads is None else args.central_batch_heads)
        os.environ["DJINN_EVAL_REGION_TEMPORARY_BYTES"] = str(args.region_temporary_bytes)
        os.environ["DJINN_EVAL_WORKLOAD_MODULE"] = args.workload_module
        os.environ["DJINN_EVAL_BINDING_POLICY"] = args.binding_policy
        configure_workload(args.workload_module)
        campaign(args.output.resolve(), args.counts, args.iterations, args.repeats, args.gpu_budget_mib, args.arms)


if __name__ == "__main__":
    main()
