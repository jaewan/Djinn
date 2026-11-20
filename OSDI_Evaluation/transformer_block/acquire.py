"""Acquire the real GPT-2 MLP managed-region feasibility gate on one A40.

The primary campaign is local process-separated execution. It is deliberately
not the complete head-intervention workflow or a sharing/density experiment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import socket
import statistics
import subprocess
import sys
import time
import traceback


SNAPSHOT = Path(
    "/home/anna_yoon/.cache/huggingface/hub/"
    "models--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e"
)


def _atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def _tensor_digest(torch, value):
    return hashlib.sha256(value.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def prepare(path, blocks):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    import transformers
    from OSDI_Evaluation.transformer_block.program import stacked_mlp_residual

    torch.manual_seed(20260922)
    torch.set_num_threads(1)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        SNAPSHOT, local_files_only=True, torch_dtype=torch.float32,
        attn_implementation="eager",
    ).eval()
    modules = [model.transformer.h[index].mlp for index in range(blocks)]
    state = {
        f"block{index}.{name}": value.detach().cpu().contiguous()
        for index, module in enumerate(modules)
        for name, value in module.named_parameters()
    }
    x0 = torch.randn(1, 12, model.config.n_embd, dtype=torch.float32)
    x1 = x0 * 0.75 + 0.125
    state_names = tuple(
        f"block{index}.{name}"
        for index in range(blocks)
        for name in ("c_fc.weight", "c_fc.bias", "c_proj.weight", "c_proj.bias")
    )
    args = tuple(state[name] for name in state_names)
    with torch.no_grad():
        direct0, direct1 = x0, x1
        for module in modules:
            direct0 = module(direct0) + direct0
            direct1 = module(direct1) + direct1
        manual0 = stacked_mlp_residual(torch, x0, *args)
        manual1 = stacked_mlp_residual(torch, x1, *args)
    if not torch.equal(direct0, manual0) or not torch.equal(direct1, manual1):
        raise AssertionError("manual program does not exactly match pinned CPU module")
    torch.save(dict(x0=x0, x1=x1, **state), path)
    return dict(
        cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"),
        cuda_initialized=torch.cuda.is_initialized(),
        model_revision=SNAPSHOT.name,
        blocks=blocks,
        logical_state_bytes=sum(v.numel() * v.element_size() for v in state.values()),
        input_shape=list(x0.shape),
        cpu_output_digests=[_tensor_digest(torch, direct0), _tensor_digest(torch, direct1)],
    )


def native(fixture_path, output, iterations, warmup, blocks):
    import torch
    from OSDI_Evaluation.transformer_block.program import stacked_mlp_residual

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    fixture = torch.load(fixture_path, map_location="cpu", weights_only=True)
    state_names = tuple(
        f"block{index}.{name}"
        for index in range(blocks)
        for name in ("c_fc.weight", "c_fc.bias", "c_proj.weight", "c_proj.bias")
    )
    values = [fixture[name].to("cuda:0") for name in state_names]
    inputs = [fixture["x0"].to("cuda:0"), fixture["x1"].to("cuda:0")]
    latencies = []
    outputs = []
    with torch.inference_mode():
        for index in range(warmup + iterations):
            torch.cuda.synchronize()
            started = time.perf_counter_ns()
            value = stacked_mlp_residual(torch, inputs[index % 2], *values)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter_ns() - started) / 1e6
            if index >= warmup:
                latencies.append(elapsed)
                outputs.append(value.cpu())
    with torch.inference_mode():
        references = [stacked_mlp_residual(torch, value, *values).cpu() for value in inputs]
    torch.save(references, output.with_suffix(".pt"))
    result = dict(
        arm="native", count=len(latencies), median_ms=statistics.median(latencies),
        max_ms=max(latencies), cuda_initialized=torch.cuda.is_initialized(),
        output_path=str(output.with_suffix(".pt")),
        output_digests=[_tensor_digest(torch, value) for value in references],
    )
    _atomic_json(output, result)


def client(address, fixture_path, reference_path, output, iterations, warmup, blocks):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    from djinn.frontend.core.remote_tensor_plan import RemoteTensorPlan
    from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
    from OSDI_Evaluation.transformer_block.program import stacked_mlp_residual

    torch.set_num_threads(1)
    fixture = torch.load(fixture_path, map_location="cpu", weights_only=True)
    reference = torch.load(reference_path, map_location="cpu", weights_only=True)
    state_names = tuple(
        f"block{index}.{name}"
        for index in range(blocks)
        for name in ("c_fc.weight", "c_fc.bias", "c_proj.weight", "c_proj.bias")
    )
    started = time.perf_counter_ns()
    with RemoteTensorSession(address, timeout=60, expected_max_bytes=64 * 1024**2) as session:
        xs = [session.tensor(fixture["x0"]), session.tensor(fixture["x1"])]
        state = [session.tensor(fixture[name], immutable=True) for name in state_names]
        uploaded = time.perf_counter_ns()
        plan = RemoteTensorPlan.capture(
            session, lambda x, *weights: stacked_mlp_residual(torch, x, *weights),
            xs[0], *state,
        )
        plan_nodes = len(json.loads(plan._serialized)["nodes"])
        captured = time.perf_counter_ns()
        latencies = []
        invocation_latencies = []
        errors = []
        exact = []
        for index in range(warmup + iterations):
            if index == warmup:
                session.park()
            begin = time.perf_counter_ns()
            actual = plan.observe(session, xs[index % 2], *state)
            elapsed = (time.perf_counter_ns() - begin) / 1e6
            invocation_latencies.append(elapsed)
            expected = reference[index % 2]
            errors.append(float((actual - expected).abs().max().item()))
            exact.append(bool(torch.equal(actual, expected)))
            if not torch.allclose(actual, expected, rtol=1e-4, atol=1e-5):
                raise AssertionError(f"managed MLP mismatch: {errors[-1]}")
            if index >= warmup:
                latencies.append(elapsed)
        stats = session.stats()
        if stats["handles"] != 2 + len(state_names):
            raise AssertionError(f"observation leaked handles: {stats['handles']}")
        if stats["unique_tensor_bytes"] != (
            sum(fixture[name].numel() * fixture[name].element_size() for name in state_names)
            + fixture["x0"].numel() * fixture["x0"].element_size()
            + fixture["x1"].numel() * fixture["x1"].element_size()
        ):
            raise AssertionError("managed backing inventory does not match inputs")
        before_close = stats
    result = dict(
        arm="djinn", count=len(latencies), median_ms=statistics.median(latencies),
        max_ms=max(latencies), max_abs_error=max(errors), exact=all(exact),
        cold_invocation_ms=invocation_latencies[0],
        warmup_invocation_ms=invocation_latencies[:warmup],
        allclose=True, cuda_initialized=torch.cuda.is_initialized(),
        upload_ms=(uploaded - started) / 1e6,
        capture_ms=(captured - uploaded) / 1e6,
        plan_nodes=plan_nodes,
        before_close=before_close,
    )
    _atomic_json(output, result)


def inspect(address, output):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession

    with RemoteTensorSession(address, timeout=30, expected_max_bytes=64 * 1024**2) as session:
        stats = session.stats()
    if any(stats[key] != 0 for key in (
        "handles", "unique_tensor_bytes", "resident_tensor_bytes",
        "parked_tensor_bytes", "host_reserved_bytes", "shared_storages",
    )):
        raise AssertionError(f"worker did not drain managed state: {stats}")
    _atomic_json(output, dict(cuda_initialized=torch.cuda.is_initialized(), stats=stats))


def _wait_worker(process, port, log_path):
    deadline = time.monotonic() + 90
    while process.poll() is None:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"worker startup; inspect {log_path}")
            time.sleep(0.1)
    raise RuntimeError(f"worker exited; inspect {log_path}")


def campaign(output, iterations, warmup, blocks, profile, executor):
    root = Path(__file__).resolve().parents[2]
    output.mkdir(parents=True, exist_ok=False)
    source_paths = sorted((root / "djinn").rglob("*.py"))
    source_paths += sorted(Path(__file__).resolve().parent.glob("*.py"))
    source = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in source_paths}
    _atomic_json(output / "source.json", source)
    fixture = output / "fixture.pt"
    original_cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    prep = prepare(fixture, blocks)
    if original_cuda_visible is None:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = original_cuda_visible
    _atomic_json(output / "prepare.json", prep)
    executable = sys.executable
    common = [executable, "-B", "-m", "OSDI_Evaluation.transformer_block.acquire"]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               NVIDIA_TF32_OVERRIDE="0", PYTHONDONTWRITEBYTECODE="1")
    acquisitions = []

    def run(name, command, selected_env):
        if not all(hashlib.sha256((root / path).read_bytes()).hexdigest() == digest
                   for path, digest in source.items()):
            raise AssertionError("source drift during campaign")
        started = time.time()
        result = subprocess.run(command, cwd=root, env=selected_env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, timeout=180)
        (output / f"{name}.log").write_text(result.stdout)
        acquisitions.append(dict(name=name, command=command, returncode=result.returncode,
                                 started=started, elapsed_seconds=time.time() - started))
        _atomic_json(output / "acquisitions.json", acquisitions)
        if result.returncode:
            raise RuntimeError(f"{name} failed; inspect log")

    native1 = output / "native1.json"
    run("native1", common + ["native", "--fixture", str(fixture), "--output", str(native1),
        "--iterations", str(iterations), "--warmup", str(warmup),
        "--blocks", str(blocks)], env)

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    worker_env = dict(env, DJINN_REMOTE_TENSOR="1", DJINN_REQUEST_LIFETIME_V1="1",
        DJINN_SERIALIZE_GPU_EXECUTION="1", DJINN_REMOTE_TENSOR_MAX_BYTES=str(64 * 1024**2),
        DJINN_REMOTE_TENSOR_WORKER_BYTES=str(128 * 1024**2),
        DJINN_REMOTE_TENSOR_HOST_BYTES=str(128 * 1024**2),
        DJINN_HOST_PAYLOAD_LIMIT_BYTES=str(128 * 1024**2),
        DJINN_REMOTE_TENSOR_DIAGNOSTICS="1",
        GENIE_VMU_LAZY_TEXT_BACKING="true", GENIE_VMU_TEXT_CAP_GB="0.25",
        DJINN_REGION_TELEMETRY_BATCH="1",
        DJINN_REMOTE_REGION_EXECUTOR=executor,
        DJINN_OWNED_QUALIFICATION=str(output.resolve()))
    if profile:
        worker_env["DJINN_REMOTE_TENSOR_PROFILE_DIR"] = str((output / "profile").resolve())
        worker_env["DJINN_REMOTE_TENSOR_PROFILE_TAG"] = "measured"
    worker_log_path = output / "worker.log"
    worker_log = worker_log_path.open("w")
    worker = subprocess.Popen(
        [executable, "-B", "-m", "djinn.server.server_main", "--host", "127.0.0.1",
         "--port", str(port), "--gpu", "0"],
        cwd=root, env=worker_env, stdout=worker_log, stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        _wait_worker(worker, port, worker_log_path)
        hidden = dict(env, CUDA_VISIBLE_DEVICES="")
        if profile:
            hidden["DJINN_REMOTE_TENSOR_PROFILE_DIR"] = str((output / "profile").resolve())
            hidden["DJINN_REMOTE_TENSOR_PROFILE_TAG"] = "measured"
        reference = native1.with_suffix(".pt")
        for name in ("djinn1", "djinn2"):
            run(name, common + ["client", "--address", f"127.0.0.1:{port}",
                "--fixture", str(fixture), "--reference", str(reference),
                "--output", str(output / f"{name}.json"),
                "--iterations", str(iterations), "--warmup", str(warmup),
                "--blocks", str(blocks)], hidden)
        run("inspect", common + ["inspect", "--address", f"127.0.0.1:{port}",
            "--output", str(output / "inspect.json")], hidden)
    finally:
        os.killpg(worker.pid, signal.SIGTERM)
        try:
            worker.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(worker.pid, signal.SIGKILL)
            worker.wait(timeout=5)
        worker_log.close()

    native2 = output / "native2.json"
    run("native2", common + ["native", "--fixture", str(fixture), "--output", str(native2),
        "--iterations", str(iterations), "--warmup", str(warmup),
        "--blocks", str(blocks)], env)
    rows = [json.loads((output / f"{name}.json").read_text())
            for name in ("native1", "djinn1", "djinn2", "native2")]
    drained = json.loads((output / "inspect.json").read_text())["stats"]
    peak = max(row["before_close"]["gpu_reservation"]["peak_allocated_bytes"]
               for row in rows if row["arm"] == "djinn")
    report = dict(
        schema="djinn.gpt2-mlp-region/1", passed=all(row["count"] == iterations for row in rows),
        profiled=profile,
        region_executor=executor,
        scope=(f"{blocks} real GPT-2 MLP residual block(s); local process separation; "
               "no sharing claim"),
        rows=rows, prepare=prep, drained=drained,
        allocator_peak_above_drained_bytes=peak - drained["gpu_allocated_bytes"],
        source_unchanged=all(
            hashlib.sha256((root / path).read_bytes()).hexdigest() == digest
            for path, digest in source.items()),
    )
    if not report["passed"] or not report["source_unchanged"]:
        raise AssertionError("campaign integrity gate failed")
    _atomic_json(output / "REPORT.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("native", "client"):
        command = sub.add_parser(mode)
        command.add_argument("--fixture", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path)
        command.add_argument("--iterations", type=int, default=12)
        command.add_argument("--warmup", type=int, default=3)
        command.add_argument("--blocks", type=int, choices=(1, 2), default=1)
        if mode == "client":
            command.add_argument("--address", required=True)
            command.add_argument("--reference", required=True, type=Path)
    command = sub.add_parser("inspect")
    command.add_argument("--address", required=True)
    command.add_argument("--output", required=True, type=Path)
    command = sub.add_parser("campaign")
    command.add_argument("--output", required=True, type=Path)
    command.add_argument("--iterations", type=int, default=12)
    command.add_argument("--warmup", type=int, default=3)
    command.add_argument("--blocks", type=int, choices=(1, 2), default=1)
    command.add_argument("--profile", action="store_true")
    command.add_argument("--executor", choices=("off", "fx"), default="off")
    args = parser.parse_args()
    if hasattr(args, "iterations") and (args.iterations <= 0 or args.warmup < 0):
        parser.error("iterations must be positive and warmup nonnegative")
    try:
        if args.mode == "native":
            native(args.fixture, args.output, args.iterations, args.warmup, args.blocks)
        elif args.mode == "client":
            client(args.address, args.fixture, args.reference, args.output,
                   args.iterations, args.warmup, args.blocks)
        elif args.mode == "inspect":
            inspect(args.address, args.output)
        else:
            campaign(
                args.output, args.iterations, args.warmup, args.blocks,
                args.profile, args.executor,
            )
    except BaseException:
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
