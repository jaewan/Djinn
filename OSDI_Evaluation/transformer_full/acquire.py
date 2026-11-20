"""Run one complete GPT-2 forward through a single managed region on A40."""

from __future__ import annotations

import argparse
import hashlib
import json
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
MAX_BYTES = 512 * 1024**2


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def digest(torch, value):
    return hashlib.sha256(value.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def load(torch, transformers):
    model = transformers.AutoModelForCausalLM.from_pretrained(
        SNAPSHOT, local_files_only=True, torch_dtype=torch.float32,
        attn_implementation="eager",
    ).eval()
    ids = torch.tensor(
        [[2061, 3772, 290, 8950, 1816, 284, 262, 1917, 11, 3772, 2921, 257, 1492, 284]],
        dtype=torch.int64,
    )
    return model, ids


def native(output, iterations, warmup):
    import torch
    import transformers

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, ids = load(torch, transformers)
    model = model.to("cuda:0")
    samples, result = [], None
    with torch.inference_mode():
        for index in range(warmup + iterations):
            torch.cuda.synchronize()
            started = time.perf_counter_ns()
            gpu_ids = ids.to("cuda:0")
            result = model(
                input_ids=gpu_ids, attention_mask=torch.ones_like(gpu_ids),
                use_cache=False, return_dict=False,
            )[0][:, -1, :].cpu()
            torch.cuda.synchronize()
            elapsed = (time.perf_counter_ns() - started) / 1e6
            if index >= warmup:
                samples.append(elapsed)
    torch.save(result.cpu(), output.with_suffix(".pt"))
    write_json(output, dict(
        arm="native", count=len(samples), median_ms=statistics.median(samples),
        max_ms=max(samples), digest=digest(torch, result),
        cuda_initialized=torch.cuda.is_initialized(),
        endpoint="CPU input to complete last-position CPU logits",
    ))


def client(address, reference_path, output, iterations, warmup):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    import transformers
    from djinn.frontend.core.remote_tensor_plan import RemoteTensorPlan
    from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession

    torch.set_num_threads(1)
    model, ids_cpu = load(torch, transformers)
    state = {**dict(model.named_parameters()), **dict(model.named_buffers())}
    names = tuple(state)
    reference = torch.load(reference_path, map_location="cpu", weights_only=True)

    def forward(ids, *values):
        table = dict(zip(names, values))
        return torch.func.functional_call(
            model, table, (), dict(
                input_ids=ids, attention_mask=torch.ones_like(ids),
                use_cache=False, return_dict=False,
            )
        )[0][:, -1, :]

    opened = time.perf_counter_ns()
    with RemoteTensorSession(
            address, timeout=180, expected_max_bytes=MAX_BYTES) as session:
        ids = session.tensor(ids_cpu)
        remote_state = [session.tensor(value.detach().contiguous(), immutable=True)
                        for value in state.values()]
        uploaded = time.perf_counter_ns()
        plan = RemoteTensorPlan.capture(session, forward, ids, *remote_state)
        captured = time.perf_counter_ns()
        spec = json.loads(plan._serialized)
        samples, errors, exact, invocations = [], [], [], []
        for index in range(warmup + iterations):
            started = time.perf_counter_ns()
            actual = plan.observe(session, ids, *remote_state)
            elapsed = (time.perf_counter_ns() - started) / 1e6
            invocations.append(elapsed)
            error = float((actual - reference).abs().max().item())
            errors.append(error)
            exact.append(bool(torch.equal(actual, reference)))
            if not torch.allclose(actual, reference, rtol=1e-4, atol=1e-5):
                raise AssertionError(f"complete managed forward mismatch: {error}")
            if index >= warmup:
                samples.append(elapsed)
        session.park()
        restore_started = time.perf_counter_ns()
        restored = plan.observe(session, ids, *remote_state)
        restore_ms = (time.perf_counter_ns() - restore_started) / 1e6
        restore_error = float((restored - reference).abs().max().item())
        if not torch.allclose(restored, reference, rtol=1e-4, atol=1e-5):
            raise AssertionError(f"restored complete forward mismatch: {restore_error}")
        before_close = session.stats()
    write_json(output, dict(
        arm="djinn", count=len(samples), median_ms=statistics.median(samples),
        max_ms=max(samples), cold_invocation_ms=invocations[0],
        warmup_invocation_ms=invocations[:warmup],
        measured_invocation_ms=samples,
        restore_invocation_ms=restore_ms, restore_max_abs_error=restore_error,
        max_abs_error=max(errors), exact=all(exact),
        cuda_initialized=torch.cuda.is_initialized(),
        upload_ms=(uploaded - opened) / 1e6,
        capture_ms=(captured - uploaded) / 1e6,
        plan_nodes=len(spec["nodes"]), plan_inputs=len(spec["inputs"]),
        logical_state_bytes=sum(v.numel() * v.element_size() for v in state.values()),
        before_close=before_close,
    ))


def inspect(address, output):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
    with RemoteTensorSession(address, timeout=60, expected_max_bytes=MAX_BYTES) as session:
        stats = session.stats()
    keys = ("handles", "unique_tensor_bytes", "resident_tensor_bytes",
            "parked_tensor_bytes", "host_reserved_bytes", "shared_storages")
    if any(stats[key] for key in keys):
        raise AssertionError(f"worker did not drain: {stats}")
    write_json(output, dict(cuda_initialized=torch.cuda.is_initialized(), stats=stats))


def wait_worker(process, port, log):
    deadline = time.monotonic() + 120
    while process.poll() is None:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"worker startup; inspect {log}")
            time.sleep(0.1)
    raise RuntimeError(f"worker exited; inspect {log}")


def campaign(output, iterations, warmup, profile, external_guard=False):
    root = Path(__file__).resolve().parents[2]
    output.mkdir(parents=True, exist_ok=False)
    sources = sorted((root / "djinn").rglob("*.py"))
    sources += sorted(Path(__file__).resolve().parent.glob("*.py"))
    manifest = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sources}
    write_json(output / "source.json", manifest)
    executable = sys.executable
    common = [executable, "-B", "-m", "OSDI_Evaluation.transformer_full.acquire"]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               NVIDIA_TF32_OVERRIDE="0", PYTHONDONTWRITEBYTECODE="1")

    def run(name, command, selected_env, timeout=600):
        if not all(hashlib.sha256((root / path).read_bytes()).hexdigest() == value
                   for path, value in manifest.items()):
            raise AssertionError("source drift during acquisition")
        result = subprocess.run(
            command, cwd=root, env=selected_env, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout,
        )
        (output / f"{name}.log").write_text(result.stdout)
        if result.returncode:
            raise RuntimeError(f"{name} failed; inspect log")

    native_path = output / "native.json"
    run("native", common + ["native", "--output", str(native_path),
        "--iterations", str(iterations), "--warmup", str(warmup)], env)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    worker_env = dict(
        env, DJINN_REMOTE_TENSOR="1", DJINN_REQUEST_LIFETIME_V1="1",
        DJINN_DEPLOYMENT_PROFILE="managed-tensor-v1",
        DJINN_SERIALIZE_GPU_EXECUTION="1",
        DJINN_REMOTE_TENSOR_MAX_BYTES=str(MAX_BYTES),
        DJINN_REMOTE_TENSOR_WORKER_BYTES=str(1024**3),
        DJINN_REMOTE_TENSOR_HOST_BYTES=str(2 * 1024**3),
        DJINN_HOST_PAYLOAD_LIMIT_BYTES=str(2 * 1024**3),
        DJINN_REMOTE_REGION_EXECUTOR="fx",
        DJINN_REMOTE_TENSOR_DIAGNOSTICS="1",
        GENIE_VMU_LAZY_TEXT_BACKING="true", GENIE_VMU_TEXT_CAP_GB="0.25",
        DJINN_OWNED_QUALIFICATION=str(output.resolve()),
    )
    if profile:
        worker_env["DJINN_REMOTE_TENSOR_PROFILE_DIR"] = str(
            (output / "profile").resolve()
        )
        worker_env["DJINN_REMOTE_TENSOR_PROFILE_TAG"] = "measured"
    worker_log_path = output / "worker.log"
    worker_log = worker_log_path.open("w")
    worker = subprocess.Popen(
        [executable, "-B", "-m", "djinn.server.server_main", "--host", "127.0.0.1",
         "--port", str(port), "--gpu", "0"], cwd=root, env=worker_env,
        stdout=worker_log, stderr=subprocess.STDOUT, start_new_session=not external_guard,
    )
    try:
        wait_worker(worker, port, worker_log_path)
        hidden = dict(env, CUDA_VISIBLE_DEVICES="")
        if profile:
            hidden["DJINN_REMOTE_TENSOR_PROFILE_DIR"] = str(
                (output / "profile").resolve()
            )
            hidden["DJINN_REMOTE_TENSOR_PROFILE_TAG"] = "measured"
        run("client", common + ["client", "--address", f"127.0.0.1:{port}",
            "--reference", str(native_path.with_suffix(".pt")),
            "--output", str(output / "client.json"),
            "--iterations", str(iterations), "--warmup", str(warmup)], hidden)
        run("inspect", common + ["inspect", "--address", f"127.0.0.1:{port}",
            "--output", str(output / "inspect.json")], hidden)
    finally:
        if external_guard:
            worker.terminate()
        else:
            os.killpg(worker.pid, signal.SIGTERM)
        try:
            worker.wait(timeout=20)
        except subprocess.TimeoutExpired:
            if external_guard:
                worker.kill()
            else:
                os.killpg(worker.pid, signal.SIGKILL)
            worker.wait(timeout=5)
        worker_log.close()
    native_result = json.loads(native_path.read_text())
    client_result = json.loads((output / "client.json").read_text())
    drained = json.loads((output / "inspect.json").read_text())["stats"]
    report = dict(
        schema="djinn.complete-gpt2-region/1", passed=(
            client_result["count"] == iterations and client_result["exact"]
            and not client_result["cuda_initialized"]
        ), native=native_result, djinn=client_result, drained=drained,
        source_unchanged=all(
            hashlib.sha256((root / path).read_bytes()).hexdigest() == value
            for path, value in manifest.items()
        ),
        scope="one complete local GPT-2 forward; no intervention or sharing claim",
        profiled=profile,
    )
    if not report["passed"] or not report["source_unchanged"]:
        raise AssertionError("complete-forward acquisition failed")
    write_json(output / "REPORT.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("native", "client"):
        command = sub.add_parser(mode)
        command.add_argument("--output", required=True, type=Path)
        command.add_argument("--iterations", type=int, default=4)
        command.add_argument("--warmup", type=int, default=2)
        if mode == "client":
            command.add_argument("--address", required=True)
            command.add_argument("--reference", required=True, type=Path)
    command = sub.add_parser("inspect")
    command.add_argument("--address", required=True)
    command.add_argument("--output", required=True, type=Path)
    command = sub.add_parser("campaign")
    command.add_argument("--output", required=True, type=Path)
    command.add_argument("--iterations", type=int, default=4)
    command.add_argument("--warmup", type=int, default=2)
    command.add_argument("--profile", action="store_true")
    command.add_argument("--external-guard", action="store_true",
                         help="Keep the worker inside the caller's guarded process group")
    args = parser.parse_args()
    try:
        if args.mode == "native":
            native(args.output, args.iterations, args.warmup)
        elif args.mode == "client":
            client(args.address, args.reference, args.output,
                   args.iterations, args.warmup)
        elif args.mode == "inspect":
            inspect(args.address, args.output)
        else:
            campaign(args.output, args.iterations, args.warmup, args.profile,
                     args.external_guard)
    except BaseException:
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
