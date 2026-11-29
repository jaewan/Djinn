"""Bounded real-worker A40 check for V1 semantic KV.

Run under the repository's resource_bounded monitor, with a fresh run directory
and no other GPU process. The CPU client creates one tiny random GPT-2 locally;
the ordinary V1 worker runs it over loopback. The optional idle duration permits
the real 60-second KV sweep to run. This is a correctness probe, not a benchmark.
"""

import hashlib
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import time

# This process is the CPU client. The subprocess receives the GPU explicitly.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from djinn.core.model_execution_serializer import ModelExecutionSerializer as Codec
from djinn.core.secure_serializer import SecureSerializer
from djinn.wire.transport.protocol import MessageType


def no_client_cuda(*_args, **_kwargs):
    raise AssertionError("CPU client attempted to initialize CUDA")


torch.cuda._lazy_init = no_client_cuda
torch.set_num_threads(1)


def recv_exact(sock, count):
    chunks = bytearray()
    while len(chunks) < count:
        part = sock.recv(count - len(chunks))
        if not part:
            raise EOFError("incomplete worker response")
        chunks.extend(part)
    return bytes(chunks)


def source_manifest():
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    names = set(filter(None, tracked))
    names.update({"tests/model_v1_public_gpu_probe.py", "tests/test_model_v1_semantic_retention.py"})
    files = {}
    for name in sorted(names):
        path = ROOT / name
        if path.is_symlink():
            data = ("symlink:" + os.readlink(path)).encode()
        elif path.is_file():
            data = path.read_bytes()
        else:
            raise RuntimeError(f"source file disappeared: {name}")
        files[name] = hashlib.sha256(data).hexdigest()
    return files


def main():
    run_dir = Path(sys.argv[1]).resolve()
    idle_seconds = float(sys.argv[2])
    assert 0 <= idle_seconds <= 75
    checkpoint = run_dir / "scratch" / "tiny-gpt2"
    checkpoint.mkdir()
    before = source_manifest()
    (run_dir / "source-before.json").write_text(json.dumps(before, sort_keys=True) + "\n")
    torch.manual_seed(481)
    model = GPT2LMHeadModel(GPT2Config(
        vocab_size=97, n_positions=96, n_ctx=96, n_embd=16, n_layer=1,
        n_head=2, attn_pdrop=0.0, embd_pdrop=0.0, resid_pdrop=0.0,
    )).eval()
    model.save_pretrained(checkpoint)
    no_cache_checkpoint = run_dir / "scratch" / "tiny-gpt2-no-cache"
    no_cache_checkpoint.mkdir()
    no_cache_config = GPT2Config.from_dict(model.config.to_dict())
    no_cache_config.use_cache = False
    no_cache_model = GPT2LMHeadModel(no_cache_config).eval()
    no_cache_model.load_state_dict(model.state_dict())
    no_cache_model.save_pretrained(no_cache_checkpoint)
    assert not torch.cuda.is_initialized()

    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]

    worker_env = dict(os.environ, PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES="0",
        DJINN_REQUEST_LIFETIME_V1="1", DJINN_DEPLOYMENT_PROFILE="model-v1",
        # This historical retention/prompt probe intentionally exercises the
        # legacy no-recovery route. Current default retry qualification is in
        # model_step_public_gpu_probe.py.
        DJINN_MODEL_STEP_REQUIRED="0",
        DJINN_SERIALIZE_GPU_EXECUTION="1", DJINN_REMOTE_TENSOR="0",
        DJINN_OFFLOOP_MODEL_LAUNCH="0", GENIE_ENABLE_QOS="false",
        GENIE_VMU_LAZY_TEXT_BACKING="true", GENIE_VMU_TEXT_CAP_GB="0.25",
        GENIE_VMU_TEXT_RATIO="0.99", GENIE_VMU_DATA_RATIO="0.005",
        GENIE_VMU_STACK_RATIO="0.005", GENIE_VMU_SESSION_ARENA_MB="1",
        DJINN_EVAL_ALLOCATOR_BUDGET_GIB="1.5",
        DJINN_EVAL_ALLOCATOR_BUDGET_PATH=str(run_dir / "allocator-budget.json"),
        DJINN_SESSION_LEASE_TIMEOUT_SECONDS="180",
        DJINN_SESSION_LEASE_MONITOR_INTERVAL_SECONDS="1",
        DJINN_REQUEST_TIMEOUT_DEFAULT_MS="15000", DJINN_REQUEST_TIMEOUT_MAX_MS="15000",
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    # Observe the actual periodic sweep without changing its result. An elapsed
    # wall-clock delay alone would not prove that the timer really ran.
    trace_path = run_dir / "kv-sweep.jsonl"
    worker_entry = run_dir / "scratch" / "worker-entry.py"
    worker_entry.write_text('''\
import asyncio, json, os, time
from djinn.server.multi_tenant.kv_session_manager import KVSessionManager
original_sweep = KVSessionManager._cleanup_idle_sessions
async def traced_sweep(self):
    before = self._sessions.get("idle")
    age = None if before is None else time.time() - before.last_access
    await original_sweep(self)
    if before is not None and age > self.idle_timeout_seconds:
        after = self._sessions.get("idle")
        lease = before._publication_lease
        record = {"age_seconds": age, "threshold_seconds": self.idle_timeout_seconds,
                  "same_record": after is before,
                  "protected_v1": bool(getattr(lease, "protected_v1", False)),
                  "resource_borrows": getattr(lease, "resource_borrows", None),
                  "lease_active": bool(getattr(lease, "is_alive", False)),
                  "epoch": getattr(lease, "epoch", None), "swapped": before.is_swapped,
                  "version": before.content_version, "resident": before.kv_cache is not None}
        with open(os.environ["DJINN_PROBE_SWEEP_TRACE"], "a") as stream:
            stream.write(json.dumps(record) + "\\n")
KVSessionManager._cleanup_idle_sessions = traced_sweep
from djinn.server.server_main import main
asyncio.run(main())
''')
    worker_env["DJINN_PROBE_SWEEP_TRACE"] = str(trace_path)
    command = [sys.executable, "-B", str(worker_entry),
        "--profile", "model-v1", "--worker-child", "--host", "127.0.0.1",
        "--port", str(port), "--gpu", "0", "--registration-dtype", "float32",
        "--registration-attention", "eager", "--log-level", "warning"]
    log_path = run_dir / "worker.log"
    process = None

    def request(opcode, body):
        with socket.create_connection(("127.0.0.1", port), timeout=15) as sock:
            sock.sendall(bytes([opcode]) + struct.pack(">Q", len(body)) + body)
            kind = recv_exact(sock, 1)[0]
            length = struct.unpack(">Q", recv_exact(sock, 8))[0]
            if length > 4 * 1024 * 1024:
                raise RuntimeError("worker response exceeded bounded fixture")
            payload = recv_exact(sock, length)
        if kind == MessageType.ERROR:
            raise RuntimeError(f"worker ingress error: {SecureSerializer.deserialize_response(payload)}")
        assert kind == opcode, (kind, opcode)
        if opcode == MessageType.EXECUTE_MODEL:
            return Codec.deserialize_execute_response(payload)
        return SecureSerializer.deserialize_response(payload)

    def execute(sid, values, mode="delta", mask=None, generate=False, phase="prefill",
                fingerprint="tiny-gpt2-v1-repair"):
        inputs = {"input_ids": torch.tensor([values], dtype=torch.long)}
        if mask is not None:
            inputs["attention_mask"] = torch.tensor([mask], dtype=torch.long)
        metadata = {"session_id": sid, "epoch": 1,
                    "session_prompt": mode, "request_timeout_ms": 15000}
        if phase is not None:
            metadata["execution_phase"] = phase
        if generate:
            metadata.update(use_generate=True, max_new_tokens=3, do_sample=False,
                            stop_on_eos=False, generation_response=True)
        payload = Codec.serialize_execute_request(fingerprint, inputs, extra_metadata=metadata)
        return request(MessageType.EXECUTE_MODEL, payload)

    def compare(actual, full, suffix_length):
        with torch.inference_mode():
            expected = model(input_ids=torch.tensor([full], dtype=torch.long)).logits
        expected = expected[:, -suffix_length:, :]
        assert tuple(actual.shape) == tuple(expected.shape), (tuple(actual.shape), tuple(expected.shape))
        maximum = float((actual - expected).abs().max().item())
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
        return maximum

    try:
        with log_path.open("w") as log:
            process = subprocess.Popen(command, cwd=ROOT, env=worker_env,
                                       stdin=subprocess.DEVNULL, stdout=log,
                                       stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 60
        while True:
            if process.poll() is not None:
                raise RuntimeError("worker exited during startup")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("worker startup timed out")
                time.sleep(0.1)

        capabilities = request(MessageType.GET_CAPABILITIES, SecureSerializer.serialize_request({}))
        assert capabilities["deployment_profile"]["semantic_kv"]["prompt_delta"] == "literal_append"
        registration = request(MessageType.REGISTER_MODEL, SecureSerializer.serialize_request({
            "fingerprint": "tiny-gpt2-v1-repair", "model_id": str(checkpoint),
            "model_class": "transformers.models.gpt2.modeling_gpt2.GPT2LMHeadModel"}))
        assert registration["status"] == "success", registration
        registration = request(MessageType.REGISTER_MODEL, SecureSerializer.serialize_request({
            "fingerprint": "tiny-gpt2-v1-no-cache", "model_id": str(no_cache_checkpoint),
            "model_class": "transformers.models.gpt2.modeling_gpt2.GPT2LMHeadModel"}))
        assert registration["status"] == "success", registration
        _, metrics, status, message = execute("no-cache", [1, 2, 3],
                                              fingerprint="tiny-gpt2-v1-no-cache")
        assert status == "error" and metrics["error_code"] == "KV_PUBLICATION_REFUSED", (status, message, metrics)
        _, metrics, status, message = execute("missing-phase", [1, 2, 3], phase=None)
        assert status == "error" and metrics["error_code"] == "SESSION_PHASE_REQUIRED", (status, message, metrics)

        history = list(range(1, 17))
        first, metrics, status, message = execute("echo", history)
        assert status == "success", (status, message, metrics)
        initial_error = compare(first, history, len(history))
        delta = history + [17]
        echoed, metrics, status, message = execute("echo", delta)
        assert status == "success" and metrics["kv_state_action"] == "already_resident", (status, message, metrics)
        echo_error = compare(echoed, history + delta, len(delta))

        initial, metrics, status, message = execute("idle", [1, 2, 3])
        assert status == "success", (status, message, metrics)
        compare(initial, [1, 2, 3], 3)
        started = time.monotonic()
        print(json.dumps({"event": "idle_started", "seconds": idle_seconds}), flush=True)
        while time.monotonic() - started < idle_seconds:
            time.sleep(min(1.0, idle_seconds - (time.monotonic() - started)))
        sweep_observations = ([json.loads(line) for line in trace_path.read_text().splitlines()]
                              if trace_path.exists() else [])
        if idle_seconds >= 72:
            assert any(row["same_record"] and row["protected_v1"] and row["resident"]
                       and row["lease_active"] and row["resource_borrows"] == 0
                       and row["epoch"] == 1 and not row["swapped"]
                       and row["version"] == 1 for row in sweep_observations), sweep_observations
        idle_result, metrics, status, message = execute("idle", [4])
        assert status == "success" and metrics["kv_state_action"] == "already_resident", (status, message, metrics)
        idle_error = compare(idle_result, [1, 2, 3, 4], 1)

        _, metrics, status, message = execute("idle", [1, 2, 3, 4, 5], "full", [0, 1, 1, 1, 1])
        assert status == "error" and metrics["error_code"] == "SESSION_CONTEXT_UNSUPPORTED", (status, message, metrics)
        after_refusal, metrics, status, message = execute("idle", [5])
        assert status == "success" and metrics["kv_state_action"] == "already_resident", (status, message, metrics)
        refusal_error = compare(after_refusal, [1, 2, 3, 4, 5], 1)

        # The last generated token has no KV yet. A tool continuation must
        # resend it exactly once, in either literal-delta or full-prompt mode.
        prompt, tool = [8, 9, 10, 11], [40, 41]
        native_context = list(prompt)
        native_generated = []
        with torch.inference_mode():
            for _ in range(3):
                token = int(model(input_ids=torch.tensor([native_context])).logits[:, -1, :].argmax(-1).item())
                native_generated.append(token)
                native_context.append(token)
        agent_errors = {}
        for mode in ("delta", "full"):
            sid = "agent-" + mode
            _, metrics, status, message = execute(sid, prompt, generate=True)
            assert status == "success", (status, message, metrics)
            generation = metrics["generation"]
            assert generation["generated_ids"] == native_generated, generation
            assert generation["pending_suffix"] == native_generated[-1:], generation
            supplied = (native_generated[-1:] + tool if mode == "delta"
                        else prompt + native_generated + tool)
            result, metrics, status, message = execute(sid, supplied, mode)
            assert status == "success" and metrics["kv_state_action"] == "already_resident", (status, message, metrics)
            agent_errors[mode] = compare(result, prompt + native_generated + tool, len(tool) + 1)

        for sid in ("echo", "idle", "agent-delta", "agent-full", "no-cache"):
            result = request(MessageType.CLOSE_SESSION,
                             SecureSerializer.serialize_request({"session_id": sid, "epoch": 1}))
            assert result["status"] == "success", result
        assert not torch.cuda.is_initialized()
        after = source_manifest()
        (run_dir / "source-after.json").write_text(json.dumps(after, sort_keys=True) + "\n")
        assert before == after, "source changed during the GPU probe"
        evidence = {"status": "passed", "idle_seconds": idle_seconds,
                    "initial_max_abs_error": initial_error, "echo_max_abs_error": echo_error,
                    "idle_max_abs_error": idle_error, "after_refusal_max_abs_error": refusal_error,
                    "agent_continuation_max_abs_error": agent_errors,
                    "no_cache_model": "refused_before_publication",
                    "missing_semantic_phase": "refused_before_admission",
                    "idle_sweep_observations": sweep_observations,
                    "cpu_client_cuda_initialized": False, "worker_pid": process.pid,
                    "worker_profile": "model-v1", "backend": "real A40 worker, loopback TCP",
                    "source_files_verified": len(before), "torch": torch.__version__}
        (run_dir / "probe-result.json").write_text(json.dumps(evidence, indent=2) + "\n")
        print(json.dumps(evidence), flush=True)
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)


if __name__ == "__main__":
    main()
