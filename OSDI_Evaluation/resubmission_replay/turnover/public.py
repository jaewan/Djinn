"""One bounded public A -> B -> A acquisition. GPU runs require explicit opt-in.

Run under the existing resubmission_pilot/run_guarded.py GPU lock/census wrapper.
The trusted stats command never executes a model or changes its lifecycle.
An explicit terminal stop command shuts down the worker after acquisition.
All model operations use the normal public REGISTER_MODEL / EXECUTE_MODEL wire.
"""
import argparse
import asyncio
import json
from multiprocessing.connection import Client, Listener
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import traceback

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "OSDI_Evaluation/resubmission_continuation"))
from evidence import digest, seal, snapshot, verify, write_json
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))
from contract import MODELS, SCHEMA, protocol, reduce_capture

AUTH = b"r9aa-local-observer-not-a-security-boundary"
PORTS = {"control": 15990, "data": 15991, "client_control": 15992,
         "client_data": 15993, "observer": 15994}


def _frozen(out):
    return json.loads((out / "protocol.json").read_text())


def capture_source_boundary(out):
    """Check the live sources ONCE at acquisition end, then persist the vector."""
    entries = json.loads((out / "source_manifest.json").read_text())["files"]
    rows = [{"file": e["file"], "original": e["original"],
             "live_sha256": digest(Path(e["original"])) if Path(e["original"]).is_file() else None}
            for e in entries]
    write_json(out / "source_boundary.json", {"schema": "r9aa-source-boundary/1", "files": rows})


def source_boundary_valid(out):
    """Historical reduction must not depend on the current worktree or plan."""
    manifest = json.loads((out / "source_manifest.json").read_text())["files"]
    boundary = json.loads((out / "source_boundary.json").read_text())
    rows = boundary["files"]
    if boundary["schema"] != "r9aa-source-boundary/1" or not rows or len(rows) != len(manifest):
        return False
    if len({e["file"] for e in manifest}) != len(manifest):
        return False
    return all(e["file"] == b["file"] and e["original"] == b["original"]
        and e["sha256"] == b["live_sha256"]
        and (out / e["file"]).resolve().is_relative_to(out.resolve())
        and (out / e["file"]).is_file() and digest(out / e["file"]) == e["sha256"]
        for e, b in zip(manifest, rows))


def decode_stale_response(kind, payload, out):
    """Preserve the full decoded response and normalize only typed wire codes."""
    import torch
    from djinn.core.secure_serializer import SecureSerializer
    from djinn.core.model_execution_serializer import ModelExecutionSerializer
    from djinn.wire.transport.protocol import MessageType
    if kind == MessageType.ERROR:
        response = SecureSerializer.deserialize_response(payload)
        return response, {"message_type": int(kind), "response": response}
    value, metrics, status, message = ModelExecutionSerializer.deserialize_execute_response(payload)
    decoded = {"message_type": int(kind), "status": status, "metrics": metrics, "message": message,
               "result": value if not torch.is_tensor(value) else "unexpected_stale_tensor.pt"}
    if torch.is_tensor(value):
        torch.save(value, out / decoded["result"])
    return {"status": status, "code": metrics.get("error_code"), "message": message}, decoded


def native(out):
    """Independent HF full forward: no Djinn imports, no Djinn decode helper."""
    import gc
    import torch
    import transformers
    frozen = _frozen(out)
    torch.set_num_threads(1)
    report = {"models": {}, "input_ids": frozen["input_ids"], "dtype": "float16",
              "attention": "eager", "outputs": {}, "repeats": {},
              "torch": torch.__version__, "transformers": transformers.__version__,
              "device": torch.cuda.get_device_name(), "parameter_geometry": {}}
    ids = torch.tensor([frozen["input_ids"]], device="cuda:0")
    for key, identity in frozen["models"].items():
        model = transformers.AutoModelForCausalLM.from_pretrained(identity["name"],
            revision=identity["revision"], torch_dtype=torch.float16,
            attn_implementation="eager", local_files_only=True).eval().to("cuda:0")
        report["models"][key] = {"name": model.config._name_or_path,
                                  "revision": getattr(model.config, "_commit_hash", None)}
        tensors = list(model.state_dict().values())
        report["parameter_geometry"][key] = {
            "state_dict_logical_bytes": sum(t.numel() * t.element_size() for t in tensors),
            "unique_parameter_bytes": sum(t.numel() * t.element_size() for t in model.parameters()),
            "dtype": str(next(model.parameters()).dtype),
        }
        for repeat, field in ((0, "outputs"), (1, "repeats")):
            with torch.inference_mode():
                value = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                              position_ids=torch.arange(ids.shape[1], device=ids.device).unsqueeze(0),
                              use_cache=False, return_dict=True).logits.detach().cpu()
            path = f"native_{key}_{repeat}.pt"
            torch.save(value, out / path)
            report[field][key] = path
        del value, model, tensors
        gc.collect()
        torch.cuda.empty_cache()
    write_json(out / "native.json", report)


async def worker(out):
    import torch
    import transformers
    from djinn.server.server import DjinnServer, ServerConfig
    from djinn.server.hybrid_executor import HybridExecutor
    from djinn.server.model_cache_v23 import get_model_cache_v23
    from djinn.server import ring_buffer_model_cache as ring_module
    from djinn.server.persistent_state_store import get_persistent_state_store
    from djinn.server.gpu_serialization import gpu_execution_guard
    from djinn.server.semantic_idle_detector import get_activity_tracker
    torch.set_num_threads(1)
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    known_models, loads, copies, d2h_copies, forwards = {}, [], [], [], []
    start_ticks = int(Path("/proc/self/stat").read_text().split()[21])
    original_execute = HybridExecutor.execute_with_lazy_outputs
    original_load = DjinnServer._load_registration_model_sync
    original_copy, original_to = torch.Tensor.copy_, torch.Tensor.to

    def ring():
        entry = ring_module._SHARED_RING.get(0)
        return None if entry is None else entry[0]

    def in_ring(tensor):
        value = ring()
        return (value is not None and torch.is_tensor(tensor) and tensor.device.type == "cuda"
                and tensor.untyped_storage()._cdata == value.buffer.untyped_storage()._cdata)

    def copied(target, source, *args, **kwargs):
        relevant = in_ring(target) and torch.is_tensor(source) and source.device.type == "cpu"
        returning = in_ring(source) and torch.is_tensor(target) and target.device.type == "cpu"
        result = original_copy(target, source, *args, **kwargs)
        if relevant:
            copies.append({"bytes": source.numel() * source.element_size(),
                "offset": target.data_ptr() - ring().buffer.data_ptr(), "monotonic_ns": time.monotonic_ns()})
        if returning:
            d2h_copies.append({"bytes": source.numel() * source.element_size(),
                "offset": source.data_ptr() - ring().buffer.data_ptr(), "monotonic_ns": time.monotonic_ns()})
        return result

    def moved(source, *args, **kwargs):
        relevant = in_ring(source)
        result = original_to(source, *args, **kwargs)
        if relevant and result.device.type == "cpu":
            d2h_copies.append({"bytes": source.numel() * source.element_size(),
                "offset": source.data_ptr() - ring().buffer.data_ptr(), "monotonic_ns": time.monotonic_ns()})
        return result

    def loaded(self, model_id, revision=None, hf_access_token=None):
        model = original_load(self, model_id, revision, hf_access_token)
        loads.append({"name": model.config._name_or_path,
                      "revision": getattr(model.config, "_commit_hash", None),
                      "instance": id(model), "monotonic_ns": time.monotonic_ns()})
        return model

    async def executed(self, model, inputs, *args, **kwargs):
        event = {"model": model.config._name_or_path, "instance": id(model),
                 "owner": kwargs.get("session_id"), "start_ns": time.monotonic_ns(),
                 "continuation": inputs.get("_continuation")}
        forwards.append(event)
        try:
            result = await original_execute(self, model, inputs, *args, **kwargs)
            event["success"] = True
            return result
        except BaseException as exc:
            event.update(success=False, error=repr(exc))
            raise
        finally:
            event["end_ns"] = time.monotonic_ns()

    HybridExecutor.execute_with_lazy_outputs = executed
    DjinnServer._load_registration_model_sync = loaded
    torch.Tensor.copy_, torch.Tensor.to = copied, moved
    server = DjinnServer(ServerConfig(node_id="r9aa-turnover", control_port=PORTS["control"],
        data_port=PORTS["data"], registration_attention_implementation="eager", registration_dtype="float16"))
    await server.start()
    tracker = get_activity_tracker()
    tracker.stop()
    tracker.enabled = False

    async def observe(command):
        if command == "stop":
            stop.set()
            return {"stopped": True}
        if command != "stats":
            raise ValueError("observer only permits stats and stop")
        async with gpu_execution_guard(phase="r9aa_observation"):
            torch.cuda.synchronize()
            cache = get_model_cache_v23()
            with cache.lock:
                known_models.update(cache.models)
                active = sorted(cache.models)
            slab = ring()
            row = {"worker_pid": os.getpid(), "worker_start_ticks": start_ticks,
                "forward_count": len(forwards), "loads": list(loads),
                "copy_count": len(copies), "h2d_ring_bytes": sum(c["bytes"] for c in copies),
                "d2h_ring_bytes": sum(c["bytes"] for c in d2h_copies), "d2h_copy_count": len(d2h_copies),
                "ring_storage": None if slab is None else slab.buffer.untyped_storage()._cdata,
                "ring_capacity_bytes": None if slab is None else slab.capacity_bytes,
                "cached_fingerprints": active, "registrations": {}, "models": {},
                "cuda_allocated_bytes": torch.cuda.memory_allocated(),
                "cuda_reserved_bytes": torch.cuda.memory_reserved()}
            if slab is not None:
                for fingerprint, registration in slab.registrations.items():
                    row["registrations"][fingerprint] = {
                        "aligned_footprint_bytes": registration.buffer_end_offset - registration.buffer_start_offset,
                        "registration_reported_total_bytes": registration.total_bytes,
                        "allocation_payload_bytes": sum(a.size_bytes for a in registration.layer_allocations.values()),
                        "allocation_intervals": sorted([[a.offset, a.offset + a.size_bytes]
                            for a in registration.layer_allocations.values() if a.is_resident]),
                        "streaming_slot_count": len(registration.streaming_slots),
                        "resident_bytes": registration.resident_bytes,
                        "streamed_bytes": registration.streamed_bytes,
                        "allocation_start": registration.buffer_start_offset,
                        "allocation_end": registration.buffer_end_offset,
                        "allocation_count": len(registration.layer_allocations),
                    }
            for fingerprint, model in known_models.items():
                # Held diagnostic references survive retirement on purpose.
                parameters = []
                for name, value in model.named_parameters(remove_duplicate=False):
                    parameters.append({"name": name, "bytes": value.numel() * value.element_size(),
                        "shape": list(value.shape), "dtype": str(value.dtype), "device": str(value.device),
                        "storage": value.untyped_storage()._cdata, "pointer": value.data_ptr(),
                        "ring_bound": in_ring(value), "pinned": bool(value.is_pinned())})
                modules = dict(model.named_modules())
                buffers = []
                for name, value in model.named_buffers(remove_duplicate=False):
                    parent, _, leaf = name.rpartition(".")
                    persistent = leaf not in modules[parent]._non_persistent_buffers_set
                    buffers.append({"name": name, "bytes": value.numel() * value.element_size(),
                        "shape": list(value.shape), "dtype": str(value.dtype), "device": str(value.device),
                        "storage": value.untyped_storage()._cdata, "pointer": value.data_ptr(),
                        "ring_bound": in_ring(value), "persistent": persistent,
                        "pinned": bool(value.is_pinned()),
                        "classification": "persistent_state_dict" if persistent else "auxiliary_nonpersistent"})
                row["models"][fingerprint] = {"name": model.config._name_or_path,
                    "revision": getattr(model.config, "_commit_hash", None), "instance": id(model),
                    "dtype": str(next(model.parameters()).dtype), "attention": model.config._attn_implementation,
                    "parameters": parameters, "buffers": buffers,
                    "logical_parameter_bytes": sum(p["bytes"] for p in parameters),
                    "unique_parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
                    "host_parameter_storage_bytes": sum({p.untyped_storage()._cdata: p.untyped_storage().nbytes()
                        for p in model.parameters() if p.device.type == "cpu"}.values()),
                    "retired_marker": bool(getattr(model, "_djinn_ring_retired", False))}
            store = get_persistent_state_store()
            with store._lock:
                row["live_state_entries"] = len(store._entries)
            return row

    def diagnostics():
        with Listener(("127.0.0.1", PORTS["observer"]), authkey=AUTH) as listener:
            write_json(out / "ready.json", {"pid": os.getpid(), "start_ticks": start_ticks,
                "device": torch.cuda.get_device_name(), "torch": torch.__version__,
                "transformers": transformers.__version__, "automatic_idle_detection": tracker.enabled})
            with listener.accept() as connection:
                while True:
                    try:
                        command = connection.recv()
                    except EOFError:
                        loop.call_soon_threadsafe(stop.set)
                        break
                    try:
                        value = asyncio.run_coroutine_threadsafe(observe(command), loop).result(timeout=120)
                        connection.send({"ok": True, "result": value})
                    except BaseException as exc:
                        connection.send({"ok": False, "error": repr(exc)})
                    if command == "stop":
                        break

    threading.Thread(target=diagnostics, daemon=True).start()
    try:
        await stop.wait()
    finally:
        write_json(out / "worker_trace.json", {"copies": copies, "d2h_copies": d2h_copies, "forwards": forwards, "loads": loads})
        try:
            await server.stop()
        finally:
            HybridExecutor.execute_with_lazy_outputs = original_execute
            DjinnServer._load_registration_model_sync = original_load
            torch.Tensor.copy_, torch.Tensor.to = original_copy, original_to


async def client(out):
    import torch
    import transformers
    import djinn
    from djinn.core.enhanced_model_manager import get_model_manager
    from djinn.core.secure_serializer import SecureSerializer
    from djinn.core.model_execution_serializer import ModelExecutionSerializer
    from djinn.wire.transport.protocol import MessageType
    frozen = _frozen(out)
    if torch.cuda.device_count() != 0 or torch.cuda.is_initialized():
        raise RuntimeError("client must be GPU-free")
    initialization = await djinn.init_async(server_address=f"127.0.0.1:{PORTS['data']}",
                                           auto_connect=True, intercept_huggingface=True)
    if initialization.get("status") != "success":
        raise RuntimeError("client initialization failed: " + repr(initialization))
    manager = get_model_manager()
    coordinator = manager.coordinator
    ghosts = {key: transformers.AutoModelForCausalLM.from_pretrained(identity["name"],
        revision=identity["revision"]) for key, identity in frozen["models"].items()}
    fingerprints = {}
    ids = torch.tensor([frozen["input_ids"]])
    inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids),
              "position_ids": torch.arange(ids.shape[1]).unsqueeze(0)}
    report = {"schema": SCHEMA, "completed": False, "executions": [], "registrations": [],
              "switches": [], "controls": {}, "client_visible_gpus": torch.cuda.device_count(),
              "client_cuda_initialized": torch.cuda.is_initialized()}
    connection = Client(("127.0.0.1", PORTS["observer"]), authkey=AUTH)

    def observe(command="stats"):
        connection.send(command)
        response = connection.recv()
        if not response["ok"]:
            raise RuntimeError(response["error"])
        return response["result"]

    def progress(value):
        with (out / "events.jsonl").open("a") as log:
            log.write(json.dumps(value, allow_nan=False) + "\n")
        print(json.dumps({"event": value.get("label", value.get("model", "control"))}), flush=True)

    async def lifecycle(key, action):
        request = {"model_cache_action": action, "fingerprint": fingerprints[key]}
        message, payload = await coordinator._send_tcp_request(coordinator._address_for(None),
            MessageType.REGISTER_MODEL, SecureSerializer.serialize_request(request))
        response = SecureSerializer.deserialize_response(payload)
        response["_wire_message_type"] = int(message)
        return response

    async def register(key):
        row = {"model": key, "before": observe()}
        start = time.monotonic_ns()
        fingerprints[key] = await manager.register_model(ghosts[key])
        row.update(interval={"start_ns": start, "end_ns": time.monotonic_ns()},
                   fingerprint=fingerprints[key], after=observe())
        report["registrations"].append(row)
        progress(row)

    async def execute(key, label, *, capture=False):
        owner = "r9aa-" + label
        row = {"label": label, "model": key, "fingerprint": fingerprints[key], "before": observe()}
        start = time.monotonic_ns()
        result, metrics = await manager.execute_model(ghosts[key], inputs, hints={"session_id": owner,
            "execution_phase": "generic", "continuation": {"schema": "recipient-continuation/1",
                "op": "capture" if capture else "forward", **({"cut": 0, "role": "recipient"} if capture else {})}},
            return_metrics=True)
        row.update(interval={"start_ns": start, "end_ns": time.monotonic_ns()}, metrics=metrics, after=observe())
        if not torch.is_tensor(result):
            raise TypeError("expected full public logits")
        row["output"] = f"public_{label}.pt"
        torch.save(result.detach().cpu(), out / row["output"])
        if not capture:
            row["close"] = await djinn.close_session_async(owner)
            report["executions"].append(row)
            progress(row)
        return row, owner

    async def switch(key, label, action):
        row = {"label": label, "action": action, "fingerprint": fingerprints[key], "before": observe()}
        start = time.monotonic_ns()
        row["response"] = await lifecycle(key, action)
        row.update(interval={"start_ns": start, "end_ns": time.monotonic_ns()}, after=observe())
        report["switches"].append(row)
        progress(row)
        if row["response"].get("status") != "success":
            raise RuntimeError("public turnover refused: " + repr(row["response"]))

    try:
        report["initial"] = observe()
        await register("A")
        await execute("A", "A1")
        capture, live_owner = await execute("A", "live-capture", capture=True)
        live = {"fingerprint": fingerprints["A"], "capture": capture, "before": observe()}
        start = time.monotonic_ns()
        live["response"] = await lifecycle("A", "retire")
        live.update(interval={"start_ns": start, "end_ns": time.monotonic_ns()}, after=observe())
        live["close"] = await djinn.close_session_async(live_owner)
        report["controls"]["live_state"] = live
        progress(live)
        if live["response"].get("code") != "RING_TURNOVER_BUSY":
            raise RuntimeError("live-state negative control did not refuse with RING_TURNOVER_BUSY")
        await switch("A", "retire_A1", "retire")
        stale = {"fingerprint": fingerprints["A"], "before": observe()}
        start = time.monotonic_ns()
        # Keep the complete typed error before the normal convenience method
        # turns it into an exception string. This is the real execution wire.
        request = ModelExecutionSerializer.serialize_execute_request(
            fingerprints["A"], inputs, extra_metadata={"session_id": "r9aa-stale"})
        kind, payload = await coordinator._send_tcp_request(coordinator._address_for(None),
            MessageType.EXECUTE_MODEL, request)
        stale["response"], stale["decoded_wire_response"] = decode_stale_response(kind, payload, out)
        stale.update(interval={"start_ns": start, "end_ns": time.monotonic_ns()}, after=observe())
        stale["close"] = await djinn.close_session_async("r9aa-stale")
        report["controls"]["stale_model"] = stale
        progress(stale)
        if stale["response"].get("code") != "RING_MODEL_RETIRED":
            raise RuntimeError("stale-model negative control did not refuse with RING_MODEL_RETIRED")
        await register("B")
        await execute("B", "B")
        await switch("B", "retire_B", "retire")
        await switch("A", "reactivate_A", "reactivate")
        await execute("A", "A2")
        await switch("A", "retire_A2", "retire")
        report["final"] = observe()
        report["completed"] = True
    except BaseException as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc())
    finally:
        report["client_cuda_initialized"] = torch.cuda.is_initialized()
        write_json(out / "result.json", report)
        try:
            observe("stop")
        finally:
            connection.close()
    return 0 if report["completed"] else 2


def reduce(out):
    import torch
    report = json.loads((out / "result.json").read_text())
    trace = json.loads((out / "worker_trace.json").read_text())
    report["copies"] = trace["copies"]
    report["d2h_copies"] = trace["d2h_copies"]
    report["source_unchanged"] = source_boundary_valid(out)
    native_report = json.loads((out / "native.json").read_text())
    return reduce_capture(report, native_report, _frozen(out),
        lambda name: torch.load(out / name, map_location="cpu", weights_only=True))


def run(out):
    for port in PORTS.values():
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", port))
    paths = list(HERE.glob("*.py")) + list(HERE.glob("*.md")) + list((REPO / "djinn").rglob("*.py"))
    snapshot(out, extra=paths)
    write_json(out / "protocol.json", protocol())
    common = ["--out", str(out)]
    env = dict(os.environ, PYTHONPATH=str(REPO), GENIE_CONTROL_PORT=str(PORTS["control"]),
               GENIE_DATA_PORT=str(PORTS["data"]), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
    env.update(protocol()["worker_environment"])
    code = 2
    child = None
    exits = {}
    try:
        with (out / "native.log").open("x") as log:
            ref = subprocess.run([sys.executable, __file__, "native"] + common, env=env,
                                 stdout=log, stderr=subprocess.STDOUT, timeout=300)
        exits["native"] = ref.returncode
        if ref.returncode:
            raise RuntimeError("independent native reference failed")
        with (out / "worker.log").open("x") as log:
            child = subprocess.Popen([sys.executable, __file__, "worker"] + common, env=env,
                                     stdout=log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 180
            while not (out / "ready.json").exists():
                if child.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("worker startup failed")
                time.sleep(.1)
            with (out / "client.log").open("x") as client_log:
                acquired = subprocess.run([sys.executable, __file__, "client"] + common,
                    env=dict(env, CUDA_VISIBLE_DEVICES="", GENIE_CONTROL_PORT=str(PORTS["client_control"]),
                             GENIE_DATA_PORT=str(PORTS["client_data"])),
                    stdout=client_log, stderr=subprocess.STDOUT, timeout=600)
            exits["client"] = acquired.returncode
            child.wait(timeout=60)
            exits["worker"] = child.returncode
        if acquired.returncode == 0 and child.returncode == 0:
            capture_source_boundary(out)
            result = reduce(out)
            write_json(out / "reduction.json", result)
            code = 0 if result["qualified"] else 2
    except BaseException as exc:
        write_json(out / "run_failure.json", {"error": repr(exc), "traceback": traceback.format_exc()})
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=10)
        exits["code"] = code
        write_json(out / "exit.json", exits)
        if not (out / "source_boundary.json").exists():
            capture_source_boundary(out)
        seal(out)
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("run", "native", "worker", "client", "reduce", "dry-run"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--i-have-gpu-approval", action="store_true")
    args = parser.parse_args()
    if args.role == "dry-run":
        print(json.dumps({"protocol": protocol(), "ports": PORTS, "out": str(args.out),
                          "gpu_executed": False, "runtime_api_qualified": False}, indent=2))
        return 0
    if args.role == "reduce":
        verify(args.out)
        result = reduce(args.out)
        print(json.dumps(result, indent=2))
        return 0 if result["qualified"] else 2
    if args.role == "run":
        if not args.i_have_gpu_approval:
            raise RuntimeError("GPU acquisition requires --i-have-gpu-approval and the run_guarded.py wrapper")
        return run(args.out)
    if args.role == "native":
        native(args.out)
        return 0
    if args.role == "worker":
        asyncio.run(worker(args.out))
        return 0
    return asyncio.run(client(args.out))


if __name__ == "__main__":
    raise SystemExit(main())
