"""Bounded, instrumented public three-model switching qualification.

This arm uses the real GPU-free ghost client and ordinary model wire path.
It never calls the legacy ModelSwitchCoordinator. The local observer reports
metadata only; it holds no model/tensor references across observations. A run
requires the existing external exclusive GPU guard and explicit approval.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from multiprocessing.connection import Client, Listener
import os
from pathlib import Path
import resource
import socket
import subprocess
import sys
import threading
import time
import traceback

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
from OSDI_Evaluation.resubmission_continuation.evidence import digest, snapshot, seal, write_json
from OSDI_Evaluation.resubmission_replay.switching_compare.contract import load_protocol

AUTH = b"r9ab-local-observer-not-a-security-boundary"
PORTS = {"control": 15990, "data": 15991, "client_control": 15992,
         "client_data": 15993, "observer": 15994}


def frozen_protocol(out):
    return load_protocol(Path(out) / "protocol.json")


def capture_source_boundary(out):
    """Preserve the established boundary schema without importing a bare contract."""
    entries = json.loads((out / "source_manifest.json").read_text())["files"]
    rows = [{"file": item["file"], "original": item["original"],
        "live_sha256": digest(Path(item["original"])) if Path(item["original"]).is_file() else None}
        for item in entries]
    write_json(out / "source_boundary.json", {"schema": "r9aa-source-boundary/1", "files": rows})


def input_ids_for(frozen, key):
    identity = frozen["models"][key]
    return identity.get("input_ids", frozen.get("input_ids"))


def generation_hints(frozen, owner):
    """Do not send masks/positions: the qualified production loop rejects them."""
    return {"use_generate": True, "max_new_tokens": frozen["generated_tokens"],
            "do_sample": False, "stop_on_eos": False, "generation_response": True,
            "session_id": owner, "execution_phase": "llm_prefill"}


def fitting_offset(registrations, size, capacity):
    """First-fit over OBSERVED registration ranges; not declared policy rows."""
    if type(size) is not int or not 0 < size <= capacity:
        raise ValueError("invalid measured footprint")
    cursor = 0
    for left, right in sorted((r["allocation_start"], r["allocation_end"])
                              for r in registrations.values()):
        if type(left) is not int or type(right) is not int or not 0 <= left < right <= capacity:
            raise ValueError("invalid observed registration interval")
        if left < cursor:
            raise ValueError("overlapping observed registrations")
        if cursor + size <= left:
            return cursor
        cursor = (right + 15) // 16 * 16
    return cursor if cursor + size <= capacity else None


def choose_victim(registrations, last_use, fingerprints, bytes_needed):
    """Reuse only the existing selection policy, never its old swap machinery."""
    from djinn.interfaces.model_eviction_policy import ModelEvictionCandidate
    from djinn.policies.model_lru import ModelLRUPolicy
    reverse = {value: key for key, value in fingerprints.items()}
    candidates = [ModelEvictionCandidate(model_id=fp, last_access=last_use[reverse[fp]],
        size_bytes=row["allocation_end"] - row["allocation_start"], is_active=False)
        for fp, row in registrations.items()]
    selected = ModelLRUPolicy().select_victim(candidates, bytes_needed)
    if selected is None:
        raise RuntimeError("no quiescent LRU victim")
    return reverse[selected]


def process_memory():
    fields = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(("VmRSS:", "VmHWM:", "VmLck:")):
            name, value, unit = line.split()
            if unit != "kB":
                raise ValueError("unexpected Linux process memory unit")
            fields[name.rstrip(":")] = int(value) * 1024
    return {"rss_bytes": fields["VmRSS"], "peak_rss_bytes": fields["VmHWM"],
            "vm_lck_bytes": fields["VmLck"],
            "rusage_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            "all_process_cuda_pinned_bytes": None,
            "pinned_caveat": "VmLck is not a complete CUDA-pinned allocation inventory"}


def _tensor_key(tensor):
    return (str(tensor.device), tensor.untyped_storage()._cdata,
            tensor.data_ptr(), tensor.numel() * tensor.element_size())


def _encode_complete(value, out, stem, tensors=None):
    """Preserve EVERY decoded response field, storing tensors separately."""
    import torch
    tensors = [] if tensors is None else tensors
    if torch.is_tensor(value):
        path = f"{stem}_{len(tensors)}.pt"
        torch.save(value.detach().cpu(), Path(out) / path)
        tensors.append(path)
        return {"tensor_file": path, "shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, dict):
        return {str(k): _encode_complete(v, out, stem, tensors) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode_complete(v, out, stem, tensors) for v in value]
    if value is None or type(value) in (str, int, float, bool):
        return value
    raise TypeError(f"cannot preserve decoded response type {type(value).__name__}")


async def worker(out):
    import torch
    import transformers
    from djinn.server.server import DjinnServer, ServerConfig
    from djinn.server.hybrid_executor import HybridExecutor
    from djinn.server.model_cache_v23 import get_model_cache_v23, ModelCacheV23
    from djinn.server import ring_buffer_model_cache as ring_module
    from djinn.server.persistent_state_store import peek_persistent_state_store
    from djinn.server.gpu_serialization import gpu_execution_guard
    from djinn.server.semantic_idle_detector import get_activity_tracker
    from djinn.server.session_manager import get_session_manager
    from djinn.server.multi_tenant import kv_session_manager

    torch.set_num_threads(1)
    loop, stop = asyncio.get_running_loop(), asyncio.Event()
    copies, loads, forwards, lifecycle_events = [], [], [], []
    role_keys = {}
    ticks = int(Path("/proc/self/stat").read_text().split()[21])
    original_copy, original_to = torch.Tensor.copy_, torch.Tensor.to
    original_load = DjinnServer._load_registration_model_sync
    original_execute = HybridExecutor.execute_with_lazy_outputs
    original_retire, original_reactivate = ModelCacheV23.retire_ring_model, ModelCacheV23.reactivate_ring_model
    observer_toggle = None
    execution_mode = None

    def ring():
        entry = ring_module._SHARED_RING.get(0)
        return None if entry is None else entry[0]

    def ring_bound(value):
        slab = ring()
        return (slab is not None and torch.is_tensor(value) and value.device.type == "cuda"
                and value.untyped_storage()._cdata == slab.buffer.untyped_storage()._cdata)

    def remember_roles(model):
        # Storage pointers can be recycled. Scope identities to the current
        # lifecycle/execution phase, never accumulate them across requests.
        role_keys.clear()
        for role, values in (("weight", model.parameters()), ("buffer", model.buffers())):
            for value in values:
                role_keys[_tensor_key(value)] = role

    def record_copy(source, target, begin, end, operation):
        if not (torch.is_tensor(source) and torch.is_tensor(target)):
            return
        direction = ("h2d" if source.device.type == "cpu" and target.device.type == "cuda"
                     else "d2h" if source.device.type == "cuda" and target.device.type == "cpu" else None)
        if direction is None:
            return
        role = role_keys.get(_tensor_key(source))
        if role is None and (ring_bound(source) or ring_bound(target)):
            role = "weight"
        if role is None:
            return  # Inputs/logits and allocator-internal copies are not model movement.
        copies.append({"role": role, "direction": direction,
            "bytes": source.numel() * source.element_size(), "operation": operation,
            "source_device": str(source.device), "target_device": str(target.device),
            "start_ns": begin, "end_ns": end,
            "completion": "API issuance; enclosing guarded lifecycle/generation fence completes movement"})

    def copied(target, source, *args, **kwargs):
        begin = time.monotonic_ns()
        value = original_copy(target, source, *args, **kwargs)
        record_copy(source, target, begin, time.monotonic_ns(), "Tensor.copy_")
        return value

    def moved(source, *args, **kwargs):
        begin = time.monotonic_ns()
        value = original_to(source, *args, **kwargs)
        record_copy(source, value, begin, time.monotonic_ns(), "Tensor.to")
        source_key = _tensor_key(source)
        if source.device != value.device and source_key in role_keys:
            # Module._apply will replace this binding immediately; do not leave
            # a stale CPU/GPU pointer eligible for subsequent input/logit moves.
            role_keys[_tensor_key(value)] = role_keys.pop(source_key)
        return value

    def loaded(self, model_id, revision=None, hf_access_token=None):
        begin = time.monotonic_ns()
        model = original_load(self, model_id, revision, hf_access_token)
        remember_roles(model)
        loads.append({"name": model.config._name_or_path,
            "revision": getattr(model.config, "_commit_hash", None), "instance": id(model),
            "start_ns": begin, "end_ns": time.monotonic_ns(), "memory": process_memory()})
        return model

    def lifecycle(method, action):
        def invoke(self, fingerprint, *args, **kwargs):
            model = self.models.get(fingerprint) or self._retired_ring_models.get(fingerprint)
            if model is not None:
                remember_roles(model)
            event = {"action": action, "fingerprint": fingerprint,
                     "start_ns": time.monotonic_ns()}
            lifecycle_events.append(event)
            try:
                result = method(self, fingerprint, *args, **kwargs)
                event.update(success=True, receipt=result)
                if model is not None:
                    remember_roles(model)
                return result
            except BaseException as exc:
                event.update(success=False, error=repr(exc))
                raise
            finally:
                event["end_ns"] = time.monotonic_ns()
        return invoke

    async def executed(self, model, inputs, *args, **kwargs):
        remember_roles(model)
        if execution_mode is not None:
            if execution_mode.owner is not None:
                raise RuntimeError("nested execution-mode diagnostic")
            execution_mode.owner = kwargs.get("session_id")
        event = {"name": model.config._name_or_path, "instance": id(model),
                 "owner": kwargs.get("session_id"), "start_ns": time.monotonic_ns()}
        if observer_toggle is not None:
            event["diagnostic_copy_observer"] = observer_toggle.enabled
            event["diagnostic_observer_epoch"] = observer_toggle.epoch
            event["diagnostic_method_identity"] = observer_toggle.method_identity()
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
            if execution_mode is not None:
                execution_mode.owner = None

    torch.Tensor.copy_, torch.Tensor.to = copied, moved
    if os.environ.get("R9AB_OVERHEAD_DIAGNOSTIC") == "1":
        from OSDI_Evaluation.resubmission_replay.switching_compare.overhead_probe import CopyObserverControl
        observer_toggle = CopyObserverControl(torch, original_to, original_copy, moved, copied)
    if os.environ.get("R9AB_EXECUTION_MODE_DIAGNOSTIC") == "1":
        if observer_toggle is None:
            raise RuntimeError("execution-mode diagnostic requires explicit copy-observer controls")
        from djinn.server import hybrid_executor as hybrid_module
        from OSDI_Evaluation.resubmission_replay.switching_compare.execution_mode_probe import ExecutionModeControl
        execution_mode = ExecutionModeControl(torch, hybrid_module)
    DjinnServer._load_registration_model_sync = loaded
    HybridExecutor.execute_with_lazy_outputs = executed
    ModelCacheV23.retire_ring_model = lifecycle(original_retire, "retire")
    ModelCacheV23.reactivate_ring_model = lifecycle(original_reactivate, "reactivate")
    server = DjinnServer(ServerConfig(node_id="r9ab-switching", control_port=PORTS["control"],
        data_port=PORTS["data"], registration_attention_implementation="eager", registration_dtype="float16"))
    await server.start()
    tracker = get_activity_tracker()
    tracker.stop()
    tracker.enabled = False

    async def observe(command):
        if command == "stop":
            stop.set()
            return {"stopped": True}
        if isinstance(command, dict):
            if observer_toggle is None:
                raise ValueError("diagnostic mutation commands are disabled in the qualification profile")
            from djinn.server.model_turnover import assert_quiescent
            async with gpu_execution_guard(phase="r9ab_diagnostic_observer_change"):
                cache = get_model_cache_v23()
                if command.get("op") == "execution_mode":
                    if execution_mode is None:
                        raise ValueError("execution-mode diagnostic commands are disabled")
                    return execution_mode.set_mode(command,
                        lambda: assert_quiescent(server, cache, command.get("fingerprint")))
                return observer_toggle.set_mode(command,
                    lambda: assert_quiescent(server, cache, command.get("fingerprint")))
        if command != "stats":
            raise ValueError("observer permits only stats and terminal stop")
        async with gpu_execution_guard(phase="r9ab_observation"):
            torch.cuda.synchronize()
            cache, slab = get_model_cache_v23(), ring()
            row = {"worker_pid": os.getpid(), "worker_start_ticks": ticks,
                "monotonic_ns": time.monotonic_ns(), "memory": process_memory(),
                "cuda_allocated_bytes": torch.cuda.memory_allocated(),
                "cuda_reserved_bytes": torch.cuda.memory_reserved(),
                "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "ring_storage": None if slab is None else slab.buffer.untyped_storage()._cdata,
                "ring_base_pointer": None if slab is None else slab.buffer.data_ptr(),
                "ring_capacity_bytes": None if slab is None else slab.capacity_bytes,
                "loads": list(loads), "forward_count": len(forwards), "copy_count": len(copies),
                "copy_events": list(copies),
                "copy_totals": {f"{role}_{direction}_bytes": sum(c["bytes"] for c in copies
                    if c["role"] == role and c["direction"] == direction)
                    for role in ("weight", "buffer") for direction in ("h2d", "d2h")},
                "registrations": {}, "models": {}}
            from djinn.backend.runtime.unified_vmu import get_vmu
            text_segment = get_vmu(0).text_segment
            row["text_capacity_bytes"] = text_segment.capacity
            row["ring_backing"] = None if slab is None else slab.backing
            if observer_toggle is not None:
                row["diagnostic_profile"] = "copy_observer_discriminator/1"
                row["diagnostic_copy_observer"] = observer_toggle.enabled
                row["diagnostic_observer_epoch"] = observer_toggle.epoch
                row["diagnostic_method_identity"] = observer_toggle.method_identity()
                row["copy_observation_status"] = "ON" if observer_toggle.enabled else "UNEVALUATED"
                if not observer_toggle.enabled:
                    row["copy_totals"] = {key: None for key in row["copy_totals"]}
            if execution_mode is not None:
                row["diagnostic_execution_mode"] = execution_mode.enabled
                row["diagnostic_execution_epoch"] = execution_mode.epoch
                row["diagnostic_loop_identity"] = execution_mode.loop_identity()
            if slab is not None:
                for fp, reg in slab.registrations.items():
                    row["registrations"][fp] = {
                        "allocation_start": reg.buffer_start_offset, "allocation_end": reg.buffer_end_offset,
                        "aligned_footprint_bytes": reg.buffer_end_offset - reg.buffer_start_offset,
                        "resident_bytes": reg.resident_bytes, "streamed_bytes": reg.streamed_bytes,
                        "allocation_intervals": sorted([[a.offset, a.offset + a.size_bytes]
                            for a in reg.layer_allocations.values() if a.is_resident]),
                        "streaming_slot_count": len(reg.streaming_slots),
                        "host_weights": [{"storage": t.untyped_storage()._cdata,
                            "storage_bytes": t.untyped_storage().nbytes(), "device": str(t.device),
                            "pinned": bool(t.is_pinned())} for t in reg.host_weights.values()],
                        "block_host_buffers": [{"storage": b.host_buffer.untyped_storage()._cdata,
                            "storage_bytes": b.host_buffer.untyped_storage().nbytes(),
                            "device": str(b.host_buffer.device), "pinned": bool(b.host_buffer.is_pinned())}
                            for b in reg.blocks if b.host_buffer is not None]}
            with cache.lock:
                row["cached_fingerprints"] = sorted(cache.models)
                row["retired_fingerprints"] = sorted(cache._retired_ring_models)
                # A temporary local dict is discarded before returning metadata.
                models = {**cache.models, **cache._retired_ring_models}
                for fp, model in models.items():
                    modules, parts = dict(model.named_modules()), {}
                    for role, named in (("parameters", model.named_parameters(remove_duplicate=False)),
                                        ("buffers", model.named_buffers(remove_duplicate=False))):
                        parts[role] = []
                        for name, value in named:
                            item = {"name": name, "shape": list(value.shape), "dtype": str(value.dtype),
                                "bytes": value.numel() * value.element_size(), "device": str(value.device),
                                "storage": value.untyped_storage()._cdata,
                                "storage_bytes": value.untyped_storage().nbytes(), "pointer": value.data_ptr(),
                                "ring_bound": ring_bound(value), "pinned": bool(value.is_pinned())}
                            if role == "buffers":
                                parent, _, leaf = name.rpartition(".")
                                item["persistent"] = leaf not in modules[parent]._non_persistent_buffers_set
                            parts[role].append(item)
                    row["models"][fp] = {"name": model.config._name_or_path,
                        "revision": getattr(model.config, "_commit_hash", None), "instance": id(model),
                        "attention": model.config._attn_implementation,
                        "retired_marker": bool(getattr(model, "_djinn_ring_retired", False)), **parts}
            host = {item["storage"]: item["storage_bytes"]
                for model in row["models"].values() for role in ("parameters", "buffers")
                for item in model[role] if item["device"] == "cpu"}
            for reg in row["registrations"].values():
                for item in reg["host_weights"] + reg["block_host_buffers"]:
                    if item["device"] == "cpu":
                        host[item["storage"]] = item["storage_bytes"]
            row["known_model_host_storage_bytes"] = sum(host.values())
            store = peek_persistent_state_store()
            row["live_state_entries"] = 0 if store is None else len(store._entries)
            sessions = get_session_manager()
            with sessions.lock:
                row["sessions"] = {key: {"state": getattr(lease.state, "value", lease.state),
                    "reference_count": lease.reference_count, "cleanup_in_progress": lease.cleanup_in_progress,
                    "refs": len(lease.refs)} for key, lease in sessions.sessions.items()}
            kv = kv_session_manager._global_kv_session_manager
            row["kv_sessions"] = [] if kv is None else sorted(kv._sessions)
            return row

    def diagnostics():
        with Listener(("127.0.0.1", PORTS["observer"]), authkey=AUTH) as listener:
            write_json(out / "ready.json", {"pid": os.getpid(), "start_ticks": ticks,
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
                        result = asyncio.run_coroutine_threadsafe(observe(command), loop).result(timeout=120)
                        connection.send({"ok": True, "result": result})
                    except BaseException as exc:
                        connection.send({"ok": False, "error": repr(exc), "traceback": traceback.format_exc()})
                    if command == "stop":
                        break

    threading.Thread(target=diagnostics, daemon=True).start()
    try:
        await stop.wait()
    finally:
        write_json(out / "worker_trace.json", {"copies": copies, "loads": loads,
            "forwards": forwards, "lifecycle": lifecycle_events,
            "copy_scope": "Python model-weight/buffer Tensor.to/copy_ calls, not a hardware DMA profiler",
            "diagnostic_profile": observer_toggle is not None,
            "diagnostic_observer_events": [] if observer_toggle is None else observer_toggle.events,
            "diagnostic_execution_mode_events": [] if execution_mode is None else execution_mode.events,
            "diagnostic_generation_loops": [] if execution_mode is None else execution_mode.loops,
            "final_memory": process_memory()})
        try:
            await server.stop()
        finally:
            torch.Tensor.copy_, torch.Tensor.to = original_copy, original_to
            DjinnServer._load_registration_model_sync = original_load
            HybridExecutor.execute_with_lazy_outputs = original_execute
            ModelCacheV23.retire_ring_model, ModelCacheV23.reactivate_ring_model = original_retire, original_reactivate
            if execution_mode is not None:
                execution_mode.close()


async def client(out):
    import torch
    import transformers
    import djinn
    from djinn.core.enhanced_model_manager import get_model_manager
    from djinn.core.secure_serializer import SecureSerializer
    from djinn.core.model_execution_serializer import ModelExecutionSerializer
    from djinn.wire.transport.protocol import MessageType

    frozen = frozen_protocol(out)
    if torch.cuda.device_count() != 0 or torch.cuda.is_initialized():
        raise RuntimeError("public client must be GPU-free")
    initialized = await djinn.init_async(server_address=f"127.0.0.1:{PORTS['data']}",
        auto_connect=True, intercept_huggingface=True)
    if initialized.get("status") != "success":
        raise RuntimeError("client initialization failed: " + repr(initialized))
    manager = get_model_manager()
    coordinator = manager.coordinator
    ghosts = {key: transformers.AutoModelForCausalLM.from_pretrained(identity["model_id"],
        revision=identity["revision"]) for key, identity in frozen["models"].items()}
    fingerprints, footprints, last_use = {}, {}, {}
    report = {"schema": "r9ab-public-switching/1", "completed": False,
        "setup": [], "requests": [], "final_retirements": [], "client_memory": process_memory(),
        "client_visible_gpus": torch.cuda.device_count(), "client_cuda_initialized": torch.cuda.is_initialized(),
        "timing_scope": "same-host monotonic clock, complete wire response then explicit session close",
        "observer_scope": "full placement inspection outside request/service-cycle interval",
        "setup_profile": "register then retire each model once; retained host models, empty active ring"}
    connection = Client(("127.0.0.1", PORTS["observer"]), authkey=AUTH)
    raw_generation = []
    original_send = coordinator._send_tcp_request

    async def intercepted_send(address, kind, payload, *args, **kwargs):
        response = await original_send(address, kind, payload, *args, **kwargs)
        if kind == MessageType.EXECUTE_MODEL:
            # Retain bytes now; extra decode and disk writes happen after the
            # full service cycle, not inside the response interval.
            raw_generation.append(response)
        return response

    coordinator._send_tcp_request = intercepted_send

    def observe(command="stats"):
        connection.send(command)
        response = connection.recv()
        if not response["ok"]:
            raise RuntimeError(response["error"])
        value = response["result"]
        if command == "stats" and value["memory"]["peak_rss_bytes"] > frozen["host_budget_bytes"]:
            report.setdefault("resource_violations", []).append(value)
            raise RuntimeError("observed worker host cap exceeded")
        return value

    def progress(row):
        with (out / "events.jsonl").open("a") as log:
            log.write(json.dumps(row, allow_nan=False) + "\n")
        print(json.dumps({"event": row.get("ordinal", row.get("model", "setup"))}), flush=True)

    async def lifecycle(key, action, role):
        start = time.monotonic_ns()
        kind, payload = await coordinator._send_tcp_request(coordinator._address_for(None),
            MessageType.REGISTER_MODEL, SecureSerializer.serialize_request({
                "model_cache_action": action, "fingerprint": fingerprints[key]}))
        response = SecureSerializer.deserialize_response(payload)
        row = {"kind": action, "role": role, "model": key,
            "start_ns": start, "end_ns": time.monotonic_ns(),
            "wire_message_type": int(kind), "response": response}
        if response.get("status") != "success":
            report.setdefault("refused_controls", []).append(row)
            raise RuntimeError("public lifecycle refused: " + repr(response))
        return row

    try:
        report["initial"] = observe()
        setup_start = time.monotonic_ns()
        for key in frozen["models"]:
            row = {"model": key, "before": observe(), "start_ns": time.monotonic_ns()}
            fingerprints[key] = await manager.register_model(ghosts[key])
            row["registration_end_ns"] = time.monotonic_ns()
            row["registered"] = observe()
            reg = row["registered"]["registrations"][fingerprints[key]]
            footprints[key] = reg["allocation_end"] - reg["allocation_start"]
            if footprints[key] != frozen["models"][key]["expected_ring_bytes"]:
                raise RuntimeError("observed ring footprint differs from the frozen checkpoint geometry")
            row["retirement"] = await lifecycle(key, "retire", "setup")
            row["end_ns"] = time.monotonic_ns()
            row["after"] = observe()
            report["setup"].append(row)
            progress(row)
        state = observe()
        if state["registrations"] or state["cached_fingerprints"]:
            raise RuntimeError("warm trace must start with an empty resident ring")
        setup_finished = time.monotonic_ns()
        report.update(setup_start_ns=setup_start, setup_finished_ns=setup_finished,
            fingerprints=fingerprints, observed_footprint_bytes=footprints, warm_start=state)

        for ordinal, key in enumerate(frozen["trace"]):
            before = state
            fp, size = fingerprints[key], footprints[key]
            row = {"ordinal": ordinal, "model": key, "fingerprint": fp,
                "revision": frozen["models"][key]["revision"], "input_ids": input_ids_for(frozen, key),
                "setup_finished_ns": setup_finished, "before": before, "operations": [],
                "hit": fp in before["registrations"], "evicted": []}
            # Append before executing so failed attempts remain represented.
            report["requests"].append(row)
            row["request_start_ns"] = time.monotonic_ns()
            if not row["hit"]:
                while fitting_offset(state["registrations"], size, frozen["ring_capacity_bytes"]) is None:
                    victim = choose_victim(state["registrations"], last_use, fingerprints, size)
                    row["operations"].append(await lifecycle(victim, "retire", "victim_retirement"))
                    row["evicted"].append(victim)
                    # Use already observed intervals and successful guarded
                    # receipts for policy decisions; expensive diagnostics are
                    # performed after the completed service cycle.
                    state = {**state, "registrations": {k: v for k, v in state["registrations"].items()
                                                        if k != fingerprints[victim]}}
                row["operations"].append(await lifecycle(key, "reactivate", "activation"))
            owner = f"r9ab-{ordinal:03d}-{key}"
            hints = generation_hints(frozen, owner)
            start = time.monotonic_ns()
            prior_responses = len(raw_generation)
            result, metrics = await manager.execute_model(ghosts[key],
                {"input_ids": torch.tensor([row["input_ids"]])}, hints=hints, return_metrics=True)
            row["output_received_ns"] = time.monotonic_ns()
            row["operations"].append({"kind": "forward", "role": "generation",
                "start_ns": start, "end_ns": row["output_received_ns"]})
            close_start = time.monotonic_ns()
            returned_owner = metrics.get("session_id")
            row["returned_session_id"] = returned_owner
            if isinstance(returned_owner, str) and returned_owner and returned_owner != owner:
                row["unexpected_owner_close"] = await djinn.close_session_async(returned_owner)
            closed = await djinn.close_session_async(owner)
            row["close_ack_ns"] = time.monotonic_ns()
            row["operations"].append({"kind": "close", "role": "session_close",
                "start_ns": close_start, "end_ns": row["close_ack_ns"]})
            row["service_cycle_end_ns"] = time.monotonic_ns()
            row.update(close=closed, close_success=closed.get("status") == "success", hints=hints,
                owner=owner, metrics=metrics)
            if not row["close_success"]:
                raise RuntimeError("explicit session close failed: " + repr(closed))
            if returned_owner != owner:
                raise RuntimeError("worker session identity differed from the explicit requested owner")
            if len(raw_generation) != prior_responses + 1:
                raise RuntimeError("one complete execution response per request is required")
            response_kind, payload = raw_generation[-1]
            value, wire_metrics, status, message = ModelExecutionSerializer.deserialize_execute_response(payload)
            row["complete_decoded_response"] = _encode_complete({"message_type": int(response_kind),
                "status": status, "metrics": wire_metrics, "message": message, "result": value},
                out, f"wire_{ordinal:03d}")
            if not torch.is_tensor(result):
                raise TypeError("public generation must return last-step logits")
            row["logits_file"] = f"public_{ordinal:03d}.pt"
            torch.save(result.detach().cpu(), out / row["logits_file"])
            generation = metrics["generation"]
            row.update(generated_ids=generation["generated_ids"],
                generated_token_count=generation["generated_token_count"], generation=generation)
            after = observe()
            row["after"] = after
            row["copy_bytes"] = {k: after["copy_totals"][k] - before["copy_totals"][k]
                                 for k in before["copy_totals"]}
            row.update(row["copy_bytes"])
            request_copies = after["copy_events"][before["copy_count"]:]
            if any(row["copy_bytes"][f"{role}_{direction}_bytes"] != sum(event["bytes"]
                    for event in request_copies if event["role"] == role and event["direction"] == direction)
                    for role in ("weight", "buffer") for direction in ("h2d", "d2h")):
                raise RuntimeError("observed transfer events and counters disagree")
            for event in request_copies:
                enclosing = [op for op in row["operations"]
                    if op["kind"] in {"retire", "reactivate", "forward"}
                    and op["start_ns"] <= event["start_ns"] < event["end_ns"] <= op["end_ns"]]
                if len(enclosing) != 1:
                    raise RuntimeError("observed model movement lacks one enclosing operation")
                row["operations"].append({"kind": event["direction"], "role": enclosing[0]["role"],
                    "start_ns": event["start_ns"], "end_ns": event["end_ns"],
                    "bytes": event["bytes"], "tensor_role": event["role"],
                    "completion": event["completion"]})
            last_use[key] = ordinal
            reverse = {value: label for label, value in fingerprints.items()}
            row["resident_lru_order"] = sorted((reverse[x] for x in after["registrations"]),
                                               key=lambda label: last_use[label])
            row["resident_bytes"] = sum(reg["allocation_end"] - reg["allocation_start"]
                                        for reg in after["registrations"].values())
            row["offset"] = after["registrations"][fp]["allocation_start"]
            row["loaded_weight_payload_bytes"] = 0 if row["hit"] else size
            row["loaded_weight_payload_basis"] = "policy footprint; actual DMA proxy is weight_h2d_bytes"
            row["miss_class"] = "hit" if row["hit"] else ("capacity" if key in last_use and
                any(old["model"] == key for old in report["requests"][:-1]) else "compulsory")
            state = after
            progress(row)
        report["trace_end"] = state
        for fp in list(state["registrations"]):
            key = next(key for key, value in fingerprints.items() if value == fp)
            report["final_retirements"].append(await lifecycle(key, "retire", "terminal_cleanup"))
        report["final"] = observe()
        report["completed"] = True
    except BaseException as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc())
    finally:
        report.update(client_cuda_initialized=torch.cuda.is_initialized(), client_memory=process_memory())
        write_json(out / "result.json", report)
        coordinator._send_tcp_request = original_send
        try:
            observe("stop")
        finally:
            connection.close()
    return 0 if report["completed"] else 2


def run(out, protocol_path):
    if Path(out).exists():
        raise RuntimeError("fresh capture directory required")
    frozen = load_protocol(protocol_path)
    for port in PORTS.values():
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", port))
    snapshot(out, extra=list(HERE.glob("*.py")) + list(HERE.glob("*.md"))
             + list((REPO / "djinn").rglob("*.py")))
    write_json(out / "protocol.json", frozen)
    env = dict(os.environ, PYTHONPATH=str(REPO), GENIE_CONTROL_PORT=str(PORTS["control"]),
        GENIE_DATA_PORT=str(PORTS["data"]), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
    env.update(frozen["worker_environment"])
    child, code, exits = None, 2, {}
    try:
        with (out / "worker.log").open("x") as log:
            child = subprocess.Popen([sys.executable, "-B", __file__, "worker", "--out", str(out)],
                env=env, stdout=log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 180
            while not (out / "ready.json").exists():
                if child.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("worker startup failed")
                time.sleep(.1)
            with (out / "client.log").open("x") as client_log:
                acquired = subprocess.run([sys.executable, "-B", __file__, "client", "--out", str(out)],
                    env=dict(env, CUDA_VISIBLE_DEVICES="", GENIE_CONTROL_PORT=str(PORTS["client_control"]),
                        GENIE_DATA_PORT=str(PORTS["client_data"])), stdout=client_log,
                    stderr=subprocess.STDOUT, timeout=900)
            exits["client"] = acquired.returncode
            child.wait(timeout=60)
            exits["worker"] = child.returncode
            code = 0 if acquired.returncode == 0 and child.returncode == 0 else 2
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
        write_json(out / "exit.json", {**exits, "code": code,
            "meaning": "acquisition completion only; independent reduction is still required"})
        capture_source_boundary(out)
        seal(out)
    return code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("run", "worker", "client", "dry-run"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--i-have-gpu-approval", action="store_true")
    args = parser.parse_args(argv)
    if args.role == "dry-run":
        print(json.dumps({"gpu_executed": False, "qualified": False, "ports": PORTS,
            "out": str(args.out), "protocol": str(args.protocol), "requires_external_guard": True}))
        return 0
    if args.role == "run":
        if not args.i_have_gpu_approval or args.protocol is None:
            raise RuntimeError("run requires --i-have-gpu-approval, --protocol and external run_guarded.py")
        return run(args.out, args.protocol)
    if args.role == "worker":
        asyncio.run(worker(args.out))
        return 0
    return asyncio.run(client(args.out))


if __name__ == "__main__":
    raise SystemExit(main())
