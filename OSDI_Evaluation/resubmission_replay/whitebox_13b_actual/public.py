"""Bounded resident Llama public-wire acquisition; scheduling belongs to main.

Only normal Djinn registration/continuation/phase/close APIs execute work.
The local observer records completed backing and actual module calls; it never
executes a model. This is functional qualification, not a timed comparison.
No runtime or previously frozen helper is modified on disk.
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import ExitStack
import hashlib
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
import weakref

SCHEMA = "whitebox13b-gpu-arm/1"
AUTH = b"whitebox13b-local-observation-not-a-security-boundary"
REPO = Path(__file__).resolve().parents[3]


def write_json(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def load_scope(path):
    from .protocol import validate_scope
    from .support import read_json, validate_config
    value = read_json(path)
    validate_scope(value, require_files=True)
    validate_config(value)
    return value


def scope_hash(scope):
    return hashlib.sha256(json.dumps(scope, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def check_resources(scope, observed, *, client=False):
    limits = scope["resources"]
    cap = limits["client_host_limit_bytes"] if client else limits["worker_host_limit_bytes"]
    if not 0 < observed["rss_bytes"] <= observed["peak_rss_bytes"] <= cap:
        raise RuntimeError("observed process RSS exceeds declared cap")
    if not client and "cuda_allocated_bytes" in observed:
        if (observed["cuda_allocated_bytes"] > limits["device_limit_bytes"]
                or observed["cuda_peak_allocated_bytes"] > limits["device_limit_bytes"]
                or observed["driver_free_bytes"] < limits["device_headroom_bytes"]):
            raise RuntimeError("observed worker allocation/headroom gate failed")


def memory(torch=None):
    result = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in {"VmRSS", "VmHWM", "VmLck"}:
            amount, unit = value.split()
            if unit != "kB": raise ValueError("unexpected Linux memory unit")
            result[{"VmRSS": "rss_bytes", "VmHWM": "peak_rss_bytes", "VmLck": "vm_lck_bytes"}[key]] = int(amount) * 1024
    if torch is not None:
        free, total = torch.cuda.mem_get_info()
        result.update(cuda_allocated_bytes=torch.cuda.memory_allocated(),
            cuda_reserved_bytes=torch.cuda.memory_reserved(),
            cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            driver_free_bytes=free, driver_total_bytes=total)
    return result


def _tensor(value, *, content=False):
    """Scalar metadata only; the returned object cannot keep backing alive."""
    import torch
    storage = value.untyped_storage()
    row = {"shape": list(value.shape), "stride": list(value.stride()), "dtype": str(value.dtype),
        "device": str(value.device), "bytes": value.numel() * value.element_size(),
        "storage_id": str(storage._cdata), "storage_bytes": storage.nbytes(),
        "storage_pointer": storage.data_ptr(), "pointer": value.data_ptr(),
        "storage_offset": value.storage_offset(), "pinned": bool(value.is_pinned())}
    if content:
        copied = value.detach().to("cpu").contiguous().view(torch.uint8).numpy()
        row["content_sha256"] = hashlib.sha256(memoryview(copied)).hexdigest()
    return row


def _unique_bytes(rows):
    sizes = {}
    for row in rows:
        key = row["device"], row["storage_id"]
        if key in sizes and sizes[key] != row["storage_bytes"]:
            raise ValueError("storage identity changed during observation")
        sizes[key] = row["storage_bytes"]
    return sum(sizes.values())


def model_observation(model, cache, vmu):
    from OSDI_Evaluation.resubmission_replay.whitebox_13b.adapters import observed_model
    fingerprints = [key for key, value in cache.models.items() if value is model]
    if len(fingerprints) != 1: raise ValueError("one scoped registered model required")
    fingerprint = fingerprints[0]
    text = vmu.text_segment
    text_key = cache._text_keys.get(fingerprint)
    entry = text.loaded_models.get(text_key)
    views = {} if entry is None else entry.get("param_views", {})
    params = []
    for name, tensor in model.named_parameters(remove_duplicate=False):
        row = {"name": name, **_tensor(tensor)}
        target = views.get(name)
        row["text_view"] = None if target is None else _tensor(target)
        params.append(row)
    buffers = [{"name": name, **_tensor(value)} for name, value in model.named_buffers(remove_duplicate=False)]
    return {"observed_model": observed_model(model), "fingerprint": fingerprint,
        "instance": id(model), "ring_attached": getattr(model, "_djinn_ring_streaming", None) is not None,
        "parameters": params, "buffers": buffers, "parameter_payload_bytes": sum(p.numel()*p.element_size() for p in model.parameters()),
        "unique_parameter_storage_bytes": _unique_bytes(params),
        "parameter_storage_scope": "underlying storage; Text views share the entire arena, not unique parameter payload",
        "text_key": text_key, "text": text.get_stats(),
        "text_base_pointer": text.buffer.data_ptr(),
        "text_allocation": None if entry is None else {"base_offset": entry["base_offset"], "bytes": entry["total_bytes"]},
        "vmu_capacities": {name: getattr(vmu, name + "_segment").capacity for name in ("text", "data", "stack")}}


def lease_observation(lease):
    """Record retained epoch metadata separately from live tensor resources."""
    if lease is None:
        return None
    return {"session_id": lease.session_id, "state": lease.state.value,
        "references": len(lease.refs), "reference_ids": sorted(lease.refs),
        "reference_count": dict(sorted(lease.reference_count.items())),
        "cleanup_in_progress": lease.cleanup_in_progress, "epoch": lease.epoch,
        "is_alive": lease.is_alive, "created_at": lease.created_at,
        "last_heartbeat": lease.last_heartbeat,
        "last_heartbeat_monotonic": lease.last_heartbeat_monotonic,
        "timeout_secs": lease.timeout_secs}


def lease_inventory(manager):
    with manager.lock:
        return {owner: lease_observation(lease) for owner, lease in sorted(manager.sessions.items())}


def no_live_session(snapshot):
    """A CLEANED epoch-fence tombstone is permitted; live/partial cleanup is not."""
    if snapshot.get("session_present") is False:
        return snapshot.get("lease") is None
    lease = snapshot.get("lease")
    if snapshot.get("session_present") is not True or type(lease) is not dict:
        return False
    return (lease.get("session_id") == snapshot["owner"] and lease.get("state") == "cleaned"
        and type(lease.get("references")) is int and lease["references"] == 0
        and lease.get("reference_ids") == [] and lease.get("reference_count") == {}
        and lease.get("cleanup_in_progress") is False and lease.get("is_alive") is False
        and "epoch" in lease and (lease["epoch"] is None or type(lease["epoch"]) is int and lease["epoch"] >= 0))


class StateObserver:
    """Quiescent state inventory; weak references do not prevent reclamation."""
    def __init__(self, store, manager):
        self.store, self.manager = store, manager
        self.initial_device_refs = {}
        self.all_refs = {}

    def snapshot(self, owner, *, stage):
        from OSDI_Evaluation.resubmission_replay.whitebox_13b.adapters import _walk
        from djinn.server.continuation_executor import TensorMember
        service = getattr(self.store, "_continuation_executor", None)
        records, members, device_rows, host_rows = [], [], [], []
        entries = {key: value for key, value in self.store._entries.items() if value.session_id == owner}
        seen_entries = set()
        for handle, record in sorted((service._records.items() if service else [])):
            if record.owner != owner: continue
            records.append({"handle": handle, "owner": owner, "role": record.role,
                "cut": record.cut, "model_identity": record.fingerprint, "versions": dict(record.versions)})
            known = {}
            for path, member in _walk(record.tree):
                if not isinstance(member, TensorMember): raise ValueError("record directly owns tensor backing")
                name = record.role + path
                if member.state_id in known:
                    known[member.state_id]["paths"].append(name)
                    continue
                entry = entries[member.state_id]
                if entry.version != record.versions[member.state_id]: raise ValueError("backing version differs")
                with entry.lock:
                    device = None if entry.device_tensor is None else _tensor(entry.device_tensor, content=True)
                    host = None if entry.host_tensor is None else _tensor(entry.host_tensor, content=True)
                    selected = device if device is not None else host
                    if selected is None: raise ValueError("record has no authoritative backing")
                    row = {"name": name, "paths": [name], "owner": owner, "role": record.role,
                        "state_id": entry.state_id, "version": entry.version, "active_borrows": entry.active_borrows,
                        "residency": entry.residency.value, **selected,
                        "device_tensor": device, "host_tensor": host}
                    known[member.state_id] = row
                    members.append(row)
                    seen_entries.add(member.state_id)
                    for tier, value in (("device", entry.device_tensor), ("host", entry.host_tensor)):
                        if value is not None:
                            self.all_refs.setdefault(owner, {})[(entry.state_id, tier, id(value))] = weakref.ref(value)
                            if stage == "captured" and tier == "device":
                                self.initial_device_refs.setdefault(owner, {})[(entry.state_id, id(value))] = weakref.ref(value)
                    if device is not None: device_rows.append(device)
                    if host is not None: host_rows.append(host)
        if seen_entries != set(entries): raise ValueError("unreferenced or missing owned store member")
        with self.manager.lock:
            lease = lease_observation(self.manager.sessions.get(owner))
        prior = list(self.initial_device_refs.get(owner, {}).values())
        all_refs = list(self.all_refs.get(owner, {}).values())
        return {"owner": owner, "stage": stage,
            "physical_scope": "observed_worker_GPU_backing" if self.store.device.type == "cuda" else "CPU_test_not_GPU",
            "store_device": str(self.store.device),
            "records": records, "members": members, "session_present": lease is not None,
            "lease": lease,
            "arena_present": owner in self.manager.vmu.data_segment.sessions,
            "unique_device_storage_bytes": _unique_bytes(device_rows),
            "unique_host_storage_bytes": _unique_bytes(host_rows), "store_stats": self.store.stats(),
            "authoritative_host_members": [{**{key: m[key] for key in ("name", "paths", "owner", "role", "state_id", "version")},
                **m["host_tensor"]} for m in members if m["host_tensor"] is not None],
            "all_owned_unique_host_bytes": _unique_bytes(host_rows),
            "initial_device_tensor_refs": {"observed_count": len(prior), "surviving_count": sum(ref() is not None for ref in prior)},
            "all_observed_tensor_refs": {"observed_count": len(all_refs), "surviving_count": sum(ref() is not None for ref in all_refs)}}


def write_output(out, name, value):
    import torch
    from .protocol import digest
    if value.device.type != "cpu": raise ValueError("full result must already be on CPU")
    path = Path(out) / (name + ".pt")
    with path.open("xb") as stream:
        torch.save(value, stream)
        stream.flush(); os.fsync(stream.fileno())
    fd = os.open(path.parent, os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)
    return {"tensor_file": path.name, "shape": list(value.shape), "dtype": str(value.dtype),
        "device": str(value.device), "bytes": value.numel() * value.element_size(),
        "file_bytes": path.stat().st_size,
        "sha256": digest(path)}


def json_value(value):
    """Preserve the complete decoded non-tensor response; never stringify objects."""
    if value is None or type(value) in (str, int, bool, float): return value
    if isinstance(value, dict): return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)): return [json_value(item) for item in value]
    raise TypeError("unsupported decoded metric value: " + type(value).__name__)


async def run_case(scope, transport, out, cut_count):
    """Normal request/phase/close flow; mock transports remain explicitly mocks."""
    import torch
    from djinn.server.continuation_contract import validate_handle
    if type(cut_count) is not int or cut_count not in scope["launch"]["selected_cuts"]:
        raise ValueError("cut not selected by the frozen launch")
    owner = f"whitebox-public-cut-{cut_count:02d}"
    row = {"case_id": f"cut-{cut_count:02d}", "cut_count": cut_count, "cut_zero_based": cut_count - 1,
        "owner": owner, "completed": False, "outputs": {}, "states": {}, "lifecycle": [], "controls": [],
        "start_ns": time.monotonic_ns()}
    recipient_handle = None
    def observe(stage):
        value = transport.observe(owner, stage=stage)
        if value.get("owner") != owner: raise ValueError("observer owner differs")
        if any(member["owner"] != owner for member in value.get("members", [])): raise ValueError("foreign backing")
        row["states"][stage] = value
        return value
    async def execute(operation, ids=None, **request):
        begin = time.monotonic_ns()
        value, metrics = await transport.execute(owner, ids=ids, **request)
        end = time.monotonic_ns()
        try:
            if (not torch.is_tensor(value) or value.device.type != "cpu" or value.dtype != torch.float32
                    or list(value.shape) != scope["expected_output_shape"] or not bool(torch.isfinite(value).all())):
                raise ValueError("complete finite CPU output differs from the common endpoint")
            if metrics.get("session_id") != owner: raise ValueError("response owner differs")
            name = "public_" + operation
            metadata = write_output(out, row["case_id"] + "_" + name, value)
            metadata.update(owner=owner, input_kind="donor" if operation == "donor_capture" else "recipient",
                start_ns=begin, output_ready_ns=end, cpu_materialized_ns=end, client_response_ns=end,
                evidence_durable_ns=time.monotonic_ns(), metrics=json_value(metrics))
            row["outputs"][name] = metadata
            row["lifecycle"].append({"operation": operation, "owner": owner, "start_ns": begin, "end_ns": end})
            after = transport.observe(owner, stage="after_" + operation)
            event = after["last_execution"]
            if not event["success"] or event["owner"] != owner: raise ValueError("worker execution does not match response")
            metadata.update(worker_event_index=event["index"], visits=event["visits"], worker_event=event)
            return metrics
        finally:
            del value
    async def refuse(name, requested_owner, *, close_control=False):
        request = {"op": "resume", "handle": recipient_handle, "update": "identity"}
        before = transport.events(0)
        control = {"name": name, "owner": owner, "requested_owner": requested_owner,
            "handle": recipient_handle, "request": request, "start_ns": time.monotonic_ns(),
            "before_event_count": before["event_count"], "output_produced": False}
        row["controls"].append(control)
        try:
            value, meta = await transport.execute(requested_owner, **request)
            control["output_produced"] = True
            if torch.is_tensor(value):
                control["unexpected_output"] = write_output(out, row["case_id"] + "_unexpected_" + name, value)
            control["unexpected_metrics"] = json_value(meta)
            del value
        except Exception as exc:
            control.update(exception_type=type(exc).__name__, error=str(exc))
        finally:
            control["end_ns"] = time.monotonic_ns()
            after = transport.events(control["before_event_count"])
            control.update(after_event_count=after["event_count"], worker_events=after["events"])
            if close_control:
                control["close_receipt"] = await transport.close(requested_owner)
                if control["close_receipt"].get("session_id") != requested_owner or control["close_receipt"].get("status") != "success":
                    raise ValueError("negative-control owner close failed")
        if control["output_produced"] or not control.get("exception_type"):
            raise ValueError("negative control was not refused: " + name)
        if any(event["visits"] or event["success"] for event in control["worker_events"]):
            raise ValueError("refused continuation executed model work: " + name)
    try:
        recipient = await execute("capture", scope["inputs"]["recipient_ids"], op="capture", cut=cut_count - 1, role="recipient")
        donor = await execute("donor_capture", scope["inputs"]["donor_ids"], op="capture", cut=cut_count - 1, role="donor")
        recipient_handle, donor_handle = recipient["continuation"]["handle"], donor["continuation"]["handle"]
        validate_handle(recipient_handle); validate_handle(donor_handle)
        row["handles"] = {"recipient": recipient_handle, "donor": donor_handle}
        observe("captured")
        for phase, stage, op in (("IO_WAIT", "parked", "park"), ("COMPUTE", "restored", "restore")):
            begin = time.monotonic_ns()
            receipt = await transport.phase(owner, phase)
            row["lifecycle"].append({"operation": op, "owner": owner, "start_ns": begin,
                "end_ns": time.monotonic_ns(), "receipt": json_value(receipt)})
            observed = observe(stage)
            if not observed["members"] or not observed["records"]: raise ValueError("phase ACK without backing")
            residency = "parked" if stage == "parked" else "resident"
            if any(m["residency"] != residency for m in observed["members"]): raise ValueError("phase ACK without physical transition")
        for operation, update in (("identity", "identity"), ("donor", "donor_all_channels"), ("identity_after", "identity")):
            await execute(operation, op="resume", handle=recipient_handle, update=update,
                **({"donor": donor_handle} if update != "identity" else {}))
            observe(operation)
        await refuse("foreign_owner", owner + "-foreign", close_control=True)
        row["owned_fault"] = transport.drop_backing(owner, recipient_handle)
        if row["owned_fault"].get("owner") != owner or row["owned_fault"].get("released") is not True:
            raise ValueError("owned missing-backing fault did not release a member")
        await refuse("missing_backing", owner)
        row["completed"] = True
    except BaseException as exc:
        row.update(error=repr(exc), traceback=traceback.format_exc())
    finally:
        try:
            begin = time.monotonic_ns()
            row["close"] = await transport.close(owner)
            if row["close"].get("status") != "success" or row["close"].get("session_id") != owner:
                raise ValueError("close owner/status differs")
            row["lifecycle"].append({"operation": "close", "owner": owner, "start_ns": begin, "end_ns": time.monotonic_ns()})
            if row["completed"] and recipient_handle is not None:
                await refuse("stale_handle", owner, close_control=True)
            last = observe("closed")
            if last["members"] or last["records"] or not no_live_session(last) or last["arena_present"]:
                raise ValueError("close left owned resources or a live/incomplete lease")
        except BaseException as exc:
            row.update(completed=False, close_error=repr(exc))
        row["end_ns"] = time.monotonic_ns()
        write_json(Path(out) / (row["case_id"] + ".json"), row)
    return row


async def worker(scope, out):
    import torch
    import transformers
    from .protocol import vmu_policy
    if torch.__version__ != "2.8.0+cu128" or transformers.__version__ != "4.44.2":
        raise ValueError("pinned Torch/Transformers required")
    for name, value in scope["launch"]["worker_env"].items():
        if os.environ.get(name) != value: raise ValueError("worker policy not applied before VMU: " + name)
    before_vmu = memory(torch)
    initial_policy = vmu_policy(scope, total_bytes=before_vmu["driver_total_bytes"],
        initial_free_bytes=before_vmu["driver_free_bytes"])
    if before_vmu["driver_free_bytes"] < scope["resources"]["device_limit_bytes"] + scope["resources"]["device_headroom_bytes"]:
        raise RuntimeError("insufficient independent driver headroom for the selected worker")
    from djinn.server.server import DjinnServer, ServerConfig
    from djinn.server.hybrid_executor import HybridExecutor
    from djinn.server.model_cache_v23 import ModelCacheV23, get_model_cache_v23
    from djinn.server.persistent_state_store import get_persistent_state_store
    from djinn.server.session_manager import get_session_manager
    from djinn.server.semantic_idle_detector import get_activity_tracker
    from djinn.server.gpu_serialization import gpu_execution_guard

    out, ports = Path(out), scope["launch"]["ports"]
    torch.set_num_threads(1)
    events, registrations, loads, resource_failures = [], [], [], []
    stop = threading.Event()
    loop = asyncio.get_running_loop()
    original_execute = HybridExecutor.execute_with_lazy_outputs
    original_register = ModelCacheV23.register_model
    original_load = DjinnServer._load_registration_model_sync

    def loaded(server, model_id, revision=None, hf_access_token=None):
        if model_id != scope["model"]["model_id"] or revision != scope["model"]["revision"]:
            raise ValueError("unscoped model registration request")
        row = {"model_id": model_id, "revision": revision, "start_ns": time.monotonic_ns()}
        loads.append(row)
        try:
            model = original_load(server, model_id, revision, hf_access_token)
            from OSDI_Evaluation.resubmission_replay.whitebox_13b.adapters import observed_model
            row.update(success=True, observed_model=observed_model(model))
            return model
        finally:
            row["end_ns"] = time.monotonic_ns()

    def registered(cache, fingerprint, model, model_id=None):
        row = {"fingerprint": fingerprint, "start_ns": time.monotonic_ns(), "before": memory(torch)}
        registrations.append(row)
        try:
            state = model.state_dict()
            weight_bytes = sum(t.numel()*t.element_size() for t in state.values() if torch.is_tensor(t))
            del state
            row["policy"] = vmu_policy(scope, total_bytes=before_vmu["driver_total_bytes"],
                initial_free_bytes=before_vmu["driver_free_bytes"],
                registration_free_bytes=row["before"]["driver_free_bytes"], weight_bytes=weight_bytes)
            result = original_register(cache, fingerprint, model, model_id)
            row.update(success=bool(result), after=memory(torch))
            if result:
                row["model"] = model_observation(model, cache, cache.vmu)
                placement = row["model"]
                if placement["ring_attached"] or placement["text_key"] is None or placement["text"]["reserved_tail_bytes"]:
                    raise ValueError("resident cell did not use ordinary non-ring Text backing")
                for param in placement["parameters"]:
                    view = param["text_view"]
                    if view is None or any(param[key] != view[key] for key in ("pointer", "shape", "dtype", "stride")):
                        raise ValueError("parameter is not bound to its actual Text view")
            return result
        finally:
            row["end_ns"] = time.monotonic_ns()

    async def executed(executor, model, inputs, *args, **kwargs):
        cache = get_model_cache_v23()
        owner = kwargs.get("session_id", args[0] if args else None)
        row = {"index": len(events), "owner": owner, "request": json_value(inputs.get("_continuation")),
            "visits": [], "forward_contexts": [], "start_ns": time.monotonic_ns(),
            "model": model_observation(model, cache, executor.vmu), "success": False}
        events.append(row)
        with ExitStack() as hooks:
            for index, block in enumerate(model.model.layers):
                def visit(_module, block_args, block_kwargs, index=index):
                    row["visits"].append("block:" + str(index))
                    row["forward_contexts"].append({"block": index, "use_cache": block_kwargs.get("use_cache"),
                        "grad_enabled": torch.is_grad_enabled(), "inference_mode": torch.is_inference_mode_enabled(),
                        "stream": int(torch.cuda.current_stream().cuda_stream),
                        "hidden_shape": list(block_args[0].shape) if block_args else None})
                hooks.callback(block.register_forward_pre_hook(visit, with_kwargs=True).remove)
            for name, module in (("final_norm", model.model.norm), ("lm_head", model.lm_head)):
                hooks.callback(module.register_forward_pre_hook(lambda _m, _a, name=name: row["visits"].append(name)).remove)
            try:
                result = await original_execute(executor, model, inputs, *args, **kwargs)
                row["success"] = True
                return result
            except BaseException as exc:
                row["error"] = repr(exc)
                raise
            finally:
                row.update(end_ns=time.monotonic_ns(), resources=memory(torch))
                write_json(out / "worker_events" / f"{row['index']:04d}.json", row)

    HybridExecutor.execute_with_lazy_outputs = executed
    ModelCacheV23.register_model = registered
    DjinnServer._load_registration_model_sync = loaded
    server = None
    sampler = None
    try:
        server = DjinnServer(ServerConfig(node_id="whitebox13b", control_port=ports["control"], data_port=ports["data"],
            registration_attention_implementation="eager", registration_dtype="float16"))
        await server.start()
        bound_ports = sorted({sock.getsockname()[1] for sock in server.tcp_server.sockets})
        if bound_ports != [ports["data"]]: raise RuntimeError("worker fell back from its frozen data port")
        tracker = get_activity_tracker(); tracker.stop(); tracker.enabled = False
        store, manager = get_persistent_state_store(), get_session_manager()
        state = StateObserver(store, manager)
        if store.host_capacity_bytes != scope["resources"]["host_state_capacity_bytes"]:
            raise ValueError("worker persistent-host budget differs")
        observation_index = 0
        async def observe(command):
            nonlocal observation_index
            if command["op"] == "stop": stop.set(); return {"stopped": True}
            async with gpu_execution_guard(phase="whitebox13b_observation"):
                if command["op"] == "events":
                    start = command["start"]
                    if type(start) is not int or not 0 <= start <= len(events): raise ValueError("invalid event offset")
                    return {"event_count": len(events), "events": events[start:]}
                if command["op"] == "drop_backing":
                    owner = command["owner"]
                    owners = {f"whitebox-public-cut-{cut:02d}" for cut in scope["launch"]["selected_cuts"]}
                    if owner not in owners: raise ValueError("fault requires a selected disposable owner")
                    service = getattr(store, "_continuation_executor", None)
                    record = service._records[command["handle"]["id"]]
                    if record.owner != owner or record.role != "recipient": raise ValueError("foreign fault target")
                    key = next(iter(record.versions))
                    return {"owner": owner, "handle": command["handle"], "state_id": key,
                        "released": store.release(state_id=key, session_id=owner), "monotonic_ns": time.monotonic_ns()}
                if command["op"] != "stats": raise ValueError("observer cannot execute models")
                begin = time.monotonic_ns()
                torch.cuda.synchronize()
                row = state.snapshot(command["owner"], stage=command["stage"])
                row.update(index=observation_index, observation_start_ns=begin, resources=memory(torch),
                    last_execution=events[-1] if events else None,
                    registrations=registrations, loads=loads, automatic_idle_detection=tracker.enabled)
                row["observation_end_ns"] = time.monotonic_ns()
                write_json(out / "worker_state" / f"{observation_index:04d}.json", row)
                observation_index += 1
                return row

        async def sample():
            with (out / "worker_resources.jsonl").open("x") as log:
                while not stop.is_set():
                    observed = memory(torch)
                    log.write(json.dumps({"monotonic_ns": time.monotonic_ns(), **observed}) + "\n"); log.flush()
                    try: check_resources(scope, observed)
                    except Exception as exc:
                        resource_failures.append({"error": repr(exc), "resources": observed, "monotonic_ns": time.monotonic_ns()})
                        stop.set()
                        break
                    await asyncio.sleep(.25)
        sampler = asyncio.create_task(sample())
        def diagnostic():
            try:
                with Listener(("127.0.0.1", ports["observer"]), authkey=AUTH) as listener:
                    write_json(out / "ready.json", {"pid": os.getpid(), "scope_sha256": scope_hash(scope),
                        "ports": ports, "device_name": torch.cuda.get_device_name(), "resources": memory(torch),
                        "vmu": manager.vmu.get_stats(), "automatic_idle_detection": tracker.enabled,
                        "actual_tcp_ports": bound_ports,
                        "before_vmu": before_vmu, "initial_policy": initial_policy,
                        "persistent_host_capacity_bytes": store.host_capacity_bytes,
                        "environment": {key: os.environ.get(key) for key in list(scope["launch"]["worker_env"]) + [
                            "DJINN_PERSISTENT_HOST_CAPACITY_GB", "DJINN_SESSION_LEASE_TIMEOUT_SECONDS", "HF_HUB_OFFLINE"]},
                        "torch": torch.__version__, "transformers": transformers.__version__})
                    with listener.accept() as conn:
                        while not stop.is_set():
                            try: command = conn.recv()
                            except EOFError: stop.set(); break
                            try:
                                result = asyncio.run_coroutine_threadsafe(observe(command), loop).result(timeout=120)
                                conn.send({"ok": True, "result": result})
                            except Exception as exc:
                                conn.send({"ok": False, "error": repr(exc)})
            except BaseException as exc:
                write_json(out / "observer_failure.json", {"error": repr(exc), "traceback": traceback.format_exc()})
                stop.set()
        threading.Thread(target=diagnostic, daemon=True).start()
        while not stop.is_set(): await asyncio.sleep(.05)
        final_leases = lease_inventory(manager)
        live_sessions = [owner for owner, lease in final_leases.items()
            if not no_live_session({"owner": owner, "session_present": True, "lease": lease})]
        write_json(out / "worker_final.json", {"scope_sha256": scope_hash(scope), "events": events,
            "registrations": registrations, "loads": loads, "store": store.stats(),
            "sessions": list(final_leases), "session_leases": final_leases,
            "live_sessions": live_sessions,
            "session_inventory_scope": "includes CLEANED epoch-fence metadata; not a live-resource count",
            "resources": memory(torch), "pid": os.getpid(),
            "resource_failures": resource_failures})
        if resource_failures: raise RuntimeError("worker resource gate failed")
        if live_sessions: raise RuntimeError("worker stopped with live/incomplete session leases")
    finally:
        stop.set()
        if sampler is not None: await sampler
        try:
            if server is not None: await asyncio.wait_for(server.stop(), timeout=60)
        finally:
            HybridExecutor.execute_with_lazy_outputs = original_execute
            ModelCacheV23.register_model = original_register
            DjinnServer._load_registration_model_sync = original_load


def make_ghost(scope):
    """Use the explicit existing ghost constructor for a manifest-bound local fixture.

    The public HF interception intentionally refuses client-local paths and
    local_files_only=True. Neither restriction is bypassed globally. A generated
    checkpoint uses a named research adapter; real Hub models use interception.
    """
    import transformers
    from .protocol import validate_scope
    from .support import validate_config
    if os.environ.get("HF_HUB_OFFLINE") != "1": raise RuntimeError("offline-only ghost acquisition required")
    validate_scope(scope, require_files=True); validate_config(scope)
    if scope["model"]["identity_kind"] == "local-generated":
        from djinn.core.ghost_loader import create_hf_ghost_model
        config = transformers.AutoConfig.from_pretrained(scope["model"]["snapshot"], local_files_only=True)
        if getattr(config, "_commit_hash", None) is not None: raise ValueError("local fixture must not claim an HF commit")
        ghost = create_hf_ghost_model(scope["model"]["model_id"], task="causal-lm", revision=None, config_dict=config.to_dict())
        ghost.config = config
        return ghost
    return transformers.AutoModelForCausalLM.from_pretrained(scope["model"]["model_id"], revision=scope["model"]["revision"])


async def client(scope, out):
    import torch
    import transformers
    import djinn
    from djinn.core.enhanced_model_manager import get_model_manager
    from OSDI_Evaluation.resubmission_replay.whitebox_13b.adapters import DjinnTransport
    if torch.cuda.device_count() or torch.cuda.is_initialized(): raise RuntimeError("GPU-free client required")
    out, ports = Path(out), scope["launch"]["ports"]
    report = {"schema": SCHEMA, "arm": "public", "scope": scope, "scope_sha256": scope_hash(scope),
        "completed": False, "rows": [], "start_ns": time.monotonic_ns(), "performance_comparison": False,
        "client_visible_gpus": 0, "client_cuda_initialized": False, "transport": "real_Djinn_wire",
        "cleanup_scope": "no live owned tensor/session resources; inert epoch tombstones retained"}
    conn = Client(("127.0.0.1", ports["observer"]), authkey=AUTH)
    def diagnostic(command):
        conn.send(command)
        if not conn.poll(120): raise TimeoutError("worker observation timeout")
        response = conn.recv()
        if response.get("ok") is not True: raise RuntimeError("worker observation refused: " + repr(response))
        return response["result"]
    def observed(owner, *, stage):
        return diagnostic({"op": "stats", "owner": owner, "stage": stage})
    try:
        started = await djinn.init_async(server_address=f"127.0.0.1:{ports['data']}", auto_connect=True, intercept_huggingface=True)
        if started.get("status") != "success": raise RuntimeError("client connection failed")
        ghost = make_ghost(scope)
        ghost_meta = getattr(ghost, "_djinn_ghost_metadata", None)
        if (not isinstance(ghost_meta, dict) or ghost_meta.get("ghost") is not True
                or list(ghost.parameters()) or list(ghost.buffers())):
            raise RuntimeError("client materialized a model instead of a weight-free ghost")
        report["client_model"] = {"class": type(ghost).__name__, "ghost": True,
            "model_id": ghost_meta.get("model_id"), "revision": ghost_meta.get("revision"),
            "parameter_count": 0, "buffer_count": 0,
            "identity_kind": scope["model"]["identity_kind"]}
        manager = get_model_manager()
        begin = time.monotonic_ns()
        fingerprint = await manager.register_model(ghost)
        report["registration"] = {"fingerprint": fingerprint, "start_ns": begin, "end_ns": time.monotonic_ns()}
        report["registered"] = observed("no-owner", stage="registered")
        transport = DjinnTransport(manager, ghost, scope, phase=djinn.signal_phase_async,
            close=djinn.close_session_async, observe=observed)
        transport.events = lambda start: diagnostic({"op": "events", "start": start})
        transport.drop_backing = lambda owner, handle: diagnostic({"op": "drop_backing", "owner": owner, "handle": handle})
        for cut in scope["launch"]["selected_cuts"]:
            row = await run_case(scope, transport, out, cut)
            report["rows"].append(row)
            if not row["completed"]: raise RuntimeError("public cut failed: " + row["case_id"])
            check_resources(scope, memory(), client=True)
        report["final"] = observed("no-owner", stage="final")
        report["completed"] = True
    except BaseException as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc())
    finally:
        report.update(end_ns=time.monotonic_ns(), memory=memory(), client_cuda_initialized=torch.cuda.is_initialized(),
            pid=os.getpid(), worker_final_file="worker_final.json", ready_file="ready.json")
        try:
            write_json(out / "report.json", report)
        finally:
            try:
                conn.send({"op": "stop"})
                if conn.poll(120): conn.recv()
            finally: conn.close()
            write_json(out / "client_tail.json", {"memory": memory(), "end_ns": time.monotonic_ns()})
    check_resources(scope, memory(), client=True)
    return 0 if report["completed"] else 2


def preflight_ports(scope):
    """Refuse conflicting worker, client, result, or observer endpoints."""
    ports = scope["launch"]["ports"]
    actual_ports = set(ports.values()) | {ports["control"] + 2000, ports["data"] + 2000,
        ports["control"] + 10, ports["data"] + 10, ports["control"] + 2010, ports["data"] + 2010}
    if len(actual_ports) != 9 or any(port > 65535 for port in actual_ports):
        raise ValueError("derived client/result ports conflict with the frozen ports")
    for port in actual_ports:
        with socket.socket() as sock: sock.bind(("127.0.0.1", port))


def run(scope_path, out):
    from OSDI_Evaluation.resubmission_continuation.evidence import seal
    from .support import snapshot, source_boundary
    from .protocol import validate_scope
    scope, out = load_scope(scope_path), Path(out)
    extra = list(Path(__file__).parent.glob("*.py"))
    extra += list(Path(__file__).parent.parent.joinpath("whitebox_13b").glob("*.py"))
    extra += list((REPO / "djinn").rglob("*.py")) + [Path(scope_path)]
    snapshot(out, extra=extra)
    write_json(out / "scope.json", scope)
    for name in ("worker_events", "worker_state"): (out / name).mkdir()
    ports = scope["launch"]["ports"]
    env = dict(os.environ, **scope["launch"]["worker_env"])
    # All selected payloads are local. Do not put inherited Hub credentials in
    # an otherwise unnecessary registration request or captured wire metadata.
    for name in ("HUGGINGFACE_HUB_TOKEN", "HF_TOKEN"):
        env.pop(name, None)
    env.update(HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
        DJINN_PERSISTENT_HOST_CAPACITY_GB=str(scope["resources"]["host_state_capacity_bytes"] / 1024**3),
        DJINN_WHITEBOX_CHILD_SCOPE=scope_hash(scope), DJINN_MODEL_REGISTRATION_TIMEOUT_S=str(scope["launch"]["deadline_s"]),
        DJINN_SESSION_LEASE_TIMEOUT_SECONDS=str(scope["launch"]["deadline_s"] + 300),
        GENIE_CONTROL_PORT=str(ports["control"]), GENIE_DATA_PORT=str(ports["data"]))
    common = ["--scope", str(out.resolve() / "scope.json"), "--out", str(out.resolve())]
    command = [sys.executable, "-B", "-m", "OSDI_Evaluation.resubmission_replay.whitebox_13b_actual.public"]
    child, code = None, 2
    try:
        preflight_ports(scope)
        with (out / "worker.log").open("x") as log:
            child = subprocess.Popen(command + ["worker"] + common, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=REPO)
            deadline = time.monotonic() + scope["launch"]["deadline_s"]
            while not (out / "ready.json").exists():
                if child.poll() is not None or time.monotonic() > deadline: raise RuntimeError("worker startup failed")
                time.sleep(.1)
            with (out / "client.log").open("x") as client_log:
                result = subprocess.run(command + ["client"] + common,
                    env=dict(env, CUDA_VISIBLE_DEVICES="", GENIE_CONTROL_PORT=str(ports["control"] + 10), GENIE_DATA_PORT=str(ports["data"] + 10)),
                    stdout=client_log, stderr=subprocess.STDOUT, cwd=REPO,
                    timeout=max(1, deadline - time.monotonic()))
            child.wait(timeout=70)
            code = 0 if result.returncode == child.returncode == 0 else 2
            write_json(out / "exit.json", {"client": result.returncode, "worker": child.returncode, "returncode": code})
    except BaseException as exc:
        write_json(out / "run_failure.json", {"error": repr(exc), "traceback": traceback.format_exc()})
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try: child.wait(timeout=10)
            except subprocess.TimeoutExpired: child.kill(); child.wait(timeout=10)
        boundary = source_boundary(out)
        write_json(out / "source_boundary.json", boundary)
        if not boundary["unchanged"]: code = 2
        checkpoint_boundary = {"unchanged": False, "manifest": scope["checkpoint_manifest"]}
        try:
            validate_scope(scope, require_files=True)
            checkpoint_boundary["unchanged"] = True
        except Exception as exc:
            checkpoint_boundary["error"] = repr(exc)
            code = 2
        write_json(out / "checkpoint_boundary.json", checkpoint_boundary)
        size = sum(path.stat().st_size for path in out.rglob("*") if path.is_file())
        write_json(out / "capture_bytes.json", {"observed_before_manifest_bytes": size,
            "limit_bytes": scope["resources"]["evidence_limit_bytes"], "within_limit": size <= scope["resources"]["evidence_limit_bytes"]})
        if size > scope["resources"]["evidence_limit_bytes"]: code = 2
        seal(out)
    return code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("run", "worker", "client", "dry-run"))
    parser.add_argument("--scope", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--i-have-gpu-approval", action="store_true")
    args = parser.parse_args(argv)
    scope = load_scope(args.scope)
    if args.role == "dry-run":
        print(json.dumps({"scope_sha256": scope_hash(scope), "gpu_executed": False, "qualified": False}))
        return 0
    if args.out is None: parser.error("fresh capture directory required")
    if args.role == "run":
        if not args.i_have_gpu_approval: parser.error("main scheduling and external resource guard required")
        return run(args.scope, args.out)
    if os.environ.get("DJINN_WHITEBOX_CHILD_SCOPE") != scope_hash(scope):
        parser.error("worker/client are private main-owned acquisition subprocesses")
    if args.role == "worker":
        asyncio.run(worker(scope, args.out)); return 0
    return asyncio.run(client(scope, args.out))


if __name__ == "__main__":
    raise SystemExit(main())
