"""Standalone native/retained GPU acquisition; imports no Djinn runtime.

Main owns checkpoint/source capture, scheduling and sealing. Native references
include diagnostic cut hooks/clones and are not a latency baseline. All returned
outputs are complete CPU tensors; no generated-token or last-token substitute.
"""
from __future__ import annotations

from contextlib import ExitStack
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
import traceback
import weakref

import torch

from OSDI_Evaluation.resubmission_continuation.baseline import RetainedWorker, Checkpoint, tensors
from OSDI_Evaluation.resubmission_continuation.reference import full_reference

OUTPUT_STAGES = ("native_identity_1", "native_identity_2", "native_donor_capture",
    "native_donor_1", "native_donor_2", "retained_capture", "retained_donor_capture",
    "retained_identity", "retained_donor", "retained_identity_after")
PHASES = ("captured", "parked", "restored", "identity", "donor", "identity_after")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
        allow_nan=False).encode()).hexdigest()


def _sync(device):
    if device.type == "cuda":
        torch.cuda.current_stream(device).synchronize()


def memory(device):
    status = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        name, _, tail = line.partition(":")
        if name in ("VmRSS", "VmHWM"):
            status[name] = int(tail.split()[0])*1024
    result = {"at_ns": time.monotonic_ns(), "rss_bytes": status["VmRSS"],
        "peak_rss_bytes": status["VmHWM"], "cuda_allocated_bytes": None,
        "cuda_reserved_bytes": None, "cuda_peak_allocated_bytes": None,
        "cuda_peak_reserved_bytes": None, "driver_free_bytes": None, "driver_total_bytes": None}
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        result.update(cuda_allocated_bytes=torch.cuda.memory_allocated(device),
            cuda_reserved_bytes=torch.cuda.memory_reserved(device),
            cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
            cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
            driver_free_bytes=free, driver_total_bytes=total)
    return result


def _caps(scope, observed, *, host_state_bytes=0):
    limits = scope["resources"]
    _require(0 < observed["rss_bytes"] <= observed["peak_rss_bytes"] <= limits["worker_host_limit_bytes"],
        "native/retained host process cap exceeded")
    _require(host_state_bytes <= limits["host_state_capacity_bytes"], "retained host-state cap exceeded")
    if observed["cuda_allocated_bytes"] is not None:
        _require(observed["cuda_peak_allocated_bytes"] <= limits["device_limit_bytes"]
            and observed["cuda_peak_reserved_bytes"] <= limits["device_limit_bytes"], "own CUDA allocation/reservation cap exceeded")
        _require(observed["driver_free_bytes"] >= limits["device_headroom_bytes"], "driver/peer headroom gate failed")


def observe(model, fn):
    visits = []
    modules = [(f"block:{i}", block) for i, block in enumerate(model.model.layers)]
    modules += [("final_norm", model.model.norm), ("lm_head", model.lm_head)]
    with ExitStack() as hooks:
        for name, module in modules:
            hooks.callback(module.register_forward_pre_hook(lambda _m, _a, name=name: visits.append(name)).remove)
        result = fn()
    return result, visits


def observed_model(model):
    config = model.config
    parameters = list(model.parameters())
    return {"class": type(model).__name__, "architecture": config.model_type,
        "layers": len(model.model.layers), "hidden_size": config.hidden_size,
        "intermediate_size": config.intermediate_size, "vocab_size": config.vocab_size,
        "num_attention_heads": config.num_attention_heads, "num_key_value_heads": config.num_key_value_heads,
        "pretraining_tp": config.pretraining_tp, "attention": config._attn_implementation,
        "parameter_dtype": str(parameters[0].dtype), "device": str(parameters[0].device),
        "parameter_dtypes": sorted({str(p.dtype) for p in parameters}),
        "parameter_devices": sorted({str(p.device) for p in parameters}),
        "parameter_count": len(parameters),
        "parameter_numel": sum(p.numel() for p in parameters),
        "training_modules": sum(module.training for module in model.modules()),
        "revision": getattr(config, "_commit_hash", None),
        "config_sha256": hashlib.sha256(config.to_json_string().encode()).hexdigest()}


def validate_model(scope, model, device):
    import transformers
    observed = observed_model(model)
    _require(transformers.__version__ == "4.44.2", "pinned Transformers4.44.2 required")
    for key in ("architecture", "layers", "hidden_size", "intermediate_size", "vocab_size",
                "num_attention_heads", "num_key_value_heads", "pretraining_tp"):
        _require(observed[key] == scope["model"][key], "loaded model geometry differs: " + key)
    _require(observed["class"] == "LlamaForCausalLM" and observed["training_modules"] == 0,
        "named eval Llama model required")
    _require(observed["parameter_dtypes"] == ["torch."+scope["execution"]["parameter_dtype"]]
        and observed["parameter_devices"] == [str(device)] and observed["attention"] == "eager",
        "actual parameter precision/device/attention differs")
    _require(not torch.is_autocast_enabled(), "ambient CUDA autocast is outside the scope")
    return observed


def _walk(value, path=""):
    if torch.is_tensor(value):
        yield path, value
    elif isinstance(value, dict):
        for key, item in value.items(): yield from _walk(item, path+"."+str(key))
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value): yield from _walk(item, path+"."+str(index))
    elif value is not None and type(value) not in (str, int, bool, float):
        raise ValueError("unsupported retained context member")


def _storage(value):
    storage = value.untyped_storage()
    return {"storage_id": str(storage._cdata), "data_ptr": storage.data_ptr(),
        "device": str(value.device), "bytes": storage.nbytes(), "pinned": bool(value.is_pinned())}


def _member(name, value, owner, role, residency):
    # Full-value diagnostic copies are outside the stage clocks. Host-only
    # authoritative images are read on CPU, not reconstructed from GPU values.
    data = value.detach().to("cpu").contiguous().view(torch.uint8).numpy()
    storage = value.untyped_storage()
    return {"name": name, "paths": [name], "owner": owner, "role": role, "version": None,
        "shape": list(value.shape), "dtype": str(value.dtype), "bytes": value.numel()*value.element_size(),
        "content_sha256": hashlib.sha256(memoryview(data)).hexdigest(), "device": str(value.device),
        "storage_id": str(storage._cdata), "storage_data_ptr": storage.data_ptr(),
        "tensor_data_ptr": value.data_ptr(), "storage_bytes": storage.nbytes(),
        "storage_offset": value.storage_offset(), "stride": list(value.stride()),
        "pinned": bool(value.is_pinned()), "residency": residency}


class RetainedLlama(RetainedWorker):
    """Standalone capable immutable worker; no Djinn import or frontend tax.

    Adapted from the frozen CPU-qualified lifecycle, with actual pinned staging
    and asynchronous per-owner copies followed by one completion barrier.
    Immutable resident model weights need no duplicate authoritative host copy.
    """
    def __init__(self, model, identity):
        super().__init__(model, identity)
        _require(self.kind == "llama", "Llama-only retained adapter")
        self.roles, self.host_images, self.parked = {}, {}, set()
        self.transfer_bytes = {"park_d2h": 0, "restore_h2d": 0, "cpu_fixture_copy": 0}

    @torch.no_grad()
    def capture(self, owner, ids, cut, *, role="recipient", **extra):
        _require(role in ("recipient", "donor"), "unknown checkpoint role")
        if role == "recipient":
            output, handle = super().capture(owner, ids, cut, **extra)
        else:
            self._inputs(ids, extra)
            _require(type(cut) is int and 0 <= cut < len(self.blocks), "invalid donor cut")
            state = {"context": {}}
            def capture(_module, _args, value):
                _require("hidden" not in state, "duplicate donor cut")
                state["hidden"] = value[0][:, -1:, :].detach().clone()
            hook = self.blocks[cut].register_forward_hook(capture)
            try: output = self.forward(ids, **extra)
            finally: hook.remove()
            _require("hidden" in state, "missing donor capture")
            _sync(self.device)
            handle = f"checkpoint-{self.next_handle}"
            self.next_handle += 1
            self.states[handle] = Checkpoint(owner, self.model_identity, cut, state)
        self.roles[handle] = role
        return output, handle

    def _transfer_tree(self, value, *, to_host, memo=None):
        memo = {} if memo is None else memo
        if torch.is_tensor(value):
            if id(value) not in memo:
                if to_host:
                    target = torch.empty_like(value, device="cpu", pin_memory=self.device.type == "cuda")
                    target.copy_(value, non_blocking=self.device.type == "cuda")
                else:
                    _require(value.device.type == "cpu" and (self.device.type != "cuda" or value.is_pinned()),
                        "authoritative backing must be pinned CPU memory")
                    target = value.to(self.device, non_blocking=self.device.type == "cuda", copy=True)
                memo[id(value)] = target
                kind = ("park_d2h" if to_host else "restore_h2d") if self.device.type == "cuda" else "cpu_fixture_copy"
                self.transfer_bytes[kind] += value.numel()*value.element_size()
            return memo[id(value)]
        if isinstance(value, dict): return {k: self._transfer_tree(v, to_host=to_host, memo=memo) for k,v in value.items()}
        if isinstance(value, (tuple, list)): return type(value)(self._transfer_tree(v, to_host=to_host, memo=memo) for v in value)
        if value is None or type(value) in (str, int, bool, float): return value
        raise ValueError("unsupported retained copy context")

    @torch.no_grad()
    def park_owner(self, owner):
        pending = []
        for handle, record in self.states.items():
            if record.owner != owner: continue
            if handle not in self.host_images:
                self.host_images[handle] = self._transfer_tree(record.state, to_host=True)
            pending.append(handle)
        _sync(self.device)
        for handle in pending:
            self.states[handle].state = self.host_images[handle]
            self.parked.add(handle)
        return self.stats(owner)

    @torch.no_grad()
    def restore_owner(self, owner):
        pending = {}
        for handle in self.parked:
            record = self._get(owner, handle) if self.states[handle].owner == owner else None
            if record is None: continue
            _require(handle in self.host_images, "authoritative retained host image missing")
            pending[handle] = self._transfer_tree(self.host_images[handle], to_host=False)
        _sync(self.device)
        for handle, state in pending.items():
            self.states[handle].state = state
            self.parked.remove(handle)
        return self.stats(owner)

    @torch.no_grad()
    def resume(self, owner, handle, *, update="identity", donor=None):
        checkpoint = self._get(owner, handle)
        _require(self.roles[handle] == "recipient" and handle not in self.parked, "recipient not restored")
        _require(update in ("identity", "donor_all_channels"), "unknown update")
        hidden = checkpoint.state["hidden"].clone()
        if update == "donor_all_channels":
            source = self._get(owner, donor)
            _require(self.roles[donor] == "donor" and donor not in self.parked and source.cut == checkpoint.cut,
                "donor role/cut/residency differs")
            _require(source.state["hidden"].shape == (hidden.shape[0], 1, hidden.shape[-1])
                and source.state["hidden"].dtype == hidden.dtype, "donor shape/precision differs")
            hidden[:, -1:, :].copy_(source.state["hidden"])
        else:
            _require(donor is None, "identity must not consume donor")
        _require(set(checkpoint.state["context"]) == set(range(checkpoint.cut+1, len(self.blocks))), "incomplete suffix context")
        for index in range(checkpoint.cut+1, len(self.blocks)):
            args, kwargs = checkpoint.state["context"][index]
            _require(kwargs.get("use_cache") is False, "context cache mode differs")
            hidden = self.blocks[index](hidden, *args, **kwargs)[0]
        return self.model.lm_head(self.model.model.norm(hidden)).float()

    def owned_tensors(self, owner):
        for handle, record in self.states.items():
            if record.owner == owner:
                yield from tensors(record.state)
                if handle in self.host_images: yield from tensors(self.host_images[handle])

    def snapshot(self, owner):
        _sync(self.device)
        records, members, host_members = [], [], []
        current, authoritative, all_owned = {}, {}, {}
        images, parked = [], []
        for handle, record in sorted(self.states.items(), key=lambda pair: self.roles[pair[0]]):
            if record.owner != owner: continue
            role = self.roles[handle]
            records.append({"handle": handle, "owner": owner, "role": role,
                "cut": record.cut, "model_identity": record.model_identity})
            if handle in self.parked: parked.append(handle)
            trees = [(record.state, members, current, "parked" if handle in self.parked else "resident")]
            if handle in self.host_images:
                images.append(handle)
                trees.append((self.host_images[handle], host_members, authoritative, "authoritative_host"))
            for tree, destination, inventory, residency in trees:
                known = {}
                for path, value in _walk(tree):
                    name = role+path
                    if id(value) in known:
                        known[id(value)]["paths"].append(name)
                        continue
                    if residency == "authoritative_host":
                        _require(value.device.type == "cpu", "authoritative image is not on host")
                    item = _member(name, value, owner, role, residency)
                    known[id(value)] = item
                    destination.append(item)
                    storage = _storage(value)
                    key = (storage["device"], storage["storage_id"])
                    inventory[key] = all_owned[key] = storage
        byte_sum = lambda rows, host: sum(row["bytes"] for row in rows.values() if (row["device"] == "cpu") is host)
        return {"owner": owner, "epoch": None, "epoch_scope": "not_exercised_by_closed_capture_protocol",
            "records": records, "members": sorted(members, key=lambda row: row["name"]),
            "authoritative_host_members": sorted(host_members, key=lambda row: row["name"]),
            "current_storage": list(current.values()), "authoritative_host_storage": list(authoritative.values()),
            "all_owned_storage": list(all_owned.values()), "immutable_host_images": len(images),
            "parked_handles": sorted(parked), "current_device_bytes": byte_sum(current, False),
            "current_host_bytes": byte_sum(current, True), "authoritative_host_bytes": byte_sum(authoritative, True),
            "all_owned_device_bytes": byte_sum(all_owned, False), "all_owned_host_bytes": byte_sum(all_owned, True),
            "physical_scope": "cuda_observed" if self.device.type == "cuda" else "cpu_unit_fixture",
            "transfer_bytes": dict(self.transfer_bytes), "memory": memory(self.device)}

    def stats(self, owner):
        result = super().stats(owner)
        result.update(accounting_scope="current_state_only_excludes_separate_authoritative_host_images",
            transfer_bytes=dict(self.transfer_bytes))
        return result

    def close(self, owner):
        _sync(self.device)
        for handle in [h for h, record in self.states.items() if record.owner == owner]:
            self.host_images.pop(handle, None)
            self.roles.pop(handle, None)
            self.parked.discard(handle)
        return super().close(owner)


def acquire_cut(scope, model, out, cut_count):
    """Real model operations; CPU callers are explicitly unit fixtures, not GPU evidence."""
    out, device = Path(out), next(model.parameters()).device
    case_id, cut = f"cut-{cut_count:02d}", cut_count-1
    owner = "whitebox-"+case_id
    worker = RetainedLlama(model, _fingerprint(scope["model"]))
    row = {"case_id": case_id, "owner": owner, "cut_count": cut_count, "cut_zero_based": cut,
        "model_identity": scope["model"], "observed_model": observed_model(model),
        "outputs": {}, "states": {"retained": {}}, "lifecycle": [], "controls": [],
        "endpoint": scope["endpoint"], "capture_semantics": scope["capture_semantics"],
        "start_ns": time.monotonic_ns(), "diagnostics_outside_stage_clocks": True,
        "physical_scope": "cuda_observed" if device.type == "cuda" else "cpu_unit_fixture"}
    inputs = {"input_ids": torch.tensor([scope["inputs"]["recipient_ids"]], dtype=torch.long, device=device),
        "attention_mask": torch.tensor([scope["inputs"]["attention_mask"]], dtype=torch.long, device=device),
        "position_ids": torch.tensor([scope["inputs"]["position_ids"]], dtype=torch.long, device=device)}
    donor_ids = torch.tensor([scope["inputs"]["donor_ids"]], dtype=torch.long, device=device)
    extra = {key: value for key, value in inputs.items() if key != "input_ids"}
    output_refs, owned_refs = [], []

    def saved(stage, fn, *, operation=None):
        _require(all(ref() is None for ref in output_refs), "a prior full output is still live")
        before = memory(device)
        _caps(scope, before)
        events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) if device.type == "cuda" else None
        start = time.monotonic_ns()
        if events: events[0].record(torch.cuda.current_stream(device))
        result, visits = observe(model, fn)
        if events:
            events[1].record(torch.cuda.current_stream(device)); events[1].synchronize()
        ready = time.monotonic_ns()
        value, auxiliary = result if isinstance(result, tuple) else (result, None)
        _require(torch.is_tensor(value), "model did not produce a tensor")
        output_refs.append(weakref.ref(value))
        cpu = value.detach().to("cpu", copy=True).contiguous()
        materialized = time.monotonic_ns()
        path = out/f"{case_id}_{stage}.pt"
        with path.open("xb") as stream:
            torch.save(cpu, stream); stream.flush(); os.fsync(stream.fileno())
        directory_fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
        try: os.fsync(directory_fd)
        finally: os.close(directory_fd)
        row["outputs"][stage] = {"tensor_file": path.name, "input_kind": "donor" if stage.endswith("donor_capture") else "recipient",
            "shape": list(cpu.shape), "dtype": str(cpu.dtype), "bytes": cpu.numel()*cpu.element_size(),
            "visits": visits, "start_ns": start, "output_ready_ns": ready,
            "cpu_materialized_ns": materialized, "evidence_durable_ns": time.monotonic_ns(),
            "gpu_event_ms": events[0].elapsed_time(events[1]) if events else None,
            "gpu_event_scope": "current_stream_span_including_host_launch_gaps_not_pure_kernel_time",
            "reference_only": stage.startswith("native"), "client_response_ns": None,
            "transport": "in_process_native_or_retained", "grad_enabled": torch.is_grad_enabled(),
            "memory_before": before, "memory_after": memory(device),
            "output_d2h_payload_bytes": cpu.numel()*cpu.element_size() if device.type == "cuda" else 0}
        if operation:
            row["lifecycle"].append({"arm": "retained", "operation": operation, "owner": owner,
                "start_ns": start, "end_ns": ready})
        return auxiliary

    def phase(operation, fn):
        start = time.monotonic_ns()
        receipt = fn()
        row["lifecycle"].append({"arm": "retained", "operation": operation, "owner": owner,
            "start_ns": start, "end_ns": time.monotonic_ns(), "receipt": receipt})

    def state(name):
        snapshot = worker.snapshot(owner)
        row["states"]["retained"][name] = snapshot
        _caps(scope, snapshot["memory"], host_state_bytes=snapshot["authoritative_host_bytes"])

    def refusal(name, fn, requested_owner):
        visits, error, kind, produced = [], None, None, False
        with ExitStack() as hooks:
            for index, block in enumerate(model.model.layers):
                hooks.callback(block.register_forward_pre_hook(lambda _m, _a, index=index: visits.append(f"block:{index}")).remove)
            for label, module in (("final_norm", model.model.norm), ("lm_head", model.lm_head)):
                hooks.callback(module.register_forward_pre_hook(lambda _m, _a, label=label: visits.append(label)).remove)
            start = time.monotonic_ns()
            try:
                fn(); produced = True
            except Exception as exc:
                error, kind = str(exc), type(exc).__name__
        row["controls"].append({"name": name, "owner": owner, "requested_owner": requested_owner,
            "handle": recipient_handle, "request": {"op": "resume", "handle": recipient_handle, "update": "identity"},
            "error": error, "exception_type": kind, "output_produced": produced,
            "visits": visits, "start_ns": start, "end_ns": time.monotonic_ns()})

    try:
        with torch.no_grad():
            for stage in ("native_identity_1", "native_identity_2"):
                saved(stage, lambda: full_reference(model, inputs["input_ids"], cut, inputs=extra))
            hidden = saved("native_donor_capture", lambda: full_reference(model, donor_ids, cut, inputs=extra))
            donor = hidden[:, -1:, :].detach().clone()
            del hidden
            for stage in ("native_donor_1", "native_donor_2"):
                saved(stage, lambda: full_reference(model, inputs["input_ids"], cut, inputs=extra, donor=donor, update="donor_all_channels"))
            del donor
            recipient_handle = saved("retained_capture", lambda: worker.capture(owner, inputs["input_ids"], cut, **extra), operation="capture")
            donor_handle = saved("retained_donor_capture", lambda: worker.capture(owner, donor_ids, cut, role="donor", **extra), operation="donor_capture")
            row["handles"] = {"retained_recipient": recipient_handle, "retained_donor": donor_handle}
            state("captured")
            _require(all(ref() is None for ref in output_refs), "output retained into park interval")
            gpu_refs = [weakref.ref(value) for value in worker.owned_tensors(owner) if value.device.type == "cuda"]
            _sync(device)
            row["parking"] = {"prepark_gpu_tensor_refs_observed": len(gpu_refs), "before": memory(device)}
            phase("park", lambda: worker.park_owner(owner))
            _sync(device)
            row["parking"].update(postpark_gpu_tensor_refs_alive=sum(ref() is not None for ref in gpu_refs), after=memory(device))
            state("parked")
            phase("restore", lambda: worker.restore_owner(owner))
            state("restored")
            for suffix, update in (("identity", "identity"), ("donor", "donor_all_channels"), ("identity_after", "identity")):
                saved("retained_"+suffix, lambda update=update: worker.resume(owner, recipient_handle, update=update,
                    **({"donor": donor_handle} if update != "identity" else {})), operation=suffix)
                state(suffix)
            owned_refs = [weakref.ref(value) for value in worker.owned_tensors(owner)]
            refusal("foreign_owner", lambda: worker.resume("foreign-"+owner, recipient_handle), "foreign-"+owner)
    except BaseException as exc:
        row.update(error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        try:
            phase("close", lambda: worker.close(owner))
        except BaseException as exc:
            row["close_error"] = repr(exc)
        gc.collect(); _sync(device)
        row["cleanup"] = {"owner": owner, "retained_states": len(worker.states),
            "retained_host_images": len(worker.host_images), "parked_handles": len(worker.parked),
            "observed_tensor_refs": len(owned_refs), "live_tensor_refs": sum(ref() is not None for ref in owned_refs),
            "observed_output_refs": len(output_refs), "live_output_refs": sum(ref() is not None for ref in output_refs),
            "memory": memory(device)}
        row["end_ns"] = time.monotonic_ns()
        if "error" in row: _write(out/f"{case_id}.failed.json", row)
    refusal("stale_handle", lambda: worker.resume(owner, recipient_handle), owner)
    row["end_ns"] = time.monotonic_ns()
    return row


def run(scope, out, device="cuda:0"):
    """Main calls this only in its isolated, guarded, source-frozen subprocess."""
    from . import protocol, support
    import transformers
    out, device = Path(out), torch.device(device)
    _require(out.is_dir() and not (out/"result.json").exists() and not list(out.glob("cut-*")),
        "existing main-owned capture with fresh output paths required")
    report = {"schema": protocol.ARM_SCHEMA, "arm": "native_retained", "scope": scope,
        "scope_sha256": protocol.fingerprint(scope), "profile": scope["profile"], "completed": False,
        "rows": [], "setup": {}, "final": {}, "start_ns": time.monotonic_ns(),
        "performance_comparison": False, "actual_model_qualified": False,
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
            "transformers": transformers.__version__, "cuda_runtime": torch.version.cuda,
            "pid": os.getpid(), "hostname": platform.node(), "requested_device": str(device),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")}}
    model, model_ref, parameter_refs = None, None, []
    try:
        _require(device.type == "cuda", "run() is GPU-only; CPU helper runs are unit fixtures")
        _require(not any(name == "djinn" or name.startswith("djinn.") for name in sys.modules),
            "standalone baseline process already imported Djinn")
        protocol.validate_scope(scope, require_files=True)
        minimum = len(scope["launch"]["selected_cuts"])*len(OUTPUT_STAGES)*math.prod(scope["expected_output_shape"])*4
        disk = os.statvfs(out)
        available = disk.f_bavail*disk.f_frsize
        _require(minimum <= scope["resources"]["evidence_limit_bytes"] and available >= minimum,
            "selected full-output evidence does not fit declared/free disk budget")
        report["setup"].update(start_ns=time.monotonic_ns(), memory_before=memory(device),
            model_source=scope["model"], checkpoint_manifest=scope["checkpoint_manifest"],
            djinn_imported_before_load=False)
        _caps(scope, report["setup"]["memory_before"])
        model = support.load_model(scope, device=str(device))
        model_ref = weakref.ref(model)
        parameter_refs = [weakref.ref(value) for value in model.parameters()]
        _sync(device)
        properties = torch.cuda.get_device_properties(device)
        report["environment"]["device"] = {"device": str(device), "name": properties.name,
            "total_memory_bytes": properties.total_memory, "capability": [properties.major, properties.minor],
            "uuid": str(getattr(properties, "uuid", "unknown"))}
        report["setup"].update(end_ns=time.monotonic_ns(), memory_after=memory(device),
            observed_model=validate_model(scope, model, device),
            native_reference_scope="full_reference includes cut observation/clones; not a timed stateless baseline",
            model_weight_host_copy_policy="no retained host-weight duplicate required for immutable resident model")
        _caps(scope, report["setup"]["memory_after"])
        for cut in scope["launch"]["selected_cuts"]:
            _require(time.monotonic_ns()-report["start_ns"] <= scope["launch"]["deadline_s"]*1_000_000_000,
                "bounded acquisition deadline exceeded")
            row = acquire_cut(scope, model, out, cut)
            report["rows"].append(row)
            _write(out/f"{row['case_id']}.json", row)
            _caps(scope, row["cleanup"]["memory"])
            _require(sum(path.stat().st_size for path in out.glob("cut-*")) <= scope["resources"]["evidence_limit_bytes"],
                "actual saved tensor/container evidence exceeded cap")
        report["completed"] = True
    except BaseException as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc())
    finally:
        model = None
        gc.collect()
        if torch.cuda.is_initialized(): _sync(device)
        report["final"] = {"model_ref_observed": model_ref is not None,
            "model_ref_live": model_ref is not None and model_ref() is not None,
            "parameter_refs_observed": len(parameter_refs),
            "parameter_refs_live": sum(ref() is not None for ref in parameter_refs),
            "djinn_imported": any(name == "djinn" or name.startswith("djinn.") for name in sys.modules),
            "memory": memory(device if torch.cuda.is_initialized() else torch.device("cpu")),
            "scope": "model/state tensor ownership; CUDA context/allocator may remain until this process exits"}
        report["end_ns"] = time.monotonic_ns()
        _write(out/"result.json", report)
    return report
