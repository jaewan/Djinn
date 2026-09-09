"""Whitebox13B preparation: actual CPU mechanics, explicit real-launch refusal.

The main-owned runner creates/seals source captures. This module writes fresh
component outputs and exposes normal-public-API flow; it launches no worker.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import platform
import time
import traceback
import weakref

from OSDI_Evaluation.resubmission_replay.whitebox_13b import protocol

REPORT_SCHEMA = "whitebox13b-acquisition/1"
OUTPUT_STAGES = (
    "native_identity_1", "native_identity_2", "native_donor_capture", "native_donor_1", "native_donor_2",
    "production_capture", "production_donor_capture", "retained_capture", "retained_donor_capture",
    "production_identity", "retained_identity", "production_donor", "retained_donor",
    "production_identity_after", "retained_identity_after")


def process_memory():
    values = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        name, _, tail = line.partition(":")
        if name in ("VmRSS", "VmHWM"):
            values[name] = int(tail.split()[0]) * 1024
    return {"rss_bytes": values["VmRSS"], "peak_rss_bytes": values["VmHWM"]}


def _write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _logits(value):
    if hasattr(value, "logits"): return value.logits
    if isinstance(value, dict): return value["logits"]
    return value


def validate_component_model(scope, model):
    import torch
    import transformers
    from .adapters import observed_model
    protocol.validate_tiny(scope)
    if transformers.__version__ != "4.44.2": raise ValueError("pinned Transformers4.44.2 required")
    observed = observed_model(model)
    for key in ("architecture", "layers", "hidden_size", "intermediate_size", "num_attention_heads",
                "num_key_value_heads", "vocab_size", "pretraining_tp"):
        if observed[key] != scope["model"][key]: raise ValueError("actual component model differs: " + key)
    if (observed["parameter_dtype"] != "torch." + scope["execution"]["parameter_dtype"]
            or observed["attention"] != "eager" or observed["training_modules"] != 0
            or observed["device"] != "cpu" or torch.cuda.is_initialized()):
        raise ValueError("component precision/context/device scope differs")
    return observed


def _run_cut(scope, model, out, cut_count):
    import torch
    from .adapters import RetainedLlama, observe, fingerprint, observed_model, snapshot_production
    from OSDI_Evaluation.resubmission_continuation.reference import full_reference
    from djinn.server.continuation_contract import SCHEMA
    from djinn.server.continuation_executor import ContinuationExecutor
    from djinn.server.persistent_state_store import PersistentStateStore

    case_id, cut = f"cut-{cut_count:02d}", cut_count - 1
    owner, identity = "whitebox-" + case_id, fingerprint(scope)
    store = PersistentStateStore(device="cpu", host_capacity_bytes=scope["resources"]["host_state_capacity_bytes"])
    executor, retained = ContinuationExecutor(store), RetainedLlama(model, identity)
    row = {"case_id": case_id, "owner": owner, "cut_count": cut_count, "cut_zero_based": cut,
        "model_identity": scope["model"], "observed_model": observed_model(model),
        "outputs": {}, "states": {"production": {}, "retained": {}}, "lifecycle": [], "controls": [],
        "endpoint": scope["endpoint"], "capture_semantics": scope["capture_semantics"],
        "start_ns": time.monotonic_ns(), "diagnostics_outside_stage_clocks": True}
    inputs = {"input_ids": torch.tensor([scope["inputs"]["recipient_ids"]], dtype=torch.long),
        "attention_mask": torch.tensor([scope["inputs"]["attention_mask"]], dtype=torch.long),
        "position_ids": torch.tensor([scope["inputs"]["position_ids"]], dtype=torch.long)}
    donor_inputs = {**inputs, "input_ids": torch.tensor([scope["inputs"]["donor_ids"]], dtype=torch.long)}
    extra = {key: value for key, value in inputs.items() if key != "input_ids"}
    references = []

    def call(values=None, *, request_owner=owner, **request):
        return executor.execute(model, values or {}, owner=request_owner, fingerprint=identity,
            request={"schema": SCHEMA, **request})

    def saved(stage, fn, *, arm=None, operation=None):
        begin = time.monotonic_ns()
        result, visits = observe(model, fn)
        ready = time.monotonic_ns()
        value, auxiliary = result if isinstance(result, tuple) else (result, None)
        value = _logits(value)
        if not torch.is_tensor(value): raise ValueError("full logits missing")
        cpu = value.detach().to("cpu", copy=True)
        materialized = time.monotonic_ns()
        path = out / f"{case_id}_{stage}.pt"
        with path.open("xb") as stream:
            torch.save(cpu, stream)
            stream.flush()
            os.fsync(stream.fileno())
        directory_fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
        try: os.fsync(directory_fd)
        finally: os.close(directory_fd)
        durable = time.monotonic_ns()
        row["outputs"][stage] = {"tensor_file": path.name, "input_kind": "donor" if stage.endswith("donor_capture") else "recipient",
            "visits": visits, "start_ns": begin, "output_ready_ns": ready,
            "cpu_materialized_ns": materialized, "evidence_durable_ns": durable,
            "shape": list(cpu.shape), "dtype": str(cpu.dtype), "bytes": cpu.numel() * cpu.element_size(),
            "evidence_durability": "file_and_parent_directory_fsynced",
            "reference_only": stage.startswith("native"), "client_response_ns": None,
            "transport": "in_process_component", "grad_enabled": torch.is_grad_enabled()}
        if isinstance(auxiliary, dict):
            row["outputs"][stage]["metadata"] = auxiliary
        if arm:
            row["lifecycle"].append({"arm": arm, "operation": operation, "owner": owner,
                "start_ns": begin, "end_ns": ready,
                "observation_stage": "captured" if operation == "donor_capture" else operation if operation in ("identity", "donor", "identity_after") else None})
        return auxiliary

    def lifecycle(arm, operation, fn, stage):
        begin = time.monotonic_ns()
        result = fn()
        row["lifecycle"].append({"arm": arm, "operation": operation, "owner": owner,
            "start_ns": begin, "end_ns": time.monotonic_ns(), "observation_stage": stage,
            "receipt": result})
        return result

    def state(stage):
        row["states"]["production"][stage] = snapshot_production(executor, owner)
        row["states"]["retained"][stage] = retained.snapshot(owner)

    def refuse(name, fn, *, requested_owner=owner):
        visits, error, exception_type, produced = [], None, None, False
        begin = time.monotonic_ns()
        from contextlib import ExitStack
        with ExitStack() as hooks:
            for index, block in enumerate(model.model.layers):
                hooks.callback(block.register_forward_pre_hook(lambda _m, _a, index=index: visits.append(f"block:{index}")).remove)
            for label, module in (("final_norm", model.model.norm), ("lm_head", model.lm_head)):
                hooks.callback(module.register_forward_pre_hook(lambda _m, _a, label=label: visits.append(label)).remove)
            try:
                fn()
                produced = True
            except Exception as exc:
                error = str(exc)
                exception_type = type(exc).__name__
        row["controls"].append({"name": name, "owner": owner, "requested_owner": requested_owner,
            "handle": recipient_meta["handle"]["id"], "request_handle": dict(recipient_meta["handle"]),
            "error": error, "message": error, "exception_type": exception_type,
            "visits": visits, "output_produced": produced, "start_ns": begin, "end_ns": time.monotonic_ns()})

    try:
        with torch.no_grad():
            for stage in ("native_identity_1", "native_identity_2"):
                saved(stage, lambda: full_reference(model, inputs["input_ids"], cut, inputs=extra))
            hidden = saved("native_donor_capture", lambda: full_reference(model, donor_inputs["input_ids"], cut, inputs=extra))
            donor = hidden[:, -1:, :].detach().clone()
            del hidden
            for stage in ("native_donor_1", "native_donor_2"):
                saved(stage, lambda: full_reference(model, inputs["input_ids"], cut, inputs=extra,
                    donor=donor, update="donor_all_channels"))
            del donor
            recipient_meta = saved("production_capture", lambda: call(inputs, op="capture", cut=cut, role="recipient"),
                arm="production", operation="capture")
            donor_meta = saved("production_donor_capture", lambda: call(donor_inputs, op="capture", cut=cut, role="donor"),
                arm="production", operation="donor_capture")
            retained_handle = saved("retained_capture", lambda: retained.capture(owner, inputs["input_ids"], cut, **extra),
                arm="retained", operation="capture")
            retained_donor = saved("retained_donor_capture", lambda: retained.capture(owner, donor_inputs["input_ids"], cut, role="donor", **extra),
                arm="retained", operation="donor_capture")
            row["handles"] = {"production_recipient": recipient_meta["handle"], "production_donor": donor_meta["handle"],
                "retained_recipient": retained_handle, "retained_donor": retained_donor}
            state("captured")
            lifecycle("production", "park", lambda: store.park_session(owner), "parked")
            lifecycle("retained", "park", lambda: retained.park_owner(owner), "parked")
            state("parked")
            lifecycle("production", "restore", lambda: store.restore_session(owner), "restored")
            lifecycle("retained", "restore", lambda: retained.restore_owner(owner), "restored")
            state("restored")
            for name, update in (("identity", "identity"), ("donor", "donor_all_channels"), ("identity_after", "identity")):
                saved("production_" + name, lambda update=update: call(op="resume", handle=recipient_meta["handle"], update=update,
                    **({"donor": donor_meta["handle"]} if update != "identity" else {})), arm="production", operation=name)
                saved("retained_" + name, lambda update=update: retained.resume(owner, retained_handle, update=update,
                    **({"donor": retained_donor} if update != "identity" else {})), arm="retained", operation=name)
                state(name)
            references = [weakref.ref(value) for value in retained.owned_tensors(owner)]
            references += [weakref.ref(value) for entry in store._entries.values()
                for value in (entry.device_tensor, entry.host_tensor) if value is not None]
            refuse("foreign_owner", lambda: call(request_owner="foreign-" + owner, op="resume",
                handle=recipient_meta["handle"], update="identity"), requested_owner="foreign-" + owner)
            record = executor._records[recipient_meta["handle"]["id"]]
            removed = next(iter(record.versions))
            row["missing_backing_fault"] = {"state_id": removed,
                "released": store.release(state_id=removed, session_id=owner)}
            refuse("missing_backing", lambda: call(op="resume", handle=recipient_meta["handle"], update="identity"))
    except BaseException as exc:
        row.update(error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        def close_production():
            count = executor.release_session_metadata(owner)
            released = store.release_session(owner)
            return {"records_released": count, "members_released": released}
        lifecycle("production", "close", close_production, "closed")
        lifecycle("retained", "close", lambda: retained.close(owner), "closed")
        gc.collect()
        row["cleanup"] = {"owner": owner, "store_entries": len(store._entries), "records": len(executor._records),
            "retained_states": len(retained.states), "retained_host_images": len(retained.host_images),
            "observed_tensor_refs": len(references), "live_tensor_refs": sum(ref() is not None for ref in references)}
        row["end_ns"] = time.monotonic_ns()
        if "error" in row:
            _write(out / f"{case_id}.failed.json", row)
    refuse("stale_handle", lambda: call(op="resume", handle=recipient_meta["handle"], update="identity"))
    row["end_ns"] = time.monotonic_ns()
    return row


def run_component(scope, model, out):
    """Execute the tiny scope into an existing main-owned fresh source capture."""
    import torch
    import transformers
    out = Path(out)
    if not out.is_dir() or (out / "report.json").exists() or list(out.glob("cut-*.pt")):
        raise RuntimeError("existing capture directory with fresh result paths required")
    observed = validate_component_model(scope, model)
    report = {"schema": REPORT_SCHEMA, "scope": scope, "scope_sha256": protocol.fingerprint(scope),
        "profile": scope["profile"], "completed": False,
        "expected_cases": protocol.expected_cases(scope), "rows": [], "start_ns": time.monotonic_ns(),
        "public_path_qualified": False, "physical_reclamation_qualified": False,
        "actual_model_qualified": False, "performance_comparison": False,
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
            "transformers": transformers.__version__, "device": "cpu", "dtype": "float32",
            "cuda_initialized": torch.cuda.is_initialized()}, "observed_model": observed}
    try:
        for cut in scope["cut_counts"]:
            row = _run_cut(scope, model, out, cut)
            report["rows"].append(row)
            _write(out / f"{row['case_id']}.json", row)
            memory = process_memory()
            if memory["peak_rss_bytes"] > scope["resources"]["worker_host_limit_bytes"]:
                raise RuntimeError("component host resource gate exceeded")
            if sum(path.stat().st_size for path in out.glob("cut-*")) > scope["resources"]["evidence_limit_bytes"]:
                raise RuntimeError("component evidence budget exceeded")
        report["completed"] = True
    except BaseException as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc())
    finally:
        report.update(end_ns=time.monotonic_ns(), memory=process_memory())
        report["environment"]["cuda_initialized"] = torch.cuda.is_initialized()
        _write(out / "report.json", report)
    return report


async def run_public_case(scope, transport, cut_count, *, owner=None, output_sink=None):
    """Actual new client algorithm; an injected fake transport is NOT wire evidence."""
    import torch
    from djinn.server.continuation_contract import validate_handle
    protocol.validate_protocol(scope)
    if cut_count not in scope["cut_counts"]: raise ValueError("unknown cut")
    if scope["profile"] == "actual13b" and output_sink is None:
        raise ValueError("actual public preparation requires full-output evidence sink")
    owner = owner or f"whitebox-cut-{cut_count:02d}"
    row = {"owner": owner, "cut_count": cut_count, "completed": False, "events": [], "outputs": {},
        "observations": {}, "transport": "injected_transport_requires_separate_qualification"}
    def observed(stage):
        value = transport.observe(owner)
        if value.get("owner") != owner: raise ValueError("observer owner mismatch")
        if any(member.get("owner") != owner for member in value.get("members", [])):
            raise ValueError("observed member belongs to another owner")
        if any(record.get("owner") != owner for record in value.get("records", [])):
            raise ValueError("observed record belongs to another owner")
        row["observations"][stage] = value
        return value
    async def execute(stage, ids=None, **request):
        begin = time.monotonic_ns()
        value, meta = await transport.execute(owner, ids=ids, **request)
        end = time.monotonic_ns()
        try:
            if (not torch.is_tensor(value) or list(value.shape) != scope["expected_output_shape"]
                    or value.dtype != torch.float32 or value.device.type != "cpu" or not bool(torch.isfinite(value).all())):
                raise ValueError("full CPU output endpoint differs")
            row["events"].append({"operation": stage, "owner": owner, "start_ns": begin, "end_ns": end})
            row["outputs"][stage] = {"shape": list(value.shape), "bytes": value.numel() * value.element_size(), "metrics": meta,
                "tensor_file": None if output_sink is None else output_sink(stage, value),
                "output_ready_ns": end, "evidence_sink_completed_ns": time.monotonic_ns()}
            # The sink owns durable evidence, not an implicit 250 MiB local
            # retained across subsequent actual-model calls and phase waits.
            return meta
        finally:
            del value
    try:
        recipient = await execute("capture", scope["inputs"]["recipient_ids"], op="capture", cut=cut_count - 1, role="recipient")
        donor = await execute("donor_capture", scope["inputs"]["donor_ids"], op="capture", cut=cut_count - 1, role="donor")
        recipient_handle, donor_handle = recipient["continuation"]["handle"], donor["continuation"]["handle"]
        validate_handle(recipient_handle); validate_handle(donor_handle)
        observed("captured")
        for phase, stage in (("IO_WAIT", "parked"), ("COMPUTE", "restored")):
            begin = time.monotonic_ns()
            receipt = await transport.phase(owner, phase)
            row["events"].append({"operation": phase, "owner": owner, "start_ns": begin, "end_ns": time.monotonic_ns(), "receipt": receipt})
            observation = observed(stage)
            if not observation.get("members") or not observation.get("records"):
                raise ValueError("phase ACK without authoritative backing")
            expected_residency = "parked" if stage == "parked" else "resident"
            if any(member.get("residency") != expected_residency for member in observation["members"]):
                raise ValueError("phase ACK without observed state transition")
        for name, update in (("identity", "identity"), ("donor", "donor_all_channels"), ("identity_after", "identity")):
            await execute(name, op="resume", handle=recipient_handle, update=update,
                **({"donor": donor_handle} if update != "identity" else {}))
            observed(name)
        row["completed"] = True
    except BaseException as exc:
        row.update(error=repr(exc), traceback=traceback.format_exc())
    finally:
        try:
            begin = time.monotonic_ns()
            row["close"] = await transport.close(owner)
            if row["close"].get("status") != "success" or row["close"].get("session_id") != owner:
                raise ValueError("close did not acknowledge the actual owner")
            row["events"].append({"operation": "close", "owner": owner, "start_ns": begin, "end_ns": time.monotonic_ns()})
            last = observed("closed")
            if last.get("members") or last.get("records") or last.get("session_present"):
                raise ValueError("closed owner retains live state")
        except BaseException as exc:
            row.update(completed=False, close_error=repr(exc))
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("dry-run", "actual"))
    parser.add_argument("--scope", type=Path)
    args = parser.parse_args(argv)
    scope = json.loads(args.scope.read_text()) if args.scope else protocol.actual_protocol()
    protocol.validate_protocol(scope)
    result = {"status": "NOT_LAUNCHABLE", "model_values_loaded": False, "gpu_executed": False,
        "scope": scope, "remaining": ["actual_checkpoint_payload_and_input_qualification",
            "actual_native_and_retained_adapters", "main_scheduled_worker_and_observer", "guarded_full_public_acquisition"]}
    print(json.dumps(result, indent=2))
    return 0 if args.role == "dry-run" else 2


if __name__ == "__main__":
    raise SystemExit(main())
