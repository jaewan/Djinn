"""Bounded retained P128 workers; main alone schedules guarded GPU roles.

One pending wire reply, one complete saved output per call, no response list.
Diagnostic CUDA value reads and model-copy wrappers are explicitly absent in
lean mode. Metadata hooks and the real service/ownership guards remain.
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import traceback
from unittest.mock import patch

from . import protocol as p
from OSDI_Evaluation.resubmission_replay.actual_roster import service as actual

REPO = Path(__file__).resolve().parents[4]
MODULE = "OSDI_Evaluation.resubmission_replay.campaign_readiness.forward.service"
GPU_ROLES = ("reference", "native", "public")
SCHEMA = "r9aj-p128-result/1"
write = actual._write


def validate_logits(value, identity, torch):
    if (not torch.is_tensor(value) or value.device.type != "cpu"
            or str(value.dtype) != identity["output_dtype"]
            or list(value.shape) != [1, 128, identity["config"]["vocab_size"]]
            or not bool(torch.isfinite(value).all())):
        raise ValueError("complete finite model-specific CPU logits required")


class ReplySlot:
    """Fail closed on duplicate/missing/replayed replies; never accumulates."""
    def __init__(self):
        self.pending = None
        self.received = self.consumed = self.peak_pending = 0

    def put(self, reply):
        if self.pending is not None:
            raise RuntimeError("duplicate or unconsumed wire response")
        self.pending = reply
        self.received += 1
        self.peak_pending = max(self.peak_pending, 1)

    def take(self):
        if self.pending is None:
            raise RuntimeError("missing complete wire response")
        reply, self.pending = self.pending, None
        self.consumed += 1
        return reply

    def stats(self):
        return dict(received=self.received, consumed=self.consumed,
                    pending=int(self.pending is not None), peak_pending=self.peak_pending)


def capture_reply(out, stem, slot, output, metrics, identity, decode, torch):
    """Called after response/close timers; full-value dedup is explicit."""
    kind, payload = slot.take()
    with (Path(out) / (stem + ".wire")).open("xb") as stream:
        stream.write(payload)
    name = stem + ".pt"
    torch.save(output, Path(out) / name)
    decoded, wire_metrics, status, message = decode(payload)
    validate_logits(output, identity, torch)
    validate_logits(decoded, identity, torch)
    if not torch.equal(output, decoded):
        torch.save(decoded, Path(out) / (stem + "_unequal_decoded.pt"))
        raise ValueError("complete decoded and public values differ")
    if int(kind) != 6 or status != "success" or wire_metrics != metrics:
        raise ValueError("wire status/type/metrics differ from public response")
    return dict(logits_file=name, logits_shape=list(output.shape), logits_dtype=str(output.dtype),
        wire_file=stem + ".wire", wire_bytes=len(payload),
        complete_decoded_response=dict(message_type=int(kind), status=status, message=message,
            metrics=wire_metrics, result=dict(tensor_file=name, shape=list(decoded.shape), dtype=str(decoded.dtype))),
        decoded_public_full_value_equality=True,
        artifact_sharing="single tensor file only after exact complete decoded/public equality")


async def drive_request(out, spec, ordinal, phase, *, manager, model, slot, decode,
                        close_session, torch, report):
    """One request; every returned tensor/reply falls out of scope on return."""
    key, identity = spec["model"], spec["models"][spec["model"]]
    owner = p.owner(spec, ordinal)
    row = dict(ordinal=ordinal, phase=phase, model=key, owner=owner,
        revision=identity["revision"], contract_sha256=spec["contract_sha256"],
        input_ids=list(identity["forward_input_ids"]), generated_tokens=0,
        hints=dict(use_generate=False, session_id=owner, execution_phase="llm_prefill"))
    report["requests"].append(row)
    if slot.pending is not None:
        raise RuntimeError("previous reply survives into next request")
    inputs = actual.forward_inputs(identity, torch)
    output = metrics = None
    row["request_start_ns"] = time.monotonic_ns()
    try:
        output, metrics = await manager.execute_model(model, inputs, hints=row["hints"], return_metrics=True)
        row["output_received_ns"] = time.monotonic_ns()
        row.update(metrics=metrics, returned_session_id=metrics.get("session_id"))
    finally:
        row["close_start_ns"] = time.monotonic_ns()
        try:
            if metrics and metrics.get("session_id") and metrics["session_id"] != owner:
                row["unexpected_owner_close"] = await close_session(metrics["session_id"])
            row["close"] = await close_session(owner)
            row["close_success"] = row["close"].get("status") == "success" and row["close"].get("session_id") == owner
        finally:
            row["close_end_ns"] = row["service_cycle_end_ns"] = time.monotonic_ns()
    row["capture_start_ns"] = time.monotonic_ns()
    try:
        row.update(capture_reply(out, f"public_{ordinal:03d}", slot, output, metrics, identity, decode, torch))
    finally:
        row["capture_end_ns"] = time.monotonic_ns()
        row["reply_slot"] = slot.stats()
    if not row["close_success"] or row["returned_session_id"] != owner:
        raise RuntimeError("P128 returned/closed owner differs or close failed")
    return row


class PlanCacheProbe:
    """Wraps the unchanged estimator and records real outcomes and consumers."""
    def __init__(self, capacity):
        if type(capacity) is not int or capacity not in {0, 1000}:
            raise ValueError("harness cache capacity must be 0 or 1000")
        self.capacity, self.calls, self.estimates = capacity, [], []
        self.owner = None

    @contextmanager
    def installed(self, cls):
        init, get, estimate = cls.__init__, cls.get_plan, cls._simulate_on_meta
        probe = self

        def initialized(simulator, vmu=None, cache_size=1000):
            if cache_size != 1000:
                raise RuntimeError("unexpected runtime cache construction")
            init(simulator, vmu=vmu, cache_size=probe.capacity)

        def estimated(simulator, *args, **kwargs):
            row = dict(owner=probe.owner, start_ns=time.monotonic_ns(), success=False)
            probe.estimates.append(row)
            try:
                value = estimate(simulator, *args, **kwargs)
                row["success"] = True
                return value
            except BaseException as exc:
                row["error"] = repr(exc)
                raise
            finally:
                row["end_ns"] = time.monotonic_ns()

        def planned(simulator, *args, **kwargs):
            row = dict(owner=probe.owner, start_ns=time.monotonic_ns(),
                capacity=simulator.cache_size, before=dict(simulator.get_cache_stats()),
                estimate_start=len(probe.estimates), success=False, consumed=False)
            probe.calls.append(row)
            try:
                plan = get(simulator, *args, **kwargs)
                row.update(success=True, plan_summary=plan.semantic_summary,
                    peak_memory_bytes=plan.peak_memory_bytes)
                return plan
            except BaseException as exc:
                row["error"] = repr(exc)
                raise
            finally:
                row.update(end_ns=time.monotonic_ns(), after=dict(simulator.get_cache_stats()),
                    estimate_end=len(probe.estimates))

        with patch.object(cls, "__init__", initialized), patch.object(cls, "get_plan", planned), \
             patch.object(cls, "_simulate_on_meta", estimated):
            yield self

    def consume(self, first_call, metrics):
        for row in self.calls[first_call:]:
            if row["success"]:
                actual_summary = getattr(metrics, "plan_summary", None)
                row["consumer_summary"] = actual_summary
                row["consumed"] = actual_summary is not None and actual_summary == row["plan_summary"]
                row["consumer"] = "HybridExecutor.ExecutionMetrics.plan_summary_observability_only"

    def artifact(self):
        return dict(schema="r9aj-plan-cache-observation/1", configured_capacity=self.capacity,
            calls=self.calls, estimates=self.estimates,
            scope="unchanged estimator; cache occupancy is distinct from capacity; no admission/allocation claim")


@contextmanager
def worker_observation(out, spec):
    """Same light metadata/event hooks in both modes; CUDA values only in control."""
    import torch
    from djinn.server.server import DjinnServer
    from djinn.server.hybrid_executor import HybridExecutor
    from djinn.server.meta_simulator import MetaSimulator
    old_load, old_execute = DjinnServer._load_registration_model_sync, HybridExecutor.execute_with_lazy_outputs
    old_move, old_materialize = HybridExecutor._move_inputs_to_gpu, HybridExecutor._materialize_to_cpu
    probe, rows, handles = PlanCacheProbe(spec["cache_capacity"]), [], []
    active = None
    materialize_depth = 0

    def loaded(self, *args, **kwargs):
        model = old_load(self, *args, **kwargs)
        def before(module, args, kwargs):
            if kwargs.get("input_ids") is None or kwargs["input_ids"].device.type != "cuda":
                return
            if active is None:
                raise RuntimeError("P128 root forward outside owned execution")
            active["forward_count"] += 1
            active.update(input_keys=sorted(kwargs), input_shapes={k: list(kwargs[k].shape)
                for k in ("input_ids", "attention_mask", "position_ids")},
                prior_kv_present=kwargs.get("past_key_values") is not None,
                **actual._defaults(module))
            if spec["mode"] == "instrumented":
                active["kwargs"] = {k: kwargs[k].detach().cpu().tolist()
                    for k in ("input_ids", "attention_mask", "position_ids")}
            active["forward_start_ns"] = time.monotonic_ns()
            active["events"][0].record()

        def after(module, args, kwargs, output):
            if kwargs.get("input_ids") is None or kwargs["input_ids"].device.type != "cuda":
                return
            active["events"][1].record()
            active.update(forward_end_ns=time.monotonic_ns(), logits_shape=list(output.logits.shape),
                logits_dtype=str(output.logits.dtype), **actual._cache_observation(output.past_key_values, torch))
        handles.extend((model.register_forward_pre_hook(before, with_kwargs=True),
                        model.register_forward_hook(after, with_kwargs=True)))
        return model

    def moved(self, inputs):
        if active is None:
            return old_move(self, inputs)
        active["input_move_start_ns"] = time.monotonic_ns()
        active["events"][2].record()
        result = old_move(self, inputs)
        active["events"][3].record()
        active.update(input_move_end_ns=time.monotonic_ns(),
            input_h2d_bytes=sum(value.numel() * value.element_size() for key, value in inputs.items()
                if torch.is_tensor(value) and value.device.type == "cpu"
                and torch.is_tensor(result.get(key)) and result[key].device.type == "cuda"))
        return result

    def materialized(self, output):
        nonlocal materialize_depth
        outer = active is not None and materialize_depth == 0
        materialize_depth += 1
        try:
            if outer:
                active["materialize_start_ns"] = time.monotonic_ns()
                active["events"][4].record()
            result = old_materialize(self, output)
            if outer:
                active["events"][5].record()
                source, target = output.logits, result.logits
                active.update(materialize_end_ns=time.monotonic_ns(),
                    materializer_logit_source_device=str(source.device),
                    materializer_logit_target_device=str(target.device),
                    output_d2h_bytes=source.numel() * source.element_size()
                        if source.device.type == "cuda" and target.device.type == "cpu" else 0,
                    materialized_cache=actual._cache_observation(result.past_key_values, torch))
            return result
        finally:
            materialize_depth -= 1

    async def executed(self, model, inputs, *args, **kwargs):
        nonlocal active
        if active is not None:
            raise RuntimeError("overlapping retained P128 execution")
        row = dict(owner=kwargs.get("session_id"), model=spec["model"], name=model.config._name_or_path,
            revision=model.config._commit_hash, instance=id(model), mode=spec["mode"],
            contract_sha256=spec["contract_sha256"], forward_count=0, start_ns=time.monotonic_ns(),
            input_value_reads=spec["mode"] == "instrumented", generation_params_present=bool(inputs.get("_generation_params")),
            events=[torch.cuda.Event(enable_timing=True) for _ in range(6)])
        active, probe.owner = row, row["owner"]
        first = len(probe.calls)
        try:
            result = await old_execute(self, model, inputs, *args, **kwargs)
            row["end_ns"] = time.monotonic_ns()
            if row["forward_count"] != 1 or not all(event.query() for event in row["events"]):
                raise RuntimeError("one completed actual root forward required")
            row["forward_event_ms"] = row["events"][0].elapsed_time(row["events"][1])
            row["input_event_ms"] = row["events"][2].elapsed_time(row["events"][3])
            row["materialize_event_ms"] = row["events"][4].elapsed_time(row["events"][5])
            probe.consume(first, result[1])
            row["success"] = True
            return result
        finally:
            row.pop("events")
            rows.append(row)
            active = probe.owner = None

    try:
        with probe.installed(MetaSimulator), patch.object(DjinnServer, "_load_registration_model_sync", loaded), \
             patch.object(HybridExecutor, "execute_with_lazy_outputs", executed), \
             patch.object(HybridExecutor, "_move_inputs_to_gpu", moved), \
             patch.object(HybridExecutor, "_materialize_to_cpu", materialized):
            yield
    finally:
        for handle in handles:
            handle.remove()
        write(Path(out) / "forward_worker.json", dict(schema="r9aj-p128-worker/1", mode=spec["mode"],
            forwards=rows, cache=probe.artifact(), cuda_event_scope="completed stream elapsed includes launch gaps, not pure kernels"))


def native(out, spec, role):
    import torch
    from OSDI_Evaluation.resubmission_replay.switching_compare import baseline
    from OSDI_Evaluation.resubmission_replay.forward_overhead import acquire as timing
    identity = spec["models"][spec["model"]]
    report = dict(schema=SCHEMA, role=role, model=spec["model"], mode=spec["mode"],
        contract_sha256=spec["contract_sha256"], requests=[], completed=False,
        endpoint="native_retained_worker_CPU_inputs_to_complete_CPU_logits", episode_start_ns=time.monotonic_ns())
    model = None
    try:
        report["setup_start_ns"] = time.monotonic_ns()
        model = baseline._load(identity, torch.float16).to("cuda:0")
        torch.cuda.synchronize()
        report.update(model_identity=timing.identity(model), defaults=actual._defaults(model),
            setup_end_ns=time.monotonic_ns())
        cpu_inputs = actual.forward_inputs(identity, torch)
        for ordinal, phase in enumerate(p.phases(spec, role)):
            row = dict(ordinal=ordinal, phase=phase, owner=p.owner(spec, ordinal), model=spec["model"],
                revision=identity["revision"], contract_sha256=spec["contract_sha256"], input_ids=identity["forward_input_ids"], generated_tokens=0)
            report["requests"].append(row)
            events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            row["request_start_ns"] = time.monotonic_ns()
            events[0].record()
            gpu_inputs = {k: v.to("cuda:0") for k, v in cpu_inputs.items()}
            row["input_issued_ns"] = time.monotonic_ns()
            events[1].record()
            with torch.no_grad():
                output = model(**gpu_inputs)
            events[2].record()
            row["forward_issued_ns"] = time.monotonic_ns()
            cpu_logits = output.logits.detach().cpu()
            events[3].record()
            events[3].synchronize()
            row["output_received_ns"] = time.monotonic_ns()
            row.update(input_h2d_bytes=sum(v.numel() * v.element_size() for v in cpu_inputs.values()),
                output_d2h_bytes=cpu_logits.numel()*cpu_logits.element_size(),
                input_event_ms=events[0].elapsed_time(events[1]), forward_event_ms=events[1].elapsed_time(events[2]),
                materialize_event_ms=events[2].elapsed_time(events[3]),
                **actual._cache_observation(output.past_key_values, torch))
            refs = timing.weak_tensor_refs(dict(inputs=gpu_inputs, output=output), torch)
            row["close_start_ns"] = time.monotonic_ns()
            del output, gpu_inputs
            row["request_tensors_alive_after_close"] = timing.weak_liveness(refs)
            row["close_success"] = not any(row["request_tensors_alive_after_close"].values())
            row["close_end_ns"] = row["service_cycle_end_ns"] = time.monotonic_ns()
            row["capture_start_ns"] = time.monotonic_ns()
            row.update(logits_file=f"{role}_{ordinal:03d}.pt", logits_shape=list(cpu_logits.shape), logits_dtype=str(cpu_logits.dtype))
            torch.save(cpu_logits, Path(out) / row["logits_file"])
            validate_logits(cpu_logits, identity, torch)
            del cpu_logits, events, refs
            row["capture_end_ns"] = time.monotonic_ns()
            if not row["close_success"]:
                raise RuntimeError("native request tensors survive close")
        report["block_end_ns"] = time.monotonic_ns()
        del model
        model = None
        torch.cuda.synchronize()
        report.update(completed=True, final_memory=timing.memory(torch), model_released_after_block=True)
    except BaseException as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc())
    finally:
        report["episode_end_ns"] = time.monotonic_ns()
        write(Path(out) / "result.json", report)
    return 0 if report["completed"] else 2


async def public_client(out, spec):
    import torch
    import transformers
    import djinn
    from djinn.core.enhanced_model_manager import get_model_manager
    from djinn.core.model_execution_serializer import ModelExecutionSerializer
    from djinn.core.secure_serializer import SecureSerializer
    from djinn.wire.transport.protocol import MessageType
    from OSDI_Evaluation.resubmission_replay.switching_compare import public
    from OSDI_Evaluation.resubmission_replay.switching_pilot import ledger
    if torch.cuda.device_count() or torch.cuda.is_initialized():
        raise RuntimeError("public client must remain GPU-free")
    initialized = await djinn.init_async(server_address=f"127.0.0.1:{spec['ports']['data']}", auto_connect=True, intercept_huggingface=True)
    if initialized.get("status") != "success":
        raise RuntimeError("public client initialization failed")
    manager = get_model_manager()
    coordinator, slot, decoder = manager.coordinator, ReplySlot(), ledger.Decoder()
    connection = public.Client(("127.0.0.1", spec["ports"]["observer"]), authkey=public.AUTH)
    if spec["mode"] == "instrumented":
        connection = ledger.ReceivingConnection(connection, decoder)
    original = coordinator._send_tcp_request
    report = dict(schema=SCHEMA, role="public", model=spec["model"], mode=spec["mode"],
        contract_sha256=spec["contract_sha256"], requests=[], completed=False,
        endpoint="public_complete_wire_response_and_CPU_logits", episode_start_ns=time.monotonic_ns(),
        client_visible_gpus=0, client_cuda_initialized=False)

    def observe(command="stats"):
        connection.send(command)
        answer = connection.recv()
        if not answer.get("ok"):
            raise RuntimeError("worker observer failed: " + repr(answer))
        return answer["result"]

    async def captured(address, kind, payload, *args, **kwargs):
        reply = await original(address, kind, payload, *args, **kwargs)
        if kind == MessageType.EXECUTE_MODEL:
            slot.put(reply)
        return reply

    try:
        coordinator._send_tcp_request = captured
        report["initial"] = observe()
        identity = spec["models"][spec["model"]]
        report["setup_start_ns"] = time.monotonic_ns()
        model = transformers.AutoModelForCausalLM.from_pretrained(identity["model_id"], revision=identity["revision"])
        fingerprint = await asyncio.wait_for(manager.register_model(model), timeout=spec["registration_deadline_s"])
        report.update(fingerprint=fingerprint, setup_end_ns=time.monotonic_ns(), registered=observe())
        report["copy_mode"] = observe(dict(op="copy_observer", enabled=spec["mode"] == "instrumented", fingerprint=fingerprint))
        for ordinal, phase in enumerate(p.phases(spec, "public")):
            row = await drive_request(out, spec, ordinal, phase, manager=manager, model=model, slot=slot,
                decode=ModelExecutionSerializer.deserialize_execute_response, close_session=djinn.close_session_async,
                torch=torch, report=report)
            row["after"] = observe()
            row["client_memory"] = public.process_memory()
            if row["client_memory"]["peak_rss_bytes"] > spec["client_host_limit_bytes"]:
                raise RuntimeError("bounded client host cap exceeded")
        report["block_end_ns"] = time.monotonic_ns()
        report["retirement_start_ns"] = time.monotonic_ns()
        kind, payload = await coordinator._send_tcp_request(coordinator._address_for(None), MessageType.REGISTER_MODEL,
            SecureSerializer.serialize_request(dict(model_cache_action="retire", fingerprint=fingerprint)))
        response = SecureSerializer.deserialize_response(payload)
        report["retirement"] = dict(message_type=int(kind), response=response, end_ns=time.monotonic_ns())
        if response.get("status") != "success":
            raise RuntimeError("final model retirement failed")
        report.update(final=observe(), completed=True)
    except BaseException as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc())
    finally:
        coordinator._send_tcp_request = original
        if slot.pending is not None:
            kind, payload = slot.take()
            with (Path(out) / "failed_pending.wire").open("xb") as stream:
                stream.write(payload)
            report["failed_pending_reply"] = dict(message_type=int(kind), file="failed_pending.wire")
        report.update(reply_slot=slot.stats(), episode_end_ns=time.monotonic_ns(), client_memory=public.process_memory(),
            client_cuda_initialized=torch.cuda.is_initialized())
        # The inherited delta reader correctly rejects unknown copy totals.
        # Lean stats explicitly return None, so preserve its raw finite frames
        # instead of mislabelling unknown movement as a checked ledger total.
        report["observation_evidence"] = ("lossless_copy_ledger" if spec["mode"] == "instrumented"
                                          else "raw_frames_copy_telemetry_UNEVALUATED")
        write(Path(out) / "result.json", ledger.normalize(report))
        if spec["mode"] == "instrumented":
            write(Path(out) / "copy_ledger.json", decoder.artifact())
        try:
            observe("stop")
        finally:
            connection.close()
            write(Path(out) / "client_tail.json", dict(memory=public.process_memory(), failure=report.get("error"), monotonic_ns=time.monotonic_ns()))
    return 0 if report["completed"] else 2


def source_files():
    files = actual.source_files(REPO)
    files += [Path(__file__), Path(p.__file__), Path(__file__).parent.parent / "guard.py",
              Path(__file__).parent.parent / "__init__.py"]
    return sorted(set(files))


def launch_gate(spec, role):
    actual.assert_guard(spec)
    if role == "public" and spec["mode"] == "lean":
        from OSDI_Evaluation.resubmission_continuation.evidence import verify
        link = spec["qualification"]
        if not link or p.file_sha(link["path"]) != link["sha256"]:
            raise RuntimeError("lean public mode requires the accepted instrumented control receipt")
        receipt = json.loads(Path(link["path"]).read_text())
        verify(Path(link["path"]).parent)
        current_sources = p.fingerprint({"executed_source/" + str(path.relative_to(REPO)): p.file_sha(path)
                                        for path in source_files() if path.suffix == ".py"})
        if (receipt.get("schema") != "r9aj-p128-reduction/1" or receipt.get("qualified") is not True
                or receipt.get("mode") != "instrumented" or receipt.get("source_identity") != current_sources
                or receipt.get("contract_sha256") != spec["contract_sha256"]):
            raise RuntimeError("instrumented qualification is not this exact source/forward contract")
        captures = receipt.get("captures", {})
        if set(captures) != {"reference", "native", "public"}:
            raise RuntimeError("instrumented gate must include all three guarded roles")
        allowed = {"stage", "mode", "cache_capacity", "qualification", "output_disk_min_bytes",
                   "timing_profile", "copy_observation"}
        for role_name, capture in captures.items():
            root = Path(capture["path"])
            verify(root)
            if (p.file_sha(root / "manifest.json") != capture["manifest_sha256"]
                    or p.file_sha(capture["guard_path"]) != capture["guard_sha256"]):
                raise RuntimeError("instrumented capture/guard link changed")
            previous = p.load_scope(root / "protocol.json", verify_payloads=False)
            if ({k: v for k, v in previous.items() if k not in allowed} !=
                    {k: v for k, v in spec.items() if k not in allowed}):
                raise RuntimeError("instrumented placement/resource/model scope differs")
            status = json.loads((root / "status.json").read_text())
            if status.get("role") != role_name or not all(status.get(k) is True for k in
                    ("completed", "source_unchanged", "checkpoint_unchanged")):
                raise RuntimeError("instrumented role did not complete unchanged")
        # Independent reduction re-audits these linked artifacts, their guards,
        # actual hardware and every output; this is only the launch prerequisite.


async def child(role, out):
    spec = p.load_scope(Path(out) / "protocol.json", verify_payloads=False)
    actual.assert_guard(spec)
    with actual.configured(spec):
        if role == "_worker":
            from OSDI_Evaluation.resubmission_replay.switching_pilot import pilot
            from OSDI_Evaluation.resubmission_replay.switching_compare import public
            from djinn.server.model_cache_v23 import ModelCacheV23
            import torch
            methods = (torch.Tensor.to, torch.Tensor.copy_, ModelCacheV23.retire_ring_model,
                       ModelCacheV23.reactivate_ring_model)
            try:
                with worker_observation(out, spec):
                    await (pilot.worker if spec["mode"] == "instrumented" else public.worker)(Path(out))
            finally:
                # Inherited startup precedes its own finally; cover that error
                # path without changing the historical worker implementation.
                (torch.Tensor.to, torch.Tensor.copy_, ModelCacheV23.retire_ring_model,
                 ModelCacheV23.reactivate_ring_model) = methods
            return 0
        return await public_client(Path(out), spec)


def public_children(out, spec):
    for port in spec["ports"].values():
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", port))
    env = dict(os.environ, **spec["worker_environment"], GENIE_CONTROL_PORT=str(spec["ports"]["control"]),
        GENIE_DATA_PORT=str(spec["ports"]["data"]), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    worker = None
    try:
        with (out / "worker.log").open("x") as log:
            worker = subprocess.Popen([sys.executable, "-B", "-m", MODULE, "_worker", "--out", str(out)],
                env=env, stdout=log, stderr=subprocess.STDOUT, cwd=REPO)
            deadline = time.monotonic() + spec["startup_deadline_s"]
            while not (out / "ready.json").is_file():
                if worker.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError("forward worker startup failed/deadline")
                time.sleep(.1)
            with (out / "client.log").open("x") as client_log:
                client_env = dict(env, CUDA_VISIBLE_DEVICES="", GENIE_CONTROL_PORT=str(spec["ports"]["client_control"]),
                    GENIE_DATA_PORT=str(spec["ports"]["client_data"]))
                result = subprocess.run([sys.executable, "-B", "-m", MODULE, "_client", "--out", str(out)],
                    env=client_env, stdout=client_log, stderr=subprocess.STDOUT, cwd=REPO, timeout=spec["client_deadline_s"])
            worker.wait(timeout=spec["worker_exit_deadline_s"])
            if result.returncode or worker.returncode:
                raise RuntimeError("forward public child failed; captures retained")
    finally:
        if worker is not None and worker.poll() is None:
            worker.terminate()
            try:
                worker.wait(timeout=5)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait(timeout=5)


def run(role, out, scope_path):
    if role not in GPU_ROLES:
        raise ValueError("unknown retained forward role")
    spec = p.load_scope(scope_path)
    launch_gate(spec, role)
    out = Path(out).resolve()
    parent = out.parent
    while not parent.exists():
        parent = parent.parent
    if shutil.disk_usage(parent).free < spec["output_disk_min_bytes"]:
        raise RuntimeError("insufficient frozen complete-output disk budget")
    files = source_files()
    with patch.object(actual, "source_files", lambda: files):
        entries = actual.capture_sources(out, scope_path)
    write(out / "protocol.json", spec)
    status = dict(schema="r9aj-p128-status/1", role=role, completed=False, start_ns=time.monotonic_ns(),
        scope_sha256=p.fingerprint(spec), contract_sha256=spec["contract_sha256"],
        timing_comparison=False, mode=spec["mode"], input_hashing_outside_response_timers=True)
    try:
        import torch
        import transformers
        torch.set_num_threads(1)
        status["environment"] = dict(python=sys.version, torch=torch.__version__, transformers=transformers.__version__)
        if role == "public":
            public_children(out, spec)
        elif native(out, spec, role):
            raise RuntimeError("native forward role failed; complete failure retained")
        status["completed"] = True
    except BaseException as exc:
        status.update(error=repr(exc), traceback=traceback.format_exc())
    finally:
        changes = [r["original"] for r in entries if not Path(r["original"]).is_file() or p.file_sha(r["original"]) != r["sha256"]]
        status["source_unchanged"] = not changes
        try:
            status["checkpoint_unchanged"] = p.load_scope(scope_path) == spec
        except BaseException as exc:
            status.update(checkpoint_unchanged=False, checkpoint_error=repr(exc))
        status["completed"] &= status["source_unchanged"] and status["checkpoint_unchanged"]
        status["end_ns"] = time.monotonic_ns()
        write(out / "source_boundary.json", dict(unchanged=not changes, changed_sources=changes))
        write(out / "status.json", status)
        from OSDI_Evaluation.resubmission_continuation.evidence import seal
        seal(out)
    return 0 if status["completed"] else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=(*GPU_ROLES, "_worker", "_client", "dry-run"))
    parser.add_argument("--scope", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--i-have-gpu-approval", action="store_true")
    args = parser.parse_args(argv)
    if args.role in {"_worker", "_client"}:
        return asyncio.run(child(args.role, args.out))
    if args.scope is None:
        raise RuntimeError("explicit frozen scope required")
    if args.role == "dry-run":
        spec = p.load_scope(args.scope, verify_payloads=False)
        print(json.dumps(dict(gpu_executed=False, out_created=False, model=spec["model"], mode=spec["mode"],
            phases={role: p.phases(spec, role) for role in GPU_ROLES}, disk_min_bytes=spec["output_disk_min_bytes"],
            requires_external_guard=True, qualification=spec["qualification"])))
        return 0
    if not args.i_have_gpu_approval:
        raise RuntimeError("main GPU approval and common guard required")
    return run(args.role, args.out, args.scope)


if __name__ == "__main__":
    raise SystemExit(main())
