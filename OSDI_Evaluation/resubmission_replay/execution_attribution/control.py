"""Synchronous harness adapter and isolated CPU/CUDA/Python profile collection.

The existing public diagnostic seam supplies real session ownership and invokes
commands under the worker's quiescent GPU guard. It never wraps an async call in
a Torch context. The ordinary algorithm is imported, not copied or reimplemented.
"""
from __future__ import annotations

import cProfile
from collections import defaultdict
import inspect
import io
import json
from pathlib import Path
import pstats
import time

from OSDI_Evaluation.resubmission_continuation.evidence import digest, write_json
from OSDI_Evaluation.resubmission_replay.execution_attribution import protocol as scope
from OSDI_Evaluation.resubmission_replay.switching_compare import baseline


def callable_identity(function):
    unwrapped = inspect.unwrap(function)
    code = getattr(unwrapped, "__code__", None)
    filename = None if code is None else str(Path(code.co_filename).resolve())
    return {"module": getattr(function, "__module__", None),
        "qualname": getattr(function, "__qualname__", None), "object_id": id(function),
        "unwrapped_object_id": id(unwrapped),
        "filename": filename, "first_line": None if code is None else code.co_firstlineno,
        "source_sha256": digest(filename) if filename and Path(filename).is_file() else None}


def stream_identity(torch, input_ids):
    if input_ids.device.type != "cuda":
        return {"device": str(input_ids.device), "cuda_stream": None}
    current = torch.cuda.current_stream(input_ids.device)
    return {"device": str(current.device), "cuda_stream": int(current.cuda_stream)}


def cache_metadata(torch, value):
    tensors = []
    def visit(item):
        if torch.is_tensor(item):
            tensors.append({"shape": list(item.shape), "device": str(item.device),
                "dtype": str(item.dtype), "inference": bool(item.is_inference())})
        elif isinstance(item, (tuple, list)):
            for child in item:
                visit(child)
        elif item is not None:
            raise TypeError("unqualified cache representation")
    visit(value)
    return tensors


def adapt_ordinary(hybrid, model, inputs, params, ordinary, event=None):
    """Only normalize an independent algorithm's return, never copy its loop."""
    start = time.monotonic_ns()
    session = ordinary(model, inputs["input_ids"], count=params["max_new_tokens"])
    body_end = time.monotonic_ns()
    eos_ids = hybrid._resolve_eos_ids(model, params)
    count = int(session.ids.shape[-1])
    result = {"generated_ids": session.ids, "past_key_values": session.cache, "logits": session.logits,
        "requested_new_tokens": params["max_new_tokens"], "generated_token_count": count,
        "stop_reason": "max_new_tokens", "eos_position": hybrid.eos_position_from_sequence(session.ids, eos_ids),
        "eos_index_convention": "index into generated_ids, 0-based", "stop_on_eos": False,
        "eos_token_ids": list(eos_ids), "pending_suffix": session.ids[..., -1:],
        "cached_generated_tokens": max(count - 1, 0)}
    if event is not None:
        event["body_start_ns"], event["body_end_ns"] = start, body_end
        event["adapter_start_ns"], event["adapter_end_ns"] = body_end, time.monotonic_ns()
    return result


def collect_profile(torch, directory, invoke, *, use_cuda):
    """One instrumented call; exported time sums are NOT wall-clock latency.

    CUDA events below are device events (kernels and DMA, distinguished in the
    Chrome trace), not recursively summed operator GPU times. Operator inclusive
    times overlap by construction and must not be summed as execution duration.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    activities = [torch.profiler.ProfilerActivity.CPU]
    if use_cuda:
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    python = cProfile.Profile()
    torch_profile = torch.profiler.profile(activities=activities,
        record_shapes=True, with_stack=False, profile_memory=False)
    result, failure = None, None
    try:
        with torch_profile:
            python.enable()
            try:
                with torch.profiler.record_function("r9ac_selected_generation_body"):
                    result = invoke()
            finally:
                python.disable()
    except BaseException as exc:
        failure = exc
    finally:
        python.dump_stats(str(directory / "python.pstats"))
        stats = pstats.Stats(python)
        functions = []
        for (filename, line, name), (primitive, total, self_s, cumulative_s, callers) in stats.stats.items():
            functions.append({"file": filename, "line": line, "function": name,
                "primitive_calls": primitive, "total_calls": total,
                "self_seconds": self_s, "cumulative_seconds": cumulative_s,
                "callers": [{"file": key[0], "line": key[1], "function": key[2],
                             "counts_times": list(value) if isinstance(value, tuple) else value}
                            for key, value in callers.items()]})
        write_json(directory / "python.json", {"functions": functions,
            "total_calls": stats.total_calls, "primitive_calls": stats.prim_calls,
            "total_self_seconds": stats.total_tt})
        table = io.StringIO()
        pstats.Stats(python, stream=table).sort_stats("cumulative").print_stats()
        with (directory / "python.txt").open("x") as stream:
            stream.write(table.getvalue())
    if failure is not None:
        write_json(directory / "failure.json", {"error": repr(failure), "timing_eligible": False})
        raise failure
    torch_profile.export_chrome_trace(str(directory / "trace.json"))
    averages = torch_profile.key_averages(group_by_input_shape=True)
    operators = [{"name": item.key, "count": item.count, "input_shapes": item.input_shapes,
        "device_type": str(item.device_type), "self_cpu_us": item.self_cpu_time_total,
        "cpu_total_us": item.cpu_time_total, "self_device_us": item.self_device_time_total,
        "device_total_us": item.device_time_total} for item in averages]
    with (directory / "operators.txt").open("x") as stream:
        stream.write(averages.table(sort_by="self_cpu_time_total", row_limit=-1))
    write_json(directory / "operators.json", {"inclusive_times_overlap": True, "operators": operators})
    device_events = []
    tagged_names = defaultdict(lambda: {"count": 0, "total_us": 0.0})
    for item in torch_profile.events():
        if item.device_type != torch.autograd.DeviceType.CUDA:
            continue
        elapsed = item.time_range.elapsed_us()
        device_events.append({"name": item.name, "device_index": item.device_index,
            "start_us": item.time_range.start, "end_us": item.time_range.end, "elapsed_us": elapsed})
        tagged_names[item.name]["count"] += 1
        tagged_names[item.name]["total_us"] += elapsed
    write_json(directory / "device_events.json", {"events": device_events,
        "by_name": [{"name": name, **values} for name, values in tagged_names.items()],
        "interpretation": "CUDA-tagged profiler events, including user annotations; not kernel-only or GPU busy time. Use Chrome kernel/gpu_memcpy/gpu_memset categories for physical activity."})
    metadata = {"activities": ["CPU", "CUDA"] if use_cuda else ["CPU"],
        "python_profile": True, "timing_eligible": False, "operator_groups": len(operators),
        "python_functions": len(functions), "cuda_device_event_count": len(device_events),
        "files": [{"file": p.name, "sha256": digest(p), "bytes": p.stat().st_size}
                  for p in sorted(directory.iterdir()) if p.is_file()]}
    write_json(directory / "profile.json", metadata)
    return result, metadata


class ExecutionAttributionControl:
    """Drop-in for a harness seam, NOT a changed production execution mode."""
    def __init__(self, torch_module, hybrid_module, *, out):
        self.torch, self.hybrid, self.out = torch_module, hybrid_module, Path(out)
        self.original = hybrid_module.run_generation_loop
        # Strip ONLY the baseline's inference_mode decorator. Do not construct a
        # HostImage (which changes requires_grad), and do not use another model.
        self.ordinary = baseline.ordinary_greedy.__wrapped__
        self.enabled, self.epoch, self.owner = False, 0, None
        self.events, self.loops = [], []
        self.original_identity, self.ordinary_identity = callable_identity(self.original), callable_identity(self.ordinary)
        self.wrapper = self._execute
        hybrid_module.run_generation_loop = self.wrapper

    def loop_identity(self):
        current = self.hybrid.run_generation_loop
        return {"installed_is_wrapper": current is self.wrapper, "current_id": id(current),
            "wrapper_id": id(self.wrapper), "original_id": id(self.original), "synchronous": True,
            "selected": "ordinary" if self.enabled else "production",
            "selected_callable": self.ordinary_identity if self.enabled else self.original_identity,
            "selected_is_baseline_unwrapped": self.ordinary is baseline.ordinary_greedy.__wrapped__}

    def set_mode(self, command, assert_quiescent):
        if (not isinstance(command, dict) or set(command) != {"op", "enabled", "fingerprint"}
                or command["op"] != "execution_mode" or type(command["enabled"]) is not bool
                or not isinstance(command["fingerprint"], str) or not command["fingerprint"]):
            raise ValueError("explicit R9-AC loop selector required")
        assert_quiescent()
        if self.owner is not None:
            raise RuntimeError("loop selection requires no active request")
        if self.epoch >= len(scope.VISITS):
            raise RuntimeError("bounded R9-AC visit count exhausted")
        phase, selected = scope.VISITS[self.epoch]
        if command["enabled"] is not (selected == "ordinary"):
            raise ValueError("R9-AC prospective visit order violated")
        if len(self.loops) != self.epoch:
            raise RuntimeError("previous selected visit did not execute exactly once")
        self.enabled, self.epoch = command["enabled"], self.epoch + 1
        event = {"schema": scope.SCHEMA, "enabled": self.enabled, "loop": selected,
            "phase": phase, "ordinal": self.epoch - 1, "epoch": self.epoch,
            "fingerprint": command["fingerprint"], "monotonic_ns": time.monotonic_ns(),
            "loop_identity": self.loop_identity()}
        self.events.append(event)
        return dict(event)

    def _execute(self, model, inputs, params):
        torch = self.torch
        if not self.owner or not self.epoch or len(self.loops) != self.epoch - 1:
            raise RuntimeError("one owned synchronous loop required per selected visit")
        if torch.is_grad_enabled() or torch.is_inference_mode_enabled():
            raise RuntimeError("R9-AC requires surrounding no_grad without inference_mode")
        if (list(inputs["input_ids"].shape) != [1, 23]
                or inputs.get("past_key_values") is not None
                or params.get("max_new_tokens") != 50 or params.get("do_sample", False)
                or params.get("stop_on_eos", False)
                or any(inputs.get(k) is not None for k in ("attention_mask", "position_ids", "cache_position"))):
            raise ValueError("R9-AC requires the frozen fresh unpadded greedy G50 profile")
        phase, selected = scope.VISITS[self.epoch - 1]
        flags = {name: bool(p.requires_grad) for name, p in model.named_parameters()}
        event = {"owner": self.owner, "epoch": self.epoch, "ordinal": self.epoch - 1,
            "phase": phase, "loop": selected, "enabled": self.enabled,
            "model_instance": id(model), "stream": stream_identity(torch, inputs["input_ids"]),
            "torch_num_threads": torch.get_num_threads(),
            "actual_grad_enabled": torch.is_grad_enabled(), "actual_inference_mode": torch.is_inference_mode_enabled(),
            "parameter_requires_grad": flags, "parameter_count": len(flags), "requires_grad_count": sum(flags.values()),
            "loop_identity": self.loop_identity(), "model_forward_identity": callable_identity(model.forward),
            "forwards": [], "profiled": phase == "profile", "start_ns": time.monotonic_ns()}
        self.loops.append(event)
        original_forward = model.forward
        had_instance_forward, instance_forward = "forward" in model.__dict__, model.__dict__.get("forward")

        def forward(*args, **kwargs):
            ids = kwargs.get("input_ids")
            before_cache = kwargs.get("past_key_values")
            item = {"ordinal": len(event["forwards"]), "input_shape": list(ids.shape),
                "input_device": str(ids.device), "input_dtype": str(ids.dtype),
                "cache_present": before_cache is not None, "stream": stream_identity(torch, ids),
                "torch_num_threads": torch.get_num_threads(),
                "grad_enabled": torch.is_grad_enabled(), "inference_mode": torch.is_inference_mode_enabled(),
                "start_ns": time.monotonic_ns()}
            event["forwards"].append(item)
            try:
                output = original_forward(*args, **kwargs)
                item.update(success=True, logits_shape=list(output.logits.shape), logits_dtype=str(output.logits.dtype))
                return output
            except BaseException as exc:
                item.update(success=False, error=repr(exc))
                raise
            finally:
                item["end_ns"] = time.monotonic_ns()

        def invoke():
            if self.enabled:
                event["executed_callable"] = {**self.ordinary_identity, "object_id": id(self.ordinary)}
                return adapt_ordinary(self.hybrid, model, inputs, params, self.ordinary, event)
            event["executed_callable"] = {**self.original_identity, "object_id": id(self.original)}
            event["body_start_ns"] = time.monotonic_ns()
            try:
                return self.original(model, inputs, params)
            finally:
                event["body_end_ns"] = time.monotonic_ns()
                event["adapter_start_ns"] = event["adapter_end_ns"] = None

        model.forward = forward
        try:
            if phase == "profile":
                directory = self.out / "profiles" / f"{self.epoch - 1}_{selected}"
                result, metadata = collect_profile(torch, directory, invoke,
                    use_cuda=inputs["input_ids"].device.type == "cuda")
                event["profile"] = {"directory": str(directory.relative_to(self.out)), **metadata}
            else:
                result = invoke()
            event["returned_cache"] = cache_metadata(torch, result["past_key_values"])
            event["success"] = True
            return result
        except BaseException as exc:
            event.update(success=False, error=repr(exc))
            raise
        finally:
            if had_instance_forward:
                model.forward = instance_forward
            else:
                delattr(model, "forward")
            event.update(end_ns=time.monotonic_ns(), restored_grad_enabled=torch.is_grad_enabled(),
                restored_inference_mode=torch.is_inference_mode_enabled(),
                model_forward_restored=(model.forward == original_forward),
                parameter_flags_unchanged=flags == {name: bool(p.requires_grad) for name, p in model.named_parameters()})

    def close(self):
        self.hybrid.run_generation_loop = self.original
