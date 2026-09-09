"""Small R9-W public-generation pressure helpers, not another worker/driver.

The main harness owns public requests, original wire payloads, model-forward
counters, monitoring, source seals and qualification. This module owns a scoped
held ballast and scalar observations. Its planning inputs are the SAME actual
public G2 opt-in request's successful warm execution, current phase high-water,
actual metadata-only logits floor and current warmed driver headroom. It never
sets/lowers high-water, changes the 2.5 GiB safety margin, substitutes a synthetic
copy demand, closes/recreates the refused target, or retunes a missed target.

The prospective 41 GiB live cap is specific to this public-model fixture. The
calibrated peak budget is an experimental safety screen, not a model-workspace
upper-bound theorem or a new runtime admission predictor.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import gc
import hashlib
import json
import math
from pathlib import Path
import time
import weakref

GIB, MIB = 1024**3, 1024**2
SAFETY_BYTES = 5 * GIB // 2
KV_BYTES = 469819392
# The pinned host allocator rounds each of the 56 FP16 leaves independently.
# This is a conservative fresh-host screen, not the logical KV byte count.
HOST_RESERVED_PER_IMAGE = 56 * (1 << ((KV_BYTES // 56) - 1).bit_length())
MODE = "qwen2_last_position_v1"
PHASE = "llm_prefill"
OPS = frozenset(("pressure_prepare", "pressure_allocate", "pressure_observe", "pressure_release"))


class PressureRefused(RuntimeError):
    """The declared fixture cannot safely/discriminatingly proceed."""


def require(condition, message):
    if not condition:
        raise PressureRefused(message)


def primitive(value):
    return json.loads(json.dumps(value, allow_nan=False))


def binding_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def host_available_bytes():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise PressureRefused("MemAvailable is unavailable")


@dataclass(frozen=True)
class PressureConfig:
    blocker_count: int = 4
    max_live_device_bytes: int = 41 * GIB
    max_ballast_bytes: int = 40 * GIB
    min_host_available_bytes: int = 8 * GIB
    target_shortfall_bytes: int = 128 * MIB
    tolerance_bytes: int = 32 * MIB
    ballast_chunk_bytes: int = GIB

    def validate(self):
        require(all(type(v) is int and v > 0 for v in asdict(self).values()), "positive integer fixture configuration required")
        require(self.blocker_count == 4, "only the declared four real blocker sessions are selected")
        require(self.max_live_device_bytes == 41 * GIB, "public pressure live cap is prospectively fixed at 41 GiB")
        require(self.tolerance_bytes >= 2 * MIB and self.tolerance_bytes < self.target_shortfall_bytes < KV_BYTES,
                "shortfall/tolerance cannot identify the declared release boundary")
        require(self.ballast_chunk_bytes % (2 * MIB) == 0, "ballast chunks must be 2 MiB aligned")
        return self


def generation_request(case, session_id, *, previous=None):
    """CPU-only public request spec; continuation uses the actual received IDs."""
    prompt, tool = list(case["prompt_ids"]), list(case["tool_ids"])
    require(len(prompt) == 8192 and len(tool) == 8 and all(type(t) is int for t in prompt + tool),
            "selected case must retain its exact 8192+8 token geometry")
    hints = dict(use_generate=True, max_new_tokens=2, do_sample=False, stop_on_eos=False,
                 generation_response=True, generation_projection=MODE,
                 session_id=session_id, execution_phase=PHASE)
    if previous is None:
        sent, full = prompt, prompt
    else:
        generation = previous.get("generation")
        if not isinstance(generation, dict):
            generation = previous.get("metrics", {}).get("generation")
        require(isinstance(generation, dict), "actual successful generation contract is required")
        ids = generation.get("generated_ids")
        require(isinstance(ids, list) and len(ids) == 2 and all(type(t) is int for t in ids)
                and generation.get("pending_suffix") == ids[-1:]
                and generation.get("cached_generated_tokens") == 1
                and generation.get("stop_reason") == "max_new_tokens",
                "refused/G1/EOS/malformed response cannot supply a continuation")
        sent, full = ids[-1:] + tool, prompt + ids + tool
    return dict(id=session_id, sent_ids=sent, full_prompt_ids=full, hints=hints)


def disjoint_ranges_bytes(rows):
    end, total = -1, 0
    for row in sorted(rows, key=lambda r: r["address"]):
        address, size = row["address"], row["bytes"]
        require(type(address) is int and type(size) is int and address > 0 and size > 0,
                "malformed real KV storage range")
        require(address >= end, "blocker tensors share/overlap storage; logical counts are not physical release")
        end = address + size
        total += size
    return total


def plan_pressure(config, memory, calibration, blocker_bytes):
    """Pure one-shot plan from freshly observed service state, never copy bytes."""
    config.validate()
    require(all(type(memory.get(k)) is int and memory[k] >= 0
                for k in ("allocated", "free", "host_available_bytes")),
            "actual device/host headroom observations are required")
    host_park_reserved = config.blocker_count * HOST_RESERVED_PER_IMAGE
    require(memory["host_available_bytes"] >= host_park_reserved + config.min_host_available_bytes,
            "fresh rounded blocker host storage would spend the 8 GiB available-host floor")
    required_fields = ("phase_highwater_bytes", "known_logits_floor_bytes", "warm_first_peak_bytes",
                       "warm_resume_peak_bytes", "warm_first_resident_bytes")
    require(all(type(calibration.get(k)) is int and calibration[k] > 0 for k in required_fields),
            "complete actual generation calibration is required")
    require(calibration.get("safety_margin_bytes") == SAFETY_BYTES, "unchanged 2.5 GiB safety margin required")
    require(blocker_bytes == config.blocker_count * KV_BYTES, "four independent real blocker images required")
    highwater, floor = calibration["phase_highwater_bytes"], calibration["known_logits_floor_bytes"]
    require(highwater >= max(calibration["warm_first_peak_bytes"], calibration["warm_resume_peak_bytes"]),
            "current high-water cannot precede or undercut the completed warm requests")
    required = max(highwater, floor)
    # Continuation starts with the target's newly retained KV already live.
    # Keep this cap screen distinct from the actual runtime reservation R.
    peak_budget = max(required, calibration["warm_first_peak_bytes"],
                      calibration["warm_first_resident_bytes"] + calibration["warm_resume_peak_bytes"])
    target_free = required + SAFETY_BYTES - config.target_shortfall_bytes
    require(target_free > SAFETY_BYTES, "declared pressure would cross the physical safety reserve")
    room = memory["free"] - target_free
    require(room > 0, "insufficient measured headroom for a controlled held-ballast fixture")
    ballast = room // (2 * MIB) * (2 * MIB)
    require(0 < ballast <= config.max_ballast_bytes, "needed ballast exceeds the declared bound")
    before_live = memory["allocated"] + ballast
    after_peak = before_live - blocker_bytes + peak_budget
    require(max(before_live, after_peak) <= config.max_live_device_bytes,
            "observed before/after generation peak screen exceeds the fixed 41 GiB cap")
    require(memory["free"] - ballast >= SAFETY_BYTES, "fresh ballast would spend the admission safety reserve")
    return dict(required_bytes=required, phase=PHASE, phase_highwater_bytes=highwater,
                known_logits_floor_bytes=floor, safety_margin_bytes=SAFETY_BYTES,
                threshold_bytes=required + SAFETY_BYTES, target_free_bytes=target_free,
                expected_free_bytes=memory["free"] - ballast, ballast_bytes=ballast,
                blocker_release_bytes=blocker_bytes, before_live_bound=before_live,
                host_park_logical_bytes=blocker_bytes, host_park_reserved_bound_bytes=host_park_reserved,
                after_peak_screen_bytes=after_peak, calibrated_peak_screen_bytes=peak_budget,
                calibration=primitive(calibration), basis_memory=primitive(memory),
                scope="same actual warmed public generation; historical high-water retained; not a workspace guarantee")


def require_pressure_target(config, plan, observed):
    require(abs(observed["free"] - plan["target_free_bytes"]) <= config.tolerance_bytes,
            "actual pressure missed target; retain failure without retuning ballast")
    require(SAFETY_BYTES < observed["free"] < plan["threshold_bytes"],
            "fixture is not safely below the unchanged generation admission threshold")
    require(observed["allocated"] <= config.max_live_device_bytes, "observed live cap crossed")


def _legacy(cache):
    if isinstance(cache, (tuple, list)):
        return cache
    from djinn.server.host_swap_pool_v2 import _dynamic_cache_to_legacy
    return _dynamic_cache_to_legacy(cache)


class PressureGate:
    """Worker extension; constructor/observe are CUDA-free and retain no model.

    Main wraps the actual HybridExecutor method as:
      token = gate.execution_begin(executor, model, inputs, args, kwargs)
      gate.execution_end(token, result=(prepared_output, metrics), error=exc)
    The parent owns a separate model.forward counter and original response tap.
    Call diagnostic *before* the ordinary worker diagnostic takes its GPU guard;
    the four pressure commands acquire the existing guard themselves.
    """
    def __init__(self, out, config=None):
        self.out = Path(out)
        self.config = (config or PressureConfig()).validate()
        self.server = self.manager = None
        self._models = {}
        self._ballast = []
        self._allocation_attempted = False
        self.report = dict(schema="r9w-public-pressure-worker/1", configuration=asdict(self.config),
                           executions=[], commands=[], snapshots={}, plan=None, failure=None,
                           prepared=False, allocated=False, released=False,
                           scope="producer observations only; independent audit owns qualification")

    def bind(self, server, manager):
        require(self.server is None and self.manager is None, "worker binding is one-shot")
        self.server, self.manager = server, manager

    def handles(self, command):
        return isinstance(command, dict) and command.get("op") in OPS

    def observe(self):
        """Return captured primitives, not a fresh GPU observation."""
        return primitive(self.report)

    def _save(self):
        self.out.mkdir(parents=True, exist_ok=True)
        path = self.out / "pressure_worker.json"
        temporary = self.out / "pressure_worker.pending.json"
        temporary.write_text(json.dumps(self.report, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)

    def execution_begin(self, executor, model, inputs, args, kwargs):
        token = len(self.report["executions"])
        row = dict(index=token, began_ns=time.monotonic_ns(), completed=False,
                   session_id=kwargs.get("session_id", args[0] if args else None),
                   execution_phase=kwargs.get("execution_phase", args[2] if len(args) > 2 else None))
        self.report["executions"].append(row)
        try:
            ids = inputs.get("input_ids")
            require(ids is not None and str(ids.device) == "cpu", "CPU request IDs required for tensor-free capture")
            params = primitive(inputs.get("_generation_params", {}))
            binding = dict(input_ids=ids.tolist(), generation_params=params,
                           execution_phase=row["execution_phase"],
                           model_class=type(model).__module__ + "." + type(model).__qualname__,
                           model_revision=getattr(getattr(model, "config", None), "_commit_hash", None))
            from djinn.server.generation_workspace import generation_workspace_floor
            row.update(request=binding, request_sha256=binding_sha256(binding),
                       known_logits_floor_bytes=generation_workspace_floor(model, inputs, params),
                       cache_supplied=inputs.get("past_key_values") is not None,
                       model_identity=id(model))
            self._models[id(model)] = weakref.ref(model)
        except Exception as exc:
            row["capture_error"] = repr(exc)
        return token

    def execution_end(self, token, result=None, error=None):
        row = self.report["executions"][token]
        require("ended_ns" not in row, "execution completion cannot be recorded twice")
        row["ended_ns"] = time.monotonic_ns()
        if error is not None:
            row["error"] = repr(error)
        else:
            try:
                output, metrics = result
                peak = metrics.memory_peak_mb
                require(type(peak) in (int, float) and math.isfinite(peak) and peak >= 0,
                        "actual allocator peak metric is missing")
                row.update(completed=bool(metrics.success), memory_peak_bytes=int(peak * MIB),
                           duration_ms=float(metrics.duration_ms),
                           projection=primitive(output.get("generation_projection")) if isinstance(output, dict) else None)
            except Exception as exc:
                row["capture_error"] = repr(exc)
        self._save()

    def _placement(self):
        sessions = {}
        for sid, session in self.manager._sessions.items():
            pairs = _legacy(session.kv_cache) if session.kv_cache is not None else None
            ranges = []
            if pairs:
                for pair in pairs:
                    for tensor in pair:
                        ranges.append(dict(address=int(tensor.data_ptr()), bytes=tensor.numel() * tensor.element_size(),
                                           storage_bytes=int(tensor.untyped_storage().nbytes()),
                                           shape=list(tensor.shape), dtype=str(tensor.dtype),
                                           contiguous=bool(tensor.is_contiguous()), device=str(tensor.device)))
            sessions[sid] = dict(cache_len=int(pairs[0][0].shape[-2]) if pairs else None,
                                 kv_resident=pairs is not None, is_swapped=bool(session.is_swapped),
                                 device_bytes=sum(r["bytes"] for r in ranges), ranges=ranges,
                                 step_count=session.step_count,
                                 had_authoritative_kv=bool(getattr(session, "had_authoritative_kv", False)))
        return sessions

    def _snapshot(self, tag, torch, controller):
        require(tag not in self.report["snapshots"], "snapshot tags cannot be reused")
        from djinn.server.host_swap_pool_v2 import get_swap_pool
        torch.cuda.synchronize(0)
        free, total = torch.cuda.mem_get_info(0)
        pool = get_swap_pool()
        memory = dict(allocated=int(torch.cuda.memory_allocated(0)), reserved=int(torch.cuda.memory_reserved(0)),
                      free=int(free), total=int(total), peak_allocated=int(torch.cuda.max_memory_allocated(0)),
                      peak_reserved=int(torch.cuda.max_memory_reserved(0)))
        stats = torch.cuda.memory_stats(0)
        observation = dict(memory, tag=tag, monotonic_ns=time.monotonic_ns(),
                           sessions=self._placement(), host_mappings={sid: int(m.size_bytes) for sid, m in pool.swapped_sessions.items()},
                           host=dict(torch.cuda.memory.host_memory_stats()), controller=controller.stats(),
                           host_available_bytes=host_available_bytes(),
                           num_device_alloc=stats.get("num_device_alloc"), num_device_free=stats.get("num_device_free"),
                           ballast_bytes=sum(t.numel() for t in self._ballast), executor_begins=len(self.report["executions"]))
        self.report["snapshots"][tag] = observation
        require(max(memory["allocated"], memory["peak_allocated"]) <= self.config.max_live_device_bytes,
                "actual live/peak allocation exceeds fixed 41 GiB cap")
        require(observation["host_available_bytes"] >= self.config.min_host_available_bytes,
                "actual available host memory fell below the declared 8 GiB floor")
        return observation

    def _calibrate(self, command, torch, controller):
        require(not self.report["prepared"] and self.report["plan"] is None and not self._allocation_attempted,
                "pressure preparation cannot be repeated")
        warm_id, blockers, target = command["warm_session_id"], command["blocker_ids"], command["target_id"]
        require(isinstance(blockers, list) and len(blockers) == self.config.blocker_count and len(set(blockers)) == len(blockers)
                and warm_id not in blockers and target not in blockers and warm_id != target,
                "warm, target and four blocker owners must be distinct")
        require(warm_id not in self.manager._sessions and target not in self.manager._sessions,
                "warm must be closed and target fresh before pressure preparation")
        warm = [r for r in self.report["executions"] if r["session_id"] == warm_id]
        require(len(warm) == 2 and all(r.get("completed") and not r.get("capture_error") for r in warm),
                "exact public warm first and continuation executions are required")
        first, resume = warm
        request = first["request"]
        params = request["generation_params"]
        require(request["execution_phase"] == PHASE and len(request["input_ids"]) == 1
                and len(request["input_ids"][0]) == 8192 and not first["cache_supplied"]
                and params.get("generation_projection") == MODE and params.get("max_new_tokens") == 2
                and params.get("do_sample", False) is False
                and params.get("stop_on_eos", False) is False, "warm contract is not the selected public G2 opt-in")
        # use_generate is consumed by server routing and is deliberately absent
        # from _generation_params. The parent independently binds the actual
        # public hint; the head-call evidence below proves this execution path.
        require(resume["request"]["generation_params"] == params and resume["request"]["execution_phase"] == PHASE
                and len(resume["request"]["input_ids"]) == 1 and len(resume["request"]["input_ids"][0]) == 9
                and resume["cache_supplied"], "actual nine-token cached warm continuation is required")
        for row, positions in ((first, 8193), (resume, 10)):
            projection = row.get("projection") or {}
            require(projection.get("mode") == MODE and projection.get("first_full_reason") is None
                    and projection.get("head_calls") == 2 and projection.get("final_projection_calls") == 1
                    and projection.get("full_projection_calls") == 1 and projection.get("input_positions") == positions
                    and projection.get("projected_positions") == 2,
                    "warm execution did not exercise the actual selected projection contract")
        placement = self._placement()
        require(set(placement) == set(blockers), "unexpected live session owner before pressure preparation")
        ranges = []
        for sid in blockers:
            rows = [r for r in self.report["executions"] if r["session_id"] == sid]
            require(len(rows) == 1 and rows[0].get("completed") and not rows[0].get("capture_error")
                    and rows[0]["request_sha256"] == first["request_sha256"] and not rows[0]["cache_supplied"],
                    "each blocker must be an actual independent execution of the same selected first request")
            state = placement[sid]
            require(state["kv_resident"] and not state["is_swapped"] and state["cache_len"] == 8193
                    and state["device_bytes"] == KV_BYTES and len(state["ranges"]) == 56,
                    "blocker is not the actual complete 8193-token resident cache")
            require(all(r["shape"] == [1, 4, 8193, 128] and r["dtype"] == "torch.float16"
                        and r["device"] == "cuda:0" and r["contiguous"] and r["storage_bytes"] == r["bytes"]
                        for r in state["ranges"]), "blocker storage geometry is outside the scoped exact allocation")
            ranges.extend(state["ranges"])
        actual_blocker_bytes = disjoint_ranges_bytes(ranges)
        model = self._models[first["model_identity"]]()
        require(model is not None, "the warmed model is no longer the actual resident model")
        from djinn.server.generation_workspace import generation_workspace_floor
        floor = generation_workspace_floor(model, {"input_ids": torch.tensor(request["input_ids"], dtype=torch.long)}, params)
        require(floor == first["known_logits_floor_bytes"] and type(floor) is int and floor > 0,
                "actual warmed request/model floor drifted")
        require(controller.safety_margin_bytes == SAFETY_BYTES, "runtime safety margin changed")
        calibration = dict(phase_highwater_bytes=controller.workspace_bytes(PHASE), known_logits_floor_bytes=floor,
                           warm_first_peak_bytes=first["memory_peak_bytes"], warm_resume_peak_bytes=resume["memory_peak_bytes"],
                           warm_first_resident_bytes=KV_BYTES, safety_margin_bytes=controller.safety_margin_bytes,
                           warm_session_id=warm_id, warm_indices=[first["index"], resume["index"]],
                           request_sha256=first["request_sha256"], model_identity=first["model_identity"])
        self.report.update(warm_session_id=warm_id, blocker_ids=list(blockers), target_id=target,
                           request=primitive(request), blocker_ranges=ranges)
        # This is fixture preparation, before the pressure decision. A single
        # explicit device-cache flush removes unrelated reclaimable warm cache.
        # No private pinned-host allocator drain is performed here.
        self._snapshot("prepare_before_cache_release", torch, controller)
        gc.collect()
        torch.cuda.synchronize(0)
        torch.cuda.empty_cache()
        prepared = self._snapshot("prepared", torch, controller)
        self.report["plan"] = plan_pressure(self.config, prepared, calibration, actual_blocker_bytes)
        self.report["prepared"] = True
        return self.report["plan"]

    async def diagnostic(self, command):
        require(self.handles(command), "unknown pressure command")
        require(self.server is not None and self.manager is not None, "pressure helper is not bound to the real worker")
        import torch
        from djinn.server.gpu_reservation import get_gpu_reservation_controller
        from djinn.server.gpu_serialization import gpu_execution_guard
        controller = get_gpu_reservation_controller()
        entry = dict(command=primitive(command), began_ns=time.monotonic_ns())
        self.report["commands"].append(entry)
        try:
            async with gpu_execution_guard(phase="r9w_pressure_fixture"):
                op = command["op"]
                if op == "pressure_prepare":
                    answer = self._calibrate(command, torch, controller)
                elif op == "pressure_allocate":
                    require(self.report["prepared"] and not self._allocation_attempted and not self.report["released"],
                            "ballast allocation is one-shot after preparation")
                    self._allocation_attempted = True
                    plan = self.report["plan"]
                    require(controller.workspace_bytes(PHASE) == plan["phase_highwater_bytes"]
                            and controller.safety_margin_bytes == SAFETY_BYTES, "policy drift between prepare and allocation")
                    require(host_available_bytes() >= plan["host_park_reserved_bound_bytes"] + self.config.min_host_available_bytes,
                            "host headroom changed before the one-shot ballast allocation")
                    remaining = plan["ballast_bytes"]
                    while remaining:
                        size = min(remaining, self.config.ballast_chunk_bytes)
                        free, _ = torch.cuda.mem_get_info(0)
                        require(int(free) - size >= SAFETY_BYTES, "fresh ballast allocation would spend the safety reserve")
                        # An exact diagnostic allocation-site reservation, not
                        # a substitute generation/restore workload or high-water.
                        with controller.reservation(phase="r9w_fixture_ballast", required_bytes=size, device=0):
                            tensor = torch.empty(size, dtype=torch.uint8, device="cuda:0")
                            tensor[0], tensor[-1] = 37, 73
                            self._ballast.append(tensor)
                            del tensor
                        remaining -= size
                    observed = self._snapshot("ballast_allocated", torch, controller)
                    require_pressure_target(self.config, plan, observed)
                    self.report["allocated"] = True
                    answer = observed
                elif op == "pressure_observe":
                    answer = self._snapshot(command["tag"], torch, controller)
                else:
                    # Idempotent failure/shutdown cleanup. The parent closes
                    # sessions itself; never hide retry/session-state defects.
                    self._ballast.clear()
                    gc.collect()
                    torch.cuda.synchronize(0)
                    if not self.report["released"]:
                        self.report["released"] = True
                        answer = self._snapshot("ballast_released", torch, controller)
                    else:
                        answer = self.report["snapshots"]["ballast_released"]
            entry["completed"] = True
            return primitive(answer)
        except Exception as exc:
            entry["error"] = repr(exc)
            self.report["failure"] = dict(command=command["op"], error=repr(exc))
            raise
        finally:
            entry["ended_ns"] = time.monotonic_ns()
            self._save()
