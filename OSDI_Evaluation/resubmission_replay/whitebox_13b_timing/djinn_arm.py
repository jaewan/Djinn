"""Normal Djinn wire endpoint with explicitly separate qualification observers.

The timed executor method is the unmodified production callable.  Only setup,
quiescent diagnostic commands, and separately labelled qualification requests
perform inventories, diagnostic hook installation or evidence writes.  This
module is a research acquisition adapter, not a runtime change.
"""
from __future__ import annotations

import asyncio
from contextlib import ExitStack
import hashlib
import inspect
import json
from multiprocessing.connection import Client, Listener
import os
from pathlib import Path
import threading
import time
import traceback


AUTH = b"whitebox13b-timing-local-observer-not-a-security-boundary"


def callable_identity(fn):
    """Scalar code provenance; called only at observer/setup boundaries."""
    code = getattr(fn, "__code__", None)
    path = inspect.getsourcefile(fn)
    return {"module": getattr(fn, "__module__", None),
        "qualname": getattr(fn, "__qualname__", None), "process_object_id": id(fn),
        "source_file": path, "first_line": None if code is None else code.co_firstlineno,
        "source_sha256": None if path is None else hashlib.sha256(Path(path).read_bytes()).hexdigest()}


class ExecutionInstrumentation:
    """Quiescent on/off switch; timing mode does not execute a diagnostic shim.

    The caller must hold the existing GPU execution guard for mode/episode
    commands.  An explicit open episode forbids any instrumentation mutation or
    intrusive observation until the client has received all results and closed
    its owner.  No context manager spans ``await`` to alter Torch grad mode.
    """
    def __init__(self, executor_type, *, torch_module=None):
        self.executor_type = executor_type
        self.original = executor_type.execute_with_lazy_outputs
        self.original_identity = callable_identity(self.original)
        self.torch = torch_module
        self.events, self.transitions, self.episodes = [], [], []
        self.active_calls = 0
        self.active_hooks = 0
        self.episode = None
        self.mode = "timing"
        self.wrapper = self._wrapper()
        self.wrapper_identity = callable_identity(self.wrapper)

    def _wrapper(self):
        async def qualified(executor, model, inputs, *args, **kwargs):
            if self.mode != "qualification" or self.episode is not None:
                raise RuntimeError("qualification observer entered outside its declared mode")
            if self.active_calls:
                raise RuntimeError("overlapping qualification requests are outside this serialized profile")
            torch = self.torch
            if torch is None:
                import torch
            from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual.public import json_value
            owner = kwargs.get("session_id", args[0] if args else None)
            row = {"index": len(self.events), "owner": owner,
                "request": json_value(inputs.get("_continuation")), "mode": "qualification",
                "visits": [], "forward_contexts": [], "start_ns": time.monotonic_ns(),
                "success": False, "output_produced": False}
            self.events.append(row)
            self.active_calls += 1
            try:
                with ExitStack() as hooks:
                    for index, block in enumerate(model.model.layers):
                        def visit(_module, block_args, block_kwargs, index=index):
                            hidden = block_args[0] if block_args else None
                            cuda = hidden is not None and hidden.device.type == "cuda"
                            row["visits"].append("block:" + str(index))
                            row["forward_contexts"].append({"block": index,
                                "use_cache": block_kwargs.get("use_cache"),
                                "grad_enabled": torch.is_grad_enabled(),
                                "inference_mode": torch.is_inference_mode_enabled(),
                                "stream": int(torch.cuda.current_stream(hidden.device).cuda_stream) if cuda else None,
                                "hidden_shape": list(hidden.shape) if hidden is not None else None})
                        handle = block.register_forward_pre_hook(visit, with_kwargs=True)
                        hooks.callback(handle.remove)
                        self.active_hooks += 1
                    for name, module in (("final_norm", model.model.norm), ("lm_head", model.lm_head)):
                        handle = module.register_forward_pre_hook(
                            lambda _m, _a, name=name: row["visits"].append(name))
                        hooks.callback(handle.remove)
                        self.active_hooks += 1
                    result = await self.original(executor, model, inputs, *args, **kwargs)
                    row.update(success=True, output_produced=True)
                    return result
            except BaseException as exc:
                row.update(exception_type=type(exc).__name__, error=str(exc))
                raise
            finally:
                self.active_calls -= 1
                self.active_hooks = 0
                row["end_ns"] = time.monotonic_ns()
        return qualified

    def actual(self):
        current = self.executor_type.execute_with_lazy_outputs
        return {"requested_mode": self.mode,
            "method_is_original": current is self.original,
            "method_is_qualification": current is self.wrapper,
            "actual_callable": callable_identity(current),
            "original_callable": dict(self.original_identity),
            "qualification_callable": dict(self.wrapper_identity),
            "active_qualification_calls": self.active_calls,
            "active_diagnostic_hooks": self.active_hooks,
            "qualification_event_count": len(self.events),
            "open_episode": None if self.episode is None else dict(self.episode)}

    def require_quiescent(self, *, allow_open_episode=False):
        current = self.executor_type.execute_with_lazy_outputs
        expected = self.original if self.mode == "timing" else self.wrapper
        if current is not expected:
            raise RuntimeError("executor callable changed outside the diagnostic controller")
        if self.active_calls or self.active_hooks:
            raise RuntimeError("qualification execution is still active")
        if self.episode is not None and not allow_open_episode:
            raise RuntimeError("intrusive observer command inside a timed episode")

    def set_mode(self, mode):
        if type(mode) is not str or mode not in {"qualification", "timing"}:
            raise ValueError("explicit qualification or timing mode required")
        self.require_quiescent()
        started = time.monotonic_ns()
        previous = self.mode
        self.executor_type.execute_with_lazy_outputs = self.original if mode == "timing" else self.wrapper
        self.mode = mode
        row = {"index": len(self.transitions), "previous_mode": previous,
            "requested_mode": mode, "start_ns": started, "actual": self.actual(),
            "end_ns": time.monotonic_ns()}
        self.transitions.append(row)
        return row

    def begin_episode(self, episode_id, owner):
        self.require_quiescent()
        if self.mode != "timing": raise RuntimeError("timed episode requires original executor")
        if any(type(value) is not str or not value for value in (episode_id, owner)):
            raise ValueError("explicit episode and owner required")
        if any(row["episode_id"] == episode_id or row["owner"] == owner for row in self.episodes):
            raise ValueError("timed episode/owner cannot be reused")
        row = {"episode_id": episode_id, "owner": owner, "begin_ns": time.monotonic_ns(),
            "begin_actual": self.actual(), "end_ns": None, "end_actual": None}
        self.episodes.append(row)
        self.episode = {"episode_id": episode_id, "owner": owner}
        return {"episode": dict(self.episode), "begin_ns": row["begin_ns"], "actual": self.actual()}

    def end_episode(self, episode_id, owner):
        self.require_quiescent(allow_open_episode=True)
        if self.episode != {"episode_id": episode_id, "owner": owner}:
            raise ValueError("episode boundary owner/identity differs")
        row = self.episodes[-1]
        row.update(end_ns=time.monotonic_ns(), end_actual=self.actual())
        self.episode = None
        return {"episode_id": episode_id, "owner": owner, "end_ns": row["end_ns"], "actual": self.actual()}

    def restore(self):
        """Restore only this adapter's installed function; do not clobber peers."""
        current = self.executor_type.execute_with_lazy_outputs
        if current is not self.original and current is not self.wrapper:
            raise RuntimeError("refusing to overwrite a foreign executor method")
        self.executor_type.execute_with_lazy_outputs = self.original
        self.mode = "timing"


class PublicConnection:
    """Thin application-API bridge; diagnostics are never part of ``execute``.

    The main client chooses boundaries and owns output persistence.  It must not
    call intrusive diagnostics while its timed episode is open.  The worker
    independently refuses that misuse, rather than trusting this convention.
    """
    def __init__(self, transport, connection, *, timeout_s, setup):
        self.transport, self.connection = transport, connection
        self.timeout_s, self.setup = timeout_s, setup
        self.closed = False

    def diagnostic(self, command):
        if self.closed: raise RuntimeError("public observer connection is closed")
        self.connection.send(command)
        if not self.connection.poll(self.timeout_s):
            raise TimeoutError("public worker observer timed out")
        response = self.connection.recv()
        if type(response) is not dict or response.get("ok") is not True:
            raise RuntimeError("public worker observer refused: " + repr(response))
        return response["result"]

    async def execute(self, owner, *, ids=None, **request):
        return await self.transport.execute(owner, ids=ids, **request)

    async def phase(self, owner, phase):
        return await self.transport.phase(owner, phase)

    async def close(self, owner):
        return await self.transport.close(owner)

    def set_mode(self, mode):
        return self.diagnostic({"op": "mode", "mode": mode})

    def observe(self, owner, *, stage):
        return self.diagnostic({"op": "stats", "owner": owner, "stage": stage})

    def events(self, start=0):
        return self.diagnostic({"op": "events", "start": start})

    def drop_backing(self, owner, handle):
        return self.diagnostic({"op": "drop_backing", "owner": owner, "handle": handle})

    def begin_episode(self, episode_id, owner):
        return self.diagnostic({"op": "begin_episode", "episode_id": episode_id, "owner": owner})

    def end_episode(self, episode_id, owner):
        return self.diagnostic({"op": "end_episode", "episode_id": episode_id, "owner": owner})

    async def shutdown(self):
        if self.closed: return
        try:
            return self.diagnostic({"op": "stop"})
        finally:
            self.disconnect()

    def disconnect(self):
        if not self.closed:
            self.connection.close()
            self.closed = True


def _mode(value):
    """Outer workflow names and literal method-observer states are distinct."""
    if type(value) is not str or value not in {"qualify", "pilot"}:
        raise ValueError("declared qualify or pilot mode required")
    return {"qualify": "qualification", "pilot": "timing"}[value]


def make_ghost(spec, receipt_path):
    """Receipt-bound equivalent of AF's named ghost construction, without scans.

    Main's fresh full-payload receipt is revalidated using immutable scope/file
    identities, not a global cached boolean.  Hub checkpoints retain their exact
    requested revision; the generated local fixture deliberately has none.
    """
    from .support import validate_child
    validate_child(spec, receipt_path)
    import transformers
    base = spec["base_scope"]
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        raise RuntimeError("offline-only ghost connection required")
    if base["model"]["identity_kind"] == "local-generated":
        from djinn.core.ghost_loader import create_hf_ghost_model
        config = transformers.AutoConfig.from_pretrained(base["model"]["snapshot"], local_files_only=True)
        if getattr(config, "_commit_hash", None) is not None:
            raise ValueError("local generated fixture must not claim an HF commit")
        ghost = create_hf_ghost_model(base["model"]["model_id"], task="causal-lm",
            revision=None, config_dict=config.to_dict())
        ghost.config = config
        return ghost
    return transformers.AutoModelForCausalLM.from_pretrained(base["model"]["model_id"],
        revision=base["model"]["revision"])


async def connect(spec, out, receipt_path, arm="djinn"):
    from .support import validate_child, fingerprint, check_resources, resource_row
    validate_child(spec, receipt_path)
    if arm != "djinn": raise ValueError("this connection is the Djinn arm")
    import torch
    if torch.cuda.device_count() or torch.cuda.is_initialized():
        raise RuntimeError("GPU-free public client required")
    import djinn
    from djinn.core.enhanced_model_manager import get_model_manager
    from OSDI_Evaluation.resubmission_replay.whitebox_13b.adapters import DjinnTransport
    base, ports = spec["base_scope"], spec["base_scope"]["launch"]["ports"]
    setup = {"arm": arm, "scope_sha256": fingerprint(spec), "start_ns": time.monotonic_ns(),
        "client_visible_gpus": 0, "client_cuda_initialized": False,
        "transport": "normal_Djinn_TCP_complete_CPU_tensor", "pid": os.getpid()}
    connection = Client(("127.0.0.1", ports["observer"]), authkey=AUTH)
    endpoint = PublicConnection(None, connection,
        timeout_s=base["launch"]["deadline_s"], setup=setup)
    try:
        started = await djinn.init_async(server_address=f"127.0.0.1:{ports['data']}",
            auto_connect=True, intercept_huggingface=True)
        if started.get("status") != "success": raise RuntimeError("public connection failed")
        ghost = make_ghost(spec, receipt_path)
        metadata = getattr(ghost, "_djinn_ghost_metadata", None)
        if (type(metadata) is not dict or metadata.get("ghost") is not True
                or list(ghost.parameters()) or list(ghost.buffers())):
            raise RuntimeError("client constructed model values instead of a ghost")
        setup["client_model"] = {"class": type(ghost).__name__, "ghost": True,
            "model_id": metadata.get("model_id"), "revision": metadata.get("revision"),
            "identity_kind": base["model"]["identity_kind"], "parameter_count": 0, "buffer_count": 0}
        manager = get_model_manager()
        begin = time.monotonic_ns()
        registered_fingerprint = await manager.register_model(ghost)
        setup["registration"] = {"fingerprint": registered_fingerprint,
            "start_ns": begin, "end_ns": time.monotonic_ns()}
        endpoint.transport = DjinnTransport(manager, ghost, base, phase=djinn.signal_phase_async,
            close=djinn.close_session_async, observe=endpoint.observe)
        setup["registered"] = endpoint.observe("no-owner", stage="registered")
        setup.update(end_ns=time.monotonic_ns(), resources=resource_row(),
            client_cuda_initialized=torch.cuda.is_initialized())
        if setup["client_cuda_initialized"]: raise RuntimeError("client initialized CUDA")
        check_resources(spec, setup["resources"], client=True)
        return endpoint, setup
    except BaseException:
        try: endpoint.diagnostic({"op": "stop"})
        except Exception: pass
        endpoint.disconnect()
        raise


async def worker(spec, out, receipt_path, arm="djinn"):
    """Real normal server; no qualification-only work on pilot requests."""
    from .support import validate_child, fingerprint, write_json, read_json, check_resources, resource_row, owner_name
    validate_child(spec, receipt_path)
    if arm != "djinn": raise ValueError("this worker is the Djinn arm")
    base = spec["base_scope"]
    for name, value in base["launch"]["worker_env"].items():
        if os.environ.get(name) != value:
            raise RuntimeError("VMU policy was not applied before worker imports: " + name)
    import torch
    import transformers
    if torch.__version__ != "2.8.0+cu128" or transformers.__version__ != "4.44.2":
        raise ValueError("pinned Torch and Transformers required")
    from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual.public import (
        StateObserver, model_observation, lease_inventory, no_live_session)
    from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual.protocol import vmu_policy
    torch.cuda.mem_get_info()
    before_vmu = resource_row()
    initial_policy = vmu_policy(base, total_bytes=before_vmu["driver_total_bytes"],
        initial_free_bytes=before_vmu["driver_free_bytes"])
    if before_vmu["driver_free_bytes"] < base["resources"]["device_limit_bytes"] + base["resources"]["device_headroom_bytes"]:
        raise RuntimeError("insufficient independent driver headroom for selected worker")
    from djinn.server.server import DjinnServer, ServerConfig
    from djinn.server.hybrid_executor import HybridExecutor
    from djinn.server.model_cache_v23 import ModelCacheV23, get_model_cache_v23
    from djinn.server.persistent_state_store import get_persistent_state_store
    from djinn.server.session_manager import get_session_manager
    from djinn.server.semantic_idle_detector import get_activity_tracker
    from djinn.server.gpu_serialization import gpu_execution_guard

    out, ports = Path(out), base["launch"]["ports"]
    torch.set_num_threads(1)
    observations, registrations, loads, resource_failures = [], [], [], []
    stop = threading.Event()
    loop = asyncio.get_running_loop()
    instrumentation = ExecutionInstrumentation(HybridExecutor, torch_module=torch)
    instrumentation.set_mode(_mode(spec["mode"]))
    original_register = ModelCacheV23.register_model
    original_load = DjinnServer._load_registration_model_sync
    server, final_written = None, False
    scoped_owners = {owner_name(spec, cut, phase=phase)
        for cut in spec["selected_cuts"] for phase in ("case", "warmup", "control")}
    scoped_owners |= {owner + "-foreign" for owner in tuple(scoped_owners)}

    def resources():
        result = resource_row()
        try: check_resources(spec, result)
        except Exception as exc:
            resource_failures.append({"error": repr(exc), "resources": result,
                "monotonic_ns": time.monotonic_ns()})
            raise
        return result

    def loaded(instance, model_id, revision=None, hf_access_token=None):
        if model_id != base["model"]["model_id"] or revision != base["model"]["revision"]:
            raise ValueError("unscoped model registration")
        row = {"model_id": model_id, "revision": revision, "start_ns": time.monotonic_ns()}
        loads.append(row)
        try:
            model = original_load(instance, model_id, revision, hf_access_token)
            from OSDI_Evaluation.resubmission_replay.whitebox_13b.adapters import observed_model
            row.update(success=True, observed_model=observed_model(model))
            return model
        finally: row["end_ns"] = time.monotonic_ns()

    def registered(cache, fingerprint, model, model_id=None, *, registration_identity=None):
        row = {"fingerprint": fingerprint, "start_ns": time.monotonic_ns(), "before": resources()}
        registrations.append(row)
        try:
            values = model.state_dict()
            weight_bytes = sum(value.numel()*value.element_size() for value in values.values() if torch.is_tensor(value))
            del values
            row["policy"] = vmu_policy(base, total_bytes=before_vmu["driver_total_bytes"],
                initial_free_bytes=before_vmu["driver_free_bytes"],
                registration_free_bytes=row["before"]["driver_free_bytes"], weight_bytes=weight_bytes)
            result = original_register(cache, fingerprint, model, model_id,
                                       registration_identity=registration_identity)
            row.update(success=bool(result), after=resources())
            if result:
                placement = model_observation(model, cache, cache.vmu)
                row["model"] = placement
                if placement["ring_attached"] or placement["text_key"] is None or placement["text"]["reserved_tail_bytes"]:
                    raise ValueError("timing model did not use resident non-ring Text")
                for param in placement["parameters"]:
                    view = param["text_view"]
                    if view is None or any(param[key] != view[key] for key in ("pointer", "shape", "dtype", "stride")):
                        raise ValueError("model parameter is not its resident Text view")
            return result
        finally: row["end_ns"] = time.monotonic_ns()

    ModelCacheV23.register_model = registered
    DjinnServer._load_registration_model_sync = loaded
    try:
        server = DjinnServer(ServerConfig(node_id="whitebox13b-timing", control_port=ports["control"],
            data_port=ports["data"], registration_attention_implementation="eager", registration_dtype="float16"))
        await server.start()
        bound_ports = sorted({sock.getsockname()[1] for sock in server.tcp_server.sockets})
        if bound_ports != [ports["data"]]: raise RuntimeError("worker used a different data port")
        tracker = get_activity_tracker(); tracker.stop(); tracker.enabled = False
        store, manager = get_persistent_state_store(), get_session_manager()
        state = StateObserver(store, manager)
        if store.host_capacity_bytes != base["resources"]["host_state_capacity_bytes"]:
            raise ValueError("persistent host budget differs")

        async def observe(command):
            if type(command) is not dict or type(command.get("op")) is not str:
                raise ValueError("typed observer command required")
            async with gpu_execution_guard(phase="whitebox13b_timing_observation"):
                op = command["op"]
                if op == "stop":
                    stop.set()
                    return {"stopped": True, "monotonic_ns": time.monotonic_ns()}
                if op == "end_episode":
                    owner = command["owner"]
                    reply = instrumentation.end_episode(command.get("episode_id", owner), owner)
                    reply["resources"] = resources()
                    return reply
                instrumentation.require_quiescent()
                if op == "mode":
                    return instrumentation.set_mode(_mode(command["mode"]))
                if op == "begin_episode":
                    owner = command["owner"]
                    if owner not in scoped_owners or owner.endswith("-foreign"):
                        raise ValueError("timed episode owner is outside frozen scope")
                    reply = instrumentation.begin_episode(command.get("episode_id", owner), owner)
                    reply["resources"] = resources()
                    return reply
                if op == "resources":
                    return {"monotonic_ns": time.monotonic_ns(), "resources": resources(),
                        "instrumentation": instrumentation.actual()}
                if op == "events":
                    start = command["start"]
                    if type(start) is not int or not 0 <= start <= len(instrumentation.events):
                        raise ValueError("invalid qualification event offset")
                    return {"event_count": len(instrumentation.events), "events": instrumentation.events[start:]}
                if op == "drop_backing":
                    if instrumentation.mode != "qualification":
                        raise RuntimeError("owned fault is qualification-only")
                    owner = command["owner"]
                    if owner not in scoped_owners or owner.endswith("-foreign"):
                        raise ValueError("fault target outside declared disposable owners")
                    service = getattr(store, "_continuation_executor", None)
                    record = service._records[command["handle"]["id"]]
                    if record.owner != owner or record.role != "recipient": raise ValueError("foreign fault target")
                    key = next(iter(record.versions))
                    return {"owner": owner, "handle": command["handle"], "state_id": key,
                        "released": store.release(state_id=key, session_id=owner), "monotonic_ns": time.monotonic_ns()}
                if op != "stats": raise ValueError("observer cannot execute models")
                owner = command["owner"]
                if owner != "no-owner" and owner not in scoped_owners:
                    raise ValueError("observation owner outside frozen scope")
                start = time.monotonic_ns()
                torch.cuda.synchronize()
                row = state.snapshot(owner, stage=command["stage"])
                row.update(index=len(observations), observation_start_ns=start, resources=resources(),
                    last_execution=instrumentation.events[-1] if instrumentation.events else None,
                    registrations=registrations, loads=loads, automatic_idle_detection=tracker.enabled,
                    instrumentation=instrumentation.actual())
                if command["stage"] in {"registered", "final"}:
                    cache = get_model_cache_v23()
                    row["models"] = [model_observation(model, cache, manager.vmu) for model in cache.models.values()]
                row["observation_end_ns"] = time.monotonic_ns()
                observations.append(row)
                return row

        def diagnostic():
            try:
                with Listener(("127.0.0.1", ports["observer"]), authkey=AUTH) as listener:
                    write_json(out / "ready.json", {"pid": os.getpid(), "scope_sha256": fingerprint(spec),
                        "receipt_path": str(Path(receipt_path).resolve()),
                        "receipt_sha256": fingerprint(read_json(receipt_path)), "mode": spec["mode"],
                        "arm": arm, "ports": ports,
                        "actual_tcp_ports": bound_ports, "address": ["127.0.0.1", ports["data"]],
                        "device_name": torch.cuda.get_device_name(), "resources": resources(),
                        "before_vmu": before_vmu, "initial_policy": initial_policy,
                        "vmu": manager.vmu.get_stats(), "persistent_host_capacity_bytes": store.host_capacity_bytes,
                        "automatic_idle_detection": tracker.enabled, "instrumentation": instrumentation.actual(),
                        "resource_observation_scope": "setup/quiescent episode boundaries plus external guard; no in-worker periodic sampler",
                        "peak_counter_scope": "runtime may reset allocator peaks per request; not campaign-wide maxima",
                        "environment": {name: os.environ.get(name) for name in list(base["launch"]["worker_env"]) + [
                            "DJINN_PERSISTENT_HOST_CAPACITY_GB", "DJINN_SESSION_LEASE_TIMEOUT_SECONDS", "HF_HUB_OFFLINE"]},
                        "torch": torch.__version__, "transformers": transformers.__version__})
                    with listener.accept() as conn:
                        while not stop.is_set():
                            try: command = conn.recv()
                            except EOFError: stop.set(); break
                            try:
                                response = asyncio.run_coroutine_threadsafe(observe(command), loop).result(
                                    timeout=base["launch"]["deadline_s"])
                                conn.send({"ok": True, "result": response})
                            except Exception as exc:
                                conn.send({"ok": False, "exception_type": type(exc).__name__, "error": str(exc)})
            except BaseException as exc:
                write_json(out / "observer_failure.json", {"error": repr(exc), "traceback": traceback.format_exc()})
                stop.set()

        threading.Thread(target=diagnostic, daemon=True).start()
        while not stop.is_set(): await asyncio.sleep(.05)
        leases = lease_inventory(manager)
        live = [owner for owner, lease in leases.items()
            if not no_live_session({"owner": owner, "session_present": True, "lease": lease})]
        try: final_resources = resources()
        except Exception: final_resources = resource_row()
        final = {"scope_sha256": fingerprint(spec), "arm": arm, "pid": os.getpid(),
            "events": instrumentation.events, "transitions": instrumentation.transitions,
            "episodes": instrumentation.episodes, "instrumentation": instrumentation.actual(),
            "observations": observations, "registrations": registrations, "loads": loads,
            "store": store.stats(), "sessions": list(leases), "session_leases": leases,
            "live_sessions": live, "resources": final_resources, "resource_failures": resource_failures,
            "cleanup_scope": "no live owned tensor/session resources; inert epoch tombstones retained"}
        write_json(out / "worker_final.json", final)
        final_written = True
        if live or resource_failures or instrumentation.episode is not None:
            raise RuntimeError("worker stopped with incomplete episode/resources/leases")
    finally:
        stop.set()
        try:
            if server is not None: await asyncio.wait_for(server.stop(), timeout=60)
        finally:
            instrumentation.restore()
            ModelCacheV23.register_model = original_register
            DjinnServer._load_registration_model_sync = original_load
            if not final_written:
                write_json(out / "worker_incomplete.json", {"scope_sha256": fingerprint(spec),
                    "events": instrumentation.events, "transitions": instrumentation.transitions,
                    "episodes": instrumentation.episodes, "registrations": registrations, "loads": loads,
                    "resource_failures": resource_failures, "complete": False})
