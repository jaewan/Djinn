"""Djinn runner (killcheck_20261130): replay a trace against one Djinn worker.

The worker is started like the pause_share pilots (owner.py: server_main plus
request log and loop-stall monitor), configured by runners.paper_config
(named V1 profile, legacy routes refused) plus V1 activation directives
(the launch thread is off: launch3_20261130's gate failed). Tenants are concurrent remote clients: an asyncio loop
in a background thread runs one coroutine per ready unit; completions come
back to the replay thread through a queue (ReplayRunner.complete is not
thread-safe).

Agent turn (agent_mode):
  per_token - today's client path: ModelStepClient, one prefill call with the
              new input (the first turn also carries the initial context;
              later turns lead with the pending token), then one decode call
              per output token. Times: first = first decode token's arrival.
  generate  - server-side generation through the step loop (batched,
              opt-in "batch": true): two requests per turn (input + first
              token; then the remaining tokens), so first output is measured
              when it exists. Needs DJINN_BATCHED_GENERATION=1 on the worker.
Semantic phases (phases=True): IO_WAIT after a turn, COMPUTE before the next.
Tensor step: one plain V1 forward with activation directives on the hook
layer: capture "output" -> capture the new positions with "return": true;
"patch" -> replace them with an inline value (seeded per step). A stateful
prefix is re-sent with the step (stateless, like the NDIF-style baseline);
keeping it server-side is a later item.

Usage: python -m runners.djinn.runner --trace T --out R --source SRC [--agent-mode per_token]
"""
import argparse
import asyncio
import hashlib
import json
import os
import queue
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

from runners.base import ReplayRunner
from runners.paper_config import check_profile, record_profile, worker_env
from workload.generate import int_seed
from workload.models import MODELS
from workload.trace import clamp_ids, context_ids, turn_prompt, unit_ids

HERE = Path(__file__).resolve().parent
PY = sys.executable
VALUE_PREFIX = "__djinn_activation_value__:"   # = djinn.server.activation_hooks.VALUE_INPUT_PREFIX
GIB = 1 << 30


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def raw_rpc(port, opcode, body, timeout=900):
    def exact(sock, n):
        data = b""
        while len(data) < n:
            chunk = sock.recv(n - len(data))
            if not chunk:
                raise ConnectionError("worker closed the connection")
            data += chunk
        return data
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as sock:
        sock.settimeout(timeout)
        sock.sendall(bytes([opcode]) + struct.pack(">Q", len(body)) + body)
        kind, length = exact(sock, 1)[0], struct.unpack(">Q", exact(sock, 8))[0]
        return kind, exact(sock, length)


# Patched steps sent as one parked_probe call presenting the last park ticket.
ONE_CALL_MODES = ("joined", "parked_read")


def parked_ticket(reply):
    """A completed KV park can survive a later capture-placement failure."""
    if isinstance(reply, dict):
        place = reply.get("kv_placement") or (reply.get("progress") or {}).get("kv_placement") or {}
        if place.get("outcome") in ("moved", "already_parked"):
            return place.get("ticket")
    return None


def public_prefix_manifest(tenants, vocab_of):
    """Sharing (F, 7 Dec): the trace's shared prompts (tenant 'prefix_group') as the operator's list of
    public clean openings (djinn/server/public_prefix.py): tenants whose prefill is exactly one of them
    share one resident prefix KV. None when the trace has no shared prompts."""
    rows = {}
    for ten in tenants.values():
        if ten.get("prefix_group") is None or not ten.get("context_tokens"):
            continue
        ids = clamp_ids(context_ids(ten, vocab_of(ten["model"])), vocab_of(ten["model"]))
        digest = hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()
        rows[(ten["model"], len(ids), digest)] = {"model": ten["model"], "tokens": len(ids), "sha256": digest}
    return {"public_openings": list(rows.values())} if rows else None


def worker_environment(source, run_dir, host_pool_gb=8.0, launch_thread=False, batched=False,
                       last_position_head=False, text_cap_gb=16.0, hbm_margin_gb=None,
                       capture_return_max_bytes=None, persistent_host_gb=8.0, patch_read="borrow",
                       compute_persistent="all", memory_wait_ms=0, joined=False):
    """The pilots' worker settings (pause_share launch3/mixed4) + paper config.

    Admission rebuild (7 Dec, all opt-in, defaults unchanged):
    - patch_read "transient": a version-pinned stored patch reads a parked capture as a
      transient copy inside the step's admission; the capture stays parked (its host copy
      authoritative), so COMPUTE/IO_WAIT never move it again.
    - compute_persistent "deferred": COMPUTE moves only the KV; the step restores, before
      launch, only the captures its patches name.
    - memory_wait_ms: a request short of memory before launch waits (earliest deadline first)
      for a release instead of refusing at once.
    - joined: enables the one-call restore+step+repark (parked_probe mode "joined")."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("DJINN_", "GENIE_", "PILOT_"))}
    env.update(PYTHONPATH=str(source), DJINN_INTEGRATION_SOURCE=str(source), CUDA_VISIBLE_DEVICES="0",
               GENIE_ENABLE_QOS="false", GENIE_VMU_LAZY_TEXT_BACKING="true", GENIE_VMU_TEXT_CAP_GB=str(text_cap_gb),
               GENIE_VMU_TEXT_RATIO="0.99", GENIE_VMU_DATA_RATIO="0.005", GENIE_VMU_STACK_RATIO="0.005",
               GENIE_VMU_SESSION_ARENA_MB="1", DJINN_TEXT_FIT_POLICY="allocator",
               DJINN_EXECUTION_RESULT_RETENTION_SECONDS="2", DJINN_SESSION_LEASE_TIMEOUT_SECONDS="900",
               DJINN_KV_HOST_POOL_GB=str(host_pool_gb), DJINN_KV_HOST_PREPIN_GB=str(host_pool_gb),
               DJINN_KV_HOST_PREPIN_STRICT="1",
               PYTORCH_CUDA_ALLOC_CONF="pinned_use_cuda_host_register:True,pinned_num_register_threads:8,"
                                       "expandable_segments:True",
               DJINN_PERSISTENT_HOST_CAPACITY_GB=str(persistent_host_gb),
               DJINN_HOST_PAYLOAD_LIMIT_BYTES=str(int(max(30, host_pool_gb + persistent_host_gb + 24)) * GIB),
               DJINN_REQUEST_TIMEOUT_DEFAULT_MS="120000", DJINN_REQUEST_TIMEOUT_MAX_MS="120000",
               DJINN_NEXT_TURN_TOKENS_DEFAULT="256",
               DJINN_KV_TRANSFER_CHUNK_BYTES=str(128 << 20), DJINN_KV_TRANSFER_YIELD="park",
               DJINN_KV_TRANSFER_MAX_INFLIGHT_CHUNKS="2",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               OPENBLAS_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1",
               PILOT_KV_DIGEST="0", PILOT_KV_DIGESTS=str(run_dir / "kv-digests.jsonl"),
               PILOT_WORKER_META=str(run_dir / "worker-meta.json"),
               PILOT_REQUEST_LOG=str(run_dir / "request-log.jsonl"),
               PILOT_LOOP_LAG=str(run_dir / "worker-loop-lag.jsonl"),
               PILOT_RESOURCE_REPORT=str(run_dir / "resource-report-worker.json"))
    if os.environ.get("HARNESS_MEMORY_SNAPSHOT") == "1":       # diagnostic runs only
        env["PILOT_MEMORY_SNAPSHOT"] = str(run_dir / "memory-snapshot.pickle")
    env.update(worker_env("model-v1"))
    env["DJINN_LAUNCH_THREAD"] = "1" if launch_thread else "0"
    env["DJINN_V1_ACTIVATION_DIRECTIVES"] = "1"
    if hbm_margin_gb is not None:
        env["DJINN_HBM_SAFETY_MARGIN_BYTES"] = str(int(hbm_margin_gb * GIB))
    if capture_return_max_bytes:
        env["DJINN_V1_CAPTURE_RETURN_MAX_BYTES"] = str(int(capture_return_max_bytes))
    if last_position_head:
        env["DJINN_LAST_POSITION_HEAD"] = "1"     # head on the last position for last-token requests
    if batched:
        env["DJINN_BATCHED_GENERATION"] = "1"     # step 1-lite branch only (requests still opt in per call)
    if patch_read == "transient":
        env["DJINN_TRANSIENT_PATCH_READ"] = "1"
    elif patch_read != "borrow":
        raise ValueError(f"patch_read must be borrow or transient, not {patch_read!r}")
    if compute_persistent == "deferred":
        env["DJINN_COMPUTE_PERSISTENT"] = "deferred"
    elif compute_persistent != "all":
        raise ValueError(f"compute_persistent must be all or deferred, not {compute_persistent!r}")
    if memory_wait_ms:
        env["DJINN_MEMORY_WAIT_MS"] = str(int(memory_wait_ms))
    if joined:
        env["DJINN_PARKED_PROBE"] = "1"
    return env


def _generated_ids(meta):
    """Generated token ids from the generation_response contract (exact int list)."""
    contract = (meta or {}).get("generation") if isinstance(meta, dict) else None
    ids = (contract or {}).get("generated_ids")
    if not isinstance(ids, list) or not ids:
        raise RuntimeError("generation response carries no generated ids (generation_response missing?)")
    return [int(t) for t in ids]


class DjinnRunner(ReplayRunner):
    system = "djinn"

    # ---- lifecycle
    def setup(self):
        self.run_dir = Path(self.out_path).resolve().parent
        self.source = Path(self.config["source"])
        self.agent_mode = self.config.get("agent_mode", "per_token")
        if self.agent_mode not in ("per_token", "generate"):
            raise ValueError(f"unknown agent_mode {self.agent_mode!r}")
        self.phases = bool(self.config.get("phases", True))
        self.client_activations = {}         # patchcache_20261202: the client's clean-run copies
        self._ballast = None
        if self.config.get("budget_bytes"):
            # Same budget rule as the other runners: a ballast holds (total - B) before the worker starts.
            from runners import ballast
            total = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                                       capture_output=True, text=True).stdout.split()[0]) << 20
            self.config["ballast_bytes"] = ballast.ballast_bytes(total, self.config["budget_bytes"])
            self._ballast = ballast.start(self.config["ballast_bytes"], python=PY, cwd=str(HERE.parents[1]))
        self.port = free_port()
        env = worker_environment(self.source, self.run_dir, self.config.get("host_pool_gb", 8.0),
                                 self.config.get("launch_thread", False),
                                 batched=self.agent_mode == "generate",
                                 last_position_head=bool(self.config.get("last_position_head")),
                                 text_cap_gb=self.config.get("text_cap_gb", 16.0),
                                 hbm_margin_gb=self.config.get("hbm_margin_gb"),
                                 capture_return_max_bytes=self.config.get("capture_return_max_bytes"),
                                 persistent_host_gb=self.config.get("persistent_host_gb", 8.0),
                                 patch_read=self.config.get("patch_read", "borrow"),
                                 compute_persistent=self.config.get("compute_persistent", "all"),
                                 memory_wait_ms=self.config.get("memory_wait_ms", 0),
                                 joined=self.config.get("step_mode", "phased") in ONE_CALL_MODES)
        if self.config.get("step_timing"):
            env["DJINN_STEP_ADMISSION_TRACE"] = "1"
        if self.config.get("lease_timeout_s"):
            env["DJINN_SESSION_LEASE_TIMEOUT_SECONDS"] = str(int(self.config["lease_timeout_s"]))
        # Recorded explicitly either way (both default on in the server since 7 Dec).
        env["DJINN_KV_RETAIN_CLEAN_HOST"] = "1" if self.config.get("retain_clean_host", True) else "0"
        env["DJINN_PARKED_READ_PREFETCH"] = "1" if self.config.get("parked_read_prefetch", True) else "0"
        env["DJINN_KV_SHARED_HOST_IMAGE"] = "1" if self.config.get("shared_host_image") else "0"
        manifest = public_prefix_manifest(self.tenants, self._vocab)
        if manifest and self.config.get("share_prefixes", True):
            path = self.run_dir / "public-prefixes.json"
            path.write_text(json.dumps(manifest))
            env["DJINN_PUBLIC_PREFIX_MANIFEST"] = str(path)
            if self.config.get("public_trace"):
                env["PILOT_PUBLIC_TRACE"] = str(self.run_dir / "public-trace.jsonl")
        profile = "model-v1-placement" if self.config.get("step_mode") == "auto" else "model-v1"
        cmd = ["taskset", "-c", self.config.get("worker_cpus", "8-11"), PY, "-B", str(HERE / "owner.py"),
               "--profile", profile, "--worker-child", "--host", "127.0.0.1", "--port", str(self.port),
               "--gpu", "0", "--registration-dtype", "float16",
               "--registration-attention", self.config.get("attention", "sdpa"),
               "--log-level", "warning",
               # admit_h100_full / opt_h100 N=128: every workload tenant is the server's one "default"
               # tenant, so its per-tenant limits (server_main: 64 concurrent requests, 80 GB of
               # quota, and retained-KV charges that stay while a session is parked) bound the whole
               # workload. A deployment gives each tenant its own. Device memory stays guarded by the
               # HBM reservation controller, as in every arm.
               "--max-concurrent", str(self.config.get("max_concurrent", 4096)),
               "--max-vram-gb", str(self.config.get("tenant_quota_gb", 1e6))]
        cmd = self.worker_command(cmd, env)
        self.env_record = {k: v for k, v in env.items() if k.startswith("DJINN_")}
        self.worker = subprocess.Popen(cmd, cwd=self.source, env=env,
                                       stdout=(self.run_dir / "worker.log").open("w"), stderr=subprocess.STDOUT,
                                       start_new_session=True)
        deadline = time.monotonic() + 300
        while True:
            try:
                socket.create_connection(("127.0.0.1", self.port), timeout=0.2).close()
                break
            except OSError:
                if self.worker.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("Djinn worker did not start (see worker.log)")
                time.sleep(0.2)
        sys.path.insert(0, str(self.source))
        from djinn.core.secure_serializer import SecureSerializer
        from djinn.wire.transport.protocol import MessageType
        self._ser, self._mt = SecureSerializer, MessageType
        _kind, body = raw_rpc(self.port, MessageType.GET_CAPABILITIES, SecureSerializer.serialize_request(
            {"protocol_min_version": 0, "protocol_max_version": 99}))
        self.manifest = self.worker_manifest(SecureSerializer.deserialize_response(body))
        for name, path in self.header["models"].items():
            _kind, body = raw_rpc(self.port, MessageType.REGISTER_MODEL, SecureSerializer.serialize_request(
                {"fingerprint": name, "model_id": path,
                 "model_class": "transformers.models.llama.modeling_llama.LlamaForCausalLM"}))
            reply = SecureSerializer.deserialize_response(body)
            if reply.get("status") != "success":
                raise RuntimeError(f"registration of {name} failed: {reply}")
        # Emulated client<->GPU link (runners/platform/link.py): measured client traffic (steps,
        # phase signals) goes through a shaping proxy; setup and the final report stay direct.
        self.client_port, self.link, self._proxy = self.port, None, None
        if self.config.get("link_mbps"):
            from runners.platform.link import Link, ShapedProxy, refuse_link_with_turns
            refuse_link_with_turns(self.units)
            self.link = Link(self.config["link_mbps"], self.config.get("link_latency_ms", 0.0))
            self._proxy = ShapedProxy(self.port, self.link)
            self.client_port = self._proxy.start()
        self.done = queue.Queue()
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()
        self.clients, self.pending, self.opened = {}, {}, set()
        self.hist, self.sid, self.generation, self.compactions, self.broken = {}, {}, {}, 0, set()
        self.phase_tail = {}   # tid -> task of the last IO_WAIT signal (a tenant's client is sequential)
        self.prefixed = set()  # tensor tenants whose prefix is kept in their session (probe mode)
        self.phase_errors, self.reprefills = [], 0
        self.prefix_clients = {}   # tid -> ModelStepClient used for its prefix prefill
        self.batched_log = []
        fut = asyncio.run_coroutine_threadsafe(self._coordinator(), self.loop)
        self.coord = fut.result(60)
        self.live, self.renewals = set(), {"ok": 0, "refused": 0, "error": 0}
        self.live_lock = threading.Lock()   # `live` changes on the replay thread, is read on the loop
        if self.config.get("lease_timeout_s"):
            asyncio.run_coroutine_threadsafe(self._renew_leases(float(self.config["lease_timeout_s"])), self.loop)

    def worker_command(self, command, env):
        out = self.config.get("worker_profile")
        if out:
            # Diagnostic: sample the worker with py-spy, which launches it (ptrace_scope 1
            # allows a parent to trace its child). taskset execs python in the same pid.
            spy = str(Path(sys.executable).with_name("py-spy"))
            return [spy, "record", "--native", "--threads", "--rate", "500", "--format", "raw",
                    "--output", str(out), "--", *command]
        return command

    def worker_manifest(self, reply):
        manifest = record_profile({}, reply)
        check_profile(manifest)
        if (self.config.get("step_mode") == "auto"
                and manifest["deployment_profile"].get("serving_profile") != "model-v1-placement"):
            raise ValueError("worker did not negotiate model-v1-placement")
        return manifest

    async def _renew_leases(self, lease_s):
        """A real client renews its leases from a background thread (djinn.core.session_lease),
        so its think time and its requests' queueing are never read as silence. Only tenants
        whose client is alive renew: a crashed one (chaos) stops, and the worker must reclaim
        it by expiry. Used only with --lease-timeout-s; the default 300 s lease needs none."""
        while True:
            await asyncio.sleep(lease_s / 4)
            with self.live_lock:
                sids = sorted(self.live)
            for sid in sids:
                try:
                    ok = await self.coord.renew_remote_state_session(sid, epoch=1)
                    self.renewals["ok" if ok else "refused"] += 1
                except Exception:  # noqa: BLE001 - a closed or expired session simply stops renewing
                    self.renewals["error"] += 1

    async def _coordinator(self):
        from djinn.core.coordinator import CoordinatorConfig, DjinnCoordinator
        return DjinnCoordinator(CoordinatorConfig(node_id=f"djinn-runner-{os.getpid()}",
                                                  server_address=f"127.0.0.1:{self.client_port}"))

    def teardown(self):
        try:
            # Final worker resource report (pressure-park counters, allocator state) for diagnosis.
            if getattr(self, "worker", None) is not None and self.worker.poll() is None and getattr(self, "_mt", None):
                _k, body = raw_rpc(self.port, self._mt.RESOURCE_REPORT, self._ser.serialize_request({}), timeout=600)
                report = self._ser.deserialize_response(body)
                summary = {k: report.get(k) for k in ("pressure_park", "pilot")}
                summary.update({k: report[k] for k in ("native", "peak_device_prefix_bytes", "ready_read_overtakes") if k in report})
                (self.run_dir / "resource-report-final.json").write_text(json.dumps(summary, indent=1, default=str))
        except Exception:  # noqa: BLE001 - diagnostics must never fail a run
            pass
        try:
            self.loop.call_soon_threadsafe(self.loop.stop)
        except Exception:
            pass
        if getattr(self, "_proxy", None) is not None:
            self._proxy.stop()
        if getattr(self, "worker", None) is not None and self.worker.poll() is None:
            self.worker.terminate()
            try:
                self.worker.wait(30)
            except subprocess.TimeoutExpired:
                self.worker.kill()
        if getattr(self, "_ballast", None) is not None:
            from runners import ballast
            ballast.stop(self._ballast)

    def run_config(self):
        return {"agent_mode": getattr(self, "agent_mode", None), "phases": getattr(self, "phases", None),
                "attention": self.config.get("attention", "sdpa"),
                "worker_env": getattr(self, "env_record", {}), "manifest": getattr(self, "manifest", {}),
                "weight_copies": 1}

    def memory_stats(self):
        return {**super().memory_stats(), "compactions": getattr(self, "compactions", 0),
                "phase_errors": getattr(self, "phase_errors", [])[:50], "reprefills": getattr(self, "reprefills", 0),
                "io_wait_retries": getattr(self, "io_wait_retries", 0),
                "joined_steps": getattr(self, "joined_steps", 0),
                "probe_routes": dict(getattr(self, "probe_routes", {})),
                "link": ({**self.link.stats(), "connections": self._proxy.connections}
                         if getattr(self, "link", None) is not None else None),
                "phase_error_counts": dict(getattr(self, "phase_error_counts", {})),
                "lease_renewals": dict(getattr(self, "renewals", {}))}

    def gpu_name(self):
        return "remote worker (cuda:0)"

    # ---- replay interface
    def crashed(self, unit):
        """Chaos (H, 7 Dec): a deterministic fraction of tenants vanish after step
        `chaos_crash_after`, sending nothing more and never closing, as a crashed client
        would. Their later units are written 'abandoned' (not scored); the worker must
        reclaim their state through lease expiry."""
        frac = float(self.config.get("chaos_crash_frac") or 0.0)
        if not frac or unit.index < int(self.config.get("chaos_crash_after", 3)):
            return False
        return int_seed(unit.tid, "chaos-crash") % 10_000 < frac * 10_000

    def on_ready(self, unit):
        if self.crashed(unit):
            with self.live_lock:
                self.live.discard(unit.tid)
                self.live.discard(self.sid.get(unit.tid))
            self.complete(unit, "abandoned", self.clock(), detail="chaos: client crashed")
            return
        if unit.kind != "turn":
            with self.live_lock:
                self.live.add(unit.tid)    # tensor steps use the tenant id as the session id
        coro = self._turn(unit) if unit.kind == "turn" else self._step(unit)
        asyncio.run_coroutine_threadsafe(self._guarded(unit, coro), self.loop)

    def poll(self, deadline):
        while True:
            wait = deadline - self.clock()
            try:
                args = self.done.get(timeout=max(0.0, min(wait, 0.05)))
            except queue.Empty:
                if self.clock() >= deadline:
                    return
                continue
            self.complete(*args[:3], **args[3])
            if self.done.empty():
                return   # back to the replay loop: the completion may have made a unit ready before `deadline`

    # ---- client work (on the loop thread)
    def _finish(self, unit, status, end, **kw):
        self.done.put((unit, status, end, kw))

    async def _guarded(self, unit, coro):
        try:
            await coro
        except Exception as e:  # noqa: BLE001 - every failure is a recorded miss
            text = repr(e)
            status = "refused" if "resource_exhausted" in text.lower() else (
                "oom" if "out of memory" in text.lower() else "error")
            self._finish(unit, status, self.clock(), detail=text[:300])

    def _vocab(self, model):
        return MODELS[model]["vocab"]

    def _hidden_size(self, model):
        """From the model's config.json (the trace header records its path)."""
        cache = self.__dict__.setdefault("_hidden", {})
        if model not in cache:
            config = json.loads((Path(self.header["models"][model]) / "config.json").read_text())
            cache[model] = int(config["hidden_size"])
        return cache[model]

    def _phase(self, tid, name):
        request = {"session_id": tid, "epoch": 1, "phase": name}
        if name == "IO_WAIT" and self.config.get("idle_placement") == "auto":
            request["kv_park"] = "auto"
        kind, body = raw_rpc(getattr(self, "client_port", self.port), self._mt.SIGNAL_PHASE, self._ser.serialize_request(request), timeout=120)
        return self._ser.deserialize_response(body)

    async def _turn(self, unit):
        from djinn.core.model_step_client import ModelStepClient
        if self.agent_mode == "generate":
            raise RuntimeError("generate mode is frozen (batching branch): it does not track the conversation")
        tid, line, ten = unit.tid, unit.line, unit.tenant
        model, vocab = ten["model"], self._vocab(ten["model"])
        tail = self.phase_tail.pop(tid, None)
        if tail is not None:
            # compbase_20261130 r2-d-n4: the next turn's requests overtook the
            # previous IO_WAIT (a separate connection) and met SESSION_BUSY.
            # A real client is sequential: finish signalling, then continue.
            # The wait is part of this turn's latency (ready is already stamped).
            await tail
        full = turn_prompt(self.hist.get(tid), ten, line, unit.index, vocab)   # same ids as every runner
        ids, sid = self._plan_turn(tid, line, full)
        if sid != self.sid.get(tid):          # first turn, a compaction or a failed turn: a new session
            old = self.sid.get(tid)
            if old is not None:               # Djinn has no KV truncation: close and re-prefill
                self.compactions += 1
                reply = await self.coord.close_remote_session(old, epoch=1)
                if isinstance(reply, dict) and reply.get("status") not in (None, "success", "ok"):
                    raise RuntimeError(f"closing session {old} failed: {reply}")
            with self.live_lock:
                self.live.discard(self.sid.get(tid))
                self.live.add(sid)
            self.sid[tid] = sid
            self.clients[tid] = await ModelStepClient.connect(self.coord, sid, 1)
        elif self.phases:
            await asyncio.to_thread(self._phase, sid, "COMPUTE")
        client = self.clients[tid]
        self.broken.add(tid)                  # until this turn completes, the session's KV is not trusted
        out, _meta = await client.execute(model, {"input_ids": torch.tensor([ids], dtype=torch.long)},
                                          phase="prefill", options={"logits_reduction": "last_token"})
        token = int(out[0, -1].argmax())
        generated = [token]
        unit.first, unit.tokens_out = self.clock(), 1
        for _ in range(line["output_tokens"] - 1):
            out, _meta = await client.execute(model, {"input_ids": torch.tensor([[token]], dtype=torch.long)},
                                              phase="decode", options={"logits_reduction": "last_token"})
            token = int(out[0, -1].argmax())
            generated.append(token)
            unit.tokens_out += 1
        self.pending[tid] = token
        self.hist[tid] = full + generated
        self.broken.discard(tid)
        end = self.clock()
        self._finish(unit, "ok", end, first=unit.first, tokens_out=unit.tokens_out)
        if self.phases:
            self.phase_tail[tid] = asyncio.ensure_future(asyncio.to_thread(self._phase, sid, "IO_WAIT"))
            await self.phase_tail[tid]

    def _plan_turn(self, tid, line, full):
        """-> (ids to send, session id). full = the turn's whole prompt (workload.trace.turn_prompt).

        The session continues with [pending token] + new input only when its
        KV is exactly the trace's conversation. Otherwise (first turn; the
        trace compacted the context; an earlier turn failed) the whole prompt
        is prefilled on a new session <tid>.c<k> (the composition's engine
        gets the common prefix as a cache hit instead).
        """
        hist = self.hist.get(tid)
        if hist is None and tid not in self.sid:
            return full, tid
        want = line.get("context_before_tokens", len(hist or []))
        if hist is None or tid in self.broken or want != len(hist):
            k = self.generation[tid] = self.generation.get(tid, 0) + 1
            return full, f"{tid}.c{k}"
        return [self.pending[tid]] + full[len(hist):], self.sid[tid]

    async def _turn_generate(self, unit, client, model, ids):
        """Server-side generation (step 6) through the step loop (batched,
        opt-in). Two requests per turn so the first output is measured when
        it exists: (1) the new input + 1 generated token; (2) the remaining
        tokens from that pending token. Per-token time = (end - first)/(k-1).
        The returned KV covers everything but the final token, which leads
        the next request (pending), as with run_generation_loop."""
        k = int(unit.line["output_tokens"])
        options = {"use_generate": True, "do_sample": False, "generation_response": True,
                   "batch": bool(self.config.get("batch", True))}
        out, meta = await client.execute(model, {"input_ids": torch.tensor([ids], dtype=torch.long)},
                                         phase="prefill", options={**options, "max_new_tokens": 1})
        first = _generated_ids(meta)
        unit.first, unit.tokens_out = self.clock(), 1
        self.batched_log.append((meta or {}).get("batched_generation"))
        token = first[-1]
        if k > 1:
            out, meta = await client.execute(model, {"input_ids": torch.tensor([[token]], dtype=torch.long)},
                                             phase="prefill", options={**options, "max_new_tokens": k - 1})
            rest = _generated_ids(meta)
            unit.tokens_out = 1 + len(rest)
            token = rest[-1]
            self.batched_log.append((meta or {}).get("batched_generation"))
        self.pending[unit.tid] = token
        self._finish(unit, "ok", self.clock(), first=unit.first, tokens_out=unit.tokens_out)
        if self.phases:
            await asyncio.to_thread(self._phase, unit.tid, "IO_WAIT")

    async def _step(self, unit):
        if unit.line.get("capture") != "clean":
            return await self._step_once(unit)
        # patchcache_20261202: every later step of the tenant needs the clean capture, so a client
        # retries a clean step that was refused for capacity (typed, never executed); bounded.
        for attempt in range(30):
            try:
                return await self._step_once(unit)
            except Exception as e:  # noqa: BLE001 - only typed capacity/busy refusals are retried
                text = str(e)
                # nsweep_20261206: PROBE_REQUIRES_RESIDENT_KV is also typed and never executed. It
                # tells the client to send COMPUTE first, which the retry does (the prefix is
                # already prefilled, so _step_once signals COMPUTE before probing).
                if attempt == 29 or not ("RESOURCE_EXHAUSTED" in text or "SESSION_BUSY" in text
                                         or "PROBE_REQUIRES_RESIDENT_KV" in text):
                    raise
                self.clean_retries = getattr(self, "clean_retries", 0) + 1
                await asyncio.sleep(1.0)

    async def _step_once(self, unit):
        woke = time.monotonic()
        from djinn.core.model_execution_serializer import ModelExecutionSerializer as wire
        tid, line, ten = unit.tid, unit.line, unit.tenant
        model, vocab = ten["model"], self._vocab(ten["model"])
        new = clamp_ids(unit_ids(ten, line, vocab), vocab)
        prefix = clamp_ids(context_ids(ten, vocab), vocab) if line["stateful_prefix_tokens"] else []
        probe = bool(prefix) and bool(self.config.get("probe"))
        joined = None
        neutral = (probe and self.config.get("step_mode") == "auto" and line["capture"] == "patch_clean"
                   and self.config.get("patch_mode", "stored") == "stored" and self.capture_versions.get(tid))
        if probe:
            # statetenant_20261130 (step 4c): the prefix is prefilled once into the tenant's
            # session; each step is a probe on it (hooks allowed, never published).
            tail = self.phase_tail.pop(tid, None)
            if tail is not None:
                await tail
            joined = self._joined_ticket(tid, line)
            if tid not in self.prefixed:
                if line["capture"] == "clean" and self.config.get("step_mode") == "auto":
                    await self._prefill_prefix(tid, model, prefix, prepare_capture=True)
                else:
                    await self._prefill_prefix(tid, model, prefix)
                joined = None
            elif self.phases and joined is None and not neutral:
                t0 = time.monotonic()
                self._phase_checked(tid, "COMPUTE", await asyncio.to_thread(self._phase, tid, "COMPUTE"))
                self._timing(unit, compute_rpc_ms=1000 * (time.monotonic() - t0))
            ids, positions = new, list(range(len(new)))   # hooks see only the new tokens
        else:
            ids = prefix + new
            positions = list(range(len(prefix), len(ids)))
        layer = f"model.layers.{line['hook_layer'] % MODELS[model]['layers']}"
        inputs = {"input_ids": torch.tensor([ids], dtype=torch.long)}
        inline = self.config.get("patch_mode", "stored") == "inline"
        if line["capture"] in ("clean", "patch_clean"):
            # patchcache_20261202: the clean step captures every layer under per-layer state ids
            # (returned to the client too in mode 'inline'); a patched step patches layers
            # [l, l + span) from the stored ids (mode 'stored') or from the client's copies sent
            # inline (mode 'inline').
            from runners.ndif_style.runner import patch_layers
            which = patch_layers(line, MODELS[model]["layers"])
            if line["capture"] == "clean":
                directives = {"capture": [{"module": f"model.layers.{i}", "state_id": f"{tid}-clean-{i}",
                                           "session_id": tid, "positions": positions, "return": inline}
                                          for i in which]}
            elif inline:
                held = self.client_activations[tid]
                for i in which:
                    inputs[VALUE_PREFIX + f"v{i}"] = held[i]
                directives = {"patch": [{"module": f"model.layers.{i}", "value": f"v{i}", "session_id": tid,
                                         "positions": positions} for i in which]}
            else:
                directives = {"patch": [{"module": f"model.layers.{i}", "state_id": f"{tid}-clean-{i}",
                                         "session_id": tid, "positions": positions} for i in which]}
                versions = self.capture_versions.get(tid, {})
                if self._pins_versions() and all(p["state_id"] in versions for p in directives["patch"]):
                    # A version-pinned read (transient patch read / joined step); without a
                    # known version the patch borrows as before.
                    for p in directives["patch"]:
                        p["expected_version"] = versions[p["state_id"]]
        elif line["capture"] == "output":
            # One capture per tenant (replaced each step): bounded retained state, like the cache
            # arms, which keep nothing (red team R1 finding 6: per-step ids accumulated).
            directives = {"capture": [{"module": layer, "state_id": f"{tid}-cap", "session_id": tid,
                                       "positions": positions, "return": True}]}
        else:
            g = torch.Generator().manual_seed(int_seed(ten["rng_seed"], "patch", unit.index) % (1 << 31))
            hidden = self._hidden_size(model)
            inputs[VALUE_PREFIX + "v"] = (0.01 * torch.randn(1, len(positions), hidden, generator=g)).half()
            directives = {"patch": [{"module": layer, "value": "v", "session_id": tid, "positions": positions}]}
        metadata = {"session_id": tid, "epoch": 1, "activation_directives": directives,
                    "logits_reduction": "last_token"}
        if probe:
            metadata.update(execution_phase="prefill", kv_probe=True)
        if joined is not None and not all("expected_version" in p for p in directives.get("patch", [])):
            # Joined needs version-pinned reads; fall back to the phased flow (COMPUTE first).
            joined = None
            self._phase_checked(tid, "COMPUTE", await asyncio.to_thread(self._phase, tid, "COMPUTE"))
        if joined is not None:
            metadata["stage_options"] = {"parked_probe": {"mode": self.config["step_mode"], "ticket": joined}}
        elif neutral:
            client = self.prefix_clients[tid]
            metadata.update(session_prompt="delta", kv_read={"worker_epoch": client.worker_epoch, "version": client.version})
        reparked = False
        try:
            t0 = time.monotonic()
            self._timing(unit, client_woke=woke, client_built=t0)
            result, metrics = await self._send_step(unit, model, inputs, metadata, wire)
            if self.config.get("step_timing"):
                m = metrics or {}
                self._timing(unit, step_rpc_ms=1000 * (time.monotonic() - t0), joined=joined is not None,
                             server_ms=m.get("timing_breakdown_ms"), admission=m.get("step_admission"),
                             parked_probe=m.get("parked_probe"))
            for record in (metrics or {}).get("activation_captures") or []:
                if isinstance(record, dict) and "version" in record:
                    self.capture_versions.setdefault(tid, {})[record["state_id"]] = record["version"]
            if joined is not None or neutral:
                # One call restored, stepped and reparked (joined), or read the parked KV in
                # place (parked_read): the reply carries the current park ticket.
                ticket = ((metrics or {}).get("parked_probe") or {}).get("ticket")
                if ticket is not None:
                    self.tickets[tid] = ticket
                    reparked = True
                    if joined is not None:
                        self.joined_steps = getattr(self, "joined_steps", 0) + 1
            if line["capture"] == "clean" and inline:
                self.client_activations[tid] = {
                    i: result[f"activation:{tid}-clean-{i}"].detach().cpu() for i in which}
        except RuntimeError as error:
            receipt = (getattr(error, "metrics", None) or {}).get("parked_probe") or {}
            if receipt.get("ticket"):
                self.tickets[tid] = receipt["ticket"]
                reparked = True
            raise
        finally:
            # A failed or refused probe still ends the tenant's burst: park as usual (after a
            # failed joined step this also learns the session's current park ticket).
            if probe and self.phases and not reparked:
                self.tickets.pop(tid, None)
                self.phase_tail[tid] = asyncio.ensure_future(self._io_wait(tid))
        if probe and self.phases and not reparked:
            await self.phase_tail[tid]

    @property
    def capture_versions(self):
        """tid -> {state_id: version}, from the replies' activation_captures."""
        return self.__dict__.setdefault("_capture_versions", {})

    @property
    def tickets(self):
        """tid -> the park ticket of its last IO_WAIT or joined step."""
        return self.__dict__.setdefault("_tickets", {})

    def _timing(self, unit, **fields):
        if self.config.get("step_timing"):
            unit.timing = {**(unit.timing or {}), **fields}

    def _pins_versions(self):
        return (self.config.get("patch_read", "borrow") == "transient"
                or self.config.get("step_mode", "phased") in (*ONE_CALL_MODES, "auto"))

    def _joined_ticket(self, tid, line):
        """The park ticket a joined step presents, or None for the phased flow."""
        if self.config.get("step_mode", "phased") not in ONE_CALL_MODES or not self.phases:
            return None
        if line.get("capture") != "patch_clean" or self.config.get("patch_mode", "stored") != "stored":
            return None
        if not self.capture_versions.get(tid):
            return None                           # no clean-capture versions yet
        return self.tickets.get(tid)

    IO_WAIT_ATTEMPTS = 4

    async def _io_wait(self, tid):
        # nsweep_20261206: IO_WAIT (its own connection) can reach the worker while the step's
        # borrows are still draining and is refused REQUEST_LIFETIME_SESSION_BUSY; not retried,
        # the tenant's state stayed on the GPU for its whole think time. Retry that code only
        # (nothing was moved), with a short backoff; this runs inside the think time.
        for attempt in range(self.IO_WAIT_ATTEMPTS):
            reply = await asyncio.to_thread(self._phase, tid, "IO_WAIT")
            busy = isinstance(reply, dict) and reply.get("code") == "REQUEST_LIFETIME_SESSION_BUSY"
            if not busy or attempt == self.IO_WAIT_ATTEMPTS - 1:
                break
            self.io_wait_retries = getattr(self, "io_wait_retries", 0) + 1
            await asyncio.sleep(0.025 * (attempt + 1))     # <= 0.15 s in all, inside a ~30 s think time
        self._phase_checked(tid, "IO_WAIT", reply)
        if isinstance(reply, dict) and reply.get("status") in ("success", "ok"):
            ticket = (reply.get("kv_placement") or {}).get("ticket")
        else:
            ticket = parked_ticket(reply)
        if ticket is not None:
            self.tickets[tid] = ticket

    def _phase_checked(self, tid, name, reply):
        if not isinstance(reply, dict) or reply.get("status") not in ("success", "ok", None):
            self.phase_errors.append({"tenant": tid, "phase": name, "reply": str(reply)[:200]})
            # Every error counted by code (phase_errors keeps only the first 50, truncated).
            code = reply.get("code", "UNTYPED") if isinstance(reply, dict) else "NOT_A_DICT"
            counts = self.__dict__.setdefault("phase_error_counts", {})
            counts[f"{name}:{code}"] = counts.get(f"{name}:{code}", 0) + 1

    async def _send_step(self, unit, model, inputs, metadata, wire):
        from djinn.core.coordinator import _configured_execution_budget
        payload = wire.serialize_execute_request(model, inputs, extra_metadata=metadata)
        self._timing(unit, client_serialized=time.monotonic())
        kind, body = await self.coord._send_tcp_request(self.coord._address_for(None), self._mt.EXECUTE_MODEL,
                                                        payload, execution_timeout=_configured_execution_budget())
        if kind != self._mt.EXECUTE_MODEL:
            raise RuntimeError(f"tensor step: unexpected reply {kind}")
        from djinn.wire.owned_response import OwnedModelResponse
        self._timing(unit, client_replied=time.monotonic())
        if isinstance(body, OwnedModelResponse):
            _result, metrics, status, message = body.result, body.metrics, body.status, body.message
            self._timing(unit, client_wire=dict(getattr(body, "timings_ms", None) or {}))
        else:
            _result, metrics, status, message = wire.deserialize_execute_response(body)
        metrics = metrics or {}
        route = (metrics.get("parked_probe") or {}).get("mode") or metrics.get("probe_kv_mode")
        if route:
            counts = self.__dict__.setdefault("probe_routes", {})
            counts[route] = counts.get(route, 0) + 1
        if status != "success":
            from djinn.core.model_step_client import ModelStepClientError
            code = (metrics or {}).get('error_code')
            if code == "SESSION_STATE_LOST" or "PROBE_REQUIRES_SESSION_KV" in str(code) + str(message):
                self.prefixed.discard(unit.tid)       # re-prefill once on the next step (counted)
                self.reprefills += 1
            raise ModelStepClientError(f"tensor step failed: {message} {code}", code=code, metrics=metrics)
        if "kv_read" in metadata and metrics.get("kv_read") != metadata["kv_read"]:
            from djinn.core.model_step_client import ModelStepClientError
            raise ModelStepClientError("worker returned an inconsistent read version", metrics=metrics)
        if self.config.get("logit_digest"):
            from runners.base import output_digest
            unit.digest = output_digest(_result)
        self._timing(unit, client_digested=time.monotonic())
        self._finish(unit, "ok", self.clock())
        return _result, metrics

    async def _prefill_prefix(self, tid, model, prefix, *, prepare_capture=False):
        """Publish the tenant's prefix KV once (a model step); later steps probe it.

        One model-step client per tenant for the whole run (statetenant v-* runs: a new client
        after a refused prefill restarted at sequence 1 and met "retained response expired").
        A refusal that did not commit clears the pending step, so the same input is sent again;
        an unresolved step is retried as is."""
        from djinn.core.model_step_client import ModelStepClient
        client = self.prefix_clients.get(tid)
        if client is None:
            client = self.prefix_clients[tid] = await ModelStepClient.connect(self.coord, tid, 1)
        if client.has_pending_step:
            await client.retry()
        else:
            profile = (getattr(self, "manifest", {}) or {}).get("deployment_profile", {})
            await client.execute(model, {"input_ids": torch.tensor([prefix], dtype=torch.long)},
                                 phase="prefill", options={"logits_reduction": "last_token"},
                                 **({"prepare_capture": True} if prepare_capture and profile.get("capture_preparation") else {}))
        self.prefixed.add(tid)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", required=True, help="Djinn source tree (integration worktree)")
    ap.add_argument("--agent-mode", default="per_token", choices=["per_token", "generate"])
    ap.add_argument("--no-phases", action="store_true")
    ap.add_argument("--idle-placement", choices=("sync", "auto"), default="sync",
                    help="allow model-v1-placement to retain KV on an idle signal with auto")
    ap.add_argument("--launch-thread", action="store_true",
                    help="off by default: launch3_20261130's gate failed (+57%% execution)")
    ap.add_argument("--attention", default="sdpa", help="same kernel as the other arms (fairness rule 1)")
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--probe", action="store_true", help="stateful tensor steps probe a kept prefix (step 4c)")
    ap.add_argument("--host-pool-gb", type=float, default=8.0)
    ap.add_argument("--budget-gb", type=float, default=None, help="GPU budget B; a ballast holds total - B")
    ap.add_argument("--text-cap-gb", type=float, default=16.0, help="VMU text (weights) region size")
    ap.add_argument("--hbm-margin-gb", type=float, default=None, help="admission safety margin (default: code default)")
    ap.add_argument("--patch-mode", default="stored", choices=["stored", "inline"],
                    help="patchcache_20261202: patch from server-held captures or from client-held copies")
    ap.add_argument("--capture-return-max-mb", type=int, default=0,
                    help="worker cap on returned captures (DJINN_V1_CAPTURE_RETURN_MAX_BYTES); 0 = default")
    ap.add_argument("--stop-on-stall", action="store_true",
                    help="end the run at the first post-warm-up minute with no successful step (runners/base.py)")
    ap.add_argument("--link-mbps", type=float, default=None,
                    help="emulated client<->GPU link through a shaping proxy (runners/platform/link.py)")
    ap.add_argument("--link-latency-ms", type=float, default=0.0, help="one-way latency of the emulated link")
    ap.add_argument("--persistent-host-gb", type=float, default=8.0,
                    help="host tier for parked persistent state (captures); nsweep_20261206 used 0.5, "
                         "which kept every tenant's captures on the GPU. Size it >= tenants x capture bytes")
    # Defaults (7 Dec, opt_h100_20261207): the best measured H100 configuration -- one
    # parked_read call per patched step with the prefetched read, version-pinned transient
    # patch reads, KV-only COMPUTE, a 400 ms memory wait and clean host images. The earlier
    # behaviour is selected explicitly: --step-mode phased --patch-read borrow
    # --compute-persistent all --memory-wait-ms 0 --no-parked-read-prefetch --no-retain-clean-host.
    ap.add_argument("--patch-read", default="transient", choices=["borrow", "transient"],
                    help="stored patches: borrow (restore a parked capture) or a version-pinned transient read")
    ap.add_argument("--compute-persistent", default="deferred", choices=["all", "deferred"],
                    help="COMPUTE restores every capture (all) or only the KV (deferred: the step restores what it names)")
    ap.add_argument("--memory-wait-ms", type=int, default=400,
                    help="max wait for GPU memory before a capacity refusal (0: refuse at once)")
    ap.add_argument("--step-mode", default="parked_read", choices=["auto", "phased", *ONE_CALL_MODES],
                    help="patched probe steps as COMPUTE+probe+IO_WAIT (phased), one joined call "
                         "(restore+step+repark), parked_read, or a placement-neutral versioned read (auto)")
    ap.add_argument("--parked-read-prefetch", action=argparse.BooleanOptionalAction, default=True,
                    help="parked_read copies the next layer's prefix during this layer's compute")
    ap.add_argument("--step-timing", action="store_true",
                    help="record per-step COMPUTE/step RPC times and the worker's timing and admission trace")
    ap.add_argument("--tenant-quota-gb", type=float, default=1e6,
                    help="the worker's default-tenant VRAM quota (all workload tenants share it); "
                         "default: not binding, the HBM reservation controller guards memory")
    ap.add_argument("--retain-clean-host", action=argparse.BooleanOptionalAction, default=True,
                    help="keep the KV host image after a restore; parking the unchanged KV then copies nothing")
    ap.add_argument("--public-trace", action="store_true",
                    help="diagnostic: log each public-opening match/key decision (owner.py install_public_trace)")
    ap.add_argument("--chaos-crash-frac", type=float, default=0.0,
                    help="chaos: this fraction of tenants stop (no close) after --chaos-crash-after steps")
    ap.add_argument("--chaos-crash-after", type=int, default=3)
    ap.add_argument("--lease-timeout-s", type=int, default=None,
                    help="worker session lease timeout (default: the harness's 900 s)")
    ap.add_argument("--share-prefixes", action=argparse.BooleanOptionalAction, default=True,
                    help="declare the trace's shared prompts (prefix_group) as public openings; no-op without them")
    ap.add_argument("--shared-host-image", action="store_true",
                    help="parks of a public opening reference one shared host image (one copy, charged once)")
    ap.add_argument("--worker-profile", default=None,
                    help="diagnostic: run the worker under py-spy record (raw collapsed stacks) to this path")
    ap.add_argument("--logit-digest", action="store_true",
                    help="record a sha256 of each step's returned tensors (bitwise checks across modes)")
    ap.add_argument("--last-position-head", action="store_true",
                    help="worker runs the output head on the last position for last-token requests")
    a = ap.parse_args(argv)
    cfg = {"source": a.source, "agent_mode": a.agent_mode, "phases": not a.no_phases,
           "launch_thread": a.launch_thread, "attention": a.attention, "probe": a.probe,
           "host_pool_gb": a.host_pool_gb, "last_position_head": a.last_position_head,
           "text_cap_gb": a.text_cap_gb, "hbm_margin_gb": a.hbm_margin_gb, "patch_mode": a.patch_mode,
           "capture_return_max_bytes": a.capture_return_max_mb << 20,
           "persistent_host_gb": a.persistent_host_gb,
           "link_mbps": a.link_mbps, "link_latency_ms": a.link_latency_ms, "stop_on_stall": a.stop_on_stall,
           "patch_read": a.patch_read, "compute_persistent": a.compute_persistent,
           "memory_wait_ms": a.memory_wait_ms, "step_mode": a.step_mode, "logit_digest": a.logit_digest,
           "step_timing": a.step_timing, "retain_clean_host": a.retain_clean_host,
           "parked_read_prefetch": a.parked_read_prefetch, "tenant_quota_gb": a.tenant_quota_gb,
           "share_prefixes": a.share_prefixes, "chaos_crash_frac": a.chaos_crash_frac,
           "chaos_crash_after": a.chaos_crash_after, "lease_timeout_s": a.lease_timeout_s,
           "public_trace": a.public_trace, "idle_placement": a.idle_placement, "worker_profile": a.worker_profile,
           "shared_host_image": a.shared_host_image}
    if a.budget_gb:
        cfg["budget_bytes"] = int(a.budget_gb * (1 << 30))
    if a.duration:
        cfg["duration_s"] = a.duration
    DjinnRunner(a.trace, a.out, cfg).run()


if __name__ == "__main__":
    main()
