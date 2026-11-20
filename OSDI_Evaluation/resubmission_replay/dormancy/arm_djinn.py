"""Arm C/C': Djinn, with declared or inferred dormancy.

One server, one registered model, N sessions that persist ACROSS turns. That
persistence is the whole point and it is why this cannot reuse the switching
harness, which closes its session after every turn.
"""
from __future__ import annotations

import time
from typing import List, Optional

from .arms import ArmFailure, TurnOutcome, check_host_tier, device_bytes_for
from .workload import Workload

# What the COMPUTE handler reports, reduced to the shared definition.
#
# `already_resident_or_empty` is deliberately UNKNOWN rather than True. The
# handler uses one label for two different states -- KV still on the device
# (a genuine reuse) and no KV at all (the state was lost) -- and the experiment
# turns on telling those apart. Recording it as True would let a lost session
# count as evidence for the mechanism under test; recording it as False would
# penalise a real reuse. It is a gap in the server's reporting, and the honest
# response is to surface it, not to pick a side.
_KV_ACTION_REUSE = {
    "restored": True,            # came back from host
    "already_resident": True,    # never left the device
    "no_kv_state": False,        # the session lost its state
    "swapped_not_restored": False,   # parked, and the restore did not happen
    "kv_state_unknown": None,    # the manager could not say
    # Pre-fix servers report one label for resident AND empty. Those are
    # opposite answers, so it stays unknown rather than being guessed either way.
    "already_resident_or_empty": None,
}


def reduce_djinn_resume(compute_response: Optional[dict]) -> Optional[bool]:
    """Did this session resume onto state it did not have to recompute?"""
    if not isinstance(compute_response, dict):
        return None
    if compute_response.get("status") != "ok":
        return False
    action = compute_response.get("action")
    if action == "restored":
        return True
    return _KV_ACTION_REUSE.get(compute_response.get("kv_action"))


class DjinnArm:
    """Arm C when `declare=True`, arm C' when False."""

    def __init__(self, *, declare: bool = True, endpoint=None,
                 host_swap_pool_gb: Optional[float] = None,
                 ring_buffer_gb: Optional[float] = None,
                 prefetch: bool = True,
                 lease_timeout_seconds: Optional[float] = None,
                 attention: str = "sdpa",
                 generation_projection: Optional[str] = None):
        self.name = "djinn_declared" if declare else "djinn_inferred"
        self.declare = declare
        # The plan declares this; it used to be dropped on the floor here, so
        # the server ran on _LiveDjinn's 96 GB default while the plan recorded
        # whatever it liked. The design requires the host pool be DECLARED, and
        # a declaration nothing reads is not one.
        self.host_swap_pool_gb = host_swap_pool_gb
        # Declared like the host pool. Left unset, server_main asks for 48 GB
        # and model_cache clamps that to the whole Text budget, so the ring
        # window takes every byte the segment will give it and the device
        # footprint is decided by the card rather than by the model.
        self.ring_buffer_gb = ring_buffer_gb
        # Whether IO_WAIT carries an estimated resume time. The server only arms
        # its proactive prefetch when one is supplied, and the prefetch is a
        # fire-and-forget task that calls restore_kv_from_host for the same
        # session the COMPUTE handler will also restore. Withholding the hint
        # is the only way to run the identical workload with that second
        # restore path absent, which is what isolates it.
        self.prefetch = prefetch
        # Djinn's session lease defaults to 300 s, and a lease that expires
        # while a session is parked makes COMPUTE return lease_expired instead
        # of resuming. At T=60 it never showed, because 300 > 60. At the T=600
        # and T=3600 the design asks for, every dormant session outlives its own
        # lease. Declared here so the value used is recorded with the result
        # rather than inherited silently.
        self.lease_timeout_seconds = lease_timeout_seconds
        # The intercepted client cannot pass attn_implementation, so the worker
        # decides and the arm must say which. It used to be hard-coded to
        # "eager", which is a real cost at these context lengths -- eager
        # materialises the whole [heads, q, k] score matrix per layer, so a 4k
        # prefill spends hundreds of ms and several GB of transient buffers
        # that a fused kernel never allocates. The only code in the worker that
        # REQUIRES eager is the hook-based continuation executor, which this
        # arm never routes through. Recorded in the run's spec either way.
        self.attention = attention
        # Vocabulary-head projection. Left off, the server projects logits for
        # EVERY input position; generation needs only the last. At 16384 tokens
        # with Qwen2.5's 152064-entry vocabulary that is 13.9 GiB of logits the
        # request cannot use, and it is what the admission controller sees:
        # "llm_prefill requires 16014115328 bytes" refused this arm at N=8 on a
        # 44 GiB card. `qwen2_last_position_v1` projects one position instead,
        # 0.87 MiB. Opt-in because it is scoped to the pinned Qwen2
        # implementation and can change a near-tie token; the arm names it
        # rather than inferring it.
        self.generation_projection = generation_projection
        self._endpoint = endpoint          # injected for tests; real client otherwise
        self._model = None
        self._sessions = {}
        self._pids: List[int] = []
        self._resumes = {}
        self._parks = {}
        self._generated_tokens = 0

    # -- lifecycle ---------------------------------------------------------
    def setup(self, work: Workload) -> None:
        self._generated_tokens = work.generated_tokens
        if self._endpoint is None:
            kwargs = {"idle_detector": not self.declare}
            if self.host_swap_pool_gb is not None:
                kwargs["host_swap_pool_gb"] = self.host_swap_pool_gb
            if self.ring_buffer_gb is not None:
                kwargs["ring_buffer_gb"] = self.ring_buffer_gb
            if self.lease_timeout_seconds is not None:
                kwargs["lease_timeout_seconds"] = self.lease_timeout_seconds
            kwargs["attention"] = self.attention
            kwargs["generation_projection"] = self.generation_projection
            self._endpoint = _LiveDjinn(**kwargs)
        self._model, self._pids = self._endpoint.start(work)

    def open_session(self, session: int) -> str:
        handle = f"dormancy-{session:04d}"
        self._sessions[handle] = {"turns": 0, "prior_prefix": 0}
        return handle

    def turn(self, handle: str, turn: int, prompt_ids: List[int]) -> TurnOutcome:
        state = self._sessions.get(handle)
        if state is None:
            raise ArmFailure(f"turn on an unopened session {handle!r}")
        resume = self._resumes.pop(handle, None)
        park = self._parks.pop(handle, None)
        reused = reduce_djinn_resume(resume) if turn > 0 else None
        began = time.perf_counter()
        generated = self._endpoint.execute(self._model, handle, prompt_ids,
                                           self._generated_tokens)
        if turn > 0 and reused is None:
            # No resume answer to reduce -- arm C' by construction, since it
            # never signals. Fall back to what the server itself reported for
            # this execution. Same vocabulary, same reduction, so C and C'
            # remain comparable rather than one of them being unmeasurable.
            reused = reduce_djinn_resume(
                {"status": "ok",
                 "kv_action": getattr(self._endpoint, "_last_kv_action", None)})
        state["turns"] += 1
        state["prior_prefix"] = len(prompt_ids)
        return TurnOutcome(generated_ids=generated, reused_state=reused,
                           detail={"resume": resume, "park": park,
                                   "seconds": time.perf_counter() - began})

    def go_idle(self, handle: str, expected_seconds: float) -> None:
        """Declare dormancy (C), or say nothing and let the detector fire (C').

        The park's answer is KEPT. It used to be discarded, and a discarded
        park answer is why 39% of resumable turns came back reporting
        no_kv_state with nothing to say about how the state went missing: the
        server tells us whether it evicted anything ("evicted"), had nothing
        resident to evict ("no_resident_kv"), or could not park at all
        ("park_failed"), and all three were being thrown away. A session that
        was never parked and a session whose park failed are different facts,
        and neither is visible from the resume alone.
        """
        if not self.declare:
            return
        self._parks[handle] = self._endpoint.signal(
            handle, "IO_WAIT",
            int(expected_seconds * 1000) if self.prefetch else None)

    def wake(self, handle: str) -> None:
        """Resume. C signals COMPUTE; C' relies on the next request to fault it back."""
        if self.declare:
            self._resumes[handle] = self._endpoint.signal(handle, "COMPUTE", None)

    def idle_gpu_bytes(self) -> Optional[int]:
        # The launched pid holds no CUDA context -- the worker child does, and it
        # is neither in our process group nor our session. Asking about the
        # launched pid alone reported 0 bytes for an arm holding 39 GB.
        owner = getattr(self._endpoint, "owned_pids", None)
        pids = owner() if callable(owner) else []
        return device_bytes_for(pids or self._pids)

    def teardown(self) -> dict:
        closed = 0
        for handle in list(self._sessions):
            try:
                self._endpoint.close(handle)
                closed += 1
            except Exception:
                pass
        notes = self._endpoint.stop() if self._endpoint else {}
        notes.setdefault("prefetch", self.prefetch)
        return dict(sessions_closed=closed, **notes)


def _generated_ids(result, metrics, expected: int) -> List[int]:
    """Read the generated token ids from the generation metrics.

    `result` is the last-step LOGITS, not tokens -- the campaign asserts exactly
    that ("public generation must return last-step logits"). Casting it to ints
    yields values that are not token ids at all; they flatten without complaint
    on the first turn and only bite on the second, when the next prompt embeds
    them and the device-side bounds check fires, poisoning the CUDA context and
    losing every session on the worker.
    """
    generation = (metrics or {}).get("generation")
    if not isinstance(generation, dict) or "generated_ids" not in generation:
        raise ArmFailure(
            "server returned no generation metrics; the turn produced logits but "
            "no token ids, so the next prompt cannot be built")
    ids = [int(v) for v in generation["generated_ids"]]
    if len(ids) != expected:
        raise ArmFailure(
            f"server generated {len(ids)} tokens, contract requires {expected}")
    return ids


def _free_port() -> int:
    """An ephemeral port the OS says is free right now."""
    import socket
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _listening(port: int) -> bool:
    import socket
    with socket.socket() as probe:
        probe.settimeout(0.5)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def _listener_pid(port: int):
    """Pid listening on `port`, or None when it cannot be determined.

    None means UNKNOWN. The caller records it as unverified rather than
    treating it as proof either way.
    """
    import re
    import subprocess
    try:
        out = subprocess.run(["ss", "-ltnpH", f"sport = :{port}"],
                             capture_output=True, text=True, timeout=10).stdout
    except (subprocess.SubprocessError, OSError):
        return None
    found = re.search(r"pid=(\d+)", out)
    return int(found.group(1)) if found else None


class _LiveDjinn:
    """The real client, plus the worker it needs.

    Djinn is a service. The client is GPU-free and talks to a worker that owns
    the device, so the arm has to start one -- `djinn.init()` on its own connects
    to nothing, which is what the first smoke run discovered.
    """

    # No fixed port. A constant port is how a LEAKED server from an earlier run
    # silently becomes this run's server: the readiness probe is a TCP connect,
    # it succeeds against whatever is listening, and the arm then measures a
    # process it did not start, with a model it did not register. Observed --
    # a supervisor from a previous smoke sat on 16191 for 68 minutes respawning
    # workers, and the next run probed the same port.
    PORT = None

    def __init__(self, idle_detector: bool = False, *, host_swap_pool_gb: float = 32.0,
                 idle_threshold_seconds: float = 1.0,
                 ring_buffer_gb: Optional[float] = None,
                 prefetch: bool = True,
                 lease_timeout_seconds: Optional[float] = None,
                 attention: str = "sdpa",
                 generation_projection: Optional[str] = None):
        self.generation_projection = generation_projection
        if attention not in {"eager", "sdpa"}:
            raise ArmFailure(
                f"unsupported attention implementation {attention!r}; the worker "
                "accepts 'eager' or 'sdpa'")
        self.attention = attention
        self.idle_detector = idle_detector
        self.host_swap_pool_gb = host_swap_pool_gb
        # Declared like the host pool. Left unset, server_main asks for 48 GB
        # and model_cache clamps that to the whole Text budget, so the ring
        # window takes every byte the segment will give it and the device
        # footprint is decided by the card rather than by the model.
        self.ring_buffer_gb = ring_buffer_gb
        # Whether IO_WAIT carries an estimated resume time. The server only arms
        # its proactive prefetch when one is supplied, and the prefetch is a
        # fire-and-forget task that calls restore_kv_from_host for the same
        # session the COMPUTE handler will also restore. Withholding the hint
        # is the only way to run the identical workload with that second
        # restore path absent, which is what isolates it.
        self.prefetch = prefetch
        # Djinn's session lease defaults to 300 s, and a lease that expires
        # while a session is parked makes COMPUTE return lease_expired instead
        # of resuming. At T=60 it never showed, because 300 > 60. At the T=600
        # and T=3600 the design asks for, every dormant session outlives its own
        # lease. Declared here so the value used is recorded with the result
        # rather than inherited silently.
        self.lease_timeout_seconds = lease_timeout_seconds
        self.idle_threshold_seconds = idle_threshold_seconds
        self.ring_buffer_gb = ring_buffer_gb
        # Whether IO_WAIT carries an estimated resume time. The server only arms
        # its proactive prefetch when one is supplied, and the prefetch is a
        # fire-and-forget task that calls restore_kv_from_host for the same
        # session the COMPUTE handler will also restore. Withholding the hint
        # is the only way to run the identical workload with that second
        # restore path absent, which is what isolates it.
        self.prefetch = prefetch
        # Djinn's session lease defaults to 300 s, and a lease that expires
        # while a session is parked makes COMPUTE return lease_expired instead
        # of resuming. At T=60 it never showed, because 300 > 60. At the T=600
        # and T=3600 the design asks for, every dormant session outlives its own
        # lease. Declared here so the value used is recorded with the result
        # rather than inherited silently.
        self.lease_timeout_seconds = lease_timeout_seconds
        self._worker = None
        self._loop = None
        self._manager = None
        self._model = None
        self._log = None
        self._listener_verified = None     # None = not yet checked

    def start(self, work: Workload):
        import os
        import signal
        import subprocess
        import sys
        import tempfile
        import time
        import uuid
        from pathlib import Path

        repo = Path(__file__).resolve().parents[3]
        self._log = Path(tempfile.mkdtemp()) / "worker.log"
        # A token every process in this server tree inherits through fork, exec
        # and setsid, and which survives reparenting to init. It is how teardown
        # names what it created: the supervisor re-execs the real worker with
        # start_new_session=True, so the process holding the device shares
        # neither the session nor the process group of the pid we launched, and
        # once the supervisor exits the child's ppid is 1. Nothing about the
        # parentage identifies it any more -- the environment still does.
        check_host_tier(self.host_swap_pool_gb, what="Djinn host swap pool")
        self._run_token = "djinn-dormancy-" + uuid.uuid4().hex
        env = dict(os.environ, PYTHONPATH=str(repo), PYTHONDONTWRITEBYTECODE="1",
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   DJINN_DORMANCY_RUN=self._run_token)
        if self.lease_timeout_seconds is not None:
            env["DJINN_SESSION_LEASE_TIMEOUT_SECONDS"] = str(float(self.lease_timeout_seconds))
        # The shipped server entry point, not a private reimplementation. It
        # already exposes the knobs this experiment needs -- the semantic
        # scheduler and its idle threshold are the inferred-dormancy control, and
        # the host swap pool is the budget the design requires be DECLARED,
        # because Djinn's ceiling here is host-bound rather than device-bound.
        self.PORT = _free_port()
        if _listening(self.PORT):
            raise ArmFailure(
                f"port {self.PORT} is already accepting connections before we "
                f"started anything; refusing to probe a server we did not create")
        command = [sys.executable, "-B", "-m", "djinn.server.server_main",
                   "--host", "127.0.0.1", "--port", str(self.PORT), "--gpu", "0",
                   "--ring-buffer", "--host-swap-pool-gb", str(self.host_swap_pool_gb),
                   *(["--ring-buffer-gb", str(self.ring_buffer_gb)]
                     if self.ring_buffer_gb is not None else []),
                   "--registration-dtype", work.dtype,
                   "--registration-attention", self.attention,
                   "--log-level", os.environ.get("DJINN_ARM_LOG_LEVEL", "warning")]
        if self.idle_detector:
            command += ["--enable-semantic-scheduler",
                        "--idle-threshold-seconds", str(self.idle_threshold_seconds)]
        def isolate():
            # server_main re-execs ITSELF as a --worker-child, so the process
            # holding the device is a grandchild. Terminating only the direct
            # child orphans it -- observed with ppid=1, still holding 22 GB --
            # and the next arm then refuses for a foreign process it never
            # created. Its own session lets the whole tree be signalled at once;
            # PR_SET_PDEATHSIG is the backstop for a cell that dies abruptly.
            os.setsid()
            try:
                import ctypes
                ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
            except Exception:
                pass

        with self._log.open("w") as sink:
            self._worker = subprocess.Popen(command, cwd=str(repo), env=env,
                                            stdout=sink, stderr=subprocess.STDOUT,
                                            preexec_fn=isolate)

        import socket
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            if self._worker.poll() is not None:
                raise ArmFailure(
                    f"worker exited during startup (rc={self._worker.returncode}); "
                    f"log tail: {self._log.read_text()[-600:]}")
            with socket.socket() as probe:
                probe.settimeout(1.0)
                if probe.connect_ex(("127.0.0.1", self.PORT)) == 0:
                    break
            time.sleep(0.5)
        else:
            raise ArmFailure("worker did not accept connections within 600s")

        # A successful connect proves SOMETHING is listening, not that it is
        # ours. Bind the socket to a process carrying this run's token before
        # sending it a single request.
        owner_pid = _listener_pid(self.PORT)
        mine = set(self.owned_pids())
        if owner_pid is None:
            self._listener_verified = False   # recorded, never assumed
        elif owner_pid not in mine:
            raise ArmFailure(
                f"port {self.PORT} is held by pid {owner_pid}, which does not "
                f"carry this run's token (ours: {sorted(mine)}); refusing to "
                f"measure a server this arm did not start")
        else:
            self._listener_verified = True

        import asyncio
        import torch
        import djinn

        # The client must hold no device memory, or its footprint would be
        # charged to the arm's idle GPU bytes.
        if torch.cuda.is_initialized():
            raise ArmFailure("dormancy client must be GPU-free")
        self._loop = asyncio.new_event_loop()
        initialized = self._loop.run_until_complete(djinn.init_async(
            server_address=f"127.0.0.1:{self.PORT}", auto_connect=True,
            intercept_huggingface=True))
        if initialized.get("status") != "success":
            raise ArmFailure("client initialization failed: " + repr(initialized))

        import transformers
        from djinn.core.enhanced_model_manager import get_model_manager

        # Under interception this builds a WEIGHTLESS ghost, so it takes only the
        # identity. dtype and attention are the worker's to decide and were
        # passed to it above -- the intercepted client cannot carry them, and
        # passing them here is refused rather than ignored.
        self._model = transformers.AutoModelForCausalLM.from_pretrained(
            work.model, revision=work.revision)
        if getattr(self._model.config, "_commit_hash", None) != work.revision:
            raise ArmFailure("loaded a different checkpoint revision than the plan pinned")
        self._manager = get_model_manager()
        self._loop.run_until_complete(self._manager.register_model(self._model))
        # Device bytes belong to the WORKER, not this GPU-free client.
        return self._model, [self._worker.pid]

    def execute(self, model, handle, prompt_ids, generated_tokens):
        import torch

        # The full hint set the campaign established. A bare session_id is not
        # enough: without use_generate the server runs a plain forward and
        # returns logits rather than tokens, and it answers under a session of
        # its own rather than the one asked for. stop_on_eos is the counterpart
        # of vLLM's ignore_eos -- without it a turn can return fewer tokens than
        # the contract requires and the cell is refused for the wrong reason.
        # session_prompt="full" declares what this arm actually sends: the whole
        # conversation every turn, the same prompt the vLLM arms receive, so the
        # comparison stays like-for-like. The server holds the session's token
        # history, so it -- and only it -- can say which of those tokens are
        # already in the cache; declaring "full" also makes a prompt that does
        # NOT extend the history a refused request rather than a silently
        # doubled context. The delta protocol is the other valid choice, but it
        # would require this arm to track the cache/pending boundary out of
        # every response, which is the server's job and not the workload's.
        hints = {"use_generate": True, "max_new_tokens": generated_tokens,
                 "do_sample": False, "stop_on_eos": False, "generation_response": True,
                 "session_id": handle, "execution_phase": "llm_prefill",
                 "session_prompt": "full"}
        if self.generation_projection:
            hints["generation_projection"] = self.generation_projection
        result, metrics = self._loop.run_until_complete(
            self._manager.execute_model(model, {"input_ids": torch.tensor([prompt_ids])},
                                        hints=hints, return_metrics=True))
        if not torch.is_tensor(result):
            raise ArmFailure("public generation must return last-step logits")
        # The server reports what it did with this session's state on every
        # execution. Arm C learns it from its COMPUTE answer, but arm C' never
        # signals, so this is the only source it has -- without it C' cannot
        # report state survival at all and the metric silently reads None.
        self._last_kv_action = (metrics or {}).get("kv_state_action")
        returned = metrics.get("session_id")
        if isinstance(returned, str) and returned and returned != handle:
            # Identity matters beyond bookkeeping: go_idle and wake signal by
            # handle, so a session the server does not use would be parked and
            # resumed while the real one never goes dormant at all.
            raise ArmFailure(f"server answered for session {returned!r}, asked for {handle!r}")
        return _generated_ids(result, metrics, generated_tokens)

    def signal(self, handle, phase, estimated_resume_ms):
        """Signal a phase and keep the worker's full answer.

        NOT signal_phase(): it returns bool, so `kv_action` -- the field that
        says whether this session's KV survived dormancy -- never reaches the
        arm. Reducing a bool gave reused_state=None on every turn, leaving
        state_survival, the experiment's primary metric, unmeasured while the
        cell looked healthy.
        """
        import djinn
        if not hasattr(djinn, "signal_phase_detail"):
            raise ArmFailure(
                "this djinn build has no signal_phase_detail; the arm cannot "
                "observe kv_action and state_survival would be unmeasurable")
        return djinn.signal_phase_detail(phase, session_id=handle,
                                         estimated_resume_ms=estimated_resume_ms)

    def close(self, handle):
        import djinn
        return djinn.close_session(handle)

    def owned_pids(self) -> list:
        """Every live process carrying this run's token.

        Recorded identity, not inference: we only ever signal a process that
        proves it belongs to this run by carrying a token we generated. A
        process of another user is unreadable here and so can never match.
        """
        import os
        token = (getattr(self, "_run_token", None) or "").encode()
        if not token:
            return []
        found = []
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            try:
                with open(f"/proc/{entry}/environ", "rb") as handle:
                    if token in handle.read():
                        found.append(int(entry))
            except (OSError, ValueError):
                continue        # gone, or not ours to read
        return found

    def stop(self) -> dict:
        import os
        import signal as _signal
        import time as _time
        from pathlib import Path

        notes = {"idle_detector": self.idle_detector,
                 "host_swap_pool_gb": self.host_swap_pool_gb,
                 "ring_buffer_gb": self.ring_buffer_gb,
                 "prefetch": getattr(self, "prefetch", None),
                 "lease_timeout_seconds": self.lease_timeout_seconds,
                 "idle_threshold_seconds": self.idle_threshold_seconds,
                 "port": self.PORT,
                 "listener_verified": self._listener_verified}

        def reap(sig, seconds):
            """Signal everything still carrying our token; return what survived."""
            for pid in self.owned_pids():
                try:
                    os.kill(pid, sig)
                except (ProcessLookupError, PermissionError):
                    pass
            deadline = _time.monotonic() + seconds
            while _time.monotonic() < deadline:
                if not self.owned_pids():
                    return []
                _time.sleep(0.5)
            return self.owned_pids()

        # The supervisor gets a clean shutdown first: it closes its listener and
        # reaps its own worker generation. But its exit is NOT evidence the
        # worker died -- teardown used to stop here, gated on the supervisor
        # still running, and a supervisor that had already exited meant no
        # signal was sent at all. A 22 GB worker was left holding the card with
        # ppid=1, and the next arm refused the device as foreign.
        if self._worker is not None and self._worker.poll() is None:
            try:
                os.killpg(os.getpgid(self._worker.pid), _signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                self._worker.terminate()
            try:
                self._worker.wait(timeout=60)
            except Exception:
                pass
            notes["worker_rc"] = self._worker.returncode

        survivors = reap(_signal.SIGTERM, 90)
        if survivors:
            # Observed: the worker child outlived 90 s of SIGTERM and needed
            # SIGKILL. Recorded rather than silently escalated, because a worker
            # that will not exit on request is a fact about the server.
            notes["sigterm_survivors"] = list(survivors)
            survivors = reap(_signal.SIGKILL, 60)
        if survivors:
            notes["undead"] = list(survivors)
        notes["reaped_clean"] = not survivors
        # Keep the worker's own log. It lived in a tempdir and was lost on
        # teardown, so a cell that failed inside the server left nothing to read
        # but the client's view of the error.
        try:
            if self._log is not None and self._log.is_file():
                keep = os.environ.get("DORMANCY_LOG_DIR")
                if keep:
                    target = Path(keep) / f"worker_{os.getpid()}.log"
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(self._log.read_text())
                    notes["worker_log"] = str(target)
                else:
                    notes["worker_log_tail"] = self._log.read_text()[-4000:]
        except OSError as exc:
            notes["worker_log_error"] = repr(exc)

        if self._loop is not None:
            self._loop.close()
        return notes
