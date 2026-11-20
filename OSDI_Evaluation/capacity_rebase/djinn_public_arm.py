#!/usr/bin/env python3
"""Djinn capacity arm driven through the REAL public path.

`djinn_capacity.py` calls `self.model.generate(...)` in process: no client, no
server, no serialization, no allowlists, no admission, no session binding. Its
numbers therefore describe a local model object, not the served system, and it
is preserved unchanged as a frozen artifact rather than edited.

This arm instead runs:

    harness process (this file)        -- orchestrates, measures nothing itself
      |-- worker subprocess            -- real DjinnServer, holds the GPU
      `-- client subprocess            -- CUDA_VISIBLE_DEVICES='', real client

and requests generation over the wire using the qualified contract
(`use_generate`, `generation_response`), so the reported token count is what the
worker actually produced rather than what was asked for.

Timing is taken in the CLIENT, around the wire call, because that is the latency
a user of the service experiences. The harness process adds pipe overhead and
must not be in the measured interval.

    python djinn_public_arm.py --model gpt2 --smoke      # verify plumbing
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from measurement_protocol import InferenceOutcome, MeasurementProtocol  # noqa: E402

SERVER_CODE = r'''
import asyncio, json, logging, os, time, torch
# Without this the worker emits only WARNING+ from the root logger, so its own
# account of registration -- including whether it decided to stream weights --
# is simply absent. That decision is the mechanism under test here, so it has to
# be on the record rather than inferred from device-memory readings.
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")
print("SERVER_INFO=" + json.dumps({
    "pid": os.getpid(), "cuda": torch.cuda.is_available(),
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "free_gib": round(torch.cuda.mem_get_info(0)[0]/1024**3, 2) if torch.cuda.is_available() else None,
}), flush=True)

async def sample_allocator():
    """Allocator time series: LIVE vs RESERVED, which diverge.

    Live allocated bytes and reserved bytes answer different questions. Reserved
    is what the caching allocator holds from the driver, so it is what actually
    exhausts the card; live is what tensors currently occupy. A per-call rise in
    reserved that outpaces live is segment growth, not a tensor leak, and only
    the reserved series can end a sustained-service claim.
    """
    if not torch.cuda.is_available():
        return
    i = 0
    while True:
        await asyncio.sleep(0.25)
        try:
            st = torch.cuda.memory_stats()
            # Host RSS of the WORKER, which is where weights live. The question
            # this answers: does the host-side source get freed for blocks that
            # are permanently resident on the device, or is the whole checkpoint
            # held regardless of residency? If RSS is flat in resident fraction,
            # it is held regardless, and the difference is recoverable.
            # Split RSS into anonymous vs file-backed. VmRSS alone cannot
            # distinguish memory the process DEMANDS from reclaimable page cache
            # it is merely billed for -- and that distinction is the whole
            # question when a loader mmaps a 56 GiB checkpoint. Reporting only
            # the aggregate produced a 2.25x "host memory disadvantage" that
            # inverts once the file-backed part is separated out. Same /proc
            # read; no extra cost.
            rss = hwm = anon = filebacked = shmem = -1
            try:
                for line in open("/proc/self/status"):
                    f = line.split()
                    if line.startswith("VmRSS:"):        rss = int(f[1]) * 1024
                    elif line.startswith("VmHWM:"):      hwm = int(f[1]) * 1024
                    elif line.startswith("RssAnon:"):    anon = int(f[1]) * 1024
                    elif line.startswith("RssFile:"):    filebacked = int(f[1]) * 1024
                    elif line.startswith("RssShmem:"):   shmem = int(f[1]) * 1024
            except Exception:
                pass
            print("MEMSTAT=" + json.dumps({
                "rss": rss, "rss_peak": hwm,
                "rss_anon": anon, "rss_file": filebacked, "rss_shmem": shmem,
                "i": i,
                "t": round(time.time(), 3),
                "alloc": torch.cuda.memory_allocated(),
                "reserved": torch.cuda.memory_reserved(),
                "max_alloc": torch.cuda.max_memory_allocated(),
                "max_reserved": torch.cuda.max_memory_reserved(),
                "segments": st.get("segment.all.current", -1),
                "inactive_split": st.get("inactive_split_bytes.all.current", -1),
                "num_alloc_retries": st.get("num_alloc_retries", -1),
            }), flush=True)
            i += 1
        except Exception:
            pass


async def observe_registered_models():
    """Report the dtype and placement the worker's tensors ACTUALLY carry.

    The client can only state what the checkpoint declares or what it requested;
    neither is an observation of the worker. Matched precision is a stated
    requirement of the comparison, so it has to be read off the worker's own
    tensors -- including the ring allocations, which is where a streamed model's
    weights really live.
    """
    from djinn.server.model_cache_v23 import get_model_cache_v23
    seen = set()
    def _observe_once(seen):
        # Keep registration, tensor and staging references within this poll.
        # Retaining them across sleep would keep retired backing alive after
        # the seen fingerprint makes later polls skip the model.
        try:
            cache = get_model_cache_v23()
            for fp in list(getattr(cache, "models", {}) or {}):
                if fp in seen:
                    continue
                model = cache.get_model(fp)
                if model is None:
                    continue
                obs = {
                    "fingerprint": fp[:8],
                    "param_dtypes": sorted({str(p.dtype) for p in model.parameters()}),
                    "param_devices": sorted({str(p.device) for p in model.parameters()}),
                }
                mgr_ = getattr(model, "_djinn_ring_streaming", None)
                if mgr_ is not None:
                    try:
                        reg = mgr_.ring_buffer.registrations[mgr_.model_id]
                        allocs = reg.layer_allocations.values()
                        obs["ring_alloc_dtypes"] = sorted(
                            {str(a.dtype) for a in allocs})
                        obs["ring_buffer_device"] = str(mgr_.ring_buffer.buffer.device)
                        obs["ring_resident_allocs"] = sum(
                            1 for a in allocs if getattr(a, "is_resident", False))
                        obs["ring_streamed_allocs"] = sum(
                            1 for a in allocs if not getattr(a, "is_resident", False))
                    except Exception as exc:
                        obs["ring_alloc_dtypes"] = "unavailable: %s" % type(exc).__name__
                print("WORKER_DTYPE=" + json.dumps(obs), flush=True)
                seen.add(fp)
        except Exception:
            pass

    while True:
        await asyncio.sleep(2)
        _observe_once(seen)


async def main():
    from djinn.server.server import DjinnServer, ServerConfig
    s = DjinnServer(ServerConfig(node_id="capacity-public-arm",
                                 control_port=int(os.environ["GENIE_CONTROL_PORT"]),
                                 data_port=int(os.environ["GENIE_DATA_PORT"])))
    await s.start()
    print("SERVER_READY", flush=True)
    asyncio.ensure_future(observe_registered_models())
    asyncio.ensure_future(sample_allocator())
    try:
        await asyncio.sleep(float(os.environ.get("HOLD_SECONDS", "7200")))
    finally:
        await s.stop()

asyncio.run(main())
'''

# The client is a persistent REPL over stdin/stdout: one JSON request per line,
# one JSON reply. Reloading the model per measurement would dominate the timing.
CLIENT_CODE = r'''
import asyncio, json, os, sys, time
import torch
assert not torch.cuda.is_available(), "client must be GPU-free"
sys.path.insert(0, os.environ["DJINN_REPO"])

from transformers import AutoModelForCausalLM, AutoTokenizer
import djinn
from djinn.core.enhanced_model_manager import get_model_manager

MODEL, REV = os.environ["DJINN_MODEL_ID"], os.environ.get("DJINN_MODEL_REVISION") or None
tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
GHOST = os.environ.get("DJINN_GHOST") == "1"

# GHOST mode exists because the eager path does not scale. Materialising the
# module on the client is only for fingerprinting and registration -- the worker
# owns the weights that execute -- but for OPT-30B that is 56 GB of client RAM
# on top of the worker's own copy, ~112 GB against 119 GB available. With
# intercept_huggingface the client builds a metadata-only ghost instead and
# never holds the weights at all.
init = djinn.init(server_address=os.environ["DJINN_SERVER_ADDRESS"],
                  auto_connect=True, intercept_huggingface=GHOST)
# Ghost interception refuses `torch_dtype`: the WORKER chooses precision, since
# the client never holds the weights. That is a real difference between the two
# modes and is recorded, not hidden -- arms must be compared at matched
# precision, so the effective dtype is reported below.
if GHOST:
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV)
else:
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV,
                                                 torch_dtype=torch.float16)
is_ghost = bool(getattr(model, "_is_ghost_model", False)
                or getattr(model, "_djinn_ghost_metadata", None))

from transformers import AutoConfig as _AC
_cfg = _AC.from_pretrained(MODEL, revision=REV)
# This is what the checkpoint DECLARES, or what this process REQUESTED. Neither
# is an observation of the dtype the worker's tensors actually carry, and the
# names say so: the worker reports its own observed dtypes separately (see
# WORKER_DTYPE in the worker log). Presenting a config reading as measured
# precision is exactly the kind of substitution these arms exist to avoid.
declared_dtype = ("checkpoint-declared: " + str(getattr(_cfg, "torch_dtype", "?"))
                  if GHOST else "client-requested: float16")

# The revision that identity actually resolves to -- not the one passed on the
# command line. These differed: the run was launched against a pinned commit and
# still fingerprinted as unresolved 'main' because the resolver made a network
# call that fails offline.
try:
    from djinn.core.fingerprint_policy import FingerprintPolicy as _FP
    resolved_revision = _FP()._get_hf_revision(MODEL, model)
except Exception as _exc:
    resolved_revision = "unknown (%s)" % type(_exc).__name__


def _param_count():
    """Ghost modules expose no materialised parameters; derive from config."""
    try:
        n = sum(p.numel() for p in model.parameters())
        if n:
            return n, "parameters"
    except Exception:
        pass
    from transformers import AutoConfig
    c = AutoConfig.from_pretrained(MODEL, revision=REV)
    h = getattr(c, "hidden_size", 0) or 0
    L = getattr(c, "num_hidden_layers", 0) or 0
    ffn = getattr(c, "ffn_dim", None) or getattr(c, "intermediate_size", 0) or 4 * h
    v = getattr(c, "vocab_size", 0) or 0
    return L * (4 * h * h + 2 * h * ffn) + v * h, "config-estimate"


params, params_source = _param_count()
rss_gib = 0.0
try:
    import resource
    rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
except Exception:
    pass
mgr = get_model_manager()
print("CLIENT_READY=" + json.dumps({"init": init.get("status"), "params": params,
                                    "params_source": params_source,
                                    "ghost": is_ghost,
                                    "declared_dtype": declared_dtype,
                                    "requested_revision": REV or "(none)",
                                    "resolved_revision": resolved_revision,
                                    "client_peak_rss_gib": round(rss_gib, 2)}),
      flush=True)


async def one(req):
    ids = torch.tensor([req["input_ids"]])
    if req.get("op") == "forward":
        # Forward-only: no generation, so the response carries LOGITS. Sequence
        # agreement alone is a coarse oracle -- greedy argmax hides any
        # disagreement that does not cross a decision boundary -- so the oracle
        # needs the pre-argmax values too.
        fh = {"use_generate": False, "session_id": req.get("session_id", "oracle"),
              "execution_phase": "llm_prefill"}
        t0f = time.perf_counter()
        outf = await mgr.execute_model(model, {"input_ids": ids}, hints=fh,
                                       return_metrics=True)
        el = (time.perf_counter() - t0f) * 1000.0
        try:
            await djinn.close_session_async(fh["session_id"])
        except Exception:
            pass
        resf, _m = outf if isinstance(outf, tuple) else (outf, {})
        # The forward-only payload arrives as the bare logits TENSOR: the server
        # reduces the model output to its principal field, so there is no dict
        # and no `.logits` attribute to reach through. Handle all three shapes.
        if torch.is_tensor(resf):
            logits = resf
        elif isinstance(resf, dict):
            logits = resf.get("logits")
        else:
            logits = getattr(resf, "logits", None)
        t = torch.as_tensor(logits) if logits is not None else None
        if t is None:
            shape = None
            try:
                shape = list(getattr(resf, "shape", []))
            except Exception:
                pass
            return {"error": "forward returned no logits (payload type=%s keys=%s "
                             "shape=%s)" % (
                        type(resf).__name__,
                        sorted(resf.keys())[:12] if isinstance(resf, dict) else None,
                        shape)}
        t = t.float().reshape(-1, t.shape[-1])
        return {"elapsed_ms": el,
                "logits_last": t[-1].tolist(),
                "logits_shape": list(torch.as_tensor(logits).shape),
                "argmax_last": int(t[-1].argmax())}
    hints = {"use_generate": True, "max_new_tokens": req["max_new_tokens"],
             "do_sample": False, "generation_response": True,
             "stop_on_eos": bool(req.get("stop_on_eos", False)),
             "pad_token_id": tok.eos_token_id,
             "session_id": req.get("session_id", "capacity"),
             "execution_phase": "llm_prefill"}
    t0 = time.perf_counter()
    out = await mgr.execute_model(model, {"input_ids": ids}, hints=hints,
                                  return_metrics=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Close the session AFTER the timed interval. Each call opens a new session
    # and the arm never closed it, so worker-side KV from earlier repetitions
    # stayed live: 4 calls created 4 sessions and released 2. Repetitions that
    # are supposed to be independent were sharing residency pressure, and the
    # close itself must not land inside the measured window.
    session_closed = None
    try:
        session_closed = bool(await djinn.close_session_async(hints["session_id"]))
    except Exception as exc:
        session_closed = "error: %s" % type(exc).__name__

    _res, metrics = out if isinstance(out, tuple) else (out, {})
    g = (metrics or {}).get("generation") or {}
    return {"elapsed_ms": elapsed_ms, "session_closed": session_closed,
            "generated_ids": g.get("generated_ids"),
            "generated_token_count": g.get("generated_token_count"),
            "requested": g.get("requested_new_tokens"),
            "stop_reason": g.get("stop_reason"),
            "pending_suffix": g.get("pending_suffix"),
            "cached_generated_tokens": g.get("cached_generated_tokens"),
            "contract_present": bool(g)}

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    if req.get("op") == "quit":
        break
    try:
        print("REPLY=" + json.dumps(asyncio.run(one(req))), flush=True)
    except Exception as exc:
        print("REPLY=" + json.dumps({"error": "%s: %s" % (type(exc).__name__, exc)}),
              flush=True)
'''


# Pessimistic floor for first-registration read+place throughput, in GiB/s.
# Not a measurement and never reported as one: it exists only to turn a model
# size into a client wait deadline, and an over-generous deadline only waits
# longer. The floor is set BELOW the slowest rate observed here -- a 7B
# registration on this machine took 174.1 s for 14.19 GiB, i.e. 0.081 GiB/s --
# because a deadline chosen at the observed rate leaves no margin and turns an
# ordinary slow read into a spurious failure, which is exactly how the first
# OPT-30B attempt died.
_MIN_LOAD_GIBPS = 0.05


class DjinnPublicPathArm(MeasurementProtocol):
    """Capacity arm that measures the served system, not a local model object."""

    def __init__(self, model_id: str, config, revision: Optional[str] = None,
                 control_port: int = 15990, data_port: int = 15991,
                 stop_on_eos: bool = False, ghost: bool = False,
                 log_dir: Optional[str] = None):
        super().__init__(model_id, config)
        # Subprocess logs are written here and KEPT. The worker's account of its
        # own registration -- in particular whether it decided to stream -- is
        # not reconstructable afterwards from the harness side.
        self.log_dir = Path(log_dir) if log_dir else (
            Path(__file__).resolve().parent / "run_logs" /
            f"{model_id.replace('/', '_')}_{time.strftime('%Y%m%d_%H%M%S')}")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.revision = revision
        self.control_port, self.data_port = control_port, data_port
        self.stop_on_eos = stop_on_eos
        self.ghost = ghost
        self.server = self.client = None
        self.server_info = self.client_info = None
        self._params = 0

    def _declared_size_gib(self) -> float:
        """Weight bytes implied by the config, before any weights are held."""
        from transformers import AutoConfig
        c = AutoConfig.from_pretrained(self.model_id, revision=self.revision)
        n = getattr(c, "num_parameters", None)
        if not n:
            h = getattr(c, "hidden_size", None) or getattr(c, "d_model", 0)
            l = getattr(c, "num_hidden_layers", None) or getattr(c, "n_layer", 0)
            v = getattr(c, "vocab_size", 0)
            n = 12 * l * h * h + v * h
        return n * 2 / 1024 ** 3

    # -- lifecycle ---------------------------------------------------------
    def load_model(self):
        env = dict(os.environ, GENIE_CONTROL_PORT=str(self.control_port),
                   GENIE_DATA_PORT=str(self.data_port), PYTHONPATH=str(REPO))
        t0 = time.perf_counter()
        # The worker's output goes to a FILE, not to a pipe this process stops
        # reading. A pipe holds ~64 KiB; once it fills, the next write in the
        # worker blocks forever and the worker stops making progress with no
        # error anywhere. The harness read the pipe only until SERVER_READY and
        # then abandoned it, so any worker that logged more than a buffer's worth
        # afterwards -- which a large registration does -- would hang. Keeping
        # the file also preserves the worker's own account of what it did, which
        # is where the streaming decision is recorded.
        self.worker_log = Path(self.log_dir) / "worker.log"
        self._worker_fh = open(self.worker_log, "w")
        self.server = subprocess.Popen(
            [sys.executable, "-c", SERVER_CODE], env=env, cwd=REPO, text=True,
            stdout=self._worker_fh, stderr=subprocess.STDOUT)
        deadline = time.perf_counter() + 180.0
        with open(self.worker_log) as fh:
            while True:
                line = fh.readline()
                if not line:
                    if self.server.poll() is not None:
                        raise RuntimeError(
                            f"worker exited with code {self.server.returncode} "
                            f"before becoming ready; see {self.worker_log}")
                    if time.perf_counter() > deadline:
                        raise RuntimeError(
                            f"worker never became ready; see {self.worker_log}")
                    time.sleep(0.05)
                    continue
                if line.startswith("SERVER_INFO="):
                    self.server_info = json.loads(line[len("SERVER_INFO="):])
                if "SERVER_READY" in line:
                    break

        # First registration makes the WORKER read the checkpoint from disk and
        # place it, so the client's registration deadline must cover that read.
        # The 120 s default is a 7B-scale number: OPT-30B is 55.8 GiB and cannot
        # be read in that window on any disk here, so the run died on the
        # deadline rather than on anything about the mechanism. Derived from the
        # model's own size at a deliberately pessimistic floor rather than fixed,
        # so it scales with the checkpoint instead of being tuned per model.
        # This bounds only how long the CLIENT waits; it is not in any measured
        # interval, and cold load is reported separately from warm calls.
        reg_timeout = max(120.0, self._declared_size_gib() / _MIN_LOAD_GIBPS)
        cenv = dict(env, CUDA_VISIBLE_DEVICES="", DJINN_REPO=str(REPO),
                    DJINN_MODEL_REGISTRATION_TIMEOUT_S=f"{reg_timeout:.0f}",
                    DJINN_MODEL_ID=self.model_id,
                    DJINN_MODEL_REVISION=self.revision or "",
                    DJINN_SERVER_ADDRESS=f"127.0.0.1:{self.data_port}",
                    DJINN_GHOST="1" if self.ghost else "0")
        self.client = subprocess.Popen(
            [sys.executable, "-u", "-c", CLIENT_CODE], env=cenv, cwd=REPO,
            text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            # stderr to a file for the same reason as the worker: it is never
            # read on the request path, so as a pipe it is a latent deadlock.
            stderr=open(Path(self.log_dir) / "client.log", "w"))
        while True:
            line = self.client.stdout.readline()
            if not line:
                # Surface the client's own error; an opaque "never became ready"
                # makes a startup failure undiagnosable.
                try:
                    self.client.stdin.close()
                except Exception:
                    pass
                err = ""
                try:
                    err = (Path(self.log_dir) / "client.log").read_text()
                except Exception:
                    pass
                tail = "\n".join(err.strip().splitlines()[-12:])
                raise RuntimeError("client never became ready:\n" + tail)
            if line.startswith("CLIENT_READY="):
                self.client_info = json.loads(line[len("CLIENT_READY="):])
                break
        self._params = self.client_info.get("params", 0)
        self.load_time_ms = (time.perf_counter() - t0) * 1000.0
        self.model_size_gb = self.get_model_size_gb()

    def worker_observations(self, wait_s: float = 8.0):
        """WORKER_DTYPE lines: what the worker's tensors actually carry.

        The observer polls on its own 2 s cycle, so a short run can read the log
        before it has reported -- which returned an empty list and silently
        dropped the only observation of the worker's real precision. Wait for at
        least one line rather than reporting nothing.
        """
        deadline = time.perf_counter() + wait_s
        while True:
            try:
                lines = [ln.split("WORKER_DTYPE=", 1)[1].strip()
                         for ln in Path(self.worker_log).read_text().splitlines()
                         if "WORKER_DTYPE=" in ln]
            except Exception:
                lines = []
            if lines or time.perf_counter() > deadline:
                return lines
            time.sleep(0.25)

    def get_model_size_gb(self) -> float:
        return self._params * 2 / 1024**3          # fp16

    def close(self):
        for p, name in ((self.client, "client"), (self.server, "worker")):
            if p is None:
                continue
            try:
                if name == "client" and p.poll() is None:
                    p.stdin.write('{"op":"quit"}\n'); p.stdin.flush()
                p.wait(timeout=20)
            except Exception:
                p.terminate()
                try:
                    p.wait(timeout=10)
                except Exception:
                    p.kill()
        fh = getattr(self, "_worker_fh", None)
        if fh is not None:
            try:
                fh.close()
            except Exception:
                pass

    # -- the measured call --------------------------------------------------
    def _request(self, req: dict) -> dict:
        """One line-protocol round trip to the client."""
        self.client.stdin.write(json.dumps(req) + "\n")
        self.client.stdin.flush()
        # readline(), NOT `for line in pipe`: file iteration uses a read-ahead
        # buffer and can block until that buffer fills, which hung this arm on a
        # larger model while the worker sat idle.
        while True:
            line = self.client.stdout.readline()
            if not line:
                raise RuntimeError("client closed before replying")
            if line.startswith("REPLY="):
                return json.loads(line[len("REPLY="):])

    def forward_logits(self, input_ids):
        """Forward-only call returning last-position logits, for the oracle.

        Greedy sequence agreement alone cannot see a disagreement that does not
        cross an argmax boundary, so correctness needs the pre-argmax values.
        """
        r = self._request({"op": "forward", "input_ids": list(input_ids),
                           "session_id": f"orc-{time.time_ns()}"})
        if "error" in r:
            raise RuntimeError("forward request failed: " + r["error"])
        return r

    def run_inference(self, max_new_tokens: int, min_new_tokens=None,
                      input_ids=None):
        """One wire round trip. Timing comes from the client, not this process."""
        ids = list(input_ids) if input_ids is not None else self._prompt_ids()
        req = {"input_ids": ids, "max_new_tokens": int(max_new_tokens),
               "stop_on_eos": self.stop_on_eos,
               "session_id": f"cap-{time.time_ns()}"}
        r = self._request(req)
        if "error" in r:
            raise RuntimeError("public-path request failed: " + r["error"])
        if not r.get("contract_present"):
            raise RuntimeError(
                "worker returned no generation contract; without it the actual "
                "token count is unknown and a rate cannot be computed")
        n = r.get("generated_token_count") or 0
        if min_new_tokens and n < min_new_tokens and r.get("stop_reason") != "eos":
            raise RuntimeError(
                f"arm produced {n} tokens for a pinned minimum of "
                f"{min_new_tokens} without reaching EOS; arms would not be "
                "doing matched work")
        return InferenceOutcome(
            elapsed_ms=r["elapsed_ms"], tokens_generated=n,
            output_ids=r.get("generated_ids"),
            stop_reason=r.get("stop_reason", "unknown"))

    def _prompt_ids(self):
        """Deterministic prompt of exactly config.prompt_tokens ids."""
        n = self.config.prompt_tokens
        base = [464, 3280, 284, 1204, 11, 262, 6881, 11, 290, 2279]
        return [(base[i % len(base)]) for i in range(n)]


GHOST_FLAG = False
SMOKE_CALLS = 1
# Prompt length must be matched across arms: a comparator that generates the
# same number of tokens from a different prompt length is not doing equal work.
PROMPT_TOKENS = 16


def smoke(model_id: str, revision: Optional[str], tokens: int) -> int:
    from measurement_protocol import ExperimentConfig
    cfg = ExperimentConfig()
    cfg.prompt_tokens, cfg.generated_tokens = PROMPT_TOKENS, tokens
    cfg.measurement_runs, cfg.warmup_runs = 1, 0
    arm = DjinnPublicPathArm(model_id, cfg, revision=revision, ghost=GHOST_FLAG)
    try:
        arm.load_model()
        print(f"  logs   : {arm.log_dir}")
        print(f"  worker : {arm.server_info}")
        print(f"  client : {arm.client_info}")
        src = (arm.client_info or {}).get("params_source", "?")
        print(f"  load   : {arm.load_time_ms:.0f} ms   size {arm.model_size_gb:.2f} GiB"
              f"  [{src}; fp16 assumed, not an exact inventory]")
        # The FIRST wire call carries model registration -- on OPT-30B that is
        # reading 55.8 GiB, partitioning it into blocks, copying the resident
        # part into the ring and installing hooks, which dominated the call at
        # roughly 295 s against 21 s of actual execution. Reporting that single
        # number as "the call" and dividing by tokens would describe a one-time
        # setup as a decode rate. Cold and warm are therefore issued and reported
        # separately, per section 8.1.
        outs = []
        for i in range(SMOKE_CALLS):
            o = arm.run_inference(max_new_tokens=tokens, min_new_tokens=None)
            outs.append(o)
            kind = "cold  " if i == 0 else f"warm {i}"
            # NOT "decode latency". Each call opens a session, processes the
            # prompt and then generates, so the interval contains prefill as
            # well as decode. Separating registration removed one confounder;
            # it did not isolate the decode loop. The quantity below is
            # completed-request latency divided by generated tokens, and it is
            # labelled as such so it cannot be quoted as a per-token decode cost.
            print(f"  {kind} : {o.elapsed_ms:.1f} ms, {o.tokens_generated} tokens "
                  f"(requested {tokens}), stop={o.stop_reason}"
                  + ("   [includes first registration]" if i == 0 else
                     f"   -> {o.elapsed_ms / max(o.tokens_generated, 1):.1f} ms per "
                     f"generated token (request incl. prefill)"))
        out = outs[0]
        for i, o in enumerate(outs[1:], 1):
            if o.output_ids != out.output_ids:
                print(f"  WARN   : call {i} returned different ids than the cold "
                      f"call; greedy decode on a fixed prompt must be stable")
        print(f"  ids    : {out.output_ids}")
        for line in arm.worker_observations():
            print(f"  worker*: {line}")
        print(f"  ids are a determinism check only -- NOT a correctness oracle; "
              f"a weight defect can preserve an easy continuation")
        ok = out.tokens_generated > 0 and out.output_ids
        print("\n  PUBLIC PATH OK" if ok else "\n  FAILED: no tokens returned")
        return 0 if ok else 1
    finally:
        arm.close()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--tokens", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--prompt-tokens", type=int, default=16,
                    help="prompt length; must match the comparator's --prompt-len")
    ap.add_argument("--calls", type=int, default=1,
                    help="sequential wire calls; the first carries registration")
    ap.add_argument("--ghost", action="store_true",
                    help="client holds metadata only; required for models whose "
                         "weights do not fit twice in host RAM")
    a = ap.parse_args()
    GHOST_FLAG = a.ghost
    SMOKE_CALLS = max(1, a.calls)
    PROMPT_TOKENS = max(1, a.prompt_tokens)
    raise SystemExit(smoke(a.model, a.revision, a.tokens) if a.smoke else 0)
