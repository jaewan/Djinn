"""Composition baseline (compbase_20261130): vLLM + LMCache for agents, an NDIF-style hook service for
tensor tenants, both clients of one private MPS daemon on one GPU. Two weight copies.

Agents: vLLM's API is stateless, so every turn sends the full token history (initial context + all earlier
inputs and generated ids) as a token-id prompt to /v1/completions, streamed, greedy, exactly output_tokens
tokens (composition/README section 4). The GPU prefix cache serves the history while resident, LMCache's
host pool after eviction. 'first' is the arrival of the first streamed token at the client.
Tensor tenants: jobs to runners.composition.tensor_service (FIFO, stateless, no wire cost for values:
favourable to the baseline). 'end' is stamped when the client reads the service's reply.
Start order: MPS daemon, vLLM (it refuses to start unless its memory share is free), then the service.

Usage: python -m runners.composition.runner --trace T --out R [--kv-gib 8] [--gpu-util 0.55] [--host-pool-gib 8] [--no-mps]
"""
import argparse
import http.client
import json
import os
import queue
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from runners.base import ReplayRunner
from runners.platform.mps import MpsDaemon
from workload.models import MODELS
from workload.trace import turn_prompt

HERE = Path(__file__).resolve().parent
HARNESS = HERE.parents[1]
SERVE = HARNESS / "composition" / "serve_vllm_lmcache.sh"
GIB = 1 << 30


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def stream_completion(host, port, model, prompt_ids, n_out, on_tokens, timeout=600):
    """POST a streamed greedy completion of exactly n_out tokens; on_tokens(ids) per event that carries
    tokens. Returns the generated ids. Raises on HTTP errors or a short answer."""
    body = json.dumps({"model": model, "prompt": prompt_ids, "stream": True, "max_tokens": n_out,
                       "min_tokens": n_out, "ignore_eos": True, "temperature": 0, "return_token_ids": True})
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"vLLM HTTP {resp.status}: {resp.read(300)!r}")
        out = []
        for raw in resp:
            text = raw.decode().strip()
            if not text.startswith("data:"):
                continue
            data = text[5:].strip()
            if data == "[DONE]":
                break
            event = json.loads(data)
            if event.get("error"):
                raise RuntimeError(f"vLLM stream error: {str(event['error'])[:200]}")
            for choice in event.get("choices") or []:
                ids = choice.get("token_ids") or []
                if ids:
                    out.extend(int(t) for t in ids)
                    on_tokens(ids)
        if len(out) != n_out:
            raise RuntimeError(f"vLLM returned {len(out)} token ids, wanted {n_out}")
        return out
    finally:
        conn.close()


def _group_alive(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False


def _compute_apps():
    r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,name", "--format=csv,noheader"],
                       capture_output=True, text=True)
    return [x for x in r.stdout.splitlines() if x.strip() and "mps-server" not in x]


class CompositionRunner(ReplayRunner):
    system = "composition"

    # ---- lifecycle
    def setup(self):
        self.run_dir = Path(self.out_path).resolve().parent
        self.done = queue.Queue()
        self.history, self.jobs = {}, {}
        self.mps = self.vllm = self.service = None
        try:
            self._start()
        except BaseException:
            self.teardown()
            raise

    def _start(self):
        cfg = self.config
        names = sorted({t["model"] for t in self.tenants.values()})
        agent_models = sorted({t["model"] for t in self.tenants.values() if t["type"] == "agent"})
        tensor_models = sorted({t["model"] for t in self.tenants.values() if t["type"] == "tensor"})
        if len(agent_models) > 1:
            raise ValueError("one vLLM engine serves one model; lineage B needs one engine per agent model")
        env = dict(os.environ)
        if cfg.get("mps", True):
            self.mps = MpsDaemon(self.run_dir / "mps-log").__enter__()
            env.update(self.mps.env())
        self.port = free_port()
        if agent_models or cfg.get("always_vllm"):
            model = (agent_models or names)[0]
            self.vllm_model = "llama3-8b"   # --served-model-name in the serve script
            venv = dict(env, GPU_OK="1", PORT=str(self.port), MODEL=self.header["models"][model],
                        KV_BYTES=str(int(cfg.get("kv_gib", 8.0) * GIB)), GPU_UTIL=str(cfg.get("gpu_util", 0.55)),
                        HOST_POOL_GIB=str(cfg.get("host_pool_gib", 8)),
                        MAX_MODEL_LEN=str(MODELS[model]["max_ctx"]))
            self.vllm = subprocess.Popen(["bash", str(SERVE)], env=venv, start_new_session=True,
                                         stdout=(self.run_dir / "vllm.log").open("w"), stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 900
            while True:
                try:
                    conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2)
                    conn.request("GET", "/health")
                    if conn.getresponse().status == 200:
                        break
                except OSError:
                    pass
                if self.vllm.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("vLLM did not start (see vllm.log)")
                time.sleep(1.0)
        if tensor_models:
            models = {m: self.header["models"][m] for m in tensor_models}
            cmd = [sys.executable, "-m", "runners.composition.tensor_service", json.dumps(models)]
            if cfg.get("tiny"):
                cmd += ["--tiny", "--device", "cpu"]
            self.service = subprocess.Popen(cmd, cwd=HARNESS, env=env, stdin=subprocess.PIPE,
                                            stdout=subprocess.PIPE, text=True,
                                            stderr=(self.run_dir / "tensor-service.log").open("w"))
            line = self.service.stdout.readline().strip()
            if line != "ready":
                raise RuntimeError(f"tensor service failed to start: {line!r} (see tensor-service.log)")
            threading.Thread(target=self._service_reader, daemon=True).start()

    def teardown(self):
        if self.service is not None and self.service.poll() is None:
            try:
                self.service.stdin.close()
                self.service.wait(30)
            except Exception:  # noqa: BLE001
                self.service.kill()
        if self.vllm is not None:
            # The engine child can outlive the API server: always signal the whole group.
            for sig, wait in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
                try:
                    os.killpg(self.vllm.pid, sig)
                except ProcessLookupError:
                    break
                deadline = time.monotonic() + wait
                while time.monotonic() < deadline and _group_alive(self.vllm.pid):
                    self.vllm.poll()
                    time.sleep(0.5)
        if self.mps is not None:
            deadline = time.monotonic() + 30      # MPS must not be stopped under live clients
            while time.monotonic() < deadline and _compute_apps():
                time.sleep(1.0)
        if self.mps is not None:
            self.mps.stop()

    def run_config(self):
        c = self.config
        return {"vllm": "0.11.0", "lmcache": "0.3.9.post2", "mps": bool(c.get("mps", True)),
                "kv_gib": c.get("kv_gib", 8.0), "gpu_util": c.get("gpu_util", 0.55),
                "host_pool_gib": c.get("host_pool_gib", 8), "tensor_service": "ndif_style, FIFO, stateless",
                "first_token_timing": "client-side, streamed", "weight_copies": 2}

    def gpu_name(self):
        return "vLLM + tensor service (cuda:0)"

    # ---- replay interface
    def on_ready(self, unit):
        if unit.kind == "turn":
            threading.Thread(target=self._turn, args=(unit,), daemon=True).start()
        else:
            self.jobs[(unit.tid, unit.index)] = unit
            try:
                self.service.stdin.write(json.dumps({"id": [unit.tid, unit.index], "tenant": unit.tenant,
                                                     "line": unit.line}) + "\n")
                self.service.stdin.flush()
            except (BrokenPipeError, OSError, AttributeError) as e:
                self.done.put((unit, "error", self.clock(), {"detail": f"tensor service gone: {e!r}"[:200]}))

    def poll(self, deadline):
        while True:
            wait = deadline - self.clock()
            try:
                unit, status, end, kw = self.done.get(timeout=max(0.0, min(wait, 0.05)))
            except queue.Empty:
                if self.clock() >= deadline:
                    return
                continue
            self.complete(unit, status, end, **kw)
            if self.done.empty():
                return   # back to the replay loop: the completion may have made a unit ready before `deadline`

    # ---- client work (worker threads; results go through self.done)
    def _turn(self, unit):
        tid, line, ten = unit.tid, unit.line, unit.tenant
        vocab = MODELS[ten["model"]]["vocab"]
        try:
            ids = turn_prompt(self.history.get(tid), ten, line, unit.index, vocab)

            def on_tokens(tokens):
                if unit.first is None:
                    unit.first = self.clock()
                unit.tokens_out += len(tokens)

            out = stream_completion("127.0.0.1", self.port, self.vllm_model, ids, line["output_tokens"], on_tokens)
            end = self.clock()
            self.history[tid] = ids + out
            self.done.put((unit, "ok", end, {"first": unit.first, "tokens_out": len(out)}))
        except Exception as e:  # noqa: BLE001 - every failure is a recorded miss
            text = repr(e)
            status = "oom" if "out of memory" in text.lower() else "error"
            self.done.put((unit, status, self.clock(), {"detail": text[:300]}))

    def _service_reader(self):
        for raw in self.service.stdout:
            if not raw.strip():
                continue
            reply = json.loads(raw)
            unit = self.jobs.pop(tuple(reply["id"]), None)
            if unit is not None:
                # Stamped here, at the client, as Djinn's steps are (not the service's own end time).
                self.done.put((unit, reply["status"], self.clock(), {"detail": reply.get("detail", "")}))
        for unit in list(self.jobs.values()):  # service died: its in-flight jobs are errors, not dropped
            self.done.put((unit, "error", self.clock(), {"detail": "tensor service exited"}))
        self.jobs.clear()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kv-gib", type=float, default=8.0)
    ap.add_argument("--gpu-util", type=float, default=0.55)
    ap.add_argument("--host-pool-gib", type=int, default=8)
    ap.add_argument("--no-mps", action="store_true")
    ap.add_argument("--duration", type=float, default=None)
    a = ap.parse_args(argv)
    cfg = {"kv_gib": a.kv_gib, "gpu_util": a.gpu_util, "host_pool_gib": a.host_pool_gib, "mps": not a.no_mps}
    if a.duration:
        cfg["duration_s"] = a.duration
    CompositionRunner(a.trace, a.out, cfg).run()


if __name__ == "__main__":
    main()
