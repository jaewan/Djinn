"""One tenant's worker process (launched by orchestrator.py; one per tenant).

Lifecycle: [uvm: install the managed allocator] -> [cap: memory fraction] ->
load model -> warm up -> empty cache -> [ckpt: register with the swapper] ->
write READY file -> block on stdin for the run line {"t0":..., "stop":...}
(the barrier) -> serve this tenant's units closed-loop -> exit.

Every unit writes '_begin' (with its ready time) before it runs and its SPEC
result line after, to a per-tenant part file (fsynced per line), so the
orchestrator can account for units in flight when the worker crashes or
hangs. Time is time.monotonic() (CLOCK_MONOTONIC, shared by all processes).
"""
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trace_io import (JsonlWriter, clamp_ids, context_ids, load_trace, patch_value,  # noqa: E402
                      stateful_prefix, unit_ids, unit_index, unit_pause, unit_record)


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--trace", required=True)
    p.add_argument("--tenant", required=True)
    p.add_argument("--system", required=True)
    p.add_argument("--part", required=True, help="per-tenant part file (JSON lines)")
    p.add_argument("--ready-file", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="float16")
    p.add_argument("--model-path", default=None, help="override the trace header's path (tests)")
    p.add_argument("--mem-fraction", type=float, default=None, help="torch per-process memory fraction cap")
    p.add_argument("--uvm-so", default=None, help="managed-memory allocator shim (mode uvm)")
    p.add_argument("--swap-sock", default=None, help="swapper socket (mode ckpt)")
    p.add_argument("--capture-rows", default="all", choices=["all", "last"])
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--fake-ckpt-dir", default=None, help="tests: state-fake tool's per-pid state files")
    p.add_argument("--fake-footprint", type=int, default=None, help="tests: bytes reported when not on CUDA")
    p.add_argument("--fault", default=None, help="tests: crash@IDX | oom@IDX | hang@IDX | error@IDX | loadfail")
    return p.parse_args()


class Mem:
    """GPU memory as this process sees it (torch reserved, or the UVM shim's counters)."""

    def __init__(self, a, torch):
        self.torch, self.a = torch, a
        self.cuda = a.device.startswith("cuda")
        self.shim = None
        if a.uvm_so:
            import ctypes
            self.shim = ctypes.CDLL(a.uvm_so)
            self.shim.uvm_shim_bytes_in_use.restype = ctypes.c_size_t
            self.shim.uvm_shim_peak_bytes.restype = ctypes.c_size_t
        self.fake_peak = 0

    def empty_cache(self):
        if self.cuda and not self.shim:
            self.torch.cuda.synchronize()
            self.torch.cuda.empty_cache()

    def reset_peak(self):
        if self.shim:
            self.shim.uvm_shim_reset_peak()
        elif self.cuda:
            self.torch.cuda.reset_peak_memory_stats()

    def now(self):
        if self.shim:
            return int(self.shim.uvm_shim_bytes_in_use())
        if self.cuda:
            return int(self.torch.cuda.memory_reserved())
        return int(self.a.fake_footprint or 0)

    def peak(self):
        if self.shim:
            return int(self.shim.uvm_shim_peak_bytes())
        if self.cuda:
            return int(self.torch.cuda.max_memory_reserved())
        return int((self.a.fake_footprint or 0) * 1.25)


def fault_at(a, idx):
    if a.fault and "@" in a.fault:
        kind, at = a.fault.split("@")
        if int(at) == idx:
            return kind
    return None


def main():
    a = parse()
    part = JsonlWriter(a.part)
    header, tenants, units = load_trace(a.trace)
    tenant = tenants[a.tenant]
    my_units = units[a.tenant]
    try:
        cores = sorted(os.sched_getaffinity(0))
    except AttributeError:  # pragma: no cover
        cores = []

    # --- allocator / caps must precede any CUDA allocation ------------------
    import torch
    torch.set_num_threads(max(1, len(cores)))
    if a.uvm_so:
        alloc = torch.cuda.memory.CUDAPluggableAllocator(a.uvm_so, "uvm_alloc", "uvm_free")
        torch.cuda.memory.change_current_allocator(alloc)
    if a.mem_fraction is not None and a.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(a.mem_fraction, 0)
    from model_exec import AgentSession, TensorSession, is_oom, load_model
    mem = Mem(a, torch)
    dtype = getattr(torch, a.dtype)
    path = a.model_path or header["models"][tenant["model"]]

    # --- load + warm up ------------------------------------------------------
    t_load = time.monotonic()
    try:
        if a.fault == "loadfail":
            raise RuntimeError("injected load failure")
        model = load_model(path, a.device, dtype)
        vocab = model.config.vocab_size
        if a.warmup:
            AgentSession(model, a.device).turn(list(range(3, 35)), 4)
            TensorSession(model, a.device).step(list(range(3, 35)), 0)
        mem.empty_cache()
    except BaseException as exc:
        part.write({"kind": "_fatal", "phase": "load", "status": "oom" if is_oom(exc) else "error",
                    "detail": f"load: {exc!r}"[:500], "t": time.monotonic()})
        traceback.print_exc()
        sys.exit(3)
    footprint = mem.now()
    swap = None
    if a.swap_sock:
        from swapper import SwapClient
        swap = SwapClient(a.swap_sock)
        swap.register(a.tenant, os.getpid(), footprint)
    Path(a.ready_file).write_text(json.dumps({"pid": os.getpid(), "footprint": footprint,
                                              "load_s": round(time.monotonic() - t_load, 3),
                                              "cores": cores, "path": path}))

    # --- barrier -------------------------------------------------------------
    line = sys.stdin.readline()
    if not line:
        sys.exit(0)  # orchestrator aborted before the start
    run = json.loads(line)
    t0, stop = run["t0"], run["stop"]

    agent = AgentSession(model, a.device) if tenant["type"] == "agent" else None
    tens = TensorSession(model, a.device, a.capture_rows) if tenant["type"] != "agent" else None
    prev_done = None
    for i, u in enumerate(my_units):
        ready = t0 + float(tenant.get("start_s", 0.0)) if prev_done is None else prev_done + unit_pause(u)
        if ready > stop:
            break
        delay = ready - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        idx = unit_index(u)
        part.write({"kind": "_begin", "unit": u["kind"], "idx": idx, "ready": ready})
        diag = {}
        fatal = False
        rec = None
        if swap is not None:
            r = swap.acquire(a.tenant)
            diag["swap_wait_s"] = r.get("wait_s")
            diag["resumed"] = r.get("resumed")
            if not r["ok"]:
                rec = unit_record(a.system, a.tenant, u, ready, status=r["status"],
                                  detail=r.get("detail", ""), diag=diag)
                fatal = r["status"] == "error"  # resume failed: process state undefined
        if rec is None and a.fake_ckpt_dir:
            st = Path(a.fake_ckpt_dir) / str(os.getpid())
            if st.exists() and st.read_text() != "running":
                rec = unit_record(a.system, a.tenant, u, ready, status="error",
                                  detail="computed while suspended (swapper protocol bug)", diag=diag)
        if rec is None:
            mem.reset_peak()
            fault = fault_at(a, idx)
            try:
                if fault == "crash":
                    os._exit(9)
                if fault == "hang":
                    time.sleep(1e9)
                if fault == "oom":
                    raise torch.OutOfMemoryError("injected: CUDA out of memory")
                if fault == "error":
                    raise ValueError("injected error")
                if agent is not None:
                    ids = context_ids(tenant, vocab) if i == 0 and tenant.get("context_tokens") else []
                    ids = clamp_ids(ids + unit_ids(tenant, u, vocab), vocab)
                    first, end, k = agent.turn(ids, int(u["output_tokens"]))
                    diag["ctx_len"] = agent.length()
                    rec = unit_record(a.system, a.tenant, u, ready, first, end, k, "ok", diag=diag)
                else:
                    pre = stateful_prefix(tenant, u, vocab)
                    pre = clamp_ids(pre, vocab) if pre else None
                    new = clamp_ids(unit_ids(tenant, u, vocab), vocab)
                    patch = (patch_value(tenant, idx, len(new), model.config.hidden_size)
                             if u.get("capture") == "patch" else None)  # client value (inside latency)
                    out = tens.step(new, int(u["hook_layer"]), pre, patch)
                    diag["captured" if patch is None else "logits"] = list(out.shape)
                    rec = unit_record(a.system, a.tenant, u, ready, end=time.monotonic(), status="ok", diag=diag)
            except Exception as exc:
                status = "oom" if is_oom(exc) else "error"
                # A non-OOM CUDA error usually poisons the context (e.g. an MPS client fault).
                fatal = status == "error" and ("CUDA" in str(exc) or "cuda" in type(exc).__name__.lower()
                                               or "AcceleratorError" in type(exc).__name__)
                rec = unit_record(a.system, a.tenant, u, ready, end=None, status=status,
                                  detail=f"{exc!r}"[:500], diag=diag)
                if status == "oom":
                    mem.empty_cache()
            diag["mem_reserved"] = mem.now()
            diag["mem_peak"] = mem.peak()
        done = rec.get("end") or time.monotonic()
        part.write(rec)
        prev_done = done
        if fatal:
            part.write({"kind": "_fatal", "phase": "run", "status": "error", "detail": rec["detail"],
                        "t": prev_done})
            sys.exit(4)
        if swap is not None and rec["status"] != "refused":
            mem.empty_cache()
            swap.release(a.tenant, mem.now(), diag.get("mem_peak", mem.now()))
    part.write({"kind": "_done", "t": time.monotonic()})


if __name__ == "__main__":
    main()
