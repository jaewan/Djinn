"""BALLAST: hold GPU memory so that only the budget B stays free for the system under test.

Usage: ballast.py --budget-bytes B --ready-file F [--device cuda:0]
After creating its context it reads (free, total) from cudaMemGetInfo and
allocates (free - B) in 256 MiB chunks, so free memory left = B (its own
context and anything else already resident are accounted for). It writes
{"total","free_before","ballast_bytes","free_after","pid"} to F and sleeps
until killed. If free < B it writes an error and exits 2 (budget not
enforceable: the run must stop, not silently give more memory).
Run it as a plain (non-MPS) process; start it before the MPS daemon.
"""
import argparse
import json
import os
import signal
import time

CHUNK = 256 << 20


def plan(free, total, budget):
    """Bytes to hold so that `budget` stays free; None if impossible."""
    if free < budget:
        return None
    return free - budget


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--budget-bytes", type=int, required=True)
    p.add_argument("--ready-file", required=True)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    import torch
    dev = torch.device(a.device)
    torch.cuda.init()
    torch.empty(1, device=dev)  # create the context first: it is part of what the ballast holds
    free, total = torch.cuda.mem_get_info(dev)
    want = plan(free, total, a.budget_bytes)
    if want is None:
        with open(a.ready_file, "w") as f:
            json.dump({"error": "free < budget", "free_before": free, "total": total}, f)
        raise SystemExit(2)
    held, left = [], want
    while left > 0:
        n = min(CHUNK, left)
        held.append(torch.empty(n, dtype=torch.uint8, device=dev))
        left -= n
    torch.cuda.synchronize()
    free_after, _ = torch.cuda.mem_get_info(dev)
    with open(a.ready_file, "w") as f:
        json.dump({"total": total, "free_before": free, "ballast_bytes": want, "free_after": free_after,
                   "budget_bytes": a.budget_bytes, "pid": os.getpid()}, f)
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
