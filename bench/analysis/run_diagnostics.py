"""Per-run diagnostics: why steps failed and where GPU memory went (any runner).

Usage: python -m analysis.run_diagnostics RUN_DIR [RUN_DIR ...] [--weights-gb W] [--json out.json]

RUN_DIR holds results.jsonl (its run_end line) and, for Djinn, resource-report-final.json.
Reported per run:
- statuses of steps after the warm-up, liveness stalls, phase errors by code, IO_WAIT retries;
- link bytes (emulated link runs);
- GPU memory, used vs reserved: weights (--weights-gb, or the run's text cap), tenant state
  (allocated - weights), allocator cache that is reserved but not allocated, free; per tenant;
- persistent state (captures) resident vs parked, KV parked in the host pool.
These are diagnostics (evaluation-goal rule): attainment and goodput come from analysis.attainment.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

GIB = 1 << 30


def _lines(path):
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


def diagnose(run_dir, weights_gb=None):
    run_dir = Path(run_dir)
    rows = _lines(run_dir / "results.jsonl")
    head = next(r for r in rows if r.get("kind") == "run")
    end = next((r for r in rows if r.get("kind") == "run_end"), {})
    warm = head["start"] + float(head.get("trace_header", {}).get("warmup_s", 0.0))
    units = [r for r in rows if r.get("kind") in ("step", "turn")]
    after = [r for r in units if r.get("ready") is not None and r["ready"] >= warm]
    tenants = len(head.get("tenants", {})) or None
    out = {
        "run": run_dir.name, "system": head.get("system"), "tenants": tenants,
        "statuses_after_warmup": dict(Counter(r["status"] for r in after)),
        "stalls": end.get("stalls", []),
        "phase_error_counts": end.get("phase_error_counts"),
        "io_wait_retries": end.get("io_wait_retries"),
        "link": end.get("link"),
    }
    report_path = run_dir / "resource-report-final.json"
    worker_path = run_dir / "resource-report-worker.json"   # written by the worker (too large for the RPC at N=128)
    if worker_path.exists() and not ((json.loads(report_path.read_text()) or {}).get("pilot")
                                     if report_path.exists() else None):
        report_path = worker_path
    if report_path.exists():
        pilot = (json.loads(report_path.read_text()) or {}).get("pilot") or {}
        cfg = head.get("config", {})
        source = "given"
        if weights_gb is None:
            cap = (cfg.get("worker_env") or {}).get("GENIE_VMU_TEXT_CAP_GB") or cfg.get("text_cap_gb")
            weights_gb = float(cap) if cap else None
            source = "text cap (an upper bound on the weights: tenant state is a lower bound)"
        allocated, reserved = pilot.get("allocated"), pilot.get("reserved")
        mem = {"allocated_gib": _g(allocated), "reserved_gib": _g(reserved),
               "reserved_not_allocated_gib": _g(reserved - allocated) if None not in (allocated, reserved) else None,
               "device_free_gib": _g(pilot.get("device_free")), "weights_gib": weights_gb,
               "weights_source": source}
        if weights_gb is not None and allocated is not None:
            state = allocated - weights_gb * GIB
            mem["tenant_state_gib"] = _g(state)
            if tenants:
                mem["tenant_state_per_tenant_mib"] = round(state / tenants / (1 << 20), 1)
        out["gpu_memory"] = mem
        persistent = pilot.get("persistent_state")
        if isinstance(persistent, dict) and "resident_bytes" in persistent:
            out["persistent_state"] = {
                "resident_gib": _g(persistent["resident_bytes"]), "parked_gib": _g(persistent["parked_bytes"]),
                "resident_states": persistent.get("resident_states"), "parked_states": persistent.get("parked_states"),
                "host_capacity_gib": _g(persistent.get("host_capacity_bytes"))}
        if isinstance(persistent, dict) and "borrow_restores" in persistent:
            out["persistent_state"]["borrow_restores"] = persistent["borrow_restores"]
        out["memory_wait"] = pilot.get("memory_wait")
        pool = pilot.get("swap_pool") or {}
        if pool:
            out["kv_host_pool"] = {"parked_now_gib": round(pool.get("current_swapped_mb", 0) / 1024, 2),
                                   "parks": pool.get("swaps_performed"), "restores": pool.get("restores_performed"),
                                   "moved_gib": _g(pool.get("total_swapped_bytes"))}
            if pool.get("clean_retained"):
                out["kv_host_pool"].update({k: pool.get(k) for k in (
                    "clean_retained", "clean_parks", "clean_mismatches", "clean_evictions")})
    return out


def _g(x):
    return None if x is None else round(x / GIB, 2)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--weights-gb", type=float, default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    result = [diagnose(r, a.weights_gb) for r in a.runs]
    text = json.dumps(result, indent=1)
    if a.json:
        Path(a.json).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
