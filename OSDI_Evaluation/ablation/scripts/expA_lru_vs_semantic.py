#!/usr/bin/env python3
"""
Exp A — LRU-vs-Semantic ablation for Djinn multi-model switching.

GOAL
----
HONESTLY attribute Djinn's multi-model switching speedup between two distinct
mechanisms that are usually conflated:

  (1) CACHING  — keeping hot model weights resident in the GPU ring buffer
                 (an LRU residency policy). Pure caching; NO phase signals.
  (2) SEMANTIC SCHEDULING — using the agent's phase/idle signal to PROACTIVELY
                 swap the next-needed model into the ring buffer *during idle
                 time*, so the swap latency is hidden off the request's
                 critical path.

To separate them cleanly the harness runs THREE configs over the SAME workload
on the SAME infrastructure (fresh ring buffer + swap pool + coordinator each
time). All three exercise the real Djinn swap machinery
(WeightRingBuffer -> ModelWeightSwapPool -> ModelSwitchCoordinator, LRU policy,
zero-copy weight binding) — the *only* thing that changes is whether/when the
next model is made resident:

  cold        : reference. Residency disabled — the just-used model is evicted
                after every request, so every request pays a full restore on the
                critical path. Measures the swap cost with NO caching benefit.
  lru_off     : REQUIRED config #1. LRU residency ON, semantics OFF. Reactive:
                the model is made resident at request arrival (on the critical
                path). Hot models stay resident across requests (caching), but
                nothing is prefetched.
  semantic_on : REQUIRED config #2. Full Djinn. Same LRU residency PLUS the
                agent's next-model phase signal is used to prefetch the next
                model during the idle/think gap, overlapping the swap with idle
                so the critical path sees a resident model.

Attribution (per workload), read off the critical-path SWITCH latency:
    caching_gain    = cold(switch)   - lru_off(switch)        # what caching buys
    scheduling_gain = lru_off(switch) - semantic_on(switch)   # what semantics adds

WORKLOADS
---------
  zipf  : Zipfian popularity, requests back-to-back (~zero idle). One model is
          very hot. Expectation (report honestly): LRU caching captures almost
          all of the gain (hot model stays resident -> switch ~0); there is no
          idle window, so proactive swap adds ~nothing (scheduling_gain ~ 0).
  agent : Agent-style. Consecutive requests need DIFFERENT models (tool/skill
          switching) with a think/idle phase between turns. Expectation: LRU
          alone still pays the switch on the critical path every turn (forced
          switching, no idle exploited); proactive swap hides the switch behind
          think time (large scheduling_gain). This is where semantics earns its
          keep.

The point is to let the numbers fall where they may. If caching does the work,
this harness will say so.

DESIGN NOTE (why component-level, not the 5556 server)
------------------------------------------------------
The proactive-swap semantic path is a property of the model-switch coordinator,
not of the RPC transport. Driving through the server (roundtrip_smoke.py pattern)
exercises SRG/RPC/execution but does not expose a *toggle* for prefetch-vs-
reactive residency, which is exactly the variable this ablation must control.
So we drive the real components directly (same objects the server uses:
WeightRingBuffer, ModelWeightSwapPool, ModelSwitchCoordinator, ModelLRUPolicy)
and toggle only the semantic path. This mirrors the existing OSDI multi-model
harness (exp1_semantic_scheduler/scripts/run_multimodel_7b.py), whose load +
zero-copy inference path is reused verbatim.

SMALL/FAST ON AN A40
--------------------
Defaults to the GPT-2 family (distilgpt2 / gpt2 / gpt2-medium, ungated, fast to
load) with an auto buffer sized to ~1.15x the largest single model, giving
~1.3-1.4x oversubscription. That forces real GPU<->host swaps while keeping the
whole sweep to a couple of minutes. The mechanism under test is model-size
agnostic; small models just make it fast and deterministic. Point --models /
--buffer-gb at the 7B config to reproduce at scale.

USAGE
-----
  python3 OSDI_Evaluation/ablation/scripts/expA_lru_vs_semantic.py \
      --workload both --n 40 --seed 42 \
      --output OSDI_Evaluation/ablation/results/expA_lru_vs_semantic.json

  # scale up (needs HF access / weights cached):
  python3 .../expA_lru_vs_semantic.py --models meta-llama/Llama-2-7b-hf,mistralai/Mistral-7B-v0.1,microsoft/phi-2 \
      --buffer-gb 18 --max-new-tokens 32
"""

import argparse
import asyncio
import json
import logging
import math
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

# --- make the repo importable regardless of CWD -----------------------------
REPO_ROOT = Path(__file__).resolve().parents[3]  # scripts -> ablation -> OSDI_Evaluation -> Djinn
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from djinn.backend.runtime.ring_buffer import WeightRingBuffer  # noqa: E402
from djinn.backend.runtime.weight_hooks import RingBufferHookManager  # noqa: E402
from djinn.server.model_weight_swap_pool import get_model_swap_pool  # noqa: E402
from djinn.server.model_switch_coordinator import ModelSwitchCoordinator  # noqa: E402
from djinn.policies.model_lru import ModelLRUPolicy  # noqa: E402

logging.basicConfig(level=logging.WARNING, format="[%(asctime)s] %(levelname)s - %(message)s")
logger = logging.getLogger("expA")
logger.setLevel(logging.INFO)

# Default small/fast model set (name -> HF id). Ungated, quick to load on an A40.
DEFAULT_MODELS: Dict[str, str] = {
    "distilgpt2": "distilgpt2",
    "gpt2": "gpt2",
    "gpt2-medium": "gpt2-medium",
}

PROMPTS = [
    "Summarize the following in one sentence: the system swaps model weights.",
    "Write a short function that adds two numbers and explain it briefly.",
    "Explain what a ring buffer is and why zero-copy views matter.",
    "List three trade-offs between caching and prefetching for model serving.",
]

CONFIGS = ("cold", "lru_off", "semantic_on")


# ---------------------------------------------------------------------------
# Workload generation
# ---------------------------------------------------------------------------
def gen_zipf_trace(n: int, model_names: List[str], seed: int, s: float = 1.3) -> List[dict]:
    """Zipfian popularity, back-to-back arrivals (~zero idle).

    One model dominates (rank-1). Because arrivals are effectively back-to-back
    there is no idle window to hide a proactive swap, so this workload isolates
    what CACHING (LRU residency of the hot model) can do on its own.
    """
    rng = random.Random(seed)
    ranks = list(range(1, len(model_names) + 1))
    weights = [1.0 / (r ** s) for r in ranks]
    tot = sum(weights)
    weights = [w / tot for w in weights]
    trace = []
    for i in range(n):
        m = rng.choices(model_names, weights=weights, k=1)[0]
        trace.append({
            "req_id": i,
            "model": m,
            # ~zero idle: a hair of jitter so the loop still yields, but far
            # smaller than any swap -> proactive swap has no window to exploit.
            "think_time": rng.uniform(0.0, 0.02),
            "prompt": PROMPTS[i % len(PROMPTS)],
        })
    return trace


def gen_agent_trace(
    n: int,
    model_names: List[str],
    seed: int,
    think_min: float,
    think_max: float,
) -> List[dict]:
    """Agent-style: consecutive requests need DIFFERENT models, with a think/idle
    phase between turns.

    Models the reasoning-agent pattern where each step switches skill/tool (hence
    model), separated by a "think" gap during which the agent has already
    declared (via a phase signal) what it will need next. The forced switching
    means LRU-only pays a swap on the critical path every turn; the idle gap is
    what the semantic path can hide the swap behind.
    """
    rng = random.Random(seed)
    trace = []
    prev = None
    for i in range(n):
        # pick a model different from the previous turn -> guaranteed switch
        choices = [m for m in model_names if m != prev] or model_names
        m = rng.choice(choices)
        prev = m
        trace.append({
            "req_id": i,
            "model": m,
            "think_time": rng.uniform(think_min, think_max),
            "prompt": PROMPTS[i % len(PROMPTS)],
        })
    return trace


# ---------------------------------------------------------------------------
# Model loading (state dicts cached once; re-registered per config)
# ---------------------------------------------------------------------------
def load_all_models(model_map: Dict[str, str]) -> Dict[str, dict]:
    """Load each model to CPU once; keep the HF module, tokenizer, CPU state
    dict, and byte size. Reused across all configs so setup is fast and fair."""
    logger.info("=" * 78)
    logger.info("LOADING MODELS (CPU) — cached across configs")
    logger.info("=" * 78)
    models: Dict[str, dict] = {}
    for name, model_id in model_map.items():
        t0 = time.perf_counter()
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16, device_map="cpu", trust_remote_code=True
        )
        tok = AutoTokenizer.from_pretrained(model_id)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        state_dict = {k: v.cpu().contiguous() for k, v in model.state_dict().items()}
        size_bytes = sum(t.numel() * t.element_size() for t in state_dict.values())
        models[name] = {
            "model": model,
            "tokenizer": tok,
            "state_dict": state_dict,
            "size_bytes": size_bytes,
        }
        logger.info(f"  {name} ({model_id}): {size_bytes / 1024**3:.3f} GB, "
                    f"loaded in {time.perf_counter() - t0:.1f}s")
    return models


def setup_infra(models: Dict[str, dict], buffer_bytes: int):
    """Build a FRESH ring buffer + coordinator (shared swap-pool singleton,
    cleared) and register every model, evicting via the DIRECT path so restores
    work. Returns (ring_buffer, swap_pool, coordinator)."""
    ring_buffer = WeightRingBuffer(capacity_bytes=buffer_bytes, device="cuda:0")
    swap_pool = get_model_swap_pool(pool_size_gb=max(4.0, sum(m["size_bytes"] for m in models.values()) / 1024**3 * 2))
    swap_pool.clear()

    for name, info in models.items():
        size = info["size_bytes"]
        # Make room via the DIRECT eviction path (creates the pinned buffer the
        # coordinator's restore_model_direct needs).
        while not ring_buffer.can_fit_model(size) and ring_buffer.get_resident_models():
            victim = ring_buffer.get_resident_models()[0]
            swap_pool.evict_model_direct(victim, ring_buffer, 0)
            ring_buffer.evict_model(victim)
        ring_buffer.register_model(name, info["state_dict"])
        # Pre-allocate the pinned host buffer so evict/restore always use the
        # direct (bulk copy) path — no first-eviction allocation skew.
        swap_pool.preallocate_pinned_buffer(name, size)
        # Install ring-buffer hooks (zero-copy weight access), matching the OSDI
        # multi-model harness.
        RingBufferHookManager(model=info["model"], ring_buffer=ring_buffer,
                              model_id=name, streamer=None).install_hooks()

    policy = ModelLRUPolicy()
    coordinator = ModelSwitchCoordinator(ring_buffer, swap_pool, policy)
    return ring_buffer, swap_pool, coordinator


# ---------------------------------------------------------------------------
# Zero-copy inference (verbatim pattern from run_multimodel_7b.py)
# ---------------------------------------------------------------------------
def zero_copy_infer(info: dict, ring_buffer: WeightRingBuffer, model_name: str,
                    prompt: str, max_new_tokens: int) -> float:
    """Bind model params to ring-buffer views (zero-copy), generate, restore.
    Returns inference latency in ms. Assumes model is resident."""
    model = info["model"]
    tok = info["tokenizer"]
    inputs = tok(prompt, return_tensors="pt", max_length=256, truncation=True)
    input_ids = inputs["input_ids"].to("cuda")

    t0 = time.perf_counter()
    rb_weights = ring_buffer.get_model_weights_from_buffer(model_name)
    original = {}
    for pname, param in model.named_parameters():
        if pname in rb_weights:
            original[pname] = param.data
            param.data = rb_weights[pname]  # zero-copy: point at ring buffer
    for _, buf in model.named_buffers():
        if buf.device.type == "cpu":
            buf.data = buf.data.to("cuda")
    with torch.no_grad():
        model.generate(input_ids, max_new_tokens=max_new_tokens, do_sample=False,
                       pad_token_id=tok.pad_token_id)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000
    for pname, od in original.items():
        model.get_parameter(pname).data = od
    for _, buf in model.named_buffers():
        if buf.device.type == "cuda":
            buf.data = buf.data.to("cpu")
    return ms


async def evict_now(model_name: str, ring_buffer: WeightRingBuffer, swap_pool) -> None:
    """Force the just-used model out of the ring buffer (cold reference)."""
    if not ring_buffer.is_model_resident(model_name):
        return
    n = await asyncio.to_thread(swap_pool.evict_model_direct, model_name, ring_buffer, 0)
    if n > 0:
        ring_buffer.evict_model(model_name)


# ---------------------------------------------------------------------------
# Core driver — the ONE place the semantic path is toggled
# ---------------------------------------------------------------------------
async def run_config(
    config: str,
    trace: List[dict],
    models: Dict[str, dict],
    ring_buffer: WeightRingBuffer,
    swap_pool,
    coordinator: ModelSwitchCoordinator,
    max_new_tokens: int,
) -> dict:
    """Drive the whole trace under one config.

    Timeline per request i:
      arrival -> [semantic_on: await in-flight prefetch of model_i] ->
      ensure_model_resident(model_i) [critical path] -> zero-copy inference ->
      [cold: evict model_i] -> [semantic_on: launch prefetch of model_{i+1}] ->
      sleep(think_time_i)   # idle; overlaps the prefetch in semantic_on

    Only `semantic_on` prefetches during idle. `lru_off` is purely reactive.
    `cold` additionally evicts after each request (no caching).
    """
    assert config in CONFIGS, config
    semantics_on = (config == "semantic_on")
    cold = (config == "cold")

    results: List[dict] = []
    prefetch_task: Optional[asyncio.Task] = None
    makespan_start = time.perf_counter()

    for i, req in enumerate(trace):
        model_name = req["model"]
        arrival = time.perf_counter()

        # Did the model arrive already resident? (LRU cache hit, or prefetch hit)
        resident_at_arrival = ring_buffer.is_model_resident(model_name)

        # --- critical path: make the model resident ---
        sw0 = time.perf_counter()
        if semantics_on and prefetch_task is not None:
            # Charge only the *residual* (prefetch that didn't finish before
            # arrival) to the critical path — honest partial-overlap accounting.
            try:
                await prefetch_task
            except Exception as e:  # noqa: BLE001
                logger.warning(f"prefetch failed: {e}")
            prefetch_task = None
        ok = await coordinator.ensure_model_resident(model_name)
        switch_ms = (time.perf_counter() - sw0) * 1000.0

        if not ok:
            results.append({"req_id": req["req_id"], "model": model_name,
                            "success": False, "error": "ensure_model_resident failed"})
            continue

        infer_ms = zero_copy_infer(models[model_name], ring_buffer, model_name,
                                   req["prompt"], max_new_tokens)
        crit_ms = (time.perf_counter() - arrival) * 1000.0

        results.append({
            "req_id": req["req_id"],
            "model": model_name,
            "success": True,
            "resident_at_arrival": bool(resident_at_arrival),
            "switch_ms": switch_ms,        # critical-path swap cost (the key metric)
            "inference_ms": infer_ms,
            "critical_ms": crit_ms,        # switch + inference on the critical path
            "think_time": req["think_time"],
        })

        # cold reference: drop residency so the next access is a full restore
        if cold:
            await evict_now(model_name, ring_buffer, swap_pool)

        # semantic scheduling: use the next-model phase signal to prefetch during
        # the upcoming idle/think window (overlaps sleep below).
        if semantics_on and (i + 1) < len(trace):
            nxt = trace[i + 1]["model"]
            prefetch_task = asyncio.create_task(coordinator.ensure_model_resident(nxt))

        # idle / think phase
        think = req["think_time"]
        if think > 0:
            await asyncio.sleep(think)

    # drain any trailing prefetch
    if prefetch_task is not None:
        try:
            await prefetch_task
        except Exception:  # noqa: BLE001
            pass

    makespan_s = time.perf_counter() - makespan_start
    return summarize(config, results, makespan_s, coordinator)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def pct(xs: List[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    k = min(len(s) - 1, int(round((len(s) - 1) * p)))
    return s[k]


def summarize(config: str, results: List[dict], makespan_s: float,
              coordinator: ModelSwitchCoordinator) -> dict:
    ok = [r for r in results if r.get("success")]
    switch = [r["switch_ms"] for r in ok]
    infer = [r["inference_ms"] for r in ok]
    crit = [r["critical_ms"] for r in ok]
    resident_hits = sum(1 for r in ok if r["resident_at_arrival"])
    return {
        "config": config,
        "completed": len(ok),
        "failed": len(results) - len(ok),
        "makespan_s": makespan_s,
        # THE attribution metric: swap cost paid on the request's critical path.
        "switch_p50_ms": pct(switch, 0.50),
        "switch_p99_ms": pct(switch, 0.99),
        "switch_mean_ms": statistics.mean(switch) if switch else 0.0,
        "critical_p50_ms": pct(crit, 0.50),
        "critical_p99_ms": pct(crit, 0.99),
        # sanity: inference cost must be ~equal across configs (same models/tokens)
        "inference_mean_ms": statistics.mean(infer) if infer else 0.0,
        # residency at arrival = cache hit (lru_off) or prefetch hit (semantic_on)
        "resident_at_arrival_rate": resident_hits / len(ok) if ok else 0.0,
        "coordinator_stats": coordinator.get_stats(),
        "per_request": results,
    }


def attribution(workload: str, by_config: Dict[str, dict]) -> dict:
    """Decompose the switching speedup into caching vs semantic scheduling."""
    def g(cfg, key):
        return by_config[cfg][key] if cfg in by_config else None

    out = {"workload": workload}
    if "cold" in by_config and "lru_off" in by_config:
        out["caching_gain_switch_p50_ms"] = g("cold", "switch_p50_ms") - g("lru_off", "switch_p50_ms")
        out["caching_gain_makespan_s"] = g("cold", "makespan_s") - g("lru_off", "makespan_s")
    if "lru_off" in by_config and "semantic_on" in by_config:
        out["scheduling_gain_switch_p50_ms"] = g("lru_off", "switch_p50_ms") - g("semantic_on", "switch_p50_ms")
        out["scheduling_gain_makespan_s"] = g("lru_off", "makespan_s") - g("semantic_on", "makespan_s")
    return out


def print_table(workload: str, by_config: Dict[str, dict], attr: dict) -> None:
    print("\n" + "=" * 78)
    print(f"WORKLOAD: {workload}")
    print("=" * 78)
    hdr = f"{'config':<12}{'switch_p50':>12}{'switch_p99':>12}{'crit_p50':>11}{'infer_mean':>12}{'resident%':>11}{'makespan_s':>12}"
    print(hdr)
    print("-" * len(hdr))
    for cfg in CONFIGS:
        if cfg not in by_config:
            continue
        s = by_config[cfg]
        print(f"{cfg:<12}{s['switch_p50_ms']:>12.1f}{s['switch_p99_ms']:>12.1f}"
              f"{s['critical_p50_ms']:>11.1f}{s['inference_mean_ms']:>12.1f}"
              f"{s['resident_at_arrival_rate']*100:>10.0f}%{s['makespan_s']:>12.2f}")
    print("-" * len(hdr))
    if "caching_gain_switch_p50_ms" in attr:
        print(f"  caching_gain    (cold -> lru_off):     "
              f"switch_p50 {attr['caching_gain_switch_p50_ms']:+.1f} ms, "
              f"makespan {attr['caching_gain_makespan_s']:+.2f} s")
    if "scheduling_gain_switch_p50_ms" in attr:
        print(f"  scheduling_gain (lru_off -> semantic): "
              f"switch_p50 {attr['scheduling_gain_switch_p50_ms']:+.1f} ms, "
              f"makespan {attr['scheduling_gain_makespan_s']:+.2f} s")


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
async def run_workload(
    workload: str,
    trace: List[dict],
    models: Dict[str, dict],
    buffer_bytes: int,
    configs: List[str],
    max_new_tokens: int,
) -> Dict[str, dict]:
    by_config: Dict[str, dict] = {}
    for cfg in configs:
        logger.info(f"[{workload}] running config: {cfg}")
        # Fresh infra per config so residency state never leaks between configs.
        ring_buffer, swap_pool, coordinator = setup_infra(models, buffer_bytes)
        # brief warmup (JIT/cudnn) on the first model so timings are steady
        first = trace[0]["model"]
        await coordinator.ensure_model_resident(first)
        zero_copy_infer(models[first], ring_buffer, first, "warmup", max_new_tokens)
        summary = await run_config(cfg, trace, models, ring_buffer, swap_pool,
                                   coordinator, max_new_tokens)
        by_config[cfg] = summary
        # free GPU ring buffer before the next config
        del ring_buffer, coordinator
        torch.cuda.empty_cache()
    return by_config


def main():
    ap = argparse.ArgumentParser(description="Exp A: LRU-vs-semantic switching ablation")
    ap.add_argument("--workload", choices=["zipf", "agent", "both"], default="both")
    ap.add_argument("--configs", default=",".join(CONFIGS),
                    help="comma list from: cold,lru_off,semantic_on")
    ap.add_argument("--models", default=",".join(f"{k}={v}" for k, v in DEFAULT_MODELS.items()),
                    help="comma list; either 'name=hf_id' or bare 'hf_id'")
    ap.add_argument("--n", type=int, default=40, help="requests per workload")
    ap.add_argument("--buffer-gb", default="auto",
                    help="ring buffer GB, or 'auto' (1.15x largest model)")
    ap.add_argument("--max-new-tokens", type=int, default=16)
    ap.add_argument("--think-min", type=float, default=0.5, help="agent idle min (s)")
    ap.add_argument("--think-max", type=float, default=1.5, help="agent idle max (s)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", default=str(REPO_ROOT / "OSDI_Evaluation" / "ablation" /
                                            "results" / "expA_lru_vs_semantic.json"))
    ap.add_argument("--dump-traces", default=None, help="optional path to dump generated traces")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("Exp A requires CUDA (zero-copy ring-buffer binding runs on GPU).")

    # parse models
    model_map: Dict[str, str] = {}
    for tok in args.models.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "=" in tok:
            name, hf = tok.split("=", 1)
        else:
            name, hf = tok, tok
        model_map[name.strip()] = hf.strip()
    model_names = list(model_map.keys())
    if len(model_names) < 2:
        raise SystemExit("Need >= 2 models to exercise switching.")

    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    for c in configs:
        if c not in CONFIGS:
            raise SystemExit(f"unknown config '{c}'; choose from {CONFIGS}")

    models = load_all_models(model_map)

    # buffer sizing
    if str(args.buffer_gb).lower() == "auto":
        max_bytes = max(m["size_bytes"] for m in models.values())
        buffer_bytes = int(max_bytes * 1.15)
    else:
        buffer_bytes = int(float(args.buffer_gb) * 1024**3)
    total_bytes = sum(m["size_bytes"] for m in models.values())
    logger.info(f"Buffer: {buffer_bytes / 1024**3:.3f} GB | total models: "
                f"{total_bytes / 1024**3:.3f} GB | oversubscription: "
                f"{total_bytes / buffer_bytes:.2f}x")
    if buffer_bytes < max(m["size_bytes"] for m in models.values()):
        raise SystemExit("Buffer smaller than the largest model — no model can be resident.")

    workloads = ["zipf", "agent"] if args.workload == "both" else [args.workload]
    traces = {}
    for w in workloads:
        if w == "zipf":
            traces[w] = gen_zipf_trace(args.n, model_names, args.seed)
        else:
            traces[w] = gen_agent_trace(args.n, model_names, args.seed,
                                        args.think_min, args.think_max)
    if args.dump_traces:
        Path(args.dump_traces).parent.mkdir(parents=True, exist_ok=True)
        Path(args.dump_traces).write_text(json.dumps(traces, indent=2))

    report = {
        "meta": {
            "models": model_map,
            "n": args.n,
            "seed": args.seed,
            "buffer_gb": buffer_bytes / 1024**3,
            "oversubscription": total_bytes / buffer_bytes,
            "max_new_tokens": args.max_new_tokens,
            "think_range_s": [args.think_min, args.think_max],
            "configs": configs,
        },
        "workloads": {},
    }

    for w in workloads:
        by_config = asyncio.run(run_workload(w, traces[w], models, buffer_bytes,
                                             configs, args.max_new_tokens))
        attr = attribution(w, by_config)
        print_table(w, by_config, attr)
        report["workloads"][w] = {"by_config": by_config, "attribution": attr}

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"\nSaved results -> {out}")

    # one-line honest takeaway per workload
    print("\nHONEST ATTRIBUTION SUMMARY")
    for w in workloads:
        a = report["workloads"][w]["attribution"]
        cg = a.get("caching_gain_switch_p50_ms")
        sg = a.get("scheduling_gain_switch_p50_ms")
        print(f"  [{w}] caching_gain={cg if cg is None else round(cg,1)} ms  "
              f"scheduling_gain={sg if sg is None else round(sg,1)} ms  (switch p50)")


if __name__ == "__main__":
    main()
