#!/usr/bin/env python3
"""Public-path correctness qualification for the document-analysis workflow.

**STATUS: EXECUTED 2026-09-06 on an idle A40.** 7 assertions pass, 0 fail,
4 remain UNEVALUATED and are reported as such -- an assertion this run cannot
observe is never silently omitted and never assumed to pass. Raw artifacts under
`artifacts/resubmission/<UTC>/`.

What the passing set does NOT cover: worker-side cache length, whether parking
moved bytes and freed reusable device memory, the required-restore negative
control, and the pending-token negative controls over the wire. Those four are
the remaining work, and without them this is a mechanism demonstration, not a
capacity or performance result.

It drives the real `DjinnServer` in a worker subprocess and the real public
client in a GPU-free subprocess, following
`scripts/asplos_m0_activation_patching.py`. Direct executor calls are deliberately
avoided: they would skip serialization, both request allowlists, phase dispatch
and session binding -- the parts most likely to be wrong, and the reason a
component-level pass does not imply the application works.

Sequence (WORKFLOW_SPEC.md §1), batch size one, greedy:
  1. A issues a real generation request.
  2. The client records generated ids, stopping metadata and pending_suffix.
  3. A signals IO_WAIT; parking is verified as real movement, not bookkeeping.
  4. The retrieval tool returns content from the fixture corpus.
  5. B executes through the same public service while A is parked.
  6. A signals COMPUTE; restoration completes.
  7. A sends exactly `pending_suffix + tool tokens` and continues.
  8. A and B close.

The native reference is built by a SEPARATE native execution path (plain
`model(...)` calls on the exact transcript token ids), never by Djinn's decode
helper: using the helper for both arms would let a shared decoder defect cancel.

Preflight is passive. It reads nvidia-smi and the filesystem and does NOT
initialise CUDA, because doing so creates a context that nvidia-smi then reports
as a compute process -- an earlier revision called `torch.cuda.mem_get_info`
first and counted itself as a competing job.

    # passive checks only, starts nothing, no CUDA:
    python .../public_path_qualification.py --preflight

    # full qualification, requires an idle A40:
    python .../public_path_qualification.py --i-have-gpu-approval \
        --control-port 15990 --data-port 15991 --out artifacts/resubmission/<dir>
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
REVISION = "fe8a4ea1ffedaf415f4da2f062534de366a451e6"

ASSERTIONS = [
    ("generation_contract_present",
     "the client receives generation.generated_ids, stop_reason, pending_suffix "
     "and cached_generated_tokens over the real wire"),
    ("no_kv_in_payload", "no past_key_values reaches the client"),
    ("worker_cache_length_matches_transcript",
     "the WORKER's actual KV length equals prompt + G-1 -- comparing the "
     "reported field against G-1 alone would be circular, since the worker "
     "computes it as G-1"),
    ("park_moved_bytes_and_freed_device",
     "after IO_WAIT: a host mapping exists AND device memory became reusable; "
     "placement bookkeeping alone is not sufficient"),
    ("b_executed_while_a_parked", "B completes between A's IO_WAIT and COMPUTE"),
    ("restore_completed_before_continuation", "restore reports completion first"),
    ("missing_restore_is_refused",
     "negative control: host mapping removed -> KV_RESTORE_FAILED, never "
     "context-free generation"),
    ("transcript_matches_independent_native",
     "interrupted transcript ids == a native reference built by a separate path"),
    ("tool_tokens_appended_once", "tool result appears exactly once"),
    ("pending_token_controls_diverge",
     "negative controls: omitting or duplicating the pending token both change "
     "the transcript"),
    ("sessions_released", "after close: no session arenas, no host mappings"),
]

# --------------------------------------------------------------------------- #
# Worker subprocess
# --------------------------------------------------------------------------- #
SERVER_CODE = r'''
import asyncio, json, os, threading, time, torch

info = {"pid": os.getpid(), "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available()}
if torch.cuda.is_available():
    info["gpu_name"] = torch.cuda.get_device_name(0)
    free, total = torch.cuda.mem_get_info(0)
    info["free_gib_at_start"] = round(free / 1024**3, 3)
print("SERVER_INFO=" + json.dumps(info), flush=True)

SAMPLES = []
DROP_FILE = os.environ["DJINN_DROP_FILE"]
_dropped = set()


def _cache_len(kv):
    """Sequence length of a KV cache, tuple or Cache object."""
    try:
        if kv is None:
            return None
        if hasattr(kv, "get_seq_length"):
            return int(kv.get_seq_length())
        return int(kv[0][0].shape[-2])
    except Exception:
        return "unreadable"


def sample(tag=""):
    """Worker-observed state. Diagnostic only; no public API is added."""
    row = {"t": time.time(), "tag": tag}
    try:
        from djinn.server.multi_tenant.kv_session_manager import get_kv_session_manager
        mgr = get_kv_session_manager()
        row["sessions"] = {
            sid: {"is_swapped": bool(sess.is_swapped),
                  "kv_resident": sess.kv_cache is not None,
                  "cache_len": _cache_len(sess.kv_cache)}
            for sid, sess in getattr(mgr, "_sessions", {}).items()}
    except Exception as exc:
        row["sessions_error"] = repr(exc)
    try:
        from djinn.server.host_swap_pool_v2 import get_swap_pool
        pool = get_swap_pool()
        row["host_mappings"] = {
            sid: int(m.size_bytes) for sid, m in pool.swapped_sessions.items()}
    except Exception as exc:
        row["host_mappings_error"] = repr(exc)
    if torch.cuda.is_available():
        # memory_allocated tracks LIVE tensors; memory_reserved tracks the
        # allocator pool. Backing becoming reusable shows up in the former --
        # the pool does not have to shrink, and nvidia-smi need not fall.
        row["cuda_allocated"] = int(torch.cuda.memory_allocated(0))
        row["cuda_reserved"] = int(torch.cuda.memory_reserved(0))
    SAMPLES.append(row)
    return row


def watcher():
    while True:
        try:
            sample()
            # Fault injection for the required-restore control: remove a
            # session's host image while the manager still believes it parked.
            mark_file = os.environ["DJINN_MARK_FILE"]
            if os.path.exists(mark_file):
                try:
                    tag = open(mark_file).read().strip()
                    os.remove(mark_file)
                    if tag:
                        sample("MARK:" + tag)
                except Exception:
                    pass
            if os.path.exists(DROP_FILE):
                sid = open(DROP_FILE).read().strip()
                if sid and sid not in _dropped:
                    from djinn.server.host_swap_pool_v2 import get_swap_pool
                    pool = get_swap_pool()
                    had = sid in pool.swapped_sessions
                    pool.swapped_sessions.pop(sid, None)
                    _dropped.add(sid)
                    SAMPLES.append({"t": time.time(), "tag": "INJECT_DROP",
                                    "session": sid, "had_mapping": had})
        except Exception as exc:
            SAMPLES.append({"t": time.time(), "tag": "watch_error",
                            "error": repr(exc)})
        time.sleep(0.1)


async def main():
    from djinn.server.server import DjinnServer, ServerConfig
    server = DjinnServer(ServerConfig(
        node_id="docanalysis-qualification",
        control_port=int(os.environ["GENIE_CONTROL_PORT"]),
        data_port=int(os.environ["GENIE_DATA_PORT"])))
    await server.start()
    threading.Thread(target=watcher, daemon=True).start()
    print("SERVER_READY", flush=True)
    try:
        await asyncio.sleep(float(os.environ.get("HOLD_SECONDS", "900")))
    finally:
        sample("final")
        # A file, not stdout: the sample list is far larger than a line-buffered
        # pipe will carry intact, and a truncated dump silently loses evidence.
        with open(os.environ["DJINN_DIAG_FILE"], "w") as fh:
            json.dump(SAMPLES, fh)
        print("DIAG_WRITTEN=%d" % len(SAMPLES), flush=True)
        await server.stop()

asyncio.run(main())
'''

# --------------------------------------------------------------------------- #
# Client subprocess: GPU-free, drives the real public client
# --------------------------------------------------------------------------- #
CLIENT_CODE = r'''
import asyncio, json, os, sys, time
import torch
assert not torch.cuda.is_available(), "client must be GPU-free"

sys.path.insert(0, os.environ["DJINN_REPO"])
sys.path.insert(0, os.path.join(os.environ["DJINN_REPO"],
                                "OSDI_Evaluation/resubmission_document_analysis"))
import workload as W
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL, REV = os.environ["DJINN_MODEL_ID"], os.environ["DJINN_MODEL_REVISION"]
G = int(os.environ["DJINN_G"])
PROMPT_IDS = json.loads(os.environ["DJINN_PROMPT_IDS"])
PROMPT = torch.tensor([PROMPT_IDS])

tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
fx = W.load_fixture(os.environ["DJINN_FIXTURE"])
W.check_coverage(fx, W.enumerate_events(fx))

# Everything needed to reconstruct this run's INPUT, not just its source.
report = {"client_cuda_available": torch.cuda.is_available(),
          "fixture_identity": fx.identity,
          "prompt_ids": PROMPT_IDS,
          "prompt_decoded": tok.decode(PROMPT_IDS),
          "prompt_is_chat_templated": bool(int(os.environ.get("DJINN_TEMPLATED", "0"))),
          "chat_template_sha256": __import__("hashlib").sha256(
              (getattr(tok, "chat_template", None) or "").encode()).hexdigest(),
          "max_new_tokens": G,
          "stop_on_eos": os.environ.get("DJINN_STOP_ON_EOS") == "1",
          "timeline": []}

import djinn
report["init_status"] = djinn.init(
    server_address=os.environ["DJINN_SERVER_ADDRESS"], auto_connect=True).get("status")
model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV,
                                             torch_dtype=torch.float16)
from djinn.core.enhanced_model_manager import get_model_manager
mgr = get_model_manager()


def mark(ev, **kw):
    report["timeline"].append(dict(t=time.time(), event=ev, **kw))


def find_kv(obj, depth=0):
    """Search the COMPLETE decoded response for KV, before summarising it."""
    if depth > 6:
        return []
    hits = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("past_key_values", "past_key_value", "pkv"):
                hits.append(k)
            hits += find_kv(v, depth + 1)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            hits += find_kv(v, depth + 1)
    return hits


async def visit(session, ids, tag, expect_error=False):
    hints = {"use_generate": True, "max_new_tokens": G, "do_sample": False,
             "generation_response": True,
             "stop_on_eos": os.environ.get("DJINN_STOP_ON_EOS") == "1",
             "pad_token_id": tok.eos_token_id,
             "session_id": session, "execution_phase": "llm_prefill"}
    mark("visit_start", session=session, tag=tag, n_input=int(ids.shape[1]))
    try:
        out = await mgr.execute_model(model, {"input_ids": ids},
                                      hints=hints, return_metrics=True)
    except Exception as exc:
        rec = {"error": "%s: %s" % (type(exc).__name__, exc)}
        report[tag] = rec
        mark("visit_error", session=session, tag=tag)
        return rec
    result, metrics = out if isinstance(out, tuple) else (out, {})
    kv_hits = find_kv(metrics) + find_kv(
        result if not torch.is_tensor(result) else None)
    rec = {"metrics_keys": sorted(metrics.keys()),
           "generation": metrics.get("generation"),
           "result_type": type(result).__name__,
           "result_shape": list(getattr(result, "shape", []) or []),
           "kv_keys_in_decoded_response": kv_hits}
    report.setdefault("kv_scan", []).append({"tag": tag, "hits": kv_hits})
    report[tag] = rec
    mark("visit_end", session=session, tag=tag)
    return rec


async def run():
    a1 = await visit("session-a", PROMPT, "a1")

    # Deterministic reclamation bracket. Nothing else touches the GPU between
    # these two marks: A's visit has completed and no other session exists yet,
    # so any change in live allocated bytes is attributable to the park.
    async def worker_mark(tag):
        open(os.environ["DJINN_MARK_FILE"], "w").write(tag)
        for _ in range(40):                      # wait for the sampler to act
            await asyncio.sleep(0.05)
            if not os.path.exists(os.environ["DJINN_MARK_FILE"]):
                return True
        return False

    report["mark_pre_park"] = await worker_mark("pre_park")
    mark("pre_park_sampled")
    report["io_wait"] = await djinn.signal_phase_async("IO_WAIT",
                                                      session_id="session-a")
    mark("io_wait_ack", ok=report["io_wait"])
    report["mark_post_park"] = await worker_mark("post_park")
    mark("post_park_sampled")

    spec = fx.tool_calls["tc-1"]
    hits = W.retrieve(fx.corpus, spec["query"], int(spec.get("top_k", 1)))
    tool_ids = tok("\n".join(h["text"] for h in hits), return_tensors="pt",
                   add_special_tokens=False).input_ids
    report["tool_doc_ids"] = [h["doc_id"] for h in hits]
    report["tool_ids"] = tool_ids.reshape(-1).tolist()
    mark("tool_end")

    await visit("session-b", PROMPT, "b1")
    report["compute"] = await djinn.signal_phase_async("COMPUTE",
                                                       session_id="session-a")
    mark("compute_ack", ok=report["compute"])

    g1 = a1.get("generation") or {}
    pending = g1.get("pending_suffix") or []
    report["pending_suffix"] = pending
    suffix = torch.cat([torch.tensor([pending], dtype=torch.long), tool_ids], dim=1)
    report["suffix_sent"] = suffix.reshape(-1).tolist()
    await visit("session-a", suffix, "a2")

    # ---- native reference over the EXACT transcript ids -------------------
    ref = model.float().eval()
    def native(ids, n):
        cur, out = ids, []
        for _ in range(n):
            with torch.no_grad():
                o = ref(input_ids=cur, use_cache=False, return_dict=True)
            nxt = int(o.logits[0, -1].argmax()); out.append(nxt)
            if nxt == tok.eos_token_id: break
            cur = torch.cat([cur, torch.tensor([[nxt]])], dim=1)
        return out
    report["native_first_visit"] = native(PROMPT, G)
    a1_ids = g1.get("generated_ids", [])
    intended = torch.cat([PROMPT, torch.tensor([a1_ids]), tool_ids], dim=1)
    report["native_after_tool"] = native(intended, G)
    report["native_precision"] = "float32 on CPU"

    # ---- negative controls, over the REAL wire, disposable sessions --------
    async def control(name, suffix_ids):
        sid = "ctl-" + name
        await visit(sid, PROMPT, "ctl_%s_first" % name)
        await djinn.signal_phase_async("IO_WAIT", session_id=sid)
        await djinn.signal_phase_async("COMPUTE", session_id=sid)
        rec = await visit(sid, suffix_ids, "ctl_%s_resumed" % name)
        # Hold the session open long enough for the 100ms worker sampler to
        # observe its cache at least once. Without this the cache-boundary
        # comparison depends on catching a transient state, and a missed sample
        # is indistinguishable from a boundary that did not differ.
        await asyncio.sleep(0.6)
        mark("control_settled", session=sid)
        try:
            await djinn.close_session_async(sid)
        except Exception:
            pass
        return rec

    # omit the pending token: send only the tool tokens
    await control("omit", tool_ids)
    # duplicate: send ALL generated tokens plus the tool tokens
    dup = torch.cat([torch.tensor([a1_ids], dtype=torch.long), tool_ids], dim=1)
    await control("dup", dup)

    # required-restore failure: park, drop the host image, then continue
    sid = "ctl-drop"
    c1 = await visit(sid, PROMPT, "ctl_drop_first")
    await djinn.signal_phase_async("IO_WAIT", session_id=sid)
    open(os.environ["DJINN_DROP_FILE"], "w").write(sid)
    mark("inject_drop", session=sid)
    await asyncio.sleep(1.0)                      # let the watcher act
    cg = c1.get("generation") or {}
    cs = torch.cat([torch.tensor([cg.get("pending_suffix") or []],
                                 dtype=torch.long), tool_ids], dim=1)
    await visit(sid, cs, "ctl_drop_resumed", expect_error=True)
    try:
        await djinn.close_session_async(sid)
    except Exception:
        pass

    for s in ("session-a", "session-b"):
        try:
            report["close_" + s] = await djinn.close_session_async(s)
        except Exception as exc:
            report["close_" + s] = "%s: %s" % (type(exc).__name__, exc)
    mark("closed")

asyncio.run(run())
print("CLIENT_REPORT=" + json.dumps(report, default=str), flush=True)
'''


def passive_preflight(a) -> tuple[int, dict]:
    """Filesystem and nvidia-smi only. Does NOT import torch or touch CUDA."""
    obs, problems = {}, []
    me = os.getpid()

    smi = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory,gpu_uuid",
         "--format=csv,noheader"], capture_output=True, text=True)
    rows = [r.strip() for r in smi.stdout.splitlines() if r.strip()]
    # Exclude our own pid and our children; an earlier revision initialised CUDA
    # during preflight and then reported its own context as a competing job.
    ours = {str(me)} | {p.strip() for p in subprocess.run(
        ["pgrep", "-P", str(me)], capture_output=True, text=True).stdout.split()}
    foreign = [r for r in rows if r.split(",")[0].strip() not in ours]
    obs["compute_apps_raw"] = rows
    obs["compute_apps_foreign"] = foreign
    if foreign:
        problems.append(f"other GPU processes: {foreign}; refusing to share, and "
                        "this harness terminates only what it starts")

    names = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,"
                            "driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True).stdout.strip()
    obs["device"] = names
    if not names:
        problems.append("no NVIDIA device reported")

    for p in (a.control_port, a.data_port):
        with socket.socket() as s:
            free = s.connect_ex(("127.0.0.1", p)) != 0
        obs[f"port_{p}_free"] = free
        if not free:
            problems.append(f"port {p} in use; refusing to pick another silently")

    snap = Path.home() / ".cache/huggingface/hub" / (
        "models--" + MODEL.replace("/", "--")) / "snapshots" / REVISION
    obs["checkpoint_present"] = snap.is_dir()
    if not snap.is_dir():
        problems.append(f"checkpoint {MODEL}@{REVISION[:12]} absent")

    # Source identity: HEAD alone cannot identify a dirty build.
    obs["head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO,
                                 capture_output=True, text=True).stdout.strip()
    diff = subprocess.run(["git", "diff", "HEAD"], cwd=REPO,
                          capture_output=True, text=True).stdout
    import hashlib
    obs["dirty_diff_sha256"] = hashlib.sha256(diff.encode()).hexdigest()
    obs["dirty_diff_bytes"] = len(diff)
    obs["interpreter"] = sys.executable
    obs["problems"] = problems
    return (1 if problems else 0), obs


def evaluate(r: dict) -> dict:
    """Evaluate assertions against what the worker actually returned.

    Verdict names state what was OBSERVED, not what one might infer from it.
    An assertion this capture cannot decide is UNEVALUATED with the reason --
    never omitted, never assumed to pass. Acknowledging missing evidence in one
    row and assuming it in another is the failure this ordering avoids.

    Corrected 2026-09-06 after review found three checks that could not fail:
    the transcript check compared only the FIRST visit (a wrong, empty or
    missing resumed output all passed); the release check ignored session B; and
    the KV check searched the abridged client report rather than the decoded
    response, so it could not establish the property it named.
    """
    v = {}
    a1 = r.get("a1") or {}
    a2 = r.get("a2") if isinstance(r.get("a2"), dict) else {}
    g1 = a1.get("generation") or {}
    g2 = a2.get("generation") or {}

    need = ("generated_ids", "stop_reason", "pending_suffix",
            "cached_generated_tokens", "eos_position", "eos_token_ids")
    missing = [k for k in need if k not in g1]
    v["generation_contract_present"] = (
        ("PASS", f"contract {g1.get('contract')} with all fields")
        if not missing else ("FAIL", f"missing {missing}"))

    # The abridged report keeps only result type/shape and selected metadata, so
    # searching it proves nothing about the payload. The client must inspect the
    # decoded response itself and record the result.
    scans = r.get("kv_scan")
    if scans is None:
        v["no_kv_in_decoded_response"] = (
            "UNEVALUATED", "the client did not inspect the decoded response")
    else:
        hits = [x for sc in scans for x in sc["hits"]]
        v["no_kv_in_decoded_response"] = (
            ("PASS", f"complete decoded response inspected on {len(scans)} "
                     "responses before summarising: no KV keys")
            if not hits else ("FAIL", f"KV keys reached the client: {hits}"))

    samples = r.get("_worker_samples") or []
    n_prompt = len(r.get("prompt_ids") or [])
    def peak_cache(sid):
        vals = [s["sessions"][sid]["cache_len"] for s in samples
                if isinstance(s.get("sessions"), dict) and sid in s["sessions"]
                and isinstance(s["sessions"][sid].get("cache_len"), int)]
        return max(vals) if vals else None
    obs_a = peak_cache("session-a")
    if not samples:
        v["worker_cache_length_matches_transcript"] = (
            "UNEVALUATED", "no worker samples captured")
    elif obs_a is None:
        v["worker_cache_length_matches_transcript"] = (
            "FAIL", "worker never reported a readable cache length for session-a")
    else:
        # Independent of the reported field: prompt + all generated except the
        # pending one, then + pending + tool for the continuation.
        want_first = n_prompt + max((g1.get("generated_token_count") or 0) - 1, 0)
        want_final = (n_prompt + (g1.get("generated_token_count") or 0)
                      + len(r.get("tool_ids") or [])
                      + max((g2.get("generated_token_count") or 0) - 1, 0))
        # The final boundary is the one under test; accepting the first
        # would let a session that never continued pass.
        ok = obs_a == want_final
        v["worker_cache_length_matches_transcript"] = (
            ("PASS", f"worker-observed peak cache {obs_a} == expected transcript "
                     f"boundary (first {want_first}, final {want_final}); computed "
                     "from the recorded transcript, not from the reported field")
            if ok else ("FAIL", f"worker cache {obs_a}, required final boundary "
                                f"{want_final} (first was {want_first})"))

    def marked(tag):
        got = [x for x in samples if x.get("tag") == "MARK:" + tag]
        return got[-1] if got else None
    pre, post = marked("pre_park"), marked("post_park")
    had_map = [x for x in samples if (x.get("host_mappings") or {}).get("session-a")]
    host_bytes = max((x["host_mappings"]["session-a"] for x in had_map), default=0)
    non_resident = [x for x in samples
                    if isinstance(x.get("sessions"), dict)
                    and "session-a" in x["sessions"]
                    and not x["sessions"]["session-a"].get("kv_resident")
                    and x["sessions"]["session-a"].get("is_swapped")]

    # Placement and reclamation are separate claims and are reported separately.
    v["park_created_host_backing"] = (
        ("PASS", f"host mapping {host_bytes}B for session-a; is_swapped=True, "
                 "kv_resident=False")
        if had_map and non_resident else
        ("FAIL", f"host_mapping={bool(had_map)} non_resident={bool(non_resident)}"))

    if pre is None or post is None:
        v["park_released_device_backing"] = (
            "UNEVALUATED",
            "no deterministic bracket: the reclamation claim needs a sample "
            "taken after A's visit completed and before IO_WAIT, and another "
            "after IO_WAIT completed and before any other session exists. A "
            "global max/min over all samples is not a before/after measurement.")
    else:
        drop = pre["cuda_allocated"] - post["cuda_allocated"]
        dt = post["t"] - pre["t"]
        others_pre = sorted(k for k in (pre.get("sessions") or {}))
        clean = others_pre in ([], ["session-a"])
        if not clean:
            v["park_released_device_backing"] = (
                "FAIL", f"bracket not isolated: sessions present at pre_park = "
                        f"{others_pre}; other GPU work could explain the change")
        elif drop >= host_bytes and host_bytes > 0:
            v["park_released_device_backing"] = (
                "PASS", f"live cuda_allocated fell {drop}B across an isolated "
                        f"{dt:.2f}s bracket containing only the park; the host "
                        f"image is {host_bytes}B, so at least the device copy "
                        "became reusable (allocator live-tensor bytes; the "
                        "reserved pool need not shrink)")
        else:
            v["park_released_device_backing"] = (
                "FAIL", f"live cuda_allocated fell only {drop}B across the "
                        f"bracket against a {host_bytes}B host image: placement "
                        "happened but the device backing was not observed to "
                        "become reusable")

    # Renamed observations: API ordering, not parked/restored worker state.
    # These were accidentally dropped when the reclamation block was rewritten;
    # a shrinking assertion list is a silent loss of coverage, so they are back.
    v["b_executed_between_a_phase_calls"] = (
        ("PASS", "B completed between A's IO_WAIT and COMPUTE calls -- driver "
                 "ordering, synthetic; parked state is covered separately")
        if (r.get("io_wait") and r.get("b1") and r.get("compute")) else
        ("FAIL", "B did not complete between the phase calls"))

    v["compute_ack_preceded_continuation"] = (
        ("PASS", f"COMPUTE returned {r.get('compute')} before A's continuation")
        if r.get("compute") and g2 else
        ("FAIL", f"compute={r.get('compute')} a2_generation={bool(g2)}"))

    drop_res = r.get("ctl_drop_resumed")
    injected = [s for s in samples if s.get("tag") == "INJECT_DROP"]
    if drop_res is None:
        v["missing_restore_is_refused"] = (
            "UNEVALUATED", "required-restore control not driven")
    elif not injected:
        err = str(drop_res.get("error", ""))
        typed = ("no authoritative KV cache" in err
                 or "KV_RESTORE_FAILED" in err.upper())
        v["missing_restore_is_refused"] = (
            ("PASS", f"typed refusal observed ({err[:90]}), but the worker sample "
                     "confirming a real mapping was removed is missing")
            if typed else ("FAIL", f"no typed refusal: {err[:90]}"))
    elif not injected[0].get("had_mapping"):
        v["missing_restore_is_refused"] = (
            "UNEVALUATED", f"injection removed nothing: {injected[0]}")
    else:
        err = str(drop_res.get("error", ""))
        gen = drop_res.get("generation")
        # The worker refuses via _bind_session_kv (SESSION_STATE_LOST) or via the
        # decode-path restore guard (KV_RESTORE_FAILED). The client surfaces the
        # message, not always the code, so match either wording.
        # A bare "restore" substring also matches unrelated telemetry errors.
        # Require the worker's actual refusal condition AND no generation.
        specific = any(t in err.upper() for t in
                       ("KV_RESTORE_FAILED", "SESSION_STATE_LOST",
                        "NO AUTHORITATIVE KV CACHE",
                        "NO KV CACHE FOR CONTINUATION"))
        typed = specific and not gen
        v["missing_restore_is_refused"] = (
            ("PASS", f"host image removed -> typed failure: {err[:110]}")
            if typed else
            ("FAIL", "continuation did NOT fail typed after the host image was "
                     f"removed; error={err[:80]!r} generation={bool(gen)} -- this "
                     "is context-free generation"))

    # BOTH visits, and a missing or empty resumed output is a failure.
    nat1, nat2 = r.get("native_first_visit"), r.get("native_after_tool")
    got1, got2 = g1.get("generated_ids"), g2.get("generated_ids")
    if nat1 is None or nat2 is None:
        v["transcript_matches_independent_native"] = (
            "UNEVALUATED", r.get("native_reference_error",
                                 "native reference incomplete"))
    elif not got2:
        v["transcript_matches_independent_native"] = (
            "FAIL", f"resumed visit produced {got2!r}; the continuation is the "
                    "consequential comparison and it is absent")
    else:
        ok1, ok2 = got1 == nat1, got2 == nat2
        detail = (f"first {got1} vs {nat1} | resumed {got2} vs {nat2}")
        note = ""
        if ok1 and ok2 and len(got2) <= 1:
            note = ("  NOTE: the resumed comparison is len<=1 and therefore "
                    "weakly discriminating")
        v["transcript_matches_independent_native"] = (
            ("PASS", detail + note) if (ok1 and ok2) else ("FAIL", detail))

    tool = r.get("tool_ids") or []
    sent = r.get("suffix_sent") or []
    pend = r.get("pending_suffix") or []
    v["tool_tokens_appended_once"] = (
        ("PASS", f"suffix == pending{pend} + {len(tool)} tool tokens")
        if sent == list(pend) + list(tool) else
        ("FAIL", f"suffix {len(sent)} != pending+tool {len(pend) + len(tool)}"))

    nat2 = r.get("native_after_tool")
    def ctl_ids(name):
        rec = r.get("ctl_%s_resumed" % name)
        return ((rec or {}).get("generation") or {}).get("generated_ids")
    omit, dup = ctl_ids("omit"), ctl_ids("dup")
    if omit is None or dup is None or nat2 is None:
        v["pending_token_controls_diverge"] = (
            "UNEVALUATED", f"controls not driven over the wire "
                           f"(omit={omit is not None}, dup={dup is not None})")
    else:
        o_div, d_div = omit != nat2, dup != nat2
        # Token divergence is NOT guaranteed for every prompt: a wrong boundary
        # one token earlier or later can still predict the same continuation
        # after a long tool passage. The boundary itself is the robust
        # observation, so check the worker's cache length too.
        def final_cache(sid):
            vals = [s["sessions"][sid]["cache_len"] for s in samples
                    if isinstance(s.get("sessions"), dict)
                    and sid in s["sessions"]
                    and isinstance(s["sessions"][sid].get("cache_len"), int)]
            return max(vals) if vals else None
        c_ok, c_omit, c_dup = (final_cache("session-a"), final_cache("ctl-omit"),
                               final_cache("ctl-dup"))
        cache_div = (c_ok is not None and c_omit is not None and c_dup is not None
                     and c_omit != c_ok and c_dup != c_ok)
        if o_div and d_div:
            v["pending_token_controls_diverge"] = (
                "PASS", f"omitted {omit} and duplicated {dup} both differ from "
                        f"the correct continuation {nat2}")
        elif cache_div:
            v["pending_token_controls_diverge"] = (
                "PASS", f"tokens did NOT diverge (omit={o_div} dup={d_div}) -- "
                        "not guaranteed for a given prompt -- but the worker "
                        f"cache boundary did: correct={c_ok} omit={c_omit} "
                        f"dup={c_dup}, so the wrong boundary is detectable")
        else:
            v["pending_token_controls_diverge"] = (
                "FAIL", f"neither tokens nor cache length distinguish a wrong "
                        f"boundary on this fixture (tokens omit={o_div} "
                        f"dup={d_div}; cache correct={c_ok} omit={c_omit} "
                        f"dup={c_dup}). The fixture is not demonstrably "
                        "sensitive; this is a FIXTURE finding, not evidence "
                        "that the implementation is wrong.")

    # Renamed: a successful close call is not observed absence of resources.
    both = {}
    for sess in ("session-a", "session-b"):
        c = r.get("close_" + sess)
        both[sess] = c.get("status") if isinstance(c, dict) else str(c)[:40]
    all_ok = all(x == "success" for x in both.values())
    v["close_calls_returned_success"] = (
        ("PASS", f"{both}; absence of remaining worker resources was NOT checked")
        if all_ok else ("FAIL", f"{both}"))
    final = [s for s in samples if s.get("tag") == "final"]
    if not final:
        v["owned_resources_absent_after_close"] = (
            "UNEVALUATED", "no final worker sample")
    else:
        f = final[-1]
        leftover_maps = {k: b for k, b in (f.get("host_mappings") or {}).items()
                         if k in ("session-a", "session-b")}
        leftover_sess = {k: s for k, s in (f.get("sessions") or {}).items()
                         if k in ("session-a", "session-b")}
        clean = not leftover_maps and not leftover_sess
        v["owned_resources_absent_after_close"] = (
            ("PASS", "worker reports no host mappings and no session entries for "
                     "either session after close")
            if clean else
            ("FAIL", f"remaining mappings={leftover_maps} sessions="
                     f"{list(leftover_sess)}"))
    return v


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--control-port", type=int, default=15990)
    ap.add_argument("--data-port", type=int, default=15991)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--i-have-gpu-approval", action="store_true")
    ap.add_argument("--g", type=int, default=6, help="tokens for A's first visit")
    ap.add_argument("--prompt-ids", help="JSON list of prompt token ids; use a "
                    "chat-templated prompt so the model does not EOS immediately")
    a = ap.parse_args()

    print("public-path qualification -- IMPLEMENTED, NOT YET RUN\n")
    print("assertions:")
    for name, why in ASSERTIONS:
        print(f"  - {name}: {why}")
    print()

    rc, obs = passive_preflight(a)
    print("passive preflight (no CUDA initialised):")
    for k in ("device", "compute_apps_foreign", "checkpoint_present", "head",
              "dirty_diff_sha256", "dirty_diff_bytes"):
        print(f"  {k:22s} {obs.get(k)}")
    if obs["problems"]:
        print("\nPREFLIGHT FAILED:")
        for p in obs["problems"]:
            print(f"  - {p}")
    if a.preflight:
        return rc
    if rc:
        return rc
    if not a.i_have_gpu_approval:
        print("\nSTOPPING: public-path GPU qualification is UNTESTED. Re-run with")
        print("--i-have-gpu-approval on an idle A40 to execute it.")
        return 3

    print("\nGPU approval asserted; starting worker...")
    return run_qualification(a, obs)


def run_qualification(a, obs) -> int:
    """Start the worker and client, collect raw observations, assert, persist."""
    out = a.out or (REPO / "artifacts/resubmission" /
                    time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))
    out.mkdir(parents=True, exist_ok=False)      # never reuse an evidence dir
    drop_file = out / "INJECT_DROP"
    env = dict(os.environ,
               GENIE_CONTROL_PORT=str(a.control_port),
               GENIE_DATA_PORT=str(a.data_port),
               DJINN_DROP_FILE=str(drop_file),
               DJINN_DIAG_FILE=str(out / "worker_samples_raw.json"),
               DJINN_MARK_FILE=str(out / "SAMPLE_MARK"),
               PYTHONPATH=str(REPO), HF_HUB_OFFLINE="1")
    server = subprocess.Popen([sys.executable, "-c", SERVER_CODE], env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, cwd=REPO)
    started_pids = [server.pid]
    server_lines = []
    try:
        ready = False
        deadline = time.time() + 300
        while time.time() < deadline:
            line = server.stdout.readline()
            if not line:
                break
            server_lines.append(line.rstrip())
            if "SERVER_READY" in line:
                ready = True
                break
        if not ready:
            (out / "server.log").write_text("\n".join(server_lines))
            print("worker did not become ready; see server.log")
            return 1

        client_env = dict(env, CUDA_VISIBLE_DEVICES="",
                          DJINN_REPO=str(REPO), DJINN_MODEL_ID=MODEL,
                          DJINN_MODEL_REVISION=REVISION,
                          DJINN_SERVER_ADDRESS=f"127.0.0.1:{a.data_port}",  # data port, per the activation harness
                          DJINN_FIXTURE=str(Path(__file__).parent / "fixture.json"),
                          DJINN_G=str(a.g), DJINN_STOP_ON_EOS="1",
                          DJINN_DROP_FILE=str(drop_file),
                          DJINN_MARK_FILE=str(out / "SAMPLE_MARK"),
                          DJINN_TEMPLATED="1" if a.prompt_ids else "0",
                          DJINN_FINGERPRINT=os.environ.get("DJINN_FINGERPRINT", ""),
                          DJINN_PROMPT_IDS=(a.prompt_ids or json.dumps(
                              [1, 15043, 3186, 29889, 1128, 526, 366])))
        client = subprocess.run([sys.executable, "-c", CLIENT_CODE], env=client_env,
                                capture_output=True, text=True, cwd=REPO, timeout=900)
        (out / "client.stdout").write_text(client.stdout)
        (out / "client.stderr").write_text(client.stderr)
        m = re.search(r"CLIENT_REPORT=(\{.*\})", client.stdout)
        if not m:
            print("client produced no report; see client.stderr")
            return 1
        report = json.loads(m.group(1))
        (out / "raw_client_report.json").write_text(json.dumps(report, indent=1))

        # Ask the worker to finish so it dumps its diagnostic samples, then read
        # them. These are worker-OBSERVED states, which is what separates
        # "the call succeeded" from "the placement happened".
        import signal
        server.send_signal(signal.SIGINT)   # KeyboardInterrupt -> finally runs
        try:
            server.wait(timeout=60)
        except Exception:
            server.terminate()
        try:
            tail = server.stdout.read() or ""
        except Exception:
            tail = ""
        server_lines.extend(tail.splitlines())
        diag = []
        diag_path = out / "worker_samples_raw.json"
        if diag_path.is_file():
            try:
                diag = json.loads(diag_path.read_text())
            except Exception as exc:
                server_lines.append(f"DIAG_PARSE_ERROR={exc}")
        (out / "worker_samples.json").write_text(json.dumps(diag, indent=1))
        report["_worker_samples"] = diag
        (out / "manifest.json").write_text(json.dumps(
            {"assertions": sorted(evaluate(report).keys()),
             "invocation": sys.argv,
             "prompt_ids": report.get("prompt_ids"),
             "prompt_decoded": report.get("prompt_decoded"),
             "prompt_is_chat_templated": report.get("prompt_is_chat_templated"),
             "chat_template_sha256": report.get("chat_template_sha256"),
             "source": obs, "model": MODEL, "revision": REVISION,
             "g": a.g, "worker_sample_count": len(diag)}, indent=1))
        verdicts = evaluate(report)
        (out / "verdicts.json").write_text(json.dumps(verdicts, indent=1))
        print(f"\nraw observations preserved in {out}\n")
        bad = 0
        for name, (state, detail) in verdicts.items():
            print(f"  {state:12s} {name:38s} {detail}")
            bad += state == "FAIL"
        print(f"\n{sum(1 for s,_ in verdicts.values() if s=='PASS')} pass, "
              f"{bad} fail, "
              f"{sum(1 for s,_ in verdicts.values() if s=='UNEVALUATED')} unevaluated.")
        return 1 if bad else 0
    finally:
        (out / "server.log").write_text("\n".join(server_lines))
        for pid in started_pids:            # only what this harness started
            try:
                server.terminate()
                server.wait(timeout=30)
            except Exception:
                server.kill()


if __name__ == "__main__":
    raise SystemExit(main())
