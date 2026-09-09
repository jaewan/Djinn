"""Positive control: force the recipe (execution_phase + session_id + lease) and
measure whether the EXISTING real-KV park/restore then fires end-to-end.

kv_park_probe_phased.py measured that a natural intercepted-HF forward creates 0 KV
sessions (no execution_phase on the request) and IO_WAIT is rejected (no lease).
This probe supplies exactly what was missing, without reconstructing any handshake:

  * The client's forward already executes for real server-side (measured). We only
    INJECT semantic_hints={'execution_phase': 'prefill'|'decode', 'session_id': SID}
    into the client's own coordinator.execute_remote_model calls (monkeypatch the
    live coordinator instance). Server then runs the KV block
    (get_or_create/update_kv, server.py:2717/2733/2876) -> kv_session_manager
    populates per session.
  * We establish the IO_WAIT lease with one djinn.persist (agent_handler.py:110
    gates IO_WAIT on renew_session_lease, which djinn.persist establishes).

Then signal_phase("IO_WAIT") (expect ack=true) -> poll monitor for a KV session
reporting is_swapped + cuda-alloc drop -> signal_phase("COMPUTE") -> a post-restore
forward -> correctness signal. The server monitor samples kv_session_manager
internals directly. Verdict grounded in manager state, not inference.

Run on gpu0 under locks:
  flock -s /tmp/djinn-resource-locks/host-performance.lock \
    flock -x /tmp/djinn-resource-locks/gpu0.lock \
    python scripts/kv_park_probe_positive.py
"""
import json, os, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SC, SD, CC, CD = 15974, 15975, 15976, 15977

SERVER = r'''
import asyncio, os, time, json, logging, sys
logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                    format="SRVLOG %(levelname)s %(name)s: %(message)s")
for _n in ("djinn.handlers.agent_handler",
           "djinn.server.multi_tenant.kv_session_manager",
           "djinn.server.host_swap_pool_v2"):
    logging.getLogger(_n).setLevel(logging.DEBUG)
async def main():
    import torch
    from djinn.server.server import DjinnServer, ServerConfig
    from djinn.server.persistent_state_store import get_persistent_state_store
    try:
        from djinn.server.multi_tenant.kv_session_manager import get_kv_session_manager
    except Exception as e:
        get_kv_session_manager = None
        print("KV_IMPORT_ERR="+repr(e), flush=True)
    s = DjinnServer(ServerConfig(node_id="kvprobe-positive",
        control_port=int(os.environ["GENIE_CONTROL_PORT"]),
        data_port=int(os.environ["GENIE_DATA_PORT"])))
    await s.start()
    def kv_snapshot():
        if get_kv_session_manager is None: return None
        try:
            kv = get_kv_session_manager()
            sessions = getattr(kv, "_sessions", {})
            out = {"n": len(sessions), "sess": {}}
            for sid, se in list(sessions.items()):
                out["sess"][sid[:16]] = {
                    "has_kv": getattr(se, "kv_cache", None) is not None,
                    "swapped": bool(getattr(se, "is_swapped", False)),
                    "bytes": int(getattr(se, "bytes_used", 0) or 0),
                }
            try: out["stats"] = kv.get_stats()
            except Exception: pass
            return out
        except Exception as e:
            return {"err": repr(e)}
    async def mon():
        prev=None
        while True:
            st={"t":time.time()}
            if torch.cuda.is_available():
                st["alloc"]=torch.cuda.memory_allocated(0)
            st["kv"]=kv_snapshot()
            try: st["store"]=get_persistent_state_store().stats()
            except Exception: pass
            key=json.dumps({k:v for k,v in st.items() if k!="t"},sort_keys=True)
            if key!=prev: print("STAT="+json.dumps(st),flush=True); prev=key
            await asyncio.sleep(0.05)
    t=asyncio.create_task(mon())
    print("SERVER_READY",flush=True)
    try: await asyncio.sleep(600)
    finally: t.cancel(); await s.stop()
asyncio.run(main())
'''

CLIENT = r'''
import json, os, time, sys, asyncio, inspect, torch
def emit(tag, **kw): print("EVENT="+json.dumps({"tag":tag,"t":time.time(),**kw}),flush=True)
import djinn
init = djinn.init(server_address=os.environ["DJINN_SERVER_ADDRESS"], auto_connect=True,
                  intercept_huggingface=True)
emit("init", status=init.get("status"))
import transformers
SID = "kvprobe-positive-sess"        # test session: parks + restores
SID_REF = "kvprobe-positive-ref"     # reference session: never parks
_phase = {"v": "prefill"}
_sid = {"v": SID}

# Monkeypatch the live coordinator's execute_remote_model to INJECT the two hints
# the natural path omits. Log what it naturally sends first (diagnostic).
from djinn.core.coordinator import get_coordinator
_hit = {"n": 0}
try:
    coord = get_coordinator()
    _orig = coord.execute_remote_model
    _sig = inspect.signature(_orig)
    async def _patched(*args, **kwargs):
        b = _sig.bind_partial(*args, **kwargs)
        sh = dict(b.arguments.get("semantic_hints") or {})
        if _hit["n"] < 3:
            print("NATURAL_HINTS="+json.dumps({k: sh.get(k) for k in ("execution_phase","session_id")}), flush=True)
        _hit["n"] += 1
        sh["execution_phase"] = _phase["v"]; sh["session_id"] = _sid["v"]
        b.arguments["semantic_hints"] = sh
        return await _orig(*b.args, **b.kwargs)
    coord.execute_remote_model = _patched
    emit("patched_coordinator")
except Exception as e:
    emit("patch_failed", err=repr(e))

def _last_logits(out):
    """Extract the final-position logits row as a CPU float tensor, or None."""
    lg = getattr(out, "logits", None)
    if lg is None:
        return None
    return lg[:, -1, :].detach().to("cpu", torch.float32)

PREFILL = torch.arange(1, 65, dtype=torch.long).unsqueeze(0)  # [1,64], deterministic
DECODE_TOKS = [100, 101, 102, 103]
FINAL_TOK = 123

try:
    # -------- REFERENCE session: identical sequence, NEVER parked --------
    # Establishes the resident ground truth for the post-restore comparison.
    logits_ref = None
    _sid["v"] = SID_REF
    with djinn.session(session_id=SID_REF):
        m_ref = transformers.AutoModelForCausalLM.from_pretrained("distilgpt2")
        emit("ref_model_loaded")
        _phase["v"] = "prefill"
        _ = m_ref(input_ids=PREFILL, attention_mask=torch.ones_like(PREFILL))
        _phase["v"] = "decode"
        for tok in DECODE_TOKS:
            step = torch.tensor([[tok]], dtype=torch.long)
            _ = m_ref(input_ids=step, attention_mask=torch.ones_like(step))
        step = torch.tensor([[FINAL_TOK]], dtype=torch.long)
        ref_out = m_ref(input_ids=step, attention_mask=torch.ones_like(step))
        rl = _last_logits(ref_out)
        logits_ref = rl.clone() if rl is not None else None
        emit("ref_forward_done", have_logits=bool(logits_ref is not None))

    # -------- TEST session: identical sequence, park on IO_WAIT, restore on COMPUTE --------
    _sid["v"] = SID
    with djinn.session(session_id=SID):
        # Establish the IO_WAIT lease (small persist; not the KV under test).
        try:
            lease_h = djinn.persist(torch.ones(256*1024, dtype=torch.float32), name="lease-holder")  # 1 MiB
            emit("lease_established")
        except Exception as e:
            emit("lease_failed", err=repr(e))
        m = transformers.AutoModelForCausalLM.from_pretrained("distilgpt2")
        emit("model_loaded")
        _phase["v"] = "prefill"
        out = m(input_ids=PREFILL, attention_mask=torch.ones_like(PREFILL))
        emit("after_prefill", exec_calls=_hit["n"])
        _phase["v"] = "decode"
        for tok in DECODE_TOKS:
            step = torch.tensor([[tok]], dtype=torch.long)
            _ = m(input_ids=step, attention_mask=torch.ones_like(step))
        emit("after_decode_steps", exec_calls=_hit["n"])
        time.sleep(0.8)
        ack_io = djinn.signal_phase("IO_WAIT")
        emit("after_io_wait", ack=ack_io)
        time.sleep(4.0)  # evict is async; monitor polls is_swapped
        ack_cpu = djinn.signal_phase("COMPUTE")
        emit("after_compute", ack=ack_cpu)
        time.sleep(1.5)
        _phase["v"] = "decode"
        step = torch.tensor([[FINAL_TOK]], dtype=torch.long)
        post = m(input_ids=step, attention_mask=torch.ones_like(step))
        logits_test = _last_logits(post)
        # Correctness: post-restore logits must match the never-parked reference
        # (M1 fp16 convention: max per-step abs logit error, tol 0.5; expect ~0).
        max_abs = None
        if logits_ref is not None and logits_test is not None \
           and logits_ref.shape == logits_test.shape:
            max_abs = float((logits_test - logits_ref).abs().max().item())
        emit("after_post_restore_forward", ok=bool(post is not None),
             max_abs_logit_err=max_abs)
    print("CLIENT_DONE=1", flush=True)
except Exception as e:
    import traceback
    emit("client_error", err=repr(e))
    print("CLIENT_TRACEBACK="+traceback.format_exc().replace(chr(10)," || "), flush=True)
    print("CLIENT_DONE=1", flush=True)
from djinn.backend.runtime.initialization import shutdown as _sd
asyncio.run(_sd())
'''

def main():
    base=os.environ.copy(); base["PYTHONPATH"]=str(REPO); base["HF_HUB_OFFLINE"]="1"; base["PYTHONUNBUFFERED"]="1"
    senv=dict(base); senv.update({"CUDA_VISIBLE_DEVICES":"0","GENIE_CONTROL_PORT":str(SC),"GENIE_DATA_PORT":str(SD),
        "GENIE_DIAGNOSTICS_HOST":"127.0.0.1","DJINN_PERSISTENT_HOST_CAPACITY_GB":"4"})
    srv=subprocess.Popen([sys.executable,"-c",SERVER],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=senv,cwd=str(REPO))
    stats=[]; events=[]; raw=[]; slog=[]
    _KW=("evict","swap","EVICT","Evict","Swap","restore","Restore","IO_WAIT","host_swap","kv_bytes","error","Error","Traceback","Exception")
    def _srv_line(line):
        if line.startswith("STAT="):
            try: stats.append(json.loads(line[5:]))
            except Exception: pass
        elif any(k in line for k in _KW):
            slog.append(line.rstrip())
    try:
        t=time.time(); ready=False
        while time.time()-t<180:
            ln=srv.stdout.readline()
            if not ln: break
            raw.append(ln.rstrip())
            if ln.startswith("STAT="): stats.append(json.loads(ln[5:]))
            if "SERVER_READY" in ln: ready=True; break
            if "KV_IMPORT_ERR" in ln: print(ln.rstrip())
        if not ready: print("server not ready"); print("\n".join(raw[-20:])); return 2
        cenv=dict(base); cenv.update({"CUDA_VISIBLE_DEVICES":"","GENIE_CONTROL_PORT":str(CC),"GENIE_DATA_PORT":str(CD),
            "DJINN_SERVER_ADDRESS":f"127.0.0.1:{SD}"})
        cp=subprocess.Popen([sys.executable,"-c",CLIENT],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=cenv,cwd=str(REPO))
        import select
        done=False; deadline=time.time()+300
        while time.time()<deadline:
            ln=cp.stdout.readline()
            if ln:
                s=ln.rstrip()
                if s.startswith("EVENT="): events.append(json.loads(s[6:])); print(s)
                elif s.startswith(("NATURAL_HINTS=","CLIENT_TRACEBACK=")): print(s)
                if "CLIENT_DONE" in s: done=True
            while True:
                r,_,_=select.select([srv.stdout],[],[],0)
                if not r: break
                sline=srv.stdout.readline()
                if not sline: break
                _srv_line(sline)
            if done: break
            if cp.poll() is not None and not ln: break
        time.sleep(1.5)
        while True:
            r,_,_=select.select([srv.stdout],[],[],0)
            if not r: break
            sline=srv.stdout.readline()
            if not sline: break
            _srv_line(sline)
    finally:
        try: cp.terminate()
        except Exception: pass
        srv.terminate()
        try: srv.wait(timeout=30)
        except subprocess.TimeoutExpired: srv.kill()

    def et(tag):
        xs=[e["t"] for e in events if e["tag"]==tag]; return xs[0] if xs else None
    def alloc_near(tag):
        t=et(tag)
        if t is None: return None
        c=[s for s in stats if s["t"]>=t]; return c[0].get("alloc") if c else None
    def kv_max_bytes_between(a,b):
        ta,tb=et(a),et(b)
        if ta is None or tb is None: return None
        vals=[0]
        for s in stats:
            if ta<=s["t"]<=tb and s.get("kv") and isinstance(s["kv"],dict):
                for se in (s["kv"].get("sess") or {}).values(): vals.append(se.get("bytes",0))
        return max(vals)
    def kv_any_swapped_between(a,b):
        ta=et(a); tb=et(b)
        if ta is None: return None
        tb=tb or (ta+12)
        for s in stats:
            if ta<=s["t"]<=tb and s.get("kv") and isinstance(s["kv"],dict):
                for se in (s["kv"].get("sess") or {}).values():
                    if se.get("swapped"): return True
        return False
    def kv_sessions_seen():
        n=0
        for s in stats:
            if s.get("kv") and isinstance(s["kv"],dict): n=max(n, s["kv"].get("n",0))
        return n
    def kv_has_kv_ever():
        for s in stats:
            if s.get("kv") and isinstance(s["kv"],dict):
                for se in (s["kv"].get("sess") or {}).values():
                    if se.get("has_kv"): return True
        return False
    def mb(x): return None if x is None else round(x/1048576,1)

    a_pre=alloc_near("after_decode_steps"); a_io=alloc_near("after_io_wait")
    io_ack=[e.get("ack") for e in events if e["tag"]=="after_io_wait"]
    corr=[e.get("max_abs_logit_err") for e in events if e["tag"]=="after_post_restore_forward"]
    max_abs_logit_err = corr[0] if corr else None
    LOGIT_TOL = 0.5  # M1 fp16 convention (asplos_m1_ring_correctness --logit-tol)
    correctness_pass = (max_abs_logit_err is not None) and (max_abs_logit_err <= LOGIT_TOL)
    parked = bool(kv_any_swapped_between("after_io_wait","after_compute"))
    result={
        "events":[e["tag"] for e in events],
        "client_error":[e for e in events if e["tag"]=="client_error"],
        "io_wait_ack": io_ack[0] if io_ack else None,
        "kv_sessions_ever_seen": kv_sessions_seen(),
        "kv_has_kv_ever": kv_has_kv_ever(),
        "kv_max_session_bytes_mb": mb(kv_max_bytes_between("model_loaded","after_compute")),
        "kv_any_session_swapped_after_iowait": parked,
        "alloc_after_decode_mb": mb(a_pre),
        "alloc_after_io_wait_mb": mb(a_io),
        "max_abs_logit_err": max_abs_logit_err,
        "logit_tol": LOGIT_TOL,
        "correctness_pass": correctness_pass,
        "gate_pass": bool(parked and correctness_pass),
        "n_stats": len(stats),
    }
    Path(REPO/"artifacts/asplos").mkdir(parents=True, exist_ok=True)
    (REPO/"artifacts/asplos/kv_park_probe_positive.json").write_text(json.dumps({"result":result,"events":events,"stats_tail":stats[-50:]},indent=2))
    print("\nRESULT="+json.dumps(result,indent=2))
    print("\nVERDICT:",
          "KV entered manager =", "YES" if result["kv_sessions_ever_seen"]>0 else "NO",
          "| real KV present =", "YES" if result["kv_has_kv_ever"] else "NO",
          "| parked on IO_WAIT =", "YES" if parked else "NO/UNCLEAR",
          "| post-restore correct =",
          ("YES (max_abs_logit_err=%.4g <= %.2g)" % (max_abs_logit_err, LOGIT_TOL)) if correctness_pass
          else ("NO (max_abs_logit_err=%s, tol=%.2g)" % (max_abs_logit_err, LOGIT_TOL)))
    print("GATE:", "PASS" if result["gate_pass"] else "FAIL")
    print("\n--- server evict/swap log tail (%d lines) ---" % len(slog))
    for l in slog[-60:]: print(l)
    return 0

if __name__=="__main__": sys.exit(main())
