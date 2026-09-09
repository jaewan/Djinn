"""Decisive probe (phased): does a REAL intercepted-HF forward populate
kv_session_manager, and does signal_phase(IO_WAIT) then evict that real KV off-GPU?

The first probe (kv_park_probe.py) ran a bare m(ids) inside djinn.session and only
sampled persistent_state_store + cuda alloc -- it never introspected
kv_session_manager, and its forward carried no prefill/decode phase tag, so KV
never entered the manager (get_or_create runs only under a prefill/decode phase,
server.py:2733). This probe fixes both:

  * Client uses the production intercepted-HuggingFace path (intercept_huggingface=
    True; a real distilgpt2 model(input_ids=...) call, which routes through
    execute_remote_model with semantic hints) inside djinn.session(session_id=...),
    i.e. exactly how a hero fleet client would drive the model.
  * Server monitor samples kv_session_manager internals directly (active session
    count, and per-session has_kv / is_swapped / bytes_used) alongside cuda alloc.

Then signal_phase("IO_WAIT") -> poll until a session reports is_swapped (evict is
async) -> signal_phase("COMPUTE") -> one more forward -> correctness.

Verdict is grounded in the manager state, not inferred. Run on gpu0 under locks:
  flock -s /tmp/djinn-resource-locks/host-performance.lock \
    flock -x /tmp/djinn-resource-locks/gpu0.lock \
    python scripts/kv_park_probe_phased.py
"""
import json, os, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SC, SD, CC, CD = 15970, 15971, 15972, 15973

SERVER = r'''
import asyncio, os, time, json
async def main():
    import torch
    from djinn.server.server import DjinnServer, ServerConfig
    from djinn.server.persistent_state_store import get_persistent_state_store
    try:
        from djinn.server.multi_tenant.kv_session_manager import get_kv_session_manager
    except Exception as e:
        get_kv_session_manager = None
        print("KV_IMPORT_ERR="+repr(e), flush=True)
    s = DjinnServer(ServerConfig(node_id="kvprobe-phased",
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
import json, os, time, sys, asyncio, torch
def emit(tag, **kw): print("EVENT="+json.dumps({"tag":tag,"t":time.time(),**kw}),flush=True)
import djinn
init = djinn.init(server_address=os.environ["DJINN_SERVER_ADDRESS"], auto_connect=True,
                  intercept_huggingface=True)
emit("init", status=init.get("status"))
import transformers
SID = "kvprobe-phased-sess"
try:
    with djinn.session(session_id=SID):
        m = transformers.AutoModelForCausalLM.from_pretrained("distilgpt2")
        emit("model_loaded")
        # Prefill: a non-trivial context so KV is sizable server-side.
        ids = torch.arange(1, 65, dtype=torch.long).unsqueeze(0)  # [1,64]
        out = m(input_ids=ids, attention_mask=torch.ones_like(ids))
        emit("after_prefill")
        # A few decode steps (single new token each) to exercise the decode phase.
        for i in range(4):
            step = torch.tensor([[100+i]], dtype=torch.long)
            _ = m(input_ids=step, attention_mask=torch.ones_like(step))
        emit("after_decode_steps")
        time.sleep(0.8)  # let monitor capture a resident sample with KV populated
        ack_io = djinn.signal_phase("IO_WAIT")
        emit("after_io_wait", ack=ack_io)
        time.sleep(3.0)  # evict is async (create_task): give it time; monitor polls
        ack_cpu = djinn.signal_phase("COMPUTE")
        emit("after_compute", ack=ack_cpu)
        time.sleep(1.0)
        # One more forward after restore -> correctness signal (does it still run?).
        step = torch.tensor([[123]], dtype=torch.long)
        post = m(input_ids=step, attention_mask=torch.ones_like(step))
        emit("after_post_restore_forward", ok=bool(post is not None))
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
    stats=[]; events=[]; raw=[]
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
                elif s.startswith("CLIENT_TRACEBACK="): print(s)
                if "CLIENT_DONE" in s: done=True
            while True:
                r,_,_=select.select([srv.stdout],[],[],0)
                if not r: break
                sline=srv.stdout.readline()
                if sline and sline.startswith("STAT="): stats.append(json.loads(sline[5:]))
                else: break
            if done: break
            if cp.poll() is not None and not ln: break
        time.sleep(1.0)
        while True:
            r,_,_=select.select([srv.stdout],[],[],0)
            if not r: break
            sline=srv.stdout.readline()
            if not sline: break
            if sline.startswith("STAT="): stats.append(json.loads(sline[5:]))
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
        vals=[]
        for s in stats:
            if ta<=s["t"]<=tb and s.get("kv") and isinstance(s["kv"],dict):
                for se in (s["kv"].get("sess") or {}).values():
                    vals.append(se.get("bytes",0))
        return max(vals) if vals else 0
    def kv_any_swapped_between(a,b):
        ta,tb=et(a),et(b)
        if ta is None: return None
        tb_t = et(b) or (ta+10)
        for s in stats:
            if ta<=s["t"]<=tb_t and s.get("kv") and isinstance(s["kv"],dict):
                for se in (s["kv"].get("sess") or {}).values():
                    if se.get("swapped"): return True
        return False
    def kv_sessions_seen():
        n=0
        for s in stats:
            if s.get("kv") and isinstance(s["kv"],dict): n=max(n, s["kv"].get("n",0))
        return n
    def mb(x): return None if x is None else round(x/1048576,1)

    a_pre=alloc_near("after_decode_steps"); a_io=alloc_near("after_io_wait")
    result={
        "events":[e["tag"] for e in events],
        "client_error":[e for e in events if e["tag"]=="client_error"],
        "kv_sessions_ever_seen": kv_sessions_seen(),
        "kv_max_session_bytes_before_iowait_mb": mb(kv_max_bytes_between("model_loaded","after_io_wait")),
        "kv_any_session_swapped_after_iowait": kv_any_swapped_between("after_io_wait","after_compute"),
        "alloc_after_decode_mb": mb(a_pre),
        "alloc_after_io_wait_mb": mb(a_io),
        "alloc_drop_after_iowait_mb": (mb(a_pre)-mb(a_io)) if (a_pre and a_io) else None,
        "n_stats": len(stats),
    }
    Path(REPO/"artifacts/asplos").mkdir(parents=True, exist_ok=True)
    (REPO/"artifacts/asplos/kv_park_probe_phased.json").write_text(json.dumps({"result":result,"events":events,"stats_tail":stats[-40:]},indent=2))
    print("\nRESULT="+json.dumps(result,indent=2))
    verdict = "YES" if (result["kv_any_session_swapped_after_iowait"] or (result["alloc_drop_after_iowait_mb"] or 0) > 5) else "NO/UNCLEAR"
    print("\nVERDICT: real KV entered manager =", "YES" if result["kv_sessions_ever_seen"]>0 else "NO",
          "| real KV parked on IO_WAIT =", verdict)
    return 0

if __name__=="__main__": sys.exit(main())
