"""Decisive probe: does signal_phase(IO_WAIT) park a REAL model's per-session KV?

The hero experiment's non-negotiable is REAL per-session KV parking. Wiring
review is ambiguous: real past_key_values go to kv_manager.update_kv, while
park_session/IO_WAIT parks the persistent_state_store (explicit djinn.persist).
This measures the truth: a CPU-only client runs a real distilgpt2 forward (KV
accumulates server-side), then signal_phase(IO_WAIT); if a real forward's KV is
parkable, worker cuda_memory_allocated drops after IO_WAIT and recovers after
COMPUTE. If it does not drop, real-model-KV parking is NOT wired to IO_WAIT
(=> the hero needs a plumbing build, not just a harness).

Control: an explicit djinn.persist(tensor) in the same session MUST park (proves
the probe/measurement is sound and the store works). Run on gpu0 under locks.
"""
import json, os, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SC, SD, CC, CD = 15930, 15931, 15932, 15933

SERVER = r'''
import asyncio, os, time, json
async def main():
    import torch
    from djinn.server.server import DjinnServer, ServerConfig
    from djinn.server.persistent_state_store import get_persistent_state_store
    s = DjinnServer(ServerConfig(node_id="kvprobe",
        control_port=int(os.environ["GENIE_CONTROL_PORT"]),
        data_port=int(os.environ["GENIE_DATA_PORT"])))
    await s.start()
    async def mon():
        prev=None
        while True:
            st={"t":time.time()}
            if torch.cuda.is_available():
                st["alloc"]=torch.cuda.memory_allocated(0)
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
import json, os, time, sys, asyncio, torch, djinn
def emit(tag): print("EVENT="+json.dumps({"tag":tag,"t":time.time()}),flush=True)
djinn.init(server_address=os.environ["DJINN_SERVER_ADDRESS"], auto_connect=True)
import transformers
with djinn.session(session_id="kvprobe-sess"):
    m = transformers.AutoModelForCausalLM.from_pretrained("distilgpt2")
    # Real forward: large-ish context so KV is non-trivial in VRAM.
    ids = torch.ones(1, 512, dtype=torch.long)
    emit("before_forward")
    _ = m(ids)
    emit("after_forward")           # real KV now server-side (kv_manager)
    time.sleep(0.6)
    ack_kv = djinn.signal_phase("IO_WAIT")
    emit("after_io_wait_kv")         # did the REAL KV park? (watch alloc)
    time.sleep(0.6)
    djinn.signal_phase("COMPUTE"); emit("after_compute_kv")
    time.sleep(0.4)
    # CONTROL: explicit persist MUST park (proves measurement + store work).
    h = djinn.persist(torch.arange(64*1024*1024//4, dtype=torch.float32), name="ctrl")  # 64 MiB
    emit("after_persist_ctrl")
    time.sleep(0.6)
    djinn.signal_phase("IO_WAIT"); emit("after_io_wait_ctrl")
    time.sleep(0.6)
    print("CLIENT_DONE=1", flush=True)
from djinn.backend.runtime.initialization import shutdown as _sd
asyncio.run(_sd())
'''

def main():
    base=os.environ.copy(); base["PYTHONPATH"]=str(REPO); base["HF_HUB_OFFLINE"]="1"; base["PYTHONUNBUFFERED"]="1"
    senv=dict(base); senv.update({"CUDA_VISIBLE_DEVICES":"0","GENIE_CONTROL_PORT":str(SC),"GENIE_DATA_PORT":str(SD),
        "GENIE_DIAGNOSTICS_HOST":"127.0.0.1","DJINN_PERSISTENT_HOST_CAPACITY_GB":"4"})
    srv=subprocess.Popen([sys.executable,"-c",SERVER],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=senv,cwd=str(REPO))
    stats=[]; events=[]
    try:
        t=time.time(); ready=False
        while time.time()-t<120:
            ln=srv.stdout.readline()
            if not ln: break
            if ln.startswith("STAT="): stats.append(json.loads(ln[5:]))
            if "SERVER_READY" in ln: ready=True; break
        if not ready: print("server not ready"); return 2
        cenv=dict(base); cenv.update({"CUDA_VISIBLE_DEVICES":"","GENIE_CONTROL_PORT":str(CC),"GENIE_DATA_PORT":str(CD),
            "DJINN_SERVER_ADDRESS":f"127.0.0.1:{SD}"})
        cp=subprocess.Popen([sys.executable,"-c",CLIENT],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=cenv,cwd=str(REPO))
        # drain server stats in background thread-free: poll both
        done=False; deadline=time.time()+300
        import select
        while time.time()<deadline:
            for f in (srv.stdout, cp.stdout):
                pass
            ln=cp.stdout.readline()
            if ln:
                if ln.startswith("EVENT="): events.append(json.loads(ln[6:]))
                if "CLIENT_DONE" in ln: done=True; break
            # opportunistically drain server stats
            while True:
                r,_,_=select.select([srv.stdout],[],[],0)
                if not r: break
                s=srv.stdout.readline()
                if s and s.startswith("STAT="): stats.append(json.loads(s[5:]))
                else: break
            if cp.poll() is not None and not ln: break
        # final drain
        time.sleep(1.0)
        while True:
            r,_,_=select.select([srv.stdout],[],[],0)
            if not r: break
            s=srv.stdout.readline()
            if not s: break
            if s.startswith("STAT="): stats.append(json.loads(s[5:]))
    finally:
        try: cp.terminate()
        except Exception: pass
        srv.terminate()
        try: srv.wait(timeout=30)
        except subprocess.TimeoutExpired: srv.kill()

    def alloc_at(tag_from, tag_to):
        # min alloc in the window between two events
        ts=[e["t"] for e in events if e["tag"]==tag_from]; te=[e["t"] for e in events if e["tag"]==tag_to]
        if not ts or not te: return None
        w=[s.get("alloc") for s in stats if ts[0]<=s["t"]<=te[0] and s.get("alloc") is not None]
        return (min(w), max(w)) if w else None
    def alloc_near(tag):
        t=[e["t"] for e in events if e["tag"]==tag]
        if not t: return None
        cand=[s for s in stats if s["t"]>=t[0]]
        return cand[0].get("alloc") if cand else None

    a_forward=alloc_near("after_forward"); a_iowait=alloc_near("after_io_wait_kv")
    a_ctrl=alloc_near("after_persist_ctrl"); a_ctrl_park=alloc_near("after_io_wait_ctrl")
    def mb(x): return None if x is None else round(x/1048576,1)
    result={
        "events":[e["tag"] for e in events], "n_stats":len(stats),
        "alloc_after_forward_mb":mb(a_forward), "alloc_after_io_wait_kv_mb":mb(a_iowait),
        "kv_parked_delta_mb": (mb(a_forward)-mb(a_iowait)) if (a_forward and a_iowait) else None,
        "alloc_after_persist_ctrl_mb":mb(a_ctrl), "alloc_after_io_wait_ctrl_mb":mb(a_ctrl_park),
        "ctrl_parked_delta_mb": (mb(a_ctrl)-mb(a_ctrl_park)) if (a_ctrl and a_ctrl_park) else None,
    }
    Path(REPO/"artifacts/asplos").mkdir(parents=True, exist_ok=True)
    (REPO/"artifacts/asplos/kv_park_probe.json").write_text(json.dumps(result,indent=2))
    print("\nRESULT="+json.dumps(result,indent=2))
    print("\nVERDICT: real-KV parked =", "YES" if (result["kv_parked_delta_mb"] or 0) > 5 else "NO/UNCLEAR",
          "| control (explicit persist) parked =", "YES" if (result["ctrl_parked_delta_mb"] or 0) > 5 else "NO")
    return 0

if __name__=="__main__": sys.exit(main())
