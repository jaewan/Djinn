"""Prefill activation-spike diagnostic (is the ~13 GB per-prefill VRAM a Djinn
artifact or physics?).

Run B/C measured that a 2048-token Llama-2-7B prefill drives peak VRAM so high that
weights + one prefill + active KV OOMs both arms at N~=22 -- so the parking win is
masked by the prefill spike, not KV residency. A 2048-token 7B *inference* prefill
should need well under 1 GB of transient activation with fused/flash attention; a
materialized attention-score path (32 layers x 32 heads x L^2 x 2 B = 8.6 GB at
L=2048) or retained all-layer hidden states would explain a ~13 GB spike -- i.e. a
self-inflicted artifact.

This boots the production DjinnServer, loads the model ONCE, then runs a single
prefill in a FRESH session at L in {128,512,1024,2048,3072}, reading the worker's
peak torch.cuda.memory_allocated across each prefill window. Reported:
  baseline_gb      -- resident after load, before any prefill (weights + tiny)
  spike_gb(L)      -- peak_during_prefill(L) - baseline
  scaling          -- spike vs L: ~L^2 => materialized attention (artifact);
                      ~L => retained hidden states; flat/small => not the bottleneck
Also runs L=2048 with last-token-logits reduction (Fix B) to isolate the
full-sequence-logits contribution.

Run on a free GPU under host+gpu flock:
  flock -s /tmp/djinn-resource-locks/host-performance.lock \\
    flock -x /tmp/djinn-resource-locks/gpuN.lock \\
    python scripts/asplos_prefill_spike_probe.py --server-cuda N
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SC, SD, CC, CD = 15980, 15981, 15982, 15983

SERVER = r'''
import asyncio, os, time, json
async def main():
    import torch
    from djinn.server.server import DjinnServer, ServerConfig
    s = DjinnServer(ServerConfig(node_id="prefill-spike",
        control_port=int(os.environ["GENIE_CONTROL_PORT"]),
        data_port=int(os.environ["GENIE_DATA_PORT"])))
    await s.start()
    async def mon():
        prev=None
        while True:
            st={"t":time.time()}
            if torch.cuda.is_available():
                st["alloc"]=int(torch.cuda.memory_allocated(0))
                st["reserved"]=int(torch.cuda.memory_reserved(0))
            k=st.get("alloc")
            if k!=prev: print("STAT="+json.dumps(st),flush=True); prev=k
            await asyncio.sleep(0.02)
    t=asyncio.create_task(mon())
    print("SERVER_READY",flush=True)
    try: await asyncio.sleep(1200)
    finally: t.cancel(); await s.stop()
asyncio.run(main())
'''

CLIENT = r'''
import json, os, time, sys, asyncio, torch, djinn
def emit(tag, **k): print("EVENT="+json.dumps({"tag":tag,"t":time.time(),**k}),flush=True)
djinn.init(server_address=os.environ["DJINN_SERVER_ADDRESS"], auto_connect=True, intercept_huggingface=True)
import transformers
MID=os.environ["DJINN_MODEL_ID"]
model=transformers.AutoModelForCausalLM.from_pretrained(MID)
# load/register once
with djinn.session(session_id="spike-warmup", session_finalize=True):
    _=model(input_ids=torch.tensor([[1,2,3,4]],dtype=torch.long))
time.sleep(1.0)
emit("loaded")
time.sleep(1.0)
LENS=[128,512,1024,2048,3072]
for i,L in enumerate(LENS):
    ids=torch.arange(1,L+1,dtype=torch.long).unsqueeze(0)%20000+1
    sid="spike-L%d"%L
    time.sleep(0.8)
    emit("before_%d"%L, L=L)
    with djinn.session(session_id=sid, session_finalize=True):
        _=model(input_ids=ids, attention_mask=torch.ones_like(ids))
    emit("after_%d"%L, L=L)
    time.sleep(0.8)
# L=2048 with last-token logits reduction (Fix B), if available
try:
    time.sleep(0.8); emit("before_2048_lasttok", L=2048)
    ids=torch.arange(1,2049,dtype=torch.long).unsqueeze(0)%20000+1
    with djinn.session(session_id="spike-2048-lt", session_finalize=True):
        ctx=getattr(djinn,"last_token_logits",None)
        if ctx is not None:
            with ctx():
                _=model(input_ids=ids, attention_mask=torch.ones_like(ids))
        else:
            _=model(input_ids=ids, attention_mask=torch.ones_like(ids))
    emit("after_2048_lasttok", L=2048)
    time.sleep(0.8)
except Exception as e:
    emit("lasttok_err", err=repr(e))
print("CLIENT_DONE=1",flush=True)
from djinn.backend.runtime.initialization import shutdown as _sd
asyncio.run(_sd())
'''

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--server-cuda",default="0")
    ap.add_argument("--model-id",default="NousResearch/Llama-2-7b-hf")
    ap.add_argument("--report",default=None); a=ap.parse_args()
    base=os.environ.copy()
    # resolve HF cache
    root=None
    for r in (os.environ.get("HF_HUB_CACHE"), os.path.expanduser("~/.cache/huggingface/hub")):
        if r and (Path(r)/("models--"+a.model_id.replace("/","--"))/"snapshots").is_dir(): root=r; break
    if root: base.update({"HF_HUB_OFFLINE":"1","HF_HUB_CACHE":root,"HF_HOME":str(Path(root).parent),"TRANSFORMERS_CACHE":root})
    base["PYTHONPATH"]=str(REPO); base["PYTHONUNBUFFERED"]="1"
    senv=dict(base); senv.update({"CUDA_VISIBLE_DEVICES":a.server_cuda,"GENIE_CONTROL_PORT":str(SC),
        "GENIE_DATA_PORT":str(SD),"GENIE_DIAGNOSTICS_HOST":"127.0.0.1"})
    srv=subprocess.Popen([sys.executable,"-c",SERVER],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=senv,cwd=str(REPO))
    stats=[]; events=[]
    import select
    try:
        t=time.time(); ready=False
        while time.time()-t<180:
            ln=srv.stdout.readline()
            if not ln: break
            if ln.startswith("STAT="): stats.append(json.loads(ln[5:]))
            if "SERVER_READY" in ln: ready=True; break
        if not ready: print("server not ready"); return 2
        cenv=dict(base); cenv.update({"CUDA_VISIBLE_DEVICES":"","GENIE_CONTROL_PORT":str(CC),"GENIE_DATA_PORT":str(CD),
            "DJINN_SERVER_ADDRESS":f"127.0.0.1:{SD}","DJINN_MODEL_ID":a.model_id,
            "DJINN_MODEL_REGISTRATION_TIMEOUT_S":"900"})
        cp=subprocess.Popen([sys.executable,"-c",CLIENT],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=cenv,cwd=str(REPO))
        deadline=time.time()+900
        while time.time()<deadline:
            ln=cp.stdout.readline()
            if ln:
                if ln.startswith("EVENT="): events.append(json.loads(ln[6:])); print(ln.strip())
                elif ln.startswith("CLIENT_DONE"): break
                elif ln.startswith("CLIENT") or "Error" in ln or "Traceback" in ln: print(ln.rstrip())
            while True:
                r,_,_=select.select([srv.stdout],[],[],0)
                if not r: break
                s=srv.stdout.readline()
                if s and s.startswith("STAT="): stats.append(json.loads(s[5:]))
                else: break
            if cp.poll() is not None and not ln: break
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

    def et(tag):
        xs=[e["t"] for e in events if e["tag"]==tag]; return xs[0] if xs else None
    def peak_between(a_tag,b_tag):
        ta,tb=et(a_tag),et(b_tag)
        if ta is None or tb is None: return None
        w=[s.get("alloc") for s in stats if ta<=s["t"]<=tb and s.get("alloc") is not None]
        return max(w) if w else None
    def alloc_at(tag):
        t=et(tag)
        if t is None: return None
        c=[s for s in stats if s["t"]>=t]; return c[0].get("alloc") if c else None
    def gb(x): return None if x is None else round(x/1e9,2)

    baseline=alloc_at("loaded")
    res={"baseline_gb":gb(baseline),"model_id":a.model_id,"spikes":{}}
    for L in (128,512,1024,2048,3072):
        pk=peak_between("before_%d"%L,"after_%d"%L)
        res["spikes"][str(L)]={"peak_gb":gb(pk),
            "spike_gb": (gb(pk-baseline) if (pk and baseline) else None)}
    pk_lt=peak_between("before_2048_lasttok","after_2048_lasttok")
    res["spike_2048_lasttok_gb"]= gb(pk_lt-baseline) if (pk_lt and baseline) else None
    outdir=Path(a.report) if a.report else REPO/"artifacts/asplos/prefill_spike"
    outdir.mkdir(parents=True,exist_ok=True)
    (outdir/"result.json").write_text(json.dumps({"result":res,"events":[e["tag"] for e in events]},indent=2))
    print("\nRESULT="+json.dumps(res,indent=2))
    # scaling read
    s2048=res["spikes"]["2048"]["spike_gb"]; s1024=res["spikes"]["1024"]["spike_gb"]
    if s2048 and s1024 and s1024>0:
        ratio=s2048/s1024
        print("\nSPIKE(2048)/SPIKE(1024) = %.2f  (=>~4 means L^2 attention-scores artifact; ~2 means L hidden-states; ~1 flat)"%ratio)
    return 0

if __name__=="__main__": sys.exit(main())
