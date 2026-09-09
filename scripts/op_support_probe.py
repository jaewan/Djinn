"""Op-support probe for the client materialize -> worker subgraph path.

For each captured op it classifies the CURRENT (pre-fix) end-to-end behavior:
  OK           materialized and matches a CPU reference
  REFUSED      raised a clear error fast (the desired fail-closed behavior)
  SILENT_WRONG materialized but wrong shape/values (Defect 1: silent pass-through)
  HANG         no result before the wall-clock timeout (Defect 2: no fail-fast)

Each op runs in its OWN client subprocess with a hard wall-clock kill, and the
client's internal GENIE_OPERATION_TIMEOUT is lowered, so a 300s worker hang costs
seconds. Server boots once on GPU 0. This is the regression gate for the frozen
fix (unsupported ops must move HANG/SILENT_WRONG -> REFUSED) and the paper's
scoped op-support matrix.
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SC, SD, CC, CD = 15900, 15901, 15902, 15903   # distinct in-band block
WALL = 25          # outer per-op kill (s)
INNER_TIMEOUT = 8  # client GENIE_OPERATION_TIMEOUT (s)

# op name -> (build expr on remote tensor `x`(1D,64) / `x2`(2D,8x8) / `w`(8x8),
#             reference lambda on the SAME cpu tensors)
OPS = [
    ("mul",       "x * 2",                     lambda x,x2,w: x*2),
    ("add",       "x + x",                     lambda x,x2,w: x+x),
    ("matmul",    "x2 @ w",                    lambda x,x2,w: x2 @ w),
    ("gelu",      "__import__('torch').nn.functional.gelu(x)", lambda x,x2,w: __import__('torch').nn.functional.gelu(x)),
    ("getitem",   "x[:4]",                     lambda x,x2,w: x[:4]),
    ("reshape",   "x.reshape(8, 8)",           lambda x,x2,w: x.reshape(8,8)),
    ("transpose", "x2.t()",                    lambda x,x2,w: x2.t()),
    ("sum",       "x.sum()",                   lambda x,x2,w: x.sum()),
    ("relu",      "__import__('torch').relu(x - 0.5)", lambda x,x2,w: __import__('torch').relu(x-0.5)),
    ("softmax",   "__import__('torch').softmax(x, -1)", lambda x,x2,w: __import__('torch').softmax(x,-1)),
    ("div",       "x / 2",                     lambda x,x2,w: x/2),
    ("sub",       "x - x",                     lambda x,x2,w: x-x),
    ("cat",       "__import__('torch').cat([x, x])", lambda x,x2,w: __import__('torch').cat([x,x])),
]

SERVER = r'''
import asyncio, os, json
async def main():
    import torch
    from djinn.server.server import DjinnServer, ServerConfig
    s = DjinnServer(ServerConfig(node_id="opsprobe",
        control_port=int(os.environ["GENIE_CONTROL_PORT"]),
        data_port=int(os.environ["GENIE_DATA_PORT"])))
    await s.start(); print("SERVER_READY", flush=True)
    try: await asyncio.sleep(float(os.environ.get("HOLD","900")))
    finally: await s.stop()
asyncio.run(main())
'''

CLIENT = r'''
import json, os, torch, djinn
r = djinn.init(server_address=os.environ["DJINN_SERVER_ADDRESS"], auto_connect=True)
if r.get("status") != "success":
    print("RES=" + json.dumps({"status":"init_fail","detail":r.get("error")})); raise SystemExit(0)
x  = torch.ones(64, device="remote_accelerator:0")
x2 = torch.ones(8, 8, device="remote_accelerator:0")
w  = torch.ones(8, 8, device="remote_accelerator:0")
try:
    program = eval(os.environ["OP_EXPR"])
    out = program.materialize() if hasattr(program, "materialize") else program
    out = out.cpu() if hasattr(out, "cpu") else out
    print("RES=" + json.dumps({"status":"materialized",
        "shape": list(out.shape), "sum": float(out.float().sum())}))
except BaseException as e:
    print("RES=" + json.dumps({"status":"error","detail":"%s: %s" % (type(e).__name__, e)}))
'''

def reference(fn):
    import torch
    x, x2, w = torch.ones(64), torch.ones(8,8), torch.ones(8,8)
    r = fn(x, x2, w)
    return list(r.shape), float(r.float().sum())

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--report", default="artifacts/asplos/op_support"); a=ap.parse_args()
    outdir = REPO / a.report if not os.path.isabs(a.report) else Path(a.report); outdir.mkdir(parents=True, exist_ok=True)
    base = os.environ.copy(); base["PYTHONPATH"]=str(REPO); base["HF_HUB_OFFLINE"]="1"; base["PYTHONUNBUFFERED"]="1"
    senv = dict(base); senv.update({"CUDA_VISIBLE_DEVICES":"0","GENIE_CONTROL_PORT":str(SC),"GENIE_DATA_PORT":str(SD),"GENIE_DIAGNOSTICS_HOST":"127.0.0.1","HOLD":"900"})
    srv = subprocess.Popen([sys.executable,"-c",SERVER], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=senv, cwd=str(REPO))
    rows = []
    try:
        t=time.time(); ready=False
        while time.time()-t < 120:
            ln = srv.stdout.readline()
            if not ln: break
            if "SERVER_READY" in ln: ready=True; break
        if not ready: print("server not ready"); return 2
        for name, expr, ref in OPS:
            refshape, refsum = reference(ref)
            cenv = dict(base); cenv.update({"CUDA_VISIBLE_DEVICES":"","GENIE_CONTROL_PORT":str(CC),"GENIE_DATA_PORT":str(CD),
                "DJINN_SERVER_ADDRESS":f"127.0.0.1:{SD}","OP_EXPR":expr,"GENIE_OPERATION_TIMEOUT":str(INNER_TIMEOUT)})
            t0=time.time()
            try:
                p = subprocess.run([sys.executable,"-c",CLIENT], capture_output=True, text=True, timeout=WALL, env=cenv, cwd=str(REPO))
                dt=time.time()-t0
                line = next((l for l in p.stdout.splitlines() if l.startswith("RES=")), None)
                if line is None:
                    verdict, detail = "HANG_OR_CRASH", (p.stderr[-200:] or "no RES line")
                else:
                    res = json.loads(line[4:])
                    if res["status"]=="materialized":
                        ok = (res["shape"]==refshape) and (abs(res["sum"]-refsum) < 1e-3)
                        verdict = "OK" if ok else "SILENT_WRONG"
                        detail = f"got shape={res['shape']} sum={res['sum']:.3f} vs ref shape={refshape} sum={refsum:.3f}"
                    else:
                        verdict, detail = "REFUSED", res.get("detail","")
            except subprocess.TimeoutExpired:
                dt=time.time()-t0; verdict, detail = "HANG", f">{WALL}s wall (inner timeout {INNER_TIMEOUT}s did not fail-fast)"
            rows.append({"op":name,"verdict":verdict,"seconds":round(dt,1),"detail":detail})
            print(f"  {name:<10} {verdict:<14} {dt:5.1f}s  {detail[:70]}", flush=True)
    finally:
        srv.terminate()
        try: srv.wait(timeout=30)
        except subprocess.TimeoutExpired: srv.kill()
    summary={"head": os.environ.get("PROBE_HEAD","?"),"wall_s":WALL,"inner_timeout_s":INNER_TIMEOUT,"rows":rows,
        "supported":[r["op"] for r in rows if r["verdict"]=="OK"],
        "silent_wrong":[r["op"] for r in rows if r["verdict"]=="SILENT_WRONG"],
        "hang":[r["op"] for r in rows if r["verdict"].startswith("HANG")],
        "refused":[r["op"] for r in rows if r["verdict"]=="REFUSED"]}
    (outdir/"summary.json").write_text(json.dumps(summary, indent=2))
    print("\nSUPPORTED:", summary["supported"]); print("SILENT_WRONG:", summary["silent_wrong"])
    print("HANG:", summary["hang"]); print("REFUSED:", summary["refused"])
    print("wrote", outdir/"summary.json")
    return 0

if __name__=="__main__": sys.exit(main())
