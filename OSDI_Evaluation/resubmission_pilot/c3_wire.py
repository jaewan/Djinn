"""C3 real public Djinn path and independent CPU-state actor, serial arms.

The diagnostic socket observes worker stores; it never substitutes execution.
No token generation, KV continuation, batch throughput, or pressure claim.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
from multiprocessing.connection import Client, Listener
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import threading
import time

from native_quality import GPT2, REPO, load, prepare, write
sys.path.insert(0,str(REPO))
AUTH=b'r7-local-diagnostic-not-a-security-boundary'
PORT=15994


def stats_server(fn,stop):
    with Listener(('127.0.0.1',PORT),authkey=AUTH) as listener:
        with listener.accept() as conn:
            while not stop.is_set():
                try: cmd=conn.recv()
                except EOFError:break
                if cmd=='stop':conn.send({'stopped':True});stop.set();break
                conn.send(fn(cmd))


def server(arm):
    import torch
    if arm.startswith('actor'):
        from c3_components import CPUStateActor
        # Match the public loader's standard attention implementation.
        from transformers import AutoModelForCausalLM
        model=AutoModelForCausalLM.from_pretrained(GPT2[0],revision=GPT2[1],local_files_only=True,
                    torch_dtype=torch.float16).eval().cuda()
        actor=CPUStateActor(model,torch);stop=threading.Event()
        def command(c):
            kind=c['kind'];owner=c.get('owner','none')
            try:
                if kind=='stats':return {'entries':len(actor.states),'parked_bytes':sum(t.numel()*t.element_size() for t in actor.states.values() if t.device.type=='cpu'),
                    'resident_bytes':sum(t.numel()*t.element_size() for t in actor.states.values() if t.device.type=='cuda'),
                    'physical_host_bytes':sum(t.numel()*t.element_size() for t in actor.states.values() if t.device.type=='cpu'),
                    'physical_device_bytes':sum(t.numel()*t.element_size() for t in actor.states.values() if t.device.type=='cuda'),
                    'attn':model.config._attn_implementation,'dtype':str(next(model.parameters()).dtype),
                    'cuda_allocated':torch.cuda.memory_allocated()}
                if kind=='analysis':
                    outputs={}
                    def step(k,ids=None,layer=None):
                        r=command(dict(kind=k,owner=owner,ids=ids,layers=c['layers'],layer=layer))
                        if 'error' in r:raise RuntimeError(r['error'])
                        return r
                    try:
                        outputs['capture']=step('capture',c['clean_ids'])['logits']
                        captured=command({'kind':'stats'})
                        park=step('park');parked=command({'kind':'stats'})
                        outputs['colleague']=step('forward',c['corrupt_ids'])['logits']
                        for layer in c['layers']:
                            outputs['patch_'+str(layer)]=step('patch',c['corrupt_ids'],layer)['logits']
                    finally:closed=step('close')
                    return dict(outputs=outputs,park=park,worker_parked=parked,
                                worker_captured=captured,close=closed,worker_closed=command({'kind':'stats'}))
                if kind=='park':return {'moved_bytes':actor.park(owner)}
                if kind=='close':actor.close(owner);return {'status':'success'}
                ids=torch.tensor([c['ids']],device='cuda')
                with ExitStack() as stack:
                    if kind=='capture':stack.enter_context(actor.capture(owner,c['layers']))
                    if kind=='patch':stack.enter_context(actor.patch(owner,c['layer']))
                    with torch.no_grad():logits=model(ids,use_cache=True).logits[0,-1].contiguous().cpu()
                return {'logits':logits.numpy().tobytes(),'dtype':'float16'}
            except Exception as exc:return {'error':repr(exc)}
        print('SERVER_READY',flush=True);stats_server(command,stop);return
    import asyncio
    from djinn.server.server import DjinnServer,ServerConfig
    from djinn.server.persistent_state_store import get_persistent_state_store
    from djinn.server.model_cache_v23 import get_model_cache_v23
    stop=threading.Event()
    def observe(_cmd):
        store=get_persistent_state_store();s=store.stats()
        s.update(physical_host_bytes=0,physical_device_bytes=0)
        with store._lock:entries=list(store._entries.values())
        for entry in entries:
            with entry.lock:
                for field,target in [('host_tensor','physical_host_bytes'),('device_tensor','physical_device_bytes')]:
                    t=getattr(entry,field)
                    if t is not None:s[target]+=t.numel()*t.element_size()
        cache=get_model_cache_v23()
        s['models']=[{'attn':getattr(getattr(m,'config',None),'_attn_implementation',None),
                      'dtype':str(next(m.parameters()).dtype)} for m in cache.models.values()]
        s['cuda_allocated']=torch.cuda.memory_allocated()
        return s
    async def run():
        srv=DjinnServer(ServerConfig(node_id='r7-c3',control_port=15990,data_port=15991))
        await srv.start()
        th=threading.Thread(target=stats_server,args=(observe,stop),daemon=True);th.start()
        print('SERVER_READY',flush=True)
        try:
            while not stop.is_set():await asyncio.sleep(.05)
        finally:await srv.stop()
    asyncio.run(run())


def client(arm,refpath,out):
    import numpy as np
    import torch
    assert torch.cuda.device_count()==0,'client must be GPU-free'
    ref=json.loads((refpath/'result.json').read_text());result={'arm':arm,'rows':[],'client_cuda_devices':0,
        'reference_sha256':hashlib.sha256((refpath/'result.json').read_bytes()).hexdigest()}
    if not ref.get('completed') or len(ref['rows'])!=16 or not all(r.get('qualified') for r in ref['rows']):
        raise ValueError('incomplete reference')
    conn=Client(('127.0.0.1',PORT),authkey=AUTH)
    handles={}
    if arm=='djinn':
        import djinn
        import transformers
        djinn.init(server_address='127.0.0.1:15991',auto_connect=True,intercept_huggingface=True)
        model=transformers.AutoModelForCausalLM.from_pretrained(GPT2[0],revision=GPT2[1])
    def rpc(c):conn.send(c);r=conn.recv();return r
    def call(kind,owner,ids=None,layers=None,layer=None):
        if arm.startswith('actor'):
            r=rpc(dict(kind=kind,owner=owner,ids=ids,layers=layers,layer=layer))
            if 'error'in r:raise RuntimeError(r['error'])
            if 'logits'in r:return torch.from_numpy(np.frombuffer(r['logits'],dtype=np.float16).copy())
            return r
        if kind=='park':return {'ack':djinn.signal_phase('IO_WAIT',session_id=owner)}
        if kind=='close':return djinn.close_session(owner)
        with ExitStack() as stack:
            # Stateless model forwards with separately owned activation state.
            # Finalize each execution arena; the captured owner lease survives.
            stack.enter_context(djinn.session(session_id=owner,phase='generic',session_finalize=True))
            stack.enter_context(djinn.last_token_logits())
            caps=[]
            if kind=='capture':
                for l in layers:caps.append((l,stack.enter_context(djinn.capture_activation(model,f'transformer.h.{l}',positions=[-1]))))
            if kind=='patch':stack.enter_context(djinn.patch_activation(model,f'transformer.h.{layer}',handles[(owner,layer)],positions=[-1]))
            # The ghost forward API serializes tensor inputs only. Generic phase
            # prevents retained KV; the worker uses the model's cache default.
            z=model(input_ids=torch.tensor([ids])).logits.detach().reshape(-1).cpu()
            for l,c in caps:handles[(owner,l)]=c.handle
        return z
    # Cold load/plumbing call explicitly outside measured cases.
    start=time.perf_counter();call('forward','warmup',ref['rows'][0]['clean_ids']);result['cold_ms']=(time.perf_counter()-start)*1000
    result['worker_initial']=rpc({'kind':'stats'})
    try:
        for r in ref['rows']:
            owner=f'r7-{arm}-{r["id"]}';row={'id':r['id'],'cost_ms':{},'exact':{},'cost_intervals_ns':{},
                'row_start_monotonic_ns':time.monotonic_ns()};actual={}
            expected={l:torch.load(refpath/r['vectors'][str(l)]['file'],map_location='cpu',weights_only=True) for l in [3,6,9]}
            def timed(name,*args,**kw):
                t=time.monotonic_ns();v=call(*args,**kw);end=time.monotonic_ns()
                row['cost_intervals_ns'][name]=[t,end];row['cost_ms'][name]=(end-t)/1e6;return v
            if arm=='actor_bundled':
                start=time.monotonic_ns()
                bundle=rpc(dict(kind='analysis',owner=owner,clean_ids=r['clean_ids'],corrupt_ids=r['corrupt_ids'],layers=[3,6,9]))
                if 'error' in bundle:raise RuntimeError(bundle['error'])
                actual={k:torch.from_numpy(np.frombuffer(v,dtype=np.float16).copy()) for k,v in bundle.pop('outputs').items()}
                end=time.monotonic_ns();row['cost_intervals_ns']['analysis']=[start,end]
                row['cost_ms']['analysis']=(end-start)/1e6
                row.update(bundle)
            else:
                try:
                    actual['capture']=timed('capture','capture',owner,r['clean_ids'],layers=[3,6,9])
                    row['worker_captured']=rpc({'kind':'stats'})
                    row['park']=timed('park','park',owner)
                    row['worker_parked']=rpc({'kind':'stats'})
                    actual['colleague']=timed('colleague','forward','colleague',r['corrupt_ids'])
                    for l in [3,6,9]:
                        actual['patch_'+str(l)]=timed('patch_'+str(l),'patch',owner,r['corrupt_ids'],layer=l)
                finally:row['close']=timed('close','close',owner)
                row['worker_closed']=rpc({'kind':'stats'})
            row['exact']['capture']=torch.equal(actual['capture'],expected[3]['clean'])
            row['exact']['colleague']=torch.equal(actual['colleague'],expected[3]['corrupt'])
            for l in [3,6,9]:
                z=actual['patch_'+str(l)];row['exact']['patch_'+str(l)]=torch.equal(z,expected[l]['patched'])
                row.setdefault('max_abs_error',{})[str(l)]=float((z.float()-expected[l]['patched'].float()).abs().max())
            # Refusal and hook cleanup are outside measured analysis intervals.
            try:
                call('patch',owner,r['corrupt_ids'],layer=3)
                row['stale_patch_refused']=False
            except Exception as exc:
                row.update(stale_patch_refused=True,stale_patch_error=repr(exc))
            z=call('forward','post_close',r['corrupt_ids']);actual['post_close']=z
            row['exact']['post_close']=torch.equal(z,expected[3]['corrupt'])
            path=out/f'actual_case{r["id"]:02d}.pt';torch.save(actual,path)
            row['actual_file']=path.name;row['actual_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
            row['qualified']=all(row['exact'].values()) and row['worker_parked'].get('parked_bytes')==4608 and row['worker_closed']['entries']==0
            row['qualified']=row['qualified'] and row['stale_patch_refused']
            result['rows'].append(row);write(out,result);print(json.dumps(row),flush=True)
        result['completed']=True;result['all_qualified']=all(r['qualified'] for r in result['rows'])
    except BaseException as exc:result.update(completed=False,error=repr(exc));write(out,result);raise
    finally:
        if arm=='djinn':djinn.close_session('colleague')
        conn.send('stop');conn.recv();conn.close()
    write(out,result)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('role',choices=['server','client','run']);ap.add_argument('--arm',choices=['actor','actor_bundled','djinn'],required=True)
    ap.add_argument('--reference',type=Path);ap.add_argument('--out',type=Path);a=ap.parse_args()
    if a.role=='server':return server(a.arm)
    if a.role=='client':return client(a.arm,a.reference,a.out)
    provenance=prepare(a.out)
    (a.out/'provenance.json').write_text(json.dumps(provenance,indent=2))
    shutil.copy2(Path(__file__).with_name('c3_components.py'),a.out/'executed_source'/'c3_components.py')
    for p in [15990,15991,15992,15993,15994]:
        with socket.socket() as s:
            # Match the listener's reuse policy; a finished connection in
            # TIME_WAIT is not a competing server. Live listeners still refuse.
            s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            s.bind(('127.0.0.1',p))
    env=dict(os.environ,PYTHONPATH=str(REPO),GENIE_CONTROL_PORT='15990',GENIE_DATA_PORT='15991')
    with (a.out/'worker.log').open('x') as log:
        child=subprocess.Popen([sys.executable,__file__,'server','--arm',a.arm],env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            deadline=time.monotonic()+180
            while 'SERVER_READY' not in (a.out/'worker.log').read_text():
                if child.poll() is not None or time.monotonic()>deadline:raise RuntimeError('server failed to become ready')
                time.sleep(.1)
            ce=dict(env,CUDA_VISIBLE_DEVICES='',GENIE_CONTROL_PORT='15992',GENIE_DATA_PORT='15993')
            subprocess.run([sys.executable,__file__,'client','--arm',a.arm,'--reference',str(a.reference),'--out',str(a.out)],
                           env=ce,check=True,timeout=300)
            child.wait(timeout=30)
        finally:
            if child.poll() is None:
                child.terminate()
                try:child.wait(timeout=10)
                except subprocess.TimeoutExpired:child.kill();child.wait()

if __name__=='__main__':main()
