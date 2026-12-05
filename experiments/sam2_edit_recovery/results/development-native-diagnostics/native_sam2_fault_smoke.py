import base64, hashlib, json, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
root=Path('/home/anna_yoon/Djinn_asplos_A40_handoff_20260810')
exp=root/'sam2_edit_recovery_20261205/experiments/sam2_edit_recovery'
assets=root/'Djinn_v4_integrated_data_plane/artifacts/asplos/sam2_assets'
sys.path[:0]=[str(exp),str(assets/'sam2')]
import torch
from sam2.build_sam import build_sam2_video_predictor
from harness_support import Hooks
from native_worker import NativeWorker
torch.set_num_threads(2); torch.set_num_interop_threads(1); torch.manual_seed(0)
predictor=build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_t.yaml',str(assets/'checkpoints/sam2.1_hiera_tiny.pt'),device='cpu')
log='/tmp/native_sam2_fault_smoke.jsonl'; Path(log).unlink(missing_ok=True)
hooks=Hooks(log); hooks.instrument(predictor)
w=NativeWorker(predictor,{u:f'/tmp/djinn-sam2-recovery-inputs/{u}' for u in ('alice','bob')},incarnation='smoke',reply_budget=32*1024*1024,hooks=hooks,device='cpu',offload_video_to_cpu=False,offload_state_to_cpu=False)
def call(op, sid, attempt=None, rev=None, payload=None, epoch=1):
 r={'op':op,'worker_incarnation':'smoke','session_id':sid,'session_epoch':epoch}
 if attempt is not None: r.update(attempt=attempt,base_revision=rev,payload=payload,payload_digest=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest())
 return w.handle(r)
def ok(resp):
 assert resp['status']=='ok',resp
 return resp
def mh(item): return hashlib.sha256(base64.b64decode(item['mask_b64'])).hexdigest()
users=json.loads((exp/'protocol.json').read_text())['users']; a=users['alice']; refs=json.loads((exp/'results/oracle_cpu.json').read_text())['references']
def init(sid):
 ok(call('open',sid,'open',0,{'video':'alice'})); ok(call('edit',sid,'initial',0,a['initial']))
def observe_initial(sid, epoch=1):
 obs=ok(call('observe',sid,epoch=epoch)); assert obs['revision']==1
 for frame in obs['frames']: assert mh(frame)==refs['alice_initial_only'][f"tracked_frame_{frame['frame']}"]['mask_sha256']
def assert_single(resp): assert mh(ok(resp))==refs['alice_single']['edit_2_preview']['mask_sha256']
init('aborts')
for stage in ('post_prompt','candidate'):
 hooks.arm('aborts',stage,stage,'abort')
 out=call('edit','aborts',stage,1,a['correction']); assert out['code']=='execution_aborted',out
 observe_initial('aborts')
assert_single(call('edit','aborts','recover',1,a['correction']))
init('race')
with ThreadPoolExecutor(max_workers=2) as pool:
 fs=[pool.submit(call,'edit','race','same',1,a['correction']) for _ in range(2)]
 x,y=(f.result() for f in fs)
assert x==y and x['revision']==2
records=[json.loads(v) for v in Path(log).read_text().splitlines()]
assert sum(e['event']=='decoder_call' and e.get('session_id')=='race' and e.get('attempt')=='same' for e in records)==1
init('stale')
hooks.arm('stale','old','candidate','pause')
with ThreadPoolExecutor(max_workers=1) as pool:
 f=pool.submit(call,'edit','stale','old',1,a['correction'])
 assert hooks.wait_reached('stale','old','candidate',60)
 rev=ok(call('revoke','stale')); assert rev['session_epoch']==2 and rev['revision']==1
 hooks.release('stale','old','candidate')
 old=f.result(); assert old['code']=='stale_owner',old
observe_initial('stale',2)
assert_single(call('edit','stale','new',1,a['correction'],epoch=2))
print('native real SAM fault smoke: PASS; post-prompt/candidate aborts, observed old masks, duplicate race, stale owner + recovery')
