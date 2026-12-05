import base64, hashlib, json, os, sys, tempfile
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
log='/tmp/native_sam2_smoke.jsonl'; Path(log).unlink(missing_ok=True)
hooks=Hooks(log); hooks.instrument(predictor)
videos={name:f'/tmp/djinn-sam2-recovery-inputs/{name}' for name in ('alice','bob')}
w=NativeWorker(predictor,videos,incarnation='smoke',reply_budget=32*1024*1024,hooks=hooks,device='cpu',offload_video_to_cpu=False,offload_state_to_cpu=False)
def call(op, session, attempt, rev, payload, epoch=1):
 digest=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
 return w.handle(dict(op=op,worker_incarnation='smoke',session_id=session,session_epoch=epoch,attempt=attempt,base_revision=rev,payload=payload,payload_digest=digest))
def check(resp, h):
 assert resp['status']=='ok',resp
 assert hashlib.sha256(base64.b64decode(resp['mask_b64'])).hexdigest()==h
alice=json.loads((exp/'protocol.json').read_text())['users']['alice']; refs=json.loads((exp/'results/oracle_cpu.json').read_text())['references']
assert call('open','alice','open',0,{'video':'alice'})['status']=='ok'
initial=call('edit','alice','i',0,alice['initial']); check(initial,refs['alice_single']['edit_1_preview']['mask_sha256'])
correct=call('edit','alice','c',1,alice['correction']); check(correct,refs['alice_single']['edit_2_preview']['mask_sha256'])
before=sum(x['event']=='decoder_call' for x in map(json.loads,Path(log).read_text().splitlines()))
retry=call('edit','alice','c',1,alice['correction']); assert retry==correct
after=sum(x['event']=='decoder_call' for x in map(json.loads,Path(log).read_text().splitlines()))
assert before==after
tracked=call('track','alice','track',2,{'start_frame':0}); assert tracked['revision']==3
for frame in tracked['frames']: check({'status':'ok',**frame},refs['alice_single'][f"tracked_frame_{frame['frame']}"]['mask_sha256'])
changed=dict(alice['correction']);changed['labels']=[1,1]
assert call('edit','alice','c',1,changed)['code']=='attempt_conflict'
assert call('close','alice','close',3,{})['status']=='ok'
assert call('open','budget','o',0,{'video':'alice','reply_budget':1000000})['status']=='ok'
assert call('edit','budget','i',0,alice['initial'])['status']=='ok'
assert call('edit','budget','c',1,alice['correction'])['code']=='reply_budget_exhausted'
print('native direct real SAM smoke: PASS; lost-reply retry added 0 decoder calls; tracking and budget PASS')
