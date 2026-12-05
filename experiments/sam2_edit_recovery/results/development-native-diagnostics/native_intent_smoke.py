from contextlib import contextmanager
from pathlib import Path
import hashlib, json, sys
sys.path.insert(0, '/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam2_edit_recovery_20261205/experiments/sam2_edit_recovery')
import torch
from native_worker import NativeWorker
class Hooks:
 def __init__(self): self.fail=False; self.events=[]
 @contextmanager
 def scope(self,*a): yield
 def point(self,stage):
  if self.fail:
   self.fail=False
   raise RuntimeError('injected')
 def capture(self,*a): pass
 def event(self,*a): self.events.append(a)
class Predictor:
 def init_state(self,*a,**k): return {'video_height':2,'video_width':2,'num_frames':2,'obj_ids':[]}
 def add_new_points_or_box(self,state,frame,obj,points,labels,clear_old_points):
  state['obj_ids']=[obj]
  return frame,[obj],torch.ones(1,1,2,2)
 def propagate_in_video(self,state,start_frame_idx):
  for frame in range(2): yield frame,state['obj_ids'],torch.ones(1,1,2,2)
h=Hooks(); w=NativeWorker(Predictor(),{'alice':'unused'},incarnation='i',reply_budget=999999,hooks=h,device='cpu',offload_video_to_cpu=False,offload_state_to_cpu=False)
def req(op,sid,attempt,base,payload):
 return w.handle({'op':op,'worker_incarnation':'i','session_id':sid,'session_epoch':1,'attempt':attempt,'base_revision':base,'payload':payload,'payload_digest':hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()})
def eq(x,code): assert x.get('code')==code, x
payload={'frame':0,'object_id':2,'points':[[1,1]],'labels':[1],'clear_old_points':True}
altered={**payload,'points':[[1,0]]}
assert req('open','abort','open',0,{'video':'alice'})['status']=='ok'
h.fail=True
eq(req('edit','abort','a',0,payload),'execution_aborted')
eq(req('edit','abort','a',0,altered),'attempt_conflict')
assert req('edit','abort','a',0,payload)['status']=='ok'
assert req('open','budget','open',0,{'video':'alice','reply_budget':0})['status']=='ok'
eq(req('edit','budget','r',0,payload),'reply_budget_exhausted')
eq(req('edit','budget','r',0,altered),'attempt_conflict')
eq(req('edit','budget','r',0,payload),'reply_budget_exhausted')
w.MAX_INTENTS=2
eq(req('edit','budget','fresh',0,payload),'intent_budget_exhausted')
assert req('close','budget','close',0,{})['status']=='ok'
assert req('close','budget','close',0,{})['status']=='ok'
print('PASS: aborted and budget-refused identity conflicts; identical retries eligible; bounded-table refusal and close/replay at capacity')
