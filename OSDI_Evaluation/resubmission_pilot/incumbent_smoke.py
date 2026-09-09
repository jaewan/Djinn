"""Runtime/ABI smoke only; no model or serving qualification."""
import importlib.metadata
import json
import torch
out={'torch':torch.__version__,'cuda':torch.version.cuda,
     'vllm':importlib.metadata.version('vllm'),'lmcache':importlib.metadata.version('lmcache')}
try:
    import vllm
    import lmcache
    x=torch.ones((16,16),device='cuda');y=x@x;torch.cuda.synchronize()
    out.update(device=torch.cuda.get_device_name(0),matmul_correct=bool((y==16).all()))
    import lmcache.cuda_ops
    out['native_extension_import']=True
except BaseException as exc:
    out['error']=repr(exc);print(json.dumps(out),flush=True);raise
print(json.dumps(out),flush=True)
