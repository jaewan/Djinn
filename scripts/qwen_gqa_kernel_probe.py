"""A40 kernel attribution only: expanded KV versus native SDPA GQA.

Run under the GPU resource lock after server jobs exit. Does not alter a model.
"""
import json
import time
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa
from transformers.models.qwen2.modeling_qwen2 import repeat_kv


def main():
    torch.manual_seed(731)
    rows=[]
    for batch in [1,2,4,8]:
        q=torch.randn(batch,28,1,128,device='cuda',dtype=torch.float16)
        k=torch.randn(batch,4,16384,128,device='cuda',dtype=torch.float16)
        v=torch.randn_like(k)
        def expanded():return sdpa(q,repeat_kv(k,7),repeat_kv(v,7))
        def native():return sdpa(q,k,v,enable_gqa=True)
        expected=expanded();actual=native()
        torch.testing.assert_close(actual,expected,rtol=.01,atol=2e-4)
        samples={}
        for name,call in [('expanded',expanded),('native',native)]:
            for _ in range(5):call()
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            before=torch.cuda.memory_allocated()
            start=time.perf_counter()
            for _ in range(100):call()
            torch.cuda.synchronize()
            samples[name]=dict(ms_per_call=(time.perf_counter()-start)*10,
                                peak_extra_bytes=torch.cuda.max_memory_allocated()-before)
        rows.append(dict(batch=batch,samples=samples,max_abs_error=(actual-expected).abs().max().item()))
    print(json.dumps(dict(torch=torch.__version__,device=torch.cuda.get_device_name(),rows=rows),indent=2))

if __name__=='__main__':main()
