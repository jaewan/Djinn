"""Bounded synthetic mixed-QoS GPU dispatch probe; not an LLM SLO benchmark.

Run under the repository's GPU/host resource locks. Fixed arrivals and CUDA
matrix multiplies expose priority/aging tradeoffs without claiming model speed.
"""
import asyncio
import json
import math
import time
import torch
from djinn.server.qos.basic_scheduler import BasicQosScheduler, QoSClass
from djinn.server.gpu_serialization import gpu_execution_guard
from djinn.server.completion_safe_launch import run_completion_safe


def percentile(values, q):
    return sorted(values)[max(0, math.ceil(len(values)*q)-1)]


async def trial(aging, repeat, a, b, out):
    scheduler = BasicQosScheduler(1, escalation_delay_ms=20, aging_enabled=aging)
    rows = []
    start = time.monotonic()
    # Saturated finite arrival trace: older batch plus continuing realtime work.
    trace = [(0., 'interactive')] + [(0.001, 'batch')]*6 + [(.002+i*.001, 'realtime') for i in range(24)]
    async def request(index, arrival, qos):
        await asyncio.sleep(max(0, start+arrival-time.monotonic()))
        submitted = time.monotonic()
        async def execute():
            dispatched = time.monotonic()
            async with gpu_execution_guard(phase='qos_probe'):
                def launch():
                    for _ in range(32):
                        torch.mm(a, b, out=out)
                await run_completion_safe(launch, lambda: torch.cuda.synchronize(0), cuda_device=torch.device('cuda:0'))
            completed = time.monotonic()
            rows.append(dict(index=index, qos=qos, queue_ms=(dispatched-submitted)*1000,
                             latency_ms=(completed-submitted)*1000, arrival_ms=(submitted-start)*1000))
        await scheduler.run(QoSClass(qos), execute, {'execution_phase':'decode' if qos=='realtime' else 'prefill'}, completion_safe=True)
    await asyncio.gather(*(request(i,*item) for i,item in enumerate(trace)))
    return dict(aging=aging, repeat=repeat, rows=rows,
                summary={q:dict(completed=len(r), queue_p99_ms=percentile([x['queue_ms'] for x in r],.99),
                                  latency_p99_ms=percentile([x['latency_ms'] for x in r],.99))
                         for q in ['realtime','interactive','batch'] if (r:=[x for x in rows if x['qos']==q])})


async def main():
    torch.manual_seed(0)
    a=torch.randn(1024,1024,device='cuda',dtype=torch.float16)
    b=torch.randn_like(a)
    out=torch.empty_like(a)
    for _ in range(32):
        torch.mm(a,b,out=out)
    torch.cuda.synchronize()
    await trial(False, -1, a, b, out)  # warm the completion worker and cuBLAS handle
    await trial(True, -1, a, b, out)
    results=[]
    for repeat in range(4):
        for aging in ([False,True] if repeat%2==0 else [True,False]):
            results.append(await trial(aging,repeat,a,b,out))
    print(json.dumps(dict(device=torch.cuda.get_device_name(),work='32 FP16 1024x1024 matmuls/request',
                         scope='synthetic scheduler tradeoff, not LLM SLO',results=results),indent=2))

if __name__=='__main__':
    asyncio.run(main())
