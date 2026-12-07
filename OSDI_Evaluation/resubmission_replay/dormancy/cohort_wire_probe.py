"""Matched resident-state wire experiment. No simulated registration or executor.

Uses the shipped server and cached immutable Qwen checkpoint. This is a new
burst-arrival experiment, not a reproduction of an unavailable historical plan.
Client remains CPU-only; startup and model registration are timed separately.
"""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import struct
import time

from .arm_djinn import _LiveDjinn
from .workload import Workload, percentile
from .driver import session_prompt


async def execute(port, fingerprint, session, ids, steps, projection, logits_path=None):
    import torch
    from djinn.core.model_execution_serializer import ModelExecutionSerializer as Codec
    payload=Codec.serialize_execute_request(fingerprint, {'input_ids':torch.tensor([ids])},
        extra_metadata=dict(session_id=session, epoch=1, execution_phase='llm_prefill',
            session_prompt='full',use_generate=True,max_new_tokens=steps,do_sample=False,
            stop_on_eos=False,generation_response=True,generation_projection=projection,
            exactness='tolerance'))  # batched decode is the tolerance tier (6 Dec 2026)
    start=time.perf_counter()
    reader,writer=await asyncio.open_connection('127.0.0.1',port)
    try:
        writer.write(bytes([6])+struct.pack('>Q',len(payload))+payload)
        await writer.drain()
        kind=(await reader.readexactly(1))[0]
        size=struct.unpack('>Q',await reader.readexactly(8))[0]
        data=await reader.readexactly(size)
        finished=time.perf_counter()
        if kind==255:
            from djinn.core.secure_serializer import SecureSerializer
            return dict(status='error',error=SecureSerializer.deserialize_response(data),seconds=finished-start)
        result,metrics,status,*rest=Codec.deserialize_execute_response(data)
        if torch.is_tensor(result) and logits_path is not None:
            import numpy as np
            logits_path.parent.mkdir(parents=True,exist_ok=True)
            np.save(logits_path,result.contiguous().numpy(),allow_pickle=False)
        return dict(status=status,message=rest[0] if rest else None,metrics=metrics,seconds=finished-start,
                    logits_path=str(logits_path) if logits_path is not None else None,
                    logits_shape=list(result.shape) if torch.is_tensor(result) else None,
                    logits_sha256=hashlib.sha256(result.contiguous().numpy().tobytes()).hexdigest()
                                  if torch.is_tensor(result) else None)
    finally:
        writer.close()
        await writer.wait_closed()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--cohort',choices=['on','off'],required=True)
    parser.add_argument('--sizes',default='1,2,8')
    parser.add_argument('--turns',type=int,default=3)
    parser.add_argument('--steps',type=int,default=32)
    parser.add_argument('--projection',default='qwen2_last_position_v1')
    parser.add_argument('--offloop', action='store_true', help='Explicit completion-safe launch qualification')
    parser.add_argument('--suffix-tokens',type=int,default=8)
    args=parser.parse_args()
    fixture=json.loads(Path(args.fixture).read_text())
    os.environ.update(DJINN_REQUEST_LIFETIME_V1='1',DJINN_OFFLOOP_MODEL_LAUNCH='1' if args.offloop else '0',
        DJINN_CUDA_DECODE_COHORT='1' if args.cohort=='on' else '0',
        DJINN_CPU_DECODE_COHORT='0',DJINN_QOS_AGING_V1='0',
        DJINN_COHORT_MAX_KV_BYTES=str(10*1024**3),DJINN_COHORT_WORKSPACE_BYTES=str(1024*1024**2))
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    report=dict(schema='cohort-wire-probe/1',scope='resident semantic KV; actual registration/wire; burst arrivals',
                arguments=vars(args),fixture_sha256=hashlib.sha256(Path(args.fixture).read_bytes()).hexdigest(),
                slo_seconds=5.0,cells=[],environment={k:v for k,v in os.environ.items() if k.startswith(('DJINN_', 'GENIE_'))})
    def save():out.write_text(json.dumps(report,indent=2,default=str))
    endpoint=_LiveDjinn(idle_detector=False,host_swap_pool_gb=8,ring_buffer_gb=16,
                        lease_timeout_seconds=1800,generation_projection=args.projection)
    work=Workload(sessions=1,model=fixture['model'],revision=fixture['revision'],
                  prompt_tokens=fixture['prompt_tokens'],generated_tokens=args.steps,
                  suffix_tokens=args.suffix_tokens)
    try:
        start=time.perf_counter();endpoint.start(work)
        report['setup_seconds']=time.perf_counter()-start
        fingerprint=next(iter(endpoint._manager.registered_models))
        report['fingerprint']=fingerprint;report['worker_log']=str(endpoint._log)
        save()
        for size in map(int,args.sizes.split(',')):
            cell=dict(sessions=size,turns=[]);report['cells'].append(cell)
            histories=[session_prompt(work,fixture['prompt_ids'],i) for i in range(size)]
            for turn in range(args.turns):
                async def burst():
                    return await asyncio.gather(*(execute(endpoint.PORT,fingerprint,f'n{size}-s{i}',ids,args.steps,args.projection,
                        out.with_suffix('.logits')/f'n{size}-s{i}-t{turn}.npy')
                                                  for i,ids in enumerate(histories)))
                task=endpoint._loop.create_task(asyncio.wait_for(burst(),300))
                try:
                    responses=endpoint._loop.run_until_complete(task)
                finally:
                    if not task.done():
                        task.cancel()
                        endpoint._loop.run_until_complete(asyncio.gather(task, return_exceptions=True))
                resource=endpoint._loop.run_until_complete(endpoint._manager.coordinator.get_worker_resource_report())
                cell['turns'].append(dict(turn=turn,responses=responses,resource=resource));save()
                for i,r in enumerate(responses):
                    if r['status']!='success':raise RuntimeError(f'wire request failed: {r}')
                    generated=r['metrics']['generation']['generated_ids']
                    if len(generated)!=args.steps:raise RuntimeError('wrong generation length')
                    from .driver import turn_suffix
                    histories[i].extend(generated+turn_suffix(work, fixture['prompt_ids']))
                print(json.dumps(dict(cohort=args.cohort,N=size,turn=turn,
                          seconds=[round(r['seconds'],3) for r in responses])),flush=True)
            cell['p99_seconds']=percentile([r['seconds'] for t in cell['turns'] for r in t['responses']],99)
            cell['meets_slo']=cell['p99_seconds']<=5
            import djinn
            for i in range(size):
                closed=endpoint._loop.run_until_complete(djinn.close_session_async(f'n{size}-s{i}',epoch=1))
                if closed.get('status')!='success':raise RuntimeError(f'close refused: {closed}')
            save()
    except BaseException as exc:
        report['error']=repr(exc);save();raise
    finally:
        report['teardown']=endpoint.stop()
        if endpoint._log and endpoint._log.exists():
            import shutil
            shutil.copyfile(endpoint._log,out.with_suffix('.worker.log'))
        save()


if __name__=='__main__':main()
