"""Qualify a real vLLM/LMCache local-CPU cache; not a performance comparison.

Run in the isolated incumbent environment. Reset only vLLM's prefix cache
between identical inputs, retaining the connector. Require external cache hits,
not merely a fast second response. Preserve complete logs via run_guarded.py.
"""
import argparse
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from native_quality import QWEN, prepare, write


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--reference',type=Path,required=True)
    ap.add_argument('--connector',choices=['legacy','none','mp'],default='legacy');a=ap.parse_args()
    result=prepare(a.out)
    config=a.out.resolve()/'lmcache.yaml'
    config.write_text('chunk_size: 256\nlocal_cpu: true\nmax_local_cpu_size: 8.0\nremote_url: null\n')
    os.environ.update(LMCACHE_CONFIG_FILE=str(config),LMCACHE_USE_EXPERIMENTAL='True',
                      VLLM_WORKER_MULTIPROC_METHOD='spawn',CUDA_HOME='/usr/local/cuda-12.9',
                      CC='/usr/bin/gcc',CXX='/usr/bin/g++')
    os.environ['PATH']='/usr/local/cuda-12.9/bin'+os.pathsep+os.environ['PATH']
    import torch
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig
    result['environment']={k:importlib.metadata.version(k) for k in ['torch','vllm','lmcache','transformers']}
    result.update(model=QWEN,reference_sha256=hashlib.sha256(a.reference.read_bytes()).hexdigest(),
                  connector=a.connector,toolchain={k:os.environ[k] for k in ['CUDA_HOME','CC','CXX','PATH']},
                  scope='engine API, identical-prompt cache controls; no HTTP, quality or load claim',rows=[])
    ref=json.loads(a.reference.read_text());ids=ref['rows'][0]['prompt_ids']
    result['prompt_ids']=ids;write(a.out,result)
    mpchild=None;mplog=None;llm=None
    try:
        transfer=None
        if a.connector=='legacy':
            transfer=KVTransferConfig(kv_connector='LMCacheConnectorV1Dynamic',kv_role='kv_both',
                kv_connector_module_path='lmcache.integration.vllm.lmcache_connector_v1')
        if a.connector=='mp':
            for port in [15995,15996,15997]:
                with socket.socket() as s:
                    s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1);s.bind(('127.0.0.1',port))
            mplog=(a.out/'lmcache_server.log').open('x')
            mpcmd=[str(Path(sys.executable).parent/'lmcache'),'server','--host','127.0.0.1','--port','15995',
                '--http-host','127.0.0.1','--http-port','15996','--prometheus-port','15997',
                '--l1-size-gb','8','--eviction-policy','LRU','--chunk-size','256']
            result['lmcache_server_command']=mpcmd;write(a.out,result)
            mpchild=subprocess.Popen(mpcmd,stdout=mplog,stderr=subprocess.STDOUT)
            deadline=time.monotonic()+90
            while True:
                if mpchild.poll() is not None:raise RuntimeError('LMCache MP server failed')
                try:
                    with socket.create_connection(('127.0.0.1',15995),timeout=.2):break
                except OSError:
                    if time.monotonic()>deadline:raise TimeoutError('LMCache MP startup timeout')
                    time.sleep(.1)
            transfer=KVTransferConfig(kv_connector='LMCacheMPConnector',kv_role='kv_both',
                kv_connector_module_path='lmcache.integration.vllm.lmcache_mp_connector',
                kv_connector_extra_config={'lmcache.mp.host':'127.0.0.1','lmcache.mp.port':15995})
        def new_engine():return LLM(model=QWEN[0],revision=QWEN[1],tokenizer_revision=QWEN[1],dtype='bfloat16',
                max_model_len=8192,gpu_memory_utilization=.80,max_num_seqs=16,
                enforce_eager=True,enable_prefix_caching=True,disable_log_stats=False,
                kv_transfer_config=transfer)
        llm=new_engine()
        params=SamplingParams(temperature=0,repetition_penalty=1,top_p=1,max_tokens=128)
        phases=['cold_store','gpu_hit','external_restore' if a.connector!='none' else 'recompute_after_reset']
        if a.connector=='mp':phases.append('fresh_engine_external_restore')
        for phase in phases:
            if phase=='fresh_engine_external_restore':
                llm.llm_engine.engine_core.shutdown();llm=None
                llm=new_engine()
            if phase in ['external_restore','recompute_after_reset']:
                # A completed response can still have asynchronous offload
                # references. Wait for the documented reset precondition,
                # without preempting a request or clearing the external cache.
                deadline=time.monotonic()+30;attempts=[]
                while True:
                    reset=llm.reset_prefix_cache(reset_running_requests=False,reset_connector=False)
                    attempts.append(dict(monotonic=time.monotonic(),success=reset))
                    if reset or time.monotonic()>deadline:break
                    time.sleep(.1)
                result['reset_attempts']=attempts;result['gpu_prefix_reset']=reset
                if not result['gpu_prefix_reset']:raise RuntimeError('GPU prefix-cache reset refused')
            before=[asdict(m) for m in llm.get_metrics()]
            t=time.perf_counter();out=llm.generate([{'prompt_token_ids':ids}],params,use_tqdm=False)[0]
            row={'phase':phase,'engine_call_ms':(time.perf_counter()-t)*1000,
                 'generated_ids':list(out.outputs[0].token_ids),'text':out.outputs[0].text,
                 'finish_reason':out.outputs[0].finish_reason,'num_cached_tokens':out.num_cached_tokens,
                 'metrics_before':before,'metrics_after':[asdict(m) for m in llm.get_metrics()]}
            result['rows'].append(row);write(a.out,result)
            print(json.dumps({k:v for k,v in row.items() if not k.startswith('metrics')}),flush=True)
        result.update(completed=True,outputs_identical=all(r['generated_ids']==result['rows'][0]['generated_ids'] for r in result['rows']),
                      native_first_output_equal=result['rows'][0]['generated_ids']==ref['rows'][0]['generated_ids'])
        # External-hit metrics/logs must be independently reduced; don't turn
        # two matching outputs or a successful reset into an offload PASS.
        result['external_restore_verdict']='REQUIRES_METRIC_REDUCTION' if a.connector!='none' else 'NOT_APPLICABLE'
    except BaseException as exc:result.update(completed=False,error=repr(exc));write(a.out,result);raise
    finally:
        try:
            if llm is not None:llm.llm_engine.engine_core.shutdown()
        finally:
            if mpchild is not None and mpchild.poll() is None:
                mpchild.terminate()
                try:mpchild.wait(timeout=15)
                except subprocess.TimeoutExpired:mpchild.kill();mpchild.wait(timeout=10)
            if mplog is not None:mplog.close()
    write(a.out,result)


if __name__=='__main__':main()
