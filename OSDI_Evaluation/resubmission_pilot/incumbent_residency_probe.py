"""R8 multi-turn external-prefix control, not a latency or pressure benchmark."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from native_quality import DATA, QWEN, prepare, write
from opportunity_screen import DATA_SHA, REFERENCE, common_prefix, digest, validate_reference, verify_reference_seal


def counter(metrics, name):
    found=[m for m in metrics if m.get('name')==name]
    if len(found)!=1 or type(found[0].get('value')) not in (int,float):
        raise ValueError('missing, duplicate or invalid external counter')
    return found[0]['value']


def assess_rows(rows, references, chunk):
    if len(rows) != len(references) or not rows:
        raise ValueError('missing or extra probe turn')
    previous = None
    for row, ref in zip(rows, references, strict=True):
        if (row['id'], row['turn'], row['prompt_ids']) != (ref['id'],ref['turn'],ref['prompt_ids']):
            raise ValueError('turn identity/input mismatch')
        if not row['generated_ids'] or row['generated_ids'] != ref['generated_ids']:
            raise ValueError('full native token oracle failed')
        if previous is None:
            expected = 0
        else:
            covered = previous['prompt_ids'] + previous['generated_ids'][:-1]
            expected = common_prefix(covered,ref['prompt_ids']) // chunk * chunk
            if not row['gpu_reset_attempts'] or not row['gpu_reset_attempts'][-1]['success']:
                raise ValueError('GPU prefix reset not established')
        if row['num_cached_tokens'] != expected:
            raise ValueError(f'external-prefix count {row["num_cached_tokens"]} != {expected}')
        name='vllm:external_prefix_cache_hits'
        delta=counter(row['metrics_after'],name)-counter(row['metrics_before'],name)
        if delta!=expected:
            raise ValueError('actual external-hit counter disagrees with prefix count')
        previous = ref
    return dict(turns=len(rows), reference_output_matches=len(rows),
                observed_cached_tokens=[r['num_cached_tokens'] for r in rows],
                interpretation='induced GPU-prefix eviction; not natural pressure, speed or task quality')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--chunk-size',type=int,choices=(256,16),required=True);a=ap.parse_args()
    result=prepare(a.out);child=None;log=None;llm=None
    try:
        if digest(DATA)!=DATA_SHA:raise ValueError('dataset changed')
        verify_reference_seal()
        ref=json.loads(REFERENCE.read_text())
        all_rows=validate_reference(ref,json.loads(DATA.read_text()))
        rows=[r for r in all_rows if r['id']==all_rows[0]['id']]
        if len(rows)!=5:raise ValueError('frozen first conversation changed')
        os.environ.update(VLLM_WORKER_MULTIPROC_METHOD='spawn',CUDA_HOME='/usr/local/cuda-12.9',
                          CC='/usr/bin/gcc',CXX='/usr/bin/g++')
        os.environ['PATH']='/usr/local/cuda-12.9/bin'+os.pathsep+os.environ['PATH']
        from vllm import LLM, SamplingParams
        from vllm.config import KVTransferConfig
        result.update(chunk_size=a.chunk_size, reference_sha256=digest(REFERENCE),
                      model=QWEN, rows=[], scope='fixed first conversation, five saved token prompts',
                      environment={k:importlib.metadata.version(k) for k in ('torch','vllm','lmcache','transformers')})
        for port in (15995,15996,15997):
            with socket.socket() as s:
                s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1);s.bind(('127.0.0.1',port))
        log=(a.out/'lmcache_server.log').open('x')
        cmd=[str(Path(sys.executable).parent/'lmcache'),'server','--host','127.0.0.1','--port','15995',
             '--http-host','127.0.0.1','--http-port','15996','--prometheus-port','15997',
             '--l1-size-gb','8','--eviction-policy','LRU','--chunk-size',str(a.chunk_size)]
        result['lmcache_command']=cmd;write(a.out,result)
        child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
        deadline=time.monotonic()+90
        while True:
            if child.poll() is not None:raise RuntimeError('external cache exited during startup')
            try:
                with socket.create_connection(('127.0.0.1',15995),timeout=.2):break
            except OSError:
                if time.monotonic()>deadline:raise TimeoutError('external cache startup')
                time.sleep(.1)
        transfer=KVTransferConfig(kv_connector='LMCacheMPConnector',kv_role='kv_both',
                    kv_connector_module_path='lmcache.integration.vllm.lmcache_mp_connector',
                    kv_connector_extra_config={'lmcache.mp.host':'127.0.0.1','lmcache.mp.port':15995})
        config=dict(model=QWEN[0],revision=QWEN[1],tokenizer_revision=QWEN[1],dtype='bfloat16',
                    max_model_len=8192,gpu_memory_utilization=.80,max_num_seqs=16,block_size=16,
                    enforce_eager=True,enable_prefix_caching=True,disable_log_stats=False)
        result['engine_config']=config;write(a.out,result)
        llm=LLM(**config,kv_transfer_config=transfer)
        params=SamplingParams(temperature=0,repetition_penalty=1,top_p=1,max_tokens=128)
        for i, refrow in enumerate(rows):
            attempts=[]
            if i:
                deadline=time.monotonic()+30
                while True:
                    ok=llm.reset_prefix_cache(reset_running_requests=False,reset_connector=False)
                    attempts.append(dict(monotonic=time.monotonic(),success=ok))
                    if ok:break
                    if time.monotonic()>deadline:raise TimeoutError('asynchronous-store draining before GPU reset')
                    time.sleep(.1)
            before=[asdict(m) for m in llm.get_metrics()]
            started=time.monotonic()
            output=llm.generate([{'prompt_token_ids':refrow['prompt_ids']}],params,use_tqdm=False)[0]
            row=dict(id=refrow['id'],turn=refrow['turn'],prompt_ids=refrow['prompt_ids'],
                     generated_ids=list(output.outputs[0].token_ids),text=output.outputs[0].text,
                     num_cached_tokens=output.num_cached_tokens,finish_reason=output.outputs[0].finish_reason,
                     diagnostic_engine_ms=(time.monotonic()-started)*1000,
                     metrics_before=before,metrics_after=[asdict(m) for m in llm.get_metrics()],
                     gpu_reset_attempts=attempts)
            result['rows'].append(row);write(a.out,result)
            print(json.dumps(dict(turn=i,cached=row['num_cached_tokens'],generated=row['generated_ids'],
                                  native_equal=row['generated_ids']==refrow['generated_ids'])),flush=True)
        result['assessment']=assess_rows(result['rows'],rows,a.chunk_size)
        result['completed']=True
    except BaseException as exc:
        result.update(completed=False,error=repr(exc));write(a.out,result);raise
    finally:
        try:
            if llm is not None:llm.llm_engine.engine_core.shutdown()
        finally:
            if child is not None and child.poll() is None:
                child.terminate()
                try:child.wait(timeout=15)
                except subprocess.TimeoutExpired:child.kill();child.wait(timeout=10)
            if log is not None:log.close()
    write(a.out,result)


if __name__=='__main__':main()
