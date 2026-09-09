"""Localize R8 native/restore differences with fresh-prefill vLLM controls.

This does not replace or weaken the predeclared independent native oracle.
"""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

from native_quality import DATA, QWEN, prepare, write
from opportunity_screen import DATA_SHA, REFERENCE, digest, validate_reference, verify_reference_seal


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    result=prepare(a.out);llm=None
    try:
        if digest(DATA)!=DATA_SHA:raise ValueError('dataset changed')
        verify_reference_seal()
        ref=json.loads(REFERENCE.read_text());rows=validate_reference(ref,json.loads(DATA.read_text()))
        rows=[r for r in rows if r['id']==rows[0]['id']]
        os.environ.update(VLLM_WORKER_MULTIPROC_METHOD='spawn',CUDA_HOME='/usr/local/cuda-12.9',
                          CC='/usr/bin/gcc',CXX='/usr/bin/g++')
        os.environ['PATH']='/usr/local/cuda-12.9/bin'+os.pathsep+os.environ['PATH']
        from vllm import LLM, SamplingParams
        config=dict(model=QWEN[0],revision=QWEN[1],tokenizer_revision=QWEN[1],dtype='bfloat16',
                    max_model_len=8192,gpu_memory_utilization=.80,max_num_seqs=16,block_size=16,
                    enforce_eager=True,enable_prefix_caching=True,disable_log_stats=False)
        result.update(engine_config=config,reference_sha256=digest(REFERENCE),rows=[],
                      scope='no-connector cold-prefill diagnostic; not a replacement oracle')
        write(a.out,result);llm=LLM(**config)
        params=SamplingParams(temperature=0,repetition_penalty=1,top_p=1,max_tokens=128)
        for i,r in enumerate(rows):
            if i and not llm.reset_prefix_cache(reset_running_requests=False,reset_connector=False):
                raise RuntimeError('cold control GPU reset failed')
            started=time.monotonic()
            output=llm.generate([{'prompt_token_ids':r['prompt_ids']}],params,use_tqdm=False)[0]
            row=dict(id=r['id'],turn=r['turn'],prompt_ids=r['prompt_ids'],
                     generated_ids=list(output.outputs[0].token_ids),text=output.outputs[0].text,
                     num_cached_tokens=output.num_cached_tokens,
                     diagnostic_engine_ms=(time.monotonic()-started)*1000,
                     metrics_after=[asdict(m) for m in llm.get_metrics()])
            if row['num_cached_tokens']!=0:raise ValueError('cold control reused a prefix')
            result['rows'].append(row);write(a.out,result)
            print(json.dumps(dict(turn=i,native_equal=row['generated_ids']==r['generated_ids'],text=row['text'])),flush=True)
        result.update(completed=True,native_equal_turns=sum(
            a['generated_ids']==b['generated_ids'] for a,b in zip(result['rows'],rows,strict=True)))
    except BaseException as exc:
        result.update(completed=False,error=repr(exc));write(a.out,result);raise
    finally:
        if llm is not None:llm.llm_engine.engine_core.shutdown()
    write(a.out,result)


if __name__=='__main__':main()
