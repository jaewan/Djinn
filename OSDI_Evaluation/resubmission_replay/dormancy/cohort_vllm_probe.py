"""vLLM APC control for cohort_wire_probe's NEW resident burst workload.

Uses the established incumbent adapter. vLLM completion is batch-return time;
Djinn has wire timings, so this is an engine/service comparison, not a claim
of identical transport overhead. Prefix cache is reset between N cells.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
from .arm_vllm import VllmArm
from .workload import Workload,percentile
from .driver import session_prompt,turn_suffix


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    fixture=json.loads(Path(args.fixture).read_text())
    work=Workload(sessions=8,turns=3,prompt_tokens=16384,generated_tokens=32,suffix_tokens=8,
                  model=fixture['model'],revision=fixture['revision'])
    report=dict(schema='cohort-vllm-probe/1',scope='resident burst; vLLM synchronous batch return',
                fixture_sha256=hashlib.sha256(Path(args.fixture).read_bytes()).hexdigest(),
                workload=work.__dict__,slo_seconds=5.0,cells=[])
    out=Path(args.output)
    def save():out.write_text(json.dumps(report,indent=2,default=str))
    arm=VllmArm(gpu_memory_utilization=.9)
    try:
        start=time.perf_counter();arm.setup(work)
        report['setup_seconds']=time.perf_counter()-start
        report['resolved']=arm._engine._resolved
        for n in [1,2,8]:
            if not arm._engine._llm.reset_prefix_cache():raise RuntimeError('prefix cache reset refused')
            handles=[arm.open_session(i) for i in range(n)]
            histories=[session_prompt(work,fixture['prompt_ids'],i) for i in range(n)]
            cell=dict(sessions=n,cache_reset=True,turns=[]);report['cells'].append(cell)
            for turn in range(3):
                start=time.perf_counter()
                responses=arm.turn_batch([(h,turn,p) for h,p in zip(handles,histories)])
                seconds=time.perf_counter()-start
                cell['turns'].append(dict(turn=turn,seconds=seconds,
                                         responses=[r.__dict__ for r in responses]))
                for history,r in zip(histories,responses):history.extend(r.generated_ids+turn_suffix(work,fixture['prompt_ids']))
                print(json.dumps(dict(N=n,turn=turn,seconds=seconds)),flush=True);save()
            cell['p99_seconds']=percentile([t['seconds'] for t in cell['turns']],99)
            cell['meets_slo']=cell['p99_seconds']<=5;save()
    except BaseException as exc:
        report['error']=repr(exc);save();raise
    finally:
        report['teardown']=arm.teardown();save()


if __name__=='__main__':main()
