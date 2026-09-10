"""Sampled resource guard for the fixed capacity runner; never kills foreign work."""
import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time
import psutil


def gpu_pids():
    s=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid',
                               '--format=csv,noheader,nounits'],text=True)
    return {int(x.strip()) for x in s.splitlines() if x.strip().isdigit()}


def violation(available, rss, swap_growth, foreign):
    if foreign: return 'foreign GPU process'
    if available<10*2**30: return 'host available below 10 GiB'
    if rss>112*2**30: return 'owned RSS above 112 GiB'
    if swap_growth>256*2**20: return 'host swap growth above 256 MiB'
    return None


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--log-dir',required=True)
    p.add_argument('--timeout-s',type=int,default=3600)
    p.add_argument('--runner',choices=['native','public'],default='native')
    p.add_argument('args',nargs=argparse.REMAINDER)
    a=p.parse_args()
    args=a.args[1:] if a.args[:1]==['--'] else a.args
    log=Path(a.log_dir); log.mkdir(parents=True,exist_ok=False)
    source=log/'executed_source';source.mkdir()
    hashes={}
    for path in sorted(Path(__file__).parent.glob('*')):
        if path.suffix in {'.py','.md'}:
            shutil.copyfile(path,source/path.name)
            hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    (log/'source_hashes.json').write_text(json.dumps(hashes,indent=2))
    locks=Path('/tmp/djinn-resource-locks');locks.mkdir(exist_ok=True)
    with ExitStack() as stack:
        for name in ['host-performance.lock','gpu0.lock','gpu0-a40.lock']:
            f=stack.enter_context((locks/name).open('a'))
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if gpu_pids(): raise RuntimeError('GPU occupied before launch')
        if psutil.virtual_memory().available<14*2**30:
            raise RuntimeError('insufficient initial host headroom')
        base_swap=psutil.swap_memory().used
        runner = 'run.py' if a.runner == 'native' else 'public_qualification.py'
        cmd=[sys.executable,str(Path(__file__).with_name(runner)),*args]
        (log/'command.json').write_text(json.dumps(cmd))
        output=stack.enter_context((log/'process.log').open('w'))
        samples=stack.enter_context((log/'samples.jsonl').open('w'))
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',
                 TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8')
        start=time.monotonic(); failure=None
        proc=subprocess.Popen(cmd,stdout=output,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        owned={proc.pid}
        try:
            while proc.poll() is None:
                try:
                    processes=[psutil.Process(proc.pid)]+psutil.Process(proc.pid).children(recursive=True)
                except psutil.NoSuchProcess: processes=[]
                owned.update(x.pid for x in processes)
                rss=0
                for x in processes:
                    try:rss+=x.memory_info().rss
                    except psutil.NoSuchProcess:pass
                available=psutil.virtual_memory().available
                swap=psutil.swap_memory().used-base_swap
                foreign=gpu_pids()-owned
                gpu_mem=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.total',
                                                '--format=csv,noheader,nounits'],text=True).strip()
                elapsed=time.monotonic()-start
                samples.write(json.dumps(dict(elapsed_s=elapsed,owned_rss=rss,
                    available=available,swap_growth=swap,foreign_gpu_pids=sorted(foreign),
                    device_used_total_mib=gpu_mem))+'\n')
                samples.flush()
                failure=violation(available,rss,swap,foreign)
                if elapsed>a.timeout_s:failure='deadline exceeded'
                if failure:break
                time.sleep(1)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL);proc.wait(timeout=10)
        remaining=gpu_pids()&owned
        report=dict(returncode=proc.returncode,failure=failure,elapsed_s=time.monotonic()-start,
                    owned_gpu_remaining=sorted(remaining),status='PASS' if not failure and proc.returncode==0 and not remaining else 'FAILED')
        (log/'guard.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
        return 0 if report['status']=='PASS' else 1


if __name__=='__main__':raise SystemExit(main())
