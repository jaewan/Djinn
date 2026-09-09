"""Exclusive one-GPU launcher; preserve complete logs and reject foreign CUDA work."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def census():
    p = subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],
                       capture_output=True,text=True,check=True)
    rows=[]
    for line in p.stdout.strip().splitlines():
        pid,mem=line.split(',');rows.append({'pid':int(pid.strip()),'memory_mib':mem.strip()})
    return rows


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--log',type=Path,required=True)
    ap.add_argument('--exclusive-host',action='store_true')
    ap.add_argument('--timeout',type=float,default=1200);ap.add_argument('command',nargs=argparse.REMAINDER)
    a=ap.parse_args();cmd=a.command[1:] if a.command[:1]==['--'] else a.command
    if not cmd: raise ValueError('command required')
    locks=[]
    for name,mode in [('host-performance.lock',fcntl.LOCK_EX if a.exclusive_host else fcntl.LOCK_SH),('gpu0.lock',fcntl.LOCK_EX),('gpu0-a40.lock',fcntl.LOCK_EX)]:
        f=open('/tmp/djinn-resource-locks/'+name,'a');fcntl.flock(f,mode|fcntl.LOCK_NB);locks.append(f)
    if census(): raise RuntimeError('competing GPU process before launch')
    a.log.parent.mkdir(parents=True,exist_ok=True)
    with a.log.open('x') as log, a.log.with_suffix('.census.jsonl').open('x') as trace:
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',
                 HF_HUB_CACHE='/home/anna_yoon/.cache/huggingface/hub',
                 OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                 TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1')
        # Running an absolute venv Python does not activate its console tools.
        # JIT builders such as FlashInfer legitimately invoke its installed ninja.
        if Path(cmd[0]).is_absolute():
            env['PATH']=str(Path(cmd[0]).parent)+os.pathsep+env.get('PATH','')
        child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        started=time.monotonic();failure=None
        try:
            while child.poll() is None:
                rows=census();foreign=[]
                for r in rows:
                    try: same=os.getpgid(r['pid'])==child.pid
                    except ProcessLookupError: continue
                    if not same: foreign.append(r)
                trace.write(json.dumps({'elapsed_s':time.monotonic()-started,'processes':rows,'foreign':foreign})+'\n');trace.flush()
                if foreign: raise RuntimeError('foreign CUDA process appeared; invalidating run')
                if time.monotonic()-started>a.timeout: raise TimeoutError('declared run timeout')
                time.sleep(1)
        except BaseException as exc:
            failure=repr(exc)
        finally:
            if child.poll() is None:
                os.killpg(child.pid,signal.SIGTERM)
                try: child.wait(timeout=10)
                except subprocess.TimeoutExpired: os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=10)
            # Only this launched process group may be terminated.
        status={'command':cmd,'returncode':child.returncode,'failure':failure,
                'elapsed_s':time.monotonic()-started,'final_gpu_census':census(),'exclusive_host':a.exclusive_host}
        a.log.with_suffix('.status.json').write_text(json.dumps(status,indent=2))
        print(json.dumps(status),flush=True)
        return 1 if failure or child.returncode else 0

if __name__=='__main__': raise SystemExit(main())
