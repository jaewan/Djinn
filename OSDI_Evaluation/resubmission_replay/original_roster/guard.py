"""One fixed tiny-roster role under the existing peer-safe GPU monitor."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from OSDI_Evaluation.resubmission_replay.original_roster import protocol as p, prepare, service
from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual.shared_guard import (
    gpu_snapshot,classify,check_limits,stop_owned_group)


def validate(scope_path,out,role,timeout):
    frozen=service.load_scope(scope_path)
    if (role not in {"reference","baseline","public"} or type(timeout) is not int or not 0<timeout<=300
            or not Path(out).is_absolute() or Path(out).exists()
            or frozen["profile"]!="small_shared_functional" or frozen["timing_comparison"] is not False
            or frozen["device_limit_bytes"]!=4*1024**3 or frozen["device_headroom_bytes"]!=4*1024**3):
        raise ValueError("fresh bounded synthetic functional role only")
    return frozen


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope",type=Path,required=True);parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--role",choices=("reference","baseline","public"),required=True)
    parser.add_argument("--log",type=Path,required=True);parser.add_argument("--lock-dir",type=Path,required=True)
    parser.add_argument("--timeout",type=int,default=300)
    args=parser.parse_args();frozen=validate(args.scope,args.out,args.role,args.timeout)
    args.lock_dir.mkdir(parents=True,exist_ok=True)
    lock=(args.lock_dir/"shared-functional.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    args.log.parent.mkdir(parents=True,exist_ok=True)
    command=[sys.executable,"-B","-m",service.MODULE,args.role,"--out",str(args.out),
        "--protocol",str(args.scope.resolve()),"--i-have-gpu-approval"]
    cache=Path(next(iter(frozen["models"].values()))["snapshot"]).parents[2]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="0",PYTHONDONTWRITEBYTECODE="1",PYTHONUNBUFFERED="1",
        HF_HUB_CACHE=str(cache),HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",R9AH_SHARED_GUARD=p.fingerprint(frozen))
    child=first=last=groups=cleanup=None;failure=None;begin=time.monotonic()
    with args.log.open("x") as log,args.log.with_suffix(".census.jsonl").open("x") as census:
        try:
            first=gpu_snapshot()
            if first["free_bytes"]<8*1024**3:raise RuntimeError("insufficient prospective own+peer free headroom")
            child=subprocess.Popen(command,env=env,cwd=prepare.REPO,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            while child.poll() is None:
                snap=gpu_snapshot();groups=classify(snap,child.pid)
                if snap["uuid"]!=first["uuid"]:raise RuntimeError("device identity changed")
                census.write(json.dumps({"elapsed_s":time.monotonic()-begin,**snap,**groups})+"\n");census.flush()
                check_limits(snap,groups,own_limit_bytes=4*1024**3,headroom_bytes=4*1024**3)
                if time.monotonic()-begin>args.timeout:raise TimeoutError("bounded functional deadline")
                time.sleep(1)
        except BaseException as exc:failure=repr(exc)
        finally:
            if child is not None:
                try:
                    cleanup=stop_owned_group(child)
                    if not cleanup["cleanup_complete"]:failure=failure or "owned group cleanup incomplete"
                except BaseException as exc:failure=failure or repr(exc)
            try:
                groups=None;last=gpu_snapshot()
                groups=classify(last,child.pid if child else -1)
                if groups["own"]:failure=failure or "owned GPU group not empty"
            except BaseException as exc:failure=failure or "final census unknown: "+repr(exc)
            code=child.returncode if child is not None else None
            prepare.write_json(args.log.with_suffix(".status.json"),{"scope_sha256":p.fingerprint(frozen),
                "scope_path":str(args.scope.resolve()),"command":command,"role":args.role,"returncode":code,
                "failure":failure,"initial":first,"final":last,"final_groups":groups,"cleanup":cleanup,
                "elapsed_s_not_performance":time.monotonic()-begin,"shared_functional_only":True})
    return 0 if code==0 and failure is None else 2


if __name__=="__main__":raise SystemExit(main())
