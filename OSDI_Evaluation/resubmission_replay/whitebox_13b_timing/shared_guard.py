"""R9-AG small functional-only shared launch; never terminate peer processes."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from . import protocol, support
from .run import MODULE
from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual.shared_guard import (
    gpu_snapshot,classify,check_limits,stop_owned_group)


def validate_launch(spec_path,out,arm,timeout):
    spec=support.read_json(spec_path);protocol.validate(spec)
    base=spec["base_scope"];r=base["resources"]
    if (spec["mode"]!="qualify" or base["profile"]!="small_gpu"
        or base["launch"]["execution_profile"]!="shared_functional" or arm not in protocol.ARMS
        or type(timeout) is not int or not 0<timeout<=300
        or r["device_limit_bytes"]>4*1024**3 or r["device_headroom_bytes"]<4*1024**3
        or Path(out).exists()):
        raise ValueError("fresh bounded small shared-functional acquisition only")
    return spec


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spec",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--arm",choices=protocol.ARMS,required=True);p.add_argument("--log",type=Path,required=True)
    p.add_argument("--lock-dir",type=Path,required=True);p.add_argument("--timeout",type=int,default=300)
    a=p.parse_args();spec=validate_launch(a.spec,a.out,a.arm,a.timeout)
    r=spec["base_scope"]["resources"];own=r["device_limit_bytes"];headroom=r["device_headroom_bytes"]
    a.lock_dir.mkdir(parents=True,exist_ok=True)
    lock=(a.lock_dir/"shared-functional.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    command=[sys.executable,"-B","-m",MODULE,"--spec",str(a.spec.resolve()),"--out",str(a.out.resolve()),
        "--arm",a.arm,"--i-have-gpu-approval"]
    a.log.parent.mkdir(parents=True,exist_ok=True)
    child=None;first=None;last=None;groups=None;cleanup=None;failure=None
    started=time.monotonic()
    with a.log.open("x") as log,a.log.with_suffix(".census.jsonl").open("x") as census:
        try:
            first=gpu_snapshot()
            if first["free_bytes"]<own+headroom: raise RuntimeError("peer headroom below approved margin")
            env=dict(os.environ,CUDA_VISIBLE_DEVICES="0",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
                OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",TOKENIZERS_PARALLELISM="false",
                PYTHONDONTWRITEBYTECODE="1",PYTHONUNBUFFERED="1")
            child=subprocess.Popen(command,env=env,cwd=support.REPO,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            while child.poll() is None:
                snap=gpu_snapshot();groups=classify(snap,child.pid)
                if snap["uuid"]!=first["uuid"]: raise RuntimeError("GPU identity changed")
                census.write(json.dumps({"elapsed_s":time.monotonic()-started,**snap,**groups})+"\n");census.flush()
                check_limits(snap,groups,own_limit_bytes=own,headroom_bytes=headroom)
                if time.monotonic()-started>a.timeout: raise TimeoutError("bounded shared functional timeout")
                time.sleep(1)
        except BaseException as exc: failure=repr(exc)
        finally:
            if child is not None:
                try:
                    cleanup=stop_owned_group(child)
                    if not cleanup["cleanup_complete"]: failure=failure or "own group cleanup incomplete"
                except BaseException as exc: failure=failure or repr(exc)
            try:
                groups=None
                last=gpu_snapshot()
                groups=classify(last,child.pid) if child is not None else {"own":[],"peers":last["processes"]}
                if groups["own"]: failure=failure or "owned GPU context survived"
            except Exception as exc: failure=failure or repr(exc)
    status={"schema":"r9ag-shared-functional-guard/1","command":command,"scope_sha256":support.fingerprint(spec),
        "returncode":None if child is None else child.returncode,"failure":failure,"execution_profile":"shared_functional",
        "elapsed_s":time.monotonic()-started,"owned_process_group":None if child is None else child.pid,
        "initial":first,"final":last,"final_own":None if groups is None else groups["own"],"group_cleanup":cleanup,
        "peer_termination_attempts":0,"own_limit_bytes":own,"headroom_bytes":headroom,"performance_comparison":False}
    support.write_json(a.log.with_suffix(".status.json"),status)
    print(json.dumps(status),flush=True)
    return 0 if status["returncode"]==0 and failure is None and status["final_own"]==[] else 2


if __name__=="__main__": raise SystemExit(main())
