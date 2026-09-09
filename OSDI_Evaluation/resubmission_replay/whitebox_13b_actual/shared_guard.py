"""Bounded shared-functional launcher; never kills or modifies peer processes.

This is not the exclusive performance guard. All timings are diagnostic only.
Limits are sampled gates, not enforced memory reservations.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from . import protocol, support

RUN_MODULE = "OSDI_Evaluation.resubmission_replay.whitebox_13b_actual.run"
QUERY_TIMEOUT_S = 3


def validate_launch(scope_path, command, *, own_limit_bytes, headroom_bytes, timeout):
    """Bind the guard to this small functional workload before any GPU work."""
    scope_path = Path(scope_path).resolve()
    scope = support.read_json(scope_path)
    if scope.get("profile") != "small_gpu" or scope.get("launch", {}).get("execution_profile") != "shared_functional":
        raise ValueError("guard requires small_gpu/shared_functional, never actual13b")
    protocol.validate_scope(scope, require_files=True)
    support.validate_config(scope)
    if (own_limit_bytes != scope["resources"]["device_limit_bytes"]
            or headroom_bytes != scope["resources"]["device_headroom_bytes"]
            or not 0 < timeout <= scope["launch"]["deadline_s"]):
        raise ValueError("guard caps/deadline must match or bound the frozen small scope")
    if (len(command) != 10 or os.path.abspath(command[0]) != os.path.abspath(sys.executable)
            or command[1:4] != ["-B", "-m", RUN_MODULE] or command[4] not in {"native", "public"}):
        raise ValueError("only the same interpreter and known native/public role runner are allowed")
    parser = argparse.ArgumentParser(add_help=False, exit_on_error=False)
    parser.add_argument("--scope", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--i-have-gpu-approval", action="store_true", required=True)
    if any(command[5:].count(flag) != 1 for flag in ("--scope", "--out", "--i-have-gpu-approval")):
        raise ValueError("exactly one scope, output and explicit approval flag required")
    try:
        args, extra = parser.parse_known_args(command[5:])
    except (argparse.ArgumentError, SystemExit) as exc:
        raise ValueError("invalid guarded role command") from exc
    if extra or args.scope.resolve() != scope_path or not args.out.is_absolute() or args.out.exists():
        raise ValueError("guard command must use the same scope and a fresh absolute output path")
    return {"scope_sha256": protocol.fingerprint(scope), "scope_path": str(scope_path),
        "profile": scope["profile"], "selected_cuts": scope["launch"]["selected_cuts"],
        "role": command[4], "out": str(args.out)}


def gpu_snapshot():
    device=subprocess.check_output(["nvidia-smi","--query-gpu=uuid,name,driver_version,memory.total,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits"],text=True,timeout=QUERY_TIMEOUT_S).strip().splitlines()
    if len(device)!=1:
        raise RuntimeError("shared profile requires one unambiguous GPU")
    uuid,name,driver,total,free,util=[v.strip() for v in device[0].split(",")]
    text=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,used_gpu_memory",
        "--format=csv,noheader,nounits"],text=True,timeout=QUERY_TIMEOUT_S)
    rows=[]
    for line in text.strip().splitlines():
        pid,memory=[v.strip() for v in line.split(",")]
        rows.append({"pid":int(pid),"memory_bytes":int(memory)*1024**2})
    return {"uuid":uuid,"name":name,"driver":driver,"total_bytes":int(total)*1024**2,
        "free_bytes":int(free)*1024**2,"utilization_percent":int(util),"processes":rows}


def classify(snapshot, owned_pgid, getpgid=os.getpgid):
    own,peer=[],[]
    for row in snapshot["processes"]:
        try: group=getpgid(row["pid"])
        except ProcessLookupError: continue
        (own if group==owned_pgid else peer).append(row)
    return {"own":own,"peers":peer,"own_gpu_bytes":sum(r["memory_bytes"] for r in own)}


def check_limits(snapshot, groups, *, own_limit_bytes, headroom_bytes):
    if groups["own_gpu_bytes"]>own_limit_bytes:
        raise RuntimeError("our sampled aggregate GPU allocation exceeds functional budget")
    if snapshot["free_bytes"]<headroom_bytes:
        raise RuntimeError("driver headroom below shared-functional requirement")


def group_members(pgid):
    """Observe live group members even when none currently owns a CUDA context."""
    rows=[]
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():continue
        try:
            raw=(entry/"stat").read_text()
        except (FileNotFoundError,ProcessLookupError):continue
        fields=raw[raw.rfind(")")+2:].split()
        # stat fields3=state,5=pgrp,6=session,22=starttime. A zombie cannot
        # execute or allocate GPU state and cannot be further killed.
        if int(fields[2])==pgid and fields[0] not in {"Z","X"}:
            if int(fields[3])!=pgid:raise RuntimeError("unexpected session in created process group")
            rows.append({"pid":int(entry.name),"state":fields[0],"start_ticks":int(fields[19])})
    return rows


def stop_owned_group(child, *, killpg=os.killpg, members=group_members, grace_s=2, kill_grace_s=2):
    """Reap/terminate only our start_new_session group, including orphan children."""
    receipt={"created_pgid":child.pid,"signals":[],"active_remaining":None,
        "observation_error":None,"cleanup_complete":False}
    for sig,grace in ((signal.SIGTERM,grace_s),(signal.SIGKILL,kill_grace_s)):
        try:
            killpg(child.pid,sig)
            receipt["signals"].append(int(sig))
        except ProcessLookupError:pass
        deadline=time.monotonic()+grace
        while True:
            child.poll()  # reaps the leader, not a substitute for group observation
            try:
                remaining=members(child.pid)
                receipt["active_remaining"]=remaining
                if not remaining:
                    receipt["cleanup_complete"]=True
                    return receipt
            except Exception as exc:
                receipt["observation_error"]=repr(exc)
                receipt["active_remaining"]=None
                break
            if time.monotonic()>=deadline:break
            time.sleep(.05)
    return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--log",type=Path,required=True)
    p.add_argument("--lock-dir",type=Path,required=True)
    p.add_argument("--scope",type=Path,required=True)
    p.add_argument("--timeout",type=float,default=300)
    p.add_argument("--own-limit-gib",type=float,default=4)
    p.add_argument("--headroom-gib",type=float,default=4)
    p.add_argument("command",nargs=argparse.REMAINDER)
    args=p.parse_args()
    cmd=args.command[1:] if args.command[:1]==["--"] else args.command
    if (not cmd or not all(math.isfinite(v) for v in (args.timeout,args.own_limit_gib,args.headroom_gib))
            or not 0<args.timeout<=900 or not 0<args.own_limit_gib<=4 or args.headroom_gib<4):
        raise ValueError("bounded small shared-functional command required")
    own_limit=int(args.own_limit_gib*1024**3);headroom=int(args.headroom_gib*1024**3)
    binding=validate_launch(args.scope,cmd,own_limit_bytes=own_limit,headroom_bytes=headroom,timeout=args.timeout)
    args.lock_dir.mkdir(parents=True,exist_ok=True)
    lock=(args.lock_dir/"shared-functional.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    args.log.parent.mkdir(parents=True,exist_ok=True)
    with args.log.open("x") as log,args.log.with_suffix(".census.jsonl").open("x") as census:
        env=dict(os.environ,CUDA_VISIBLE_DEVICES="0",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
            OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",TOKENIZERS_PARALLELISM="false",
            PYTHONDONTWRITEBYTECODE="1",PYTHONUNBUFFERED="1")
        child=None;first=None;final=None;groups=None;cleanup=None
        start=time.monotonic();failure=None;final_census_error=None
        try:
            first=gpu_snapshot()
            if first["free_bytes"]<own_limit+headroom:
                raise RuntimeError("prelaunch headroom does not cover own declared bound plus peer margin")
            child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
            while child.poll() is None:
                current=gpu_snapshot();groups=classify(current,child.pid)
                if current["uuid"]!=first["uuid"]:raise RuntimeError("GPU identity changed")
                census.write(json.dumps({"elapsed_s":time.monotonic()-start,**current,**groups})+"\n");census.flush()
                check_limits(current,groups,own_limit_bytes=own_limit,headroom_bytes=headroom)
                if time.monotonic()-start>args.timeout:raise TimeoutError("bounded functional deadline")
                time.sleep(1)
        except BaseException as exc:
            failure=repr(exc)
        finally:
            if child is not None:
                try:
                    cleanup=stop_owned_group(child)
                    if not cleanup["cleanup_complete"]:failure=failure or "owned process group cleanup incomplete"
                except BaseException as exc:
                    failure=failure or "owned process group cleanup failed: "+repr(exc)
            try:
                final=gpu_snapshot()
                groups=classify(final,child.pid) if child is not None else {"own":[],"peers":final["processes"],"own_gpu_bytes":0}
                if groups["own"]:failure=failure or "owned GPU process survived cleanup"
            except BaseException as exc:
                final_census_error=repr(exc)
                failure=failure or "final GPU census unknown: "+final_census_error
        status={"schema":"r9af-shared-functional-guard/1","command":cmd,"execution_profile":"shared_functional",
            "scope_binding":binding,"performance_comparison":False,"returncode":child.returncode if child is not None else None,"failure":failure,
            "elapsed_s":time.monotonic()-start,"owned_process_group":child.pid if child is not None else None,"initial":first,
            "final":final,"final_own":groups["own"] if groups is not None else None,"final_census_error":final_census_error,
            "group_cleanup":cleanup,"peer_termination_attempts":0,
            "own_limit_bytes":own_limit,"headroom_bytes":headroom,"sampled_not_enforced":True}
        with args.log.with_suffix(".status.json").open("x") as stream:json.dump(status,stream,indent=2)
    print(json.dumps({k:status[k] for k in ("returncode","failure","elapsed_s","final_own","execution_profile")}),flush=True)
    return 0 if status["returncode"]==0 and failure is None and status["final_own"]==[] else 2


if __name__=="__main__":
    raise SystemExit(main())
