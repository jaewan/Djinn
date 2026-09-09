"""Named tiny-roster adapter around the qualified public path and lossless ledger.

Only this new entrypoint accepts the synthetic model contract. Frozen GPT2
drivers, production runtime and checkpoint configs are never rewritten. GPU
roles require the separate constrained guard and explicit main scheduling.
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import time
from unittest.mock import patch

from OSDI_Evaluation.resubmission_replay.original_roster import protocol as p, prepare

MODULE="OSDI_Evaluation.resubmission_replay.original_roster.service"
SCHEMA="r9ah-synthetic-public-switching/1"
PORTS={"control":16970,"data":16971,"client_control":16972,"client_data":16973,"observer":16974}
RING_BYTES=320*1024


def scope(construction):
    rows=construction["models"]
    if set(rows)!=set(p.KEYS):raise ValueError("complete named synthetic roster required")
    models={}
    for key,row in rows.items():
        if (row["model_id"]!=f"djinn-fixtures/r9ah-{key}" or not re.fullmatch("[0-9a-f]{40}",row["revision"])
                or row["identity_kind"]!="synthetic_content_address_not_upstream_git_revision"):
            raise ValueError("only declared synthetic, never upstream, checkpoint identities")
        inv=row["inventory"]
        models[key]={"model_id":row["model_id"],"revision":row["revision"],"snapshot":row["snapshot"],
            "identity_kind":row["identity_kind"],"checkpoint_manifest":row["files"],"input_ids":p.ids(23),
            "expected_weight_bytes":p.geometry(key,tiny=True)["fp16_unique_parameter_bytes"],
            "expected_ring_bytes":p.geometry(key,tiny=True)["fp16_unique_parameter_bytes"],
            "expected_aux_bytes":inv["unique_auxiliary_bytes"]}
    return {"schema":SCHEMA,"profile":"small_shared_functional", "models":models,
        "generated_tokens":50,"batch":1,"dtype":"float16","attention":"eager",
        "trace":list(p.TRACE),"stop_on_eos":False,"do_sample":False,
        "gpu_weight_budget_bytes":RING_BYTES,"ring_capacity_bytes":RING_BYTES,"host_budget_bytes":8*1024**3,
        "device_limit_bytes":4*1024**3,"device_headroom_bytes":4*1024**3,"deadline_s":300,
        "ports":dict(PORTS),"logits_shape":[1,1,128],"atol":0.0,"rtol":0.0,
        "timing_comparison":False,"original_model_qualified":False,"upstream_revision_recovered":False,
        "worker_environment":{
            "DJINN_ENABLE_RING_TURNOVER":"1",
            "DJINN_RING_TURNOVER_ALLOWED_MODELS":",".join(models[k]["model_id"] for k in p.KEYS),
            "GENIE_VMU_RING_THRESHOLD":"0", "GENIE_VMU_RING_BUFFER_GB":str(RING_BYTES/1024**3),
            "GENIE_VMU_TEXT_RATIO":"0.98","GENIE_VMU_DATA_RATIO":"0.015","GENIE_VMU_STACK_RATIO":"0.005",
            "GENIE_VMU_TEXT_CAP_GB":"0.125","GENIE_VMU_OS_RESERVE_GB":"2",
            "GENIE_VMU_SAFETY_MARGIN_GB":"1","GENIE_VMU_MIN_VIABLE_GB":"6","GENIE_VMU_SESSION_ARENA_MB":"1",
            "DJINN_RING_REQUIRE_VMU":"1","DJINN_RING_STREAMING_SLOTS":"2","DJINN_RING_SLOT_SIZING":"exact",
            "DJINN_RING_RESIDENT_ALIASES":"separate","DJINN_RING_RESIDENCY_POLICY":"registration",
            "DJINN_SESSION_LEASE_TIMEOUT_SECONDS":"7200","DJINN_MODEL_REGISTRATION_TIMEOUT_S":"1200"}}


def load_scope(path):
    value=json.loads(Path(path).read_text())
    rows={}
    for key,row in value.get("models",{}).items():
        rows[key]={"model_id":row["model_id"],"revision":row["revision"],"snapshot":row["snapshot"],
            "identity_kind":row["identity_kind"],"files":row["checkpoint_manifest"],
            "inventory":{"unique_auxiliary_bytes":row["expected_aux_bytes"]}}
    if value!=scope({"models":rows}):raise ValueError("synthetic public scope changed")
    roots=set()
    for key,row in value["models"].items():
        base=Path(row["snapshot"])
        if not base.is_absolute() or base.name!=row["revision"] or base.parent.name!="snapshots":
            raise ValueError("materialized content-addressed synthetic snapshot required")
        if base.parent.parent.name!="models--"+row["model_id"].replace("/","--"):
            raise ValueError("synthetic repository/cache identity differs")
        roots.add(base.parent.parent.parent)
        files=row["checkpoint_manifest"]
        if set(files)!={"config.json","generation_config.json","model.safetensors"}:
            raise ValueError("exact generated checkpoint file set required")
        for name,info in files.items():
            q=base/name
            if not q.is_file() or q.stat().st_size!=info["size"] or prepare.file_sha(q)!=info["sha256"]:
                raise ValueError("synthetic checkpoint missing/changed")
        config=json.loads((base/"config.json").read_text())
        if any(config.get(k)!=v for k,v in p.config_values(key,tiny=True).items() if k!="model_type"):
            raise ValueError("actual synthetic config changed")
        if config.get("model_type")!=p.ROSTER[key]["model_type"]:raise ValueError("synthetic architecture mismatch")
        if p.fingerprint({"identity_kind":"generated-manifest-SHA256-prefix40","model":row["model_id"],"files":files})[:40]!=row["revision"]:
            raise ValueError("synthetic revision is not its content address")
    if len(roots)!=1:raise ValueError("one isolated synthetic HF cache root required")
    return value


def configured(out):
    from OSDI_Evaluation.resubmission_replay.switching_compare import public
    from OSDI_Evaluation.resubmission_replay.switching_pilot import pilot
    frozen=load_scope(Path(out)/"protocol.json")
    stack=ExitStack()
    stack.enter_context(patch.object(public,"PORTS",frozen["ports"]))
    stack.enter_context(patch.object(public,"load_protocol",load_scope))
    stack.enter_context(patch.object(pilot.scope,"load_protocol",load_scope))
    stack.enter_context(patch.object(pilot.scope,"protocol",lambda:frozen))
    stack.enter_context(patch.object(pilot.scope,"SCHEMA",SCHEMA))
    return stack


async def child(role,out):
    from OSDI_Evaluation.resubmission_replay.switching_pilot import pilot
    with configured(out):
        if role=="worker":await pilot.worker(out);return 0
        return await pilot.client(out)


def capture_sources(out,scope_path):
    out.mkdir(parents=True,exist_ok=False)
    entries=[]
    for path in prepare.source_files()+[Path(scope_path).resolve()]:
        rel=path.relative_to(prepare.REPO) if path.is_relative_to(prepare.REPO) else Path("external")/path.as_posix().lstrip("/")
        target=out/"executed_source"/rel;target.parent.mkdir(parents=True,exist_ok=True)
        sha=prepare.file_sha(path);shutil.copyfile(path,target)
        if prepare.file_sha(target)!=sha:raise RuntimeError("source changed during copy")
        entries.append({"original":str(path),"file":str(target.relative_to(out)),"sha256":sha})
    prepare.write_json(out/"source_manifest.json",{"files":entries})
    return entries


def run(role,out,scope_path):
    frozen=load_scope(scope_path)
    if os.environ.get("R9AH_SHARED_GUARD")!=p.fingerprint(frozen):
        raise RuntimeError("validated main-scheduled shared guard required")
    cache=Path(next(iter(frozen["models"].values()))["snapshot"]).parents[2]
    if os.environ.get("HF_HUB_CACHE")!=str(cache):raise RuntimeError("guard must select the same isolated HF cache")
    out=Path(out).resolve();entries=capture_sources(out,scope_path)
    prepare.write_json(out/"protocol.json",frozen)
    status={"role":role,"completed":False,"timing_comparison":False,"upstream_models_qualified":False}
    status["endpoint"]="all50 IDs and full final-step [1,1,128] logits; selected HF heads return raw FP32 under FP16 weights"
    status["inherited_baseline_label_caveat"]=(
        "Unmodified GPT2-era baseline helper says raw FP16 in its output_normalization prose. "
        "That prose is not the dtype contract here: all selected HF heads return FP32, "
        "and saved full values are independently checked without rounding or fitted tolerance.")
    children=[]
    try:
        from OSDI_Evaluation.resubmission_replay.original_roster.adapters import stack
        torch,transformers=stack()
        status["environment"]={"python":sys.version,"torch":torch.__version__,
            "transformers":transformers.__version__,"executable":sys.executable}
        if role in {"reference","baseline"}:
            from OSDI_Evaluation.resubmission_replay.switching_compare import baseline
            torch.set_num_threads(1)
            baseline.validate_spec(frozen)
            (baseline.run_reference if role=="reference" else baseline.run_baseline)(frozen,out)
        else:
            for port in frozen["ports"].values():
                with socket.socket() as sock:sock.bind(("127.0.0.1",port))
            env=dict(os.environ,**frozen["worker_environment"],
                GENIE_CONTROL_PORT=str(PORTS["control"]),GENIE_DATA_PORT=str(PORTS["data"]),
                HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",PYTHONDONTWRITEBYTECODE="1")
            with (out/"worker.log").open("x") as log:
                worker=subprocess.Popen([sys.executable,"-B","-m",MODULE,"worker","--out",str(out)],
                    env=env,stdout=log,stderr=subprocess.STDOUT);children.append(worker)
                deadline=time.monotonic()+90
                while not (out/"ready.json").is_file():
                    if worker.poll() is not None or time.monotonic()>deadline:raise RuntimeError("worker startup failed")
                    time.sleep(.1)
                with (out/"client.log").open("x") as client_log:
                    client_env=dict(env,CUDA_VISIBLE_DEVICES="",GENIE_CONTROL_PORT=str(PORTS["client_control"]),GENIE_DATA_PORT=str(PORTS["client_data"]))
                    result=subprocess.run([sys.executable,"-B","-m",MODULE,"client","--out",str(out)],
                        env=client_env,stdout=client_log,stderr=subprocess.STDOUT,timeout=240)
                worker.wait(timeout=30)
                if result.returncode or worker.returncode:raise RuntimeError("public child failed; preserve logs/result")
        status["completed"]=True
    except BaseException as exc:status["failure"]={"type":type(exc).__name__,"message":str(exc)}
    finally:
        for proc in children:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=3)
                except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=3)
        changes=[r["original"] for r in entries if not Path(r["original"]).is_file() or prepare.file_sha(r["original"])!=r["sha256"]]
        status["source_unchanged"]=not changes;status["completed"] &= not changes
        try:
            status["checkpoint_unchanged"]=load_scope(scope_path)==frozen
        except BaseException as exc:
            status["checkpoint_unchanged"]=False;status["checkpoint_failure"]=repr(exc)
        status["completed"] &= status["checkpoint_unchanged"]
        prepare.write_json(out/"status.json",status)
        prepare.write_json(out/"source_boundary.json",{"changed_sources":changes,"unchanged":not changes})
        from OSDI_Evaluation.resubmission_continuation.evidence import seal
        seal(out)
    return 0 if status["completed"] else 2


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role",choices=("prepare","reference","baseline","public","worker","client"))
    parser.add_argument("--out",type=Path,required=True);parser.add_argument("--protocol",type=Path)
    parser.add_argument("--construction",type=Path);parser.add_argument("--i-have-gpu-approval",action="store_true")
    args=parser.parse_args()
    if args.role=="prepare":
        if args.out.exists():raise FileExistsError("fresh scope required")
        value=scope(json.loads(args.construction.read_text()));prepare.write_json(args.out,value);load_scope(args.out)
        print(json.dumps({"scope_sha256":p.fingerprint(value),"timing_comparison":False,"gpu_executed":False}));return 0
    if args.role in {"worker","client"}:return asyncio.run(child(args.role,args.out))
    if not args.i_have_gpu_approval or args.protocol is None:raise RuntimeError("main GPU approval and frozen protocol required")
    return run(args.role,args.out,args.protocol)


if __name__=="__main__":raise SystemExit(main())
