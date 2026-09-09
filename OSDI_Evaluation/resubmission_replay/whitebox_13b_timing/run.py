"""Bounded separately launched worker/client acquisition. No hidden GPU sharing."""
import argparse
import asyncio
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback
import xml.etree.ElementTree as ET
from . import protocol, support

MODULE="OSDI_Evaluation.resubmission_replay.whitebox_13b_timing.run"


def cpu_gate(out):
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="" or not sys.dont_write_bytecode:
        raise RuntimeError("CPU gate requires hidden CUDA and -B")
    from OSDI_Evaluation.resubmission_continuation.evidence import seal
    support.snapshot(out);out=Path(out)
    result={"schema":"r9ag-cpu-gate/1","accepted":False,"files":[]}
    try:
        tests=sorted(Path(__file__).parent.glob("test_*.py"))
        if len(tests)<5:raise RuntimeError("all CPU lanes including common client required")
        for test in tests:
            xml=out/(test.stem+".xml")
            command=[sys.executable,"-B","-m","pytest","-q","-p","no:cacheprovider","--import-mode=importlib",
                "--junitxml="+str(xml.resolve()),str(test)]
            with (out/(test.stem+".log")).open("x") as log:
                child=subprocess.run(command,cwd=support.REPO,stdout=log,stderr=subprocess.STDOUT,timeout=180,
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1"))
            root=ET.parse(xml).getroot();cases=list(root.iter("testcase"));suites=list(root.iter("testsuite"))
            failures=sum(c.find("failure") is not None or c.find("error") is not None for c in cases)
            skips=sum(c.find("skipped") is not None for c in cases)
            result["files"].append({"file":str(test),"command":command,"returncode":child.returncode,
                "primary_tests":len(cases),"reported_tests_with_subtests":sum(int(s.attrib["tests"]) for s in suites),
                "failures":failures,"skips":skips,"accepted":child.returncode==0 and bool(cases) and not(failures or skips)})
        result["accepted"]=all(row["accepted"] for row in result["files"])
    except BaseException as exc:result["failure"]={"error":repr(exc),"traceback":traceback.format_exc()}
    boundary=support.source_boundary(out);support.write_json(out/"source_boundary.json",boundary)
    result["source_unchanged"]=boundary["unchanged"];result["accepted"] &= boundary["unchanged"]
    support.write_json(out/"summary.json",result);seal(out)
    print(__import__('json').dumps(result),flush=True)
    return 0 if result["accepted"] else 2


def preflight(spec):
    from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual.public import preflight_ports
    preflight_ports(spec["base_scope"])
    with socket.socket() as sock: sock.bind(("127.0.0.1",spec["launch"]["baseline_port"]))


def pilot_admission(spec,arm,path):
    from OSDI_Evaluation.resubmission_continuation.evidence import verify
    from copy import deepcopy
    path=Path(path).resolve(strict=True)
    manifest=verify(path.parent)
    if path.name not in {row["file"] for row in manifest["files"]}:raise ValueError("admission receipt not sealed")
    gate=support.read_json(path)
    completion=support.read_json(path.parent/"completion.json")
    reduction=support.read_json(path.parent/"reduction.json")
    if (completion.get("accepted") is not True or reduction.get("accepted") is not True
        or reduction.get("capture_custody_qualified") is not True
        or not reduction.get("checks") or not all(row.get("passed") is True for row in reduction["checks"])):
        raise ValueError("audit completion/full independent custody did not qualify")
    qualifying=deepcopy(spec);qualifying.update(mode="qualify",warmup_cuts=[])
    if (gate.get("schema")!="r9ag-pilot-admission/1" or gate.get("accepted") is not True
        or gate.get("arm")!=arm or gate.get("mode")!="qualify"
        or gate.get("base_scope_sha256")!=support.fingerprint(spec["base_scope"])
        or gate.get("qualification_spec_sha256")!=support.fingerprint(qualifying)):
        raise ValueError("sealed qualification does not accept this arm/config")
    capture=Path(gate["qualification_capture"]).resolve(strict=True)
    if completion.get("capture")!=str(capture) or completion.get("arm")!=arm or completion.get("mode")!="qualify":
        raise ValueError("audit completion/capture identity differs")
    if protocol.digest(capture/"manifest.json")!=gate["qualification_manifest_sha256"]:
        raise ValueError("qualified acquisition identity changed")
    verify(capture)
    report=support.read_json(capture/"report.json")
    if report["scope_sha256"]!=support.fingerprint(qualifying) or report["arm"]!=arm or not report["completed"]:
        raise ValueError("qualified capture differs from admission")
    sources=gate.get("sources")
    if type(sources) is not list or not sources:raise ValueError("nonempty qualified source identities required")
    sealed_sources=support.read_json(capture/"source_manifest.json")["files"]
    expected={row["original"]:row["sha256"] for row in sealed_sources}
    if len(sources)!=len(expected) or {r["original"]:r["sha256"] for r in sources}!=expected:
        raise ValueError("admission does not cover complete qualified source inventory")
    for row in sources:
        if protocol.digest(row["original"])!=row["sha256"]:raise ValueError("qualified source changed before pilot")
    return gate


def acquire(spec_path,out,arm,qualification=None):
    from OSDI_Evaluation.resubmission_continuation.evidence import seal
    spec=support.read_json(spec_path);protocol.validate(spec)
    if arm not in spec["arms"]: raise ValueError("unselected arm")
    preflight(spec)
    if spec["mode"]=="pilot":
        if qualification is None: raise ValueError("new bridge qualification receipt required before pilot")
        pilot_admission(spec,arm,qualification)
    support.snapshot(out,extra=[spec_path]+([qualification] if qualification else []))
    out=Path(out).resolve();support.write_json(out/"scope.json",spec)
    summary={"completed":False,"arm":arm,"failure":None,"independent_reduction_required":True}
    worker=client=None
    try:
        receipt_path,receipt=support.issue_receipt(spec,out)
        env=dict(os.environ,R9AG_RECEIPT_PATH=str(receipt_path),R9AG_RECEIPT_SHA256=support.fingerprint(receipt),
            HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
            TOKENIZERS_PARALLELISM="false",PYTHONDONTWRITEBYTECODE="1",PYTHONUNBUFFERED="1")
        for key in ("HF_TOKEN","HUGGINGFACE_HUB_TOKEN","HUGGINGFACE_API_KEY"): env.pop(key,None)
        env.update(spec["base_scope"]["launch"]["worker_env"])
        resources=spec["base_scope"]["resources"]
        env["DJINN_PERSISTENT_HOST_CAPACITY_GB"]=str(resources["host_state_capacity_bytes"]/1024**3)
        env["DJINN_SESSION_LEASE_TIMEOUT_SECONDS"]=str(spec["launch"]["deadline_s"]+300)
        env["DJINN_MODEL_REGISTRATION_TIMEOUT_S"]=str(spec["launch"]["deadline_s"])
        ports=spec["base_scope"]["launch"]["ports"]
        env.update(GENIE_CONTROL_PORT=str(ports["control"]),GENIE_DATA_PORT=str(ports["data"]))
        args=[sys.executable,"-B","-m",MODULE,"--spec",str(out/"scope.json"),"--out",str(out),"--arm",arm,
            "--receipt",str(receipt_path)]
        with (out/"worker.log").open("x") as log:
            worker=subprocess.Popen(args+["--role","worker"],cwd=support.REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
            started=time.monotonic()
            while not (out/"ready.json").is_file():
                if worker.poll() is not None: raise RuntimeError("worker exited before ready; inspect worker.log")
                if time.monotonic()-started>spec["launch"]["deadline_s"]: raise TimeoutError("worker readiness deadline")
                time.sleep(.05)
            ready=support.read_json(out/"ready.json")
            if ready["scope_sha256"]!=support.fingerprint(spec) or ready["receipt_sha256"]!=support.fingerprint(receipt):
                raise ValueError("worker ready scope/receipt binding differs")
            with (out/"client.log").open("x") as client_log:
                client=subprocess.Popen(args+["--role","client"],cwd=support.REPO,
                    env=dict(env,CUDA_VISIBLE_DEVICES="",GENIE_CONTROL_PORT=str(ports["control"]+10),
                        GENIE_DATA_PORT=str(ports["data"]+10)),stdout=client_log,stderr=subprocess.STDOUT)
                client.wait(timeout=spec["launch"]["deadline_s"])
            worker.wait(timeout=70)
        summary.update(client_returncode=client.returncode,worker_returncode=worker.returncode)
        if client.returncode or worker.returncode: raise RuntimeError("worker/client failed; inspect complete logs")
        if support.read_json(out/"report.json")["completed"] is not True: raise RuntimeError("incomplete client history")
        summary["completed"]=True
    except BaseException as exc: summary["failure"]={"error":repr(exc),"traceback":traceback.format_exc()}
    finally:
        for child in (client,worker):
            if child is not None and child.poll() is None:
                child.terminate()
                try: child.wait(timeout=10)
                except subprocess.TimeoutExpired: child.kill();child.wait(timeout=10)
        boundary=support.source_boundary(out);support.write_json(out/"source_boundary.json",boundary)
        checkpoint={"unchanged":False}
        try:
            support.full_checkpoint_check(spec);checkpoint["unchanged"]=True
        except Exception as exc: checkpoint["error"]=repr(exc)
        support.write_json(out/"checkpoint_boundary.json",checkpoint)
        size=sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
        within=size<=spec["base_scope"]["resources"]["evidence_limit_bytes"]
        support.write_json(out/"capture_bytes.json",{"observed_before_manifest_bytes":size,"within_limit":within,
            "limit_bytes":spec["base_scope"]["resources"]["evidence_limit_bytes"]})
        summary.update(source_unchanged=boundary["unchanged"],checkpoint_unchanged=checkpoint["unchanged"],
            acquisition_completed=summary["completed"] and boundary["unchanged"] and checkpoint["unchanged"] and within)
        support.write_json(out/"summary.json",summary);seal(out)
    print(__import__('json').dumps(summary),flush=True)
    return 0 if summary["acquisition_completed"] else 2


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--role",choices=["cpu","acquire","worker","client"],default="acquire")
    p.add_argument("--spec",type=Path);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--arm",choices=protocol.ARMS);p.add_argument("--receipt",type=Path)
    p.add_argument("--qualification",type=Path);p.add_argument("--i-have-gpu-approval",action="store_true")
    a=p.parse_args()
    if a.role=="cpu":return cpu_gate(a.out)
    if a.spec is None or a.arm is None:p.error("scope and arm required")
    if a.role=="acquire":
        if not a.i_have_gpu_approval: p.error("explicit guarded GPU scheduling required")
        return acquire(a.spec,a.out,a.arm,a.qualification)
    if a.receipt is None: p.error("child acquisition receipt required")
    spec=support.read_json(a.spec);support.validate_child(spec,a.receipt)
    if a.role=="client":
        from .client import run
        return asyncio.run(run(spec,a.out,a.receipt,a.arm))
    if a.arm=="djinn":
        from .djinn_arm import worker
        asyncio.run(worker(spec,a.out,a.receipt,arm=a.arm))
    else:
        from .retained import worker
        worker(spec,a.out,a.receipt,arm=a.arm)
    return 0


if __name__=="__main__": raise SystemExit(main())
