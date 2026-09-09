"""Main role runner and captured CPU gate; never imports public code into native."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
import xml.etree.ElementTree as ET

from . import protocol, support

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]


def cpu_gate(out):
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="" or not sys.dont_write_bytecode:
        raise RuntimeError("CPU gate requires hidden CUDA and -B")
    from OSDI_Evaluation.resubmission_continuation.evidence import seal
    support.snapshot(out)
    out=Path(out).resolve()
    summary={"schema":"r9af-cpu-integration/1","accepted":False,"files":[],"failure":None,
        "gpu_executed":False,"actual_model_qualified":False}
    try:
        tests=sorted(HERE.glob("test_*.py"))
        if len(tests)<5:raise RuntimeError("all parallel test lanes are required")
        for test in tests:
            log=out/(test.stem+".log");xml=out/(test.stem+".xml")
            command=[sys.executable,"-B","-m","pytest","-q","-p","no:cacheprovider","--import-mode=importlib",
                "--junitxml="+str(xml),str(test)]
            with log.open("x") as stream:
                child=subprocess.run(command,cwd=REPO,env=dict(os.environ,CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1",
                    MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1"),
                    stdout=stream,stderr=subprocess.STDOUT,timeout=180)
            tree=ET.parse(xml).getroot()
            cases=list(tree.iter("testcase"));suites=list(tree.iter("testsuite"))
            failures=sum(c.find("failure") is not None or c.find("error") is not None for c in cases)
            skips=sum(c.find("skipped") is not None for c in cases)
            row={"test_file":str(test.relative_to(REPO)),"command":command,"returncode":child.returncode,
                "primary_testcase_elements":len(cases),"reported_tests_including_subtests":sum(int(s.attrib["tests"]) for s in suites),
                "failures":failures,"skips":skips,"accepted":child.returncode==0 and bool(cases) and not(failures or skips)}
            summary["files"].append(row)
        summary["accepted"]=all(r["accepted"] for r in summary["files"])
    except BaseException as exc:summary["failure"]={"error":repr(exc),"traceback":traceback.format_exc()}
    finally:
        boundary=support.source_boundary(out)
        support.write_json(out/"source_boundary.json",boundary)
        summary["source_unchanged"]=boundary["unchanged"]
        summary["accepted"]=summary["accepted"] and boundary["unchanged"]
        support.write_json(out/"summary.json",summary);seal(out)
    print(json.dumps({"capture":str(out),"accepted":summary["accepted"],"failure":summary["failure"]}),flush=True)
    return 0 if summary["accepted"] else 2


def native(scope_path,out):
    from OSDI_Evaluation.resubmission_continuation.evidence import seal
    scope=support.read_json(scope_path)
    protocol.validate_scope(scope)
    support.snapshot(out,extra=[scope_path])
    out=Path(out).resolve()
    support.write_json(out/"scope.json",scope)
    summary={"completed":False,"failure":None,"accepted":False,"independent_reduction_required":True}
    try:
        from .native import run as acquire
        result=acquire(scope,out,device="cuda:0")
        summary["completed"]=result["completed"]
    except BaseException as exc:summary["failure"]={"error":repr(exc),"traceback":traceback.format_exc()}
    finally:
        boundary=support.source_boundary(out)
        support.write_json(out/"source_boundary.json",boundary)
        summary["source_unchanged"]=boundary["unchanged"]
        checkpoint_boundary={"unchanged":False,"manifest":scope["checkpoint_manifest"]}
        try:
            protocol.validate_scope(scope,require_files=True)
            checkpoint_boundary["unchanged"]=True
        except Exception as exc:
            checkpoint_boundary["error"]=repr(exc)
        support.write_json(out/"checkpoint_boundary.json",checkpoint_boundary)
        size=sum(path.stat().st_size for path in out.rglob("*") if path.is_file())
        within_limit=size <= scope["resources"]["evidence_limit_bytes"]
        support.write_json(out/"capture_bytes.json",{"observed_before_manifest_bytes":size,
            "limit_bytes":scope["resources"]["evidence_limit_bytes"],"within_limit":within_limit})
        summary["checkpoint_unchanged"]=checkpoint_boundary["unchanged"]
        summary["acquisition_completed"]=(summary["completed"] and boundary["unchanged"]
            and checkpoint_boundary["unchanged"] and within_limit)
        support.write_json(out/"summary.json",summary);seal(out)
    print(json.dumps(summary),flush=True)
    return 0 if summary.get("acquisition_completed") else 2


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("role",choices=["cpu","native","public","dry-run"])
    p.add_argument("--scope",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--i-have-gpu-approval",action="store_true")
    a=p.parse_args()
    if a.role=="cpu":
        if a.out is None:p.error("fresh output required")
        return cpu_gate(a.out)
    if a.scope is None:p.error("prospective scope required")
    scope=support.read_json(a.scope)
    if a.role=="dry-run":
        try:protocol.validate_scope(scope)
        except Exception as exc:
            print(json.dumps({"launch_ready":False,"gpu_executed":False,"error":str(exc)}));return 2
        print(json.dumps({"prerequisites_valid":True,"gpu_executed":False,"qualified":False,
            "selected_cuts":scope["launch"]["selected_cuts"]}));return 0
    if not a.i_have_gpu_approval or a.out is None:p.error("main scheduling, external guard and fresh output required")
    if a.role=="native":return native(a.scope,a.out)
    from .public import run as acquire
    return acquire(a.scope,a.out)


if __name__=="__main__":
    raise SystemExit(main())
