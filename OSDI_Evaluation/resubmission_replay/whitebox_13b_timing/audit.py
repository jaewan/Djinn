"""Sealed independent single-arm audits and source-bound three-arm summaries."""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback
from . import protocol,support


def single(capture,guard,out):
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="" or not sys.dont_write_bytecode:
        raise RuntimeError("saved-data audit requires hidden CUDA and -B")
    from . import reduce as reader
    from OSDI_Evaluation.resubmission_continuation.evidence import seal,verify
    capture,guard,out=map(lambda p:Path(p).resolve(),(capture,guard,out))
    census=guard.with_name(guard.name.removesuffix(".status.json")+".census.jsonl")
    support.snapshot(out,extra=[guard,census,capture/"manifest.json",capture/"scope.json",capture/"source_manifest.json"])
    completion={"accepted":False,"gpu_executed":False,"capture":str(capture),"guard":str(guard),"failure":None}
    result=None
    try:
        result=reader.evaluate(capture,guard=guard)
        support.write_json(out/"reduction.json",result)
        completion["accepted"]=result["accepted"]
        if result["accepted"]:
            report=support.read_json(capture/"report.json")
            spec=report["spec"]
            completion.update(arm=report["arm"],mode=spec["mode"],capture_manifest_sha256=protocol.digest(capture/"manifest.json"),
                scope_sha256=protocol.fingerprint(spec),reader_sha256=protocol.digest(reader.__file__))
            if spec["mode"]=="qualify":
                support.write_json(out/"admission.json",{"schema":"r9ag-pilot-admission/1","accepted":True,
                    "arm":report["arm"],"mode":"qualify","base_scope_sha256":protocol.fingerprint(spec["base_scope"]),
                    "qualification_spec_sha256":protocol.fingerprint(spec),"qualification_capture":str(capture),
                    "qualification_manifest_sha256":protocol.digest(capture/"manifest.json"),
                    "sources":[{"original":r["original"],"sha256":r["sha256"]}
                        for r in support.read_json(capture/"source_manifest.json")["files"]]})
    except BaseException as exc:completion["failure"]={"error":repr(exc),"traceback":traceback.format_exc()}
    boundary=support.source_boundary(out);support.write_json(out/"source_boundary.json",boundary)
    completion["source_unchanged"]=boundary["unchanged"];completion["accepted"] &= boundary["unchanged"]
    support.write_json(out/"completion.json",completion);seal(out);verify(out)
    print(json.dumps({**completion,"checks":len(result.get("checks",[])) if result else 0,
        "failed_checks":[r for r in result.get("checks",[]) if not r["passed"]] if result else []}),flush=True)
    return 0 if completion["accepted"] else 2


def compare(audits,out):
    from OSDI_Evaluation.resubmission_continuation.evidence import seal,verify
    out=Path(out).resolve();audits=[Path(p).resolve() for p in audits]
    if len(audits)!=3:raise ValueError("three complete source-bound arm audits required")
    support.snapshot(out,extra=[p/"manifest.json" for p in audits])
    result={"schema":"r9ag-compared-audits/1","accepted":False,"cells":[],"failure":None,
        "statistical_significance":False,"whole_program_optimality":False,"application_benefit_established":False}
    try:
        data={};spec=None;last_end=None;source_set=None
        for expected,path in zip(protocol.ARMS,audits):
            verify(path);done=support.read_json(path/"completion.json");reduced=support.read_json(path/"reduction.json")
            if done.get("accepted") is not True or reduced.get("accepted") is not True or done["arm"]!=expected or done["mode"]!="pilot":
                raise ValueError("all three accepted pilot audits in prospective order required")
            root=Path(done["capture"]);verify(root)
            if protocol.digest(root/"manifest.json")!=done["capture_manifest_sha256"]:raise ValueError("audited capture changed")
            report=support.read_json(root/"report.json")
            if spec is None:spec=report["spec"]
            if protocol.fingerprint(report["spec"])!=protocol.fingerprint(spec):raise ValueError("comparison scope differs")
            current={r["original"]:r["sha256"] for r in support.read_json(root/"source_manifest.json")["files"]
                if "/djinn/" in r["original"] or "/whitebox_13b_timing/" in r["original"] or "/whitebox_13b_actual/" in r["original"]}
            if source_set is None:source_set=current
            if not current or current!=source_set:raise ValueError("comparison executable source differs")
            start=report["episodes"][0]["start_ns"];end=report["episodes"][-1]["close_completed_ns"]
            if last_end is not None and start<=last_end:raise ValueError("arm order/overlap differs")
            last_end=end
            data[expected]={"audit":str(path),"audit_manifest_sha256":protocol.digest(path/"manifest.json"),
                "capture":str(root),"episodes":reduced["episodes"]}
        for cut in protocol.CUTS:
            rows={arm:next(r for r in value["episodes"] if r["cut_count"]==cut and not r["warmup"]) for arm,value in data.items()}
            result["cells"].append({"cut_count":cut,"arms":rows,
                "djinn_over_retained_episode_ratio":rows["djinn"]["episode_ms"]/rows["retained"]["episode_ms"],
                "djinn_over_recompute_episode_ratio":rows["djinn"]["episode_ms"]/rows["recompute"]["episode_ms"]})
        result.update(accepted=True,arms=data,spec=spec,
            scope="one ordered uncached execution-policy pilot; full outputs; no statistical or best-application claim")
    except BaseException as exc:result["failure"]={"error":repr(exc),"traceback":traceback.format_exc()}
    boundary=support.source_boundary(out);support.write_json(out/"source_boundary.json",boundary)
    result["accepted"] &= boundary["unchanged"]
    support.write_json(out/"comparison.json",result);seal(out)
    print(json.dumps(result),flush=True)
    return 0 if result["accepted"] else 2


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("role",choices=["single","compare"]);p.add_argument("--capture",type=Path)
    p.add_argument("--guard",type=Path);p.add_argument("--audits",type=Path,nargs=3)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.role=="single":
        if a.capture is None or a.guard is None:p.error("capture and guard required")
        raise SystemExit(single(a.capture,a.guard,a.out))
    if not a.audits:p.error("three audit captures required")
    raise SystemExit(compare(a.audits,a.out))
