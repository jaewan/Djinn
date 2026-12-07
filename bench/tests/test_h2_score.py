import hashlib
import json
from pathlib import Path
import pytest
from h2.score import grade


def dump(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.mark.parametrize("problem,expected", [("shape","wrong_output"),("dtype","wrong_output"),("hash","wrong_output"),("duplicate","missing_or_duplicate_output"),("missing","missing_or_duplicate_output"),("none","ok")])
def test_grader_retains_bad_and_missing_offers(tmp_path, problem, expected):
    run, oracle = tmp_path/"a", tmp_path/"b"
    run.mkdir()
    oracle.mkdir()
    signature = dict(event="visible", tenant="t0", step=1, shape=[1,1,2], dtype="float32", sha256="ab")
    observed = dict(signature)
    if problem in ("shape","dtype","hash"):
        observed[{"hash":"sha256"}.get(problem,problem)] = "changed"
    dump(oracle/"x.jsonl", [dict(event="reference", trace_sha256="x"),signature])
    dump(run/"events.jsonl", [observed] * (2 if problem=="duplicate" else 0 if problem=="missing" else 1))
    dump(run/"results.jsonl", [dict(kind="run",start=0,trace="/tmp/x.jsonl",duration_s=10,trace_header=dict(warmup_s=0),trace_sha256="x",harness_sha256="h"),
        dict(kind="step",tenant="t0",step=1,status="ok",ready=1,end=1.1),
        dict(kind="step",tenant="t1",step=1,status="unfinished",ready=8,end=None),
        dict(kind="run_end",errors=[])])
    scored = grade(run,oracle)
    assert scored["offered"] == 2
    assert scored["strict"] == (problem=="none")
    assert scored["all_status"][expected] == 1
    assert scored["all_status"]["unfinished"] == 1


def test_offer_audit_rejects_omission_and_clock_slip(tmp_path):
    from h2.score import audit_offers
    path=tmp_path/"schedule.jsonl"
    dump(path,[dict(kind="tenant",tenant="t",start_s=0)] +
              [dict(kind="step",tenant="t",step=i,think_before_s=g) for i,g in enumerate((0,2,2))])
    steps=[dict(tenant="t",step=0,ready=20,end=25)]
    missing,errors=audit_offers(path,steps,20,30,False)
    assert [(x["step"],x["ready"]) for x in missing] == [(1,27)]
    assert errors
    missing,_=audit_offers(path,steps,20,30,True)
    assert [(x["step"],x["ready"]) for x in missing] == [(1,22),(2,24)]
    steps += [dict(tenant="t",step=1,ready=27,end=29)]
    missing,errors=audit_offers(path,steps,20,30,True)
    assert any("changed release" in s for s in errors)
