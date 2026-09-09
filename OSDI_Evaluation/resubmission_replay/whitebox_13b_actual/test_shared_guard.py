"""CPU controls distinguish peers from owned process groups; no GPU access."""
from copy import deepcopy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import pytest

from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual import shared_guard as g
from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual import protocol


def test_peers_do_not_count_as_owned_and_new_peers_are_not_killed():
    snapshot={"free_bytes":10,"processes":[{"pid":11,"memory_bytes":9},{"pid":12,"memory_bytes":2}]}
    groups=g.classify(snapshot,10,getpgid=lambda pid:10 if pid==12 else 99)
    assert groups["own_gpu_bytes"]==2 and [r["pid"] for r in groups["peers"]]==[11]
    g.check_limits(snapshot,groups,own_limit_bytes=3,headroom_bytes=4)
    with pytest.raises(RuntimeError,match="our sampled"):
        g.check_limits(snapshot,groups,own_limit_bytes=1,headroom_bytes=4)
    with pytest.raises(RuntimeError,match="headroom"):
        g.check_limits(snapshot,groups,own_limit_bytes=3,headroom_bytes=11)


def test_exited_pid_is_not_misattributed():
    def missing(_):raise ProcessLookupError()
    assert g.classify({"processes":[{"pid":99,"memory_bytes":1}]},10,getpgid=missing)=={"own":[],"peers":[],"own_gpu_bytes":0}


@pytest.mark.parametrize("slow",[False,True])
def test_termination_targets_only_launched_process_group(slow):
    calls=[]
    class Child:
        pid=123
        def poll(self):return 0
    remaining=iter(([{"pid":124}],[]) if slow else ([],))
    result=g.stop_owned_group(Child(),killpg=lambda group,sig:calls.append((group,sig)),
        members=lambda group:next(remaining),grace_s=0,kill_grace_s=0)
    assert calls==[(123,signal.SIGTERM)]+([(123,signal.SIGKILL)] if slow else [])
    assert result["cleanup_complete"] and result["active_remaining"]==[]


def launch_fixture(tmp_path):
    checkpoint=tmp_path/"checkpoint"
    checkpoint.mkdir()
    config={"model_type":"llama","num_hidden_layers":40,"hidden_size":32,"intermediate_size":64,
        "num_attention_heads":4,"num_key_value_heads":4,"vocab_size":128,"pretraining_tp":1,
        "torch_dtype":"float16","tie_word_embeddings":False,"max_position_embeddings":4096}
    (checkpoint/"config.json").write_text(json.dumps(config))
    # Header/payload loading belongs to the real loader, never exercised here.
    (checkpoint/"model.safetensors").write_bytes(b"CPU guard metadata fixture, not a checkpoint")
    scope=protocol.small_scope(checkpoint,shared=True)
    scope["checkpoint_manifest"]=protocol.checkpoint_inventory(checkpoint)
    scope_path=tmp_path/"scope.json"
    scope_path.write_text(json.dumps(scope))
    command=[sys.executable,"-B","-m",g.RUN_MODULE,"native","--scope",str(scope_path),
        "--out",str(tmp_path/"new-capture"),"--i-have-gpu-approval"]
    return scope,scope_path,command


def validate(path,command,**overrides):
    args={"own_limit_bytes":4*1024**3,"headroom_bytes":4*1024**3,"timeout":300}
    return g.validate_launch(path,command,**dict(args,**overrides))


@pytest.mark.parametrize("role",["native","public"])
def test_known_role_is_bound_to_small_scope_and_caps(tmp_path,role):
    scope,path,command=launch_fixture(tmp_path)
    command[4]=role
    result=validate(path,command)
    assert result["scope_sha256"]==protocol.fingerprint(scope)
    assert result["selected_cuts"]==[10] and result["role"]==role


@pytest.mark.parametrize("mutation",["actual13b","exclusive","interpreter","module","role","extra",
    "no_approval","wrong_scope","existing_output","own_cap","headroom","deadline"])
def test_unsafe_or_misbound_launches_refuse(tmp_path,mutation):
    scope,path,command=launch_fixture(tmp_path)
    options={}
    if mutation=="actual13b":scope["profile"]="actual13b"
    elif mutation=="exclusive":scope["launch"]["execution_profile"]="exclusive_functional"
    elif mutation=="interpreter":command[0]="/different/venv/bin/python"
    elif mutation=="module":command[3]="unrelated.module"
    elif mutation=="role":command[4]="cpu"
    elif mutation=="extra":command.append("--unexpected")
    elif mutation=="no_approval":command[-1]="--other"
    elif mutation=="wrong_scope":command[6]=str(tmp_path/"different.json")
    elif mutation=="existing_output":Path(command[8]).mkdir()
    elif mutation=="own_cap":options["own_limit_bytes"]=3*1024**3
    elif mutation=="headroom":options["headroom_bytes"]=5*1024**3
    elif mutation=="deadline":options["timeout"]=301
    path.write_text(json.dumps(scope))
    with pytest.raises(ValueError):validate(path,command,**options)


def test_gpu_census_queries_have_timeouts(monkeypatch):
    calls=[]
    def query(command,**kwargs):
        calls.append(kwargs)
        return "GPU-1, A40, 570.0, 45000, 40000, 1\n" if "--query-gpu=" in command[1] else "12, 5\n"
    monkeypatch.setattr(g.subprocess,"check_output",query)
    snapshot=g.gpu_snapshot()
    assert snapshot["processes"]==[{"pid":12,"memory_bytes":5*1024**2}]
    assert len(calls)==2 and all(call["timeout"]==g.QUERY_TIMEOUT_S for call in calls)


def test_census_failure_is_unknown_not_false_clean(tmp_path,monkeypatch):
    log=tmp_path/"guard.log"
    monkeypatch.setattr(sys,"argv",["guard","--scope",str(tmp_path/"unused.json"),"--log",str(log),
        "--lock-dir",str(tmp_path/"lock"),"--","placeholder"])
    monkeypatch.setattr(g,"validate_launch",lambda *a,**k:{"role":"native"})
    def unavailable():raise subprocess.TimeoutExpired("nvidia-smi",g.QUERY_TIMEOUT_S)
    monkeypatch.setattr(g,"gpu_snapshot",unavailable)
    monkeypatch.setattr(g.subprocess,"Popen",lambda *a,**k:pytest.fail("launch must not happen after unavailable preflight"))
    assert g.main()==2
    status=json.loads(log.with_suffix(".status.json").read_text())
    assert status["final"] is None and status["final_own"] is None
    assert status["final_census_error"] and status["failure"]
    assert status["returncode"] is None and status["peer_termination_attempts"]==0


def test_exited_leader_cpu_descendant_is_killed_but_peer_survives():
    descendant_code="import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);print('ready',flush=True);time.sleep(60)"
    parent_code=("import subprocess,sys;"
        f"c=subprocess.Popen([sys.executable,'-B','-c',{descendant_code!r}],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True);"
        "assert c.stdout.readline().strip()=='ready';print(c.pid,flush=True)")
    peer=subprocess.Popen([sys.executable,"-B","-c","import time;time.sleep(60)"],
        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
    child=subprocess.Popen([sys.executable,"-B","-c",parent_code],stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,text=True,start_new_session=True)
    try:
        output,error=child.communicate(timeout=5)
        assert child.returncode==0,error
        descendant=int(output.strip())
        assert any(row["pid"]==descendant for row in g.group_members(child.pid))
        receipt=g.stop_owned_group(child,grace_s=.05,kill_grace_s=1)
        assert receipt["cleanup_complete"] and receipt["active_remaining"]==[]
        assert receipt["signals"]==[signal.SIGTERM,signal.SIGKILL]
        assert peer.poll() is None
    finally:
        g.stop_owned_group(child,grace_s=.05,kill_grace_s=1)
        peer.terminate();peer.wait(timeout=5)
