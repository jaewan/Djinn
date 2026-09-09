"""Offline preparation of the owner-authorized pinned13B inputs and resource policy."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys

from . import materialize_13b, protocol, support
from OSDI_Evaluation.resubmission_replay.whitebox_13b import prepare as old_prepare
from OSDI_Evaluation.resubmission_replay.whitebox_13b import protocol as old_protocol

PARAGRAPH = ("An experiment compares the same computation before and after an intermediate activation is retained. "
             "The complete output, model identity, input tokens, and layer boundary must remain explicit. ")


def run(download,out):
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="" or not sys.dont_write_bytecode:
        raise RuntimeError("actual input preparation requires hidden CUDA and -B")
    receipt=support.read_json(download)
    if not receipt.get("completed") or receipt.get("model_id")!=materialize_13b.MODEL or receipt.get("revision")!=materialize_13b.REVISION:
        raise ValueError("completed owner-selected materialization required")
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    prepared=old_protocol.actual_protocol()
    prepared["model"].update(snapshot=receipt["snapshot"],revision=receipt["revision"])
    inspected=old_prepare.inspect_local_checkpoint(prepared,verify_payloads=True)
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(Path(receipt["snapshot"])/"tokenizer.json"))
    tok.no_padding();tok.no_truncation()
    piece=tok.encode(PARAGRAPH,add_special_tokens=False).ids
    if not piece:raise ValueError("fixed paragraph encoded empty")
    recipient=[1]+(piece*math.ceil(2047/len(piece)))[:2047]
    donor=recipient[:-1]+[(recipient[-1]+1)%32000]
    recipe={"kind":"explicit_token_ids","description":"BOS1 + repeated frozen paragraph token IDs truncated to2047; donor increments only final ID modulo32000. Deterministic mechanism fixture, not original cloud input or task-quality evidence.",
        "paragraph":PARAGRAPH,"paragraph_token_ids":piece,"add_special_tokens":False,"bos_id":1,
        "repeat_count":math.ceil(2047/len(piece)),"recipient_length":2048,"donor_edit":"last_id=(last_id+1)%32000"}
    prepared["inputs"].update(recipient_ids=recipient,donor_ids=donor,attention_mask=[1]*2048,
        position_ids=list(range(2048)),tokenizer_identity=inspected["tokenizer_identity"],construction=recipe)
    g=protocol.GIB
    prepared["resources"].update(host_state_capacity_bytes=512*protocol.MIB,worker_host_limit_bytes=64*g,
        client_host_limit_bytes=4*g,device_limit_bytes=38*g,device_headroom_bytes=4*g,evidence_limit_bytes=32*g,
        text_capacity_bytes=26*g,data_capacity_bytes=3*g,stack_capacity_bytes=2*g,ring_capacity_bytes=0,
        placement="resident",execution_profile="exclusive_functional")
    result=old_prepare.assess(prepared,verify_payloads=True)
    support.write_json(out/"preparation.json",result)
    support.write_json(out/"prepared_scope.json",prepared)
    if not result["prerequisites_validated"]:raise RuntimeError("actual prerequisite inspection refused")
    scope=protocol.actual_scope(prepared)
    scope["launch"]["worker_env"]={
        "GENIE_VMU_TEXT_RATIO":"0.90","GENIE_VMU_DATA_RATIO":"0.067","GENIE_VMU_STACK_RATIO":"0.033",
        "GENIE_VMU_TEXT_CAP_GB":"26","GENIE_VMU_RING_THRESHOLD":"2.0","GENIE_VMU_RING_BUFFER_GB":"0",
        "GENIE_VMU_RING_BUFFER":"false","GENIE_VMU_SESSION_ARENA_MB":"1",
        "GENIE_VMU_OS_RESERVE_GB":"2","GENIE_VMU_SAFETY_MARGIN_GB":"1","GENIE_VMU_MIN_VIABLE_GB":"6"}
    scope["checkpoint_manifest"]=protocol.checkpoint_inventory(receipt["snapshot"])
    protocol.validate_scope(scope)
    support.validate_config(scope)
    support.write_json(out/"scope.json",scope)
    support.write_json(out/"identity.json",{"scope_sha256":protocol.fingerprint(scope),
        "download_receipt_sha256":protocol.digest(download),"source_sha256":protocol.digest(__file__),
        "parameter_bytes":result["geometry"]["parameter_bytes"],"output_bytes":result["geometry"]["full_output_bytes"],
        "input_construction":recipe,"GPU_qualified":False,"resource_fit":"declared gates, not an observed peak"})
    print(__import__("json").dumps({"prepared":str(out),"revision":scope["model"]["revision"],
        "input_tokens":len(recipient),"GPU_qualified":False,"scope_sha256":protocol.fingerprint(scope)}),flush=True)
    return scope


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--download-receipt",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();run(a.download_receipt,a.out)


if __name__=="__main__":main()
