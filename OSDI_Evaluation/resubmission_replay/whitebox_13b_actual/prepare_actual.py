"""Offline preparation of the owner-authorized pinned13B inputs and resource policy."""
from __future__ import annotations

import argparse
import math
import os
import csv
import io
import shutil
import subprocess
import time
from pathlib import Path
import sys

from . import materialize_13b, protocol, support
from OSDI_Evaluation.resubmission_replay.whitebox_13b import prepare as old_prepare
from OSDI_Evaluation.resubmission_replay.whitebox_13b import protocol as old_protocol

PARAGRAPH = ("An experiment compares the same computation before and after an intermediate activation is retained. "
             "The complete output, model identity, input tokens, and layer boundary must remain explicit. ")



H100_PROFILE_SCHEMA = "djinn-h100-hardware/1"
H100_MIN_RAM_BYTES = 72 * protocol.GIB
# All functional captures plus six timing qualifications/pilots and a control;
# checkpoint must already exist. This is a floor, not a campaign reservation.
H100_MIN_FREE_DISK_BYTES = 96 * protocol.GIB


def observe_h100(uuid, storage_path):
    """Read driver/host metadata without importing Torch or initializing CUDA."""
    command = ["nvidia-smi", "--query-gpu=name,uuid,memory.total,memory.free,mig.mode.current",
               "--format=csv,noheader,nounits"]
    rows = list(csv.reader(io.StringIO(subprocess.run(
        command, check=True, capture_output=True, text=True, timeout=15).stdout)))
    matching = [[v.strip() for v in row] for row in rows if len(row) == 5 and row[1].strip() == uuid]
    if len(matching) != 1:
        raise ValueError("profile GPU UUID absent or ambiguous")
    name, gpu_uuid, total, free, mig = matching[0]
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in {"MemTotal", "MemAvailable"}:
            mem[key] = int(value.split()[0]) * 1024
    path = Path(storage_path).resolve(strict=True)
    return {"schema": H100_PROFILE_SCHEMA,
            "gpu": {"name": name, "uuid": gpu_uuid, "total_bytes": int(total)*protocol.MIB,
                    "free_bytes": int(free)*protocol.MIB, "mig_mode": mig},
            "host": {"ram_total_bytes": mem["MemTotal"], "ram_available_bytes": mem["MemAvailable"]},
            "storage": {"path": str(path), "free_bytes": shutil.disk_usage(path).free}}


def h100_policy(profile):
    """Derive ceilings from the full-device maximum safe VMU capacity.

    The runtime uses min(total - OS reserve, free - safety margin). Deriving
    Data/Stack against total - OS reserve bounds them even if free memory rises
    between preparation and launch. Text is independently capped at 26 GiB.
    """
    if profile.get("schema") != H100_PROFILE_SCHEMA:
        raise ValueError("explicit H100 hardware profile schema required")
    gpu, host, storage = (profile[k] for k in ("gpu", "host", "storage"))
    if "H100" not in gpu["name"] or not gpu["uuid"].startswith("GPU-"):
        raise ValueError("full H100 GPU identity required")
    if gpu["mig_mode"] != "Disabled":
        raise ValueError("MIG must be disabled; a slice is not this H100 profile")
    total, free = gpu["total_bytes"], gpu["free_bytes"]
    if any(type(v) is not int or v <= 0 for v in (total, free, host["ram_total_bytes"],
            host["ram_available_bytes"], storage["free_bytes"])):
        raise ValueError("positive integer observed capacities required")
    if not 79*protocol.GIB <= total <= 81*protocol.GIB or free > total:
        raise ValueError("selected full 80 GB H100 capacity required")
    if free < 42*protocol.GIB:
        raise ValueError("H100 preparation requires 38 GiB GPU budget plus 4 GiB free headroom")
    if min(host["ram_total_bytes"], host["ram_available_bytes"]) < H100_MIN_RAM_BYTES:
        raise ValueError("H100 preparation requires at least 72 GiB available host RAM")
    if not Path(storage["path"]).is_absolute() or storage["free_bytes"] < H100_MIN_FREE_DISK_BYTES:
        raise ValueError("H100 preparation requires absolute evidence storage with 96 GiB free")
    # nvidia-smi reports integer MiB; cover its entire reporting bucket so
    # byte-resolution CUDA properties cannot exceed the derived ceilings.
    safe_max = total + protocol.MIB - 1 - 2*protocol.GIB
    # One-byte inward bias avoids floating-point rounding above a ceiling.
    data = (3*protocol.GIB-1)/safe_max
    stack = (2*protocol.GIB-1)/safe_max
    env = {"GENIE_VMU_TEXT_RATIO": repr(1-data-stack),
           "GENIE_VMU_DATA_RATIO": repr(data), "GENIE_VMU_STACK_RATIO": repr(stack),
           "GENIE_VMU_TEXT_CAP_GB": "26", "GENIE_VMU_RING_THRESHOLD": "2.0",
           "GENIE_VMU_RING_BUFFER_GB": "0", "GENIE_VMU_RING_BUFFER": "false",
           "GENIE_VMU_SESSION_ARENA_MB": "1", "GENIE_VMU_OS_RESERVE_GB": "2",
           "GENIE_VMU_SAFETY_MARGIN_GB": "1", "GENIE_VMU_MIN_VIABLE_GB": "6"}
    resources = {"text_capacity_bytes":26*protocol.GIB, "data_capacity_bytes":3*protocol.GIB,
                 "stack_capacity_bytes":2*protocol.GIB, "device_headroom_bytes":4*protocol.GIB}
    modeled = protocol.vmu_policy({"launch":{"worker_env":env}, "resources":resources},
                                 total_bytes=total, initial_free_bytes=free)
    return env, modeled


def validate_h100_profile(profile, out):
    h100_policy(profile)
    storage = Path(profile["storage"]["path"]).resolve(strict=True)
    output = Path(out).resolve()
    if not output.is_relative_to(storage):
        raise ValueError("H100 output must be below the profiled evidence storage")
    live = observe_h100(profile["gpu"]["uuid"], storage)
    for key in ("name", "uuid", "total_bytes", "mig_mode"):
        if live["gpu"][key] != profile["gpu"][key]:
            raise ValueError("live GPU differs from explicit H100 profile: " + key)
    env, modeled = h100_policy(live)
    return live, env, modeled


def run(download,out,hardware_profile=None):
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="" or not sys.dont_write_bytecode:
        raise RuntimeError("actual input preparation requires hidden CUDA and -B")
    h100 = None
    if hardware_profile is not None:
        h100 = validate_h100_profile(support.read_json(hardware_profile), out)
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
    if h100 is not None:
        scope["launch"]["worker_env"] = h100[1]
    scope["checkpoint_manifest"]=protocol.checkpoint_inventory(receipt["snapshot"])
    protocol.validate_scope(scope)
    support.validate_config(scope)
    support.write_json(out/"scope.json",scope)
    support.write_json(out/"identity.json",{"scope_sha256":protocol.fingerprint(scope),
        "download_receipt_sha256":protocol.digest(download),"source_sha256":protocol.digest(__file__),
        "parameter_bytes":result["geometry"]["parameter_bytes"],"output_bytes":result["geometry"]["full_output_bytes"],
        "input_construction":recipe,"GPU_qualified":False,"resource_fit":"declared gates, not an observed peak"})
    if h100 is not None:
        support.write_json(out/"hardware_profile.json", {
            "schema":"djinn-h100-preparation/1", "observed_unix_s":time.time(),
            "requested_profile_sha256":protocol.digest(hardware_profile),
            "hardware":h100[0], "worker_env":h100[1], "modeled_vmu":h100[2],
            "resources":scope["resources"], "scope_sha256":protocol.fingerprint(scope),
            "minimum_available_ram_bytes":H100_MIN_RAM_BYTES,
            "minimum_free_evidence_disk_bytes":H100_MIN_FREE_DISK_BYTES,
            "GPU_qualified":False, "launch_requires":"fresh exclusive UUID-bound guard and live resource checks"})
    print(__import__("json").dumps({"prepared":str(out),"revision":scope["model"]["revision"],
        "input_tokens":len(recipient),"GPU_qualified":False,"scope_sha256":protocol.fingerprint(scope)}),flush=True)
    return scope


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--download-receipt",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--hardware-profile",type=Path,
        help="Explicit djinn-h100-hardware/1 JSON; verify live UUID/full H100/MIG/RAM/disk and derive bounded VMU ratios")
    a=p.parse_args();run(a.download_receipt,a.out,a.hardware_profile)


if __name__=="__main__":main()
