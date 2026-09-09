"""Prepare explicit R9-AG specs from sealed functional captures; CPU-only."""
import argparse
from pathlib import Path
from . import protocol,support


def prepare(base_path,native,audit,out):
    native,audit,out=map(lambda x:Path(x).resolve(),(native,audit,out))
    base=support.read_json(base_path)
    af_native=support.read_json(native/"result.json")
    af_scope=af_native["scope"]
    for key in ("inputs","sequence_length","expected_output_shape","execution"):
        if protocol.fingerprint(base[key])!=protocol.fingerprint(af_scope[key]): raise ValueError("reference fixture differs: "+key)
    if base["checkpoint_manifest"]!=af_scope["checkpoint_manifest"]: raise ValueError("reference payload differs")
    completion=support.read_json(audit/"completion.json") if (audit/"completion.json").is_file() else support.read_json(audit/"reduction.json")
    if completion.get("accepted") is not True: raise ValueError("reference audit not accepted")
    identity={"native_capture":str(native),"native_manifest_sha256":protocol.digest(native/"manifest.json"),
        "base_scope_sha256":protocol.fingerprint(af_scope),"audit_capture":str(audit),
        "audit_manifest_sha256":protocol.digest(audit/"manifest.json")}
    out.mkdir(parents=True,exist_ok=False)
    spec=protocol.make_spec(base,identity)
    support.write_json(out/"qualify.json",spec)
    if base["launch"]["execution_profile"]=="exclusive_functional":
        support.write_json(out/"pilot.json",protocol.make_spec(base,identity,mode="pilot"))
    support.write_json(out/"preparation.json",{"schema":"r9ag-spec-preparation/1","gpu_executed":False,
        "qualified":False,"full_reference_reduction_required":True,"qualification_spec_sha256":protocol.fingerprint(spec),
        "base_path":str(Path(base_path).resolve()),"reference_identity":identity})
    return spec


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("base","native","audit","out"):parser.add_argument("--"+key,type=Path,required=True)
    args=parser.parse_args()
    prepare(args.base,args.native,args.audit,args.out)
