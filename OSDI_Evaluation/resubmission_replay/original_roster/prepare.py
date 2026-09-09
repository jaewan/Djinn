"""Executable CPU scope/cache preparation. No network model resolution or GPU."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from OSDI_Evaluation.resubmission_replay.original_roster import protocol as p

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")


def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk:=f.read(1024**2):h.update(chunk)
    return h.hexdigest()


def inventory(roots):
    from OSDI_Evaluation.resubmission_replay.model_readiness.readiness import inventory as inspect
    value=inspect(roots)
    keep={v["model_id"] for v in p.ROSTER.values()}|{"meta-llama/Llama-2-70b-hf"}
    for root in value["roots"]:root["models"]=[v for v in root["models"] if v["model_id"] in keep]
    value["scope"]="Only explicitly listed owner cache roots. Header/stat checks, no tensor payloads, no secret files, no GPU."
    return value


def checkpoint_gaps(observations):
    result=p.actual_scopes()
    for key,row in result.items():
        candidates=[]
        for host,inv in observations.items():
            for root in inv["roots"]:
                for model in root["models"]:
                    if model["model_id"]==row["model_id"]:
                        for snapshot in model["snapshots"]:
                            candidates.append({"host":host,"path":snapshot["path"],"revision":snapshot["revision"],
                                "materialized":snapshot["checkpoint_inputs_materialized"],
                                "payload_identity_verified":False,"upstream_original_revision_recovered":False})
        row["observed_candidates"]=candidates
        row["checkpoint_gap"]="no inspected snapshot" if not candidates else "snapshot presence is not full identity or execution qualification"
    return result


def synthetic_cache(cache_root):
    """Create honest content-addressed HF cache fixtures, not upstream commits.

    The40hex snapshot identifier is a truncatedSHA256 over the generated file
    manifest. HF extracts it as _commit_hash; origin explicitly records that it
    is NOT a downloaded Git commit or the submitted model's revision.
    """
    from OSDI_Evaluation.resubmission_replay.original_roster import adapters as a
    torch, transformers=a.cpu_only()
    cache_root=Path(cache_root)
    if cache_root.exists():raise FileExistsError("fresh synthetic cache required")
    cache_root.mkdir(parents=True)
    rows={}
    for key in p.KEYS:
        model=a.construct(key)
        model_id=f"djinn-fixtures/r9ah-{key}"
        cache=cache_root/("models--"+model_id.replace("/","--"))
        staging=cache/"construction"
        staging.mkdir(parents=True)
        model.save_pretrained(staging,safe_serialization=True)
        members={q.name:{"size":q.stat().st_size,"sha256":file_sha(q)} for q in sorted(staging.iterdir()) if q.is_file()}
        revision=p.fingerprint({"identity_kind":"generated-manifest-SHA256-prefix40", "model":model_id,"files":members})[:40]
        target=cache/"snapshots"/revision
        target.parent.mkdir(parents=True)
        staging.rename(target)
        del model
        loaded=transformers.AutoModelForCausalLM.from_pretrained(model_id,revision=revision,
            cache_dir=cache_root,local_files_only=True,torch_dtype=torch.float16,attn_implementation="eager").eval()
        inv=a.validate_inventory(key,a.inventory(loaded))
        if loaded.config._commit_hash!=revision or loaded.config._name_or_path!=model_id:
            raise RuntimeError("synthetic cache identity not preserved by ordinary HF loader")
        rows[key]={"model_id":model_id,"revision":revision,"snapshot":str(target.resolve()),
            "identity_kind":"synthetic_content_address_not_upstream_git_revision", "files":members,
            "loaded_commit_hash":loaded.config._commit_hash,"inventory":inv,
            "tokenizer":None,"input_origin":"explicit_valid_synthetic_IDs_no_tokenizer_needed"}
        del loaded
    result={"schema":p.SCHEMA,"models":rows,"checkpoint_origin":"seed7 generated local fixtures",
        "actual_model_qualified":False,"gpu_qualified":False,"scope":p.tiny_scope()}
    write_json(cache_root/"construction.json",result)
    return result


def source_files():
    # The independently implemented offline reader is not imported by an
    # acquisition role. It has its own later freeze; concurrent reader edits
    # cannot change the executed model/service path captured here.
    files=[q for q in HERE.glob("*.py") if q.name not in {"reduce.py", "test_reduce.py"}]
    files += [REPO/"OSDI_Paper/Texts/Sec6_Evaluation.tex", REPO/"OSDI_Evaluation/exp1_semantic_scheduler/traces/multimodel_7b_n30.json",
        REPO/"OSDI_Evaluation/resubmission_replay/model_readiness/readiness.py",
        REPO/"OSDI_Evaluation/resubmission_replay/switching_compare/baseline.py",
        REPO/"OSDI_Evaluation/resubmission_continuation/evidence.py"]
    files += [REPO / ("OSDI_Evaluation/resubmission_replay/" + name) for name in (
        "switching_compare/public.py", "switching_compare/contract.py", "switching_pilot/pilot.py",
        "switching_pilot/protocol.py", "switching_pilot/ledger.py", "switching_policy/policy.py",
        "whitebox_13b_actual/shared_guard.py", "whitebox_13b_actual/protocol.py",
        "whitebox_13b_actual/support.py", "whitebox_13b/protocol.py")]
    files+=list((REPO/"djinn").rglob("*.py"))
    return sorted(set(q.resolve() for q in files))


def capture(out, *, run_cpu=False, remote=None):
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="" or not sys.dont_write_bytecode:
        raise RuntimeError("prepare requires CUDA hidden and Python -B")
    out=Path(out).resolve()
    if out.exists():raise FileExistsError("fresh preparation capture required")
    out.mkdir(parents=True)
    before={str(q):file_sha(q) for q in source_files()}
    for path,sha in before.items():
        target=out/"executed_source"/Path(path).relative_to(REPO)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,target)
    write_json(out/"source_manifest.json",{"files":[{"original":k,"sha256":v} for k,v in before.items()]})
    result={"schema":p.SCHEMA,"completed":False,"gpu_executed":False,"actual_models_launchable":False}
    try:
        observations={"local":inventory([str(Path.home()/".cache/huggingface/hub")])}
        if remote:
            if remote!="na1":raise ValueError("only owner-authorized na1 metadata inventory")
            # Existing stdlib-only helper, sent on stdin without remote writes.
            script=REPO/"OSDI_Evaluation/resubmission_replay/model_readiness/readiness.py"
            argv=["ssh","-o","BatchMode=yes","-o","ConnectTimeout=10",remote,
                "env CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3.11 -B - inventory"]
            response=subprocess.run(argv,input=script.read_text(),text=True,capture_output=True,timeout=45)
            write_json(out/"remote_inventory_command.json",{"command":argv,"returncode":response.returncode,"stderr":response.stderr})
            if response.returncode:raise RuntimeError("read-only remote inventory failed")
            observations[remote]=json.loads(response.stdout)
        write_json(out/"inventories.json",observations)
        write_json(out/"actual_scopes.json",checkpoint_gaps(observations))
        write_json(out/"tiny_scope.json",p.tiny_scope())
        write_json(out/"llama70b_requirements.json",p.llama70b_requirements())
        if run_cpu:
            from OSDI_Evaluation.resubmission_replay.original_roster import adapters as a
            # Large shape-only construction precedes the production import. A
            # timed-out v1 attempted it after mixed native/runtime execution;
            # this boundary is explicit, not a claim that its cause was proven.
            declared={key:a.validate_inventory(key,a.inventory(a.construct(key,tiny=False)),tiny=False) for key in p.KEYS}
            write_json(out/"declared_meta_inventory.json",declared)
            rows=[]
            for key in p.KEYS:
                row=a.qualify_cpu(key); rows.append(row);write_json(out/f"tiny_{key}.json",row)
            write_json(out/"tiny_lru.json",a.lru_cpu_check())
            synthetic_cache(out/"synthetic_hf_cache")
            result["tiny_cpu_qualified"]=all(x["qualified"] for x in rows)
        result["completed"]=True
    except BaseException as exc:
        result["failure"]={"type":type(exc).__name__,"message":str(exc)}
    finally:
        result["source_unchanged"]=all(Path(k).is_file() and file_sha(k)==v for k,v in before.items())
        result["completed"] &= result["source_unchanged"]
        write_json(out/"summary.json",result)
        from OSDI_Evaluation.resubmission_continuation.evidence import seal
        seal(out)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    s=sub.add_parser("capture");s.add_argument("--out",type=Path,required=True)
    s.add_argument("--cpu",action="store_true");s.add_argument("--remote",choices=["na1"])
    s=sub.add_parser("synthetic-cache");s.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if args.command=="capture":
        result=capture(args.out,run_cpu=args.cpu,remote=args.remote)
        print(json.dumps(result));return 0 if result["completed"] else 2
    result=synthetic_cache(args.out);print(json.dumps({"models":list(result["models"]),"gpu_qualified":False}));return 0


if __name__=="__main__":raise SystemExit(main())
