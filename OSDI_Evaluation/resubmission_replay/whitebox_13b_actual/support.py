"""Main-owned immutable loading/capture support. Never imports Djinn."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual import protocol

REPO=Path(__file__).resolve().parents[3]


def snapshot(out, extra=()):
    """Compatible source capture in local Git or an explicitly copied workspace.

    A nongit remote copy has no fabricated HEAD. Its recorded origin plus the
    actual copied sources identify the execution. Existing seal/verify is reused.
    No arbitrary root JSON, credentials, or model values are source-copied.
    """
    import torch
    import transformers
    out=Path(out).resolve()
    out.mkdir(parents=True,exist_ok=False)
    package=Path(__file__).parent
    library=Path(transformers.__file__).parent
    paths=list((REPO/"djinn").rglob("*.py"))
    paths+=list(package.glob("*.py"))+list(package.glob("*.md"))
    paths+=list((package.parent/"whitebox_13b").glob("*.py"))
    paths+=list((REPO/"OSDI_Evaluation/resubmission_continuation").glob("*.py"))
    paths+=list((library/"models/llama").glob("*.py"))
    paths+=[library/name for name in ("modeling_utils.py","modeling_attn_mask_utils.py","modeling_outputs.py",
        "cache_utils.py","activations.py")]
    paths+=[Path(torch.__file__).parent/"autograd/grad_mode.py",REPO/"DJINN_RESUBMISSION_MASTER_PLAN.md"]
    paths+=[REPO/"OSDI_Evaluation/resubmission_pilot/run_guarded.py"]
    paths += [Path(p) for p in extra]
    origin_path=REPO/"transfer_origin.json"
    if origin_path.is_file():paths.append(origin_path)
    entries=[]
    for path in sorted(set(p.resolve() for p in paths)):
        if path.name==".api.json":raise ValueError("credential file is not evidence source")
        rel=path.relative_to(REPO) if path.is_relative_to(REPO) else Path("external")/path.as_posix().lstrip("/")
        target=out/"executed_source"/rel
        target.parent.mkdir(parents=True,exist_ok=True)
        before=protocol.digest(path)
        shutil.copyfile(path,target)
        if protocol.digest(target)!=before or protocol.digest(path)!=before:
            raise RuntimeError("source changed during copy")
        entries.append({"original":str(path),"file":str(target.relative_to(out)),"sha256":before,"bytes":target.stat().st_size})
    git=subprocess.run(["git","rev-parse","--show-toplevel"],cwd=REPO,text=True,capture_output=True)
    local_git=git.returncode==0 and Path(git.stdout.strip()).resolve()==REPO
    head=None
    if local_git:
        head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=REPO,text=True).strip()
        (out/"tracked.patch").write_bytes(subprocess.check_output(["git","diff","HEAD"],cwd=REPO))
        (out/"worktree_status.txt").write_bytes(subprocess.check_output(["git","status","--short"],cwd=REPO))
    elif not origin_path.is_file():
        raise RuntimeError("nongit source requires explicit transfer_origin.json")
    write_json(out/"source_manifest.json",{"schema":"r9af-source/1","head":head,"invocation":sys.argv,
        "root":str(REPO),"origin":read_json(origin_path) if origin_path.is_file() else None,"files":entries,
        "environment":{"python":sys.version,"python_executable":sys.executable,"torch":torch.__version__,
            "transformers":transformers.__version__,"cuda_initialized":torch.cuda.is_initialized()}})
    return out


def source_boundary(out):
    entries=read_json(Path(out)/"source_manifest.json")["files"]
    rows=[]
    for e in entries:
        row={"original":e["original"],"expected":e["sha256"],"actual":None}
        try:row["actual"]=protocol.digest(e["original"])
        except OSError:pass
        rows.append(row)
    return {"unchanged":bool(rows) and all(r["expected"]==r["actual"] for r in rows),"rows":rows}


def write_json(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def read_json(path):
    def pairs(items):
        result = {}
        for key,value in items:
            if key in result:
                raise ValueError("duplicate JSON key: " + key)
            result[key] = value
        return result
    def invalid(value):
        raise ValueError("nonfinite JSON number: " + value)
    return json.loads(Path(path).read_text(), object_pairs_hook=pairs, parse_constant=invalid)


def validate_config(scope):
    """Local configuration check before loading values or initializing CUDA."""
    config = read_json(Path(scope["model"]["snapshot"])/"config.json")
    model = scope["model"]
    fields = {"model_type":"architecture", "num_hidden_layers":"layers", "hidden_size":"hidden_size",
        "intermediate_size":"intermediate_size", "num_attention_heads":"num_attention_heads",
        "num_key_value_heads":"num_key_value_heads", "vocab_size":"vocab_size", "pretraining_tp":"pretraining_tp"}
    for source, key in fields.items():
        if config.get(source) != model[key] or type(config.get(source)) != type(model[key]):
            raise ValueError("local model config differs: " + source)
    if config.get("torch_dtype") != "float16" or config.get("tie_word_embeddings") is not False:
        raise ValueError("explicit FP16 untied checkpoint required")
    if config.get("max_position_embeddings",0) < scope["sequence_length"]:
        raise ValueError("selected sequence exceeds model context")
    return config


def load_model(scope, device="cuda:0"):
    protocol.validate_scope(scope, require_files=True)
    validate_config(scope)
    import torch
    import transformers
    if transformers.__version__ != "4.44.2" or torch.__version__ != "2.8.0+cu128":
        raise ValueError("pinned Torch2.8.0+cu128 / Transformers4.44.2 required")
    if any(k=="djinn" or k.startswith("djinn.") for k in sys.modules):
        raise RuntimeError("independent model loading cannot inherit Djinn frontend state")
    torch.set_num_threads(1)
    target = torch.device(device)
    if target.type not in {"cpu","cuda"}:
        raise ValueError("unsupported qualification device")
    if target.type == "cuda":
        free,total = torch.cuda.mem_get_info(target)
        r=scope["resources"]
        if free < r["device_limit_bytes"] + r["device_headroom_bytes"]:
            raise RuntimeError("insufficient driver headroom for declared own allocation limit")
    model = transformers.AutoModelForCausalLM.from_pretrained(scope["model"]["snapshot"],
        local_files_only=True, torch_dtype=torch.float16, attn_implementation="eager",
        low_cpu_mem_usage=True).eval()
    if scope["profile"]=="actual13b" and model.config._commit_hash != scope["model"]["revision"]:
        raise ValueError("loaded actual checkpoint revision differs")
    if any(p.dtype != torch.float16 for p in model.parameters()):
        raise ValueError("actual loaded parameter dtype differs")
    return model.to(target)


def prepare_small(out):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not sys.dont_write_bytecode:
        raise RuntimeError("checkpoint preparation is CPU-only, CUDA hidden and -B")
    import torch
    import transformers
    if torch.cuda.is_initialized() or torch.get_default_dtype()!=torch.float32:
        raise RuntimeError("fresh CPU/FP32 construction required")
    if torch.__version__!="2.8.0+cu128" or transformers.__version__!="4.44.2":
        raise ValueError("pinned construction environment required")
    out=Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    snapshot=out/"checkpoint"
    snapshot.mkdir()
    from transformers import LlamaConfig, LlamaForCausalLM
    config=LlamaConfig(vocab_size=128,hidden_size=32,intermediate_size=64,num_hidden_layers=40,
        num_attention_heads=4,num_key_value_heads=4,pretraining_tp=1,max_position_embeddings=4096,
        attention_dropout=0.0,use_cache=False,tie_word_embeddings=False)
    config._attn_implementation="eager"
    with torch.device("cpu"),torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        model=LlamaForCausalLM(config).eval().to(torch.float16)
    model.save_pretrained(snapshot, safe_serialization=True)
    scope=protocol.small_scope(snapshot)
    scope["checkpoint_manifest"]=protocol.checkpoint_inventory(snapshot)
    protocol.validate_scope(scope)
    validate_config(scope)
    write_json(out/"scope.json",scope)
    write_json(out/"construction.json",{"schema":"r9af-local-checkpoint/1","seed":7,
        "source_kind":"locally_generated_not_huggingface_revision","torch":torch.__version__,
        "transformers":transformers.__version__,"python":sys.version,
        "initial_dtype":"float32","saved_dtype":"float16","cuda_initialized":torch.cuda.is_initialized(),
        "parameter_numel":sum(p.numel() for p in model.parameters()),
        "scope_sha256":protocol.fingerprint(scope),"source_sha256":protocol.digest(__file__)})
    print(json.dumps({"prepared":str(out),"scope_sha256":protocol.fingerprint(scope),"actual13b":False}))
    return scope


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role",choices=["prepare-small"])
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    prepare_small(args.out)


if __name__=="__main__":
    main()
