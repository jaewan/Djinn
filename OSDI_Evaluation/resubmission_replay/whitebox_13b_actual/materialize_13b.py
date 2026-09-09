"""Owner-authorized pinned checkpoint download; never persist or print credentials."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

MODEL = "meta-llama/Llama-2-13b-hf"
REVISION = "5c31dfb671ce7cfe2d7bb7c04375e44c55e815b1"
FILES = ["config.json", "generation_config.json", "model.safetensors.index.json",
         "model-00001-of-00003.safetensors", "model-00002-of-00003.safetensors",
         "model-00003-of-00003.safetensors", "special_tokens_map.json",
         "tokenizer.json", "tokenizer.model", "tokenizer_config.json"]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--credential-file",type=Path,required=True)
    parser.add_argument("--cache-dir",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    # Read only the named owner-provided key. No credential, header or arbitrary
    # server exception string is included in this process's output/artifacts.
    token=json.loads(args.credential_file.read_text()).get("HUGGINGFACE_API_KEY")
    if not isinstance(token,str) or not token.strip():
        raise ValueError("named HuggingFace credential missing")
    os.environ["HF_HUB_OFFLINE"]="0"
    os.environ["TRANSFORMERS_OFFLINE"]="0"
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from huggingface_hub.utils import disable_progress_bars
    disable_progress_bars()
    args.out.mkdir(parents=True,exist_ok=False)
    started=time.time()
    result={"schema":"r9af-authorized-materialization/1","model_id":MODEL,"revision":REVISION,
        "submitted_revision":None,"current_build_revalidation":True,"requested_files":FILES,
        "credential_saved":False,"completed":False,"started_unix_s":started}
    try:
        info=HfApi(token=token).model_info(MODEL,revision=REVISION,files_metadata=True)
        if info.sha!=REVISION:raise ValueError("immutable metadata revision differs")
        # Public metadata does not establish gated-weight authorization. Fail
        # on a small file first, before initiating any large transfer.
        hf_hub_download(MODEL,"config.json",revision=REVISION,token=token,cache_dir=args.cache_dir)
        print(json.dumps({"status":"authorized_file_access","model_id":MODEL,"revision":REVISION}),flush=True)
        snapshot=snapshot_download(MODEL,revision=REVISION,token=token,cache_dir=args.cache_dir,
            allow_patterns=FILES,max_workers=3)
        root=Path(snapshot)
        sizes={s.rfilename:s.size for s in info.siblings if s.rfilename in FILES}
        if set(sizes)!=set(FILES):raise ValueError("requested model inventory differs")
        for name,size in sizes.items():
            if not (root/name).is_file() or (root/name).stat().st_size!=size:
                raise ValueError("materialized file missing or size mismatch")
        result.update(completed=True,snapshot=str(root),files=sizes,
            total_bytes=sum(sizes.values()),identity_note="Pinned retrieval and lengths; independent SHA256/payload/config validation remains a prelaunch gate")
    except Exception as exc:
        result.update(exception_type=type(exc).__name__,
            http_status=getattr(getattr(exc,"response",None),"status_code",None))
    finally:
        result["elapsed_s"]=time.time()-started
        with (args.out/"result.json").open("x") as stream:json.dump(result,stream,indent=2)
    print(json.dumps(result),flush=True)
    return 0 if result["completed"] else 2


if __name__=="__main__":
    raise SystemExit(main())
