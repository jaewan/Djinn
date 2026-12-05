"""Compare the committed Djinn checkpoint on the GPU and on the host under early arrivals."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

from analyze import check_history
from run import EXP, HERE, run_cell, sha256, source_identity


def schedule():
    first = [(p, a, c) for p in ("resident","offloaded") for a in ("default","expandable")
             for c in ("worker","cpu")]
    return [(*case,block) for block,order in ((1,first), (2,reversed(first))) for case in order]


def summarize(folder):
    manifest = json.loads((folder/"manifest.json").read_text())
    assert manifest["schema_version"] == 2
    assert manifest["schedule"] == [list(c) for c in schedule()]
    assert len(list(folder.glob("*.json"))) == len(schedule()) + 1
    assert manifest["runner_sha256"] in {
        "d9a97005b98052b41916ed033184870b6fc049c13a382f614c7c89655f7e5e43",
        sha256((HERE/"run.py").read_bytes()).hexdigest()}
    groups = defaultdict(list)
    for placement, allocator, checkpoint, block in schedule():
        name = f"{placement}-{allocator}-{checkpoint}-{block}.json"
        data = json.loads((folder/name).read_text())
        assert (data["placement"],data["allocator"],data["checkpoint"],data["block"]) == (placement,allocator,checkpoint,block)
        assert (data["arm"],data["policy"],data["arrival"],data["cap_mib"]) == ("djinn","hold","early",1000)
        path = EXP/"results"/("qualified_"+placement)/"oracle.json"
        assert "A40" in data["gpu"]
        assert data["oracle_sha256"] == sha256(path.read_bytes()).hexdigest()
        check_history(data,json.loads(path.read_text())["references"],dict(manifest,allocator=allocator))
        samples = [r for r in data["offers"] if "peak_bytes" in r]
        expected = "cpu" if checkpoint=="cpu" else "cuda"
        assert all(r["checkpoint_devices"]==([expected] if r["checkpoint_bytes"] else []) for r in samples)
        assert max(r["checkpoint_bytes"] for r in samples)>0
        end = {(r["user"],r["operation"]):r["finish_ms"] for r in samples if r["status"]=="ok"}
        tracks = [end[k] for k in (("alice","track"),("bob","track")) if k in end]
        assert data["joint_finish_ms"] == (max(tracks) if len(tracks)==2 else None)
        assert data["bob_preview_ms"] == end.get(("bob","initial"))
        assert data["alice_correction_ms"] == (end["alice","correct"]-1000 if ("alice","correct") in end else None)
        groups[placement,allocator,checkpoint].append(dict(
            bob_ms=data["bob_preview_ms"],alice_ms=data["alice_correction_ms"],both_ms=data["joint_finish_ms"],
            max_checkpoint_mib=max(r["checkpoint_bytes"] for r in samples)/2**20,
            peak_allocated_mib=max(r["peak_bytes"] for r in samples)/2**20,
            allocator_ooms=sum(r["oom_count"] for r in samples)))
    result = []
    for (placement,allocator,checkpoint), workers in sorted(groups.items()):
        row = dict(placement=placement,allocator=allocator,checkpoint=checkpoint,workers=workers)
        for metric in ("bob_ms","alice_ms","both_ms"):
            values = [r[metric] for r in workers if r[metric] is not None]
            row[metric]=dict(delivered=len(values),median=median(values) if values else None)
        result.append(row)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--cell",nargs=4)
    parser.add_argument("--summarize",action="store_true")
    args=parser.parse_args()
    if args.summarize:
        print(json.dumps(summarize(args.out),indent=2))
    elif args.cell:
        p,a,c,b=args.cell
        result=run_cell("djinn",p,"hold","early",int(b),a,checkpoint=c)
        with args.out.open("x") as file:
            file.write(json.dumps(result,indent=2)+"\n")
    else:
        args.out.mkdir(parents=True,exist_ok=False)
        manifest=dict(schema_version=2,schedule=schedule(),source=source_identity(),
                      runner_sha256=sha256((HERE/"run.py").read_bytes()).hexdigest())
        (args.out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
        for case in schedule():
            p,a,c,b=case
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
                     DJINN_IMPORT_MODE="managed",TQDM_DISABLE="1",PYTHONHASHSEED="0")
            for key in ("CUDA_LAUNCH_BLOCKING","PYTORCH_ALLOC_CONF","PYTORCH_CUDA_ALLOC_CONF"):
                env.pop(key,None)
            if a=="expandable":
                env["PYTORCH_CUDA_ALLOC_CONF"]="expandable_segments:True"
            with ExitStack() as locks:
                for key in ("host-performance","gpu0"):
                    lock=locks.enter_context(open("/tmp/djinn-resource-locks/"+key+".lock","a"))
                    fcntl.flock(lock,fcntl.LOCK_EX)
                filename=f"{p}-{a}-{c}-{b}.json"
                print(filename,flush=True)
                subprocess.run([sys.executable,"-B",__file__,str(args.out/filename),"--cell",p,a,c,str(b)],check=True,env=env)
