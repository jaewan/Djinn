"""Single fresh-worker checks at the prior SAM study's 1,000 and 1,536 MiB caps."""
import argparse
from contextlib import ExitStack
import fcntl
import gzip
import json
import os
from pathlib import Path

from measure import measure


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(exist_ok=False)
    os.environ.update(CUDA_VISIBLE_DEVICES="0", PYTHONHASHSEED="0")
    for name in ("CUDA_LAUNCH_BLOCKING","PYTORCH_ALLOC_CONF","PYTORCH_CUDA_ALLOC_CONF"):
        os.environ.pop(name,None)
    with ExitStack() as locks:
        for name in ("host-performance","gpu0"):
            stream = locks.enter_context(open(f"/tmp/djinn-resource-locks/{name}.lock","a"))
            fcntl.flock(stream,fcntl.LOCK_EX)
        for cap in (1000,1536):
            for placement in ("resident","offloaded"):
                for name in ("djinn-baseline","djinn-shared","native-shared"):
                    key=f"{placement}-{cap}-{name}"
                    data=measure(root/"workers"/key,placement,1,name,cap)
                    (root/(key+".json.gz")).write_bytes(gzip.compress(json.dumps(data).encode(),mtime=0))
