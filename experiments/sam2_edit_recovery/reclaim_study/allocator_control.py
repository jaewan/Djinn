"""Repeat a benchmark episode and attach proof of the active native allocator mode."""
import json
import os
from pathlib import Path
import sys

from benchmark_reclaim import main
import torch


if __name__ == "__main__":
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    main()
    path = Path(sys.argv[sys.argv.index("--out")+1])
    run = json.loads(path.read_text())
    segments = torch.cuda.memory_snapshot()
    run["allocator_control"] = dict(config=os.environ["PYTORCH_CUDA_ALLOC_CONF"],
                                    expandable_segments=sum(s["is_expandable"] for s in segments),
                                    total_segments=len(segments))
    assert run["allocator_control"]["expandable_segments"] > 0
    path.write_text(json.dumps(run, indent=2)+"\n")
