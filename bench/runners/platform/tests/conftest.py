import json
import os
import sys
from pathlib import Path

import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # never touch the GPU from tests
PLAT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PLAT))

TINY = "tiny-llama-random:0"


def write_trace(path, tenants, duration_s=6.0):
    """tenants: list of (tid, type, start_s, context_tokens, units)."""
    rows = [{"kind": "header", "lineage": "A", "n_tenants": len(tenants), "seed": 0, "duration_s": duration_s,
             "warmup_s": 0, "models": {"tiny": TINY}, "generator": "test", "params": {}}]
    for tid, typ, start, ctx, us in tenants:
        rows.append({"kind": "tenant", "tenant": tid, "type": typ, "model": "tiny", "start_s": start,
                     "context_tokens": ctx, "rng_seed": hash(tid) % 1000})
        rows += us
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def turns(tid, k, pause=0.05, new=8, out=4):
    return [{"kind": "turn", "tenant": tid, "turn": i, "pause_before_s": pause, "new_input_tokens": new,
             "output_tokens": out} for i in range(k)]


def steps(tid, k, think=0.05, inp=8, layer=1, prefix=0):
    return [{"kind": "step", "tenant": tid, "step": i, "think_before_s": think, "input_tokens": inp,
             "hook_layer": layer, "capture": "output", "stateful_prefix_tokens": prefix} for i in range(k)]


@pytest.fixture
def mixed_trace(tmp_path):
    return write_trace(tmp_path / "trace.jsonl", [
        ("t00", "agent", 0.0, 16, turns("t00", 3)),
        ("t01", "agent", 0.1, 0, turns("t01", 3)),
        ("t02", "tensor", 0.0, 12, steps("t02", 3, prefix=12)),
        ("t03", "tensor", 0.2, 0, steps("t03", 3)),
    ])


def read_results(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def run_orch(args):
    import orchestrator
    return orchestrator.main([str(x) for x in args])


def base_args(trace, run_dir, mode, *extra):
    return ["--trace", trace, "--mode", mode, "--run-dir", run_dir, "--budget-gb", "1", "--device", "cpu",
            "--dtype", "float32", "--cores", "0-7", "--cores-per-tenant", "1", "--load-parallel", "4",
            "--grace-s", "10", "--start-delay-s", "0.2", *extra]
