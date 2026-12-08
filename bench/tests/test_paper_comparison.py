import io
import json

import torch

from h2.paper_comparison import LocalPatchRunner
from h2.reference import oracle
from workload.generate import generate, write
from workload.trace import read_jsonl


def test_fixed_baseline_captures_exact_clean_and_patch_and_counts_refusals(tmp_path):
    torch.set_num_threads(2)
    params = dict(duration_s=20.0, warmup_s=0, tensor_fraction=1.0,
                  tensor=dict(stateful_fraction=1.0, patching=dict(span=1),
                              prefix_tokens={"llama3-8b": 32}, think=dict(median_s=.1),
                              input_tokens=dict(dist="fixed", value=16)))
    trace = tmp_path / "tiny.jsonl"
    lines = [r for r in generate("A", 2, 45, params) if r.get("step", 0) < 2]
    lines[0]["duration_s"] = 1
    for row in lines:
        if row["kind"] == "tenant":
            row["start_s"] = 0
        if row["kind"] == "step":
            row["think_before_s"] = 0.05
            row["hook_layer"] = 0
    write(lines, trace)
    cfg = dict(device="cpu", tiny=True, prefix_cache="host", prefix_cache_bytes=1 << 20,
               patch_mode="server", capture_bytes=1 << 20, exact_patch_outputs=True)
    path = tmp_path / "out.jsonl"
    runner = LocalPatchRunner(trace, path, cfg)
    runner.run()
    ref = io.StringIO()
    oracle(runner.models["llama3-8b"], trace, 1, ref)
    expected = {(r["tenant"], r["step"]): r for r in map(json.loads, ref.getvalue().splitlines()[1:])}
    measured = read_jsonl(path)
    assert len(expected) == len(measured[1:-1]) == 4
    for row in measured[1:-1]:
        target = expected[row["tenant"], row["step"]]
        assert row["status"] == "ok" and all(target[k] == v for k, v in row["visible"].items())
        assert abs(row["ready"] - measured[0]["start"] - .05 * (row["step"] + 1)) < 1e-6
    assert 0 < measured[-1]["capture_peak_bytes"] <= cfg["capture_bytes"]
    refused = tmp_path / "refused.jsonl"
    LocalPatchRunner(trace, refused, dict(cfg, capture_bytes=1)).run()
    refused_rows = read_jsonl(refused)
    assert all(r["status"] == "refused" for r in refused_rows[1:-1] if not r["step"])
    assert refused_rows[-1]["capture_peak_bytes"] == 0
