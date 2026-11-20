"""Bounded same-process framed A40 comparison; not application qualification."""
import argparse
import json
from pathlib import Path
import statistics
import time

import pytest
import torch
from tests import test_remote_tensor_rpc as rpc_tests
from djinn.frontend.core.remote_tensor_plan import RemoteTensorPlan
from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
from OSDI_Evaluation.architecture_hypotheses.managed_region_probe import Outputs, run_region


def chain(value):
    for _ in range(20):
        value = value + 1
    return value[:2]


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    monkeypatch = pytest.MonkeyPatch()
    original = rpc_tests.RemoteTensorRuntime
    monkeypatch.setattr(rpc_tests, "RemoteTensorRuntime", lambda manager, device: original(manager, "cuda:0"))
    fixture = rpc_tests.worker.__wrapped__(monkeypatch)
    worker = next(fixture)
    rows = []
    try:
        with RemoteTensorSession(worker.address) as s:
            x = s.tensor(torch.ones(1024))
            start = time.perf_counter_ns()
            plan = RemoteTensorPlan.capture(s, chain, x)
            capture_ms = (time.perf_counter_ns() - start) / 1e6
            original_call = s._call
            calls = []
            def counted(op, **fields):
                calls.append(op)
                return original_call(op, **fields)
            s._call = counted
            for iteration in range(12):
                arms = ("group", "plan") if iteration % 2 == 0 else ("plan", "group")
                for arm in arms:
                    calls.clear()
                    torch.cuda.synchronize()
                    baseline = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter_ns()
                    y = (plan.run(s, x) if arm == "plan" else
                         run_region(s, lambda a: Outputs(retain=chain(a)), x).retain)
                    elapsed_ms = (time.perf_counter_ns() - start) / 1e6
                    measured_calls = list(calls)
                    peak = torch.cuda.max_memory_allocated() - baseline
                    assert torch.equal(y.materialize(), torch.full((2,), 21.))
                    assert worker.runtime.stats()["unique_tensor_bytes"] == 8192
                    s.release(y)
                    assert worker.runtime.stats()["unique_tensor_bytes"] == 4096
                    rows.append(dict(iteration=iteration, arm=arm, warmup=iteration < 2,
                                     elapsed_ms=elapsed_ms, calls=measured_calls,
                                     incremental_peak_allocated_bytes=peak, exact=True))
        final_bytes = worker.runtime.stats()["unique_tensor_bytes"]
        assert final_bytes == 0
    finally:
        fixture.close()
        monkeypatch.undo()
    summary = {}
    for arm in ("group", "plan"):
        arm_rows = [r for r in rows if r["arm"] == arm and not r["warmup"]]
        summary[arm] = dict(median_ms=statistics.median(r["elapsed_ms"] for r in arm_rows),
            max_incremental_peak_allocated_bytes=max(r["incremental_peak_allocated_bytes"] for r in arm_rows),
            calls=arm_rows[0]["calls"], measured=len(arm_rows))
    report = dict(torch_version=torch.__version__, gpu=torch.cuda.get_device_name(),
                  capture_ms=capture_ms, rows=rows, summary=summary,
                  final_managed_bytes=final_bytes,
                  scope="same-process framed loopback; timed compute+retain+temporary retirement; observation/release excluded equally")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
