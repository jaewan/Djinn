"""Paired small-program experiment; no fusion or distributed-host claim."""

import json
import os
import statistics
import time
import traceback
from pathlib import Path


def program(torch, x, w):
    for _ in range(4):
        x = torch.relu(x * 1.125 + w)
    return x


def inputs(torch, device="cpu"):
    return (
        torch.arange(128 * 128, dtype=torch.float32, device=device).remainder(7).reshape(128, 128),
        torch.ones(128, 128, device=device),
    )


def client(address, number, ready, first_closed, results):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        import torch
        from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession

        torch.set_num_threads(1)
        base, weights = inputs(torch)
        expected = program(torch, base, weights)
        samples = []
        with RemoteTensorSession(address) as root:
            w = root.tensor(weights, immutable=True)
            x = root.tensor(base)
            with root.group():
                alias = x.t()
                assert alias.add_(2) is alias
                check = x + w
            assert torch.equal(check.materialize(), base + 3)
            assert alias.storage_id == x.storage_id
            idle_seconds = float(os.environ.get("DJINN_QUALIFY_IDLE_SECONDS", "0"))
            idle_start = time.monotonic()
            sequence_before_idle = root._sequence
            if idle_seconds > 0:
                time.sleep(idle_seconds)
            idle_elapsed = time.monotonic() - idle_start
            assert root._sequence == sequence_before_idle
            ready.wait(30)
            worker = root.stats()["pid"]
            if number == 0:
                # Two untimed warmups per mode, then alternating paired order.
                for pair in range(-2, 12):
                    order = ("eager", "group") if pair % 2 == 0 else ("group", "eager")
                    for mode in order:
                        with RemoteTensorSession(address) as s:
                            a = s.tensor(base)
                            b = s.tensor(weights, immutable=True)
                            before = s._sequence
                            start = time.perf_counter_ns()
                            if mode == "group":
                                with s.group():
                                    result = program(torch, a, b)
                                    capture_end = time.perf_counter_ns()
                            else:
                                result = program(torch, a, b)
                                capture_end = None
                            stop = time.perf_counter_ns()
                            calls = s._sequence - before
                            assert calls == (1 if mode == "group" else 12)
                            assert torch.equal(result.materialize(), expected)
                            if pair >= 0:
                                samples.append(
                                    dict(
                                        pair=pair,
                                        mode=mode,
                                        total_ms=(stop - start) / 1e6,
                                        capture_ms=None if capture_end is None else (capture_end - start) / 1e6,
                                        commit_ms=None if capture_end is None else (stop - capture_end) / 1e6,
                                        calls=calls,
                                        exact=True,
                                    )
                                )
                root.park()
                with root.group():
                    resumed = x + w
                assert torch.equal(resumed.materialize(), base + 3)
                root.close()
                first_closed.set()
            else:
                assert first_closed.wait(60)
                with root.group():
                    survivor = w + w
                assert torch.equal(survivor.materialize(), weights * 2)
            result = dict(
                client=number,
                pid=os.getpid(),
                worker_pid=worker,
                storage_id=w.storage_id,
                exact=True,
                cuda_initialized=torch.cuda.is_initialized(),
                samples=samples,
                idle_seconds=idle_elapsed,
                renewal_did_not_consume_sequence=True,
            )
            assert not result["cuda_initialized"]
        results.put(result)
    except BaseException:
        results.put(dict(client=number, error=traceback.format_exc()))
        raise


def native(output):
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    import torch

    torch.set_num_threads(1)
    x, w = inputs(torch, "cuda:0")
    cpu_x, cpu_w = inputs(torch)
    expected = program(torch, cpu_x, cpu_w)
    for _ in range(10):
        result = program(torch, x, w)
    torch.cuda.synchronize()
    samples = []
    for _ in range(24):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start = time.perf_counter_ns()
        begin.record()
        result = program(torch, x, w)
        end.record()
        end.synchronize()
        samples.append(dict(wall_ms=(time.perf_counter_ns() - start) / 1e6, device_timeline_ms=begin.elapsed_time(end)))
        assert torch.equal(result.cpu(), expected)
    Path(output).write_text(
        json.dumps(
            dict(
                samples=samples,
                exact=True,
                wall_median_ms=statistics.median(s["wall_ms"] for s in samples),
                device_timeline_median_ms=statistics.median(s["device_timeline_ms"] for s in samples),
                scope="Separate native GPU process while production worker idle; lower-bound reference, not equal-feature service",
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--native", required=True)
    native(parser.parse_args().native)
