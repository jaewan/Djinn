#!/usr/bin/env python3
"""A40 Job 3 process-isolation acceptance oracle.

This is intentionally not a model-equivalence benchmark. It proves that CUDA is
owned by a private child, that an in-flight child exit becomes a typed failure,
and that the stable public endpoint starts a distinct clean generation which can
initialize CUDA again. The recorder around this script owns experiment locking,
provenance, logs, and cleanup evidence.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import time

import torch

from djinn.core.coordinator import CoordinatorConfig, DjinnCoordinator
from djinn.errors import WorkerGenerationFailedError
from djinn.server.worker_supervisor import WorkerSupervisor


async def run(port: int, gpu: int) -> dict:
    parent_cuda_before = bool(torch.cuda.is_initialized())
    supervisor = WorkerSupervisor(
        public_host="127.0.0.1",
        public_port=port,
        child_arguments=[
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--gpu",
            str(gpu),
            "--log-level",
            "warning",
        ],
        child_environment={"CUDA_VISIBLE_DEVICES": str(gpu)},
        startup_timeout=120.0,
        request_timeout=30.0,
    )
    await supervisor.start()
    coordinator = DjinnCoordinator(
        CoordinatorConfig(
            node_id="a40-job3-oracle",
            server_address=f"127.0.0.1:{port}",
        )
    )
    first = supervisor.generation
    assert first is not None
    try:
        warmup_one = await coordinator.warmup_remote_gpu()
        assert warmup_one.get("status") == "success", warmup_one
        report_one = await coordinator.get_worker_resource_report()

        # SIGSTOP makes the request deterministically in flight. SIGKILL then
        # closes its private sockets, so the public supervisor must publish a
        # typed failure instead of a truncated or generic success.
        os.kill(first.process.pid, signal.SIGSTOP)
        pending = asyncio.create_task(coordinator._query_remote_capabilities())
        await asyncio.sleep(0.2)
        failure_started = time.monotonic()
        os.kill(first.process.pid, signal.SIGKILL)
        try:
            await pending
        except WorkerGenerationFailedError as exc:
            typed_failure = {
                "code": exc.code,
                "reason": exc.reason,
                "generation": exc.generation,
                "process_epoch": exc.process_epoch,
                "session_survived": exc.session_survived,
                "detection_seconds": time.monotonic() - failure_started,
            }
        else:
            raise AssertionError("killed in-flight generation returned success")

        capabilities_two = await coordinator._query_remote_capabilities()
        second = supervisor.generation
        assert second is not None
        assert second.number == first.number + 1
        assert second.epoch != first.epoch
        assert second.process.pid != first.process.pid
        warmup_two = await coordinator.warmup_remote_gpu()
        assert warmup_two.get("status") == "success", warmup_two
        report_two = await coordinator.get_worker_resource_report()
        assert report_two["worker_process_epoch"] != report_one["worker_process_epoch"]

        result = {
            "status": "passed",
            "public_endpoint": f"127.0.0.1:{port}",
            "parent_pid": os.getpid(),
            "parent_cuda_initialized_before": parent_cuda_before,
            "parent_cuda_initialized_after": bool(torch.cuda.is_initialized()),
            "generation_one": {
                "number": first.number,
                "epoch": first.epoch,
                "pid": first.process.pid,
                "returncode": first.process.returncode,
                "resource_process_epoch": report_one["worker_process_epoch"],
                "hbm": report_one["hbm"],
                "warmup_status": warmup_one["status"],
            },
            "typed_failure": typed_failure,
            "generation_two": {
                "number": second.number,
                "epoch": second.epoch,
                "pid": second.process.pid,
                "resource_process_epoch": report_two["worker_process_epoch"],
                "capability_status": capabilities_two["status"],
                "warmup_status": warmup_two["status"],
                "hbm": report_two["hbm"],
            },
            "session_survival_claimed": False,
        }
        assert not result["parent_cuda_initialized_after"]
        assert typed_failure["generation"] == first.number
        assert typed_failure["process_epoch"] == first.epoch
        assert typed_failure["session_survived"] is False
        assert typed_failure["detection_seconds"] < 5.0
        return result
    finally:
        await supervisor.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=15570)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    result = asyncio.run(run(args.port, args.gpu))
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
