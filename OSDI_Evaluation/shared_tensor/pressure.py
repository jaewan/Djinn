"""Owned, fixed physical VRAM ballast; no adaptive compensation for an arm."""
from contextlib import contextmanager
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import time
import traceback

MIB = 1024**2


def usable_bytes(budget_mib, reserve_mib):
    if type(budget_mib) is not int or type(reserve_mib) is not int or not 0 <= reserve_mib < budget_mib:
        raise ValueError("physical budget must exceed nonnegative common reserve")
    return (budget_mib - reserve_mib) * MIB


def _ballast(channel, output, budget_mib, reserve_mib, gpu):
    samples = []
    try:
        import torch
        torch.cuda.set_device(gpu)
        device = f"cuda:{gpu}"
        warmup = torch.empty(1, device=device)
        del warmup
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
        target = usable_bytes(budget_mib, reserve_mib)
        # Whole 2 MiB allocation quanta avoid claiming sub-allocator precision.
        amount = ((free - target) // (2 * MIB)) * (2 * MIB)
        if amount <= 0:
            raise RuntimeError("insufficient free GPU memory for requested pressure envelope")
        ballast = torch.empty(amount, dtype=torch.uint8, device=device)
        torch.cuda.synchronize()
        calibrated, _ = torch.cuda.mem_get_info()
        if not target <= calibrated <= target + 2 * MIB:
            raise RuntimeError(f"ballast calibration outside tolerance: {calibrated} vs {target}")
        info = dict(pid=os.getpid(), gpu=gpu, total_bytes=total, before_free_bytes=free,
                    ballast_tensor_bytes=ballast.numel(), target_free_bytes=target,
                    calibrated_free_bytes=calibrated, tolerance_bytes=2 * MIB,
                    gpu_name=torch.cuda.get_device_name(), torch_version=str(torch.__version__))
        channel.send(info)
        while True:
            free, _ = torch.cuda.mem_get_info()
            samples.append(dict(time=time.monotonic(), free_bytes=free))
            if channel.poll(.02):
                if channel.recv() != "stop":
                    raise ValueError("unknown pressure command")
                break
        info.update(samples=samples, min_sampled_free_bytes=min(s["free_bytes"] for s in samples),
                    max_sampled_free_bytes=max(s["free_bytes"] for s in samples),
                    sample_period_seconds=.02, ballast_held=True)
        Path(output).write_text(json.dumps(info, indent=2) + "\n")
        channel.send(dict(stopped=True))
    except BaseException:
        Path(output).write_text(json.dumps(dict(error=traceback.format_exc(), samples=samples), indent=2))
        try:
            channel.send(dict(error=traceback.format_exc()))
        except (BrokenPipeError, EOFError):
            pass
        raise


@contextmanager
def physical_pressure(output, budget_mib, reserve_mib, *, gpu=0):
    if not budget_mib:
        yield
        return
    usable_bytes(budget_mib, reserve_mib)
    if type(gpu) is not int or gpu < 0:
        raise ValueError("GPU index must be a nonnegative integer")
    # This fixture is only qualified on an otherwise idle, exclusively held GPU.
    query = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-compute-apps=pid",
                            "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, check=True, timeout=10)
    if query.stdout.strip():
        raise RuntimeError("physical pressure requires an idle GPU; found compute processes: " + query.stdout.strip())
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    process = ctx.Process(target=_ballast, args=(
        child, str(output / "pressure.json"), budget_mib, reserve_mib, gpu
    ))
    process.start()
    child.close()
    try:
        if not parent.poll(60):
            raise TimeoutError("pressure fixture startup")
        initial = parent.recv()
        (output / "pressure_initial.json").write_text(json.dumps(initial, indent=2))
        if "error" in initial:
            raise RuntimeError(initial["error"])
        try:
            yield
        finally:
            if not process.is_alive():
                raise RuntimeError("pressure fixture exited before arm cleanup")
            parent.send("stop")
            if not parent.poll(15):
                raise TimeoutError("pressure fixture stop")
            result = parent.recv()
            process.join(timeout=10)
            if result != dict(stopped=True) or process.exitcode != 0:
                raise RuntimeError(f"pressure fixture failed: {result}")
            final = json.loads((output / "pressure.json").read_text())
            # More free memory than calibration indicates a broken/moving envelope.
            if final["max_sampled_free_bytes"] > initial["calibrated_free_bytes"] + 2 * MIB:
                raise RuntimeError("physical pressure envelope drifted")
    finally:
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
        parent.close()
