"""harness1: event-loop stall monitor (harness only).

A task that sleeps INTERVAL and records every wake-up later than THRESHOLD:
the loop was busy (a callback ran without yielding) for about that long.
Rows: {"t0": ns when the sleep started, "late_ms": lateness}. CLOCK_MONOTONIC.
"""
import asyncio
import json
import time

INTERVAL_NS = 2_000_000
THRESHOLD_NS = 1_000_000


async def monitor(path):
    with open(path, "a", buffering=1) as log:
        while True:
            start = time.monotonic_ns()
            await asyncio.sleep(INTERVAL_NS / 1e9)
            late = time.monotonic_ns() - start - INTERVAL_NS
            if late > THRESHOLD_NS:
                log.write(json.dumps({"t0": start, "late_ms": round(late / 1e6, 3)}) + "\n")


def start(path):
    """Start the monitor on the running loop; returns the task (or None)."""
    if not path:
        return None
    return asyncio.get_running_loop().create_task(monitor(path))
