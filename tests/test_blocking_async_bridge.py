"""Lifecycle and concurrency tests for the synchronous-to-async bridge."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import CancelledError
import threading

import pytest

from djinn.backend.runtime.blocking_async_bridge import BlockingAsyncBridge


def test_bridge_reuses_one_owned_loop_from_sync_async_and_parallel_callers():
    bridge = BlockingAsyncBridge(thread_name="test-djinn-bridge")
    caller_thread = threading.get_ident()

    async def identify_owner(value):
        await asyncio.sleep(0)
        return value, threading.get_ident(), id(asyncio.get_running_loop())

    try:
        first = bridge.run(identify_owner("sync"))

        async def invoke_from_running_loop():
            return bridge.run(identify_owner("async-hosted"))

        second = asyncio.run(invoke_from_running_loop())
        with ThreadPoolExecutor(max_workers=8) as executor:
            parallel = list(
                executor.map(
                    lambda value: bridge.run(identify_owner(value)),
                    range(32),
                )
            )

        owners = {(item[1], item[2]) for item in (first, second, *parallel)}
        assert len(owners) == 1
        assert first[1] != caller_thread
    finally:
        assert bridge.shutdown()

    assert not any(
        thread.name == "test-djinn-bridge" for thread in threading.enumerate()
    )


def test_bridge_propagates_errors_rejects_reentry_and_restarts_after_shutdown():
    bridge = BlockingAsyncBridge(thread_name="test-djinn-bridge-lifecycle")

    class ExpectedFailure(RuntimeError):
        pass

    async def fail():
        await asyncio.sleep(0)
        raise ExpectedFailure("remote failure sentinel")

    async def reenter():
        async def inner():
            return "unreachable"

        with pytest.raises(RuntimeError, match="cannot synchronously re-enter"):
            bridge.run(inner())
        return "reentry rejected"

    async def succeed():
        return threading.get_ident()

    try:
        with pytest.raises(ExpectedFailure, match="remote failure sentinel"):
            bridge.run(fail())
        assert bridge.run(reenter()) == "reentry rejected"
        assert bridge.shutdown()
        restarted_owner = bridge.run(succeed())
        assert restarted_owner != threading.get_ident()
    finally:
        assert bridge.shutdown()


def test_bridge_shutdown_cancels_an_accepted_coroutine_without_stranding_caller():
    bridge = BlockingAsyncBridge(thread_name="test-djinn-bridge-cancel")
    started = threading.Event()

    async def wait_forever():
        started.set()
        await asyncio.Event().wait()

    with ThreadPoolExecutor(max_workers=1) as executor:
        caller = executor.submit(bridge.run, wait_forever())
        assert started.wait(timeout=5.0)
        assert bridge.shutdown()
        with pytest.raises(CancelledError):
            caller.result(timeout=5.0)

    assert not any(
        thread.name == "test-djinn-bridge-cancel"
        for thread in threading.enumerate()
    )
