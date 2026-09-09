"""Run asynchronous client operations behind synchronous public APIs.

PyTorch ``nn.Module.forward`` is a synchronous protocol, but Djinn's model
manager is async.  Calling ``run_until_complete`` in ``forward`` is invalid
when an application already owns the current thread's event loop.  This module
owns one daemon event-loop thread and submits coroutines to it, so synchronous
callers receive ordinary return values in both synchronous and async-hosted
applications.

The bridge is intentionally private.  It does not make a blocking model call
non-blocking; it only keeps Djinn from nesting or taking ownership of the
application's event loop.
"""

from __future__ import annotations

import atexit
import asyncio
from collections.abc import Coroutine
from concurrent.futures import Future
import os
import threading
from typing import Any, Optional, TypeVar


_T = TypeVar("_T")


class BlockingAsyncBridge:
    """Own a reusable event-loop thread for synchronous coroutine submission."""

    def __init__(self, *, thread_name: str) -> None:
        self._thread_name = thread_name
        self._state_changed = threading.Condition()
        self._pid = os.getpid()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._startup_error: Optional[BaseException] = None
        self._stopping = False

    def run(self, coroutine: Coroutine[Any, Any, _T]) -> _T:
        """Submit ``coroutine`` and block until its result is available."""
        if not isinstance(coroutine, Coroutine):
            raise TypeError("BlockingAsyncBridge.run() requires a coroutine object")

        try:
            with self._state_changed:
                loop, thread = self._ensure_started_locked()
                if threading.current_thread() is thread:
                    coroutine.close()
                    raise RuntimeError(
                        "BlockingAsyncBridge cannot synchronously re-enter its own "
                        "event-loop thread"
                    )
                # Queue submission while holding the same condition used by
                # shutdown.  A stop callback therefore cannot overtake an
                # accepted coroutine and strand its concurrent Future.
                submitted: Future[_T] = asyncio.run_coroutine_threadsafe(
                    coroutine,
                    loop,
                )
        except BaseException:
            coroutine.close()
            raise

        try:
            return submitted.result()
        except BaseException:
            if not submitted.done():
                submitted.cancel()
            raise

    def shutdown(self, *, timeout: float = 5.0) -> bool:
        """Stop the owned loop thread; a later submission may start a fresh one."""
        with self._state_changed:
            self._reset_after_fork()
            loop = self._loop
            thread = self._thread
            if loop is None or thread is None:
                return True
            self._stopping = True
            if loop.is_running():
                loop.call_soon_threadsafe(loop.stop)
            if threading.current_thread() is thread:
                return False

        thread.join(timeout=timeout)
        stopped = not thread.is_alive()
        with self._state_changed:
            if stopped:
                if self._thread is thread:
                    self._loop = None
                    self._thread = None
                    self._startup_error = None
                self._stopping = False
                self._state_changed.notify_all()
        return stopped

    def _ensure_started_locked(
        self,
    ) -> tuple[asyncio.AbstractEventLoop, threading.Thread]:
        self._reset_after_fork()
        if not self._state_changed.wait_for(
            lambda: not self._stopping,
            timeout=10.0,
        ):
            raise RuntimeError("Timed out waiting for Djinn's async bridge to stop")
        if (
            self._loop is not None
            and self._thread is not None
            and self._thread.is_alive()
            and self._loop.is_running()
        ):
            return self._loop, self._thread

        self._loop = None
        self._thread = None
        self._startup_error = None
        ready = threading.Event()
        thread = threading.Thread(
            target=self._run_loop,
            args=(ready,),
            name=self._thread_name,
            daemon=True,
        )
        self._thread = thread
        thread.start()
        if not ready.wait(timeout=10.0):
            raise RuntimeError("Timed out while starting Djinn's async bridge")
        if self._startup_error is not None:
            error = self._startup_error
            raise RuntimeError("Failed to start Djinn's async bridge") from error
        if self._loop is None or not self._loop.is_running():
            raise RuntimeError("Djinn's async bridge exited during startup")
        return self._loop, thread

    def _run_loop(self, ready: threading.Event) -> None:
        loop: Optional[asyncio.AbstractEventLoop] = None
        try:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop
            loop.call_soon(ready.set)
            loop.run_forever()
        except BaseException as exc:
            self._startup_error = exc
            ready.set()
        finally:
            if loop is not None:
                pending = asyncio.all_tasks(loop)
                for task in pending:
                    task.cancel()
                if pending:
                    loop.run_until_complete(
                        asyncio.gather(*pending, return_exceptions=True)
                    )
                loop.run_until_complete(loop.shutdown_asyncgens())
                asyncio.set_event_loop(None)
                loop.close()
            with self._state_changed:
                if self._thread is threading.current_thread():
                    self._loop = None
                    self._thread = None
                    self._startup_error = None
                self._stopping = False
                self._state_changed.notify_all()

    def _reset_after_fork(self) -> None:
        current_pid = os.getpid()
        if current_pid != self._pid:
            # Threads do not survive fork.  The child must not submit to the
            # inherited loop object or try to join the vanished parent thread.
            self._pid = current_pid
            self._loop = None
            self._thread = None
            self._startup_error = None
            self._stopping = False


_model_invocation_bridge = BlockingAsyncBridge(
    thread_name="djinn-model-invocation",
)


def run_coroutine_blocking(coroutine: Coroutine[Any, Any, _T]) -> _T:
    """Run one async model operation without owning the caller's event loop."""
    return _model_invocation_bridge.run(coroutine)


def shutdown_coroutine_bridge() -> bool:
    """Release the lazily created model-invocation thread."""
    return _model_invocation_bridge.shutdown()


atexit.register(shutdown_coroutine_bridge)
