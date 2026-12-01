"""Join blocking work before its caller releases ownership or exclusion."""

from __future__ import annotations

import asyncio
import contextvars
from functools import partial
from typing import Callable, TypeVar


_T = TypeVar("_T")


async def run_owned_thread(function: Callable[..., _T], /, *args, **kwargs):
    """Return ``(result, deferred_cancellation)`` after the thread has finished.

    Runs on the loop's default executor; see run_owned_thread_in.
    """
    return await run_owned_thread_in(None, function, *args, **kwargs)


async def run_owned_thread_in(executor, function: Callable[..., _T], /, *args, **kwargs):
    """run_owned_thread on a given executor (None: the loop's default).

    Unlike a bare ``to_thread`` await, caller cancellation cannot abandon this
    operation. The caller must publish/rollback its result under its existing
    exclusion and then re-raise the returned cancellation, without another await
    between completion and publication. Put device completion fences in
    ``function`` too: a finished enqueueing thread is not a finished transfer.
    """
    call = partial(function, *args, **kwargs)
    future = asyncio.get_running_loop().run_in_executor(
        executor, contextvars.copy_context().run, call
    )
    cancellation = None
    while not future.done():
        try:
            await asyncio.shield(future)
        except asyncio.CancelledError as exc:
            cancellation = exc
        except Exception:
            # Retrieve the terminal error below, after joining the worker.
            # Not BaseException: GeneratorExit must propagate, or close() on a
            # parked coroutine re-enters the await and then reads an
            # unfinished future ("Result is not set").
            break
    try:
        result = future.result()
    except BaseException as error:
        if cancellation is not None:
            raise cancellation from error
        raise
    return result, cancellation
