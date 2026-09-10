"""Bounded writes of an existing immutable MessageType response body.

The wire frame is unchanged: one message-type byte, eight big-endian length
bytes, and the serialized body. StreamWriter owns partial socket sends; this
module never retries a write or constructs another full-body buffer.
"""

from __future__ import annotations

import asyncio


RESPONSE_CHUNK_BYTES = 1024 * 1024
RESPONSE_WRITE_HIGH_WATER = 1024 * 1024
RESPONSE_WRITE_LOW_WATER = 256 * 1024
RESPONSE_MAX_QUEUED_BYTES = RESPONSE_WRITE_HIGH_WATER + RESPONSE_CHUNK_BYTES + 9
RESPONSE_WRITE_TIMEOUT_SECONDS = 60.0
RESPONSE_CLOSE_TIMEOUT_SECONDS = 5.0


def abort_response(writer) -> None:
    """Discard an incomplete frame instead of appending another response.

    Production StreamWriter transports provide abort(). The close fallback
    supports writer adapters without a separately exposed transport.
    """
    try:
        transport = getattr(writer, "transport", None)
        if transport is not None:
            transport.abort()
            return
    except Exception:
        pass
    try:
        writer.close()
    except Exception:
        pass


async def write_bounded_response(writer, message_type: int, body: bytes) -> None:
    """Send immutable serialized bytes under one total 60-second deadline.

    The body remains owned throughout this coroutine. Every transmitted view
    retains that same immutable bytes owner if a transport queues the view;
    transports that copy a view own their copy instead. No borrowed tensor or
    reusable scratch buffer is exposed, and drain() is not treated as a storage
    release or client-receipt fence.

    After an initial drain, write the header and then each bounded body view,
    draining after every write. Restore the original watermarks and drain once
    more before returning. A single writer must serialize this connection's
    responses, as required by the existing MessageType protocol.
    """
    if not isinstance(body, bytes):
        raise TypeError("response body must be immutable serialized bytes")
    header = bytes([message_type]) + len(body).to_bytes(8, "big")
    transport = writer.transport
    original_low, original_high = transport.get_write_buffer_limits()
    restored = False
    try:
        async with asyncio.timeout(RESPONSE_WRITE_TIMEOUT_SECONDS):
            transport.set_write_buffer_limits(
                high=RESPONSE_WRITE_HIGH_WATER, low=RESPONSE_WRITE_LOW_WATER
            )
            await writer.drain()
            if transport.get_write_buffer_size() > RESPONSE_WRITE_HIGH_WATER:
                raise RuntimeError("response transport did not drain below its high-water limit")

            def write(data):
                # StreamWriter.write accepts the entire object and owns any
                # partial-send cursor. Its return value is not a byte count.
                writer.write(data)
                if transport.get_write_buffer_size() > RESPONSE_MAX_QUEUED_BYTES:
                    raise RuntimeError("response transport exceeded its bounded write queue")

            write(header)
            await writer.drain()
            view = memoryview(body)
            for offset in range(0, len(body), RESPONSE_CHUNK_BYTES):
                write(view[offset:offset + RESPONSE_CHUNK_BYTES])
                await writer.drain()

            transport.set_write_buffer_limits(high=original_high, low=original_low)
            restored = True
            await writer.drain()
    except BaseException:
        # Includes task cancellation and the total deadline. A partly sent
        # frame cannot be repaired by writing an ERROR frame on this stream.
        abort_response(writer)
        raise
    finally:
        if not restored:
            # Keep the original failure if a broken transport also rejects
            # restoration. On the successful path restoration errors propagate.
            try:
                transport.set_write_buffer_limits(high=original_high, low=original_low)
            except Exception:
                pass
