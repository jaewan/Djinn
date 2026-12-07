"""EXECUTE_MODEL connection reuse: only after a complete exchange with an advertising worker."""
import asyncio
import contextlib
import struct
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from djinn.core.model_execution_serializer import ModelExecutionSerializer as Codec
from djinn.wire import owned_response
from djinn.wire.owned_response import request_owned_model


@contextlib.asynccontextmanager
async def worker(*, advertise=True, close_after=None):
    """Serve framed model requests; count accepted connections and requests."""
    stats = dict(connections=0, requests=0)
    metrics = {"connection_reusable": True} if advertise else {}

    async def handle(reader, writer):
        stats["connections"] += 1
        served = 0
        try:
            while True:
                try:
                    kind, length = struct.unpack(">BQ", await reader.readexactly(9))
                except asyncio.IncompleteReadError:
                    return
                assert kind == 6
                await reader.readexactly(length)
                stats["requests"] += 1
                served += 1
                body = Codec.serialize_execute_response(torch.full((2,), float(stats["requests"])), metrics)
                writer.write(bytes([6]) + len(body).to_bytes(8, "big") + body)
                await writer.drain()
                if close_after is not None and served >= close_after:
                    return
        finally:
            writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    try:
        yield "127.0.0.1:%d" % server.sockets[0].getsockname()[1], stats
    finally:
        owned_response.close_idle_connections()
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_advertising_worker_connection_is_reused(monkeypatch):
    monkeypatch.delenv("DJINN_MODEL_CONNECTION_REUSE", raising=False)
    async with worker() as (address, stats):
        for i in range(1, 4):
            _, value = await request_owned_model(address, b"request")
            assert torch.equal(value.result, torch.full((2,), float(i)))
            assert value.timings_ms["connection_reused"] is (i > 1)
        assert stats == dict(connections=1, requests=3)


@pytest.mark.asyncio
async def test_retiring_client_threads_close_loops_and_idle_connections(monkeypatch):
    from djinn.frontend.core.model_loader_interceptor import _run_inline

    monkeypatch.delenv("DJINN_MODEL_CONNECTION_REUSE", raising=False)
    async with worker() as (address, stats):
        async def exchange():
            await request_owned_model(address, b"request")
            loop = asyncio.get_running_loop()
            (sockets,) = owned_response._IDLE[loop][0].values()
            return loop, sockets[-1]

        with ThreadPoolExecutor(4) as pool:
            pairs = await asyncio.gather(*(asyncio.get_running_loop().run_in_executor(
                pool, lambda: _run_inline(exchange())) for _ in range(8)))
        assert stats['requests'] == 8
        for loop, sock in pairs:
            assert loop.is_closed()
            assert sock.fileno() == -1
            assert loop not in owned_response._IDLE


@pytest.mark.asyncio
async def test_silent_worker_keeps_one_connection_per_request(monkeypatch):
    monkeypatch.delenv("DJINN_MODEL_CONNECTION_REUSE", raising=False)
    async with worker(advertise=False) as (address, stats):
        for _ in range(3):
            await request_owned_model(address, b"request")
        assert stats == dict(connections=3, requests=3)


@pytest.mark.asyncio
async def test_reuse_can_be_disabled(monkeypatch):
    monkeypatch.setenv("DJINN_MODEL_CONNECTION_REUSE", "0")
    async with worker() as (address, stats):
        for _ in range(2):
            await request_owned_model(address, b"request")
        assert stats == dict(connections=2, requests=2)


@pytest.mark.asyncio
async def test_closed_idle_connection_is_discarded_not_used(monkeypatch):
    monkeypatch.delenv("DJINN_MODEL_CONNECTION_REUSE", raising=False)
    # The worker advertises reuse but closes after each exchange (e.g. restarted).
    async with worker(close_after=1) as (address, stats):
        await request_owned_model(address, b"request")
        await asyncio.sleep(0.05)          # let the FIN arrive
        _, value = await request_owned_model(address, b"request")
        assert value.timings_ms["connection_reused"] is False
        assert stats == dict(connections=2, requests=2)


@pytest.mark.asyncio
async def test_failed_exchange_never_returns_socket_to_pool(monkeypatch):
    monkeypatch.delenv("DJINN_MODEL_CONNECTION_REUSE", raising=False)

    async def truncate(reader, writer):
        await reader.readexactly(9 + len(b"request"))
        writer.write(bytes([6]) + (100).to_bytes(8, "big") + b"short")
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(truncate, "127.0.0.1", 0)
    address = "127.0.0.1:%d" % server.sockets[0].getsockname()[1]
    try:
        with pytest.raises(Exception):
            await request_owned_model(address, b"request", timeout=2)
        assert not any(owned_response._IDLE.values())
    finally:
        owned_response.close_idle_connections()
        server.close()
        await server.wait_closed()


def test_supervised_worker_never_advertises_reuse(monkeypatch):
    """A supervisor closes client connections after one reply; its worker must not invite reuse."""
    import subprocess
    from djinn.server import worker_supervisor
    captured = {}

    class Stop(Exception):
        pass

    def popen(command, **kwargs):
        captured.update(kwargs["env"])
        raise Stop

    monkeypatch.setattr(subprocess, "Popen", popen)
    supervisor = object.__new__(worker_supervisor.WorkerSupervisor)
    supervisor.child_command = ["true"]
    supervisor.child_arguments = []
    supervisor.internal_port = 1
    supervisor.child_environment = {"DJINN_MODEL_KEEP_ALIVE": "1"}
    supervisor._generation_counter = 0
    supervisor._closed = False
    with pytest.raises(Stop):
        asyncio.run(supervisor._start_generation_locked())
    assert captured["DJINN_MODEL_KEEP_ALIVE"] == "0"
