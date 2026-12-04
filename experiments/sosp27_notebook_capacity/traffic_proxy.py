"""Bidirectional byte meter shared by every study arm and every protocol."""

import argparse
import asyncio
import json
from pathlib import Path
import signal
import socket
import time


async def serve(listen, upstream, path):
    totals = {'to_worker': 0, 'from_worker': 0}
    active, handlers = set(), set()
    output = path.open('x', buffering=1)
    stopped = asyncio.Event()

    def record(event, **extra):
        output.write(json.dumps(dict(event=event, worker_ns=time.monotonic_ns(),
                                     **totals, **extra)) + '\n')

    async def handler(client_reader, client_writer):
        task = asyncio.current_task()
        handlers.add(task)
        active.add(client_writer)
        worker_writer = None
        error = None
        try:
            worker_reader, worker_writer = await asyncio.open_connection('127.0.0.1', upstream)
            active.add(worker_writer)
            for writer in (client_writer, worker_writer):
                sock = writer.get_extra_info('socket')
                if sock is not None:
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

            async def forward(reader, writer, key):
                while data := await reader.read(65536):
                    writer.write(data)
                    await writer.drain()
                    totals[key] += len(data)
                if writer.can_write_eof():
                    writer.write_eof()

            await asyncio.gather(forward(client_reader, worker_writer, 'to_worker'),
                                 forward(worker_reader, client_writer, 'from_worker'))
        except (ConnectionError, OSError) as exc:
            error = repr(exc)
        finally:
            for writer in (client_writer, worker_writer):
                if writer is not None:
                    active.discard(writer)
                    writer.close()
            record('connection_end', error=error)
            handlers.discard(task)

    server = await asyncio.start_server(handler, '127.0.0.1', listen)
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stopped.set)

    async def sample():
        while not stopped.is_set():
            record('sample', active_connections=len(active) // 2)
            try:
                await asyncio.wait_for(stopped.wait(), timeout=.25)
            except asyncio.TimeoutError:
                pass

    monitor = asyncio.create_task(sample())
    print('PROXY_READY', flush=True)
    try:
        await stopped.wait()
    finally:
        server.close()
        await server.wait_closed()
        for writer in tuple(active):
            writer.close()
        if handlers:
            await asyncio.gather(*tuple(handlers), return_exceptions=True)
        await monitor
        record('final', active_connections=len(active) // 2)
        output.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--listen', type=int, required=True)
    p.add_argument('--upstream', type=int, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    asyncio.run(serve(a.listen, a.upstream, a.output))
