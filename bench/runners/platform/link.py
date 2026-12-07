"""An emulated client<->GPU link, applied identically to every arm.

Model: one shared link per direction (all clients behind one NIC, e.g. the clients'
host on a 1 GbE port). A transfer of n bytes that starts at t occupies the direction
from max(t, busy_until) for n * 8 / bps seconds, then arrives `latency_s` later
(one-way propagation). No loss, no TCP dynamics: an ideal shaper, so it is a lower
bound on the cost of a real link of that rate.

Two uses, one model:
- `Link.transfer` charges the delay arithmetically (in-process baselines: the
  service never sleeps, the client side pays upload before queueing and download
  after the reply, so the shared GPU is not held by the link).
- `ShapedProxy` carries real bytes through the same model (out-of-process workers:
  Djinn's clients connect to the proxy instead of the worker).
"""
import asyncio
import socket
import threading
import time


class Link:
    def __init__(self, mbps, latency_ms=0.0, clock=time.monotonic):
        if mbps <= 0:
            raise ValueError("link rate must be positive")
        self.bps = float(mbps) * 1e6
        self.latency_s = float(latency_ms) / 1e3
        self.clock = clock
        self._busy = {"up": 0.0, "down": 0.0}
        self._lock = threading.Lock()
        self.bytes = {"up": 0, "down": 0}

    def transfer(self, nbytes, direction, start=None):
        """-> arrival time of `nbytes` sent `direction` ('up' to the GPU, 'down') at `start`."""
        if direction not in self._busy:
            raise ValueError(direction)
        start = self.clock() if start is None else start
        with self._lock:
            begin = max(start, self._busy[direction])
            self._busy[direction] = begin + int(nbytes) * 8 / self.bps
            self.bytes[direction] += int(nbytes)
            return self._busy[direction] + self.latency_s

    def stats(self):
        return {"mbps": self.bps / 1e6, "latency_ms": self.latency_s * 1e3, "bytes": dict(self.bytes)}


class ShapedProxy:
    """TCP proxy 127.0.0.1:<port> -> 127.0.0.1:<upstream>, every byte through `link`.

    Each direction of each connection keeps its order: a reader stamps chunks with
    their arrival time from the shared link and a writer delivers them at that time,
    so propagation latency is paid once per chunk in flight, not once per chunk in
    series. Runs on its own thread and event loop.
    """

    CHUNK = 64 << 10

    def __init__(self, upstream_port, link):
        self.upstream, self.link = int(upstream_port), link
        self.port = None
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, name="shaped-proxy", daemon=True)

    def start(self):
        self._thread.start()
        if not self._ready.wait(10):
            raise RuntimeError("shaped proxy did not start")
        return self.port

    def stop(self):
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(5)

    def _run(self):
        asyncio.set_event_loop(self._loop)
        server = self._loop.run_until_complete(asyncio.start_server(self._handle, "127.0.0.1", 0))
        self.port = server.sockets[0].getsockname()[1]
        self._ready.set()
        self._loop.run_forever()

    async def _pipe(self, reader, writer, direction):
        queue = asyncio.Queue()

        async def deliver():
            while True:
                item = await queue.get()
                if item is None:
                    break
                at, data = item
                wait = at - self.link.clock()
                if wait > 0:
                    await asyncio.sleep(wait)
                writer.write(data)
                await writer.drain()
            if writer.can_write_eof():
                writer.write_eof()

        sender = asyncio.ensure_future(deliver())
        try:
            while data := await reader.read(self.CHUNK):
                await queue.put((self.link.transfer(len(data), direction), data))
        finally:
            await queue.put(None)
            await sender

    async def _handle(self, client_reader, client_writer):
        worker_writer = None
        try:
            worker_reader, worker_writer = await asyncio.open_connection("127.0.0.1", self.upstream)
            for w in (client_writer, worker_writer):
                sock = w.get_extra_info("socket")
                if sock is not None:
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            await asyncio.gather(self._pipe(client_reader, worker_writer, "up"),
                                 self._pipe(worker_reader, client_writer, "down"))
        except (ConnectionError, OSError):
            pass
        finally:
            for w in (client_writer, worker_writer):
                if w is not None:
                    w.close()
