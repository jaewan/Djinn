"""The emulated client<->GPU link (runners/platform/link.py), the same model for every arm."""
import os
import socket
import threading
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from runners.platform.link import Link, ShapedProxy  # noqa: E402


def test_link_serializes_a_shared_direction_and_adds_latency():
    now = [10.0]
    link = Link(8, latency_ms=5, clock=lambda: now[0])           # 8 Mb/s = 1 MB/s
    assert link.transfer(1_000_000, "up") == pytest.approx(11.005)
    # A second transfer starting at the same time queues behind the first (shared link).
    assert link.transfer(500_000, "up", start=10.0) == pytest.approx(11.505)
    # The other direction is independent; a later start is not delayed by the past.
    assert link.transfer(1_000_000, "down", start=10.2) == pytest.approx(11.205)
    assert link.transfer(1, "up", start=20.0) == pytest.approx(20.005008)
    assert link.stats()["bytes"] == {"up": 1_500_001, "down": 1_000_000}
    with pytest.raises(ValueError):
        Link(0)


def _echo_server():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen()

    def serve():
        conn, _ = srv.accept()
        with conn:
            while data := conn.recv(1 << 16):
                conn.sendall(data)
    threading.Thread(target=serve, daemon=True).start()
    return srv


def test_proxy_carries_bytes_in_order_at_the_link_rate():
    srv = _echo_server()
    link = Link(40, latency_ms=2)                                # 5 MB/s each way
    proxy = ShapedProxy(srv.getsockname()[1], link)
    port = proxy.start()
    payload = os.urandom(1_000_000)
    t0 = time.monotonic()
    with socket.create_connection(("127.0.0.1", port)) as c:
        c.sendall(payload)
        c.shutdown(socket.SHUT_WR)
        got = bytearray()
        while data := c.recv(1 << 16):
            got += data
    took = time.monotonic() - t0
    proxy.stop()
    srv.close()
    assert bytes(got) == payload
    # Up and down overlap chunk by chunk: at least one direction's serialization (0.2 s)
    # plus latency, and well below the two in series plus slack.
    assert 0.2 <= took < 0.6, took
    assert link.stats()["bytes"] == {"up": 1_000_000, "down": 1_000_000}


def test_proxy_charges_a_handshake_and_stops_charging_when_the_client_goes_away():
    import struct
    # Upstream that streams 20 MB to whoever connects.
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen()

    def serve():
        conn, _ = srv.accept()
        try:
            conn.sendall(b"x" * 20_000_000)
        except OSError:
            pass
        finally:
            conn.close()
    threading.Thread(target=serve, daemon=True).start()
    link = Link(100, latency_ms=20)                              # 12.5 MB/s: 1.6 s for 20 MB
    proxy = ShapedProxy(srv.getsockname()[1], link)
    port = proxy.start()
    t0 = time.monotonic()
    c = socket.create_connection(("127.0.0.1", port))
    first = c.recv(1)
    assert time.monotonic() - t0 >= 0.04 + 0.02                  # handshake RTT + one-way latency
    c.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    c.close()                                                    # reset: nobody reads the rest
    time.sleep(0.5)
    charged = link.stats()["bytes"]["down"]
    proxy.stop()
    srv.close()
    assert first == b"x" and proxy.connections == 1
    # Bounded queue: the proxy charged at most what was buffered (<= 4 MiB + socket buffers), not 20 MB.
    assert charged < 8_000_000, charged
