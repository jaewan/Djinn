"""Portable socket policy for Djinn's framed TCP transports."""

from __future__ import annotations

import socket
import time


def connect_with_deadline(host, port, deadline):
    """Connect to a TCP endpoint using one absolute monotonic deadline.

    IPv4 and unscoped IPv6 literals connect directly, without DNS. Hostnames
    retain synchronous ``getaddrinfo`` compatibility: resolution itself is not
    deadline-bounded. An expired resolver result starts no connection attempt,
    and every candidate receives only the remaining budget. This helper sends
    no application bytes and does not retry any application request.
    """
    def remaining():
        timeout = deadline - time.monotonic()
        if timeout <= 0:
            raise TimeoutError("TCP connection deadline exceeded")
        return timeout

    remaining()
    for family in (socket.AF_INET, socket.AF_INET6):
        try:
            socket.inet_pton(family, host)
        except OSError:
            continue
        address = (host, port) if family == socket.AF_INET else (host, port, 0, 0)
        candidates = ((family, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", address),)
        break
    else:
        candidates = socket.getaddrinfo(
            host, port, socket.AF_UNSPEC, socket.SOCK_STREAM, socket.IPPROTO_TCP
        )

    # Check even an empty or unsupported result after synchronous resolution.
    remaining()
    last_error = None
    for family, kind, protocol, _canonical, address in candidates:
        if (family not in (socket.AF_INET, socket.AF_INET6)
                or kind != socket.SOCK_STREAM
                or protocol not in (0, socket.IPPROTO_TCP)):
            continue
        remaining()
        candidate = None
        connected = False
        try:
            candidate = socket.socket(family, kind, protocol)
            candidate.settimeout(remaining())
            candidate.connect(address)
            remaining()
            connected = True
            return candidate
        except OSError as error:
            last_error = error
        finally:
            if candidate is not None and not connected:
                try:
                    candidate.close()
                except OSError:
                    pass
    if last_error is not None:
        raise last_error
    raise OSError("getaddrinfo returned no usable TCP addresses")


def configure_low_latency(sock) -> None:
    """Disable Nagle while preserving kernel TCP buffer autotuning.

    Hard-coding SO_RCVBUF/SO_SNDBUF looks like a throughput optimization but
    Linux silently caps those values to net.core limits. Setting SO_RCVBUF also
    disables receive autotuning for that socket, which made fresh large-frame
    connections much slower on ordinary hosts. Window sizing belongs to the
    kernel or an explicitly qualified deployment policy.
    """
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
