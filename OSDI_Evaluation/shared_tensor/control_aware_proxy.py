"""Route bounded lease-renewal connections separately from tensor data.

This helper is for reverse-SSH cross-host experiments.  SSH multiplexes all
forwarded channels assigned to one tunnel onto one TCP connection, so placing a
heartbeat behind a large tensor response creates head-of-line blocking that a
direct deployment would not impose.  The proxy consumes only the protocol's
one-byte message type and forwards that byte unchanged.
"""
from __future__ import annotations

import argparse
import itertools
import socket
import threading


REMOTE_TENSOR_RENEW = 0x21


class PortPool:
    def __init__(self, ports):
        if not ports:
            raise ValueError("a port pool cannot be empty")
        self._ports = itertools.cycle(ports)
        self._lock = threading.Lock()

    def next(self):
        with self._lock:
            return next(self._ports)


def pump(source, destination):
    try:
        while True:
            data = source.recv(1 << 20)
            if not data:
                break
            destination.sendall(data)
    except OSError:
        pass
    finally:
        try:
            destination.shutdown(socket.SHUT_WR)
        except OSError:
            pass


def handle(client, data_ports, control_ports):
    upstream = None
    try:
        first = client.recv(1)
        if not first:
            return
        pool = control_ports if first[0] == REMOTE_TENSOR_RENEW else data_ports
        upstream = socket.create_connection(("127.0.0.1", pool.next()), timeout=30)
        upstream.settimeout(None)
        client.settimeout(None)
        upstream.sendall(first)
        outgoing = threading.Thread(target=pump, args=(client, upstream), daemon=True)
        incoming = threading.Thread(target=pump, args=(upstream, client), daemon=True)
        outgoing.start()
        incoming.start()
        outgoing.join()
        incoming.join()
    finally:
        if upstream is not None:
            upstream.close()
        client.close()


def serve(listen_port, data_upstream_ports, control_upstream_ports):
    data_ports = PortPool(data_upstream_ports)
    control_ports = PortPool(control_upstream_ports)
    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", listen_port))
    listener.listen()
    print("ready", flush=True)
    try:
        while True:
            client, _ = listener.accept()
            threading.Thread(
                target=handle, args=(client, data_ports, control_ports), daemon=True
            ).start()
    finally:
        listener.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen-port", type=int, required=True)
    parser.add_argument("--data-upstream-ports", type=int, nargs="+", required=True)
    parser.add_argument("--control-upstream-ports", type=int, nargs="+", required=True)
    args = parser.parse_args()
    serve(args.listen_port, args.data_upstream_ports, args.control_upstream_ports)


if __name__ == "__main__":
    main()
