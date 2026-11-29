import socket

from djinn.wire.tcp_options import configure_low_latency


def test_common_tcp_policy_preserves_kernel_buffer_autotuning():
    class Socket:
        calls = []

        def setsockopt(self, level, option, value):
            self.calls.append((level, option, value))

    value = Socket()
    configure_low_latency(value)
    assert value.calls == [(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)]
