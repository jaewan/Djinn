"""Strict loopback oracle for public remote initialization.

M0 requires that ordinary application code reach a remote worker after at most
one explicit Djinn enablement call.  The prior offline invocation oracle
injected its coordinator, so it could not observe the public connection path.
This oracle removes that shortcut: every application body here calls only
``djinn.init(...)`` and every byte crosses a real loopback socket served by a
worker double running in its own thread.

The decisive assertion is the sentinel GPU count.  A degraded local fallback
cannot produce it, so the sentinel appearing in the public ``djinn.init`` return
value proves that the production coordinator, the neutral TCP transport, the
secure request serializer and the response framing all ran end to end.

The companion assertion is fail-closed behaviour.  A client-side TCP transport
opens no socket during ``start()``, so an unreachable worker used to be reported
as ``status='success'`` with ``connection_status='connected'`` and a fabricated
zero-GPU capability dict.  A CPU-only client that silently runs locally still
matches a fully resident local reference, so that silent fallback could make a
broken remote path look like a passing end-to-end run.

Scope: no GPU, no model, no weights, and no ``djinn.server`` import on the
client.  This oracle does not prove worker execution or output fidelity.
"""

from tests.asplos_client_harness import (
    CLIENT_PRELUDE as _CLIENT_PRELUDE,
    run_client_subprocess as _run_client_subprocess,
)


def test_public_remote_init_connects_over_loopback_without_server_imports():
    """``djinn.init`` alone must connect to a worker over a real socket."""

    body = r'''
worker = WorkerDouble(reserve_band_socket())
worker.start()


def ordinary_application():
    # The entire application-visible surface: one enablement call.
    return djinn.init(server_address=worker.address, auto_connect=True)


init_result = ordinary_application()

runtime_state = get_runtime_state()
connection_status = runtime_state.connection_status
coordinator = runtime_state.coordinator
transport_names = sorted(coordinator.transports) if coordinator else []
transport_module = (
    type(coordinator.transports["tcp"]).__module__
    if coordinator and "tcp" in coordinator.transports
    else None
)

asyncio.run(shutdown_runtime())
worker.stop()
server_modules = server_modules_imported()

print("worker_address=", worker.address)
print("client_control_port=", client_control_port)
print("client_data_port=", client_data_port)
print("init_status=", init_result.get("status"))
print("init_error=", init_result.get("error"))
print("init_server_address=", init_result.get("server_address"))
print("init_gpu_count=", init_result.get("gpu_count"))
print("connection_status=", connection_status)
print("transport_names=", transport_names)
print("transport_module=", transport_module)
print("observed_message_types=", worker.observed_message_types())
print("observed_request_types=", worker.observed_request_types)
print("handler_errors=", worker.handler_errors)
print("accepted_connections=", len(worker.accepted_connections))
print("worker_thread_alive=", worker.is_alive())
print("attempted_server_imports=", attempted_server_imports)
print("server_modules=", server_modules)

assert init_result.get("status") == "success", init_result
assert init_result.get("server_address") == worker.address
# Only a completed public round trip can carry the sentinel.
assert init_result.get("gpu_count") == SENTINEL_GPU_COUNT, init_result
assert connection_status == "connected", connection_status
assert transport_names == ["tcp"], transport_names
assert transport_module == "djinn.wire.transport.tcp_transport", transport_module
assert int(MessageType.GET_CAPABILITIES) in worker.observed_message_types()
assert int(MessageType.WARMUP_GPU) in worker.observed_message_types()
assert worker.observed_request_types == ["WARMUP_GPU", "GET_CAPABILITIES"], (
    worker.observed_request_types
)
assert worker.handler_errors == [], worker.handler_errors
assert len(worker.accepted_connections) >= 2, worker.accepted_connections
assert 15000 <= client_control_port < 16000, client_control_port
assert 15000 <= client_data_port < 16000, client_data_port
assert attempted_server_imports == [], attempted_server_imports
assert server_modules == [], server_modules
'''

    completed = _run_client_subprocess(_CLIENT_PRELUDE + body)

    print(completed.stdout, end="")

    assert completed.returncode == 0, (
        "public remote initialization did not complete over loopback\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )


def test_public_remote_init_fails_closed_when_worker_is_unreachable():
    """A requested remote connection must not degrade silently to local."""

    body = r'''
# Bound but never listened: the port cannot be stolen and connects are refused.
unreachable_socket = reserve_band_socket()
unreachable_address = "127.0.0.1:%d" % unreachable_socket.getsockname()[1]

failed_result = djinn.init(server_address=unreachable_address, auto_connect=True)

runtime_state = get_runtime_state()
failed_connection_status = runtime_state.connection_status
failed_coordinator = runtime_state.coordinator
failed_initialized = runtime_state.initialized

# The rollback must leave a runtime that can still connect for real.
unreachable_socket.close()
worker = WorkerDouble(reserve_band_socket())
worker.start()
recovered_result = djinn.init(server_address=worker.address, auto_connect=True)
recovered_connection_status = get_runtime_state().connection_status

asyncio.run(shutdown_runtime())
worker.stop()
server_modules = server_modules_imported()

print("unreachable_address=", unreachable_address)
print("failed_status=", failed_result.get("status"))
print("failed_initialized_field=", failed_result.get("initialized"))
print("failed_gpu_count=", failed_result.get("gpu_count"))
print("failed_error=", failed_result.get("error"))
print("failed_connection_status=", failed_connection_status)
print("failed_coordinator=", failed_coordinator)
print("failed_runtime_initialized=", failed_initialized)
print("recovered_status=", recovered_result.get("status"))
print("recovered_gpu_count=", recovered_result.get("gpu_count"))
print("recovered_connection_status=", recovered_connection_status)
print("attempted_server_imports=", attempted_server_imports)
print("server_modules=", server_modules)

assert failed_result.get("status") == "error", failed_result
assert failed_result.get("initialized") is False, failed_result
# No fabricated capability numbers may survive a failed connection.
assert failed_result.get("gpu_count") is None, failed_result
assert unreachable_address in failed_result.get("error", ""), failed_result
assert failed_connection_status == "failed", failed_connection_status
assert failed_coordinator is None, failed_coordinator
# No silent local fallback: the runtime stays uninitialized so a retry is
# possible and no captured program can execute locally by accident.
assert failed_initialized is False, failed_initialized

assert recovered_result.get("status") == "success", recovered_result
assert recovered_result.get("gpu_count") == SENTINEL_GPU_COUNT, recovered_result
assert recovered_connection_status == "connected", recovered_connection_status
assert attempted_server_imports == [], attempted_server_imports
assert server_modules == [], server_modules
'''

    completed = _run_client_subprocess(_CLIENT_PRELUDE + body)

    print(completed.stdout, end="")

    assert completed.returncode == 0, (
        "requested remote initialization did not fail closed\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )


def test_failed_remote_request_is_not_resurrected_as_local_execution():
    """Auto-init must not quietly convert a failed remote request into local."""

    body = r'''
unreachable_socket = reserve_band_socket()
unreachable_address = "127.0.0.1:%d" % unreachable_socket.getsockname()[1]

failed_result = djinn.init(server_address=unreachable_address, auto_connect=True)

# The downstream trigger every captured program eventually reaches.
try:
    djinn.ensure_initialized()
except djinn.RemoteConnectionRequiredError as exc:
    refused_error = str(exc)
else:
    refused_error = None

# Copy scalars out immediately: the runtime state is a mutable singleton, so
# holding a reference and reading it later observes the wrong point in time.
initialized_after_trigger = get_runtime_state().initialized
status_after_trigger = get_runtime_state().connection_status
blocked_address_after_trigger = get_runtime_state().failed_remote_request

# Explicit local opt-in is the documented escape hatch and must clear the block.
local_result = djinn.init(auto_connect=False)
try:
    djinn.ensure_initialized()
except djinn.RemoteConnectionRequiredError as exc:
    still_refused = str(exc)
else:
    still_refused = None

status_after_optin = get_runtime_state().connection_status
blocked_address_after_optin = get_runtime_state().failed_remote_request

asyncio.run(shutdown_runtime())
unreachable_socket.close()
server_modules = server_modules_imported()

print("unreachable_address=", unreachable_address)
print("failed_status=", failed_result.get("status"))
print("refused_error=", refused_error)
print("initialized_after_trigger=", initialized_after_trigger)
print("status_after_trigger=", status_after_trigger)
print("blocked_address_after_trigger=", blocked_address_after_trigger)
print("local_status=", local_result.get("status"))
print("still_refused=", still_refused)
print("status_after_optin=", status_after_optin)
print("blocked_address_after_optin=", blocked_address_after_optin)
print("server_modules=", server_modules)

assert failed_result.get("status") == "error", failed_result
# The trigger must raise rather than silently initialize local execution.
assert refused_error is not None, "ensure_initialized() degraded to local execution"
assert unreachable_address in refused_error, refused_error
assert initialized_after_trigger is False, initialized_after_trigger
assert status_after_trigger == "failed", status_after_trigger
assert blocked_address_after_trigger == unreachable_address

assert local_result.get("status") == "success", local_result
assert still_refused is None, still_refused
assert status_after_optin == "local", status_after_optin
assert blocked_address_after_optin is None, blocked_address_after_optin
assert server_modules == [], server_modules
'''

    completed = _run_client_subprocess(_CLIENT_PRELUDE + body)

    print(completed.stdout, end="")

    assert completed.returncode == 0, (
        "a failed remote request was resurrected as local execution\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )


def test_neutral_transport_modules_import_without_server_modules():
    """The transport implementation must live on the client-safe wire layer."""

    code = r"""
        import sys
        from importlib.abc import MetaPathFinder


        attempted_server_imports = []


        class BlockServerImports(MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "djinn.server" or fullname.startswith("djinn.server."):
                    attempted_server_imports.append(fullname)
                    raise ModuleNotFoundError(
                        "client boundary forbids importing " + fullname,
                        name=fullname,
                    )
                return None


        sys.meta_path.insert(0, BlockServerImports())

        from djinn.wire.transport.base import Transport
        from djinn.wire.transport.connection_pool import Connection, ConnectionPool
        from djinn.wire.transport.protocol import MessageType
        from djinn.wire.transport.tcp_transport import TCPTransport

        server_modules = sorted(
            name for name in sys.modules if name.startswith("djinn.server")
        )

        print("transport_subclass=", issubclass(TCPTransport, Transport))
        print("attempted_server_imports=", attempted_server_imports)
        print("server_modules=", server_modules)

        assert issubclass(TCPTransport, Transport)
        assert Connection is not None and ConnectionPool is not None
        assert int(MessageType.GET_CAPABILITIES) == 0x12
        assert attempted_server_imports == [], attempted_server_imports
        assert server_modules == [], server_modules
    """

    completed = _run_client_subprocess(code)

    print(completed.stdout, end="")

    assert completed.returncode == 0, (
        "neutral transport modules are not importable on the client\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )


def test_server_transport_shims_still_reexport_relocated_symbols():
    """Worker-side callers of the pre-relocation paths must keep working."""

    from djinn.server.transport import ConnectionPool as ShimConnectionPool
    from djinn.server.transport import Transport as ShimTransport
    from djinn.server.transport.base import Transport as BaseShimTransport
    from djinn.server.transport.protocol import MessageType as ShimMessageType
    from djinn.server.transport.tcp_transport import TCPTransport as ShimTCPTransport
    from djinn.wire.transport.base import Transport as WireTransport
    from djinn.wire.transport.connection_pool import ConnectionPool as WireConnectionPool
    from djinn.wire.transport.protocol import MessageType as WireMessageType
    from djinn.wire.transport.tcp_transport import TCPTransport as WireTCPTransport

    assert ShimTransport is WireTransport
    assert BaseShimTransport is WireTransport
    assert ShimConnectionPool is WireConnectionPool
    assert ShimTCPTransport is WireTCPTransport
    assert ShimMessageType is WireMessageType
