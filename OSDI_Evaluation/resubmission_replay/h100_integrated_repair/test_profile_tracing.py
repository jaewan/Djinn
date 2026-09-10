"""Tiny actual socket/codec controls; no models, CUDA, or GPU qualification."""
import asyncio
import hashlib
from unittest.mock import patch

import pytest
import torch

from . import profile_tracing as tracing, profile_audit as audit
from djinn.core.model_execution_serializer import ModelExecutionSerializer as Codec
from djinn.core import dtype_registry
from djinn.wire import owned_response
from djinn.wire.response_framing import write_bounded_response
from OSDI_Evaluation.resubmission_replay.response_attribution.service_tracing import WriterProxy, _endpoints


def forbidden(*args, **kwargs):
    raise AssertionError("diagnostic introduced hashing/copy/synchronization")


def test_original_aliases_static_descriptors_restore_and_source_rosters():
    originals = (vars(Codec)["serialize_execute_response_segments"], dtype_registry.tensor_byte_view,
                 owned_response.request_owned_model, owned_response.receive_into, owned_response.allocate_tensor_buffer)
    for role in ("client", "worker"):
        rec = tracing.Recorder(role)
        with tracing.profile_tracing(rec, role=role, arm="djinn"):
            with pytest.raises(RuntimeError, match="already installed"):
                with tracing.profile_tracing(tracing.Recorder(role), role=role, arm="djinn"):
                    pass
        trace = dict(role=role, sources=rec.sources, restoration=rec.restoration)
        audit.owned_sources(trace)
    assert originals == (vars(Codec)["serialize_execute_response_segments"], dtype_registry.tensor_byte_view,
                         owned_response.request_owned_model, owned_response.receive_into, owned_response.allocate_tensor_buffer)
    assert not torch.cuda.is_initialized()


def test_tiny_actual_owned_socket_complete_output_and_alignment():
    """Synthetic CPU executor spans, real codec/bounded writer/direct receiver.

    Public GPU numerical/custody gates are deliberately not exercised here.
    """
    async def exercise():
        value = torch.arange(64, dtype=torch.float32).reshape(1,4,16)
        baseline = Codec.serialize_execute_response(value, metrics={"fixture": 1})
        client, worker = tracing.Recorder("client"), tracing.Recorder("worker")
        closed = asyncio.Event()
        errors = []
        async def serve(reader, writer):
            try:
                header = await reader.readexactly(9)
                assert header[0] == 6
                assert await reader.readexactly(int.from_bytes(header[1:],"big")) == b"fixture"
                fields = _endpoints(writer, 1)
                proxy = WriterProxy(writer, worker, "worker", fields)
                with worker.span("server_message", message_type=6, **fields):
                    with worker.span("executor_cpu_completed", owner="fixture") as span:
                        result = value
                        span.set(original_return_completed=True)
                    encoded = Codec.serialize_execute_response_segments(result, metrics={"fixture": 1})
                    assert len(encoded) == len(baseline)
                    await write_bounded_response(proxy, 6, encoded)
                    proxy.close()
                    await proxy.wait_closed()
            except BaseException as exc:
                errors.append(exc)
                writer.close()
            finally:
                closed.set()
        server = await asyncio.start_server(serve, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        try:
            with tracing.profile_tracing(client, role="client", arm="djinn"), tracing.profile_tracing(worker, role="worker", arm="djinn"):
                with patch.object(hashlib, "sha256", forbidden), patch.object(torch.Tensor, "clone", forbidden), \
                     patch.object(torch.Tensor, "cpu", forbidden), patch.object(torch.cuda, "synchronize", forbidden):
                    with client.span("application_execute", owner="fixture", stage="identity", ordinal=2):
                        kind, output = await owned_response.request_owned_model(f"127.0.0.1:{port}", b"fixture", timeout=2)
                    await asyncio.wait_for(closed.wait(), 2)
            assert errors == []
            assert kind == 6 and output.status == "success"
            assert torch.equal(output.result, value) and output.result.data_ptr() != value.data_ptr()
            assert output.result._base is None
            packets = []
            for role, rec in (("client",client),("worker",worker)):
                packet = dict(schema="h100-integrated-profile-trace/1", role=role, arm="djinn", completed=True,
                              events=rec.events, sources=rec.sources, restoration=rec.restoration)
                packets.append(audit.trace_tree(packet, role, "djinn"))
            app = next(row for row in client.events if row["name"] == "application_execute")
            execute = next(row for row in worker.events if row["name"] == "executor_cpu_completed")
            reduced = audit.owned_return(app, execute, *packets, value.numel()*4)
            assert reduced["frame_payload_bytes"] == len(baseline)
            assert reduced["receiver_tensor_bytes"] == value.numel()*4
            assert reduced["client_tensor_allocation_ms"] >= 0
            assert sum(row["name"] == "owned_allocate_tensor" for row in client.events) == 1
            assert not any("deserialize" in row["name"] for row in client.events)
        finally:
            server.close()
            await server.wait_closed()
    asyncio.run(exercise())
    assert not torch.cuda.is_initialized()


def test_original_failure_restores_and_has_no_partial_output():
    async def exercise():
        closed = asyncio.Event()
        async def serve(reader, writer):
            await reader.readexactly(10)
            writer.write(b"\x06" + (100).to_bytes(8,"big") + b"\x02")
            await writer.drain()
            writer.close()
            await writer.wait_closed()
            closed.set()
        server = await asyncio.start_server(serve, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        original = owned_response.request_owned_model
        rec = tracing.Recorder("client")
        try:
            with pytest.raises(EOFError):
                with tracing.profile_tracing(rec, role="client", arm="djinn"):
                    await owned_response.request_owned_model(f"127.0.0.1:{port}", b"x", timeout=2)
            assert owned_response.request_owned_model is original
            assert any(row.get("error") == "builtins.EOFError" for row in rec.events)
            assert rec.active_spans == 0
            await asyncio.wait_for(closed.wait(), 2)
        finally:
            server.close()
            await server.wait_closed()
    asyncio.run(exercise())


@pytest.mark.parametrize("role", ["client", "worker"])
def test_baseline_original_wrappers_keep_global_installation_lock(role):
    rec = tracing.Recorder(role)
    with tracing.profile_tracing(rec, role=role, arm="retained"):
        with pytest.raises(RuntimeError, match="already installed"):
            with tracing.profile_tracing(tracing.Recorder("client"), role="client", arm="recompute"):
                pass
    audit.baseline_sources(dict(role=role, sources=rec.sources, restoration=rec.restoration))
    assert not torch.cuda.is_initialized()


def _baseline_socket_worker(pipe):
    """Isolated child so role-specific module hooks never overlap each other."""
    import socket
    from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing import wire
    listener = socket.socket()
    try:
        listener.bind(("127.0.0.1",0)); listener.listen(1); listener.settimeout(3)
        pipe.send(listener.getsockname()[1])
        value = torch.arange(64,dtype=torch.float32).reshape(1,4,16)
        rec = tracing.Recorder("worker")
        with tracing.profile_tracing(rec,role="worker",arm="retained"):
            conn,_ = listener.accept()
            with conn:
                conn.settimeout(3)
                metadata,_ = wire.recv_packet(conn)
                assert metadata == {"fixture":1}
                with rec.span("baseline_execute_cpu_completed",owner="fixture"):
                    result=value
                wire.send_packet(conn,{"status":"success"},result)
        pipe.send(dict(schema="h100-integrated-profile-trace/1",role="worker",arm="retained",completed=True,
                       events=rec.events,sources=rec.sources,restoration=rec.restoration))
    except BaseException as exc:
        pipe.send({"error":type(exc).__name__})
        raise
    finally:
        listener.close();pipe.close()


def test_baseline_real_separate_process_packet_byte_and_socket_pairing():
    import multiprocessing
    import socket
    from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing import wire
    ctx=multiprocessing.get_context("fork")
    parent,child=ctx.Pipe()
    process=ctx.Process(target=_baseline_socket_worker,args=(child,))
    process.start();child.close()
    try:
        assert parent.poll(3)
        port=parent.recv()
        assert type(port) is int
        client=tracing.Recorder("client")
        with socket.create_connection(("127.0.0.1",port),timeout=3) as sock:
            with tracing.profile_tracing(client,role="client",arm="retained"):
                with client.span("application_execute",owner="fixture",stage="identity",ordinal=2):
                    wire.send_packet(sock,{"fixture":1})
                    metadata,output=wire.recv_packet(sock)
        assert parent.poll(3)
        worker=parent.recv()
        assert "error" not in worker
        packet=dict(schema="h100-integrated-profile-trace/1",role="client",arm="retained",completed=True,
                    events=client.events,sources=client.sources,restoration=client.restoration)
        c=audit.trace_tree(packet,"client","retained")
        w=audit.trace_tree(worker,"worker","retained")
        app=next(row for row in c.values() if row["name"] == "application_execute")
        execute=next(row for row in w.values() if row["name"] == "baseline_execute_cpu_completed")
        result=audit.baseline_return(app,execute,c,w,256)
        assert result["response_socket_and_byte_custody"] is True
        assert torch.equal(output,torch.arange(64,dtype=torch.float32).reshape(1,4,16))
        assert output._base is None and metadata == {"status":"success"}
        process.join(3)
        assert process.exitcode == 0
    finally:
        if process.is_alive(): process.terminate();process.join(2)
        if process.is_alive(): process.kill();process.join(2)
        parent.close()
    assert not process.is_alive() and not torch.cuda.is_initialized()
