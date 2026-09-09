"""Small CPU stream/proxy controls; no GPU or throughput measurements."""
import asyncio
import gc
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import torch

from djinn.core.model_execution_serializer import ModelExecutionSerializer as Codec
from djinn.server.hybrid_executor import HybridExecutor
from djinn.server.server import DjinnServer
from djinn.wire import traffic_accounting
from OSDI_Evaluation.resubmission_replay.response_attribution.tracing import Recorder, component_tracing
from OSDI_Evaluation.resubmission_replay.response_attribution.service_tracing import (
    ReaderProxy, WriterProxy, service_tracing)


class Writer:
    def __init__(self):
        self.inputs, self.size, self.closed, self.calls = [], 0, False, []
        self.transport = SimpleNamespace(get_write_buffer_size=lambda: self.size)

    def get_extra_info(self, name, default=None):
        return {"sockname": ("127.0.0.1", 123), "peername": ("127.0.0.1", 456)}.get(name, default)

    def write(self, value):
        self.inputs.append(value)
        self.size += len(value)
        return "write-result"

    async def drain(self):
        self.calls.append("drain")
        self.size = 0
        return "drain-result"

    def close(self):
        self.closed = True
        return "close-result"

    async def wait_closed(self):
        self.calls.append("wait_closed")
        return "wait-result"

    def is_closing(self):
        return self.closed


class ProxyTests(unittest.TestCase):
    def test_writer_preserves_objects_results_and_metadata(self):
        raw, recorder = Writer(), Recorder("client")
        proxy = WriterProxy(raw, recorder, "client", {"connection": 1})
        payload = bytearray(b"1234")
        self.assertEqual(proxy.write(payload), "write-result")
        self.assertIs(raw.inputs[0], payload)
        self.assertIs(proxy.transport, raw.transport)
        self.assertEqual(asyncio.run(proxy.drain()), "drain-result")
        self.assertEqual(proxy.close(), "close-result")
        self.assertEqual(asyncio.run(proxy.wait_closed()), "wait-result")
        self.assertTrue(proxy.is_closing())
        self.assertEqual([r["name"] for r in recorder.events],
                         ["client_write", "client_drain", "client_close", "client_wait_closed"])
        self.assertEqual(recorder.events[0]["bytes"], 4)
        self.assertEqual(recorder.events[0]["write_buffer_before"], 0)
        self.assertEqual(recorder.events[0]["write_buffer_after"], 4)
        self.assertEqual(recorder.events[1]["write_buffer_after"], 0)

    def test_reader_preserves_return_and_exception_identity(self):
        payload, error = b"original", asyncio.IncompleteReadError(b"xx", 4)
        class Reader:
            marker = "delegated"
            async def readexactly(self, count):
                if count == 4: raise error
                return payload
        recorder = Recorder("client")
        proxy = ReaderProxy(Reader(), recorder, "client", {"connection": 1})
        self.assertIs(asyncio.run(proxy.readexactly(8)), payload)
        self.assertEqual(proxy.marker, "delegated")
        try: asyncio.run(proxy.readexactly(4))
        except asyncio.IncompleteReadError as observed: self.assertIs(observed, error)
        self.assertEqual(recorder.events[0]["bytes"], 8)
        self.assertEqual(recorder.events[1]["requested_bytes"], 4)
        self.assertIn("error", recorder.events[1])

    def test_unknown_socket_buffer_not_zero_and_original_failure_preserved(self):
        error = BrokenPipeError("original")
        class FailedWriter:
            def write(self, data): raise error
        recorder = Recorder("worker")
        proxy = WriterProxy(FailedWriter(), recorder, "worker", {"connection": 1})
        try: proxy.write(b"payload")
        except BrokenPipeError as observed: self.assertIs(observed, error)
        self.assertIsNone(recorder.events[0]["write_buffer_before"])
        self.assertIsNone(recorder.events[0]["write_buffer_after"])
        self.assertIn("error", recorder.events[0])

    def test_proxy_retains_no_payload(self):
        class Sink(Writer):
            def write(self, value): return None
        value = memoryview(bytearray(4))
        reference = weakref.ref(value)
        recorder = Recorder("client")
        proxy = WriterProxy(Sink(), recorder, "client", {"connection": 1})
        proxy.write(value)
        del value
        gc.collect()
        self.assertIsNone(reference())
        json.dumps(recorder.events, allow_nan=False)


class InstallationTests(unittest.TestCase):
    def test_client_delegates_arguments_and_restores(self):
        writer, reader, calls = Writer(), object(), []
        async def original(*args, **kwargs):
            calls.append((args, kwargs))
            return reader, writer
        with patch.object(asyncio, "open_connection", original):
            recorder = Recorder("client")
            with service_tracing(recorder, "client"):
                observed_reader, observed_writer = asyncio.run(asyncio.open_connection("localhost", 7, limit=4096))
                self.assertIs(observed_reader._reader, reader)
                self.assertIs(observed_writer._writer, writer)
            self.assertIs(asyncio.open_connection, original)
        self.assertEqual(calls, [(("localhost", 7), {"limit": 4096})])
        self.assertEqual(observed_writer._fields["peer_port"], 456)
        self.assertEqual(len(recorder.restoration), 1)
        self.assertTrue(recorder.restoration[0]["exact_original_restored"])
        self.assertTrue(any(r.get("instrumentation") == "source_only" for r in recorder.sources))

    def test_failed_connect_preserves_exception_and_restores(self):
        error = ConnectionRefusedError("original")
        async def original(*args, **kwargs): raise error
        with patch.object(asyncio, "open_connection", original):
            recorder = Recorder("client")
            try:
                with service_tracing(recorder): asyncio.run(asyncio.open_connection("localhost", 7))
            except ConnectionRefusedError as observed: self.assertIs(observed, error)
            self.assertIs(asyncio.open_connection, original)
        self.assertIn("error", recorder.events[0])

    def test_worker_originals_and_settled_return_boundary(self):
        output, visited = object(), []
        async def execute(instance, *args, **kwargs):
            visited.append("entered")
            await asyncio.sleep(0)
            visited.append("settled")
            return output
        async def message(instance, reader, writer, msg_type, addr):
            self.assertIsInstance(writer, WriterProxy)
            writer.write(b"frame")
            await writer.drain()
            return await HybridExecutor.execute_with_lazy_outputs(instance, None, {}, session_id="owner")
        with patch.object(HybridExecutor, "execute_with_lazy_outputs", execute), \
             patch.object(DjinnServer, "_handle_message_type_protocol", message):
            recorder = Recorder("worker")
            with service_tracing(recorder, "worker"):
                result = asyncio.run(DjinnServer._handle_message_type_protocol(object(), object(), Writer(), 6, ("host", 9)))
            self.assertIs(HybridExecutor.execute_with_lazy_outputs, execute)
            self.assertIs(DjinnServer._handle_message_type_protocol, message)
        self.assertIs(result, output)
        self.assertEqual(visited, ["entered", "settled"])
        done = next(r for r in recorder.events if r["name"] == "executor_cpu_completed")
        self.assertEqual(done["owner"], "owner")
        self.assertTrue(done["original_return_completed"])
        self.assertEqual(len(recorder.restoration), 2)

    def test_nested_role_foreign_patch_and_active_context_refuse(self):
        before, recorder = asyncio.open_connection, Recorder("client")
        with service_tracing(recorder):
            with self.assertRaisesRegex(RuntimeError, "already installed"):
                with service_tracing(Recorder("second")): pass
        with self.assertRaisesRegex(RuntimeError, "state changed"):
            with service_tracing(Recorder("client")):
                asyncio.open_connection = lambda: None
        self.assertIs(asyncio.open_connection, before)
        with recorder.span("active"):
            with self.assertRaisesRegex(RuntimeError, "quiescent"):
                with service_tracing(recorder): pass

    def test_small_real_loopback_with_component_composition(self):
        tensor = torch.arange(128, dtype=torch.float32).reshape(1, 16, 8)
        expected = Codec.serialize_execute_response(tensor, {"session_id": "owner"})
        client, worker = Recorder("client"), Recorder("worker")
        async def exchange():
            finished = asyncio.get_running_loop().create_future()
            async def server(reader, writer):
                proxy = WriterProxy(writer, worker, "worker", {"connection": 1})
                try:
                    request = await reader.readexactly(1)
                    self.assertEqual(request, b"q")
                    proxy.write(len(expected).to_bytes(8, "big"))
                    proxy.write(expected)
                    await proxy.drain()
                finally:
                    proxy.close()
                    await proxy.wait_closed()
                    finished.set_result(True)
            listener = await asyncio.start_server(server, "127.0.0.1", 0)
            try:
                port = listener.sockets[0].getsockname()[1]
                with component_tracing(client), service_tracing(client):
                    with client.span("request", owner="owner"):
                        reader, writer = await asyncio.open_connection("127.0.0.1", port)
                        writer.write(b"q")
                        await writer.drain()
                        size = int.from_bytes(await reader.readexactly(8), "big")
                        payload = await reader.readexactly(size)
                        traffic_accounting.frame_payload_sha256(payload)
                        writer.close()
                        await writer.wait_closed()
                        decoded, metrics, _, _ = Codec.deserialize_execute_response(payload)
                await finished
                return payload, decoded, metrics
            finally:
                listener.close()
                await listener.wait_closed()
        payload, decoded, metrics = asyncio.run(exchange())
        self.assertEqual(payload, expected)
        self.assertTrue(torch.equal(decoded, tensor))
        self.assertEqual(metrics["session_id"], "owner")
        reads = [r for r in client.events if r["name"] == "client_readexactly"]
        self.assertEqual([r["bytes"] for r in reads], [8, len(expected)])
        self.assertTrue(all(r["local_port"] > 0 and r["peer_port"] > 0 for r in reads))
        self.assertEqual(len(client.restoration), 6)
        self.assertTrue(all(r["exact_original_restored"] for r in client.restoration))


if __name__ == "__main__":
    unittest.main()
