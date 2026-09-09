"""Shared subprocess harness for the ASPLOS M0 client-boundary oracles.

Each oracle runs its application body in a fresh interpreter so that the client
boundary can be enforced for real: ``djinn.server`` imports are refused by a
meta-path finder, every client-owned port is pinned inside the ASPLOS band, and
the worker side is a loopback double that speaks the production message-type
framing.  The pieces live here as source strings because the child process is
launched with ``python -c`` and cannot import test-local fixtures.

Compose a child program as ``CLIENT_HEAD + CLIENT_RUNTIME + body`` (or
``CLIENT_PRELUDE + body``, which is the same thing).  Insert
``FAKE_TRANSFORMERS`` between the two when the body needs an intercepted
Hugging Face loader without touching the network or a model cache; it must be
installed before ``import djinn`` so loader interception sees it.
"""

import os
import subprocess
import sys
import textwrap

# ASPLOS control/data band; 17000-17999 is reserved for the +2000 result offset.
ASPLOS_PORT_BAND_START = 15000
ASPLOS_PORT_BAND_STOP = 16000

# Blocks server imports and pins client-owned ports. Must precede any djinn
# import so the boundary is enforced from the very first module load.
CLIENT_HEAD = r'''
import asyncio
import os
import queue
import socket
import struct
import sys
import threading
import traceback
from importlib.abc import MetaPathFinder


attempted_server_imports = []

# Compose ALLOW_SERVER_IMPORTS ahead of this head to observe which server
# modules a path reaches for while still letting them load. That is how a
# silent local fallback becomes visible: on a pure client the fallback cannot
# even import, so the dangerous case only reproduces where the server package
# is installed.
try:
    BLOCK_SERVER_IMPORTS
except NameError:
    BLOCK_SERVER_IMPORTS = True


class ServerImportSentinel(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "djinn.server" or fullname.startswith("djinn.server."):
            attempted_server_imports.append(fullname)
            if BLOCK_SERVER_IMPORTS:
                raise ModuleNotFoundError(
                    "client boundary forbids importing " + fullname,
                    name=fullname,
                )
        return None


sys.meta_path.insert(0, ServerImportSentinel())

ASPLOS_BAND = range(15000, 16000)


def reserve_band_socket():
    """Bind and hold a socket in the ASPLOS band.

    Holding the bound socket avoids a check-then-bind race.  An exhausted band
    is a hard failure rather than a silent fallback to another port range.
    """
    for candidate in ASPLOS_BAND:
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            probe.bind(("127.0.0.1", candidate))
        except OSError:
            probe.close()
            continue
        return probe
    raise RuntimeError("no free port in the ASPLOS band 15000-15999")


# Client-owned ports stay in band so nothing falls back to the 5560-5600 scan.
_control_socket = reserve_band_socket()
_data_socket = reserve_band_socket()
client_control_port = _control_socket.getsockname()[1]
client_data_port = _data_socket.getsockname()[1]
os.environ["GENIE_CONTROL_PORT"] = str(client_control_port)
os.environ["GENIE_DATA_PORT"] = str(client_data_port)
_control_socket.close()
_data_socket.close()
'''

# Metadata-only Hugging Face stand-in. The original loader is fatal, so an
# accidental fall-through to real weight loading cannot pass silently.
FAKE_TRANSFORMERS = r'''
import importlib.machinery
import types

import torch


fake_transformers = types.ModuleType("transformers")
fake_transformers.__spec__ = importlib.machinery.ModuleSpec(
    "transformers", loader=None
)


class FakeAutoConfig:
    @classmethod
    def from_pretrained(cls, model_id, **kwargs):
        return {"model_id": model_id, "vocab_size": 32}


class FakeAutoModel(torch.nn.Module):
    local_loads = 0

    @classmethod
    def from_pretrained(cls, model_id, **kwargs):
        cls.local_loads += 1
        raise AssertionError("the original local loader must not run")


class FakeAutoModelForCausalLM(FakeAutoModel):
    local_loads = 0


fake_transformers.AutoConfig = FakeAutoConfig
fake_transformers.AutoModel = FakeAutoModel
fake_transformers.AutoModelForCausalLM = FakeAutoModelForCausalLM
sys.modules["transformers"] = fake_transformers
'''

# Imports djinn and defines the loopback worker double.
CLIENT_RUNTIME = r'''
import json

import torch

import djinn
import djinn.backend.runtime.initialization as init_module
from djinn.backend.runtime.initialization import shutdown as shutdown_runtime
from djinn.core.model_execution_serializer import ModelExecutionSerializer
from djinn.core.secure_serializer import SecureSerializer
from djinn.wire.transport.protocol import MessageType
from djinn.wire.transport.protocol import WIRE_PROTOCOL_MIN_VERSION, WIRE_PROTOCOL_VERSION


SENTINEL_GPU_COUNT = 7
SENTINEL_NODE_ID = "loopback-worker-double"

# The subgraph path uses a separately typed, non-overlapping reply family.
EXECUTE_SUBGRAPH_REQUEST = 0x03
SUBGRAPH_RESULT_REPLY = 0x80
SUBGRAPH_ERROR_REPLY = 0x81


class RawFrame:
    """Handler result written verbatim, for paths that frame their own reply."""

    def __init__(self, data):
        self.data = data


def subgraph_result_frame(tensor, profiling=b"{}"):
    """Build the reply the coordinator's subgraph reader expects."""
    from djinn.wire.serialization import serialize_tensor

    blob = serialize_tensor(tensor)
    return RawFrame(
        bytes([SUBGRAPH_RESULT_REPLY])
        + len(profiling).to_bytes(4, "big")
        + profiling
        + len(blob).to_bytes(4, "big")
        + blob
    )


def get_runtime_state():
    """Read runtime state passively.

    The public ``get_runtime_state()`` calls ``ensure_initialized()``, which
    both triggers initialization and now raises after a failed remote request.
    Observing through it would perturb the state under inspection, so read the
    module state directly.  Copy scalars out at each observation point: this is
    a mutable singleton, so a retained reference reads the wrong point in time.
    """
    return init_module._runtime_state


def server_modules_imported():
    return sorted(name for name in sys.modules if name.startswith("djinn.server"))


class WorkerDouble:
    """A loopback worker speaking the production message-type framing.

    Frame in both directions is ``[1 byte MessageType][8 byte big-endian
    length][payload]``, one request per connection, matching
    ``DjinnCoordinator._send_tcp_request``.  Handlers run on the listener
    thread; an assertion that fires there is recorded in ``handler_errors``
    rather than lost, and the client still receives a well-formed error so it
    cannot hang.
    """

    def __init__(self, listener_socket):
        self._socket = listener_socket
        self.port = listener_socket.getsockname()[1]
        self.address = "127.0.0.1:%d" % self.port
        self.observed_requests = []
        self.observed_request_types = []
        self.accepted_connections = []
        self.handler_errors = []
        self.handlers = {
            int(MessageType.WARMUP_GPU): self._default_warmup,
            int(MessageType.GET_CAPABILITIES): self._default_capabilities,
            int(MessageType.CACHE_QUERY): self._default_cache_query,
        }
        self._state = {}
        self._ready = queue.Queue()
        self._thread = threading.Thread(
            target=lambda: asyncio.run(self._serve()),
            name="loopback-worker-double",
            daemon=True,
        )

    def handle(self, message_type):
        """Decorator registering a handler for one message type."""

        def register(func):
            self.handlers[int(message_type)] = func
            return func

        return register

    def start(self):
        self._thread.start()
        kind, value = self._ready.get(timeout=60)
        assert kind == "ok", value

    def stop(self):
        loop = self._state.get("loop")
        if loop is not None:
            loop.call_soon_threadsafe(self._state["stop"].set)
        self._thread.join(timeout=30)

    def is_alive(self):
        return self._thread.is_alive()

    def observed_message_types(self):
        return [entry[0] for entry in self.observed_requests]

    def _default_cache_query(self, payload):
        # Plain JSON, not SecureSerializer: the cache-query path has its own
        # encoding. Report nothing cached so the client sends every tensor.
        query = json.loads(payload.decode("utf-8"))
        self.observed_request_types.append(query.get("type", "CACHE_QUERY"))
        return json.dumps({"cached_identifiers": []}).encode("utf-8")

    def _default_warmup(self, payload):
        request = SecureSerializer.deserialize_request(payload)
        self.observed_request_types.append(request.get("type"))
        return SecureSerializer.serialize_response(
            {"status": "success", "already_warmed": False}
        )

    def _default_capabilities(self, payload):
        request = SecureSerializer.deserialize_request(payload)
        self.observed_request_types.append(request.get("type"))
        return SecureSerializer.serialize_response(
            {
                "status": "success",
                "gpu_count": SENTINEL_GPU_COUNT,
                "gpus": [],
                "networks": [],
                "total_memory_gb": 0,
                "supported_transports": ["tcp"],
                "hostname": SENTINEL_NODE_ID,
                "node_id": SENTINEL_NODE_ID,
                "protocol_min_version": WIRE_PROTOCOL_MIN_VERSION,
                "protocol_max_version": WIRE_PROTOCOL_VERSION,
                "protocol_version": WIRE_PROTOCOL_VERSION,
            }
        )

    async def _serve(self):
        self._state["loop"] = asyncio.get_running_loop()
        self._state["stop"] = asyncio.Event()
        server = await asyncio.start_server(self._handle, sock=self._socket)
        self._ready.put(("ok", self.port))
        async with server:
            await self._state["stop"].wait()

    async def _handle(self, reader, writer):
        self.accepted_connections.append(writer.get_extra_info("peername"))
        try:
            header = await reader.readexactly(9)
        except asyncio.IncompleteReadError:
            writer.close()
            return
        message_type = header[0]
        (length,) = struct.unpack(">Q", header[1:])
        payload = await reader.readexactly(length)

        handler = self.handlers.get(message_type)
        if handler is None:
            self.handler_errors.append(
                "no handler for message type 0x%02x" % message_type
            )
            encoded = SecureSerializer.serialize_response(
                {
                    "status": "error",
                    "message": "worker double received an unexpected message type",
                }
            )
        else:
            try:
                encoded = handler(payload)
            except BaseException as exc:
                self.handler_errors.append(traceback.format_exc())
                encoded = SecureSerializer.serialize_response(
                    {"status": "error", "message": "worker double handler failed: %s" % exc}
                )

        self.observed_requests.append((message_type, len(payload)))
        if isinstance(encoded, RawFrame):
            writer.write(encoded.data)
        else:
            writer.write(struct.pack("B", message_type))
            writer.write(struct.pack(">Q", len(encoded)))
            writer.write(encoded)
        await writer.drain()
        writer.close()
        try:
            await writer.wait_closed()
        except (ConnectionResetError, BrokenPipeError):
            pass
'''

# Records attempted djinn.server imports without refusing them.
ALLOW_SERVER_IMPORTS = "BLOCK_SERVER_IMPORTS = False\n"

CLIENT_PRELUDE = CLIENT_HEAD + CLIENT_RUNTIME
CLIENT_PRELUDE_WITH_TRANSFORMERS = CLIENT_HEAD + FAKE_TRANSFORMERS + CLIENT_RUNTIME
CLIENT_PRELUDE_SERVER_VISIBLE = ALLOW_SERVER_IMPORTS + CLIENT_HEAD + CLIENT_RUNTIME


def run_client_subprocess(code: str, timeout: int = 180):
    """Run a composed client program with CUDA hidden."""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )
