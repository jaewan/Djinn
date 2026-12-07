"""Bounded H2 native control using the notebook study's shared HF owner and V1 wire."""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
from threading import Lock
import uuid
from pathlib import Path

import torch

from djinn.core.choice_read import patch_handles
from djinn.core.model_execution_serializer import PROTOCOL_VERSION
from djinn.core.secure_serializer import SecureSerializer
from djinn.wire.response_framing import write_bounded_response
from djinn.wire.transport.protocol import MessageType
from factual_patch.native import Refused
from notebook_lab.native import LabOwner
from runners.hf import load_model


class H2Owner(LabOwner):
    def __init__(self, model, policy, kv_limit, activation_limit, device_prefix_limit):
        super().__init__(model, policy, kv_limit, activation_limit)
        self.device_prefix_limit = device_prefix_limit
        self.peak_device_prefix_bytes = 0
        self.read_order = None

    def _last(self, hidden):
        # The public EXECUTE_MODEL last-token result retains the sequence axis.
        return super()._last(hidden).unsqueeze(1)

    def make_prefix_room(self, ids):
        config = self.model.config
        head_width = config.hidden_size // config.num_attention_heads
        need = (2 * config.num_hidden_layers * config.num_key_value_heads * head_width *
                ids.shape[1] * self.model.lm_head.weight.element_size())
        if need > self.device_prefix_limit:
            raise Refused("RESOURCE_EXHAUSTED", "one prefix exceeds the device KV allowance")
        used = sum(t.nbytes for p in self.prefixes.values() if p.device
                   for pair in p.device for t in pair)
        for p in self.prefixes.values():
            if used + need <= self.device_prefix_limit:
                break
            if p.device:
                used -= sum(t.nbytes for pair in p.device for t in pair)
                self.park_prefix(p)
        self.peak_device_prefix_bytes = max(self.peak_device_prefix_bytes, used + need)

    def compute_prefix(self, ids):
        self.make_prefix_room(ids)
        return super().compute_prefix(ids)

    def kv(self, key):
        prefix = self.prefixes[key]
        if prefix.device is None and prefix.host is not None:
            self.make_prefix_room(prefix.ids)
        return super().kv(key)

    def directives(self, sid, items, ids):
        for d in items:
            if (d.get("session_id") == sid and d.get("expected_version", -1) >= 0
                    and d.get("state_id") not in self.handles[sid]):
                raise Refused("STATE_NOT_FOUND", "the requested clean capture is absent")
        return super().directives(sid, items, ids)

    @torch.inference_mode()
    def phase(self, request):
        # A phase permits movement. The native policy keeps recent prefixes on
        # device, and packs clean capture rows into its bounded pinned arena.
        sid = request["session_id"]
        if request.get("phase") == "IO_WAIT" and sid in self.sessions and request.get("epoch") == 1:
            self.sleeping.add(sid)
            for state in self.handles[sid].values():
                if state.row is not None and state.row.device.type == "cuda":
                    try:
                        state.row = self._save(self.act_pool, state.row, state.held)
                    except Refused:
                        self.work["activation_park_no_room"] += 1
            ticket = self.tickets.setdefault(sid, dict(session_id=sid, content_version=1,
                                                      park_id=uuid.uuid4().hex))
            return dict(status="ok", kv_placement={"ticket": ticket, "outcome": "native_phase_ack"})
        return super().phase(request)

    def execute(self, inputs, meta):
        result, metrics = super().execute(inputs, meta)
        if self.read_order is not None and metrics.get("activation_captures"):
            self.read_order.publish(meta["session_id"], meta["epoch"], metrics["activation_captures"])
        return result, dict(metrics, connection_reusable=True)

    def close(self, request):
        result = super().close(request)
        if self.read_order is not None:
            self.read_order.forget(request["session_id"])
        return result

    def report(self):
        result = dict(native=super().report(), peak_device_prefix_bytes=self.peak_device_prefix_bytes)
        if self.read_order is not None:
            result["ready_read_overtakes"] = self.read_order.gate.overtakes
        return result


class NativeReadOrder:
    """Schedule from completed native capture receipts. The owner verifies again at execution."""
    def __init__(self):
        from djinn.server.bounded_dispatch import BoundedDispatchLock
        self.gate = BoundedDispatchLock()
        self.lock = Lock()
        self.versions = {}

    def publish(self, sid, epoch, captures):
        with self.lock:
            versions = self.versions.setdefault((sid, epoch), {})
            versions.update((item["state_id"], item["version"]) for item in captures)

    def forget(self, sid):
        with self.lock:
            self.versions.pop((sid, 1), None)  # The native H2 contract accepts only epoch 1.

    def ready(self, op, body):
        if op != MessageType.EXECUTE_MODEL or len(body) < 9 or body[0] != PROTOCOL_VERSION:
            return False
        end = 9 + int.from_bytes(body[1:5], "big")
        if end > len(body):
            return False
        try:
            meta = json.loads(body[9:end])
            sid = meta["session_id"]
            handles = patch_handles(meta.get("activation_directives"), sid)
            if meta["fingerprint"] != "llama3-8b" or meta.get("kv_probe") is not True or not handles:
                return False
            with self.lock:
                known = self.versions.get((sid, meta.get("epoch")), {})
                return all(known.get(name) == version for name, version in handles.items())
        except (TypeError, KeyError, ValueError):
            return False

    async def dispatch(self, loop, executor, dispatch, op, body):
        from djinn.server.bounded_dispatch import dispatch_hint
        from djinn.server.completion_safe_launch import await_uninterruptibly
        kind = "ready_read" if self.gate.locked() and self.ready(op, body) else "ordinary"
        with dispatch_hint(kind):
            await self.gate.acquire()
        try:
            return await await_uninterruptibly(loop.run_in_executor(executor, dispatch, op, body))
        finally:
            self.gate.release()


async def serve(args, owner_type=H2Owner):
    torch.set_num_threads(2)
    model = load_model("llama3-8b", args.snapshot, device=args.device)
    owner = owner_type(model, args.policy, args.kv_host_bytes, args.capture_host_bytes, args.device_prefix_bytes)
    if args.ready_read_priority:
        owner.read_order = NativeReadOrder()
    loop = asyncio.get_running_loop()
    queue_limit = asyncio.Semaphore(64)

    def dispatch(op, body):
        if op == MessageType.GET_CAPABILITIES:
            return SecureSerializer.serialize_response(dict(status="success", study="native-retained-v1"))
        if op == MessageType.REGISTER_MODEL:
            req = SecureSerializer.deserialize_request(body)
            valid = (req.get("fingerprint") == "llama3-8b"
                     and Path(req.get("model_id", "")).resolve() == args.snapshot.resolve())
            return SecureSerializer.serialize_response(dict(status="success" if valid else "error"))
        return owner.dispatch_sync(op, body)

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="native-owner") as executor:
        async def handle(reader, writer):
            try:
                while True:
                    header = await asyncio.wait_for(reader.readexactly(9), 300)
                    op, size = header[0], int.from_bytes(header[1:], "big")
                    if size > 16 << 20:
                        break
                    async with queue_limit:
                        body = await asyncio.wait_for(reader.readexactly(size), 30)
                        if owner.read_order is None:
                            reply = await loop.run_in_executor(executor, dispatch, op, body)
                        else:
                            reply = await owner.read_order.dispatch(loop, executor, dispatch, op, body)
                        await write_bounded_response(writer, op, reply)
                    if op != MessageType.EXECUTE_MODEL:
                        break
            except (asyncio.IncompleteReadError, ConnectionError, TimeoutError):
                pass
            finally:
                writer.close()
                try:
                    await writer.wait_closed()
                except ConnectionError:
                    pass
        async with await asyncio.start_server(handle, "127.0.0.1", args.port) as server:
            print(f"ready pid={os.getpid()}", flush=True)
            await server.serve_forever()


def worker_arguments(parser):
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--kv-host-bytes", type=int, default=40 << 30)
    parser.add_argument("--capture-host-bytes", type=int, default=512 << 20)
    parser.add_argument("--device-prefix-bytes", type=int, default=6272 << 20)
    parser.add_argument("--ready-read-priority", action="store_true")
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--policy", choices=("compact", "recompute"), required=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    worker_arguments(parser)
    parser.add_argument("--layer-kv", action="store_true", help="borrow each resident or parked layer on demand")
    args = parser.parse_args()
    if args.layer_kv:
        from h2.native_layers import LayerOwner
        asyncio.run(serve(args, owner_type=LayerOwner))
    else:
        asyncio.run(serve(args))
