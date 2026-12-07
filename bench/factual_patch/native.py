"""One shared HF owner for the immutable-handle, recompute and finite-answer controls.

The benchmark client selects the next operation from its previous reply. All
owners speak the same one-request-per-connection Djinn protocol on loopback.
One event loop synchronously runs each forward, so hooks from different
requests cannot overlap. Only immutable prefixes are shared between sessions.
"""
import argparse
import asyncio
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import time

import torch
from transformers import DynamicCache

from djinn.core.model_execution_serializer import ModelExecutionSerializer as Codec
from djinn.core.secure_serializer import SecureSerializer
from djinn.wire.response_framing import write_bounded_response
from djinn.wire.transport.protocol import MessageType

from factual_patch.manifest import COARSE
from runners.hf import load_model
from runners.ndif_style.runner import PrefixCache, _kv_bytes

MIB = 1 << 20
GIB = 1 << 30


class Refused(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class DonorCaptured(Exception):
    """The deepest requested donor block has returned, including its residual."""


@dataclass
class Session:
    epoch: int
    prefix_key: str
    handles: dict = field(default_factory=dict)
    table: dict = field(default_factory=dict)
    held_bytes: int = 0


def nbytes(tensor):
    return tensor.numel() * tensor.element_size()


def tokens(inputs, key):
    ids = inputs.get(key)
    if not isinstance(ids, torch.Tensor) or ids.dtype != torch.long or ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] == 0:
        raise Refused("INVALID_REQUEST", f"{key} must be one nonempty int64 sequence")
    return ids


def coordinates(site, pos, layers, ids):
    if type(site) is not int or not 0 <= site < layers or type(pos) is not int or not 0 <= pos < ids.shape[1]:
        raise Refused("INVALID_REQUEST", "layer or token position is out of range")


class NativeOwner:
    def __init__(self, model, arm, *, coarse=COARSE, host_limit=512*MIB,
                 cache_limit=6272*MIB, prefix_host_limit=16*GIB):
        if arm not in {"immutable", "recompute", "table"}:
            raise ValueError(f"unknown factual control {arm!r}")
        self.model, self.arm, self.coarse = model.eval(), arm, tuple(coarse)
        self.device = next(model.parameters()).device
        self.cache = PrefixCache("host", cache_limit, str(self.device), host_capacity=prefix_host_limit)
        self.host_limit, self.prefix_host_limit = host_limit, prefix_host_limit
        self.sessions = {}
        self.prefixes = {}  # content digest -> (CPU token IDs, CPU prefix last logits)
        self.held_bytes = 0
        self.traffic = Counter(native_d2h_bytes=0, native_h2d_bytes=0)
        self.work = Counter()

    def transfer(self, tensor, device):
        target = torch.device(device)
        if target.type != tensor.device.type:
            direction = "native_d2h_bytes" if target.type == "cpu" else "native_h2d_bytes"
            self.traffic[direction] += nbytes(tensor)
        return tensor.to(target)

    def _last(self, hidden):
        logits = self.model.lm_head(hidden[:, -1:])[:, -1].float().contiguous()
        return self.transfer(logits, "cpu")

    def _kv(self, key, ids):
        """Cache one prefix image per content key and remember its prefill answer."""
        prefix = self.prefixes.get(key)
        metadata_bytes = sum(nbytes(data) + nbytes(answer) for data, answer in self.prefixes.values())
        if prefix is None:
            metadata_bytes += nbytes(ids) + self.model.config.vocab_size * 4
        if metadata_bytes + self.cache._host_used() > self.prefix_host_limit:
            raise Refused("RESOURCE_EXHAUSTED", "host prefix metadata does not fit")
        self.cache.host_capacity = self.prefix_host_limit - metadata_bytes

        def compute():
            self.work["prefix_forwards"] += 1
            x = self.transfer(ids, self.device)
            result = self.model.model(input_ids=x, use_cache=True)
            if key not in self.prefixes:
                self.prefixes[key] = (ids.detach().clone(), self._last(result.last_hidden_state))
            kv = result.past_key_values
            return tuple(kv.to_legacy_cache() if hasattr(kv, "to_legacy_cache") else kv)

        restore = key not in self.cache.gpu and key in self.cache.host
        before = self.cache._host_used()
        kv = self.cache.get(key, compute)
        if self.device.type == "cuda":
            self.traffic["native_d2h_bytes"] += self.cache._host_used() - before
            if restore:
                self.traffic["native_h2d_bytes"] += _kv_bytes(kv)
        return kv

    def _suffix_cache(self, kv, ids):
        return DynamicCache.from_legacy_cache(kv)

    def _forward(self, kv, ids, capture=None, patch=None, early_stop=False):
        """Each call owns a disposable append cache; its shared prefix is never advanced."""
        rows = {}
        capture = capture or {}
        last = max(capture, default=-1)
        def capture_hook(layer, pos):
            def hook(_module, _args, output):
                hidden = output[0] if isinstance(output, tuple) else output
                index = slice(pos, pos+1) if isinstance(pos, int) else pos
                rows[layer] = hidden[:, index].clone()
                if early_stop and layer == last:
                    raise DonorCaptured()
            return hook

        def patch_hook(_module, _args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            replaced = hidden.clone()
            pos = patch[1]
            index = slice(pos, pos+1) if isinstance(pos, int) else pos
            replaced[:, index] = patch[2]
            return (replaced, *output[1:]) if isinstance(output, tuple) else replaced

        self.work["suffix_forwards"] += 1
        cache = self._suffix_cache(kv, ids)
        with ExitStack() as hooks:
            for layer, pos in capture.items():
                handle = self.model.model.layers[layer].register_forward_hook(capture_hook(layer, pos))
                hooks.callback(handle.remove)
            if patch is not None:
                handle = self.model.model.layers[patch[0]].register_forward_hook(patch_hook)
                hooks.callback(handle.remove)
            try:
                hidden = self.model.model(input_ids=self.transfer(ids, self.device),
                        past_key_values=cache, use_cache=True).last_hidden_state
            except DonorCaptured:
                self.work["donor_blocks"] += last + 1
                return None, rows
        return self._last(hidden), rows

    def _reserve(self, size):
        if self.held_bytes + size > self.host_limit:
            raise Refused("RESOURCE_EXHAUSTED", "native host answer/activation bound exceeded")

    def _directives(self, sid, meta, group, ids):
        directives = (meta.get("activation_directives") or {}).get(group, [])
        if not directives:
            raise Refused("INVALID_REQUEST", f"missing {group} directives")
        parsed = []
        for item in directives:
            module = item.get("module", "")
            prefix = "model.layers."
            layer = int(module[len(prefix):]) if module.startswith(prefix) and module[len(prefix):].isdigit() else -1
            positions = item.get("positions")
            if (item.get("session_id") != sid or not isinstance(item.get("state_id"), str)
                    or not isinstance(positions, list) or len(positions) != 1):
                raise Refused("INVALID_REQUEST", "expected a single-position owned activation directive")
            coordinates(layer, positions[0], len(self.model.model.layers), ids)
            parsed.append((item["state_id"], layer, positions[0]))
        return parsed

    def _bank(self, sid, session, meta, ids):
        requests = self._directives(sid, meta, "capture", ids)
        names = {name for name, _, _ in requests}
        if names & session.handles.keys():
            raise Refused("HANDLE_EXISTS", "immutable capture already exists")
        capture = {site: pos for _, site, pos in requests}
        if len(names) != len(requests) or len(capture) != len(requests):
            raise Refused("INVALID_REQUEST", "capture bank requires distinct names and layers")
        size = len(capture) * self.model.config.hidden_size * self.model.lm_head.weight.element_size()
        self._reserve(size)
        kv = self._kv(session.prefix_key, self.prefixes[session.prefix_key][0])
        answer, rows = self._forward(kv, ids, capture=capture)
        block = self.transfer(torch.stack([rows[site] for _, site, _ in requests]), "cpu")
        staged = {name: block[i] for i, (name, _, _) in enumerate(requests)}
        size = nbytes(block)
        self._reserve(size)
        session.handles.update(staged)
        self.held_bytes += size
        session.held_bytes += size
        return answer, {"activation_captures": [
            dict(state_id=name, session_id=sid, version=0, nbytes=nbytes(tensor)) for name, tensor in staged.items()]}

    def _compile(self, kv, session, recipient, inputs, pos):
        if session.table:
            raise Refused("HANDLE_EXISTS", "finite answer table was already installed")
        start = time.monotonic()
        layers = len(self.model.model.layers)
        menus = [("donor_ids", sorted({site + offset for site in self.coarse for offset in (-1, 0, 1)})),
                 ("alternate_ids", list(self.coarse))]
        count = sum(len(sites) for _, sites in menus)
        self._reserve(count * self.model.config.vocab_size * 4)
        target = tuple(recipient[0].tolist())
        staged = {}
        for key, sites in menus:
            ids = tokens(inputs, key)
            source = tuple(ids[0].tolist())
            for site in sites:
                coordinates(site, pos, layers, recipient)
                coordinates(site, pos, layers, ids)
            _, rows = self._forward(kv, ids, capture={site: pos for site in sites}, early_stop=True)
            for site in sites:
                vec, _ = self._forward(kv, recipient, patch=(site, pos, rows[site]))
                staged[source, target, pos, site] = vec
        size = sum(nbytes(tensor) for tensor in staged.values())
        self._reserve(size)
        session.table.update(staged)
        session.held_bytes += size
        self.held_bytes += size
        return None, dict(table_setup_s=time.monotonic()-start, table_bytes=size, table_entries=len(staged))

    @torch.inference_mode()
    def execute(self, inputs, meta):
        sid, epoch = meta.get("session_id"), meta.get("epoch")
        if not isinstance(sid, str) or not sid or type(epoch) is not int or epoch < 0:
            raise Refused("INVALID_REQUEST", "a session ID and epoch are required")
        ids = tokens(inputs, "input_ids")
        session = self.sessions.get(sid)
        if session is not None and session.epoch != epoch:
            raise Refused("STALE_EPOCH", "session epoch differs")
        if not meta.get("kv_probe"):
            key = hashlib.sha256(ids.contiguous().numpy().tobytes()).hexdigest()
            if session is not None and session.prefix_key != key:
                raise Refused("PREFIX_CONFLICT", "this immutable prefix belongs to an existing session")
            self._kv(key, ids)
            self.sessions.setdefault(sid, Session(epoch, key))
            return self.prefixes[key][1], {"kv_version": 1, "prefix_key": key}

        if session is None:
            raise Refused("UNKNOWN_SESSION", "prefix prefill required")
        opts = meta.get("stage_options") or {}
        op = opts.get("factual_op", "plain")
        pos, site = opts.get("position"), opts.get("site")
        if self.arm == "table" and op == "patch":
            key = (tuple(tokens(inputs, "donor_ids")[0].tolist()), tuple(ids[0].tolist()), pos, site)
            if key not in session.table:
                raise Refused("TABLE_MISS", "requested site, source or target was not compiled")
            return session.table[key], {"table_hit": True}

        if self.arm == "immutable" and op in ("bank", "replace"):
            return self._bank(sid, session, meta, ids)
        kv = self._kv(session.prefix_key, self.prefixes[session.prefix_key][0])
        if op == "plain":
            answer, _ = self._forward(kv, ids)
            return answer, {}
        if self.arm == "immutable":
            if op == "patch":
                patches = self._directives(sid, meta, "patch", ids)
                if len(patches) != 1:
                    raise Refused("INVALID_REQUEST", "exactly one patch site is required")
                name, site, pos = patches[0]
                if name not in session.handles:
                    raise Refused("HANDLE_NOT_FOUND", "immutable activation does not exist")
                source = self.transfer(session.handles[name], self.device)
                answer, _ = self._forward(kv, ids, patch=(site, pos, source))
                return answer, dict(observed_version=0)
        if self.arm == "recompute" and op == "patch":
            donor = tokens(inputs, "donor_ids")
            coordinates(site, pos, len(self.model.model.layers), ids)
            coordinates(site, pos, len(self.model.model.layers), donor)
            _, rows = self._forward(kv, donor, capture={site: pos}, early_stop=True)
            answer, _ = self._forward(kv, ids, patch=(site, pos, rows[site]))
            return answer, dict(donor_blocks=site+1)
        if self.arm == "table" and op == "compile":
            return self._compile(kv, session, ids, inputs, pos)
        raise Refused("INVALID_REQUEST", f"{op!r} unsupported for arm {self.arm}")

    def phase(self, request):
        sid = request.get("session_id")
        session = self.sessions.get(sid)
        if session is None or session.epoch != request.get("epoch"):
            raise Refused("STALE_EPOCH", "phase requires a current session")
        if request.get("phase") not in ("IO_WAIT", "COMPUTE"):
            raise Refused("INVALID_REQUEST", "unknown phase")
        key, handle = session.prefix_key, request.get("observe_capture")
        if key in self.cache.gpu:
            tier = "resident"
        elif key in self.cache.host:
            tier = "swapped"
        else:
            tier = "absent"
        entry = session.handles.get(handle)
        return dict(status="ok", phase=request["phase"], kv_residency=tier, kv_bytes=0,
                    kv_action="shared_prefix", kv_placement=None, observed_kv_version=1,
                    prefix_owners=sum(s.prefix_key == key for s in self.sessions.values()),
                    observed_capture=None if entry is None else dict(name=handle, version=0,
                                       residency="host", nbytes=nbytes(entry)),
                    persistent_state=dict(moved_states=0, moved_bytes=0, failed_states=0))

    def report(self):
        return dict(status="success", arm=self.arm, sessions=len(self.sessions), unique_prefixes=len(self.prefixes),
                    native_forwards=dict(self.work), prefix_cache=dict(self.cache.stats),
                    cached_kv_bytes=self.cache._used(), host_kv_bytes=self.cache._host_used(),
                    host_capture_answer_bytes=self.held_bytes, host_limit_bytes=self.host_limit, **self.traffic)

    def close(self, request):
        sid = request.get("session_id")
        session = self.sessions.get(sid)
        if session is None or session.epoch != request.get("epoch"):
            raise Refused("STALE_EPOCH", "close requires a current session")
        del self.sessions[sid]
        self.held_bytes -= session.held_bytes
        key = session.prefix_key
        if not any(s.prefix_key == key for s in self.sessions.values()):
            self.prefixes.pop(key)
            self.cache.gpu.pop(key, None)
            self.cache.host.pop(key, None)
        return dict(status="success")

    def dispatch_sync(self, opcode, body):
        before = self.traffic.copy()
        if opcode == MessageType.EXECUTE_MODEL:
            forwards_before = self.work["suffix_forwards"]
            try:
                model_id, inputs, _, meta = Codec.deserialize_execute_request(body)
                if model_id != "llama3-8b":
                    raise Refused("MODEL_NOT_FOUND", model_id)
                value, metrics = self.execute(inputs, meta)
                status, message = "success", None
            except Refused as exc:
                value, metrics, status, message = None, {"error_code": exc.code}, "error", str(exc)
            except (ValueError, TypeError, KeyError, RuntimeError) as exc:
                value, metrics, status, message = None, {"error_code": "NATIVE_EXECUTION_FAILED"}, "error", repr(exc)
            metrics.update({key: self.traffic[key]-count for key, count in before.items()})
            metrics["native_suffix_forwards"] = self.work["suffix_forwards"] - forwards_before
            reply = Codec.serialize_execute_response_segments(value, metrics, status, message)
        else:
            request = SecureSerializer.deserialize_request(body)
            try:
                if opcode == MessageType.SIGNAL_PHASE:
                    value = self.phase(request)
                elif opcode == MessageType.CLOSE_SESSION:
                    value = self.close(request)
                elif opcode == MessageType.RESOURCE_REPORT:
                    value = self.report()
                else:
                    raise Refused("UNSUPPORTED", "unsupported factual-owner opcode")
                if opcode == MessageType.SIGNAL_PHASE:
                    value.update({key: self.traffic[key]-count for key, count in before.items()})
            except Refused as exc:
                value = dict(status="error", code=exc.code, message=str(exc))
            reply = SecureSerializer.serialize_response(value)
        return reply

    async def dispatch(self, opcode, body):
        return self.dispatch_sync(opcode, body)

    async def handle(self, reader, writer):
        try:
            opcode = (await reader.readexactly(1))[0]
            length = int.from_bytes(await reader.readexactly(8), "big")
            if length > 64 * MIB:
                return
            body = await reader.readexactly(length)
            reply = await self.dispatch(opcode,body)
            await write_bounded_response(writer, opcode, reply)
        except (asyncio.IncompleteReadError, ConnectionError, TimeoutError):
            pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except ConnectionError:
                pass


async def serve(args):
    torch.set_num_threads(2)
    owner = NativeOwner(load_model("llama3-8b", str(args.snapshot)), args.arm)
    server = await asyncio.start_server(owner.handle, "127.0.0.1", args.port)
    async with server:
        print("ready", flush=True)
        await server.serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--arm", choices=("immutable", "recompute", "table"), required=True)
    asyncio.run(serve(ap.parse_args()))
