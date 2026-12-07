"""Shared-weight native worker on the same tensor wire as Djinn."""

import argparse
import asyncio
from collections import OrderedDict, Counter
from dataclasses import dataclass, field
import hashlib
import uuid

import torch

from factual_patch.native import NativeOwner, Refused, nbytes, tokens
from notebook_lab.design import POLICIES
from runners.hf import load_model


class Arena:
    """First-fit pinned byte store. Retained copies and alignment both consume the quota."""

    def __init__(self, capacity, cuda):
        self.buf = torch.empty(capacity, dtype=torch.uint8, pin_memory=cuda)
        self.free = [(0, capacity)]
        self.blocks = {}
        self.peak = 0

    def put(self, value):
        size = (nbytes(value) + 63) // 64 * 64
        for i, (start, length) in enumerate(self.free):
            if length < size:
                continue
            view = self.buf[start : start + nbytes(value)].view(value.dtype).view(value.shape)
            view.copy_(value)
            self.free[i : i + 1] = [(start + size, length - size)] if length > size else []
            self.blocks[start] = size
            self.peak = max(self.peak, self.used)
            return start, view
        raise Refused("RESOURCE_EXHAUSTED", "bounded host tier is full")

    @property
    def used(self):
        return sum(self.blocks.values())

    def release(self, start):
        self.free.append((start, self.blocks.pop(start)))
        result = []
        for pos, size in sorted(self.free):
            if result and sum(result[-1]) == pos:
                result[-1] = (result[-1][0], result[-1][1] + size)
            else:
                result.append((pos, size))
        self.free = result


@dataclass
class State:
    version: int
    layer: int
    positions: tuple
    size: int
    row: object = None
    donor: object = None
    menu: object = None
    menu_used: bool = False
    held: list = field(default_factory=list)


@dataclass
class Prefix:
    ids: object
    answer: object
    refs: set
    metadata: list
    device: object
    host: object = None
    host_blocks: list = field(default_factory=list)


class LabOwner(NativeOwner):
    def __init__(self, model, policy, kv_limit, act_limit, keep=False):
        self.model, self.device = model.eval(), next(model.parameters()).device
        self.arm = self.policy = policy
        self.keep = keep
        self.kv_pool = Arena(kv_limit, self.device.type == "cuda")
        self.act_pool = Arena(act_limit, self.device.type == "cuda")
        self.sessions, self.handles, self.tickets, self.sleeping = {}, {}, {}, set()
        self.clean_answers = {}
        self.prefixes = OrderedDict()
        self.work = Counter()
        self.traffic = Counter(native_d2h_bytes=0, native_h2d_bytes=0)
        self.weights = sum(nbytes(p) for p in model.parameters())

    def _save(self, arena, tensor, blocks):
        start, saved = arena.put(tensor)
        blocks.append(start)
        if tensor.device.type != "cpu":
            self.traffic["native_d2h_bytes"] += nbytes(tensor)
        return saved

    def park_prefix(self, p):
        if p.device is None:
            return
        if p.host is None and not self.keep:
            try:
                p.host = tuple(
                    tuple(self._save(self.kv_pool, t, p.host_blocks) for t in pair) for pair in p.device
                )
            except Refused:
                for pos in p.host_blocks:
                    self.kv_pool.release(pos)
                p.host_blocks.clear()
                self.work["prefix_offload_dropped"] += 1
        p.device = None
        self.work["prefix_evictions"] += 1

    def room(self, key):
        if self.keep:
            return False
        for k, p in self.prefixes.items():
            if k != key and p.device is not None:
                self.park_prefix(p)
                return True
        return False

    def compute_prefix(self, ids):
        self.work["prefix_forwards"] += 1
        r = self.model.model(input_ids=self.transfer(ids, self.device), use_cache=True)
        return tuple(r.past_key_values), self._last(r.last_hidden_state)

    def kv(self, key):
        p = self.prefixes[key]
        self.prefixes.move_to_end(key)
        if p.device is None:
            if p.host is None:
                p.device, _ = self.compute_prefix(p.ids)
            else:
                p.device = tuple(tuple(self.transfer(t, self.device) for t in pair) for pair in p.host)
                self.work["prefix_restores"] += 1
        return p.device

    def open(self, sid, ids):
        key = hashlib.sha256(ids.contiguous().numpy().tobytes()).hexdigest()
        if sid in self.sessions and self.sessions[sid] != key:
            raise Refused("PREFIX_CONFLICT", "attempt to change an open prefix")
        if key not in self.prefixes:
            kv, ans = self.compute_prefix(ids)
            blocks = []
            try:
                saved_ids = self._save(self.kv_pool, ids, blocks)
                saved_ans = self._save(self.kv_pool, ans, blocks)
            except BaseException:
                for pos in blocks:
                    self.kv_pool.release(pos)
                raise
            self.prefixes[key] = Prefix(saved_ids, saved_ans, set(), blocks, kv)
        else:
            self.work["content_hits"] += 1
        self.prefixes[key].refs.add(sid)
        self.sessions[sid] = key
        self.handles.setdefault(sid, {})
        return self.prefixes[key].answer, dict(kv_version=1)

    def directives(self, sid, items, ids):
        result = {}
        for d in items:
            name = d["state_id"]
            layer = int(d["module"].removeprefix("model.layers."))
            pos = d["positions"]
            if (
                name in result
                or d["session_id"] != sid
                or not name
                or d["module"] != f"model.layers.{layer}"
                or not 0 <= layer < len(self.model.model.layers)
                or not pos
                or len(set(pos)) != len(pos)
                or any(type(i) is not int or not 0 <= i < ids.shape[1] for i in pos)
            ):
                raise Refused("INVALID_REQUEST", "invalid activation declaration")
            old = self.handles[sid].get(name)
            if d["expected_version"] != (old.version if old else -1):
                raise Refused("STATE_VERSION_CONFLICT", f"conditional version conflict for {name}")
            result[name] = (layer, pos, old)
        return result

    def capture(self, sid, ids, items, inputs):
        declarations = self.directives(sid, items, ids)
        layers = {k: p for k, p, _ in declarations.values()}
        if len(layers) != len(items):
            raise Refused("INVALID_REQUEST", "duplicate block")
        kv = self.kv(self.sessions[sid])
        saved = self.clean_answers.get(sid)
        if self.policy == "recompute" and saved is not None and torch.equal(saved[0], ids):
            answer, rows = saved[1], {}
            self.work["avoided_capture_forwards"] += 1
        else:
            answer, rows = self._forward(kv, ids, capture=layers if self.policy != "recompute" else {})
        staged = {}
        try:
            for name, (layer, pos, old) in declarations.items():
                size = len(pos) * self.model.config.hidden_size * self.model.lm_head.weight.element_size()
                state = State(old.version + 1 if old else 0, layer, tuple(pos), size)
                staged[name] = state
                if self.policy == "recompute":
                    state.donor = self._save(self.act_pool, ids, state.held)
                else:
                    state.row = rows[layer]
                    if self.policy == "menu" and "menu_ids" in inputs:
                        target = tokens(inputs, "menu_ids")
                        vec, _ = self._forward(kv, target, patch=(layer, pos, state.row))
                        state.menu = (
                            self._save(self.act_pool, target, state.held),
                            self._save(self.act_pool, vec, state.held),
                        )
                        self.work["menu_compiled"] += 1
        except BaseException:
            for state in staged.values():
                self.free_state(state)
            raise
        for name, state in staged.items():
            old = self.handles[sid].get(name)
            if old:
                self.free_state(old)
            self.handles[sid][name] = state
        return answer, dict(
            activation_captures=[
                dict(session_id=sid, state_id=name, version=s.version, nbytes=s.size)
                for name, s in staged.items()
            ]
        )

    def free_state(self, s):
        if s.menu is not None and not s.menu_used:
            self.work["unused_menu_answers_reclaimed"] += 1
        for pos in s.held:
            self.act_pool.release(pos)

    def run(self, inputs, meta):
        sid = meta["session_id"]
        if meta.get("epoch") != 1:
            raise Refused("STALE_EPOCH", "wrong session incarnation")
        ids = tokens(inputs, "input_ids")
        if not meta.get("kv_probe"):
            return self.open(sid, ids)
        if sid not in self.sessions:
            raise Refused("UNKNOWN_SESSION", "prefix not open")
        directives = meta.get("activation_directives") or {}
        if directives.get("capture"):
            return self.capture(sid, ids, directives["capture"], inputs)
        patches = directives.get("patch") or []
        if not patches:
            answer, _ = self._forward(self.kv(self.sessions[sid]), ids)
            if self.policy == "recompute" and sid not in self.clean_answers:
                blocks = []
                try:
                    key = self._save(self.act_pool, ids, blocks)
                    saved = self._save(self.act_pool, answer, blocks)
                    self.clean_answers[sid] = (key, saved, blocks)
                except Refused:
                    for pos in blocks:
                        self.act_pool.release(pos)
            return answer, {}
        if len(patches) != 1:
            raise Refused("INVALID_REQUEST", "lab probe needs one patch")
        declarations = self.directives(sid, patches, ids)
        name, (layer, pos, state) = next(iter(declarations.items()))
        if state is None or layer != state.layer or tuple(pos) != state.positions:
            raise Refused("INVALID_REQUEST", "capture shape or site mismatch")
        receipts = dict(activation_reads=[dict(state_id=name, session_id=sid, version=state.version)])
        if state.menu is not None and torch.equal(ids, state.menu[0]):
            self.work["menu_hits"] += 1
            state.menu_used = True
            return state.menu[1], receipts
        kv = self.kv(self.sessions[sid])
        if state.donor is not None:
            _, bank = self._forward(kv, state.donor, capture={layer: pos}, early_stop=True)
            row = bank[layer]
        else:
            row = self.transfer(state.row, self.device)
        return self._forward(kv, ids, patch=(layer, pos, row))[0], receipts

    @torch.inference_mode()
    def execute(self, inputs, meta):
        while True:
            try:
                return self.run(inputs, meta)
            except torch.cuda.OutOfMemoryError:
                pass  # release the failed forward and its traceback before eviction
            if not self.room(self.sessions.get(meta["session_id"])):
                raise Refused("RESOURCE_EXHAUSTED", "ready cell cannot fit on GPU")
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def phase(self, request):
        sid = request["session_id"]
        if sid not in self.sessions or request.get("epoch") != 1:
            raise Refused("STALE_EPOCH", "unknown session")
        kind = request["phase"]
        p = self.prefixes[self.sessions[sid]]
        free = torch.cuda.mem_get_info()[0] if self.device.type == "cuda" else 0
        prior = torch.cuda.memory_allocated() if self.device.type == "cuda" else 0
        if kind == "IO_WAIT":
            self.sleeping.add(sid)
            if p.refs <= self.sleeping and not self.keep:
                self.park_prefix(p)
            for s in self.handles[sid].values():
                if s.row is not None and s.row.device.type == "cuda":
                    try:
                        s.row = self._save(self.act_pool, s.row, s.held)
                    except Refused:
                        self.work["activation_park_no_room"] += 1
            ticket = self.tickets.setdefault(
                sid, dict(session_id=sid, content_version=1, park_id=uuid.uuid4().hex)
            )
        elif kind == "COMPUTE":
            ticket = request.get("kv_ticket")
            if ticket != self.tickets.get(sid):
                raise Refused("STALE_PARK_TICKET", "wrong park ticket")
            self.tickets.pop(sid, None)
            self.sleeping.discard(sid)
            # On-demand reads can use a precomputed answer without restoring the prefix.
        else:
            raise Refused("INVALID_REQUEST", "unknown phase")
        after = torch.cuda.memory_allocated() if self.device.type == "cuda" else 0
        return dict(
            status="ok",
            kv_placement={"ticket": ticket},
            kv_residency="resident" if p.device else "swapped",
            allocated_change=after - prior,
            driver_released_bytes=(
                torch.cuda.mem_get_info()[0] - free if self.device.type == "cuda" else 0
            ),
        )

    def close(self, request):
        sid = request["session_id"]
        if request.get("epoch") != 1 or sid not in self.sessions:
            raise Refused("STALE_EPOCH", "unknown session")
        memo = self.clean_answers.pop(sid, None)
        if memo:
            for pos in memo[2]:
                self.act_pool.release(pos)
        for s in self.handles.pop(sid).values():
            self.free_state(s)
        key = self.sessions.pop(sid)
        p = self.prefixes[key]
        p.refs.remove(sid)
        if not p.refs:
            for pos in p.metadata + p.host_blocks:
                self.kv_pool.release(pos)
            del self.prefixes[key]
        self.sleeping.discard(sid)
        self.tickets.pop(sid, None)
        return dict(status="success")

    def report(self):
        result = dict(
            status="success",
            work=dict(self.work),
            sessions=len(self.sessions),
            weights_bytes=self.weights,
            unique_prefixes=len(self.prefixes),
            kv_host_peak=self.kv_pool.peak,
            activation_host_peak=self.act_pool.peak,
            kv_host_reserved=self.kv_pool.buf.numel(),
            activation_host_reserved=self.act_pool.buf.numel(),
            **self.traffic,
        )
        if self.device.type == "cuda":
            result.update(
                allocated=torch.cuda.memory_allocated(),
                peak_allocated=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.memory_reserved(),
                peak_reserved=torch.cuda.max_memory_reserved(),
                driver_free_bytes=torch.cuda.mem_get_info()[0],
            )
        return result


async def serve(args):
    torch.set_num_threads(2)
    model = load_model("llama3-8b", args.snapshot)
    owner = LabOwner(model, args.policy, args.kv_bytes, args.act_bytes, args.keep)
    server = await asyncio.start_server(owner.handle, "127.0.0.1", args.port)
    async with server:
        print("ready", flush=True)
        await server.serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", required=True)
    p.add_argument("--port", required=True, type=int)
    p.add_argument("--policy", choices=POLICIES, default="compact")
    p.add_argument("--kv-bytes", type=int, default=16 << 30)
    p.add_argument("--act-bytes", type=int, default=512 << 20)
    p.add_argument("--keep", action="store_true")
    asyncio.run(serve(p.parse_args()))
