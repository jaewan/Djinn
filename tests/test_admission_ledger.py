"""Admission ledger (matched7b FIX_PLAN step 2, theory red team's invariant).

I: free - margin >= max_{r in Gs} T_r + sum_{r in Gs} G_r over guaranteed
residents Gs. A guaranteed session's step within its reservation consumes it;
every other growing step, every restore and every new session must keep I.

Property tests drive 7B-geometry sessions (meta tensors: real cache code, no
memory) through random turns, parks and restores with the real admission path,
and check: the physical allocation of every admitted step fits what admission
reserved; I holds after each step; a guaranteed turn within its forecast is
never refused; everyone progresses when memory allows.
"""
import random
from contextlib import nullcontext

import pytest
import torch

from djinn.server import kv_append
from djinn.server.gpu_reservation import GpuReservationController, GpuReservationRejected
from djinn.server.server import (_next_turn_kv, _plan_step_admission,
                                 _request_private_session_kv)

import importlib.util
import pathlib

_spec = importlib.util.spec_from_file_location(
    "_append_live_helpers", pathlib.Path(__file__).with_name("test_append_live.py"))
_helpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_helpers)
llama7b, meta_tuple, storages = _helpers.llama7b, _helpers.meta_tuple, _helpers.storages

GB = 1e9


class Device:
    def __init__(self, free):
        self.free = int(free)


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv(kv_append.ENV, "128")
    device = Device(9.7e9)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_: (device.free, 48 * 1024 ** 3))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "device", lambda *_: nullcontext())
    return device


def controller(margin_gib):
    c = GpuReservationController(safety_margin_bytes=int(margin_gib * 1024 ** 3))
    c._observe_boundary = lambda *a, **k: None
    c.observe_workspace_shape("prefill", 2048, 0, int(2.233e9 - 1.074e9))
    return c


def invariant_holds(c, device):
    max_t, sum_g = c._ledger()
    return device.free - c.safety_margin_bytes >= max_t + sum_g


class Sim:
    """The server's step path over meta caches, with physical accounting."""

    def __init__(self, c, device, model):
        self.c, self.device, self.model = c, device, model
        self.cache, self.parked, self.pinned = {}, {}, []

    def step(self, sid, tokens):
        cache = self.cache.get(sid)
        inputs = {"input_ids": torch.zeros(1, tokens, dtype=torch.long)}
        if cache is not None:
            inputs["past_key_values"] = _request_private_session_kv(cache)
        plan = _plan_step_admission(self.c, self.model, inputs, sid, "prefill", "chat", 0)
        kwargs = plan.reservation_kwargs
        reserved = kwargs["required_bytes"] + kwargs.get("persistent_bytes", 0)
        before = storages(cache) if cache is not None else {}
        with self.c.reservation(**kwargs):
            if cache is None:
                produced = meta_tuple(self.model, tokens)
            else:
                produced = inputs["past_key_values"]
                cfg = self.model.config
                new = torch.empty((1, cfg.num_key_value_heads, tokens,
                                   cfg.hidden_size // cfg.num_attention_heads),
                                  dtype=torch.float16, device="meta")
                for layer in range(cfg.num_hidden_layers):
                    produced.update(new, new, layer)
            after = storages(produced)
            allocated = sum(b for s, b in after.items() if s not in before)
            # Oracle: the physical KV allocation of the step fits the reservation
            # (workspace is not simulated; it is part of the reservation's slack).
            assert allocated <= reserved
        released = sum(b for s, b in before.items() if s not in after)
        self.device.free -= allocated - released
        self.pinned.append(produced)
        self.cache[sid] = produced
        nxt = _next_turn_kv(produced, plan.next_tokens, self.model)
        self.c.commit_session_step(self.c.begin_session_step(
            sid, "prefill", tokens, kv_append.kv_tokens(produced), nxt.peak,
            next_tokens=plan.next_tokens, step_context=plan.step_context,
            next_growth_bytes=max(0, nxt.persistent)))
        # Commit happens outside the GPU guard; queued re-reservations settle at
        # the next guarded entry (modelled here), when nothing is in flight.
        self.c.settle_reservations()
        assert invariant_holds(self.c, self.device)

    def park(self, sid):
        cache = self.cache.pop(sid)
        self.device.free += sum(storages(cache).values())
        self.parked[sid] = cache
        self.c.session_released(sid)
        self.c.settle_reservations()
        assert invariant_holds(self.c, self.device)

    def restore(self, sid):
        cache = self.parked[sid]
        size = sum(storages(cache).values())
        cost = self.c.turn_reservation(sid, kv_append.kv_tokens(cache))
        with self.c.reservation(phase="restore", required_bytes=0, persistent_bytes=size,
                                session_id=sid, next_turn=cost, require_next=True):
            pass
        self.device.free -= size
        self.cache[sid] = self.parked.pop(sid)
        self.c.note_session_resident(sid, kv_append.kv_tokens(cache))
        self.c.settle_reservations()
        assert invariant_holds(self.c, self.device)


@pytest.mark.parametrize("margin", [0, 2.5])
def test_admitted_sessions_all_keep_taking_turns(env, monkeypatch, margin):
    monkeypatch.setenv("DJINN_NEXT_TURN_TOKENS_DEFAULT", "64")
    sim = Sim(controller(margin), env, llama7b())
    admitted = []
    for k in range(16):
        try:
            sim.step(f"s{k}", 2048)
            admitted.append(f"s{k}")
        except GpuReservationRejected:
            break
    assert len(admitted) >= (7 if margin == 0 else 4)
    rng = random.Random(1)
    completed = {sid: 0 for sid in admitted}
    for _ in range(10):                                   # 10 rounds, random order
        for sid in rng.sample(admitted, len(admitted)):
            guaranteed = sim.c.guaranteed(sid) is not None
            try:
                sim.step(sid, rng.randint(1, 64))         # within the declared forecast
                completed[sid] += 1
            except GpuReservationRejected:
                # Only a session whose guarantee lapsed (growth exhausted the
                # reserve; no release valve here) may be refused, and typed.
                assert not guaranteed
    # Every admitted session keeps progressing until growth exhausts memory:
    # at least two more turns each; with the 2.5 GiB margin there is room for all 10.
    assert min(completed.values()) >= (2 if margin == 0 else 10)


@pytest.mark.parametrize("seed", range(6))
def test_random_turns_parks_and_restores_keep_the_ledger_sound(env, monkeypatch, seed):
    monkeypatch.setenv("DJINN_NEXT_TURN_TOKENS_DEFAULT", "64")
    rng = random.Random(seed)
    sim = Sim(controller(rng.choice([0, 1.0, 2.5])), env, llama7b())
    refused_guaranteed = 0
    for k in range(rng.randint(3, 8)):
        try:
            sim.step(f"s{k}", rng.choice([512, 1024, 2048]))
        except GpuReservationRejected:
            pass
    for _ in range(60):
        action = rng.random()
        if action < 0.15 and sim.cache:
            sim.park(rng.choice(sorted(sim.cache)))
        elif action < 0.3 and sim.parked:
            try:
                sim.restore(rng.choice(sorted(sim.parked)))
            except GpuReservationRejected:
                pass
        elif sim.cache:
            sid = rng.choice(sorted(sim.cache))
            tokens = rng.choice([1, 8, 17, 64, 64, 300])  # 300 exceeds the forecast
            guaranteed = sim.c.guaranteed(sid) is not None
            try:
                sim.step(sid, tokens)
            except GpuReservationRejected:
                if guaranteed and tokens <= 64:
                    refused_guaranteed += 1
    assert refused_guaranteed == 0


def test_a_turn_larger_than_its_forecast_is_an_ordinary_acquisition(env, monkeypatch):
    monkeypatch.setenv("DJINN_NEXT_TURN_TOKENS_DEFAULT", "16")
    sim = Sim(controller(0), env, llama7b())
    sim.step("a", 2048)
    assert sim.c.guaranteed("a") is not None
    t, g = sim.c.guaranteed("a")[:2]
    plan_inputs = {"input_ids": torch.zeros(1, 4096, dtype=torch.long),
                   "past_key_values": _request_private_session_kv(sim.cache["a"])}
    plan = _plan_step_admission(sim.c, sim.model, plan_inputs, "a", "prefill", "chat", 0)
    kw = plan.reservation_kwargs
    assert kw["required_bytes"] > t or kw["persistent_bytes"] > g   # not a consumption


def test_restore_requires_its_next_turn_and_parking_releases_the_guarantee(env, monkeypatch):
    monkeypatch.setenv("DJINN_NEXT_TURN_TOKENS_DEFAULT", "64")
    sim = Sim(controller(0), env, llama7b())
    sim.step("a", 2048)
    sim.step("a", 17)
    sim.park("a")
    assert sim.c.guaranteed("a") is None
    env.free = int(sum(storages(sim.parked["a"]).values()) + 0.01e9)   # fits KV, not the next turn
    with pytest.raises(GpuReservationRejected):
        sim.restore("a")
    env.free = int(9e9)
    sim.restore("a")
    assert sim.c.guaranteed("a") is not None
