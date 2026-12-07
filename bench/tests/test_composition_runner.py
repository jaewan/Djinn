"""Composition runner on CPU: a fake vLLM endpoint + the real tensor service on a tiny model (no MPS, no GPU)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from runners.composition import runner as comp
from runners.djinn import runner as djinn
from workload.generate import generate, write
from workload.trace import read_jsonl

SEEN = []


class FakeVllm(BaseHTTPRequestHandler):
    short = False

    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append(req)
        n = req["max_tokens"] - (1 if self.short else 0)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        ids = [(len(req["prompt"]) + i) % 500 + 3 for i in range(n)]
        for i in range(0, n, 3):  # several tokens per event, as vLLM does under load
            event = {"choices": [{"text": "x", "token_ids": ids[i:i + 3]}]}
            self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


@pytest.fixture
def fake():
    SEEN.clear()
    FakeVllm.short = False
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeVllm)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()


def _trace(tmp_path, n=4, duration=6.0):
    params = {"duration_s": duration, "warmup_s": 0.0, "arrival": {"spread_s": 0.5},
              "agent": {"pause_mixture": [{"name": "x", "p": 1.0, "median_s": 0.2, "sigma": 0.1}],
                        "output_tokens": {"dist": "fixed", "value": 7},
                        "context": {"llama3-8b": {"lo": 40, "hi": 60, "cap": 1000000}}},
              "tensor": {"think": {"median_s": 0.3, "sigma": 0.1}, "input_tokens": {"dist": "fixed", "value": 16},
                         "prefix_tokens": {"llama3-8b": 32}}}
    path = tmp_path / "trace.jsonl"
    write(generate("A", n, 1, params), path)
    return path


class Runner(comp.CompositionRunner):
    """Skips the real vLLM/MPS start; keeps the real tensor service (tiny model on CPU)."""

    def _start(self):
        self.vllm_model = "llama3-8b"
        self.header["models"] = {"llama3-8b": "unused"}
        real_popen = comp.subprocess.Popen
        try:
            comp.subprocess.Popen = lambda cmd, **kw: real_popen(
                cmd, **{**kw, "env": dict(kw["env"], CUDA_VISIBLE_DEVICES="")})
            self.config["mps"] = False
            self.tenants_backup = self.tenants
            agents = {k: v for k, v in self.tenants.items() if v["type"] == "agent"}
            self.tenants = {k: v for k, v in self.tenants.items() if v["type"] == "tensor"}
            comp.CompositionRunner._start(self)   # only the tensor service starts (no agent model listed)
            self.tenants = {**agents, **self.tenants}
            self.port = self.config["fake_port"]
        finally:
            comp.subprocess.Popen = real_popen


def test_mixed_trace_agents_stream_and_tensor_steps_complete(tmp_path, fake):
    out = tmp_path / "results.jsonl"
    Runner(_trace(tmp_path), out, {"fake_port": fake.server_address[1], "tiny": True}).run()
    rows = read_jsonl(out)
    turns = [r for r in rows if r["kind"] == "turn" and r["status"] == "ok"]
    steps = [r for r in rows if r["kind"] == "step"]
    assert turns and steps and all(r["status"] == "ok" for r in steps), rows[-3:]
    assert all(r["tokens_out"] == 7 and r["ready"] <= r["first"] <= r["end"] for r in turns)
    assert all(r["end"] >= r["ready"] for r in steps)
    assert rows[-1]["kind"] == "run_end" and not rows[-1]["errors"]
    # Statelessness of the API: each turn resends the whole conversation, which
    # extends the previous prompt + its generated ids.
    by_first = {}
    for req in SEEN:
        by_first.setdefault(tuple(req["prompt"][:40]), []).append(req["prompt"])
    grew = [ps for ps in by_first.values() if len(ps) > 1]
    assert grew
    for ps in grew:
        for a, b in zip(ps, ps[1:]):
            assert b[:len(a)] == a and len(b) >= len(a) + 7 + 1
    assert all(r["stream"] and r["min_tokens"] == r["max_tokens"] == 7 and r["temperature"] == 0 for r in SEEN)


def test_short_answer_is_an_error_not_ok(tmp_path, fake):
    FakeVllm.short = True
    out = tmp_path / "results.jsonl"
    Runner(_trace(tmp_path, duration=2.0), out, {"fake_port": fake.server_address[1], "tiny": True}).run()
    turns = [r for r in read_jsonl(out) if r["kind"] == "turn" and r["status"] != "unfinished"]
    assert turns and all(r["status"] == "error" and "token ids" in r["detail"] for r in turns)


def test_shared_prompt_plan_truncates_and_pads():
    from workload.trace import turn_prompt
    tenant = {"rng_seed": 1, "context_tokens": 5}
    line = {"kind": "turn", "turn": 3, "new_input_tokens": 2, "context_before_tokens": 4}
    ids = turn_prompt(list(range(10, 20)), tenant, line, 3, 500)
    assert ids[:4] == [10, 11, 12, 13] and len(ids) == 6
    padded = turn_prompt([10, 11], tenant, line, 3, 500)
    assert padded[:2] == [10, 11] and len(padded) == 6


def test_djinn_plan_turn_first_continue_compaction_and_failed_turn():
    r = object.__new__(djinn.DjinnRunner)
    r.hist, r.sid, r.generation, r.pending, r.broken = {}, {}, {}, {}, set()
    assert r._plan_turn("t0", {"context_before_tokens": 3}, [1, 2, 3, 4]) == ([1, 2, 3, 4], "t0")
    r.hist["t0"], r.sid["t0"], r.pending["t0"] = [1, 2, 3, 4, 9, 8], "t0", 8
    assert r._plan_turn("t0", {"context_before_tokens": 6}, [1, 2, 3, 4, 9, 8, 5]) == ([8, 5], "t0")
    assert r._plan_turn("t0", {"context_before_tokens": 3}, [1, 2, 3, 5]) == ([1, 2, 3, 5], "t0.c1")
    r.broken.add("t0")        # an earlier turn failed mid-way: the KV is not trusted, full re-prefill
    assert r._plan_turn("t0", {"context_before_tokens": 6}, [1, 2, 3, 4, 9, 8, 5]) == ([1, 2, 3, 4, 9, 8, 5], "t0.c2")
    del r.hist["t0"]          # the very first turn failed: no history, but a session exists
    assert r._plan_turn("t0", {"context_before_tokens": 3}, [1, 2, 3, 4])[1] == "t0.c3"


def test_single_tenant_gets_its_next_turn_after_a_completion(tmp_path, fake):
    """Regression (compbase_20261130): with nothing else scheduled, poll() waited until the run end and
    the tenant's next unit was never dispatched."""
    from workload.generate import generate as gen
    params = {"duration_s": 4.0, "warmup_s": 0.0,
              "agent": {"pause_mixture": [{"name": "x", "p": 1.0, "median_s": 0.2, "sigma": 0.1}],
                        "output_tokens": {"dist": "fixed", "value": 7},
                        "context": {"llama3-8b": {"lo": 40, "hi": 60, "cap": 1000000}}}}
    path = tmp_path / "iso.jsonl"
    write(gen("A", 1, 1, params, isolated="agent:llama3-8b"), path)
    out = tmp_path / "results.jsonl"
    Runner(path, out, {"fake_port": fake.server_address[1], "tiny": True}).run()
    ok = [r for r in read_jsonl(out) if r["kind"] == "turn" and r["status"] == "ok"]
    assert len(ok) >= 5, len(ok)


def test_djinn_turn_waits_for_the_previous_io_wait_signal():
    """Regression (compbase r2-d-n4): a turn must not overtake its tenant's previous IO_WAIT."""
    import asyncio
    order = []
    r = object.__new__(djinn.DjinnRunner)
    r.agent_mode, r.phase_tail, r.hist = "per_token", {}, {}

    async def scenario():
        async def slow_io_wait():
            await asyncio.sleep(0.05)
            order.append("io_wait done")
        r.phase_tail["t0"] = asyncio.ensure_future(slow_io_wait())

        def stop(*a, **k):
            order.append("next turn starts")
            raise RuntimeError("stop here")
        djinn.turn_prompt, real = stop, djinn.turn_prompt
        try:
            unit = type("U", (), {"tid": "t0", "line": {}, "tenant": {"model": "llama3-8b"}, "index": 1})()
            with pytest.raises(RuntimeError, match="stop here"):
                await r._turn(unit)
        finally:
            djinn.turn_prompt = real

    import sys
    import types
    stub = types.ModuleType("djinn.core.model_step_client")
    stub.ModelStepClient = object
    saved = {k: sys.modules.get(k) for k in ("djinn", "djinn.core", "djinn.core.model_step_client")}
    sys.modules.setdefault("djinn", types.ModuleType("djinn"))
    sys.modules.setdefault("djinn.core", types.ModuleType("djinn.core"))
    sys.modules["djinn.core.model_step_client"] = stub
    try:
        asyncio.run(scenario())
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    assert order == ["io_wait done", "next turn starts"]


def test_djinn_probe_step_prefills_once_then_probes_the_new_tokens(monkeypatch):
    """statetenant: first stateful step publishes the prefix; every step then sends only the new
    tokens as a probe (kv_probe, prefill phase) with hook positions relative to them."""
    import asyncio
    import sys
    import types
    sent, prefilled = [], []
    r = object.__new__(djinn.DjinnRunner)
    r.config, r.phases, r.phase_tail, r.prefixed = {"probe": True}, False, {}, set()
    r.clock = lambda: 0.0
    r._finish = lambda *a, **k: None
    r._hidden_size = lambda model: 16

    async def prefill(tid, model, prefix):
        prefilled.append(len(prefix))
        r.prefixed.add(tid)
    r._prefill_prefix = prefill

    class Wire:
        @staticmethod
        def serialize_execute_request(model, inputs, extra_metadata):
            sent.append((inputs["input_ids"].shape[1], extra_metadata))
            return b""

        @staticmethod
        def deserialize_execute_response(body):
            return None, {}, "success", ""

    class Coord:
        async def _send_tcp_request(self, *a, **k):
            return "EXEC", b""

        def _address_for(self, _):
            return None
    r.coord, r._mt = Coord(), types.SimpleNamespace(EXECUTE_MODEL="EXEC")
    mods = {"djinn": types.ModuleType("djinn"), "djinn.core": types.ModuleType("djinn.core"),
            "djinn.core.coordinator": types.ModuleType("c"), "djinn.core.model_execution_serializer": types.ModuleType("s"),
            "djinn.wire": types.ModuleType("w"), "djinn.wire.owned_response": types.ModuleType("o")}
    mods["djinn.core.coordinator"]._configured_execution_budget = lambda: 1
    mods["djinn.core.model_execution_serializer"].ModelExecutionSerializer = Wire
    mods["djinn.wire.owned_response"].OwnedModelResponse = type("O", (), {})
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    tenant = {"tenant": "t0", "model": "llama3-8b", "context_tokens": 40, "rng_seed": 7}
    for k, cap in enumerate(["output", "patch", "output"]):
        line = {"kind": "step", "tenant": "t0", "step": k, "input_tokens": 8, "hook_layer": 3,
                "capture": cap, "stateful_prefix_tokens": 40}
        unit = type("U", (), {"tid": "t0", "line": line, "tenant": tenant, "index": k})()
        asyncio.run(r._step(unit))
    assert prefilled == [40]
    assert [n for n, _ in sent] == [8, 8, 8]
    for _, meta in sent:
        assert meta["kv_probe"] is True and meta["execution_phase"] == "prefill"
        (d,) = meta["activation_directives"].get("capture") or meta["activation_directives"]["patch"]
        assert d["positions"] == list(range(8))


def test_djinn_failed_probe_still_parks_and_phase_replies_are_recorded(monkeypatch):
    import asyncio
    calls = []
    r = object.__new__(djinn.DjinnRunner)
    r.config, r.phases, r.phase_tail, r.prefixed = {"probe": True}, True, {}, {"t0"}
    r.phase_errors, r.reprefills, r.clock = [], 0, (lambda: 0.0)
    r._hidden_size = lambda model: 16

    def phase(tid, name):
        calls.append(name)
        return {"status": "error", "code": "X"} if name == "COMPUTE" else {"status": "success"}
    r._phase = phase

    async def failing_send(unit, model, inputs, metadata, wire):
        calls.append("probe")
        raise RuntimeError("tensor step failed: refused RESOURCE_EXHAUSTED")
    r._send_step = failing_send
    import sys
    import types
    for k in ("djinn", "djinn.core"):
        monkeypatch.setitem(sys.modules, k, types.ModuleType(k))
    c = types.ModuleType("c"); c._configured_execution_budget = lambda: 1
    s = types.ModuleType("s"); s.ModelExecutionSerializer = object
    monkeypatch.setitem(sys.modules, "djinn.core.coordinator", c)
    monkeypatch.setitem(sys.modules, "djinn.core.model_execution_serializer", s)
    tenant = {"tenant": "t0", "model": "llama3-8b", "context_tokens": 40, "rng_seed": 7}
    line = {"kind": "step", "tenant": "t0", "step": 1, "input_tokens": 8, "hook_layer": 3,
            "capture": "output", "stateful_prefix_tokens": 40}
    unit = type("U", (), {"tid": "t0", "line": line, "tenant": tenant, "index": 1})()

    async def go():
        with pytest.raises(RuntimeError, match="RESOURCE_EXHAUSTED"):
            await r._step(unit)
        await r.phase_tail["t0"]
    asyncio.run(go())
    assert calls == ["COMPUTE", "probe", "IO_WAIT"]
    assert r.phase_errors and r.phase_errors[0]["phase"] == "COMPUTE"


async def _no_sleep(_s):
    return None


def test_io_wait_retries_only_a_busy_session_and_counts_every_error(monkeypatch):
    import asyncio
    monkeypatch.setattr(asyncio, "sleep", _no_sleep)
    # nsweep_20261206: IO_WAIT raced the step's borrows (SESSION_BUSY) and was never retried.
    from runners.djinn import runner as djinn
    r = object.__new__(djinn.DjinnRunner)
    r.phase_errors = []
    replies = iter([{"status": "error", "code": "REQUEST_LIFETIME_SESSION_BUSY"},
                    {"status": "error", "code": "REQUEST_LIFETIME_SESSION_BUSY"},
                    {"status": "success"}])
    calls = []
    r._phase = lambda tid, name: calls.append(name) or next(replies)
    asyncio.run(r._io_wait("t0"))
    assert calls == ["IO_WAIT"] * 3 and r.io_wait_retries == 2 and r.phase_errors == []

    # Any other refusal is not retried (it may have moved state), and is counted.
    r.phase_errors, calls[:] = [], []
    r._phase = lambda tid, name: calls.append(name) or {"status": "error", "code": "PHASE_TRANSITION_PARTIAL"}
    asyncio.run(r._io_wait("t0"))
    assert calls == ["IO_WAIT"] and r.phase_error_counts == {"IO_WAIT:PHASE_TRANSITION_PARTIAL": 1}

    # A worker that stays busy is given up on after the bounded attempts, and recorded.
    r.phase_errors, calls[:] = [], []
    r._phase = lambda tid, name: calls.append(name) or {"status": "error", "code": "REQUEST_LIFETIME_SESSION_BUSY"}
    asyncio.run(r._io_wait("t0"))
    assert len(calls) == djinn.DjinnRunner.IO_WAIT_ATTEMPTS
    assert r.phase_error_counts["IO_WAIT:REQUEST_LIFETIME_SESSION_BUSY"] == 1


@pytest.mark.parametrize("mode", ["joined", "parked_read"])
def test_djinn_joined_step_presents_the_park_ticket_and_pins_capture_versions(monkeypatch, mode):
    """Admission rebuild (7 Dec): after the clean capture and its IO_WAIT, a patched step is
    one joined call (no COMPUTE, no IO_WAIT) presenting the last park ticket, with every patch
    pinned to the captured version; the reply's ticket is presented next. A failed joined step
    falls back to IO_WAIT, which learns the current ticket."""
    import asyncio
    import sys
    import types
    from runners.djinn import runner as djinn
    calls, sent = [], []
    r = object.__new__(djinn.DjinnRunner)
    r.config = {"probe": True, "step_mode": mode, "patch_read": "transient", "patch_mode": "stored"}
    r.phases, r.phase_tail, r.prefixed = True, {}, {"t0"}
    r.phase_errors, r.reprefills, r.clock = [], 0, (lambda: 0.0)
    tickets = iter([{"park_id": "p1"}, {"park_id": "p3"}])

    def phase(tid, name):
        calls.append(name)
        return ({"status": "ok", "kv_placement": {"ticket": next(tickets)}} if name == "IO_WAIT"
                else {"status": "ok"})
    r._phase = phase
    fail = {"next": False}

    async def send(unit, model, inputs, metadata, wire):
        calls.append("step")
        sent.append(metadata)
        if fail["next"]:
            raise RuntimeError("tensor step failed: STALE_PARK_TICKET")
        d = metadata["activation_directives"]
        if "capture" in d:
            return {}, {"activation_captures": [{"state_id": c["state_id"], "version": 0} for c in d["capture"]]}
        if "stage_options" in metadata:
            return {}, {"parked_probe": {"ticket": {"park_id": "p2"}}}
        return {}, {}
    r._send_step = send
    for k in ("djinn", "djinn.core"):
        monkeypatch.setitem(sys.modules, k, types.ModuleType(k))
    c = types.ModuleType("c"); c._configured_execution_budget = lambda: 1
    s = types.ModuleType("s"); s.ModelExecutionSerializer = object
    monkeypatch.setitem(sys.modules, "djinn.core.coordinator", c)
    monkeypatch.setitem(sys.modules, "djinn.core.model_execution_serializer", s)
    tenant = {"tenant": "t0", "model": "llama3-8b", "context_tokens": 40, "rng_seed": 7}

    def unit(k, cap):
        line = {"kind": "step", "tenant": "t0", "step": k, "input_tokens": 8, "hook_layer": 3,
                "capture": cap, "stateful_prefix_tokens": 40, "span": 2}
        return type("U", (), {"tid": "t0", "line": line, "tenant": tenant, "index": k})()

    asyncio.run(r._step(unit(0, "clean")))
    assert calls == ["COMPUTE", "step", "IO_WAIT"] and r.tickets["t0"] == {"park_id": "p1"}
    calls.clear()
    asyncio.run(r._step(unit(1, "patch_clean")))
    assert calls == ["step"]                                  # one call: no COMPUTE, no IO_WAIT
    assert sent[-1]["stage_options"] == {"parked_probe": {"mode": mode, "ticket": {"park_id": "p1"}}}
    assert all(p["expected_version"] == 0 for p in sent[-1]["activation_directives"]["patch"])
    assert r.tickets["t0"] == {"park_id": "p2"} and r.joined_steps == 1
    calls.clear()
    fail["next"] = True

    async def failing():
        with pytest.raises(RuntimeError, match="STALE_PARK_TICKET"):
            await r._step(unit(2, "patch_clean"))
        await r.phase_tail["t0"]
    asyncio.run(failing())
    assert sent[-1]["stage_options"]["parked_probe"]["ticket"] == {"park_id": "p2"}
    assert calls == ["step", "IO_WAIT"] and r.tickets["t0"] == {"park_id": "p3"}


def test_djinn_worker_env_for_the_admission_rebuild(tmp_path):
    from runners.djinn import runner as djinn
    env = djinn.worker_environment("/src", tmp_path)
    assert not {"DJINN_TRANSIENT_PATCH_READ", "DJINN_COMPUTE_PERSISTENT", "DJINN_MEMORY_WAIT_MS",
                "DJINN_PARKED_PROBE"} & set(env)
    env = djinn.worker_environment("/src", tmp_path, patch_read="transient", compute_persistent="deferred",
                                   memory_wait_ms=400, joined=True)
    assert (env["DJINN_TRANSIENT_PATCH_READ"], env["DJINN_COMPUTE_PERSISTENT"], env["DJINN_MEMORY_WAIT_MS"],
            env["DJINN_PARKED_PROBE"]) == ("1", "deferred", "400", "1")
    with pytest.raises(ValueError):
        djinn.worker_environment("/src", tmp_path, patch_read="eager")
