"""NDIF-style runner on CPU with a tiny random Llama (never the GPU)."""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from analysis.attainment import analyse  # noqa: E402
from runners.ballast import ballast_bytes  # noqa: E402
from runners.ndif_style.runner import NdifStyleRunner, main  # noqa: E402
from workload.generate import generate, write  # noqa: E402
from workload.trace import read_jsonl  # noqa: E402

SMALL = {
    "duration_s": 4.0, "warmup_s": 0.5, "arrival": {"mode": "fixed", "spread_s": 0.3},
    "agent": {"pause_mixture": [{"name": "fast", "p": 1.0, "median_s": 0.05, "sigma": 0.3}],
              "output_tokens": {"dist": "uniform", "lo": 4, "hi": 8},
              "new_input_tokens": {"dist": "fixed", "value": 16},
              "context": {"llama3-8b": {"lo": 32, "hi": 64, "cap": 120}}},
    "tensor": {"think": {"median_s": 0.1, "sigma": 0.3}, "input_tokens": {"dist": "fixed", "value": 16},
               "prefix_tokens": {"llama3-8b": 48}},
}


def make_trace(tmp_path, n=8, isolated=None, params=None, name="t.jsonl"):
    p = tmp_path / name
    write(generate("A", n, 1, params or SMALL, isolated=isolated), p)
    return p


def run(trace, out, **cfg):
    r = NdifStyleRunner(trace, out, {"device": "cpu", "tiny": True, **cfg})
    r.run()
    return r, read_jsonl(out)


def test_smoke_log_schema_and_fifo(tmp_path):
    _, rows = run(make_trace(tmp_path), tmp_path / "r.jsonl")
    head, end = rows[0], rows[-1]
    assert head["kind"] == "run" and head["system"] == "ndif_style" and len(head["trace_sha256"]) == 64
    assert set(head["tenants"].values()) == {"agent:llama3-8b", "tensor:llama3-8b", "tensor_stateful:llama3-8b"}
    assert end["kind"] == "run_end" and end["errors"] == [] and end["stop"] >= head["start"] + 4.0
    units = rows[1:-1]
    done = [u for u in units if u["status"] == "ok"]
    assert {u["kind"] for u in done} == {"turn", "step"} and len(done) > 10
    ends = [u["end"] for u in done]
    assert ends == sorted(ends)  # one unit at a time, completed in order
    for u in done:
        assert u["ready"] <= u["end"]
        if u["kind"] == "turn":
            assert u["ready"] <= u["first"] <= u["end"] and u["tokens_out"] == u["tokens_target"]
    assert all(u["status"] in ("ok", "unfinished") for u in units)


def test_closed_loop_ready_times(tmp_path):
    trace = make_trace(tmp_path)
    r, rows = run(trace, tmp_path / "r.jsonl")
    by = {}
    for u in rows[1:-1]:
        by.setdefault(u["tenant"], []).append(u)
    for tid, us in by.items():
        us.sort(key=lambda u: u.get("turn", u.get("step")))
        assert abs(us[0]["ready"] - (rows[0]["start"] + r.tenants[tid]["start_s"])) < 1e-9
        for prev, cur in zip(us, us[1:]):
            k = cur.get("turn", cur.get("step"))
            gap = r.units[tid][k].get("pause_before_s", r.units[tid][k].get("think_before_s"))
            assert abs(cur["ready"] - (prev["end"] + gap)) < 1e-9


def test_stateless_full_recompute(tmp_path):
    """Every agent turn prefills its whole context; every stateful step recomputes its prefix."""
    trace = make_trace(tmp_path)
    runner = NdifStyleRunner(trace, tmp_path / "r.jsonl", {"device": "cpu", "tiny": True})
    calls = []
    orig_setup = runner.setup

    def setup():
        orig_setup()
        backbone = runner.models["llama3-8b"].model
        fwd = backbone.forward

        def rec(*a, **k):
            calls.append(k["input_ids"].shape[1])
            return fwd(*a, **k)
        backbone.forward = rec
    runner.setup = setup
    agent_turn, tensor_step = runner.agent_turn, runner.tensor_step
    seen = []

    def at(unit):
        calls.clear()
        agent_turn(unit)
        seen.append((unit, list(calls)))

    def ts(unit):
        calls.clear()
        tensor_step(unit)
        seen.append((unit, list(calls)))
    runner.agent_turn, runner.tensor_step = at, ts
    runner.run()
    kinds = set()
    for unit, c in seen:
        line = unit.line
        if line["kind"] == "turn":
            assert c[0] == line["context_before_tokens"] + line["new_input_tokens"]
            assert len(c) == unit.tokens_out and all(x == 1 for x in c[1:])
            kinds.add("turn")
        else:
            assert c == [line["stateful_prefix_tokens"] + line["input_tokens"]]
            kinds.add("stateful" if line["stateful_prefix_tokens"] else "stateless")
    assert kinds == {"turn", "stateful", "stateless"}


def test_unfinished_partial_and_errors(tmp_path):
    params = {**SMALL, "duration_s": 1.5,
              "agent": {**SMALL["agent"], "output_tokens": {"dist": "fixed", "value": 100000},
                        "context": {"llama3-8b": {"lo": 32, "hi": 64, "cap": 10 ** 6}}}}
    _, rows = run(make_trace(tmp_path, n=4, params=params), tmp_path / "r.jsonl")
    unf = [u for u in rows if u.get("status") == "unfinished"]
    assert len(unf) == 4 and all(u["end"] is None for u in unf)  # one busy turn, everyone else queued
    assert any(u["kind"] == "turn" and u["first"] is not None and 0 < u["tokens_out"] < 100000 for u in unf)
    assert rows[-1]["stop"] - rows[0]["start"] < 2.5  # the in-flight turn stopped at the deadline

    runner = NdifStyleRunner(make_trace(tmp_path, name="e.jsonl"), tmp_path / "e.jsonl.out",
                             {"device": "cpu", "tiny": True})

    def boom(unit):
        raise RuntimeError("injected")
    runner.tensor_step = boom
    runner.run()
    rows = read_jsonl(tmp_path / "e.jsonl.out")
    assert any(u.get("status") == "ok" for u in rows)  # the run continued after errors
    errs = [u for u in rows if u.get("status") == "error"]
    assert errs and errs[0]["kind"] == "step" and "injected" in errs[0]["detail"]


def test_cli_and_analysis_end_to_end(tmp_path):
    logs = []
    for cls in ("agent:llama3-8b", "tensor:llama3-8b", "tensor_stateful:llama3-8b"):
        t = make_trace(tmp_path, isolated=cls, name=f"iso_{cls.split(':')[0]}.jsonl")
        logs.append(str(tmp_path / f"r_iso_{cls.split(':')[0]}.jsonl"))
        main(["--trace", str(t), "--out", logs[-1], "--device", "cpu", "--tiny"])
    for n in (1, 4, 8):
        t = make_trace(tmp_path, n=n, name=f"n{n}.jsonl")
        logs.append(str(tmp_path / f"r_n{n}.jsonl"))
        main(["--trace", str(t), "--out", logs[-1], "--device", "cpu", "--tiny", "--duration", "3"])
    out = analyse(logs, s_list=[2.0, 5.0], targets=[0.9])
    assert not out["missing_references"]
    assert [p["n"] for p in out["points"] if p["s"] == 2.0] == [1, 4, 8]
    assert all(p["samples"] > 0 for p in out["points"])


def test_ballast_size():
    assert ballast_bytes(48 << 30, 20 << 30) == 28 << 30
    assert ballast_bytes(48 << 30, None) == 0


def test_patch_replaces_hooked_positions(tmp_path):
    """A patch step replaces the hook layer's output on the step positions with the seeded client value
    (same draw as runners/djinn/runner.py); prefix positions are untouched."""
    import torch

    from workload.generate import int_seed
    params = {**SMALL, "tensor": {**SMALL["tensor"], "capture_p": {"output": 0.0, "patch": 1.0}}}
    trace = make_trace(tmp_path, isolated="tensor_stateful:llama3-8b", params=params)
    runner = NdifStyleRunner(trace, tmp_path / "r.jsonl", {"device": "cpu", "tiny": True})
    seen = []
    orig_setup = runner.setup

    def setup():
        orig_setup()
        bb = runner.models["llama3-8b"].model
        mods = list(bb.layers) + [bb.norm]
        for i, layer in enumerate(bb.layers):  # input of the next module = patched output of layer i
            mods[i + 1].register_forward_pre_hook(
                lambda m, args, i=i: seen.append((i, args[0].detach().clone())))
    runner.setup = setup
    runner.run()
    rows = [u for u in read_jsonl(tmp_path / "r.jsonl") if u.get("kind") == "step" and u["status"] == "ok"]
    assert rows
    ten = runner.tenants["t00"]
    n_layers = len(runner.models["llama3-8b"].model.layers)
    for j, r in enumerate(rows):
        line = runner.units["t00"][r["step"]]
        assert line["capture"] == "patch"
        n, prefix = line["input_tokens"], line["stateful_prefix_tokens"]
        g = torch.Generator().manual_seed(int_seed(ten["rng_seed"], "patch", r["step"]) % (1 << 31))
        want = (0.01 * torch.randn(1, n, 64, generator=g)).half().float()
        layer_idx = line["hook_layer"] % n_layers
        out = next(x for i, x in seen[j * n_layers:(j + 1) * n_layers] if i == layer_idx)
        assert out.shape[1] == prefix + n
        assert torch.equal(out[:, prefix:], want)
        assert not torch.equal(out[:, :prefix], torch.zeros_like(out[:, :prefix]))


def test_harness_digest_names_the_code_that_ran(tmp_path):
    from runners.base import harness_digest
    (tmp_path / "runners").mkdir()
    (tmp_path / "runners" / "a.py").write_text("x = 1\n")
    (tmp_path / "notes.md").write_text("not code\n")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "a.pyc").write_bytes(b"\0")
    first = harness_digest(tmp_path)
    (tmp_path / "notes.md").write_text("changed prose\n")
    (tmp_path / "__pycache__" / "a.pyc").write_bytes(b"\1")
    assert harness_digest(tmp_path) == first           # only code counts
    (tmp_path / "runners" / "a.py").write_text("x = 2\n")
    assert harness_digest(tmp_path) != first


def test_run_header_records_the_source_commit_dirty_flag_and_diff_hash(tmp_path):
    """Run records stored only the source PATH, so a worktree removed or changed later left
    runs unattributable (cleanup inventory, 1 Dec). The header must name the exact code."""
    import subprocess
    from runners.base import source_provenance
    src = tmp_path / "src"
    src.mkdir()
    git = lambda *a: subprocess.run(["git", "-C", str(src), *a], check=True, capture_output=True, text=True)
    git("init", "-q")
    git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "--allow-empty", "-m", "x")
    clean = source_provenance(src)
    assert clean["sha"] == git("rev-parse", "HEAD").stdout.strip() and clean["dirty"] is False
    (src / "new.py").write_text("x = 1\n")
    dirty = source_provenance(src)
    assert dirty["dirty"] is True and dirty["diff_sha256"] != clean["diff_sha256"]
    assert source_provenance(None) is None


def test_patching_trace_and_both_patch_modes_give_identical_results(tmp_path):
    """patchcache_20261202: step 0 captures every layer of the clean run; step k >= 1 patches layers
    [l, l + span). Recomputing the clean run in the request ('recompute') and taking the client's copy
    ('inline') must patch identical values, so the patched forwards' last hidden states match bitwise."""
    import torch
    for span in (1, 2):
        params = {**SMALL, "tensor": {**SMALL["tensor"], "patching": {"span": span}},
                  "duration_s": 3.0}
        trace = make_trace(tmp_path, isolated="tensor_stateful:llama3-8b", params=params, name=f"p{span}.jsonl")
        lines = [x for x in read_jsonl(trace) if x.get("kind") == "step"]
        assert lines[0]["capture"] == "clean" and all(x["capture"] == "patch_clean" for x in lines[1:])
        assert [x["hook_layer"] for x in lines[1:4]] == [0, span, 2 * span]
        outs = {}
        for mode in ("recompute", "inline", "server"):
            r = NdifStyleRunner(trace, tmp_path / f"{mode}{span}.jsonl",
                                {"device": "cpu", "tiny": True, "patch_mode": mode, "prefix_cache": "drop"})
            got = []
            orig_setup = r.setup

            def setup(r=r, got=got, orig_setup=orig_setup):
                orig_setup()
                head = r.models["llama3-8b"].lm_head
                head.register_forward_hook(lambda m, a, out: got.append(out.detach().clone()))
            r.setup = setup
            r.run()
            rows = [u for u in read_jsonl(tmp_path / f"{mode}{span}.jsonl") if u.get("kind") == "step"]
            assert rows and all(u["status"] == "ok" for u in rows), rows
            outs[mode] = got
        # The run is time-boxed and recompute runs two forwards per step, so it completes fewer
        # steps; every step both modes completed must agree bitwise.
        common = min(len(outs["recompute"]), len(outs["inline"]))
        assert common > 2
        assert all(torch.equal(a, b) for a, b in zip(outs["recompute"][:common], outs["inline"][:common]))
        common = min(len(outs["server"]), len(outs["inline"]))
        assert all(torch.equal(a, b) for a, b in zip(outs["server"][:common], outs["inline"][:common]))


def test_link_charges_the_baseline_client_side_for_the_bytes_it_would_move(tmp_path):
    """An emulated link: a patched step's inline values go up before the request queues, the
    logits come down after; the clean step's captures come down in mode 'inline' only."""
    params = {**SMALL, "tensor": {**SMALL["tensor"], "patching": {"span": 2}}, "duration_s": 2.0}
    trace = make_trace(tmp_path, isolated="tensor_stateful:llama3-8b", params=params, name="l.jsonl")
    r = NdifStyleRunner(trace, tmp_path / "l.out", {"device": "cpu", "tiny": True, "patch_mode": "inline",
                                                     "prefix_cache": "drop", "link_mbps": 50.0})
    r.run()
    model = r.models["llama3-8b"]
    hidden, vocab, layers = model.config.hidden_size, model.config.vocab_size, model.config.num_hidden_layers
    esize = next(model.parameters()).element_size()
    lines = [x for x in read_jsonl(trace) if x.get("kind") == "step"]
    unit = type("U", (), {"kind": "step", "line": lines[1], "tenant": r.tenants[lines[1]["tenant"]]})()
    n = lines[1]["input_tokens"]
    prefix = lines[1]["stateful_prefix_tokens"]
    assert r.wire_bytes(unit) == (8 * (n + prefix) + 2 * n * hidden * esize, vocab * esize)
    clean = type("U", (), {"kind": "step", "line": lines[0], "tenant": r.tenants[lines[0]["tenant"]]})()
    assert r.wire_bytes(clean)[1] == vocab * esize + layers * n * hidden * esize
    rows = [u for u in read_jsonl(tmp_path / "l.out") if u.get("kind") == "step" and u["status"] == "ok"]
    end = read_jsonl(tmp_path / "l.out")[-1]
    assert rows and end["link"]["mbps"] == 50.0 and end["link"]["bytes"]["down"] >= len(rows) * vocab * esize
    for mode in ("recompute", "server"):                         # nothing but ids and logits on the wire
        r.config["patch_mode"] = mode
        assert r.wire_bytes(unit) == (8 * (n + prefix), vocab * esize)
        assert r.wire_bytes(clean) == (8 * (n + prefix), vocab * esize)
    r.config["patch_mode"] = "recompute"
    assert r.wire_bytes(unit) == (8 * (n + prefix), vocab * esize)
    assert r.wire_bytes(clean) == (8 * (n + prefix), vocab * esize)


def test_liveness_watchdog_records_a_window_with_no_success(tmp_path):
    from runners.base import ReplayRunner
    r = ReplayRunner(make_trace(tmp_path, name="w.jsonl"), tmp_path / "w.out", {"stop_on_stall": True})
    r.t0, r.t_end = 0.0, 1000.0
    warm = float(r.header["warmup_s"])
    for i in range(9):                                     # inside the warm-up: ignored
        r._watch("refused", warm * i / 10)
    for i in range(9):
        r._watch("refused", warm + 1 + i)
    assert r.__dict__.get("stalls", []) == []              # fewer than STALL_MIN_OFFERS
    r._watch("ok", warm + 10)
    for i in range(12):
        r._watch("error", warm + 11 + i)                   # the 'ok' is still inside the window
    assert r.__dict__.get("stalls", []) == []
    for i in range(12):
        r._watch("refused", warm + 80 + i)                 # a full window of misses
    assert len(r.stalls) == 1 and r.stalls[0]["offers"] >= 10 and r.t_end == r.stalls[0]["t"]


def test_fair_baseline_b1_host_cache_with_inline_patches_under_eviction(tmp_path):
    """B1 = stateless hook service + write-through host prefix cache + client-held clean activations
    (--prefix-cache host --patch-mode inline). With a device cache that holds about one prefix, the
    prefixes cycle through the host tier; inline and recompute must still patch identical values."""
    import torch
    from runners.ndif_style.runner import _kv_bytes, _prefill_kv
    params = {**SMALL, "tensor_fraction": 1.0,
              "tensor": {**SMALL["tensor"], "stateful_fraction": 1.0, "patching": {"span": 2}},
              "duration_s": 3.0}
    trace = make_trace(tmp_path, n=4, params=params, name="b1.jsonl")
    assert len({x["tenant"] for x in read_jsonl(trace) if x.get("kind") == "step"}) == 4
    outs, stats = {}, {}
    for mode in ("inline", "recompute"):
        r = NdifStyleRunner(trace, tmp_path / f"b1-{mode}.jsonl",
                            {"device": "cpu", "tiny": True, "patch_mode": mode, "prefix_cache": "host",
                             "prefix_cache_bytes": 1})
        got = []
        orig = r.setup

        def setup(r=r, got=got, orig=orig):
            orig()
            model = r.models["llama3-8b"]
            one = _kv_bytes(_prefill_kv(model, list(range(48)), "cpu"))
            r.prefix_cache.capacity = int(one * 1.5)            # room for one prefix only
            model.lm_head.register_forward_hook(lambda m, a, out: got.append(out.detach().clone()))
        r.setup = setup
        r.run()
        rows = [u for u in read_jsonl(tmp_path / f"b1-{mode}.jsonl") if u.get("kind") == "step"]
        assert rows and all(u["status"] in ("ok", "unfinished") for u in rows), rows
        outs[mode], stats[mode] = got, dict(r.prefix_cache.stats)
    assert stats["inline"]["offloaded"] > 0 and stats["inline"]["restored"] > 0, stats
    common = min(len(outs["inline"]), len(outs["recompute"]))
    assert common > 2


def test_link_reply_still_on_the_wire_at_run_end_is_unfinished(tmp_path):
    """Code review 7 Dec: a reply whose download arrives after the run stopped must not be scored ok."""
    params = {**SMALL, "tensor": {**SMALL["tensor"], "patching": {"span": 1}}, "duration_s": 2.0}
    trace = make_trace(tmp_path, isolated="tensor_stateful:llama3-8b", params=params, name="late.jsonl")
    r = NdifStyleRunner(trace, tmp_path / "late.out", {"device": "cpu", "tiny": True, "patch_mode": "inline",
                                                        "prefix_cache": "drop", "link_mbps": 1000.0,
                                                        "link_latency_ms": 1200.0})
    r.run()
    rows = read_jsonl(tmp_path / "late.out")
    stop = rows[-1]["stop"]
    done = [u for u in rows if u.get("kind") == "step" and u["status"] == "ok"]
    assert all(u["end"] <= stop for u in done)
    assert any(u.get("kind") == "step" and u["status"] == "unfinished" for u in rows)


def test_link_refuses_traces_with_agent_turns(tmp_path):
    import pytest
    r = NdifStyleRunner(make_trace(tmp_path, name="turns.jsonl"), tmp_path / "turns.out",
                        {"device": "cpu", "tiny": True, "link_mbps": 100.0})
    with pytest.raises(ValueError, match="tensor-step"):
        r.run()


def test_watchdog_flags_a_run_where_nothing_completes(tmp_path):
    from runners.base import ReplayRunner
    r = ReplayRunner(make_trace(tmp_path, name="hang.jsonl"), tmp_path / "hang.out", {"stop_on_stall": True})
    warm = float(r.header["warmup_s"])
    r.t0, r.t_end, r.inflight = 0.0, 1000.0, {("t0", 1): object()}
    r._watch_idle(warm + 30)
    assert r.__dict__.get("stalls", []) == []
    r._watch_idle(warm + 61)
    assert r.stalls[0]["kind"] == "no_completion" and r.t_end == warm + 61
    r._last_completion = warm + 100                        # progress resumes: no new stall
    r._watch_idle(warm + 120)
    assert len(r.stalls) == 1


def test_output_digest_is_bitwise_and_never_matches_an_empty_result():
    import torch
    from runners.base import output_digest
    a = torch.arange(6, dtype=torch.float16).reshape(2, 3)
    assert output_digest(a) == output_digest(a.clone())
    b = a.clone(); b[0, 0] = torch.finfo(torch.float16).tiny        # one bit pattern changes
    assert output_digest(a) != output_digest(b)
    assert output_digest(a) != output_digest(a.float())             # dtype is part of identity
    assert output_digest({"x": a, "y": a}) == output_digest({"y": a, "x": a})
    assert output_digest({}) is None and output_digest("text") is None


def test_a_real_unit_carries_its_digest_into_the_record():
    """admit_h100_full_20261207: Unit has __slots__; setting a digest on it failed every step of a
    --logit-digest run (the runner tests used a stand-in unit class)."""
    import torch
    from runners.base import Unit, ReplayRunner, output_digest
    line = {"kind": "step", "tenant": "t0", "step": 1}
    unit = Unit(line, {"tenant": "t0"}, 0.0)
    unit.digest = output_digest(torch.ones(2, dtype=torch.float16))
    r = object.__new__(ReplayRunner)
    r.system = "x"
    rec = r.record(unit, "ok", 1.0)
    assert rec["digest"] == unit.digest and len(rec["digest"]) == 32
    assert "digest" not in r.record(Unit(line, {"tenant": "t0"}, 0.0), "ok", 1.0)


def test_shared_prefixes_one_prompt_per_group_and_one_cache_entry(tmp_path):
    """Sharing (F, 7 Dec): tensor.shared_prefixes = G gives tenants with equal index mod G one prompt.
    The baseline's content-keyed prefix cache computes each prompt once; Djinn's harness declares
    each prompt as a public opening whose digest is the one the server's matcher computes."""
    import hashlib

    import torch
    from runners.djinn.runner import public_prefix_manifest
    from workload.trace import context_ids
    params = {**SMALL, "tensor_fraction": 1.0,
              "tensor": {**SMALL["tensor"], "stateful_fraction": 1.0, "shared_prefixes": 2}}
    # Exercise every tenant and its first reuse without placing offers on the timed cutoff.
    trace = tmp_path / "share.jsonl"
    write([row for row in generate("A", 6, 1, params) if row.get("step", 0) < 2], trace)
    r, rows = run(trace, tmp_path / "share.out", prefix_cache="host")
    tens = r.tenants
    groups = {t: x["prefix_group"] for t, x in tens.items()}
    assert sorted(set(groups.values())) == [0, 1]
    ids = {t: tuple(context_ids(x, 1000)) for t, x in tens.items()}
    for a in tens:
        for b in tens:
            assert (ids[a] == ids[b]) == (groups[a] == groups[b])
    assert rows[-1]["prefix_cache"]["computed"] == 2
    steps = [row for row in rows if row["kind"] == "step"]
    assert len(steps) == 2 * len(tens) and all(row["status"] == "ok" for row in steps)
    man = public_prefix_manifest(tens, lambda m: 1000)
    assert len(man["public_openings"]) == 2
    one = next(iter(tens.values()))
    t = torch.tensor([list(context_ids(one, 1000))], dtype=torch.int64)
    assert hashlib.sha256(t.numpy().astype("<i8").tobytes()).hexdigest() in {
        row["sha256"] for row in man["public_openings"]}
    plain = make_trace(tmp_path, n=6, params={**params, "tensor": {**params["tensor"], "shared_prefixes": 0}},
                       name="plain.jsonl")
    assert public_prefix_manifest(NdifStyleRunner(plain, tmp_path / "p.out", {"device": "cpu"}).tenants,
                                  lambda m: 1000) is None


def test_b3_pipelined_host_prefix_read_matches_b2_restore(tmp_path):
    """B3 = B2 + a host-tier prefix read in place, layer-pipelined (Djinn's probe_kv), instead
    of a whole restore. With a device cache for one prefix, host hits are read in place and the
    patched logits equal B2's, which restores, bit for bit."""
    from pathlib import Path

    import torch
    from runners.ndif_style.runner import _kv_bytes, _prefill_kv
    params = {**SMALL, "tensor_fraction": 1.0,
              "tensor": {**SMALL["tensor"], "stateful_fraction": 1.0, "patching": {"span": 1}},
              "duration_s": 3.0}
    trace = make_trace(tmp_path, n=4, params=params, name="b3.jsonl")
    outs, stats = {}, {}
    for read in ("restore", "pipelined"):
        r = NdifStyleRunner(trace, tmp_path / f"b3-{read}.jsonl",
                            {"device": "cpu", "tiny": True, "patch_mode": "server", "prefix_cache": "host",
                             "prefix_cache_bytes": 1, "prefix_read": read,
                             "djinn_source": str(Path(__file__).resolve().parents[2])})
        got, cur = {}, [None]
        orig, step = r.setup, r.tensor_step

        def setup(r=r, got=got, orig=orig, cur=cur):
            orig()
            model = r.models["llama3-8b"]
            r.prefix_cache.capacity = int(_kv_bytes(_prefill_kv(model, list(range(48)), "cpu")) * 1.5)
            model.lm_head.register_forward_hook(lambda m, a, out: got.__setitem__(cur[0], out.detach().clone()))

        def tensor_step(unit, cur=cur, step=step):   # outputs keyed by (tenant, step): order varies by timing
            cur[0] = (unit.tid, unit.index)
            return step(unit)
        r.setup, r.tensor_step = setup, tensor_step
        r.run()
        rows = [u for u in read_jsonl(tmp_path / f"b3-{read}.jsonl") if u.get("kind") == "step"]
        assert rows and all(u["status"] in ("ok", "unfinished") for u in rows), rows
        outs[read], stats[read] = got, dict(r.prefix_cache.stats)
    assert stats["pipelined"]["read_in_place"] > 0 and stats["pipelined"]["restored"] == 0, stats
    common = sorted(set(outs["restore"]) & set(outs["pipelined"]))
    assert len(common) > 2
    assert all(torch.equal(outs["restore"][k], outs["pipelined"][k]) for k in common)
