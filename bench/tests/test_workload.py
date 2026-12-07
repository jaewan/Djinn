import json

import pytest

from workload.generate import DEFAULTS, classes, generate, main, merge
from workload.trace import load_trace


def units(lines, tid=None):
    return [x for x in lines if x["kind"] in ("turn", "step") and (tid is None or x["tenant"] == tid)]


def test_deterministic_and_header_records_params():
    a, b = generate("A", 8, 1), generate("A", 8, 1)
    assert a == b
    assert generate("A", 8, 2) != a
    h = a[0]
    assert h["kind"] == "header" and h["lineage"] == "A" and h["n_tenants"] == 8 and h["seed"] == 1
    assert h["params"]["agent"]["pause_mixture"] == DEFAULTS["agent"]["pause_mixture"]
    assert h["generator"].startswith("workload.generate@") and "llama3-8b" in h["models"]


def test_nested_across_n():
    """Tenant i is identical in the N and N+k traces (common random numbers across load points)."""
    small, big = generate("B", 4, 3), generate("B", 9, 3)
    tenants_small = [x for x in small[1:]]
    assert tenants_small == big[1:1 + len(tenants_small)]


def test_class_mix():
    p = merge(DEFAULTS, {})
    assert classes("A", 4, p) == ["agent:llama3-8b"] * 3 + ["tensor:llama3-8b"]
    c = classes("A", 8, p)
    assert c.count("tensor:llama3-8b") == 1 and c.count("tensor_stateful:llama3-8b") == 1
    cb = classes("B", 12, p)
    agents = [x for x in cb if x.startswith("agent")]
    assert abs(agents.count("agent:llama3-8b") - agents.count("agent:llama2-7b")) <= 1
    assert sum(x.endswith("tinyllama-1.1b") for x in cb) == 3


def test_agent_turns_respect_cap_and_ranges():
    lines = generate("B", 12, 5, {"duration_s": 2000})
    hdr = lines[0]
    for t in [x for x in lines if x["kind"] == "tenant" and x["type"] == "agent"]:
        cap = hdr["params"]["agent"]["context"][t["model"]]["cap"]
        turns = units(lines, t["tenant"])
        assert turns[0]["pause_before_s"] == 0 and turns[0]["context_before_tokens"] == t["context_tokens"]
        for prev, cur in zip(turns, turns[1:]):
            grown = prev["context_before_tokens"] + prev["new_input_tokens"] + prev["output_tokens"]
            assert cur["context_before_tokens"] in (grown, t["context_tokens"])  # grows or resets
        for u in turns:
            assert 50 <= u["output_tokens"] <= 500
            assert u["context_before_tokens"] + u["new_input_tokens"] + u["output_tokens"] <= cap
        assert sum(u["pause_before_s"] for u in turns) + t["start_s"] <= 2000


def test_pause_mixture_has_human_scale_pauses():
    lines = generate("A", 30, 1, {"duration_s": 5000})
    pauses = [u["pause_before_s"] for u in units(lines) if u["kind"] == "turn" and u["turn"] > 0]
    long = sum(p > 20 for p in pauses) / len(pauses)
    assert 0.05 < long < 0.15  # ~10% human component


def test_tensor_steps():
    lines = generate("A", 8, 1)
    for t in [x for x in lines if x["kind"] == "tenant" and x["type"] == "tensor"]:
        steps = units(lines, t["tenant"])
        stateful = t["class"].startswith("tensor_stateful")
        assert t["class"].endswith(":llama3-8b")
        assert all((s["stateful_prefix_tokens"] > 0) == stateful for s in steps)
        assert t["context_tokens"] == steps[0]["stateful_prefix_tokens"]
        assert all(8 <= s["hook_layer"] <= 24 and s["capture"] in ("output", "patch") for s in steps)


def test_output_distribution_configurable_and_isolated():
    lines = generate("A", 4, 1, {"agent": {"output_tokens": {"dist": "fixed", "value": 100}}})
    assert {u["output_tokens"] for u in units(lines) if u["kind"] == "turn"} == {100}
    iso = generate("A", 99, 1, isolated="tensor_stateful:llama3-8b")
    assert iso[0]["n_tenants"] == 1 and iso[0]["isolated"] == "tensor_stateful:llama3-8b"
    assert [x["class"] for x in iso if x["kind"] == "tenant"] == ["tensor_stateful:llama3-8b"]


def test_poisson_arrivals():
    lines = generate("A", 20, 1, {"arrival": {"mode": "poisson", "rate_per_s": 0.1}})
    starts = [x["start_s"] for x in lines if x["kind"] == "tenant"]
    assert starts == sorted(starts) and starts[-1] > 50


def test_cli_roundtrip(tmp_path):
    out = tmp_path / "t.jsonl"
    main(["--lineage", "A", "--n", "4", "--seed", "1", "--duration", "60", "--warmup", "10", "--out", str(out)])
    h, tenants, us = load_trace(out)
    assert h["duration_s"] == 60 and h["warmup_s"] == 10 and len(tenants) == 4
    assert all(len(v) > 0 for v in us.values())
    assert json.loads(out.read_text().splitlines()[0])["kind"] == "header"


@pytest.mark.skipif(not __import__("pathlib").Path(
    __import__("workload.models", fromlist=["model_path"]).model_path("tinyllama-1.1b")).is_dir(),
    reason="local TinyLlama tokenizer not available")
def test_real_text_ids(tmp_path, monkeypatch):
    # A deterministic prose corpus (paragraphs > 300 characters, as TextIds keeps).
    words = ("the shared accelerator keeps one copy of the model weights while each tenant "
             "owns its own cached state and the runtime moves that state between device and host").split()
    paras = [" ".join(words[(i + j) % len(words)] for j in range(90)) + "." for i in range(400)]
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("\n\n".join(paras))
    monkeypatch.setenv("DJINN_BENCH_TEXT", str(corpus))
    lines = generate("B", 4, 1, {"duration_s": 30}, isolated="tensor_stateful:tinyllama-1.1b", real_text=True)
    t = lines[1]
    assert len(t["context_token_ids"]) == t["context_tokens"]
    s = lines[2]
    assert len(s["input_token_ids"]) == s["input_tokens"] and max(s["input_token_ids"]) < 32000
    assert lines == generate("B", 4, 1, {"duration_s": 30}, isolated="tensor_stateful:tinyllama-1.1b",
                             real_text=True)
