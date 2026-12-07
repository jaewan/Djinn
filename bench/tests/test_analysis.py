import json

import pytest

from analysis.attainment import analyse, goodput, judge, main, wilson

T0 = 1000.0
REF = {"first": 0.1, "per_token": 0.01, "tensor": 0.5}


def turn(tenant, k, ready, first, end, out=11, status="ok", target=None):
    return {"kind": "turn", "system": "x", "tenant": tenant, "turn": k, "ready": T0 + ready,
            "first": None if first is None else T0 + first, "end": None if end is None else T0 + end,
            "tokens_out": out, "tokens_target": target or out, "status": status}


def step(tenant, k, ready, end, status="ok"):
    return {"kind": "step", "system": "x", "tenant": tenant, "step": k, "ready": T0 + ready,
            "end": None if end is None else T0 + end, "status": status}


def write_log(path, units, n, seed=1, system="sysA", lineage="A", isolated=None, warmup=10.0, stop=100.0,
              tenants=None, footer=True):
    tenants = tenants or {"a0": "agent:m", "x0": "tensor:m"}
    with open(path, "w") as f:
        f.write(json.dumps({"kind": "run", "system": system, "start": T0, "stop": None, "tenants": tenants,
                            "trace_header": {"lineage": lineage, "n_tenants": n, "seed": seed, "warmup_s": warmup,
                                             "isolated": isolated}}) + "\n")
        for u in units:
            f.write(json.dumps({**u, "system": system}) + "\n")
        if footer:
            f.write(json.dumps({"kind": "run_end", "system": system, "start": T0, "stop": T0 + stop,
                                "errors": [], "gpu_peak_allocated_bytes": 123}) + "\n")
    return str(path)


def iso_logs(tmp_path, system="sysA"):
    a = write_log(tmp_path / f"{system}_iso_a.jsonl", [turn("a0", 0, 5, 5.5, 6.0),  # warm-up: ignored
                                                        turn("a0", 1, 20, 20.1, 20.2),
                                                        turn("a0", 2, 30, 30.1, 30.2)],
                  1, system=system, isolated="agent:m", tenants={"a0": "agent:m"})
    x = write_log(tmp_path / f"{system}_iso_x.jsonl", [step("x0", 0, 20, 20.5), step("x0", 1, 30, 30.5)],
                  1, system=system, isolated="tensor:m", tenants={"x0": "tensor:m"})
    return [a, x]


def test_wilson():
    lo, hi = wilson(9, 10)
    assert lo == pytest.approx(0.5958, abs=1e-3) and hi == pytest.approx(0.9821, abs=1e-3)
    assert wilson(0, 0) == (None, None)
    lo, hi = wilson(10, 10)
    assert hi == pytest.approx(1.0) and lo < 1


def test_judge_components():
    s, stop = 2.0, T0 + 100
    assert judge(turn("a", 0, 20, 20.19, 20.38), REF, s, stop) == "ok"
    assert judge(turn("a", 0, 20, 20.21, 20.4), REF, s, stop) == "first"
    assert judge(turn("a", 0, 20, 20.1, 20.4), REF, s, stop) == "per_token"  # 0.03 per token > 0.02
    assert judge(turn("a", 0, 20, 20.1, 20.1, out=1), REF, s, stop) == "ok"  # single token: no per-token test
    assert judge(step("x", 0, 20, 21.0), REF, s, stop) == "ok"
    assert judge(step("x", 0, 20, 21.01), REF, s, stop) == "tensor"
    for st in ("refused", "error", "oom"):
        assert judge(turn("a", 0, 20, None, None, out=0, status=st), REF, s, stop) == st
        assert judge(step("x", 0, 20, None, status=st), REF, s, stop) == st


def test_judge_unfinished():
    s, stop = 2.0, T0 + 100
    # no first token yet: miss only if already past the first-output SLO (0.2 s)
    assert judge(turn("a", 0, 99.9, None, None, out=0, status="unfinished"), REF, s, stop) == "excluded"
    assert judge(turn("a", 0, 99.7, None, None, out=0, status="unfinished"), REF, s, stop) == "unfinished"
    # first token late already
    assert judge(turn("a", 0, 99.0, 99.5, None, out=3, status="unfinished"), REF, s, stop) == "unfinished"
    # decoding: 101 tokens target -> the average can still meet 0.02 s/token unless stop - first > 2.0 s
    assert judge(turn("a", 0, 98.4, 98.5, None, out=5, status="unfinished", target=101), REF, s, stop) == "excluded"
    assert judge(turn("a", 0, 97.0, 97.1, None, out=50, status="unfinished", target=101), REF, s,
                 T0 + 99.2) == "unfinished"
    assert judge(step("x", 0, 99.5, None, status="unfinished"), REF, s, stop) == "excluded"
    assert judge(step("x", 0, 98.0, None, status="unfinished"), REF, s, stop) == "unfinished"


def test_goodput_definitions():
    curve = [(1, 0.99), (2, 0.90), (3, 0.97), (4, 0.80)]  # non-monotone
    m, i, c = goodput(curve, 0.95)
    assert m == 1 and i == pytest.approx(1 + 0.04 / 0.09) and not c
    assert goodput(curve, 0.85) == (3, pytest.approx(3 + 0.12 / 0.17), False)
    assert goodput([(1, 0.99), (2, 0.995)], 0.95) == (2, 2.0, True)  # censored
    assert goodput([(1, 0.5), (2, 0.99)], 0.95) == (0, None, False)  # smallest fails
    assert goodput([(1, 0.99), (2, None)], 0.95)[0] == 1  # no samples counts as failing
    assert goodput([(2, 0.97), (4, 0.93)], 0.95)[1] == pytest.approx(3.0)


def test_end_to_end_pooling_refusals_unfinished_warmup(tmp_path):
    logs = iso_logs(tmp_path)
    # N=2, seed 1: warm-up unit (excluded), 2 ok, 1 refused, 1 first-miss, 1 unfinished past SLO, 1 excluded
    logs.append(write_log(tmp_path / "n2s1.jsonl", [
        turn("a0", 0, 5, 9, 9.5),  # ready in warm-up: excluded even though it misses
        turn("a0", 1, 20, 20.1, 20.2),
        step("x0", 0, 20, 20.6),
        turn("a0", 2, 30, None, None, out=0, status="refused"),
        turn("a0", 3, 40, 41.0, 41.1),
        step("x0", 1, 95, None, status="unfinished"),
        step("x0", 2, 99.8, None, status="unfinished"),
    ], 2, seed=1))
    logs.append(write_log(tmp_path / "n2s2.jsonl", [turn("a0", 0, 20, 20.1, 20.2), step("x0", 0, 20, 22.0)],
                          2, seed=2))
    logs.append(write_log(tmp_path / "n4s1.jsonl", [turn("a0", 0, 20, 25, 26)], 4, seed=1))
    out = analyse(logs, s_list=[2.0], targets=[0.4])
    refs = {(r["system"], r["class"]): r for r in out["references"]}
    assert refs[("sysA", "agent:m")]["first"] == pytest.approx(0.1)  # warm-up unit excluded from the median
    assert refs[("sysA", "tensor:m")]["tensor"] == pytest.approx(0.5)
    p2 = next(p for p in out["points"] if p["n"] == 2)
    assert p2["seeds"] == [1, 2] and p2["warmup_excluded"] == 1 and p2["unfinished_excluded"] == 1
    assert p2["samples"] == 7 and p2["ok"] == 3
    assert p2["misses"] == {"first": 1, "per_token": 0, "tensor": 1, "refused": 1, "error": 0, "oom": 0,
                            "unfinished": 1}
    assert p2["memory_max"] == {"gpu_peak_allocated_bytes": 123}
    g = out["goodput"][0]
    assert g["goodput"] == 2 and g["n_tested"] == [2, 4] and 2 < g["goodput_interp"] < 4


def test_missing_reference_and_reference_system(tmp_path):
    logs = iso_logs(tmp_path, "ref")
    logs.append(write_log(tmp_path / "b.jsonl", [turn("a0", 0, 20, 20.1, 20.2)], 1, system="sysB"))
    out = analyse(logs, s_list=[2.0])
    assert out["points"] == [] and ["sysB", "agent:m"] in out["missing_references"]
    out = analyse(logs, reference_system="ref", s_list=[2.0])
    assert out["points"][0]["attainment"] == 1.0 and out["points"][0]["reference_system"] == "ref"


def test_crashed_run_without_footer(tmp_path):
    logs = iso_logs(tmp_path)
    logs.append(write_log(tmp_path / "c.jsonl", [turn("a0", 0, 20, 20.1, 20.2),
                                                 turn("a0", 1, 30, None, None, out=0, status="unfinished")],
                          1, footer=False))
    p = analyse(logs, s_list=[2.0])["points"][0]
    assert p["incomplete_runs"] == 1 and p["samples"] == 1  # stop = last timestamp (30): not yet past SLO, excluded


def test_cli_writes_json_and_table(tmp_path, capsys):
    logs = iso_logs(tmp_path)
    logs.append(write_log(tmp_path / "n1.jsonl", [turn("a0", 0, 20, 20.1, 20.2)], 1))
    main(logs + ["--json", str(tmp_path / "s.json"), "--table", str(tmp_path / "t.txt")])
    assert "GOODPUT" in (tmp_path / "t.txt").read_text()
    assert json.load(open(tmp_path / "s.json"))["goodput"]
    assert "ATTAINMENT" in capsys.readouterr().out
