from itertools import permutations
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calculate import orders, replay, solve


def test_all_legal_serial_dispatch_orders():
    assert set(orders()) == {"".join(p) for p in permutations("AAABBBB")}


def test_relative_deadlines_close_and_release():
    cost = {"A":[5, 5, 100], "B":[1, 1, 1, 100]}
    releases = {"alice":20, "bob":0}
    assert replay("BBBAABA", releases, cost) == {
        "order":"BBBAABA", "worst_ms":10, "alice_ms":10, "bob_ms":3}
    assert replay("AAABBBB", releases, cost)["bob_ms"] == 133


def test_model_respects_memory_and_work_bound():
    for block in (1, 2):
        restricted = solve("djinn", "short_idle", 860, block)
        assert restricted["order_count"] == 1 and restricted["best"]["order"] == "AAABBBB"
        high = solve("djinn", "short_idle", 1050, block)
        assert high["order_count"] == 35
        assert abs(high["best"]["worst_ms"] - high["overlap_lower_bound_ms"]) < 1e-6
        assert high["fixed_oracle_win"] is False and high["best"]["worst_ms"] <= 1500
