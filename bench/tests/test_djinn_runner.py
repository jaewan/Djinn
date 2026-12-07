"""Djinn runner: worker configuration and refusals (CPU only; the GPU smoke runs it for real)."""
import pytest

from runners.djinn import runner as djinn


def test_worker_environment_is_a_named_v1_profile_with_activations_and_no_launch_thread(tmp_path):
    env = djinn.worker_environment("/src", tmp_path)
    assert env["DJINN_DEPLOYMENT_PROFILE"] == "model-v1" and env["DJINN_REQUEST_LIFETIME_V1"] == "1"
    assert env["DJINN_REQUIRE_NAMED_PROFILE"] == "1" and env["DJINN_LAUNCH_THREAD"] == "0"
    assert env["DJINN_V1_ACTIVATION_DIRECTIVES"] == "1" and env["DJINN_REMOTE_TENSOR"] == "0"
    assert djinn.worker_environment("/src", tmp_path, launch_thread=True)["DJINN_LAUNCH_THREAD"] == "1"
    assert env["PILOT_REQUEST_LOG"].endswith("request-log.jsonl")


def test_value_prefix_matches_the_server():
    # Read the integration source directly: the main Djinn_asplos tree (an
    # ancestor of this directory) may shadow it on sys.path in tests.
    import os
    from pathlib import Path
    src = Path(os.environ.get("DJINN_INTEGRATION_SOURCE", Path(__file__).resolve().parents[2]))
    text = (src / "djinn/server/activation_hooks.py").read_text()
    assert f'VALUE_INPUT_PREFIX = "{djinn.VALUE_PREFIX}"' in text


def test_generated_ids_parsing():
    assert djinn._generated_ids({"generation": {"generated_ids": [5, 6]}}) == [5, 6]
    for bad in ({}, {"generation": {}}, {"generation": {"generated_ids": []}}, None):
        with pytest.raises(RuntimeError):
            djinn._generated_ids(bad)


def test_last_position_head_is_opt_in(tmp_path):
    assert "DJINN_LAST_POSITION_HEAD" not in djinn.worker_environment("/src", tmp_path)
    assert djinn.worker_environment("/src", tmp_path, last_position_head=True)["DJINN_LAST_POSITION_HEAD"] == "1"


def test_text_region_and_margin_are_configurable(tmp_path):
    env = djinn.worker_environment("/src", tmp_path)
    assert env["GENIE_VMU_TEXT_CAP_GB"] == "16.0" and "DJINN_HBM_SAFETY_MARGIN_BYTES" not in env
    env = djinn.worker_environment("/src", tmp_path, text_cap_gb=15.05, hbm_margin_gb=1.0)
    assert env["GENIE_VMU_TEXT_CAP_GB"] == "15.05" and env["DJINN_HBM_SAFETY_MARGIN_BYTES"] == str(1 << 30)


def test_persistent_host_tier_holds_parked_captures(tmp_path):
    # nsweep_20261206 hard-coded 0.5 GB, so 32 x 128 MiB of captures could not park and
    # stayed on the GPU. The tier is a cap (filled on demand), sized per run.
    env = djinn.worker_environment("/src", tmp_path)
    assert float(env["DJINN_PERSISTENT_HOST_CAPACITY_GB"]) >= 64 * 128 / 1024
    env = djinn.worker_environment("/src", tmp_path, host_pool_gb=40.0, persistent_host_gb=16.0)
    assert env["DJINN_PERSISTENT_HOST_CAPACITY_GB"] == "16.0"
    # The worker-wide host payload budget grows with the tier, keeping the other headroom.
    assert int(env["DJINN_HOST_PAYLOAD_LIMIT_BYTES"]) == (40 + 16 + 24) * (1 << 30)


def test_link_routes_client_traffic_through_the_proxy(monkeypatch):
    # Phase signals are client traffic: with an emulated link they go to the proxy port.
    seen = []
    r = object.__new__(djinn.DjinnRunner)
    r.port, r.client_port, r.config = 1111, 2222, {}
    r._ser = type("S", (), {"serialize_request": staticmethod(lambda x: x),
                            "deserialize_response": staticmethod(lambda b: b)})
    r._mt = type("M", (), {"SIGNAL_PHASE": 7})
    monkeypatch.setattr(djinn, "raw_rpc", lambda port, kind, body, timeout=None: seen.append((port, body)) or (kind, {"ok": 1}))
    r._phase("t0", "IO_WAIT")
    r.config["idle_placement"] = "auto"
    r._phase("t0", "IO_WAIT")
    r._phase("t0", "COMPUTE")
    assert [port for port, _ in seen] == [2222] * 3
    assert [body.get("kv_park") for _, body in seen] == [None, "auto", None]

    captured = {}

    class Fake:
        def __init__(self, trace, out, cfg):
            captured.update(cfg)

        def run(self):
            pass
    monkeypatch.setattr(djinn, "DjinnRunner", Fake)
    djinn.main(["--trace", "t", "--out", "o", "--source", "/s", "--link-mbps", "1000", "--link-latency-ms", "0.1"])
    assert captured["link_mbps"] == 1000.0 and captured["link_latency_ms"] == 0.1
    djinn.main(["--trace", "t", "--out", "o", "--source", "/s"])
    assert captured["link_mbps"] is None


def test_chaos_crash_picks_a_deterministic_fraction_after_k_steps():
    from types import SimpleNamespace
    pick = lambda frac, tid, k: djinn.DjinnRunner.crashed(
        SimpleNamespace(config={"chaos_crash_frac": frac, "chaos_crash_after": 3}),
        SimpleNamespace(tid=tid, index=k))
    tids = [f"t{i:02d}" for i in range(400)]
    chosen = [t for t in tids if pick(0.25, t, 3)]
    assert 0.18 < len(chosen) / len(tids) < 0.32
    assert all(not pick(0.25, t, 2) for t in tids)          # never before step k
    assert chosen == [t for t in tids if pick(0.25, t, 9)]  # the same tenants at every later step
    assert not any(pick(0.0, t, 9) for t in tids)


def test_live_tenants_renew_their_leases_and_a_crashed_one_stops(monkeypatch):
    import asyncio
    import threading
    from types import SimpleNamespace
    renewed = []

    class Coord:
        async def renew_remote_state_session(self, sid, epoch=None):
            renewed.append((sid, epoch))
            return True

    r = SimpleNamespace(config={"chaos_crash_frac": 1.0, "chaos_crash_after": 2}, sid={},
                        live=set(), live_lock=threading.Lock(), coord=Coord(),
                        renewals={"ok": 0, "refused": 0, "error": 0}, done=[])
    r.crashed = lambda unit: djinn.DjinnRunner.crashed(r, unit)
    r.complete = lambda unit, status, end, **kw: r.done.append((unit.tid, status))
    ran = []
    r._step = lambda unit: ran.append(unit.tid)
    r._guarded = lambda unit, coro: asyncio.sleep(0)
    r.clock = lambda: 0.0

    async def drive():
        r.loop = asyncio.get_running_loop()
        with monkeypatch.context() as patch:
            patch.setattr(asyncio, "run_coroutine_threadsafe", lambda coro, loop: coro.close())
            djinn.DjinnRunner.on_ready(r, SimpleNamespace(tid="t00", index=0, kind="step"))
            djinn.DjinnRunner.on_ready(r, SimpleNamespace(tid="t01", index=0, kind="step"))
            djinn.DjinnRunner.on_ready(r, SimpleNamespace(tid="t01", index=2, kind="step"))  # crashes
        task = asyncio.ensure_future(djinn.DjinnRunner._renew_leases(r, 0.04))
        await asyncio.sleep(0.05)
        task.cancel()

    asyncio.run(drive())
    assert r.done == [("t01", "abandoned")]
    assert renewed and set(renewed) == {("t00", 1)}
    assert r.renewals["ok"] == len(renewed)
