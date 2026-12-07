import asyncio
from dataclasses import replace
from hashlib import sha256
import json
from time import monotonic_ns
from types import SimpleNamespace

import pytest

from experiments.backing_actions.contract import Backing, Move, Placement, StaleBacking
from experiments.backing_actions.queue import Offer, Queue, choose_moves


@pytest.mark.parametrize("changed", ["sam", "llama"])
def test_run_refuses_a_changed_oracle_before_device_setup(tmp_path, monkeypatch, changed):
    from experiments.backing_actions import study

    refs = {name: tmp_path / name for name in ("sam", "llama")}
    for name, path in refs.items():
        path.write_text(name)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({f"{name}_oracle_sha256": sha256(path.read_bytes()).hexdigest()
                                    for name, path in refs.items()}))
    refs[changed].write_text("different device reference")
    monkeypatch.setattr(study, "configure", lambda *args: pytest.fail("device setup preceded reference verification"))
    args = SimpleNamespace(manifest=manifest, sam_oracle=refs["sam"], llama_oracle=refs["llama"], cap=16.5)
    with pytest.raises(ValueError, match="reference frozen in the manifest"):
        asyncio.run(study.run(args))


class Donor:
    def __init__(self, key, size, driver_delta, sample):
        self.state = Backing(key, (1,), "gpu", size, 2)
        self.driver_delta = driver_delta
        self.sample = sample
        self.calls = 0

    def backing(self):
        return self.state

    def moves(self):
        if self.state.placement == "gpu" and not self.state.borrowers:
            return (Move(self.state, "absent", 3, 90, 0, 0, self.move),)
        return ()

    async def move(self):
        self.calls += 1
        self.sample["allocated"] -= self.state.size
        self.sample["driver_free"] += self.driver_delta
        self.state = replace(self.state, placement="absent")


def test_prefers_park_when_deadlines_fit_and_discards_when_reactive():
    source = Backing("maps", (1,), "gpu", 120, 2)
    drop = Move(source, "absent", 8, 80, 0, 0, None)
    park = Move(source, "cpu", 130, 46, 0, 120, None)
    query = Offer("query", 450, 515, 7, 0, frozenset({"maps"}), None)
    reuse = [(query, 58)]
    assert choose_moves([drop, park], 40, 120, reuse, service_slack=192, advance=True) == (park,)
    assert choose_moves([drop, park], 40, 120, reuse, service_slack=17) == (drop,)
    assert not choose_moves([drop, park], 121, 120, reuse, service_slack=192)
    assert choose_moves([drop, park], 40, 119, reuse, service_slack=192) == (drop,)


def test_physical_headroom_not_logical_retirement_decides_admission():
    sample = {"allocated": 100, "driver_free": 10}
    stuck = Donor("a", 50, 0, sample)
    returns = Donor("b", 50, 40, sample)
    placement = Placement(sample.copy, lambda: 0)
    placement.enroll(stuck)
    placement.enroll(returns)
    queue = Queue(placement, mode="local", margin=0)

    async def execute():
        queue.origin = monotonic_ns()
        offer = Offer("decode", 0, 10**10, 0, 50, frozenset(), None)
        assert await queue._capacity(offer, [offer], 40)
        assert [r["driver_delta"] for r in placement.receipts] == [0, 40]
        assert [r["allocated_delta"] for r in placement.receipts] == [50, 50]

    asyncio.run(execute())


def test_no_credit_and_no_provider_call_when_authority_or_borrow_changes():
    sample = {"allocated": 100, "driver_free": 10}
    provider = Donor("maps", 50, 50, sample)
    placement = Placement(sample.copy, lambda: 0)
    placement.enroll(provider)
    (move,) = provider.moves()
    original = provider.state

    async def execute():
        for state in (replace(original, version=(2,)), replace(original, borrowers=1)):
            provider.state = state
            with pytest.raises(StaleBacking):
                await placement.apply(move)
        assert provider.calls == 0 and placement.receipts == []

    asyncio.run(execute())


def test_bounded_plan_combines_distinct_backings():
    source = Backing("maps", (1,), "gpu", 50, 2)
    left = Move(source, "absent", 3, 90, 0, 0, None)
    alternate = Move(source, "cpu", 4, 40, 0, 50, None)
    right = Move(replace(source, key="frames"), "absent", 5, 90, 0, 0, None)
    assert not choose_moves([left, alternate], 75, 100, [], service_slack=20)
    assert choose_moves([left, alternate, right], 75, 100, [], service_slack=20) == (left, right)


@pytest.mark.parametrize("driver_delta", [0, 40])
def test_allocator_trim_only_replaces_donor_with_observed_headroom(driver_delta):
    sample = {"allocated": 100, "driver_free": 10}
    provider = Donor("maps", 50, 50, sample)
    placement = Placement(sample.copy, lambda: 0)
    placement.enroll(provider)

    async def trim(target):
        before = sample["driver_free"]
        sample["driver_free"] += driver_delta
        return dict(before=before, after=sample["driver_free"], unused=40, target=target)

    queue = Queue(placement, mode="local", margin=0, trim_cache=trim)

    async def execute():
        queue.origin = monotonic_ns()
        offer = Offer("decode", 0, 10**10, 0, 50, frozenset(), None)
        assert await queue._capacity(offer, [offer], 40)
        assert queue.events[0]["event"] == "cache_trim"
        assert provider.calls == int(driver_delta == 0)
        assert sample["driver_free"] >= 50

    asyncio.run(execute())


def test_resident_urgent_offer_can_finish_at_a_primary_cut():
    sample = {"allocated": 100, "driver_free": 50}
    placement = Placement(sample.copy, lambda: 0)
    queue = Queue(placement, mode="joint", margin=0, interleave=True)
    order = []

    async def execute():
        release = asyncio.Event()

        async def primary():
            order.append("primary-start")
            await asyncio.wait_for(release.wait(), timeout=1)
            order.append("primary-end")
            return {"status": "ok"}

        async def urgent():
            order.append("urgent-end")
            release.set()
            return {"status": "ok"}

        offers = [Offer("primary", 0, 10**9, 0, 10, frozenset(), primary, yieldable=True),
                  Offer("urgent", 15_000_000, 5 * 10**8, 0, 10, frozenset(), urgent)]
        results = await queue.run(offers)
        assert order == ["primary-start", "urgent-end", "primary-end"]
        assert results["urgent"]["dispatch_ns"] >= offers[1].ready_ns

    asyncio.run(execute())


def test_utility_defers_a_speculation_that_saves_no_predicted_deadline():
    ms = 1_000_000
    sample = {"allocated": 100, "driver_free": 10}
    provider = Donor("maps", 50, 50, sample)
    placement = Placement(sample.copy, lambda: 0)
    placement.enroll(provider)
    queue = Queue(placement, mode="utility", margin=0)

    async def execute():
        queue.origin = monotonic_ns()
        donor_read = Offer("read", 50 * ms, 110 * ms, 10 * ms, 0, frozenset({"maps"}), None)
        consumer = Offer("decode", 100 * ms, 180 * ms, 60 * ms, 40, frozenset(), None, announced_ns=0)
        assert not await queue._capacity(consumer, [consumer, donor_read], 30, advance=True)
        assert queue.events[0]["event"] == "defer" and provider.calls == 0

    asyncio.run(execute())
