import asyncio
from dataclasses import replace
from time import monotonic_ns

import pytest

from experiments.backing_actions.contract import Backing, Move, Placement, StaleBacking
from experiments.backing_actions.queue import Offer, Queue, choose_moves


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
