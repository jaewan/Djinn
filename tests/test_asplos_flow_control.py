"""Admission control must be truthful about what it admits.

This limiter has failed in both directions, and the tests below pin both.

Finding 20: `djinn.persist` of 64 MiB and 256 MiB failed with "Server overloaded,
please retry". Not load -- the server charges one credit per MiB and capped a
client at `max_credits // 4`, so any single request above that cap was
structurally unadmittable and retrying could never help. That made the capacity
half of C3 impossible to measure at all.

Red-team finding 2: the repair clamped the *charge* to the per-client allowance,
which admitted the request but made the limiter blind above that allowance. Four
concurrent 512 MiB requests were all admitted -- 2 GiB in flight -- while the
controller reported itself at capacity. A limiter that under-counts by 20x is
worse than one that refuses, because at least a refusal is visible.

The contract these pin: charge the true size; let one oversized request use the
whole pool when its client has nothing else outstanding; refuse a request larger
than the pool with a distinguishable error rather than a retry suggestion.
"""

import asyncio

import pytest

from djinn.server.flow_control import (
    DEFAULT_MAX_CREDITS,
    FlowController,
    RequestTooLargeError,
)


def test_a_request_larger_than_the_per_client_cap_is_admitted():
    """Finding 20: the case that made 64 MiB of designated state impossible."""

    async def scenario():
        controller = FlowController(max_credits=100)  # per-client allowance 25
        assert await controller.acquire(size=64, client_id="tenant-a", timeout=5.0)
        return controller

    controller = asyncio.run(scenario())
    stats = controller.get_stats()
    # Charged in full, not throttled down to the allowance.
    assert stats["in_flight_credits"] == 64, stats
    assert stats["available_credits"] == 36, stats


def test_the_charge_is_the_true_size_so_the_pool_cannot_be_oversubscribed():
    """Red-team finding 2, the exact reproduction.

    Under the clamping repair all four were admitted and the controller reported
    0 of 100 available while 2 GiB was in flight.
    """

    async def scenario():
        controller = FlowController(max_credits=100)
        admitted = []
        for tenant in ("a", "b", "c", "d"):
            admitted.append(
                await controller.acquire(size=64, client_id=tenant, timeout=0.2)
            )
        return controller, admitted

    controller, admitted = asyncio.run(scenario())
    stats = controller.get_stats()
    # 64 fits once; the rest must wait, because 4 x 64 does not fit 100.
    assert admitted[0] is True, admitted
    assert admitted[1:] == [False, False, False], admitted
    assert stats["in_flight_credits"] == 64, stats
    assert stats["peak_in_flight_credits"] == 64, stats


def test_a_request_larger_than_the_whole_pool_is_refused_distinguishably():
    """Waiting cannot help, so "please retry" would be a lie."""

    async def scenario():
        controller = FlowController(max_credits=100)
        with pytest.raises(RequestTooLargeError, match="waiting cannot help"):
            await controller.acquire(size=512, client_id="tenant-a", timeout=5.0)
        return controller

    controller = asyncio.run(scenario())
    stats = controller.get_stats()
    assert stats["rejected_too_large"] == 1, stats
    # A refused request must consume nothing.
    assert stats["available_credits"] == 100, stats


def test_one_client_cannot_exceed_its_allowance_across_several_requests():
    """The allowance still constrains concurrency; only a lone request may exceed it."""

    async def scenario():
        controller = FlowController(max_credits=100)  # allowance 25
        first = await controller.acquire(size=20, client_id="tenant-a", timeout=0.2)
        # 20 + 20 > 25, and the client already has something outstanding, so the
        # single-oversized-request exemption does not apply.
        second = await controller.acquire(size=20, client_id="tenant-a", timeout=0.2)
        # A different tenant is unaffected: this is per-client, not global.
        other = await controller.acquire(size=20, client_id="tenant-b", timeout=0.2)
        return first, second, other

    assert asyncio.run(scenario()) == (True, False, True)


def test_the_oversized_exemption_applies_only_to_a_lone_request():
    """Otherwise one client could hold the pool with several oversized requests."""

    async def scenario():
        controller = FlowController(max_credits=100)  # allowance 25
        first = await controller.acquire(size=40, client_id="tenant-a", timeout=0.2)
        second = await controller.acquire(size=40, client_id="tenant-a", timeout=0.2)
        return first, second

    assert asyncio.run(scenario()) == (True, False)


def test_acquire_and_release_are_symmetric():
    """Capacity must return exactly to its starting point."""

    async def scenario():
        controller = FlowController(max_credits=100)
        before = controller.get_stats()["available_credits"]
        assert await controller.acquire(size=64, client_id="tenant-a", timeout=5.0)
        await controller.release(size=64, client_id="tenant-a")
        # A second identical request must still fit, which it cannot if capacity drifted.
        assert await controller.acquire(size=64, client_id="tenant-b", timeout=5.0)
        return before, controller

    before, controller = asyncio.run(scenario())
    stats = controller.get_stats()
    assert stats["available_credits"] == before - 64, stats
    assert stats["active_clients"] == 1, stats


def test_a_waiting_request_is_admitted_when_credits_come_back():
    """Backpressure must actually release, not just refuse."""

    async def scenario():
        controller = FlowController(max_credits=100)
        assert await controller.acquire(size=80, client_id="holder", timeout=1.0)

        waiter = asyncio.create_task(
            controller.acquire(size=80, client_id="waiter", timeout=5.0)
        )
        await asyncio.sleep(0.05)
        assert not waiter.done(), "should still be waiting"

        await controller.release(size=80, client_id="holder")
        assert await waiter is True
        return controller

    controller = asyncio.run(scenario())
    assert controller.get_stats()["in_flight_credits"] == 80


def test_timed_out_acquire_does_not_leak_credits():
    """A failed acquire used to retire the credits it had already taken."""

    async def scenario():
        controller = FlowController(max_credits=8)  # allowance 2
        for _ in range(8):
            assert await controller.acquire(size=1, timeout=5.0)
        assert controller.get_stats()["available_credits"] == 0

        # Must fail, and must not consume anything on the way out.
        assert not await controller.acquire(size=2, client_id="tenant-a", timeout=0.2)

        for _ in range(8):
            await controller.release(size=1)
        return controller

    controller = asyncio.run(scenario())
    stats = controller.get_stats()
    assert stats["available_credits"] == 8, stats
    # Provable by use: the full pool is acquirable again.
    assert asyncio.run(controller.acquire(size=8, client_id="tenant-b", timeout=1.0))


def test_over_release_cannot_inflate_capacity():
    """Releasing more than is outstanding would permanently grow the pool."""

    async def scenario():
        controller = FlowController(max_credits=100)
        assert await controller.acquire(size=10, client_id="tenant-a", timeout=1.0)
        await controller.release(size=10, client_id="tenant-a")
        await controller.release(size=10, client_id="tenant-a")  # buggy double release
        return controller

    controller = asyncio.run(scenario())
    assert controller.get_stats()["available_credits"] == 100


def test_disconnect_returns_a_clients_in_flight_credits():
    async def scenario():
        controller = FlowController(max_credits=100)
        assert await controller.acquire(size=30, client_id="gone", timeout=1.0)
        await controller.reset_client_credits("gone")
        return controller

    controller = asyncio.run(scenario())
    stats = controller.get_stats()
    assert stats["available_credits"] == 100, stats
    assert stats["active_clients"] == 0, stats


@pytest.mark.parametrize("size", [0, -5])
def test_nonpositive_sizes_are_treated_as_one_credit(size):
    """Defensive: a zero or negative charge must not corrupt accounting."""

    async def scenario():
        controller = FlowController(max_credits=100)
        assert await controller.acquire(size=size, client_id="tenant-a", timeout=5.0)
        await controller.release(size=size, client_id="tenant-a")
        return controller

    controller = asyncio.run(scenario())
    assert controller.get_stats()["available_credits"] == 100


def test_the_default_budget_admits_a_realistic_state_payload():
    """The pool must be sized for the workload the paper actually runs.

    The measured capacity arm designates 512 MiB of state in one request. A default
    budget below that makes it permanently unadmittable, which is what turned
    finding 20 into a wall rather than a queue.
    """
    controller = FlowController()
    assert controller.max_credits >= 512, controller.get_stats()
    assert controller.max_credits == DEFAULT_MAX_CREDITS
    assert asyncio.run(controller.acquire(size=512, client_id="a", timeout=1.0))
