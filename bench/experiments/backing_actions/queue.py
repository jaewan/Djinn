"""Deadline scheduling over application requests and provider placement offers."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from itertools import combinations
from time import monotonic_ns

from djinn.server.gpu_reservation import GpuReservationRejected
from experiments.backing_actions.contract import StaleBacking


@dataclass(frozen=True)
class Offer:
    key: str
    ready_ns: int
    deadline_ns: int
    duration_ns: int
    demand: int | Callable[[], int]
    needs: frozenset[str]
    run: Callable[[], Awaitable[dict]]
    after: frozenset[str] = frozenset()
    announced_ns: int | None = None
    yieldable: bool = False


def predicted_misses(moves, reuse, service_slack):
    restores = {move.source.key: move.recover_ns for move in moves}
    return int(sum(move.cost_ns for move in moves) > service_slack) + sum(
        sum(restores.get(key, 0) for key in other.needs) > slack for other, slack in reuse
    )


def choose_moves(candidates, shortfall, host_free, reuse, *, service_slack, advance=False):
    """Choose a bounded, non-overlapping set. Actual admission rechecks memory."""
    ordered = sorted(candidates, key=lambda move: (move.cost_ns, move.source.key, move.destination))
    best = None
    for n in (1, 2):
        for subset in combinations(ordered, n):
            keys = {move.source.key for move in subset}
            if len(keys) != n or sum(move.estimated_return for move in subset) < shortfall:
                continue
            if sum(move.host_bytes for move in subset) > host_free:
                continue
            cost = sum(move.cost_ns for move in subset)
            if advance and cost > service_slack:
                continue
            misses = predicted_misses(subset, reuse, service_slack)
            recovery = sum(move.recover_ns for move in subset if any(move.source.key in other.needs for other, _ in reuse))
            result = (misses, cost + recovery, n, sum(move.estimated_return for move in subset))
            if best is None or result < best[0]:
                best = (result, subset)
    return best[1] if best else ()


class Queue:
    def __init__(self, placement, *, mode, margin, headroom=None, trim_cache=None, interleave=False):
        if mode not in {"joint", "local", "utility"}:
            raise ValueError(f"unknown scheduling mode {mode!r}")
        self.placement = placement
        self.mode = mode
        self.margin = margin
        self.headroom = headroom or (lambda: 0)
        self.trim_cache = trim_cache
        self.interleave = interleave
        self.events = []

    def _free(self):
        return self.placement.sample()["driver_free"] - self.margin

    @staticmethod
    def _demand(offer):
        return offer.demand() if callable(offer.demand) else offer.demand

    async def _capacity(self, offer, pending, shortfall, *, advance=False):
        target = self._free() + shortfall
        if shortfall > 0 and self.trim_cache is not None:
            started = monotonic_ns()
            trim = await self.trim_cache(target + self.margin)
            if trim is not None:
                self.events.append(dict(event="cache_trim", offer=offer.key, advance=advance,
                                        ns=started, duration_ns=monotonic_ns() - started, **trim))
            shortfall = target - self._free()
        tried = set()
        for _ in range(len(self.placement.providers)):
            if shortfall <= 0:
                return True
            now = monotonic_ns() - self.origin
            visible = [other for other in pending if other is not offer and
                       (other.ready_ns <= now or other.announced_ns is not None and other.announced_ns <= now)]
            reuse = [(other, max(0, other.deadline_ns - max(other.ready_ns, now) - other.duration_ns))
                     for other in visible]
            # Moving a backing now would force a round trip before the
            # future request for which we are making room.
            earlier_use = {key for other in visible if other.ready_ns < offer.ready_ns for key in other.needs}
            free = self._free()
            donors = [move for move in self.placement.moves() if move.estimated_return and
                      move.gpu_bytes <= free and move.source.key not in offer.needs | tried]
            available = [move for move in donors if not advance or move.source.key not in earlier_use]
            service_slack = offer.deadline_ns - now - offer.duration_ns
            host_free = self.placement.available_host()
            plan = choose_moves(available, shortfall, host_free, reuse,
                                service_slack=service_slack, advance=advance)
            if not plan:
                return False
            if advance and any(move.source.key in other.needs and move.recover_ns > slack
                               for move in plan for other, slack in reuse
                               if other.ready_ns < offer.deadline_ns + move.recover_ns):
                # A speculative move with known collateral damage can be
                # reconsidered at dispatch using the then-current state.
                return False
            if advance and self.mode == "utility":
                dispatch = max(now, offer.ready_ns)
                remaining = [(other, max(0, other.deadline_ns - max(other.ready_ns, dispatch) - other.duration_ns))
                             for other in visible if max(other.ready_ns, now) + other.duration_ns > dispatch]
                wait_slack = offer.deadline_ns - dispatch - offer.duration_ns
                wait_plan = choose_moves(donors, shortfall, host_free, remaining, service_slack=wait_slack)
                wait_misses = predicted_misses(wait_plan, remaining, wait_slack) if wait_plan else 1
                if predicted_misses(plan, reuse, service_slack) >= wait_misses:
                    self.events.append({"event": "defer", "offer": offer.key, "ns": monotonic_ns(),
                                        "wait_misses": wait_misses})
                    return False
            move = plan[0]
            tried.add(move.source.key)
            self.events.append({"event": "reclaim", "offer": offer.key, "key": move.source.key,
                                "destination": move.destination, "shortfall": shortfall, "advance": advance,
                                "driver_headroom": free, "ns": monotonic_ns()})
            try:
                await self.placement.apply(move)
            except (StaleBacking, GpuReservationRejected):
                continue
            shortfall = target - self._free()
        return shortfall <= 0

    async def _execute(self, offer, pending):
        for key in sorted(offer.needs):
            state = self.placement.backing(key)
            if state.placement == "gpu":
                continue
            moves = [move for move in self.placement.providers[key].moves() if move.destination == "gpu"]
            if not moves:
                return {"status": "unavailable"}
            move = min(moves, key=lambda item: item.cost_ns)
            await self._capacity(offer, pending, move.gpu_bytes + self.headroom() - self._free())
            await self.placement.apply(move)
        await self._capacity(offer, pending, self._demand(offer) + self.headroom() - self._free())
        try:
            return await offer.run()
        except GpuReservationRejected as error:
            shortfall = error.required_bytes + error.safety_margin_bytes - error.free_bytes
            if shortfall <= 0 or not await self._capacity(offer, pending, shortfall):
                raise
            return await offer.run()

    async def _deliver(self, offer, pending, *, resident_only=False):
        dispatch = monotonic_ns() - self.origin
        try:
            reply = await offer.run() if resident_only else await self._execute(offer, pending)
        except GpuReservationRejected as error:
            reply = error.response()
        except StaleBacking:
            reply = {"status": "stale_backing"}
        return dict(reply, dispatch_ns=dispatch, delivered_ns=monotonic_ns() - self.origin,
                    offered_ns=offer.ready_ns, deadline_ns=offer.deadline_ns)

    async def _dispatch(self, offer, pending, committed, results):
        if not self.interleave or not offer.yieldable:
            return await self._deliver(offer, pending)
        # The simulator wakes at the independent input's arrival. It never
        # admits the request early or reclaims state from an active operation.
        other = min((item for item in pending if item is not offer and item.after <= committed
                     and item.deadline_ns < offer.deadline_ns and not item.needs & offer.needs),
                    key=lambda item: item.ready_ns, default=None)
        if other is None:
            return await self._deliver(offer, pending)
        async with asyncio.TaskGroup() as work:
            primary = work.create_task(self._deliver(offer, pending))
            wait = max(0, self.origin + other.ready_ns - monotonic_ns()) / 1e9
            await asyncio.wait({primary}, timeout=wait)
            if (not primary.done() and self._free() >= self._demand(other) + self.headroom()
                    and all(self.placement.backing(key).placement == "gpu" for key in other.needs)):
                self.events.append(dict(event="interleave", offer=other.key, primary=offer.key, ns=monotonic_ns()))
                result = await self._deliver(other, pending, resident_only=True)
                results[other.key] = result
                pending.remove(other)
                if result["status"] == "ok":
                    committed.add(other.key)
        return primary.result()

    async def run(self, offers, hooks=()):
        origin = self.origin = monotonic_ns()
        pending = list(offers)
        committed = set()
        tried_notices = set()
        results = {}
        events = sorted(hooks, key=lambda event: event[0])
        while pending:
            now = monotonic_ns() - origin
            if events and events[0][0] <= now:
                _, callback = events.pop(0)
                await callback()
                continue
            eligible = [offer for offer in pending if offer.after <= committed]
            ready = [offer for offer in eligible if offer.ready_ns <= now]
            if ready:
                def priority(item):
                    due = item.deadline_ns - (item.duration_ns if self.mode != "local" else 0)
                    return due, item.ready_ns, item.key

                offer = min(ready, key=priority)
                reply = results[offer.key] = await self._dispatch(offer, pending, committed, results)
                pending.remove(offer)
                if reply["status"] == "ok":
                    committed.add(offer.key)
                continue
            if not eligible:
                break
            wake = min(offer.ready_ns for offer in eligible)
            notices = [offer for offer in eligible if offer.announced_ns is not None
                       and offer.key not in tried_notices]
            if self.mode != "local" and notices:
                known = [offer for offer in notices if offer.announced_ns <= now]
                if known:
                    next_offer = min(known, key=lambda offer: offer.ready_ns)
                    tried_notices.add(next_offer.key)
                    deficit = self._demand(next_offer) + self.headroom() - self._free()
                    if deficit > 0:
                        await self._capacity(next_offer, pending, deficit, advance=True)
                    continue
                wake = min(wake, min(offer.announced_ns for offer in notices))
            if events:
                wake = min(wake, events[0][0])
            await asyncio.sleep(max(0, wake + origin - monotonic_ns()) / 1e9)
        return results
