"""Release a frozen trace on wall-clock time while each tenant processes its offers in order."""
import asyncio

from runners.h2_followup import FollowupRunner


class FixedArrivals:
    """Schedule against the offered trace clock, independent of earlier completions."""
    def schedule(self, tid, k, ready):
        if k:
            return  # all offers were enqueued when the trace started
        for i in range(len(self.units[tid])):
            if i:
                ready += self.gap_before(tid, i)
            if ready > self.t_end:
                break
            super().schedule(tid, i, ready)


class FixedArrivalRunner(FixedArrivals, FollowupRunner):
    def setup(self):
        self.tenant_locks = {}
        slots = self.config.get("native_prepare_slots")
        self.native_preparations = asyncio.Semaphore(slots) if slots else None
        super().setup()

    async def _step(self, unit):
        async with self.tenant_locks.setdefault(unit.tid, asyncio.Lock()):
            gate = self.native_preparations
            if gate is None or not self.native or unit.line["capture"] != "clean":
                return await super()._step(unit)
            async with gate:
                await super()._step(unit)
                phase = self.phase_tail.get(unit.tid)
                if phase is not None:
                    await phase

    def complete(self, unit, status, end, first=None, tokens_out=None, detail=""):
        if unit.kind != "step":
            raise ValueError("fixed-arrival study accepts only the C5 tensor trace")
        super().complete(unit, status, end, first, tokens_out, detail)
