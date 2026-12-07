"""Release a frozen trace on wall-clock time while each tenant processes its offers in order."""
import asyncio

from runners.h2_followup import FollowupRunner


class FixedArrivalRunner(FollowupRunner):
    def setup(self):
        self.tenant_locks = {}
        super().setup()

    def schedule(self, tid, k, ready):
        if k:
            return  # all offers were enqueued when the trace started
        for i in range(len(self.units[tid])):
            if i:
                ready += self.gap_before(tid, i)
            if ready > self.t_end:
                break
            super().schedule(tid, i, ready)

    async def _step(self, unit):
        async with self.tenant_locks.setdefault(unit.tid, asyncio.Lock()):
            await super()._step(unit)

    def complete(self, unit, status, end, first=None, tokens_out=None, detail=""):
        if unit.kind != "step":
            raise ValueError("fixed-arrival study accepts only the C5 tensor trace")
        super().complete(unit, status, end, first, tokens_out, detail)
