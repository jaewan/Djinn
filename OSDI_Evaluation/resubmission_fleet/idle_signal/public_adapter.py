"""Bind the event scheduler to the qualified public request/phase primitives."""
import copy


class PublicAdapter:
    def __init__(self, io, cases, *, hints, boundary):
        if len(cases) != 2 or len({c['id'] for c in cases}) != 2:
            raise ValueError('exactly two distinct fixed histories required')
        self.io = io
        self.cases = {f's{i:03d}': copy.deepcopy(c) for i, c in enumerate(cases)}
        self.hints, self.boundary = hints, boundary
        self.first, self.completed, self.parked = {}, set(), set()

    def sid(self, name):
        if name not in self.cases:
            raise ValueError('unoffered agent')
        return f'r9w-{self.io.run_id}-{name}'

    async def execute(self, name, visit):
        sid, case = self.sid(name), self.cases[name]
        if type(visit) is not int or visit not in (0, 1) or (name, visit) in self.completed:
            raise ValueError('invalid or repeated visit')
        if name in self.parked:
            raise ValueError('explicit restore required before execution')
        if visit:
            if name not in self.first:
                raise ValueError('continuation before first response')
            g = self.boundary(self.first[name], 2)
            sent = g['pending_suffix'] + case['tool_ids']
            full = case['prompt_ids'] + g['generated_ids'] + case['tool_ids']
        else:
            self.io.active_sessions.add(sid)
            sent = full = case['prompt_ids']
        row = await self.io.request(f'{name}_v{visit}', sid, sent, full,
            self.hints(sid, opted_in=False), kind='long', arm='ordinary',
            visit=visit, case_id=case['id'])
        self.boundary(row, 2)
        self.completed.add((name, visit))
        if visit == 0:
            self.first[name] = row

    async def park(self, name):
        if (name, 0) not in self.completed or (name, 1) in self.completed or name in self.parked:
            raise ValueError('invalid park lifetime')
        await self.io.phase(self.sid(name), 'IO_WAIT')
        self.parked.add(name)
        await self.io.observe('parked_' + name)

    async def restore(self, name):
        if name not in self.parked:
            raise ValueError('restore without park')
        await self.io.phase(self.sid(name), 'COMPUTE')
        self.parked.remove(name)
        await self.io.observe('restored_' + name)

    async def close(self, name):
        if (name, 1) not in self.completed:
            raise ValueError('premature close')
        await self.io.close(self.sid(name))
