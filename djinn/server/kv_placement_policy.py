"""Choose a KV placement using committed ownership and the last physical refusal."""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass


@contextmanager
def admit_cold_opening(controller, kwargs, private_turn):
    """Try sharing first. Only a pre-launch capacity refusal can select a private opening."""
    from .owned_phase import _capacity_refusal

    with ExitStack() as stack:
        try:
            stack.enter_context(controller.reservation(**kwargs))
        except Exception as error:
            if not _capacity_refusal(error):
                raise
        else:
            yield True
            return
        # Outside the except block: a failure here gets its own ordinary refusal and demand.
        stack.enter_context(controller.reservation(**dict(kwargs, next_turn=private_turn)))
        yield False


@dataclass(frozen=True)
class TurnHeadroom:
    growth: int
    first_owner: object
    first: int
    second: int

    @classmethod
    def from_turns(cls, turns, exclude=None, proposed=None):
        # The proposed reservation cannot be discharged by parking another owner.
        first, growth = proposed[:2] if proposed is not None else (0, 0)
        owner, second = None, 0
        for sid, (workspace, persistent, *_) in turns.items():
            if sid == exclude:
                continue
            growth += persistent
            if workspace > first:
                second, first, owner = first, workspace, sid
            else:
                second = max(second, workspace)
        return cls(growth, owner, first, second)

    def after(self, sid, growth):
        return self.growth - growth + (self.second if sid == self.first_owner else self.first)


@dataclass(frozen=True)
class ParkDemand:
    usable: int
    immediate: int
    retained: int
    growth: dict
    after_turn: object
    all_turns: object

    @classmethod
    def snapshot(cls, usable, immediate, retained, turns, requester, next_turn, check_after, check_all):
        return cls(usable, immediate, retained,
                   {sid: cost[1] for sid, cost in turns.items() if sid != requester},
                   TurnHeadroom.from_turns(turns, requester, next_turn) if check_after else None,
                   TurnHeadroom.from_turns(turns) if check_all else None)

    def remaining(self, sid, released):
        growth = self.growth.get(sid, 0)
        after = self.after_turn.after(sid, growth) if self.after_turn is not None else 0
        all_turns = self.all_turns.after(sid, growth) if self.all_turns is not None else 0
        demand = max(self.immediate, self.retained + max(after, all_turns))
        return max(0, demand - self.usable - released)


def recoverable_bytes(session):
    public = getattr(session, "public_opening", None)
    if public is None:
        return max(0, int(getattr(session, "bytes_used", 0) or 0))
    return max(0, getattr(session, "bytes_used", public.size) - public.size) + (
        public.size if public.owners == 1 and not public.pending else 0)


def resident_backing_groups(residents):
    """Index each exact resident backing in one pass over a stable snapshot."""
    from .split_kv_state import SplitKV

    groups = {}
    for sid, session in residents.items():
        opening = getattr(session, 'public_opening', None)
        cache = session.kv_cache
        if (opening is not None and not session.is_swapped
                and (cache is opening.cache or (type(cache) is SplitKV and cache.opening is opening))):
            groups.setdefault(id(opening), []).append(sid)
    return {key: tuple(members) for key, members in groups.items()}


def resident_backing_coowners(session, residents):
    """Compatibility helper for callers inspecting one backing."""
    from .split_kv_state import SplitKV

    opening = getattr(session, 'public_opening', None)
    if (opening is None or opening.owners < 2 or session.bytes_used != opening.size
            or (type(session.kv_cache) is SplitKV and session.kv_cache.tail)):
        return ()
    members = resident_backing_groups(residents).get(id(opening), ())
    if not any(residents[sid] is session for sid in members):
        return ()
    return tuple(sid for sid in members if residents[sid] is not session)


def rank_victims(candidates, sessions, demand, recent_since):
    def priority(item):
        last, sid = item
        session = sessions[sid]
        remaining = demand.remaining(sid, recoverable_bytes(session))
        copy_bytes = int(getattr(session, "bytes_used", 0) or 0)
        return (remaining, last > recent_since, copy_bytes, last, sid)
    return sorted(candidates, key=priority)
