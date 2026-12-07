"""Small nonpreemptive chooser for one Llama turn and a SAM edit and track."""

from dataclasses import dataclass, replace
from itertools import permutations


@dataclass(frozen=True)
class Offer:
    name: str
    ready_ns: int
    deadline_ns: int
    duration_ns: int
    demand: int
    growth: int = 0
    requires: frozenset[str] = frozenset()
    authorized: bool = True

    def required_free(self, grants: int) -> int:
        """Free bytes needed at launch to cover the peak and preserve grants after growth."""
        return max(self.demand, grants + self.growth)


@dataclass(frozen=True)
class Cut:
    now_ns: int
    free: int
    resident: bool
    reclaimable: int
    restore_bytes: int
    release_ns: int
    restore_ns: int
    committed: frozenset[str] = frozenset()
    grants: int = 0
    release_authorized: bool = True
    restore_authorized: bool = True


@dataclass(frozen=True)
class Decision:
    steps: tuple[str, ...] = ()
    on_time: int = 0
    moved_bytes: int = 0
    first_offer: Offer | None = None


def simulate(cut, ordered, *, notice_ns=None):
    """Evaluate a legal order using only the supplied resource and time model."""
    steps = []
    finished, now = cut.committed, cut.now_ns
    free, resident = cut.free, cut.resident
    on_time = moved = 0
    first = None
    for offer in ordered:
        if not offer.authorized or not offer.requires <= finished:
            break
        required = offer.required_free(cut.grants)
        sam = offer.name in {"edit", "track"}
        if sam and not resident:
            if not cut.restore_authorized or free < cut.restore_bytes + required:
                break
            now = max(now, offer.ready_ns)
            steps.append("restore")
            now += cut.restore_ns
            moved += cut.restore_bytes
            free -= cut.restore_bytes
            resident = True
        elif not sam and free < required:
            if (not resident or not cut.release_authorized or not cut.reclaimable
                    or free + cut.reclaimable < required):
                break
            now = max(now, offer.ready_ns if notice_ns is None else min(notice_ns, offer.ready_ns))
            steps.append("release")
            now += cut.release_ns
            moved += cut.reclaimable
            free += cut.reclaimable
            resident = False
        if free < required:
            break
        now = max(now, offer.ready_ns)
        first = first or offer
        steps.append(offer.name)
        now += offer.duration_ns
        on_time += now <= offer.deadline_ns
        free -= offer.growth
        finished |= {offer.name}
    return Decision(tuple(steps), on_time, moved, first) if first is not None else Decision()


def choose(cut, offers, *, joint, notice=False, upcoming_decode=None, deadline_notice=True):
    offers = tuple(offers)
    available = tuple(offer for offer in offers if offer.authorized and offer.ready_ns <= cut.now_ns)
    feasible = [simulate(cut, order) for order in permutations(available)]
    feasible = [plan for plan in feasible if plan.first_offer is not None]
    if not feasible:
        # A local idle notice uses the standing decode demand. Only joint
        # callers use its future arrival and deadline to time a release.
        if notice and not joint and not any(offer.requires <= cut.committed for offer in available):
            decode = next((offer for offer in offers if offer.name == "decode"), None)
            if (decode is not None and decode.authorized and decode.requires <= cut.committed
                    and cut.resident and cut.release_authorized and cut.reclaimable):
                required = decode.required_free(cut.grants)
                if cut.free < required and (not deadline_notice or cut.free + cut.reclaimable >= required):
                    return Decision(steps=("release",))
        if joint and notice and upcoming_decode is not None and upcoming_decode.authorized:
            trial = simulate(cut, (upcoming_decode,), notice_ns=cut.now_ns)
            if (trial.steps[:1] == ("release",) and cut.now_ns < upcoming_decode.ready_ns
                    and (trial.on_time or not deadline_notice)):
                return replace(trial, steps=("release",))
        return Decision()

    def age(plan):
        first = plan.first_offer
        return first.ready_ns, first.deadline_ns, first.name

    overdue = [plan for plan in feasible if plan.first_offer.deadline_ns <= cut.now_ns]
    if overdue:
        oldest = min(overdue, key=age).first_offer
        feasible = [plan for plan in overdue if plan.first_offer == oldest]
    if not joint:
        return min(feasible, key=lambda p: (p.first_offer.deadline_ns, *age(p)))
    return min(feasible, key=lambda p: (-p.on_time, p.moved_bytes, *age(p)))


def optimum(cut, offers, *, notice_ns=None):
    """Evaluate all complete offer orders on the same trace with future arrivals."""
    return min((simulate(cut, order, notice_ns=notice_ns) for order in permutations(offers)),
               key=lambda p: (-p.on_time, p.moved_bytes))
