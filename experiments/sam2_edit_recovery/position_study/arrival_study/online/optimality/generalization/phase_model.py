"""Bounded thought experiment for recoverable last-owner release and reply retention."""
from collections import deque
from dataclasses import dataclass, replace
from itertools import product


@dataclass(frozen=True)
class State:
    owners: int = 3        # two owners of one immutable backing
    readers: int = 0       # active users whose events have yet to fence
    epoch: int = 0
    move_epoch: int = -1
    verified: bool = False
    backing_live: bool = True
    host_valid: bool = False
    release_credit: int = 0
    closed: bool = False
    receipt: bool = False
    receipt_expired: bool = False
    activation: str = "waiting"
    bob_binding: str = ""
    # One staging reservation and one physical slot. -1 is idle, 0/1
    # identify the two restoration contenders, 2 quarantines the slot.
    restore: int = -1
    resident_restore: int = -1


def actions(s, bug):
    if s.backing_live and s.readers == 0 and not s.closed:
        yield "enter old reader", replace(s, readers=1)
    if s.readers:
        yield "fence old reader", replace(s, readers=0)
    if s.move_epoch < 0 and s.backing_live and not s.closed:
        yield "reserve host and start copy", replace(s, move_epoch=s.epoch, verified=False)
    if s.move_epoch >= 0 and not s.verified:
        yield "validate exact host backing", replace(s, verified=True)
    if s.epoch == 0 and not s.closed:
        yield "revoke old epoch", replace(s, epoch=1)
    if s.move_epoch >= 0:
        if (bug == "early_credit"
                or s.verified and (s.move_epoch == s.epoch or bug == "stale_release")):
            for owner in (1, 2):
                if not (s.owners & owner):
                    continue
                owners = s.owners ^ owner
                # Last-owner release waits for all readers. A shared-owner
                # detach can proceed without physical-byte credit.
                if owners or not s.readers or bug == "credit_shared":
                    gone = not owners or bug == "credit_shared"
                    yield f"commit detach owner {owner}", replace(
                        s, owners=owners, move_epoch=-1, verified=False,
                        host_valid=s.host_valid or s.verified, backing_live=not gone,
                        release_credit=int(gone))
        yield "abort move", replace(s, move_epoch=-1, verified=False)
    if not s.backing_live and s.host_valid:
        for contender in (0, 1):
            if s.restore == -1 and s.resident_restore == -1:
                yield f"reserve restoration {contender}", replace(s, restore=contender)
            elif bug == "two_restores" and s.restore in (0, 1) and s.restore != contender:
                yield f"reserve restoration {contender}", replace(s, restore=contender)
    if s.restore in (0, 1):
        yield "exact restore complete", replace(s, restore=-1, resident_restore=s.restore)
        yield "known restore failure", replace(s, restore=-1)
        yield "unknown completion", replace(s, restore=-1 if bug == "reuse_unknown" else 2)
    if s.restore == 2:
        yield "join quarantined GPU work", replace(s, restore=-1)
    if s.resident_restore != -1:
        yield "retire restored replica", replace(s, resident_restore=-1)
    if not s.closed and not s.receipt:
        yield "reserve and commit immutable output", replace(s, receipt=True)
    if not s.closed:
        yield "close GPU session", replace(s, closed=True,
                                           receipt=s.receipt and bug != "delete_reply")
    if s.closed and s.receipt:
        yield "expire registered retry window", replace(s, receipt=False,receipt_expired=True)
    if s.activation == "waiting":
        for choice in ("published", "failed"):
            yield f"activate {choice}", replace(s, activation=choice)
    if not s.bob_binding and (s.activation == "published" or (bug == "fallback" and s.activation=="failed")):
        yield "open requiring new generation", replace(s, bob_binding="new" if s.activation=="published" else "old")


def check(prev, action, cur):
    assert not cur.release_credit or (cur.host_valid and not cur.owners and not cur.readers and not cur.backing_live)
    if action.startswith("commit detach"):
        assert prev.verified and prev.move_epoch == prev.epoch
    if prev.receipt and action == "close GPU session":
        assert cur.receipt
    assert cur.bob_binding != "old"
    if action.startswith("reserve restoration"):
        assert prev.restore == -1 and prev.resident_restore == -1
    if action == "unknown completion":
        assert cur.restore == 2


def explore(bug=None):
    seen = {State()}
    queue = deque([(State(), ())])
    edges = 0
    while queue:
        s, trace = queue.popleft()
        for action, nxt in actions(s, bug):
            edges += 1
            try:
                check(s, action, nxt)
            except AssertionError:
                return len(seen), edges, (*trace,action)
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, (*trace,action)))
    # At least one interleaving must make useful progress under the guards.
    assert any(s.closed and s.receipt and s.resident_restore >= 0 and s.bob_binding == "new" for s in seen)
    return len(seen), edges, None


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("exploration requires invariant assertions")
    for bug in (None, "early_credit", "stale_release", "credit_shared", "delete_reply", "fallback", "two_restores", "reuse_unknown"):
        states, edges, trace = explore(bug)
        if (trace is None) != (bug is None):
            raise SystemExit(f"unexpected model outcome for {bug}: {trace}")
        print(bug or "revised", states, edges, trace)
