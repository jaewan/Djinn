"""Bounded, process-local recovery replies that outlive a SAM session close."""

from collections import deque
from dataclasses import dataclass
from math import isfinite
from threading import Lock
from time import monotonic
from sam_reply import SamReply


@dataclass
class ReplyReservation:
    key: tuple[str, int, str]
    binding: tuple[str, int, str]
    charge: int
    reply: bytes | SamReply | None = None
    host_lease: object = None


class TerminalReplay:
    """Reserve before execution and retain exact reply bytes for a fixed window."""

    def __init__(self, max_bytes: int, max_entries: int, window_seconds: float,
                 *, host_budget=None, clock=monotonic):
        if (max_bytes < 0 or max_entries < 0
                or not isfinite(window_seconds) or window_seconds <= 0):
            raise ValueError("invalid terminal replay limits")
        self.max_bytes = max_bytes
        self.max_entries = max_entries
        self.window_seconds = window_seconds
        self._entries = {}
        self._expiry = deque()
        self._bytes = 0
        self._lock = Lock()
        self._clock = clock
        self._host_budget = host_budget

    def _expire_locked(self):
        now = self._clock()
        while self._expiry and self._expiry[0][0] <= now:
            _, ticket = self._expiry.popleft()
            del self._entries[ticket.key]
            self._bytes -= ticket.charge

    def expire(self):
        with self._lock:
            self._expire_locked()

    def reserve(self, key, binding, charge):
        with self._lock:
            self._expire_locked()
            if key in self._entries:
                raise RuntimeError("terminal reply key has already been reserved")
            if (len(self._entries) >= self.max_entries
                    or self._bytes + charge > self.max_bytes):
                return None
            lease = (self._host_budget.reserve("sam-replies", "sam_terminal_replies", charge)
                     if self._host_budget is not None else None)
            ticket = ReplyReservation(key, binding, charge, host_lease=lease)
            self._entries[key] = ticket
            self._bytes += charge
            return ticket

    def commit(self, ticket, reply):
        self.commit_and_publish(ticket, reply, lambda: None)

    def commit_and_publish(self, ticket, reply, install):
        """Publish a prepared row under the same lock that releases terminal replay."""
        with self._lock:
            # The transition verifies this bound before publishing its CAS.
            size = reply.wire_bytes if isinstance(reply, SamReply) else len(reply) if isinstance(reply, bytes) else -1
            if not 0 <= size <= ticket.charge:
                raise ValueError("terminal reply exceeds its reservation or has an invalid type")
            assert self._entries[ticket.key] is ticket and ticket.reply is None
            self._expiry.append((self._clock() + self.window_seconds, ticket))
            try:
                install()
            except BaseException:
                self._expiry.pop()
                raise
            ticket.reply = reply

    def abort(self, ticket):
        with self._lock:
            if ticket.reply is None:
                del self._entries[ticket.key]
                self._bytes -= ticket.charge
                if ticket.host_lease is not None:
                    ticket.host_lease.release()

    def lookup(self, key):
        with self._lock:
            self._expire_locked()
            ticket = self._entries.get(key)
            if ticket is not None and ticket.reply is not None:
                return ticket
            return None
