"""Bounded, process-local recovery replies that outlive a SAM session close."""

from collections import deque
from dataclasses import dataclass
from math import isfinite
from threading import Lock
from time import monotonic


@dataclass
class ReplyReservation:
    key: tuple[str, int, str]
    binding: tuple[str, int, str]
    charge: int
    reply: bytes | None = None


class TerminalReplay:
    """Reserve before execution and retain exact reply bytes for a fixed window."""

    def __init__(self, max_bytes: int, max_entries: int, window_seconds: float):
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

    def _expire_locked(self):
        now = monotonic()
        while self._expiry and self._expiry[0][0] <= now:
            _, ticket = self._expiry.popleft()
            del self._entries[ticket.key]
            self._bytes -= ticket.charge

    def reserve(self, key, binding, charge):
        with self._lock:
            self._expire_locked()
            if key in self._entries:
                raise RuntimeError("terminal reply key has already been reserved")
            if (len(self._entries) >= self.max_entries
                    or self._bytes + charge > self.max_bytes):
                return None
            ticket = ReplyReservation(key, binding, charge)
            self._entries[key] = ticket
            self._bytes += charge
            return ticket

    def commit(self, ticket, reply):
        with self._lock:
            # The transition verifies this bound before publishing its CAS.
            assert isinstance(reply, bytes) and len(reply) <= ticket.charge
            assert self._entries[ticket.key] is ticket and ticket.reply is None
            self._expiry.append((monotonic() + self.window_seconds, ticket))
            ticket.reply = reply

    def abort(self, ticket):
        with self._lock:
            if ticket.reply is None:
                del self._entries[ticket.key]
                self._bytes -= ticket.charge

    def lookup(self, key):
        with self._lock:
            self._expire_locked()
            ticket = self._entries.get(key)
            if ticket is not None and ticket.reply is not None:
                return ticket.binding, ticket.reply
            return None
