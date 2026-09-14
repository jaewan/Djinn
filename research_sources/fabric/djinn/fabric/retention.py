"""Finite metadata budgets for the protocol-v1 reference coordinator."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class MetadataRetentionPolicy:
    """Entry-count and time bounds for in-memory authority and replay metadata."""

    max_live_sessions: int = 1024
    max_terminal_sessions: int = 1024
    terminal_retention_seconds: float = 300.0
    max_create_tombstones: int = 2048
    create_tombstone_retention_seconds: float = 600.0
    max_transition_events: int = 4096
    max_session_dedupe_entries: int = 1024
    max_session_executions: int = 256

    def __post_init__(self) -> None:
        for field_name in (
            "max_live_sessions",
            "max_terminal_sessions",
            "max_create_tombstones",
            "max_transition_events",
            "max_session_dedupe_entries",
            "max_session_executions",
        ):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError("%s must be a positive integer" % field_name)
        for field_name in (
            "terminal_retention_seconds",
            "create_tombstone_retention_seconds",
        ):
            value = getattr(self, field_name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError("%s must be positive and finite" % field_name)
        if self.create_tombstone_retention_seconds < self.terminal_retention_seconds:
            raise ValueError(
                "create_tombstone_retention_seconds must be at least "
                "terminal_retention_seconds"
            )
