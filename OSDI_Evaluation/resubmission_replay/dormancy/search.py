"""Binary search for N_max, with the SLO fixed before any arm is compared.

N_max is the largest N where every session completes every turn and p99 turn
latency stays inside the SLO. It is a feasibility metric: an arm cannot buy N by
being slow, and it cannot buy latency by dropping sessions.

The SLO is derived from the arm's OWN single-session p99, so no arm is judged
against another's constant factors. That choice isolates capacity from raw
speed, and it has a cost -- arms are then held to different absolute latencies --
so an absolute SLO is reported alongside it rather than instead of it.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Optional

from .workload import CellResult, Workload

SLO_MULTIPLIER = 3.0


@dataclass
class Budget:
    """Guard rails so a search cannot run away on a shared machine."""
    max_cells: int = 12
    max_sessions: int = 128
    max_wall_seconds: float = 6 * 3600

    def __post_init__(self):
        if any(type(n) is not int or n < 1 for n in (self.max_cells, self.max_sessions)):
            raise ValueError('cell and session budgets must be positive integers')
        if not math.isfinite(self.max_wall_seconds) or self.max_wall_seconds <= 0:
            raise ValueError('wall-clock budget must be finite and positive')


class SearchRefused(RuntimeError):
    """A search that cannot be interpreted must stop, not return a number."""


def calibrate(run: Callable[[Workload], CellResult], base: Workload) -> float:
    """Single-session p99 for this arm, which fixes its SLO."""
    solo = Workload(**{**base.__dict__, "sessions": 1})
    result = run(solo)
    if not result.complete(solo.turns):
        raise SearchRefused(f"arm failed at N=1: {result.failure or 'incomplete turns'}")
    p99 = result.p99()
    if p99 is None or p99 <= 0:
        raise SearchRefused("arm produced no usable single-session latency")
    return p99 * SLO_MULTIPLIER


def find_n_max(run: Callable[[Workload], CellResult], base: Workload, *,
               slo_seconds: float, absolute_slo_seconds: Optional[float] = None,
               budget: Optional[Budget] = None):
    """Largest feasible N. Returns (n_max, n_max_absolute, cells).

    Doubles until the first failure, then bisects. Doubling matters: starting a
    linear scan at N=1 spends the whole budget in the feasible region, where
    every cell says the same thing.
    """
    budget = budget or Budget()
    if budget.max_sessions < 1 or budget.max_cells < 1:
        raise ValueError('search budgets must be positive')
    if any(not math.isfinite(limit) or limit <= 0 for limit in
           (slo_seconds, absolute_slo_seconds) if limit is not None):
        raise ValueError('SLOs must be finite and positive')
    cells, spent, wall = [], 0, 0.0

    def attempt(n: int) -> CellResult:
        nonlocal spent, wall
        if spent >= budget.max_cells:
            raise SearchRefused(f"cell budget exhausted at N={n}; result would be a floor, not N_max")
        work = Workload(**{**base.__dict__, "sessions": n})
        wall += work.expected_wall_seconds()
        if wall > budget.max_wall_seconds:
            raise SearchRefused(f"wall-clock budget exceeded at N={n}")
        spent += 1
        cell = run(work)
        cells.append(cell)
        return cell

    def feasible(cell: CellResult, work_turns: int, limit: float) -> bool:
        if not cell.complete(work_turns * cell.sessions):
            return False
        p99 = cell.p99()
        return p99 is not None and p99 <= limit

    def scan(limit: float):
        low, high, n = 0, None, 1
        while high is None:
            cell = next((c for c in cells if c.sessions == n), None) or attempt(n)
            if feasible(cell, base.turns, limit):
                low, n = n, n * 2
                if n > budget.max_sessions:
                    high = budget.max_sessions + 1
            else:
                high = n
        while high - low > 1:
            mid = (low + high) // 2
            cell = next((c for c in cells if c.sessions == mid), None) or attempt(mid)
            if feasible(cell, base.turns, limit):
                low = mid
            else:
                high = mid
        return low

    n_max = scan(slo_seconds)
    if n_max < 1:
        # Returning 0 would be reported as a capacity. It is not one -- it means
        # the arm could not serve a single session inside its own SLO, which is
        # a calibration failure and has to stop the search rather than become a
        # data point that reads as "this arm has capacity zero".
        raise SearchRefused(
            "no feasible N: the arm did not complete one session within "
            f"{slo_seconds:.3f}s p99; that is a failed arm, not a capacity of 0")
    n_absolute = None
    if absolute_slo_seconds is not None:
        n_absolute = scan(absolute_slo_seconds)
        if n_absolute < 1:
            raise SearchRefused(
                "no feasible N under the absolute SLO of "
                f"{absolute_slo_seconds:.3f}s; report the arm as failing it")
    if n_max == budget.max_sessions or n_absolute == budget.max_sessions:
        raise SearchRefused(
            f'session ceiling {budget.max_sessions} reached without an observed '
            'failure above it; the feasible value is a lower bound, not N_max')
    return n_max, n_absolute, cells
