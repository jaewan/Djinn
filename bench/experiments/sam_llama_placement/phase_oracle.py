"""Enumerate orders of measured fenced phases on one serialized device."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class TimedPhase:
    key: str
    duration_ns: int
    ready_ns: int = 0
    prerequisites: tuple[tuple[str, int], ...] = ()
    deadline_ns: int | None = None
    delivery_ns: int = 0


def optimum(phases):
    """Maximize on-time replies for fixed service and dependency delays.

    Future ready times are visible. This allows deliberate waiting and gives a
    counterfactual for this measured action set, not a runtime guarantee.
    """
    phases = tuple(phases)
    keys = {phase.key for phase in phases}
    if len(keys) != len(phases) or len(keys) > 8:
        raise ValueError("the measured oracle requires at most eight unique phases")
    if any(dep not in keys or gap < 0 for phase in phases for dep, gap in phase.prerequisites):
        raise ValueError("invalid phase prerequisite")
    if any(min(phase.duration_ns, phase.delivery_ns, phase.ready_ns) < 0 for phase in phases):
        raise ValueError("negative phase timing")
    completed = {}
    best = (-1, ())

    def search(now, count, order):
        nonlocal best
        if len(order) == len(phases):
            if count > best[0]:
                best = count, order
            return
        for phase in phases:
            if phase.key in completed or any(dep not in completed for dep, _ in phase.prerequisites):
                continue
            start = max(now, phase.ready_ns, *(completed[dep] + gap for dep, gap in phase.prerequisites))
            end = start + phase.duration_ns
            on_time = phase.deadline_ns is not None and end + phase.delivery_ns <= phase.deadline_ns
            completed[phase.key] = end
            search(end, count + int(on_time), (*order, phase.key))
            del completed[phase.key]

    search(0, 0, ())
    if best[0] < 0:
        raise ValueError("phase dependencies contain a cycle")
    return best


def measured_trial(trial, deadlines):
    origin = trial["clock_origin_ns"]
    measured = {}
    offers = trial["offers"]
    if any(reply["status"] != "ok" for reply in offers.values()) or trial["moves"]:
        raise ValueError("the resident measured oracle requires successful requests and no placement moves")
    for name in ("edit", "track", "decode"):
        phase = "decode" if name == "decode" else f"sam_{name}"
        events = trial["actions"]
        ready = [event["ns"] - origin for event in events if event["phase"] == phase and event["event"] == "ready"]
        starts = [event["ns"] - origin for event in events if event["phase"] == phase and event["event"] == "dispatch"]
        ends = [event["ns"] - origin for event in events if event["phase"] == phase and event["event"] == "settled"]
        if not ready:
            raise ValueError("missing phase ready receipts")
        measured[name] = list(zip(ready, starts, ends, strict=True))
    phases = []
    for name, intervals in measured.items():
        reply = offers[name]
        for index, (ready, start, end) in enumerate(intervals):
            if not 0 <= ready <= start <= end:
                raise ValueError("invalid measured phase timeline")
            deadline = delivery = None
            if index == len(intervals) - 1:
                deadline = reply["offered_ns"] + deadlines[name]
                delivery = reply["received_ns"] - end
            if index:
                predecessor_key = f"{name}-{index - 1}"
                predecessor_end = intervals[index - 1][2]
            elif name == "track":
                predecessor_key = f"edit-{len(measured['edit']) - 1}"
                predecessor_end = measured["edit"][-1][2]
            else:
                predecessor_key = None
            dependencies = () if predecessor_key is None else ((predecessor_key, ready - predecessor_end),)
            phases.append(TimedPhase(
                f"{name}-{index}", end - start, ready_ns=ready if not dependencies else 0,
                prerequisites=dependencies, deadline_ns=deadline, delivery_ns=delivery or 0))

    observed = sum(reply["received_ns"] - reply["offered_ns"] <= deadlines[name]
                   for name, reply in offers.items())
    best, order = optimum(phases)
    if observed > best:
        raise ValueError("measured oracle cannot reproduce the observed schedule")
    return {"observed_on_time": observed, "oracle_on_time": best, "oracle_order": order}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("blocks", type=Path, nargs="+")
    args = parser.parse_args()
    deadlines = json.loads(args.manifest.read_text())["deadlines_ns"]
    rows = []
    for file in args.blocks:
        block = json.loads(file.read_text())
        for row in block["results"]:
            if row["pattern"] == "early-return":
                rows.append(dict(cap=block["cap"], block=block["block"], arm=row["arm"],
                                 **measured_trial(row, deadlines)))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
