"""Find cross-user GPU handoffs between adjacent attempts of the same Philly job."""

import argparse
import hashlib
import json
import math
import statistics
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from operator import itemgetter
from pathlib import Path


# The publisher timestamps jobs in local time and labels its utilization series
# PDT/PST. This window starts with that series and ends before the fall clock change.
START = "2017-10-03 00:00:00"
END = "2017-11-01 00:00:00"
JOB_SHA = "aedddbb94523e7ddf454284ce3f3211ce7175f16dd189e5f00195603c65472c6"
UTIL_SHA = "04d7cd92f25b480981584e744002ee1fbaa61334fb7a10ccc1fbc5bdb6ee5673"


def devices(attempt):
    return {(placement["ip"], gpu) for placement in attempt["detail"] for gpu in placement["gpus"]}


def timed(attempt):
    start, end = attempt["start_time"], attempt["end_time"]
    return len(start) == len(end) == 19 and start < end


def handoffs(jobs):
    peers = defaultdict(list)
    for job in jobs:
        if job["status"] != "Pass" or len(job["attempts"]) != 1:
            continue
        attempt = job["attempts"][0]
        placement = devices(attempt)
        submitted = job["submitted_time"]
        if (len(placement) == 1 and timed(attempt)
                and START <= submitted <= attempt["start_time"] < attempt["end_time"] < END):
            peers[next(iter(placement))].append((submitted, job["jobid"], job["user"], attempt))
    for candidates in peers.values():
        candidates.sort(key=itemgetter(0, 1))

    counts = Counter(adjacent_pairs=0, timed_gaps_in_window=0, with_common_gpu=0,
                     with_single_gpu_on_both_attempts=0, with_completed_peer=0,
                     single_gpu_returns_with_completed_peer=0)
    matches = []
    for job in jobs:
        if job["status"] != "Pass":
            continue
        for i, (before, after) in enumerate(zip(job["attempts"], job["attempts"][1:])):
            counts["adjacent_pairs"] += 1
            left, right = before["end_time"], after["start_time"]
            if not (timed(before) and timed(after) and START <= left < right < END):
                continue
            counts["timed_gaps_in_window"] += 1
            first, last = devices(before), devices(after)
            common = first & last
            if not common:
                continue
            counts["with_common_gpu"] += 1
            single = len(first) == len(last) == 1
            counts["with_single_gpu_on_both_attempts"] += single
            found = False
            for slot in common:
                candidates = peers.get(slot, [])
                lo = bisect_right(candidates, left, key=itemgetter(0))
                hi = bisect_left(candidates, right, key=itemgetter(0))
                for submitted, peer_id, peer_user, peer in candidates[lo:hi]:
                    if peer_user == job["user"] or peer["end_time"] >= right:
                        continue
                    found = True
                    matches.append(dict(device=slot, owner_job=job["jobid"], owner_user=job["user"],
                                        prior_attempt=i, next_attempt=i + 1, prior_end=left, next_start=right,
                                        single_gpu=single, peer_job=peer_id, peer_user=peer_user,
                                        peer_submitted=submitted, peer_start=peer["start_time"],
                                        peer_end=peer["end_time"]))
            counts["with_completed_peer"] += found
            counts["single_gpu_returns_with_completed_peer"] += single and found
    return counts, matches


def utilization(path, witness):
    machine, gpu = witness["device"]
    needle = ("," + machine + ",").encode()
    column = 2 + int(gpu.removeprefix("gpu"))
    # Both possible one-minute sample conventions fall entirely inside Bob's attempt.
    margin = timedelta(minutes=1)
    first = (datetime.fromisoformat(witness["peer_start"]) + margin).isoformat(sep=" ")
    last = (datetime.fromisoformat(witness["peer_end"]) - margin).isoformat(sep=" ")
    samples = {}
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for line in handle:
            digest.update(line)
            if needle not in line:
                continue
            stamp = line[:19].decode()
            if not first < stamp < last:
                continue
            fields = line.rstrip().split(b",")
            if fields[1].decode() != machine or not fields[0].endswith(b" PDT"):
                raise ValueError("ambiguous device or timestamp")
            raw = fields[column].strip()
            if raw not in {b"", b"NA"}:
                value = float(raw)
                if stamp in samples or not math.isfinite(value) or not 0 <= value <= 100:
                    raise ValueError("invalid utilization sample")
                samples[stamp] = value
    if digest.hexdigest() != UTIL_SHA:
        raise ValueError("utilization file differs from the pinned Philly release")
    return dict(samples=len(samples), positive_samples=sum(v > 0 for v in samples.values()),
                median_percent=statistics.median(samples.values()) if samples else None,
                first=min(samples, default=None), last=max(samples, default=None))


def main(directory):
    raw = (directory / "cluster_job_log").read_bytes()
    if hashlib.sha256(raw).hexdigest() != JOB_SHA:
        raise ValueError("job log differs from the pinned Philly release")
    jobs = json.loads(raw)
    counts, matches = handoffs(jobs)
    output = dict(jobs=len(jobs), counts=counts, distinct_peer_jobs=len({m["peer_job"] for m in matches}),
                  distinct_owner_jobs=len({m["owner_job"] for m in matches}), witness=None)
    # Select on allocations and duration alone, before consulting utilization.
    long = [m for m in matches if datetime.fromisoformat(m["peer_end"])
            - datetime.fromisoformat(m["peer_start"]) >= timedelta(minutes=3)]
    if long:
        witness = min(long, key=itemgetter("prior_end", "owner_job", "prior_attempt", "peer_submitted", "peer_job"))
        overlaps = sum(1 for job in jobs if job["jobid"] != witness["peer_job"] for a in job["attempts"]
                       if timed(a) and a["start_time"] < witness["peer_end"] and a["end_time"] > witness["peer_start"]
                       and witness["device"] in devices(a))
        output["witness"] = dict(witness, other_fully_timed_overlaps=overlaps,
                                 utilization=utilization(directory / "cluster_gpu_util", witness))
    # The first overall owner can span multiple GPUs. Keep the original example
    # and report the stricter single-device subgroup's first allocation separately.
    output["single_gpu_witness"] = min(
        (m for m in matches if m["single_gpu"]),
        key=itemgetter("prior_end", "owner_job", "prior_attempt", "peer_submitted", "peer_job"),
        default=None,
    )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="extracted trace-data directory")
    print(json.dumps(main(parser.parse_args().directory), indent=2, sort_keys=True))
