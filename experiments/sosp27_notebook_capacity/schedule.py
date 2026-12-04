"""Pre-register paired, open-loop notebook and peer offers on one CPU clock."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random

LOADS = (0.5, 1.0, 1.25)


def make_schedule(solo_rate, block, *, duration_s=15.0, seed=77421,
                  peer_first=446, peer_count=74):
    if (not math.isfinite(solo_rate) or solo_rate <= 0 or not math.isfinite(duration_s)
            or duration_s <= 0 or type(block) is not int or block < 1 or peer_count <= 0):
        raise ValueError('invalid solo rate, duration, block, or peer pool')
    rng = random.Random(seed + block)
    offers = []
    # Workload choice is balanced independently of the arrival gaps. Each
    # phase has a fixed observation interval and a four-second drain gap.
    for phase, load in enumerate(LOADS):
        phase_start = phase * (duration_s + 4.0)
        timestamp = 0.0
        index = 0
        while True:
            timestamp += rng.expovariate(solo_rate * load)
            if timestamp >= duration_s:
                break
            case = (index + block + phase) % 3
            offered = phase_start + timestamp
            offers.append(dict(id=f'b{block}-l{phase}-o{index}', block=block,
                               load=load, case=case,
                               peer=peer_first + rng.randrange(peer_count),
                               workflow_s=offered, peer_s=offered + .025,
                               inspect_s=offered + 1.0))
            index += 1
    return dict(schema='djinn.open-loop-grid/1', block=block, seed=seed + block,
                native_solo_workflows_per_s=solo_rate, loads=list(LOADS),
                primary_load=1.0, observation_s=duration_s, drain_gap_s=4.0,
                workflow_deadline_s=2.0, peer_deadline_s=.250, offers=offers)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rate', type=float, required=True)
    p.add_argument('--blocks', type=int, required=True)
    p.add_argument('--duration', type=float, default=15.0)
    p.add_argument('--seed', type=int, default=77421)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.blocks < 1:
        p.error('--blocks must be positive')
    data = {'schedules': [make_schedule(args.rate, block, duration_s=args.duration,
                                        seed=args.seed) for block in range(1, args.blocks + 1)]}
    encoded = (json.dumps(data, indent=2, allow_nan=False) + '\n').encode()
    with args.out.open('xb') as output:
        output.write(encoded)
    print(json.dumps({'path': str(args.out), 'sha256': hashlib.sha256(encoded).hexdigest(),
                      'offers_per_block': [len(s['offers']) for s in data['schedules']]}))


if __name__ == '__main__':
    main()
