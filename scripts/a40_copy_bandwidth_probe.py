"""Standalone device-copy throughput bound, not a serving measurement."""
import argparse
import json
from pathlib import Path
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    size = 512 * 1024**2
    source = torch.ones(size, dtype=torch.uint8, device='cuda')
    target = torch.empty_like(source)
    for _ in range(5):
        target.copy_(source)
    rows = []
    for _ in range(3):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(40):
            target.copy_(source)
        end.record()
        end.synchronize()
        seconds = start.elapsed_time(end)/1000
        rows.append({'seconds': seconds, 'payload_GBps': size*40/seconds/1e9,
                     'read_plus_write_GBps': 2*size*40/seconds/1e9})
    assert bool((target == source).all())
    Path(args.output).write_text(json.dumps({'scope': __doc__, 'bytes_per_copy': size,
        'copies_per_sample': 40, 'rows': rows}, indent=2))


if __name__ == '__main__':
    main()
