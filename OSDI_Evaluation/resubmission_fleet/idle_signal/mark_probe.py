"""CPU-only causal measurement of the actual durable copy-event writer."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parent), str(HERE.parent / 'quick_pilot')]
from fleet_common import capture, seal, write_json
from monitor import emit_child_event
from OSDI_Evaluation.resubmission_fleet.public_resource_gate.shutdown import ShutdownGate


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU-only probe requires hidden CUDA')
    out = capture(a.out.resolve(), extra=[Path(__file__).resolve(),
        HERE.parent / 'public_resource_gate/shutdown.py', HERE.parent / 'quick_pilot/monitor.py'])
    child = out / 'child.jsonl'
    child.touch(exist_ok=False)
    gate = ShutdownGate(out / 'gate', enabled=True, emit=emit_child_event)
    original, samples, syncs = os.fsync, [], []
    def timed(fd):
        start = time.monotonic_ns()
        try:
            return original(fd)
        finally:
            syncs.append((time.monotonic_ns()-start)/1e6)
    with patch.dict(os.environ, DJINN_MONITOR_ANCHOR_NS=str(time.monotonic_ns()),
            DJINN_MONITOR_EVENT_LOG=str(child)), patch.object(os, 'fsync', timed):
        for index in range(8):
            before, start = len(syncs), time.monotonic_ns()
            gate._mark('copy_probe', index=index, direction='CPU-only-no-copy', session_id='probe')
            samples.append(dict(index=index, total_ms=(time.monotonic_ns()-start)/1e6,
                fsync_ms=syncs[before:]))
    result = dict(schema='copy-mark-cpu-probe/1', samples=samples,
        two_real_fsyncs_per_mark=all(len(r['fsync_ms']) == 2 for r in samples),
        no_durability_disabled=True, gpu_executed=False,
        scope='actual shutdown mark plus monitor child emit; not GPU performance or exact attribution of an earlier run')
    write_json(out / 'result.json', result)
    seal(out)
    print(json.dumps(result))
    return 0 if result['two_real_fsyncs_per_mark'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
