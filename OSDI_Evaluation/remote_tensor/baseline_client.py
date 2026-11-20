"""CUDA-free fixed-work client for the baseline-only measurement protocol."""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import resource
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['DJINN_IMPORT_MODE'] = 'managed'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--address', required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--handles', required=True, type=int, choices=(2, 128))
    parser.add_argument('--mode', required=True, choices=('off', 'fx'))
    parser.add_argument('--cpu', required=True, type=int)
    args = parser.parse_args()
    os.sched_setaffinity(0, {args.cpu})
    import torch
    import djinn
    from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
    from djinn.frontend.core.remote_tensor_plan import RemoteTensorPlan
    from .baseline_protocol import WARMUPS, BLOCK_SIZE, BLOCKS, summarize

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert not torch.cuda.is_available() and not torch.cuda.is_initialized()

    def program(x, w):
        y = x + w
        for _ in range(7):
            y = y + w
        return y

    assert torch.__version__ == '2.8.0+cpu', torch.__version__
    with RemoteTensorSession(args.address, expected_profile='managed-tensor-v1') as session:
        assert session.execution_device == 'cuda:0'
        profile = session.deployment_profile['remote_tensor']
        assert profile['region_executor'] == args.mode
        assert profile['region_cache'] == (args.mode == 'fx')
        x = session.tensor(torch.arange(4096.))
        w = session.tensor(torch.ones(4096))
        aliases = [x.view(4096) for _ in range(args.handles - 2)]
        plan = RemoteTensorPlan.capture(session, program, x, w)
        expected = torch.arange(4096.) + 8

        def turn():
            start = time.perf_counter_ns()
            result = plan.observe(session, x, w)
            assert torch.equal(result, expected)
            return (time.perf_counter_ns() - start) / 1e6

        cold = turn()
        keys = session.__dict__.get('_region_plan_keys', {})
        assert bool(keys) == (args.mode == 'fx')
        before = session.stats()
        assert before['handles'] == args.handles
        assert before['unique_tensor_bytes'] == 32768
        warmups = [turn() for _ in range(WARMUPS)]
        # No intervening RPC, profile, sampling process or explicit GC at this
        # boundary. Default cyclic GC and ordinary lease renewal stay enabled.
        gc_before = gc.get_stats()
        usage_before = resource.getrusage(resource.RUSAGE_SELF)
        samples = [turn() for _ in range(BLOCK_SIZE * BLOCKS)]
        usage_after = resource.getrusage(resource.RUSAGE_SELF)
        gc_after = gc.get_stats()
        after = session.stats()
        assert after['handles'] == args.handles
        assert after['unique_tensor_bytes'] == 32768
        if args.mode == 'fx':
            assert after['region_plan_cache']['hits'] - before['region_plan_cache']['hits'] == WARMUPS + len(samples)
        else:
            assert not after['region_plan_cache']['enabled']
            assert after['region_plan_cache']['executable_entries'] == 0
        start = time.perf_counter_ns()
        session.close()
        drain = (time.perf_counter_ns() - start) / 1e6
    result = dict(source=djinn.__file__, cuda_initialized=torch.cuda.is_initialized(),
                  torch=torch.__version__, python=sys.version, executable=sys.executable,
                  deployment_profile=session.deployment_profile, handles=args.handles, mode=args.mode,
                  affinity=sorted(os.sched_getaffinity(0)),
                  cold_ms=cold, drain_ms=drain, warmup_raw_ms=warmups,
                  raw_ms=samples, summary=summarize(samples),
                  gc_before=gc_before, gc_after=gc_after,
                  cpu_user_s=usage_after.ru_utime - usage_before.ru_utime,
                  cpu_system_s=usage_after.ru_stime - usage_before.ru_stime,
                  voluntary_switches=usage_after.ru_nvcsw - usage_before.ru_nvcsw,
                  involuntary_switches=usage_after.ru_nivcsw - usage_before.ru_nivcsw,
                  stats_before=before, stats_after=after)
    assert not result['cuda_initialized']
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main()
