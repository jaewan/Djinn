"""CPU-only preparation/execution probe; not endpoint or GPU kernel timing.

Runs the real group preparer/interpreter with an isolated in-memory session.
No network, GPU context, or worker acquisition. Output is descriptive JSON.
"""
import argparse
import json
import statistics
import time
import threading
from types import SimpleNamespace

import torch
from djinn.core.remote_tensor_region import REGION_SCHEMA, input_signature
from djinn.frontend.core.operator_identity import identity_from_callable
from djinn.server.remote_region_cache import RegionMetadataCache
from djinn.server.remote_tensor_groups import prepare_group
from djinn.server.remote_tensor_runtime import RemoteTensorRuntime, TensorSession


def case(handles, nodes, *, functional=False):
    runtime = RemoteTensorRuntime.__new__(RemoteTensorRuntime)
    runtime.device = torch.device('cpu')
    runtime.max_bytes = 16 * 1024 ** 2
    runtime.max_handles = 256
    runtime.worker_capacity_bytes = None
    runtime.executions = 0
    runtime.shared = {}
    runtime.region_executor = 'interpreted'
    runtime.region_telemetry_batch = True
    runtime.region_plan_cache = RegionMetadataCache(enabled=False)
    table = {f'h{i}': (f'private:{i}', torch.ones(8)) for i in range(handles)}
    runtime.stats = lambda: {'unique_tensor_bytes': handles * 32}
    record = TensorSession(None, handles=table, versions={sid: 0 for sid, _ in table.values()})
    # This isolated probe has no placement-store entries. Admission still reads
    # the real runtime's locked session inventory rather than diagnostic stats.
    runtime.lock = threading.RLock()
    runtime.sessions = {"probe": record}
    runtime.residency = SimpleNamespace(resident_backings=lambda: {})
    func = torch.ops.aten.add.Scalar if functional else torch.ops.aten.add_.Scalar
    previous = 'h0'
    operations = []
    for index in range(nodes):
        output = f'group:{index}'
        operations.append(dict(operator=identity_from_callable(func).to_dict(),
            args={'tuple': [{'tensor': previous}, 1]}, kwargs={'dict': {}}, outputs=[output]))
        previous = output
    request = dict(op='group', nodes=operations, expected_versions=dict(record.versions))
    if functional:
        request['region'] = dict(schema=REGION_SCHEMA, inputs=['h0'],
            guards=input_signature([runtime.descriptor('h0', table['h0'], record.versions)]),
            exports=[previous], effect='functional', device='cpu')
    return runtime, record, request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials', type=int, default=100)
    parser.add_argument('--warmup', type=int, default=20)
    args = parser.parse_args()
    if args.trials <= 0 or args.warmup < 0:
        parser.error('trials must be positive and warmup nonnegative')
    rows = []
    for handles in (2, 64, 240):
        for nodes in (1, 12):
            for functional in (False, True):
                owner, record, request = case(handles, nodes, functional=functional)
                timings = []
                for iteration in range(args.warmup + args.trials):
                    started = time.perf_counter_ns()
                    shadow = prepare_group(owner, record, request).operation()
                    elapsed = (time.perf_counter_ns() - started) / 1e6
                    # The candidate is discarded; authoritative originals stay unchanged.
                    output = shadow.handles[f'group:{nodes - 1}'][1]
                    if not torch.equal(output, torch.full((8,), 1. + nodes)):
                        raise RuntimeError('probe output mismatch')
                    del shadow, output
                    if iteration >= args.warmup:
                        timings.append(elapsed)
                rows.append(dict(handles=handles, nodes=nodes, functional=functional,
                                 median_ms=statistics.median(timings), raw_ms=timings))
    print(json.dumps(dict(scope='CPU group prepare/interpreter only; no RPC or GPU',
                          torch_version=torch.__version__, trials=args.trials,
                          warmup=args.warmup, rows=rows), indent=2))


if __name__ == '__main__':
    main()
