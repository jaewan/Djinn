"""Bounded actual-CUDA failure/slot-reuse qualification; no performance claim.

Run only with resubmission_pilot/run_guarded.py --exclusive-host. The preserved
legacy executor method supplies a negative control without editing the worktree.
The model, ring, hooks, streamer, execution guard and current executor are real;
the VMU stats/reset object is a stub, so this is not a public-server test.
"""
import argparse
import ast
import asyncio
import gc
import json
from pathlib import Path
import platform
import sys
import threading
import traceback
from types import MethodType, SimpleNamespace

import torch

from evidence import REPO, digest, seal, snapshot, verify, write_json

sys.path.insert(0, str(REPO))
from djinn.backend.runtime.ring_buffer import WeightRingBuffer
from djinn.backend.runtime.weight_hooks import RingBufferHookManager
from djinn.backend.runtime.weight_streamer import WeightStreamer
from djinn.server.gpu_serialization import gpu_execution_guard
from djinn.server import hybrid_executor as module


def legacy_method(protocol):
    capture = REPO / protocol['legacy_capture']
    verify(capture)
    source = capture / protocol['legacy_source']
    # Compile the actual preserved method, not a newly rewritten unfenced loop.
    tree = ast.parse(source.read_text(), filename=str(source))
    cls, = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'HybridExecutor']
    method, = [n for n in cls.body if isinstance(n, ast.AsyncFunctionDef)
               and n.name == 'execute_with_lazy_outputs']
    namespace = dict(module.__dict__)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), 'exec'), namespace)
    return namespace[method.name], digest(source)


async def one_arm(protocol, arm, old, out, index):
    dimension = protocol['dimension']
    trace = []

    class Block(torch.nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.layer = layer
            self.weight = torch.nn.Parameter(torch.full((dimension, dimension), float(layer + 1)),
                                             requires_grad=False)
            self.fail = False

        def forward(self, value):
            trace.append(self.layer)
            if self.fail:
                torch.cuda._sleep(protocol['delay_cycles'])
                self.witness.copy_(self.weight)
                self.read_done.record(torch.cuda.current_stream())
                raise RuntimeError('r9p injected after queued weight read')
            return value + self.weight

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList(Block(i) for i in range(protocol['model_layers']))

        def forward(self, input_ids):
            for block in self.model.layers:
                input_ids = block(input_ids)
            return input_ids

    model = Model().eval()
    device = torch.device('cuda:0')
    ring = WeightRingBuffer(capacity_bytes=protocol['ring_bytes'], device=device,
                           streaming_slots=protocol['streaming_slots'], slot_sizing=protocol['slot_sizing'],
                           residency_policy='registration', resident_aliases='separate')
    registration = ring.register_model('r9p', model.state_dict())
    if ([b.block_idx for b in registration.blocks if b.is_resident] != [0]
            or len(registration.streaming_slots) != 1
            or [b.param_names for b in registration.blocks] != [[f'model.layers.{i}.weight'] for i in range(4)]):
        raise ValueError('unexpected ring geometry; do not silently change fixture')
    streamer = WeightStreamer(ring, device=device)
    manager = RingBufferHookManager(model, ring, 'r9p', streamer=streamer)
    manager.install_hooks()
    model._djinn_ring_streaming = manager
    hybrid = object.__new__(module.HybridExecutor)
    hybrid.stream_compute = torch.cuda.Stream()
    hybrid.meta_simulator = hybrid.phase_executor = None
    hybrid.model_cache = {}
    stats = dict(vmu_total_allocated_mb=0, vmu_total_capacity_mb=1,
                 vmu_utilization_percent=0, persistent_allocated_mb=0)
    hybrid.vmu = SimpleNamespace(device=device, lock=threading.RLock(),
                                 reset_stack=lambda: None, get_stats=lambda: stats)
    if arm == 'legacy':
        hybrid.execute_with_lazy_outputs = MethodType(old, hybrid)
    victim = model.model.layers[protocol['failed_layer']]
    victim.witness = torch.empty((dimension, dimension), dtype=torch.float32, device=device)
    victim.read_done = torch.cuda.Event()
    inputs = {'input_ids': torch.zeros((dimension, dimension), dtype=torch.float32, device=device)}

    async def execute(owner):
        async with gpu_execution_guard(phase='r9p-fault'):
            return await hybrid.execute_with_lazy_outputs(model, inputs, session_id=owner, return_lazy=False)

    try:
        torch.cuda._sleep(1)  # Initialize the delay kernel before the controlled error.
        warm, _ = await execute('warm')
        assert torch.equal(warm, torch.full_like(warm, 10))
        trace.clear()
        victim.fail = True
        try:
            await execute('A')
        except RuntimeError as error:
            if str(error) != 'r9p injected after queued weight read':
                raise
        else:
            raise AssertionError('fault was not reached')
        pending_after_release = not victim.read_done.query()
        visits_A = list(trace)
        victim.fail = False
        trace.clear()
        after, _ = await execute('B')
        torch.cuda.synchronize()
        witness = victim.witness.cpu()
        expected = torch.full_like(witness, float(protocol['failed_layer'] + 1))
        payload = {'witness': witness, 'expected': expected, 'next_output': after}
        file = f'arm_{index}_{arm}.pt'
        torch.save(payload, out / file)
        row = dict(index=index, arm=arm, pending_after_guard_release=pending_after_release,
                   witness_equal=torch.equal(witness, expected), witness_unique=witness.unique().tolist(),
                   subsequent_output_equal=torch.equal(after, torch.full_like(after, 10)),
                   visits_A=visits_A, visits_B=list(trace), payload=file,
                   ring_bytes=ring.buffer.numel(), streamed_blocks=[b.block_idx for b in registration.blocks if not b.is_resident],
                   streamed_bytes=streamer.stats['total_bytes_prefetched'])
        if visits_A != [0, 1, 2] or row['visits_B'] != [0, 1, 2, 3]:
            raise AssertionError('unexpected execution path')
        return row
    finally:
        torch.cuda.synchronize()
        manager.remove_hooks()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--protocol', type=Path, default=Path(__file__).with_name('r9p_protocol.json'))
    args = ap.parse_args()
    protocol = json.loads(args.protocol.read_text())
    out = snapshot(args.out)
    write_json(out / 'protocol.json', protocol)
    report = {'completed': False, 'qualified': False, 'rows': [],
              'scope': protocol['scope'], 'python': platform.python_version(), 'torch': torch.__version__,
              'protocol_sha256': digest(args.protocol)}
    try:
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA qualification requires the exclusive GPU launcher')
        old, report['legacy_source_sha256'] = legacy_method(protocol)
        report['gpu'] = torch.cuda.get_device_name(0)
        for index, arm in enumerate(protocol['arm_order']):
            row = asyncio.run(one_arm(protocol, arm, old, out, index))
            report['rows'].append(row)
            print(json.dumps(row), flush=True)
            gc.collect()  # No per-request flushing; each arm constructs a fresh ring/model.
        report['completed'] = True
        current = [r for r in report['rows'] if r['arm'] == 'current']
        legacy = [r for r in report['rows'] if r['arm'] == 'legacy']
        report['current_fence_qualified'] = all(not r['pending_after_guard_release'] and r['witness_equal']
                                                  and r['subsequent_output_equal'] for r in current)
        report['legacy_hazard_reproduced'] = all(r['pending_after_guard_release'] and not r['witness_equal']
                                                   for r in legacy)
        report['qualified'] = (len(current) == len(legacy) == 2 and report['current_fence_qualified']
                               and report['legacy_hazard_reproduced'])
    except BaseException as error:
        report.update(error=repr(error), traceback=traceback.format_exc())
    finally:
        write_json(out / 'result.json', report)
        seal(out)
    print(json.dumps({'completed': report['completed'], 'qualified': report['qualified'], 'error': report.get('error')}))
    return 0 if report['qualified'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
