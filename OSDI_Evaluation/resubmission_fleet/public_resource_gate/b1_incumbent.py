"""B1 adapter for the installed capable vLLM engine and its managed lifecycle.

Only a main-owned bounded supervisor may launch this module's GPU roles.
APC, ready batching, compilation and natural request release are retained.
"""
from __future__ import annotations

import argparse
from array import array
from contextlib import contextmanager
import hashlib
import json
import math
from multiprocessing.connection import Client
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(HERE.parent)]
from OSDI_Evaluation.resubmission_fleet.public_resource_gate import b1_contract as spec
from OSDI_Evaluation.resubmission_fleet.small_matched import incumbent as shared

shared.PYTHON = shared.base.PYTHON = spec.BASELINE_PYTHON
EXTENSION = 'OSDI_Evaluation.resubmission_fleet.public_resource_gate.b1_incumbent.B1Worker'
ORIGINAL_ENGINE_CONFIG = shared.base.engine_config


@contextmanager
def bindings(module, **values):
    previous = {name: getattr(module, name) for name in values}
    try:
        for name, value in values.items():
            setattr(module, name, value)
        yield
    finally:
        for name, value in previous.items():
            setattr(module, name, value)


def engine_config():
    return dict(ORIGINAL_ENGINE_CONFIG(), kv_cache_memory_bytes=spec.KV_CACHE_BYTES,
                gpu_memory_utilization=.45, max_logprobs=-1, logprobs_mode='raw_logits')


def sampling_kwargs():
    return dict(shared.base.sampling_kwargs('timed'), logprobs=-1)


class B1Worker(shared.R9XWorkerObservation):
    """Named worker extension: fixed owned ballast, with no serving overrides."""

    def b1_fixed_ballast(self, size):
        import torch
        spec.require(type(size) is int and size in (0, spec.BALLAST_BYTES), 'unselected ballast')
        spec.require(not getattr(self, '_b1_attempted', False), 'ballast installation is one-shot')
        self._b1_attempted = True
        self._b1_ballast = []
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        before = shared.worker_allocator_observation(self)
        spec.require(before['allocated_bytes'] + size <= spec.MAX_GPU_BYTES, 'fixed ballast exceeds declared live cap')
        remaining = size
        while remaining:
            chunk = min(remaining, spec.GIB)
            free, _ = torch.cuda.mem_get_info()
            spec.require(free - chunk >= 256 * 1024 ** 2, 'fixed ballast would spend physical safety reserve')
            value = torch.empty(chunk, dtype=torch.uint8, device='cuda')
            value[0], value[-1] = 37, 73
            self._b1_ballast.append(value)
            del value
            remaining -= chunk
        torch.cuda.synchronize()
        result = self.r9x_allocator_observation()
        result['before_allocated_bytes'] = before['allocated_bytes']
        spec.require(result['ballast_bytes'] == size, 'ballast ownership mismatch')
        return result

    def b1_release_ballast(self):
        import torch
        self._b1_ballast = []
        torch.cuda.synchronize()
        return self.r9x_allocator_observation()

    def r9x_allocator_observation(self):
        result = shared.worker_allocator_observation(self)
        result['ballast_bytes'] = sum(t.numel() for t in getattr(self, '_b1_ballast', []))
        spec.require(result['peak_allocated_bytes'] <= spec.MAX_GPU_BYTES, 'observed allocation peak exceeds41GiB')
        return result


def pack_full_outputs(requests, outputs, *, vocab=spec.VOCAB):
    """Actual engine raw logits become an owned little-endian FP32 CPU vector."""
    rows = shared.base.pack_outputs(requests, outputs, diagnostic=False)
    for row, output in zip(rows, outputs, strict=True):
        spec.require(not row.get('error'), 'invalid engine endpoint: ' + repr(row.get('error')))
        steps = output.outputs[0].logprobs
        spec.require(steps is not None and len(steps) == 2, 'missing complete raw logits')
        argmax = []
        payload = None
        for distribution in steps:
            spec.require(set(distribution) == set(range(vocab)), 'missing/extra raw vocabulary entries')
            values = [float(distribution[i].logprob) for i in range(vocab)]
            spec.require(all(math.isfinite(x) for x in values), 'nonfinite raw vocabulary')
            argmax.append(max(range(vocab), key=values.__getitem__))
            payload = array('f', values)
        spec.require(argmax == row['generated_ids'], 'raw-logit greedy output mismatch')
        if sys.byteorder != 'little':
            payload.byteswap()
        body = payload.tobytes()
        spec.require(len(body) == 4 * vocab, 'unexpected native float width')
        row.update(cpu_logits=body, cpu_logits_sha256=hashlib.sha256(body).hexdigest(),
                   cpu_logits_shape=[1, 1, vocab], cpu_logits_dtype='float32',
                   cpu_logits_byteorder='little', step_argmax_ids=argmax,
                   vocabulary_mode='raw_logits', receive_endpoint='complete_ids_and_cpu_vocabulary')
    return rows


class Adapter:
    worker_extension = EXTENSION
    engine_config = staticmethod(engine_config)
    sampling_kwargs = staticmethod(sampling_kwargs)

    def __init__(self, out, condition):
        self.out, self.condition = Path(out), condition

    def ready(self, llm):
        cache = llm.llm_engine.vllm_config.cache_config
        model = llm.llm_engine.vllm_config.model_config
        result = {'schema': 'b1-incumbent-adapter/1', 'condition': self.condition,
            'kv_cache_memory_bytes': cache.kv_cache_memory_bytes,
            'num_gpu_blocks': cache.num_gpu_blocks, 'block_size': cache.block_size,
            'enable_prefix_caching': cache.enable_prefix_caching,
            'max_logprobs': model.max_logprobs, 'logprobs_mode': model.logprobs_mode,
            'sampling': sampling_kwargs(), 'host_kv_cache_bytes': 0}
        spec.require(result['kv_cache_memory_bytes'] == spec.KV_CACHE_BYTES and
            result['enable_prefix_caching'] is True and result['block_size'] == 16 and
            type(result['num_gpu_blocks']) is int and result['num_gpu_blocks'] >= 528 and
            result['num_gpu_blocks'] * 16 * 57344 <= spec.KV_CACHE_BYTES and
            result['max_logprobs'] == -1 and result['logprobs_mode'] == 'raw_logits',
            'actual engine did not resolve to selected capable/full-vector policy')
        return result

    def pack_outputs(self, requests, outputs):
        rows = pack_full_outputs(requests, outputs)
        shared.event(self.out, 'b1_engine_outputs', rows=[
            {k: v for k, v in r.items() if k != 'cpu_logits'} for r in rows])
        return rows

    def handles(self, op):
        return op in ('b1_ballast', 'b1_release')

    def command(self, llm, command):
        spec.require(llm.llm_engine.get_num_unfinished_requests() == 0, 'ballast requires finished request boundary')
        op = command['op']
        if op == 'b1_ballast':
            size = spec.BALLAST_BYTES if self.condition == 'pressure' else 0
            spec.require(command.get('bytes') == size, 'client changed fixed pressure')
            result = llm.collective_rpc('b1_fixed_ballast', args=(size,), timeout=60)
        else:
            result = llm.collective_rpc('b1_release_ballast', timeout=60)
        spec.require(type(result) is list and len(result) == 1, 'missing selected worker command receipt')
        shared.event(self.out, 'b1_ballast_command', operation=op, result=result)
        return {'workers': result}


def client(out, fixture, condition):
    import torch
    spec.require(torch.cuda.device_count() == 0 and not torch.cuda.is_initialized(), 'client is not CPU-only')
    ready = json.loads((out / 'ready.json').read_text())
    spec.require(ready['fixture_sha256'] == spec.identity(fixture) and
                 ready['adapter']['condition'] == condition, 'worker/client contract differs')
    report = {'schema': 'b1-incumbent-comparison/1', 'arm': 'incumbent_apc', 'condition': condition,
              'fixture': fixture, 'fixture_sha256': spec.identity(fixture),
              'contract_sha256': spec.identity(spec.contract(fixture)), 'server_info': ready,
              'client_visible_gpus': 0, 'client_cuda_initialized': False, 'requests': []}
    with Client(shared.base.ADDRESS, authkey=shared.base.AUTH) as connection:
        def emit(kind, **values):
            shared.event(out, 'b1_' + kind, **values)

        def request(op, **values):
            begin = time.monotonic_ns()
            connection.send({'op': op, **values})
            spec.require(connection.poll(600), 'bounded baseline response deadline')
            reply = connection.recv()
            end = time.monotonic_ns()
            receipt = {'op': op, 'started_ns': begin, 'ended_ns': end,
                       'ids': [r['id'] for r in values.get('rows', [])], 'ok': reply.get('ok')}
            report['requests'].append(receipt)
            emit('client_response', **receipt)
            spec.require(reply.get('ok') is True, 'worker request failed: ' + repr(reply))
            for row in reply.get('rows', []):
                payload = row.pop('cpu_logits')
                spec.require(type(payload) is bytes and len(payload) == 4 * spec.VOCAB and
                             hashlib.sha256(payload).hexdigest() == row['cpu_logits_sha256'],
                             'client received invalid CPU vocabulary payload')
                name = row['id'] + '.f32'
                spec.require(Path(name).name == name and '/' not in name, 'invalid endpoint file name')
                with (out / name).open('xb') as stream:
                    stream.write(payload)
                row.update(cpu_logits_file=name, cpu_received_sha256=hashlib.sha256(payload).hexdigest(),
                           client_receive_complete_ns=end)
                emit('client_vector', id=row['id'], file=name, sha256=row['cpu_received_sha256'],
                     bytes=len(payload))
            return reply

        try:
            report.update(spec.run_incumbent_protocol(fixture['rows'][0], condition, request, emit))
            report['completed'] = True
        except BaseException as exc:
            report['failure'] = repr(exc)
            raise
        finally:
            try:
                report['shutdown_ack'] = request('stop').get('ok') is True
            except Exception as exc:
                report['shutdown_error'] = repr(exc)
            shared.write_json(out / 'client_report.json', report)
    return 0 if report.get('completed') and report.get('shutdown_ack') and not report.get('failure') else 2


def run(out, fixture_path, fixture, condition):
    original_capture, original_write = shared.capture, shared.write_json

    def capture(path, extra=()):
        return original_capture(path, extra=[*extra, *HERE.glob('b1_*.py'), HERE / 'test_b1_comparison.py',
                                             Path(shared.__file__)])

    def write(path, value):
        if Path(path).name == 'protocol.json':
            value = dict(value, schema='b1-incumbent-protocol/1', num_complete_visits=12,
                         condition=condition, engine_config=engine_config(), sampling=sampling_kwargs(),
                         comparison_contract=spec.contract(fixture))
        original_write(path, value)

    with bindings(shared, __file__=str(Path(__file__).resolve()), capture=capture, write_json=write), \
            bindings(shared.base, engine_config=engine_config):
        return shared.run(out, fixture_path, fixture, 'none')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=('run', 'worker', 'client'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--fixture', type=Path, required=True)
    parser.add_argument('--connector', choices=('none',), default='none')
    parser.add_argument('--condition', choices=spec.CONDITIONS,
                        default=os.environ.get('DJINN_B1_COMPARISON_CONDITION'))
    args = parser.parse_args()
    spec.require(args.condition in spec.CONDITIONS, 'fixed condition is required')
    os.environ['DJINN_B1_COMPARISON_CONDITION'] = args.condition
    fixture = spec.validate_fixture(json.loads(args.fixture.read_text()))
    out = args.out.resolve()
    if args.role == 'run':
        return run(out, args.fixture.resolve(), fixture, args.condition)
    if args.role == 'worker':
        return shared.worker(out, fixture, 'none', adapter=Adapter(out, args.condition))
    return client(out, fixture, args.condition)


if __name__ == '__main__':
    raise SystemExit(main())
