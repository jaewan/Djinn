"""Bounded opt-in normal-path timing; no tensor readbacks or new CUDA waits.

CPU spans are inclusive. CUDA event intervals are read only after both public
requests complete. Event placement and Python wrappers have observer overhead;
the matched uninstrumented acquisition remains a separate endpoint.
"""
import asyncio
from contextlib import ExitStack, asynccontextmanager
import contextvars
import functools
import hashlib
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

SCHEMA = 'capacity-service-profile/1'
MAX_ROWS = 12000
MAX_GPU_INTERVALS = 1024
MAX_REQUESTS = 2
TICK_SECONDS = 0.01


class ServiceProfile:
    def __init__(self, out):
        self.out = Path(out)
        self.rows, self.gpu, self.requests = [], [], []
        self.request = contextvars.ContextVar('service_profile_request', default=None)
        self.prefetch = contextvars.ContextVar('service_profile_prefetch', default=None)
        self.staging = contextvars.ContextVar('service_profile_staging', default=False)
        self.copying = contextvars.ContextVar('service_profile_copying', default=False)
        self.active, self.passes, self.model_passes, self.block_pairs = set(), {}, {}, {}
        self.anchor = None
        self.timer = None
        self.finished = False
        self.stack = ExitStack()

    def row(self, kind, **fields):
        if len(self.rows) >= MAX_ROWS:
            raise RuntimeError('SERVICE_PROFILE_ROW_LIMIT')
        row = dict(kind=kind, request_id=self.request.get(),
                   start_ns=time.monotonic_ns(), end_ns=None, **fields)
        self.rows.append(row)
        return row

    def cpu_wrap(self, function, kind):
        @functools.wraps(function)
        def wrapped(*args, **kwargs):
            if self.request.get() is None:
                return function(*args, **kwargs)
            row = self.row(kind)
            try:
                return function(*args, **kwargs)
            finally:
                row['end_ns'] = time.monotonic_ns()
        return wrapped

    def event(self):
        import torch
        stream = torch.cuda.current_stream()
        if self.anchor is None:
            self.anchor = torch.cuda.Event(enable_timing=True)
            self.anchor.record(stream)
        event = torch.cuda.Event(enable_timing=True)
        event.record(stream)
        return event

    def gpu_begin(self, kind, **fields):
        if len(self.gpu) >= MAX_GPU_INTERVALS:
            raise RuntimeError('SERVICE_PROFILE_GPU_LIMIT')
        row = dict(kind=kind, request_id=self.request.get(), **fields)
        pair = [row, self.event(), None]
        self.gpu.append(pair)
        return pair

    def install(self):
        import torch
        from djinn.server.server import DjinnServer
        from djinn.server import gpu_serialization
        from djinn.backend.runtime.weight_streamer import WeightStreamer
        from djinn.backend.runtime.weight_hooks import RingBufferHookManager
        original = DjinnServer._handle_execute_model

        @functools.wraps(original)
        async def request(server, payload):
            if len(self.requests) >= MAX_REQUESTS:
                raise RuntimeError('SERVICE_PROFILE_REQUEST_LIMIT')
            request_id = payload.get('_session_id') or payload.get('session_id')
            if not isinstance(request_id, str) or not request_id or request_id in self.requests:
                raise RuntimeError('SERVICE_PROFILE_REQUEST_ID')
            self.requests.append(request_id)
            self.active.add(request_id)
            token = self.request.set(request_id)
            row = self.row('server_handler', fingerprint=payload.get('fingerprint'),
                           arrival_boundary='decoded EXECUTE_MODEL handler entry')
            try:
                result = await original(server, payload)
                row['success'] = isinstance(result, dict) and result.get('status') == 'success'
                return result
            finally:
                row['end_ns'] = time.monotonic_ns()
                row['reported_queue_ms'] = payload.get('_queue_latency_ms')
                self.active.remove(request_id)
                self.request.reset(token)
        self.stack.enter_context(patch.object(DjinnServer, '_handle_execute_model', request))

        guard_original = gpu_serialization.gpu_execution_guard
        @asynccontextmanager
        async def guard(*args, **kwargs):
            if self.request.get() is None:
                async with guard_original(*args, **kwargs):
                    yield
                return
            row = self.row('gpu_admission', phase=kwargs.get('phase', 'unknown'))
            try:
                async with guard_original(*args, **kwargs):
                    row['granted_ns'] = time.monotonic_ns()
                    yield
            finally:
                row['end_ns'] = time.monotonic_ns()
        self.stack.enter_context(patch.object(gpu_serialization, 'gpu_execution_guard', guard))

        stage_original = WeightStreamer._stage_block
        @functools.wraps(stage_original)
        def stage(streamer, block, capacity):
            if self.request.get() is None:
                return stage_original(streamer, block, capacity)
            row = self.row('host_stage', **(self.prefetch.get() or dict(
                block=block.block_name, bytes=block.total_bytes)))
            token = self.staging.set(True)
            try:
                return stage_original(streamer, block, capacity)
            finally:
                row['end_ns'] = time.monotonic_ns()
                self.staging.reset(token)
        self.stack.enter_context(patch.object(WeightStreamer, '_stage_block', stage))
        fence_original = torch.cuda.Event.synchronize
        @functools.wraps(fence_original)
        def fence(event, *args, **kwargs):
            if not self.staging.get():
                return fence_original(event, *args, **kwargs)
            row = self.row('staging_reuse_fence', **(self.prefetch.get() or {}))
            try:
                return fence_original(event, *args, **kwargs)
            finally:
                row['end_ns'] = time.monotonic_ns()
        self.stack.enter_context(patch.object(torch.cuda.Event, 'synchronize', fence))

        prefetch_original = WeightStreamer.prefetch_block
        @functools.wraps(prefetch_original)
        def prefetch(streamer, model_id, block_idx):
            if self.request.get() is None:
                return prefetch_original(streamer, model_id, block_idx)
            block = streamer.ring_buffer.registrations[model_id].blocks[block_idx]
            token = self.prefetch.set(dict(fingerprint=model_id, block=block.block_name,
                block_idx=block_idx, bytes=block.total_bytes,
                pass_id=self.model_passes.get((model_id, self.request.get()))))
            try:
                return prefetch_original(streamer, model_id, block_idx)
            finally:
                self.prefetch.reset(token)
        self.stack.enter_context(patch.object(WeightStreamer, 'prefetch_block', prefetch))
        copy_original = torch.Tensor.copy_
        @functools.wraps(copy_original)
        def copy(destination, source, *args, **kwargs):
            metadata = self.prefetch.get()
            if (self.copying.get() or metadata is None or not destination.is_cuda or source.device.type != 'cpu'):
                return copy_original(destination, source, *args, **kwargs)
            # Torch's default-device __torch_function__ mode can dispatch the
            # saved primitive through this patched method again. Observe the
            # outer operation once; distinct later copies still get events.
            token = self.copying.set(True)
            try:
                pair = self.gpu_begin('weight_h2d', **metadata)
                try:
                    return copy_original(destination, source, *args, **kwargs)
                finally:
                    pair[2] = self.event()
            finally:
                self.copying.reset(token)
        self.stack.enter_context(patch.object(torch.Tensor, 'copy_', copy))

        pass_original = RingBufferHookManager._begin_model_pass
        @functools.wraps(pass_original)
        def begin_pass(manager, module, inputs):
            key = (id(manager), self.request.get())
            self.passes[key] = self.passes.get(key, 0) + 1
            self.model_passes[(manager.model_id, self.request.get())] = self.passes[key]
            return pass_original(manager, module, inputs)
        self.stack.enter_context(patch.object(RingBufferHookManager, '_begin_model_pass', begin_pass))
        pre_original = RingBufferHookManager._create_block_pre_hook
        def pre_factory(manager, block_idx):
            hook = pre_original(manager, block_idx)
            @functools.wraps(hook)
            def pre(module, inputs):
                row = (self.row('block_pre_hook', fingerprint=manager.model_id,
                                block_idx=block_idx) if self.request.get() is not None else None)
                try:
                    result = hook(module, inputs)
                finally:
                    if row is not None:
                        row['end_ns'] = time.monotonic_ns()
                if self.request.get() is not None and manager.ring_buffer.device.type == 'cuda':
                    block = manager.ring_buffer.registrations[manager.model_id].blocks[block_idx]
                    pass_id = self.passes[(id(manager), self.request.get())]
                    key = (id(manager), self.request.get(), pass_id, block_idx)
                    if key in self.block_pairs:
                        raise RuntimeError('SERVICE_PROFILE_DUPLICATE_BLOCK')
                    self.block_pairs[key] = self.gpu_begin('block_compute',
                        fingerprint=manager.model_id, block=block.block_name,
                        block_idx=block_idx, pass_id=pass_id, resident=block.is_resident)
                return result
            return pre
        post_original = RingBufferHookManager._create_block_post_hook
        def post_factory(manager, block_idx):
            hook = post_original(manager, block_idx)
            @functools.wraps(hook)
            def post(module, inputs, output):
                result = hook(module, inputs, output)
                if self.request.get() is not None and manager.ring_buffer.device.type == 'cuda':
                    key = (id(manager), self.request.get(),
                           self.passes[(id(manager), self.request.get())], block_idx)
                    self.block_pairs[key][2] = self.event()
                return result
            return post
        self.stack.enter_context(patch.object(RingBufferHookManager, '_create_block_pre_hook', pre_factory))
        self.stack.enter_context(patch.object(RingBufferHookManager, '_create_block_post_hook', post_factory))
        return self

    def start_loop(self):
        if self.timer is not None:
            raise RuntimeError('SERVICE_PROFILE_ALREADY_STARTED')
        self._schedule()

    def _schedule(self):
        due = time.monotonic_ns() + int(TICK_SECONDS * 1e9)
        self.timer = asyncio.get_running_loop().call_later(TICK_SECONDS, self._tick, due)

    def _tick(self, due):
        if self.finished:
            return
        try:
            if self.requests:
                row = self.row('loop_tick', due_ns=due, active_requests=sorted(self.active))
                row['end_ns'] = row['start_ns']
            if not self.active and (self.out/'service_profile.collect').exists():
                self.flush()
                return
            self._schedule()
        except BaseException as exc:
            self.finished = True
            self.stack.close()
            (self.out/'service_profile.error.json').write_text(json.dumps(dict(error=repr(exc))))

    def flush(self):
        if self.active or self.finished:
            raise RuntimeError('SERVICE_PROFILE_NOT_QUIESCENT')
        intervals = []
        for row, start, end in self.gpu:
            if end is None or not start.query() or not end.query() or not self.anchor.query():
                raise RuntimeError('SERVICE_PROFILE_EVENTS_INCOMPLETE')
            intervals.append(dict(row, start_ms=self.anchor.elapsed_time(start),
                                  end_ms=self.anchor.elapsed_time(end),
                                  duration_ms=start.elapsed_time(end)))
        value = dict(schema=SCHEMA, status='COMPLETE', pid=os.getpid(),
            requests=self.requests, cpu_spans=self.rows, gpu_intervals=intervals,
            limits=dict(rows=MAX_ROWS, gpu_intervals=MAX_GPU_INTERVALS, requests=MAX_REQUESTS),
            observer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            scope='instrumented normal execution; no tensor D2H observer or added CUDA waits',
            limitations=['CPU and GPU clocks are separate; no cross-clock subtraction.',
                         'Wrapper/event/heartbeat overhead is included; compare normal acquisition separately.',
                         'Handler arrival follows wire decode; client end-to-end includes earlier waiting.',
                         'Evidence persists only after requests; no pre-flush crash durability.'])
        temp = self.out/'service_profile.json.tmp'
        temp.write_text(json.dumps(value, allow_nan=False))
        temp.replace(self.out/'service_profile.json')
        self.finished = True
        if self.timer is not None:
            self.timer.cancel()
        self.stack.close()


def adapted_profile_sources(client, server, out):
    from .public_qualification import replace_once
    client = replace_once(client, '    t0 = time.perf_counter()\n    out = await mgr.execute_model',
        '    client_start_ns = time.monotonic_ns()\n    t0 = time.perf_counter()\n    out = await mgr.execute_model')
    client = replace_once(client, '    elapsed_ms = (time.perf_counter() - t0) * 1000.0\n',
        '    client_end_ns = time.monotonic_ns()\n    elapsed_ms = (time.perf_counter() - t0) * 1000.0\n')
    client = replace_once(client, '    return {**final, "elapsed_ms": elapsed_ms,',
        '    return {**final, "client_start_ns": client_start_ns, "client_end_ns": client_end_ns, '
        '"profile_request_id": hints["session_id"], "elapsed_ms": elapsed_ms,')
    server = ('from OSDI_Evaluation.resubmission_replay.capacity_a40.service_profile import ServiceProfile\n'
              f'_service_profile = ServiceProfile({str(Path(out).resolve())!r}).install()\n') + server
    server = replace_once(server, '    await s.start()\n',
        '    await s.start()\n    _service_profile.start_loop()\n')
    compile(client, '<profile-client>', 'exec')
    compile(server, '<profile-server>', 'exec')
    return client, server


def collect_profile(out, timeout_s=10.0):
    out = Path(out)
    (out/'service_profile.collect').touch(exist_ok=False)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        failure = out/'service_profile.error.json'
        if failure.exists():
            raise RuntimeError(failure.read_text())
        path = out/'service_profile.json'
        if path.exists():
            result = json.loads(path.read_text())
            if result.get('schema') != SCHEMA or result.get('status') != 'COMPLETE':
                raise ValueError('invalid service profile')
            return result
        time.sleep(0.025)
    raise TimeoutError('service profile collection timed out')


def summarize_profile(capture):
    """Read measured intervals; numerical/source/contract qualification is /5."""
    capture = Path(capture)
    value = json.loads((capture/'service_profile.json').read_text())
    envelopes = json.loads((capture/'request_envelopes.json').read_text())
    results = [json.loads((capture/name).read_text()) for name in ('result.json', 'result_repeat.json')]
    observations = json.loads((capture/'worker_observations.json').read_text())
    scope = json.loads((capture/'scope.json').read_text())
    manifest = json.loads((capture/'source_manifest.json').read_text())
    rows, gpu = value['cpu_spans'], value['gpu_intervals']
    ids = [r.get('profile_request_id') for r in results]
    expected_blocks = observations[0]['physical_blocks'] if len(observations) == 1 else []
    fingerprint = observations[0].get('fingerprint') if len(observations) == 1 else None
    expected_h2d = sum(b['bytes'] for b in expected_blocks if not b['resident'])
    host_backing = scope.get('host_backing')
    checks = dict(schema=value.get('schema') == SCHEMA and value.get('status') == 'COMPLETE',
        selected_host_backing=host_backing in ('bounded', 'pinned'),
        observer_source=value.get('observer_sha256') == manifest.get(
            'OSDI_Evaluation/resubmission_replay/capacity_a40/service_profile.py'),
        request_identity=len(ids) == len(set(ids)) == 2 and ids == value['requests'],
        cpu_intervals=all(type(r.get('start_ns')) is int and type(r.get('end_ns')) is int
                          and r['end_ns'] >= r['start_ns'] for r in rows),
        gpu_intervals=bool(gpu) and all(r['end_ms'] >= r['start_ms'] and r['duration_ms'] >= 0
                                       and abs(r['duration_ms'] - (r['end_ms'] - r['start_ms'])) < .01
                                       for r in gpu),
        gpu_identity=all(r.get('fingerprint') == fingerprint and r.get('request_id') in ids for r in gpu),
        parent_inventory=[e['label'] for e in envelopes] == ['first', 'repeat'])
    summary = []
    for index, (rid, result, envelope) in enumerate(zip(ids, results, envelopes)):
        selected = [r for r in rows if r.get('request_id') == rid]
        handlers = [r for r in selected if r['kind'] == 'server_handler']
        device = [r for r in gpu if r.get('request_id') == rid]
        compute = [r for r in device if r['kind'] == 'block_compute']
        copies = [r for r in device if r['kind'] == 'weight_h2d']
        tokens = result['requested']
        checks[f'request{index}_handler'] = len(handlers) == 1 and handlers[0].get('success') is True
        checks[f'request{index}_boundaries'] = (
            envelope['start_ns'] <= result['client_start_ns'] <= result['client_end_ns'] <= envelope['end_ns'])
        checks[f'request{index}_compute_coverage'] = (
            len(compute) == tokens * len(expected_blocks)
            and {(r['pass_id'], r['block']) for r in compute} ==
                {(p, b['name']) for p in range(1, tokens + 1) for b in expected_blocks})
        checks[f'request{index}_h2d_bytes'] = sum(r['bytes'] for r in copies) == tokens * expected_h2d
        stages = [r for r in selected if r['kind'] == 'host_stage']
        checks[f'request{index}_stage_bytes'] = (
            sum(r['bytes'] for r in stages) == tokens * expected_h2d if host_backing == 'bounded'
            else not stages if host_backing == 'pinned' else False)
        def cpu_total(kind):
            return sum(r['end_ns'] - r['start_ns'] for r in selected if r['kind'] == kind)/1e6
        ticks = [r for r in rows if r['kind'] == 'loop_tick'
                 and envelope['start_ns'] <= r['start_ns'] <= envelope['end_ns']]
        summary.append(dict(label=envelope['label'], request_id=rid,
            endpoint='first may include registration/setup' if index == 0 else 'repeat with reused registration',
            client_execute_ms=(result['client_end_ns'] - result['client_start_ns'])/1e6,
            parent_request_ms=(envelope['end_ns'] - envelope['start_ns'])/1e6,
            server_handler_ms=cpu_total('server_handler'),
            host_stage_inclusive_ms=cpu_total('host_stage'),
            staging_reuse_fence_included_ms=cpu_total('staging_reuse_fence'),
            pre_hook_inclusive_ms=cpu_total('block_pre_hook'),
            gpu_admission_wait_ms=sum(r['granted_ns'] - r['start_ns'] for r in selected
                if r['kind'] == 'gpu_admission' and 'granted_ns' in r)/1e6,
            block_compute_interval_sum_ms=sum(r['duration_ms'] for r in compute),
            weight_h2d_interval_sum_ms=sum(r['duration_ms'] for r in copies),
            loop_lag_max_ms=max([max(0, r['start_ns'] - r['due_ns'])/1e6 for r in ticks], default=None),
            transferred_weight_bytes=sum(r['bytes'] for r in copies)))
    return dict(schema='capacity-service-profile-summary/1', checks=checks,
        status='PROFILE_CONSISTENT' if all(checks.values()) else 'NOT_ESTABLISHED',
        requests=summary, host_backing=host_backing, performance_qualified=False,
        limitations=value['limitations'] + [
            'Timing consistency complements the independent /5 numerical/source/resource gate.',
            'CPU spans nest and GPU streams overlap; their sums are not an additive latency model.',
            'First versus repeat is not a causal speedup experiment; no repeated performance sampling.'])


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    result = summarize_profile(args.capture)
    with args.out.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['status'] == 'PROFILE_CONSISTENT' else 1)
