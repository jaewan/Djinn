"""Prospective, bounded CPU socket-delivery component comparison.

This is a synthetic completed-result fixture, not model execution or a bandwidth
benchmark. A and B call the real old/new codecs and the same production writer.
Full acquisition requires a clean commit; development tests use tiny geometry.
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import nullcontext
import gc
import hashlib
import importlib.metadata
import json
import math
import multiprocessing
from multiprocessing.connection import Connection
import os
from pathlib import Path
import platform
import resource
import shutil
import struct
import subprocess
import sys
import time
import traceback

import psutil

from OSDI_Evaluation.resubmission_continuation import evidence

REPO = Path(__file__).resolve().parents[3]
MODULE = 'OSDI_Evaluation.resubmission_replay.h100_integrated_repair.cpu_probe'
FULL_SHAPE = (1, 2048, 32000)
TINY_SHAPE = (1, 8, 32)
RESPONSES = 5
EPISODES = (
    {'name': 'warmup_A', 'variant': 'A', 'warmup': True},
    {'name': 'warmup_B', 'variant': 'B', 'warmup': True},
    {'name': 'observed_1_A', 'variant': 'A', 'warmup': False},
    {'name': 'observed_2_B', 'variant': 'B', 'warmup': False},
    {'name': 'observed_3_B', 'variant': 'B', 'warmup': False},
    {'name': 'observed_4_A', 'variant': 'A', 'warmup': False},
)
METRICS = {'duration_ms': 0.0}
SCHEMA = 'h100-integrated-cpu-probe/1'
VARIANT_DESCRIPTIONS = {
    'A': 'legacy codec + bounded writer + StreamReader.readexactly + legacy owning decode',
    'B': 'segmented codec + same bounded writer + request_owned_model final owning receive',
}
PROCESS_RSS_LIMIT = 4 * 1024**3
NEW_ADDRESS_SPACE_LIMIT = 4 * 1024**3
EPISODE_DEADLINE = 120.0
STARTUP_DEADLINE = 30.0
TOTAL_DEADLINE = 900.0
CPU_BUSY_FRACTION = .05  # five percent of one CPU, not of all host CPUs
TINY_MAX_BYTES = 1024**2
SOURCES = (
    'OSDI_Evaluation/resubmission_replay/h100_integrated_repair/cpu_probe.py',
    'OSDI_Evaluation/resubmission_replay/h100_integrated_repair/test_cpu_probe.py',
    'OSDI_Evaluation/resubmission_replay/h100_integrated_repair/CPU_PROBE.md',
    'OSDI_Evaluation/resubmission_replay/h100_integrated_repair/WORK_PLAN.md',
    'djinn/core/model_execution_serializer.py', 'djinn/core/dtype_registry.py',
    'djinn/wire/owned_response.py', 'djinn/wire/result_segments.py',
    'djinn/wire/response_framing.py',
    'OSDI_Evaluation/resubmission_continuation/evidence.py',
)


def write_json(path, value):
    evidence.write_json(Path(path), value)


def prepare_variant(variant, role):
    """Experiment-local extension seam; original A/B behavior has no patches."""
    if variant not in VARIANT_DESCRIPTIONS or role not in ('sender', 'client'):
        raise ValueError('unknown component variant or role')
    return nullcontext({'variant': variant, 'role': role, 'restored': True})


def validate_geometry(shape, *, full_size):
    if (not isinstance(shape, (list, tuple)) or not shape or len(shape) > 4
            or any(type(dim) is not int or dim <= 0 for dim in shape)):
        raise ValueError('positive bounded tensor geometry required')
    size = math.prod(shape) * 4
    if full_size and tuple(shape) != FULL_SHAPE:
        raise ValueError('full acquisition requires the prospectively fixed shape')
    if not full_size and size > TINY_MAX_BYTES:
        raise ValueError('dirty development is restricted to tiny geometry')
    return size


def source_identity(*, require_clean, repo=REPO):
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
    status = subprocess.check_output(
        ['git', 'status', '--porcelain', '--untracked-files=normal'], cwd=repo, text=True
    )
    if require_clean and status:
        raise RuntimeError('full-size acquisition requires clean committed HEAD')
    return {'head': head, 'clean': not bool(status), 'status': status.splitlines()}


def make_fixture(shape):
    """Exactly ((flat_index % 65521) - 32760) / 128 in FP32, in bounded chunks."""
    import torch
    value = torch.empty(math.prod(shape), dtype=torch.float32, device='cpu')
    for start in range(0, value.numel(), 1024**2):
        end = min(value.numel(), start + 1024**2)
        chunk = torch.arange(start, end, dtype=torch.int32, device='cpu')
        chunk.remainder_(65521).sub_(32760)
        value[start:end].copy_(chunk.to(torch.float32).div_(128))
    return value.reshape(shape)


def usage():
    row = resource.getrusage(resource.RUSAGE_SELF)
    memory = psutil.Process().memory_info()
    return {'pid': os.getpid(), 'rss_bytes': memory.rss, 'vms_bytes': memory.vms,
            'lifetime_peak_rss_bytes': row.ru_maxrss * 1024,
            'minor_faults': row.ru_minflt, 'major_faults': row.ru_majflt,
            'user_seconds': row.ru_utime, 'system_seconds': row.ru_stime}


def usage_delta(before, after):
    return {name: after[name] - before[name] for name in
            ('minor_faults', 'major_faults', 'user_seconds', 'system_seconds', 'rss_bytes')}


def configure_worker():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CUDA must be hidden before worker imports')
    if os.environ.get('DJINN_TRAFFIC_RECEIPTS_PATH'):
        raise RuntimeError('component timing requires disabled traffic receipts')
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if torch.cuda.is_initialized():
        raise RuntimeError('GPU initialization is forbidden')
    base_vms = psutil.Process().memory_info().vms
    address_limit = base_vms + NEW_ADDRESS_SPACE_LIMIT
    resource.setrlimit(resource.RLIMIT_AS, (address_limit, address_limit))
    resource.setrlimit(resource.RLIMIT_CPU, (120, 130))
    return {'resources': usage(), 'torch': torch.__version__, 'python': sys.version,
            'math_threads': torch.get_num_threads(), 'interop_threads': torch.get_num_interop_threads(),
            'cuda_initialized': False, 'address_space_limit_bytes': address_limit,
            'rss_observed_limit_bytes': PROCESS_RSS_LIMIT,
            'cpu_seconds_soft_limit': 120}


def check_worker_memory():
    row = usage()
    if row['rss_bytes'] > PROCESS_RSS_LIMIT or row['lifetime_peak_rss_bytes'] > PROCESS_RSS_LIMIT:
        raise RuntimeError('component worker exceeded observed 4 GiB RSS bound')
    return row


class ObservedWriter:
    """Constant-size counters; forwards the original bytes/views unchanged."""
    def __init__(self, writer):
        self.writer = writer
        self.writes = self.bytes = self.max_write_bytes = self.peak_queue_bytes = 0

    def __getattr__(self, name):
        return getattr(self.writer, name)

    def write(self, data):
        if self.writes >= 2048:
            raise RuntimeError('response exceeded bounded write count')
        self.writer.write(data)
        self.writes += 1
        self.bytes += len(data)
        self.max_write_bytes = max(self.max_write_bytes, len(data))
        self.peak_queue_bytes = max(self.peak_queue_bytes, self.transport.get_write_buffer_size())

    def report(self):
        return {key: value for key, value in vars(self).items() if key != 'writer'}


async def legacy_request(address, request):
    """Unchanged legacy codec/readexactly owning decode; no modeled copy path."""
    from djinn.core.model_execution_serializer import ModelExecutionSerializer as Codec
    from djinn.wire.response_framing import close_bounded_writer
    before = usage()
    started = time.perf_counter_ns()
    writer = None
    completed = False
    async with asyncio.timeout(60):
        try:
            host, port = address.rsplit(':', 1)
            reader, writer = await asyncio.open_connection(host, int(port))
            writer.write(struct.pack('>BQ', 6, len(request)))
            writer.write(request)
            await writer.drain()
            header = await reader.readexactly(9)
            kind, length = struct.unpack('>BQ', header)
            if kind != 6 or not 6 <= length <= 1024**3:
                raise ValueError('invalid component response frame')
            header_done = time.perf_counter_ns()
            body = await reader.readexactly(length)
            received = time.perf_counter_ns()
            result, metrics, status, message = Codec.deserialize_execute_response(body)
            decoded = time.perf_counter_ns()
            completed = True
        finally:
            if writer is not None:
                await close_bounded_writer(writer, abort=not completed)
    ended = time.perf_counter_ns()
    after = usage()
    return result, metrics, status, message, {
        'started_ns': started, 'ended_ns': ended, 'client_total_ms': (ended-started)/1e6,
        'body_bytes': length,
        'partition_ms': {'connect_request_and_header_wait': (header_done-started)/1e6,
                         'body_receive_including_bytes_allocation': (received-header_done)/1e6,
                         'owning_decode_including_tensor_allocation': (decoded-received)/1e6,
                         'connection_close': (ended-decoded)/1e6},
        'resources_before': before, 'resources_after': after, 'resource_delta': usage_delta(before, after),
    }


async def owned_request(address, request):
    from djinn.wire.owned_response import request_owned_model
    before = usage()
    started = time.perf_counter_ns()
    kind, response = await request_owned_model(address, request, timeout=60, hash_frame=False)
    ended = time.perf_counter_ns()
    after = usage()
    if kind != 6:
        raise ValueError('unexpected component response message')
    timing = response.timings_ms
    total = (ended-started)/1e6
    return response.result, response.metrics, response.status, response.message, {
        'started_ns': started, 'ended_ns': ended, 'client_total_ms': total,
        'body_bytes': response.wire_body_bytes,
        'partition_ms': {'connect_request_header_and_close': total-timing['body_receive_and_parse_ms'],
                         'final_tensor_allocation': timing['allocation_ms'],
                         'tensor_receive': timing['tensor_receive_ms'],
                         'metadata_parse_and_publish': timing['metadata_and_publish_ms']},
        'resources_before': before, 'resources_after': after, 'resource_delta': usage_delta(before, after),
    }


async def sender_main(config, pipe, ready):
    from djinn.core.model_execution_serializer import ModelExecutionSerializer as Codec
    from djinn.wire.response_framing import write_bounded_response, close_bounded_writer
    fixture_started = time.perf_counter_ns()
    value = make_fixture(config['shape'])
    fixture_done = time.perf_counter_ns()
    fixture_sha256 = hashlib.sha256(memoryview(value.numpy()).cast('B')).hexdigest()
    fixture_identity_done = time.perf_counter_ns()
    commands = asyncio.Queue()
    loop = asyncio.get_running_loop()
    def control_ready():
        try:
            commands.put_nowait(pipe.recv())
        except EOFError:
            commands.put_nowait({'op': 'stop'})
    loop.add_reader(pipe.fileno(), control_ready)
    state = {'episode': None, 'rows': [], 'variant_context': None, 'variant_policy': None}
    lock = asyncio.Lock()
    handlers = set()

    async def handle(reader, underlying):
        task = asyncio.current_task()
        handlers.add(task)
        writer = ObservedWriter(underlying)
        successful = False
        try:
            async with lock, asyncio.timeout(65):
                kind, size = struct.unpack('>BQ', await reader.readexactly(9))
                if kind != 6 or size > 1024:
                    raise ValueError('unexpected component request')
                request = json.loads(await reader.readexactly(size))
                episode = state['episode']
                if not episode or request.get('episode') != episode['name']:
                    raise ValueError('unexpected episode or concurrent request')
                closing = request.get('op') == 'close'
                expected = len(state['rows'])
                if ((closing and expected != RESPONSES)
                        or (not closing and (request.get('op') != 'fetch'
                                             or request.get('index') != expected or expected >= RESPONSES))):
                    raise ValueError('unexpected response count/order')
                result = None if closing else value
                metrics = {'closed_episode': episode['name']} if closing else METRICS
                before = usage()
                started = time.perf_counter_ns()
                if episode['variant'] == 'A':
                    body = Codec.serialize_execute_response(result, metrics)
                else:
                    body = Codec.serialize_execute_response_segments(result, metrics)
                prepared = time.perf_counter_ns()
                await write_bounded_response(writer, 6, body)
                sent = time.perf_counter_ns()
                await close_bounded_writer(underlying)
                ended = time.perf_counter_ns()
                after = check_worker_memory()
                successful = True
                row = {'index': expected, 'close': closing, 'started_ns': started, 'ended_ns': ended,
                       'prepare_serialize_ms': (prepared-started)/1e6,
                       'bounded_send_ms': (sent-prepared)/1e6,
                       'connection_close_ms': (ended-sent)/1e6,
                       'sender_total_ms': (ended-started)/1e6, 'body_bytes': len(body),
                       'transport': writer.report(), 'resources_before': before,
                       'resources_after': after, 'resource_delta': usage_delta(before, after)}
                if row['transport']['bytes'] != len(body)+9:
                    raise ValueError('sender framing byte count differs')
                if closing:
                    state['variant_context'].__exit__(None, None, None)
                    state['variant_context'] = None
                    pipe.send({'op':'episode_done', 'episode':episode['name'],
                               'rows':state['rows'], 'close':row,
                               'variant_policy':state['variant_policy']})
                    state['episode'], state['rows'] = None, []
                else:
                    state['rows'].append(row)
        except BaseException as error:
            pipe.send({'op':'error', 'type':type(error).__name__, 'message':str(error)})
        finally:
            if not successful:
                underlying.transport.abort()
            handlers.discard(task)

    server = await asyncio.start_server(handle, '127.0.0.1', 0, limit=65536)
    pipe.send({'op':'ready', 'address':'127.0.0.1:'+str(server.sockets[0].getsockname()[1]),
               'fixture_prepare_ms':(fixture_done-fixture_started)/1e6,
               'fixture_sha256':fixture_sha256,
               'fixture_identity_ms':(fixture_identity_done-fixture_done)/1e6,
               'worker':ready, 'after_fixture':check_worker_memory()})
    try:
        while True:
            command = await commands.get()
            if command['op'] == 'stop':
                if state['episode'] is not None or handlers:
                    raise RuntimeError('sender stopped with an incomplete episode')
                break
            if command['op'] != 'begin' or state['episode'] is not None:
                raise ValueError('unexpected sender command')
            context = prepare_variant(command['episode']['variant'], 'sender')
            state['variant_policy'] = context.__enter__()
            state['variant_context'] = context
            state['episode'], state['rows'] = command['episode'], []
            pipe.send({'op':'begun', 'episode':command['episode']['name']})
    finally:
        loop.remove_reader(pipe.fileno())
        server.close()
        await server.wait_closed()
        for task in tuple(handlers):
            task.cancel()
        if handlers:
            await asyncio.gather(*tuple(handlers), return_exceptions=True)
        if state['variant_context'] is not None:
            state['variant_context'].__exit__(None, None, None)
            state['variant_context'] = None
    pipe.send({'op':'stopped', 'resources':check_worker_memory()})


def tensor_geometry(value, shape):
    import torch
    if (not isinstance(value, torch.Tensor) or tuple(value.shape) != tuple(shape)
            or value.dtype != torch.float32 or value.device.type != 'cpu' or not value.is_contiguous()):
        raise ValueError('complete FP32 CPU endpoint geometry differs')
    return {'shape':list(value.shape), 'dtype':str(value.dtype), 'device':str(value.device),
            'bytes':value.numel()*value.element_size(), 'storage_pointer':value.untyped_storage().data_ptr()}


async def client_episode(address, episode, shape):
    with prepare_variant(episode['variant'], 'client') as policy:
        outputs, timed = await _client_episode(address, episode, shape)
    timed['variant_policy'] = policy
    return outputs, timed


async def _client_episode(address, episode, shape):
    outputs, rows = [], []
    request_fn = legacy_request if episode['variant'] == 'A' else owned_request
    before = usage()
    started = time.perf_counter_ns()
    for index in range(RESPONSES):
        request = json.dumps({'op':'fetch','episode':episode['name'],'index':index}).encode()
        value, metrics, status, message, row = await request_fn(address, request)
        if metrics != METRICS or status != 'success' or message is not None:
            raise ValueError('component response metadata differs')
        outputs.append(value)
        row['geometry'] = tensor_geometry(value, shape)
        rows.append(row)
    pointers = [value.untyped_storage().data_ptr() for value in outputs]
    if len(set(pointers)) != RESPONSES:
        raise ValueError('client results share storage')
    # Explicit episode close is a separate RPC. All five values remain live
    # across its acknowledgement and both sides' socket close boundaries.
    request = json.dumps({'op':'close','episode':episode['name']}).encode()
    result, metrics, status, message, close_row = await request_fn(address, request)
    if result is not None or metrics != {'closed_episode':episode['name']} or status != 'success':
        raise ValueError('episode close acknowledgement differs')
    ended = time.perf_counter_ns()
    pointers_after_close = [value.untyped_storage().data_ptr() for value in outputs]
    if pointers != pointers_after_close:
        raise ValueError('retained storage changed through close')
    after = check_worker_memory()
    return outputs, {'op':'timed', 'episode':episode['name'], 'rows':rows, 'close':close_row,
                     'started_ns':started, 'ended_ns':ended,
                     'episode_client_ms':(ended-started)/1e6, 'resources_before':before,
                     'resources_after':after, 'resource_delta':usage_delta(before, after),
                     'storage_pointers_before_close':pointers,
                     'storage_pointers_after_close':pointers_after_close,
                     'five_outputs_live_after_close':True, 'timing_finished_before_persistence':True}


def validate_and_persist(outputs, shape, out):
    """Persist complete results before numerical validation can reject a capture."""
    import torch
    out = Path(out)
    records = []
    for index, value in enumerate(outputs):
        name = f'client_output_{index}.pt'
        with (out/name).open('xb') as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        records.append({'file':name, **tensor_geometry(value, shape)})
    if len(outputs) != RESPONSES:
        raise ValueError('five complete retained outputs required')
    elements = math.prod(shape)
    for start in range(0, elements, 1024**2):
        end = min(elements, start+1024**2)
        expected = torch.arange(start, end, dtype=torch.int32)
        expected.remainder_(65521).sub_(32760)
        expected = expected.to(torch.float32).div_(128)
        for value in outputs:
            if not torch.equal(value.reshape(-1)[start:end].view(torch.int32), expected.view(torch.int32)):
                raise ValueError('complete result differs from deterministic fixture')
    pointers = [value.untyped_storage().data_ptr() for value in outputs]
    if len(set(pointers)) != RESPONSES:
        raise ValueError('result storages alias')
    original = float(outputs[0].reshape(-1)[0])
    outputs[0].reshape(-1)[0] = original+1
    independent = all(float(value.reshape(-1)[0]) == original for value in outputs[1:])
    outputs[0].reshape(-1)[0] = original
    if not independent:
        raise ValueError('mutation crossed the client ownership boundary')
    return {'outputs':records, 'complete_values_compared':elements*RESPONSES,
            'complete_values_equal':True, 'complete_bitwise_values_equal':True, 'independent_storage':True,
            'mutation_probe_restored':True, 'persistence_finished_ns':time.perf_counter_ns()}


def client_main(config, pipe, ready):
    pipe.send({'op':'ready', 'worker':ready})
    while True:
        command = pipe.recv()
        if command['op'] == 'stop':
            pipe.send({'op':'stopped', 'resources':check_worker_memory()})
            return
        if command['op'] != 'run':
            raise ValueError('unexpected client command')
        episode = command['episode']
        outputs, timed = asyncio.run(client_episode(command['address'], episode, config['shape']))
        pipe.send(timed)
        permission = pipe.recv()
        if permission != {'op':'persist','episode':episode['name']}:
            raise ValueError('persistence must follow controller timing completion')
        saved = validate_and_persist(outputs, config['shape'], Path(config['out'])/episode['name'])
        del outputs
        gc.collect()
        pipe.send({'op':'persisted', 'episode':episode['name'], **saved, 'resources':check_worker_memory()})


def worker(role, config_path, fd):
    pipe = Connection(fd)
    try:
        config = json.loads(Path(config_path).read_text())
        if config['schema'] != SCHEMA or config.get('variant_descriptions') != VARIANT_DESCRIPTIONS:
            raise RuntimeError('worker component protocol differs')
        validate_geometry(config['shape'], full_size=config['full_size'])
        if config['full_size']:
            current = source_identity(require_clean=True)
            if current != config['source'] or config['episodes'] != list(EPISODES):
                raise RuntimeError('worker full-size source or prospective episode plan differs')
        ready = configure_worker()
        if role == 'sender':
            asyncio.run(sender_main(config, pipe, ready))
        else:
            client_main(config, pipe, ready)
    except BaseException as error:
        traceback.print_exc()
        try:
            pipe.send({'op':'error','type':type(error).__name__,'message':str(error)})
        except Exception:
            pass
        return 1
    finally:
        pipe.close()
    return 0


def stop_owned_process(process, grace=2.0):
    """Signal only a Popen child owned by this controller; never a peer PID."""
    action = {'pid':process.pid, 'terminated':False, 'killed':False}
    if process.poll() is None:
        process.terminate()
        action['terminated'] = True
        try:
            process.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            process.kill()
            action['killed'] = True
    process.wait(timeout=grace)
    action['exit_code'] = process.returncode
    return action


class Child:
    def __init__(self, role, out, config_path):
        self.role = role
        self.pipe, remote = multiprocessing.Pipe()
        self.stdout = (out/f'{role}_stdout.log').open('xb')
        self.stderr = (out/f'{role}_stderr.log').open('xb')
        self.command = [sys.executable, '-B', '-m', MODULE, '_worker', '--role', role,
                        '--config', str(config_path), '--fd', str(remote.fileno())]
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
                           MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
        environment.pop('DJINN_TRAFFIC_RECEIPTS_PATH', None)
        self.process = subprocess.Popen(self.command, cwd=REPO, env=environment,
                                        pass_fds=(remote.fileno(),), stdout=self.stdout, stderr=self.stderr)
        remote.close()
        self.observed_peak_rss = 0

    def send(self, value):
        self.pipe.send(value)

    def expect(self, operation, deadline, children):
        while time.monotonic() < deadline:
            for child in children:
                try:
                    rss = psutil.Process(child.process.pid).memory_info().rss
                    child.observed_peak_rss = max(child.observed_peak_rss, rss)
                    if rss > PROCESS_RSS_LIMIT:
                        raise RuntimeError(f'{child.role} exceeded monitored RSS bound')
                except psutil.NoSuchProcess:
                    pass
            if self.pipe.poll(.05):
                value = self.pipe.recv()
                if value.get('op') != operation:
                    raise RuntimeError(f'{self.role}: expected {operation}, got {value}')
                return value
            if self.process.poll() is not None:
                raise RuntimeError(f'{self.role} exited before {operation}: {self.process.returncode}')
        raise TimeoutError(f'{self.role} exceeded bounded wait for {operation}')

    def close(self):
        self.pipe.close()
        self.stdout.close()
        self.stderr.close()


def cpu_snapshot():
    rows = {}
    for process in psutil.process_iter(['pid','name','create_time','cpu_times','uids']):
        try:
            item = process.info
            cpu = item['cpu_times']
            rows[item['pid']] = {'pid':item['pid'], 'name':item['name'], 'created':item['create_time'],
                                  'uid':item['uids'].real if item['uids'] else None,
                                  'cpu_seconds':cpu.user+cpu.system}
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return {'at':time.monotonic(), 'processes':rows}


def active_cpu_jobs(before, after, excluded):
    elapsed = max(.001, after['at']-before['at'])
    active = []
    for pid, current in after['processes'].items():
        if pid in excluded:
            continue
        previous = before['processes'].get(pid)
        if previous and previous['created'] == current['created']:
            delta = current['cpu_seconds']-previous['cpu_seconds']
        elif current['created'] >= time.time()-elapsed-1:
            delta = current['cpu_seconds']
        else:
            continue
        if delta >= max(.02, elapsed*CPU_BUSY_FRACTION):
            active.append({**current, 'interval_cpu_seconds':delta, 'one_cpu_fraction':delta/elapsed})
    return active


def resource_preflight(out, tensor_bytes, remaining_episodes, *, full_size):
    available = psutil.virtual_memory().available
    free = shutil.disk_usage(out).free
    disk_required = tensor_bytes*RESPONSES*remaining_episodes + (2*1024**3 if full_size else 16*1024**2)
    ram_required = 2*PROCESS_RSS_LIMIT+1024**3 if full_size else 1024**3
    if free < disk_required or available < ram_required:
        raise RuntimeError('insufficient free RAM/disk for bounded complete-output capture')
    return {'ram_available_bytes':available, 'ram_required_bytes':ram_required,
            'disk_free_bytes':free, 'disk_required_bytes':disk_required}


def acquire(out, *, full_size=False, shape=None, tiny_episodes=None):
    shape = FULL_SHAPE if full_size and shape is None else (shape or TINY_SHAPE)
    tensor_bytes = validate_geometry(shape, full_size=full_size)
    episodes = list(EPISODES if full_size or tiny_episodes is None else tiny_episodes)
    if full_size and tiny_episodes is not None:
        raise ValueError('full-size episode order cannot be changed')
    if (not episodes or len(episodes) > len(EPISODES)
            or any(row['variant'] not in VARIANT_DESCRIPTIONS for row in episodes)
            or len({row['name'] for row in episodes}) != len(episodes)
            or any(not row['name'].replace('_','').isalnum() for row in episodes)):
        raise ValueError('invalid bounded episode plan')
    if os.environ.get('DJINN_TRAFFIC_RECEIPTS_PATH'):
        raise RuntimeError('component timing requires disabled traffic receipts')
    identity = source_identity(require_clean=full_size)
    out = Path(out).resolve()
    if out.is_relative_to(REPO) or out.exists():
        raise ValueError('a fresh capture directory outside the repository is required')
    out.parent.mkdir(parents=True, exist_ok=True)
    initial_resources = resource_preflight(out.parent, tensor_bytes, len(episodes), full_size=full_size)
    out.mkdir()
    config = {'schema':SCHEMA, 'out':str(out), 'shape':list(shape),
              'dtype':'torch.float32', 'tensor_bytes':tensor_bytes, 'full_size':full_size,
              'episodes':episodes, 'responses_per_episode':RESPONSES,
              'planned_full_output_files':RESPONSES*len(episodes),
              'planned_raw_tensor_bytes':tensor_bytes*RESPONSES*len(episodes),
              'episode_deadline_seconds':EPISODE_DEADLINE,'total_deadline_seconds':TOTAL_DEADLINE,
              'fixture':'((flat_index % 65521) - 32760) / 128; exact FP32',
              'real_model_execution':False, 'separate_sender_client_processes':True,
              'same_persistent_process_pair_across_warmups_and_measurements':True,
              'receipts_enabled':False, 'interpretation':'socket delivery, not pure bandwidth',
              'variant_descriptions':dict(VARIANT_DESCRIPTIONS),
              **{'variant_'+name:description for name,description in VARIANT_DESCRIPTIONS.items()},
              'source':identity, 'controller_command':sys.argv, 'initial_resources':initial_resources}
    write_json(out/'configuration.json', config)
    files = []
    for name in SOURCES:
        source = REPO/name
        target = out/'executed_source'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        files.append({'file':name, 'sha256':evidence.digest(target), 'original':str(source)})
    write_json(out/'source_manifest.json', {'source':identity, 'files':files})
    write_json(out/'environment.json', {'python':sys.version,'executable':sys.executable,
        'platform':platform.platform(),'cpu_count':psutil.cpu_count(),
        'cpu_affinity':psutil.Process().cpu_affinity(),
        'packages':sorted((dist.metadata.get('Name',''),dist.version) for dist in importlib.metadata.distributions()),
        'worker_environment':{'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'},
        'cpu_isolation':'sampled per-process CPU activity, no scheduler/cpuset exclusivity',
        'memory_bound':'fixed geometry + address-space headroom limit + 50ms RSS monitor + rusage lifetime peak checks'})
    children, results, cleanup = [], [], []
    report = {'completed':False, 'full_size':full_size, 'episodes':results,
              'measurement_order':[row['variant'] for row in episodes if not row['warmup']],
              'cleanup':cleanup, 'source':identity, 'failure':None}
    overall_deadline = time.monotonic()+TOTAL_DEADLINE
    try:
        sender = Child('sender',out,out/'configuration.json'); children.append(sender)
        client = Child('client',out,out/'configuration.json'); children.append(client)
        deadline = min(overall_deadline,time.monotonic()+STARTUP_DEADLINE)
        sender_ready = sender.expect('ready',deadline,children)
        client_ready = client.expect('ready',deadline,children)
        write_json(out/'workers.json', {'sender':sender_ready,'client':client_ready,
                                       'commands':{child.role:child.command for child in children}})
        excluded = {os.getpid(),*(proc.pid for proc in psutil.Process().parents()),
                    *(child.process.pid for child in children)}
        for index, episode in enumerate(episodes):
            episode_out = out/episode['name']; episode_out.mkdir()
            resources = resource_preflight(out,tensor_bytes,len(episodes)-index,full_size=full_size)
            if full_size and source_identity(require_clean=True) != identity:
                raise RuntimeError('HEAD changed after prospective source capture')
            quiet_before = cpu_snapshot()
            if full_size:
                time.sleep(.5)
            quiet_after = cpu_snapshot()
            busy = active_cpu_jobs(quiet_before,quiet_after,excluded) if full_size else []
            write_json(episode_out/'preflight.json', {'resources':resources,'unexpected_active_cpu_jobs':busy,
                'quiet_census_before':quiet_before,'quiet_census_after':quiet_after,
                'excluded_owned_and_ancestor_pids':sorted(excluded),'isolation_enforced':full_size})
            if busy:
                raise RuntimeError('unexpected active CPU jobs; refuse timed acquisition')
            deadline = min(overall_deadline,time.monotonic()+EPISODE_DEADLINE)
            sender.send({'op':'begin','episode':episode})
            sender.expect('begun',deadline,children)
            interval_before = cpu_snapshot()
            client.send({'op':'run','episode':episode,'address':sender_ready['address']})
            timed = client.expect('timed',deadline,children)
            interval_after = cpu_snapshot()
            sent = sender.expect('episode_done',deadline,children)
            interference = active_cpu_jobs(interval_before,interval_after,excluded) if full_size else []
            write_json(episode_out/'client_timed.json',timed)
            write_json(episode_out/'sender_timed.json',sent)
            write_json(episode_out/'interval_cpu.json',{'before':interval_before,'after':interval_after,
                'unexpected_active_cpu_jobs':interference,'isolation_enforced':full_size})
            # Both timed endpoints have ended. Only now permit full-output I/O,
            # validation, and collection; no next episode can begin meanwhile.
            client.send({'op':'persist','episode':episode['name']})
            saved = client.expect('persisted',deadline,children)
            write_json(episode_out/'validation.json',saved)
            if len(sent['rows']) != RESPONSES or any(a['body_bytes'] != b['body_bytes']
                                                    for a,b in zip(sent['rows'],timed['rows'])):
                raise ValueError('sender/client response counts or bytes differ')
            results.append({'episode':episode, 'client':timed, 'sender':sent, 'validation':saved,
                            'sampled_isolation_passed':not interference})
            if interference:
                raise RuntimeError('unexpected CPU work overlapped timing; dependent episodes refused')
        for child in children:
            child.send({'op':'stop'})
        for child in children:
            child.expect('stopped',min(overall_deadline,time.monotonic()+5),children)
            child.process.wait(timeout=5)
            if child.process.returncode:
                raise RuntimeError(f'{child.role} failed at shutdown')
        unchanged = all(evidence.digest(Path(row['original'])) == row['sha256'] for row in files)
        final_source = source_identity(require_clean=full_size)
        report.update(source_unchanged=unchanged, final_source=final_source)
        if full_size and (not unchanged or final_source != identity):
            raise RuntimeError('source drift invalidates full-size acquisition')
        report['completed'] = True
    except BaseException as error:
        report['failure'] = {'type':type(error).__name__,'message':str(error)}
        (out/'controller_failure.txt').write_text(traceback.format_exc())
    finally:
        for child in children:
            action = stop_owned_process(child.process)
            action.update(role=child.role,observed_peak_rss_bytes=child.observed_peak_rss)
            cleanup.append(action)
            child.close()
        report['all_owned_children_reaped'] = all(child.process.poll() is not None for child in children)
        write_json(out/'report.json',report)
        # Full output hashes are evidence sealing, performed after every timed
        # interval and after both worker processes have exited.
        evidence.seal(out)
    return 0 if report['completed'] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command',required=True)
    run = commands.add_parser('run')
    run.add_argument('--out',required=True,type=Path)
    run.add_argument('--full-size',action='store_true')
    child = commands.add_parser('_worker')
    child.add_argument('--role',choices=('sender','client'),required=True)
    child.add_argument('--config',type=Path,required=True)
    child.add_argument('--fd',type=int,required=True)
    args = parser.parse_args(argv)
    if args.command == '_worker':
        return worker(args.role,args.config,args.fd)
    return acquire(args.out,full_size=args.full_size)


if __name__ == '__main__':
    raise SystemExit(main())
