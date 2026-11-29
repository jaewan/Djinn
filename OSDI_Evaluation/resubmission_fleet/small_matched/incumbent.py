"""One R9-X capable-incumbent cohort under the main-owned resource supervisor.

The qualified R9-S engine, token packing and two-batch history orchestration are
reused without changing serving policy. This file adds bounded observation and
actual managed-process termination receipts, not a new cache policy. Importing
it loads neither torch nor vLLM. Only the main agent may launch GPU roles.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import importlib.metadata
import json
from multiprocessing.connection import Client, Listener
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import traceback
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
FLEET = HERE.parent
sys.path[:0] = [str(FLEET), str(FLEET / 'quick_pilot')]
import r9s_incumbent as base
from fleet_common import REPO, capture, digest, identity, seal, write_json
from monitor import emit_child_event, process_identity

PYTHON = base.PYTHON
MODE = 'timed'
WORKER_EXTENSION = 'small_matched.incumbent.R9XWorkerObservation'
WORKER_OBSERVATION_METHOD = 'r9x_allocator_observation'
MANAGED_ENGINE_TIMEOUT_S = 30
BACKING_TIMEOUT_S = 30
MEMORY_SCOPE = (
    'Worker CUDA counters cover its PyTorch allocator only. Host counters, when '
    'available, cover that worker allocator, not LMCache native registrations. '
    'LMCache /status reports allocator heap/occupancy, not whole-process pinned '
    'physical memory. External process RSS/census remain separate observations.'
)


def require(value, message):
    if not value:
        raise ValueError(message)


def strict_fixture(value):
    base.validate_fixture(value)
    require(value.get('n') == 80 and value.get('context') == 8192,
            'only the selected N80/context8192 cohort is supported')
    require(value.get('generated_tokens') == 2 and value.get('visits') == 2,
            'selected workload requires two G2 visits')
    require(all(len(row['prompt_ids']) == 8192 and len(row['tool_ids']) == 8
                for row in value['rows']), 'selected prompt/tool geometry differs')
    return value


def durable_json(path, value):
    """A newly named receipt is flushed before the complete-cohort end marker."""
    with Path(path).open('x') as stream:
        json.dump(value, stream, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def event(out, kind, **values):
    row = dict(kind=kind, pid=os.getpid(), monotonic_ns=time.monotonic_ns(), **values)
    base.durable_event(out, row)
    return row


def worker_allocator_observation(worker):
    """Primitive observation invoked by the named extension in the GPU worker.

    No synchronise, cache flush, peak reset, allocation, or model modification.
    Missing host APIs are recorded as unavailable rather than manufacturing zero.
    This function is never sent over the engine's RPC serialization boundary.
    """
    import torch
    require(torch.cuda.is_initialized(), 'allocator observation before GPU worker initialization')
    device = torch.cuda.current_device()
    stats = torch.cuda.memory_stats(device)
    result = {'pid': os.getpid(), 'monotonic_ns': time.monotonic_ns(),
              'cuda_device': device, 'cuda_initialized': True,
              'allocated_bytes': int(torch.cuda.memory_allocated(device)),
              'reserved_bytes': int(torch.cuda.memory_reserved(device)),
              'peak_allocated_bytes': int(torch.cuda.max_memory_allocated(device)),
              'peak_reserved_bytes': int(torch.cuda.max_memory_reserved(device)),
              'allocator_backend': torch.cuda.get_allocator_backend(),
              'stats': dict(stats), 'scope': MEMORY_SCOPE}
    observe = getattr(torch.cuda.memory, 'host_memory_stats', None)
    if observe is None:
        result['host_allocator'] = {'status': 'unavailable', 'reason': 'API absent'}
    else:
        try:
            result['host_allocator'] = {'status': 'observed', 'raw': dict(observe()),
                'scope': 'This GPU worker PyTorch host allocator only; not total process pinning.'}
        except Exception as exc:
            result['host_allocator'] = {'status': 'unavailable', 'reason': repr(exc)}
    return result


class R9XWorkerObservation:
    """vLLM's supported worker mixin, with no serving-method overrides or state."""

    def r9x_allocator_observation(self):
        return worker_allocator_observation(self)


def observe_engine(llm, connector):
    """Barrier-only primitive evidence, included in cohort timing when requested."""
    begin = time.monotonic_ns()
    rows = llm.collective_rpc(WORKER_OBSERVATION_METHOD, timeout=5)
    require(type(rows) is list and len(rows) == 1, 'selected single-GPU worker observation missing')
    for row in rows:
        require(type(row) is dict and type(row.get('pid')) is int and row['pid'] > 0,
                'invalid worker observation identity')
        require(all(type(row.get(key)) is int and row[key] >= 0 for key in
                    ('allocated_bytes', 'reserved_bytes', 'peak_allocated_bytes', 'peak_reserved_bytes')),
                'worker CUDA allocator observation missing')
        # NVML and allocator samples are not simultaneous, so no cross-counter
        # ordering against a later driver sample is inferred here.
        require(row['allocated_bytes'] <= row['reserved_bytes'] and
                row['allocated_bytes'] <= row['peak_allocated_bytes'] and
                row['reserved_bytes'] <= row['peak_reserved_bytes'], 'invalid CUDA allocator counters')
    result = {'started_monotonic_ns': begin, 'workers': rows,
              'unfinished_requests': llm.llm_engine.get_num_unfinished_requests(),
              'lmcache': {'status': 'not_applicable', 'physical_pinned_bytes': None},
              'physical_pinned_bytes': None, 'scope': MEMORY_SCOPE}
    if connector == 'lmcache':
        try:
            with urlopen('http://127.0.0.1:15996/status', timeout=5) as reply:
                payload = json.loads(reply.read())
            result['lmcache'] = {'status': 'observed', 'raw_status': payload,
                'physical_pinned_bytes': None,
                'scope': 'live L1 allocator address-manager occupancy/heap; not whole-process pinned peak'}
        except Exception as exc:
            result['lmcache'] = {'status': 'unavailable', 'error': repr(exc),
                                'physical_pinned_bytes': None}
    result['ended_monotonic_ns'] = time.monotonic_ns()
    return result


def managed_process_rows(processes):
    return [{'pid': process.pid, 'name': process.name, 'exitcode': process.exitcode,
             'alive': process.is_alive(), 'identity': process_identity(process.pid)}
            for process in processes]


def engine_processes(llm):
    core = llm.llm_engine.engine_core
    manager = getattr(getattr(core, 'resources', None), 'engine_manager', None)
    processes = getattr(manager, 'processes', None)
    require(type(processes) is list and len(processes) == 1,
            'selected local single-engine process ownership is not inspectable')
    return list(processes)


def backing_cleanup_valid(receipt, text):
    """Uvicorn re-raises SIGTERM after its normal lifespan has completed.

    Therefore an observed -15 is not changed into exit0; it is accepted only
    alongside the one declared SIGTERM, no escalation, and actual shutdown logs.
    """
    return (receipt.get('signal') == int(signal.SIGTERM) and
            receipt.get('returncode') in (0, -int(signal.SIGTERM)) and
            receipt.get('escalated') is False and
            'LMCache HTTP server stopped' in text and
            'Application shutdown complete.' in text and
            'Application shutdown failed' not in text)


def worker(out, fixture, connector, *, adapter=None):
    """Own the existing engine lifecycle, optionally adapting evaluation I/O.

    The optional adapter supplies configuration, complete-output packing and
    named diagnostic commands. Default acquisitions retain their original
    engine/sampling/response policy. Engine/backing shutdown stays here.
    """
    signal.signal(signal.SIGTERM, base.interrupted)
    os.environ.update(VLLM_WORKER_MULTIPROC_METHOD='spawn', CUDA_HOME='/usr/local/cuda-12.9',
                      CC='/usr/bin/gcc', CXX='/usr/bin/g++')
    os.environ['PATH'] = '/usr/local/cuda-12.9/bin' + os.pathsep + os.environ['PATH']
    from vllm import LLM, SamplingParams
    from vllm import envs as vllm_envs
    from vllm.config import KVTransferConfig
    llm = backing = None
    cleanup = {'schema': 'r9x-incumbent-cleanup/1', 'connector': connector}
    try:
        require(vllm_envs.VLLM_ALLOW_INSECURE_SERIALIZATION is False,
                'incumbent observation requires insecure serialization to remain disabled')
        transfer = None
        if connector == 'lmcache':
            command = [str(PYTHON.parent / 'lmcache'), 'server', '--host', '127.0.0.1', '--port', '15995',
                '--http-host', '127.0.0.1', '--http-port', '15996', '--prometheus-port', '15997',
                '--l1-size-gb', '48', '--eviction-policy', 'LRU', '--chunk-size', '16']
            write_json(out / 'lmcache_command.json', command)
            with (out / 'lmcache.log').open('x') as log:
                backing = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            cleanup['backing_identity'] = process_identity(backing.pid)
            event(out, 'backing_started', identity=cleanup['backing_identity'], command=command)
            deadline = time.monotonic() + 120
            while True:
                require(backing.poll() is None, 'LMCache exited during startup')
                try:
                    with socket.create_connection(('127.0.0.1', 15995), timeout=.2):
                        break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError('LMCache startup timeout')
                    time.sleep(.1)
            transfer = KVTransferConfig(kv_connector='LMCacheMPConnector', kv_role='kv_both',
                kv_connector_module_path='lmcache.integration.vllm.lmcache_mp_connector',
                kv_connector_extra_config={'lmcache.mp.host': '127.0.0.1', 'lmcache.mp.port': 15995})
        config = base.engine_config() if adapter is None else adapter.engine_config()
        worker_extension = WORKER_EXTENSION if adapter is None else adapter.worker_extension
        info = {'config': config, 'connector': connector, 'mode': MODE, 'fixture_sha256': identity(fixture),
                'environment': {name: importlib.metadata.version(name)
                    for name in ('torch', 'vllm', 'lmcache', 'transformers')},
                'interpreter': sys.executable, 'python_version': sys.version,
                'observation': {'worker_extension_cls': worker_extension,
                    'rpc_method': WORKER_OBSERVATION_METHOD,
                    'allow_insecure_serialization': vllm_envs.VLLM_ALLOW_INSECURE_SERIALIZATION,
                    'serialization_env': os.environ.get('VLLM_ALLOW_INSECURE_SERIALIZATION'),
                    'scope': 'named read-only barrier observation; no serving policy override'}}
        write_json(out / 'engine_config.json', info)
        llm = LLM(**config, kv_transfer_config=transfer, worker_extension_cls=worker_extension)
        info['dtype'] = str(llm.llm_engine.model_config.dtype).removeprefix('torch.')
        require(info['dtype'] == 'float16', 'engine did not resolve to FP16')
        resolved = llm.llm_engine.vllm_config
        info['resolved'] = {'kv_connector': resolved.kv_transfer_config.kv_connector if resolved.kv_transfer_config else None,
            'kv_cache_dtype': resolved.cache_config.cache_dtype, 'enforce_eager': resolved.model_config.enforce_eager,
            'max_num_seqs': resolved.scheduler_config.max_num_seqs,
            'max_num_batched_tokens': resolved.scheduler_config.max_num_batched_tokens,
            'compilation_config': repr(resolved.compilation_config),
            'worker_extension_cls': resolved.parallel_config.worker_extension_cls,
            'allow_insecure_serialization': vllm_envs.VLLM_ALLOW_INSECURE_SERIALIZATION}
        require(info['resolved']['kv_connector'] == ('LMCacheMPConnector' if connector == 'lmcache' else None)
                and info['resolved']['enforce_eager'] is False, 'wrong resolved connector/eager policy')
        require(info['resolved']['worker_extension_cls'] == worker_extension
                and info['resolved']['allow_insecure_serialization'] is False,
                'wrong resolved observation extension or insecure serialization policy')
        cleanup['engine_before'] = managed_process_rows(engine_processes(llm))
        if adapter is not None:
            info['adapter'] = adapter.ready(llm)
        params = SamplingParams(**(base.sampling_kwargs(MODE) if adapter is None else adapter.sampling_kwargs()))
        with Listener(base.ADDRESS, authkey=base.AUTH) as listener:
            write_json(out / 'ready.json', info)
            emit_child_event('worker_ready', role='incumbent_worker', connector=connector)
            with listener.accept() as connection:
                while True:
                    try:
                        command = connection.recv()
                    except EOFError:
                        break
                    op = command.get('op')
                    try:
                        if op == 'stop':
                            require(llm.llm_engine.get_num_unfinished_requests() == 0,
                                    'shutdown requested with unfinished requests')
                            cleanup['stop_received_monotonic_ns'] = time.monotonic_ns()
                            connection.send({'ok': True})
                            break
                        if op == 'metrics':
                            reply = {'metrics': [asdict(m) for m in llm.get_metrics()],
                                     'resource_observation': observe_engine(llm, connector)}
                            event(out, 'worker_observation', **reply['resource_observation'])
                        elif op == 'generate':
                            rows = command['rows']
                            require(type(rows) is list and 1 <= len(rows) <= 80 and all(
                                type(row) is dict and type(row.get('id')) is str
                                and base.token_ids(row.get('prompt_ids'))
                                and len(row['prompt_ids']) + base.G <= base.MAX_MODEL_LEN for row in rows),
                                'invalid batch request')
                            outputs = llm.generate([{'prompt_token_ids': row['prompt_ids']} for row in rows],
                                                   params, use_tqdm=False)
                            packed = (base.pack_outputs(rows, outputs, diagnostic=False) if adapter is None
                                      else adapter.pack_outputs(rows, outputs))
                            reply = {'rows': packed,
                                     'engine_output_count': len(outputs)}
                        elif adapter is not None and adapter.handles(op):
                            reply = adapter.command(llm, command)
                        else:
                            raise ValueError('unknown or prohibited adapter operation: ' + str(op))
                        connection.send({'ok': True, **reply})
                    except Exception as exc:
                        write_json(out / 'worker_request_failure.json',
                            {'op': op, 'error': repr(exc), 'traceback': traceback.format_exc()})
                        connection.send({'ok': False, 'error': repr(exc)})
                        raise
    finally:
        cleanup['started_monotonic_ns'] = time.monotonic_ns()
        try:
            if llm is not None:
                processes = engine_processes(llm)
                cleanup['unfinished_before_shutdown'] = llm.llm_engine.get_num_unfinished_requests()
                cleanup['engine_pre_shutdown'] = managed_process_rows(processes)
                llm.llm_engine.engine_core.shutdown(timeout=MANAGED_ENGINE_TIMEOUT_S)
                cleanup['engine_after'] = managed_process_rows(processes)
                cleanup['engine_shutdown'] = (cleanup['unfinished_before_shutdown'] == 0 and
                    all(row['exitcode'] == 0 and row['alive'] is False for row in cleanup['engine_after']))
            else:
                cleanup['engine_shutdown'] = False
        except Exception as exc:
            cleanup['engine_shutdown_error'] = repr(exc)
            cleanup['engine_shutdown'] = False
        finally:
            if backing is not None:
                receipt = cleanup['backing'] = {'signal': None, 'escalated': False,
                    'started_monotonic_ns': time.monotonic_ns()}
                if backing.poll() is None:
                    receipt['signal'] = int(signal.SIGTERM)
                    backing.terminate()
                    try:
                        backing.wait(timeout=BACKING_TIMEOUT_S)
                    except subprocess.TimeoutExpired:
                        receipt['escalated'] = True
                        backing.kill()
                        backing.wait(timeout=10)
                receipt['returncode'] = backing.returncode
                receipt['ended_monotonic_ns'] = time.monotonic_ns()
                receipt['valid'] = backing_cleanup_valid(receipt, (out / 'lmcache.log').read_text(errors='replace'))
                event(out, 'backing_exit_observed', **receipt)
            cleanup['ended_monotonic_ns'] = time.monotonic_ns()
            cleanup['valid'] = (cleanup.get('stop_received_monotonic_ns') is not None and
                cleanup.get('engine_shutdown') is True and
                (connector == 'none' or cleanup.get('backing', {}).get('valid') is True))
            write_json(out / 'worker_cleanup.json', cleanup)
            emit_child_event('worker_shutdown_receipt', role='incumbent_worker', valid=cleanup['valid'])
        require(cleanup['valid'], 'managed engine/backing shutdown did not qualify; see worker_cleanup.json')


def complete_protocol(out, fixture, connector, request):
    """Pure seam: receipts and engine completion, not cache deletion, end the work.

    Retained APC/LMCache entries are legal cache objects. Their forced deletion
    would handicap the baseline and does not correspond to a request close.
    """
    start = time.monotonic_ns()
    emit_child_event('cohort_started', role='incumbent_client', sessions=len(fixture['rows']))
    report = base.run_protocol(fixture, connector, MODE, request, lambda row: base.durable_event(out, row))
    report['request_release_policy'] = 'engine-finished request ownership; retained APC/LMCache entries permitted'
    post = report.get('phase_observations', {}).get('visit1', {}).get('after', {})
    report['all_requests_finished'] = post.get('resource_observation', {}).get('unfinished_requests') == 0
    if not report['all_requests_finished']:
        report['acquisition_valid'] = False
    durable_json(out / 'complete_receipt.json', report)
    emit_child_event('cohort_receipt_durable', role='incumbent_client',
                     completed=report.get('completed_session_outputs'), valid=report['acquisition_valid'])
    end = time.monotonic_ns()
    report['complete_cohort'] = {'started_monotonic_ns': start, 'ended_monotonic_ns': end,
        'duration_s': (end - start) / 1e9, 'receipt_file': 'complete_receipt.json',
        'receipt_sha256': digest(out / 'complete_receipt.json'),
        'includes': 'two dependent ready-batched visits, observations, journaling, durable outputs and finished-request check',
        'excludes': 'setup, disjoint warmup, worker shutdown, independent offline numerical scoring'}
    return report


def client(out, fixture, connector):
    import torch
    require(torch.cuda.device_count() == 0 and not torch.cuda.is_initialized(), 'client is not GPU-free')
    ready = json.loads((out / 'ready.json').read_text())
    require(ready['fixture_sha256'] == identity(fixture) and
            (ready['connector'], ready['mode']) == (connector, MODE), 'client/server fixture/policy mismatch')
    report = None
    with Client(base.ADDRESS, authkey=base.AUTH) as connection:
        def request(op, **values):
            connection.send({'op': op, **values})
            if not connection.poll(900):
                raise TimeoutError('incumbent response timeout')
            reply = connection.recv()
            require(reply.get('ok') is True, 'incumbent request failed: ' + repr(reply))
            return reply
        try:
            warm = request('generate', rows=[{'id': 'r9s-warm', 'prompt_ids': base.WARM_IDS}])
            write_json(out / 'warmup.json', warm)
            require(len(warm.get('rows', [])) == 1 and not warm['rows'][0].get('error'), 'warmup failed')
            report = complete_protocol(out, fixture, connector, request)
        finally:
            if report is None:
                report = {'schema': 'r9s-incumbent/1', 'fixture': fixture, 'fixture_sha256': identity(fixture),
                    'connector': connector, 'mode': MODE, 'acquisition_valid': False,
                    'error': 'failure before complete cohort; durable events retain attempted work', 'rows': []}
            report.update(client_visible_gpus=0, client_cuda_initialized=False, server_info=ready)
            try:
                emit_child_event('shutdown_requested', role='incumbent_client')
                report['shutdown_ack'] = request('stop').get('ok') is True
                emit_child_event('shutdown_acknowledged', role='incumbent_client', ack=report['shutdown_ack'])
            except Exception as exc:
                report['shutdown_error'] = repr(exc)
                report['acquisition_valid'] = False
            write_json(out / 'client_report.json', report)
    return 0 if report['acquisition_valid'] else 2


def installed_observer_sources():
    site = PYTHON.parent.parent / 'lib/python3.11/site-packages'
    sources = set()
    for folder in ('lmcache/v1/distributed', 'lmcache/v1/memory_allocators', 'lmcache/cli', 'uvicorn'):
        sources.update((site / folder).rglob('*.py'))
    sources.update(site / name for name in ('lmcache/v1/memory_management.py',
        'vllm/v1/utils.py', 'torch/cuda/memory.py',
        'vllm/v1/serial_utils.py', 'vllm/utils/import_utils.py'))
    return sorted(sources)


def installed_sources():
    """Deterministic evaluated source dependency set for the main source gate.

    This extends the511 historical captured Python files to observation,
    allocation, projection, executor and normal attention/model-loading paths.
    It is not a claim to archive the entire installed environment or JIT output.
    """
    site = PYTHON.parent.parent / 'lib/python3.11/site-packages'
    paths = set(installed_observer_sources())
    for folder in ('lmcache/integration/vllm', 'lmcache/v1/multiprocess', 'lmcache/v1/mp_observability',
                   'vllm/v1/core', 'vllm/v1/sample', 'vllm/v1/engine', 'vllm/v1/worker',
                   'vllm/v1/executor', 'vllm/entrypoints', 'vllm/config',
                   'vllm/model_executor/layers', 'vllm/model_executor/model_loader',
                   'vllm/attention', 'vllm/platforms', 'vllm/distributed'):
        paths.update((site / folder).rglob('*.py'))
    paths.update(site / name for name in ('vllm/sampling_params.py', 'vllm/outputs.py',
        'vllm/logprobs.py', 'vllm/engine/arg_utils.py', 'vllm/envs.py',
        'vllm/model_executor/models/qwen2.py', 'torch/cuda/__init__.py'))
    return sorted(paths)


def capture_observer_sources(out):
    import shutil
    site = PYTHON.parent.parent / 'lib/python3.11/site-packages'
    rows = []
    for source in installed_observer_sources():
        destination = out / 'incumbent_observer_source' / source.relative_to(site)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        require(digest(source) == digest(destination), 'installed observer source changed while copied')
        rows.append({'original': str(source), 'file': str(destination.relative_to(out)), 'sha256': digest(destination)})
    write_json(out / 'incumbent_observer_source_manifest.json', {'files': rows})


def run(out, fixture_path, fixture, connector):
    require(os.environ.get('DJINN_MONITOR_EVENT_LOG') and os.environ.get('DJINN_MONITOR_ANCHOR_NS'),
            'GPU acquisition requires the main-owned bounded monitor')
    base.preflight_ports((15995, 15996, 15997, 15998) if connector == 'lmcache' else (15998,))
    out = capture(out, extra=[fixture_path, Path(__file__), HERE / 'test_incumbent.py'])
    managed = []
    try:
        base.capture_installed_sources(out)
        capture_observer_sources(out)
        write_json(out / 'fixture.json', fixture)
        write_json(out / 'protocol.json', {'schema': 'r9x-incumbent/1', 'connector': connector, 'mode': MODE,
            'fixture_sha256': identity(fixture), 'warm_ids': base.WARM_IDS, 'engine_config': base.engine_config(),
            'sampling': base.sampling_kwargs(MODE), 'num_complete_visits': 160, 'memory_scope': MEMORY_SCOPE,
            'shutdown_scope': 'actual managed client/worker/engine/backing exits; transient descendant exit codes not invented'})
        common = ['--out', str(out), '--fixture', str(out / 'fixture.json'), '--connector', connector]
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(REPO), str(HERE), str(FLEET)]),
            PATH=str(PYTHON.parent) + os.pathsep + os.environ.get('PATH', ''))
        with (out / 'worker.log').open('x') as worker_log, (out / 'client.log').open('x') as client_log:
            begin = time.monotonic_ns()
            durable_json(out / 'episode_started.json', {'started_monotonic_ns': begin,
                'scope': 'observed worker launch through final worker exit; setup, warmup, cohort and shutdown included'})
            service = subprocess.Popen([str(PYTHON), '-B', __file__, 'worker', *common],
                                      env=env, stdout=worker_log, stderr=subprocess.STDOUT)
            managed.append(('worker', service))
            write_json(out / 'worker_identity.json', process_identity(service.pid))
            deadline = time.monotonic() + 900
            while not (out / 'ready.json').exists():
                require(service.poll() is None, 'incumbent worker failed during setup')
                if time.monotonic() >= deadline:
                    raise TimeoutError('incumbent setup deadline')
                time.sleep(.1)
            write_json(out / 'setup.json', {'started_monotonic_ns': begin, 'ready_monotonic_ns': time.monotonic_ns()})
            caller = subprocess.Popen([sys.executable, '-B', __file__, 'client', *common],
                env=dict(env, CUDA_VISIBLE_DEVICES=''), stdout=client_log, stderr=subprocess.STDOUT)
            managed.append(('client', caller))
            write_json(out / 'client_identity.json', process_identity(caller.pid))
            caller.wait(timeout=1200)
            emit_child_event('client_exit_observed', pid_observed=caller.pid, returncode=caller.returncode)
            service.wait(timeout=120)
            ended = time.monotonic_ns()
            durable_json(out / 'episode.json', {'started_monotonic_ns': begin, 'ended_monotonic_ns': ended,
                'duration_s': (ended - begin) / 1e9, 'worker_pid': service.pid, 'client_pid': caller.pid,
                'worker_exitcode': service.returncode, 'client_exitcode': caller.returncode,
                'scope': 'observed worker launch through final worker exit; setup, warmup, cohort and shutdown included',
                'excludes': 'outer source capture, final sealing and offline numerical scoring'})
            emit_child_event('worker_exit_observed', pid_observed=service.pid, returncode=service.returncode)
            write_json(out / 'exit.json', {'client': caller.returncode, 'worker': service.returncode})
            require(caller.returncode == 0 and service.returncode == 0, 'managed worker/client failed')
        return 0
    except BaseException as exc:
        write_json(out / 'failure.json', {'error': repr(exc), 'traceback': traceback.format_exc()})
        raise
    finally:
        cleanup = []
        for role, child in managed:
            row = {'role': role, 'pid': child.pid, 'returncode_before': child.poll(), 'signals': []}
            if child.poll() is None:
                row['signals'].append(int(signal.SIGTERM))
                child.terminate()
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    row['signals'].append(int(signal.SIGKILL))
                    child.kill()
                    child.wait(timeout=10)
            row['returncode'] = child.returncode
            cleanup.append(row)
        # Only direct, held Popen children are signalled here. The supervisor
        # independently owns descendant census and fail-closed cleanup.
        write_json(out / 'owned_cleanup.json', {'managed': cleanup,
            'descendant_exit_codes': 'not inferred; outer monitor requires final owned identities absent'})
        seal(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=('run', 'worker', 'client'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--fixture', type=Path, required=True)
    parser.add_argument('--connector', choices=('lmcache', 'none'), required=True)
    args = parser.parse_args()
    fixture = strict_fixture(json.loads(args.fixture.read_text()))
    out = args.out.resolve()
    if args.role == 'run':
        return run(out, args.fixture.resolve(), fixture, args.connector)
    if args.role == 'worker':
        return worker(out, fixture, args.connector)
    return client(out, fixture, args.connector)


if __name__ == '__main__':
    raise SystemExit(main())
