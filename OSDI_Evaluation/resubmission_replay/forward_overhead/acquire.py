"""Bounded native/public forward acquisition. GPU scheduling belongs to main."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback
import weakref

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
from OSDI_Evaluation.resubmission_continuation.evidence import digest, seal, snapshot, write_json
from OSDI_Evaluation.resubmission_replay.forward_overhead.protocol import (
    PORTS, SCHEMA, hints, load_protocol, phases, protocol,
)


def memory(torch=None):
    values = {}
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith(('VmRSS:', 'VmHWM:', 'VmLck:')):
            key, amount, unit = line.split()
            if unit != 'kB':
                raise ValueError('unexpected Linux memory unit')
            values[key[:-1]] = int(amount) * 1024
    result = {'rss_bytes': values['VmRSS'], 'peak_rss_bytes': values['VmHWM'],
              'vm_lck_bytes': values['VmLck'], 'cuda_pinned_total_bytes': None}
    if torch is not None:
        result.update(cuda_allocated_bytes=torch.cuda.memory_allocated(),
                      cuda_reserved_bytes=torch.cuda.memory_reserved(),
                      cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved())
    return result


def identity(model):
    return {'model_id': model.config._name_or_path,
            'revision': model.config._commit_hash, 'instance': id(model),
            'attention': model.config._attn_implementation,
            'use_cache': model.config.use_cache, 'training': model.training,
            'parameter_dtypes': sorted({str(p.dtype) for p in model.parameters()}),
            'parameter_devices': sorted({str(p.device) for p in model.parameters()}),
            'buffer_devices': sorted({str(p.device) for p in model.buffers()}),
            'requires_grad_values': sorted({p.requires_grad for p in model.parameters()}),
            'ring_attached': getattr(model, '_djinn_ring_streaming', None) is not None}


def tensor_inventory(value, torch, path='output'):
    """Metadata only; no retained tensor references or device value reads."""
    if torch.is_tensor(value):
        return {path: {'shape': list(value.shape), 'dtype': str(value.dtype),
                       'device': str(value.device),
                       'bytes': value.numel() * value.element_size()}}
    result = {}
    items = value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, (tuple, list)) else []
    for key, child in items:
        result.update(tensor_inventory(child, torch, f'{path}.{key}'))
    return result


def weak_tensor_refs(value, torch, path='output'):
    """Observe lifetime of these tensor objects; not allocator-global absence."""
    if torch.is_tensor(value):
        return {path: weakref.ref(value)}
    result = {}
    items = value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, (tuple, list)) else []
    for key, child in items:
        result.update(weak_tensor_refs(child, torch, f'{path}.{key}'))
    return result


def weak_liveness(refs):
    return {name: ref() is not None for name, ref in refs.items()}


def materialization(before, after):
    if set(before) != set(after):
        raise ValueError('output tensor inventory changed during materialization')
    moved = {'logits': 0, 'kv': 0, 'other': 0}
    for path, old in before.items():
        new = after[path]
        if any(old[k] != new[k] for k in ('shape', 'dtype', 'bytes')):
            raise ValueError('materialization changed values geometry')
        if old['device'].startswith('cuda') and new['device'] == 'cpu':
            role = 'kv' if any(key in path for key in ('past_key_values', 'past_key_value', '.pkv')) else 'logits' if path == 'output.logits' else 'other'
            moved[role] += old['bytes']
    return {'before': before, 'after': after, 'd2h_output_bytes': moved,
            'scope': 'actual materializer output placements, not hardware-wide DMA counters'}


def encode_complete(value, out, stem, torch, saved=None):
    """Capture all decoded fields, including every tensor, after the endpoint."""
    saved = [] if saved is None else saved
    if torch.is_tensor(value):
        name = f'{stem}_{len(saved)}.pt'
        torch.save(value.detach().cpu(), Path(out) / name)
        saved.append(name)
        return {'tensor_file': name, 'shape': list(value.shape), 'dtype': str(value.dtype)}
    if isinstance(value, dict):
        return {str(k): encode_complete(v, out, stem, torch, saved) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode_complete(v, out, stem, torch, saved) for v in value]
    if value is None or type(value) in (str, int, float, bool):
        return value
    raise TypeError(f'unsupported decoded type: {type(value).__name__}')


def capture_sources(out):
    extra = list(HERE.glob('*.py')) + list(HERE.glob('*.md')) + list(HERE.glob('*.json'))
    extra += list((REPO / 'djinn').rglob('*.py'))
    extra += [REPO / 'OSDI_Evaluation/capacity_rebase/djinn_public_arm.py',
              REPO / 'OSDI_Evaluation/capacity_rebase/measurement_protocol.py']
    snapshot(out, extra=extra)


def finish_boundary(out):
    source = json.loads((out / 'source_manifest.json').read_text())
    rows = [{'file': r['file'], 'original': r['original'],
             'captured_sha256': r['sha256'],
             'end_sha256': digest(Path(r['original'])) if Path(r['original']).is_file() else None}
            for r in source['files']]
    unchanged = all(r['captured_sha256'] == r['end_sha256'] for r in rows)
    write_json(out / 'source_boundary.json', {'rows': rows, 'unchanged': unchanged})
    return unchanged


def prepare(out):
    capture_sources(out)
    result = {'schema': SCHEMA, 'ready': False, 'gpu_executed': False}
    try:
        frozen = protocol()
        write_json(out / 'protocol.json', frozen)
        from huggingface_hub.constants import HF_HUB_CACHE
        cache = Path(os.environ.get('HF_HUB_CACHE', HF_HUB_CACHE)).expanduser().resolve()
        revision = cache / ('models--' + frozen['model_id'].replace('/', '--')) / 'snapshots' / frozen['revision']
        files = []
        index = revision / 'model.safetensors.index.json'
        weights = (sorted(set(json.loads(index.read_text())['weight_map'].values()))
                   if index.is_file() else ['model.safetensors'])
        for name in ['config.json', *(['model.safetensors.index.json'] if index.is_file() else []), *weights]:
            path = revision / name
            if not path.is_file():
                raise FileNotFoundError(path)
            files.append({'name': name, 'path': str(path), 'resolved': str(path.resolve()),
                          'bytes': path.stat().st_size, 'sha256': digest(path)})
        config = json.loads((revision / 'config.json').read_text())
        expected_type = {'gpt2': 'gpt2', 'microsoft/phi-2': 'phi',
                         'meta-llama/Llama-2-7b-hf': 'llama'}[frozen['model_id']]
        if config['model_type'] != expected_type or config.get('vocab_size') != frozen['logits_shape'][-1]:
            raise ValueError('cached config geometry differs')
        result.update(ready=True, checkpoint=files, cuda_imported='torch.cuda' in sys.modules,
                      gpu_qualification=False)
    except BaseException as exc:
        result.update(error=repr(exc), traceback=traceback.format_exc())
    finally:
        result['source_unchanged'] = finish_boundary(out)
        result['ready'] &= result['source_unchanged']
        write_json(out / 'summary.json', result)
        seal(out)
    return 0 if result['ready'] else 2


def native(out):
    """Ordinary independent HF full forwards, with no Djinn runtime import."""
    import torch
    import transformers
    frozen = load_protocol(out / 'protocol.json')
    torch.set_num_threads(1)
    result = {'schema': SCHEMA, 'arm': 'native', 'completed': False, 'requests': [],
              'torch': torch.__version__, 'transformers': transformers.__version__}
    output = cpu_logits = gpu_ids = None
    try:
        started = time.monotonic_ns()
        model = transformers.AutoModelForCausalLM.from_pretrained(frozen['model_id'],
            revision=frozen['revision'], torch_dtype=torch.float16,
            attn_implementation='eager', local_files_only=True).eval().to('cuda')
        torch.cuda.synchronize()
        result['setup'] = {'start_ns': started, 'end_ns': time.monotonic_ns(),
                           'model': identity(model), 'memory': memory(torch)}
        active_row = None

        def observed_forward(module, args, kwargs):
            active_row['forward_count'] += 1
            active_row['forward_start_ns'] = time.monotonic_ns()
            active_row['input_shape'] = list(kwargs['input_ids'].shape)
            active_row['input_keys'] = sorted(kwargs)
            active_row['_events'][0].record()

        def observed_output(module, args, kwargs, output):
            active_row['_events'][1].record()
            active_row['forward_end_ns'] = time.monotonic_ns()

        handle = model.register_forward_pre_hook(observed_forward, with_kwargs=True)
        post_handle = model.register_forward_hook(observed_output, with_kwargs=True)
        cpu_ids = torch.tensor([frozen['input_ids']], dtype=torch.long)
        for ordinal, phase in enumerate(phases('native')):
            row = {'ordinal': ordinal, 'phase': phase, 'input_ids': list(frozen['input_ids']),
                   'generated_tokens': 0, 'forward_count': 0}
            result['requests'].append(row)
            active_row = row
            events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            row['_events'] = events
            row['request_start_ns'] = time.monotonic_ns()
            gpu_ids = cpu_ids.to('cuda', non_blocking=True)
            row['input_issued_ns'] = time.monotonic_ns()
            with torch.no_grad():
                output = model(input_ids=gpu_ids)
            before = tensor_inventory(output, torch)
            events[2].record()
            row['materialize_start_ns'] = time.monotonic_ns()
            cpu_logits = output.logits.to('cpu', non_blocking=True)
            row['materialize_end_ns'] = time.monotonic_ns()
            events[3].record()
            events[3].synchronize()
            row['output_received_ns'] = time.monotonic_ns()
            after = dict(before)
            after['output.logits'] = {**before['output.logits'], 'device': str(cpu_logits.device)}
            row.update(model=identity(model), forward_event_ms=events[0].elapsed_time(events[1]),
                       materialize_event_ms=events[2].elapsed_time(events[3]),
                       materialization=materialization(before, after),
                       logits_shape=list(cpu_logits.shape), logits_dtype=str(cpu_logits.dtype),
                       logits_file=f'native_{ordinal:02d}.pt')
            row.pop('_events')
            references = weak_tensor_refs({'input_ids': gpu_ids, 'model_output': output}, torch)
            row['request_tensor_liveness_before_close'] = weak_liveness(references)
            row['close_start_ns'] = time.monotonic_ns()
            output = gpu_ids = None
            row['request_tensor_liveness_after_close'] = weak_liveness(references)
            row.update(close_success=not any(row['request_tensor_liveness_after_close'].values()),
                       close_end_ns=time.monotonic_ns())
            row['memory'] = memory(torch)
            torch.save(cpu_logits, out / row['logits_file'])
            cpu_logits = None
            if row['memory']['peak_rss_bytes'] > frozen['host_budget_bytes']:
                raise RuntimeError('observed native host cap exceeded')
        handle.remove()
        post_handle.remove()
        result.update(completed=True, final={'model': identity(model), 'memory': memory(torch),
            'request_output_absent': output is None, 'request_input_absent': gpu_ids is None},
            djinn_runtime_imported='djinn' in sys.modules)
    except BaseException as exc:
        result.update(error=repr(exc), traceback=traceback.format_exc())
    finally:
        for row in result['requests']:
            row.pop('_events', None)
        write_json(out / 'result.json', result)
    return 0 if result['completed'] else 2


async def worker(out):
    import torch
    import transformers
    from djinn.server.server import DjinnServer, ServerConfig
    from djinn.server.hybrid_executor import HybridExecutor
    from djinn.server.model_cache_v23 import get_model_cache_v23
    from djinn.server.semantic_idle_detector import get_activity_tracker
    from djinn.server.session_manager import get_session_manager
    from djinn.server.multi_tenant import kv_session_manager
    from djinn.server.persistent_state_store import peek_persistent_state_store

    frozen = load_protocol(out / 'protocol.json')
    torch.set_num_threads(1)
    loads, forwards, handles = [], [], []
    active, depth = None, 0
    old_load = DjinnServer._load_registration_model_sync
    old_execute = HybridExecutor.execute_with_lazy_outputs
    old_materialize = HybridExecutor._materialize_to_cpu

    def pre(model, args, kwargs):
        if active is None:
            raise RuntimeError('root forward outside observed execution')
        active['forward_count'] += 1
        active['forward_start_ns'] = time.monotonic_ns()
        active['input_shape'] = list(kwargs['input_ids'].shape)
        active['input_keys'] = sorted(kwargs)
        active['events'][0].record()

    def post(model, args, kwargs, output):
        active['events'][1].record()
        active['forward_end_ns'] = time.monotonic_ns()
        active['logits_shape'] = list(output.logits.shape)
        active['logits_dtype'] = str(output.logits.dtype)

    def loaded(server, *args, **kwargs):
        started = time.monotonic_ns()
        model = old_load(server, *args, **kwargs)
        handles.extend([model.register_forward_pre_hook(pre, with_kwargs=True),
                        model.register_forward_hook(post, with_kwargs=True)])
        loads.append({'start_ns': started, 'end_ns': time.monotonic_ns(), 'model': identity(model)})
        return model

    def materialized(executor, output):
        nonlocal depth
        outer = depth == 0
        depth += 1
        try:
            if outer:
                before = tensor_inventory(output, torch)
                active['events'][2].record()
                active['materialize_start_ns'] = time.monotonic_ns()
            result = old_materialize(executor, output)
            if outer:
                active['materialize_end_ns'] = time.monotonic_ns()
                active['events'][3].record()
                active['materialization'] = materialization(before, tensor_inventory(result, torch))
            return result
        finally:
            depth -= 1

    async def executed(executor, model, inputs, *args, **kwargs):
        nonlocal active
        if active is not None:
            raise RuntimeError('overlapping diagnostic forward')
        row = {'owner': kwargs.get('session_id'), 'start_ns': time.monotonic_ns(),
               'forward_count': 0, 'generation_params_present': bool(inputs.get('_generation_params')),
               'events': [torch.cuda.Event(enable_timing=True) for _ in range(4)]}
        active = row
        try:
            result = await old_execute(executor, model, inputs, *args, **kwargs)
            row['end_ns'] = time.monotonic_ns()
            # The real executor has already awaited its completion event. Do
            # not introduce an observer synchronization in the public path.
            if not all(event.query() for event in row['events']):
                raise RuntimeError('timing events not complete at executor return')
            row.update(forward_event_ms=row['events'][0].elapsed_time(row['events'][1]),
                       materialize_event_ms=row['events'][2].elapsed_time(row['events'][3]),
                       model=identity(model), memory=memory(torch), success=True)
            return result
        except BaseException as exc:
            row.update(success=False, error=repr(exc), end_ns=time.monotonic_ns())
            raise
        finally:
            row.pop('events')
            forwards.append(row)
            active = None

    DjinnServer._load_registration_model_sync = loaded
    HybridExecutor.execute_with_lazy_outputs = executed
    HybridExecutor._materialize_to_cpu = materialized
    server = DjinnServer(ServerConfig(node_id='r9ac-forward-overhead',
        control_port=PORTS['control'], data_port=PORTS['data'],
        registration_attention_implementation='eager', registration_dtype='float16'))
    try:
        await server.start()
        tracker = get_activity_tracker()
        tracker.stop()
        tracker.enabled = False
        write_json(out / 'ready.json', {'pid': os.getpid(), 'gpu': torch.cuda.get_device_name(),
            'torch': torch.__version__, 'transformers': transformers.__version__,
            'automatic_idle_detection': tracker.enabled, 'environment':
            {k: os.environ.get(k) for k in frozen['worker_environment']}})
        while not (out / 'stop.request').exists():
            await asyncio.sleep(.05)
        cache = get_model_cache_v23()
        sessions = get_session_manager()
        with sessions.lock:
            session_rows = {key: {'state': lease.state.value,
                'refs': sorted(lease.refs), 'reference_count': dict(lease.reference_count),
                'cleanup_in_progress': lease.cleanup_in_progress}
                for key, lease in sessions.sessions.items()}
        kv = kv_session_manager._global_kv_session_manager
        store = peek_persistent_state_store()
        entries = {} if store is None else {key: {'owner': entry.session_id,
            'device_tensor_present': entry.device_tensor is not None,
            'host_tensor_present': entry.host_tensor is not None,
            'active_borrows': entry.active_borrows} for key, entry in store._entries.items()}
        final = {'sessions': session_rows, 'kv_sessions': [] if kv is None else sorted(kv._sessions),
                 'persistent_entries': entries,
                 'models': {fp: identity(cache.get_model(fp)) for fp in cache.models}, 'memory': memory(torch)}
        write_json(out / 'worker_trace.json', {'loads': loads, 'forwards': forwards, 'final': final})
    finally:
        try:
            await server.stop()
        finally:
            for handle in handles:
                handle.remove()
            DjinnServer._load_registration_model_sync = old_load
            HybridExecutor.execute_with_lazy_outputs = old_execute
            HybridExecutor._materialize_to_cpu = old_materialize


async def drive_client(out, frozen, *, manager, model, close_session, torch,
                       capture_replies, decode_response):
    """Actual adapter driver, dependency-injected only for CPU control-flow tests."""
    result = {'schema': SCHEMA, 'arm': 'public', 'completed': False, 'requests': [],
              'client_visible_gpus': torch.cuda.device_count(),
              'client_cuda_initialized': torch.cuda.is_initialized()}
    try:
        if result['client_visible_gpus'] or result['client_cuda_initialized']:
            raise RuntimeError('client must be GPU-free')
        start = time.monotonic_ns()
        fingerprint = await manager.register_model(model)
        result['setup'] = {'start_ns': start, 'end_ns': time.monotonic_ns(),
                           'fingerprint': fingerprint, 'memory': memory()}
        for ordinal, phase in enumerate(phases('public')):
            owner = f'r9ac-forward-{ordinal:02d}'
            row = {'ordinal': ordinal, 'phase': phase, 'owner': owner,
                   'input_ids': list(frozen['input_ids']), 'hints': hints(owner), 'generated_tokens': 0}
            result['requests'].append(row)
            ids = torch.tensor([frozen['input_ids']], dtype=torch.long)
            previous = len(capture_replies)
            row['request_start_ns'] = time.monotonic_ns()
            output, metrics = await manager.execute_model(model, {'input_ids': ids},
                hints=row['hints'], return_metrics=True)
            row['output_received_ns'] = time.monotonic_ns()
            if not torch.is_tensor(output) or output.device.type != 'cpu':
                raise TypeError('forward endpoint requires concrete CPU logits')
            row.update(metrics=metrics, returned_owner=metrics.get('session_id'),
                       logits_shape=list(output.shape), logits_dtype=str(output.dtype))
            row['close_start_ns'] = time.monotonic_ns()
            if row['returned_owner'] and row['returned_owner'] != owner:
                row['unexpected_owner_close'] = await close_session(row['returned_owner'], epoch=row['hints']['epoch'])
            row['close'] = await close_session(owner, epoch=row['hints']['epoch'])
            row['close_end_ns'] = time.monotonic_ns()
            row['close_success'] = (row['close'].get('status') == 'success'
                                    and row['close'].get('session_id') == owner)
            if not row['close_success'] or row['returned_owner'] != owner:
                raise RuntimeError('session close/identity failed')
            if len(capture_replies) != previous + 1:
                raise RuntimeError('one complete wire response required per forward')
            kind, payload = capture_replies[-1]
            decoded, wire_metrics, status, message = decode_response(payload)
            row['complete_decoded_response'] = encode_complete({'message_type': int(kind),
                'status': status, 'message': message, 'metrics': wire_metrics, 'result': decoded},
                out, f'wire_{ordinal:02d}', torch)
            row['logits_file'] = f'public_{ordinal:02d}.pt'
            torch.save(output, out / row['logits_file'])
            row['memory'] = memory()
        result.update(completed=True, final={'client_memory': memory(),
            'client_visible_gpus': torch.cuda.device_count(),
            'client_cuda_initialized': torch.cuda.is_initialized()})
    except BaseException as exc:
        result.update(error=repr(exc), traceback=traceback.format_exc())
    finally:
        write_json(out / 'result.json', result)
    return 0 if result['completed'] else 2


def decode_received_response(payload):
    """Use the validated owned receiver result without another payload copy."""
    from djinn.wire.owned_response import OwnedModelResponse
    from djinn.core.model_execution_serializer import ModelExecutionSerializer
    if isinstance(payload, OwnedModelResponse):
        return payload.result, payload.metrics, payload.status, payload.message
    return ModelExecutionSerializer.deserialize_execute_response(payload)


async def client(out):
    import torch
    import transformers
    import djinn
    from djinn.core.enhanced_model_manager import get_model_manager
    from djinn.core.model_execution_serializer import ModelExecutionSerializer
    from djinn.wire.transport.protocol import MessageType
    frozen = load_protocol(out / 'protocol.json')
    if torch.cuda.device_count() or torch.cuda.is_initialized():
        raise RuntimeError('client must be GPU-free before Djinn init')
    init = await djinn.init_async(server_address=f"127.0.0.1:{PORTS['data']}",
        auto_connect=True, intercept_huggingface=True)
    if init.get('status') != 'success':
        raise RuntimeError('client initialization failed')
    manager = get_model_manager()
    model = transformers.AutoModelForCausalLM.from_pretrained(frozen['model_id'], revision=frozen['revision'])
    coordinator = manager.coordinator
    original = coordinator._send_tcp_request
    replies = []

    async def captured(address, kind, payload, *args, **kwargs):
        response = await original(address, kind, payload, *args, **kwargs)
        if kind == MessageType.EXECUTE_MODEL:
            replies.append(response)
        return response

    coordinator._send_tcp_request = captured
    try:
        return await drive_client(out, frozen, manager=manager, model=model,
            close_session=djinn.close_session_async, torch=torch, capture_replies=replies,
            decode_response=decode_received_response)
    finally:
        coordinator._send_tcp_request = original
        write_json(out / 'stop.request', {'reason': 'client_finished'})


def run(role, out, spec):
    frozen = load_protocol(spec)
    if out.exists():
        raise RuntimeError('fresh capture directory required')
    if role == 'public':
        for port in PORTS.values():
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', port))
    capture_sources(out)
    write_json(out / 'protocol.json', frozen)
    env = dict(os.environ, PYTHONPATH=str(REPO), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false',
        GENIE_CONTROL_PORT=str(PORTS['control']), GENIE_DATA_PORT=str(PORTS['data']))
    # Do not inherit a prior switching experiment's forced-ring profile.
    removed = [k for k in env if k.startswith('DJINN_RING_') or k.startswith('R9AB_')
               or k in {'GENIE_VMU_RING_BUFFER_GB', 'DJINN_ENABLE_RING_TURNOVER'}]
    for key in removed:
        env.pop(key)
    env.update(frozen['worker_environment'])
    write_json(out / 'invocation.json', {'role': role, 'command': sys.argv,
        'worker_environment': frozen['worker_environment'], 'removed_inherited_profile_keys': removed,
        'requires_external_guard': True, 'source_spec': str(spec)})
    child, code = None, 2
    exitrow = {'code': 2}
    try:
        if role == 'native':
            with (out / 'native.log').open('x') as log:
                process = subprocess.run([sys.executable, '-B', __file__, '_native', '--out', str(out)],
                    env=env, stdout=log, stderr=subprocess.STDOUT, timeout=300)
            code = process.returncode
            exitrow['native'] = code
        else:
            with (out / 'worker.log').open('x') as log:
                child = subprocess.Popen([sys.executable, '-B', __file__, '_worker', '--out', str(out)],
                    env=env, stdout=log, stderr=subprocess.STDOUT)
                deadline = time.monotonic() + 180
                while not (out / 'ready.json').exists():
                    if child.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError('worker startup failed')
                    time.sleep(.05)
                with (out / 'client.log').open('x') as client_log:
                    process = subprocess.run([sys.executable, '-B', __file__, '_client', '--out', str(out)],
                        env=dict(env, CUDA_VISIBLE_DEVICES='', GENIE_CONTROL_PORT=str(PORTS['client_control']),
                            GENIE_DATA_PORT=str(PORTS['client_data'])), stdout=client_log,
                        stderr=subprocess.STDOUT, timeout=300)
                exitrow['client'] = process.returncode
                if not (out / 'stop.request').exists():
                    write_json(out / 'stop.request', {'reason': 'client_process_exited'})
                child.wait(timeout=30)
                exitrow['worker'] = child.returncode
                code = 0 if process.returncode == child.returncode == 0 else 2
    except BaseException as exc:
        exitrow.update(error=repr(exc), traceback=traceback.format_exc())
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=10)
        if not finish_boundary(out):
            code = 2
        exitrow['code'] = code
        write_json(out / 'exit.json', exitrow)
        seal(out)
    return code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=['prepare', 'native', 'public', 'dry-run', '_native', '_worker', '_client'])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--spec', type=Path)
    parser.add_argument('--i-have-gpu-approval', action='store_true')
    args = parser.parse_args(argv)
    if args.role == 'dry-run':
        print(json.dumps({'gpu_executed': False, 'qualified': False, 'protocol': protocol(),
                          'public_phases': phases('public'), 'native_phases': phases('native'),
                          'requires_external_guard': True, 'out_created': False}))
        return 0
    if args.role == 'prepare':
        return prepare(args.out)
    if args.role in {'native', 'public'}:
        if not args.i_have_gpu_approval or args.spec is None:
            raise RuntimeError('acquisition requires pinned --spec, explicit GPU approval and external guard')
        return run(args.role, args.out, args.spec)
    if args.role == '_native':
        return native(args.out)
    if args.role == '_worker':
        asyncio.run(worker(args.out))
        return 0
    return asyncio.run(client(args.out))


if __name__ == '__main__':
    raise SystemExit(main())
