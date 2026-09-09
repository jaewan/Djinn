"""R9-2 resident qualification through Djinn's normal registration/execute wire.

The trusted diagnostic socket observes backing and issued blocks; it performs
no model execution. Its only mutation drops a disposable negative-control
checkpoint member. Explicit phase/close calls use the ordinary client API.
This is correctness acquisition, not timing or pressure evidence.
"""
import argparse
import asyncio
from contextlib import ExitStack
import json
from multiprocessing.connection import Client, Listener
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import traceback

from evidence import REPO, digest, seal, snapshot, verify, write_json
sys.path.insert(0, str(REPO))
AUTH = b'r9-local-observation-not-a-security-boundary'
SCHEMA = 'recipient-continuation/1'
UPDATES = ('identity', 'donor_all_channels', 'donor_first_half_channels')


async def worker(out, scope, measure=False, trace_operations=True, registration_dtype=None):
    import torch
    from allocator_observer import AllocatorObserver
    allocator = AllocatorObserver(torch.cuda).install()
    from djinn.server.server import DjinnServer, ServerConfig
    from djinn.server.hybrid_executor import HybridExecutor
    from djinn.server.persistent_state_store import get_persistent_state_store
    from djinn.server.session_manager import get_session_manager
    from djinn.server.gpu_serialization import gpu_execution_guard
    from djinn.server.semantic_idle_detector import get_activity_tracker
    torch.set_num_threads(1)
    stop = threading.Event()
    loop = asyncio.get_running_loop()
    events = []
    original = HybridExecutor.execute_with_lazy_outputs

    async def observed(self, model, inputs, *args, **kwargs):
        event = {'index': len(events), 'owner': kwargs.get('session_id'),
                 'request': inputs.get('_continuation'), 'visits': [], 'batch_visits': [],
                 'dtype': str(next(model.parameters()).dtype),
                 'attention': model.config._attn_implementation,
                 'revision': getattr(model.config, '_commit_hash', None),
                 'streaming': getattr(model, '_djinn_ring_streaming', None) is not None}
        event['text_capacity_bytes'] = self.vmu.text_segment.capacity
        if not measure:
            event['data_capacity_bytes'] = self.vmu.data_segment.capacity
            event['stack_capacity_bytes'] = self.vmu.stack_segment.capacity
        kind = model.config.model_type
        blocks = model.transformer.h if kind == 'gpt2' else model.model.decoder.layers if kind == 'opt' else model.model.layers
        ring = getattr(model, '_djinn_ring_streaming', None)
        start_bytes = ring.streamer.stats['total_bytes_prefetched'] if ring and ring.streaming_active else 0
        copy_events = []
        events.append(event)
        with ExitStack() as hooks:
            if trace_operations:
                for i, block in enumerate(blocks):
                    hooks.callback(block.register_forward_pre_hook(lambda _m, _a, i=i: event['visits'].append(i)).remove)
                    if kind == 'gpt2':
                        hooks.callback(block.attn.c_attn.register_forward_pre_hook(
                            lambda _m, args, i=i: event['batch_visits'].append([i, args[0].shape[0]])).remove)
            if ring is not None and ring.streaming_active:
                reg = ring.ring_buffer.registrations[ring.model_id]
                event['ring_blocks'] = [{'index': b.block_idx, 'name': b.block_name, 'bytes': b.total_bytes, 'resident': b.is_resident} for b in reg.blocks]
                event['ring_capacity_bytes'] = ring.ring_buffer.capacity_bytes
                event['ring_slots'] = len(reg.streaming_slots)
                event['ring_layout'] = dict(reg.streaming_layout)
                if not measure:
                    event['streaming_slot_offsets'] = [s.offset for s in reg.streaming_slots]
                event['ring_visits'] = []
                event['copies'] = []
                modules = dict(model.named_modules())
                for block in reg.blocks:
                    hooks.callback(modules[block.block_name].register_forward_pre_hook(
                        lambda _m, _a, i=block.block_idx: event['ring_visits'].append(i)).remove)
                original_copy = torch.Tensor.copy_
                source_map = {b.host_buffer.data_ptr(): b.block_idx for b in reg.blocks if b.host_buffer is not None}
                target_storage = ring.ring_buffer.buffer.untyped_storage().data_ptr()
                def observed_copy(target, source, *a, **kw):
                    relevant = (torch.is_tensor(source) and source.device.type == 'cpu' and target.device.type == 'cuda'
                        and target.untyped_storage().data_ptr() == target_storage)
                    result = original_copy(target, source, *a, **kw)
                    if relevant:
                        index = source_map.get(source.data_ptr())
                        if index is None: raise RuntimeError('unknown source copied into ring')
                        completion = torch.cuda.Event()
                        completion.record(torch.cuda.current_stream())
                        copy_events.append(completion)
                        event['copies'].append({'block': index, 'bytes': source.numel() * source.element_size()})
                    return result
                if not measure:
                    torch.Tensor.copy_ = observed_copy
                    hooks.callback(setattr, torch.Tensor, 'copy_', original_copy)
            try:
                result = await original(self, model, inputs, *args, **kwargs)
                event['success'] = True
                return result
            except BaseException as exc:
                event.update(success=False, error=repr(exc))
                raise
            finally:
                if copy_events:
                    torch.cuda.synchronize()
                    event['copy_completions'] = [e.query() for e in copy_events]
                event['cuda_allocated_end'] = torch.cuda.memory_allocated()
                event['cuda_reserved_end'] = torch.cuda.memory_reserved()
                event['cuda_peak_allocated'] = torch.cuda.max_memory_allocated()
                event['weight_bytes'] = (ring.streamer.stats['total_bytes_prefetched'] - start_bytes if ring and ring.streaming_active else 0)
                if not measure and ring is not None and ring.streaming_active:
                    from resident_view_observation import resident_views
                    event['resident_views'] = resident_views(model, ring.ring_buffer.buffer,
                        ring.ring_buffer.registrations[ring.model_id])
                if not measure: write_json(out / 'worker_events' / f'{event["index"]:04d}.json', event)

    HybridExecutor.execute_with_lazy_outputs = observed
    srv = DjinnServer(ServerConfig(node_id='r9-resident', control_port=15990, data_port=15991,
                                   registration_attention_implementation='eager', registration_dtype=registration_dtype))
    await srv.start()
    # Explicit controlled-lifetime experiment. No expiry qualification: the
    # configured finite lease exceeds the entire launcher deadline; automatic
    # idle detection is disabled while explicit phase calls remain operational.
    tracker = get_activity_tracker()
    tracker.stop()
    tracker.enabled = False
    manager = get_session_manager()
    store = get_persistent_state_store()
    (out / 'worker_events').mkdir()
    (out / 'worker_state').mkdir()
    observation_index = 0
    async def resource_samples():
        with (out / 'resources.jsonl').open('x') as log:
            while not stop.is_set():
                fields = {}
                for line in Path('/proc/self/status').read_text().splitlines():
                    key, _, value = line.partition(':')
                    if key in {'VmRSS', 'VmHWM', 'RssAnon', 'RssFile'}: fields[key + '_bytes'] = int(value.split()[0]) * 1024
                fields.update(monotonic_ns=time.monotonic_ns(), cuda_allocated=torch.cuda.memory_allocated(),
                              cuda_reserved=torch.cuda.memory_reserved())
                log.write(json.dumps(fields) + '\n'); log.flush()
                await asyncio.sleep(.25)
    sample_task = asyncio.create_task(resource_samples())

    async def observe(command):
        nonlocal observation_index
        if command['op'] == 'stop':
            stop.set()
            return {'stopped': True}
        async with gpu_execution_guard(phase='r9_observation'):
            owner = command['owner']
            service = getattr(store, '_continuation_executor', None)
            if command['op'] == 'drop_backing':
                record = service._records[command['handle']['id']]
                if record.owner != owner or not owner.startswith('control-'):
                    raise ValueError('fault injection requires disposable owned control')
                key = next(iter(record.versions))
                return {'removed': store.release(state_id=key, session_id=owner), 'member': key}
            if command['op'] == 'measurements':
                process = {}
                for line in Path('/proc/self/status').read_text().splitlines():
                    key, _, value = line.partition(':')
                    if key in {'VmRSS', 'VmHWM', 'RssAnon', 'RssFile'}: process[key] = int(value.split()[0]) * 1024
                return {'events': events, 'cuda_allocated': torch.cuda.memory_allocated(),
                        'cuda_reserved': torch.cuda.memory_reserved(), 'cuda_peak_allocated': torch.cuda.max_memory_allocated(),
                        'cuda_peak_reserved': torch.cuda.max_memory_reserved(), **allocator.snapshot(), **process}
            if command['op'] != 'stats':
                raise ValueError('unknown observation')
            torch.cuda.synchronize()
            row = {'owner': owner, 'cuda_allocated': torch.cuda.memory_allocated(), 'entries': {}, 'records': {},
                   'last_execution': events[-1] if events else None, 'session_present': owner in manager.sessions}
            with manager.lock:
                lease = manager.sessions.get(owner)
                row['lease'] = None if lease is None else {'state': lease.state.value, 'refs': len(lease.refs),
                    'reference_count': dict(lease.reference_count), 'cleanup_in_progress': lease.cleanup_in_progress}
            with manager.vmu.lock:
                row['arena_present'] = owner in manager.vmu.data_segment.sessions
            values = {}
            with store._lock:
                entries = [e for e in store._entries.values() if e.session_id == owner]
            for entry in entries:
                with entry.lock:
                    row['entries'][entry.state_id] = {'version': entry.version, 'owner': entry.session_id,
                        'device_bytes': 0 if entry.device_tensor is None else entry.device_tensor.numel() * entry.device_tensor.element_size(),
                        'host_bytes': 0 if entry.host_tensor is None else entry.host_tensor.numel() * entry.host_tensor.element_size(),
                        'borrows': entry.active_borrows}
                    tensor = entry.device_tensor if entry.device_tensor is not None else entry.host_tensor
                    values[entry.state_id] = tensor.detach().to('cpu', copy=True)
            if service is not None:
                with service._lock:
                    row['records'] = {key: {'versions': dict(r.versions), 'cut': r.cut, 'role': r.role,
                                            'hidden_member': r.tree['hidden'].state_id if 'hidden' in r.tree else None,
                                            'head_checkpoints': {i: member.state_id for i, member in r.tree.get('checkpoints', {}).items()},
                                            'head_donors': {i: member.state_id for i, member in r.tree.get('donors', {}).items()},
                                            'context_layers': list(r.tree['context']),
                                            'fingerprint': r.fingerprint, 'tensor_bytes': r.tensor_bytes}
                                      for key, r in service._records.items() if r.owner == owner}
            row['tensors'] = f'worker_state/{observation_index:04d}.pt'
            torch.save(values, out / row['tensors'])
            write_json(out / 'worker_state' / f'{observation_index:04d}.json', row)
            observation_index += 1
            return row

    def diagnostic():
        with Listener(('127.0.0.1', 15994), authkey=AUTH) as listener:
            write_json(out / 'ready.json', {'pid': os.getpid(), 'lease_timeout_s': manager.heartbeat_timeout_secs,
                       'automatic_idle_detection': tracker.enabled, 'attention': 'eager', 'dtype': registration_dtype or 'float16',
                       'device': torch.cuda.get_device_name(), 'ports': [15990, 15991, 15994],
                       'vmu_budget_stats': manager.vmu.get_stats()})
            with listener.accept() as conn:
                while not stop.is_set():
                    try: command = conn.recv()
                    except EOFError: stop.set(); break
                    try:
                        result = asyncio.run_coroutine_threadsafe(observe(command), loop).result(timeout=60)
                        conn.send({'ok': True, 'result': result})
                    except Exception as exc:
                        conn.send({'ok': False, 'error': repr(exc)})
    thread = threading.Thread(target=diagnostic, daemon=True)
    thread.start()
    try:
        while not stop.is_set():
            await asyncio.sleep(.05)
    finally:
        # Teardown is outside every measured client endpoint. Preserve stacks
        # if it stalls; a parent timeout without stacks cannot identify cause.
        import faulthandler
        import sys
        async def trace_shutdown():
            await asyncio.sleep(10)
            for task in asyncio.all_tasks():
                print('R9 teardown task:', task, file=sys.stderr, flush=True)
                coroutine = task.get_coro()
                while coroutine is not None:
                    frame = getattr(coroutine, 'cr_frame', None)
                    if frame is not None:
                        print(frame.f_code.co_filename, frame.f_code.co_name, frame.f_lineno, file=sys.stderr, flush=True)
                    coroutine = getattr(coroutine, 'cr_await', None)
        watchdog = asyncio.create_task(trace_shutdown())
        faulthandler.dump_traceback_later(15, repeat=True)
        try:
            print('R9 teardown: sampler', file=sys.stderr, flush=True)
            await sample_task
            print('R9 teardown: server', file=sys.stderr, flush=True)
            await srv.stop()
            print('R9 teardown: server returned', file=sys.stderr, flush=True)
        finally:
            watchdog.cancel()
            await asyncio.gather(watchdog, return_exceptions=True)
            faulthandler.cancel_dump_traceback_later()
            HybridExecutor.execute_with_lazy_outputs = original
            allocator.close()


async def client(scope, reference, out):
    import torch
    import transformers
    import djinn
    from djinn.core.enhanced_model_manager import get_model_manager
    assert torch.cuda.device_count() == 0 and not torch.cuda.is_initialized()
    initialized = await djinn.init_async(server_address='127.0.0.1:15991', auto_connect=True, intercept_huggingface=True)
    if initialized.get('status') != 'success':
        raise RuntimeError('Djinn client initialization failed: ' + repr(initialized))
    protocol = json.loads((scope / 'protocol.json').read_text())
    identity = protocol['model']; architecture = identity.get('architecture', 'gpt2')
    model = transformers.AutoModelForCausalLM.from_pretrained(identity['name'], revision=identity['revision'])
    mgr = get_model_manager()
    cases = json.loads((scope / 'cases.json').read_text())
    protocol = json.loads((scope / 'protocol.json').read_text())
    report = {'rows': [], 'controls': [], 'completed': False, 'client_visible_gpus': 0, 'client_cuda_initialized': False}
    conn = Client(('127.0.0.1', 15994), authkey=AUTH)
    def observe(owner, op='stats', **kwargs):
        conn.send(dict(op=op, owner=owner, **kwargs)); response = conn.recv()
        if not response['ok']: raise RuntimeError(response['error'])
        return response['result']
    async def execute(owner, ids=None, **request):
        inputs = {}
        if ids is not None:
            value = torch.tensor([ids])
            inputs = {'input_ids': value, 'attention_mask': torch.ones_like(value),
                      'position_ids': torch.arange(value.shape[1]).unsqueeze(0)}
            if architecture == 'opt': inputs.pop('position_ids')
        result, metrics = await mgr.execute_model(model, inputs, hints={'session_id': owner,
            'execution_phase': 'generic', 'continuation': {'schema': SCHEMA, **request}}, return_metrics=True)
        if not torch.is_tensor(result): raise TypeError('expected full-logit tensor response')
        # Entire decoded response is retained: logits + complete free-form JSON
        # metadata, not an abridged report searched for absent KV key names.
        return result.cpu(), metrics
    try:
        for case in cases:
            for cut in protocol['cuts_zero_based']:
                owner = f'A-{case["id"]}-{cut}'
                B = f'B-{case["id"]}-{cut}'
                row = {'case_id': case['id'], 'cut': cut, 'metrics': {}, 'observations': {}}
                values = {}
                for name, ids, role in [('donor', case['clean_ids'], 'donor'), ('capture', case['corrupt_ids'], 'recipient')]:
                    values[name], row['metrics'][name] = await execute(owner, ids, op='capture', cut=cut, role=role)
                    row['observations'][name] = observe(owner)
                recipient = row['metrics']['capture']['continuation']['handle']
                donor = row['metrics']['donor']['continuation']['handle']
                row['phase_ack'] = await djinn.signal_phase_async('IO_WAIT', session_id=owner)
                row['observations']['parked'] = observe(owner)
                values['B'], row['metrics']['B'] = await execute(B, case['clean_ids'], op='forward')
                row['observations']['B'] = observe(owner)
                for update in UPDATES:
                    row['observations']['before_' + update] = observe(owner)
                    row.setdefault('compute_ack', []).append(await djinn.signal_phase_async('COMPUTE', session_id=owner))
                    values[update], row['metrics'][update] = await execute(owner, op='resume', handle=recipient, update=update,
                                                        **({'donor': donor} if update != 'identity' else {}))
                    row['observations'][update] = observe(owner)
                    await djinn.signal_phase_async('IO_WAIT', session_id=owner)
                row['close'] = {owner: await djinn.close_session_async(owner), B: await djinn.close_session_async(B)}
                row['observations']['closed'] = observe(owner)
                row['observations']['B_closed'] = observe(B)
                row['tensors'] = f'public_{case["id"]:02d}_{cut:02d}.pt'
                torch.save(values, out / row['tensors'])
                report['rows'].append(row)
                with (out / 'events.jsonl').open('a') as log:
                    log.write(json.dumps(row) + '\n')
                print(json.dumps({'case': case['id'], 'cut': cut, 'acquired': True}), flush=True)
        # Dedicated public-wire failures: no replacing execution by the observer.
        ids, cut = cases[0]['corrupt_ids'], protocol['cuts_zero_based'][0]
        _, meta = await execute('control-owner', ids, op='capture', cut=cut, role='recipient')
        handle = meta['continuation']['handle']
        for name, owner in [('foreign', 'control-foreign'), ('missing_backing', 'control-owner'), ('closed', 'control-owner')]:
            control = {'name': name}
            if name == 'missing_backing':
                control['fault'] = observe('control-owner', op='drop_backing', handle=handle)
            if name == 'closed':
                control['close'] = await djinn.close_session_async('control-owner')
            try:
                await execute(owner, op='resume', handle=handle, update='identity')
                control['error'] = None
            except Exception as exc:
                control['error'] = str(exc)
            control['observed'] = observe(owner)
            report['controls'].append(control)
        for owner in ('control-owner', 'control-foreign'):
            await djinn.close_session_async(owner)
        # Close A twice while B owns a separate reusable checkpoint in the SAME
        # model. This is a correctness control, not additional application work.
        _, first = await execute('isolation-A', ids, op='capture', cut=cut, role='recipient')
        _, second = await execute('isolation-B', ids, op='capture', cut=cut, role='recipient')
        isolation = {'B_before': observe('isolation-B'), 'closes': []}
        for _ in range(2):
            isolation['closes'].append(await djinn.close_session_async('isolation-A'))
        isolation['A_after'] = observe('isolation-A')
        z, isolation['metrics'] = await execute('isolation-B', op='resume', handle=second['continuation']['handle'], update='identity')
        torch.save(z, out / 'isolation_output.pt')
        isolation['B_after'] = observe('isolation-B')
        isolation['B_close'] = await djinn.close_session_async('isolation-B')
        isolation['B_closed'] = observe('isolation-B')
        report['isolation'] = isolation
        report['completed'] = True
    except BaseException as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc())
    finally:
        report['client_cuda_initialized'] = torch.cuda.is_initialized()
        write_json(out / 'result.json', report)
        observe('none', op='stop')
        conn.close()
    return 0 if report['completed'] else 2


def reduce_public(out, reference, scope, *, report=None, load_tensor=None):
    import torch
    report = json.loads((out / 'result.json').read_text()) if report is None else report
    cases = json.loads((scope / 'cases.json').read_text())
    protocol = json.loads((scope / 'protocol.json').read_text())
    cuts = protocol['cuts_zero_based']; architecture = protocol['model'].get('architecture', 'gpt2')
    layers = protocol.get('layers', 12)
    rows = []
    def load(path):
        return (torch.load(path, map_location='cpu', weights_only=True) if load_tensor is None else load_tensor(path))
    def equal(a, b):
        return torch.is_tensor(a) and a.shape == b.shape and a.dtype == b.dtype and bool(torch.isfinite(a).all()) and torch.equal(a, b)
    def closed(observation):
        # SessionManager deliberately retains CLEANED epoch tombstones. The
        # obligation is no live lease, references, arena, checkpoint or backing;
        # deleting the fence to make an absence assertion green would be wrong.
        lease = observation['lease']
        return (not observation['entries'] and not observation['records'] and not observation['arena_present']
                and (lease is None or (lease['state'] == 'cleaned' and not lease['refs']
                     and not lease['reference_count'] and not lease['cleanup_in_progress'])))
    for row in report['rows']:
        actual = load(out / row['tensors'])
        expected = load(reference / f'{architecture}_{row["case_id"]:02d}_{row["cut"]:02d}.pt')
        obs = row['observations']; checks = {}
        original = load(out / obs['capture']['tensors'])
        records = obs['capture']['records']
        recipient = records[row['metrics']['capture']['continuation']['handle']['id']]
        donor = records[row['metrics']['donor']['continuation']['handle']['id']]
        checks['recipient_snapshot'] = (recipient['role'] == 'recipient' and recipient['cut'] == row['cut']
            and recipient['context_layers'] == list(range(row['cut'] + 1, layers))
            and equal(original[recipient['hidden_member']], expected['native_hidden']))
        checks['donor_snapshot'] = donor['role'] == 'donor' and equal(original[donor['hidden_member']], expected['donor'])
        entries = obs['capture']['entries']
        checks['backing_coverage'] = (bool(original) and len(records) == 2 and set(original) == set(entries)
            and set(original) == set(recipient['versions']) | set(donor['versions'])
            and all(original[key].numel() * original[key].element_size() == entries[key]['device_bytes'] for key in original))
        for name in ('donor', 'capture', 'B') + UPDATES:
            target = expected['reference'][name] if name in UPDATES else expected['native_initial' if name == 'capture' else 'native_B']
            checks['output_' + name] = equal(actual[name], target)
            event = obs[name]['last_execution']
            checks['visits_' + name] = event['success'] and event['visits'] == list(range(row['cut'] + 1, layers) if name in UPDATES else range(layers))
            checks['configuration_' + name] = event['dtype'] == 'torch.float16' and event['attention'] == 'eager' and event['streaming'] == protocol.get('force_streaming', False)
            checks['revision_' + name] = event['revision'] == protocol['model']['revision']
            checks['contract_' + name] = row['metrics'][name]['continuation']['schema'] == SCHEMA
            descriptor = row['metrics'][name]['continuation']
            op = descriptor['op']
            allowed = {'schema', 'op'}
            if op == 'capture': allowed |= {'handle', 'role', 'cut', 'tensor_bytes', 'members', 'use_cache', 'immutable'}
            if op == 'resume': allowed |= {'handle', 'cut', 'update', 'immutable'}
            allowed |= set(descriptor) & {'execution_region', 'lifecycle'}
            checks['descriptor_payload_' + name] = (op == ('resume' if name in UPDATES else 'forward' if name == 'B' else 'capture')
                                                       and set(descriptor) == allowed)
            if protocol.get('force_streaming'):
                # Independent native trace stored in the large reference, or
                # the frozen named GPT-2 schedule (not producer region metadata).
                if 'native_weight_visits' in expected:
                    full_order = expected['native_weight_visits']
                else:
                    full_order = ['transformer.wte', 'transformer.wpe'] + [f'transformer.h.{i}.{leaf}' for i in range(layers)
                        for leaf in ('ln_1', 'attn.c_attn', 'attn.c_proj', 'ln_2', 'mlp.c_fc', 'mlp.c_proj')] + ['transformer.ln_f', 'lm_head']
                prefix = ('transformer.h.' if architecture == 'gpt2' else 'model.decoder.layers.') + str(row['cut'])
                last = max(i for i, n in enumerate(full_order) if n == prefix or n.startswith(prefix + '.'))
                wanted = full_order[last + 1:] if name in UPDATES else full_order
                by_name = {b['name']: b for b in event['ring_blocks']}
                expected_ids = [by_name[n]['index'] for n in wanted]
                expected_copies = [{'block': by_name[n]['index'], 'bytes': by_name[n]['bytes']} for n in wanted if not by_name[n]['resident']]
                checks['weight_visits_' + name] = event['ring_visits'] == expected_ids
                checks['weight_copies_' + name] = event['copies'] == expected_copies and bool(event['copies'])
                checks['weight_complete_' + name] = len(event['copy_completions']) == len(event['copies']) and all(event['copy_completions'])
                checks['region_' + name] = descriptor['execution_region']['modules'] == wanted
        for name in ('parked', 'B') + UPDATES:
            retained = load(out / obs[name]['tensors'])
            checks['immutable_' + name] = set(original) == set(retained) and all(equal(retained[k], original[k]) for k in original)
        entries = obs['parked']['entries']
        checks['parked'] = (len(obs['parked']['records']) == 2 and entries and
            sum(e['host_bytes'] for e in entries.values()) > 0 and all(e['device_bytes'] == 0 for e in entries.values()))
        checks['physical_release'] = obs['capture']['cuda_allocated'] > obs['parked']['cuda_allocated']
        for name in ('closed', 'B_closed'):
            checks[name] = closed(obs[name])
        checks['close_ack'] = len(row['close']) == 2 and all(c.get('status') == 'success' for c in row['close'].values())
        checks['phase_acks'] = row['phase_ack'] is True and len(row['compute_ack']) == len(UPDATES) and all(v is True for v in row['compute_ack'])
        rows.append({'case_id': row['case_id'], 'cut': row['cut'], 'checks': checks, 'passed': all(checks.values())})
    controls = report['controls']
    isolation = report.get('isolation', {})
    isolated = False
    if isolation:
        before = load(out / isolation['B_before']['tensors'])
        after = load(out / isolation['B_after']['tensors'])
        target = load(reference / f'{architecture}_{cases[0]["id"]:02d}_{cuts[0]:02d}.pt')['native_initial']
        isolated = (len(isolation['closes']) == 2 and all(c.get('status') == 'success' for c in isolation['closes'])
                    and closed(isolation['A_after']) and closed(isolation['B_closed']) and bool(before)
                    and set(before) == set(after) and all(equal(after[k], before[k]) for k in before)
                    and equal(load(out / 'isolation_output.pt'), target))
    checks = {'complete_cases': [(r['case_id'], r['cut']) for r in rows] == [(c['id'], k) for c in cases for k in cuts],
              'all_rows': bool(rows) and all(r['passed'] for r in rows),
              'gpu_free_client': report['client_visible_gpus'] == 0 and not report['client_cuda_initialized'],
              'close_isolation': isolated,
              'controls': [c['name'] for c in controls] == ['foreign', 'missing_backing', 'closed'] and all(
                  c['error'] and {'foreign': 'CONTINUATION_REFUSED: foreign checkpoint',
                                 'missing_backing': 'not found', 'closed': 'CONTINUATION_REFUSED: missing/released checkpoint'}[c['name']] in c['error']
                  and not c['observed']['last_execution']['success'] and c['observed']['last_execution']['visits'] == [] for c in controls)}
    return {'schema': 'r9-2-public-reduction/1', 'rows': rows, 'checks': checks,
            'qualified': report['completed'] and all(checks.values()), 'performance_comparison': False}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('role', choices=['run', 'worker', 'client'])
    ap.add_argument('--scope', type=Path, required=True)
    ap.add_argument('--reference', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.role == 'worker': return asyncio.run(worker(a.out, a.scope))
    if a.role == 'client': return asyncio.run(client(a.scope, a.reference, a.out))
    verify(a.scope); verify(a.reference)
    for port in [15990, 15991, 15992, 15993, 15994]:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(('127.0.0.1', port))
    out = snapshot(a.out)
    write_json(out / 'reference_identity.json', {'scope': str(a.scope), 'scope_sha256': digest(a.scope / 'manifest.json'),
               'reference': str(a.reference), 'reference_sha256': digest(a.reference / 'manifest.json')})
    common = ['--scope', str(a.scope), '--reference', str(a.reference), '--out', str(out)]
    env = dict(os.environ, PYTHONPATH=str(REPO), GENIE_CONTROL_PORT='15990', GENIE_DATA_PORT='15991',
               DJINN_SESSION_LEASE_TIMEOUT_SECONDS='7200', DJINN_SESSION_LEASE_MONITOR_INTERVAL_SECONDS='5',
               DJINN_MODEL_REGISTRATION_TIMEOUT_S='1200')
    protocol = json.loads((a.scope / 'protocol.json').read_text())
    env.update(protocol.get('worker_environment', {}))
    code = 2
    with (out / 'worker.log').open('x') as log:
        child = subprocess.Popen([sys.executable, __file__, 'worker'] + common, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 180
            while not (out / 'ready.json').exists():
                if child.poll() is not None or time.monotonic() > deadline: raise RuntimeError('worker startup failed')
                time.sleep(.1)
            with (out / 'client.log').open('x') as client_log:
                run = subprocess.run([sys.executable, __file__, 'client'] + common,
                    env=dict(env, CUDA_VISIBLE_DEVICES='', GENIE_CONTROL_PORT='15992', GENIE_DATA_PORT='15993'),
                    stdout=client_log, stderr=subprocess.STDOUT, timeout=900)
            child.wait(timeout=60)
            if run.returncode == 0 and child.returncode == 0:
                reduction = reduce_public(out, a.reference, a.scope)
                write_json(out / 'reduction.json', reduction)
                code = 0 if reduction['qualified'] else 2
            write_json(out / 'exit.json', {'client': run.returncode, 'worker': child.returncode, 'returncode': code})
        except BaseException as exc:
            write_json(out / 'run_failure.json', {'error': repr(exc), 'traceback': traceback.format_exc()})
            raise
        finally:
            if child.poll() is None:
                child.terminate()
                try: child.wait(timeout=10)
                except subprocess.TimeoutExpired: child.kill(); child.wait()
            seal(out)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
