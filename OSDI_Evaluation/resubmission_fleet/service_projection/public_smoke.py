"""Ten-call R9-U raw acquisition through the real GPU-free public client.

Run under the R9-T monitor. This script neither implements generation nor
qualifies numerical/performance results; the separate reducer owns that gate.
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import contextmanager
import hashlib
import json
from multiprocessing.connection import Client
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import traceback
import uuid

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'quick_pilot')]
from fleet_common import MODEL, REVISION, REPO, KV_BYTES_PER_TOKEN, digest, identity, seal, verify, write_json
from public_fleet import AUTH, kv_hits, worker as public_worker
from r9s_reference import reference_ready
from monitor import emit_child_event, process_identity, signal_owned

MODE = 'qwen2_last_position_v1'
CALL_LABELS = ('ordinary_v0', 'ordinary_v1', 'optin_v0', 'optin_v1',
               'g1_ordinary', 'g1_optin', 'eos_ordinary', 'eos_optin', 'forward_0', 'forward_1')


class Journal:
    def __init__(self, path):
        self.path = Path(path)

    def emit(self, event, **values):
        stamp = time.monotonic_ns()
        row = dict(values, event=event, monotonic_ns=stamp, t=stamp / 1e9)
        if 'DJINN_MONITOR_ANCHOR_NS' in os.environ:
            row['elapsed_s'] = (stamp - int(os.environ['DJINN_MONITOR_ANCHOR_NS'])) / 1e9
        with self.path.open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())


def save_tensor_tree(path, value):
    import torch
    with Path(path).open('xb') as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())


class DecodedCapture:
    """Observe the actual binary decoder, before coordinator interpretation."""
    def __init__(self, out, journal):
        self.out, self.journal = Path(out), journal
        self.active_label = None
        self.records = []

    @contextmanager
    def installed(self):
        from djinn.core.model_execution_serializer import ModelExecutionSerializer as serializer
        descriptor = serializer.__dict__['deserialize_execute_response']
        original = serializer.deserialize_execute_response

        def observed(data):
            decoded = original(data)
            if self.active_label is None:
                raise RuntimeError('execution response arrived outside an offered call')
            name = f'{self.active_label}-decoded-{len(self.records):02d}.pt'
            # Preserve the entire decoded (result, metrics, status, message)
            # before any coordinator-side success/error handling can discard it.
            save_tensor_tree(self.out / name, decoded)
            record = {'label': self.active_label, 'file': name, 'wire_bytes': len(data),
                      'wire_sha256': hashlib.sha256(data).hexdigest(),
                      'status': decoded[2], 'message': decoded[3],
                      'kv_scan_complete': True, 'kv_hits': kv_hits(decoded)}
            self.records.append(record)
            self.journal.emit('decoded_response_saved', record=record)
            return decoded

        serializer.deserialize_execute_response = staticmethod(observed)
        try:
            yield self
        finally:
            serializer.deserialize_execute_response = descriptor


def generation_hints(sid, *, opted_in, tokens=2, eos=None):
    hints = {'use_generate': True, 'max_new_tokens': tokens, 'do_sample': False,
             'stop_on_eos': eos is not None, 'generation_response': True,
             'session_id': sid, 'execution_phase': 'llm_prefill'}
    if opted_in:
        hints['generation_projection'] = MODE
    if eos is not None:
        hints['eos_token_id'] = eos
    return hints


def generation_boundary(row, expected_tokens):
    generation = row['metrics'].get('generation')
    if not isinstance(generation, dict):
        raise RuntimeError('actual response omitted generation contract')
    generated = generation.get('generated_ids')
    if (not isinstance(generated, list) or len(generated) != expected_tokens or
            any(type(token) is not int for token in generated) or
            generation.get('pending_suffix') != generated[-1:] or
            generation.get('cached_generated_tokens') != expected_tokens - 1):
        raise RuntimeError('actual response has an unusable continuation boundary')
    return generation


def require_placement(observed, sid, length, *, parked=False):
    session = observed.get('sessions', {}).get(sid, {})
    host = observed.get('host_mappings', {})
    if parked:
        valid = (session.get('kv_resident') is False and session.get('is_swapped') is True and
                 session.get('device_bytes') == 0 and session.get('cache_len') is None and
                 host.get(sid) == length * KV_BYTES_PER_TOKEN)
    else:
        valid = (session.get('kv_resident') is True and session.get('is_swapped') is False and
                 session.get('cache_len') == length and session.get('device_bytes') == length * KV_BYTES_PER_TOKEN and
                 sid not in host)
    if not valid:
        raise RuntimeError('observed session placement/boundary mismatch: ' + sid)


async def acquire(io, case, run_id):
    """Fixed public-call sequence; all inputs follow the received contract."""
    prompt, tool = list(case['prompt_ids']), list(case['tool_ids'])
    for arm, opted_in in (('ordinary', False), ('optin', True)):
        sid = f'r9u-{run_id}-{arm}'
        io.active_sessions.add(sid)
        try:
            first = await io.request(arm + '_v0', sid, prompt, prompt,
                generation_hints(sid, opted_in=opted_in), kind='long', arm=arm, visit=0)
            generation = generation_boundary(first, 2)
            length = len(prompt) + generation['cached_generated_tokens']
            require_placement(await io.observe(sid + ':first'), sid, length)
            await io.phase(sid, 'IO_WAIT')
            require_placement(await io.observe(sid + ':parked'), sid, length, parked=True)
            await io.phase(sid, 'COMPUTE')
            require_placement(await io.observe(sid + ':restored'), sid, length)
            sent = generation['pending_suffix'] + tool
            full = prompt + generation['generated_ids'] + tool
            resumed = await io.request(arm + '_v1', sid, sent, full,
                generation_hints(sid, opted_in=opted_in), kind='long', arm=arm, visit=1)
            continuation = generation_boundary(resumed, 2)
            require_placement(await io.observe(sid + ':continued'), sid,
                              len(full) + continuation['cached_generated_tokens'])
        finally:
            await io.close(sid)

    short = prompt[:32]
    eos_id = None
    for kind in ('g1', 'eos'):
        for arm, opted_in in (('ordinary', False), ('optin', True)):
            label = kind + '_' + arm
            sid = f'r9u-{run_id}-{label}'
            io.active_sessions.add(sid)
            try:
                row = await io.request(label, sid, short, short,
                    generation_hints(sid, opted_in=opted_in, tokens=1 if kind == 'g1' else 2,
                                     eos=eos_id if kind == 'eos' else None),
                    kind=kind, arm=arm, visit=0)
                generation = generation_boundary(row, 1)
                if kind == 'g1' and arm == 'ordinary':
                    eos_id = generation['generated_ids'][0]
                if kind == 'eos' and generation.get('stop_reason') != 'eos':
                    raise RuntimeError('forced EOS control did not stop on its observed first token')
                require_placement(await io.observe(sid + ':generated'), sid, len(short))
            finally:
                await io.close(sid)
    # Two fresh ordinary forwards after all opt-in requests. The reducer checks
    # full [1,32,vocab] shape and exact values from their actual saved tensors.
    for index in range(2):
        label = f'forward_{index}'
        sid = f'r9u-{run_id}-{label}'
        io.active_sessions.add(sid)
        try:
            await io.request(label, sid, short, short,
                {'session_id': sid, 'execution_phase': 'llm_prefill'},
                kind='forward', arm='ordinary', visit=0)
            await io.observe(sid + ':forward')
        finally:
            await io.close(sid)


class PublicClient:
    def __init__(self, out, model, manager, conn, decoded):
        self.out, self.model, self.manager, self.conn, self.decoded = Path(out), model, manager, conn, decoded
        self.journal = decoded.journal
        self.active_sessions = set()
        self.report = {'schema': 'r9u-public-smoke/1', 'rows': [], 'observations': {},
                       'phases': [], 'close': {}, 'client_visible_gpus': 0,
                       'client_cuda_initialized': False,
                       'expected_forward_shape': [1, 32, int(model.config.vocab_size)]}

    async def request(self, label, sid, sent, full, hints, **metadata):
        import torch
        if label in {row['label'] for row in self.report['rows']}:
            raise RuntimeError('offered call cannot be retried: ' + label)
        row = dict(metadata, label=label, id=sid, sent_ids=list(sent), full_prompt_ids=list(full),
                   hints=dict(hints), attempted=True, response_received=False, submitted_at=time.monotonic())
        self.report['rows'].append(row)
        self.journal.emit('request_begin', row=row)
        emit_child_event('public_request_begin', label=label, session_id=sid)
        first_decode = len(self.decoded.records)
        self.decoded.active_label = label
        try:
            value, metrics = await asyncio.wait_for(self.manager.execute_model(self.model,
                {'input_ids': torch.tensor([sent], dtype=torch.long)}, hints=hints, return_metrics=True), timeout=180)
            row.update(response_received=True, response_at=time.monotonic(), metrics=metrics)
            generation = metrics.get('generation')
            row.update(generation=generation,
                       generated_ids=generation.get('generated_ids') if isinstance(generation, dict) else None)
            self.journal.emit('request_received', row=row)
            name = label + '-returned.pt'
            save_tensor_tree(self.out / name, value)
            row.update(returned_tensor=name, result_shape=list(getattr(value, 'shape', [])),
                       result_dtype=str(getattr(value, 'dtype', None)),
                       kv_hits=kv_hits(value) + kv_hits(metrics), kv_scan_complete=True)
            row['decoded_responses'] = self.decoded.records[first_decode:]
            self.journal.emit('response_saved', row=row)
            if len(row['decoded_responses']) != 1:
                raise RuntimeError('expected exactly one observed binary response for ' + label)
            if not torch.is_tensor(value) or value.device.type != 'cpu':
                raise RuntimeError('public response must be an actual CPU tensor')
            return row
        except BaseException as exc:
            row['error'] = repr(exc)
            row['decoded_responses'] = self.decoded.records[first_decode:]
            self.journal.emit('request_error', row=row)
            raise
        finally:
            self.decoded.active_label = None
            row['ended_at'] = time.monotonic()
            emit_child_event('public_request_end', label=label, session_id=sid,
                             response_received=row['response_received'], error=row.get('error'))

    async def observe(self, tag):
        begin = time.monotonic()
        self.conn.send({'op': 'stats'})
        if not self.conn.poll(190):
            self.journal.emit('observation_error', tag=tag, error='worker observation timeout')
            raise TimeoutError('worker observation timeout')
        reply = self.conn.recv()
        self.journal.emit('observation', tag=tag, reply=reply, started_at=begin, ended_at=time.monotonic())
        if not reply.get('ok'):
            raise RuntimeError('worker observation failed: ' + repr(reply))
        self.report['observations'][tag] = reply['result']
        return reply['result']

    async def phase(self, sid, phase):
        import djinn
        row = {'id': sid, 'phase': phase, 'started_at': time.monotonic()}
        try:
            row['ack'] = await asyncio.wait_for(djinn.signal_phase_async(phase, session_id=sid), timeout=190)
        except BaseException as exc:
            row['error'] = repr(exc)
            raise
        finally:
            row['ended_at'] = time.monotonic()
            self.report['phases'].append(row)
            self.journal.emit('phase_ack', row=row)
        if row['ack'] is not True:
            raise RuntimeError('public phase refused: ' + phase)

    async def close(self, sid):
        import djinn
        begin = time.monotonic()
        try:
            reply = await asyncio.wait_for(djinn.close_session_async(sid), timeout=190)
        except BaseException as exc:
            self.journal.emit('close_error', id=sid, error=repr(exc))
            raise
        self.journal.emit('close', id=sid, reply=reply, started_at=begin, ended_at=time.monotonic())
        self.report['close'][sid] = reply
        if reply.get('status') != 'success':
            raise RuntimeError('public close refused: ' + sid)
        observed = await self.observe(sid + ':closed')
        if sid in observed['sessions'] or sid in observed['host_mappings']:
            raise RuntimeError('worker still owns closed session: ' + sid)
        self.active_sessions.discard(sid)


async def client(out):
    import torch
    import transformers
    import djinn
    from djinn.core.enhanced_model_manager import get_model_manager
    if torch.cuda.device_count() != 0 or torch.cuda.is_initialized():
        raise RuntimeError('public client must have no visible/initialized GPU')
    inputs = json.loads((out / 'input.json').read_text())
    journal = Journal(out / 'client_events.jsonl')
    initialized = await djinn.init_async(server_address='127.0.0.1:15991', auto_connect=True, intercept_huggingface=True)
    journal.emit('client_initialized', result=initialized)
    if initialized.get('status') != 'success':
        raise RuntimeError('client initialization failed')
    # Ghost interception supports revision but deliberately refuses loader-only
    # local_files_only=True. Offline access is fixed by the outer launcher env.
    model = transformers.AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION)
    decoded = DecodedCapture(out, journal)
    with Client(('127.0.0.1', 15994), authkey=AUTH) as conn, decoded.installed():
        io = PublicClient(out, model, get_model_manager(), conn, decoded)
        io.report.update(run_id=inputs['run_id'], case=inputs['case'], case_sha256=identity(inputs['case']))
        try:
            await io.observe('before')
            emit_child_event('public_cohort_begin')
            await acquire(io, inputs['case'], inputs['run_id'])
            await io.observe('final')
            io.report['acquisition_complete'] = True
            emit_child_event('public_cohort_end')
        except BaseException as exc:
            io.report['failure'] = repr(exc)
            journal.emit('client_failure', error=repr(exc), traceback=traceback.format_exc())
            raise
        finally:
            for sid in sorted(io.active_sessions):
                try:
                    await io.close(sid)
                except BaseException as exc:
                    io.report.setdefault('cleanup_errors', []).append({'id': sid, 'error': repr(exc)})
            write_json(out / 'client_report.json', io.report)
            emit_child_event('worker_shutdown_requested')
            conn.send({'op': 'stop'})
            if not conn.poll(5):
                raise TimeoutError('worker stop acknowledgement timeout')
            reply = conn.recv()
            journal.emit('worker_stop_ack', reply=reply)
            emit_child_event('worker_shutdown_ack', reply=reply)
            if reply.get('ok') is not True:
                raise RuntimeError('worker stop acknowledgement failed')


def preflight_ports():
    for port in (15990, 15991, 15992, 15993, 15994):
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(('127.0.0.1', port))
            except OSError as exc:
                raise RuntimeError(f'public smoke port {port} unavailable: {exc}') from exc


def stop_owned(child, observed, label, journal):
    if child is None or child.poll() is not None:
        return
    for signum in (signal.SIGTERM, signal.SIGKILL):
        journal.emit('owned_cleanup_signal', role=label, identity=observed,
                     signal=signum, result=signal_owned(observed, signum))
        try:
            child.wait(timeout=10)
            return
        except subprocess.TimeoutExpired:
            continue
    raise RuntimeError('owned ' + label + ' did not exit after cleanup')


def driver(out, reference_path):
    if not os.environ.get('DJINN_MONITOR_ANCHOR_NS') or not os.environ.get('DJINN_MONITOR_EVENT_LOG'):
        raise RuntimeError('public smoke driver requires the exclusive R9-T monitor')
    verify(reference_path)
    reference = json.loads((reference_path / 'reference.json').read_text())
    cases = [row for row in reference['fixture']['rows'] if row['id'] == 'r9r-s000']
    if (not reference_ready(reference) or len(cases) != 1 or len(cases[0]['prompt_ids']) != 8192 or
            len(cases[0]['tool_ids']) != 8 or reference['fixture'].get('fixture_role') != 'workload'):
        raise ValueError('smoke requires the qualified original 8K workload case0')
    out.mkdir(parents=True, exist_ok=False)
    journal = Journal(out / 'driver_events.jsonl')
    write_json(out / 'input.json', {'run_id': uuid.uuid4().hex[:12], 'case': cases[0],
        'reference': str(reference_path.resolve()), 'reference_manifest_sha256': digest(reference_path / 'manifest.json'),
        'reference_fixture_sha256': identity(reference['fixture']), 'model': MODEL, 'revision': REVISION})
    write_json(out / 'protocol.json', {'schema': 'r9u-public-smoke-protocol/1', 'offered_calls': list(CALL_LABELS),
        'projection_mode': MODE, 'client_gpu_free': True, 'worker': 'public_fleet.worker',
        'schedule': 'ordinary then opt-in, close before next session; no worker resets or numerical substitutes',
        'scope': 'single diagnostic; return0 is raw acquisition/cleanup, not numerical or performance qualification'})
    env = dict(os.environ, PYTHONPATH=str(REPO), DJINN_SESSION_LEASE_TIMEOUT_SECONDS='7200',
        DJINN_MODEL_REGISTRATION_TIMEOUT_S='1200', DJINN_KV_HOST_POOL_GB='48', DJINN_MAX_SWAPPED_SESSIONS='1000',
        GENIE_CONTROL_PORT='15990', GENIE_DATA_PORT='15991', GENIE_VMU_TEXT_CAP_GB='15')
    children, identities = {}, {}
    failure = None
    try:
        preflight_ports()
        with (out / 'worker.log').open('x') as worker_log, (out / 'client.log').open('x') as client_log:
            worker = subprocess.Popen([sys.executable, '-B', __file__, 'worker', '--out', str(out)],
                env=env, stdout=worker_log, stderr=subprocess.STDOUT)
            children['worker'], identities['worker'] = worker, process_identity(worker.pid)
            if identities['worker'] is None:
                raise RuntimeError('launched worker PID identity unavailable')
            emit_child_event('public_worker_started', worker_pid=worker.pid)
            deadline = time.monotonic() + 120
            while not (out / 'ready.json').exists():
                if worker.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError('public worker startup failed or timed out')
                time.sleep(.1)
            ready = json.loads((out / 'ready.json').read_text())
            if ready['pid'] != worker.pid:
                raise RuntimeError('ready observation is not the launched worker')
            journal.emit('worker_ready', ready=ready)
            run = subprocess.Popen([sys.executable, '-B', __file__, 'client', '--out', str(out)],
                env=dict(env, CUDA_VISIBLE_DEVICES='', GENIE_CONTROL_PORT='15992', GENIE_DATA_PORT='15993'),
                stdout=client_log, stderr=subprocess.STDOUT)
            children['client'], identities['client'] = run, process_identity(run.pid)
            if identities['client'] is None:
                raise RuntimeError('launched client PID identity unavailable')
            run.wait(timeout=420)
            emit_child_event('public_client_exit', client_pid=run.pid, returncode=run.returncode)
            if run.returncode:
                raise RuntimeError('public client failed')
            worker.wait(timeout=90)
            emit_child_event('public_worker_exit', worker_pid=worker.pid, returncode=worker.returncode)
            if run.returncode or worker.returncode:
                raise RuntimeError('public worker or client failed')
    except BaseException as exc:
        failure = repr(exc)
        write_json(out / 'failure.json', {'error': failure, 'traceback': traceback.format_exc()})
    finally:
        cleanup_errors = []
        for label in ('client', 'worker'):
            if label in children:
                try:
                    stop_owned(children[label], identities[label], label, journal)
                except BaseException as exc:
                    cleanup_errors.append({'role': label, 'error': repr(exc)})
        exits = {label: child.poll() for label, child in children.items()}
        write_json(out / 'exit.json', dict(exits, failure=failure, cleanup_errors=cleanup_errors))
        journal.emit('driver_end', returncodes=exits, failure=failure, cleanup_errors=cleanup_errors)
        seal(out)
    return 0 if failure is None and not cleanup_errors and exits == {'worker': 0, 'client': 0} else 2


async def worker_entry(out):
    emit_child_event('public_worker_body_begin')
    try:
        await public_worker(out)
    finally:
        emit_child_event('public_worker_body_end')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=('run', 'worker', 'client'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reference', type=Path)
    args = parser.parse_args()
    if args.role == 'run':
        if args.reference is None:
            parser.error('run requires --reference')
        return driver(args.out.resolve(), args.reference.resolve())
    if args.role == 'worker':
        asyncio.run(worker_entry(args.out.resolve()))
    else:
        asyncio.run(client(args.out.resolve()))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
