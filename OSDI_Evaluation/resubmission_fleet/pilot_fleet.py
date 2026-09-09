"""Finite-cohort R3 acquisition; qualified workers, no timed cache resets.

Djinn uses its public batch-1 API; the incumbent receives each entire ready
round and may batch it. Observation barriers are explicit and included in the
reported cohort wall time. This is not an open-loop service or customer SLO.
"""
import argparse
import asyncio
import json
from multiprocessing.connection import Client
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback

from fleet_common import (G, MODEL, REVISION, REPO, boundary, capture, digest, identity,
                          reduce_pilot, seal, select_reference, verify, write_json)
from public_fleet import AUTH as DJINN_AUTH, kv_hits
from incumbent_fleet import AUTH as INC_AUTH, PYTHON as INC_PYTHON

WARM_IDS = [23, 42, 87, 99] * 8  # Does not seed any fixture's cached prefix.


class ClientJournal:
    """Persist observations before later operations can fail; I/O is charged."""
    def __init__(self, out):
        self.path = out / 'client_events.jsonl'

    def emit(self, event, **value):
        with self.path.open('a') as stream:
            stream.write(json.dumps({'event': event, 't': time.monotonic(), **value}, allow_nan=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())


def recover_client_report(out):
    """Recover delivered work from an interrupted, explicitly invalid capture.

    A partial final line is retained as an evidence error. Receipt and lifecycle
    records are separate so a failed phase cannot replace a delivered output.
    """
    report = {'rows': [], 'close': {}, 'observations': {}, 'journal_errors': []}
    rows = {}
    received = set()
    with (out / 'client_events.jsonl').open() as stream:
        for number, line in enumerate(stream, 1):
            try:
                event = json.loads(line)
            except (ValueError, TypeError) as exc:
                report['journal_errors'].append(f'line {number}: {exc}')
                continue
            kind = event.get('event')
            if kind == 'header':
                report.update(event['report'])
            elif kind in ('request_result', 'request_batch', 'visit_end'):
                for row in event['rows'] if kind == 'request_batch' else [event['row']]:
                    if row['id'] == 'r9r-warm':
                        continue
                    key = (row['id'], row['visit'])
                    if kind != 'visit_end':
                        if key in received:
                            report['journal_errors'].append(f'duplicate receipt: {key}')
                            continue
                        received.add(key)
                    previous = rows.setdefault(key, {})
                    row = dict(row)
                    if kind == 'visit_end' and key in received:
                        for field in ('generated_ids', 'full_prompt_ids', 'response_received', 'generation_error'):
                            if field in previous and row.get(field) != previous[field]:
                                report['journal_errors'].append(f'changed receipt {key}: {field}')
                                row.pop(field, None)
                    previous.update(row)
            elif kind == 'close':
                if event['id'] != 'r9r-warm':
                    report['close'][event['id']] = event['result']
            elif kind == 'tensor_saved':
                if event['id'] != 'r9r-warm':
                    rows.setdefault((event['id'], event['visit']), {})['returned_tensor'] = event['name']
                    report.setdefault('returned_tensors', []).append(event['name'])
            elif kind == 'observation':
                report['observations'][event['tag']] = event['result']
            elif kind == 'round':
                report.setdefault('round_timings', []).append(event['timing'])
            elif kind in ('cohort_start', 'cohort_end'):
                report.update(event['timing'])
            elif kind == 'shutdown':
                report['shutdown_ack'] = event['ack']
            elif kind == 'failure':
                report['failure'] = event['error']
    report['rows'] = list(rows.values())
    report['recovered_from_journal'] = True
    return report


async def djinn_client(out, reference, arm):
    import torch
    import transformers
    import djinn
    from djinn.core.enhanced_model_manager import get_model_manager
    assert torch.cuda.device_count() == 0 and not torch.cuda.is_initialized()
    fx = reference['fixture']
    report = {'arm': arm, 'fixture_sha256': identity(fx), 'rows': [], 'close': {}, 'observations': {},
              'client_visible_gpus': 0, 'client_cuda_initialized': False, 'returned_tensors': []}
    journal = ClientJournal(out)
    journal.emit('header', report={k: v for k, v in report.items() if k not in ('rows', 'close', 'observations')})
    result = await djinn.init_async(server_address='127.0.0.1:15991', auto_connect=True, intercept_huggingface=True)
    if result.get('status') != 'success':
        raise RuntimeError('Djinn client init failed')
    model = transformers.AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION)
    manager = get_model_manager()
    with Client(('127.0.0.1', 15994), authkey=DJINN_AUTH) as conn:
        def observe(tag, op='stats'):
            begin = time.monotonic()
            conn.send({'op': op})
            if not conn.poll(190 if op != 'stop' else 5):
                raise TimeoutError('worker observation response timed out')
            reply = conn.recv()
            if not reply.get('ok'):
                raise RuntimeError('worker observation failed: ' + repr(reply))
            if op != 'stop':
                report['observations'][tag] = reply['result']
                report.setdefault('observation_ms', {})[tag] = (time.monotonic() - begin) * 1000
                journal.emit('observation', tag=tag, result=reply['result'])

        async def close(sid, row=None):
            begin = time.monotonic()
            try:
                result = await djinn.close_session_async(sid)
            except Exception as exc:
                result = {'status': 'error', 'error': repr(exc)}
            end = time.monotonic()
            if row is not None:
                row.update(close_started_at=begin, close_ended_at=end)
                if result.get('status') != 'success':
                    row.setdefault('lifecycle_errors', {})['close'] = repr(result)
            journal.emit('close', id=sid, result=result, started_at=begin, ended_at=end)
            return result

        async def visit(sid, number, sent, full):
            row = {'id': sid, 'visit': number, 'sent_ids': list(sent), 'full_prompt_ids': list(full),
                   'attempted': True, 'response_received': False}
            begin = time.monotonic()
            value = None
            try:
                value, metrics = await manager.execute_model(model, {'input_ids': torch.tensor([sent], dtype=torch.long)},
                    hints={'use_generate': True, 'max_new_tokens': G, 'do_sample': False, 'stop_on_eos': False,
                           'generation_response': True, 'session_id': sid, 'execution_phase': 'llm_prefill'}, return_metrics=True)
                row['response_at'] = time.monotonic()
                row['response_received'] = True
                row.update(generated_ids=metrics.get('generation', {}).get('generated_ids'),
                           generation=metrics.get('generation'), kv_scan_complete=True,
                           kv_hits=kv_hits(value) + kv_hits(metrics))
            except Exception as exc:
                row.setdefault('response_at', time.monotonic())
                row['generation_error'] = row['error'] = repr(exc)
            row['submitted_at'] = begin
            row['request_ms'] = (row['response_at'] - begin) * 1000
            # Persist the received token response before tensor I/O or phases.
            journal.emit('request_result', row=row)
            if torch.is_tensor(value):
                name = f'{sid}-v{number}-returned.pt'
                try:
                    with (out / name).open('xb') as stream:
                        torch.save(value.detach().cpu(), stream)
                        stream.flush()
                        os.fsync(stream.fileno())
                    row['returned_tensor'] = name
                    report['returned_tensors'].append(name)
                    journal.emit('tensor_saved', id=sid, visit=number, name=name)
                except Exception as exc:
                    row['evidence_error'] = repr(exc)
            return row

        try:
            warm_start = time.monotonic()
            report['warmup'] = await visit('r9r-warm', 0, WARM_IDS, WARM_IDS)
            report['warmup_close'] = await close('r9r-warm')
            report['registration_and_warmup_s'] = time.monotonic() - warm_start
            if report['warmup'].get('error') or report['warmup'].get('evidence_error') or report['warmup_close'].get('status') != 'success':
                raise RuntimeError('warmup did not qualify')
            observe('before_cohort')
            start = time.monotonic()
            report['cohort_started'] = start
            journal.emit('cohort_start', timing={'cohort_started': start})
            first = {}
            for v in range(2):
                round_start = time.monotonic()
                for case in fx['rows']:
                    sid = case['id']
                    visit_start = time.monotonic()
                    row = {'id': sid, 'visit': v, 'attempted': False, 'response_received': False}
                    try:
                        if v and (first[sid].get('generation_error') or first[sid].get('lifecycle_errors') or first[sid].get('evidence_error')):
                            row['error'] = 'first visit failed; not resumed'
                        elif v:
                            b = boundary(case['prompt_ids'], first[sid]['generated_ids'], case['tool_ids'])
                            sent, full = b['suffix'], b['full_prompt']
                            if arm == 'djinn_park':
                                row['restore_started_at'] = time.monotonic()
                                try:
                                    if not await djinn.signal_phase_async('COMPUTE', session_id=sid):
                                        raise RuntimeError('COMPUTE restore refused')
                                finally:
                                    row['restore_ended_at'] = time.monotonic()
                        else:
                            sent = full = case['prompt_ids']
                        if not row.get('error'):
                            row.update(await visit(sid, v, sent, full))
                            if not v and arm == 'djinn_park' and not row.get('generation_error'):
                                row['park_started_at'] = time.monotonic()
                                try:
                                    if not await djinn.signal_phase_async('IO_WAIT', session_id=sid):
                                        raise RuntimeError('IO_WAIT parking refused')
                                except Exception as exc:
                                    row.setdefault('lifecycle_errors', {})['park'] = repr(exc)
                                row['park_ended_at'] = time.monotonic()
                    except Exception as exc:
                        row.setdefault('lifecycle_errors', {})['restore_or_boundary'] = repr(exc)
                        row['error'] = repr(exc)
                    if not v:
                        first[sid] = row
                    if sid not in report['close'] and (v or row.get('error') or row.get('lifecycle_errors') or row.get('evidence_error')):
                        report['close'][sid] = await close(sid, row)
                    row.update(ready_at=round_start, visit_started_at=visit_start, visit_ended_at=time.monotonic())
                    row['visit_with_phase_and_close_ms'] = (row['visit_ended_at'] - visit_start) * 1000
                    report['rows'].append(row)
                    journal.emit('visit_end', row=row)
                work_end = time.monotonic()
                report.setdefault('round_s_without_post_observation', []).append(work_end - round_start)
                observe('round' + str(v))
                timing = {'visit': v, 'ready_at': round_start, 'work_ended_at': work_end, 'observation_ended_at': time.monotonic()}
                report.setdefault('round_timings', []).append(timing)
                journal.emit('round', timing=timing)
            report['cohort_ended'] = time.monotonic()
            report['cohort_s'] = report['cohort_ended'] - start
            journal.emit('cohort_end', timing={k: report[k] for k in ('cohort_started', 'cohort_ended', 'cohort_s')})
            observe('final')
        except BaseException as exc:
            report['failure'] = repr(exc)
            journal.emit('failure', error=repr(exc))
            raise
        finally:
            # Final JSON/oracle comparison is outside timing. Receipt journals
            # and returned tensor writes above are charged to the cohort.
            write_json(out / 'client_report.json', report)
            observe('stop', op='stop')


def incumbent_client(out, reference):
    import torch
    assert torch.cuda.device_count() == 0 and not torch.cuda.is_initialized()
    fx = reference['fixture']
    report = {'arm': 'incumbent', 'fixture_sha256': identity(fx), 'rows': [],
              'client_visible_gpus': 0, 'client_cuda_initialized': False,
              'batch_policy': 'all requests ready at each round submitted together; no reset'}
    journal = ClientJournal(out)
    journal.emit('header', report={k: v for k, v in report.items() if k != 'rows'})
    with Client(('127.0.0.1', 15998), authkey=INC_AUTH) as conn:
        def request(op, **kwargs):
            conn.send({'op': op, **kwargs})
            reply = conn.recv()
            if not reply.get('ok'):
                raise RuntimeError('incumbent batch adapter failed: ' + repr(reply))
            return reply
        try:
            t = time.monotonic()
            report['warmup'] = request('generate', rows=[{'id': 'r9r-warm', 'prompt_ids': WARM_IDS}])
            report['warmup_s'] = time.monotonic() - t
            report['metrics_before'] = request('metrics')['metrics']
            first = {}
            start = time.monotonic()
            report['cohort_started'] = start
            journal.emit('cohort_start', timing={'cohort_started': start})
            for v in range(2):
                ready = time.monotonic()
                rows = []
                for case in fx['rows']:
                    full = case['prompt_ids'] if not v else boundary(case['prompt_ids'], first[case['id']]['generated_ids'], case['tool_ids'])['full_prompt']
                    rows.append({'id': case['id'], 'prompt_ids': full})
                begin = time.monotonic()
                responses = request('generate', rows=rows)['rows']
                end = time.monotonic()
                captured_rows = []
                for row in responses:
                    if not v:
                        first[row['id']] = row
                    captured = dict(row, visit=v, full_prompt_ids=row['prompt_ids'], response_received=True, attempted=True,
                                    ready_at=ready, batch_submitted_at=begin, batch_response_at=end)
                    report['rows'].append(captured)
                    captured_rows.append(captured)
                journal.emit('request_batch', rows=captured_rows)
                work_end = time.monotonic()
                report.setdefault('round_s_without_post_observation', []).append(work_end - ready)
                report['metrics_round' + str(v)] = request('metrics')['metrics']
                timing = {'visit': v, 'ready_at': ready, 'work_ended_at': work_end, 'observation_ended_at': time.monotonic()}
                report.setdefault('round_timings', []).append(timing)
                journal.emit('round', timing=timing)
            report['cohort_ended'] = time.monotonic()
            report['cohort_s'] = report['cohort_ended'] - start
            journal.emit('cohort_end', timing={k: report[k] for k in ('cohort_started', 'cohort_ended', 'cohort_s')})
            report['shutdown_ack'] = request('stop')['ok']
            journal.emit('shutdown', ack=report['shutdown_ack'])
        except BaseException as exc:
            report['failure'] = repr(exc)
            journal.emit('failure', error=repr(exc))
            raise
        finally:
            write_json(out / 'client_report.json', report)


def main():
    from r9s_reference import reference_ready
    ap = argparse.ArgumentParser()
    ap.add_argument('role', choices=('run', 'djinn_client', 'incumbent_client'))
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--reference', type=Path, required=True)
    ap.add_argument('--n', type=int, choices=(8, 80), required=True)
    ap.add_argument('--arm', choices=('djinn_resident', 'djinn_park', 'incumbent'), required=True)
    a = ap.parse_args()
    reference = select_reference(json.loads((a.reference / 'reference.json').read_text()), a.n)
    if not reference_ready(reference):
        raise ValueError('native reference policy did not qualify: ' + str(reference.get('schema')))
    if a.role == 'djinn_client':
        return asyncio.run(djinn_client(a.out, reference, a.arm))
    if a.role == 'incumbent_client':
        return incumbent_client(a.out, reference)
    verify(a.reference)
    baseline = a.arm == 'incumbent'
    for port in ((15995, 15996, 15997, 15998) if baseline else (15990, 15991, 15992, 15993, 15994)):
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(('127.0.0.1', port))
    out = capture(a.out)
    # Runtime and selected installed baseline sources were frozen in R2; version
    # identity is checked by the campaign gate before scheduling these runs.
    settings = dict(DJINN_SESSION_LEASE_TIMEOUT_SECONDS='7200', DJINN_MODEL_REGISTRATION_TIMEOUT_S='1200',
                    DJINN_KV_HOST_POOL_GB='48', DJINN_MAX_SWAPPED_SESSIONS='1000',
                    GENIE_CONTROL_PORT='15990', GENIE_DATA_PORT='15991', GENIE_VMU_TEXT_CAP_GB='15')
    env = dict(os.environ, PYTHONPATH=str(REPO), **settings)
    python = str(INC_PYTHON) if baseline else sys.executable
    env['PATH'] = str(Path(python).parent) + os.pathsep + env.get('PATH', '')
    write_json(out / 'protocol.json', {'schema': 'r9r-pilot/1', 'arm': a.arm, 'n': a.n,
        'reference': str(a.reference), 'reference_manifest_sha256': digest(a.reference / 'manifest.json'),
        'reference_schema': reference.get('schema'),
        'fixture_sha256': identity(reference['fixture']), 'worker_environment': settings if not baseline else {},
        'warm_ids': WARM_IDS, 'service_objective': None, 'delta_min': None, 'tau_max': None,
        'timing': 'cohort includes round-barrier observations, receipt journals with fsync, and returned tensor file writes; final JSON/oracle excluded',
        'schedule': 'two ready rounds; close each logical session after final output; no deliberate cache resets'})
    common = ['--out', str(out), '--reference', str(a.reference)]
    worker_script = Path(__file__).with_name('incumbent_fleet.py' if baseline else 'public_fleet.py')
    child = None
    try:
        with (out / 'worker.log').open('x') as log:
            setup_start = time.monotonic()
            child = subprocess.Popen([python, '-B', str(worker_script), 'worker'] + common,
                                     env=env, stdout=log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 900
            while not (out / 'ready.json').exists():
                if child.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError('worker startup failed')
                time.sleep(.1)
            write_json(out / 'setup.json', {'worker_ready_s': time.monotonic() - setup_start})
            with (out / 'client.log').open('x') as client_log:
                result = subprocess.run([sys.executable, '-B', __file__, 'incumbent_client' if baseline else 'djinn_client'] + common +
                    ['--n', str(a.n), '--arm', a.arm], env=dict(env, CUDA_VISIBLE_DEVICES='',
                        GENIE_CONTROL_PORT='15992', GENIE_DATA_PORT='15993'), stdout=client_log, stderr=subprocess.STDOUT, timeout=1800)
            child.wait(timeout=120)
            write_json(out / 'exit.json', {'client': result.returncode, 'worker': child.returncode})
            if result.returncode or child.returncode:
                raise RuntimeError('worker or client failed; preserve all offered work in campaign denominator')
        reduced = reduce_pilot(json.loads((out / 'client_report.json').read_text()), reference)
        write_json(out / 'reduction.json', reduced)
        print(json.dumps(reduced), flush=True)
        return 0 if reduced['valid_capture'] else 2
    except BaseException as exc:
        write_json(out / 'failure.json', {'error': repr(exc), 'traceback': traceback.format_exc()})
        raise
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=10)
        seal(out)


if __name__ == '__main__':
    raise SystemExit(main())
