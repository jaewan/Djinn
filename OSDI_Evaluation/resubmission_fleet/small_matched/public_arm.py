"""R9-X full 80-history projected public cohort; acquisition, not qualification.

The outer runner owns exclusive monitoring, frozen-source/prerequisite gates
and the arm order. This inner driver owns only its worker/client children. One
short nonfixture warmup precedes the timed 160-response cohort. All real RPC,
phase/close work, receipt/tensor writes, and pass-through observation costs are
charged. Offline scoring and the existing terminal host-drain epilogue are not.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
from multiprocessing.connection import Client
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import uuid

HERE = Path(__file__).resolve().parent
FLEET = HERE.parent
sys.path[:0] = [str(FLEET / 'public_resource_gate'), str(FLEET / 'service_projection'),
               str(FLEET / 'quick_pilot'), str(FLEET)]
from fleet_common import MODEL, REVISION, REPO, digest, identity, seal, verify, write_json
from public_fleet import AUTH, worker as public_worker
from public_gate import GateExtension
from public_smoke import (DecodedCapture, Journal, PublicClient, generation_boundary,
                          generation_hints, preflight_ports, require_placement, stop_owned)
from r9s_reference import reference_ready
from monitor import emit_child_event, process_identity

WARM_IDS = [23, 42, 87, 99] * 8
N, G = 80, 2


def owner_id(run_id, index):
    return f'r9x-{run_id}-s{index:03d}'


def offered_labels():
    return [f's{i:03d}_v{v}' for v in range(2) for i in range(N)]


def validate_cases(cases):
    if (type(cases) is not list or len(cases) != N
            or [case.get('id') for case in cases] != [f'r9r-s{i:03d}' for i in range(N)]
            or any(type(case.get('prompt_ids')) is not list or len(case['prompt_ids']) != 8192
                   or type(case.get('tool_ids')) is not list or len(case['tool_ids']) != 8
                   or any(type(token) is not int for token in case['prompt_ids'] + case['tool_ids'])
                   for case in cases)):
        raise ValueError('the complete ordered original 80-case 8192+8 fixture is required')


def stamp():
    ns = time.monotonic_ns()
    return ns, ns / 1e9


async def acquire_cohort(io, cases):
    """Two ready rounds, no artificial wait/reset/ballast or partial ratio."""
    validate_cases(cases)
    first_rows = {}
    io.report['cohort_started_ns'], io.report['cohort_started'] = stamp()
    io.journal.emit('cohort_start', cohort_started_ns=io.report['cohort_started_ns'],
                    cohort_started=io.report['cohort_started'])
    emit_child_event('public_cohort_begin', stage='full80_projected')
    for visit in range(2):
        ready_ns, ready_at = stamp()
        io.journal.emit('round_ready', visit=visit, ready_ns=ready_ns, ready_at=ready_at,
                        case_ids=[case['id'] for case in cases])
        for index, case in enumerate(cases):
            sid, label = owner_id(io.run_id, index), f's{index:03d}_v{visit}'
            started = time.monotonic()
            if visit:
                prior = generation_boundary(first_rows[index], G)
                sent = prior['pending_suffix'] + case['tool_ids']
                full = case['prompt_ids'] + prior['generated_ids'] + case['tool_ids']
                restore_started = time.monotonic()
                await io.phase(sid, 'COMPUTE')
                restore_ended = time.monotonic()
            else:
                io.active_sessions.add(sid)
                sent = full = case['prompt_ids']
            row = await io.request(label, sid, sent, full, generation_hints(sid, opted_in=True),
                kind='long', arm='optin', visit=visit, case_id=case['id'],
                ready_at=ready_at, ready_ns=ready_ns, visit_started_at=started)
            generation_boundary(row, G)
            if visit:
                row.update(restore_started_at=restore_started, restore_ended_at=restore_ended)
                row['close_started_at'] = time.monotonic()
                await io.close(sid)
                row['close_ended_at'] = time.monotonic()
            else:
                first_rows[index] = row
                row['park_started_at'] = time.monotonic()
                await io.phase(sid, 'IO_WAIT')
                row['park_ended_at'] = time.monotonic()
            row['visit_ended_at'] = time.monotonic()
            io.journal.emit('cohort_visit_complete', row=row)
        work_end_ns, work_end = stamp()
        tag = 'barrier_parked' if visit == 0 else 'final'
        observed = await io.observe(tag)
        if visit == 0:
            expected = {owner_id(io.run_id, i) for i in range(N)}
            if set(observed.get('sessions', {})) != expected or set(observed.get('host_mappings', {})) != expected:
                raise RuntimeError('all 80 genuine host owners must coexist at the barrier')
            for sid in expected:
                require_placement(observed, sid, 8193, parked=True)
        elif observed.get('sessions') != {} or observed.get('host_mappings') != {} or io.active_sessions:
            raise RuntimeError('all 80 authoritative closes must remove every owner')
        observed_ns, observed_at = stamp()
        timing = dict(visit=visit, ready_ns=ready_ns, ready_at=ready_at,
            work_ended_ns=work_end_ns, work_ended_at=work_end,
            observation_ended_ns=observed_ns, observation_ended_at=observed_at)
        io.report.setdefault('round_timings', []).append(timing)
        io.journal.emit('round', timing=timing)
    io.report['cohort_ended_ns'], io.report['cohort_ended'] = stamp()
    io.report['cohort_s'] = (io.report['cohort_ended_ns'] - io.report['cohort_started_ns']) / 1e9
    io.report['acquisition_complete'] = True
    io.journal.emit('cohort_end', **{k: io.report[k] for k in
        ('cohort_started_ns', 'cohort_started', 'cohort_ended_ns', 'cohort_ended', 'cohort_s')})
    emit_child_event('public_cohort_end', stage='full80_projected')


class CohortClient(PublicClient):
    async def close(self, sid):
        """Actual close once; all-closed worker observation replaces O(n²) stats."""
        import djinn
        if sid in self.report['close']:
            raise RuntimeError('authoritative close cannot be repeated: ' + sid)
        row = dict(id=sid, started_at=time.monotonic(), reply=None, error=None)
        self.report.setdefault('close_calls', []).append(row)
        try:
            reply = await asyncio.wait_for(djinn.close_session_async(sid), timeout=190)
            row['reply'] = reply
            self.report['close'][sid] = reply
            if type(reply) is not dict or reply.get('status') != 'success' or reply.get('session_id') != sid:
                raise RuntimeError('public close refused: ' + repr(reply))
            self.active_sessions.discard(sid)
        except BaseException as exc:
            row['error'] = repr(exc)
            raise
        finally:
            row['ended_at'] = time.monotonic()
            self.journal.emit('close_call', row=row)


class CohortExtension(GateExtension):
    """Scalar admission receipts and actual KV publication/close observations.

No workspace mutation or added CUDA synchronization. Each controller snapshot
at executor entry observes the REAL admitted reservation; the next entry/final
snapshot observes the server's subsequent monotone high-water update. Metadata
and weak storage watches never retain the cache tensors or a model result.
"""
    def __init__(self, out):
        super().__init__(out, 'cohort')
        self.cache_publications, self.owner_closes, self.admission_receipts = [], [], []

    def controller_state(self):
        import djinn.server.gpu_reservation as reservation
        controller = reservation._controller  # Peek, never create/prime/reset it.
        return None if controller is None else controller.stats()

    def cache_state(self, session, sid, role):
        if session is None:
            return None
        leaves = self.shutdown._watch(session.kv_cache, sid, role)
        return dict(resident=session.kv_cache is not None, swapped=bool(session.is_swapped),
            bytes_used=int(session.bytes_used), had_authoritative_kv=bool(session.had_authoritative_kv),
            step_count=int(session.step_count), leaves=leaves,
            cache_len=leaves[0]['shape'][-2] if leaves else None)

    def bind(self, server, manager, control_images, loop):
        super().bind(server, manager, control_images, loop)
        update, close = manager.update_kv, manager.close_session

        async def observed_update(session_id, kv_cache):
            row = dict(session_id=session_id, started_ns=time.monotonic_ns(), success=False)
            self.cache_publications.append(row)
            try:
                session = await update(session_id, kv_cache)
                row['state'] = self.cache_state(session, session_id, 'published_kv')
                row['published_in_manager'] = manager._sessions.get(session_id) is session
                row['success'] = True
                return session
            except BaseException as exc:
                row['error'] = repr(exc)
                raise
            finally:
                row['ended_ns'] = time.monotonic_ns()

        async def observed_close(session_id):
            row = dict(session_id=session_id, started_ns=time.monotonic_ns(), success=False,
                before=self.cache_state(manager._sessions.get(session_id), session_id, 'closing_kv'))
            self.owner_closes.append(row)
            try:
                result = await close(session_id)
                row.update(success=True, released_bytes=result,
                           session_absent=session_id not in manager._sessions)
                return result
            except BaseException as exc:
                row['error'] = repr(exc)
                raise
            finally:
                row['ended_ns'] = time.monotonic_ns()
        self.shutdown._patch(manager, 'update_kv', observed_update)
        self.shutdown._patch(manager, 'close_session', observed_close)

    def execution_begin(self, executor, model, inputs, args, kwargs):
        token = super().execution_begin(executor, model, inputs, args, kwargs)
        row = dict(session_id=kwargs.get('session_id', args[0] if args else None),
            started_ns=time.monotonic_ns(), ended_ns=None, success=False,
            phase=kwargs.get('execution_phase', args[2] if len(args) > 2 else None),
            controller_before=self.controller_state())
        self.admission_receipts.append(row)
        ids = inputs.get('input_ids')
        row['input_shape'] = list(ids.shape) if hasattr(ids, 'shape') else None
        row['cache_supplied'] = inputs.get('past_key_values') is not None
        row['generation_params'] = json.loads(json.dumps(inputs.get('_generation_params', {}), allow_nan=False))
        from djinn.server.generation_workspace import generation_workspace_floor
        row['known_logits_floor_bytes'] = generation_workspace_floor(model, inputs, row['generation_params'])
        return token, row

    def execution_end(self, token, result=None, error=None):
        parent, row = token
        try:
            super().execution_end(parent, result=result, error=error)
            if error is not None:
                row['error'] = repr(error)
            else:
                output, metrics = result
                peak = metrics.memory_peak_mb
                if type(peak) not in (int, float) or not math.isfinite(peak) or peak < 0:
                    raise RuntimeError('missing actual per-request allocator high-water metric')
                row.update(success=bool(metrics.success), memory_peak_bytes=int(peak * 1024**2),
                    duration_ms=float(metrics.duration_ms),
                    projection=output.get('generation_projection') if type(output) is dict else None)
        except BaseException as exc:
            row['observation_error'] = repr(exc)
            raise
        finally:
            row['ended_ns'] = time.monotonic_ns()

    def observe(self):
        observed = super().observe()
        observed.update(cohort_controller=self.controller_state(),
            cohort_counts=dict(publications=len(self.cache_publications), closes=len(self.owner_closes),
                               admissions=len(self.admission_receipts)))
        return observed

    def finish_after_loop(self, error=None):
        write_json(self.out / 'cohort_worker.json', dict(schema='r9x-public-worker/1',
            cache_publications=self.cache_publications, owner_closes=self.owner_closes,
            admission_receipts=self.admission_receipts, controller_final=self.controller_state(),
            worker_error=None if error is None else repr(error)))
        return super().finish_after_loop(error=error)


async def client(out):
    import torch
    import transformers
    import djinn
    from djinn.core.enhanced_model_manager import get_model_manager
    if torch.cuda.device_count() != 0 or torch.cuda.is_initialized():
        raise RuntimeError('public client must have no visible/initialized GPU')
    inputs = json.loads((out / 'input.json').read_text())
    validate_cases(inputs['cases'])
    journal = Journal(out / 'client_events.jsonl')
    initialized = await djinn.init_async(server_address='127.0.0.1:15991', auto_connect=True,
                                         intercept_huggingface=True)
    if initialized.get('status') != 'success':
        raise RuntimeError('client initialization failed')
    model = transformers.AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION)
    decoded = DecodedCapture(out, journal)
    with Client(('127.0.0.1', 15994), authkey=AUTH) as conn, decoded.installed():
        io = CohortClient(out, model, get_model_manager(), conn, decoded)
        io.run_id = inputs['run_id']
        io.report.update(schema='r9x-public-cohort/1', arm='djinn_park', run_id=io.run_id,
            stage='full80_projected', fixture_sha256=inputs['reference_fixture_sha256'],
            expected_cohort_calls=160, batch_policy='all80 ready each round; public API serializes actual offers',
            timing_policy='real endpoint/phase/close and receipt/tensor I/O, pass-through observation costs and round barriers charged; setup/terminal teardown/scoring separate')
        try:
            warm_sid = f'r9x-{io.run_id}-warm'
            io.active_sessions.add(warm_sid)
            warm_started = time.monotonic()
            warm = await io.request('warm', warm_sid, WARM_IDS, WARM_IDS,
                generation_hints(warm_sid, opted_in=True), kind='warm', arm='optin', visit=0)
            generation_boundary(warm, G)
            await io.close(warm_sid)
            if len(io.report['rows']) != 1 or io.report['rows'][0] is not warm:
                raise RuntimeError('warmup inventory is not independent of the cohort')
            io.report['rows'].pop()
            io.report['warmup'] = warm
            io.report['registration_and_warmup_s'] = time.monotonic() - warm_started
            before = await io.observe('before_cohort')
            if before.get('sessions') != {} or before.get('host_mappings') != {}:
                raise RuntimeError('warmup left an authoritative owner')
            await acquire_cohort(io, inputs['cases'])
        except BaseException as exc:
            io.report['failure'] = repr(exc)
            journal.emit('client_failure', error=repr(exc), traceback=traceback.format_exc())
            raise
        finally:
            # A failed capture may still need owned cleanup, but no cleanup can
            # erase its failure or supply a complete-work timing observation.
            for sid in sorted(io.active_sessions):
                try:
                    await io.close(sid)
                except BaseException as exc:
                    io.report.setdefault('cleanup_errors', []).append(dict(id=sid, error=repr(exc)))
            write_json(out / 'client_report.json', io.report)
            emit_child_event('worker_shutdown_requested')
            conn.send({'op': 'stop'})
            if not conn.poll(5):
                raise TimeoutError('worker stop ACK timeout')
            reply = conn.recv()
            journal.emit('worker_stop_ack', reply=reply)
            emit_child_event('worker_shutdown_ack', reply=reply)
            if reply.get('ok') is not True:
                raise RuntimeError('worker stop ACK refused')


def driver(out, reference_path, oracle_path):
    if not os.environ.get('DJINN_MONITOR_ANCHOR_NS'):
        raise RuntimeError('exclusive outer bounded monitor required')
    verify(reference_path)
    verify(oracle_path)
    reference = json.loads((reference_path / 'reference.json').read_text())
    if not reference_ready(reference) or reference['fixture'].get('fixture_role') != 'workload':
        raise ValueError('qualified sealed original workload reference required')
    cases = reference['fixture']['rows']
    validate_cases(cases)
    out.mkdir(parents=True, exist_ok=False)
    journal = Journal(out / 'driver_events.jsonl')
    write_json(out / 'input.json', dict(schema='r9x-public-input/1', stage='full80_projected',
        run_id=uuid.uuid4().hex[:12], cases=cases, model=MODEL, revision=REVISION,
        reference=str(reference_path), reference_manifest_sha256=digest(reference_path / 'manifest.json'),
        reference_fixture_sha256=identity(reference['fixture']), oracle=str(oracle_path),
        oracle_manifest_sha256=digest(oracle_path / 'manifest.json')))
    write_json(out / 'protocol.json', dict(schema='r9x-public-protocol/1', arm='djinn_park',
        offered_calls=offered_labels(), warmup_calls=['warm'], warmup_ids=WARM_IDS,
        client_gpu_free=True, n=80, prompt_tokens=8192, generated_tokens_per_visit=2,
        projection='qwen2_last_position_v1', scope='one complete-work observation requires independent qualification',
        observations=['before_cohort', 'barrier_parked', 'final'],
        timing='cohort includes all160 requests,80parks,80restores,80closes,actualreceipt/tensor writes andtwo barrier observations; excludes warmup,finalJSON,scoring,terminalshutdown'))
    env = dict(os.environ, PYTHONPATH=str(REPO), DJINN_SESSION_LEASE_TIMEOUT_SECONDS='7200',
        DJINN_MODEL_REGISTRATION_TIMEOUT_S='1200', DJINN_KV_HOST_POOL_GB='48',
        DJINN_MAX_SWAPPED_SESSIONS='1000', GENIE_CONTROL_PORT='15990', GENIE_DATA_PORT='15991',
        GENIE_VMU_TEXT_CAP_GB='15')
    children, identities, failure = {}, {}, None
    episode = dict(started_monotonic_ns=None, ended_monotonic_ns=None,
        scope='worker launch through observed actual worker exit; setup, warmup, cohort and terminal teardown included; outer capture/seal/scoring excluded')
    try:
        preflight_ports()
        with (out / 'worker.log').open('x') as worker_log, (out / 'client.log').open('x') as client_log:
            started = time.monotonic()
            episode['started_monotonic_ns'] = time.monotonic_ns()
            worker = subprocess.Popen([sys.executable, '-B', __file__, 'worker', '--out', str(out)],
                env=env, stdout=worker_log, stderr=subprocess.STDOUT)
            children['worker'], identities['worker'] = worker, process_identity(worker.pid)
            if identities['worker'] is None:
                raise RuntimeError('worker identity unavailable')
            emit_child_event('public_worker_started', worker_pid=worker.pid)
            deadline = time.monotonic() + 120
            while not (out / 'ready.json').exists():
                if worker.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError('worker startup failed/timed out')
                time.sleep(.1)
            ready = json.loads((out / 'ready.json').read_text())
            if ready['pid'] != worker.pid:
                raise RuntimeError('wrong worker ready identity')
            write_json(out / 'setup.json', dict(worker_ready_s=time.monotonic() - started))
            child = subprocess.Popen([sys.executable, '-B', __file__, 'client', '--out', str(out)],
                env=dict(env, CUDA_VISIBLE_DEVICES='', GENIE_CONTROL_PORT='15992', GENIE_DATA_PORT='15993'),
                stdout=client_log, stderr=subprocess.STDOUT)
            children['client'], identities['client'] = child, process_identity(child.pid)
            if identities['client'] is None:
                raise RuntimeError('client identity unavailable')
            child.wait(timeout=1200)
            emit_child_event('public_client_exit', client_pid=child.pid, returncode=child.returncode)
            if child.returncode:
                raise RuntimeError('public client failed')
            worker.wait(timeout=90)
            episode['ended_monotonic_ns'] = time.monotonic_ns()
            emit_child_event('public_worker_exit', worker_pid=worker.pid, returncode=worker.returncode)
            if worker.returncode:
                raise RuntimeError('public worker failed')
    except BaseException as exc:
        failure = repr(exc)
        write_json(out / 'failure.json', dict(error=failure, traceback=traceback.format_exc()))
    finally:
        cleanup_errors = []
        for role in ('client', 'worker'):
            if role in children:
                try:
                    stop_owned(children[role], identities[role], role, journal)
                except BaseException as exc:
                    cleanup_errors.append(dict(role=role, error=repr(exc)))
        exits = {role: child.poll() for role, child in children.items()}
        episode['completed'] = (failure is None and not cleanup_errors
            and exits == {'worker': 0, 'client': 0}
            and episode['started_monotonic_ns'] is not None and episode['ended_monotonic_ns'] is not None)
        write_json(out / 'episode.json', episode)
        write_json(out / 'exit.json', dict(exits, failure=failure, cleanup_errors=cleanup_errors,
                                         identities=identities))
        journal.emit('driver_end', returncodes=exits, failure=failure, cleanup_errors=cleanup_errors)
        seal(out)
    return 0 if failure is None and not cleanup_errors and exits == {'worker': 0, 'client': 0} else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=('run', 'client', 'worker'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--oracle', type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    if args.role == 'run':
        if args.reference is None or args.oracle is None:
            parser.error('run requires --reference and --oracle')
        return driver(out, args.reference.resolve(), args.oracle.resolve())
    if args.role == 'client':
        asyncio.run(client(out))
        return 0
    extension, error = CohortExtension(out), None
    emit_child_event('public_worker_body_begin')
    try:
        asyncio.run(public_worker(out, extension=extension))
    except BaseException as exc:
        error = exc
        raise
    finally:
        try:
            extension.finish_after_loop(error=error)
        finally:
            emit_child_event('public_worker_body_end', error=repr(error) if error else None)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
