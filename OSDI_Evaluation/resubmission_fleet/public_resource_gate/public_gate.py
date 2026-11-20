"""Bounded R9-W public acquisitions; independent audit, not this driver, qualifies."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import uuid
import weakref
from multiprocessing.connection import Client

HERE = Path(__file__).resolve().parent
FLEET = HERE.parent
sys.path[:0] = [str(HERE), str(FLEET), str(FLEET / 'service_projection'), str(FLEET / 'quick_pilot')]
from fleet_common import MODEL, REVISION, REPO, digest, identity, seal, verify, write_json
from public_fleet import AUTH, worker as public_worker
from public_smoke import (Journal, PublicClient, generation_boundary,
                          generation_hints, preflight_ports, require_placement, stop_owned)
from OSDI_Evaluation.resubmission_fleet.merged_replay.observer import DecodedCapture
from r9s_reference import reference_ready
from monitor import emit_child_event, process_identity

STAGES = ('small', 'fleet', 'pressure', 'pressure_resume')
PRESSURE_STAGES = ('pressure', 'pressure_resume')


def session_id(run_id, name):
    return f'r9w-{run_id}-{name}'


def offered_labels(stage):
    if stage == 'small':
        return ['s000_v0', 's000_v1']
    if stage == 'fleet':
        return [f's{i:03d}_v0' for i in range(80)] + ['s000_v1']
    if stage in PRESSURE_STAGES:
        return ['warm_v0', 'warm_v1', *[f'blocker{i}_v0' for i in range(4)],
                'target_refused', 'target_v0', 'target_v1',
                *([f'blocker{i}_v1' for i in range(4)] if stage == 'pressure_resume' else [])]
    raise ValueError('unselected stage')


async def first(io, case, name, *, opted_in, label=None):
    sid = session_id(io.run_id, name)
    io.active_sessions.add(sid)
    row = await io.request(label or name + '_v0', sid, case['prompt_ids'], case['prompt_ids'],
        generation_hints(sid, opted_in=opted_in), kind='long', arm='optin' if opted_in else 'ordinary',
        visit=0, case_id=case['id'])
    boundary = generation_boundary(row, 2)
    require_placement(await io.observe('first_' + name), sid,
                      len(case['prompt_ids']) + boundary['cached_generated_tokens'])
    return row


async def resume(io, case, name, prior, *, opted_in):
    sid = session_id(io.run_id, name)
    g = generation_boundary(prior, 2)
    row = await io.request(name + '_v1', sid, g['pending_suffix'] + case['tool_ids'],
        case['prompt_ids'] + g['generated_ids'] + case['tool_ids'],
        generation_hints(sid, opted_in=opted_in), kind='long', arm='optin' if opted_in else 'ordinary',
        visit=1, case_id=case['id'])
    boundary = generation_boundary(row, 2)
    require_placement(await io.observe('continued_' + name), sid,
                      len(row['full_prompt_ids']) + boundary['cached_generated_tokens'])
    return row


async def acquire_shutdown(io, cases, stage):
    selected = cases[:1] if stage == 'small' else cases
    if len(selected) != (1 if stage == 'small' else 80):
        raise ValueError('wrong prospective shutdown population')
    first_zero = None
    for index, case in enumerate(selected):
        name = f's{index:03d}'
        row = await first(io, case, name, opted_in=False)
        if index == 0:
            first_zero = row
        sid = session_id(io.run_id, name)
        await io.phase(sid, 'IO_WAIT')
        require_placement(await io.observe('parked_' + name), sid, 8193, parked=True)
    await io.observe('barrier_parked')
    for index in range(1, len(selected)):
        await io.close(session_id(io.run_id, f's{index:03d}'))
    sid = session_id(io.run_id, 's000')
    await io.phase(sid, 'COMPUTE')
    require_placement(await io.observe('restored_s000'), sid, 8193)
    await resume(io, selected[0], 's000', first_zero, opted_in=False)
    await io.close(sid)


async def acquire_pressure(io, case, *, resume_blockers=False):
    warm = await first(io, case, 'warm', opted_in=True)
    await resume(io, case, 'warm', warm, opted_in=True)
    await io.close(session_id(io.run_id, 'warm'))
    await io.observe('warm_complete')
    blockers = [session_id(io.run_id, f'blocker{i}') for i in range(4)]
    blocker_rows = []
    for index in range(4):
        blocker_rows.append(await first(io, case, f'blocker{index}', opted_in=True))
    await io.observe('blockers_resident')
    target = session_id(io.run_id, 'target')
    await io.command('pressure_prepare', 'pressure_prepare',
        warm_session_id=session_id(io.run_id, 'warm'),
        blocker_ids=blockers, target_id=target)
    await io.command('pressure_ready', 'pressure_allocate')
    await io.observe('refusal_before')
    io.active_sessions.add(target)
    try:
        await first(io, case, 'target', opted_in=True, label='target_refused')
    except Exception:
        row = io.report['rows'][-1]
        # This is only an acquisition expectation. The independent reducer
        # must inspect the exact decoded error, boundary and worker counters.
        if row.get('label') != 'target_refused' or not row.get('decoded_responses'):
            raise
        row['expected_refusal'] = True
    else:
        raise RuntimeError('selected before-release request unexpectedly succeeded')
    await io.observe('refusal_after')
    for sid in blockers:
        await io.phase(sid, 'IO_WAIT')
    parked = await io.observe('blockers_parked')
    for sid in blockers:
        require_placement(parked, sid, 8193, parked=True)
    accepted = await first(io, case, 'target', opted_in=True)
    await io.observe('admitted_after')
    await resume(io, case, 'target', accepted, opted_in=True)
    await io.observe('continued')
    await io.close(target)
    for index, sid in enumerate(blockers):
        if resume_blockers:
            # Keep the same ballast. Restore only one original private owner
            # after useful B completes and closes, then validate its full
            # continuation before releasing it and restoring the next owner.
            await io.phase(sid, 'COMPUTE')
            require_placement(await io.observe(f'restored_blocker{index}'), sid, 8193)
            await resume(io, case, f'blocker{index}', blocker_rows[index], opted_in=True)
        await io.close(sid)
    await io.command('after_pressure_release', 'pressure_release')


class GateClient(PublicClient):
    async def observe(self, tag):
        value = await super().observe(tag)
        if self.report.get('stage') in PRESSURE_STAGES:
            # Preserve the ordinary placement/executor observation; add a
            # separately timed, fresh guarded allocator/controller snapshot.
            self.conn.send({'op': 'pressure_observe', 'tag': tag})
            if not self.conn.poll(190):
                raise TimeoutError('pressure observation timeout')
            reply = self.conn.recv()
            self.journal.emit('pressure_observation', tag=tag, reply=reply)
            if reply.get('ok') is not True:
                raise RuntimeError('pressure observation failed: ' + repr(reply))
            value['pressure_observation'] = reply['result']
        return value

    async def command(self, tag, operation, **parameters):
        command = dict(parameters, op=operation)
        self.conn.send(command)
        if not self.conn.poll(190):
            raise TimeoutError('worker resource command timeout')
        reply = self.conn.recv()
        self.journal.emit('resource_command', tag=tag, command=command, reply=reply)
        if reply.get('ok') is not True:
            raise RuntimeError('resource command failed: ' + repr(reply))
        self.report['observations'][tag] = reply['result']
        return reply['result']


class GateExtension:
    """Optional evaluation observer; ordinary public worker remains unextended."""
    def __init__(self, out, stage, *, shutdown_copy_inventory='observed_positive'):
        from shutdown import ShutdownGate
        from pressure import PressureGate
        self.out, self.stage = Path(out), stage
        self.shutdown = ShutdownGate(Path(out) / 'shutdown', enabled=True, emit=emit_child_event,
                                     copy_inventory=shutdown_copy_inventory)
        self.pressure = PressureGate(out) if stage in PRESSURE_STAGES else None
        self.model_hooks, self.executor_calls, self.forward_calls = [], [], []
        self.active_session = None
        self._models = []

    def bind(self, server, manager, control_images, loop):
        self.shutdown.bind(server, manager, control_images, loop)
        if self.pressure is not None:
            self.pressure.bind(server, manager)

    def observer_started(self, thread, listener):
        self.shutdown.observer_started(thread, listener)

    def execution_begin(self, executor, model, inputs, args, kwargs):
        sid = kwargs.get('session_id', args[0] if args else None)
        if not any(ref() is model for ref in self._models):
            self._models.append(weakref.ref(model))
            def observe_forward(module, args, kwargs):
                tensor = kwargs.get('input_ids', args[0] if args else None)
                self.forward_calls.append(dict(session_id=self.active_session,
                    shape=list(tensor.shape) if hasattr(tensor, 'shape') else None,
                    device=str(getattr(tensor, 'device', None)), monotonic_ns=time.monotonic_ns()))
            self.model_hooks.append(model.register_forward_pre_hook(observe_forward, with_kwargs=True))
        self.active_session = sid
        row = dict(session_id=sid, started_ns=time.monotonic_ns(), ended_ns=None, success=False)
        self.executor_calls.append(row)
        token = self.pressure.execution_begin(executor, model, inputs, args, kwargs) if self.pressure else None
        return row, token

    def execution_end(self, token, result=None, error=None):
        row, pressure_token = token
        row.update(ended_ns=time.monotonic_ns(), success=error is None,
                   error=repr(error) if error is not None else None)
        try:
            if self.pressure:
                self.pressure.execution_end(pressure_token, result=result, error=error)
        finally:
            self.active_session = None

    def handles(self, command):
        return self.pressure is not None and self.pressure.handles(command)

    async def diagnostic(self, command):
        return await self.pressure.diagnostic(command)

    def observe(self):
        return dict(shutdown=self.shutdown.observe(),
                    pressure=self.pressure.observe() if self.pressure else None,
                    executor_calls=list(self.executor_calls), forward_calls=list(self.forward_calls))

    async def before_server_stop(self):
        await self.shutdown.before_server_stop()

    async def after_server_stop(self):
        try:
            await self.shutdown.after_server_stop()
        finally:
            for hook in self.model_hooks:
                hook.remove()
            self.model_hooks.clear()

    def finish_after_loop(self, error=None):
        write_json(self.out / 'execution_receipts.json', dict(executor_calls=self.executor_calls,
            forward_calls=self.forward_calls, worker_error=repr(error) if error else None))
        # Implementations must preserve failure instead of draining over an
        # unqualified loop/worker. This argument is part of the explicit seam.
        return self.shutdown.finish_after_loop(worker_error=error)


async def client(out):
    import torch
    import transformers
    import djinn
    from djinn.core.enhanced_model_manager import get_model_manager
    if torch.cuda.device_count() != 0 or torch.cuda.is_initialized():
        raise RuntimeError('client must be GPU-free')
    inputs = json.loads((out / 'input.json').read_text())
    journal = Journal(out / 'client_events.jsonl')
    initialized = await djinn.init_async(server_address='127.0.0.1:15991', auto_connect=True,
                                         intercept_huggingface=True)
    if initialized.get('status') != 'success':
        raise RuntimeError('client initialization failed')
    model = transformers.AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION)
    decoded = DecodedCapture(out, journal)
    with Client(('127.0.0.1', 15994), authkey=AUTH) as conn, decoded.installed():
        io = GateClient(out, model, get_model_manager(), conn, decoded)
        io.run_id = inputs['run_id']
        io.report.update(schema='r9w-public-resource/1', run_id=io.run_id, stage=inputs['stage'])
        try:
            await io.observe('before')
            emit_child_event('public_cohort_begin', stage=inputs['stage'])
            if inputs['stage'] in PRESSURE_STAGES:
                await acquire_pressure(io, inputs['cases'][0], resume_blockers=inputs['stage'] == 'pressure_resume')
            else:
                await acquire_shutdown(io, inputs['cases'], inputs['stage'])
            await io.observe('final')
            io.report['acquisition_complete'] = True
            emit_child_event('public_cohort_end', stage=inputs['stage'])
        except BaseException as exc:
            io.report['failure'] = repr(exc)
            journal.emit('client_failure', error=repr(exc), traceback=traceback.format_exc())
            raise
        finally:
            if inputs['stage'] in PRESSURE_STAGES:
                try:
                    await io.command('cleanup_pressure_release', 'pressure_release')
                except BaseException as exc:
                    io.report.setdefault('cleanup_errors', []).append({'pressure_release': repr(exc)})
            for sid in sorted(io.active_sessions):
                try:
                    await io.close(sid)
                except BaseException as exc:
                    io.report.setdefault('cleanup_errors', []).append({'id': sid, 'error': repr(exc)})
            write_json(out / 'client_report.json', io.report)
            emit_child_event('worker_shutdown_requested')
            conn.send({'op': 'stop'})
            if not conn.poll(5):
                raise TimeoutError('stop ACK timeout')
            reply = conn.recv()
            journal.emit('worker_stop_ack', reply=reply)
            emit_child_event('worker_shutdown_ack', reply=reply)
            if reply.get('ok') is not True:
                raise RuntimeError('stop ACK failed')


def driver(out, stage, reference_path, oracle_path):
    if not os.environ.get('DJINN_MONITOR_ANCHOR_NS'):
        raise RuntimeError('exclusive bounded monitor required')
    verify(reference_path)
    verify(oracle_path)
    reference = json.loads((reference_path / 'reference.json').read_text())
    cases = reference['fixture']['rows']
    historical_population = reference['fixture'].get('fixture_role') == 'workload' and len(cases) == 80
    selected_population = (stage == 'pressure_resume' and reference['fixture'].get('fixture_role') == 'pressure_resume'
        and reference['fixture'].get('n') == 1 and len(cases) == 1 and cases[0].get('id') == 'r9r-s000')
    if (not reference_ready(reference) or not (historical_population or selected_population)
            or any(len(c['prompt_ids']) != 8192 or len(c['tool_ids']) != 8 for c in cases)):
        raise ValueError('sealed historical population or explicitly selected pressure-resume reference required')
    out.mkdir(parents=True, exist_ok=False)
    journal = Journal(out / 'driver_events.jsonl')
    write_json(out / 'input.json', dict(stage=stage, run_id=uuid.uuid4().hex[:12],
        cases=cases if stage == 'fleet' else cases[:1], model=MODEL, revision=REVISION,
        reference=str(reference_path), reference_manifest_sha256=digest(reference_path / 'manifest.json'),
        reference_fixture_sha256=identity(reference['fixture']),
        oracle=str(oracle_path), oracle_manifest_sha256=digest(oracle_path / 'manifest.json')))
    write_json(out / 'protocol.json', dict(schema='r9w-public-resource-protocol/1', stage=stage,
        offered_calls=offered_labels(stage), client_gpu_free=True,
        response_observer='merged-fleet-owned-decoded/1', response_receive_hashing=True,
        scope='public correctness/shutdown/controlled-pressure qualification only; no comparison'))
    env = dict(os.environ, PYTHONPATH=str(REPO), DJINN_SESSION_LEASE_TIMEOUT_SECONDS='7200',
        DJINN_MODEL_REGISTRATION_TIMEOUT_S='1200', DJINN_KV_HOST_POOL_GB='48',
        DJINN_MAX_SWAPPED_SESSIONS='1000', GENIE_CONTROL_PORT='15990', GENIE_DATA_PORT='15991',
        GENIE_VMU_TEXT_CAP_GB='15')
    children, identities, failure = {}, {}, None
    try:
        preflight_ports()
        with (out / 'worker.log').open('x') as worker_log, (out / 'client.log').open('x') as client_log:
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
                raise RuntimeError('wrong ready identity')
            run = subprocess.Popen([sys.executable, '-B', __file__, 'client', '--out', str(out)],
                env=dict(env, CUDA_VISIBLE_DEVICES='', GENIE_CONTROL_PORT='15992', GENIE_DATA_PORT='15993'),
                stdout=client_log, stderr=subprocess.STDOUT)
            children['client'], identities['client'] = run, process_identity(run.pid)
            if identities['client'] is None:
                raise RuntimeError('client identity unavailable')
            run.wait(timeout=1200 if stage == 'fleet' else 600)
            emit_child_event('public_client_exit', client_pid=run.pid, returncode=run.returncode)
            if run.returncode:
                raise RuntimeError('public client failed')
            worker.wait(timeout=90)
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
        write_json(out / 'exit.json', dict(exits, failure=failure, cleanup_errors=cleanup_errors))
        journal.emit('driver_end', returncodes=exits, failure=failure, cleanup_errors=cleanup_errors)
        seal(out)
    return 0 if failure is None and not cleanup_errors and exits == {'worker': 0, 'client': 0} else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=('run', 'client', 'worker'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stage', choices=STAGES)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--oracle', type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    if args.role == 'run':
        if any(x is None for x in (args.stage, args.reference, args.oracle)):
            parser.error('run requires stage, reference and oracle')
        return driver(out, args.stage, args.reference.resolve(), args.oracle.resolve())
    if args.role == 'client':
        asyncio.run(client(out))
        return 0
    inputs = json.loads((out / 'input.json').read_text())
    extension = GateExtension(out, inputs['stage'])
    failure = None
    emit_child_event('public_worker_body_begin')
    try:
        asyncio.run(public_worker(out, extension=extension))
    except BaseException as exc:
        failure = exc
        raise
    finally:
        try:
            extension.finish_after_loop(error=failure)
        finally:
            emit_child_event('public_worker_body_end', error=repr(failure) if failure else None)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
