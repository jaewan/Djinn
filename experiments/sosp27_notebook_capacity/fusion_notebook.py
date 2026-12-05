"""CPU-only participant and offer driver for the capacity pilot.

This is a development component, not yet a qualified pilot: the separate
resident-chat guard and end-to-end A40 launcher still need qualification.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
import hashlib
import heapq
import json
from pathlib import Path
import queue
import resource
import threading
import time
import uuid
import os

import torch

from frozen_participant import FusionParticipant as BaseParticipant, initialize
from notebook_sweep import cpu_kernel
from notebooks import call
from participants import DATA, digest


DATA['peer'].extend(json.loads(Path('peer_oracle.json').read_text())['peer'])
PEER_OFFSET = 16


class FusionParticipant(BaseParticipant):
    def __init__(self, arm, port, role):
        self.study_arm = arm
        self.model_rpc_count = 0
        if arm != 'native':
            from djinn.wire import owned_response
            original = owned_response.request_owned_model

            async def counted(*args, **kwargs):
                self.model_rpc_count += 1
                return await original(*args, **kwargs)

            owned_response.request_owned_model = counted
        super().__init__('native' if arm == 'native' else 'joint', port, role)

    def start_workflow(self, index):
        calls_before = self.model_rpc_count
        setup = self.setup('primary', index)
        self.run('display')
        display_digest = hashlib.sha256(self.packed).hexdigest()
        detail = dict(display_digest=display_digest, branches=len(self.pairs),
                      sid=self.sid, setup=setup)
        if self.backend == 'djinn':
            display_metrics = dict(self.plan.last_metrics)
            before = {str(layer): handle.version for layer, handle in self.bank.items()}
            with self.scope():
                if self.study_arm == 'retained':
                    self.plan.keep_preparation()
                elif self.study_arm == 'release':
                    self.plan.release_preparation()
                else:
                    raise ValueError('unknown Djinn lifecycle arm')
            after = {str(layer): handle.version for layer, handle in self.bank.items()}
            detail.update(display_metrics=display_metrics, donor_versions_before=before,
                          donor_versions_after=after, lifecycle=self.study_arm,
                          model_rpc_count=self.model_rpc_count - calls_before)
        return detail

    def inspect_workflow(self):
        calls_before = self.model_rpc_count
        result = self.inspect(len(self.pairs) // 2)
        if self.backend == 'djinn':
            result['metrics'] = dict(self.plan.last_metrics)
            result['donor_versions'] = {str(k): v.version for k, v in self.bank.items()}
            result['model_rpc_count'] = self.model_rpc_count - calls_before
        return result

    def peer_checked(self, index):
        self.peer(PEER_OFFSET + index)
        return dict(row=digest(self.peer_value.reshape(-1)))

    def close_checked(self):
        if self.backend == 'native':
            self.client.rpc('close')
            return dict(status='success', session=self.sid)
        result = self.djinn.close_session(self.sid, epoch=0)
        if result.get('status') != 'success':
            raise RuntimeError('worker did not acknowledge the session close')
        return result

    def open_resident_chat(self, index):
        if self.backend != 'djinn':
            raise ValueError('resident-chat guard compares the same Djinn build')
        from djinn.backend.runtime.blocking_async_bridge import run_coroutine_blocking
        from djinn.core.model_step_client import ModelStepClient
        from djinn.core.persistent_state import _require_coordinator
        self.chat_sid = 'resident-chat-' + uuid.uuid4().hex
        self.chat = run_coroutine_blocking(ModelStepClient.connect(_require_coordinator(), self.chat_sid, 0))
        self.chat_index = index
        ids = DATA['peer'][PEER_OFFSET + index]['ids']
        _, metrics = run_coroutine_blocking(self.chat.execute(
            self.models['gpt2'][1], {'input_ids': torch.tensor([ids])}, phase='prefill',
            options={'logits_reduction': 'last_token'}))
        if self.chat.version != 1 or metrics['model_step']['version'] != 1:
            raise RuntimeError('wrong resident-chat opening version')
        return dict(session=self.chat_sid, version=self.chat.version)

    def step_resident_chat(self):
        from djinn.backend.runtime.blocking_async_bridge import run_coroutine_blocking
        output, metrics = run_coroutine_blocking(self.chat.execute(
            self.models['gpt2'][1], {'input_ids': torch.tensor([[198, 464, 318]])}, phase='prefill',
            options={'logits_reduction': 'last_token'}))
        if self.chat.version != 2 or metrics['model_step']['version'] != 2:
            raise RuntimeError('wrong resident-chat continuation version')
        tensor = output['output'] if isinstance(output, dict) else output
        return dict(row=digest(tensor.reshape(-1)), version=self.chat.version)

    def close_resident_chat(self):
        result = self.djinn.close_session(self.chat_sid, epoch=0)
        if result.get('status') != 'success':
            raise RuntimeError('resident-chat close was not acknowledged')
        return result


def timed_call(kernel, expression, scheduled_ns):
    sent = time.monotonic_ns()
    try:
        result = call(kernel, expression)
        # The frontend endpoint is IOPub idle. The shell reply is checked by
        # call(), but is not substituted for that earlier visible completion.
        return dict(scheduled_ns=scheduled_ns, sent_ns=sent,
                    returned_ns=sent + round(result['frontend_ms'] * 1e6),
                    observation=result['observation'])
    except Exception as exc:
        return dict(scheduled_ns=scheduled_ns, sent_ns=sent,
                    returned_ns=time.monotonic_ns(), error=repr(exc))


def run_solo(args):
    if args.arm != 'native' or args.output.exists():
        raise ValueError('solo rate requires a fresh native output')
    report = dict(schema='djinn.native-solo-rate/1', arm='native', cycles=[], completed=False)
    with ExitStack() as stack:
        kernel = stack.enter_context(cpu_kernel())
        report['kernel'] = initialize(kernel, args, 'alice')
        for case in (0, 1, 2):
            call(kernel, f'x.start_workflow({case})')
            call(kernel, 'x.inspect_workflow()')
            call(kernel, 'x.close_checked()')
        for rep in range(3):
            for case in (0, 1, 2):
                began = time.monotonic_ns()
                display = call(kernel, f'x.start_workflow({case})')['observation']
                inspect = call(kernel, 'x.inspect_workflow()')['observation']
                close = call(kernel, 'x.close_checked()')['observation']
                end = time.monotonic_ns()
                expected = DATA['primary'][case]['rows']
                from grid_wire import PAIR
                expected_display = hashlib.sha256(b''.join(
                    PAIR.pack(row['id'], row['probability']) for row in expected)).hexdigest()
                if (display['display_digest'] != expected_display
                        or inspect['full'] != expected[len(expected) // 2]['full']
                        or close['status'] != 'success'):
                    raise ValueError('native solo workflow failed its exact oracle or close')
                report['cycles'].append(dict(rep=rep, case=case, start_ns=began,
                                             end_ns=end, seconds=(end - began) / 1e9))
        report['native_solo_workflows_per_s'] = len(report['cycles']) / sum(
            item['seconds'] for item in report['cycles'])
        report['completed'] = True
        with args.output.open('x') as stream:
            json.dump(report, stream, indent=2)
            stream.write('\n')


def run(args):
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    needed = max(4096, 32 * (args.alice_slots + args.peer_slots) + 256)
    if hard != resource.RLIM_INFINITY and hard < needed:
        raise RuntimeError(f'frontend requires at least {needed} file descriptors; hard limit is {hard}')
    if soft < needed:
        resource.setrlimit(resource.RLIMIT_NOFILE, (needed, hard))
    plan = json.loads(args.schedule.read_text())
    offers = plan['offers']
    if len({o['id'] for o in offers}) != len(offers):
        raise ValueError('duplicate offer ID')
    output = args.output
    if output.exists():
        raise FileExistsError(output)
    result = dict(schema='djinn.capacity-observations/1', arm=args.arm,
                  block=plan['block'], registered=plan, offers={}, completed=False,
                  host_samples=[])
    lock = threading.Lock()

    def save():
        temp = output.with_suffix(output.suffix + '.tmp')
        temp.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        temp.replace(output)

    def update(ident, key, value):
        with lock:
            result['offers'][ident][key] = value
            save()

    with ExitStack() as stack:
        alice_pool, peer_pool = queue.Queue(), queue.Queue()
        result['kernels'] = []
        live_pids = [os.getpid()]
        sampling_done = threading.Event()
        sampling_errors = []

        def sample_host():
            while not sampling_done.wait(.5):
                rss, hwm, processes = 0, 0, 0
                for pid in tuple(live_pids):
                    try:
                        values = {}
                        for line in Path(f'/proc/{pid}/status').read_text().splitlines():
                            if line.startswith(('VmRSS:', 'VmHWM:')):
                                key, value, _ = line.split()
                                values[key[:-1]] = int(value) * 1024
                        rss += values.get('VmRSS', 0)
                        hwm += values.get('VmHWM', 0)
                        processes += 1
                    except (FileNotFoundError, ProcessLookupError):
                        continue
                    except OSError as exc:
                        sampling_errors.append(repr(exc))
                        return
                result['host_samples'].append(dict(ns=time.monotonic_ns(), process_count=processes,
                                                   sum_rss_bytes=rss, sum_peak_rss_bytes=hwm))

        sampler = threading.Thread(target=sample_host, daemon=True)
        sampler.start()
        stack.callback(lambda: (sampling_done.set(), sampler.join(timeout=2)))
        contexts, contexts_lock = [], threading.Lock()
        kernel_bind_lock = threading.Lock()

        def close_contexts():
            errors = []
            for context in reversed(contexts):
                try:
                    context.__exit__(None, None, None)
                except Exception as exc:
                    errors.append(repr(exc))
            if errors:
                raise RuntimeError('notebook kernel cleanup failed: ' + '; '.join(errors))

        stack.callback(close_contexts)

        def start_kernel(role):
            context = cpu_kernel()
            # Jupyter chooses ephemeral ports by probing and then closing a
            # socket before the kernel binds. Concurrent probes can select
            # the same port; wait until each kernel has bound all channels.
            with kernel_bind_lock:
                kernel = context.__enter__()
            # Register ownership before initialization, including failures.
            with contexts_lock:
                contexts.append(context)
            return kernel, initialize(kernel, args, role)

        def install_kernel(pool, pair):
            kernel, info = pair
            result['kernels'].append(info)
            live_pids.append(info['observation']['pid'])
            pool.put(kernel)

        # Register each model once before concurrent frontend starts; the
        # remaining clients perform the same registration against warm models.
        install_kernel(alice_pool, start_kernel('alice'))
        install_kernel(peer_pool, start_kernel('bob'))
        pending = [('alice', alice_pool)] * (args.alice_slots - 1)
        pending += [('bob', peer_pool)] * (args.peer_slots - 1)
        with ThreadPoolExecutor(max_workers=8) as starters:
            futures = {starters.submit(start_kernel, role): pool for role, pool in pending}
            try:
                for future in as_completed(futures):
                    install_kernel(futures[future], future.result())
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
        # Before any scheduled offer, preload both models and each peer path.
        for kernel in list(alice_pool.queue)[:1]:
            call(kernel, 'x.start_workflow(0)')
            call(kernel, 'x.inspect_workflow()')
            call(kernel, 'x.close_checked()')
            call(kernel, 'x.start_workflow(1)')
            call(kernel, 'x.inspect_workflow()')
            call(kernel, 'x.close_checked()')
        for kernel in list(peer_pool.queue)[:1]:
            call(kernel, 'x.peer_checked(519)')

        workers = stack.enter_context(ThreadPoolExecutor(max_workers=args.alice_slots + args.peer_slots + 4))
        if args.arm != 'native':
            if args.chat_oracle is None:
                raise ValueError('the same-build arms require the isolated resident-chat oracle')
            chat_reference = {r['index']: r['row'] for r in json.loads(args.chat_oracle.read_text())['rows']}
            if set(chat_reference) != set(range(520, 532)):
                raise ValueError('resident-chat oracle is incomplete')
            chat = stack.enter_context(cpu_kernel())
            info = initialize(chat, args, 'chat')
            result['chat_kernel'] = info
            live_pids.append(info['observation']['pid'])
            alice = alice_pool.get_nowait()
            guard_start = time.monotonic_ns() + 2_000_000_000
            guard_plan = [dict(index=i, case=(i - 520) % 3,
                               grid_ns=guard_start + (i - 520) * 4_000_000_000,
                               chat_ns=guard_start + (i - 520) * 4_000_000_000 + 25_000_000)
                          for i in range(520, 532)]
            result['resident_chat_intended'] = guard_plan
            result['resident_chat'] = []
            save()

            def at(kernel, expression, target):
                delay = (target - time.monotonic_ns()) / 1e9
                if delay > 0:
                    time.sleep(delay)
                return timed_call(kernel, expression, target)

            for spec in guard_plan:
                entry = dict(index=spec['index'], expected=chat_reference[spec['index']])
                result['resident_chat'].append(entry)
                save()
                entry['open'] = timed_call(chat, f"x.open_resident_chat({spec['index']})", time.monotonic_ns())
                grid = workers.submit(at, alice, f"x.start_workflow({spec['case']})", spec['grid_ns'])
                if 'error' not in entry['open']:
                    peer = workers.submit(at, chat, 'x.step_resident_chat()', spec['chat_ns'])
                    entry['chat'] = peer.result()
                else:
                    entry['chat'] = dict(scheduled_ns=spec['chat_ns'], error='dependency_unavailable')
                entry['grid'] = grid.result()
                entry['inspection'] = timed_call(alice, 'x.inspect_workflow()', time.monotonic_ns())
                entry['alice_close'] = timed_call(alice, 'x.close_checked()', time.monotonic_ns())
                if 'error' not in entry['open']:
                    entry['chat_close'] = timed_call(chat, 'x.close_resident_chat()', time.monotonic_ns())
                save()
            alice_pool.put(alice)
        done = {o['id']: threading.Event() for o in offers}
        origin = time.monotonic_ns() + 1_000_000_000
        result['origin_ns'] = origin
        events = []
        for offer in offers:
            ident = offer['id']
            due = {key: origin + round(offer[key + '_s'] * 1e9)
                   for key in ('workflow', 'peer', 'inspect')}
            result['offers'][ident] = dict(scheduled_ns=due)
            heapq.heappush(events, (due['workflow'], 0, ident, offer))
            heapq.heappush(events, (due['peer'], 1, ident, offer))
        # Persist the entire schedule, including dependency-bound inspections,
        # before dispatching even the first workflow or peer.
        save()

        def peer_job(offer):
            ident = offer['id']
            target = result['offers'][ident]['scheduled_ns']['peer']
            try:
                try:
                    kernel = peer_pool.get_nowait()
                except queue.Empty:
                    update(ident, 'peer', dict(scheduled_ns=target, error='frontend_unavailable'))
                    return
                try:
                    update(ident, 'peer', timed_call(kernel, f"x.peer_checked({offer['peer']})", target))
                finally:
                    peer_pool.put(kernel)
            finally:
                done[ident].set()

        def workflow_job(offer):
            ident = offer['id']
            due = result['offers'][ident]['scheduled_ns']
            try:
                kernel = alice_pool.get_nowait()
            except queue.Empty:
                update(ident, 'workflow', dict(scheduled_ns=due['workflow'], error='frontend_unavailable'))
                update(ident, 'inspection', dict(scheduled_ns=due['inspect'], error='dependency_unavailable'))
                update(ident, 'close', dict(error='no_session_opened'))
                return
            try:
                start = timed_call(kernel, f"x.start_workflow({offer['case']})", due['workflow'])
                update(ident, 'workflow', start)
                remaining = (due['inspect'] - time.monotonic_ns()) / 1e9
                if remaining > 0:
                    time.sleep(remaining)
                inspection_deadline = due['inspect'] + round(plan['workflow_deadline_s'] * 1e9)
                remaining = (inspection_deadline - time.monotonic_ns()) / 1e9
                ready = remaining > 0 and done[ident].wait(remaining)
                if 'error' in start or not ready:
                    update(ident, 'inspection', dict(scheduled_ns=due['inspect'], error='dependency_unavailable'))
                else:
                    update(ident, 'inspection', timed_call(kernel, 'x.inspect_workflow()', due['inspect']))
            finally:
                close = timed_call(kernel, 'x.close_checked()', time.monotonic_ns())
                update(ident, 'close', close)
                alice_pool.put(kernel)

        futures = []
        while events:
            target, kind, _, offer = heapq.heappop(events)
            delay = (target - time.monotonic_ns()) / 1e9
            if delay > 0:
                time.sleep(delay)
            futures.append(workers.submit(peer_job if kind else workflow_job, offer))
        for future in futures:
            future.result()
        for kernel in list(peer_pool.queue):
            call(kernel, 'x.close_checked()')
        if sampling_errors or not result['host_samples']:
            raise RuntimeError(f'client host memory sampling failed: {sampling_errors}')
        result['completed'] = True
        save()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=('retained', 'release', 'native'))
    parser.add_argument('port', type=int)
    parser.add_argument('--schedule', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--chat-oracle', type=Path)
    parser.add_argument('--alice-slots', type=int, default=64)
    parser.add_argument('--peer-slots', type=int, default=32)
    parser.add_argument('--solo', action='store_true')
    options = parser.parse_args()
    if options.alice_slots < 1 or options.peer_slots < 1:
        parser.error('frontend slot counts must be positive')
    if options.solo:
        run_solo(options)
    elif options.schedule is None:
        parser.error('--schedule is required for offered-load trials')
    else:
        run(options)
