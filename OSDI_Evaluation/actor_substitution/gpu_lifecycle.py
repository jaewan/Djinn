"""Full H1 lifecycle, independent GPU-free clients sharing one actual endpoint.

No backend storage semantics live in this harness. Clean runs omit test-only
metadata/inventory RPCs inside episodes; paired diagnostic runs retain them.
"""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import statistics
import time
import traceback
import uuid

import torch
from .contract import capture_source_manifest, require


def attach(arm, descriptor, work_dir, device):
    if arm == 'actor':
        from .adapters.actor import ActorAdapter
        backend = ActorAdapter.__new__(ActorAdapter)
        backend.address = tuple(descriptor['address'])
        backend.authorities = {}
    else:
        from .adapters.djinn import DjinnAdapter
        backend = DjinnAdapter.__new__(DjinnAdapter)
        backend.address = descriptor['address']
        backend.device = device
        backend.sessions, backend.closed, backend.local_events = {}, set(), []
        backend._controls = descriptor['controls']
        backend._last_fault = None
    backend.work_dir = Path(work_dir)
    backend.work_dir.mkdir(parents=True)
    backend.timeout = 30
    return backend


def open_pair(backend, base, prefix):
    a, b = prefix+'A', prefix+'B'
    backend.open(a)
    backend.open(b)
    wa, cap = backend.publish_shared(a, base)
    wb = backend.attach(b, cap)
    return a, b, wa, wb


def close_pair(backend, pair, base):
    a, b, _, wb = pair
    backend.close(a)
    require(torch.equal(backend.observe(b, wb), base), 'surviving shared owner')
    backend.release(b, wb)
    backend.close(b)
    if hasattr(backend, 'sessions'):
        backend.sessions.pop(a)
        backend.sessions.pop(b)
        backend.closed.discard(a)
        backend.closed.discard(b)


def episode(backend, base, expected, prefix, diagnostic=False, retained=None):
    a, b, wa, wb = retained or open_pair(backend, base, prefix)
    if diagnostic:
        require(backend.metadata(a, wa)['backing_id'] == backend.metadata(b, wb)['backing_id'], 'shared backing differs')
    x = backend.private_clone(b, wb)
    v = backend.view(b, x, 'transpose')
    r = backend.view(b, x, 'row_slice', start=1, stop=3)
    u = backend.view(b, r, 'transpose')
    backend.release(b, r)
    snap = backend.observe(b, v)
    require(torch.equal(snap, expected['s']), 'initial snapshot')
    backend.mutate(b, [(x, 1)])
    require(torch.equal(backend.observe(b, v), expected['v_after_x']), 'first base mutation')
    require(torch.equal(backend.observe(b, u), expected['u_after_x']), 'first sibling mutation')
    backend.release(b, x)
    placement = backend.park(b)
    if diagnostic:
        require(backend.metadata(b, u)['parked'], 'private backing did not park')
        require(not backend.metadata(a, wa)['parked'], 'active shared backing parked')
    backend.mutate(b, [(v, 1)])
    require(torch.equal(backend.observe(b, u), expected['u_after_v']), 'implicit restore mutation')
    backend.mutate(b, [(u, 2)])
    require(torch.equal(backend.observe(b, v), expected['v_after_u']), 'strided sibling mutation')
    require(torch.equal(snap, expected['s']), 'owned snapshot changed')
    del snap
    if retained is None:
        backend.close(a)
    require(torch.equal(backend.observe(b, wb), base), 'surviving shared owner')
    for handle in ((u, v, wb) if retained is None else (u, v)):
        backend.release(b, handle)
    if retained is not None:
        return
    backend.close(b)
    # Dispose only local facade metadata after the real close acknowledgement.
    if hasattr(backend, 'sessions'):
        backend.sessions.pop(a)
        backend.sessions.pop(b)
        backend.closed.discard(a)
        backend.closed.discard(b)


def references(base):
    original = base.t().clone()
    value = base.clone()
    value.add_(1)
    expected = dict(s=original, v_after_x=value.t().clone(), u_after_x=value[1:3].t().clone())
    value.t().add_(1)
    expected['u_after_v'] = value[1:3].t().clone()
    value[1:3].t().add_(2)
    expected['v_after_u'] = value.t().clone()
    return expected


def client(arm, descriptor, directory, device, nbytes, index, warmups, episodes, diagnostic, reuse_owners, barrier, results):
    torch.set_num_threads(1)
    backend = None
    result = dict(client=index, pid=os.getpid(), offered=episodes, completed=0, status='running')
    try:
        require(torch.cuda.device_count() == 0 and not torch.cuda.is_initialized(), 'client has GPU visibility')
        backend = attach(arm, descriptor, directory, device)
        from .engineering_profile import install
        install(backend)
        base = (torch.arange(nbytes//4, dtype=torch.float32) % 256 + index*256).reshape(4, -1)
        expected = references(base)
        prefix = uuid.uuid4().hex
        for turn in range(warmups):
            episode(backend, base, expected, prefix+'w'+str(turn), diagnostic)
        setup_start = time.monotonic_ns()
        retained = open_pair(backend, base, prefix+'retained') if reuse_owners else None
        result['retained_setup_ns'] = time.monotonic_ns()-setup_start
        barrier.wait(timeout=120)
        result['started_ns'] = time.monotonic_ns()
        times = []
        for turn in range(episodes):
            start = time.monotonic_ns()
            episode(backend, base, expected, prefix+'m'+str(turn), diagnostic, retained=retained)
            times.append(time.monotonic_ns()-start)
            result['completed'] += 1
        close_start = time.monotonic_ns()
        if retained is not None:
            close_pair(backend, retained, base)
        result['retained_close_ns'] = time.monotonic_ns()-close_start
        result.update(finished_ns=time.monotonic_ns(), episode_ns=times, status='passed',
                      cuda_initialized=torch.cuda.is_initialized(), cuda_visible=os.environ.get('CUDA_VISIBLE_DEVICES'))
    except BaseException as error:
        result.update(status='failed', failure=str(error), traceback=traceback.format_exc())
        try:
            barrier.abort()
        except Exception:
            pass
    finally:
        if os.environ.get('DJINN_REMOTE_TENSOR_PROFILE_DIR'):
            from djinn.core.remote_tensor_profile import flush
            result['profile_flush'] = flush(5)
        results.put(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=['actor','djinn'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--bytes', type=int, required=True)
    parser.add_argument('--clients', type=int, required=True)
    parser.add_argument('--episodes', type=int, default=20)
    parser.add_argument('--warmups', type=int, default=3)
    parser.add_argument('--diagnostic', action='store_true')
    parser.add_argument('--reuse-owners', action='store_true', help='Separate recurring-work contract; not full H1')
    parser.add_argument('--device', default='cuda:0', choices=['cpu','cuda:0'])
    args = parser.parse_args()
    require(args.bytes in (4096,4194304) and args.clients in (1,4), 'unfrozen cell')
    require(torch.cuda.device_count()==0 and not torch.cuda.is_initialized(), 'coordinator must be GPU-free')
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ['DJINN_ACTOR_CLEAN_TIMING'] = '0' if args.diagnostic else '1'
    os.environ['DJINN_ACTOR_GPU_DIAGNOSTIC'] = '1' if args.diagnostic else '0'
    os.environ.pop('DJINN_ACTOR_ASYNC_CONTROL', None)
    from .adapters.actor import ActorAdapter
    from .adapters.djinn import DjinnAdapter
    cls = ActorAdapter if args.arm == 'actor' else DjinnAdapter
    before = capture_source_manifest(Path.cwd())
    report = dict(arm=args.arm, bytes=args.bytes, clients=args.clients, episodes=args.episodes,
                  lifetime_mode='retained_owners' if args.reuse_owners else 'full_h1',
                  single_write_eager=os.environ.get('DJINN_ACTOR_SINGLE_WRITE_EAGER') == '1',
                  warmups=args.warmups, diagnostic=args.diagnostic, device=args.device,
                  status='running', source=before, whole_job_started_ns=time.monotonic_ns())
    report_path = args.output/'RESULTS.json'
    report_path.write_text(json.dumps(report,indent=2))
    backend = None
    children = []
    try:
        start = time.monotonic_ns()
        backend = cls(args.device, args.output/'endpoint', timeout=30)
        report['startup_ns'] = time.monotonic_ns()-start
        descriptor = dict(address=backend.address)
        if args.arm == 'djinn':
            descriptor['controls'] = backend._controls
        context = mp.get_context('spawn')
        barrier = context.Barrier(args.clients+1)
        results = context.Queue()
        for index in range(args.clients):
            p = context.Process(target=client,args=(args.arm,descriptor,str(args.output/f'client{index}'),
                args.device,args.bytes,index,args.warmups,args.episodes,args.diagnostic,args.reuse_owners,barrier,results))
            p.start()
            children.append(p)
        barrier.wait(timeout=120)
        report['measured_start_ns'] = time.monotonic_ns()
        rows = []
        for _ in children:
            rows.append(results.get(timeout=300))
            report['client_results'] = rows
        # Persist evidence after the required drain, outside the primary timer.
        # All client closes have returned. Include the required worker and response
        # drain confirmation in the primary complete-run interval.
        deadline = time.monotonic()+30
        while True:
            inventory = backend.inventory()
            if all(inventory.get(k)==0 for k in ('owners','handles','backings','resident_bytes','parked_bytes','pending_response_bytes')):
                break
            require(time.monotonic()<deadline,'terminal inventory failed to drain')
            time.sleep(.005)
        report['measured_finish_ns'] = time.monotonic_ns()
        if args.arm == 'djinn' and os.environ.get('DJINN_REMOTE_TENSOR_PROFILE_DIR'):
            report['endpoint_profile_flush'] = {role:backend._control(role, observation='profile') for role in ('worker','supervisor')}
        report['measured_start_ns'] = min(report['measured_start_ns'], *(r.get('started_ns', report['measured_start_ns']) for r in rows))
        report['final_inventory'] = inventory
        report['client_results'] = rows
        for p in children:
            p.join(timeout=10)
            require(p.exitcode == 0, 'client process failed')
        require(all(r['status']=='passed' and r['completed']==args.episodes for r in rows),'incomplete or incorrect episode')
        report['completed'] = sum(r['completed'] for r in rows)
        report['offered'] = args.episodes*args.clients
        report['ns_per_offered'] = (report['measured_finish_ns']-report['measured_start_ns'])/report['offered']
        latencies = [t for r in rows for t in r['episode_ns']]
        report['median_episode_ms'] = statistics.median(latencies)/1e6
        report['max_episode_ms'] = max(latencies)/1e6
        if args.diagnostic:
            report['gpu_diagnostic'] = (backend._call('inventory')['gpu_diagnostic'] if args.arm=='actor'
                                        else backend._sample('worker')['gpu_diagnostic'])
        evidence = backend.evidence('finished') if args.arm=='actor' else backend.runtime_evidence('finished')
        report['runtime_evidence'] = evidence
        report['status'] = 'passed'
    except BaseException as error:
        report.update(status='failed',failure=str(error),traceback=traceback.format_exc())
        raise
    finally:
        for p in children:
            if p.is_alive():
                p.terminate()
                p.join(timeout=10)
        if backend is not None:
            backend.shutdown()
        report['whole_job_finished_ns'] = time.monotonic_ns()
        report['source_unchanged'] = capture_source_manifest(Path.cwd())==before
        report_path.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:report[k] for k in ('arm','bytes','clients','status')}),flush=True)


if __name__ == '__main__':
    main()
