"""Matched successful resident mutations; see artifact PROTOCOL.md for limits."""
from __future__ import annotations
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import re
import signal
import socket
import statistics
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]

from OSDI_Evaluation.managed_effect_comparison.validation import require


def seed_program(ctx):
    base, delta = ctx['inputs']['base'], ctx['inputs']['delta']
    return dict(base=base, view=base[1:3].t(), delta=delta)


def mutate_program(ctx):
    base, view, delta = ctx['handles'].values()
    for _ in range(ctx['inputs']['writes']):
        view.add_(delta)
    return None


def read_program(ctx):
    base, view, delta = ctx['handles'].values()
    return dict(base=base, view=view, delta=delta,
                aliases=base.untyped_storage()._cdata == view.untyped_storage()._cdata,
                stride=list(view.stride()), offset=view.storage_offset())


def dump(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def client(config):
    import torch
    import ray
    import ray.cloudpickle as cloudpickle
    from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
    torch.set_num_threads(1)
    os.environ.pop('DJINN_REMOTE_TENSOR_PROFILE_TAG', None)
    require(not torch.cuda.is_initialized() and torch.cuda.device_count() == 0, 'client must remain GPU-free')
    ray.init(address=config['ray_address'], namespace=config['namespace'], logging_level='ERROR')
    actor = ray.get_actor(config['actor_name'], namespace=config['namespace'])
    size, writes = config['size'], config['writes']
    base_cpu, delta_cpu = torch.zeros(size, size), torch.ones(size, 2)
    setup = {}
    session = None
    rid = 'r-' + uuid.uuid4().hex
    generation = None
    result = None
    try:
        start = time.perf_counter_ns()
        session = RemoteTensorSession(config['address'], timeout=60)
        base = session.tensor(base_cpu)
        view = base[1:3].t()
        delta = session.tensor(delta_cpu)
        setup['djinn_ms'] = (time.perf_counter_ns()-start)/1e6
        start = time.perf_counter_ns()
        generation = ray.get(actor.open_session.remote(rid))['generation']
        seeded = ray.get(actor.execute.remote(rid, generation, 'seed', cloudpickle.dumps(seed_program),
                        None, dict(base=base_cpu, delta=delta_cpu), None, True,
                        300., 300., 300., {}, []))
        handles = [seeded['handles'][k] for k in ('base','view','delta')]
        versions = dict(seeded['handle_versions'])
        mutate = ray.get(actor.register_program.remote(cloudpickle.dumps(mutate_program)))
        read = ray.get(actor.register_program.remote(cloudpickle.dumps(read_program)))
        setup['ray_ms'] = (time.perf_counter_ns()-start)/1e6
        raw = []
        profiling = bool(config.get('profile'))
        call_spans = []
        if profiling:
            original_call = session._call
            def measured_call(*args, **kwargs):
                entered = time.perf_counter_ns()
                try:
                    return original_call(*args, **kwargs)
                finally:
                    call_spans.append((time.perf_counter_ns()-entered)/1e6)
            session._call = measured_call
        randomizer = random.Random(config['seed'])
        traffic_before = session.traffic_snapshot()
        for iteration in range(config['warmup'] + config['trials']):
            if profiling:
                os.environ['DJINN_REMOTE_TENSOR_PROFILE_TAG'] = (
                    f'measured-{iteration-config["warmup"]}'
                    if iteration >= config['warmup'] else 'warmup')
            order = ['djinn', 'ray']; randomizer.shuffle(order)
            for arm in order:
                start = time.perf_counter_ns()
                if arm == 'djinn':
                    with session.group():
                        for _ in range(writes):
                            view.add_(delta)
                        if profiling:
                            captured_at = time.perf_counter_ns()
                    detail = dict(version=view.remote_view.version)
                    if profiling:
                        detail.update(client_capture_ms=(captured_at-start)/1e6,
                                      client_call_ms=call_spans[-1])
                else:
                    reply = ray.get(actor.execute_registered.remote(
                        rid, generation, f'turn-{iteration}', mutate, handles,
                        dict(writes=writes), None, False, 300., 300., 300., versions,
                        [handles[1]]))
                    receipt = reply['receipt']
                    versions.update(receipt['resulting_handle_versions'])
                    require(reply['value'] is None, 'native mutation returned an unexpected value')
                    detail = {k: receipt[k] for k in ('staged_unique_bytes',
                        'staged_unique_storages', 'staging_ns', 'staging_primitive')}
                    require(detail['staged_unique_bytes'] == size*size*4, 'native staging bytes mismatch')
                    require(detail['staged_unique_storages'] == 1, 'native staging storage count mismatch')
                elapsed = (time.perf_counter_ns()-start)/1e6
                if iteration >= config['warmup']:
                    raw.append(dict(iteration=iteration-config['warmup'], arm=arm,
                                    order=order, elapsed_ms=elapsed, **detail))
        traffic_after = session.traffic_snapshot()
        if profiling:
            del session._call
            os.environ.pop('DJINN_REMOTE_TENSOR_PROFILE_TAG', None)
        expected = base_cpu.clone()
        for _ in range((config['warmup']+config['trials'])*writes):
            expected[1:3].t().add_(delta_cpu)
        start = time.perf_counter_ns()
        observed = dict(base=base.materialize(), view=view.materialize(), delta=delta.materialize())
        managed_read_ms = (time.perf_counter_ns()-start)/1e6
        start = time.perf_counter_ns()
        other = ray.get(actor.execute_registered.remote(rid, generation, 'read', read,
                        handles, {}, None, False, 300., 300., 300., versions, []))['value']
        ray_read_ms = (time.perf_counter_ns()-start)/1e6
        oracle = dict(base=expected, view=expected[1:3].t(), delta=delta_cpu)
        checks = {arm: all(torch.equal(values[k], oracle[k]) for k in oracle)
                  for arm,values in [('djinn',observed),('ray',other)]}
        require(all(checks.values()), 'final output oracle failed')
        require(base.storage_id == view.storage_id and other['aliases'], 'final alias oracle failed')
        require(list(view.stride()) == other['stride'] and view.storage_offset() == other['offset'], 'final geometry oracle failed')
        count = config['warmup']+config['trials']
        require(base.remote_view.version == view.remote_view.version == count*writes, 'managed final version mismatch')
        require(delta.remote_view.version == 0, 'managed immutable input version changed')
        require(versions[handles[0]] == versions[handles[1]] == count, 'native final version mismatch')
        require(versions[handles[2]] == 0, 'native immutable input version changed')
        summary = {}
        for arm in ('djinn','ray'):
            values = sorted(row['elapsed_ms'] for row in raw if row['arm']==arm)
            summary[arm] = dict(median_ms=statistics.median(values),
                                observed_p95_ms=values[int(.95*(len(values)-1))])
        result = dict(raw=raw, summaries=summary, exact=checks, aliases=True,
                      setup_ms=setup, readback_ms=dict(djinn=managed_read_ms,ray=ray_read_ms),
                      traffic_before=traffic_before,traffic_after=traffic_after,
                      pid=os.getpid(),cuda_initialized=torch.cuda.is_initialized(),
                      cuda_device_count=torch.cuda.device_count(),torch_version=torch.__version__,
                      ray_version=ray.__version__)
    finally:
        cleanup={}
        if session is not None:
            start=time.perf_counter_ns();session.close();cleanup['djinn_ms']=(time.perf_counter_ns()-start)/1e6
        if generation is not None:
            start=time.perf_counter_ns();ray.get(actor.close_session.remote(rid,generation));cleanup['ray_ms']=(time.perf_counter_ns()-start)/1e6
        if result is not None:
            result['cleanup_ms']=cleanup
            result['ray_final_inventory']=ray.get(actor.resource_snapshot.remote(False))
            require(result['ray_final_inventory']['handles'] == 0, 'native final handles not drained')
            require(result['ray_final_inventory']['sessions'] == 0, 'native final sessions not drained')
            with RemoteTensorSession(config['address'], timeout=60) as observer:
                result['djinn_final_inventory'] = observer.stats()
                require(result['djinn_final_inventory']['unique_tensor_bytes'] == 0, 'managed final backing not drained')
                if config.get('profile'):
                    # Producers are quiescent and tags removed. Collect in each
                    # emitting process before the launcher terminates workers.
                    remote = observer._call('stats', profile_flush_timeout=1.0)
                    from djinn.core.remote_tensor_profile import flush
                    result['profile_flushes'] = [remote['worker_profile_flush'],
                                                remote['supervisor_profile_flush'], flush(1.0)]
        ray.shutdown()
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--client',type=Path)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--size',type=int,default=512)
    p.add_argument('--writes',type=int,default=1);p.add_argument('--seed',type=int,default=92601)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--profile',action='store_true');a=p.parse_args()
    if a.client:
        dump(a.output,client(json.loads(a.client.read_text())));return
    import ray
    from experiments.lt.ray_tensor_service import TensorService
    a.output.mkdir(parents=True,exist_ok=False)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    env=dict(os.environ,DJINN_REMOTE_TENSOR='1',DJINN_REQUEST_LIFETIME_V1='1',
             DJINN_SERIALIZE_GPU_EXECUTION='1',DJINN_REMOTE_TENSOR_DIAGNOSTICS='0',
             GENIE_VMU_LAZY_TEXT_BACKING='true',GENIE_VMU_TEXT_CAP_GB='0.25',
             DJINN_SESSION_LEASE_TIMEOUT_SECONDS='300')
    env.pop('DJINN_REMOTE_TENSOR_PROFILE_TAG', None)
    env.pop('DJINN_REMOTE_TENSOR_PROFILE_DIR', None)
    if a.profile:
        env['DJINN_REMOTE_TENSOR_PROFILE_DIR'] = str((a.output/'profile').resolve())
    namespace='managed-effect-'+uuid.uuid4().hex[:12];name='control'
    log=(a.output/'worker.log').open('w');worker=None;actor=None
    try:
        worker=subprocess.Popen([sys.executable,'-m','djinn.server.server_main','--host',
                 '127.0.0.1','--port',str(port),'--gpu','0'],cwd=ROOT,env=env,
                 stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        dump(a.output/'process.json',dict(worker_pid=worker.pid,provisioner_pid=os.getpid(),
             port=port,worker_environment={k:v for k,v in env.items() if k.startswith(('DJINN_','GENIE_'))}))
        deadline=time.monotonic()+90
        while True:
            if worker.poll() is not None: raise RuntimeError('worker exited; see worker.log')
            try:
                with socket.create_connection(('127.0.0.1',port),timeout=.2):break
            except OSError:
                if time.monotonic()>deadline:raise TimeoutError('worker startup')
                time.sleep(.1)
        ctx=ray.init(num_gpus=1,num_cpus=2,namespace=namespace,include_dashboard=False,logging_level='ERROR')
        actor=TensorService.options(name=name).remote(dtype='float32',
                component_capacity_bytes=8*1024**2,component_loader_kind='synthetic_tensor',
                component_guard_mode='trusted_sync')
        description=ray.get(actor.describe.remote())
        config=dict(ray_address=ctx.address_info['address'],namespace=namespace,actor_name=name,
                    address=f'127.0.0.1:{port}',size=a.size,writes=a.writes,seed=a.seed,
                    warmup=3,trials=2 if a.smoke else 20,profile=a.profile)
        dump(a.output/'config.json',config)
        cpu_env=dict(os.environ,CUDA_VISIBLE_DEVICES='')
        cpu_env.pop('DJINN_REMOTE_TENSOR_PROFILE_TAG', None)
        cpu_env.pop('DJINN_REMOTE_TENSOR_PROFILE_DIR', None)
        if a.profile:
            cpu_env['DJINN_REMOTE_TENSOR_PROFILE_DIR'] = env['DJINN_REMOTE_TENSOR_PROFILE_DIR']
        with (a.output/'client.log').open('w') as out:
            subprocess.run([sys.executable,'-m','OSDI_Evaluation.managed_effect_comparison.run',
                    '--client',str(a.output/'config.json'),'--output',str(a.output/'client.json')],
                    cwd=ROOT,env=cpu_env,stdout=out,stderr=subprocess.STDOUT,check=True,timeout=180)
        report=json.loads((a.output/'client.json').read_text())
        if a.profile:
            from .validation import validate_profile_flushes
            generations = re.findall(r'WORKER_GENERATION_READY.*?pid=(\d+)',
                                     (a.output/'worker.log').read_text())
            require(len(generations) == 1, 'diagnostic worker generation changed or missing')
            emitter_pids = {report['pid'], worker.pid, int(generations[0])}
            summaries = report.get('profile_flushes')
            validate_profile_flushes(summaries, emitter_pids)
            counts = {pid: 0 for pid in emitter_pids}
            identities = {pid: Counter() for pid in emitter_pids}
            for path in (a.output/'profile').glob('*.jsonl'):
                for line in path.read_text().splitlines():
                    event = json.loads(line)
                    require(event.get('pid') in counts, 'unexpected diagnostic event process')
                    counts[event['pid']] += 1
                    require(event.get('op') == 'group', 'unexpected diagnostic operation')
                    identities[event['pid']][event.get('tag')] += 1
            require(all(counts[item['pid']] == item['written_events'] for item in summaries),
                    'diagnostic JSONL/flush event count mismatch')
            expected_tags = Counter({'warmup': config['warmup']})
            expected_tags.update({f'measured-{i}': 1 for i in range(config['trials'])})
            require(all(tags == expected_tags for tags in identities.values()),
                    'diagnostic transaction coverage mismatch')
        require(len({os.getpid(),worker.pid,description['actor_pid'],report['pid']})==4, 'process separation failed')
        dump(a.output/'result.json',dict(config=config,client=report,actor=description,
              worker_pid=worker.pid,distinct_processes=True,smoke=a.smoke))
    finally:
        if actor is not None:ray.kill(actor,no_restart=True)
        ray.shutdown()
        if worker is not None and worker.poll() is None:
            os.killpg(worker.pid,signal.SIGTERM)
            try:worker.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(worker.pid,signal.SIGKILL);worker.wait(timeout=10)
        log.close()


if __name__=='__main__':main()
