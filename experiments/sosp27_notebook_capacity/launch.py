"""Budgeted A40 acquisition for the SOSP notebook pilot, never confirmation."""

import argparse
from contextlib import ExitStack
import datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parents[1]
ROOT = HERE.parents[2]
WORKLOAD = ROOT / 'workload_validation_20261203'
GRID = WORKLOAD / 'worker_grid_a40'
SCHEDULING = WORKLOAD / 'scheduling_a40'
PREVIOUS = WORKLOAD / 'disaggregated_a40'
FUSED = WORKLOAD / 'fused_grid_a40'
sys.path.insert(0, str(WORKLOAD / 'baselines_a40'))
from campaign import CPU_PYTHON, SSH, gpu_processes, lock_gpu, stop, wait_ready
sys.path.insert(0, str(GRID))
import run as grid_study

WITNESS_LEDGER = HERE / 'qualification-witness/gpu-time.jsonl'
DEVELOPMENT_SECONDS = 7200


def append(path, value):
    with path.open('a') as stream:
        stream.write(json.dumps(value, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def charges(path):
    if not path.exists():
        return 0.
    records = [json.loads(line) for line in path.read_text().splitlines()]
    starts = {r['run'] for r in records if r['event'] == 'start'}
    ends = {r['run'] for r in records if r['event'] == 'end'}
    if starts != ends or len(starts) != sum(r['event'] == 'start' for r in records) \
            or len(ends) != sum(r['event'] == 'end' for r in records):
        raise RuntimeError('unclosed or duplicate GPU ledger entry requires reconciliation')
    return sum(float(r['seconds']) for r in records if r['event'] == 'end')


def manifest():
    files = list(HERE.glob('*.py')) + [HERE / 'PROTOCOL.md']
    files += list((RUNTIME / 'djinn').rglob('*.py'))
    files += [GRID / n for n in ('run.py', 'service.py', 'notebooks.py', 'participants.py', 'oracle.json')]
    files += [SCHEDULING / n for n in ('worker.py', 'native_turn.py', 'peer_oracle.json')]
    files += [PREVIOUS / n for n in ('notebook.py', 'djinn_worker.py', 'native_worker.py')]
    files += [FUSED / 'fusion_notebook.py', WORKLOAD / 'baselines_a40/notebook_sweep.py',
              WORKLOAD / 'framework_grid_a40/grid_wire.py']
    files += list((WORKLOAD / 'grid_mixed_investigation/readout_remote').glob('*.py'))
    files += list((WORKLOAD / 'grid_mixed_investigation/readout_remote').glob('*.patch'))
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(set(files)) if p.is_file()}


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def stage(args):
    grid_study.RUNTIME = RUNTIME
    remote = grid_study.stage(args)
    subprocess.run(['scp', '-q', *SSH, FUSED / 'fusion_notebook.py',
                    f'{args.host}:{remote}/frozen_participant.py'], check=True)
    subprocess.run(['scp', '-q', *SSH, HERE / 'fusion_notebook.py', SCHEDULING / 'peer_oracle.json',
                    f'{args.host}:{remote}/'], check=True)
    return remote


def wait_proxy(proc, path):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if 'PROXY_READY' in path.read_text():
            return
        if proc.poll() is not None:
            raise RuntimeError(f'traffic proxy exited: {path}')
        time.sleep(.05)
    raise TimeoutError(f'traffic proxy did not start: {path}')


def acquisition(args, action, arm=None, plan=None, remote=None):
    args.out.mkdir(parents=True, exist_ok=True)
    ledger = args.out / 'gpu-time.jsonl'
    if not WITNESS_LEDGER.exists():
        raise RuntimeError('the separately metered qualification witness ledger is required')
    tag = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%f')
    tag += '-' + action + (('-' + arm) if arm else '')
    folder = args.out / tag
    folder.mkdir()
    paths = manifest()
    if plan is not None:
        (folder / 'schedule.json').write_text(json.dumps(plan, indent=2, allow_nan=False) + '\n')
    (folder / 'source-hashes.json').write_text(json.dumps(paths, indent=2) + '\n')
    metadata = dict(run=tag, action=action, arm=arm, status='failed', samples=[],
                    runtime_base=subprocess.check_output(['git', '-C', str(RUNTIME), 'rev-parse', 'HEAD'],
                                                         text=True).strip())
    if plan is not None:
        metadata['schedule_sha256'] = hashlib.sha256((folder / 'schedule.json').read_bytes()).hexdigest()
        metadata['chat_oracle_sha256'] = hashlib.sha256(args.chat_oracle.read_bytes()).hexdigest()
        metadata['frontend_slots'] = dict(alice=args.alice_slots, peer=args.peer_slots)
    with ExitStack() as locks:
        lock_gpu(locks)
        used = charges(WITNESS_LEDGER) + charges(ledger)
        remaining = DEVELOPMENT_SECONDS - used
        if remaining < 120:
            raise RuntimeError('insufficient development time for startup and teardown')
        start = time.monotonic()
        append(ledger, dict(event='start', run=tag, action=action, arm=arm, utc=time.time(),
                            already_charged_seconds=used, remaining_seconds=remaining))
        previous_handler = signal.getsignal(signal.SIGALRM)

        def expired(_signum, _frame):
            raise TimeoutError('inclusive two-hour development allowance exhausted')

        signal.signal(signal.SIGALRM, expired)
        signal.setitimer(signal.ITIMER_REAL, max(1., remaining - 30.))
        try:
            common = dict(os.environ, CUDA_VISIBLE_DEVICES='0', OMP_NUM_THREADS='1',
                          MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', HF_HUB_OFFLINE='1',
                          TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1')
            if action == 'oracle':
                with (folder / 'oracle.log').open('w') as oracle_log:
                    proc = subprocess.Popen([sys.executable, '-Bu', str(HERE / 'chat_oracle.py'),
                                             '--peer-oracle', str(SCHEDULING / 'peer_oracle.json'),
                                             '--output', str(folder / 'chat-oracle.json')],
                                            env=common, stdout=oracle_log, stderr=subprocess.STDOUT)
                    try:
                        if proc.wait(timeout=min(600., remaining - 45.)):
                            raise RuntimeError('resident-chat reference generation failed')
                    finally:
                        stop(proc)
                metadata['complete'] = True
            else:
                if remote is None:
                    raise ValueError('staged CPU notebook environment is required')
                if action == 'trial':
                    if args.chat_oracle is None or not args.chat_oracle.exists():
                        raise ValueError('a frozen isolated resident-chat oracle is required')
                    subprocess.run(['scp', '-q', *SSH, folder / 'schedule.json',
                                    f'{args.host}:{remote}/schedule-{tag}.json'], check=True)
                    subprocess.run(['scp', '-q', *SSH, args.chat_oracle,
                                    f'{args.host}:{remote}/chat-oracle.json'], check=True)
                worker_port, proxy_port = free_port(), free_port()
                remote_port = int(subprocess.check_output(
                    ['ssh', *SSH, args.host, "python3 -c 'import socket; s=socket.socket(); "
                     "s.bind((\"127.0.0.1\",0)); print(s.getsockname()[1]); s.close()'"], text=True).strip())
                common.update(PYTHONPATH=os.pathsep.join(map(str, (RUNTIME, SCHEDULING, GRID, PREVIOUS))),
                              GRID_STUDY_RUNTIME=str(RUNTIME), GRID_STUDY_WIRE='stock',
                              GRID_STUDY_POLICY='drain' if arm == 'native' else 'selected',
                              GRID_STUDY_TRACE='0', GENIE_VMU_TEXT_CAP_GB='2',
                              DJINN_TEXT_FIT_POLICY='allocator', DJINN_PATCH_GRID='1',
                              DJINN_DEPLOYMENT_PROFILE='model-v1', DJINN_REQUIRE_NAMED_PROFILE='1',
                              DJINN_REQUEST_LIFETIME_V1='1', DJINN_SERIALIZE_GPU_EXECUTION='1',
                              DJINN_V1_ACTIVATION_DIRECTIVES='1', DJINN_LAST_POSITION_HEAD='0',
                              GENIE_DATA_BIND_HOST='127.0.0.1', GENIE_DATA_PORT=str(worker_port),
                              GENIE_CONTROL_PORT=str(worker_port + 1), GENIE_DISABLE_DIAGNOSTICS='true')
                with ExitStack() as owned:
                    worker_log = folder / 'worker.log'
                    worker_stream = owned.enter_context(worker_log.open('w'))
                    worker = subprocess.Popen([sys.executable, '-Bu', str(SCHEDULING / 'worker.py'),
                                               'native' if arm == 'native' else 'joint', str(worker_port)],
                                              env=common, stdout=worker_stream, stderr=subprocess.STDOUT)
                    owned.callback(stop, worker)
                    metadata['worker'] = wait_ready(worker, worker_log)
                    proxy_log = folder / 'proxy.log'
                    proxy_stream = owned.enter_context(proxy_log.open('w'))
                    proxy = subprocess.Popen([sys.executable, '-Bu', str(HERE / 'traffic_proxy.py'),
                                              '--listen', str(proxy_port), '--upstream', str(worker_port),
                                              '--output', str(folder / 'wire.jsonl')],
                                             stdout=proxy_stream, stderr=subprocess.STDOUT)
                    owned.callback(stop, proxy)
                    wait_proxy(proxy, proxy_log)
                    remote_env = dict(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                                      OPENBLAS_NUM_THREADS='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                                      PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=f'{remote}:{args.libs}/jupyter',
                                      HF_HUB_CACHE=args.libs + '/configs', GENIE_DATA_PORT=str(remote_port),
                                      GENIE_CONTROL_PORT=str(remote_port + 1))
                    command = ['env', *(k + '=' + v for k, v in remote_env.items()), CPU_PYTHON, '-Bu',
                               'fusion_notebook.py', arm, str(remote_port), '--output', tag + '.json',
                               '--alice-slots', str(args.alice_slots), '--peer-slots', str(args.peer_slots)]
                    if action == 'solo':
                        command += ['--solo']
                    else:
                        command += ['--schedule', 'schedule-' + tag + '.json', '--chat-oracle', 'chat-oracle.json']
                    client_stream = owned.enter_context((folder / 'client.log').open('w'))
                    client = subprocess.Popen(['ssh', *SSH, '-o', 'ExitOnForwardFailure=yes', '-R',
                                               f'127.0.0.1:{remote_port}:127.0.0.1:{proxy_port}', args.host,
                                               'cd ' + shlex.quote(remote) + ' && exec ' + shlex.join(command)],
                                              stdout=client_stream, stderr=subprocess.STDOUT)
                    owned.callback(stop, client)
                    import pynvml
                    pynvml.nvmlInit()
                    owned.callback(pynvml.nvmlShutdown)
                    device = pynvml.nvmlDeviceGetHandleByIndex(0)
                    while client.poll() is None:
                        if time.monotonic() - start > min(900., remaining - 45.):
                            raise TimeoutError('worker trial timed out')
                        memory = pynvml.nvmlDeviceGetMemoryInfo(device)
                        status = Path(f'/proc/{worker.pid}/status')
                        rss = None
                        if status.exists():
                            for line in status.read_text().splitlines():
                                if line.startswith('VmRSS:'):
                                    rss = int(line.split()[1]) * 1024
                        owners = [[item.pid, item.usedGpuMemory]
                                  for item in pynvml.nvmlDeviceGetComputeRunningProcesses(device)]
                        metadata['samples'].append(dict(worker_ns=time.monotonic_ns(), free=memory.free,
                                                        worker_rss=rss, owners=owners))
                        time.sleep(.25)
                    copied = subprocess.run(['scp', '-q', *SSH, f'{args.host}:{remote}/{tag}.json',
                                             str(folder / 'observations.json')])
                    if client.returncode or copied.returncode:
                        raise RuntimeError(f'CPU notebook failed: {folder / "client.log"}')
                    observations = json.loads((folder / 'observations.json').read_text())
                    if not observations.get('completed'):
                        raise RuntimeError('CPU notebook did not complete')
                releases = [line[8:] for line in worker_log.read_text().splitlines() if line.startswith('RELEASE ')]
                if len(releases) != 1:
                    raise RuntimeError('worker has no unique release receipt')
                metadata['release'] = json.loads(releases[0])
                wire = [json.loads(line) for line in (folder / 'wire.jsonl').read_text().splitlines()]
                if not wire or wire[-1]['event'] != 'final' or wire[-1]['active_connections']:
                    raise RuntimeError('traffic proxy did not drain')
                if arm != 'native' and metadata['release']['store']['entries'] != 0:
                    raise RuntimeError('worker retained session state after close')
                metadata['complete'] = True
            metadata['status'] = 'ok'
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous_handler)
            owners = gpu_processes()
            elapsed = time.monotonic() - start
            metadata.update(elapsed_s=elapsed, gpu_after=owners)
            (folder / 'trial.json').write_text(json.dumps(metadata, indent=2, allow_nan=False) + '\n')
            append(ledger, dict(event='end', run=tag, action=action, arm=arm, utc=time.time(),
                                seconds=elapsed, status=metadata['status'], owners=owners))
            if owners:
                raise RuntimeError(f'GPU owners remain after teardown: {owners}')
    print(json.dumps(dict(run=tag, action=action, arm=arm, seconds=metadata['elapsed_s'])), flush=True)
    return folder


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('oracle', 'solo', 'campaign'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--plan', type=Path)
    p.add_argument('--chat-oracle', type=Path)
    p.add_argument('--alice-slots', type=int, default=64)
    p.add_argument('--peer-slots', type=int, default=32)
    p.add_argument('--arms', default='retained,release,native',
                   help='development bring-up subset; complete pilots require all three')
    p.add_argument('--host', default='na1')
    p.add_argument('--libs', default='/tmp/djinn-a40-baselines.9FmGN6H0')
    args = p.parse_args()
    args.out = args.out.resolve()
    if args.out != (HERE / 'pilot-development').resolve():
        p.error('all development attempts must share the pilot-development budget ledger')
    if socket.gethostname().split('.')[0] != 'a402' or args.alice_slots < 1 or args.peer_slots < 1:
        p.error('an a402 worker and positive frontend slot count are required')
    selected = args.arms.split(',')
    if not selected or len(set(selected)) != len(selected) or any(
            arm not in ('retained', 'release', 'native') for arm in selected):
        p.error('--arms must list distinct retained, release, or native arms')

    def interrupted(signum, _frame):
        raise KeyboardInterrupt(f'launcher received signal {signum}')

    signal.signal(signal.SIGTERM, interrupted)
    if args.action == 'oracle':
        acquisition(args, 'oracle')
    else:
        remote = stage(args)
        if args.action == 'solo':
            acquisition(args, 'solo', arm='native', remote=remote)
        else:
            if args.plan is None or args.chat_oracle is None:
                p.error('campaign needs a frozen plan and resident-chat oracle')
            plans = json.loads(args.plan.read_text())['schedules']
            for plan in plans:
                arms = ['retained', 'release', 'native']
                rotation = (plan['block'] - 1) % len(arms)
                arms = arms[rotation:] + arms[:rotation]
                if plan['block'] % 2 == 0:
                    arms.reverse()
                for arm in (arm for arm in arms if arm in selected):
                    acquisition(args, 'trial', arm=arm, plan=plan, remote=remote)


if __name__ == '__main__':
    main()
