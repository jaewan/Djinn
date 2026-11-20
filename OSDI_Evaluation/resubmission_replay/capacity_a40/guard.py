"""Sampled resource guard for the fixed capacity runner; never kills foreign work."""
import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time
import psutil

try:
    from OSDI_Evaluation.resubmission_replay.capacity_a40.observe_host import _kv_bytes
except ImportError:  # run as a script from this directory
    from observe_host import _kv_bytes


GUARD_SCHEMA='a40-capacity-guard/2'
NVIDIA_SMI_TIMEOUT_S=20
CLEANUP_DEADLINE_S=120


class MonitorUnavailable(RuntimeError):
    """A resource probe did not answer. Unknown state is failure, never zero."""


def gpu_pids(timeout=NVIDIA_SMI_TIMEOUT_S):
    """Compute-app PIDs, or raise. A hung probe must not read as "no processes"."""
    try:
        s=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid',
                                   '--format=csv,noheader,nounits'],text=True,timeout=timeout)
    except (subprocess.SubprocessError,OSError) as exc:
        raise MonitorUnavailable(f'nvidia-smi compute-apps probe failed: {exc!r}') from exc
    return {int(x.strip()) for x in s.splitlines() if x.strip().isdigit()}


def process_identity(pid):
    """(pid, create_time) for a live process, else None.

    PIDs are reused. Recording the creation time is what lets a later
    observation tell OUR process from an unrelated one that inherited its
    number -- which otherwise both masks a foreign GPU process (it looks
    owned) and invites signalling a stranger.
    """
    try:
        return psutil.Process(pid).create_time()
    except (psutil.Error,OSError):
        return None


def owned_alive(owned):
    """Owned PIDs still running AS the process we recorded, not a reuse of it."""
    return {pid for pid,created in owned.items() if process_identity(pid)==created}


def bounded_teardown(*,owned,pgid,deadline_s=CLEANUP_DEADLINE_S,gpu_pids_fn=gpu_pids,
                     alive_fn=owned_alive,monotonic=time.monotonic,sleep=time.sleep,
                     escalate=None):
    """Wait a finite time for the owned tree and its GPU contexts to disappear.

    Runs on EVERY exit, including a leader that returned 0 while a child
    survived. A momentary empty PID list is not a completion fence, so the
    first observation is recorded separately from the eventual one: a capture
    that started dirty stays visibly dirty even if it later cleared.

    Escalation is only ever applied to the process group we created and to PIDs
    whose recorded creation time still matches. Nothing else is signalled.
    """
    report=dict(deadline_s=deadline_s,escalated=False,monitor_error=None)
    try:
        first_processes=sorted(alive_fn(owned))
        first_contexts=sorted(gpu_pids_fn()&set(owned))
    except MonitorUnavailable as exc:
        report.update(monitor_error=str(exc),cleared=False,
                      initial_processes=None,initial_gpu_contexts=None,
                      final_processes=None,final_gpu_contexts=None,waited_s=0.0)
        return report
    report.update(initial_processes=first_processes,initial_gpu_contexts=first_contexts)
    start=monotonic();processes,contexts=first_processes,first_contexts
    while (processes or contexts) and monotonic()-start<deadline_s:
        if not report['escalated'] and monotonic()-start>=deadline_s/2 and escalate is not None:
            # Only the group we created, plus identity-confirmed owned PIDs.
            escalate(pgid,set(processes))
            report['escalated']=True
        sleep(0.5)
        try:
            processes=sorted(alive_fn(owned));contexts=sorted(gpu_pids_fn()&set(owned))
        except MonitorUnavailable as exc:
            report.update(monitor_error=str(exc),cleared=False,final_processes=None,
                          final_gpu_contexts=None,waited_s=monotonic()-start)
            return report
    report.update(final_processes=processes,final_gpu_contexts=contexts,
                  waited_s=monotonic()-start,cleared=not processes and not contexts)
    return report


RSS_LIMIT_BYTES=112*2**30
COMMITTED_LIMIT_BYTES=20*2**30


def committed_bytes(pids):
    """Owned memory the host cannot simply drop: RSS minus clean pages.

    Raw RSS counts a mapped checkpoint's clean page cache as if it were a host
    commitment. Measured on the 2026-09-12 70B attempt, that was 110.89 GiB of
    the 111.97 GiB peak, against roughly 2.1 GiB actually committed, while host
    availability never fell below 120.15 GiB. Bounded host backing then made the
    distinction decisive rather than academic: it deliberately keeps the mapped
    checkpoint, so raw RSS stays high while committed memory collapses, and the
    raw-RSS rule scores the cheaper design worse.

    Returns (bytes, unreadable_pids). An unreadable process is reported, never
    counted as zero.
    """
    total,unreadable=0,[]
    for pid in pids:
        try:
            fields,missing=_kv_bytes(f'/proc/{pid}/smaps_rollup',
                                     ('Rss','Private_Clean','Shared_Clean'))
        except (FileNotFoundError,PermissionError,ProcessLookupError,OSError):
            unreadable.append(pid);continue
        if missing:
            unreadable.append(pid);continue
        total+=max(0,fields['Rss']-fields['Private_Clean']-fields['Shared_Clean'])
    return total,unreadable


def owned_swap_bytes(pids):
    """Swap actually holding OUR pages, from each process's VmSwap.

    The guard previously compared system-wide `swap_memory().used` against a
    growth budget, so anything else on the machine counted against this run. In
    the 2026-09-13 70B attempt our own processes held 150.0 MiB while the
    system-wide growth that refused the run was 256.2 MiB, and growth was
    recorded at t=95 s while this run was only hashing at 0.5 GiB RSS. Every
    other owned-memory rule in this guard is ownership-scoped; this one was not.

    Returns (bytes, unreadable_pids). Unreadable is reported, never zero.
    """
    total,unreadable=0,[]
    for pid in pids:
        try:
            fields,missing=_kv_bytes(f'/proc/{pid}/status',('VmSwap',))
        except (FileNotFoundError,PermissionError,ProcessLookupError,OSError):
            unreadable.append(pid);continue
        if missing:
            unreadable.append(pid);continue
        total+=fields['VmSwap']
    return total,unreadable


def violation(available, rss, swap_growth, foreign, *, committed=None,
              mode='raw-rss', committed_limit=COMMITTED_LIMIT_BYTES,
              owned_swap=None):
    """Resource refusals. `mode` selects WHICH owned-memory rule applies.

    The host-availability floor, swap-growth limit and foreign-process refusal
    are identical in both modes: those are what actually protect the machine and
    the run's isolation, and neither mode relaxes them.
    """
    if foreign: return 'foreign GPU process'
    if available<10*2**30: return 'host available below 10 GiB'
    if mode=='committed':
        if committed is None: return 'owned committed memory could not be read'
        if committed>committed_limit:
            return f'owned committed memory above {committed_limit/2**30:.0f} GiB'
    elif rss>RSS_LIMIT_BYTES:
        return 'owned RSS above 112 GiB'
    # Prefer what THIS run put in swap. System-wide growth remains the fallback
    # for a capture that cannot read its own processes, and is still a genuine
    # signal that the host is under pressure -- but it is not evidence that we
    # caused it, so it must not be the thing that refuses us when we can tell.
    if owned_swap is not None:
        if owned_swap>256*2**20: return 'owned swap above 256 MiB'
    elif swap_growth>256*2**20:
        return 'host swap growth above 256 MiB'
    return None


def _capture_out(args):
    """The --out the runner was given, so a guard cannot be paired with a
    capture it never launched."""
    for i,x in enumerate(args):
        if x=='--out' and i+1<len(args): return str(Path(args[i+1]).resolve())
        if x.startswith('--out='): return str(Path(x.split('=',1)[1]).resolve())
    return None


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--log-dir',required=True)
    p.add_argument('--timeout-s',type=int,default=3600)
    p.add_argument('--runner',choices=['native','public'],default='native')
    # Default is the unchanged historical rule. "committed" is for a labelled
    # correctness diagnostic, not for a comparison: it never becomes the rule a
    # published comparison uses without being frozen for both arms first.
    p.add_argument('--limit-mode',choices=['raw-rss','committed'],default='raw-rss')
    p.add_argument('--committed-limit-gib',type=float,default=COMMITTED_LIMIT_BYTES/2**30)
    p.add_argument('--contract')
    p.add_argument('--contract-sha256')
    p.add_argument('args',nargs=argparse.REMAINDER)
    a=p.parse_args()
    args=a.args[1:] if a.args[:1]==['--'] else a.args
    log=Path(a.log_dir); log.mkdir(parents=True,exist_ok=False)
    try:
        from .acquisition_contract import load, guard_preflight, write_binding, verify_sources, GUARD_POLICY, public_host_environment
    except ImportError:
        from acquisition_contract import load, guard_preflight, write_binding, verify_sources, GUARD_POLICY, public_host_environment
    contract = None
    if a.contract is not None or a.contract_sha256 is not None:
        if a.contract is None:
            raise ValueError('CONTRACT_PATH_REQUIRED')
        if any(arg == '--contract' or arg.startswith('--contract=')
               or arg == '--contract-sha256' or arg.startswith('--contract-sha256=') for arg in args):
            raise ValueError('CONTRACT_RUNNER_OVERRIDE_REFUSED')
        contract = load(a.contract, a.contract_sha256)
        observation_mode = guard_preflight(contract, a.runner, args, mode=a.limit_mode,
            effective_limit_bytes=RSS_LIMIT_BYTES if a.limit_mode == 'raw-rss' else int(a.committed_limit_gib*2**30),
            timeout_s=a.timeout_s)
        write_binding(log, contract, a.runner, observation_mode)
        args = [*args, '--contract', str(Path(a.contract).resolve()), '--contract-sha256', a.contract_sha256]
    source=log/'executed_source';source.mkdir()
    hashes={}
    for path in sorted(Path(__file__).parent.glob('*')):
        if path.suffix in {'.py','.md'}:
            shutil.copyfile(path,source/path.name)
            hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    (log/'source_hashes.json').write_text(json.dumps(hashes,indent=2))
    locks=Path('/tmp/djinn-resource-locks');locks.mkdir(exist_ok=True)
    with ExitStack() as stack:
        for name in ['host-performance.lock','gpu0.lock','gpu0-a40.lock']:
            f=stack.enter_context((locks/name).open('a'))
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if gpu_pids(): raise RuntimeError('GPU occupied before launch')
        if psutil.virtual_memory().available<14*2**30:
            raise RuntimeError('insufficient initial host headroom')
        base_swap=psutil.swap_memory().used
        runner = 'run.py' if a.runner == 'native' else 'public_qualification.py'
        runner_path=Path(__file__).with_name(runner)
        cmd=[sys.executable,str(runner_path),*args]
        (log/'command.json').write_text(json.dumps(cmd))
        output=stack.enter_context((log/'process.log').open('w'))
        samples=stack.enter_context((log/'samples.jsonl').open('w'))
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',
                 TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8')
        if contract is not None and a.runner == 'public':
            env.pop('DJINN_HOST_PAYLOAD_LIMIT_BYTES', None)
            env.update(public_host_environment(contract))
        start=time.monotonic(); failure=None; last_sample_elapsed=0.0
        proc=subprocess.Popen(cmd,stdout=output,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        # pid -> creation time. Identity, not just a number: see process_identity.
        owned={proc.pid:process_identity(proc.pid)}
        try:
            while proc.poll() is None:
                try:
                    leader=psutil.Process(proc.pid)
                    processes=[leader]+leader.children(recursive=True)
                except (psutil.Error,OSError) as exc:
                    # The leader is supposedly running and we cannot see it.
                    # Reporting 0 RSS here would turn a blind guard into a
                    # passing one.
                    failure=f'owned process tree unreadable: {exc!r}';break
                for x in processes: owned.setdefault(x.pid,process_identity(x.pid))
                rss=0;rss_unknown=0
                for x in processes:
                    try:rss+=x.memory_info().rss
                    except (psutil.Error,OSError):rss_unknown+=1
                # Always measured, in both modes, so captures stay comparable.
                pids=[x.pid for x in processes]
                committed,committed_unreadable=committed_bytes(pids)
                if committed_unreadable: committed=None
                owned_swap,swap_unreadable=owned_swap_bytes(pids)
                if swap_unreadable: owned_swap=None
                available=psutil.virtual_memory().available
                swap=psutil.swap_memory().used-base_swap
                try:
                    # A PID we recorded that is now somebody else is NOT ours,
                    # so it can no longer launder a foreign process into the
                    # owned set.
                    foreign=gpu_pids()-owned_alive(owned)
                    gpu_mem=subprocess.check_output(
                        ['nvidia-smi','--query-gpu=memory.used,memory.total',
                         '--format=csv,noheader,nounits'],text=True,
                        timeout=NVIDIA_SMI_TIMEOUT_S).strip()
                except (MonitorUnavailable,subprocess.SubprocessError,OSError) as exc:
                    failure=f'resource monitoring unavailable: {exc!r}';break
                elapsed=time.monotonic()-start
                samples.write(json.dumps(dict(elapsed_s=elapsed,owned_rss=rss,
                    rss_unreadable_processes=rss_unknown,
                    owned_committed=committed,
                    committed_unreadable_processes=sorted(committed_unreadable),
                    owned_swap=owned_swap,
                    swap_unreadable_processes=sorted(swap_unreadable),
                    available=available,swap_growth=swap,foreign_gpu_pids=sorted(foreign),
                    device_used_total_mib=gpu_mem))+'\n')
                samples.flush()
                failure=violation(available,rss,swap,foreign,committed=committed,
                                  mode=a.limit_mode,
                                  committed_limit=int(a.committed_limit_gib*2**30),
                                  owned_swap=owned_swap)
                if rss_unknown: failure=failure or f'{rss_unknown} owned processes unreadable'
                if contract is not None and elapsed-last_sample_elapsed > contract['guard']['max_sample_gap_s']:
                    failure=failure or 'prospective monitoring sample gap exceeded'
                last_sample_elapsed=elapsed
                if elapsed>a.timeout_s:failure='deadline exceeded'
                if failure:break
                time.sleep(1)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL);proc.wait(timeout=10)

        def escalate(pgid,_pids):
            # The session we created, and nothing else. Never a bare PID: it
            # may already have been reused by somebody else's process.
            try: os.killpg(pgid,signal.SIGKILL)
            except OSError: pass

        execution_elapsed_s=time.monotonic()-start
        if contract is not None:
            if execution_elapsed_s > contract['guard']['timeout_s']:
                failure=failure or 'prospective execution deadline exceeded'
            if execution_elapsed_s-last_sample_elapsed > contract['guard']['max_sample_gap_s']:
                failure=failure or 'prospective final monitoring gap exceeded'
            try:
                verify_sources(contract, a.runner)
            except ValueError as exc:
                failure=failure or str(exc)
        # Runs even when the leader returned 0: a successful leader can leave a
        # child holding a CUDA context.
        teardown=bounded_teardown(owned=owned,pgid=proc.pid,escalate=escalate)
        report=dict(schema=GUARD_SCHEMA,runner=a.runner,runner_path=str(runner_path),
                    limit_mode=a.limit_mode,
                    rss_limit_bytes=RSS_LIMIT_BYTES,
                    committed_limit_bytes=int(a.committed_limit_gib*2**30),
                    runner_sha256=hashlib.sha256(runner_path.read_bytes()).hexdigest(),
                    command=cmd,args=args,log_dir=str(log.resolve()),
                    capture_out=_capture_out(args),
                    source_hashes=hashes,
                    requested_timeout_s=a.timeout_s,
                    execution_elapsed_s=execution_elapsed_s,
                    monitoring_policy=dict(GUARD_POLICY,
                        max_sample_gap_s=contract['guard']['max_sample_gap_s'] if contract is not None else None),
                    contract_sha256=a.contract_sha256,
                    returncode=proc.returncode,failure=failure,
                    elapsed_s=time.monotonic()-start,teardown=teardown,
                    owned_gpu_remaining=teardown.get('final_gpu_contexts') or [],
                    owned_gpu_remaining_initial=teardown.get('initial_gpu_contexts'),
                    status='PASS' if (not failure and proc.returncode==0
                                      and teardown.get('cleared') is True) else 'FAILED')
        (log/'guard.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
        if contract is not None:
            try:
                from .acquisition_contract import seal_prospective_capture
            except ImportError:
                from acquisition_contract import seal_prospective_capture
            seal_prospective_capture(log)
        return 0 if report['status']=='PASS' else 1


if __name__=='__main__':raise SystemExit(main())
