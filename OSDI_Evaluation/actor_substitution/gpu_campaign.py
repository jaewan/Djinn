"""Prospectively frozen, fail-closed Stage C acquisition orchestrator."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .contract import archive_source, capture_source_manifest, file_sha256, require


def occupancy():
    query = subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
    info = subprocess.run(['nvidia-smi','--query-gpu=name,uuid,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
    return dict(processes=query.stdout.strip(),gpu=info.stdout.strip(),time_ns=time.monotonic_ns())


def validate_resource_samples(samples, limits, name):
    for sample in samples:
        require(sample['peak_cuda_allocated_bytes'] <= limits['gpu_available_cap_bytes'],
                f'{name}: CUDA allocation exceeds frozen cap')
        require(sample['process_max_rss_bytes'] <= limits['endpoint_rss_cap_bytes'],
                f'{name}: worker RSS exceeds frozen cap')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--protocol',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    protocol=json.loads(args.protocol.read_text())
    require(protocol['status']=='FROZEN','protocol not frozen')
    expected=json.loads(Path(protocol['source_manifest']).read_text())
    require(capture_source_manifest(Path.cwd())==expected,'source differs before acquisition')
    args.output.mkdir(parents=True,exist_ok=False)
    archive_source(Path.cwd(),expected,args.output/'SOURCE.tar.gz')
    report=dict(status='running',protocol_sha256=file_sha256(args.protocol),source=expected,runs=[],started_ns=time.monotonic_ns())
    ledger=args.output/'CAMPAIGN.json'
    deadline=protocol.get('original_acquisition_started_ns',time.monotonic_ns())/1e9+protocol['acquisition_cap_seconds']
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(Path.cwd()),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONHASHSEED='0')
    env.pop('DJINN_ACTOR_GPU_DIAGNOSTIC',None)
    env.pop('DJINN_ACTOR_CLEAN_TIMING',None)
    env.pop('DJINN_ACTOR_ASYNC_CONTROL',None)
    def run(name,module,options):
        require(time.monotonic()<deadline,'acquisition cap exhausted')
        require(capture_source_manifest(Path.cwd())==expected,'source changed before run')
        before=occupancy()
        require(not before['processes'],'unrelated or undrained GPU process; stop')
        require('A40' in before['gpu'],'wrong GPU')
        command=['taskset','-c',protocol['cpu_affinity'],sys.executable,'-m',module,'--output',str(args.output/name),*options]
        row=dict(name=name,command=command,occupancy_before=before,started_ns=time.monotonic_ns(),status='running')
        report['runs'].append(row)
        ledger.write_text(json.dumps(report,indent=2)+'\n')
        with (args.output/(name+'.log')).open('w') as log:
            completed=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=min(600,max(1,deadline-time.monotonic())))
        row.update(returncode=completed.returncode,finished_ns=time.monotonic_ns(),occupancy_after=occupancy())
        row['source_unchanged']=capture_source_manifest(Path.cwd())==expected
        row['status']='passed' if completed.returncode==0 and row['source_unchanged'] else 'failed'
        ledger.write_text(json.dumps(report,indent=2)+'\n')
        require(row['status']=='passed',f'{name} failed; preserve outcome and stop')
        acquired=json.loads((args.output/name/'RESULTS.json').read_text())
        samples=([h['gpu_diagnostic'] for h in acquired['results']] if name.startswith('controls_')
                 else [acquired['gpu_diagnostic']] if name.startswith('diagnostic_') else [])
        validate_resource_samples(samples, protocol['resources'], name)
        require(not row['occupancy_after']['processes'],'endpoint did not release CUDA process')
        print(json.dumps(dict(run=name,status=row['status'])),flush=True)
    try:
        for arm in ('actor','djinn'):
            run('controls_'+arm,'OSDI_Evaluation.actor_substitution.gpu_controls',['--arm',arm])
        for nbytes in protocol['state_bytes']:
            for clients in protocol['clients']:
                for arm in ('actor','djinn'):
                    name=f'diagnostic_{nbytes}_{clients}_{arm}'
                    run(name,'OSDI_Evaluation.actor_substitution.gpu_lifecycle',[
                        '--arm',arm,'--bytes',str(nbytes),'--clients',str(clients),'--episodes','1','--warmups','0','--diagnostic'])
                for repetition in range(protocol['paired_repetitions']):
                    arms=('actor','djinn') if repetition%2==0 else ('djinn','actor')
                    for arm in arms:
                        name=f'timing_{nbytes}_{clients}_{repetition}_{arm}'
                        run(name,'OSDI_Evaluation.actor_substitution.gpu_lifecycle',[
                            '--arm',arm,'--bytes',str(nbytes),'--clients',str(clients),'--episodes','20','--warmups','3'])
        report['status']='acquired'
    except BaseException as error:
        report.update(status='INCONCLUSIVE_PHYSICAL_GATE',failure=str(error))
        raise
    finally:
        report['finished_ns']=time.monotonic_ns()
        report['final_occupancy']=occupancy()
        report['source_unchanged']=capture_source_manifest(Path.cwd())==expected
        ledger.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
