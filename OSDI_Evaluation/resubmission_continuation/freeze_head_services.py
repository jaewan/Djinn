"""Freeze the bounded R9-J public qualification before either GPU service runs."""
import argparse
import json
from pathlib import Path
import shlex
from evidence import REPO, digest, snapshot, verify, write_json


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--tag', default='v1')
    ap.add_argument('--cpu-gate', default='20260908_r9j_head_service_cpu_v1')
    ap.add_argument('--nn-gate', default='20260908_r9j_head_nn_cpu_v2')
    a = ap.parse_args()
    if not a.tag.isalnum(): raise ValueError('simple tag required')
    root = REPO / 'artifacts/resubmission'
    gates = [root / name for name in (a.cpu_gate, a.nn_gate)]
    for gate in gates:
        verify(gate)
        if json.loads((gate/'command.json').read_text())['returncode'] != 0: raise ValueError('failed CPU gate')
    here = Path(__file__).resolve().parent
    protocol = json.loads((here/'head_service_protocol.json').read_text())
    jobs = []
    for arm in ('djinn', 'nnsight'):
        for role, schedule in [('reference', 'layer'), ('run', 'layer'), ('run', 'all')]:
            name = f'20260908_r9j_head_{arm}_{role}_{schedule}_{a.tag}'
            capture = root/name
            python = protocol['nn_python'] if role == 'reference' and arm == 'nnsight' else '../.venv-a40-py311/bin/python'
            command = ['../.venv-a40-py311/bin/python', 'OSDI_Evaluation/resubmission_pilot/run_guarded.py',
                '--exclusive-host', '--timeout', '1500', '--log', str(root/f'20260908_r9j_head_gpu_logs_{a.tag}'/(name+'.log')),
                '--', python, str(here/'head_service.py'), role, '--arm', arm, '--schedule', schedule,
                '--mode', 'qualify', '--out', str(capture)]
            jobs.append({'name': name, 'capture': str(capture), 'arm': arm, 'role': role, 'schedule': schedule,
                'cmd': 'PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 '+shlex.join(command)})
    out = snapshot(a.out)
    write_json(out/'gates.json', [{'path': str(gate), 'manifest_sha256': digest(gate/'manifest.json')} for gate in gates])
    write_json(out/'planned_commands.json', jobs)
    print(json.dumps({'jobs': len(jobs), 'campaign': str(out)}))


if __name__ == '__main__': main()
