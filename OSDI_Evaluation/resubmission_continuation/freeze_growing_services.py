"""Freeze symmetric R9-L qualification or a complete five-by-four comparison."""
import argparse
import json
from pathlib import Path
import shlex
from evidence import REPO, digest, snapshot, verify, write_json


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage', choices=['qualify', 'application'], required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--tag', default='v1')
    ap.add_argument('--cpu-gate', type=Path, required=True)
    ap.add_argument('--nn-gate', type=Path, required=True)
    ap.add_argument('--qualification', type=Path)
    ap.add_argument('--qualification-gate', type=Path)
    a = ap.parse_args()
    if not a.tag.isalnum(): raise ValueError('simple tag required')
    for gate in (a.cpu_gate, a.nn_gate):
        verify(gate)
        if json.loads((gate/'command.json').read_text())['returncode'] != 0: raise ValueError('CPU gate failed')
    here, root = Path(__file__).resolve().parent, REPO/'artifacts/resubmission'
    if a.stage == 'qualify':
        p = json.loads((here/'head_service_protocol.json').read_text())
        p.update(schema='r9l-head-service/1', schedules=['all', 'growing'],
            qualification_campaign=str(a.out.resolve()),
            application_orders=[['djinn:all','nnsight:growing','djinn:growing','nnsight:all'],
                ['nnsight:all','djinn:growing','nnsight:growing','djinn:all'],
                ['djinn:growing','djinn:all','nnsight:all','nnsight:growing'],
                ['nnsight:growing','nnsight:all','djinn:all','djinn:growing'],
                ['djinn:all','nnsight:all','nnsight:growing','djinn:growing']],
            capture_policy='Qualification retains every donor/prefix to observe restore sets; timed fixed map retains prefix0, timed growing map every original prefix. Confirmation always fixed. All captures, selection and closes charged.',
            interpretation='R9-L common scheduling optimization, not unique algorithm or memory-pressure evidence. All four predeclared contrasts; no post-hoc best-arm selection.',
            promotion='Five complete fresh-process four-arm blocks, all sources/profiles bound to qualification and all numerical/task/resource gates. Report loss and variation; no unconditional speedup/core promotion.')
        p['precision']['growing_oracle'] = 'Independent cold fixed replay: complete final score margins within unchanged0.05-nat scientific resolution. Fixed/default and all confirmation complete tensors remain exact.'
        p.pop('schedule_screen'); p.pop('pilot_orders'); p.pop('confirmation_orders')
        orders = None
    else:
        if a.qualification is None or a.qualification_gate is None: raise ValueError('qualification required')
        verify(a.qualification); verify(a.qualification_gate)
        q = json.loads((a.qualification_gate/'summary.json').read_text())
        if not q['qualified'] or not q['mutation_checks_pass']: raise ValueError('public qualification failed')
        p = json.loads((a.qualification/'protocol.json').read_text())
        if Path(p['qualification_campaign']).resolve() != a.qualification.resolve(): raise ValueError('qualification identity')
        orders = p['application_orders']
    out = snapshot(a.out)
    frozen = out/'protocol.json'; write_json(frozen, p)
    jobs = []
    def add(arm, schedule, role='run', block=None):
        label = f'{arm}_{role}_{schedule}' + ('' if block is None else f'_b{block}')
        name = f'20260908_r9l_{a.stage}_{label}_{a.tag}'; capture = root/name
        python = p['nn_python'] if role == 'reference' and arm == 'nnsight' else '../.venv-a40-py311/bin/python'
        cmd = ['../.venv-a40-py311/bin/python', str(REPO/'OSDI_Evaluation/resubmission_pilot/run_guarded.py'),
            '--exclusive-host', '--timeout', '1800', '--log', str(root/f'20260908_r9l_{a.stage}_logs_{a.tag}'/(name+'.log')),
            '--', python, str(here/'head_service.py'), role, '--arm', arm, '--schedule', schedule,
            '--mode', a.stage, '--protocol', str(frozen), '--out', str(capture)]
        jobs.append(dict(name=name, capture=str(capture), arm=arm, schedule=schedule, role=role, block=block,
            cmd='PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 '+shlex.join(cmd)))
    if orders is None:
        for arm in ('djinn', 'nnsight'):
            add(arm, 'all', 'reference')
            for schedule in p['schedules']: add(arm, schedule)
    else:
        for block, order in enumerate(orders):
            for setting in order: add(*setting.split(':'), block=block)
    write_json(out/'stage.json', {'stage': a.stage, 'qualification_campaign': p['qualification_campaign']})
    gates = [a.cpu_gate, a.nn_gate]+([a.qualification_gate] if a.qualification_gate else [])
    write_json(out/'gates.json', [{'path': str(g), 'manifest_sha256': digest(g/'manifest.json')} for g in gates])
    write_json(out/'planned_commands.json', jobs)
    print(json.dumps({'stage': a.stage, 'jobs': len(jobs), 'out': str(out)}))


if __name__ == '__main__': main()
