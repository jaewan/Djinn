"""Bounded repair regressions or predeclared development-only schedule screen."""
import argparse
import json
from pathlib import Path
import shlex
from evidence import REPO, digest, snapshot, verify, write_json


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage', choices=['regressions', 'schedule', 'pilot', 'confirmation'], required=True)
    ap.add_argument('--out', type=Path, required=True); ap.add_argument('--tag', default='v1')
    ap.add_argument('--selection', type=Path)
    ap.add_argument('--cpu-gate', default='20260908_r9j_head_service_cpu_v2')
    ap.add_argument('--qualification-gate', default='20260908_r9j_head_qualification_audit_v1')
    ap.add_argument('--pilot-gate', type=Path)
    a = ap.parse_args()
    if not a.tag.isalnum(): raise ValueError('simple tag required')
    root, here = REPO/'artifacts/resubmission', Path(__file__).resolve().parent
    gates = [root/a.cpu_gate, root/a.qualification_gate]
    for gate in gates: verify(gate)
    if json.loads((gates[0]/'command.json').read_text())['returncode'] != 0: raise ValueError('CPU gate')
    q = json.loads((gates[1]/'summary.json').read_text())
    if not q['qualified'] or not q['mutation_checks_pass']: raise ValueError('qualification gate')
    out = snapshot(a.out); jobs = []
    def add(label, args, **meta):
        name = f'20260908_r9j_{a.stage}_{label}_{a.tag}'; capture = root/name
        command = ['../.venv-a40-py311/bin/python', str(REPO/'OSDI_Evaluation/resubmission_pilot/run_guarded.py'),
            '--exclusive-host', '--timeout', '3000', '--log', str(root/f'20260908_r9j_{a.stage}_gpu_logs_{a.tag}'/(name+'.log')),
            '--', '../.venv-a40-py311/bin/python', *map(str, args), '--out', str(capture)]
        jobs.append({'name': name, 'capture': str(capture), **meta,
                     'cmd': 'PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 '+shlex.join(command)})
    if a.stage == 'regressions':
        protocol = json.loads((here/'headroom_protocol.json').read_text())
        resident = json.loads((here/'residency_protocol.json').read_text())
        protocol['packet'] = 'R9-J existing-behavior requalification, not a timing matrix'
        protocol['configurations'] = {'gpt2': {'djinn_sized': resident['configurations']['gpt2']['djinn_sized']},
            'opt': {'djinn_tail32_one': protocol['configurations']['opt']['djinn_tail32_one']}}
        protocol['arm_orders'] = {'gpt2': [['djinn_sized']], 'opt': [['djinn_tail32_one']]}
        protocol['contrasts'] = {}; protocol['initial_blocks'] = 1
        frozen = out/'protocol.json'; write_json(frozen, protocol)
        for kind, config, scope, reference in (
                ('gpt2', 'djinn_sized', '20260907_r9_scope_v1', '20260907_r9_gpt2_reference_v1'),
                ('opt', 'djinn_tail32_one', '20260907_r9_4_scope_v1', '20260907_r9_4_reference_v2')):
            add(kind, [here/'comparison_run.py', 'run', '--protocol', frozen, '--arm', 'djinn',
                '--configuration', config, '--mode', 'qualify', '--scope', root/scope, '--reference', root/reference], kind=kind)
        add('kv', [here/'kv_regression.py'], kind='kv')
    else:
        protocol = json.loads((here/'head_service_protocol.json').read_text())
        if a.stage == 'schedule':
            orders = protocol['schedule_screen']['orders']
        else:
            if a.selection is None: raise ValueError('independent schedule selection required')
            verify(a.selection)
            decision = json.loads((a.selection/'summary.json').read_text())
            if not decision['qualified']: raise ValueError('schedule acquisition not qualified')
            if a.stage == 'confirmation':
                if a.pilot_gate is None: raise ValueError('complete pilot gate required')
                verify(a.pilot_gate)
                if not json.loads((a.pilot_gate/'summary.json').read_text())['qualified']: raise ValueError('pilot gate failed')
                write_json(out/'pilot_identity.json', {'path': str(a.pilot_gate), 'manifest_sha256': digest(a.pilot_gate/'manifest.json')})
            orders = [[arm+':'+decision['selected_schedules'][arm] for arm in order]
                      for order in protocol['confirmation_orders' if a.stage == 'confirmation' else 'pilot_orders']]
            write_json(out/'selection_identity.json', {'path': str(a.selection), 'manifest_sha256': digest(a.selection/'manifest.json')})
        for block, order in enumerate(orders):
            for setting in order:
                arm, schedule = setting.split(':')
                add(f'{arm}_{schedule}_b{block}', [here/'head_service.py', 'run', '--arm', arm, '--schedule', schedule,
                    '--mode', 'schedule' if a.stage == 'schedule' else 'application'], arm=arm, schedule=schedule, block=block)
    write_json(out/'stage.json', {'stage': a.stage})
    write_json(out/'gates.json', [{'path': str(gate), 'manifest_sha256': digest(gate/'manifest.json')} for gate in gates])
    write_json(out/'planned_commands.json', jobs)
    print(json.dumps({'stage': a.stage, 'jobs': len(jobs), 'out': str(out)}))


if __name__ == '__main__': main()
