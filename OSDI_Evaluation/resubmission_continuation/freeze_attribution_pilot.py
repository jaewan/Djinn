"""Freeze the complete R9-F1 timing order after all 16 qualified configurations."""
import argparse
import json
from pathlib import Path
import shlex
from evidence import REPO, snapshot, verify, digest, write_json
from attribution_audit import CRITICAL


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--qualification', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); verify(a.qualification)
    qualified = json.loads((a.qualification / 'summary.json').read_text())
    if not qualified['qualified'] or len(qualified['arms']) != 16: raise ValueError('full qualification required')
    for arm in qualified['arms']:
        for source, value in arm['sources'].items():
            if digest(source) != value: raise ValueError('execution source changed since qualification: ' + source)
    protocol = json.loads(Path(__file__).with_name('attribution_protocol.json').read_text())
    out = snapshot(a.out); jobs = []
    mapping = {(r['environment']['model'], r['environment']['frontend'], r['environment']['policy']): r for r in qualified['arms']}
    base = [tuple(x.split('/')) for x in protocol['base_configuration_order']]
    for block in range(3):
        order = base if block == 0 else list(reversed(base)) if block == 1 else base[4:] + base[:4]
        for model in protocol['model_kinds']:
            for frontend, policy in order:
                arm = mapping[model, frontend, policy]
                name = f'20260907_r9f1_pilot_{model}_{frontend}_{policy}_b{block}_v1'
                capture = 'artifacts/resubmission/' + name
                command = ['../.venv-a40-py311/bin/python', 'OSDI_Evaluation/resubmission_pilot/run_guarded.py',
                    '--exclusive-host', '--timeout', '2400', '--log', 'artifacts/resubmission/20260907_r9f1_gpu_logs_v1/' + name + '.log',
                    '--', '../.venv-a40-nnsight-py313-20260818/bin/python',
                    'OSDI_Evaluation/resubmission_continuation/attribution_run.py',
                    '--scope', arm['inputs']['scope']['path'], '--reference', arm['inputs']['reference']['path'],
                    '--out', capture, '--frontend', frontend, '--policy', policy, '--mode', 'pilot', '--block', str(block)]
                jobs.append({'name': name, 'model': model, 'frontend': frontend, 'policy': policy,
                    'block': block, 'capture': capture, 'qualification': arm['path'],
                    'cmd': 'PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ' + shlex.join(command)})
    write_json(out / 'qualification.json', {'path': str(a.qualification), 'sha256': digest(a.qualification / 'manifest.json')})
    write_json(out / 'planned_commands.json', jobs)
    # Executor seals the parent after recording every command and guard exit.
    print(json.dumps({'jobs': len(jobs), 'out': str(out)}))


if __name__ == '__main__': main()
