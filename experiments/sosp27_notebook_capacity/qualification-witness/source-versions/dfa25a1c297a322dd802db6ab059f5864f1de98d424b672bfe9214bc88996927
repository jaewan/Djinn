"""Continue the paired feature study, validating every completed arm."""
import json
from pathlib import Path
import subprocess
import sys

from score import ledger, quality, qualification, witness

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'


def validate():
    _, runs = ledger(OUT)
    qualification(runs['qualification', 'djinn', '24', ''])
    witness(runs['witness', 'djinn', '24', 'retain'])
    protocol = json.loads((HERE / 'inputs/quality-protocol.json').read_text())
    docs = json.loads((HERE / 'inputs/quality-dev.json').read_text())['documents']
    measured = {}
    for key, run in runs.items():
        if key[0] == 'quality':
            measured[key] = quality(run, protocol, docs)
    for budget in ('24', 'full'):
        base, candidate = (('quality', 'djinn', budget, mode) for mode in ('baseline', 'retain'))
        if base in measured and candidate in measured:
            assert measured[base]['digests'] == measured[candidate]['digests'], 'paired outputs differ'
    return runs


def main():
    runs = validate()
    revision = subprocess.check_output(['git', '-C', str(HERE), 'rev-parse', 'HEAD'], text=True).strip()
    schedule = [('quality', '24', 'retain'), ('quality', 'full', 'retain'),
                ('quality', 'full', 'baseline'), ('guardrails', '24', 'baseline'),
                ('guardrails', '24', 'retain')]
    for action, budget, variant in schedule:
        key = (action, 'djinn', budget, variant)
        if key in runs:
            manifest = json.loads((runs[key] / 'runtime-source.json').read_text())
            if variant == 'baseline' or manifest['base'] == revision:
                continue
        print('running', action, budget, variant, flush=True)
        subprocess.run([sys.executable, '-Bu', str(HERE / 'launch.py'), str(OUT), action,
                        'djinn', '--budget', budget, '--variant', variant, '--stage', 'features'], check=True)
        runs = validate()
    print('feature arms completed', flush=True)


if __name__ == '__main__':
    main()
