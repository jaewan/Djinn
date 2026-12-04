"""Run the four matched dispatch arms and audit each completed episode set."""
import json
from pathlib import Path
import subprocess
import sys

from score import dispatch, ledger, qualification, witness

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'


def main():
    _, runs = ledger(OUT)
    qualification(runs['qualification', 'djinn', '24', ''])
    witness(runs['witness', 'djinn', '24', 'retain'])
    protocol = json.loads((HERE / 'inputs/quality-power-protocol.json').read_text())
    docs = json.loads((HERE / 'inputs/quality-dev.json').read_text())['documents']
    for arm, mode in (('djinn', 'serial'), ('hf', 'serial'),
                      ('hf', 'concurrent'), ('djinn', 'concurrent')):
        key = ('dispatch', arm, '24', mode)
        if key not in runs:
            print('running dispatch', arm, mode, flush=True)
            subprocess.run([sys.executable, '-Bu', str(HERE / 'launch.py'), str(OUT), 'dispatch', arm,
                            '--budget', '24', '--variant', mode, '--stage', 'dispatch'], check=True)
            _, runs = ledger(OUT)
        result = dispatch(runs[key], protocol, docs)
        print(arm, mode, 'joint', result['joint'], 'of', result['episodes'],
              'worker collisions', len(result['bottlenecks']), flush=True)
    subprocess.run([sys.executable, str(HERE / 'score.py'), '--output', str(OUT / 'score.json')], check=True)
    print('dispatch arms completed', flush=True)


if __name__ == '__main__':
    main()
