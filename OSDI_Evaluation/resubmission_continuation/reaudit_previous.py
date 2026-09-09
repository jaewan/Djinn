"""Recheck the original complete campaign and mutate its aggregate in memory."""
import argparse
import copy
import json
from pathlib import Path
from comparison_reduce import reduce_arm, aggregate
from evidence import snapshot, seal, write_json, verify, digest


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--original', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True); a = ap.parse_args()
    verify(a.original); old = json.loads((a.original / 'summary.json').read_text())
    out = snapshot(a.out)
    pairs = [reduce_arm(Path(x['path'])) for x in old['arms']]
    protocol = json.loads((Path(old['arms'][0]['path']) / 'comparison_protocol.json').read_text())
    result = aggregate(pairs, protocol)
    controls = []
    for name in ('missing_arm', 'missing_block', 'missing_model', 'duplicate', 'extra', 'mixed_mode', 'mixed_protocol', 'mixed_inputs'):
        mutant = copy.deepcopy(pairs)
        if name == 'missing_arm': mutant.pop()
        elif name == 'missing_block': mutant = [p for p in mutant if p[0]['block'] != 2]
        elif name == 'missing_model': mutant = [p for p in mutant if p[0]['model'] != 'opt']
        elif name == 'duplicate': mutant[-1] = copy.deepcopy(mutant[0])
        elif name == 'extra': mutant.append(copy.deepcopy(mutant[0]))
        elif name == 'mixed_mode': mutant[-1][0]['mode'] = 'qualify'
        elif name == 'mixed_protocol': mutant[-1][0]['protocol_sha256'] = 'changed'
        elif name == 'mixed_inputs': mutant[-1][0]['inputs']['scope']['manifest_sha256'] = 'changed'
        reduced = aggregate(mutant, protocol)
        controls.append({'name': name, 'rejected': not reduced['qualified'] and not reduced['contrasts']})
    for before, after in zip(old['contrasts'], result['contrasts']):
        assert before['geomean'] == after['geomean']
    result.update(original={'path': str(a.original), 'sha256': digest(a.original / 'manifest.json')}, aggregate_mutations=controls)
    result['qualified'] = result['qualified'] and all(c['rejected'] for c in controls)
    write_json(out / 'summary.json', result); seal(out)
    print(json.dumps({'qualified': result['qualified'], 'arms': len(pairs), 'rows': sum(len(x['rows']) for x, _ in pairs), 'controls': controls}))
    return 0 if result['qualified'] else 2


if __name__ == '__main__': raise SystemExit(main())
