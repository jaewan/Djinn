"""Recompute qualification from saved tensors and visits, never producer PASS flags."""
import argparse
import json
from pathlib import Path
import torch

from evidence import verify, write_json

UPDATES = ('identity', 'donor_all_channels', 'donor_first_half_channels')


def equal_tree(a, b):
    if torch.is_tensor(a):
        return torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal_tree(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(equal_tree(x, y) for x, y in zip(a, b))
    return a == b


def reduce_case(row, payload, *, cut, length, layers, vocab, tolerance):
    checks = {}
    shape = (1, length, vocab)

    def matches(a, b):
        return (torch.is_tensor(a) and torch.is_tensor(b) and tuple(a.shape) == shape
                and a.shape == b.shape and a.dtype == b.dtype
                and bool(torch.isfinite(a).all() and torch.isfinite(b).all())
                and bool(torch.allclose(a, b, atol=tolerance['atol'], rtol=tolerance['rtol'])))

    checks['native_repeat'] = equal_tree(payload['native_initial'], payload['native_repeat'])
    checks['capture_output'] = matches(payload['capture_output'], payload['native_initial'])
    checks['captured_hidden'] = equal_tree(payload['state_before']['hidden'], payload['native_hidden'])
    checks['B_output'] = matches(payload['B_output'], payload['native_B'])
    checks['full_visits'] = all(row['visits'][name] == list(range(layers)) for name in ('capture', 'B'))
    for update in UPDATES:
        checks['output_' + update] = matches(payload['actual'][update], payload['reference'][update])
        checks['state_unchanged_' + update] = equal_tree(payload['state_after'][update], payload['state_before'])
        checks['suffix_visits_' + update] = row['visits'][update] == list(range(cut + 1, layers))
        if update != 'identity':
            checks['sensitivity_' + update] = not equal_tree(payload['reference'][update], payload['reference']['identity'])
    checks['parked_state'] = row['parked']['checkpoints'] == 1 and row['parked']['host_bytes'] > 0 and row['parked']['device_bytes'] == 0
    checks['close_empty'] = row['closed'] == {'checkpoints': 0, 'host_bytes': 0, 'device_bytes': 0}
    checks['stale_refused'] = row['stale_error_type'] == 'KeyError'
    checks['foreign_refused'] = row['foreign_error_type'] == 'PermissionError'
    return checks


def reduce_capture(out):
    out = Path(out)
    # While producing the first reduction, manifest is not sealed yet; later
    # command-line reductions require a verified seal before entering here.
    result = json.loads((out / 'result.json').read_text())
    protocol = json.loads((out / 'protocol.json').read_text())
    cases = json.loads((out / 'cases.json').read_text())
    tiny = result['mode'] == 'tiny'
    if tiny:
        expected = {(arch, seed, cut) for arch in protocol['tiny']['architectures']
                    for seed in protocol['tiny']['seeds'] for cut in protocol['tiny']['cuts_zero_based']}
        tol = protocol['numerical_contract']['tiny_cpu']
    else:
        expected = {('gpt2', case_id, cut) for case_id in protocol['case_ids'] for cut in protocol['cuts_zero_based']}
        tol = protocol['numerical_contract']['gpt2_gpu']
    observed = [(r['architecture'], r['case_id'], r['cut']) for r in result['rows']]
    output = {'scope': 'R9-1 independent reference + local retained baseline, not Djinn',
              'coverage': len(observed) == len(expected) and set(observed) == expected,
              'completed': result['completed'], 'rows': []}
    for row in result['rows']:
        key = (row['architecture'], row['case_id'], row['cut'])
        try:
            if key not in expected:
                raise ValueError('unexpected case/cut')
            payload = torch.load(out / row['tensors'], map_location='cpu', weights_only=True)
            length = len(protocol['tiny']['recipient_ids']) if tiny else len(cases[row['case_id']]['corrupt_ids'])
            checks = reduce_case(row, payload, cut=row['cut'], length=length, layers=3 if tiny else 12,
                                 vocab=128 if tiny else 50257, tolerance=tol)
            output['rows'].append({'key': list(key), 'checks': checks, 'passed': all(checks.values())})
        except (KeyError, ValueError, TypeError, OSError, RuntimeError) as exc:
            output['rows'].append({'key': list(key), 'passed': False, 'error': repr(exc)})
    output['qualified'] = output['completed'] and output['coverage'] and all(r['passed'] for r in output['rows'])
    return output


def reduce_wire_case(row, values, reference, *, cut, length):
    checks = {}
    for name in ('donor', 'capture', 'B') + UPDATES:
        target = reference['reference'][name] if name in UPDATES else reference['native_initial' if name == 'capture' else 'native_B']
        actual = values[name]
        checks['output_' + name] = (torch.is_tensor(actual) and tuple(actual.shape) == (1, length, 50257)
            and actual.dtype == target.dtype and actual.shape == target.shape
            and bool(torch.isfinite(actual).all()) and torch.equal(actual, target))
        checks['visits_' + name] = row['visits'][name] == list(range(cut + 1, 12) if name in UPDATES else range(12))
    parked, closed = row['observations']['parked'], row['observations']['closed']
    checks['parked'] = parked['checkpoints'] == 1 and parked['host_bytes'] > 0 and parked['device_bytes'] == 0
    checks['closed'] = all(closed[k] == 0 for k in ('checkpoints', 'host_bytes', 'device_bytes', 'donor_entries', 'donor_host_bytes'))
    return checks


def reduce_wire_capture(out, reference):
    out, reference = Path(out), Path(reference)
    result = json.loads((out / 'result.json').read_text())
    protocol = json.loads((reference / 'protocol.json').read_text())
    cases = json.loads((reference / 'cases.json').read_text())
    expected = {(i, cut) for i in protocol['case_ids'] for cut in protocol['cuts_zero_based']}
    observed = [(r['case_id'], r['cut']) for r in result['rows']]
    reduction = {'scope': 'R9-1 capable baseline socket only; not Djinn',
        'coverage': len(observed) == len(expected) and set(observed) == expected,
        'client_gpu_free': result['client_visible_gpus'] == 0, 'completed': result['completed'], 'rows': []}
    for row in result['rows']:
        key = (row['case_id'], row['cut'])
        try:
            if key not in expected:
                raise ValueError('unexpected case')
            values = torch.load(out / row['tensors'], map_location='cpu', weights_only=True)
            target = torch.load(reference / f'gpt2_{key[0]:02d}_{key[1]:02d}.pt', map_location='cpu', weights_only=True)
            checks = reduce_wire_case(row, values, target, cut=key[1], length=len(cases[key[0]]['corrupt_ids']))
            reduction['rows'].append({'key': list(key), 'checks': checks, 'passed': all(checks.values())})
        except (KeyError, ValueError, TypeError, OSError, RuntimeError) as exc:
            reduction['rows'].append({'key': list(key), 'passed': False, 'error': repr(exc)})
    reduction['qualified'] = (reduction['coverage'] and reduction['completed'] and reduction['client_gpu_free']
                              and all(r['passed'] for r in reduction['rows']))
    return reduction


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--capture', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True, help='new reduction file, outside sealed capture')
    args = ap.parse_args()
    verify(args.capture)
    reduction = reduce_capture(args.capture)
    write_json(args.out, reduction)
    print(json.dumps({k: v for k, v in reduction.items() if k != 'rows'}))
    raise SystemExit(0 if reduction['qualified'] else 2)
