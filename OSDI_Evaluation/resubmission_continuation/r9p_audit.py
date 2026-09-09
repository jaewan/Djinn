"""Independent reduction of the P0 witness tensors and mutated controls.

No producer/runtime imports. The expected weight is derived from the frozen
fixture, never from the producer's expected tensor or its PASS flags.
"""
import argparse
import copy
import json
from pathlib import Path

import torch

from evidence import REPO, digest, seal, snapshot, verify, write_json


def reduce(protocol, result, payloads):
    rows = result['rows']
    if not result['completed'] or [r['arm'] for r in rows] != protocol['arm_order']:
        raise ValueError('incomplete/wrong arm sequence')
    if [r['index'] for r in rows] != list(range(4)) or len({r['payload'] for r in rows}) != 4:
        raise ValueError('missing/duplicate arm')
    for row in rows:
        payload = payloads[row['payload']]
        witness, output = payload['witness'], payload['next_output']
        shape = (protocol['dimension'],) * 2
        for value in (witness, output):
            if tuple(value.shape) != shape or value.dtype != torch.float32 or not torch.isfinite(value).all():
                raise ValueError('witness/output tensor geometry or finiteness')
        current = row['arm'] == 'current'
        if row['pending_after_guard_release'] is not (not current):
            raise ValueError('wrong issued-read completion observation')
        expected_weight = float(protocol['failed_layer'] + 1) if current else 2.0
        if not torch.equal(witness, torch.full_like(witness, expected_weight)):
            raise ValueError('witness bytes contradict the expected slot reader')
        if row['witness_unique'] != [expected_weight] or row['witness_equal'] is not current:
            raise ValueError('witness metadata disagrees with bytes')
        if not torch.equal(output, torch.full_like(output, sum(range(1, protocol['model_layers'] + 1)))):
            raise ValueError('subsequent request smoke failed')
        if (row['visits_A'] != [0, 1, 2] or row['visits_B'] != [0, 1, 2, 3]
                or row['streamed_blocks'] != [1, 2, 3] or row['ring_bytes'] != protocol['ring_bytes']):
            raise ValueError('execution/placement observation differs')
    return {'rows_independently_reduced': 4, 'current_witness': 3, 'legacy_witness': 2,
            'current_read_finished_before_release': True}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--capture', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    verify(args.capture)
    protocol = json.loads((args.capture / 'protocol.json').read_text())
    result = json.loads((args.capture / 'result.json').read_text())
    recorded = args.capture / 'executed_source/OSDI_Evaluation/resubmission_continuation/r9p_protocol.json'
    if json.loads(recorded.read_text()) != protocol or digest(recorded) != result['protocol_sha256']:
        raise ValueError('protocol identity differs')
    legacy = REPO / protocol['legacy_capture']
    verify(legacy)
    if digest(legacy / protocol['legacy_source']) != result['legacy_source_sha256']:
        raise ValueError('legacy method source identity differs')
    payloads = {r['payload']: torch.load(args.capture / r['payload'], map_location='cpu', weights_only=True)
                for r in result['rows']}
    baseline = reduce(protocol, result, payloads)
    controls = []
    for name in ('current_witness', 'legacy_witness', 'pending_observation', 'missing_arm', 'next_output'):
        changed, tensors = copy.deepcopy(result), copy.deepcopy(payloads)
        key = changed['rows'][1]['payload']
        if name == 'current_witness': tensors[key]['witness'].fill_(2)
        if name == 'legacy_witness': tensors[changed['rows'][0]['payload']]['witness'].fill_(3)
        if name == 'pending_observation': changed['rows'][1]['pending_after_guard_release'] = True
        if name == 'missing_arm': changed['rows'].pop()
        if name == 'next_output': tensors[key]['next_output'].zero_()
        try:
            reduce(protocol, changed, tensors)
        except ValueError as error:
            controls.append({'mutation': name, 'rejected': True, 'reason': str(error)})
        else:
            raise AssertionError('vacuous reduction for ' + name)
    out = snapshot(args.out)
    write_json(out / 'reduction.json', {
        'input': str(args.capture), 'input_manifest_sha256': digest(args.capture / 'manifest.json'),
        'independent': baseline, 'mutations': controls, 'cuda_initialized': torch.cuda.is_initialized(),
        'limits': ['CPU reduction of recorded tensors/events, not another GPU execution',
                   'pre-fix method transplant is a negative control, not a replay of an entire historical build',
                   'output sum is only a recovery smoke; witness bytes discriminate the failed-read lifetime']})
    seal(out)
    print(json.dumps({'independent': baseline, 'mutations_rejected': len(controls),
                      'cuda_initialized': torch.cuda.is_initialized()}))


if __name__ == '__main__':
    main()
