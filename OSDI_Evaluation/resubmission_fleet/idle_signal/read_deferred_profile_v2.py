"""Additive reader correction: pair copy returns by operation identity.

The original reader and captured source remain unchanged.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from OSDI_Evaluation.resubmission_fleet.idle_signal import read_deferred_profile as old


def check_pairs(events, spans):
    pending, seen = {}, set()
    for event in events:
        key = (event['pid'], event['index'])
        if event['event'] == 'copy_begin':
            if key in seen:
                raise ValueError('duplicate copy identity')
            seen.add(key)
            pending[key] = event
        elif event['event'] == 'copy_return':
            begin = pending.pop(key, None)
            if begin is None or event.get('success') is not True:
                raise ValueError('unmatched or failed copy return')
            phase = 'IO_WAIT' if begin['direction'] == 'allocate_and_swap' else 'COMPUTE'
            if begin['direction'] not in ('allocate_and_swap', 'restore_and_copy'):
                raise ValueError('unknown copy direction')
            matches = [s for s in spans if s['name'] == 'DjinnServer._handle_signal_phase'
                and s['session_id'] == begin['session_id']
                and s['start_ns'] <= begin['monotonic_ns'] < event['monotonic_ns'] <= s['end_ns']
                and s['phase'] == phase and s['success'] is True]
            if len(matches) != 1:
                raise ValueError('copy pair outside unique successful phase')
        else:
            raise ValueError('unexpected copy event')
    if pending or not seen:
        raise ValueError('incomplete copy pairs')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root = args.capture.resolve()
    acquisition = root / 'acquisition'
    args.out.mkdir(parents=True, exist_ok=False)
    try:
        result = old.evaluate(root, phase_profile=True)
        receipt = old.read(acquisition / 'deferred_copy_receipt.json')
        streams = receipt['streams']
        if [s['file'] for s in streams] != list(old.FILES):
            raise ValueError('wrong stream inventory')
        for stream in streams:
            path = acquisition / stream['file']
            if old.digest(path) != stream['sha256'] or path.stat().st_size != stream['bytes']:
                raise ValueError('stream hash/size differs')
        if sum(s['bytes'] for s in streams) != receipt['bytes']:
            raise ValueError('byte ledger differs')
        local, child = [[json.loads(line) for line in (acquisition / name).read_text().splitlines()]
                        for name in old.FILES]
        expected = [e for e in old.read(acquisition / 'shutdown/result.json')['events']
                    if e['event'] in old.COPY_EVENTS]
        old.check_streams(receipt, local, child, expected, old.read(root / 'scope.json'))
        spans = old.read(acquisition / 'phase_spans.json')['spans']
        check_pairs(local, spans)
        client = old.read(acquisition / 'profile_client.json')
        if client != old.read(acquisition / 'client_report.json')['profile']:
            raise ValueError('client profile differs')
        result.update(attribution=old.attribute(client, spans, fences=True),
                      deferred_evidence_valid=True, deferred_receipt=receipt,
                      schema='deferred-phase-profile-audit/2')
    except Exception as exc:
        result = dict(diagnostic_valid=False, deferred_evidence_valid=False, error=repr(exc))
    result.update(capture_manifest_sha256=old.digest(root / 'manifest.json'),
                  reader_sha256=old.digest(__file__), original_reader_sha256=old.digest(old.__file__),
                  comparative_qualified=False, pressure_qualified=False)
    old.write_json(args.out / 'reduction.json', result)
    old.seal(args.out)
    print(json.dumps(result))
    return 0 if result['diagnostic_valid'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
