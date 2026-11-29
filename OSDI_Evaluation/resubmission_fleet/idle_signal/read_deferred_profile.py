"""New deferred-stream reader; historical shutdown gates remain unchanged."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from OSDI_Evaluation.resubmission_fleet.idle_signal.read_episode import evaluate, read
from OSDI_Evaluation.resubmission_fleet.idle_signal.read_phase_profile import attribute
from OSDI_Evaluation.resubmission_fleet.idle_signal.public_episode import write_json, seal, digest
from OSDI_Evaluation.resubmission_fleet.idle_signal.deferred_marks import FILES, LIMIT_BYTES, LIMIT_MARKS, COPY_EVENTS


def check_streams(receipt, local, child, expected, scope):
    if (receipt.get('schema') != 'deferred-copy-marks/1' or receipt.get('state') != 'durable'
            or receipt.get('byte_limit') != LIMIT_BYTES or receipt.get('mark_limit') != LIMIT_MARKS
            or not 0 < receipt['count'] <= LIMIT_MARKS or not 0 < receipt['bytes'] <= LIMIT_BYTES
            or receipt['worker_body_completed_ns'] > receipt['copy_evidence_durable_ns']
            or scope.get('copy_evidence') != 'deferred-copy-marks/1'
            or scope.get('copy_evidence_byte_limit') != LIMIT_BYTES
            or scope.get('copy_evidence_mark_limit') != LIMIT_MARKS):
        raise ValueError('wrong deferred scope/limits/completion')
    if local != expected or len(local) != len(child) or len(local) != receipt['count']:
        raise ValueError('missing, altered or reordered marker')
    if any(a['monotonic_ns'] >= b['monotonic_ns'] for a, b in zip(local, local[1:])):
        raise ValueError('non-monotonic marker stream')
    for a, b in zip(local, child):
        if (b['event'] != 'shutdown_' + a['event'] or b['local_monotonic_ns'] != a['monotonic_ns']
                or b['pid'] != a['pid'] or not a['monotonic_ns'] <= b['monotonic_ns'] <= receipt['worker_body_completed_ns']):
            raise ValueError('child marker identity/order differs')
        fields = set(a) - {'event', 'monotonic_ns', 'pid'}
        if any(b.get(k) != a[k] for k in fields):
            raise ValueError('child marker payload differs')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--capture', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    root, acquisition = a.capture.resolve(), a.capture.resolve() / 'acquisition'
    a.out.mkdir(parents=True, exist_ok=False)
    try:
        result = evaluate(root, phase_profile=True)
        scope, receipt = read(root / 'scope.json'), read(acquisition / 'deferred_copy_receipt.json')
        streams = receipt['streams']
        if [s['file'] for s in streams] != list(FILES): raise ValueError('wrong stream inventory')
        for s in streams:
            path = acquisition / s['file']
            if digest(path) != s['sha256'] or path.stat().st_size != s['bytes']:
                raise ValueError('stream hash/size differs')
        if sum(s['bytes'] for s in streams) != receipt['bytes']: raise ValueError('byte ledger differs')
        local, child = [[json.loads(s) for s in (acquisition / name).read_text().splitlines()] for name in FILES]
        expected = [e for e in read(acquisition / 'shutdown/result.json')['events'] if e['event'] in COPY_EVENTS]
        check_streams(receipt, local, child, expected, scope)
        phase_spans = read(acquisition / 'phase_spans.json')['spans']
        for event in local:
            phase = next((s for s in phase_spans if s['name'] == 'DjinnServer._handle_signal_phase'
                and s['session_id'] == event['session_id'] and s['start_ns'] <= event['monotonic_ns'] <= s['end_ns']), None)
            if phase is None: raise ValueError('copy marker outside actual phase handler')
        client = read(acquisition / 'profile_client.json')
        if client != read(acquisition / 'client_report.json')['profile']: raise ValueError('client profile differs')
        result.update(attribution=attribute(client, phase_spans, fences=True), deferred_evidence_valid=True,
            deferred_receipt=receipt, schema='deferred-phase-profile-audit/1')
    except Exception as exc:
        result = dict(diagnostic_valid=False, deferred_evidence_valid=False, error=repr(exc))
    result.update(capture_manifest_sha256=digest(root / 'manifest.json'), reader_sha256=digest(__file__),
        comparative_qualified=False, pressure_qualified=False)
    write_json(a.out / 'reduction.json', result)
    seal(a.out)
    print(json.dumps(result))
    return 0 if result['diagnostic_valid'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
