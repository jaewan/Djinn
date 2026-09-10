"""Independent bounded diagnostic checks; cannot authorize comparative timing."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
FLEET = HERE.parent
sys.path[:0] = [str(HERE.parents[2]), str(FLEET)]
from fleet_common import digest, verify, write_json, seal


def read(path):
    return json.loads(path.read_text())


def evaluate(root, *, phase_profile=False):
    import torch
    from djinn.core.model_execution_serializer import ModelExecutionSerializer as Codec
    verify(root)
    scope = read(root / 'scope.json')
    acquisition = root / 'acquisition'
    verify(acquisition)
    native = Path(scope['reference'])
    oracle = Path(scope['oracle'])
    verify(native); verify(oracle)
    report = read(acquisition / 'client_report.json')
    inputs = read(acquisition / 'input.json')
    refs = read(native / 'reference.json')
    cases = refs['fixture']['rows'][:2]
    reference = {(r['id'], r['visit']): r for r in refs['rows']}
    status = read(root / 'worker.status.json')
    sources = read(root / 'source_manifest.json')['files']
    source_ok = bool(sources) and all(digest(root / s['file']) == s['sha256']
        and digest(s['original']) == s['sha256'] for s in sources)
    checks = dict(selected_scope=scope['schema'] == 'idle-signal-diagnostic/1'
        and scope['policy'] in ('signal', 'boundary') and scope['arrivals_s'] == [0., .05]
        and scope['tool_s'] == [.25, .25] and scope['pressure'] is False,
        references=digest(native / 'manifest.json') == scope['reference_sha256']
            and digest(oracle / 'manifest.json') == scope['oracle_sha256'],
        acquisition=read(root / 'result.json')['acquisition_completed'] is True,
        source_unchanged=read(root / 'result.json')['source_changed'] == [] and source_ok,
        inputs=inputs['cases'] == cases and inputs['idle_policy'] == scope['policy'],
        complete=report.get('acquisition_complete') is True and not report.get('failure')
            and not report.get('cleanup_errors'),
        client_gpu_free=report['client_visible_gpus'] == 0 and report['client_cuda_initialized'] is False,
        monitor=status['valid_capture'] is True and status['returncode'] == 0
            and status['command'] == scope['command'] and status['final_gpu_census'] == []
            and status['owned_process_cleanup']['after'] == [])
    rows = report['rows']
    checks['inventory'] = (len(rows) == 4 and {(r['case_id'], r['visit']) for r in rows}
        == {(c['id'], v) for c in cases for v in (0, 1)})
    def load(name):
        path = acquisition / name
        if not path.resolve().is_relative_to(acquisition.resolve()):
            raise ValueError('escaping tensor path')
        return torch.load(path, map_location='cpu', weights_only=True)
    for r in rows:
        ref = reference[(r['case_id'], r['visit'])]
        case = next(c for c in cases if c['id'] == r['case_id'])
        value = load(r['returned_tensor'])
        expected = torch.load(native / f"{r['case_id']}-v{r['visit']}-cached-logits.pt",
            map_location='cpu', weights_only=True)
        g = r['metrics']['generation']
        sent = case['prompt_ids'] if r['visit'] == 0 else reference[(case['id'], 0)]['generated_ids'][-1:] + case['tool_ids']
        checks[r['label'] + '.numeric'] = (torch.isfinite(value).all().item()
            and torch.equal(value.reshape(-1), expected.reshape(-1))
            and r['full_prompt_ids'] == ref['prompt_ids'] and r['sent_ids'] == sent
            and g['generated_ids'] == ref['generated_ids'] and g['pending_suffix'] == g['generated_ids'][-1:]
            and g['cached_generated_tokens'] == 1)
        receipts = r['decoded_responses']
        if len(receipts) != 1:
            raise ValueError('missing or duplicate decoded receipt')
        receipt = receipts[0]
        decoded = load(receipt['file'])
        body = Codec.serialize_execute_response(*decoded)
        checks[r['label'] + '.wire'] = (receipt['observer_schema'] == 'merged-fleet-owned-decoded/1'
            and len(body) == receipt['wire_bytes'] and hashlib.sha256(body).hexdigest() == receipt['wire_sha256']
            and decoded[2] == 'success' and torch.equal(decoded[0], value)
            and receipt['kv_scan_complete'] is True and receipt['kv_hits'] == [])
    observations = report['observations']
    for i, case in enumerate(cases):
        name, sid = f's{i:03d}', f"r9w-{report['run_id']}-s{i:03d}"
        parked, restored = observations['parked_' + name], observations['restored_' + name]
        checks[name + '.placement'] = (parked['sessions'][sid]['is_swapped'] is True
            and parked['sessions'][sid]['kv_resident'] is False
            and parked['host_mappings'][sid] == 8193 * 57344
            and restored['sessions'][sid]['cache_len'] == 8193
            and restored['sessions'][sid]['kv_resident'] is True)
        checks[name + '.close'] = report['close'][sid]['status'] == 'success'
    checks['final_absence'] = observations['final']['sessions'] == {} and observations['final']['host_mappings'] == {}
    if phase_profile:
        checks['profile_scope'] = (scope.get('attribution') == 'warmed-phase-inclusive-cpu/1'
            and scope.get('warmup_cycles') == 1 and scope.get('measured_cycles') == 2
            and report.get('schema') == 'idle-phase-profile/1')
    else:
        schedule = read(acquisition / 'schedule.json')
        events = schedule['events']
        dispatches = [e for e in events if e['event'] == 'dispatch']
        checks['schedule'] = (schedule == report['schedule'] and schedule['policy'] == scope['policy']
            and len(dispatches) == 4 and all(e['at_s'] >= e['ready_s'] for e in dispatches))
        for name in ('s000', 's001'):
            end = next(e for e in events if e['event'] == 'execute_end' and e['agent'] == name and e['visit'] == 0)
            resume = next(e for e in dispatches if e['event'] == 'dispatch' and e['agent'] == name and e['visit'] == 1)
            checks[name + '.tool_clock'] = abs(resume['ready_s'] - end['at_s'] - .25) < .001
    return dict(schema='idle-signal-diagnostic-audit/1', diagnostic_valid=all(checks.values()),
        checks=checks, comparative_qualified=False, pressure_qualified=False,
        scope='four full native-vector checks, observed placement and clean exit; no performance or full shutdown-ownership certification')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--capture', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    try:
        result = evaluate(a.capture.resolve())
    except Exception as exc:
        result = dict(diagnostic_valid=False, error=repr(exc))
    result['capture_manifest_sha256'] = digest(a.capture / 'manifest.json')
    result['reader_sha256'] = digest(__file__)
    write_json(a.out / 'reduction.json', result)
    seal(a.out)
    print(json.dumps(result))
    return 0 if result['diagnostic_valid'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
