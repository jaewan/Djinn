"""Independent tensor/lifecycle/complete-cohort audit for the R9-J qualification."""
import argparse
import copy
import json
from pathlib import Path
import shlex
import torch
from evidence import digest, seal, snapshot, verify, write_json


R9L_SCHEMA = 'r9l-head-service/1'
INPUT_KEYS = ('scope', 'scientific_reference', 'reference_audit')
EXECUTION_FILES = {
    'head_service.py', 'comparison_run.py', 'head_nnsight_backend.py', 'wavefront_nnsight.py',
    'head_patching_screen.py', 'head_patching_reference.py', 'public.py',
    'allocator_observer.py', 'evidence.py', 'run_guarded.py',
}


def capture_binding(capture, protocol):
    """Bind a sealed acquisition to its actual inputs and executable sources."""
    saved = json.loads((capture/'protocol.json').read_text())
    if json.dumps(saved, sort_keys=True) != json.dumps(protocol, sort_keys=True):
        raise ValueError('protocol drift across acquisitions')
    identities = json.loads((capture/'inputs.json').read_text())
    if set(identities) != set(INPUT_KEYS):
        raise ValueError('missing/extra input bindings')
    for key in INPUT_KEYS:
        expected, identity = Path(protocol[key]), identities[key]
        verify(expected)
        if (Path(identity['path']).resolve() != expected.resolve() or
                identity['manifest_sha256'] != digest(expected/'manifest.json')):
            raise ValueError('input identity drift: '+key)
    entries = json.loads((capture/'source_manifest.json').read_text())['files']
    names = [entry['original'] for entry in entries]
    if not names or len(names) != len(set(names)):
        raise ValueError('missing/duplicate execution sources')
    internal = {entry['original']: entry['sha256'] for entry in entries
        if Path(entry['original']).name in EXECUTION_FILES or '/djinn/' in entry['original']}
    required = EXECUTION_FILES | {'head_continuation.py', 'continuation_contract.py', 'continuation_executor.py'}
    if not required <= {Path(name).name for name in internal}:
        raise ValueError('incomplete execution source capture')
    external = {entry['original']: entry['sha256'] for entry in entries if '/site-packages/' in entry['original']}
    for entry in entries:
        if entry['original'] not in internal and entry['original'] not in external:
            continue
        copied = capture/entry['file']
        if (not copied.resolve().is_relative_to(capture.resolve()) or not copied.is_file() or
                digest(copied) != entry['sha256']):
            raise ValueError('execution-source digest does not describe copied source')
    return {'inputs': identities, 'sources': internal, 'external_sources': external}


def campaign_execution_checks(campaign, jobs):
    """A complete supplied subset is not a complete frozen campaign."""
    raw = json.loads((campaign/'campaign.json').read_text())
    if (not raw['completed'] or raw.get('error') or
            raw['planned_sha256'] != digest(campaign/'planned_commands.json') or
            raw['captures'] != [job['capture'] for job in jobs] or
            [(row['index'], row['name'], row['returncode']) for row in raw['executions']] !=
            [(i, job['name'], 0) for i, job in enumerate(jobs)]):
        raise ValueError('incomplete/changed frozen campaign')
    paths = [str(Path(job['capture']).resolve()) for job in jobs]
    if not jobs or len(paths) != len(set(paths)):
        raise ValueError('missing/duplicate capture')


def guarded_capture(job, *, mode):
    capture = Path(job['capture'])
    command = shlex.split(job['cmd'])
    status = Path(command[command.index('--log')+1]).with_suffix('.status.json')
    guard = json.loads(status.read_text())
    invocation = guard['command']
    for option, expected in (('--arm', job['arm']), ('--schedule', job['schedule']), ('--mode', mode)):
        if invocation.count(option) != 1 or invocation[invocation.index(option)+1] != expected:
            raise ValueError('guard invocation/configuration mismatch')
    if (guard['returncode'] != 0 or guard['failure'] is not None or guard['final_gpu_census'] or
            guard['exclusive_host'] is not True or invocation.count('--out') != 1 or
            Path(invocation[invocation.index('--out')+1]).resolve() != capture.resolve() or
            (capture/'failure.json').exists()):
        raise ValueError('failed GPU acquisition guard')
    if job.get('role', 'run') != 'reference':
        if json.loads((capture/'exit.json').read_text()) != {'client': 0, 'worker': 0, 'returncode': 0}:
            raise ValueError('dirty process exit')
    return status


def batches(study, case, selection, schedule):
    if case['split'] == 'confirmation':
        return [('confirmation', [selection[k] for k in ('selected', 'deepest', 'random')] + [[]])]
    patches = [[[i, j]] for i in range(study['layers']) for j in range(study['heads'])]
    pieces = ([patches[i:i+study['heads']] for i in range(0, len(patches), study['heads'])]
              if schedule == 'layer' else [patches])
    return [(f'heads-{i}', value) for i, value in enumerate(pieces)]


def exact(actual, expected):
    return (torch.is_tensor(actual) and actual.shape == expected.shape and actual.dtype == expected.dtype
            and bool(torch.isfinite(actual).all()) and torch.equal(actual, expected))


def margin_resolved(actual, expected, resolution):
    if (not torch.is_tensor(actual) or actual.shape != expected.shape or actual.dtype != expected.dtype or
            actual.ndim != 2 or actual.shape[1] != 2 or not bool(torch.isfinite(actual).all())):
        return False
    delta = actual.double()-expected.double()
    return float((delta[:, 0]-delta[:, 1]).abs().max()) <= resolution


def restored_members(entries, original, recipient, donor, patches, *, growing):
    checkpoints = set(recipient['head_checkpoints'].values())
    context = set(recipient['versions'])-checkpoints
    sites = {layer for patch in patches for layer, _ in patch}
    prefixes = (checkpoints if growing else {recipient['head_checkpoints'][str(min(sites))]})
    wanted = prefixes | context | {donor['head_donors'][str(layer)] for layer in sites}
    if set(entries) != set(original) or not wanted <= set(original):
        return False
    return all(entry['device_bytes'] == (original[key].numel()*original[key].element_size() if key in wanted else 0)
               for key, entry in entries.items())


def closed(observation):
    lease = observation['lease']
    return (not observation['entries'] and not observation['records'] and not observation['arena_present']
        and (lease is None or lease['state'] == 'cleaned' and not lease['refs'] and not lease['reference_count']
             and not lease['cleanup_in_progress']))


def audit(protocol, study, cohort, selection, report, load, reference):
    if not report['completed'] or report.get('error') or report['mode'] != 'qualify':
        raise ValueError('incomplete/nonqualification capture')
    selected = [c for c in cohort if c['id'] in protocol['qualification_case_ids']]
    if [row['case_id'] for row in report['rows']] != [c['id'] for c in selected]:
        raise ValueError('missing/duplicate/wrong cohort')
    if report['client_cuda_initialized'] is not False: raise ValueError('client initialized CUDA')
    r9l = protocol.get('schema') == R9L_SCHEMA
    if r9l and (report['arm'] not in ('djinn', 'nnsight') or report['schedule'] not in protocol['schedules']):
        raise ValueError('undeclared R9-L arm/schedule')
    resources = report['resources']
    fields = ('cumulative_peak_allocated', 'cumulative_peak_reserved', 'observed_resets', 'VmHWM')
    if any(type(resources.get(key)) is not int or resources[key] < 0 for key in fields):
        raise ValueError('missing/invalid cumulative resource counter')
    if (resources['cumulative_peak_allocated'] <= 0 or
            resources['cumulative_peak_allocated'] > protocol['limits']['gpu_live_gib']*1024**3 or
            resources['VmHWM'] + report['client_resources']['VmHWM'] > protocol['limits']['host_hwm_sum_gib']*1024**3):
        raise ValueError('common resource ceiling exceeded')
    rows = []
    for case, row in zip(selected, report['rows']):
        expected = reference(case['id']); actual = load(f'case-{case["id"]}.pt')
        groups = batches(study, case, selection, report['schedule'])
        checks = {'donor_scores': exact(actual['donor'], expected['clean']),
                  'recipient_scores': exact(actual['recipient'], expected['corrupt']),
                  'complete_groups': set(actual['outputs']) == set(dict(groups)) == set(row['outputs'])}
        for key, patches in groups:
            growing = r9l and report['schedule'] == 'growing' and case['split'] == 'development'
            target = expected['outputs'][report['schedule']][key]
            checks['scores_'+key] = (margin_resolved(actual['outputs'][key], target,
                protocol['precision']['algorithm_effect_resolution']) if growing else exact(actual['outputs'][key], target))
            start = min(i for patch in patches for i, _ in patch)
            event = row['observations'][key]['last_execution'] if report['arm'] == 'djinn' else row['outputs'][key]
            visits = event['visits']
            checks['suffix_'+key] = visits == list(range(start, study['layers']))
            if r9l:
                expected_visits = [[layer, (layer+1)*study['heads'] if growing else len(patches)]
                                   for layer in range(start, study['layers'])]
                checks['actual_batch_rows_'+key] = event.get('batch_visits') == expected_visits
                if report['arm'] == 'djinn':
                    checks['request_schedule_'+key] = event['request'].get('schedule', 'fixed') == ('growing' if growing else 'fixed')
        controls = row['controls']
        checks['controls'] = [c['kind'] for c in controls] == ['foreign', 'role'] and all(c['error'] for c in controls)
        if report['arm'] == 'djinn':
            obs = row['observations']; records = obs['recipient']['records']
            donor = records[row['donor']['handle']['id']]; recipient = records[row['recipient']['handle']['id']]
            original = load(obs['recipient']['tensors'])
            checks['owned_roles'] = donor['role'] == 'head_donor' and recipient['role'] == 'head_recipient'
            checks['original_members'] = set(original) == set(obs['recipient']['entries']) == set(donor['versions']) | set(recipient['versions'])
            for label, record, source in [('prefixes', recipient, expected['prefixes']), ('donors', donor, expected['donors'])]:
                table = record['head_checkpoints' if label == 'prefixes' else 'head_donors']
                wanted = list(range(study['layers'])) if case['split'] == 'development' else sorted(
                    {i for _, patches in groups for patch in patches for i, _ in patch})
                checks[label+'_coverage'] = sorted(map(int, table)) == wanted
                checks[label+'_values'] = all(exact(original[key], source[int(layer)]) for layer, key in table.items())
            parked = obs['parked']['entries']
            checks['physically_parked'] = (row['park_ack'] is True and bool(parked)
                and all(e['device_bytes'] == 0 and e['host_bytes'] > 0 for e in parked.values())
                and obs['recipient']['cuda_allocated'] > obs['parked']['cuda_allocated'])
            first_name, first_patches = groups[0]
            first_start = min(i for patch in first_patches for i, _ in patch)
            if not (r9l and report['schedule'] == 'growing' and case['split'] == 'development'):
                unrelated = [key for layer, key in recipient['head_checkpoints'].items() if int(layer) != first_start]
                checks['selective_restore'] = bool(unrelated) and all(
                    obs[first_name]['entries'][key]['device_bytes'] == 0 for key in unrelated)
            for name in ['parked'] + [name for name, _ in groups]:
                retained = load(obs[name]['tensors'])
                checks['immutable_'+name] = set(retained) == set(original) and all(exact(retained[key], value) for key, value in original.items())
                checks['borrows_released_'+name] = all(e['borrows'] == 0 for e in obs[name]['entries'].values())
            if r9l:
                for name, patches in groups:
                    checks['exact_restore_set_'+name] = restored_members(obs[name]['entries'], original, recipient,
                        donor, patches, growing=report['schedule'] == 'growing' and case['split'] == 'development')
            checks['closed'] = row['close'].get('status') == 'success' and closed(obs['closed'])
            for name in ('donor', 'recipient'):
                event = obs[name]['last_execution']
                checks['full_capture_'+name] = event['success'] and event['visits'] == list(range(study['layers']))
                if r9l:
                    checks['capture_batch_rows_'+name] = event.get('batch_visits') == [[i, 1] for i in range(study['layers'])]
                checks['model_'+name] = event['dtype'] == 'torch.'+protocol['precision']['worker_dtype'] and event['attention'] == 'eager' and event['revision'] == study['revision']
                checks['resident_profile_'+name] = (event['streaming'] is False and event['text_capacity_bytes'] ==
                    int(float(protocol['worker_environment']['GENIE_VMU_TEXT_CAP_GB'])*1024**3))
            # Failure events, not merely error-looking strings at the client.
            faults = [e for e in resources['events'] if e['owner'] in (f'head-{case["id"]}', f'head-{case["id"]}-foreign') and not e['success']]
            checks['controls_no_execution'] = len(faults) == 2 and all(e['visits'] == [] and 'CONTINUATION_REFUSED' in e['error'] for e in faults)
            if r9l:
                owned_events = [e for e in resources['events'] if e['owner'] in
                    (f'head-{case["id"]}', f'head-{case["id"]}-foreign')]
                checks['execution_frame_count'] = len(owned_events) == 2+len(groups)+2
                checks['controls_no_batch_execution'] = all(e.get('batch_visits') == [] for e in faults)
            allowed = {'schema', 'id'}
            checks['opaque_handles'] = set(row['donor']['handle']) == allowed == set(row['recipient']['handle'])
        else:
            checks['closed'] = row['close'] == row['observations']['closed'] == {'records': 0, 'host_bytes': 0, 'device_state_bytes': 0}
            checks['full_capture'] = all(row[name]['visits'] == list(range(study['layers'])) for name in ('donor', 'recipient'))
            if r9l:
                checks['capture_batch_rows'] = all(row[name].get('batch_visits') == [[i, 1] for i in range(study['layers'])]
                                                  for name in ('donor', 'recipient'))
            if protocol.get('nn_state_placement') == 'device':
                checks['device_retention_observed'] = (row['observations']['recipient']['records'] == 2
                    and row['observations']['recipient']['device_state_bytes'] > 0)
        rows.append({'case_id': case['id'], 'checks': checks, 'passed': all(checks.values())})
    return {'qualified': all(row['passed'] for row in rows), 'rows': rows,
        'resources': {key: resources[key] for key in fields}, 'arm': report['arm'], 'schedule': report['schedule'],
        'scope': 'two prospectively selected task cases, captured values, score tensors, batching and observed lifecycle; no application performance or oversized-model claim'}


def qualification_binding(campaign, protocol, *, recheck_outputs=True):
    """Validate the exact qualification matrix before trusting its source identity."""
    campaign = Path(campaign)
    if campaign.resolve() != Path(protocol['qualification_campaign']).resolve():
        raise ValueError('wrong qualification campaign')
    verify(campaign)
    jobs = json.loads((campaign/'planned_commands.json').read_text())
    campaign_execution_checks(campaign, jobs)
    services = [job for job in jobs if job['role'] == 'run']
    references = [job for job in jobs if job['role'] == 'reference']
    wanted = {(arm, schedule) for arm in ('djinn', 'nnsight') for schedule in protocol['schedules']}
    observed = [(job['arm'], job['schedule']) for job in services]
    if (len(jobs) != 6 or len(services) != 4 or len(observed) != len(set(observed)) or set(observed) != wanted or
            sorted(job['arm'] for job in references) != ['djinn', 'nnsight']):
        raise ValueError('incomplete/duplicate qualification matrix')
    bindings = []
    for job in jobs:
        capture = Path(job['capture']); verify(capture); guarded_capture(job, mode='qualify')
        binding = capture_binding(capture, protocol)
        if job['arm'] == 'nnsight' and not binding['external_sources']:
            raise ValueError('missing actual NN dependency sources')
        bindings.append((job, binding))
    if len({json.dumps(b['sources'], sort_keys=True) for _, b in bindings}) != 1:
        raise ValueError('qualification execution source drift')
    external = [b['external_sources'] for job, b in bindings if job['arm'] == 'nnsight']
    if len({json.dumps(value, sort_keys=True) for value in external}) != 1:
        raise ValueError('qualification NN dependency drift')
    refpaths = {job['arm']: Path(job['capture']) for job in references}
    for path in refpaths.values():
        raw = json.loads((path/'result.json').read_text())
        if (not raw['completed'] or raw.get('error') or
                [r['case_id'] for r in raw['rows']] != protocol['qualification_case_ids']):
            raise ValueError('incomplete cold qualification reference')
    if recheck_outputs:
        study = json.loads((Path(protocol['scope'])/'protocol.json').read_text())
        cohort = json.loads((Path(protocol['scope'])/'cases.json').read_text())
        selection = json.loads((Path(protocol['scientific_reference'])/'selection.json').read_text())
        for job in services:
            capture = Path(job['capture']); raw = json.loads((capture/'result.json').read_text())
            if (raw['arm'], raw['schedule']) != (job['arm'], job['schedule']):
                raise ValueError('qualification configuration mismatch')
            load = lambda name: torch.load(capture/name, map_location='cpu', weights_only=True)
            ref = lambda case: torch.load(refpaths[job['arm']]/f'case-{case}.pt', map_location='cpu', weights_only=True)
            if not audit(protocol, study, cohort, selection, raw, load, ref)['qualified']:
                raise ValueError('independent qualification failed')
    return {'campaign': str(campaign.resolve()), 'manifest_sha256': digest(campaign/'manifest.json'),
            'sources': bindings[0][1]['sources'], 'external_sources': external[0],
            'inputs': bindings[0][1]['inputs']}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--campaign', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); verify(a.campaign)
    campaign = json.loads((a.campaign/'campaign.json').read_text())
    if not campaign['completed']: raise ValueError('campaign incomplete')
    jobs = json.loads((a.campaign/'planned_commands.json').read_text())
    references, results, mutations, guards = {}, [], [], []
    first_protocol = json.loads((Path(jobs[0]['capture'])/'protocol.json').read_text())
    r9l = first_protocol.get('schema') == R9L_SCHEMA
    binding = qualification_binding(a.campaign, first_protocol, recheck_outputs=False) if r9l else None
    for job in jobs:
        capture = Path(job['capture']); verify(capture)
        command = shlex.split(job['cmd']); log = Path(command[command.index('--log')+1])
        guard_path = log.with_suffix('.status.json'); guards.append(guard_path)
        guard = json.loads(guard_path.read_text())
        invocation = guard['command']
        if (guard['returncode'] != 0 or guard['failure'] is not None or guard['final_gpu_census']
                or guard['exclusive_host'] is not True or Path(invocation[invocation.index('--out')+1]) != capture):
            raise ValueError('failed GPU guard')
        if job['role'] == 'reference': references[job['arm']] = capture; continue
        protocol = json.loads((capture/'protocol.json').read_text())
        study = json.loads((Path(protocol['scope'])/'protocol.json').read_text())
        cohort = json.loads((Path(protocol['scope'])/'cases.json').read_text())
        selection = json.loads((Path(protocol['scientific_reference'])/'selection.json').read_text())
        raw = json.loads((capture/'result.json').read_text())
        if r9l and (raw['arm'], raw['schedule']) != (job['arm'], job['schedule']):
            raise ValueError('qualification configuration mismatch')
        def load(file): return torch.load(capture/file, map_location='cpu', weights_only=True)
        def reference(case): return torch.load(references[job['arm']]/f'case-{case}.pt', map_location='cpu', weights_only=True)
        result = audit(protocol, study, cohort, selection, raw, load, reference)
        result['capture'] = str(capture); result['manifest_sha256'] = digest(capture/'manifest.json')
        results.append(result)
        if not result['qualified']: continue
        names = ('wrong_score', 'missing_case', 'false_close', 'missing_peak', 'earlier_peak')
        if r9l: names += ('wrong_clean_score', 'wrong_batch_rows')
        for mutation in names:
            r = copy.deepcopy(raw)
            def mutated_load(file):
                value = load(file)
                if mutation == 'wrong_score' and file == 'case-0.pt':
                    next(iter(value['outputs'].values())).fill_(123)
                if mutation == 'wrong_clean_score' and file == 'case-0.pt':
                    value['donor'][0, 0] += 10
                return value
            if mutation == 'missing_case': r['rows'].pop()
            if mutation == 'false_close': r['rows'][0]['close'] = {'status': 'error'}
            if mutation == 'missing_peak': del r['resources']['cumulative_peak_allocated']
            if mutation == 'earlier_peak': r['resources']['cumulative_peak_allocated'] = 1000*1024**3
            if mutation == 'wrong_batch_rows':
                row = r['rows'][0]; name = next(iter(row['outputs']))
                event = row['observations'][name]['last_execution'] if r['arm'] == 'djinn' else row['outputs'][name]
                event['batch_visits'][0][1] += 1
            try: rejected = not audit(protocol, study, cohort, selection, r, mutated_load, reference)['qualified']
            except (ValueError, KeyError, TypeError): rejected = True
            mutations.append({'capture': job['name'], 'mutation': mutation, 'rejected': rejected})
    result = {'qualified': len(results) == 4 and all(r['qualified'] for r in results), 'arms': results,
              'mutations': mutations, 'mutation_checks_pass': len(mutations) == (28 if r9l else 20) and all(m['rejected'] for m in mutations),
              'campaign': str(a.campaign), 'campaign_sha256': digest(a.campaign/'manifest.json')}
    if r9l:
        result['qualification_binding'] = binding
        result['qualified'] = result['qualified'] and result['mutation_checks_pass']
    out = snapshot(a.out, guards); write_json(out/'summary.json', result); seal(out)
    print(json.dumps(result))
    return 0 if result['qualified'] and result['mutation_checks_pass'] else 2


if __name__ == '__main__': raise SystemExit(main())
