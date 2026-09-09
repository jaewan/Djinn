"""Policy and simultaneous-resource negative controls for the new C2 point."""
import copy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpu_budget import audit


def ready():
    return {'config': audit.expected_config(), 'resolved': {
        'kv_cache_memory_bytes': 2 * 2**30, 'gpu_memory_utilization': .45,
        'num_gpu_blocks': 2340, 'block_size': 16}}


def report():
    return {'phase_observations': {phase: {side: {'resource_observation': {'workers': [
        {'peak_reserved_bytes': 18 * 2**30}]}} for side in ('before', 'after')}
        for phase in ('visit0', 'visit1')}}


def query(*pairs):
    return {'event': 'census_query_end', 'status': 'ok', 'monotonic_ns': 123,
        'processes': [{'pid': pid, 'memory_mib': memory} for pid, memory in pairs]}


def test_policy_positive_and_actual_not_requested_bytes():
    result = audit.memory_policy_facts(ready())
    assert result['valid']
    assert result['actual_kv_capacity_bytes'] == 2340 * 16 * 57344
    assert result['actual_kv_capacity_bytes'] != audit.KV_BYTES


@pytest.mark.parametrize('where,key,value', [
    ('config', 'kv_cache_memory_bytes', None), ('config', 'gpu_memory_utilization', .9),
    ('config', 'max_num_seqs', 1), ('config', 'enforce_eager', True),
    ('resolved', 'kv_cache_memory_bytes', None), ('resolved', 'gpu_memory_utilization', .9),
    ('resolved', 'num_gpu_blocks', None), ('resolved', 'num_gpu_blocks', 28725),
    ('resolved', 'num_gpu_blocks', 1), ('resolved', 'num_gpu_blocks', True),
    ('resolved', 'block_size', 32), ('resolved', 'block_size', None)])
def test_policy_mutations(where, key, value):
    value_ready = ready()
    value_ready[where][key] = value
    assert not audit.memory_policy_facts(value_ready)['valid']


def test_simultaneous_not_sum_individual_maxima():
    result = audit.gpu_facts([query((11, '18000'), (22, '304')),
        query((11, '304'), (22, '18000'))], report())
    assert result['valid'] and result['within_observed_envelope']
    assert result['sampled_peak_bytes'] == 18304 * 2**20
    assert not result['continuous_cap_established']


def test_backing_counts_and_qualified_overflow_is_not_invalid_observation():
    result = audit.gpu_facts([query((11, '20200'), (22, '304'))], report())
    assert result['valid'] and not result['within_observed_envelope']
    assert result['sampled_peak_bytes'] == 20504 * 2**20


@pytest.mark.parametrize('rows', [[], [query()], [query((11, 'N/A'))],
    [query((11, -1))], [query((11, True))], [query((11, '1.5'))],
    [query((11, 18000), (11, 304))],
    [{'event': 'census_query_end', 'status': 'timeout', 'processes': []}]])
def test_gpu_missing_or_invalid_is_unknown_not_zero(rows):
    assert not audit.gpu_facts(rows, report())['valid']


def test_allocator_high_water_cannot_be_discarded():
    data = report()
    data['phase_observations']['visit0']['before']['resource_observation']['workers'][0]['peak_reserved_bytes'] = 21 * 2**30
    result = audit.gpu_facts([query((11, 18000))], data)
    assert result['valid'] and not result['within_observed_envelope']
    assert not audit.gpu_facts([query((11, 18000))], {})['valid']


def test_only_declared_numerical_expectation_changes(monkeypatch):
    original = audit.semantics.engine_config
    observed = []
    def fake(fixture, report, scores, **kw):
        observed.append(audit.semantics.engine_config())
        assert fixture == 'fixture' and report == 'report' and scores == 'scores'
        return {'valid': False, 'checks': {'actual_fp32': False}}
    monkeypatch.setattr(audit.semantics, 'incumbent_facts', fake)
    monkeypatch.setattr(audit.y.xaudit, 'oracle_lineage', lambda: 'lineage')
    result = audit.incumbent_output('fixture', 'report', 'scores')
    assert not result['valid']
    assert audit.semantics.engine_config is original
    assert observed == [audit.expected_config()]


def test_foreign_capture_rejected_without_opening(monkeypatch):
    result = audit.reduce_capture(Path('/tmp/foreign_capture'), {})
    assert result['qualified'] is False and result['decision'] == 'UNEVALUATED'
    assert result['ratios'] is None


def resolution_inputs():
    info, data = ready(), report()
    requested = {'kv_cache_memory_bytes': audit.KV_BYTES, 'gpu_memory_utilization': .45}
    receipt = {'schema': 'r9z-resolved-gpu-budget/1', 'requested': requested,
        'resolved': info['resolved'].copy(),
        'source': 'actual constructed llm.llm_engine.vllm_config.cache_config',
        'total_gpu_cap_established': False}
    info['gpu_budget'] = copy.deepcopy(receipt)
    for phase in data['phase_observations'].values():
        for side in phase.values():
            side['resource_observation']['gpu_budget'] = {k: copy.deepcopy(v) for k, v in receipt.items() if k != 'schema'}
    protocol = {'schema': 'r9z-gpu-budget/1', 'original_engine_config': audit.inherited_config(),
        'engine_config': audit.expected_config(), 'overrides': requested, 'total_gpu_cap_established': False}
    buffered = {'schema': 'r9z-incumbent-buffered/1', 'client_byte_limit': audit.y.LIMIT,
        'changed_engine_settings': requested, 'complete_cohort_retains_durable_meaning': True,
        'deferred_files': ['client_evidence.jsonl', 'complete_receipt.json'],
        'shared_worker_source_sha256': audit.digest(audit.launch.prior.xrun.HERE / 'incumbent.py'),
        'shared_buffered_client_source_sha256': audit.digest(audit.launch.prior.HERE / 'incumbent.py')}
    return info, receipt, data, protocol, buffered


def test_actual_resolution_binds_all_barriers_and_protocol():
    args = resolution_inputs()
    assert audit.resolution_facts(*args)['valid']
    args[2]['phase_observations']['visit1']['after']['resource_observation']['gpu_budget']['resolved']['num_gpu_blocks'] -= 1
    assert not audit.resolution_facts(*args)['valid']


@pytest.mark.parametrize('index,key,value', [(1, 'total_gpu_cap_established', True),
    (3, 'engine_config', {}), (4, 'changed_engine_settings', {}),
    (4, 'shared_worker_source_sha256', 'invented'), (4, 'client_byte_limit', 1),
    (4, 'schema', 'r9y-incumbent-buffered/1')])
def test_resolution_mutations(index, key, value):
    args = resolution_inputs()
    args[index][key] = value
    assert not audit.resolution_facts(*args)['valid']


def ledger():
    rows = [{'query': i, 'phase': phase, 'status': 'ok', 'processes': processes, 'error': None,
        'started_monotonic_ns': 10 * i, 'ended_monotonic_ns': 10 * i + 1, 'duration_s': 1e-9}
        for i, phase, processes in [(1, 'preflight', []),
            (2, 'during', [{'pid': 11, 'memory_mib': '18000'}, {'pid': 22, 'memory_mib': '304'}]),
            (3, 'final', [])]]
    events = []
    for row in rows:
        events.extend([dict(event='census_query_start', **{key: row[key] for key in
            ('query', 'phase', 'started_monotonic_ns')}), dict(event='census_query_end', **copy.deepcopy(row))])
    return {'queries': rows}, events


def test_status_and_raw_ledger_bind_exactly():
    status, events = ledger()
    assert audit.query_bindings(status, events)['valid']


@pytest.mark.parametrize('change', ['memory', 'missing', 'pid', 'duplicate', 'start', 'ledger'])
def test_ledger_mutations(change):
    status, events = ledger()
    if change == 'memory':
        events[3]['processes'][0]['memory_mib'] = '1'
    elif change == 'missing':
        events.pop(3)
    elif change == 'pid':
        events[3]['processes'].pop()
    elif change == 'duplicate':
        events[3]['query'] = 1
    elif change == 'start':
        events[2]['started_monotonic_ns'] += 1
    else:
        status['queries'][1]['processes'][0]['memory_mib'] = '1'
    assert not audit.query_bindings(status, events)['valid']


def host_row():
    return {'event': 'host_sample', 'monotonic_ns': 123, 'rss_sum_bytes': 300,
        'processes': [{'pid': 1, 'start_ticks': 2, 'VmRSS': 100},
            {'pid': 2, 'start_ticks': 3, 'VmRSS': 200}]}


def test_complete_simultaneous_host_sum():
    result = audit.host_facts([host_row()])
    assert result['valid'] and result['peak_owned_rss_bytes'] == 300


@pytest.mark.parametrize('change', ['sum', 'pid', 'missing', 'unknown', 'start', 'rss'])
def test_host_sum_mutations(change):
    row = host_row()
    if change == 'sum':
        row['rss_sum_bytes'] = 0
    elif change == 'pid':
        row['processes'][1]['pid'] = 1
    elif change == 'missing':
        row['processes'].pop()
    elif change == 'unknown':
        row['processes'] = None
    elif change == 'start':
        row['processes'][0]['start_ticks'] = None
    else:
        row['processes'][0]['VmRSS'] = True
    assert not audit.host_facts([row])['valid']
    assert not audit.host_facts([])['valid']
