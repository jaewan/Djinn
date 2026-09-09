"""Hand-computed, non-vacuous checks for final paired reduction."""
import copy

import pytest

from capacity_campaign_reduce import paired_ratios, summarize_calls, validate_resources, verify_inventory


def fixture():
    reply = dict(generated_ids=[10, 20], generated_token_count=2,
                 session_closed=True, elapsed_ms=3000)
    calls = [dict(cold=True, reply={**reply, 'elapsed_ms': 90000}),
             dict(cold=False, reply=reply)]
    worker = dict(forward_cuda_ms=[2000, 500], copied_weight_bytes=200,
                  generation_ms=2800, peak_reserved_bytes=4096)
    return calls, [worker, worker], dict(generated_ids=[10, 20])


def test_prefill_decode_and_request_are_distinct_and_cold_is_excluded():
    calls, workers, ref = fixture()
    result = summarize_calls('djinn', calls, workers, ref)
    assert result['request_median_s'] == 3
    assert result['prefill_step_median_s'] == 2
    assert result['decode_step_mean_then_median_s'] == .5
    assert result['weight_h2d_bytes_per_pass'] == [100]


@pytest.mark.parametrize('mutation', ['wrong_ids', 'empty_ids', 'bad_close', 'missing_step', 'no_copies'])
def test_call_faults_are_not_laundered_into_timings(mutation):
    calls, workers, ref = copy.deepcopy(fixture())
    if mutation == 'wrong_ids': calls[-1]['reply']['generated_ids'] = [10, 99]
    if mutation == 'empty_ids': calls[-1]['reply']['generated_ids'] = []
    if mutation == 'bad_close': calls[-1]['reply']['session_closed'] = 'error'
    if mutation == 'missing_step': workers[-1]['forward_cuda_ms'] = [2000]
    if mutation == 'no_copies': workers[-1]['copied_weight_bytes'] = 0
    with pytest.raises(AssertionError):
        summarize_calls('djinn', calls, workers, ref)


def paired_fixture():
    return [dict(name=f'pair{i}_{arm}', capture_status='PASS', resource_violation_count=0,
                 resource_samples=2, summary={'request_median_s': seconds})
            for i in range(1, 4) for arm, seconds in [('djinn', 2), ('flexgen', 1)]]


def test_ratios_are_computed_per_process_pair():
    result = paired_ratios(paired_fixture())
    assert result['djinn_over_flexgen_by_pair'] == [2, 2, 2]
    assert result['geometric_mean'] == 2


@pytest.mark.parametrize('mutation', ['missing_pair', 'duplicate', 'failed', 'resource', 'no_samples'])
def test_bad_pairs_refuse_a_final_ratio(mutation):
    records = paired_fixture()
    if mutation == 'missing_pair': records.pop()
    if mutation == 'duplicate': records.append(records[-1])
    if mutation == 'failed': records[-1]['capture_status'] = 'FAIL'
    if mutation == 'resource': records[-1]['resource_violation_count'] = 1
    if mutation == 'no_samples': records[-1]['resource_samples'] = 0
    with pytest.raises(AssertionError):
        paired_ratios(records)


@pytest.mark.parametrize('mutation', ['foreign', 'raw_foreign', 'gpu', 'host', 'sum', 'absent'])
def test_raw_resource_faults_fail_even_if_summary_says_pass(mutation):
    rows = [dict(processes=[{'pid': 1, 'rss': 5}], host_rss_sum=5, gpu_bytes_sum=2**20, gpu='1, 1 MiB',
                 unexpected_gpu_pids=[])]
    budget = dict(gpu_bytes=2*2**20, host_rss_bytes=10)
    assert validate_resources(rows, budget) == 1
    if mutation == 'foreign': rows[0]['unexpected_gpu_pids'] = [99]
    if mutation == 'raw_foreign': rows[0]['gpu'] = '99, 1 MiB'
    if mutation == 'gpu': rows[0]['gpu_bytes_sum'] = 3*2**20; rows[0]['gpu'] = '1, 3 MiB'
    if mutation == 'host': rows[0]['host_rss_sum'] = rows[0]['processes'][0]['rss'] = 11
    if mutation == 'sum': rows[0]['host_rss_sum'] = 4
    if mutation == 'absent': rows.clear()
    with pytest.raises(AssertionError):
        validate_resources(rows, budget)


def test_changed_raw_capture_fails_its_preserved_inventory(tmp_path):
    import hashlib
    import json
    raw = tmp_path/'calls.json'
    raw.write_text('original')
    (tmp_path/'SHA256.json').write_text(json.dumps({'calls.json': hashlib.sha256(raw.read_bytes()).hexdigest()}))
    verify_inventory(tmp_path)
    raw.write_text('mutated')
    with pytest.raises(AssertionError, match='artifact changed'):
        verify_inventory(tmp_path)


def test_flexgen_native_request_and_canonical_steps_are_both_retained():
    calls = [dict(generated_ids=[10, 20], request_seconds=3,
                  step_seconds=[2, .5], weight_h2d_bytes=200, peak_reserved=4096)]
    result = summarize_calls('flexgen', calls, [], dict(generated_ids=[10, 20]))
    assert result['request_median_s'] == 3
    assert result['observed_execution_median_s'] == 2.5
    assert result['decode_step_mean_then_median_s'] == .5
