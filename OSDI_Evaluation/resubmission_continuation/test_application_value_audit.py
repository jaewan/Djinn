import copy
import pytest
from application_value_audit import ALGORITHMS, decision_sensitivity


def fixture():
    return [{'case_id': c, 'cut': cut, 'checks': {'oracle': True},
             'effects': {k: [float(cut), -float(cut)] for k in ALGORITHMS}}
            for c in (0, 1) for cut in (1, 2, 3)]


def test_ranking_is_distinct_from_sign_agreement_and_ties_are_explicit():
    rows = fixture(); cases = [{'id': 0}, {'id': 1}]
    good = decision_sensitivity(rows, cases, (1, 2, 3))
    assert len(good) == 4 and all(r['all_six_same_order'] for r in good)
    assert good[0]['top_minus_second_effect']['float16/serial'] == 1.0
    changed = copy.deepcopy(rows)
    # All effects stay positive, but the largest cut changes for one algorithm.
    changed[0]['effects']['float16/batch_two'][0] = 4.0
    bad = decision_sensitivity(changed, cases, (1, 2, 3))
    assert not bad[0]['all_six_same_top_set'] and not bad[0]['serial16_vs_batch_two16_same_top']
    changed[0]['effects']['float16/batch_two'][0] = 3.0
    tied = decision_sensitivity(changed, cases, (1, 2, 3))[0]
    assert tied['top_cut_sets']['float16/batch_two'] == [1, 3]
    assert tied['top_minus_second_effect']['float16/batch_two'] == 0.0
    assert not tied['all_six_same_top_set']


@pytest.mark.parametrize('mutation', ['missing', 'duplicate', 'algorithm', 'nan', 'failed'])
def test_invalid_prior_evidence_is_refused(mutation):
    rows = fixture()
    if mutation == 'missing': rows.pop()
    elif mutation == 'duplicate': rows[-1] = copy.deepcopy(rows[0])
    elif mutation == 'algorithm': rows[0]['effects'].pop('float16/serial')
    elif mutation == 'nan': rows[0]['effects']['float16/serial'][0] = float('nan')
    else: rows[0]['checks']['oracle'] = False
    with pytest.raises(ValueError): decision_sensitivity(rows, [{'id': 0}, {'id': 1}], (1, 2, 3))


def test_telemetry_uses_counter_deltas_not_guest_double_counting():
    from headroom_observations import cpu_ticks, summarize
    ss = [{'monotonic_ns': t, 'cpu_stat': {'value': f'cpu {user} 0 0 {idle} 0 0 0 0 {user} 0'},
           'loadavg': {'value': '1.0 0 0'}, 'gpu': {'returncode': 0, 'stdout': '0, 1500, 7000'}}
          for t, user, idle in ((2, 10, 10), (8, 20, 20))]
    assert sum(cpu_ticks(ss[0])) == 20
    rows = [{'cut': 1, 'warmup': False, 'episode_started_monotonic_ns': 1,
             'episode_completed_monotonic_ns': 9}]
    result = summarize(ss, rows)[0]
    assert result['machine_cpu_busy_percent_range'] == [50, 50]
    assert result['gpu_sm_mhz_range'] == [1500, 1500]
    assert result['all_policy_cpu_frequency_khz_range'] is None
    assert summarize([], rows)[0]['machine_cpu_busy_percent_range'] is None


def test_memory_gate_does_not_lose_an_earlier_request_peak():
    from headroom_observations import OPERATIONS, observed_gpu_memory
    rows = [{'resources': {'cuda_peak_allocated': 1},
             'execution': {k: {'cuda_peak_allocated': 1} for k in OPERATIONS}}]
    assert observed_gpu_memory(rows, nn=False, ceiling_bytes=10)['observed_ceiling_pass']
    rows[0]['execution']['donor']['cuda_peak_allocated'] = 11
    bad = observed_gpu_memory(rows, nn=False, ceiling_bytes=10)
    assert bad['last_request_or_cumulative_peak_bytes'] == 1
    assert bad['maximum_observed_bytes'] == 11 and not bad['observed_ceiling_pass']
    assert bad['djinn_registration_and_between_request_peak_complete'] is False
    assert observed_gpu_memory(rows, nn=True, ceiling_bytes=10)['observed_ceiling_pass']
    assert not observed_gpu_memory(rows, nn=True, samples=[{'cuda_allocated': 12}], ceiling_bytes=10)['observed_ceiling_pass']
    del rows[0]['execution']['donor']
    with pytest.raises(ValueError): observed_gpu_memory(rows, nn=False)
