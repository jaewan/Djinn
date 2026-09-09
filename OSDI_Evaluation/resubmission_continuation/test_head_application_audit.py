import copy
import pytest
import torch
from head_application_audit import one


def fixture():
    protocol = {'limits': {'gpu_live_gib': 4, 'host_hwm_sum_gib': 16},
                'precision': {'worker_dtype': 'float16', 'algorithm_effect_resolution': 0.05}}
    study = {'layers': 12, 'heads': 12}
    cohort = [{'id': i, 'split': 'development', 'answer_ids': [0, 1]} for i in range(2)]
    reference = {'development': [{'case_id': i, 'file': str(i)} for i in range(2)], 'confirmation': []}
    raw = {'completed': True, 'client_cuda_initialized': False, 'mode': 'schedule', 'arm': 'djinn', 'schedule': 'all',
           'rows': [{'case_id': i, 'elapsed_ms': 1.0, 'close': {'status': 'success'}} for i in range(2)],
           'resources': {'cumulative_peak_allocated': 10, 'cumulative_peak_reserved': 20, 'observed_resets': 2, 'VmHWM': 100},
           'client_resources': {'VmHWM': 100}, 'complete_analysis_ms': 3.0, 'warmup_including_registration_ms': 10}
    data = {'donor': torch.zeros(1, 2, dtype=torch.float16), 'recipient': torch.zeros(1, 2, dtype=torch.float16),
            'outputs': {'heads-0': torch.zeros(144, 2, dtype=torch.float16)}}
    target = {'clean': torch.zeros(1, 1, 2), 'corrupt': torch.zeros(1, 1, 2), 'head_answer_logits': torch.zeros(144, 2)}
    return protocol, study, cohort, reference, raw, data, target


@pytest.mark.parametrize('mutation', ['none', 'score', 'missing', 'duplicate', 'close', 'peak', 'time', 'shape', 'nan'])
def test_scientific_and_acquisition_failures_are_distinguished(mutation):
    p, s, c, ref, raw, data, target = fixture()
    if mutation == 'score': data['outputs']['heads-0'][0, 0] = 1
    if mutation == 'missing': raw['rows'].pop()
    if mutation == 'duplicate': raw['rows'][1] = copy.deepcopy(raw['rows'][0])
    if mutation == 'close': raw['rows'][0]['close'] = {'status': 'error'}
    if mutation == 'peak': raw['resources']['cumulative_peak_allocated'] = 5*1024**3
    if mutation == 'time': raw['complete_analysis_ms'] = 1
    if mutation == 'shape': data['outputs']['heads-0'] = torch.zeros(143, 2, dtype=torch.float16)
    if mutation == 'nan': data['outputs']['heads-0'][0, 0] = float('nan')
    def run(): return one(p, s, c, ref, {}, raw, lambda _: data, lambda _: target)
    if mutation in ('none', 'score'):
        result = run()
        assert result['acquisition_valid']
        assert result['numerically_resolved'] is (mutation == 'none')
        assert result['scientific'] is None
    else:
        with pytest.raises(ValueError): run()
