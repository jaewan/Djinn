import copy
import pytest

from ring_layout_reduce import reduce_capture


def fixture():
    layout = {'streamed_weight_bytes_per_pass': 10, 'capacity_bytes': 32}
    ref = {'prompt_ids': [3, 4], 'generated_ids': [7, 8], 'logits_last': [1., 2.]}
    calls = [{'index': i, 'cold': i == 0,
              'request': {'input_ids': [3, 4], 'session_id': f's{i}'},
              'reply': {'generated_ids': [7, 8], 'generated_token_count': 2,
                        'session_closed': True, 'contract_present': True, 'elapsed_ms': 3.}}
             for i in range(2)]
    worker = [{'layout': layout, 'backing': 'vmu_text_tail', 'forward_cuda_ms': [1., 1.],
               'copied_weight_bytes': 20, 'generation_ms': 2., 'peak_allocated_bytes': 35,
               'peak_reserved_bytes': 40} for _ in range(2)]
    return [{'status': 'PASS', 'source_drift': []}, calls, worker, ref,
            {'logits_last': [1., 2.]}, [{'unexpected': []}]]


def test_valid_capture_has_no_discarded_warm_calls():
    result = reduce_capture(*fixture())
    assert result['client_ms_all'] == [3.]
    assert result['copy_bytes_per_request'] == 20


@pytest.mark.parametrize('mutation', [
    lambda f: f[1][1]['reply'].update(generated_ids=[]),
    lambda f: f[1][1]['reply'].update(generated_ids=[999, 8]),
    lambda f: f[1][1]['reply'].update(session_closed=False),
    lambda f: f[1][1]['reply'].update(elapsed_ms=float('nan')),
    lambda f: f[1].pop(),
    lambda f: f[2][1].update(copied_weight_bytes=30),
    lambda f: f[2][1].update(forward_cuda_ms=[]),
    lambda f: f[4].update(logits_last=[1., 2.1]),
    lambda f: f[5][0].update(unexpected=['123, 100 MiB']),
    lambda f: f[5].clear(),
    lambda f: f[0].update(source_drift=['changed.py']),
    lambda f: f[0].update(status='CONTAMINATED_GPU'),
    lambda f: f[1][1]['request'].update(session_id='s0'),
])
def test_mutated_capture_is_rejected(mutation):
    f = copy.deepcopy(fixture())
    mutation(f)
    with pytest.raises(ValueError):
        reduce_capture(*f)
