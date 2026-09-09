import copy
import torch
from differentiation_audit import nn_checks, batch_checks, mutations


def fixture():
    refs = [torch.full((1, 2, 7), float(i)) for i in range(3)]
    row = {'cut': 1, 'observations': [{'update': i, 'inner_visits': [2, 3],
        'weight_h2d_to_calls': [{'module': 'model.decoder.layers.3.fc1', 'name': 'weight', 'bytes': 128}]} for i in range(3)],
        'native_full_observation': {'inner_visits': [0, 1, 2, 3],
            'weight_h2d_to_calls': [{'module': 'model.decoder.layers.1.fc1', 'bytes': 128}, {'module': 'model.decoder.layers.3.fc1', 'bytes': 128}]}}
    return row, {'outputs': [x.clone() for x in refs], 'references': refs}


def test_nn_auditor_discriminates_saved_vector_trace_and_transfer_controls():
    row, payload = fixture()
    check = lambda r, p: nn_checks(r, p, 4, True)
    assert all(check(row, payload).values())
    assert all(mutations(check, row, payload).values())
    r = copy.deepcopy(row)
    r['observations'][0]['weight_h2d_to_calls'].append({'module': 'model.decoder.layers.0.fc1', 'bytes': 128})
    assert not check(r, payload)['no_skipped_layer_weight_transfer']
    r = copy.deepcopy(row); r['observations'][0]['weight_h2d_to_calls'] = []
    assert not check(r, payload)['suffix_offload_executed']
    r = copy.deepcopy(row); r['native_full_observation']['weight_h2d_to_calls'] = []
    assert not check(r, payload)['full_offload_executed']
    p = copy.deepcopy(payload); p['outputs'][0], p['outputs'][1] = p['outputs'][1], p['outputs'][0]
    assert not check(row, p)['independent_full_output']


def test_batch_mutations_cannot_inherit_an_already_failed_cross_batch_gate():
    value = torch.arange(42, dtype=torch.float32).reshape(3, 2, 7)
    row = {'cut': 1, 'visits': [[2, 3], [3, 3]]}
    payload = {'batch': value, 'replay': value.clone(), 'single': value + 1}
    check = lambda r, p: batch_checks(r, p, 4)
    assert check(row, payload)['independent_full_replay']
    assert not check(row, payload)['cross_batch_exact']
    assert all(mutations(check, row, payload).values())
