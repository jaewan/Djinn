import copy
from pathlib import Path

import pytest
import torch

from fused_audit import check_case, check_guard


def fixture():
    reference = {'clean': torch.tensor([[[3., 1.]]]),
                 'corrupt': torch.tensor([[[1., 2.]]]),
                 'head_answer_logits': torch.tensor([[2., 1.], [4., 1.]])}
    data = {'clean': reference['clean'][:, -1].clone(),
            'corrupt': reference['corrupt'][:, -1].clone(),
            'scores': reference['head_answer_logits'].clone()}
    return data, reference


def test_independent_margin_and_effect_checks():
    data, ref = fixture()
    assert check_case(data, ref, [0, 1], [[0, 4]], [[0, 4]], .05) == dict(clean=0., corrupt=0., scores=0., effect=0.)
    # Opposite individually subthreshold errors may exceed the effect gate.
    data['corrupt'][0, 0] -= .04
    data['scores'][0, 0] += .04
    with pytest.raises(ValueError, match='precision'):
        check_case(data, ref, [0, 1], [[0, 4]], [[0, 4]], .05)


@pytest.mark.parametrize('mutation', ['missing', 'extra', 'nan', 'shape', 'dtype', 'clean', 'corrupt', 'scores', 'row_order', 'counts', 'missing_rows'])
def test_saved_tensor_mutations_refuse(mutation):
    data, ref = fixture(); rows = [[0, 4]]
    if mutation == 'missing': del data['clean']
    if mutation == 'extra': data['trusted_pass'] = True
    if mutation == 'nan': data['scores'][0, 0] = float('nan')
    if mutation == 'shape': data['scores'] = data['scores'][:1]
    if mutation == 'dtype': data['clean'] = data['clean'].double()
    if mutation in ('clean', 'corrupt', 'scores'): data[mutation][..., 0] += .5
    if mutation == 'row_order': data['scores'] = data['scores'].flip(0)
    if mutation == 'counts': rows = [[0, 3]]
    if mutation == 'missing_rows': rows = []
    with pytest.raises(ValueError): check_case(data, ref, [0, 1], rows, [[0, 4]], .05)


def test_common_score_shift_is_not_full_tensor_equivalence():
    data, ref = fixture(); data = copy.deepcopy(data)
    for value in data.values(): value += 3
    assert not any(check_case(data, ref, [0, 1], [[0, 4]], [[0, 4]], .05).values())
    # This deliberately passes: the predeclared observable is a logit margin.
    # The result must never be described as bit-exact/full-logit equivalence.


@pytest.mark.parametrize('mutation', [None, 'wrong_output', 'wrong_frozen', 'wrong_script', 'failed', 'foreign', 'dirty_start', 'dirty_end', 'no_lock', 'missing', 'nonfinite', 'nonmonotonic'])
def test_guard_bound_to_this_acquisition(mutation):
    script = str(Path(__file__).with_name('fused_qualification.py').resolve())
    status = {'command': ['python', script, 'run', '--out', '/tmp/fused-output', '--frozen', '/tmp/fused-protocol'],
              'returncode': 0, 'failure': None, 'exclusive_host': True, 'final_gpu_census': [], 'elapsed_s': 3.0}
    samples = [{'elapsed_s': 0.1, 'processes': [], 'foreign': []}, {'elapsed_s': 1.1, 'processes': [{'pid': 11}], 'foreign': []}]
    if mutation == 'wrong_output': status['command'][4] = '/tmp/unrelated'
    if mutation == 'wrong_frozen': status['command'][6] = '/tmp/unrelated'
    if mutation == 'wrong_script': status['command'][1] = '/tmp/unrelated.py'
    if mutation == 'failed': status['returncode'] = 1
    if mutation == 'foreign': samples[1]['foreign'] = [{'pid': 10}]
    if mutation == 'dirty_start': samples[0]['processes'] = [{'pid': 10}]
    if mutation == 'dirty_end': status['final_gpu_census'] = [{'pid': 10}]
    if mutation == 'no_lock': status['exclusive_host'] = False
    if mutation == 'missing': samples.pop()
    if mutation == 'nonfinite': samples[1]['elapsed_s'] = float('nan')
    if mutation == 'nonmonotonic': samples.reverse()
    args = status, samples, Path('/tmp/fused-output'), Path('/tmp/fused-protocol')
    if mutation is None: check_guard(*args)
    else:
        with pytest.raises(ValueError): check_guard(*args)
