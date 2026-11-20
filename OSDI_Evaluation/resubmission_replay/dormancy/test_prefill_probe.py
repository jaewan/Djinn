import torch

from OSDI_Evaluation.resubmission_replay.dormancy.test_decode_cohort import fixture
from OSDI_Evaluation.resubmission_replay.dormancy.prefill_probe import profile_generation
from djinn.server.generation_projection import run_generation_with_projection


def test_prefill_probe_matches_uninstrumented_and_removes_hooks(fixture):
    model, _ = fixture
    ids = torch.tensor([[1, 5, 8, 9]])
    expected = run_generation_with_projection(model, {'input_ids': ids},
        {'max_new_tokens': 3, 'generation_projection': 'qwen2_last_position_v1'})
    hooks = (len(model._forward_pre_hooks), len(model._forward_hooks))
    observed = profile_generation(model, ids, steps=3, projection='qwen2_last_position_v1')
    assert observed['generated_ids'] == expected['generated_ids'].tolist()
    assert observed['prefill']['input_tokens'] == 4
    assert [r['input_tokens'] for r in observed['decode']] == [1, 1]
    assert 'device_forward_ms' not in observed['prefill']
    assert hooks == (len(model._forward_pre_hooks), len(model._forward_hooks))
