import copy
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fleet_common import identity
from r9s_reference import reference_ready


def example():
    case = {'id': 's0', 'prompt_ids': [1, 2], 'tool_ids': [5]}
    fx = {'rows': [case]}
    rows = []
    for v, prompt in [(0, [1, 2]), (1, [1, 2, 3, 4, 5])]:
        rows.append({'id': 's0', 'visit': v, 'prompt_ids': prompt, 'generated_ids': [3, 4],
                     'repeat_generated_ids': [3, 4], 'repeat_full_logits_exact': True, 'finite': True,
                     'repeat_prompt_identity': True, 'repeat_cache_boundary_identity': True,
                     'observed_cache_length': len(prompt) + 1, 'logical_prefix_sha256': identity(prompt + [3])})
    return {'schema': 'r9s-cached-reference/1', 'fixture': fx, 'fixture_sha256': identity(fx), 'rows': rows}


def test_new_reference_and_legacy_not_relabeled():
    assert reference_ready(example())
    assert not reference_ready({'schema': 'r9r-reference/1', 'native_controls_agree': False})
    assert reference_ready({'schema': 'r9r-reference/1', 'native_controls_agree': True})
    assert not reference_ready({'native_controls_agree': True})


def test_reference_mutations():
    mutations = [lambda r: r['rows'].pop(), lambda r: r['rows'].append(dict(r['rows'][0])),
                 lambda r: r['rows'][0].update(repeat_full_logits_exact=False),
                 lambda r: r['rows'][0].update(repeat_generated_ids=[8, 9]),
                 lambda r: r['rows'][0].update(finite=False),
                 lambda r: r['rows'][1].update(prompt_ids=[1, 2]),
                 lambda r: r['rows'][1].update(logical_prefix_sha256='wrong'),
                 lambda r: r['rows'][1].update(observed_cache_length=2),
                 lambda r: r['rows'][1].update(repeat_prompt_identity=False),
                 lambda r: r['rows'][1].update(repeat_cache_boundary_identity=False)]
    for mutate in mutations:
        r = copy.deepcopy(example())
        mutate(r)
        assert not reference_ready(r)
