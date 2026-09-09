"""Small schema controls plus saved-data mutation discrimination; CPU/stdlib."""
import copy
import json
from pathlib import Path
import unittest

from r9n_layout_audit import audit, replay_frozen_selector, tensor_template


class LayoutAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[2] / 'artifacts/resubmission'
        def load(arm, name):
            return json.loads((root / f'20260908_r9i_qualify_opt_{arm}_b0_v2' / name).read_text())
        cls.d = load('djinn_tail32_one', 'result.json')
        cls.n = load('nn_tail33', 'result.json')
        cls.ready = load('nn_tail33', 'ready.json')
        cls.selector_source = (root / '20260908_r9i_qualify_opt_djinn_tail32_one_b0_v2'
            / 'executed_source/djinn/backend/runtime/ring_buffer.py').read_text()

    def test_saved_bytes_and_nontrivial_capacity_threshold(self):
        result = audit(self.d, self.n, self.ready)
        self.assertEqual(result['checked_events'], {'djinn_tail32_one': 288, 'nn_tail33': 288})
        self.assertEqual(result['episode_bytes'], {
            'djinn': 59198963712, 'nn': 55499028480, 'difference': 3699935232})
        self.assertEqual(result['fixed_ring_alias_only_shortfall_for_layer33_bytes'], 269914112)
        profile = result['single_derived_profile']
        self.assertEqual(profile['capacity_bytes'], 42682716160)
        self.assertEqual(profile['legacy_same_cap_shortfall_for_33_layers_AND_resident_head_bytes'], 720699392)
        self.assertEqual(profile['legacy_same_cap_episode_bytes'], 59823224832)

    def test_actual_frozen_selector_catches_late_head_tradeoff(self):
        blocks = self.d['rows'][0]['execution']['capture']['ring_blocks']
        old = replay_frozen_selector(self.selector_source, blocks, 42412802048)
        derived = replay_frozen_selector(self.selector_source, blocks, 42682716160)
        self.assertEqual(old['resident_layer_count'], 32)
        self.assertIn('lm_head', old['resident_blocks'])
        self.assertEqual(derived['resident_layer_count'], 33)
        self.assertIn('lm_head', derived['streamed_blocks'])
        # Reordering the head before decoder layers reverses the placement.
        # Thus mandatory-head residency cannot be silently assumed by arithmetic.
        head_first = [blocks[-1]] + blocks[:-1]
        reordered = replay_frozen_selector(self.selector_source, head_first, 42682716160)
        self.assertEqual(reordered['resident_layer_count'], 32)
        self.assertIn('lm_head', reordered['resident_blocks'])

    def test_template_has_independently_sized_biases(self):
        value = tensor_template()
        self.assertEqual(len(value), 16)
        self.assertEqual(value['fc1', 'bias'], 57344)
        self.assertEqual(value['fc2', 'bias'], 14336)
        self.assertEqual(sum(value.values()), 1233311744)

    def test_saved_input_mutations_rejected(self):
        def resident(v): v[0]['rows'][0]['execution']['capture']['ring_blocks'][18]['resident'] = True
        def drop_d_copy(v): v[0]['rows'][0]['execution']['capture']['copies'].pop()
        def d_bytes(v): v[0]['rows'][0]['execution']['capture']['copies'][0]['bytes'] -= 1
        def d_completion(v): v[0]['rows'][0]['execution']['capture']['copy_completions'][0] = False
        def drop_n_copy(v): v[1]['rows'][0]['execution']['capture']['offload_observation']['copies'].pop()
        def wrong_n_size(v): v[1]['rows'][0]['execution']['capture']['offload_observation']['copies'][0]['bytes'] += 16
        def suffix_copy(v): v[0]['rows'][0]['execution']['identity']['copies'].append({'block': 3, 'bytes': 1233311744})
        def slack(v): v[0]['rows'][0]['execution']['capture']['ring_layout']['unused_bytes'] += 1
        def missing_case(v): v[0]['rows'].pop()
        def mapping(v): v[2]['placement']['device_map']['model.decoder.layers.15'] = 'cpu'
        def allocation(v): v[2]['placement']['resources']['cuda_allocated'] += 720699392
        def alignment(v): v[0]['rows'][0]['execution']['capture']['ring_layout']['resident_footprint_bytes'] += 16
        for mutate in (resident, drop_d_copy, d_bytes, d_completion, drop_n_copy,
                       wrong_n_size, suffix_copy, slack, missing_case, mapping,
                       allocation, alignment):
            with self.subTest(mutation=mutate.__name__):
                values = copy.deepcopy((self.d, self.n, self.ready))
                mutate(values)
                with self.assertRaises(ValueError):
                    audit(*values)


if __name__ == '__main__':
    unittest.main()
