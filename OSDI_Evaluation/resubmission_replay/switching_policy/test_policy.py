"""Stdlib policy/control tests, not model/GPU qualification."""
import contextlib
import copy
import io
import unittest

import policy


class PolicyTests(unittest.TestCase):
    def rows(self, placement='contiguous'):
        return policy.plan_lru(policy.TRACE, policy.FIXTURE_BYTES, policy.FIXTURE_BUDGET, placement)

    def audit(self, rows, placement='contiguous'):
        return policy.audit_lru_history(policy.TRACE, policy.FIXTURE_BYTES,
                                        policy.FIXTURE_BUDGET, rows, placement)

    def test_selected_history_has_hits_and_one_and_two_victim_misses(self):
        rows = self.rows()
        self.assertEqual([r['ordinal'] for r in rows if r['hit']], [2, 4, 7, 8, 10, 11])
        self.assertEqual(rows[3]['evicted'], ['C', 'A'])
        self.assertEqual(rows[6]['evicted'], ['B'])
        self.assertEqual(rows[9]['evicted'], ['A'])
        summary = self.audit(rows)
        self.assertEqual((summary['hits'], summary['misses'], summary['evictions']), (6, 6, 4))
        self.assertEqual((summary['compulsory_misses'], summary['capacity_misses']), (3, 3))

    def test_packed_comparator_has_same_byte_limit_without_ring_constraint(self):
        rows = self.rows('packed')
        self.assertTrue(all(r['offset'] is None for r in rows))
        self.assertEqual(self.audit(rows, 'packed')['hits'], 6)

    def test_all_resident_history_has_only_compulsory_misses(self):
        rows = policy.plan_lru(policy.TRACE, policy.FIXTURE_BYTES, sum(policy.FIXTURE_BYTES.values()))
        summary = policy.audit_lru_history(policy.TRACE, policy.FIXTURE_BYTES,
                                          sum(policy.FIXTURE_BYTES.values()), rows)
        self.assertEqual((summary['misses'], summary['hits'], summary['evictions']), (3, 9, 0))

    def test_repeat_target_does_not_reload(self):
        rows = policy.plan_lru(['A'] * 4, {'A': 64}, 64)
        self.assertEqual([r['loaded_weight_payload_bytes'] for r in rows], [64, 0, 0, 0])
        self.assertEqual(policy.audit_lru_history(['A'] * 4, {'A': 64}, 64, rows)['hits'], 3)

    def test_no_false_eviction_when_two_models_fit(self):
        rows = policy.plan_lru(['A', 'C', 'A', 'C'], policy.FIXTURE_BYTES, policy.FIXTURE_BUDGET)
        self.assertEqual([r['evicted'] for r in rows], [[], [], [], []])
        self.assertEqual(len(rows[-1]['resident_lru_order']), 2)

    def test_fragmentation_can_require_more_evictions_than_total_byte_budget(self):
        sizes, trace = {'A': 32, 'B': 32, 'C': 32, 'D': 48}, ['A', 'B', 'C', 'B', 'D']
        contiguous = policy.plan_lru(trace, sizes, 112, 'contiguous')
        packed = policy.plan_lru(trace, sizes, 112, 'packed')
        self.assertEqual(packed[-1]['evicted'], ['A'])
        self.assertEqual(contiguous[-1]['evicted'], ['A', 'C'])
        for placement, rows in [('contiguous', contiguous), ('packed', packed)]:
            policy.audit_lru_history(trace, sizes, 112, rows, placement)

    def test_auditor_does_not_call_planner(self):
        rows = self.rows()
        saved = policy.plan_lru
        policy.plan_lru = lambda *a, **k: self.fail('auditor reused planner')
        try:
            self.assertEqual(self.audit(rows)['requests'], 12)
        finally:
            policy.plan_lru = saved

    def test_wrong_hit_is_detected(self):
        rows = self.rows(); rows[2]['hit'] = False
        with self.assertRaises(ValueError): self.audit(rows)

    def test_wrong_victim_order_is_detected(self):
        rows = self.rows(); rows[3]['evicted'] = ['A', 'C']
        with self.assertRaises(ValueError): self.audit(rows)

    def test_evict_all_policy_is_not_lru(self):
        rows = self.rows(); rows[6]['evicted'] = ['B', 'C']
        with self.assertRaises(ValueError): self.audit(rows)

    def test_omitted_eviction_is_detected(self):
        rows = self.rows(); rows[3]['evicted'] = ['C']
        with self.assertRaises(ValueError): self.audit(rows)

    def test_duplicate_request_is_detected(self):
        rows = self.rows(); rows.insert(1, copy.deepcopy(rows[0]))
        with self.assertRaises(ValueError): self.audit(rows)

    def test_count_only_correct_but_wrong_model_order_is_detected(self):
        rows = self.rows(); rows[0]['model'], rows[1]['model'] = rows[1]['model'], rows[0]['model']
        with self.assertRaises(ValueError): self.audit(rows)

    def test_payload_from_requested_not_missed_weights_is_detected(self):
        rows = self.rows(); rows[2]['loaded_weight_payload_bytes'] = policy.FIXTURE_BYTES['A']
        with self.assertRaises(ValueError): self.audit(rows)

    def test_wrong_offset_and_wrong_resident_bytes_are_detected(self):
        for key, value in [('offset', 16), ('resident_bytes', 1), ('resident_lru_order', [])]:
            with self.subTest(key=key):
                rows = self.rows(); rows[0][key] = value
                with self.assertRaises(ValueError): self.audit(rows)

    def test_cold_miss_cannot_be_counted_as_capacity_miss(self):
        rows = self.rows(); rows[0]['miss_class'] = 'capacity'
        with self.assertRaises(ValueError): self.audit(rows)

    def test_unknown_oversized_or_invalid_geometry_refuses(self):
        for trace, sizes, budget in [([], {'A': 16}, 32), (['B'], {'A': 16}, 32),
                                     (['A'], {'A': 64}, 32), (['A'], {'A': None}, 32),
                                     (['A'], {'A': 17}, 32), (['A'], {'A': 16}, True)]:
            with self.subTest(trace=trace, sizes=sizes, budget=budget):
                with self.assertRaises(ValueError): policy.plan_lru(trace, sizes, budget)


def request_fixture():
    oracle = {'model': 'A', 'revision': 'CPU_SCHEMA_FIXTURE_NOT_A_CHECKPOINT',
              'input_ids': [1, 2, 3], 'generated_ids': list(range(50))}
    row = dict(copy.deepcopy(oracle), generated_token_count=50, setup_finished_ns=10,
               request_start_ns=20, output_received_ns=90, close_ack_ns=100,
               service_cycle_end_ns=100, close_success=True,
               weight_h2d_bytes=64, weight_d2h_bytes=32,
               buffer_h2d_bytes=0, buffer_d2h_bytes=0,
               operations=[{'kind': 'd2h', 'role': 'victim_retirement', 'start_ns': 20, 'end_ns': 30},
                           {'kind': 'h2d', 'role': 'activation', 'start_ns': 30, 'end_ns': 40},
                           {'kind': 'forward', 'role': 'generation', 'start_ns': 40, 'end_ns': 90},
                           {'kind': 'close', 'role': 'session_close', 'start_ns': 90, 'end_ns': 100}])
    return row, oracle


class CompletedWorkTests(unittest.TestCase):
    def test_real_contract_shape_not_execution_claim(self):
        row, oracle = request_fixture()
        self.assertEqual(policy.validate_completed_request(row, oracle),
                         {'response_ns': 70, 'service_cycle_ns': 80})

    def test_same_count_wrong_tokens_fail(self):
        row, oracle = request_fixture(); row['generated_ids'][-1] = 900
        with self.assertRaises(ValueError): policy.validate_completed_request(row, oracle)

    def test_requested_G50_but_short_actual_output_fails(self):
        row, oracle = request_fixture(); row['generated_ids'] = [1]
        with self.assertRaises(ValueError): policy.validate_completed_request(row, oracle)

    def test_model_revision_input_and_close_failures_detected(self):
        for key, value in [('model', 'B'), ('revision', 'main'), ('input_ids', [9]), ('close_success', False)]:
            with self.subTest(key=key):
                row, oracle = request_fixture(); row[key] = value
                with self.assertRaises(ValueError): policy.validate_completed_request(row, oracle)

    def test_cold_load_cannot_be_hidden_inside_warm_interval(self):
        row, oracle = request_fixture(); row['setup_finished_ns'] = 40
        with self.assertRaises(ValueError): policy.validate_completed_request(row, oracle)

    def test_d2h_before_start_cannot_escape_service_cost(self):
        row, oracle = request_fixture(); row['operations'][0]['start_ns'] = 19
        with self.assertRaises(ValueError): policy.validate_completed_request(row, oracle)

    def test_nonzero_d2h_cannot_disappear_from_observation(self):
        row, oracle = request_fixture(); row['operations'].pop(0)
        with self.assertRaises(ValueError): policy.validate_completed_request(row, oracle)

    def test_capable_host_retained_baseline_may_have_zero_d2h(self):
        row, oracle = request_fixture(); row['weight_d2h_bytes'] = 0; row['operations'].pop(0)
        self.assertEqual(policy.validate_completed_request(row, oracle)['response_ns'], 70)

    def test_post_response_retirement_after_close_is_charged_to_cycle(self):
        row, oracle = request_fixture()
        row['operations'][0].update(role='completed_request_cleanup', start_ns=101, end_ns=110)
        row['operations'].append({'kind': 'retire', 'role': 'completed_request_cleanup',
                                  'start_ns': 100, 'end_ns': 120})
        row['service_cycle_end_ns'] = 120
        self.assertEqual(policy.validate_completed_request(row, oracle),
                         {'response_ns': 70, 'service_cycle_ns': 100})

    def test_late_forward_is_not_post_response_cleanup(self):
        for role in ('generation', 'completed_request_cleanup'):
            with self.subTest(role=role):
                row, oracle = request_fixture()
                row['operations'][2].update(role=role, start_ns=91, end_ns=99)
                with self.assertRaises(ValueError): policy.validate_completed_request(row, oracle)

    def test_late_activation_and_admission_retirement_are_rejected(self):
        for index in (0, 1):
            with self.subTest(index=index):
                row, oracle = request_fixture()
                row['operations'][index].update(start_ns=91, end_ns=99)
                with self.assertRaises(ValueError): policy.validate_completed_request(row, oracle)

    def test_close_must_follow_output_and_match_ack(self):
        for begin, end in [(21, 22), (95, 95), (95, 99), (90, 101)]:
            with self.subTest(begin=begin, end=end):
                row, oracle = request_fixture()
                row['service_cycle_end_ns'] = 110
                row['operations'][-1].update(start_ns=begin, end_ns=end)
                with self.assertRaises(ValueError): policy.validate_completed_request(row, oracle)

    def test_zero_duration_forward_and_incurred_transfer_rejected(self):
        for index in (0, 1, 2):
            with self.subTest(index=index):
                row, oracle = request_fixture()
                row['operations'][index]['end_ns'] = row['operations'][index]['start_ns']
                with self.assertRaises(ValueError): policy.validate_completed_request(row, oracle)

    def test_post_close_cleanup_cannot_escape_cycle(self):
        row, oracle = request_fixture()
        row['operations'][0].update(role='completed_request_cleanup', start_ns=100, end_ns=110)
        with self.assertRaises(ValueError): policy.validate_completed_request(row, oracle)

    def test_duplicate_close_is_not_complete_evidence(self):
        row, oracle = request_fixture()
        row['operations'].append(copy.deepcopy(row['operations'][-1]))
        with self.assertRaises(ValueError): policy.validate_completed_request(row, oracle)

    def test_unknown_transfer_bytes_do_not_become_zero(self):
        row, oracle = request_fixture(); row['weight_d2h_bytes'] = None
        with self.assertRaises(ValueError): policy.validate_completed_request(row, oracle)

    def test_unknown_host_memory_does_not_become_zero(self):
        with self.assertRaises(ValueError): policy.host_inventory_bytes([{'storage_id': 'a', 'bytes': None}])

    def test_cumulative_host_storage_counts_all_images_but_not_alias_names(self):
        images = [{'storage_id': 'a', 'bytes': 64}, {'storage_id': 'b', 'bytes': 32},
                  {'storage_id': 'c', 'bytes': 16}, {'storage_id': 'a', 'bytes': 64}]
        self.assertEqual(policy.host_inventory_bytes(images), 112)
        images.append({'storage_id': 'a-transient-copy', 'bytes': 64})
        self.assertEqual(policy.host_inventory_bytes(images), 176)

    def test_inconsistent_host_size_refuses(self):
        with self.assertRaises(ValueError):
            policy.host_inventory_bytes([{'storage_id': 'a', 'bytes': 16}, {'storage_id': 'a', 'bytes': 32}])

    def test_no_gpu_launch_can_be_inferred_from_cpu_success(self):
        with contextlib.redirect_stdout(io.StringIO()) as stream:
            self.assertEqual(policy.main(['run']), 2)
        self.assertIn('CPU_PREPARATION_ONLY', stream.getvalue())

    def test_dry_run_preserves_unresolved_model_resource_fields(self):
        protocol = policy.protocol()
        self.assertTrue(all(model['revision'] is None for model in protocol['models'].values()))
        self.assertIsNone(protocol['measured_gpu_weight_budget_bytes'])
        self.assertIsNone(protocol['measured_host_budget_bytes'])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(policy.main(['dry-run']), 0)


if __name__ == '__main__':
    unittest.main()
