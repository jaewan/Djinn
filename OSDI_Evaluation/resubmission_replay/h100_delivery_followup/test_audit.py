"""Small independent metadata/bit-check regressions; no acquisition imports."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from OSDI_Evaluation.resubmission_replay.h100_delivery_followup import audit


def screen_rows(**durations):
    rows = [{**row, 'client_episode_ns': 1000} for row in audit.EPISODES]
    for row in rows:
        row['client_episode_ns'] = durations.get(row['name'], 1000)
    return rows


def interval(start, end):
    zero = dict.fromkeys(('user_seconds', 'system_seconds', 'minor_faults', 'major_faults',
                          'voluntary_context_switches', 'involuntary_context_switches'), 0)
    return {'started_ns': start, 'ended_ns': end, 'wall_ms': (end - start) / 1e6,
            'resources_before': zero.copy(), 'resources_after': zero.copy(), 'resource_delta': zero.copy()}


def page_row(variant):
    size = audit.TENSOR_BYTES
    writes = ((size - 1) // 4096 + 1 + int((size - 1) % 4096 != 0)) if variant == 'P' else 0
    page = {'payload_bytes': size, 'storage_address_mod_page': 32,
            'os_page_size_bytes': 4096, 'intersected_os_pages': (32 + size + 4095) // 4096,
            'logical_touch_writes': writes, 'page_touch_stride_bytes': 4096}
    touched = {**interval(20, 80), **page, 'last_payload_byte_touched': True} if variant == 'P' else None
    return {'variant': variant, 'started_ns': 1, 'ended_ns': 999,
            'request_usage': interval(0, 1000), 'geometry': {'storage_pointer': 4096 + 32},
            'partition_ms': {'final_tensor_allocation': 90 / 1e6, 'tensor_receive': 897 / 1e6},
            'phase_observations': {'allocation': {**interval(10, 100), **page},
                                   'prefault': touched,
                                   'payload_receive': {**interval(101, 998), 'payload_bytes': size}},
            'page_touch_ms': touched['wall_ms'] if touched else 0, 'page_touch_writes': writes}


class AuditTests(unittest.TestCase):
    def test_screen_accepts_exact_five_percent_and_refuses_one_tick_short(self):
        rows = screen_rows(observed_2_S=950, observed_7_S=950)
        self.assertEqual(audit.paired_screen(rows)['winner'], 'S')
        rows[10]['client_episode_ns'] = 951
        result = audit.paired_screen(rows)
        self.assertIsNone(result['winner'])
        self.assertFalse(result['production_adoption_authorized'])

    def test_better_mean_cannot_mask_failed_pair_with_drifting_control(self):
        rows = screen_rows(observed_8_B=800, observed_2_S=800, observed_7_S=790)
        result = audit.paired_screen(rows)
        candidate = result['candidates'][0]
        self.assertLess(candidate['mean_episode_ms'], (1000 + 800) / 2e6)
        self.assertFalse(candidate['paired_threshold_passed'])
        self.assertIsNone(result['winner'])

    def test_exact_mean_ties_prefer_m_then_s_then_p(self):
        rows = screen_rows(**{row['name']: 900 for row in audit.EPISODES if row['variant'] != 'B'})
        self.assertEqual(audit.paired_screen(rows)['winner'], 'M')
        rows[6]['client_episode_ns'] = 951
        self.assertEqual(audit.paired_screen(rows)['winner'], 'S')
        rows[5]['client_episode_ns'] = 951
        self.assertEqual(audit.paired_screen(rows)['winner'], 'P')

    def test_screen_refuses_reordered_observations(self):
        rows = screen_rows()
        rows[4], rows[5] = rows[5], rows[4]
        with self.assertRaises(audit.Refusal):
            audit.paired_screen(rows)

    def test_restoration_receipt_is_required(self):
        policy = {'variant': 'P', 'role': 'client', 'configured': audit.expected_policy('P'),
                  'restored': True, 'foreign_change': False}
        audit.check_policy(policy, 'P', 'client')
        policy['restored'] = False
        with self.assertRaises(audit.Refusal):
            audit.check_policy(policy, 'P', 'client')

    def test_page_touch_must_be_nested_and_include_last_payload_page(self):
        row = page_row('P')
        audit.check_phases(row, 'P')
        missing_tail = copy.deepcopy(row)
        missing_tail['phase_observations']['prefault']['last_payload_byte_touched'] = False
        with self.assertRaises(audit.Refusal):
            audit.check_phases(missing_tail, 'P')
        row['phase_observations']['prefault'].update(interval(0, 80))
        with self.assertRaises(audit.Refusal):
            audit.check_phases(row, 'P')
        audit.check_phases(page_row('B'), 'B')

    def test_counter_deltas_are_checked(self):
        row = interval(0, 100)
        audit.check_interval(row, 'tiny')
        row['resources_after']['minor_faults'] = 1
        with self.assertRaises(audit.Refusal):
            audit.check_interval(row, 'tiny')

    def test_transport_byte_partition_and_bounded_drain_count_are_checked(self):
        transport = {'variant': 'B', 'policy': audit.expected_policy('B'),
                     'transport_class': 'asyncio.selector_events._SelectorSocketTransport',
                     'max_writes': 16384, 'max_drains': 16386, 'writes': 4, 'drains': 6,
                     'logical_transport_appended_bytes': 40, 'direct_attempt_accepted_bytes': 100,
                     'bytes': 140, 'write_wall_ns': 80, 'write_process_cpu_ns': 60,
                     'drain_wall_ns': 20, 'drain_process_cpu_ns': 10}
        row = {'transport': transport, 'bounded_send_ms': 200 / 1e6}
        audit.check_transport(row, 'B')
        transport['logical_transport_appended_bytes'] += 1
        with self.assertRaises(audit.Refusal):
            audit.check_transport(row, 'B')
        transport['logical_transport_appended_bytes'] -= 1
        transport['drains'] = 16387
        with self.assertRaises(audit.Refusal):
            audit.check_transport(row, 'B')

    def test_cpu_census_refuses_threshold_and_charges_new_pid_lifetime(self):
        before = {'at': 1.0, 'processes': {}}
        process = {'pid': 9, 'created': 1.1, 'cpu_seconds': .05, 'name': 'unexpected'}
        after = {'at': 2.0, 'processes': {'9': process}}
        with self.assertRaises(audit.Refusal):
            audit.check_census(before, after, set(), 'test')
        self.assertEqual(audit.check_census(before, after, {9}, 'test')['positive_deltas'], [])
        process['cpu_seconds'] = .01
        self.assertEqual(audit.check_census(before, after, set(), 'test')['new_or_reused_conservatively_charged'], 1)

    def test_duplicate_json_keys_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'duplicate.json'
            path.write_text('{"accepted": true, "accepted": false}')
            with self.assertRaises(audit.Refusal):
                audit.read_json(path)

    def test_manifest_covers_every_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'data').write_bytes(b'bounded fixture')
            audit.seal(root)
            self.assertEqual(audit.verify_manifest(root)['file_count'], 1)
            (root / 'extra').write_bytes(b'uncaptured')
            with self.assertRaises(audit.Refusal):
                audit.verify_manifest(root)

    def test_complete_bit_check_rejects_numeric_equal_signed_zero_and_tail(self):
        import torch
        shape = (1, 257, 256)
        count = 257 * 256
        tensor = torch.tensor([((index % 65521) - 32760) / 128 for index in range(count)],
                              dtype=torch.float32).reshape(shape)
        expected_hash = hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'tiny.pt'
            torch.save(tensor, path)
            result = audit.verify_tensors(root, ['tiny.pt'], expected_hash, shape=shape)
            self.assertEqual(result['elements_compared'], count)
            tensor.reshape(-1)[32760] = -0.0
            torch.save(tensor, path)
            with self.assertRaises(audit.Refusal):
                audit.verify_tensors(root, ['tiny.pt'], expected_hash, shape=shape)
            tensor.reshape(-1)[32760] = 0.0
            tensor.reshape(-1)[-1] += 1
            torch.save(tensor, path)
            with self.assertRaises(audit.Refusal):
                audit.verify_tensors(root, ['tiny.pt'], expected_hash, shape=shape)


if __name__ == '__main__':
    unittest.main()
