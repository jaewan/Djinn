"""E0: the /3 reader must reject substituted evidence, not just wrong numbers.

The /2 reader returned QUALIFIED for a Tiny capture whose entire physical
inventory had been replaced by two invented one-byte blocks, because it only
asked whether *some* block was resident and *some* streamed block was pinned.
It also wrote a source manifest it never rehashed, and accepted a guard report
that named neither its role nor the capture it launched.

Each test below alters exactly one thing in an otherwise qualifying capture.
Counting passing checks is not coverage; these are the substitutions the label
is supposed to exclude.
"""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from OSDI_Evaluation.resubmission_replay.capacity_a40.public_reduce import compare_v3

RING_GIB = 0.5
RING_BYTES = int(RING_GIB * 2**30)
SERVER_SOURCE = 'ServerConfig(node_id="x", registration_dtype="float16", ...)\n'
RUNNER_REL = 'OSDI_Evaluation/resubmission_replay/capacity_a40/public_qualification.py'


class ReducerV3Tests(unittest.TestCase):
    def setUp(self):
        import torch
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.public, self.native = self.root/'public', self.root/'native'
        self.pg, self.ng = self.root/'pg', self.root/'ng'
        for p in [self.public, self.native, self.pg, self.ng]:
            p.mkdir()

        ids, vocab = [0, 1], 2
        logits = torch.tensor([[2., 1.], [1., 2.]])
        torch.save(logits, self.native/'raw_logits.pt')

        common = dict(model='fixture', revision='rev', torch='2.8.0', transformers='4.44.2')
        self.put(self.public, 'scope.json', dict(tokens=2, ring_gib=RING_GIB, **common))
        self.put(self.native, 'scope.json', dict(tokens=2, ring_gib=RING_GIB, **common))
        self.put(self.public, 'result.json', dict(
            schema='capacity-public-final-logits/1', generated_ids=ids,
            logits_last=[1.0, 2.0], logits_shape=[1, 1, vocab],
            generated_token_count=2, requested=2, cached_generated_tokens=1,
            pending_suffix=[1], stop_reason='max_new_tokens',
            contract_present=True, session_closed=True))
        self.put(self.public, 'result_repeat.json', dict(
            generated_ids=ids, logits_last=[1.0, 2.0], session_closed=True))
        self.put(self.native, 'result.json', dict(generated_ids=ids, eos_disabled=True))
        for p in [self.public, self.native]:
            self.put(p, 'checkpoint.json', dict(weights=dict(sha256='abc', bytes=1)))
            self.put(p, 'inputs.json', dict(input_ids=[1, 2], attention_mask=[1, 1]))
        self.put(self.public, 'client_identity.json', dict(ghost=True, resolved_revision='rev'))

        # Independent geometry: two tensors of eight elements each.
        self.put(self.public, 'checkpoint_inventory.json', {
            'a.weight': dict(dtype='BF16', shape=[2, 4], numel=8),
            'b.weight': dict(dtype='BF16', shape=[2, 4], numel=8)})
        self.put(self.public, 'worker_observations.json', [dict(
            fingerprint='abcd1234',
            param_dtypes=['torch.float16'], param_devices=['cpu', 'cuda:0'],
            ring_alloc_dtypes=['torch.float16'], ring_buffer_device='cuda:0',
            ring_resident_allocs=1, ring_streamed_allocs=1,
            ring_capacity_bytes=RING_BYTES,
            physical_blocks=[
                dict(name='a', bytes=16, resident=True, pinned=False,
                     param_names=['a.weight']),
                dict(name='b', bytes=16, resident=False, pinned=True,
                     param_names=['b.weight'])],
            streaming_layout=dict(resident_weight_bytes=16,
                                  streamed_weight_bytes_per_pass=16,
                                  allocated_slots=1),
            ring_slots=[dict(slot_id=0, offset=0, capacity_bytes=16)])])
        (self.public/'server_executed.py').write_text(SERVER_SOURCE)

        source = self.public/'executed_source'
        manifest = {}
        for rel, text in [('djinn/server/model_cache_v23.py', 'runtime\n'),
                          (RUNNER_REL, 'runner\n')]:
            dest = source/rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(text)
            manifest[rel] = hashlib.sha256(text.encode()).hexdigest()
        self.put(self.public, 'source_manifest.json', manifest)
        self.runner_sha = manifest[RUNNER_REL]

        self.guard(self.pg, 'public', self.public, runner_sha256=self.runner_sha)
        self.guard(self.ng, 'native', self.native)

    def put(self, p, name, value):
        (p/name).write_text(json.dumps(value))

    def guard(self, root, role, capture, **extra):
        self.put(root, 'guard.json', dict(
            schema='a40-capacity-guard/2', runner=role, status='PASS',
            owned_gpu_remaining=[], capture_out=str(capture.resolve()),
            teardown=dict(cleared=True, monitor_error=None,
                          initial_processes=[], final_processes=[]),
            **extra))

    def result(self):
        return compare_v3(self.public, self.native, self.pg, self.ng)

    def observations(self):
        return json.loads((self.public/'worker_observations.json').read_text())

    def assert_rejected(self, *expected_failures):
        """The named check must have been EVALUATED and returned False.

        Deliberately strict: a check that quietly stopped being computed also
        yields NOT_ESTABLISHED, so accepting "absent or unknown" here would let
        a reader that had lost the check keep passing its own regression.
        """
        r = self.result()
        self.assertEqual(r['status'], 'NOT_ESTABLISHED')
        for name in expected_failures:
            self.assertIn(name, r['checks'],
                          f'{name} was not evaluated at all; unknown={r["unknown"]}')
            self.assertFalse(r['checks'][name], f'{name} should have caught this')

    def assert_unknown(self, *expected_unknown):
        """For evidence a capture genuinely cannot supply."""
        r = self.result()
        self.assertEqual(r['status'], 'NOT_ESTABLISHED')
        for name in expected_unknown:
            self.assertIn(name, r['unknown'])
            self.assertNotIn(name, r['checks'])

    # -- the capture this file is about --------------------------------------

    def test_intact_capture_qualifies(self):
        r = self.result()
        self.assertEqual(r['status'], 'QUALIFIED', (
            sorted(k for k, v in r['checks'].items() if not v), r['unknown']))
        self.assertEqual(r['unknown'], [])
        self.assertEqual(r['checkpoint_geometry'], 'recorded')

    # -- substituted physical evidence ---------------------------------------

    def test_two_invented_one_byte_blocks_are_rejected(self):
        """The reproduced R3 mutation: /2 returned QUALIFIED for this."""
        obs = self.observations()
        obs[0]['physical_blocks'] = [
            dict(name='invented.resident', bytes=1, resident=True, pinned=False),
            dict(name='invented.streamed', bytes=1, resident=False, pinned=True)]
        self.put(self.public, 'worker_observations.json', obs)
        self.assert_rejected('inventory_total_bytes')

    def test_missing_block_is_rejected(self):
        obs = self.observations()
        obs[0]['physical_blocks'] = obs[0]['physical_blocks'][:1]
        self.put(self.public, 'worker_observations.json', obs)
        self.assert_rejected('inventory_total_bytes')

    def test_duplicated_block_is_rejected(self):
        obs = self.observations()
        obs[0]['physical_blocks'].append(dict(obs[0]['physical_blocks'][0]))
        self.put(self.public, 'worker_observations.json', obs)
        self.assert_rejected('blocks_unique')

    def test_block_covering_an_unknown_parameter_is_rejected(self):
        obs = self.observations()
        obs[0]['physical_blocks'][1]['param_names'] = ['not.in.checkpoint']
        self.put(self.public, 'worker_observations.json', obs)
        self.assert_rejected('block_param_coverage')

    def test_wrong_allocation_count_is_rejected(self):
        obs = self.observations()
        obs[0]['ring_streamed_allocs'] = 99
        self.put(self.public, 'worker_observations.json', obs)
        self.assert_rejected('inventory_alloc_count')

    def test_false_pinning_of_a_streamed_block_is_rejected(self):
        obs = self.observations()
        obs[0]['physical_blocks'][1]['pinned'] = False
        self.put(self.public, 'worker_observations.json', obs)
        self.assert_rejected('pinned_streamed')

    def test_nothing_streamed_is_rejected(self):
        obs = self.observations()
        obs[0]['physical_blocks'][1]['resident'] = True
        self.put(self.public, 'worker_observations.json', obs)
        self.assert_rejected('resident_and_streamed')

    def test_slot_outside_the_ring_is_rejected(self):
        obs = self.observations()
        obs[0]['ring_slots'] = [dict(slot_id=0, offset=RING_BYTES, capacity_bytes=16)]
        self.put(self.public, 'worker_observations.json', obs)
        self.assert_rejected('slot_geometry')

    def test_overlapping_slots_are_rejected(self):
        obs = self.observations()
        obs[0]['ring_slots'] = [dict(slot_id=0, offset=0, capacity_bytes=16),
                                dict(slot_id=1, offset=8, capacity_bytes=16)]
        obs[0]['streaming_layout']['allocated_slots'] = 2
        self.put(self.public, 'worker_observations.json', obs)
        self.assert_rejected('slot_geometry')

    def test_layout_ledger_disagreeing_with_the_blocks_is_rejected(self):
        obs = self.observations()
        obs[0]['streaming_layout']['streamed_weight_bytes_per_pass'] = 999
        self.put(self.public, 'worker_observations.json', obs)
        self.assert_rejected('layout_partition')

    def test_wrong_ring_capacity_is_rejected(self):
        obs = self.observations()
        obs[0]['ring_capacity_bytes'] = RING_BYTES // 2
        self.put(self.public, 'worker_observations.json', obs)
        self.assert_rejected('actual_ring')

    def test_second_registered_model_is_rejected(self):
        obs = self.observations()
        self.put(self.public, 'worker_observations.json', obs + [dict(obs[0])])
        self.assert_rejected('one_model')

    # -- substituted source and guard ----------------------------------------

    def test_altered_executed_source_is_rejected(self):
        """The manifest was previously written and never rehashed."""
        (self.public/'executed_source'/RUNNER_REL).write_text('tampered\n')
        self.assert_rejected('source_manifest_validated')

    def test_source_removed_from_the_shipped_tree_is_rejected(self):
        (self.public/'executed_source'/'djinn/server/model_cache_v23.py').unlink()
        self.assert_rejected('source_manifest_validated')

    def test_missing_runtime_source_is_rejected(self):
        manifest = json.loads((self.public/'source_manifest.json').read_text())
        manifest.pop('djinn/server/model_cache_v23.py')
        (self.public/'executed_source'/'djinn/server/model_cache_v23.py').unlink()
        self.put(self.public, 'source_manifest.json', manifest)
        self.assert_rejected('manifest_covers_runtime')

    def test_swapped_guard_role_is_rejected(self):
        self.guard(self.pg, 'native', self.public, runner_sha256=self.runner_sha)
        self.assert_rejected('public_guard_role')

    def test_guard_from_another_capture_is_rejected(self):
        self.guard(self.pg, 'public', self.native, runner_sha256=self.runner_sha)
        self.assert_rejected('public_guard_binds_capture')

    def test_guard_running_a_different_runner_binary_is_rejected(self):
        self.guard(self.pg, 'public', self.public, runner_sha256='0' * 64)
        self.assert_rejected('public_guard_runner_hash')

    def test_uncleared_teardown_is_rejected(self):
        self.put(self.pg, 'guard.json', dict(
            schema='a40-capacity-guard/2', runner='public', status='PASS',
            owned_gpu_remaining=[], capture_out=str(self.public.resolve()),
            runner_sha256=self.runner_sha,
            teardown=dict(cleared=False, monitor_error=None,
                          initial_processes=[9], final_processes=[9])))
        self.assert_rejected('public_guard_teardown')

    def test_unknown_teardown_monitor_state_is_rejected(self):
        self.put(self.pg, 'guard.json', dict(
            schema='a40-capacity-guard/2', runner='public', status='PASS',
            owned_gpu_remaining=[], capture_out=str(self.public.resolve()),
            runner_sha256=self.runner_sha,
            teardown=dict(cleared=False, monitor_error='nvidia-smi timed out')))
        self.assert_rejected('public_guard_teardown')

    def test_legacy_guard_report_cannot_qualify(self):
        """A /1 guard names no role, capture or teardown: unknown, not pass."""
        self.put(self.pg, 'guard.json', dict(status='PASS', owned_gpu_remaining=[]))
        self.assert_unknown('public_guard_role', 'public_guard_binds_capture',
                            'public_guard_teardown')

    # -- substituted output ---------------------------------------------------

    def test_changed_logits_with_unchanged_argmax_is_rejected(self):
        result = json.loads((self.public/'result.json').read_text())
        result['logits_last'] = [1.5, 2.0]   # same argmax, different values
        self.put(self.public, 'result.json', result)
        self.assert_rejected('logits_equal')

    def test_omitted_output_is_rejected(self):
        result = json.loads((self.public/'result.json').read_text())
        result.pop('logits_last')
        self.put(self.public, 'result.json', result)
        self.assert_rejected('full_finite_logits')

    def test_disagreeing_repeated_pass_is_rejected(self):
        """The same placement, asked twice, must give the same answer."""
        self.put(self.public, 'result_repeat.json', dict(
            generated_ids=[0, 0], logits_last=[1.0, 2.0], session_closed=True))
        self.assert_rejected('repeat_pass_agrees')

    def test_unclosed_repeated_session_is_rejected(self):
        self.put(self.public, 'result_repeat.json', dict(
            generated_ids=[0, 1], logits_last=[1.0, 2.0], session_closed=False))
        self.assert_rejected('repeat_pass_agrees')

    def test_capture_with_a_single_pass_cannot_qualify(self):
        (self.public/'result_repeat.json').unlink()
        self.assert_unknown('repeat_pass_agrees')

    def test_unclosed_session_is_rejected(self):
        result = json.loads((self.public/'result.json').read_text())
        result['session_closed'] = False
        self.put(self.public, 'result.json', result)
        self.assert_rejected('close')

    def test_declared_registration_dtype_must_come_from_executed_source(self):
        (self.public/'server_executed.py').write_text('ServerConfig(node_id="x")\n')
        self.assert_rejected('declared_fp16_registration')

    # -- absent evidence is unknown, never a pass ----------------------------

    def test_capture_without_recorded_geometry_cannot_qualify(self):
        (self.public/'checkpoint_inventory.json').unlink()
        r = self.result()
        self.assertEqual(r['status'], 'NOT_ESTABLISHED')
        self.assertIn('inventory_total_bytes', r['unknown'])
        self.assertEqual(r['checkpoint_geometry'], 'unavailable')

    def test_capture_without_slot_or_layout_evidence_cannot_qualify(self):
        obs = self.observations()
        obs[0].pop('streaming_layout')
        self.put(self.public, 'worker_observations.json', obs)
        r = self.result()
        self.assertEqual(r['status'], 'NOT_ESTABLISHED')
        self.assertIn('layout_partition', r['unknown'])
        self.assertIn('slot_geometry', r['unknown'])


if __name__ == '__main__':
    unittest.main()
