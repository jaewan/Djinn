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


class CaptureFixture:
    """Builds one capture that qualifies, for tests that then break one thing."""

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
        self.put(self.public, 'scope.json', dict(
            tokens=2, ring_gib=RING_GIB,
            env={'DJINN_RING_HOST_BACKING': 'pinned'}, **common))
        self.put(self.native, 'scope.json', dict(tokens=2, ring_gib=RING_GIB, **common))
        self.put(self.public, 'result.json', dict(
            schema='capacity-public-final-logits/1', generated_ids=ids,
            logits_last=[1.0, 2.0], logits_shape=[1, 1, vocab],
            generated_token_count=2, requested=2, cached_generated_tokens=1,
            pending_suffix=[1], stop_reason='max_new_tokens',
            contract_present=True, session_closed=True))
        self.put(self.public, 'result_repeat.json',
                 json.loads((self.public/'result.json').read_text()))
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
                                  allocated_slots=1,
                                  host_backing_policy='pinned',
                                  pinned_host_bytes=16, host_source_bytes=0),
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
        native_source = self.ng/'executed_source'
        native_source.mkdir()
        native_manifest = {}
        for name, text in [('run.py', 'native runner\n'), ('checkpoint.py', 'checkpoint helper\n')]:
            (native_source/name).write_text(text)
            native_manifest[name] = hashlib.sha256(text.encode()).hexdigest()
        scope = json.loads((self.native/'scope.json').read_text())
        scope['source_sha256'] = native_manifest['run.py']
        self.put(self.native, 'scope.json', scope)
        self.guard(self.ng, 'native', self.native,
                   runner_sha256=native_manifest['run.py'], source_hashes=native_manifest)

    def put(self, p, name, value):
        (p/name).write_text(json.dumps(value))

    def guard(self, root, role, capture, **extra):
        record = dict(
            schema='a40-capacity-guard/2', runner=role, status='PASS',
            owned_gpu_remaining=[], capture_out=str(capture.resolve()),
            limit_mode='raw-rss', rss_limit_bytes=64 * 2**30,
            committed_limit_bytes=20 * 2**30,
            teardown=dict(cleared=True, monitor_error=None,
                          initial_processes=[], final_processes=[]))
        record.update(extra)
        self.put(root, 'guard.json', record)

    #: Gates that need the real checkpoint to establish. A synthetic capture
    #: has no snapshot, so these are legitimately unknown here and are covered
    #: directly by GeometryGateTests.
    GEOMETRY = {'inventory_total_bytes', 'inventory_alloc_count',
                'block_param_coverage', 'block_sizes_match_checkpoint',
                'slots_fit_largest_block', 'slots_disjoint_from_resident',
                'checkpoint_omissions_are_nonpersistent'}

    def result(self):
        return compare_v3(self.public, self.native, self.pg, self.ng)

    def assert_qualifies_apart_from_geometry(self):
        r = self.result()
        failed = sorted(k for k, v in r['checks'].items() if not v)
        self.assertEqual(failed, [], failed)
        self.assertEqual(set(r['unknown']), self.GEOMETRY, r['unknown'])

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


class ReducerV3Tests(CaptureFixture, unittest.TestCase):
    # -- the capture this file is about --------------------------------------

    def test_intact_capture_passes_every_gate_it_can_establish(self):
        """Everything except the checkpoint-bound geometry, which needs a snapshot."""
        self.assert_qualifies_apart_from_geometry()
        self.assertIn('UNVERIFIED', self.result()['checkpoint_geometry'])

    # -- substituted physical evidence ---------------------------------------

    def test_duplicated_block_is_rejected(self):
        obs = self.observations()
        obs[0]['physical_blocks'].append(dict(obs[0]['physical_blocks'][0]))
        self.put(self.public, 'worker_observations.json', obs)
        self.assert_rejected('blocks_unique')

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

    def make_bounded(self, **overrides):
        """A capture that used bounded host backing instead of pinning.

        The scope must declare it too: the reader now binds the declaration to
        the observation, so a capture that reports one policy and declares
        another is refused.
        """
        scope = json.loads((self.public/'scope.json').read_text())
        scope['env'] = dict(scope.get('env') or {},
                            DJINN_RING_HOST_BACKING='bounded')
        self.put(self.public, 'scope.json', scope)
        obs = self.observations()
        obs[0]['streaming_layout'].update(
            host_backing_policy='bounded', pinned_host_bytes=0,
            host_source_bytes=16)
        # No per-block pinned copy; a small pinned staging pool instead.
        obs[0]['physical_blocks'][1]['pinned'] = False
        obs[0]['staging_pool'] = [dict(bytes=8, pinned=True),
                                  dict(bytes=8, pinned=True)]
        obs[0].update(overrides)
        self.put(self.public, 'worker_observations.json', obs)
        return obs

    def test_bounded_host_backing_capture_passes_its_policy_gates(self):
        """Either policy may be used; the capture must say which, honestly."""
        self.make_bounded()
        self.assert_qualifies_apart_from_geometry()

    def test_bounded_capture_that_still_pinned_each_block_is_rejected(self):
        obs = self.make_bounded()
        obs[0]['physical_blocks'][1]['pinned'] = True
        self.put(self.public, 'worker_observations.json', obs)
        self.assert_rejected('pinned_streamed')

    def test_bounded_staging_pool_that_is_not_pinned_is_rejected(self):
        obs = self.make_bounded()
        obs[0]['staging_pool'] = [dict(bytes=8, pinned=False)]
        self.put(self.public, 'worker_observations.json', obs)
        self.assert_rejected('bounded_staging_pool')

    def test_staging_buffer_larger_than_a_slot_is_rejected(self):
        """Staging must stay a function of ring geometry, not of model size."""
        obs = self.make_bounded()
        obs[0]['staging_pool'] = [dict(bytes=17, pinned=True)]
        self.put(self.public, 'worker_observations.json', obs)
        self.assert_rejected('bounded_staging_pool')

    def test_staging_pool_exceeding_the_ring_staging_area_is_rejected(self):
        obs = self.make_bounded()
        # One slot of 16 bytes in this fixture, so three buffers overrun it.
        obs[0]['staging_pool'] = [dict(bytes=16, pinned=True)] * 3
        self.put(self.public, 'worker_observations.json', obs)
        self.assert_rejected('bounded_staging_pool')

    def test_bounded_capture_without_a_staging_pool_cannot_qualify(self):
        obs = self.make_bounded()
        obs[0].pop('staging_pool')
        self.put(self.public, 'worker_observations.json', obs)
        self.assert_unknown('bounded_staging_pool')

    def test_bounded_capture_that_actually_pinned_the_model_is_rejected(self):
        obs = self.observations()
        obs[0]['streaming_layout'].update(
            host_backing_policy='bounded', pinned_host_bytes=16,
            host_source_bytes=0)
        self.put(self.public, 'worker_observations.json', obs)
        self.assert_rejected('host_backing_consistent')

    def test_pinned_capture_reporting_no_pinned_bytes_is_rejected(self):
        obs = self.observations()
        obs[0]['streaming_layout']['pinned_host_bytes'] = 0
        self.put(self.public, 'worker_observations.json', obs)
        self.assert_rejected('host_backing_consistent')

    def test_undeclared_host_policy_cannot_qualify(self):
        """The host cost of a placement is not an optional detail."""
        obs = self.observations()
        obs[0]['streaming_layout'].pop('host_backing_policy')
        self.put(self.public, 'worker_observations.json', obs)
        self.assert_unknown('host_backing_declared')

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


class RelocatedEvidenceTests(CaptureFixture, unittest.TestCase):
    """Archiving a capture must not break re-reduction, or weaken the binding."""

    def test_relocated_capture_still_binds_by_acquisition_name(self):
        self.guard(self.pg, 'public', Path('/gone/away/public'),
                   runner_sha256=self.runner_sha)
        self.assertEqual(
            [k for k, v in self.result()['checks'].items() if not v], [])

    def test_relocation_fallback_still_rejects_a_different_capture_name(self):
        self.guard(self.pg, 'public', Path('/gone/away/some-other-capture'),
                   runner_sha256=self.runner_sha)
        self.assert_rejected('public_guard_binds_capture')

    def test_a_guard_whose_recorded_capture_still_exists_stays_strict(self):
        """The swapped-guard case: don't let the fallback launder it."""
        self.guard(self.pg, 'public', self.native, runner_sha256=self.runner_sha)
        self.assert_rejected('public_guard_binds_capture')


# --------------------------------------------------------------------------
# External review, 2026-09-13. Each of these returned QUALIFIED 50/50 against a
# real preserved capture. They exercise `physical_checks` directly because the
# defects are in the geometry gates, not in the capture plumbing.
# --------------------------------------------------------------------------

from OSDI_Evaluation.resubmission_replay.capacity_a40.public_reduce import (
    physical_checks,
)

SCOPE = dict(ring_gib=RING_GIB, env={'DJINN_RING_HOST_BACKING': 'pinned'})


def observation(blocks, slots, layout=None, **extra):
    base = dict(param_dtypes=['torch.float16'], ring_alloc_dtypes=['torch.float16'],
                ring_capacity_bytes=RING_BYTES, ring_resident_allocs=1,
                ring_streamed_allocs=2, physical_blocks=blocks, ring_slots=slots,
                buffer_start_offset=0,
                streaming_layout=dict(
                    resident_weight_bytes=sum(b['bytes'] for b in blocks if b['resident']),
                    streamed_weight_bytes_per_pass=sum(
                        b['bytes'] for b in blocks if not b['resident']),
                    resident_footprint_bytes=sum(
                        b['bytes'] for b in blocks if b['resident']),
                    allocated_slots=len(slots), host_backing_policy='pinned',
                    pinned_host_bytes=sum(b['bytes'] for b in blocks if not b['resident']),
                    host_source_bytes=0, **(layout or {})))
    base.update(extra)
    return [base]


def good_blocks():
    return [dict(name='a', bytes=16, resident=True, pinned=False, param_names=['a.weight']),
            dict(name='b', bytes=32, resident=False, pinned=True,
                 param_names=['b.weight', 'c.weight'])]


INV = {'a.weight': dict(dtype='F16', shape=[2, 4], numel=8),
       'b.weight': dict(dtype='F16', shape=[2, 4], numel=8),
       'c.weight': dict(dtype='F16', shape=[2, 4], numel=8)}
PERSISTENT = dict(persistent=set(INV), nonpersistent=set())


def evaluate(blocks, slots, inventory=INV, persistent=PERSISTENT, verified=True,
             declared='pinned'):
    return physical_checks(observation(blocks, slots), SCOPE,
                           'registration_dtype="float16"', inventory,
                           persistent=persistent, geometry_verified=verified,
                           declared_policy=declared)


class GeometryGateTests(unittest.TestCase):
    def test_intact_geometry_passes(self):
        checks, unknown = evaluate(good_blocks(),
                                   [dict(slot_id=0, offset=16, capacity_bytes=32)])
        self.assertTrue(all(checks.values()), sorted(k for k, v in checks.items() if not v))
        self.assertEqual(unknown, [])

    def test_one_byte_streaming_slots_are_rejected(self):
        """A slot must be able to hold the block it stages."""
        checks, _ = evaluate(good_blocks(),
                             [dict(slot_id=0, offset=16, capacity_bytes=1)])
        self.assertFalse(checks['slots_fit_largest_block'])

    def test_block_sizes_redistributed_but_total_kept_are_rejected(self):
        """A matching total says nothing about where the bytes are."""
        blocks = good_blocks()
        blocks[0]['bytes'] = 1
        blocks[1]['bytes'] = 47          # total still 48
        checks, _ = evaluate(blocks, [dict(slot_id=0, offset=16, capacity_bytes=64)])
        self.assertFalse(checks['block_sizes_match_checkpoint'])

    def test_unverified_geometry_cannot_qualify(self):
        """A capture's own inventory file is not independent evidence."""
        _, unknown = evaluate(good_blocks(),
                              [dict(slot_id=0, offset=16, capacity_bytes=32)],
                              verified=False)
        for name in ('inventory_total_bytes', 'block_param_coverage',
                     'block_sizes_match_checkpoint', 'slots_fit_largest_block'):
            self.assertIn(name, unknown)

    def test_nonpersistent_checkpoint_buffers_do_not_reject_a_correct_capture(self):
        """Llama-2-70B ships 803 tensors; Transformers 4.44.2 exposes 723.

        The 80 `rotary_emb.inv_freq` buffers are nonpersistent, so comparing
        block coverage against the raw checkpoint rejected a correct capture on
        three checks. TinyLlama has none, which is why it stayed invisible.
        """
        inventory = dict(INV)
        inventory['m.rotary_emb.inv_freq'] = dict(dtype='F32', shape=[64], numel=64)
        persistent = dict(persistent=set(INV),
                          nonpersistent={'m.rotary_emb.inv_freq'})
        checks, unknown = evaluate(
            good_blocks(), [dict(slot_id=0, offset=16, capacity_bytes=32)],
            inventory=inventory, persistent=persistent)
        self.assertTrue(checks['checkpoint_omissions_are_nonpersistent'])
        self.assertTrue(checks['inventory_total_bytes'])
        self.assertTrue(checks['block_param_coverage'])
        self.assertTrue(checks['inventory_alloc_count'])
        self.assertEqual(unknown, [])


class ReducerEntryPointTests(CaptureFixture, unittest.TestCase):
    """The executable path invoked version 2 and exited before /3 was defined."""

    def test_command_line_defaults_to_current_physical_boundary(self):
        from OSDI_Evaluation.resubmission_replay.capacity_a40 import public_reduce
        out = self.root/'verdict.json'
        public_reduce.main([
            '--public', str(self.public), '--native', str(self.native),
            '--public-guard', str(self.pg), '--native-guard', str(self.ng),
            '--out', str(out)])
        self.assertEqual(json.loads(out.read_text())['schema'],
                         'capacity-public-native-comparison/4')
        self.assertEqual(json.loads(out.read_text())['status'], 'NOT_ESTABLISHED')

    def test_version_3_remains_explicitly_reproducible(self):
        from OSDI_Evaluation.resubmission_replay.capacity_a40 import public_reduce
        out = self.root/'historical.json'
        public_reduce.main([
            '--public', str(self.public), '--native', str(self.native),
            '--public-guard', str(self.pg), '--native-guard', str(self.ng),
            '--schema', '3', '--out', str(out)])
        self.assertEqual(json.loads(out.read_text())['schema'],
                         'capacity-public-native-comparison/3')


class GeometryGateAttackTests(unittest.TestCase):
    """The R3 family, now against established geometry rather than aggregates."""

    def test_two_invented_one_byte_blocks_are_rejected(self):
        blocks = [dict(name='x', bytes=1, resident=True, pinned=False, param_names=['a.weight']),
                  dict(name='y', bytes=1, resident=False, pinned=True, param_names=['b.weight'])]
        checks, _ = evaluate(blocks, [dict(slot_id=0, offset=16, capacity_bytes=32)])
        self.assertFalse(checks['inventory_total_bytes'])
        self.assertFalse(checks['block_sizes_match_checkpoint'])

    def test_missing_block_is_rejected(self):
        checks, _ = evaluate(good_blocks()[:1],
                             [dict(slot_id=0, offset=16, capacity_bytes=32)])
        self.assertFalse(checks['inventory_total_bytes'])
        self.assertFalse(checks['block_param_coverage'])

    def test_wrong_allocation_count_is_rejected(self):
        obs = observation(good_blocks(), [dict(slot_id=0, offset=16, capacity_bytes=32)])
        obs[0]['ring_streamed_allocs'] = 99
        checks, _ = physical_checks(obs, SCOPE, 'registration_dtype="float16"',
                                    INV, persistent=PERSISTENT,
                                    geometry_verified=True, declared_policy='pinned')
        self.assertFalse(checks['inventory_alloc_count'])

    def test_block_covering_an_unknown_parameter_is_rejected(self):
        blocks = good_blocks()
        blocks[1]['param_names'] = ['b.weight', 'not.in.checkpoint']
        checks, _ = evaluate(blocks, [dict(slot_id=0, offset=16, capacity_bytes=32)])
        self.assertFalse(checks['block_param_coverage'])


class DeclaredPolicyTests(CaptureFixture, unittest.TestCase):
    """A declaration the reader never checks is not evidence.

    Reported by external review: a capture whose scope and environment declared
    `bounded` while its observations reported `pinned` qualified on every check,
    because the reader took the policy from the observation and then compared
    the observation against itself.
    """

    def declare(self, policy):
        scope = json.loads((self.public/'scope.json').read_text())
        scope['env'] = dict(scope.get('env') or {},
                            DJINN_RING_HOST_BACKING=policy)
        self.put(self.public, 'scope.json', scope)

    def test_declared_policy_must_match_the_observed_one(self):
        self.declare('bounded')           # observations still report pinned
        r = self.result()
        self.assertFalse(r['checks']['host_backing_declared_matches_observed'])
        self.assertEqual(r['status'], 'NOT_ESTABLISHED')

    def test_matching_declaration_passes(self):
        self.declare('pinned')
        self.assertTrue(
            self.result()['checks']['host_backing_declared_matches_observed'])

    def test_undeclared_policy_is_unknown_not_assumed(self):
        scope = json.loads((self.public/'scope.json').read_text())
        scope.pop('env', None)
        self.put(self.public, 'scope.json', scope)
        r = self.result()
        self.assertIn('host_backing_declared_matches_observed', r['unknown'])


class AddressPartitionTests(unittest.TestCase):
    """Staging must not be placed on top of resident weights."""

    def test_slot_overlapping_the_resident_region_is_rejected(self):
        checks, _ = evaluate(good_blocks(),
                             [dict(slot_id=0, offset=8, capacity_bytes=32)])
        self.assertFalse(checks['slots_disjoint_from_resident'])

    def test_slot_clear_of_the_resident_region_passes(self):
        checks, _ = evaluate(good_blocks(),
                             [dict(slot_id=0, offset=16, capacity_bytes=32)])
        self.assertTrue(checks['slots_disjoint_from_resident'])


class OmissionValidationTests(unittest.TestCase):
    """Unmatched checkpoint names must be explained, not dropped."""

    def test_unexplained_checkpoint_omission_is_rejected(self):
        inventory = dict(INV)
        inventory['model.layers.0.mlp.down_proj.weight'] = dict(
            dtype='F16', shape=[2, 4], numel=8)     # a real weight, not a buffer
        checks, _ = evaluate(good_blocks(),
                             [dict(slot_id=0, offset=16, capacity_bytes=32)],
                             inventory=inventory)
        self.assertFalse(checks['checkpoint_omissions_are_nonpersistent'])


class GuardBoundPolicyTests(CaptureFixture, unittest.TestCase):
    """The launch command is evidence about the run; the capture's scope is not.

    Binding the observed policy to `scope.json` alone leaves the check circular,
    because the capture writes both files. The guard is a separate process and
    records the argv it actually executed.
    """

    def guard_with_args(self, policy):
        g = json.loads((self.pg/'guard.json').read_text())
        g['args'] = ['--ring-gib', '0.5', '--host-backing', policy]
        self.put(self.pg, 'guard.json', g)

    def test_guard_command_decides_the_declared_policy(self):
        self.guard_with_args('bounded')       # observations report pinned
        r = self.result()
        self.assertFalse(r['checks']['host_backing_declared_matches_observed'])
        self.assertEqual(r['host_backing_declared_by'], 'guard command')

    def test_guard_command_overrides_a_disagreeing_scope(self):
        self.guard_with_args('pinned')
        scope = json.loads((self.public/'scope.json').read_text())
        scope['env']['DJINN_RING_HOST_BACKING'] = 'bounded'   # capture lies
        self.put(self.public, 'scope.json', scope)
        r = self.result()
        self.assertTrue(r['checks']['host_backing_declared_matches_observed'])
        self.assertEqual(r['host_backing_declared_by'], 'guard command')

    def test_scope_is_the_fallback_when_the_guard_records_no_policy(self):
        r = self.result()
        self.assertEqual(r['host_backing_declared_by'], 'capture scope')


class PanelAcceptanceTests(CaptureFixture, unittest.TestCase):
    """Full-reader controls for the panel's endpoint/source/budget findings."""

    def update_guard(self, root, **changes):
        record = json.loads((root/'guard.json').read_text())
        record.update(changes)
        self.put(root, 'guard.json', record)

    def test_each_repeat_endpoint_obligation_is_checked_independently(self):
        original = json.loads((self.public/'result_repeat.json').read_text())
        cases = [
            ('schema', 'unrelated-schema', 'repeat_schema'),
            ('contract_present', False, 'repeat_contract'),
            ('cached_generated_tokens', 0, 'repeat_boundary'),
            ('pending_suffix', [], 'repeat_boundary'),
            ('stop_reason', 'eos', 'repeat_stop'),
            ('generated_token_count', 1, 'repeat_count'),
            ('requested', 1, 'repeat_requested'),
            ('logits_shape', [1, 48, 2], 'repeat_shape'),
        ]
        for field, value, failure in cases:
            with self.subTest(field=field):
                self.put(self.public, 'result_repeat.json', dict(original, **{field: value}))
                result = self.result()
                self.assertTrue(result['checks']['repeat_pass_agrees'])
                self.assertFalse(result['checks'][failure])
                self.assertEqual(result['status'], 'NOT_ESTABLISHED')

    def test_native_runner_identity_must_match_scope(self):
        self.update_guard(self.ng, runner_sha256='0' * 64)
        self.assert_rejected('native_guard_runner_hash', 'native_source_validated')
        self.assertFalse(self.result()['independent_decode_implementations'])

    def test_native_scope_cannot_substitute_another_runner(self):
        scope = json.loads((self.native/'scope.json').read_text())
        scope['source_sha256'] = '0' * 64
        self.put(self.native, 'scope.json', scope)
        self.assert_rejected('native_guard_runner_hash', 'native_source_validated')

    def test_native_runner_bytes_are_rehashed(self):
        (self.ng/'executed_source/run.py').write_text('different oracle\n')
        self.assert_rejected('native_source_validated')
        self.assertFalse(self.result()['independent_decode_implementations'])

    def test_native_recorded_helper_bytes_are_rehashed(self):
        (self.ng/'executed_source/checkpoint.py').write_text('different verification\n')
        self.assert_rejected('native_source_validated')

    def test_native_manifest_cannot_read_outside_flat_capture(self):
        original = json.loads((self.ng/'guard.json').read_text())
        outside = self.ng/'outside.py'
        outside.write_text('outside recorded source tree\n')
        digest = hashlib.sha256(outside.read_bytes()).hexdigest()
        for name in ('../outside.py', str(outside.resolve()), 'nested/run.py'):
            with self.subTest(name=name):
                self.put(self.ng, 'guard.json', dict(original,
                    source_hashes=dict(original['source_hashes'], **{name: digest})))
                self.assert_unknown('native_source_validated')
                self.assertFalse(self.result()['independent_decode_implementations'])

    def test_missing_native_source_does_not_claim_independence(self):
        (self.ng/'executed_source/run.py').unlink()
        self.assert_unknown('native_source_validated')
        self.assertFalse(self.result()['independent_decode_implementations'])

    def test_missing_native_source_identity_stays_unknown(self):
        record = json.loads((self.ng/'guard.json').read_text())
        record.pop('runner_sha256')
        self.put(self.ng, 'guard.json', record)
        self.assert_unknown('native_guard_runner_hash')
        self.assertFalse(self.result()['independent_decode_implementations'])

    def test_missing_public_runner_identity_stays_unknown(self):
        record = json.loads((self.pg/'guard.json').read_text())
        record.pop('runner_sha256')
        self.put(self.pg, 'guard.json', record)
        self.assert_unknown('public_guard_runner_hash')
        self.assertFalse(self.result()['independent_decode_implementations'])

    def test_invalid_public_runner_identity_does_not_claim_independence(self):
        self.update_guard(self.pg, runner_sha256='')
        self.assert_rejected('public_guard_runner_hash')
        self.assertFalse(self.result()['independent_decode_implementations'])

    def test_invalid_public_source_does_not_claim_independence(self):
        (self.public/'executed_source'/RUNNER_REL).write_text('different public runner\n')
        self.assert_rejected('source_manifest_validated')
        self.assertFalse(self.result()['independent_decode_implementations'])

    def test_mismatched_host_modes_are_rejected(self):
        self.update_guard(self.pg, limit_mode='committed', committed_limit_bytes=2 * 1024**4)
        self.assert_rejected('paired_host_limit')

    def test_mismatched_effective_host_budgets_are_rejected(self):
        self.update_guard(self.ng, rss_limit_bytes=32 * 2**30)
        self.assert_rejected('paired_host_limit')

    def test_common_alternative_policy_passes_without_work_order_approval(self):
        for root in (self.pg, self.ng):
            self.update_guard(root, limit_mode='committed', committed_limit_bytes=2 * 1024**4)
        self.assert_qualifies_apart_from_geometry()
        result = self.result()
        self.assertTrue(result['checks']['paired_host_limit'])
        self.assertEqual(result['resource_policies']['public']['effective_limit_bytes'], 2 * 1024**4)
        self.assertFalse(result['resource_contract']['prospective_work_order_verified'])
        self.assertFalse(result['resource_contract']['requested_guard_deadline_verified'])
        self.assertTrue(result['limitations'])

    def test_inactive_budget_does_not_change_effective_policy(self):
        self.update_guard(self.pg, committed_limit_bytes=2 * 1024**4)
        self.assert_qualifies_apart_from_geometry()
        self.assertTrue(self.result()['checks']['paired_host_limit'])

    def test_missing_host_budget_stays_unknown(self):
        record = json.loads((self.ng/'guard.json').read_text())
        record.pop('rss_limit_bytes')
        self.put(self.ng, 'guard.json', record)
        self.assert_unknown('native_host_limit_declared', 'paired_host_limit')

    def test_invalid_host_budget_cannot_establish_pairing(self):
        for budget in (0, -1, True, '112 GiB'):
            with self.subTest(budget=budget):
                self.update_guard(self.ng, rss_limit_bytes=budget)
                self.assert_rejected('native_host_limit_declared', 'paired_host_limit')
