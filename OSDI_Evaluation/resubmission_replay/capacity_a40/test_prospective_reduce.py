"""Full /5 reader plumbing with independently supplied tiny CPU expectations."""
import hashlib
import importlib.metadata
import json
import unittest
from unittest.mock import patch

from OSDI_Evaluation.resubmission_replay.capacity_a40 import acquisition_contract as ac
from OSDI_Evaluation.resubmission_replay.capacity_a40 import public_reduce as reader
from OSDI_Evaluation.resubmission_replay.capacity_a40.alias_evidence import qualify
from OSDI_Evaluation.resubmission_replay.capacity_a40.test_acquisition_contract import contract_fixture
from OSDI_Evaluation.resubmission_replay.capacity_a40.test_reduce_v3 import CaptureFixture, RUNNER_REL


class ProspectiveReaderTests(CaptureFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.contract = contract_fixture()
        self.contract['endpoint']['generated_tokens'] = 2
        self.contract['placement']['host_backing'] = 'pinned'
        self.expected = {name: dict(sha256=letter*64, shape=[2, 4], dtype='torch.float16', bytes=16)
                         for name, letter in [('a.weight', 'a'), ('b.weight', 'b')]}
        self.semantics = dict(schema='capacity-alias-semantics/1', parameter_groups=[],
                             parameter_geometry={name: {k: row[k] for k in ('shape', 'dtype', 'bytes')}
                                                 for name, row in self.expected.items()})
        permission, _ = qualify(self.semantics, self.expected)
        self.put(self.public, 'alias_permission.json', permission)
        self.put(self.public, 'physical_expected.json', self.expected)
        for root in (self.public, self.native):
            scope = json.loads((root/'scope.json').read_text())
            scope.update({name: self.contract['runtime'][name] for name in ('torch', 'transformers')})
            scope['model'] = 'fixture'; scope['revision'] = 'rev'
            if root == self.native:
                scope['accelerate'] = self.contract['runtime']['accelerate']
            else:
                scope.update(physical_use=False, service_profile=False)
                scope['env'].update(DJINN_RING_STREAMING_SLOTS='2', DJINN_RING_SLOT_SIZING='exact',
                    DJINN_RING_RESIDENT_ALIASES='separate', DJINN_HOST_PAYLOAD_LIMIT_BYTES=str(8 * 2**30))
                scope['env'].update(ac.public_host_environment(self.contract))
            self.put(root, 'scope.json', scope)
            self.put(root, 'inputs.json', dict(input_ids=[1]*48, attention_mask=[1]*48))
        self.contract['model']['checkpoint_digest'] = ac.digest(json.loads((self.public/'checkpoint.json').read_text()))
        self.contract['endpoint']['input_digest'] = ac.digest(json.loads((self.public/'inputs.json').read_text()))
        for role, root in [('public', self.public/'executed_source'), ('native', self.ng/'executed_source')]:
            for name in ('run.py', 'checkpoint.py', 'guard.py', 'acquisition_contract.py', 'public_qualification.py'):
                rel = ac.PREFIX + name
                path = root/rel if role == 'public' else root/name
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists():
                    path.write_text('fixture ' + name + '\n')
            manifest = {str(path.relative_to(root)) if role == 'public' else ac.PREFIX + path.name:
                        hashlib.sha256(path.read_bytes()).hexdigest() for path in root.rglob('*.py')}
            self.contract['sources'][role] = manifest
            if role == 'public':
                self.put(self.public, 'source_manifest.json', manifest)
            else:
                report = json.loads((self.ng/'guard.json').read_text())
                report['source_hashes'] = {name.removeprefix(ac.PREFIX): sha for name, sha in manifest.items()}
                self.put(self.ng, 'guard.json', report)
        self.sha = ac.digest(ac.validate(self.contract))
        self.contract_path = self.root/'expected_contract.json'
        self.contract_path.write_bytes(ac.canonical(self.contract))
        for role, capture, guard_root in [('public', self.public, self.pg), ('native', self.native, self.ng)]:
            args = ['--model', 'fixture', '--revision', 'rev', '--tokens', '2']
            args += ['--ring-gib', '0.5', '--host-backing', 'pinned'] if role == 'public' else [
                     '--gpu-gib', '0.5', '--cpu-gib', '4']
            args += ['--contract', str(self.contract_path), '--contract-sha256', self.sha]
            report = json.loads((guard_root/'guard.json').read_text())
            report.update(args=args, contract_sha256=self.sha, requested_timeout_s=300,
                          execution_elapsed_s=2, rss_limit_bytes=112 * 2**30,
                          monitoring_policy=dict(ac.GUARD_POLICY, max_sample_gap_s=30))
            report['teardown']['deadline_s'] = 120
            self.put(guard_root, 'guard.json', report)
            (guard_root/'samples.jsonl').write_text(json.dumps(dict(elapsed_s=1,
                owned_rss=100, owned_swap=0, swap_growth=0, available=50 * 2**30,
                rss_unreadable_processes=0, foreign_gpu_pids=[])) + '\n')
            for root in (capture, guard_root):
                ac.write_binding(root, self.contract, role, 'normal' if role == 'public' else None)
        obs = self.observations()[0]
        obs.update(buffer_start_offset=0, buffer_end_offset=48, runtime_parameter_groups=[],
            host_payload_budget=dict(schema='host-payload-budget/1', limit_bytes=8 * 2**30,
                reserved_bytes=100, peak_reserved_bytes=100, rss_bytes=None, physical_resident_bytes=None,
                coverage='participating owners only'),
            resident_tensor_spans=[dict(name='a.weight', offset=0, expected_offset=0, bytes=16)],
            placement_identity=dict(schema='djinn.placement/1', worker_id='00000000-0000-4000-8000-000000000001',
                incarnation=1, fingerprint=obs['fingerprint'], content_digest='a'*64, descriptor_digest='b'*64))
        obs['streaming_layout'].update(resident_footprint_bytes=16, allocated_slots=2)
        obs['ring_slots'] = [dict(slot_id=0, offset=16, capacity_bytes=16), dict(slot_id=1, offset=32, capacity_bytes=16)]
        self.put(self.public, 'worker_observations.json', [obs])
        for root in (self.public, self.native, self.pg, self.ng):
            ac.seal_prospective_capture(root)

    def result(self):
        inventory = json.loads((self.public/'checkpoint_inventory.json').read_text())
        with patch.object(reader, '_checkpoint_inventory', return_value=(inventory, True)), \
             patch.object(reader, '_persistent_names', return_value=dict(persistent=set(inventory), nonpersistent=set())), \
             patch('OSDI_Evaluation.resubmission_replay.capacity_a40.alias_evidence.derive_semantics', return_value=self.semantics), \
             patch('OSDI_Evaluation.resubmission_replay.capacity_a40.physical_use.checkpoint_tensor_digests', return_value=self.expected):
            return reader.compare_v5(self.public, self.native, self.pg, self.ng, snapshot=self.root,
                                    contract_path=self.contract_path, contract_sha256=self.sha)

    def reseal(self, root):
        (root/'prospective_receipt.json').unlink()
        ac.seal_prospective_capture(root)

    def test_intact_prospective_route_qualifies(self):
        result = self.result()
        self.assertEqual(result['unknown'], [])
        self.assertEqual([k for k, v in result['checks'].items() if not v], [])
        self.assertEqual(result['status'], 'QUALIFIED')
        self.assertTrue(result['prospective_qualification'])
        self.assertFalse(result['publication_performance'])

    def test_matching_post_hoc_policy_cannot_replace_the_frozen_contract(self):
        for root in (self.pg, self.ng):
            report = json.loads((root/'guard.json').read_text())
            report.update(limit_mode='committed', committed_limit_bytes=2 * 1024**4)
            self.put(root, 'guard.json', report); self.reseal(root)
        result = self.result()
        self.assertTrue(result['checks']['paired_host_limit'])
        self.assertFalse(result['checks']['public_prospective_guard'])
        self.assertFalse(result['checks']['native_prospective_guard'])
        self.assertEqual(result['status'], 'NOT_ESTABLISHED')

    def test_declared_deadline_cannot_change_after_launch(self):
        report = json.loads((self.pg/'guard.json').read_text()); report['requested_timeout_s'] = 301
        self.put(self.pg, 'guard.json', report); self.reseal(self.pg)
        self.assertFalse(self.result()['checks']['public_prospective_guard'])

    def test_missing_samples_do_not_qualify(self):
        (self.pg/'samples.jsonl').unlink(); self.reseal(self.pg)
        result = self.result()
        self.assertIn('public_prospective_sampling', result['unknown'])
        self.assertEqual(result['status'], 'NOT_ESTABLISHED')

    def test_no_contract_default_does_not_claim_prospective_qualification(self):
        result = reader.compare_v5(self.public, self.native, self.pg, self.ng)
        self.assertEqual(result['status'], 'NOT_ESTABLISHED')
        self.assertFalse(result['prospective_qualification'])

    def test_self_declared_alias_group_does_not_authorize_overlap(self):
        obs = self.observations()
        obs[0]['runtime_parameter_groups'] = [['a.weight', 'b.weight']]
        self.put(self.public, 'worker_observations.json', obs); self.reseal(self.public)
        result = self.result()
        self.assertFalse(result['checks']['independent_alias_semantics'])
        self.assertEqual(result['status'], 'NOT_ESTABLISHED')

    def test_stale_worker_identity_cannot_be_a_placement_token(self):
        obs = self.observations(); obs[0]['placement_identity']['worker_id'] = 'session-first'
        self.put(self.public, 'worker_observations.json', obs); self.reseal(self.public)
        self.assertFalse(self.result()['checks']['prospective_placement_identity'])

    def test_ambient_loader_or_immutable_policy_cannot_override_contract(self):
        original = json.loads((self.public/'scope.json').read_text())
        for key, value in [('DJINN_HOST_LOAD_BUFFER_ALLOWANCE_BYTES', '999999999'),
                           ('DJINN_RETAIN_IMMUTABLE_HOST_SOURCES', '1')]:
            with self.subTest(key=key):
                changed = dict(original, env=dict(original['env'], **{key: value}))
                self.put(self.public, 'scope.json', changed); self.reseal(self.public)
                self.assertFalse(self.result()['checks']['prospective_public_environment'])

    def test_observed_host_payload_budget_must_match_limit_and_peak(self):
        original = self.observations()
        for key, value in [('limit_bytes', 9 * 2**30),
                           ('peak_reserved_bytes', 8 * 2**30 + 1),
                           ('reserved_bytes', 101),
                           ('peak_reserved_bytes', None)]:
            with self.subTest(field=key, value=value):
                changed = json.loads(json.dumps(original))
                changed[0]['host_payload_budget'][key] = value
                self.put(self.public, 'worker_observations.json', changed)
                self.reseal(self.public)
                result = self.result()
                self.assertTrue(result['checks']['prospective_public_environment'])
                self.assertFalse(result['checks']['managed_host_payload_budget'])
                self.assertEqual(result['status'], 'NOT_ESTABLISHED')

    def test_unknown_named_adapter_alias_semantics_refuses(self):
        self.semantics = None
        result = self.result()
        self.assertIn('independent_alias_semantics', result['unknown'])
        self.assertEqual(result['status'], 'NOT_ESTABLISHED')

    def select_profile(self):
        scope = json.loads((self.public/'scope.json').read_text())
        scope['service_profile'] = True
        self.put(self.public, 'scope.json', scope)
        guard = json.loads((self.pg/'guard.json').read_text())
        guard['args'].append('--service-profile')
        self.put(self.pg, 'guard.json', guard)
        for root in (self.public, self.pg):
            binding = json.loads((root/'contract_binding.json').read_text())
            binding['observation_mode'] = 'profile'
            self.put(root, 'contract_binding.json', binding)
            self.reseal(root)

    def test_profile_uses_collector_filename_and_complete_schema(self):
        self.select_profile()
        self.put(self.public, 'service_profile.json',
                 dict(schema='capacity-service-profile/1', status='COMPLETE'))
        self.reseal(self.public)
        result = self.result()
        self.assertEqual(result['unknown'], [])
        self.assertEqual([k for k, v in result['checks'].items() if not v], [])
        self.assertEqual(result['status'], 'QUALIFIED')
        self.assertFalse(result['publication_performance'])

    def test_old_profile_filename_does_not_establish_collector_artifact(self):
        self.select_profile()
        self.put(self.public, 'profile.json',
                 dict(schema='capacity-service-profile/1', status='COMPLETE'))
        self.reseal(self.public)
        result = self.result()
        self.assertFalse(result['checks']['profile_artifact_present'])
        self.assertFalse(result['checks']['profile_artifact_schema'])
        self.assertEqual(result['status'], 'NOT_ESTABLISHED')

    def test_profile_missing_invalid_or_incomplete_schema_refuses(self):
        self.select_profile()
        for text in ('{}', '[]', 'malformed JSON',
                     '{"schema":"capacity-service-profile/0","status":"COMPLETE"}',
                     '{"schema":"capacity-service-profile/1","status":"INCOMPLETE"}'):
            with self.subTest(artifact=text):
                (self.public/'service_profile.json').write_text(text)
                self.reseal(self.public)
                result = self.result()
                self.assertTrue(result['checks']['profile_artifact_present'])
                self.assertFalse(result['checks']['profile_artifact_schema'])
                self.assertEqual(result['status'], 'NOT_ESTABLISHED')
