import copy
import hashlib
import importlib.metadata
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from OSDI_Evaluation.resubmission_replay.capacity_a40 import acquisition_contract as ac
from OSDI_Evaluation.resubmission_replay.capacity_a40.alias_evidence import model_semantics, qualify, spans_allowed, derive_semantics
from OSDI_Evaluation.resubmission_replay.capacity_a40.physical_use import tensor_digest
from OSDI_Evaluation.resubmission_replay.capacity_a40.prospective_checks import sampling_checks, placement_valid, alias_placement_checks


def contract_fixture():
    manifest = {ac.PREFIX + n: 'a' * 64 for n in ('run.py', 'checkpoint.py', 'guard.py',
                'acquisition_contract.py', 'public_qualification.py')}
    return dict(schema=ac.SCHEMA, experiment_id='cpu-controls',
        model=dict(id='fixture', revision='rev', checkpoint_digest='b' * 64),
        runtime={name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'accelerate')},
        endpoint=dict(prompt_tokens=48, generated_tokens=4, public_requests=2,
                      comparison='exact-ids-final-logits-and-continuation', stop_on_eos=False,
                      input_digest='c' * 64),
        placement=dict(ring_bytes=2**29, slots=2, slot_sizing='exact', host_backing='bounded',
                       resident_aliases='separate', native_gpu_bytes=2**29, native_cpu_bytes=4 * 2**30,
                       dtype='float16', attention='eager', host_payload_limit_bytes=8 * 2**30,
                       host_load_buffer_allowance_bytes=16 * 2**20, retain_immutable_sources=False,
                       placement_identity='djinn.placement/1'),
        guard=dict(ac.GUARD_POLICY, mode='raw-rss', limit_bytes=112 * 2**30,
                   timeout_s=300, max_sample_gap_s=30), public_modes=['normal', 'physical', 'profile'],
        sources=dict(public=dict(manifest, **{'djinn/runtime.py': 'd' * 64}), native=manifest))


def tensor_row(tensor):
    return dict(sha256=tensor_digest(tensor), shape=list(tensor.shape),
                dtype=str(tensor.dtype), bytes=tensor.numel() * tensor.element_size())


def test_execution_contract_binds_opt_in_features_and_roster():
    contract = contract_fixture()
    contract['schema'] = ac.EXECUTION_SCHEMA
    contract['execution'] = dict(mapped_hash_pageout=True, offloop_model_launch=True, request_timeout_s=300,
                                 ring_turnover=True, turnover_allowed_models=['fixture'])
    assert ac.validate(contract) == contract
    env = ac.public_host_environment(contract)
    assert env['DJINN_HASH_MAPPED_PAGEOUT'] == '1'
    assert env['DJINN_OFFLOOP_MODEL_LAUNCH'] == '1'
    assert env['DJINN_ENABLE_RING_TURNOVER'] == '1'
    assert env['DJINN_RING_TURNOVER_ALLOWED_MODELS'] == 'fixture'
    assert env['DJINN_MODEL_EXECUTION_TIMEOUT_S'] == '300'
    for mutation in ('unknown', 'boolean', 'missing_roster', 'wrong_model', 'no_turnover', 'timeout'):
        bad = copy.deepcopy(contract)
        if mutation == 'unknown': bad['execution']['producer_thread'] = True
        elif mutation == 'boolean': bad['execution']['mapped_hash_pageout'] = 1
        elif mutation == 'missing_roster': bad['execution']['turnover_allowed_models'] = []
        elif mutation == 'wrong_model': bad['execution']['turnover_allowed_models'] = ['different']
        elif mutation == 'timeout': bad['execution']['request_timeout_s'] = 301
        else: bad['execution']['ring_turnover'] = False
        with pytest.raises(ValueError, match='CONTRACT_SCHEMA'):
            ac.validate(bad)


def test_execution_contract_disables_ambient_features_and_preserves_legacy_reader_scope():
    legacy = contract_fixture()
    legacy_env = ac.public_host_environment(legacy)
    assert 'DJINN_HASH_MAPPED_PAGEOUT' not in legacy_env
    contract = copy.deepcopy(legacy)
    contract['schema'] = ac.EXECUTION_SCHEMA
    contract['execution'] = dict(mapped_hash_pageout=False, offloop_model_launch=False, request_timeout_s=300,
                                 ring_turnover=False, turnover_allowed_models=[])
    ac.validate(contract)
    env = ac.public_host_environment(contract)
    assert env['DJINN_HASH_MAPPED_PAGEOUT'] == env['DJINN_OFFLOOP_MODEL_LAUNCH'] == env['DJINN_ENABLE_RING_TURNOVER'] == '0'
    assert env['DJINN_RING_TURNOVER_ALLOWED_MODELS'] == ''
    assert ac.validate(legacy) == legacy


def test_contract_digest_is_canonical_and_requires_external_identity(tmp_path):
    contract = ac.validate(contract_fixture())
    path = tmp_path/'contract.json'
    path.write_text(json.dumps(contract, indent=4))
    assert ac.load(path, ac.digest(contract)) == contract
    with pytest.raises(ValueError, match='DIGEST_REQUIRED'):
        ac.load(path, None)
    contract['guard']['timeout_s'] += 1
    path.write_text(json.dumps(contract))
    with pytest.raises(ValueError, match='DIGEST_MISMATCH'):
        ac.load(path, 'a' * 64)


@pytest.mark.parametrize('field,value', [('timeout_s', 0), ('timeout_s', True),
    ('max_sample_gap_s', -1), ('unknown_policy', 'assume-zero'), ('ownership', 'all-processes')])
def test_invalid_guard_contract_is_refused(field, value):
    contract = contract_fixture(); contract['guard'][field] = value
    with pytest.raises(ValueError, match='CONTRACT_SCHEMA'):
        ac.validate(contract)


def test_contract_sources_include_both_arms_and_safe_paths():
    for mutation in ('missing_native', 'missing_runtime', 'traversal', 'absolute'):
        contract = contract_fixture()
        if mutation == 'missing_native':
            contract['sources'].pop('native')
        elif mutation == 'missing_runtime':
            contract['sources']['public'].pop('djinn/runtime.py')
        else:
            name = '../outside.py' if mutation == 'traversal' else '/outside.py'
            contract['sources']['native'][name] = 'a' * 64
        with pytest.raises(ValueError, match='CONTRACT_SCHEMA'):
            ac.validate(contract)


def test_binding_and_receipt_are_immutable_and_detect_changed_leaves(tmp_path):
    contract = contract_fixture()
    ac.write_binding(tmp_path, contract, 'public', 'normal')
    (tmp_path/'result.json').write_text('{}')
    ac.seal_prospective_capture(tmp_path)
    assert ac.receipt_valid(tmp_path)
    with pytest.raises(FileExistsError):
        ac.write_binding(tmp_path, contract, 'public', 'normal')
    (tmp_path/'result.json').write_text('{"changed":true}')
    assert not ac.receipt_valid(tmp_path)


def test_preflight_refuses_changed_deadline_before_source_or_launch(monkeypatch):
    contract = contract_fixture()
    touched = []
    monkeypatch.setattr(ac, 'verify_sources', lambda *a: touched.append(True))
    argv = ['--model', 'fixture', '--revision', 'rev', '--tokens', '4', '--ring-gib', '0.5',
            '--host-backing', 'bounded']
    with pytest.raises(ValueError, match='GUARD_POLICY_MISMATCH'):
        ac.guard_preflight(contract, 'public', argv, mode='raw-rss', effective_limit_bytes=112 * 2**30, timeout_s=301)
    assert not touched
    assert ac.guard_preflight(contract, 'public', argv, mode='raw-rss',
                              effective_limit_bytes=112 * 2**30, timeout_s=300) == 'normal'
    assert touched == [True]


@pytest.mark.parametrize('extra', [['--tokens', '3'], ['--host-backing', 'pinned'],
                                  ['--resident-aliases', 'exact'], ['--revision', 'different']])
def test_preflight_binds_actual_runner_endpoint_and_placement(extra):
    contract = contract_fixture()
    args = ac.runner_namespace(['--model', 'fixture', '--revision', 'rev', '--tokens', '4',
        '--ring-gib', '0.5', '--host-backing', 'bounded', *extra], 'public')
    with pytest.raises(ValueError, match='CONTRACT_'):
        ac.validate_runner(contract, 'public', args)


def test_normal_physical_profile_modes_cannot_be_conflated():
    with pytest.raises(ValueError, match='must be separate'):
        ac.mode_from_args(SimpleNamespace(physical_use=True, service_profile=True))
    assert ac.mode_from_args(SimpleNamespace(service_profile=True)) == 'profile'


def test_monitoring_coverage_budget_and_unknown_controls():
    policy = contract_fixture()['guard']
    sample = dict(elapsed_s=1, owned_rss=3 * 2**30, owned_swap=0, available=50 * 2**30,
                  rss_unreadable_processes=0, foreign_gpu_pids=[], swap_growth=0)
    assert all(sampling_checks([sample], dict(execution_elapsed_s=2), policy).values())
    for field, value, check in [('owned_rss', 113 * 2**30, 'samples_within_contract'),
            ('owned_rss', None, 'samples_within_contract'), ('available', 9 * 2**30, 'samples_within_contract'),
            ('foreign_gpu_pids', [123], 'samples_within_contract'), ('elapsed_s', 31, 'sample_coverage')]:
        checks = sampling_checks([dict(sample, **{field: value})], dict(execution_elapsed_s=32), policy)
        assert checks[check] is False
    fallback = dict(sample, owned_swap=None, swap_growth=257 * 2**20)
    assert sampling_checks([fallback], dict(execution_elapsed_s=2), policy)['samples_within_contract'] is False
    assert sampling_checks([], dict(execution_elapsed_s=2), policy)['sample_coverage'] is False


def test_parameter_identity_not_equal_values_authorizes_aliases():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a = torch.nn.Parameter(torch.ones(4, dtype=torch.float16))
            self.b = self.a
            self.c = torch.nn.Parameter(self.a.detach().clone())
    model = Model()
    semantics = model_semantics(model)
    expected = {name: tensor_row(tensor) for name, tensor in model.state_dict().items()}
    permission, expanded = qualify(semantics, expected)
    assert permission['groups'] == [['a', 'b']]
    assert spans_allowed([('a', 0, 8), ('b', 0, 8), ('c', 8, 16)], permission['groups'])
    assert not spans_allowed([('a', 0, 8), ('c', 0, 8)], permission['groups'])
    assert not spans_allowed([('a', 0, 8), ('b', 4, 12)], permission['groups'])
    expected['b']['sha256'] = '0' * 64
    with pytest.raises(ValueError, match='CHECKPOINT_SEMANTICS_MISMATCH'):
        qualify(semantics, expected)


def test_omitted_tied_tensor_requires_architecture_and_checkpoint_source():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a = torch.nn.Parameter(torch.ones(4, dtype=torch.float16))
            self.b = self.a
    model = Model(); semantics = model_semantics(model)
    permission, expected = qualify(semantics, {'a': tensor_row(model.a)})
    assert expected['b'] == expected['a']
    assert permission['checkpoint_derived_names'] == {'b': 'a'}
    with pytest.raises(ValueError, match='SOURCE_MISSING'):
        qualify(semantics, {})


def test_meta_architecture_does_not_treat_all_null_pointers_as_aliases(tmp_path):
    from transformers import LlamaConfig
    config = LlamaConfig(vocab_size=8, hidden_size=4, intermediate_size=8, num_hidden_layers=2,
                         num_attention_heads=1, num_key_value_heads=1, tie_word_embeddings=True)
    config.save_pretrained(tmp_path)
    semantics = derive_semantics(tmp_path)
    assert semantics['parameter_groups'] == [['lm_head.weight', 'model.embed_tokens.weight']]
    assert len(semantics['parameter_geometry']) > 2


def test_placement_epoch_is_not_a_pass_or_image_generation():
    placement = dict(schema='djinn.placement/1', worker_id='00000000-0000-4000-8000-000000000001',
        incarnation=1, fingerprint='full-fingerprint', content_digest='a'*64, descriptor_digest='b'*64)
    assert placement_valid(placement, 'full-fingerprint')
    for changes in (dict(incarnation=True), dict(worker_id='request-1'), dict(descriptor_digest=None),
                    dict(fingerprint='another'), dict(pass_id=1)):
        assert not placement_valid(dict(placement, **changes), 'full-fingerprint')
