"""Whole-campaign negative controls, independent of producer PASS counts."""
import copy
import json
from pathlib import Path
import pytest
from comparison_reduce import aggregate, campaign_checks, protocol_digest, process_checks


def fixture():
    protocol = json.loads(Path(__file__).with_name('comparison_protocol.json').read_text())
    pairs = []
    for model, cuts in [('gpt2', (3, 6, 9)), ('opt', (15, 27, 39))]:
        for block in range(3):
            for arm in protocol['arms']:
                audit = dict(path=f'{model}/{block}/{arm}', model=model, block=block, arm=arm,
                    configuration=arm, mode='pilot', qualified=True,
                    protocol_sha256=protocol_digest(protocol), inputs={'scope': model, 'reference': model})
                rows = [dict(cut=cut, warmup=False, episode_ms=10., client_ms={'step': 5.},
                    execution={'step': {'weight_bytes': 1}}, resources=dict(cuda_peak_allocated=1,
                    cuda_peak_reserved=2, VmHWM=3), client_resources={'VmHWM': 4}) for cut in cuts for _ in range(5)]
                pairs.append((audit, {'mode': 'pilot', 'rows': rows}))
    return protocol, pairs


@pytest.mark.parametrize('mutation', [None, 'missing_exit', 'worker_failure', 'client_failure',
    'failure_record', 'malformed_exit', 'missing_worker', 'false_is_not_exit_zero'])
def test_acquisition_must_finish_cleanly(tmp_path, mutation):
    exits = {'client': 0, 'worker': 0}
    if mutation == 'worker_failure': exits['worker'] = -15
    if mutation == 'client_failure': exits['client'] = 2
    if mutation == 'missing_worker': del exits['worker']
    if mutation == 'false_is_not_exit_zero': exits['worker'] = False
    if mutation != 'missing_exit':
        (tmp_path / 'exit.json').write_text('{' if mutation == 'malformed_exit' else json.dumps(exits))
    if mutation == 'failure_record': (tmp_path / 'failure.json').write_text('{}')
    assert all(process_checks(tmp_path).values()) is (mutation is None)


def test_complete_campaign_has_three_blocks_per_contrast():
    protocol, pairs = fixture()
    result = aggregate(pairs, protocol)
    assert result['qualified'] and len(result['contrasts']) == 18
    assert all(c['independent_blocks'] == 3 for c in result['contrasts'])


@pytest.mark.parametrize('mutation', ['missing_arm', 'missing_block', 'missing_model',
    'duplicate', 'extra', 'same_capture', 'wrong_mode', 'wrong_protocol',
    'wrong_scope', 'wrong_reference', 'wrong_arm', 'failed_arm', 'empty'])
def test_mutations_cannot_qualify_campaign(mutation):
    protocol, pairs = fixture()
    if mutation == 'missing_arm': pairs.pop()
    elif mutation == 'missing_block': pairs = [p for p in pairs if p[0]['block'] != 2]
    elif mutation == 'missing_model': pairs = [p for p in pairs if p[0]['model'] != 'opt']
    elif mutation == 'duplicate': pairs[-1] = copy.deepcopy(pairs[0])
    elif mutation == 'extra': pairs.append(copy.deepcopy(pairs[0])); pairs[-1][0]['block'] = 3
    elif mutation == 'same_capture': pairs[-1][0]['path'] = pairs[0][0]['path']
    elif mutation == 'wrong_mode': pairs[-1][0]['mode'] = 'qualify'
    elif mutation == 'wrong_protocol': pairs[-1][0]['protocol_sha256'] = 'changed'
    elif mutation == 'wrong_scope': pairs[-1][0]['inputs'] = {'scope': 'changed', 'reference': 'opt'}
    elif mutation == 'wrong_reference': pairs[-1][0]['inputs'] = {'scope': 'opt', 'reference': 'changed'}
    elif mutation == 'wrong_arm': pairs[-1][0]['arm'] = 'djinn'
    elif mutation == 'failed_arm': pairs[-1][0]['qualified'] = False
    elif mutation == 'empty': pairs = []
    result = aggregate(pairs, protocol)
    assert not result['qualified'] and not result['contrasts']


def test_qualification_requires_all_arms_but_only_block_zero():
    protocol, pairs = fixture()
    pairs = [(a, r) for a, r in pairs if a['block'] == 0]
    for a, r in pairs: a['mode'] = r['mode'] = 'qualify'
    assert aggregate(pairs, protocol)['qualified']
    assert not aggregate(pairs[:-1], protocol)['qualified']


def test_unknown_schema_is_not_guessed():
    protocol, pairs = fixture(); protocol['schema'] = 'unknown'
    with pytest.raises(ValueError, match='unknown'): campaign_checks(pairs, protocol)


def test_efficiency_campaign_requires_configuration_identity_and_matched_layout():
    protocol = json.loads(Path(__file__).with_name('efficiency_protocol.json').read_text())
    _, old = fixture()
    templates = {(a['model'], a['block'], a['arm']): (a, r) for a, r in old}
    pairs = []
    for model, configs in protocol['configurations'].items():
        assert len(protocol['arm_orders'][model]) == protocol['initial_blocks']
        for block, order in enumerate(protocol['arm_orders'][model]):
            assert set(order) == set(configs) and len(order) == len(configs)
            for name, spec in configs.items():
                audit, report = copy.deepcopy(templates[(model, block, spec['arm'])])
                audit.update(configuration=name, path=f'{model}/{block}/{name}',
                    protocol_sha256=protocol_digest(protocol), weight_layouts=['same blocks and capacity'])
                pairs.append((audit, report))
    assert aggregate(pairs, protocol)['qualified']
    matched = next(a for a, _ in pairs if a['configuration'] == 'djinn_matched')
    matched['weight_layouts'] = ['different resident block, even with the same ring size']
    result = aggregate(pairs, protocol)
    assert not result['qualified'] and not result['contrasts']
