"""CPU-only actual-prefix selection controls; no GPU/model imports or launch."""
import copy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from small_matched import extend_scores as extension
from test_r9s_oracle import history, score_report


def source(rows):
    return {'histories': rows, 'scores': score_report(rows),
            'oracle_lineage_sha256': extension.audit.oracle_lineage()}


def test_complete_known_histories_need_no_rescore():
    rows = [history()]
    selected = extension.missing_histories(rows, [source(rows)])
    assert selected['rows'] == [] and selected['missing'] == []
    assert selected['offered_positions'] == len(selected['covered']) == 4


def test_new_final_token_selects_complete_history_not_just_desired_position():
    old = history()
    actual = copy.deepcopy(old)
    actual['second_ids'][1] = 42
    selected = extension.missing_histories([actual], [source([old])])
    assert selected['rows'] == [actual] and len(selected['covered']) == 3
    assert [(r['visit'], r['step'], r['target_id']) for r in selected['missing']] == [(1, 1, 42)]


def test_nearby_prefix_cannot_supply_witness_even_when_target_matches():
    old = history()
    actual = copy.deepcopy(old)
    actual['tool_ids'][0] += 1
    selected = extension.missing_histories([actual], [source([old])])
    assert selected['rows'] == [actual]
    assert [(r['visit'], r['step']) for r in selected['missing']] == [(1, 0), (1, 1)]


def test_all_missing_histories_selected_in_original_order():
    old = history()
    a, b = history('a'), history('b')
    a['second_ids'][1] = 42
    b['prompt_ids'][0] = 15
    selected = extension.missing_histories([a, old, b], [source([old])])
    assert selected['rows'] == [a, b]
    assert len(selected['missing']) == 5 and selected['offered_positions'] == 12


@pytest.mark.parametrize('value', [-.051, float('nan'), float('-inf')])
def test_known_bad_scores_refuse_instead_of_treating_as_missing(value):
    old = history()
    actual = copy.deepcopy(old)
    actual['second_ids'][1] = 42
    bad = source([old])
    bad['scores']['rows'][0].update(selected_logit=value)
    with pytest.raises(ValueError, match='known oracle source'):
        extension.missing_histories([actual], [bad])


def test_good_duplicate_cannot_hide_bad_existing_witness():
    rows = [history()]
    good, bad = source(rows), source(rows)
    bad['scores']['rows'][0].update(selected_logit=-.1, regret_nats=.1)
    bad['scores']['rows'][0].pop('top_scores')
    with pytest.raises(ValueError, match='known oracle source'):
        extension.missing_histories(rows, [good, bad])


def test_all_matching_duplicates_retained_and_worst_used():
    rows = [history()]
    lower, higher = source(rows), source(rows)
    for row in higher['scores']['rows']:
        row.update(selected_logit=-.04, regret_nats=.04)
        row.pop('top_scores')
    selected = extension.missing_histories(rows, [lower, higher])
    assert all(row['witnesses'] == 2 and row['worst_regret_nats'] == .04 for row in selected['covered'])


def test_source_policy_and_lineage_may_not_be_relabelled():
    rows = [history()]
    for change in ('projection', 'lineage'):
        bad = source(rows)
        if change == 'projection':
            bad['scores']['reference']['projection'] = 'selected'
        else:
            bad['oracle_lineage_sha256'] = '0' * 64
        with pytest.raises(ValueError, match='known oracle source'):
            extension.missing_histories(rows, [bad])
