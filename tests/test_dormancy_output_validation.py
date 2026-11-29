from dataclasses import replace

import pytest
import json
import hashlib

from OSDI_Evaluation.resubmission_replay.dormancy.workload import Workload, CellResult, TurnResult, write_cell
from OSDI_Evaluation.resubmission_replay.dormancy.pilot import load_cell
from OSDI_Evaluation.resubmission_replay.dormancy.output_validation import prompt_digest, validate_outputs
from OSDI_Evaluation.resubmission_replay.dormancy.search import SearchRefused


def cells():
    work = Workload(sessions=2, turns=2, generated_tokens=2)
    def make(arm):
        result = CellResult(arm, work.identity(), 2, work.think_seconds)
        result.notes['base_ids_sha256'] = prompt_digest([1, 2])
        result.turns = [TurnResult(s, t, 0, dispatched_at=.2, completed_at=1,
                                  generated_ids=[s + 3, t + 5])
                        for s in range(2) for t in range(2)]
        return result
    return work, make('reference'), make('candidate')


def test_saved_tokens_and_queueing_survive_reader_and_validate(tmp_path):
    work, reference, cell = cells()
    back = load_cell(write_cell(tmp_path, cell))
    assert back.turns[0].dispatched_at == .2
    validate_outputs(back, reference, work, [1, 2])
    assert back.notes['output_validation'] == 'matched_reference'


@pytest.mark.parametrize('fault', ['wrong_token', 'duplicate', 'missing', 'input', 'workload', 'short_reference'])
def test_output_gate_refuses_plausible_but_invalid_cells(fault):
    work, reference, cell = cells()
    if fault == 'wrong_token': cell.turns[-1].generated_ids[-1] += 1
    if fault == 'duplicate': cell.turns[-1] = cell.turns[0]
    if fault == 'missing': cell.turns.pop()
    if fault == 'input': cell.notes['base_ids_sha256'] = prompt_digest([2, 1])
    if fault == 'workload': cell.workload_identity = replace(work, generated_tokens=3).identity()
    if fault == 'short_reference': reference.turns[0].generated_ids.pop()
    with pytest.raises(SearchRefused):
        validate_outputs(cell, reference, work, [1, 2])


@pytest.mark.parametrize('mode', ['matched', 'wrong', 'no_reference', 'changed_reference'])
def test_pilot_only_promotes_output_checked_capacity(tmp_path, monkeypatch, mode):
    from OSDI_Evaluation.resubmission_replay.dormancy import pilot
    base = Workload(sessions=1, turns=2, generated_tokens=2, think_seconds=1)
    def make(work, arm):
        cell = CellResult(arm, work.identity(), work.sessions, work.think_seconds)
        cell.notes['base_ids_sha256'] = prompt_digest([1, 2])
        cell.turns = [TurnResult(s, t, 0, completed_at=1 if work.sessions <= 2 else 10,
                                generated_ids=[s + 3, t + 5])
                      for s in range(work.sessions) for t in range(work.turns)]
        return cell
    references = {}
    for n in (1, 2, 3, 4):
        work = replace(base, sessions=n)
        path = write_cell(tmp_path, make(work, 'native'))
        references[work.identity()] = dict(path=path.name,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    class Runner:
        def __init__(self, *args, **kwargs): pass
        def __call__(self, work):
            result = make(work, 'candidate')
            if mode == 'wrong': result.turns[-1].generated_ids[-1] += 1
            if mode == 'changed_reference': pytest.fail('must refuse before launch')
            return result
    monkeypatch.setattr(pilot, 'SubprocessArm', Runner)
    if mode == 'changed_reference':
        references[base.identity()]['sha256'] = '0' * 64
    plan = dict(base_ids=[1, 2], workload=base.__dict__, absolute_slo_seconds=5,
                arms=[dict(arm='candidate', python='unused')],
                reference_cells={} if mode == 'no_reference' else references)
    path = tmp_path / 'plan.json'
    path.write_text(json.dumps(plan))
    record = pilot.run_pilot(path, tmp_path / 'out', require_exclusive_device=False)['arms']['candidate']
    if mode == 'matched':
        assert record['n_max'] == record['n_max_absolute'] == 2
        assert record['output_validation'] == 'matched_reference'
    elif mode == 'no_reference':
        assert 'n_max' not in record
        assert record['diagnostic_n_max_absolute'] == 2
        assert record['output_validation'] == 'unvalidated_diagnostic'
    else:
        assert 'refused' in record and 'n_max' not in record
