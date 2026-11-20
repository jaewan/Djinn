"""Exact greedy-output gate against a separately acquired reference cell.

This checks the declared workload, actual prompt IDs and every expected turn.
It does not certify the reference producer; freeze/review its source separately.
"""
import hashlib
import json

from .search import SearchRefused


def prompt_digest(base_ids):
    return hashlib.sha256(json.dumps(base_ids, separators=(',', ':')).encode()).hexdigest()


def validate_reference(reference, work, base_ids):
    if (reference.workload_identity != work.identity()
            or reference.sessions != work.sessions
            or not reference.complete(work.sessions * work.turns)):
        raise SearchRefused('output reference is incomplete or belongs to another workload')
    if reference.notes.get('base_ids_sha256') != prompt_digest(base_ids):
        raise SearchRefused('output reference does not bind the actual prompt IDs')
    for turn in reference.turns:
        if (len(turn.generated_ids) != work.generated_tokens
                or any(type(token) is not int or token < 0 for token in turn.generated_ids)):
            raise SearchRefused('output reference has invalid token counts or IDs')


def validate_outputs(cell, reference, work, base_ids):
    validate_reference(reference, work, base_ids)
    if (cell.workload_identity != work.identity()
            or cell.sessions != work.sessions
            or not cell.complete(work.sessions * work.turns)
            or cell.notes.get('base_ids_sha256') != prompt_digest(base_ids)):
        raise SearchRefused('candidate output is incomplete or has mismatched workload/input identity')
    expected = {(t.session, t.turn): t.generated_ids for t in reference.turns}
    for turn in cell.turns:
        if (any(type(token) is not int or token < 0 for token in turn.generated_ids)
                or turn.generated_ids != expected[(turn.session, turn.turn)]):
            raise SearchRefused(f'output mismatch at session={turn.session}, turn={turn.turn}')
    cell.notes['output_validation'] = 'matched_reference'
    cell.notes['reference_output_digest'] = reference.output_digest()
