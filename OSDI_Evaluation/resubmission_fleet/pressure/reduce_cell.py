"""S3 delivery audit. No GPU/model loading; never upgrades failed acquisition.

Prepared separately from the frozen S1/S2 execution helpers. This module is not
used by qualification. Actual S3 execution requires the sealed workload gate.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fleet_common import G, identity, reduce_pilot, select_reference
from r9s_histories import extract_reference
from r9s_oracle import VOCAB_SIZE, prepare_histories, reduce_scores


def reuse_numerical_scores(actual_histories, reference_histories, reference_scores):
    """Reuse only observed scores at identical causal prefixes and chosen IDs.

    Full input history IDs may differ: they label acquisitions, not model inputs.
    Every source score is first revalidated against its original full history.
    An uncovered target returns incomplete coverage and MUST get a new oracle;
    this function never infers its score from a nearby token or a passed flag.
    """
    checked = reduce_scores(reference_histories, reference_scores)
    if not checked['qualified'] or reference_scores.get('reference', {}).get('projection') != 'full':
        raise ValueError('reference score source is not fully qualified')
    book = {}
    for index, row in enumerate(reference_scores['rows']):
        book.setdefault((row['prefix_sha256'], row['target_id']), []).append((index, row))
    results = []
    for history in prepare_histories(actual_histories):
        for position, (prefix, token) in enumerate(zip(history['prefix_sha256s'], history['target_ids'], strict=True)):
            found = book.get((prefix, token), [])
            # Keep all witnesses; do not choose a favorable score among duplicates.
            regret = max(row['max_logit'] - row['selected_logit'] for _, row in found) if found else None
            results.append({'id': history['id'], 'visit': position // 2, 'step': position % 2,
                'prefix_sha256': prefix, 'target_id': token, 'source_row_indices': [i for i, _ in found],
                'covered': bool(found), 'regret_nats': regret})
    return {'schema': 'r9s-pressure-score-reuse/1', 'complete': all(r['covered'] for r in results),
            'expected_tokens': len(results), 'covered_tokens': sum(r['covered'] for r in results), 'tokens': results,
            'reference_score_reuse': True, 'fresh_fp32_acquisition': False,
            'scope': 'exact causal-prefix/target lookup in revalidated independent FP32 evidence; missing coverage is not a pass'}


def public_delivery_audit(report, full_reference, native_scores, n):
    """Bind *every delivered token*, even before a later lifecycle failure.

    Exact cached-native output/history identity permits lookup of an already
    independently acquired FP32 reference score at that same causal prefix.
    This is score reuse, not a fresh FP32 run or a new independent observation.
    A partial session's first response remains audited. No invented continuation
    is sent to the oracle to make a four-token history out of a partial response.
    The caller separately compares every received vocabulary tensor and seals.
    """
    histories = extract_reference(full_reference['fixture'], full_reference)
    numerical = reduce_scores(histories, native_scores)
    if not numerical['qualified'] or native_scores.get('reference', {}).get('projection') != 'full':
        raise ValueError('full cached-native numerical evidence is unqualified')
    reference = select_reference(full_reference, n)
    reduced = reduce_pilot(report, reference)
    raw = {(r['id'], r['visit'], r['step']): r for r in native_scores['rows']}
    scored, errors = [], []
    for row in report.get('rows', []):
        if not (row.get('response_received') is True or 'generated_ids' in row):
            continue
        tokens, prefix = row.get('generated_ids'), row.get('full_prompt_ids')
        if (type(tokens) is not list or len(tokens) != G or type(prefix) is not list or
                any(type(t) is not int or not 0 <= t < VOCAB_SIZE for t in tokens + prefix)):
            errors.append({'id': row.get('id'), 'visit': row.get('visit'), 'error': 'malformed delivered history'})
            continue
        for step, token in enumerate(tokens):
            key = ('reference.cached:' + str(row.get('id')), row.get('visit'), step)
            score = raw.get(key, {})
            same = score.get('target_id') == token and score.get('prefix_sha256') == identity(prefix + tokens[:step])
            if not same:
                errors.append({'id': row.get('id'), 'visit': row.get('visit'), 'step': step,
                               'error': 'delivered token/prefix differs from independently scored reference'})
            scored.append({'id': row.get('id'), 'visit': row.get('visit'), 'step': step,
                           'prefix_sha256': identity(prefix + tokens[:step]), 'same_reference_prefix_and_token': same,
                           'regret_nats': score.get('regret_nats') if same else None})
    return {'schema': 'r9s-pressure-public-delivery/1', 'pilot': reduced,
            'valid_capture': reduced['valid_capture'] and not errors,
            'delivered_tokens': len(scored), 'scores': scored, 'errors': errors,
            'reference_score_reuse': True, 'fresh_fp32_acquisition': False,
            'scope': 'actual delivered fixed-work responses, including responses before later failures; not SLO goodput'}


def compare_delivered_vectors(report, acquisition, native):
    """Compare all received tensors, not only completed/successful sessions."""
    import torch
    torch.set_num_threads(1)
    results = []
    seen = set()
    for row in report.get('rows', []):
        if not (row.get('response_received') is True or 'generated_ids' in row):
            continue
        sid, visit = row['id'], row['visit']
        if (type(sid) is not str or Path(sid).name != sid or sid in ('.', '..') or
                type(visit) is not int or visit not in (0, 1) or (sid, visit) in seen):
            raise ValueError('invalid or duplicate delivered tensor identity')
        seen.add((sid, visit))
        name = f'{sid}-v{visit}'
        actual_path = Path(acquisition) / (name + '-returned.pt')
        expected_path = Path(native) / (name + '-cached-logits.pt')
        actual = torch.load(actual_path, map_location='cpu', weights_only=True)
        expected = torch.load(expected_path, map_location='cpu', weights_only=True)
        valid = (torch.is_tensor(actual) and torch.is_tensor(expected) and actual.numel() == VOCAB_SIZE and
                 actual.dtype == expected.dtype and bool(torch.isfinite(actual).all()) and
                 bool(torch.isfinite(expected).all()) and torch.equal(actual.reshape(-1), expected.reshape(-1)))
        results.append({'id': sid, 'visit': visit, 'exact_finite_vocabulary': valid,
                        'actual_file': actual_path.name, 'reference_file': expected_path.name})
    return {'qualified': all(r['exact_finite_vocabulary'] for r in results), 'rows': results,
            'scope': 'all delivered tensors; empty delivery is zero completed work, not correctness success'}
