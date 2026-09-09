"""Independent, teacher-forced R9-S numerical contract; imports no model at import.

The known R9-R disagreement informed this problem formulation. The new frozen
0.05-nat per-token limit is an explicit synthetic likelihood contract, not an
application-quality threshold, a fitted error bound, or an amended R9-R verdict.
The caller must independently bind histories to its offered fixture and acquired
output rows. Self-consistent arbitrary histories cannot establish that lineage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import time
import traceback

from fleet_common import MODEL, REVISION, capture, digest, identity, seal, write_json

LIMIT_NATS = 0.05
VOCAB_SIZE = 152064
MAX_POSITIONS = 32768
SDPA_BACKEND = 'EFFICIENT_ATTENTION'
HISTORY_FIELDS = ('id', 'prompt_ids', 'tool_ids', 'first_ids', 'second_ids')
SCOPE = 'synthetic per-token likelihood contract; no application-quality or KV-integrity proof'


def _tokens(value, name, length=None):
    if type(value) is not list or not value or (length is not None and len(value) != length):
        raise ValueError(f'{name}: expected a nonempty token list' + (f' of length {length}' if length else ''))
    if any(type(x) is not int or not 0 <= x < VOCAB_SIZE for x in value):
        raise ValueError(f'{name}: token IDs must be strict in-vocabulary integers')
    return list(value)


def prepare_history(history):
    """Validate a history and derive all four actual causal-prefix identities."""
    if type(history) is not dict:
        raise ValueError('history must be an object')
    sid = history.get('id')
    if type(sid) is not str or re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}', sid) is None:
        raise ValueError('history ID is missing or malformed')
    base = {'id': sid, 'prompt_ids': _tokens(history.get('prompt_ids'), 'prompt_ids'),
            'tool_ids': _tokens(history.get('tool_ids'), 'tool_ids', 8),
            'first_ids': _tokens(history.get('first_ids'), 'first_ids', 2),
            'second_ids': _tokens(history.get('second_ids'), 'second_ids', 2)}
    transcript = base['prompt_ids'] + base['first_ids'] + base['tool_ids'] + base['second_ids'][:-1]
    if len(transcript) > MAX_POSITIONS:
        raise ValueError('history exceeds the pinned model position limit')
    length = len(base['prompt_ids'])
    positions = [length - 1, length, length + 9, length + 10]
    target_ids = base['first_ids'] + base['second_ids']
    result = dict(base, history_sha256=identity(base), transcript_ids=transcript,
                  transcript_sha256=identity(transcript), target_positions=positions,
                  target_ids=target_ids,
                  prefix_sha256s=[identity(transcript[:p + 1]) for p in positions])
    for key in ('history_sha256', 'transcript_sha256', 'prefix_sha256s', 'target_positions', 'target_ids'):
        if key in history and identity(history[key]) != identity(result[key]):
            raise ValueError(f'{sid}: declared {key} disagrees with the actual history')
    return result


def prepare_histories(value):
    """Accept a list or a {rows: [...]} envelope; preserve caller metadata elsewhere."""
    rows = value.get('rows') if type(value) is dict else value
    if type(rows) is not list or not rows:
        raise ValueError('input must contain a nonempty history row list')
    prepared = [prepare_history(row) for row in rows]
    if len({row['id'] for row in prepared}) != len(prepared):
        raise ValueError('duplicate history ID')
    return prepared


def canonical_histories(value):
    return [{k: row[k] for k in HISTORY_FIELDS} for row in prepare_histories(value)]


def reference_contract(projection='full'):
    if projection not in ('full', 'selected'):
        raise ValueError('unknown projection')
    return {'model': MODEL, 'revision': REVISION, 'served_dtype': 'float16',
            'reference_dtype': 'float32', 'weights_promoted_from_served_fp16': True,
            'tf32_matmul': False, 'tf32_cudnn': False, 'float32_matmul_precision': 'highest',
            'attention': 'sdpa', 'sdpa_backend': SDPA_BACKEND, 'projection': projection,
            'vocab_size': VOCAB_SIZE}


def validate_logits_shape(shape, transcript_length, projection):
    expected = [1, transcript_length if projection == 'full' else 4, VOCAB_SIZE]
    if projection not in ('full', 'selected') or type(shape) is not list or any(type(x) is not int for x in shape) or shape != expected:
        raise ValueError(f'bad {projection} logits dimensions: {shape!r}; expected {expected!r}')


def _number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _selected_shape(shape):
    return (type(shape) is list and all(type(x) is int for x in shape) and
            shape == [4, VOCAB_SIZE])


def _sha(value):
    return type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None


def reduce_projection_validation(validation):
    """Exact calibration is optional; it never gates a full-projection score."""
    checks = {}
    try:
        prepared = prepare_histories(validation['histories'])
        canonical = canonical_histories(validation['histories'])
        rows = validation['rows']
        checks['schema'] = validation.get('schema') == 'r9s-projection-validation/1'
        checks['histories_identity'] = validation.get('histories_sha256') == identity(canonical)
        checks['complete_cases'] = (type(rows) is list and len(rows) == len(prepared) and
            all(type(r) is dict for r in rows) and
            sorted(r.get('id', '') for r in rows) == sorted(h['id'] for h in prepared))
        if not checks['complete_cases']:
            raise ValueError('missing, duplicated or malformed projection calibration case')
        by_id = {r['id']: r for r in rows}
        checks['identities_and_dimensions'] = all(
            by_id[h['id']].get('history_sha256') == h['history_sha256'] and
            by_id[h['id']].get('transcript_sha256') == h['transcript_sha256'] and
            identity(by_id[h['id']].get('target_positions')) == identity(h['target_positions']) and
            _selected_shape(by_id[h['id']].get('shape')) and
            by_id[h['id']].get('dtype') == 'float32' for h in prepared)
        checks['all_vectors_finite'] = all(r.get('ordinary_finite') is True and r.get('selected_finite') is True for r in rows)
        checks['all_vectors_bit_exact'] = all(
            _sha(r.get('ordinary_sha256')) and r.get('ordinary_sha256') == r.get('selected_sha256') and
            _number(r.get('max_abs_logit_delta')) and r['max_abs_logit_delta'] == 0 for r in rows)
        return {'schema': 'r9s-projection-validation-reduction/1', 'checks': checks,
                'qualified': all(checks.values()),
                'context_lengths': sorted({len(h['prompt_ids']) for h in prepared}),
                'scope': 'exact observed calibration vectors, not a proof for unmeasured GEMM shapes'}
    except (ValueError, TypeError, KeyError) as exc:
        return {'schema': 'r9s-projection-validation-reduction/1', 'qualified': False,
                'checks': checks, 'context_lengths': [], 'error': str(exc)}


def reduce_scores(histories, report):
    """Recompute every-token acceptance from raw maxima/selected logits and IDs.

Producer verdicts and averaged scores cannot grant acceptance. The source of the
histories remains a caller obligation; these hashes establish internal binding.
Full vocabulary finiteness and maxima are acquisition observations because full
vocabulary tensors are deliberately not persisted by this lightweight oracle.
"""
    checks, errors, results = {}, [], []
    try:
        prepared = prepare_histories(histories)
        canonical = canonical_histories(histories)
    except (ValueError, TypeError, KeyError) as exc:
        return {'schema': 'r9s-oracle-reduction/1', 'qualified': False,
                'checks': {'valid_histories': False}, 'errors': [{'error': str(exc)}], 'scope': SCOPE}
    checks['valid_histories'] = True
    if type(report) is not dict:
        report = {}
    checks['schema'] = report.get('schema') == 'r9s-oracle-scores/1'
    checks['frozen_limit'] = _number(report.get('limit_nats')) and report['limit_nats'] == LIMIT_NATS
    checks['histories_identity'] = report.get('histories_sha256') == identity(canonical)
    policy = report.get('reference', {})
    if type(policy) is not dict:
        policy = {}
    projection = policy.get('projection')
    expected_policy = reference_contract(projection) if projection in ('full', 'selected') else {}
    checks['reference_policy'] = bool(expected_policy) and all(
        type(policy.get(k)) is type(v) and policy.get(k) == v for k, v in expected_policy.items())
    if projection == 'selected':
        validation = reduce_projection_validation(report.get('projection_validation'))
        checks['projection_qualified'] = validation['qualified'] and set(
            len(h['prompt_ids']) for h in prepared).issubset(validation['context_lengths'])
    else:
        checks['projection_qualified'] = projection == 'full'
    raw_rows = report.get('rows')
    rows = raw_rows if type(raw_rows) is list else []
    expected = {}
    for h in prepared:
        for index in range(4):
            key = (h['id'], index // 2, index % 2)
            expected[key] = {'id': h['id'], 'visit': key[1], 'step': key[2],
                'history_sha256': h['history_sha256'], 'transcript_sha256': h['transcript_sha256'],
                'transcript_length': len(h['transcript_ids']), 'position': h['target_positions'][index],
                'prefix_sha256': h['prefix_sha256s'][index], 'target_id': h['target_ids'][index]}
    keyed = {}
    malformed = False
    for row in rows:
        if (type(row) is not dict or type(row.get('id')) is not str or
                type(row.get('visit')) is not int or type(row.get('step')) is not int):
            malformed = True
            continue
        keyed.setdefault((row['id'], row['visit'], row['step']), []).append(row)
    checks['complete_unique_tokens'] = (not malformed and type(raw_rows) is list and
        set(keyed) == set(expected) and len(rows) == len(expected) and all(len(v) == 1 for v in keyed.values()))
    for key, wanted in expected.items():
        found = keyed.get(key, [])
        row = found[0] if len(found) == 1 else {}
        reasons = []
        if not all(type(row.get(k)) is type(v) and row.get(k) == v for k, v in wanted.items()):
            reasons.append('token identity or actual-history lineage mismatch')
        if (not _selected_shape(row.get('logits_shape')) or row.get('logits_dtype') != 'float32' or
                row.get('all_logits_finite') is not True or not _sha(row.get('vector_sha256'))):
            reasons.append('missing/nonfinite/malformed vocabulary observation')
        maximum, chosen = row.get('max_logit'), row.get('selected_logit')
        winner = row.get('max_token_id')
        raw_valid = (_number(maximum) and _number(chosen) and maximum >= chosen and
                     type(winner) is int and 0 <= winner < VOCAB_SIZE)
        if raw_valid and winner == wanted['target_id'] and maximum != chosen:
            raw_valid = False
        regret = maximum - chosen if raw_valid else None
        if raw_valid and not _number(regret):
            raw_valid, regret = False, None
        if not raw_valid:
            reasons.append('missing or inconsistent raw max/selected scores')
        if 'selected_logprob' in row and (not _number(row['selected_logprob']) or row['selected_logprob'] > 0):
            reasons.append('invalid optional selected logprob')
        if 'regret_nats' in row and (not _number(row['regret_nats']) or row['regret_nats'] != regret):
            reasons.append('recorded regret disagrees with raw scores')
        top = row.get('top_scores')
        if top is not None:
            if (type(top) is not list or not top or any(type(t) is not dict or
                    type(t.get('id')) is not int or not 0 <= t['id'] < VOCAB_SIZE or
                    not _number(t.get('logit')) for t in top)):
                reasons.append('malformed optional top scores')
            elif (len({t['id'] for t in top}) != len(top) or top[0]['logit'] != maximum or
                  any(a['logit'] < b['logit'] for a, b in zip(top, top[1:]))):
                reasons.append('inconsistent optional top scores')
        valid = not reasons
        within = regret is not None and regret <= LIMIT_NATS
        results.append(dict(id=key[0], visit=key[1], step=key[2], regret_nats=regret,
                            valid_score=valid, within_limit=within, accepted=valid and within))
        if reasons or not within:
            errors.append({'id': key[0], 'visit': key[1], 'step': key[2], 'reasons': reasons,
                           'regret_nats': regret, 'exceeds_limit': regret is not None and not within})
    checks['all_scores_valid'] = all(r['valid_score'] for r in results)
    checks['every_token_within_limit'] = all(r['within_limit'] for r in results)
    return {'schema': 'r9s-oracle-reduction/1', 'checks': checks, 'qualified': all(checks.values()),
            'limit_nats': LIMIT_NATS, 'required_probability_ratio_to_best': math.exp(-LIMIT_NATS),
            'offered_histories': len(prepared), 'expected_tokens': 4 * len(prepared),
            'accepted_tokens': sum(r['accepted'] for r in results), 'tokens': results, 'errors': errors,
            'external_input_lineage_verified': False, 'scope': SCOPE}


def _vector_digest(vector):
    return hashlib.sha256(vector.contiguous().numpy().tobytes()).hexdigest()


def _forward_vectors(model, history, projection, torch):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    ids = torch.tensor([history['transcript_ids']], dtype=torch.long, device='cuda')
    with torch.inference_mode(), sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        if projection == 'full':
            output = model(input_ids=ids, use_cache=False, return_dict=True)
            logits = output.logits
        else:
            output = model.model(input_ids=ids, use_cache=False, return_dict=True)
            hidden = output.last_hidden_state
            if list(hidden.shape) != [1, len(history['transcript_ids']), model.config.hidden_size]:
                raise ValueError('unexpected backbone hidden-state dimensions')
            logits = model.lm_head(hidden[:, history['target_positions'], :])
        validate_logits_shape(list(logits.shape), len(history['transcript_ids']), projection)
        if logits.dtype != torch.float32:
            raise ValueError('reference returned non-FP32 logits')
        vectors = (logits[0, history['target_positions'], :] if projection == 'full' else logits[0]).detach().cpu()
    return vectors


def _projection_diagnostic(model, histories, torch):
    rows = []
    for h in prepare_histories(histories):
        ordinary = _forward_vectors(model, h, 'full', torch)
        selected = _forward_vectors(model, h, 'selected', torch)
        finite_a, finite_b = bool(torch.isfinite(ordinary).all()), bool(torch.isfinite(selected).all())
        rows.append({'id': h['id'], 'history_sha256': h['history_sha256'],
            'transcript_sha256': h['transcript_sha256'], 'target_positions': h['target_positions'],
            'shape': list(ordinary.shape), 'dtype': str(ordinary.dtype).removeprefix('torch.'),
            'ordinary_finite': finite_a, 'selected_finite': finite_b,
            'ordinary_sha256': _vector_digest(ordinary), 'selected_sha256': _vector_digest(selected),
            'max_abs_logit_delta': float((ordinary - selected).abs().max()) if finite_a and finite_b else None})
    canonical = canonical_histories(histories)
    return {'schema': 'r9s-projection-validation/1', 'histories': canonical,
            'histories_sha256': identity(canonical), 'rows': rows,
            'scope': 'declared calibration cases only; diagnostic failure does not invalidate full projection'}


def _score_vectors(history, vectors, torch):
    if list(vectors.shape) != [4, VOCAB_SIZE] or vectors.dtype != torch.float32:
        raise ValueError('bad selected vocabulary-vector dimensions or precision')
    rows = []
    for index, vector in enumerate(vectors):
        target = history['target_ids'][index]
        finite = bool(torch.isfinite(vector).all())
        row = {'id': history['id'], 'visit': index // 2, 'step': index % 2,
            'history_sha256': history['history_sha256'], 'transcript_sha256': history['transcript_sha256'],
            'transcript_length': len(history['transcript_ids']), 'position': history['target_positions'][index],
            'prefix_sha256': history['prefix_sha256s'][index], 'target_id': target,
            'logits_shape': list(vectors.shape), 'logits_dtype': 'float32',
            'all_logits_finite': finite, 'vector_sha256': _vector_digest(vector)}
        if finite:
            maximum, chosen = float(vector.max()), float(vector[target])
            values, indices = vector.topk(5)
            row.update(max_logit=maximum, max_token_id=int(vector.argmax()), selected_logit=chosen,
                regret_nats=maximum - chosen,
                selected_logprob=chosen - float(torch.logsumexp(vector.double(), dim=0)),
                top_scores=[{'id': int(i), 'logit': float(v)} for i, v in zip(indices, values)])
        else:
            row.update(max_logit=None, max_token_id=None, selected_logit=None)
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--projection', choices=('full', 'selected'), default='full')
    ap.add_argument('--calibration-input', type=Path)
    ap.add_argument('--validate-projection', action='store_true')
    args = ap.parse_args()
    if (args.projection == 'selected' or args.validate_projection) and args.calibration_input is None:
        ap.error('selected projection/validation requires an explicit --calibration-input')
    out = capture(args.out, extra=[args.input] + ([args.calibration_input] if args.calibration_input else []))
    try:
        source_manifest = json.loads((out / 'source_manifest.json').read_text())

        def read_captured_input(path, name):
            # Acquire the exact source-captured bytes, even if the caller later
            # changes its input file. Preserve both the full original and JSON.
            entries = [r for r in source_manifest['files'] if r['original'] == str(path.resolve())]
            if len(entries) != 1:
                raise ValueError('input is missing or duplicated in the source capture')
            saved = out / entries[0]['file']
            if digest(saved) != entries[0]['sha256']:
                raise ValueError('captured input changed before acquisition')
            payload = json.loads(saved.read_text())
            write_json(out / name, payload)
            return payload, entries[0]['sha256']

        input_data, input_digest = read_captured_input(args.input, 'input.json')
        prepared = prepare_histories(input_data)
        canonical = canonical_histories(input_data)
        calibration = None
        if args.calibration_input:
            calibration, _ = read_captured_input(args.calibration_input, 'calibration_input.json')
            prepare_histories(calibration)
        report = {'schema': 'r9s-oracle-scores/1', 'limit_nats': LIMIT_NATS,
            'histories_sha256': identity(canonical), 'input_file_sha256': input_digest,
            'reference': reference_contract(args.projection), 'rows': [],
            'policy_origin': 'known R9-R failure informed formulation; fixed new 0.05-nat contract; no adaptive epsilon',
            'external_input_lineage_verified': False, 'scope': SCOPE}
        write_json(out / 'protocol.json', {k: v for k, v in report.items() if k != 'rows'})
        import torch
        import transformers
        from transformers import AutoModelForCausalLM
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision('highest')
        torch.cuda.reset_peak_memory_stats()
        report['environment'] = {'torch': torch.__version__, 'transformers': transformers.__version__,
            'device': torch.cuda.get_device_name(), 'device_capability': list(torch.cuda.get_device_capability()),
            'tf32_matmul': torch.backends.cuda.matmul.allow_tf32,
            'tf32_cudnn': torch.backends.cudnn.allow_tf32,
            'float32_matmul_precision': torch.get_float32_matmul_precision(),
            'sdpa_backend': SDPA_BACKEND}
        write_json(out / 'environment_initial.json', report['environment'])
        start = time.monotonic()
        model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION,
            local_files_only=True, torch_dtype=torch.float16, attn_implementation='sdpa').eval()
        before = sorted({str(p.dtype) for p in model.parameters() if p.is_floating_point()})
        if before != ['torch.float16']:
            raise ValueError('checkpoint parameters were not loaded in served FP16 precision')
        served_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        model = model.float().cuda()
        after = sorted({str(p.dtype) for p in model.parameters() if p.is_floating_point()})
        if after != ['torch.float32'] or model.config.vocab_size != VOCAB_SIZE or model.config.model_type != 'qwen2':
            raise ValueError('promoted model precision/configuration does not match the frozen reference')
        report['reference'].update(tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
            tf32_cudnn=torch.backends.cudnn.allow_tf32,
            float32_matmul_precision=torch.get_float32_matmul_precision(),
            attention=model.config._attn_implementation)
        report['environment'].update(parameter_dtypes_before_promotion=before, parameter_dtypes_after_promotion=after,
            served_parameter_bytes=served_bytes,
            reference_parameter_bytes=sum(p.numel() * p.element_size() for p in model.parameters()),
            registration_seconds=time.monotonic() - start)
        if calibration is not None:
            try:
                diagnostic = _projection_diagnostic(model, calibration, torch)
            except Exception as exc:
                diagnostic = {'schema': 'r9s-projection-validation/1', 'histories': canonical_histories(calibration),
                    'histories_sha256': identity(canonical_histories(calibration)), 'rows': [],
                    'error': repr(exc), 'traceback': traceback.format_exc()}
                write_json(out / 'projection_validation_failure.json', diagnostic)
            report['projection_validation'] = diagnostic
            write_json(out / 'projection_validation.json', diagnostic)
            projected = reduce_projection_validation(diagnostic)
            write_json(out / 'projection_validation_reduction.json', projected)
        can_score = args.projection == 'full' or (report.get('projection_validation') is not None and
            reduce_projection_validation(report['projection_validation'])['qualified'])
        if can_score:
            with (out / 'score_events.jsonl').open('x') as events:
                for h in prepared:
                    vectors = _forward_vectors(model, h, args.projection, torch)
                    rows = _score_vectors(h, vectors, torch)
                    report['rows'].extend(rows)
                    for row in rows:
                        events.write(json.dumps(row, allow_nan=False) + '\n')
                    events.flush()
                    print(json.dumps({'id': h['id'], 'regrets_nats': [r.get('regret_nats') for r in rows]}), flush=True)
        torch.cuda.synchronize()
        report['environment'].update(cuda_peak_allocated=torch.cuda.max_memory_allocated(),
                                     cuda_peak_reserved=torch.cuda.max_memory_reserved())
        write_json(out / 'environment.json', report['environment'])
        reduction = reduce_scores(input_data, report)
        write_json(out / 'scores.json', report)
        write_json(out / 'reduction.json', reduction)
        print(json.dumps({'qualified': reduction['qualified'], 'expected_tokens': reduction['expected_tokens'],
                          'accepted_tokens': reduction['accepted_tokens'], 'projection': args.projection}), flush=True)
        return 0 if reduction['qualified'] else 2
    except BaseException as exc:
        failure = {'error': repr(exc), 'traceback': traceback.format_exc(), 'scope': SCOPE}
        if 'report' in locals():
            failure['environment'] = report.get('environment', {})
        if 'torch' in locals() and torch.cuda.is_initialized():
            try:
                failure.update(cuda_peak_allocated=torch.cuda.max_memory_allocated(),
                               cuda_peak_reserved=torch.cuda.max_memory_reserved())
            except Exception as observation_error:
                failure['memory_observation_error'] = repr(observation_error)
        write_json(out / 'failure.json', failure)
        raise
    finally:
        seal(out)


if __name__ == '__main__':
    raise SystemExit(main())
