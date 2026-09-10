"""Independent final-logit and physical-placement gates, no performance verdict."""
import argparse
import json
from pathlib import Path


def numerical_checks(public, native_ids, native_logits, tokens):
    import torch
    ids = public.get('generated_ids')
    valid_ids = isinstance(ids, list) and len(ids) == tokens and all(type(x) is int for x in ids)
    raw = public.get('logits_last')
    valid_raw = isinstance(raw, list) and len(raw) == native_logits.numel() and all(type(x) in (int, float) for x in raw)
    actual = torch.tensor(raw, dtype=torch.float32) if valid_raw else torch.empty(0)
    finite = valid_raw and bool(torch.isfinite(actual).all())
    return dict(schema=public.get('schema') == 'capacity-public-final-logits/1',
        ids_valid=valid_ids, ids_equal=valid_ids and ids == native_ids,
        full_finite_logits=finite,
        logits_equal=finite and torch.equal(actual, native_logits.float()),
        final_greedy=finite and valid_ids and int(actual.argmax()) == ids[-1],
        count=type(public.get('generated_token_count')) is int and public['generated_token_count'] == tokens,
        requested=public.get('requested') == tokens,
        boundary=public.get('cached_generated_tokens') == tokens-1 and valid_ids and public.get('pending_suffix') == ids[-1:],
        stop=public.get('stop_reason') == 'max_new_tokens',
        contract=public.get('contract_present') is True,
        close=public.get('session_closed') is True,
        shape=public.get('logits_shape') == [1, 1, native_logits.numel()] if tokens > 1 else
              public.get('logits_shape') == [1, 48, native_logits.numel()])


def compare(public, native, public_guard, native_guard):
    import torch
    def read(p, n): return json.loads((p/n).read_text())
    p, n = read(public,'result.json'), read(native,'result.json')
    ps, ns = read(public,'scope.json'), read(native,'scope.json')
    logits = torch.load(native/'raw_logits.pt', map_location='cpu', weights_only=True)
    tokens = ps['tokens']
    if type(tokens) is not int or not 1 <= tokens <= ns['tokens'] or logits.shape[0] != ns['tokens']:
        raise ValueError('invalid public prefix or native history')
    checks = numerical_checks(p,n['generated_ids'][:tokens],logits[tokens-1],tokens)
    for label, root in [('public',public_guard),('native',native_guard)]:
        g = read(root,'guard.json')
        checks[label+'_guard'] = g['status'] == 'PASS' and not g['owned_gpu_remaining']
    checks['native_finite'] = bool(torch.isfinite(logits).all())
    checks['native_greedy'] = logits.argmax(-1).tolist() == n['generated_ids']
    checks['same_identity'] = all(ps[k] == ns[k] for k in ['model','revision','torch','transformers'])
    checks['native_eos_disabled'] = n.get('eos_disabled') is True
    checks['same_checkpoint'] = read(public,'checkpoint.json') == read(native,'checkpoint.json')
    checks['same_inputs'] = read(public,'inputs.json') == read(native,'inputs.json')
    identity = read(public,'client_identity.json')
    checks['ghost_client'] = identity['ghost'] is True
    checks['revision_resolved'] = identity['resolved_revision'] == ps['revision']
    observations = read(public,'worker_observations.json')
    checks['one_model'] = len(observations) == 1
    obs = observations[0] if len(observations) == 1 else {}
    blocks = obs.get('physical_blocks',[])
    checks['resident_and_streamed'] = bool(blocks) and any(b['resident'] for b in blocks) and any(not b['resident'] for b in blocks)
    checks['pinned_streamed'] = bool(blocks) and all(b['pinned'] for b in blocks if not b['resident'])
    checks['worker_fp16'] = obs.get('param_dtypes') == ['torch.float16']
    checks['actual_ring'] = obs.get('ring_capacity_bytes') == int(ps['ring_gib']*2**30)
    return dict(schema='capacity-public-native-comparison/2', checks=checks,
        public_tokens=tokens, native_tokens=ns['tokens'], prefix_only=tokens < ns['tokens'],
        status='QUALIFIED' if all(checks.values()) else 'NOT_ESTABLISHED',
        publication_performance=False, independent_decode_implementations=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for k in ['public','native','public-guard','native-guard','out']: p.add_argument('--'+k, type=Path, required=True)
    a = p.parse_args()
    result = compare(a.public,a.native,a.public_guard,a.native_guard)
    with a.out.open('x') as f: json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))
    raise SystemExit(0 if result['status'] == 'QUALIFIED' else 1)
