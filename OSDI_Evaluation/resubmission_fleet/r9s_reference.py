"""Independent cached-native FP16 oracle with its own recorded lineage.

R9R's full-vs-cached failure remains unchanged. This separate schema qualifies
repeat-exact cached execution, not bit identity with a full-prefix schedule.
"""
import argparse
import copy
import json
from pathlib import Path

from fleet_common import G, MODEL, REVISION, capture, digest, fixture, identity, seal, verify, write_json


def reference_ready(reference):
    if reference.get('schema') == 'r9r-reference/1':
        return reference.get('native_controls_agree') is True
    if reference.get('schema') != 'r9s-cached-reference/1':
        return False
    fx = reference.get('fixture', {})
    expected = {(r['id'], v) for r in fx.get('rows', []) for v in range(2)}
    rows = reference.get('rows', [])
    indexed = {(r.get('id'), r.get('visit')): r for r in rows}
    histories_match = all(
        indexed.get((case['id'], 0), {}).get('prompt_ids') == case['prompt_ids'] and
        indexed.get((case['id'], 1), {}).get('prompt_ids') == case['prompt_ids'] +
            indexed.get((case['id'], 0), {}).get('generated_ids', []) + case['tool_ids']
        for case in fx.get('rows', []))
    return (bool(expected) and reference.get('fixture_sha256') == identity(fx) and
        len(rows) == len(expected) and {(r.get('id'), r.get('visit')) for r in rows} == expected and
        histories_match and
        all(r.get('repeat_generated_ids') == r.get('generated_ids') and len(r.get('generated_ids', [])) == G and
            r.get('repeat_full_logits_exact') is True and r.get('finite') is True and
            r.get('repeat_prompt_identity') is True and r.get('repeat_cache_boundary_identity') is True and
            r.get('observed_cache_length') == len(r.get('prompt_ids', [])) + G - 1 and
            r.get('logical_prefix_sha256') == identity(r.get('prompt_ids', []) + r.get('generated_ids', [])[:-1])
            for r in rows))


def make_fixtures(out):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    records = []
    for context in (512, 8192):
        all_cases = fixture(88, context, tokenizer)
        for label, low, high in [('calibration', 80, 84), ('confirmation', 84, 88), ('workload', 0, 80)]:
            fx = copy.deepcopy(all_cases)
            fx.update(n=high-low, fixture_role=label, fixture_policy='r9s-fixtures/1')
            fx['rows'] = fx['rows'][low:high]
            name = f'{label}_{context}.json'
            write_json(out / name, fx)
            records.append({'file': name, 'sha256': digest(out / name), 'context': context,
                            'role': label, 'ids': [r['id'] for r in fx['rows']]})
    write_json(out / 'fixtures.json', {'schema': 'r9s-fixture-registry/1', 'files': records,
        'known_failure_is_in_workload_not_confirmation': 'r9r-s078'})


def generate(out, fixture_path):
    import torch
    from transformers import AutoModelForCausalLM
    torch.set_num_threads(1)
    fx = json.loads(fixture_path.read_text())
    write_json(out / 'fixture.json', fx)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION,
        local_files_only=True, torch_dtype=torch.float16, attn_implementation='sdpa').eval().cuda()
    rows = []
    with torch.inference_mode():
        for case in fx['rows']:
            visits = []
            for repeat in range(2):
                kv = None
                pending = list(case['prompt_ids'])
                logical_cached = []
                full_prompt = list(case['prompt_ids'])
                for visit in range(2):
                    generated = []
                    last = None
                    finite = True
                    steps = []
                    for step in range(G):
                        result = model(torch.tensor([pending], device='cuda'), past_key_values=kv, use_cache=True)
                        kv = result.past_key_values
                        logical_cached += pending
                        last = result.logits[0, -1].float().cpu()
                        finite = finite and bool(torch.isfinite(last).all())
                        token = int(last.argmax())
                        generated.append(token)
                        steps.append({'step': step, 'logical_prefix_sha256': identity(logical_cached),
                                      'cache_length': int(kv[0][0].shape[-2]), 'chosen': token})
                        pending = [token]
                        del result
                    row = {'id': case['id'], 'visit': visit, 'prompt_ids': list(full_prompt),
                           'generated_ids': generated, 'finite': finite, 'steps': steps,
                           'observed_cache_length': int(kv[0][0].shape[-2]),
                           'logical_prefix_sha256': identity(logical_cached)}
                    name = f'{case["id"]}-v{visit}-cached-logits.pt'
                    if repeat == 0:
                        torch.save(last, out / name)
                        visits.append(row)
                    else:
                        original = visits[visit]
                        original['repeat_generated_ids'] = generated
                        original['repeat_full_logits_exact'] = torch.equal(
                            torch.load(out / name, map_location='cpu', weights_only=True), last)
                        original['finite'] = original['finite'] and finite
                        original['repeat_prompt_identity'] = row['prompt_ids'] == original['prompt_ids']
                        original['repeat_cache_boundary_identity'] = row['steps'] == original['steps']
                    # The authoritative history follows this cached path's own output.
                    full_prompt += generated + case['tool_ids']
                    pending = generated[-1:] + case['tool_ids']
                del kv
            rows += visits
            print(json.dumps({'case': case['id'], 'outputs': [r['generated_ids'] for r in visits],
                              'repeat_exact': all(r['repeat_full_logits_exact'] for r in visits)}), flush=True)
    result = {'schema': 'r9s-cached-reference/1', 'fixture': fx, 'fixture_sha256': identity(fx),
              'rows': rows, 'environment': {'torch': torch.__version__, 'dtype': str(next(model.parameters()).dtype),
                                          'attention': model.config._attn_implementation},
              'cuda_peak_allocated': torch.cuda.max_memory_allocated(),
              'scope': 'independent repeated HF cached execution; no full-prefix identity claim'}
    result['qualified'] = reference_ready(result)
    write_json(out / 'reference.json', result)
    return 0 if result['qualified'] else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('role', choices=('fixtures', 'generate'))
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--fixture', type=Path)
    a = ap.parse_args()
    out = capture(a.out)
    try:
        if a.role == 'fixtures':
            make_fixtures(out)
            return 0
        if a.fixture is None:
            raise ValueError('--fixture is required')
        verify(a.fixture.parent)
        return generate(out, a.fixture)
    except BaseException as exc:
        write_json(out / 'failure.json', {'error': repr(exc)})
        raise
    finally:
        seal(out)


if __name__ == '__main__':
    raise SystemExit(main())
