"""Localize a saved native/full-cache disagreement without changing its verdict."""
import argparse
import json
from pathlib import Path

from fleet_common import G, MODEL, REVISION, capture, digest, identity, seal, verify, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--reference', type=Path, required=True)
    ap.add_argument('--case', type=int, required=True)
    a = ap.parse_args()
    verify(a.reference)
    ref = json.loads((a.reference / 'reference.json').read_text())
    case = ref['fixture']['rows'][a.case]
    out = capture(a.out)
    try:
        import torch
        from transformers import AutoModelForCausalLM
        torch.set_num_threads(1)
        model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION,
            local_files_only=True, torch_dtype=torch.float16, attn_implementation='sdpa').eval().cuda()
        results = []
        saved = {}
        with torch.inference_mode():
            for repeat in range(2):
                full_prompt = list(case['prompt_ids'])
                logical_cached = []
                cached_input = list(full_prompt)
                kv = None
                for visit in range(2):
                    full_generated, cached_generated = [], []
                    for step in range(G):
                        full_input = full_prompt + full_generated
                        full = model(torch.tensor([full_input], device='cuda'), use_cache=False)
                        full_logits = full.logits[0, -1].float().cpu()
                        del full
                        before = 0 if kv is None else int(kv[0][0].shape[-2])
                        cached = model(torch.tensor([cached_input], device='cuda'), past_key_values=kv, use_cache=True)
                        kv = cached.past_key_values
                        cached_logits = cached.logits[0, -1].float().cpu()
                        logical_cached += cached_input
                        full_id, cached_id = int(full_logits.argmax()), int(cached_logits.argmax())
                        row = {'repeat': repeat, 'visit': visit, 'step': step,
                               'same_logical_prefix': full_input == logical_cached,
                               'full_input_sha256': identity(full_input), 'cached_logical_sha256': identity(logical_cached),
                               'full_input_length': len(full_input), 'actual_cache_length_before': before,
                               'actual_cache_length_after': int(kv[0][0].shape[-2]),
                               'full_id': full_id, 'cached_id': cached_id,
                               'finite': bool(torch.isfinite(full_logits).all() and torch.isfinite(cached_logits).all()),
                               'max_abs_logit_delta': float((full_logits - cached_logits).abs().max()),
                               'at_full_winner': {'full': float(full_logits[full_id]), 'cached': float(cached_logits[full_id])},
                               'at_cached_winner': {'full': float(full_logits[cached_id]), 'cached': float(cached_logits[cached_id])}}
                        for label, vector in [('full', full_logits), ('cached', cached_logits)]:
                            values, indices = vector.topk(5)
                            row[label + '_top5'] = [{'id': int(i), 'logit': float(x)} for i, x in zip(indices, values, strict=True)]
                            row[label + '_top1_top2_gap'] = float(values[0] - values[1])
                            key = f'{label}-v{visit}-s{step}'
                            if repeat:
                                row[label + '_repeat_exact'] = torch.equal(saved[key], vector)
                            else:
                                saved[key] = vector
                            torch.save(vector, out / f'r{repeat}-{key}.pt')
                        results.append(row)
                        full_generated.append(full_id)
                        cached_generated.append(cached_id)
                        cached_input = [cached_id]
                        del cached
                    full_prompt += full_generated + case['tool_ids']
                    cached_input = cached_generated[-1:] + case['tool_ids']
                del kv
        write_json(out / 'diagnostic.json', {'schema': 'r9r-native-disagreement/1', 'case': case,
            'reference': str(a.reference), 'reference_manifest_sha256': digest(a.reference / 'manifest.json'),
            'dtype': str(next(model.parameters()).dtype), 'rows': results,
            'scope': 'selected failed case, diagnostic only; no amended tolerance or pressure qualification'})
        print(json.dumps({'same_prefix_all': all(r['same_logical_prefix'] for r in results),
                          'disagreements': [r for r in results if r['full_id'] != r['cached_id']]}), flush=True)
    finally:
        seal(out)


if __name__ == '__main__':
    main()
