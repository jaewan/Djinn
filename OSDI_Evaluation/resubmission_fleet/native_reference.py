"""Independent full-prefix greedy reference and separately computed cached control."""
import argparse
import json
import time

from fleet_common import G, MODEL, REVISION, MODEL_PATH, capture, fixture, identity, seal, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=2)
    ap.add_argument('--context', type=int, choices=(512, 8192), required=True)
    a = ap.parse_args()
    out = capture(a.out)
    try:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.set_num_threads(1)
        tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
        fx = fixture(a.n, a.context, tok)
        write_json(out / 'fixture.json', fx)
        t0 = time.monotonic()
        model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION,
            torch_dtype=torch.float16, attn_implementation='sdpa', local_files_only=True).eval().cuda()
        setup_s = time.monotonic() - t0
        rows = []
        with torch.inference_mode():
            for case in fx['rows']:
                full = list(case['prompt_ids'])
                cached_input = list(full)
                kv = None
                for visit in range(2):
                    generated, cached_generated, last = [], [], None
                    for _ in range(G):
                        native = model(torch.tensor([full + generated], device='cuda'), use_cache=False)
                        if not torch.isfinite(native.logits[0, -1]).all():
                            raise ValueError('nonfinite independent full-prefix logits')
                        generated.append(int(native.logits[0, -1].argmax()))
                        del native
                    for _ in range(G):
                        cached = model(torch.tensor([cached_input], device='cuda'), past_key_values=kv, use_cache=True)
                        kv = cached.past_key_values
                        cached_generated.append(int(cached.logits[0, -1].argmax()))
                        cached_input = cached_generated[-1:]
                        last = cached.logits[0, -1].float().cpu()
                        if not torch.isfinite(last).all():
                            raise ValueError('nonfinite independent cached logits')
                        del cached
                    torch.save(last, out / f'{case["id"]}-v{visit}-cached-logits.pt')
                    row = {'id': case['id'], 'visit': visit, 'prompt_ids': list(full),
                           'generated_ids': generated, 'cached_generated_ids': cached_generated,
                           'controls_agree': generated == cached_generated}
                    rows.append(row)
                    print(json.dumps({k: v for k, v in row.items() if k != 'prompt_ids'}), flush=True)
                    full += generated + case['tool_ids']
                    cached_input = cached_generated[-1:] + case['tool_ids']
                del kv
        result = {'schema': 'r9r-reference/1', 'fixture': fx, 'fixture_sha256': identity(fx),
                  'rows': rows, 'native_controls_agree': all(r['controls_agree'] for r in rows),
                  'environment': {'torch': torch.__version__, 'transformers': transformers.__version__,
                                  'dtype': str(next(model.parameters()).dtype), 'attention': model.config._attn_implementation},
                  'registration_seconds': setup_s, 'cuda_peak_allocated': torch.cuda.max_memory_allocated(),
                  'full_and_cached_logits_finite': True,
                  'unique_weight_bytes': sum(p.numel() * p.element_size() for p in model.parameters())}
        write_json(out / 'reference.json', result)
        return 0 if result['native_controls_agree'] else 2
    except BaseException as exc:
        write_json(out / 'failure.json', {'error': repr(exc)})
        raise
    finally:
        seal(out)


if __name__ == '__main__':
    raise SystemExit(main())
