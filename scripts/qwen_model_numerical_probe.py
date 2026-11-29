"""Standalone real-checkpoint attribution; not wire qualification or a timing run.

All variants start from identical original-executor KV and one fixed next token.
The duplicate-member batch is intentional: it isolates batch geometry from history.
"""
import argparse
import json
import os
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
from torch.nn.attention import sdpa_kernel, SDPBackend
from djinn.server.qwen2_native_gqa import native_gqa_scope
from djinn.server.cohort_kv_cache import CohortKVCache
from djinn.server.decode_cohort import DecodeMember
from OSDI_Evaluation.resubmission_replay.dormancy.driver import session_prompt
from OSDI_Evaluation.resubmission_replay.dormancy.workload import Workload


def compare(a, b):
    delta = a.double() - b.double()
    return {'max_abs': delta.abs().max().item(),
            'rms': delta.square().mean().sqrt().item(),
            'equal': bool(torch.equal(a, b)),
            'declared_logits_close': bool(torch.allclose(a.float(), b.float(), rtol=.005, atol=.02))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fixture', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    fixture = json.loads(Path(args.fixture).read_text())
    model = AutoModelForCausalLM.from_pretrained(fixture['model'], revision=fixture['revision'],
        local_files_only=True, torch_dtype=torch.float16, attn_implementation='sdpa',
        device_map={'': 'cuda'}).eval()
    ids = session_prompt(Workload(sessions=1), fixture['prompt_ids'], 0)
    head_hook = model.lm_head.register_forward_pre_hook(lambda module, args: (args[0][:, -1:, :],))
    report = {'scope': __doc__, 'model': fixture['model'], 'revision': fixture['revision'],
              'prefix_length': len(ids), 'variants': {}}
    output = Path(args.output)
    with torch.no_grad():
        prefill = model(input_ids=torch.tensor([ids], device='cuda'), use_cache=True)
        cache = prefill.past_key_values
        if hasattr(cache, 'to_legacy_cache'):
            cache = cache.to_legacy_cache()
        token = prefill.logits[:, -1:].argmax(-1)
        del prefill
        baseline = None
        batch_reference = None
        q_oracle = None
        for name, batch, native, reserved in [('original', 1, False, False),
                ('native', 1, True, False), ('batch', 2, False, False),
                ('batch_reserved', 2, False, True), ('combined', 2, True, True)]:
            inputs = token.expand(batch, -1).contiguous()
            kv = tuple(tuple(torch.cat([t]*batch, 0) for t in pair) for pair in cache)
            if reserved:
                members = [DecodeMember(str(i), 1, token.cpu(), cache) for i in range(batch)]
                kv = CohortKVCache(members, len(ids)+1)
            captured = {}
            handles = []
            def q_input(module, args):
                nonlocal q_oracle
                if q_oracle is None:
                    q_oracle = torch.nn.functional.linear(args[0][:1].double(),
                        module.weight.double(), module.bias.double()).cpu()
            handles.append(model.model.layers[0].self_attn.q_proj.register_forward_pre_hook(q_input))
            ordinary_sdpa = torch.nn.functional.scaled_dot_product_attention
            attention_index = [0]
            def attention_probe(query, key, value, **kwargs):
                result = ordinary_sdpa(query, key, value, **kwargs)
                layer = attention_index[0]
                attention_index[0] += 1
                if layer in (0, 27):
                    assert query.shape[-2] == 1 and kwargs.get('attn_mask') is None
                    compact_key, compact_value = key[:, ::7], value[:, ::7]
                    oracle = torch.empty_like(query, dtype=torch.float64)
                    for head in range(4):
                        q = query[:, head*7:(head+1)*7].double()
                        k = compact_key[:, head:head+1].double()
                        v = compact_value[:, head:head+1].double()
                        weights = ((q @ k.transpose(-2, -1)) / (128 ** .5)).softmax(-1)
                        oracle[:, head*7:(head+1)*7] = weights @ v
                    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                        native_result = ordinary_sdpa(query, compact_key, compact_value,
                                                      enable_gqa=True)
                    report.setdefault('real_attention_oracles', {})[str(layer)] = {
                        'expanded': compare(result, oracle), 'native': compare(native_result, oracle)}
                return result
            if name == 'original':
                torch.nn.functional.scaled_dot_product_attention = attention_probe
            def capture(label):
                def hook(module, args, result):
                    value = result[0] if isinstance(result, tuple) else result
                    captured[label] = value[:1].detach().cpu().clone()
                return hook
            for i, layer in enumerate(model.model.layers):
                for suffix, module in [('q_proj', layer.self_attn.q_proj),
                                       ('attention', layer.self_attn), ('layer', layer)]:
                    handles.append(module.register_forward_hook(capture(f'{i:02d}.{suffix}')))
            os.environ['DJINN_QWEN2_NATIVE_GQA'] = '1' if native else '0'
            try:
                with native_gqa_scope(model):
                    result = model(input_ids=inputs, past_key_values=kv, use_cache=True)
                logits = result.logits[:1].cpu()
                captured['logits'] = logits
                if baseline is None:
                    baseline = captured
                report['variants'][name] = {
                    'layers': {key: compare(value, baseline[key]) for key, value in captured.items()},
                    'argmax': logits.argmax(-1).tolist(),
                    'duplicate_members_equal': bool(torch.equal(result.logits[:1], result.logits[-1:]))}
                report['variants'][name]['first_q_projection_vs_float64'] = compare(captured['00.q_proj'], q_oracle)
                if name == 'batch':
                    batch_reference = captured
                if name == 'batch_reserved':
                    report['reserved_vs_dynamic'] = {key: compare(value, batch_reference[key])
                                                     for key, value in captured.items()}
                output.write_text(json.dumps(report, indent=2))
                print(name, report['variants'][name]['layers']['logits'], flush=True)
                del result, kv
            finally:
                torch.nn.functional.scaled_dot_product_attention = ordinary_sdpa
                for handle in handles:
                    handle.remove()
    head_hook.remove()


if __name__ == '__main__':
    main()
