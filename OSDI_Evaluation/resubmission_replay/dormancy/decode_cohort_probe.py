"""Reproducible CPU mechanism probe; no downloads or GPU initialization.

Run with python -m OSDI_Evaluation.resubmission_replay.dormancy.decode_cohort_probe.
Timings include cohort packing/detachment, but exclude prefill and model setup.
They are synthetic CPU diagnostics, not predictions for Qwen-7B or a GPU SLO.
"""
import asyncio
import hashlib
import json
from pathlib import Path
import statistics
import time

import torch
import transformers
from transformers import Qwen2Config, Qwen2ForCausalLM

import djinn
from djinn.server.hybrid_executor import run_generation_loop
from .decode_cohort import DecodeMember, decode_cohort


async def probe(cache_layout='dynamic'):
    torch.set_num_threads(1)
    torch.random.default_generator.manual_seed(73)
    config = Qwen2Config(vocab_size=257, hidden_size=64, intermediate_size=128,
                        num_hidden_layers=2, num_attention_heads=4,
                        num_key_value_heads=2, max_position_embeddings=256,
                        eos_token_id=2, attention_dropout=0.0)
    config._attn_implementation = 'sdpa'
    model = Qwen2ForCausalLM(config).cpu().eval()
    members = []
    for index in range(8):
        prompt = torch.randint(3, config.vocab_size, (1, 128))
        result = run_generation_loop(model, {'input_ids': prompt}, {'max_new_tokens': 1})
        cache = result['past_key_values']
        if hasattr(cache, 'to_legacy_cache'):
            cache = cache.to_legacy_cache()
        members.append(DecodeMember(str(index), 1, result['pending_suffix'], cache))
    cells = []
    for size in (1, 2, 8):
        cohort = members[:size]
        times = {'serial': [], 'batch': []}
        for repetition in range(5):
            # Warmup first pair; alternate order afterward.
            for arm in (('serial', 'batch') if repetition % 2 == 0 else ('batch', 'serial')):
                start = time.perf_counter()
                if arm == 'serial':
                    serial = [run_generation_loop(model, {'input_ids': m.pending_token,
                              'past_key_values': m.past_key_values}, {'max_new_tokens': 32})
                              for m in cohort]
                else:
                    batch = await decode_cohort(model, cohort, steps=32,
                                                max_packed_kv_bytes=16 * 1024**2,
                                                cache_layout=cache_layout)
                elapsed = time.perf_counter() - start
                if repetition:
                    times[arm].append(elapsed)
            for expected, actual in zip(serial, batch.members):
                assert torch.equal(expected['generated_ids'], actual.generated_ids)
                torch.testing.assert_close(expected['logits'][:, -1:, :], actual.final_logits,
                                           rtol=1e-5, atol=1e-6)
        cells.append(dict(members=size, steps=32, serial_forward_calls=size * 32,
                          batched_forward_calls=batch.forward_calls,
                          exact_generated_ids=True, final_logits_close=True,
                          packed_input_bytes=batch.packed_input_bytes,
                          final_packed_kv_bytes=batch.final_packed_kv_bytes,
                          detached_output_bytes=batch.detached_output_bytes,
                          pack_copy_bytes=batch.pack_copy_bytes,
                          cache_initialization_bytes=batch.cache_initialization_bytes,
                          seconds=times,
                          median_seconds={arm: statistics.median(t) for arm, t in times.items()}))
    assert not torch.cuda.is_initialized()
    paths = [Path(__file__), Path(djinn.__file__).parent / 'server' / 'decode_cohort.py',
             Path(djinn.__file__).parent / 'server' / 'hybrid_executor.py']
    return dict(scope='synthetic CPU decode only; no production or GPU qualification',
                cache_layout=cache_layout,
                torch=torch.__version__, transformers=transformers.__version__,
                djinn_import=str(Path(djinn.__file__).resolve()), cuda_initialized=False,
                model=config.to_dict(), source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                                      for p in paths}, cells=cells)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-layout', choices=['dynamic', 'static'], default='dynamic')
    args = parser.parse_args()
    print(json.dumps(asyncio.run(probe(args.cache_layout)), indent=2))
