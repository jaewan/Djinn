"""CPU-only provider-work census, not a Djinn/NNsight latency benchmark.

Run this identical file in both pinned environments. Deterministically populated
tiny GPT-2 parameters, explicit eager attention, and input geometry permit a
provider comparison without installing/upgrading packages or loading checkpoints.
Dispatcher calls are not kernel counts, bytes moved, or elapsed GPU time.
"""
import argparse
from collections import Counter
import hashlib
import inspect
import json
from pathlib import Path
import platform

import torch
from torch.utils._python_dispatch import TorchDispatchMode
import transformers


GEOMETRY = dict(vocab_size=97, n_positions=32, n_ctx=32, n_embd=24,
                n_layer=3, n_head=4, resid_pdrop=0.0, embd_pdrop=0.0,
                attn_pdrop=0.0, use_cache=False, bos_token_id=1, eos_token_id=2)


class OperatorCensus(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.counts = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.counts[str(func)] += 1
        return func(*args, **(kwargs or {}))


def digest_state(model):
    """Include names, shape/dtype and bytes; tied names are intentionally visible."""
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(json.dumps([name, list(value.shape), str(value.dtype)]).encode())
        digest.update(value.detach().contiguous().numpy().tobytes())
    return digest.hexdigest()


def make_model():
    config = transformers.GPT2Config(**GEOMETRY)
    config._attn_implementation = 'eager'
    torch.manual_seed(17)
    model = transformers.GPT2LMHeadModel(config).float().cpu().eval()
    # Avoid depending on version-specific initialization ordering. Parameters
    # with the same canonical name and shape get the same exact fp32 bytes.
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            phase = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16) % 67
            values = ((torch.arange(parameter.numel(), dtype=torch.float32) + phase) % 67 - 33) / 2048
            if name.endswith('weight') and ('ln_' in name or 'ln_f' in name):
                values = values + 1
            parameter.copy_(values.reshape(parameter.shape))
    return model


def census(*, batch=1, length=13):
    if type(batch) is not int or type(length) is not int or batch < 1 or not 1 <= length <= GEOMETRY['n_positions']:
        raise ValueError('positive batch and length within positional capacity required')
    if torch.cuda.is_initialized():
        raise RuntimeError('CPU diagnostic refuses a process with initialized CUDA')
    torch.set_num_threads(1)
    model = make_model()
    tokens = (torch.arange(batch * length, dtype=torch.long).reshape(batch, length) * 7 + 3) % GEOMETRY['vocab_size']
    inputs = dict(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                  position_ids=torch.arange(length).unsqueeze(0).expand(batch, -1),
                  use_cache=False, return_dict=True)
    before = digest_state(model)
    visits = []
    handles = [block.attn.c_attn.register_forward_pre_hook(
        lambda _module, args, layer=layer: visits.append([layer, list(args[0].shape)]))
        for layer, block in enumerate(model.transformer.h)]
    calls = OperatorCensus()
    try:
        with torch.no_grad(), calls:
            logits = model(**inputs).logits
    finally:
        for handle in handles:
            handle.remove()
    with torch.no_grad():
        reference = model(**inputs).logits
    if digest_state(model) != before or not torch.equal(logits, reference):
        raise RuntimeError('census changed model state or forward output')
    source = Path(inspect.getfile(type(model))).resolve()
    return dict(schema='r9m-provider-census/1', scope='CPU provider work only; no timing or service attribution',
                python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__,
                source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                geometry=GEOMETRY, batch=batch, length=length, attention='eager', dtype='float32',
                state_sha256=before, cuda_initialized=torch.cuda.is_initialized(),
                census_output_exact_to_uninstrumented=True, state_unchanged=True,
                attention_visits=visits,
                operator_calls=dict(sorted(calls.counts.items())), total_operator_calls=sum(calls.counts.values()),
                logits_sha256=hashlib.sha256(logits.numpy().tobytes()).hexdigest(),
                last_scores=logits[:, -1, :4].tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--length', type=int, default=13)
    args = parser.parse_args()
    print(json.dumps(census(batch=args.batch, length=args.length), sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
