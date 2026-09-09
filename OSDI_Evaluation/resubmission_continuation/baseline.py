"""Independent, model-cached recipient continuation baseline, not Djinn runtime.

One serialized trusted worker; immutable model and checkpoints; explicit close.
Observed block kwargs are retained, not guessed. No autograd, batching, padding,
KV, restart recovery, retries, arbitrary-model or production-service guarantee.
"""
from contextlib import ExitStack
from dataclasses import dataclass
import torch


def tree_copy(value, device=None, memo=None):
    """Closed context types; copy repeated tensor objects once, preserving sharing."""
    memo = {} if memo is None else memo
    if torch.is_tensor(value):
        if id(value) not in memo:
            memo[id(value)] = value.detach().to(device=device or value.device, copy=True)
        return memo[id(value)]
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, dict) and all(type(k) in (str, int) for k in value):
        return {k: tree_copy(v, device, memo) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(tree_copy(v, device, memo) for v in value)
    if isinstance(value, list):
        return [tree_copy(v, device, memo) for v in value]
    raise ValueError('unsupported continuation context: ' + type(value).__name__)


def tensors(value):
    if torch.is_tensor(value):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from tensors(v)
    elif isinstance(value, (tuple, list)):
        for v in value:
            yield from tensors(v)


@dataclass
class Checkpoint:
    owner: str
    model_identity: str
    cut: int
    state: dict


class RetainedWorker:
    def __init__(self, model, model_identity):
        if model.training or model.config._attn_implementation != 'eager':
            raise ValueError('baseline requires eval/eager')
        self.model, self.model_identity = model, model_identity
        self.kind = model.config.model_type
        if self.kind == 'gpt2':
            self.blocks = model.transformer.h
        elif self.kind == 'llama':
            self.blocks = model.model.layers
        elif self.kind == 'opt':
            self.blocks = model.model.decoder.layers
        else:
            raise ValueError('unsupported baseline architecture')
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.states = {}
        self.next_handle = 0

    def _inputs(self, ids, extra):
        if ids.dtype != torch.long or ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] < 1:
            raise ValueError('expected one nonempty unpadded token sequence')
        allowed = {'attention_mask'} if self.kind == 'opt' else {'attention_mask', 'position_ids'}
        if set(extra) - allowed:
            raise ValueError('unsupported forward context')
        if 'attention_mask' in extra:
            mask = extra['attention_mask']
            if mask.shape != ids.shape or not bool((mask == 1).all()):
                raise ValueError('padding/masked input is outside this packet')
        if 'position_ids' in extra and (extra['position_ids'].shape != ids.shape or extra['position_ids'].dtype != torch.long):
            raise ValueError('invalid position ids')

    def _get(self, owner, handle):
        checkpoint = self.states.get(handle)
        if checkpoint is None:
            raise KeyError('missing checkpoint')
        if checkpoint.owner != owner:
            raise PermissionError('foreign checkpoint')
        if checkpoint.model_identity != self.model_identity:
            raise ValueError('model identity mismatch')
        return checkpoint

    @torch.no_grad()
    def forward(self, ids, **extra):
        self._inputs(ids, extra)
        return self.model(input_ids=ids, use_cache=False, return_dict=True, **extra).logits

    @torch.no_grad()
    def capture(self, owner, ids, cut, **extra):
        self._inputs(ids, extra)
        if type(cut) is not int or not 0 <= cut < len(self.blocks):
            raise ValueError('invalid cut')
        state = {'context': {}}
        memo = {}

        def capture_hidden(_m, _args, output):
            state['hidden'] = tree_copy(output[0], memo=memo)

        def capture_context(index):
            def hook(_m, args, kwargs):
                # Save only non-hidden arguments. They are observed during the
                # original full forward, including per-layer kwargs and masks.
                if kwargs.get('use_cache') is not False:
                    raise ValueError('unexpected layer cache mode')
                state['context'][index] = tree_copy((args[1:], kwargs), memo=memo)
            return hook

        with ExitStack() as stack:
            stack.callback(self.blocks[cut].register_forward_hook(capture_hidden).remove)
            for i in range(cut + 1, len(self.blocks)):
                h = self.blocks[i].register_forward_pre_hook(capture_context(i), with_kwargs=True)
                stack.callback(h.remove)
            logits = self.forward(ids, **extra)
        if 'hidden' not in state or set(state['context']) != set(range(cut + 1, len(self.blocks))):
            raise ValueError('incomplete capture')
        if self.device.type == 'cuda':
            torch.cuda.current_stream(self.device).synchronize()
        # Publish only after the entire forward succeeded. Failed attempts have
        # no entry or shared-store members to orphan in this bounded baseline.
        handle = f'checkpoint-{self.next_handle}'
        self.next_handle += 1
        self.states[handle] = Checkpoint(owner, self.model_identity, cut, state)
        return logits, handle

    @torch.no_grad()
    def park(self, owner, handle):
        checkpoint = self._get(owner, handle)
        checkpoint.state = tree_copy(checkpoint.state, 'cpu')
        if self.device.type == 'cuda':
            torch.cuda.current_stream(self.device).synchronize()
        return self.stats(owner)

    @torch.no_grad()
    def resume(self, owner, handle, *, update='identity', donor=None):
        checkpoint = self._get(owner, handle)
        if update not in ('identity', 'donor_all_channels', 'donor_first_half_channels'):
            raise ValueError('unsupported update')
        hidden = checkpoint.state['hidden']
        if update != 'identity':
            expected_shape = (hidden.shape[0], 1, hidden.shape[-1])
            if not torch.is_tensor(donor) or tuple(donor.shape) != expected_shape or donor.dtype != hidden.dtype:
                raise ValueError('donor shape/dtype mismatch')
        # One working copy, used only for this request; original retained state
        # stays unchanged on CPU or GPU, including after a failed suffix call.
        working = tree_copy(checkpoint.state, self.device)
        value = working['hidden']
        if update != 'identity':
            width = value.shape[-1] if update == 'donor_all_channels' else value.shape[-1] // 2
            value[:, -1, :width].copy_(donor.to(self.device)[:, 0, :width])
        for index in range(checkpoint.cut + 1, len(self.blocks)):
            args, kwargs = working['context'][index]
            value = self.blocks[index](value, *args, **kwargs)[0]
        if self.kind == 'gpt2':
            value = self.model.transformer.ln_f(value)
        elif self.kind == 'llama':
            value = self.model.model.norm(value)
        else:
            decoder = self.model.model.decoder
            if decoder.final_layer_norm is not None:
                value = decoder.final_layer_norm(value)
            if decoder.project_out is not None:
                value = decoder.project_out(value)
        logits = self.model.lm_head(value)
        if self.kind == 'llama':
            logits = logits.float()  # pinned HF Llama returns float32 logits
        return logits

    def close(self, owner):
        for handle in [h for h, c in self.states.items() if c.owner == owner]:
            del self.states[handle]
        return self.stats(owner)

    def stats(self, owner):
        owned = [c for c in self.states.values() if c.owner == owner]
        by_storage = {}
        for c in owned:
            for t in tensors(c.state):
                key = (str(t.device), t.untyped_storage().data_ptr())
                by_storage[key] = t.untyped_storage().nbytes()
        return {'checkpoints': len(owned), 'host_bytes': sum(v for (d, _), v in by_storage.items() if d == 'cpu'),
                'device_bytes': sum(v for (d, _), v in by_storage.items() if d != 'cpu')}
