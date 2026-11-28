"""Checked eager prefix recipes for the existing continuation adapters.

This is a closed, version-pinned registry. It is not an arbitrary graph slicer
and cannot accept executable plans over the wire. A recipe executes the stock
embedding and per-block calls through an inclusive boundary; later work and
its hooks are deliberately outside the handle-only donor operation.
"""
import os

import torch

from .continuation_contract import ContinuationError


class _GPT2:
    @staticmethod
    def qualify(adapter):
        transformer = adapter.model.transformer
        if (getattr(transformer, 'model_parallel', False)
                or adapter.model.config.add_cross_attention):
            raise ContinuationError('unsupported GPT-2 prefix configuration')
        return (adapter.model, transformer), transformer.wpe.num_embeddings

    @staticmethod
    def names(adapter, cut):
        names = ['transformer.wte', 'transformer.wpe']
        for index in range(cut + 1):
            names.extend(f'transformer.h.{index}.{leaf}' for leaf in
                         ('ln_1', 'attn.c_attn', 'attn.c_proj', 'ln_2', 'mlp.c_fc', 'mlp.c_proj'))
        return names


class _Llama:
    @staticmethod
    def qualify(adapter):
        decoder = adapter.model.model
        if getattr(adapter.model.config, 'rope_scaling', None) is not None:
            raise ContinuationError('scaled rotary positions are not qualified for donor prefix')
        return (adapter.model, decoder), adapter.model.config.max_position_embeddings

    @staticmethod
    def names(adapter, cut):
        return ['model.embed_tokens', 'model.rotary_emb'] + [
            f'model.layers.{index}' for index in range(cut + 1)]


class _OPT:
    @staticmethod
    def qualify(adapter):
        decoder = adapter.model.model.decoder
        if decoder._use_flash_attention_2:
            raise ContinuationError('flash attention is not qualified for donor prefix')
        return (adapter.model, decoder), decoder.max_target_positions

    @staticmethod
    def names(adapter, cut):
        decoder = adapter.model.model.decoder
        names = ['model.decoder.embed_tokens', 'model.decoder.embed_positions']
        if decoder.project_in is not None:
            names.append('model.decoder.project_in')
        return names + [f'model.decoder.layers.{index}' for index in range(cut + 1)]


_RECIPES = {'gpt2': _GPT2, 'llama': _Llama, 'opt': _OPT}


def validate(adapter, inputs):
    recipe = _RECIPES.get(adapter.kind)
    if recipe is None or adapter.ring is not None:
        raise ContinuationError('handle-only donor requires a qualified resident prefix recipe')
    config = adapter.model.config
    if config.output_attentions or config.output_hidden_states:
        raise ContinuationError('unsupported prefix output configuration')
    wrappers, max_length = recipe.qualify(adapter)
    for module in wrappers:
        if module._forward_pre_hooks or module._forward_hooks or module._backward_hooks:
            raise ContinuationError('model wrapper hooks unsupported for donor prefix')
        if getattr(module.forward, '__func__', None) is not type(module).forward:
            raise ContinuationError('modified model wrapper unsupported for donor prefix')
    module_hooks = torch.nn.modules.module
    if module_hooks._global_forward_pre_hooks or module_hooks._global_forward_hooks:
        raise ContinuationError('global module hooks unsupported for donor prefix')
    if set(inputs) != {'input_ids'}:
        raise ContinuationError('handle-only donor requires default positions and no mask')
    ids = inputs['input_ids']
    if (not torch.is_tensor(ids) or ids.dtype != torch.long or ids.ndim != 2
            or ids.shape[0] != 1 or ids.shape[1] < 1 or ids.shape[1] > max_length
            or ids.device != adapter.device):
        raise ContinuationError('one nonempty in-range token sequence required')
    mode = os.environ.get('DJINN_DONOR_PREFIX_ENABLED', '1')
    if mode not in {'0', '1'}:
        raise ContinuationError('invalid donor prefix setting')
    return mode == '1'


def execute(adapter, inputs, cut):
    recipe = _RECIPES[adapter.kind]
    adapter.last_region = {'schema': 'execution-region/1', 'kind': 'prefix',
        'origin': 'derived', 'source': adapter.kind + ':transformers-4.44.2-eager',
        'modules': recipe.names(adapter, cut), 'streaming': False}
    # _capture installs a private, identity-checked stop signal on the target
    # block. Running the actual pinned model forward preserves its embedding,
    # causal-mask, rotary and per-layer argument construction without copying
    # model-specific control flow. If the boundary is not reached, the caller
    # refuses instead of silently running a complete operation.
    adapter.model(**inputs, use_cache=False, return_dict=True)
