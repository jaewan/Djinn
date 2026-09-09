"""Frozen tiny controls, derived from R6 definitions; no checkpoint downloads."""
import torch
from transformers import GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM, OPTConfig, OPTForCausalLM


def tiny_model(architecture, seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        if architecture == 'gpt2':
            config = GPT2Config(vocab_size=128, n_embd=64, n_layer=3, n_head=4, n_positions=32,
                                use_cache=False, resid_pdrop=0., embd_pdrop=0., attn_pdrop=0., _attn_implementation='eager')
            model = GPT2LMHeadModel(config)
        elif architecture == 'llama':
            config = LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=96,
                num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
                max_position_embeddings=32, use_cache=False, _attn_implementation='eager')
            model = LlamaForCausalLM(config)
        elif architecture == 'opt':
            config = OPTConfig(vocab_size=128, hidden_size=64, word_embed_proj_dim=32, ffn_dim=96,
                num_hidden_layers=3, num_attention_heads=4, max_position_embeddings=32,
                dropout=0., attention_dropout=0., layerdrop=0., use_cache=False, _attn_implementation='eager')
            model = OPTForCausalLM(config)
        else:
            raise ValueError(architecture)
    return model.eval()
