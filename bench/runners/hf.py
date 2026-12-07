"""Model construction shared by runners: HF Llama, SDPA, eval mode (fp16 on GPU; a tiny random model for CPU tests)."""
import torch

from workload.generate import int_seed


def tiny_llama(name, max_pos=16384):
    """Randomly initialised 2-layer Llama (GQA), deterministic per model name; for CPU tests only."""
    from transformers import LlamaConfig, LlamaForCausalLM
    cfg = LlamaConfig(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=max_pos,
                      attn_implementation="sdpa")
    torch.manual_seed(int_seed("tiny", name) % (1 << 31))
    return LlamaForCausalLM(cfg).eval()


def load_model(name, path, device="cuda", tiny=False):
    if tiny:
        return tiny_llama(name).to(device)
    from transformers import AutoModelForCausalLM
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    return AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, attn_implementation="sdpa").to(device).eval()


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
