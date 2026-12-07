"""Per-tenant model execution: the isolated-reference code path (HF Llama, SDPA, no_grad).

An agent session keeps its KV (HF DynamicCache) across its turns inside the
process. A turn prefills its new input (turn 0: the initial context too), then
decodes output tokens one by one (greedy). The first output token comes from
the prefill's last logits; time-to-first is taken after its .item() (a sync).
A tensor step runs a forward with a hook on one decoder layer and copies the
captured layer output to host memory; a stateful prefix (stateful_prefix_tokens
> 0) is computed once and kept in-process, later steps reuse it.
"""
import time

import torch

TINY_PREFIX = "tiny-llama-random"  # test-only model spec: "tiny-llama-random[:seed]"


def is_oom(exc):
    if isinstance(exc, getattr(torch, "OutOfMemoryError", ())):
        return True
    if isinstance(exc, getattr(torch.cuda, "OutOfMemoryError", ())):
        return True
    msg = str(exc)
    return "out of memory" in msg.lower() or "CUDA_ERROR_OUT_OF_MEMORY" in msg


def tiny_config():
    from transformers import LlamaConfig
    return LlamaConfig(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                       num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                       attn_implementation="sdpa")


def load_model(path, device, dtype):
    """HF causal LM in eval mode with SDPA attention on `device` (the isolated-reference path)."""
    from transformers import AutoModelForCausalLM, LlamaForCausalLM
    if path.startswith(TINY_PREFIX):
        seed = int(path.split(":", 1)[1]) if ":" in path else 0
        torch.manual_seed(seed)
        cfg = tiny_config()
        model = LlamaForCausalLM(cfg).to(dtype)
    else:
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, attn_implementation="sdpa",
                                                     local_files_only=True)
    return model.to(device).eval()


def estimate_weight_bytes(path, dtype_bytes=2):
    """Parameter bytes from the config alone (no load): used for swap-mode admission at load time."""
    from transformers import AutoConfig
    cfg = tiny_config() if path.startswith(TINY_PREFIX) else AutoConfig.from_pretrained(path, local_files_only=True)
    h, L, inter, v = cfg.hidden_size, cfg.num_hidden_layers, cfg.intermediate_size, cfg.vocab_size
    kvh = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads) or cfg.num_attention_heads
    hd = h // cfg.num_attention_heads
    attn = h * h * 2 + 2 * h * kvh * hd
    per_layer = attn + 3 * h * inter + 2 * h
    emb = v * h * (1 if getattr(cfg, "tie_word_embeddings", False) else 2)
    return (L * per_layer + emb + h) * dtype_bytes


class Sync:
    def __init__(self, device):
        self.cuda = str(device).startswith("cuda")

    def __call__(self):
        if self.cuda:
            torch.cuda.synchronize()


class AgentSession:
    """One agent tenant's conversation state (KV kept across turns)."""

    def __init__(self, model, device):
        from transformers import DynamicCache
        self.model, self.device = model, device
        self.cache = DynamicCache()
        self.pending = None  # last generated token, not yet in the KV
        self.sync = Sync(device)

    def length(self):
        return self.cache.get_seq_length()

    def _forward(self, ids):
        n0 = self.length()
        inp = torch.tensor([ids], device=self.device)
        pos = torch.arange(n0, n0 + len(ids), device=self.device)[None]
        out = self.model(input_ids=inp, past_key_values=self.cache, use_cache=True, position_ids=pos,
                         cache_position=pos[0])
        self.cache = out.past_key_values
        return out.logits[0, -1]

    def turn(self, new_ids, output_tokens, on_first=None, clock=time.monotonic):
        """Prefill `new_ids` (after the pending token), decode `output_tokens` greedily.

        Returns (first, end, tokens_out). On an exception the KV is rolled back
        to its length before the turn and the exception is re-raised.
        """
        n0, pending0 = self.length(), self.pending
        try:
            with torch.no_grad():
                ids = ([self.pending] if self.pending is not None else []) + list(new_ids)
                tok = int(self._forward(ids).argmax())  # .item() synchronizes
                first = clock()
                if on_first:
                    on_first(first)
                produced = 1
                while produced < output_tokens:
                    tok = int(self._forward([tok]).argmax())
                    produced += 1
                self.sync()
                end = clock()
                self.pending = tok
                return first, end, produced
        except BaseException:
            self.rollback(n0, pending0)
            raise

    def rollback(self, n0, pending0):
        try:
            if self.length() > n0:
                self.cache.crop(n0)
        except Exception:
            from transformers import DynamicCache
            self.cache, pending0 = DynamicCache(), None  # could not crop: start a fresh context
        self.pending = pending0


class TensorSession:
    """One tensor-level tenant: hooked forwards, optional persistent prefix KV.

    capture 'output': the hook layer's output on the step's positions is copied to host.
    capture 'patch':  the hook layer's output on the step's positions is REPLACED by the
    client-provided value [1, n_positions, hidden]; the last-position logits go to host.
    As in the NDIF-style and Djinn runners: decoder backbone forward, layer index modulo the
    layer count, logits only for the last position (patch), none for capture.
    """

    def __init__(self, model, device, capture_rows="all"):
        self.model, self.device = model, device
        self.prefix_ids, self.prefix_cache = None, None
        self.capture_rows = capture_rows
        self.sync = Sync(device)

    def layer(self, idx):
        layers = self.model.model.layers
        return layers[idx % len(layers)]

    def step(self, ids, hook_layer, prefix=None, patch=None):
        """Forward `ids` after the kept prefix (if any). Returns the captured rows (patch is None)
        or the last-position logits (patch given), on host."""
        from transformers import DynamicCache
        n = len(ids)
        captured, armed = [], [False]
        value = None if patch is None else patch.to(self.device, self.model.dtype)

        def hook(_m, _a, out):
            if not armed[0]:
                return None  # the prefix forward is neither captured nor patched
            h = out[0] if isinstance(out, tuple) else out
            if value is None:
                captured.append((h[:, -1:] if self.capture_rows == "last" else h[:, -n:]).detach())
                return None
            h = h.clone()
            h[:, -n:] = value
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

        handle = self.layer(hook_layer).register_forward_hook(hook)
        try:
            with torch.no_grad():
                start, cache = 0, None
                if prefix:
                    if self.prefix_ids != list(prefix):  # first step of a session (or prefix changed)
                        self.prefix_cache = None
                        pc = DynamicCache()
                        self.model.model(input_ids=torch.tensor([prefix], device=self.device),
                                         past_key_values=pc, use_cache=True)
                        self.prefix_cache, self.prefix_ids = pc, list(prefix)
                    cache, start = self.prefix_cache, len(prefix)
                armed[0] = True
                pos = torch.arange(start, start + n, device=self.device)[None]
                h = self.model.model(input_ids=torch.tensor([ids], device=self.device), past_key_values=cache,
                                     use_cache=cache is not None, position_ids=pos,
                                     cache_position=pos[0]).last_hidden_state
                result = (captured[-1] if value is None else self.model.lm_head(h[:, -1])).to("cpu")
                self.sync()
                return result
        finally:
            handle.remove()
            if prefix and self.prefix_cache is not None and self.prefix_cache.get_seq_length() > len(prefix):
                self.prefix_cache.crop(len(prefix))  # keep only the persistent prefix
