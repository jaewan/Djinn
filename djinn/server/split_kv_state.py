"""Stored split KV representation and dense span validation."""
from dataclasses import dataclass


def pairs(cache):
    if type(cache) is tuple:
        return cache
    from transformers.cache_utils import DynamicCache
    if type(cache) is DynamicCache:
        return tuple(zip(cache.key_cache, cache.value_cache, strict=True))
    raise TypeError("invalid public split KV base")


def dense_span(tensor):
    """Get the dense physical span of a logical tensor, including permutations."""
    size = 1
    for stride, length in sorted(zip(tensor.stride(), tensor.shape)):
        if length > 1 and stride != size:
            raise ValueError("split KV source has a non-dense physical span")
        size *= length
    return tensor.as_strided((size,), (1,))


@dataclass(frozen=True, eq=False)
class SplitKV:
    opening: object
    tail: tuple

    @property
    def base(self):
        return pairs(self.opening.cache)

    def get_seq_length(self):
        return self.opening.length + (self.tail[0][0].shape[-2] if self.tail else 0)

    @property
    def tail_bytes(self):
        return sum(t.untyped_storage().nbytes() for pair in self.tail for t in pair)

