"""Fixed-capacity KV for one privately owned, bounded Qwen2 cohort.

Unlike HF StaticCache, the model sees only the initialized prefix. CPU length
metadata preserves the ordinary dynamic-cache mask rules and native GQA path;
there is no per-token CUDA scalar read. This is NOT a persistent session cache,
sliding window, padded cache, or general Transformers-version adapter.
"""
import torch
from transformers.cache_utils import Cache


class CohortKVCache(Cache):
    def __init__(self, members, capacity):
        super().__init__()
        example=members[0].past_key_values
        self.capacity=capacity
        self.lengths=[example[0][0].shape[2]]*len(example)
        self.key_cache=[]
        self.value_cache=[]
        batch=len(members)
        for layer,pair in enumerate(example):
            for kind,buffers in enumerate((self.key_cache,self.value_cache)):
                tensor=pair[kind]
                target=torch.empty((batch,tensor.shape[1],capacity,tensor.shape[3]),
                                   device=tensor.device,dtype=tensor.dtype)
                target[:,:,:self.lengths[layer],:].copy_(torch.cat(
                    [m.past_key_values[layer][kind] for m in members],dim=0))
                buffers.append(target)

    def update(self,key_states,value_states,layer_idx,cache_kwargs=None):
        start=self.lengths[layer_idx]
        end=start+key_states.shape[-2]
        target=self.key_cache[layer_idx]
        if (end>self.capacity or key_states.shape!=value_states.shape
                or key_states.shape[:2]!=target.shape[:2]
                or key_states.shape[-1]!=target.shape[-1]
                or key_states.device!=target.device or value_states.device!=target.device
                or key_states.dtype!=target.dtype or value_states.dtype!=target.dtype):
            raise ValueError('cohort KV update exceeds admitted geometry or capacity')
        self.key_cache[layer_idx][:,:,start:end,:].copy_(key_states)
        self.value_cache[layer_idx][:,:,start:end,:].copy_(value_states)
        self.lengths[layer_idx]=end
        return (self.key_cache[layer_idx][:,:,:end,:],self.value_cache[layer_idx][:,:,:end,:])

    def get_seq_length(self,layer_idx=0):
        return self.lengths[layer_idx]

    def get_max_length(self):
        # No eviction/sliding: overflow refuses in update. Exposing this as an
        # HF static cache would mask unwritten capacity and defeat unmasked GQA.
        return None

    def to_legacy_cache(self):
        if len(set(self.lengths))!=1:
            raise ValueError('cannot publish a partially updated cohort cache')
        length=self.lengths[0]
        return tuple((k[:,:,:length,:],v[:,:,:length,:]) for k,v in zip(self.key_cache,self.value_cache))
