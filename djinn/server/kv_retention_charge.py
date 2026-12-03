"""A semantic KV snapshot's memory owner, independent of its producing request."""
from .completion_safe_launch import quarantine_if_completion_unknown


class KVRetentionCharge:
    def __init__(self, policy, tenant, amount, host):
        self.policy, self.tenant, self.amount, self.host = policy, tenant, amount, host
        self.released = False

    @classmethod
    async def acquire(cls, kv, policy, tenant):
        from djinn.backend.runtime.host_memory import get_host_memory_budget
        from .split_kv_state import SplitKV
        if type(kv) is SplitKV:
            from .state_publication import state_tensors
            tensors = list(state_tensors(kv))
        else:
            from djinn.server.host_swap_pool_v2 import _is_hf_cache, _dynamic_cache_to_legacy
            if _is_hf_cache(kv):
                kv = _dynamic_cache_to_legacy(kv)
            import torch

            def leaves(value):
                if torch.is_tensor(value):
                    yield value
                elif isinstance(value, dict):
                    for item in value.values():
                        yield from leaves(item)
                elif isinstance(value, (tuple, list)):
                    for item in value:
                        yield from leaves(item)
                elif value is not None:
                    raise TypeError('unsupported semantic KV retention structure')

            tensors = list(leaves(kv))
        host = get_host_memory_budget().retain('semantic_kv', 'retained_kv',
                                              [t for t in tensors if t.device.type == 'cpu'])
        storages = {(t.device, t.untyped_storage().data_ptr()): t.untyped_storage().nbytes()
                    for t in tensors if t.device.type == 'cuda'}
        amount = sum(storages.values()) / 1024**3
        try:
            if amount:
                ok, reason = await policy.reserve_memory(tenant, amount)
                if not ok:
                    raise MemoryError('KV retention quota refused: ' + reason)
        except BaseException:
            host.release()
            raise
        return cls(policy, tenant, amount, host)

    async def release(self):
        if self.released or quarantine_if_completion_unknown(self):
            return
        if self.amount:
            await self.policy.release_memory(self.tenant, self.amount)
        self.host.release()
        self.released = True
