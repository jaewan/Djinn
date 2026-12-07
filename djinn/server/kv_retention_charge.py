"""A semantic KV snapshot's memory owner, independent of its producing request."""
import asyncio

from .completion_safe_launch import quarantine_if_completion_unknown


class KVRetentionQuotaRefused(MemoryError):
    """The tenant's VRAM quota cannot hold this KV on the device (typed refusal)."""


class KVRetentionCharge:
    """The tenant-quota charge of one retained KV snapshot.

    The VRAM charge follows device residency: a park releases it and a restore
    takes it again before any copy (``align``). Before 7 Dec 2026 a parked
    session kept its charge until close, so a tenant's parked sessions counted
    against its device quota while their KV sat on host.
    """

    def __init__(self, policy, tenant, amount, host):
        self.policy, self.tenant, self.amount, self.host = policy, tenant, amount, host
        self.released = False
        self.suspended = False      # VRAM charge returned while the KV is parked
        self._lock = asyncio.Lock()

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
                    raise KVRetentionQuotaRefused('KV retention quota refused: ' + reason)
        except BaseException:
            host.release()
            raise
        return cls(policy, tenant, amount, host)

    async def align(self, resident: bool) -> None:
        """Hold the VRAM charge iff the KV is on the device.

        Taking it back can refuse (KVRetentionQuotaRefused), before any copy;
        returning it never fails. Idempotent; serialized per charge.
        """
        async with self._lock:
            if self.released or not self.amount or resident != self.suspended:
                return
            if resident:
                ok, reason = await self.policy.reserve_memory(self.tenant, self.amount)
                if not ok:
                    raise KVRetentionQuotaRefused('KV retention quota refused on restore: ' + reason)
                self.suspended = False
            else:
                await self.policy.release_memory(self.tenant, self.amount)
                self.suspended = True

    async def release(self):
        if self.released or quarantine_if_completion_unknown(self):
            return
        async with self._lock:
            if self.released:
                return
            if self.amount and not self.suspended:
                await self.policy.release_memory(self.tenant, self.amount)
            self.host.release()
            self.released = True
