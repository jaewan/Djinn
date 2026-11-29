"""Additional device-memory quota for one bounded cohort, not request admission.

Physical free memory is checked separately under the GPU guard. A declared
workspace is a conservative admission estimate, not a proof against CUDA OOM.
The coordinator settles quota after joined execution and after final output use.
"""
import torch
from .completion_safe_launch import quarantine_if_completion_unknown


class DeviceLease:
    def __init__(self, budget, nbytes):
        self.budget, self.nbytes = budget, nbytes
        self.released = False
        self.storages = []

    def commit(self, tensors):
        storages = {}
        for tensor in tensors:
            if tensor.device != self.budget.device:
                raise ValueError('device lease cannot own storage on another device')
            storage = tensor.untyped_storage()
            storages[storage.data_ptr()] = storage
        if sum(s.nbytes() for s in storages.values()) > self.nbytes:
            raise MemoryError('cohort device output exceeds admitted storage')
        self.storages = list(storages.values())

    def release(self):
        if not self.released:
            self.storages.clear()
            self.released = True
            self.budget.live -= self.nbytes


class CohortDeviceBudget:
    def __init__(self, policy, tenant, device, capacity):
        self.policy, self.tenant = policy, tenant
        self.device = torch.device(device)
        self.capacity = capacity
        self.live = 0
        self.charged = 0

    async def admit(self):
        ok, reason = await self.policy.reserve_memory(self.tenant, self.capacity / 1024**3)
        if not ok:
            raise MemoryError('cohort device quota refused: ' + reason)
        self.charged = self.capacity
        return self

    def reserve(self, owner, category, nbytes):
        if nbytes < 0 or self.live + nbytes > self.capacity:
            raise MemoryError('cohort exceeds its additional device quota')
        self.live += nbytes
        return DeviceLease(self, nbytes)

    async def settle(self):
        if quarantine_if_completion_unknown(self):
            return
        amount = self.charged - self.live
        if amount:
            await self.policy.release_memory(self.tenant, amount / 1024**3)
            self.charged -= amount
