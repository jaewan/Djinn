"""
djinn/server/tenant_resource_policy.py

Phase 1: Minimal multi-tenant resource isolation.

Provides:
1. Per-tenant VRAM limits
2. Concurrent request limits  
3. Priority levels
4. Admission control

Does NOT provide (Phase 4):
- Quota management
- Complex QoS scheduling
- Cross-tenant fairness
"""

import asyncio
import logging
import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class TenantLimits:
    """Resource limits for a tenant."""
    
    # VRAM limit (GB)
    max_vram_gb: float = 40.0  # Half of A100-80GB by default
    
    # Concurrency limit
    max_concurrent_requests: int = 10
    
    # Priority (0=background, 1=normal, 2=high)
    priority: int = 1
    
    # Enabled flag
    enabled: bool = True


class ResourceQuotaError(Exception):
    """Raised when tenant quota is exceeded."""
    pass


class TenantResourcePolicy:
    """
    Minimal multi-tenant resource policy for Phase 1.
    
    Provides basic admission control:
    - Checks VRAM usage against limit
    - Checks concurrent request count
    - Respects priority for eviction
    
    Thread-safe via asyncio locks (assuming async execution).
    """
    
    def __init__(self):
        # Tenant configurations
        self._limits: Dict[str, TenantLimits] = {}
        
        # Default limits for unknown tenants
        self._default_limits = TenantLimits()
        
        # Current usage tracking
        self._current_vram: Dict[str, float] = {}
        self._active_requests: Dict[str, int] = {}
        
        # Lock for thread safety
        self._lock = asyncio.Lock()
    
    def configure_tenant(self, tenant_id: str, limits: TenantLimits):
        """Configure limits for a tenant."""
        self._limits[tenant_id] = limits
        logger.info(
            f"Configured tenant {tenant_id}: "
            f"VRAM={limits.max_vram_gb:.1f}GB, "
            f"concurrency={limits.max_concurrent_requests}, "
            f"priority={limits.priority}"
        )
    
    def get_tenant_limits(self, tenant_id: str) -> TenantLimits:
        """Get limits for tenant (returns default if not configured)."""
        return self._limits.get(tenant_id, self._default_limits)
    
    async def check_admission(
        self,
        tenant_id: str,
        vram_estimate_gb: float,
        live_free_vram_gb: Optional[float] = None,
    ) -> Tuple[bool, str]:
        """
        Check if request can be admitted.

        Args:
            tenant_id: Tenant making the request
            vram_estimate_gb: Estimated VRAM needed for request
            live_free_vram_gb: Optional, actual free GPU memory measured
                right now (e.g. via torch.cuda.mem_get_info()). Added
                2026-08-09: the cumulative-estimate tracking below is a
                closed-loop control system with no feedback -- it only ever
                compares against its OWN running bookkeeping, never against
                reality, so if estimates drift (resident model weights this
                policy never accounted for, host-side KV parking activity it
                doesn't track, or simply an imperfect heuristic) the
                tenant-level budget can look fine while the GPU is actually
                out of room, or vice versa. When provided, this grounds the
                decision in the ACTUAL current state as a second,
                independent gate -- defense in depth, not a replacement for
                the budget check below (which still bounds aggregate
                over-scheduling that a single point-in-time reading can't
                see coming).

        Returns:
            (can_admit, reason)
            - can_admit: True if request should be admitted
            - reason: Human-readable reason for decision
        """
        async with self._lock:
            return self._check_admission_unlocked(
                tenant_id,
                vram_estimate_gb,
                live_free_vram_gb=live_free_vram_gb,
            )

    def _check_admission_unlocked(
        self,
        tenant_id: str,
        vram_estimate_gb: float,
        live_free_vram_gb: Optional[float] = None,
    ) -> Tuple[bool, str]:
        """Evaluate admission while ``self._lock`` is held by the caller."""
        if not math.isfinite(vram_estimate_gb) or vram_estimate_gb < 0:
            return False, "Memory estimate must be finite and nonnegative"
        limits = self.get_tenant_limits(tenant_id)

        if not limits.enabled:
            return (False, f"Tenant {tenant_id} is disabled")

        # Live-memory reality check (see live_free_vram_gb docstring above).
        # Checked first: no point evaluating the estimate-based budget below
        # if the GPU is demonstrably out of room right now.
        if live_free_vram_gb is not None and vram_estimate_gb > live_free_vram_gb:
            return (
                False,
                f"Live GPU memory insufficient: estimate {vram_estimate_gb:.2f}GB "
                f"> {live_free_vram_gb:.2f}GB actually free right now"
            )

        # Check VRAM limit
        current_vram = self._current_vram.get(tenant_id, 0.0)
        if current_vram + vram_estimate_gb > limits.max_vram_gb:
            return (
                False,
                f"VRAM quota exceeded: {current_vram:.1f}GB + {vram_estimate_gb:.1f}GB "
                f"> {limits.max_vram_gb:.1f}GB limit"
            )

        # Check concurrency limit
        active = self._active_requests.get(tenant_id, 0)
        if active >= limits.max_concurrent_requests:
            return (
                False,
                f"Concurrency limit exceeded: {active} active requests "
                f">= {limits.max_concurrent_requests} limit"
            )

        return (True, "Admitted")

    async def admit_and_reserve(
        self,
        tenant_id: str,
        vram_estimate_gb: float,
        live_free_vram_gb: Optional[float] = None,
    ) -> Tuple[bool, str]:
        """Atomically admit a request and reserve its tenant resources.

        Keeping the decision and bookkeeping increment in one critical section
        prevents queued contenders from all passing against the same snapshot.
        Callers must release the reservation after a successful return.
        """
        async with self._lock:
            can_admit, reason = self._check_admission_unlocked(
                tenant_id,
                vram_estimate_gb,
                live_free_vram_gb=live_free_vram_gb,
            )
            if not can_admit:
                return can_admit, reason

            self._current_vram[tenant_id] = (
                self._current_vram.get(tenant_id, 0.0) + vram_estimate_gb
            )
            self._active_requests[tenant_id] = (
                self._active_requests.get(tenant_id, 0) + 1
            )
            logger.debug(
                f"Admitted and reserved {vram_estimate_gb:.1f}GB for {tenant_id}: "
                f"total={self._current_vram[tenant_id]:.1f}GB, "
                f"active={self._active_requests[tenant_id]}"
            )
            return True, "Admitted"
    
    async def reserve_memory(self, tenant_id: str, vram_gb: float):
        """Charge additional memory without admitting another request.

        Temporary batch storage and retained outputs have independent lifetimes.
        They consume the same VRAM quota, but never a concurrency slot. The
        caller owns a successful reservation until release_memory, even after
        its original request has finished. This is quota accounting, not a
        physical allocator or a guarantee of live free HBM.
        """
        if not math.isfinite(vram_gb) or vram_gb < 0:
            return False, "Memory estimate must be finite and nonnegative"
        async with self._lock:
            limits = self.get_tenant_limits(tenant_id)
            current = self._current_vram.get(tenant_id, 0.0)
            if not limits.enabled or current + vram_gb > limits.max_vram_gb:
                return False, "Tenant memory quota exceeded or disabled"
            self._current_vram[tenant_id] = current + vram_gb
            return True, "Admitted"

    async def release_memory(self, tenant_id: str, vram_gb: float):
        """Release one memory-only reservation; leave request count unchanged."""
        if not math.isfinite(vram_gb) or vram_gb < 0:
            raise ValueError("Memory amount must be finite and nonnegative")
        async with self._lock:
            self._current_vram[tenant_id] = max(
                0.0, self._current_vram.get(tenant_id, 0.0) - vram_gb)

    async def reserve_resources(self, tenant_id: str, vram_gb: float):
        """
        Reserve resources for admitted request.
        
        Must be called after admission check succeeds.
        """
        async with self._lock:
            self._current_vram[tenant_id] = self._current_vram.get(tenant_id, 0.0) + vram_gb
            self._active_requests[tenant_id] = self._active_requests.get(tenant_id, 0) + 1
            
            logger.debug(
                f"Reserved {vram_gb:.1f}GB for {tenant_id}: "
                f"total={self._current_vram[tenant_id]:.1f}GB, "
                f"active={self._active_requests[tenant_id]}"
            )
    
    async def release_resources(self, tenant_id: str, vram_gb: float):
        """
        Release resources after request completes.
        """
        async with self._lock:
            self._current_vram[tenant_id] = max(
                0.0, 
                self._current_vram.get(tenant_id, 0.0) - vram_gb
            )
            self._active_requests[tenant_id] = max(
                0,
                self._active_requests.get(tenant_id, 0) - 1
            )
            
            logger.debug(
                f"Released {vram_gb:.1f}GB for {tenant_id}: "
                f"total={self._current_vram[tenant_id]:.1f}GB, "
                f"active={self._active_requests[tenant_id]}"
            )
    
    async def get_current_usage(self, tenant_id: str) -> Dict[str, any]:
        """Get current resource usage for tenant."""
        async with self._lock:
            limits = self.get_tenant_limits(tenant_id)
            return {
                'tenant_id': tenant_id,
                'vram_used_gb': self._current_vram.get(tenant_id, 0.0),
                'vram_limit_gb': limits.max_vram_gb,
                'active_requests': self._active_requests.get(tenant_id, 0),
                'request_limit': limits.max_concurrent_requests,
                'priority': limits.priority,
            }
