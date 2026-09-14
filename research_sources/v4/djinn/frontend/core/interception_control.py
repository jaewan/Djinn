"""
Interception control with single source of truth.

This module provides thread-safe control over when Djinn should intercept operations.
"""

from enum import Enum

from ...common.async_local import AsyncLocal

class InterceptionContext(Enum):
    """What we're doing when interception is disabled."""
    NONE = "none"  # Normal operation, intercept
    CAPTURING = "capturing"  # Capturing LazyTensors into computation graph
    CONSTRUCTION = "construction"  # LazyTensor being constructed
    MATERIALIZATION = "materialization"  # Executing operations
    PROPERTY_ACCESS = "property_access"  # Accessing tensor metadata


_interception_context = AsyncLocal("interception_context")

# Bound on first use by should_intercept; see the comment there.
_IS_CAPTURING = None


def should_intercept(device=None, context_override=None):
    """
    Single source of truth for interception decisions.

    Args:
        device: Target device (if available)
        context_override: Explicit context check

    Returns:
        bool: Should we intercept this operation?
    """
    # Get current interception context
    # `.get` rather than `getattr(..., default)`: the latter raises and catches
    # an AttributeError on every miss, which is the common case, on a path that
    # runs once per tensor creation.
    current_context = _interception_context.get('context', InterceptionContext.NONE)

    # ✅ DESIGN FIX: CAPTURING context should ENABLE interception, not disable it
    # CAPTURING is used to mark that we're building a computation graph, so we MUST intercept
    if current_context == InterceptionContext.CAPTURING:
        return True
    
    # Check if we're in a disabled context (CONSTRUCTION, MATERIALIZATION, PROPERTY_ACCESS)
    # These contexts disable interception to avoid recursion
    if current_context != InterceptionContext.NONE:
        return False

    # Check capture context (fallback check). The import is lazy for a genuine
    # cycle, but is bound once rather than re-executed per call: this function
    # runs on every intercepted tensor creation.
    global _IS_CAPTURING
    is_capturing = _IS_CAPTURING
    if is_capturing is None:
        from .capture import is_capturing
        _IS_CAPTURING = is_capturing
    if is_capturing():
        return True

    # Check device
    if device is not None:
        device_str = str(device)
        if 'remote_accelerator' in device_str or 'privateuseone' in device_str:
            return True

    return False


class _DisableContext:
    """Temporarily set the interception context, restoring the previous one on exit.

    Hoisted to module scope so it is defined once, not rebuilt as a new class
    object on every ``disable_interception`` call (which is on the per-op path).
    Each instance stores its own ``_prev_context`` so nested use save/restores
    correctly.
    """
    __slots__ = ('_context', '_prev_context')

    def __init__(self, context: InterceptionContext):
        self._context = context
        self._prev_context = InterceptionContext.NONE

    def __enter__(self):
        self._prev_context = getattr(_interception_context, 'context', InterceptionContext.NONE)
        _interception_context.context = self._context

    def __exit__(self, *args):
        _interception_context.context = self._prev_context


def disable_interception(context: InterceptionContext):
    """Context manager to temporarily disable interception."""
    return _DisableContext(context)


def get_current_context():
    """Get current interception context."""
    return getattr(_interception_context, 'context', InterceptionContext.NONE)
