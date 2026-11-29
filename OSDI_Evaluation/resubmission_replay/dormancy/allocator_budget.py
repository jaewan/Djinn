"""Compatibility imports for diagnostics now included in the worker package."""

from djinn.server.allocator_budget import AllocatorBudget, install_from_environment

__all__ = ['AllocatorBudget', 'install_from_environment']
