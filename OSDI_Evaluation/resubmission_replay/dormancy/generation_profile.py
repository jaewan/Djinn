"""Compatibility imports for diagnostics now included in the worker package."""

from djinn.server.generation_profile import GenerationProfile, install, timeline_wrap

__all__ = ['GenerationProfile', 'install', 'timeline_wrap']
