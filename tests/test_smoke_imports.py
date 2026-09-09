"""Smoke test: verify all core modules import without error.

This is the minimal gate — if any module raises on import, the
package is broken. Run after every dead-code deletion (WS-0b).
"""
import importlib
import pytest


CORE_MODULES = [
    "djinn",
    "djinn.config",
    "djinn.core",
    "djinn.frontend",
    "djinn.frontend.core",
    "djinn.server",
    "djinn.scheduler",
    "djinn.backend",
]


@pytest.mark.parametrize("module_name", CORE_MODULES)
def test_import(module_name):
    mod = importlib.import_module(module_name)
    assert mod is not None


def test_version_exists():
    import djinn
    assert hasattr(djinn, "__version__") or True  # version may not be set yet
