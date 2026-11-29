"""A worker restores torch factories; clients keep compatibility interception."""
import importlib

import torch


def test_worker_restores_original_factories(monkeypatch):
    from djinn.frontend.core import factory_interceptor as fi
    from djinn.server.server_main import disable_worker_factory_interception
    monkeypatch.delenv('DJINN_WORKER_FACTORY_INTERCEPTION', raising=False)
    interceptor = fi.get_factory_interceptor()
    if not interceptor._wrapped:
        interceptor.wrap()
    wrapped_empty = torch.empty
    originals = dict(interceptor._original_functions)
    try:
        assert disable_worker_factory_interception() is True
        assert torch.empty is originals['empty'] and torch.empty is not wrapped_empty
        assert not interceptor._wrapped
        assert disable_worker_factory_interception() is False  # idempotent
        # Ordinary worker-side creation still works.
        assert torch.zeros(2).tolist() == [0.0, 0.0]
    finally:
        if not interceptor._wrapped:
            interceptor.wrap()


def test_opt_out_keeps_wrapper(monkeypatch):
    from djinn.frontend.core import factory_interceptor as fi
    from djinn.server.server_main import disable_worker_factory_interception
    interceptor = fi.get_factory_interceptor()
    if not interceptor._wrapped:
        interceptor.wrap()
    monkeypatch.setenv('DJINN_WORKER_FACTORY_INTERCEPTION', '1')
    assert disable_worker_factory_interception() is False and interceptor._wrapped


def test_main_calls_restore_before_allocator_budget():
    import inspect
    from djinn.server import server_main
    source = inspect.getsource(server_main.main)
    assert source.index('disable_worker_factory_interception()') < source.index(
        'DJINN_EVAL_ALLOCATOR_BUDGET_GIB')
