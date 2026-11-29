"""The new public client survives a clean, GPU-free package install."""
from tests.test_package_public_contract import installed_package, run_isolated


def test_installed_capture_client_is_gpu_free(installed_package):
    root, installed = installed_package
    run_isolated('''
import pathlib, sys, torch
sys.path.insert(0, str(pathlib.Path(sys.argv[1]).resolve()))
def forbidden(*_args, **_kwargs):
    raise AssertionError('client import initialized CUDA')
torch.cuda._lazy_init = forbidden
import djinn
assert 'ContinuationCaptureClient' not in vars(djinn)
from djinn import ContinuationCaptureClient, ContinuationCaptureError
assert ContinuationCaptureClient.__module__ == 'djinn.core.continuation_capture_client'
assert issubclass(ContinuationCaptureError, RuntimeError)
assert not any(name == 'djinn.server' or name.startswith('djinn.server.') for name in sys.modules)
assert not torch.cuda.is_initialized()
''', installed, cwd=root)


def test_installed_worker_contains_qualified_prefix_recipes(installed_package):
    _root, installed = installed_package
    assert (installed / 'djinn/server/continuation_prefix.py').is_file()
