#!/usr/bin/env python3
"""Installed CPU-wheel client qualification; run with -I from a foreign cwd."""
import importlib.abc
import importlib.metadata
import hashlib
import json
import os
from pathlib import Path
import sys

import torch


def source_identity(directory):
    files = {str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
             for path in directory.rglob('*.py')}
    assert files, 'package source is empty'
    digest = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return files, digest


def main():
    source = Path(__file__).resolve().parents[1]
    assert not Path.cwd().resolve().is_relative_to(source), 'client gate requires a foreign cwd'
    assert sys.flags.isolated, 'client gate requires Python -I'
    assert os.environ.get('DJINN_IMPORT_MODE') == 'managed', 'select managed mode before the first import'
    assert torch.version.cuda is None, 'client qualification requires an actual CPU torch wheel'
    assert not torch.cuda.is_initialized()

    def forbidden(*args, **kwargs):
        raise AssertionError('CPU client initialized CUDA')

    class RejectServer(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if (fullname == 'djinn.server' or fullname.startswith('djinn.server.')
                    or fullname.split('.')[0] in {'transformers', 'accelerate', 'fastapi', 'uvicorn', 'pynvml'}):
                raise AssertionError('CPU client imported a server dependency: ' + fullname)

    torch.cuda._lazy_init = forbidden
    factories = {name: getattr(torch, name) for name in
                 ('tensor', 'zeros', 'ones', 'empty', 'arange', 'randn', 'rand', 'full', 'as_tensor', 'from_numpy')}
    module_to = torch.nn.Module.to
    sys.meta_path.insert(0, RejectServer())
    import djinn
    from djinn import RemoteTensorPlan, RemoteTensorSession
    assert not Path(djinn.__file__).resolve().is_relative_to(source), 'client gate imported source/editable package'
    expected_files, expected_hash = source_identity(source / 'djinn')
    actual_files, actual_hash = source_identity(Path(djinn.__file__).resolve().parent)
    assert actual_files == expected_files, 'installed package does not match current source Python files'
    assert actual_hash == expected_hash
    assert RemoteTensorPlan.__module__.startswith('djinn.frontend.')
    assert RemoteTensorSession.__module__.startswith('djinn.frontend.')
    assert all(getattr(torch, name) is factory for name, factory in factories.items())
    assert torch.nn.Module.to is module_to
    assert not any(name == 'djinn.server' or name.startswith('djinn.server.') for name in sys.modules)
    assert not torch.cuda.is_initialized()
    assert torch.equal(torch.arange(4) + 1, torch.tensor([1, 2, 3, 4]))
    print(json.dumps(dict(package=str(Path(djinn.__file__).resolve()),
                          version=importlib.metadata.version('djinn-gpu'), torch=torch.__version__,
                          source_sha256=actual_hash, source_files=len(actual_files),
                          cuda_initialized=False, server_imports=0, torch_factories_unchanged=True)))


if __name__ == '__main__':
    main()
