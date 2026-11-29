"""Measurements for the native and served CPU-visible generation endpoint."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time


def process_identity(destination):
    """Capture actually imported module paths, cwd, interpreter and command."""
    roots = {'djinn', 'OSDI_Evaluation', 'torch', 'transformers', 'accelerate',
             'safetensors', 'measurement_protocol'}
    paths = {name: str(Path(module.__file__).resolve())
             for name, module in tuple(sys.modules.items())
             if name.split('.')[0] in roots and getattr(module, '__file__', None)}
    argv = list(sys.orig_argv)
    if '-c' in argv:
        index = argv.index('-c') + 1
        argv[index] = {'source_sha256': hashlib.sha256(argv[index].encode()).hexdigest()}
    payload = dict(pid=os.getpid(), argv=argv, executable=sys.executable,
                   cwd=os.getcwd(), modules=paths)
    Path(destination).write_text(json.dumps(payload, indent=2))


def observe_registration(manager, samples):
    register = manager.register_model

    async def timed_register(*args, **kwargs):
        start = time.monotonic_ns()
        result = await register(*args, **kwargs)
        samples.append(dict(fingerprint=result, start_ns=start, end_ns=time.monotonic_ns()))
        return result

    manager.register_model = timed_register
