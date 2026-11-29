"""Opt-in evaluation-only outer operation timing; no storage/lifetime behavior."""
import functools
import json
import os
from pathlib import Path
import time


def install(backend):
    directory = os.environ.get('DJINN_ACTOR_OPERATION_PROFILE_DIR')
    if not directory:
        return
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    for name in ('open','publish_shared','attach','private_clone','view','mutate','observe','park','release','close'):
        original = getattr(backend,name)
        @functools.wraps(original)
        def measured(*args, _name=name, _original=original, **kwargs):
            start=time.perf_counter_ns()
            success=False
            try:
                result=_original(*args,**kwargs)
                success=True
                return result
            finally:
                elapsed=time.perf_counter_ns()-start
                with (path/f'operations-{os.getpid()}.jsonl').open('a') as out:
                    out.write(json.dumps(dict(op=_name,elapsed_ms=elapsed/1e6,success=success,pid=os.getpid()))+'\n')
        setattr(backend,name,measured)
