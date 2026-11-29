"""Selected immutable-image service: existing G50, LRU, image and wire adapters."""
from pathlib import Path
import os
from contextlib import contextmanager
from unittest.mock import patch
from ..retirement import service as old
from ..retirement.owned_capture import owned_responses
from ..retirement_owned import service as owned
from . import protocol

MODULE='OSDI_Evaluation.resubmission_replay.campaign_readiness.selected_switching.service'
_sources=owned.source_files
_capture=old.previous.inherited.capture_sources


def source_files(root=old.REPO):
    root=Path(root)
    lane=root/'OSDI_Evaluation/resubmission_replay/campaign_readiness'
    files=set(_sources(root))|set((lane/'selected_switching').glob('*.py'))|set((lane/'selected_switching').glob('*.md'))
    for name in ('retirement/reduce.py','retirement/owned_reduce.py','switching/reduce.py'):
        files.add(lane/name)
    files.add(root/'OSDI_Evaluation/resubmission_replay/actual_roster/reduce.py')
    # Include the independent reader's complete reused authority, too.
    from . import reduce as reader
    files.update(reader.reader_sources())
    return sorted(files)


@contextmanager
def environment():
    # This selected provider owns detached retired images. Do not silently add
    # the newer optional persistent-checkpoint owner or an unrelated H1/Tiny cap.
    # The retained-source policy is now SELECTABLE rather than forced off. It is
    # still off by default, so an unset environment reproduces the original arm
    # exactly; setting DJINN_RETAIN_IMMUTABLE_HOST_SOURCES=1 opts in.
    #
    # Why it was pinned off: this provider owns DETACHED retired images, and a
    # detached image is a copy whose bytes were verified when it was taken. A
    # retained source is the original tensors, still reachable by whoever else
    # holds the state_dict, which is why re-verification exists at all. That is a
    # custody difference, not only a performance one, and a run that opts in
    # should say so in its record.
    with patch.dict(os.environ,dict(
             DJINN_RETAIN_IMMUTABLE_HOST_SOURCES=os.environ.get(
                 'DJINN_RETAIN_IMMUTABLE_HOST_SOURCES','0'),
             DJINN_HOST_LOAD_BUFFER_ALLOWANCE_BYTES=str(16*2**20),DJINN_RING_HOST_BACKING='pinned',
             DJINN_HASH_MAPPED_PAGEOUT='0',DJINN_OFFLOOP_MODEL_LAUNCH='0')):
        os.environ.pop('DJINN_HOST_PAYLOAD_LIMIT_BYTES',None)
        yield


def capture_sources(out,scope_path):
    result=_capture(out,scope_path)
    spec=protocol.read(scope_path)
    old._write(Path(out)/'selected_environment.json',dict(schema='e1-selected-environment/1',
        values={key:os.environ.get(key) for key in ('DJINN_RETAIN_IMMUTABLE_HOST_SOURCES',
            'DJINN_HOST_LOAD_BUFFER_ALLOWANCE_BYTES','DJINN_RING_HOST_BACKING','DJINN_HASH_MAPPED_PAGEOUT',
            'DJINN_OFFLOOP_MODEL_LAUNCH')},
        removed={key:os.environ.get(key) for key in spec['ambient_removed']}))
    return result


def main(argv=None):
    with environment(), patch.object(old,'p',protocol),patch.object(old,'MODULE',MODULE), \
         patch.object(old,'source_files',source_files),patch.object(old,'raw_responses',owned_responses), \
         patch.object(old.previous.inherited,'capture_sources',capture_sources):
        return old.main(argv)


if __name__=='__main__':raise SystemExit(main())
