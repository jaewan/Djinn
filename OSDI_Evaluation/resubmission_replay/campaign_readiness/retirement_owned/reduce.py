"""Versioned independent reader; no producer or runtime imports."""
from pathlib import Path
from unittest.mock import patch
from ..retirement import reduce as old
from ..retirement import owned_reduce
from . import protocol

MODULE = 'OSDI_Evaluation.resubmission_replay.campaign_readiness.retirement_owned.service'
_guard, _source = old.guard_check, old.source_check


def guard_check(path, capture, spec, role):
    return _guard(path, capture, spec, role, lane='retirement_owned')


def source_check(root, role):
    result = _source(root, role)
    names = {r['file'] for r in old.read(root / 'source_manifest.json')['files']}
    prefix = 'executed_source/OSDI_Evaluation/resubmission_replay/campaign_readiness/'
    required = {prefix + n for n in ('retirement_owned/protocol.py',
        'retirement_owned/service.py', 'retirement_owned/__init__.py', 'retirement/owned_capture.py')}
    old.require(required <= names, 'owned execution source missing')
    return result


def main(argv=None):
    extras = [Path(__file__), Path(protocol.__file__), Path(owned_reduce.__file__),
              Path(protocol.old.__file__), *Path(__file__).parent.glob('test_*.py')]
    with patch.object(old, 'p', protocol), patch.object(old, 'MODULE', MODULE), \
         patch.object(old, 'SCHEMA', 'r9ak-owned-retirement-reduction/2'), \
         patch.object(old, 'guard_check', guard_check), patch.object(old, 'source_check', source_check), \
         patch.object(old, 'raw_wire_loader', owned_reduce.owned_wire_loader):
        return old.main(argv, extra_sources=extras)


if __name__ == '__main__':
    raise SystemExit(main())
