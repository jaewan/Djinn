"""Independent KV byte-integrity observations; no torch import until acquisition.

Ordered tensor leaves are canonicalized by dtype, shape and contiguous logical
bytes. Tuple/list wrappers, device and strides do not enter the digest. This is
an independent observer, not a claim that the runtime detects host corruption.
The reducer assumes the model KV sequence axis is the second-to-last axis.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys


PHASES = ('resident_before_park', 'host_after_park', 'resident_after_restore')
CONTROL_KINDS = ('wrong_owner', 'finite_corruption', 'stale_image')
DTYPE_BYTES = {'bool': 1, 'uint8': 1, 'int8': 1, 'int16': 2, 'uint16': 2,
               'int32': 4, 'uint32': 4, 'int64': 8, 'uint64': 8,
               'float16': 2, 'bfloat16': 2, 'float32': 4, 'float64': 8,
               'complex64': 8, 'complex128': 16}
SCOPE = 'independent KV value/boundary oracle; no runtime arbitrary-corruption detection claim'


def tree_signature(data):
    """Hash tensor/tuple/list/cache-adapter leaves, copying only one leaf at a time.

Empty tensors/containers, cycles, unsupported leaves/layouts/dtypes and meta
storage are rejected. Nonfinite values are hashed and reported as finite=False;
the KV reducer rejects them. No whole-cache CPU clone is constructed. The byte
encoding is little-endian, as used by the pinned A40 host; other host byte orders
are refused rather than silently producing a different canonical digest.
"""
    import torch
    if sys.byteorder != 'little':
        raise ValueError('canonical tensor-byte hashing requires a little-endian host')
    hasher = hashlib.sha256(b'r9s-tree-signature/1\0')
    shapes, dtypes = [], []
    total_bytes, all_finite = 0, True
    active = set()

    def leaves(node):
        if torch.is_tensor(node):
            yield node
            return
        marker = id(node)
        if marker in active:
            raise ValueError('cyclic tensor tree')
        active.add(marker)
        try:
            if isinstance(node, (tuple, list)):
                if not node:
                    raise ValueError('empty tensor-tree container')
                for child in node:
                    yield from leaves(child)
            elif callable(getattr(node, 'to_legacy_cache', None)):
                yield from leaves(node.to_legacy_cache())
            else:
                raise TypeError(f'unsupported tensor-tree leaf: {type(node).__name__}')
        finally:
            active.remove(marker)

    def consume(leaf, index):
        # This function's CPU tensor and byte view die before the next leaf is
        # copied, including for a noncontiguous CUDA source.
        if leaf.layout != torch.strided or leaf.is_quantized or leaf.device.type == 'meta':
            raise TypeError('unsupported tensor storage/layout for integrity hashing')
        dtype = str(leaf.dtype).removeprefix('torch.')
        if dtype not in DTYPE_BYTES:
            raise TypeError('unsupported dtype for canonical integrity hashing: ' + dtype)
        if leaf.numel() == 0:
            raise ValueError('empty tensor-tree leaf')
        cpu = leaf.detach().to(device='cpu', memory_format=torch.contiguous_format).contiguous()
        cpu = cpu.resolve_conj().resolve_neg()
        shape = list(cpu.shape)
        nbytes = cpu.numel() * cpu.element_size()
        metadata = {'index': index, 'dtype': dtype, 'shape': shape, 'nbytes': nbytes}
        encoded = json.dumps(metadata, sort_keys=True, separators=(',', ':')).encode('utf-8')
        hasher.update(len(encoded).to_bytes(8, 'big'))
        hasher.update(encoded)
        # Viewing the underlying bytes avoids NumPy's lack of bfloat16 support
        # and avoids making a second, whole-leaf Python bytes allocation.
        raw = memoryview(cpu.reshape(-1).view(torch.uint8).numpy())
        hasher.update(nbytes.to_bytes(8, 'big'))
        hasher.update(raw)
        return shape, dtype, nbytes, bool(torch.isfinite(cpu).all())

    for index, leaf in enumerate(leaves(data)):
        shape, dtype, nbytes, finite = consume(leaf, index)
        shapes.append(shape)
        dtypes.append(dtype)
        total_bytes += nbytes
        all_finite = all_finite and finite
    if not shapes:
        raise ValueError('tensor tree has no leaves')
    hasher.update(len(shapes).to_bytes(8, 'big'))
    return {'schema': 'r9s-tree-signature/1', 'sha256': hasher.hexdigest(),
            'nbytes': total_bytes, 'tensor_count': len(shapes), 'shapes': shapes,
            'dtypes': dtypes, 'finite': all_finite}


def _id(value):
    return type(value) is str and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}', value) is not None


def _length(value):
    return type(value) is int and value > 0


def _signature_errors(signature, cache_len):
    errors = []
    if type(signature) is not dict:
        return ['missing signature']
    if signature.get('schema') != 'r9s-tree-signature/1':
        errors.append('wrong signature schema')
    digest = signature.get('sha256')
    if type(digest) is not str or re.fullmatch('[0-9a-f]{64}', digest) is None:
        errors.append('missing/malformed content digest')
    if signature.get('finite') is not True:
        errors.append('nonfinite or unobserved tensor values')
    count, shapes, dtypes = signature.get('tensor_count'), signature.get('shapes'), signature.get('dtypes')
    if (not _length(count) or type(shapes) is not list or type(dtypes) is not list or
            len(shapes) != count or len(dtypes) != count):
        return errors + ['missing/malformed tensor descriptors']
    expected_bytes = 0
    for shape, dtype in zip(shapes, dtypes):
        if (type(shape) is not list or len(shape) < 2 or any(not _length(x) for x in shape) or
                type(dtype) is not str or dtype not in DTYPE_BYTES):
            errors.append('malformed KV shape/dtype')
            continue
        if not _length(cache_len) or shape[-2] != cache_len:
            errors.append('KV sequence shape disagrees with cache boundary')
        expected_bytes += math.prod(shape) * DTYPE_BYTES[dtype]
    if not _length(signature.get('nbytes')) or signature['nbytes'] != expected_bytes:
        errors.append('signature byte count disagrees with shape/dtype')
    return errors


def _layout(signature):
    return tuple(signature.get(k) for k in ('nbytes', 'tensor_count', 'shapes', 'dtypes'))


def _control_check(control):
    kind, sid = control.get('kind'), control.get('id')
    expected, observed = control.get('expected'), control.get('observed')
    errors = []
    if not _id(sid) or type(expected) is not dict or type(observed) is not dict:
        return {'kind': kind, 'rejected_by_independent_oracle': False, 'errors': ['malformed control records']}
    if expected.get('owner_id') != sid or observed.get('owner_id') != sid:
        errors.append('control snapshots must belong to the actual target owner')
    old, new = expected.get('signature'), observed.get('signature')
    old_len, new_len = expected.get('cache_len'), observed.get('cache_len')
    errors += ['expected: ' + e for e in _signature_errors(old, old_len)]
    errors += ['observed: ' + e for e in _signature_errors(new, new_len)]
    if errors:
        return {'kind': kind, 'id': sid, 'rejected_by_independent_oracle': False, 'errors': errors}
    changed = old['sha256'] != new['sha256']
    if kind in ('wrong_owner', 'finite_corruption'):
        if old_len != new_len or _layout(old) != _layout(new):
            errors.append('control must preserve finite shape/dtype/byte count and boundary')
        if not changed:
            errors.append('control did not change actual content')
        if kind == 'wrong_owner' and (not _id(control.get('injected_source_id')) or control['injected_source_id'] == sid):
            errors.append('wrong-owner control requires a distinct injected source ID')
        if kind == 'wrong_owner':
            source = control.get('source_signature')
            errors += ['injected source: ' + e for e in _signature_errors(source, old_len)]
            if new != source:
                errors.append('observed replacement does not equal the actual injected source signature')
    elif kind == 'stale_image':
        if not new_len < old_len or not changed:
            errors.append('stale control requires an actual shorter boundary and changed content')
        if old['tensor_count'] != new['tensor_count'] or old['dtypes'] != new['dtypes']:
            errors.append('stale image changed the layer/dtype layout')
        elif any(len(a) != len(b) or a[:-2] + a[-1:] != b[:-2] + b[-1:]
                 for a, b in zip(old['shapes'], new['shapes'])):
            errors.append('stale image changed dimensions other than sequence length')
        older = control.get('older_image')
        if type(older) is not dict:
            errors.append('missing actual older-image snapshot')
        else:
            errors += ['older image: ' + e for e in _signature_errors(older.get('signature'), older.get('cache_len'))]
            if older.get('owner_id') != sid or older.get('cache_len') != new_len or older.get('signature') != new:
                errors.append('observed stale replacement does not equal the actual older-image snapshot')
    else:
        errors.append('unknown control kind')
    return {'kind': kind, 'id': sid, 'rejected_by_independent_oracle': not errors,
            'content_changed': changed, 'expected_cache_len': old_len, 'observed_cache_len': new_len,
            'errors': errors}


def reduce_integrity(report):
    """Recompute all positive comparisons and three real negative-control checks.

    Schema: expected=[{id,cache_len}],
    records=[{id,owner_id,phase,placement,cache_len,signature}],
    controls=[{kind,id,expected:{owner_id,cache_len,signature},observed:{...},
    injected_source_id:...,source_signature:...,older_image:{...}}]. Source fields
    are mandatory for wrong_owner; older_image is mandatory for stale_image.
    Wrong-owner/finite-corruption must change actual finite bytes while preserving
    layout and boundary; owner labels alone never qualify a fault. Stale images
    must be shorter with changed content. Cleanup is the public acquisition
    reducer's separate obligation. Producer verdict flags are ignored. Captured
    observations must still be bound to the real acquisition.
    """
    checks, errors = {}, []
    if type(report) is not dict:
        report = {}
    checks['schema'] = report.get('schema') == 'r9s-kv-integrity/1'
    expected = report.get('expected')
    valid_expected = (type(expected) is list and bool(expected) and all(type(r) is dict and
        _id(r.get('id')) and _length(r.get('cache_len')) for r in expected))
    if valid_expected:
        valid_expected = len({r['id'] for r in expected}) == len(expected)
    checks['expected_sessions_valid'] = valid_expected
    expected = expected if valid_expected else []
    wanted = {(r['id'], phase): r['cache_len'] for r in expected for phase in PHASES}
    raw = report.get('records')
    records = raw if type(raw) is list else []
    keyed, malformed = {}, False
    for row in records:
        if type(row) is not dict or not _id(row.get('id')) or type(row.get('phase')) is not str:
            malformed = True
            continue
        keyed.setdefault((row['id'], row['phase']), []).append(row)
    checks['complete_unique_records'] = (valid_expected and type(raw) is list and not malformed and
        set(keyed) == set(wanted) and len(records) == len(wanted) and all(len(v) == 1 for v in keyed.values()))
    signatures = {}
    for key, length in wanted.items():
        found = keyed.get(key, [])
        row = found[0] if len(found) == 1 else {}
        problems = _signature_errors(row.get('signature'), length)
        if row.get('owner_id') != key[0]:
            problems.append('observed owner does not match the record/session ID')
        placement = 'host' if key[1] == 'host_after_park' else 'device'
        if row.get('placement') != placement:
            problems.append('observed placement does not match the required phase')
        if type(row.get('cache_len')) is not int or row.get('cache_len') != length:
            problems.append('observed boundary differs from offered boundary')
        if problems:
            errors.append({'id': key[0], 'phase': key[1], 'errors': problems})
        else:
            signatures[key] = row['signature']
    checks['records_well_formed_and_finite'] = valid_expected and not errors
    equal = {}
    for row in expected:
        observations = [signatures.get((row['id'], phase)) for phase in PHASES]
        equal[row['id']] = (all(s is not None for s in observations) and
            all(s['sha256'] == observations[0]['sha256'] and _layout(s) == _layout(observations[0])
                for s in observations[1:]))
    checks['resident_host_restore_equal'] = valid_expected and all(equal.values())
    raw_controls = report.get('controls')
    controls = raw_controls if type(raw_controls) is list else []
    checks['complete_unique_controls'] = (type(raw_controls) is list and len(controls) == len(CONTROL_KINDS) and
        all(type(c) is dict and type(c.get('kind')) is str for c in controls) and
        sorted(c['kind'] for c in controls) == sorted(CONTROL_KINDS))
    decisions = []
    for kind in CONTROL_KINDS:
        found = [c for c in controls if type(c) is dict and c.get('kind') == kind]
        decision = _control_check(found[0]) if len(found) == 1 else {
            'kind': kind, 'rejected_by_independent_oracle': False, 'errors': ['missing or duplicate control']}
        decisions.append(decision)
        checks[kind + '_detected'] = decision['rejected_by_independent_oracle']
    return {'schema': 'r9s-kv-integrity-reduction/1', 'checks': checks, 'qualified': all(checks.values()),
            'session_equality': equal, 'record_errors': errors, 'controls': decisions,
            'runtime_arbitrary_corruption_detection_claimed': False,
            'public_cleanup_checked_here': False, 'scope': SCOPE}
