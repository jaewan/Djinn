"""Fully rehash a checkpoint against a prior receipt; metadata is not identity."""
import hashlib
import json
from pathlib import Path


def verify(snapshot, receipt):
    snapshot,receipt=Path(snapshot),Path(receipt)
    expected=json.loads(receipt.read_text())
    paths={p.name:p for p in snapshot.iterdir() if p.suffix in {'.json','.model','.safetensors'}}
    if set(paths)!=set(expected):raise ValueError('checkpoint file set changed')
    for name,p in sorted(paths.items(),reverse=True):
        stat=p.stat();entry=expected[name]
        if stat.st_size!=entry['bytes']:
            raise ValueError('checkpoint size changed')
        digest=hashlib.sha256()
        with p.open('rb') as f:
            for chunk in iter(lambda:f.read(8*1024*1024),b''):
                digest.update(chunk)
        if digest.hexdigest()!=entry['sha256']:
            raise ValueError('checkpoint digest mismatch')
        if p.suffix=='.safetensors':
            if not p.is_symlink() or p.resolve().name!=entry['sha256']:
                raise ValueError('unverified content-addressed weight blob')
    return expected


# Element sizes for the safetensors dtype names this roster uses. Unknown names
# are refused rather than guessed: a wrong width would silently change every
# recomputed byte total below.
_ELEMENT_BYTES = {'F64': 8, 'F32': 4, 'F16': 2, 'BF16': 2, 'I64': 8, 'I32': 4,
                  'I16': 2, 'I8': 1, 'U8': 1, 'BOOL': 1}


def inventory(snapshot):
    """Per-tensor geometry read from the checkpoint itself.

    The reader needs an expectation that does not come from the thing it is
    checking. Djinn's own registration reports how many blocks it made and how
    large it thinks they are; that is the claim, not the evidence. These shapes
    are parsed from the safetensors headers of the same content-addressed blobs
    `verify` has already rehashed, so they are bound to the verified checkpoint
    and are independent of any runtime behaviour.

    Returns {tensor_name: {dtype, shape, numel}}. Byte totals are deliberately
    NOT computed here: the bytes a registration occupies depend on the dtype it
    was registered in, which is a separate declared fact.
    """
    snapshot = Path(snapshot)
    blobs = sorted(p for p in snapshot.iterdir() if p.suffix == '.safetensors')
    if not blobs:
        raise ValueError('no safetensors blobs in checkpoint snapshot')
    found = {}
    for blob in blobs:
        with blob.open('rb') as f:
            length = int.from_bytes(f.read(8), 'little')
            if not 0 < length <= 100 * 2**20:
                raise ValueError(f'implausible safetensors header length in {blob.name}')
            header = json.loads(f.read(length).decode())
        for name, entry in header.items():
            if name == '__metadata__':
                continue
            dtype = entry['dtype']
            if dtype not in _ELEMENT_BYTES:
                raise ValueError(f'unsupported checkpoint dtype {dtype!r} for {name!r}')
            if name in found:
                raise ValueError(f'tensor {name!r} appears in more than one blob')
            shape = [int(x) for x in entry['shape']]
            numel = 1
            for dim in shape:
                numel *= dim
            found[name] = dict(dtype=dtype, shape=shape, numel=numel)
    return found
