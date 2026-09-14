"""Registration-time backing observations, independent of flattening views.

Linux VMAs identify a mapping, not its resident/dirty/COW pages or checkpoint
identity. Storage extents are virtual allocations, not measured physical RAM.
No observation here certifies reclaimability or pinning of mapped pages.
"""
from pathlib import Path


def read_process_mappings():
    try:
        mappings = []
        for line in Path('/proc/self/maps').read_text().splitlines():
            fields = line.split(maxsplit=5)
            lo, hi = (int(v, 16) for v in fields[0].split('-'))
            mappings.append(dict(start=lo, end=hi, permissions=fields[1],
                                 offset=int(fields[2], 16), device=fields[3],
                                 inode=int(fields[4]), path=fields[5] if len(fields) > 5 else ''))
        return mappings
    except (OSError, ValueError, IndexError):
        return []


def storage_backing(tensor, mappings):
    """Classify the entire contiguous tensor span; absence is unknown."""
    start = tensor.data_ptr()
    end = start + tensor.numel() * tensor.element_size()
    record = dict(kind='unknown', mapping=None)
    for mapping in mappings:
        if mapping['start'] <= start < end <= mapping['end']:
            path = mapping['path']
            if mapping['inode'] and path.startswith('/') and not path.startswith(('/dev/', '/memfd:')):
                kind = 'file_mapping'
            elif not mapping['inode'] and (not path or path == '[heap]' or path.startswith('[anon:')):
                kind = 'anonymous'
            elif path.startswith(('/dev/shm/', '/memfd:', '[anon_shmem:')):
                kind = 'shared_mapping'
            else:
                kind = 'unknown'
            record = dict(kind=kind, mapping=dict(
                path=path, device=mapping['device'], inode=mapping['inode'],
                permissions=mapping['permissions'],
                tensor_file_offset=mapping['offset'] + start - mapping['start']))
            break
    return record


def _union_bytes(extents):
    end = total = 0
    for lo, hi in sorted(extents):
        total += max(0, hi - max(lo, end))
        end = max(end, hi)
    return total


def describe_host_sources(sources, normalization, *, additional_copy_bytes=0):
    """Observe retained tensors while their actual storage owners are alive.

    ``sources`` includes only retained backing, not discarded input views.
    Normalization records describe copies performed before retention. Categories
    partition logical retained bytes; copy counters are overlapping work and
    must not be added to the retained-storage total as separate commitments.
    """
    mappings = read_process_mappings()
    records = {}
    storage_extents = []
    tensor_extents = []
    totals = {kind: 0 for kind in ('anonymous', 'file_mapping', 'shared_mapping', 'unknown')}
    for name, tensor in sources.items():
        nbytes = tensor.numel() * tensor.element_size()
        record = storage_backing(tensor, mappings)
        record.update(bytes=nbytes, storage_offset_bytes=tensor.storage_offset() * tensor.element_size())
        records[name] = record
        totals[record['kind']] += nbytes
        storage = tensor.untyped_storage()
        storage_extents.append((storage.data_ptr(), storage.data_ptr() + storage.nbytes()))
        tensor_extents.append((tensor.data_ptr(), tensor.data_ptr() + nbytes))
    logical = sum(totals.values())
    return dict(
        schema='ring-host-source-provenance/1', observation='registration /proc/self/maps',
        retained_logical_bytes=logical,
        retained_bytes_by_backing=totals,
        unique_storage_extent_bytes=_union_bytes(storage_extents),
        unique_tensor_span_bytes=_union_bytes(tensor_extents),
        aliased_logical_bytes=logical - _union_bytes(tensor_extents),
        physical_resident_bytes=None, reclaimable_bytes=None,
        checkpoint_identity_verified=False,
        device_to_host_copy_bytes=sum(r['device_to_host_copy_bytes'] for r in normalization.values()),
        flatten_copy_bytes=sum(r['flatten_copy_bytes'] for r in normalization.values()),
        flatten_view_bytes=sum(r['flatten_view_bytes'] for r in normalization.values()),
        additional_backing_copy_bytes=additional_copy_bytes,
        sources=records, normalization=normalization,
    )
