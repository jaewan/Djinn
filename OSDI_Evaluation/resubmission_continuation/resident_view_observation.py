"""Qualification-only physical views; not producer byte-accounting counters.

Allocation and module binding are distinct: historically two resident names of
one tied Parameter have two allocations but only one current module binding.
Offsets are relative to the ring view, which may itself slice a larger arena.
No device synchronization, tensor copies, or data values are read here.
"""


def resident_views(model, buffer, registration):
    named = dict(model.named_parameters(remove_duplicate=False))
    named.update(dict(model.named_buffers(remove_duplicate=False)))
    base = buffer.data_ptr()
    storage = buffer.untyped_storage()._cdata
    rows = []
    for name, allocation in registration.layer_allocations.items():
        if not allocation.is_resident:
            continue
        parameter = named[name]  # Missing bindings must fail qualification.
        view = buffer[allocation.offset:allocation.offset + allocation.size_bytes]
        view = view.view(allocation.dtype).view(allocation.shape)
        rows.append({
            'name': name, 'offset_bytes': view.data_ptr() - base,
            'allocation_storage_is_ring': view.untyped_storage()._cdata == storage,
            'bytes': view.numel() * view.element_size(),
            'shape': list(view.shape), 'stride': list(view.stride()),
            'dtype': str(view.dtype), 'contiguous': view.is_contiguous(),
            'binding_offset_bytes': parameter.data_ptr() - base,
            'binding_storage_is_ring': parameter.untyped_storage()._cdata == storage,
            'binding_shape': list(parameter.shape),
            'binding_stride': list(parameter.stride()),
            'binding_dtype': str(parameter.dtype),
            'binding_bytes': parameter.numel() * parameter.element_size(),
        })
    return rows
