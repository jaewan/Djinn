"""Alias permission from architecture Parameter identity and checkpoint bytes."""


def model_semantics(model):
    """Use Parameter object identity, never the shared null address of meta tensors."""
    groups = {}
    parameters = dict(model.named_parameters(remove_duplicate=False))
    for name, parameter in parameters.items():
        groups.setdefault(id(parameter), []).append(name)
    return dict(schema='capacity-alias-semantics/1',
                parameter_groups=sorted(sorted(names) for names in groups.values() if len(names) > 1),
                parameter_geometry={name: dict(shape=list(p.shape), dtype=str(p.dtype),
                                               bytes=p.numel() * p.element_size())
                                    for name, p in parameters.items()})


def derive_semantics(snapshot):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    config = AutoConfig.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    with torch.device('meta'):
        model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.float16,
                                               trust_remote_code=False)
    # from_config must establish tying itself. A configuration flag alone is
    # not evidence that the concrete named adapter exposes the same Parameter.
    return model_semantics(model)


def qualify(semantics, checkpoint):
    """Explain omitted tied names and authorize only exact byte-equal groups.

    At least one checkpoint tensor must exist in each permitted group. When
    multiple members are serialized, every member must agree. A missing member
    is derived from actual architecture tying, not from name conventions.
    """
    expected = {name: dict(row) for name, row in checkpoint.items()}
    allowed, derived = [], {}
    geometry = semantics['parameter_geometry']
    for group in semantics['parameter_groups']:
        present = [name for name in group if name in checkpoint]
        if not present:
            raise ValueError('ALIAS_CHECKPOINT_SOURCE_MISSING')
        source = present[0]
        reference = checkpoint[source]
        if (any(checkpoint[name] != reference for name in present)
                or any(any(geometry[name].get(k) != reference[k] for k in ('shape', 'dtype', 'bytes'))
                       for name in group)):
            raise ValueError('ALIAS_CHECKPOINT_SEMANTICS_MISMATCH')
        for name in group:
            if name not in expected:
                expected[name] = dict(reference)
                derived[name] = source
        allowed.append(list(group))
    missing = set(geometry) - set(expected)
    if missing:
        raise ValueError('ALIAS_UNEXPLAINED_RUNTIME_PARAMETER: ' + ','.join(sorted(missing)))
    return dict(schema='capacity-alias-permission/1', groups=allowed,
                checkpoint_derived_names=derived, semantics=semantics), expected


def spans_allowed(spans, groups):
    """Each (name, start, end) overlap must be one exact authorized alias."""
    memberships = {name: index for index, group in enumerate(groups) for name in group}
    spans = sorted(spans, key=lambda item: (item[1], item[2], item[0]))
    for i, (name, lo, hi) in enumerate(spans):
        for other, start, end in spans[i + 1:]:
            if start >= hi:
                break
            if not (lo == start and hi == end and name != other
                    and name in memberships and memberships[name] == memberships.get(other)):
                return False
    return True
