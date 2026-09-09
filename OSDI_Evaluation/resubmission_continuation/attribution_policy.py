"""Process-local Accelerate policy variations; never edit installed packages."""
from contextlib import contextmanager
import torch
import accelerate.hooks as hooks
import accelerate.utils.modeling as modeling


def leaf_hooks(hook):
    if hasattr(hook, 'hooks'):
        for child in hook.hooks: yield from leaf_hooks(child)
    else: yield hook


def pin_offload_weights(model, *, pin=None):
    pin = (lambda value: value.pin_memory()) if pin is None else pin
    memo, storage_views, seen, records = {}, {}, set(), []
    for module_name, module in model.named_modules():
        attached = getattr(module, '_hf_hook', None)
        if attached is None: continue
        for hook in leaf_hooks(attached):
            if not getattr(hook, 'offload', False) or id(hook) in seen: continue
            seen.add(id(hook))
            weights = hook.weights_map
            if weights is None: raise ValueError('offloaded hook has no host mapping')
            replacement = {}
            for name, _ in hooks.named_module_tensors(module, include_buffers=hook.offload_buffers,
                                                     recurse=hook.place_submodules, remove_non_persistent=True):
                value = weights[name]
                if not torch.is_tensor(value) or value.device.type != 'cpu' or not value.is_contiguous():
                    raise ValueError('only contiguous CPU offload weights are qualified')
                storage = value.untyped_storage().data_ptr()
                view = (value.data_ptr(), tuple(value.shape), tuple(value.stride()), value.dtype)
                if storage in storage_views and storage_views[storage] != view:
                    raise ValueError('overlapping/different offload views require a separate alias policy')
                storage_views[storage] = view
                if view not in memo: memo[view] = pin(value)
                result = memo[view]
                if result.shape != value.shape or result.dtype != value.dtype or not torch.equal(result, value):
                    raise ValueError('pinning changed weight values or geometry')
                replacement[name] = result
                tied = getattr(hook, 'tied_params_map', None)
                if tied is not None and value.data_ptr() in tied:
                    tied[result.data_ptr()] = tied[value.data_ptr()]
                records.append({'module': module_name, 'name': name,
                    'bytes': result.numel() * result.element_size(), 'pinned': result.is_pinned()})
            hook.weights_map = replacement
    return {'tensors': records, 'unique_tensors': len(memo),
            'unique_bytes': sum(v.numel() * v.element_size() for v in memo.values())}


@contextmanager
def materialization_policy(*, clear_cache, observe=False, names=None):
    """Uniform argument shim; additional observation is untimed qualification only."""
    original_set = hooks.set_module_tensor_to_device
    original_to = torch.Tensor.to
    original_clear = modeling.clear_device_cache
    rows = {'copies': [], 'cache_clear_calls': 0, 'materializations': 0}
    active = []
    def selected_set(module, name, device, *args, **kwargs):
        kwargs['clear_cache'] = clear_cache
        if observe:
            rows['materializations'] += 1
            active.append({'module': (names or {}).get(id(module), '<unknown>'), 'name': name})
        try: return original_set(module, name, device, *args, **kwargs)
        finally:
            if observe: active.pop()
    def observed_to(value, *args, **kwargs):
        result = original_to(value, *args, **kwargs)
        if active and value.device.type == 'cpu' and result.device.type == 'cuda':
            rows['copies'].append({**active[-1], 'bytes': result.numel() * result.element_size(),
                                   'source_pinned': value.is_pinned()})
        return result
    def observed_clear(*args, **kwargs):
        rows['cache_clear_calls'] += 1
        return original_clear(*args, **kwargs)
    hooks.set_module_tensor_to_device = selected_set
    if observe:
        torch.Tensor.to = observed_to; modeling.clear_device_cache = observed_clear
    try: yield rows
    finally:
        hooks.set_module_tensor_to_device = original_set
        torch.Tensor.to = original_to; modeling.clear_device_cache = original_clear
