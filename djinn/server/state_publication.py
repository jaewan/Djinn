"""Internal completion/identity contract shared by KV and retained activations.

This is not a wire credential or a memory manager. Existing managers retain and
charge storage. A producer supplies its already-joined event; readers only query
it, never synchronize under metadata locks. Unknown trees/backing fail closed.
"""
from dataclasses import dataclass
from typing import Any

import torch


class StatePublicationConflict(RuntimeError):
    pass


def _device(device):
    device = torch.device(device)
    if device.type == 'cuda' and device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    return device


def state_tensors(value):
    """Bounded known representations; never introspect arbitrary objects."""
    if torch.is_tensor(value):
        if type(value) is not torch.Tensor or value.layout != torch.strided:
            raise TypeError('unsupported state tensor subclass/layout')
        yield value
    elif value is None:
        return
    elif type(value) in (tuple, list):
        for item in value:
            yield from state_tensors(item)
    elif type(value) is dict:
        if any(type(key) not in (str, int) for key in value):
            raise TypeError('unsupported state key')
        for item in value.values():
            yield from state_tensors(item)
    else:
        from .split_kv_state import SplitKV
        if type(value) is SplitKV:
            yield from state_tensors((value.base, value.tail))
            return
        from transformers.cache_utils import DynamicCache
        if type(value) is not DynamicCache:
            raise TypeError('unsupported state representation')
        if len(value.key_cache) != len(value.value_cache):
            raise ValueError('incomplete DynamicCache')
        yield from state_tensors((value.key_cache, value.value_cache))


def _signature(value):
    result = []
    for tensor in state_tensors(value):
        try:
            version = tensor._version
        except RuntimeError:
            # Inference tensors do not provide mutation counters; the producer
            # still owes exclusive ownership through publication.
            version = None
        storage = tensor.untyped_storage()
        result.append((id(tensor), str(tensor.device), storage.data_ptr(),
                       storage.nbytes(), tuple(tensor.shape), tuple(tensor.stride()),
                       tensor.storage_offset(), tensor.dtype, version))
    if not result:
        raise ValueError('state publication requires materialized tensors')
    def structure(item):
        if torch.is_tensor(item):
            return 'tensor'
        if item is None:
            return None
        if type(item) in (tuple, list):
            return (type(item).__name__, tuple(structure(child) for child in item))
        if type(item) is dict:
            return ('dict', tuple((key, structure(child)) for key, child in item.items()))
        from .split_kv_state import SplitKV
        if type(item) is SplitKV:
            return ('SplitKV', id(item.opening), structure(item.base), structure(item.tail))
        # state_tensors already admitted only exact DynamicCache here.
        return ('DynamicCache', item._seen_tokens,
                structure(item.key_cache), structure(item.value_cache))
    return structure(value), tuple(result)


def state_overlaps_vmu(value, vmu):
    """True: proved alias; False: excluded; None: unsupported/incomplete inventory.

    A same-device ``.to`` is not an alias repair. Producers must refuse a
    positive result even if they otherwise select the guarded transfer path.
    """
    try:
        tensors = tuple(state_tensors(value))
        if not tensors or vmu is None:
            return None
        spans, complete = [], True
        for name in ('text_segment', 'data_segment', 'stack_segment'):
            segment = getattr(vmu, name, None)
            if segment is None:
                complete = False
                continue
            buffer = getattr(segment, 'buffer', None)
            if buffer is not None:
                if not torch.is_tensor(buffer):
                    complete = False
                    continue
                storage = buffer.untyped_storage()
                spans.append((buffer.device, storage.data_ptr(), storage.nbytes()))
        for tensor in tensors:
            storage = tensor.untyped_storage()
            begin, end = storage.data_ptr(), storage.data_ptr() + storage.nbytes()
            if any(tensor.device == dev and begin < base + size and base < end
                   for dev, base, size in spans):
                return True
        return False if complete else None
    except (TypeError, ValueError, RuntimeError, AttributeError):
        return None


def independently_owned_state(value, device, vmu=None, overlap=Ellipsis):
    """Reject all known VMU segment aliases without touching tensor contents.

    CUDA requires a VMU inventory. CPU snapshots created by a store are owned
    by that store. This predicate cannot establish absence of arbitrary external
    aliases; the audited producer remains responsible for exclusive mutation.
    """
    device = _device(device)
    try:
        tensors = tuple(state_tensors(value))
        if not tensors or any(t.device != device for t in tensors):
            return False
        if device.type == 'cuda' and vmu is None:
            return False
        if vmu is not None:
            # A caller that has just computed the overlap for the same value
            # and inventory may pass it instead of rescanning.
            if overlap is Ellipsis:
                overlap = state_overlaps_vmu(value, vmu)
            if overlap is True or (device.type == 'cuda' and overlap is None):
                return False
        return True
    except (TypeError, ValueError, RuntimeError, AttributeError):
        return False


@dataclass(frozen=True, eq=False)
class StateIdentity:
    manager: Any
    session_id: str
    instance: Any
    version: int
    lease: Any = None
    epoch: Any = None
    kind: str = 'kv'

    def validate(self, manager, session_id, instance, version, lease=None, epoch=None):
        if (self.manager is not manager or self.session_id != session_id
                or self.instance is not instance or self.version != version
                or self.lease is not lease or self.epoch != epoch):
            raise StatePublicationConflict('state identity/version changed before publication')


class StateCompletion:
    """A queried terminal producer event, or synchronous CPU completion."""
    def __init__(self, device, event=None):
        self.device = _device(device)
        self._event = event
        if self.device.type == 'cuda':
            if not isinstance(event, torch.cuda.Event):
                raise TypeError('CUDA completion requires a recorded torch CUDA event')
            if not event.cuda_event or event.device is None or _device(event.device) != self.device:
                raise ValueError('completion event belongs to a different/unrecorded device')
        elif self.device.type != 'cpu' or event is not None:
            raise ValueError('completion must describe synchronous CPU or recorded CUDA work')
        self.check()

    @classmethod
    def cpu(cls):
        return cls('cpu')

    @classmethod
    def from_event(cls, event, device):
        if torch.device(device).type != 'cuda':
            raise TypeError('CUDA completion requires a recorded torch CUDA event')
        return cls(device, event)

    def check(self):
        if self._event is not None and not self._event.query():
            raise StatePublicationConflict('state producer has not completed')


@dataclass(frozen=True, eq=False)
class CompletedState:
    identity: StateIdentity
    payload: Any
    owner: Any
    completion: StateCompletion
    signature: tuple

    @classmethod
    def capture(cls, identity, payload, *, owner, completion, vmu=None,
                store_owned=False):
        completion.check()
        # A store-owned clone is admitted by that store's existing placement
        # path. General execution outputs must exclude every VMU segment.
        if store_owned:
            valid = all(t.device == completion.device for t in state_tensors(payload))
        else:
            valid = independently_owned_state(payload, completion.device, vmu)
        if owner is None or not valid:
            raise StatePublicationConflict('state backing is not independently owned on target device')
        return cls(identity, payload, owner, completion, _signature(payload))

    def validate(self, identity, payload, device):
        self.identity.validate(identity.manager, identity.session_id, identity.instance,
                               identity.version, identity.lease, identity.epoch)
        if (self.identity.kind != identity.kind or self.payload is not payload
                or self.completion.device != _device(device)):
            raise StatePublicationConflict('completion receipt does not cover this payload/device')
        self.completion.check()
        if _signature(payload) != self.signature:
            raise StatePublicationConflict('state changed after producer completion')
