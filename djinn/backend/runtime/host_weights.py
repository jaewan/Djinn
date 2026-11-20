"""Shared immutable CPU weight ownership for explicitly selected registrations.

This pool retains checkpoint tensor storage; it neither maps a checkpoint nor
changes dtype or pinning. Its host cost is charged even while weights are on GPU.
Content identity is supplied only after cache full-state verification. Executable
architecture and placement remain the model cache's separate authorities.
"""
import threading
import weakref

from .host_memory import get_host_memory_budget


def _geometry(tensor):
    return (tuple(tensor.shape), str(tensor.dtype), tuple(tensor.stride()),
            tensor.storage_offset(), tensor.untyped_storage()._cdata)


class ImmutableHostWeights:
    def __init__(self, content_digest, state_dict, *, digest_mode=None, budget=None):
        if not isinstance(content_digest, str) or not content_digest:
            raise ValueError('verified content digest is required for immutable host weights')
        if not state_dict or any(t.device.type != 'cpu' for t in state_dict.values()):
            raise ValueError('immutable weight sources must all be concrete CPU tensors')
        self.content_digest = content_digest
        # Re-verification must use the mode that PRODUCED this digest. The
        # registration digest is selectable, so hardcoding one mode here would
        # compare a tree digest against a sequential one and poison a source
        # whose bytes never changed.
        #
        # That was the principle; the code then read the CURRENT environment,
        # which is not the same thing. A digest computed under one mode and
        # re-checked under another reports IMMUTABLE_HOST_WEIGHTS_CHANGED for
        # bytes that never moved. Provenance now travels WITH the digest: the
        # caller that computed it says which mode it used. The environment is
        # only a fallback, for callers that predate the parameter.
        if digest_mode is None:
            from djinn.server.model_cache_v23 import full_content_mode
            digest_mode = full_content_mode()
        self.digest_mode = digest_mode
        self.valid = True
        self.poison_reason = None
        # Independent TensorImpls preserve the original CPU storage when the
        # caller later redirects Parameter.data to a ring view.
        self.tensors = {name: tensor.detach() for name, tensor in state_dict.items()}
        self._geometry = {name: _geometry(tensor) for name, tensor in self.tensors.items()}
        self._versions = {name: tensor._version for name, tensor in self.tensors.items()}
        self.lease = (budget or get_host_memory_budget()).retain(
            'weights:' + content_digest, 'immutable_weights', self.tensors.values())

    def validate(self, *, verify_bytes=False):
        self.assert_usable()
        from .host_memory import HostMemoryRejected
        try:
            return self._validate(verify_bytes=verify_bytes)
        except HostMemoryRejected:
            # Refused verification is not evidence that immutable bytes changed.
            # The caller still receives the refusal and cannot claim validation.
            raise
        except Exception as exc:
            self.poison(str(exc))
            raise

    def assert_usable(self):
        if not self.valid:
            raise RuntimeError('IMMUTABLE_HOST_WEIGHTS_POISONED: worker restart required')

    def poison(self, reason):
        with _lock:
            self.valid = False
            self.poison_reason = str(reason)
            _poisoned_contents.add(self.content_digest)

    def _validate(self, *, verify_bytes=False):
        if set(self.tensors) != set(self._geometry):
            raise RuntimeError('IMMUTABLE_HOST_WEIGHTS_CHANGED: tensor inventory changed')
        for name, tensor in self.tensors.items():
            if (_geometry(tensor) != self._geometry[name]
                    or tensor._version != self._versions[name]):
                raise RuntimeError('IMMUTABLE_HOST_WEIGHTS_CHANGED: source geometry/version changed')
        if verify_bytes:
            # At admission/retirement, never per forward. This also detects raw
            # .data changes that bypass Tensor's ordinary version counter.
            from djinn.server.model_cache_v23 import digest_state_dict
            if digest_state_dict(self.tensors, self.digest_mode) != self.content_digest:
                raise RuntimeError('IMMUTABLE_HOST_WEIGHTS_CHANGED: source content changed')
        return self

    def receipt(self):
        storages = {t.untyped_storage()._cdata: t.untyped_storage().nbytes()
                    for t in self.tensors.values()}
        return dict(schema='immutable-host-weights/1', content_digest=self.content_digest,
                    valid=self.valid, poison_reason=self.poison_reason,
                    tensor_names=len(self.tensors), unique_storage_bytes=sum(storages.values()),
                    dtype_conversion=False, checkpoint_mapping_established=False,
                    physical_resident_bytes=None, reclaimable_bytes=None)


_sources = weakref.WeakValueDictionary()
_poisoned_contents = set()
_lock = threading.RLock()


def get_immutable_host_source(content_digest, state_dict, *, digest_mode=None):
    with _lock:
        if content_digest in _poisoned_contents:
            raise RuntimeError('IMMUTABLE_HOST_WEIGHTS_POISONED: worker restart required')
        source = _sources.get(content_digest)
        if source is not None:
            source.validate(verify_bytes=True)
            offered = {name: (tuple(t.shape), t.dtype) for name, t in state_dict.items()}
            retained = {name: (tuple(t.shape), t.dtype) for name, t in source.tensors.items()}
            if offered != retained:
                raise RuntimeError('IMMUTABLE_HOST_WEIGHTS_CHANGED: content/geometry identity conflicts')
            return source
        source = ImmutableHostWeights(content_digest, state_dict,
                                      digest_mode=digest_mode)
        _sources[content_digest] = source
        return source
