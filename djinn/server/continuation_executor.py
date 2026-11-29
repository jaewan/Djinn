"""Named eager suffix adapters backed by the existing PersistentStateStore.

The ordinary server owns serialization/admission. This helper must run inside
that GPU guard; it never acquires a second one. Immutable inference, one unpadded
sequence, pinned HF version, resident or qualified region-streamed model,
explicit session close. Metadata
holds references to store members, never a second tensor backing/placement path.
No inference about arbitrary operator effects, captured Python frames or KV.
"""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
import hashlib
import threading
import uuid
import weakref

import torch
import transformers

from .continuation_contract import SCHEMA, ContinuationError, validate_handle, validate_request


class _PrefixBoundaryReached(Exception):
    """Private control signal raised after the requested block has completed."""


@dataclass(frozen=True)
class TensorMember:
    state_id: str


@dataclass
class Record:
    owner: str
    fingerprint: str
    model: object
    signature: tuple
    cut: int
    role: str
    tree: dict
    versions: dict
    tensor_bytes: int
    pending_publication: dict = field(default_factory=dict, repr=False)
    publication_complete: bool = False
    publication_lease: object = field(default=None, repr=False)


class SuffixAdapter:
    """Explicit supported architecture/version, not a generic layer-list claim."""

    def __init__(self, model):
        expected = {"gpt2": "GPT2LMHeadModel", "llama": "LlamaForCausalLM", "opt": "OPTForCausalLM"}
        kind = getattr(model.config, "model_type", None)
        if (transformers.__version__ != "4.44.2" or kind not in expected
                or type(model).__name__ != expected[kind]
                or not type(model).__module__.startswith("transformers.models.")):
            raise ContinuationError("unsupported model adapter/version")
        if any(module.training for module in model.modules()):
            raise ContinuationError("eval mode required")
        if model.config._attn_implementation != "eager" or getattr(model.config, "pretraining_tp", 1) != 1:
            raise ContinuationError("eager, non-TP adapter required")
        self.ring = getattr(model, '_djinn_ring_streaming', None)
        if self.ring is not None and (getattr(self.ring, 'model', None) is not model
                or not getattr(self.ring, 'hooks_installed', False)
                or not hasattr(self.ring, 'execution_region')):
            raise ContinuationError('unqualified ring binding')
        self.model, self.kind = model, kind
        if kind == "gpt2":
            self.blocks = model.transformer.h
        elif kind == "llama":
            self.blocks = model.model.layers
        else:
            self.blocks = model.model.decoder.layers
        parameter = next(model.parameters())
        self.device, self.dtype = parameter.device, parameter.dtype
        if self.ring is not None:
            self.device = self.ring.ring_buffer.buffer.device
            registration = self.ring.ring_buffer.registrations[self.ring.model_id]
            dtypes = {a.dtype for a in registration.layer_allocations.values()}
            if len(dtypes) != 1:
                raise ContinuationError('mixed ring precision unsupported')
            self.dtype = next(iter(dtypes))
        if (getattr(model, 'model_parallel', False) or (self.ring is None and any(
                p.device != self.device or p.dtype != self.dtype for p in model.parameters()))):
            raise ContinuationError('single-device, uniform-precision model required')
        # Hash the complete serialized configuration on every operation.  The
        # default diff form reconstructs two default configurations each time;
        # the full form avoids that work and detects changes to all serialized
        # fields, including fields omitted from a default-relative diff.  This
        # is deliberately not cached by model identity: live config mutation
        # must invalidate previously captured continuations.
        self.signature = (kind, type(model).__name__, len(self.blocks), str(self.dtype),
                          str(self.device), hashlib.sha256(
                              model.config.to_json_string(use_diff=False).encode()).hexdigest())
        self.last_region = None

    def region_modules(self, cut=None):
        """Named execution order, not registration order or guessed leaf order."""
        start = 0 if cut is None else cut + 1
        if self.kind == 'gpt2':
            names = ['transformer.wte', 'transformer.wpe'] if cut is None else []
            for i in range(start, len(self.blocks)):
                names.extend(f'transformer.h.{i}.{leaf}' for leaf in
                             ('ln_1', 'attn.c_attn', 'attn.c_proj', 'ln_2', 'mlp.c_fc', 'mlp.c_proj'))
            return names + ['transformer.ln_f', 'lm_head']
        if self.kind == 'llama':
            names = ['model.embed_tokens'] if cut is None else []
            return names + [f'model.layers.{i}' for i in range(start, len(self.blocks))] + ['model.norm', 'lm_head']
        decoder = self.model.model.decoder
        names = ['model.decoder.embed_tokens', 'model.decoder.embed_positions'] if cut is None else []
        if cut is None and decoder.project_in is not None:
            names.append('model.decoder.project_in')
        names.extend(f'model.decoder.layers.{i}' for i in range(start, len(self.blocks)))
        if decoder.final_layer_norm is not None: names.append('model.decoder.final_layer_norm')
        if decoder.project_out is not None: names.append('model.decoder.project_out')
        return names + ['lm_head']

    @contextmanager
    def region(self, cut=None):
        names = self.region_modules(cut)
        descriptor = {'schema': 'execution-region/1', 'kind': 'full' if cut is None else 'suffix',
            'origin': 'derived', 'source': self.kind + ':transformers-4.44.2-eager', 'modules': names,
            'streaming': bool(self.ring is not None and self.ring.streaming_active)}
        self.last_region = descriptor
        if not descriptor['streaming']:
            yield
            return
        reg = self.ring.ring_buffer.registrations[self.ring.model_id]
        by_name = {b.block_name: b for b in reg.blocks}
        if set(by_name) != set(self.region_modules()):
            raise ContinuationError('ring partition does not match named adapter closure')
        order = [by_name[n].block_idx for n in names]
        descriptor.update(blocks=order, streamed_blocks=[i for i in order if not reg.blocks[i].is_resident],
                          required_streamed_bytes=sum(reg.blocks[i].total_bytes for i in order if not reg.blocks[i].is_resident))
        with self.ring.execution_region(order, kind=descriptor['kind']) as execution:
            yield
        descriptor['demand_loads'] = execution['demand_loads']

    def forward(self, inputs):
        allowed = {"input_ids", "attention_mask"}
        if self.kind != "opt":
            allowed.add("position_ids")
        if set(inputs) - allowed:
            raise ContinuationError("unsupported input context; KV/generation/padding are out of scope")
        ids = inputs.get("input_ids")
        if (not torch.is_tensor(ids) or ids.dtype != torch.long or ids.ndim != 2
                or ids.shape[0] != 1 or ids.shape[1] < 1):
            raise ContinuationError("one nonempty unpadded token sequence required")
        mask = inputs.get("attention_mask")
        if mask is not None and (not torch.is_tensor(mask) or mask.shape != ids.shape or not bool((mask == 1).all())):
            raise ContinuationError("padding/masked inputs unsupported")
        positions = inputs.get("position_ids")
        if positions is not None and (not torch.is_tensor(positions) or positions.dtype != torch.long or positions.shape != ids.shape):
            raise ContinuationError("invalid positions")
        with self.region():
            return self.model(**inputs, use_cache=False, return_dict=True)

    def validate_donor_prefix(self, inputs):
        """Qualify the narrow contract before any checkpoint backing is created."""
        from .continuation_prefix import validate
        return validate(self, inputs)

    def donor_prefix(self, inputs, cut):
        """Run the qualified embedding and blocks through ``cut``.

        The caller installs the ordinary capture hook and owns completion.
        This is deliberately separate from a full Hugging Face forward and
        does not run final normalization, projection, or later blocks.
        """
        from .continuation_prefix import execute
        execute(self, inputs, cut)

    def suffix(self, cut, working, *, last_token_only=False):
        hidden = working["hidden"]
        expected = set(range(cut + 1, len(self.blocks)))
        if set(working["context"]) != expected:
            raise ContinuationError("incomplete layer context")
        for index in range(cut + 1, len(self.blocks)):
            args, kwargs = working["context"][index]
            if kwargs.get("use_cache") is not False:
                raise ContinuationError("cache mode changed")
            hidden = self.blocks[index](hidden, *args, **kwargs)[0]
        if self.kind == "gpt2":
            hidden = self.model.transformer.ln_f(hidden)
        elif self.kind == "llama":
            hidden = self.model.model.norm(hidden)
        else:
            decoder = self.model.model.decoder
            if decoder.final_layer_norm is not None:
                hidden = decoder.final_layer_norm(hidden)
            if decoder.project_out is not None:
                hidden = decoder.project_out(hidden)
        logits = self.model.lm_head(hidden[:, -1:, :] if last_token_only else hidden)
        return {"logits": logits.float() if self.kind == "llama" else logits}


class ContinuationExecutor:
    def __init__(self, store):
        self.store = store
        self._records = {}
        self._lock = threading.RLock()
        if store._session_manager is not None:
            # Backing cleanup is already registered by the store. This removes
            # only metadata; explicit close follows the same session lifecycle.
            store._session_manager.register_cleanup_callback(self.release_session_metadata)

    def release_session_metadata(self, owner):
        with self._lock:
            keys = [key for key, record in self._records.items() if record.owner == owner]
            for key in keys:
                del self._records[key]
            return len(keys)

    def abort_capture(self, owner, handle):
        """Executor publication/materialization failure: clean only this attempt."""
        with self._lock:
            key = validate_handle(handle)
            record = self._records.get(key)
            if record is None:
                return
            if record.owner != owner:
                raise ContinuationError("foreign checkpoint")
            for state_id in record.versions:
                self.store.release(state_id=state_id, session_id=owner)
            del self._records[key]

    def _get(self, owner, handle, fingerprint, adapter, role):
        record = self._records.get(validate_handle(handle))
        if record is None:
            raise ContinuationError("missing/released checkpoint")
        if record.owner != owner:
            raise ContinuationError("foreign checkpoint")
        if not record.publication_complete:
            raise ContinuationError('checkpoint producer completion is pending')
        manager = self.store._session_manager
        if manager is not None:
            with manager.lock:
                if manager.sessions.get(owner) is not record.publication_lease:
                    raise ContinuationError('checkpoint belongs to an older session incarnation')
        if (record.fingerprint != fingerprint or record.model() is not adapter.model
                or record.signature != adapter.signature or record.role != role):
            raise ContinuationError("model, adapter, context or role mismatch")
        return record

    @torch.no_grad()
    def execute(self, model, inputs, *, owner, fingerprint, request,
                defer_completion=False, request_hold=None):
        """Execute one continuation operation inside the caller's GPU guard.

        Standalone captures return ready handles. ``defer_completion`` is an
        internal producer mode: the caller must retain that guard and finalize
        or abort the capture before exposing a handle or permitting park/close.
        Pending records are not store execution borrows.
        """
        request = validate_request(request)
        if not isinstance(owner, str) or not owner or not isinstance(fingerprint, str) or not fingerprint:
            raise ContinuationError("owner session and registered model identity required")
        adapter = SuffixAdapter(model)
        with self.store.request_scope(request_hold), self._lock:
            if request['op'] in {'capture_heads', 'resume_heads'}:
                from .head_continuation import capture_heads, resume_heads
                if request['op'] == 'capture_heads':
                    result = capture_heads(self, adapter, inputs, owner, fingerprint, request)
                    self._prepare_capture_publication(owner, result[1]['handle'], defer_completion)
                    return result
                return resume_heads(self, adapter, inputs, owner, fingerprint, request)
            if request["op"] == "forward":
                output = adapter.forward(inputs)
                return output, {"schema": SCHEMA, "op": "forward", "execution_region": adapter.last_region}
            if request["op"] == "capture":
                result = self._capture(adapter, inputs, owner, fingerprint, request)
                self._prepare_capture_publication(owner, result[1]['handle'], defer_completion)
                return result
            if inputs:
                raise ContinuationError("resume consumes worker checkpoint, not replacement inputs")
            record = self._get(owner, request["handle"], fingerprint, adapter, "recipient")
            donor = None
            versions = dict(record.versions)
            if request["update"] != "identity":
                donor = self._get(owner, request["donor"], fingerprint, adapter, "donor")
                if donor.cut != record.cut:
                    raise ContinuationError("donor cut mismatch")
                versions.update(donor.versions)
            from .gpu_reservation import device_allocation_preflight
            # Existing versioned borrow restores backing and pins issued CUDA
            # uses. A separate admitted working copy preserves reusable originals.
            with self.store.borrow_many_for_execution(session_id=owner, expected_versions=versions) as members:
                size = sum(t.numel() * t.element_size() for t in members.values())
                with device_allocation_preflight(adapter.device, size, phase="continuation_working_copy"):
                    copies = {key: tensor.clone() for key, tensor in members.items()}
                working = self._decode(record.tree, copies)
                hidden = working["hidden"]
                if donor is not None:
                    value = self._decode(donor.tree, copies)["hidden"]
                    if tuple(value.shape) != (hidden.shape[0], 1, hidden.shape[-1]) or value.dtype != hidden.dtype:
                        raise ContinuationError("donor shape/dtype mismatch")
                    width = hidden.shape[-1] if request["update"] == "donor_all_channels" else hidden.shape[-1] // 2
                    hidden[:, -1, :width].copy_(value[:, 0, :width])
                with adapter.region(record.cut):
                    output = adapter.suffix(record.cut, working)
            return output, {"schema": SCHEMA, "op": "resume", "handle": dict(request["handle"]),
                            "cut": record.cut, "update": request["update"], "immutable": True,
                            "execution_region": adapter.last_region,
                            "lifecycle": self.lifecycle('resume')}

    def _prepare_capture_publication(self, owner, handle, defer_completion):
        """Stage all backing first; a capture has one completion boundary."""
        from .state_publication import StateCompletion
        record = self._records[validate_handle(handle)]
        try:
            record.pending_publication = {
                sid: self.store.prepare_completed_publication(state_id=sid, session_id=owner)
                for sid in record.versions}
            leases = [identity.lease for identity, _ in record.pending_publication.values()]
            record.publication_lease = leases[0] if leases else None
            if any(lease is not record.publication_lease for lease in leases):
                raise ContinuationError('capture spans different session incarnations')
            if self.store.device.type == 'cpu':
                self.finalize_capture(owner, handle, StateCompletion.cpu())
            elif not defer_completion:
                # Standalone direct callers keep a ready-to-resume handle. The
                # shipped executor defers and lends its existing joined event.
                event = torch.cuda.Event()
                event.record(torch.cuda.current_stream(self.store.device))
                event.synchronize()
                self.finalize_capture(owner, handle,
                    StateCompletion.from_event(event, self.store.device))
        except BaseException:
            self.abort_capture(owner, handle)
            raise

    def finalize_capture(self, owner, handle, completion, *, request_hold=None):
        """Consume common completion receipts before exposing a capture handle.

        The producer calls this after its existing forward/materialization join.
        No GPU synchronization is added; no tensor owner survives in metadata.
        """
        with self.store.request_scope(request_hold), self._lock:
            record = self._records.get(validate_handle(handle))
            if record is None or record.owner != owner:
                raise ContinuationError('missing/foreign pending checkpoint')
            if record.publication_complete:
                return
            if not record.pending_publication or set(record.pending_publication) != set(record.versions):
                raise ContinuationError('checkpoint publication was not fully staged')
            for prepared in record.pending_publication.values():
                self.store.complete_prepared_publication(prepared, completion)
            record.publication_complete = True
            record.pending_publication.clear()

    def _capture(self, adapter, inputs, owner, fingerprint, request):
        cut, role = request["cut"], request["role"]
        if not 0 <= cut < len(adapter.blocks):
            raise ContinuationError("cut outside supported blocks")
        handle_only = request.get('output') == 'handle_only'
        use_prefix = adapter.validate_donor_prefix(inputs) if handle_only else False
        stop_token = object()
        key = uuid.uuid4().hex
        versions, memo, tree = {}, {}, {"context": {}}
        byte_count = 0

        def encode(value):
            nonlocal byte_count
            if torch.is_tensor(value):
                if id(value) not in memo:
                    state_id = "continuation-" + key + "-" + str(len(memo))
                    entry = self.store.persist(state_id=state_id, session_id=owner, tensor=value,
                                               name="continuation:" + role)
                    versions[state_id] = entry.version
                    byte_count += entry.nbytes
                    # Keep original alive until capture ends: id reuse must not
                    # confuse distinct temporary layer-context tensors.
                    memo[id(value)] = (value, TensorMember(state_id))
                return memo[id(value)][1]
            if value is None or type(value) in (str, int, bool, float):
                return value
            if type(value) is dict and all(type(k) in (str, int) for k in value):
                return {k: encode(v) for k, v in value.items()}
            if type(value) in (list, tuple):
                return type(value)(encode(v) for v in value)
            raise ContinuationError("unsupported layer context type " + type(value).__name__)

        def hidden_hook(_module, _args, output):
            if "hidden" in tree or not isinstance(output, tuple) or not torch.is_tensor(output[0]):
                raise ContinuationError("unexpected/repeated cut output")
            hidden = output[0]
            if hidden.ndim != 3 or hidden.shape[0] != 1:
                raise ContinuationError("invalid checkpoint shape")
            tree["hidden"] = encode(hidden[:, -1:, :] if role == "donor" else hidden)
            if use_prefix:
                raise _PrefixBoundaryReached(stop_token)

        def context_hook(index):
            def observe(_module, args, kwargs):
                if index in tree["context"] or kwargs.get("use_cache") is not False:
                    raise ContinuationError("unexpected layer invocation/cache mode")
                tree["context"][index] = encode((args[1:], kwargs))
            return observe

        try:
            with ExitStack() as hooks:
                hooks.callback(adapter.blocks[cut].register_forward_hook(hidden_hook).remove)
                if role == "recipient":
                    for index in range(cut + 1, len(adapter.blocks)):
                        hooks.callback(adapter.blocks[index].register_forward_pre_hook(
                            context_hook(index), with_kwargs=True).remove)
                if use_prefix:
                    try:
                        adapter.donor_prefix(inputs, cut)
                    except _PrefixBoundaryReached as stop:
                        if len(stop.args) != 1 or stop.args[0] is not stop_token:
                            raise
                    else:
                        raise ContinuationError('qualified prefix did not stop at its boundary')
                    output = None
                else:
                    output = adapter.forward(inputs)
                    if handle_only:
                        # Same public contract, full execution: useful for
                        # rollback and a matched performance ablation.
                        output = None
            if "hidden" not in tree or (role == "recipient" and set(tree["context"]) != set(range(cut + 1, len(adapter.blocks)))):
                raise ContinuationError("incomplete checkpoint")
            self._records[key] = Record(owner, fingerprint, weakref.ref(adapter.model), adapter.signature,
                                        cut, role, tree, versions, byte_count)
        except BaseException:
            for state_id in versions:
                self.store.release(state_id=state_id, session_id=owner)
            raise
        finally:
            # Recursive encode closes over itself and memo. Without clearing
            # these temporary source owners, that cycle retains CUDA backing
            # until cyclic GC, even after the stored checkpoint parks/closes.
            # Hooks are removed above; the store owns independent copies.
            memo.clear()
        return output, {"schema": SCHEMA, "op": "capture", "handle": {"schema": SCHEMA, "id": key},
                        "role": role, "cut": cut, "tensor_bytes": byte_count, "members": len(versions),
                        "use_cache": False, "immutable": True,
                        "execution_region": adapter.last_region, "lifecycle": self.lifecycle('capture')}

    @staticmethod
    def lifecycle(operation):
        return [
            {'fact': 'immutable_shared_model', 'origin': 'declared', 'source': 'supported-inference-contract', 'consumer': 'model_cache'},
            {'fact': 'retained_original', 'origin': 'declared', 'source': 'capture-until-close',
             'consumer': 'PersistentStateStore.persist' if operation == 'capture' else 'PersistentStateStore.borrow_many_for_execution'},
            {'fact': 'execution_local_copy', 'origin': 'derived', 'source': 'named-suffix-boundary',
             'consumer': 'admitted-PyTorch-working-copy-and-completion' if operation == 'resume' else 'no-working-copy'},
        ]

    @classmethod
    def _decode(cls, value, members):
        if isinstance(value, TensorMember):
            return members[value.state_id]
        if isinstance(value, dict):
            return {k: cls._decode(v, members) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return type(value)(cls._decode(v, members) for v in value)
        return value


def get_continuation_executor(store=None):
    from .persistent_state_store import get_persistent_state_store
    store = get_persistent_state_store() if store is None else store
    with store._lock:
        if not hasattr(store, "_continuation_executor"):
            store._continuation_executor = ContinuationExecutor(store)
        return store._continuation_executor
