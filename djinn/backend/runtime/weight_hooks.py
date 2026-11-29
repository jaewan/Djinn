"""
PyTorch Forward Hooks for Weight Ring Buffer Integration

Installs hooks on model layers that intercept forward passes and redirect
weight pointers to the ring buffer before execution.

Key insight: No tensor copy needed. Just update module.weight.data pointer
(O(1) CPU operation) to point to pre-computed views in ring buffer.

Usage:
    from djinn.backend.runtime.weight_hooks import install_ring_buffer_hooks
    
    ring_buffer = WeightRingBuffer(...)
    ring_buffer.register_model('llama-70b', model.state_dict())
    
    install_ring_buffer_hooks(
        model,
        ring_buffer=ring_buffer,
        model_id='llama-70b',
        streamer=weight_streamer  # WeightStreamer instance
    )
    
    # Now model.forward() automatically prefetches and redirects weights
    output = model.forward(input)
"""

import logging
import time
import weakref
from contextlib import contextmanager
import torch
import torch.nn as nn
from typing import Dict, Optional, Callable, List, Any
from djinn.backend.runtime.weight_registry import WeightNameRegistry
from djinn.backend.runtime.weight_streamer import RingPrefetchError

logger = logging.getLogger(__name__)


def _refuse_streamed_state_dict(module, prefix, keep_vars):
    # Removing execution hooks does not reconstruct parameters overwritten by
    # staging reuse. Only guarded retirement to authoritative host weights can
    # remove this refusal. Direct submodule exports are equally unsafe.
    raise RuntimeError(
        "RING_STATE_DICT_UNSUPPORTED: ring-managed streamed parameters are "
        "transient staging views; reload the pinned checkpoint for export"
    )


def _refuse_retired_ring_forward(module, inputs):
    raise RuntimeError(
        "RING_MODEL_RETIRED: this module has host-only retired weights; "
        "reactivate it through the guarded model cache before execution"
    )


def _refuse_failed_ring_forward(module, inputs):
    raise RuntimeError(
        "RING_REGISTRATION_POISONED: attachment failed; backing remains owned "
        "and worker restart is required"
    )


def _refuse_failed_ring_call(*args, **kwargs):
    """Permanent failure fallback when a module cannot accept a new hook."""
    _refuse_failed_ring_forward(None, None)


def _refuse_failed_retirement_forward(module, inputs):
    raise RuntimeError(
        "RING_MODEL_RETIRED: retirement failed; backing remains owned and "
        "worker restart is required"
    )


def _refuse_failed_retirement_call(*args, **kwargs):
    _refuse_failed_retirement_forward(None, None)


class PrefetchLookaheadError(ValueError):
    """DJINN_PREFETCH_LOOKAHEAD asks for a depth the slot pool cannot serve."""


class RingCoverageError(RuntimeError):
    """The registration cannot be given complete, hook-bound weight coverage.

    Raised BEFORE any model binding is mutated. Partial coverage used to be a
    warning: unresolvable blocks were skipped, ``hooks_installed`` was set
    anyway and the caller then advertised ``streaming_active``, so a model with
    no block hooks at all reported streaming and silently executed on whatever
    its parameters still pointed at. Supporting an arbitrary module topology is
    not required here; refusing one that this mechanism cannot actually cover
    is.
    """


def _prefetch_lookahead(num_slots: int) -> int:
    """Streamed blocks to queue ahead of the one currently binding.

    Returns 0 when the pool cannot support any lookahead. With a single slot the
    only slot is the one the binding block occupies, so prefetching anything
    would overwrite weights that are about to be read -- the exact hazard that
    produced non-deterministic logits before slots were keyed by streamed
    ordinal. Registration can genuinely allocate fewer than the nominal three
    slots: it stops early when `current_offset + slot_capacity > capacity_bytes`.
    A degenerate pool therefore falls back to synchronous loads, which is slow
    and correct rather than fast and wrong.

    DJINN_PREFETCH_LOOKAHEAD may lower the depth. A value above what the pool
    can serve is REFUSED, not silently clamped, so a misconfiguration cannot
    look like it was honoured.
    """
    import os

    ceiling = max(0, num_slots - 1)
    raw = os.environ.get("DJINN_PREFETCH_LOOKAHEAD")
    if raw is None or raw == "":
        return ceiling
    try:
        override = int(raw)
    except (TypeError, ValueError):
        raise PrefetchLookaheadError(
            f"DJINN_PREFETCH_LOOKAHEAD={raw!r} is not an integer"
        )
    if override < 0:
        raise PrefetchLookaheadError(
            f"DJINN_PREFETCH_LOOKAHEAD={override} must be >= 0"
        )
    if override > ceiling:
        raise PrefetchLookaheadError(
            f"DJINN_PREFETCH_LOOKAHEAD={override} exceeds what this slot pool "
            f"can serve ({ceiling}, from {num_slots} slots). Prefetching that "
            f"far would evict the block currently binding."
        )
    return override


class RingBufferHookManager:
    """
    Manages forward hooks for ring buffer weight redirection.
    
    Installs hooks on each layer that:
    1. Prefetch next layer's weights asynchronously
    2. Redirect module.weight to ring buffer view
    3. Signal when computation is done (for ring buffer reuse)
    """
    
    def __init__(
        self,
        model: nn.Module,
        ring_buffer,
        model_id: str,
        streamer=None,
        layer_names: Optional[List[str]] = None,
    ):
        """
        Initialize hook manager.
        
        Args:
            model: PyTorch model
            ring_buffer: WeightRingBuffer instance
            model_id: Model ID for ring buffer
            streamer: WeightStreamer for async prefetching
            layer_names: Optional list of layer names (if None, infers from model)
        """
        self.model = model
        self.ring_buffer = ring_buffer
        self.model_id = model_id
        self.streamer = streamer
        self.hooks_installed = False
        # True only when block hooks were actually installed (model streams).
        self.streaming_active = False
        # Registration order is not execution order: OPT registers its final
        # norm before its layers but executes it after them. Only the model's
        # actual forward boundary starts a pass, not a decreasing block index.
        self._executed_blocks = set()
        self._resident_alias_rebinds = {}
        self._region = None
        self._export_guard_handles = []
        self._retired = False
        self._retirement_mutation_started = False
        # True once install_hooks has begun changing model/ring state (export
        # guards, ownership publication, resident rebinding). Before that point
        # a failed attachment is provably detached and can be rolled back; after
        # it, the caller must poison rather than claim a clean ring.
        self.mutation_started = False
        # block_idx -> module name, resolved by the pre-mutation coverage check.
        self._block_module_names: Dict[int, str] = {}
        
        # Create weight name registry for unified naming
        self.registry = WeightNameRegistry(model)
        
        # Extract MODULE names (e.g., "lm_head") which correspond to forward hooks
        if layer_names is None:
            self.layer_names = self._extract_layer_names(model)
        else:
            self.layer_names = layer_names
        
        # Warn if no layers found
        if not self.layer_names:
            logger.warning(
                "No layers with weights found in model. "
                "Hooks will be no-op. Check layer_names argument."
            )
        
        # Map layer name to index for event tracking
        self.layer_name_to_idx: Dict[str, int] = {
            name: idx for idx, name in enumerate(self.layer_names)
        }
        
        # Store model reference for on-demand weight access during prefetching
        # We will fetch weights from model on-demand instead of caching all in RAM
        # This avoids the memory explosion of storing 140GB of weights twice
        self.model_state_dict = None
        
        # Store hooks for potential removal
        self.hook_handles: Dict[str, Any] = {}
        
        # Register tied weights with ring buffer
        if self.registry.tied_weights:
            self.ring_buffer.set_tied_weights(model_id, self.registry.tied_weights)
            self.registry.log_summary()
        
        logger.info(f"Initialized RingBufferHookManager for {len(self.layer_names)} layers")
    
    def install_hooks(self) -> None:
        """
        Install forward hooks on all layers.
        
        Uses block-granularity if blocks are available, otherwise falls back
        to parameter-granularity (legacy).
        """
        if self.hooks_installed:
            logger.warning("Hooks already installed")
            return
        
        # `blocks` is populated only when the model is oversubscribed against
        # the ring. Measured on gpt2-xl: a 1.5 GB ring gives 292 blocks; a 15 GB
        # ring gives 0, because the model fits resident. Empty therefore means
        # "nothing to stream", not "fall back" -- and the legacy parameter path
        # it used to fall back to could never work (see _install_param_hooks).
        registration = self.ring_buffer.registrations.get(self.model_id)
        if registration is None:
            raise RuntimeError(
                f"cannot install ring hooks for {self.model_id!r}: it is not "
                f"registered with this ring buffer"
            )
        poison = getattr(self.ring_buffer, '_poisoned_model_ids', {}).get(self.model_id)
        if poison is not None:
            raise RuntimeError(
                f"RING_REGISTRATION_POISONED: refusing to bind {self.model_id!r} "
                f"({poison})"
            )
        # Resolve EVERY binding this registration needs before touching one of
        # them. An unsupported topology must be refused while the model is still
        # exactly as the caller handed it over, so a refusal costs nothing and
        # needs no rollback.
        self._preflight_coverage(registration)
        if registration.blocks:
            if self.streamer is None:
                raise RingPrefetchError("streamed registration requires a streamer")
            _prefetch_lookahead(len(registration.streaming_slots))
            reserved = self.streamer.prepare_staging(registration)
            if reserved:
                logger.info("Reserved %d bytes of bounded pinned staging", reserved)
        # Bind BEFORE the fits-resident early return. `_register_fully_resident`
        # copies every tensor into the ring and, exactly like the fractional
        # path, never repoints the model's parameters -- so an all-resident
        # registration also leaves them on the host. Binding only on the
        # streaming path meant a model that fits the ring had its weights in GPU
        # ring storage while its parameters still pointed at host memory, and
        # since attach_ring_streaming marks the model either way, the executor
        # then skipped placement too. That combination fails in the forward with
        # the same device mismatch that streamed models hit.
        with self.ring_buffer.lock:
            from djinn.backend.runtime.ring_buffer import ModelState
            if self.ring_buffer.registrations.get(self.model_id) is not registration:
                raise RuntimeError("RING_BINDING_STALE: registration changed before binding")
            # Past this point export guards, ownership records and parameter
            # rebinding change observable state; a failure is no longer provably
            # detached.
            if registration.state != ModelState.RESIDENT:
                raise RuntimeError(
                    "RING_BINDING_NOT_RESIDENT: restore the registration before binding"
                )
            host_bindings = self._prepare_streamed_host_bindings(registration)
            self.mutation_started = True
            if registration.blocks:
                for module in self.model.modules():
                    if not getattr(module, '_djinn_ring_export_guard', False):
                        handle = module.register_state_dict_pre_hook(_refuse_streamed_state_dict)
                        self._export_guard_handles.append((module, handle))
                        module._djinn_ring_export_guard = True
            # Publish ownership before binding, under the same lock used by
            # relocation. Even a partially failed binding can leave live views.
            # Removing hooks does not detach those views or relinquish ownership.
            owners = getattr(self.ring_buffer, '_bound_hook_managers', None)
            if owners is None:
                owners = self.ring_buffer._bound_hook_managers = {}
            owners.setdefault(self.model_id, weakref.WeakSet()).add(self)
            models = getattr(self.ring_buffer, '_bound_ring_models', None)
            if models is None:
                models = self.ring_buffer._bound_ring_models = {}
            models.setdefault(self.model_id, weakref.WeakSet()).add(self.model)
            bound = self._bind_resident_params()
            # Pinned copies, normalized bounded slices and pooled immutable
            # sources can all differ from the newly loaded module's storage.
            # Hand every standalone streamed object to its managed host owner
            # before READY, while resident tied objects stay on the ring.
            for tensor, source in host_bindings:
                tensor.data = source

        if not registration.blocks:
            logger.info(
                "No streamed blocks for %s: the model fits the ring resident, "
                "so no streaming hooks are needed (%d resident tensors bound to "
                "their ring views).", self.model_id, bound,
            )
            self.streaming_active = False
            self.hooks_installed = True
            return
        logger.info("Bound %d resident tensors to their ring views", bound)
        self._install_block_hooks()
        self.streaming_active = True

    def refuse_failed_attachment(self):
        """Contain every module, even when one hook API fails; retries finish gaps.

        Attachment poison requires worker restart, so replacing a failed
        module's forward is permanent. This fallback is deliberately confined
        to failed attachment, not ordinary reversible retirement.
        """
        self._refuse_failed_execution(
            _refuse_failed_ring_forward, _refuse_failed_ring_call,
            '_djinn_ring_attachment_refused')

    def _refuse_failed_execution(self, pre_hook, failed_call, marker):
        """Shared permanent containment for failed attachment or retirement."""
        self.streaming_active = False
        guards = getattr(self.model, '_djinn_ring_failed_guards', None)
        if guards is None:
            guards = self.model._djinn_ring_failed_guards = []
        errors = []
        for module in self.model.modules():
            if getattr(module, marker, False):
                continue
            try:
                try:
                    handle = module.register_forward_pre_hook(pre_hook, prepend=True)
                except Exception:
                    # The API that failed during installation can fail again
                    # during containment. Keep traversing the remaining owners.
                    module.forward = failed_call
                else:
                    guards.append(handle)
                setattr(module, marker, True)
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise RuntimeError('RING_REFUSAL_INCOMPLETE: module containment failed') from errors[0]

    def _assert_registration_not_poisoned(self):
        # Callers serialize GPU use. Existing execution hooks must refuse even
        # if installing an additional failure guard was itself unsuccessful.
        if getattr(self.model, '_djinn_ring_turnover_failed', False):
            _refuse_failed_retirement_forward(None, None)
        source = getattr(self.model, '_djinn_immutable_host_source', None)
        if source is not None:
            source.assert_usable()
        if self.model_id in self.ring_buffer._poisoned_model_ids:
            _refuse_failed_ring_forward(None, None)

    @staticmethod
    def _block_module_name(block) -> Optional[str]:
        """Name of the module whose forward must fire before this block reads.

        Prefers the `.layers.N` parent so the pre-hook precedes every submodule
        (pre-LN layouts run a LayerNorm before the first state_dict weight);
        falls back to the owning module of the first parameter. Returns None
        when the block's parameters have no owning module at all -- a
        root-level parameter has nothing to hook.
        """
        for param_name in block.param_names:
            if '.layers.' in param_name:
                head, tail = param_name.split('.layers.', 1)
                idx = tail.split('.', 1)[0]
                if idx.isdigit():
                    return f"{head}.layers.{idx}"
        for param_name in block.param_names:
            parts = param_name.split('.')
            if len(parts) > 1:
                return '.'.join(parts[:-1])
        return None

    def _preflight_coverage(self, registration) -> None:
        """Prove complete coverage is achievable, before any binding changes.

        Checks, for the whole registration and without mutating anything:

        * every allocation has a matching parameter/buffer of the same dtype,
          shape and byte length, including streamed bindings deferred to forward;
        * every streamed block resolves to a real module that can carry its
          pre/post hooks, and no two blocks claim the same module (one handle
          per block is stored per block name, and a shared module would make
          block order ambiguous).

        Raises RingCoverageError listing every problem found. This establishes
        that the named model/mode contract is coverable; it does not prove that
        an arbitrary dynamic forward visits the blocks in registration order.
        """
        problems: List[str] = []

        tensors = dict(self.model.named_parameters(remove_duplicate=False))
        tensors.update(dict(self.model.named_buffers(remove_duplicate=False)))
        for name, allocation in registration.layer_allocations.items():
            placement = 'resident' if allocation.is_resident else 'streamed'
            tensor = tensors.get(name)
            if tensor is None:
                problems.append(
                    f"{placement} allocation {name!r} has no matching parameter or buffer"
                )
                continue
            if tensor.dtype != allocation.dtype:
                problems.append(
                    f"{placement} tensor {name!r} is {tensor.dtype} but its "
                    f"allocation is {allocation.dtype}"
                )
            if tuple(tensor.shape) != tuple(allocation.shape):
                problems.append(
                    f"{placement} tensor {name!r} has shape {tuple(tensor.shape)} "
                    f"but its allocation is {tuple(allocation.shape)}"
                )
            nbytes = tensor.numel() * tensor.element_size()
            if nbytes != allocation.size_bytes:
                problems.append(
                    f"{placement} tensor {name!r} has {nbytes} bytes "
                    f"but its allocation has {allocation.size_bytes}"
                )

        claimed: Dict[str, int] = {}
        for block in registration.blocks:
            module_name = self._block_module_name(block)
            if module_name is None:
                problems.append(
                    f"block {block.block_name!r} has no module to hook: its "
                    f"parameters {list(block.param_names)[:4]} are root-level, "
                    f"which this streaming mechanism does not support"
                )
                continue
            module = self._get_module_by_name(self.model, module_name)
            if module is None:
                problems.append(
                    f"block {block.block_name!r} names module {module_name!r}, "
                    f"which does not exist on this model"
                )
                continue
            if not isinstance(module, nn.Module):
                problems.append(
                    f"block {block.block_name!r} resolves {module_name!r} to a "
                    f"{type(module).__name__}, which cannot carry forward hooks"
                )
                continue
            if module_name in claimed:
                problems.append(
                    f"blocks {claimed[module_name]} and {block.block_idx} both "
                    f"resolve to module {module_name!r}; block order would be "
                    f"ambiguous and one hook handle would be overwritten"
                )
                continue
            claimed[module_name] = block.block_idx
            missing = [n for n in block.param_names if n not in tensors]
            if missing:
                problems.append(
                    f"block {block.block_name!r} names parameters absent from "
                    f"the model: {missing[:4]}"
                )
            self._block_module_names[block.block_idx] = module_name

        if problems:
            self._block_module_names.clear()
            raise RingCoverageError(
                f"RING_COVERAGE_UNSUPPORTED: {self.model_id!r} cannot be given "
                f"complete ring coverage ({len(registration.blocks)} blocks, "
                f"{sum(1 for b in registration.blocks if not b.is_resident)} "
                f"streamed); refusing before any binding is changed. "
                + "; ".join(problems)
            )

    def _prepare_streamed_host_bindings(self, registration):
        """Validate zero-copy CPU views before any module binding is changed.

        A shared Parameter can have several streamed names, or a resident and
        streamed name. Bind each standalone object once; resident aliases are
        restored by the existing per-block hook and must remain resident here.
        """
        tensors = dict(self.model.named_parameters(remove_duplicate=False))
        tensors.update(dict(self.model.named_buffers(remove_duplicate=False)))
        resident_objects = {id(tensors[name]) for name, allocation in
                            registration.layer_allocations.items() if allocation.is_resident}
        blocks = {name: block for block in registration.blocks for name in block.param_names}
        bindings, seen = [], set()
        for name, allocation in registration.layer_allocations.items():
            if allocation.is_resident:
                continue
            try:
                block = blocks[name]
                source = block.host_sources.get(name)
                if source is not None:
                    if (source.device.type != 'cpu' or not source.is_contiguous()
                            or source.dtype != allocation.dtype
                            or source.numel() * source.element_size() != allocation.size_bytes):
                        raise ValueError('invalid bounded source geometry')
                    source = source.view(allocation.shape)
                else:
                    host = block.host_buffer
                    start, end = block.param_offsets[name]
                    if (host is None or host.device.type != 'cpu' or host.dtype != torch.uint8
                            or not host.is_contiguous() or host.numel() != block.total_bytes
                            or not 0 <= start <= end <= host.numel()
                            or end - start != allocation.size_bytes):
                        raise ValueError('invalid packed source span')
                    source = host[start:end].view(allocation.dtype).view(allocation.shape)
            except (AttributeError, KeyError, TypeError, ValueError, RuntimeError) as exc:
                raise RuntimeError(f'RING_HOST_BINDING_INVALID: {name}: {exc}') from exc
            tensor = tensors[name]
            if id(tensor) not in resident_objects and id(tensor) not in seen:
                bindings.append((tensor, source))
                seen.add(id(tensor))
        return bindings

    def _bind_resident_params(self) -> int:
        """Point every resident tensor at its fixed ring view. One-time, O(1) each.

        `remove_duplicate=False` is required: tied weights (OPT ties lm_head to
        the input embedding) appear once under the deduplicated view, so the
        second name would silently go unbound.
        """
        registration = self.ring_buffer.registrations[self.model_id]
        tensors = dict(self.model.named_parameters(remove_duplicate=False))
        tensors.update(dict(self.model.named_buffers(remove_duplicate=False)))

        bound = 0
        for name, allocation in registration.layer_allocations.items():
            if not getattr(allocation, "is_resident", False):
                continue
            tensor = tensors.get(name)
            if tensor is None:
                # Consistent with the streamed bind: refuse rather than let a
                # tensor run unbound. An unbound resident tensor is left on the
                # host, so it surfaces as an opaque device mismatch deep inside
                # the forward rather than as a statement about the ring.
                raise RuntimeError(
                    f"Ring-buffer bind failed: resident allocation {name!r} has "
                    f"no matching parameter or buffer in the model, so it cannot "
                    f"be pointed at its ring view."
                )
            try:
                tensor.data = self.ring_buffer.buffer[
                    allocation.offset : allocation.end_offset()
                ].view(allocation.dtype).view(allocation.shape)
            except Exception as exc:
                raise RuntimeError(
                    f"Ring-buffer bind failed for resident tensor {name!r}: "
                    f"offset={allocation.offset} end={allocation.end_offset()} "
                    f"dtype={allocation.dtype} shape={tuple(allocation.shape)}: {exc}"
                ) from exc
            bound += 1
        return bound
    
    def _install_block_hooks(self) -> None:
        """
        Install block-level hooks (NEW: block-granularity streaming).
        
        One hook per transformer block, installed on the first module of each block.
        """
        registration = self.ring_buffer.registrations[self.model_id]
        self._prepare_resident_alias_rebinds(registration)
        blocks_hooked = 0
        
        for block in registration.blocks:
            # The hook goes on the block's PARENT layer module (e.g.
            # `model.decoder.layers.5` / `model.layers.5`) rather than the module
            # of the first parameter in state_dict order. The pre-hook must fire
            # before ANY sub-module of the block executes so it can rebind every
            # streamed param (including tiny LayerNorms) to its slot view. In
            # pre-LN architectures (e.g. OPT: `do_layer_norm_before=True`) a
            # LayerNorm runs *before* the first weight matrix in state_dict order;
            # hooking the first-param module would let that LayerNorm read a
            # [1]-element placeholder and crash. The layer-parent hook fires
            # first for both pre-LN (OPT) and post-LN (Llama) layouts.
            #
            # _preflight_coverage resolved and validated every one of these
            # before the first binding changed. A miss here is a logic error,
            # not a block to skip: skipping is what let a model report streaming
            # with no block hooks installed.
            first_module_name = self._block_module_names.get(block.block_idx)
            module = (
                None if first_module_name is None
                else self._get_module_by_name(self.model, first_module_name)
            )
            if module is None:
                raise RingCoverageError(
                    f"RING_COVERAGE_UNSUPPORTED: block {block.block_name!r} of "
                    f"{self.model_id!r} has no resolved module at install time "
                    f"(resolved name {first_module_name!r})"
                )
            
            # Create block-level hook
            hook_fn = self._create_block_pre_hook(block.block_idx)
            
            # Install pre-hook
            handle = module.register_forward_pre_hook(hook_fn)
            self.hook_handles[block.block_name] = handle
            
            # Install post-hook: records slot.done_event on the compute stream
            # once the block's forward has finished READING its weights, so a
            # later prefetch into the same slot waits before overwriting it
            # (write-after-read guard).
            post_hook_fn = self._create_block_post_hook(block.block_idx)
            post_handle = module.register_forward_hook(post_hook_fn)
            self.hook_handles[block.block_name + "__post"] = post_handle
            
            blocks_hooked += 1
        
        if blocks_hooked != len(registration.blocks):
            raise RingCoverageError(
                f"RING_COVERAGE_UNSUPPORTED: hooked {blocks_hooked} of "
                f"{len(registration.blocks)} blocks for {self.model_id!r}"
            )
        self.hooks_installed = True
        logger.info(f"✅ Installed block-level hooks on {blocks_hooked}/{len(registration.blocks)} blocks")
        
        self.hook_handles["__ring_model_pass__"] = self.model.register_forward_pre_hook(
            self._begin_model_pass
        )

    def _begin_model_pass(self, module, inputs) -> None:
        """Reset once per model forward and queue the first streamed blocks.

        begin_pass preserves slot.done_event, so reuse still waits for reads
        from the previous forward. No device-wide synchronization is added.
        """
        self._assert_registration_not_poisoned()
        if self._region is not None:
            if self._region['kind'] != 'full' or self._region['root_seen']:
                raise RingPrefetchError('unexpected full forward inside declared region')
            self._region['root_seen'] = True
            return  # The declared region already initialized this pass.
        self._executed_blocks.clear()
        if self.streamer is None:
            return
        self.streamer.begin_pass(self.model_id)
        registration = self.ring_buffer.registrations[self.model_id]
        depth = max(1, _prefetch_lookahead(len(registration.streaming_slots)))
        streamed = (b for b in registration.blocks if not b.is_resident)
        for _, block in zip(range(depth), streamed):
            self.streamer.prefetch_block(self.model_id, block.block_idx)

    @contextmanager
    def execution_region(self, block_order, *, kind):
        """Bounded eager region; preserve cross-pass completion events.

        Normal full forwards without this context retain their existing policy.
        Region callers must execute the complete declared order or fail closed.
        This changes real pass setup, slot assignment, lookahead and binding.
        """
        self._assert_registration_not_poisoned()
        if self._region is not None or kind not in {'full', 'suffix'}:
            raise RingPrefetchError('nested or unknown execution region')
        registration = self.ring_buffer.registrations[self.model_id]
        order = tuple(block_order)
        if not self.streaming_active or self.streamer is None or not order:
            raise RingPrefetchError('execution region requires installed streaming hooks')
        if len(set(order)) != len(order) or any(type(i) is not int or not 0 <= i < len(registration.blocks) for i in order):
            raise RingPrefetchError('invalid execution region')
        region = {'kind': kind, 'order': order, 'cursor': 0, 'root_seen': False,
                  'demand_loads': 0, 'prefetch_failures': 0}
        self._region = region
        self._executed_blocks.clear()
        try:
            self.streamer.begin_pass(self.model_id, block_order=order)
            self._prefetch_region_future(current_is_streamed=False)
            yield region
            if region['cursor'] != len(order) or (kind == 'full' and not region['root_seen']):
                raise RingPrefetchError('declared execution region did not complete')
        finally:
            self._region = None
            self.streamer._region_slots.pop(self.model_id, None)

    def _prefetch_region_future(self, *, current_is_streamed):
        region = self._region
        registration = self.ring_buffer.registrations[self.model_id]
        depth = _prefetch_lookahead(len(registration.streaming_slots))
        if not current_is_streamed:
            depth = max(1, depth)  # demand preparation, not one-slot lookahead
        future = (i for i in region['order'][region['cursor']:] if not registration.blocks[i].is_resident)
        for _, index in zip(range(depth), future):
            self.streamer.prefetch_block(self.model_id, index)

    def _prepare_resident_alias_rebinds(self, registration) -> None:
        """Cache zero-copy rebinds for resident names with streamed aliases.

        Rebinding a streamed lm_head changes the shared embedding Parameter's
        .data too. On the next pass its old slot may already hold another layer.
        Restore the resident view BEFORE that module executes, not just once
        at installation. Untied resident weights keep the existing fast path.
        """
        groups = {}
        for alias, canonical in self.registry.tied_weights.items():
            groups.setdefault(canonical, {canonical}).add(alias)
        affected = set()
        for names in groups.values():
            allocs = {n: registration.layer_allocations[n] for n in names
                      if n in registration.layer_allocations}
            if any(not a.is_resident for a in allocs.values()):
                affected.update(n for n, a in allocs.items() if a.is_resident)
        tensors = dict(self.model.named_parameters(remove_duplicate=False))
        self._resident_alias_rebinds.clear()
        for block in registration.blocks:
            bindings = []
            for name in block.param_names:
                if name not in affected:
                    continue
                a = registration.layer_allocations[name]
                view = self.ring_buffer.buffer[a.offset:a.end_offset()].view(a.dtype).view(a.shape)
                bindings.append((tensors[name], view))
            if bindings:
                self._resident_alias_rebinds[block.block_idx] = bindings
    
    def _install_param_hooks(self) -> None:
        """Retired. This path never worked.

        It resolved `self.layer_names` -- *parameter* names such as
        `transformer.h.0.attn.c_attn.weight` -- via `_get_module_by_name` and
        called `register_forward_pre_hook` on the result, which is a
        `torch.nn.Parameter` and has no such method. Every call raised
        `AttributeError`. It was reachable only when there were no blocks to
        stream, which `install_hooks` now handles directly.
        """
        raise NotImplementedError(
            "parameter-granularity ring hooks were never functional; "
            "block-granularity hooks are installed by _install_block_hooks, "
            "and a registration with no blocks needs no hooks at all"
        )
    def remove_hooks(self) -> None:
        """Remove all installed hooks."""
        for layer_name, handle in self.hook_handles.items():
            handle.remove()
        
        self.hook_handles.clear()
        self.hooks_installed = False
        logger.info("✅ Removed all hooks")

    def _retire_quiescent_to_host(self, *, resident_sources=None):
        """Reserve new host copies and retain sources through the transition."""
        from .host_memory import get_host_memory_budget
        registration = self.ring_buffer.registrations[self.model_id]
        tensors = dict(self.model.named_parameters(remove_duplicate=False))
        tensors.update(dict(self.model.named_buffers(remove_duplicate=False)))
        immutable = getattr(self.model, '_djinn_immutable_host_source', None)
        validation_ms = 0.0
        if immutable is not None:
            if resident_sources is not None:
                raise RuntimeError('RING_RETIREMENT_HOST: competing immutable source authorities')
            started = time.perf_counter()
            immutable.validate(verify_bytes=True)
            if immutable.content_digest != registration.content_digest:
                raise RuntimeError('RING_RETIREMENT_HOST: immutable source content identity differs')
            validation_ms = (time.perf_counter() - started) * 1000.0

        existing = []
        for block in registration.blocks:
            if not block.is_resident:
                if block.host_sources:
                    existing.extend(block.host_sources.values())
                elif block.host_buffer is not None:
                    existing.append(block.host_buffer)
        if immutable is not None:
            existing.extend(immutable.tensors.values())
        if resident_sources is not None:
            existing.extend(resident_sources.sources.values())
        # Logical copy size is a conservative prospective upper bound; commit
        # below charges the complete unique storages that were actually made.
        new_bytes = sum(t.numel() * t.element_size() for name, t in tensors.items()
                        if name not in registration.layer_allocations or (
                            registration.layer_allocations[name].is_resident
                            and resident_sources is None and immutable is None))
        budget = get_host_memory_budget()
        source_lease = budget.retain(
            f'retirement-sources:{id(self)}', 'retirement_sources', existing)
        try:
            lease = budget.reserve(f'retirement:{id(self)}', 'retired_weights', new_bytes)
        except BaseException:
            source_lease.release()
            raise
        committed = False
        prepared = []
        def commit_prepared():
            nonlocal committed
            lease.commit(source for _, source in prepared)
            committed = True
        try:
            receipt = self._retire_quiescent_to_host_impl(
                resident_sources=resident_sources, immutable_source=immutable,
                prepared=prepared, before_detach=commit_prepared)
        except BaseException:
            mutated = (self._retirement_mutation_started or
                       bool(resident_sources is not None and resident_sources.write_started))
            if mutated:
                # Keep both backing and reservations if any partial write or
                # binding may survive. Recovery remains a worker restart.
                retained = getattr(self.model, '_djinn_failed_retirement_host_leases', None)
                if retained is None:
                    retained = self.model._djinn_failed_retirement_host_leases = []
                retained.extend((source_lease, lease))
            else:
                lease.release()
                source_lease.release()
            raise
        assert committed
        source_lease.release()  # The committed destination lease owns these now.
        old = getattr(self.model, '_djinn_retirement_host_lease', None)
        self.model._djinn_retirement_host_lease = lease
        if old is not None:
            old.release()
        receipt['new_host_copy_reservation_bytes'] = new_bytes
        receipt['immutable_source_validation_ms'] = validation_ms
        return receipt

    def _retire_quiescent_to_host_impl(self, *, resident_sources=None,
                                     immutable_source=None, prepared=None, before_detach=None):
        """Detach this registration after the cache's live permit and CUDA fence.

        Internal bounded replay operation, not an independent quiescence proof.
        The service must exclude new work and every live model/session/state
        owner. Prepare ALL host views before mutating hooks or bindings. On a
        later failure, forward guards remain and the ring is not reclaimed.
        Immutable weights only; the streamed host images are authoritative.
        """
        registration = self.ring_buffer.registrations[self.model_id]
        if self._retired or self._region is not None:
            raise RuntimeError('RING_RETIREMENT_BUSY: retired or active execution region')
        owners = getattr(self.ring_buffer, '_bound_hook_managers', {}).get(self.model_id)
        models = getattr(self.ring_buffer, '_bound_ring_models', {}).get(self.model_id)
        if owners is None or set(owners) != {self} or models is None or set(models) != {self.model}:
            raise RuntimeError('RING_RETIREMENT_OWNERS: registration has unretired binding owners')
        if registration.blocks and len(self._export_guard_handles) != len(list(self.model.modules())):
            raise RuntimeError('RING_RETIREMENT_GUARDS: export-guard ownership is incomplete')

        tensors = dict(self.model.named_parameters(remove_duplicate=False))
        tensors.update(dict(self.model.named_buffers(remove_duplicate=False)))
        if set(registration.layer_allocations) - set(tensors):
            raise RuntimeError('RING_RETIREMENT_BINDINGS: registered tensor is missing')
        if resident_sources is not None:
            # Internal, default-inactive experiment seam. Preflight ALL retained
            # destinations before the first write to authoritative host storage.
            # The provider is held by the cache, not this replaceable manager.
            resident_sources.preflight(self, tensors)
        blocks_by_name = {name: block for block in registration.blocks for name in block.param_names}
        if prepared is None:
            prepared = []
        object_views, alias_views = {}, {}
        # Retirement's cost is dominated by page-locking the host destination,
        # not by the device copy, and the two are indistinguishable in the
        # single elapsed number the service reports. Accumulate them apart.
        import time as _time
        host_alloc_ns = device_copy_ns = 0
        resident_d2h_bytes = auxiliary_d2h_bytes = 0
        immutable_resident_source_bytes = resident_d2h_avoided_bytes = 0
        ring_storage = self.ring_buffer.buffer.untyped_storage()._cdata
        for name, tensor in tensors.items():
            allocation = registration.layer_allocations.get(name)
            canonical = registration.tied_weights.get(name, name)
            source = object_views.get(id(tensor))
            if source is None:
                source = alias_views.get(canonical)
            if source is not None:
                if allocation is not None and (source.dtype != allocation.dtype or tuple(source.shape) != tuple(allocation.shape)):
                    raise RuntimeError('RING_RETIREMENT_ALIAS: non-exact alias is unsupported')
            elif allocation is not None and not allocation.is_resident:
                block = blocks_by_name.get(name)
                slice_source = getattr(block, 'host_sources', {}).get(name)
                if slice_source is not None:
                    # Bounded host backing keeps the checkpoint's own slice,
                    # which is at least as authoritative as a concatenated copy
                    # of it.
                    if (slice_source.device.type != 'cpu'
                            or slice_source.numel() * slice_source.element_size()
                            != allocation.size_bytes):
                        raise RuntimeError('RING_RETIREMENT_HOST: streamed authoritative backing is invalid')
                    source = slice_source.view(allocation.dtype).view(allocation.shape)
                else:
                    host = getattr(block, 'host_buffer', None)
                    span = getattr(block, 'param_offsets', {}).get(name)
                    if (host is None or host.dtype != torch.uint8 or host.device.type != 'cpu'
                            or not host.is_contiguous() or host.numel() != block.total_bytes
                            or span is None or span[0] < 0 or span[1] > host.numel()
                            or span[1] - span[0] != allocation.size_bytes):
                        raise RuntimeError('RING_RETIREMENT_HOST: streamed authoritative backing is invalid')
                    source = host[span[0]:span[1]].view(allocation.dtype).view(allocation.shape)
            elif allocation is not None:
                start, end = allocation.offset, allocation.end_offset()
                if start < 0 or end > self.ring_buffer.buffer.numel():
                    raise RuntimeError('RING_RETIREMENT_HOST: resident range is invalid')
                view = self.ring_buffer.buffer[start:end].view(allocation.dtype).view(allocation.shape)
                # Preserve pinned host backing for a subsequent H2D reload.
                # A distinct destination also matters on CPU: .cpu() would keep
                # a ring alias alive and make A silently become B on reuse.
                if immutable_source is not None:
                    source = immutable_source.tensors.get(name)
                    if (source is None or source.device.type != 'cpu'
                            or source.dtype != allocation.dtype
                            or tuple(source.shape) != tuple(allocation.shape)):
                        raise RuntimeError('RING_RETIREMENT_HOST: immutable resident geometry differs')
                    immutable_resident_source_bytes += allocation.size_bytes
                    resident_d2h_avoided_bytes += allocation.size_bytes if view.is_cuda else 0
                elif resident_sources is None:
                    _t0 = _time.monotonic_ns()
                    source = torch.empty(view.shape, dtype=view.dtype, device='cpu',
                                         pin_memory=view.is_cuda)
                    _t1 = _time.monotonic_ns()
                    source.copy_(view)
                    device_copy_ns += _time.monotonic_ns() - _t1
                    host_alloc_ns += _t1 - _t0
                    resident_d2h_bytes += allocation.size_bytes if view.is_cuda else 0
                else:
                    source = resident_sources.sources[name]
                    if resident_sources.copy_back:
                        resident_sources.begin_write()
                        source.copy_(view)
                        resident_sources.copied(allocation.size_bytes)
                        resident_d2h_bytes += allocation.size_bytes if view.is_cuda else 0
            else:
                # Non-persistent buffers were never in the weight registration.
                if tensor.device.type == 'meta':
                    raise RuntimeError('RING_RETIREMENT_HOST: meta buffer cannot be preserved')
                source = tensor.detach().to(device='cpu', copy=True)
                auxiliary_d2h_bytes += tensor.numel() * tensor.element_size() if tensor.is_cuda else 0
            if source.untyped_storage()._cdata == ring_storage:
                raise RuntimeError('RING_RETIREMENT_ALIAS: host image still aliases ring storage')
            object_views[id(tensor)] = source
            alias_views[name] = source
            prepared.append((tensor, source))

        # A retained Python reference must not execute stale host/ring weights.
        # Guard submodules too, since suffix execution can bypass model.forward.
        if before_detach is not None:
            before_detach()
        if resident_sources is not None:
            resident_sources.begin_detach()
        # The first installed guard already changes execution. Record both
        # mutation and every handle immediately, including a partial traversal.
        # A failure here is permanently contained by the cache, not retryable.
        self._retirement_mutation_started = True
        guards = self.model._djinn_ring_retired_guards = []
        for module in self.model.modules():
            guards.append(module.register_forward_pre_hook(
                _refuse_retired_ring_forward, prepend=True))
        self.model._djinn_ring_retired = True
        self.remove_hooks()
        with torch.no_grad():
            for tensor, source in prepared:
                tensor.data = source
        self._resident_alias_rebinds.clear()
        self._executed_blocks.clear()
        for module, handle in self._export_guard_handles:
            handle.remove()
            module._djinn_ring_export_guard = False
        self._export_guard_handles.clear()
        self.streaming_active = False
        self._retired = True
        self.model._djinn_ring_streaming = None
        receipt = {
            'tensor_names': len(prepared),
            'unique_tensor_objects': len(object_views),
            'host_destination_alloc_ns': host_alloc_ns,
            'device_copy_ns': device_copy_ns,
            'resident_d2h_bytes': resident_d2h_bytes,
            'auxiliary_d2h_bytes': auxiliary_d2h_bytes,
            'immutable_resident_source_bytes': immutable_resident_source_bytes,
            'resident_d2h_avoided_bytes': resident_d2h_avoided_bytes,
            'host_detached': all(t.device.type == 'cpu' and t.untyped_storage()._cdata != ring_storage
                                 for t, _ in prepared),
        }
        if resident_sources is not None:
            receipt['retirement_image'] = resident_sources.receipt()
        return receipt

    def _poison_retained_retirement(self):
        """Fail closed after partial retained writes or execution-guard mutation.

        A disposable new host allocation could previously fail before detachment
        without changing authority. An opt-in retained destination cannot, and
        even reuse-only retirement can fail after its first guard install. Keep
        ring registration/backing alive; no rollback, reuse, or release occurs.
        Public execution checks the failure marker; root and submodule guards
        also refuse direct execution when failure precedes ordinary detachment.
        """
        self.model._djinn_ring_turnover_failed = True
        try:
            self._refuse_failed_execution(
                _refuse_failed_retirement_forward, _refuse_failed_retirement_call,
                '_djinn_ring_retirement_refused')
        except BaseException:
            # The original transition error remains the reported failure.
            # The permanent owner marker also refuses public cache lookup.
            logger.exception("Failed to contain retirement for %s", self.model_id)
    
    def _create_block_pre_hook(self, block_idx: int) -> Callable:
        """
        Create a forward pre-hook for a transformer block (NEW: block-granularity).
        
        This hook:
        1. Waits for the block's slot to be ready (if streamed)
        2. Binds ALL params in the block to their slot views
        3. Triggers prefetch of block_idx + 2 (2-ahead pipelining)
        """
        def pre_hook(module, inputs):
            self._assert_registration_not_poisoned()
            registration = self.ring_buffer.registrations.get(self.model_id)
            if not registration:
                raise RingPrefetchError(f"model {self.model_id!r} is no longer registered")
            
            if not 0 <= block_idx < len(registration.blocks):
                raise RingPrefetchError(f"block {block_idx} is out of range")
            
            block = registration.blocks[block_idx]
            if self._region is not None:
                region = self._region
                if region['cursor'] >= len(region['order']) or region['order'][region['cursor']] != block_idx:
                    raise RingPrefetchError(f'block {block_idx} violates declared execution order')
                region['cursor'] += 1
            
            self._executed_blocks.add(block_idx)
            
            # Most resident bindings are permanent. A streamed alias can change
            # the shared Parameter's .data, so restore those cached views first.
            if block.is_resident:
                for tensor, view in self._resident_alias_rebinds.get(block_idx, ()):
                    tensor.data = view
                if self._region is not None:
                    self._prefetch_region_future(current_is_streamed=False)
                    return
                # Trigger prefetch of next streamed block
                if self.streamer is not None:
                    # Find next streamed block
                    for next_idx in range(block_idx + 1, len(registration.blocks)):
                        if next_idx in self._executed_blocks:
                            continue
                        next_block = registration.blocks[next_idx]
                        if not next_block.is_resident:
                            self.streamer.prefetch_block(self.model_id, next_idx)
                            break
                return
            
            # Block is streamed - get its slot
            slot_id = registration.block_to_slot.get(block_idx)
            if slot_id is None:
                if self._region is not None:
                    self._region['demand_loads'] += 1
                (logger.debug if self._region is not None else logger.error)(
                    f"Streamed block {block_idx} ({block.block_name}) not prefetched! "
                    f"Loading on demand (expected with zero lookahead)."
                )
                # Emergency fallback: trigger synchronous prefetch
                if self.streamer is not None:
                    self.streamer.prefetch_block(self.model_id, block_idx)
                    slot_id = registration.block_to_slot.get(block_idx)
                
                if slot_id is None:
                    raise RingPrefetchError(f"fallback did not supply block {block_idx}")

            if (not 0 <= slot_id < len(registration.streaming_slots)
                    or registration.streaming_slots[slot_id].current_block_idx != block_idx):
                raise RingPrefetchError(f"block {block_idx} has a stale slot mapping")
            
            slot = registration.streaming_slots[slot_id]
            
            # Wait for prefetch to complete (GPU-side sync)
            if slot.ready_event is not None:
                torch.cuda.current_stream().wait_event(slot.ready_event)
            
            # Bind ALL params in this block to their slot views.
            #
            # M1 integrity: a failure anywhere in this loop leaves the parameter
            # pointing at stale/placeholder data (the previous occupant of the
            # reused slot, or the 1-element streaming placeholder) and produces
            # SILENT wrong output -- the forward completes without error but the
            # weights are garbage. This path therefore MUST fail loudly. The
            # previous code logged and continued (a swallowed parameter-binding
            # error); it is replaced by hard failures so a mis-binding aborts the
            # forward with a diagnosable error instead of corrupting the result.
            for param_name, (start_offset, end_offset) in block.param_offsets.items():
                param = self._get_param_by_name(self.model, param_name)
                if param is None:
                    raise RuntimeError(
                        f"Ring-buffer bind failed: streamed block {block_idx} "
                        f"({block.block_name}) declares param '{param_name}' but it "
                        f"is not present in the model; the block would run with "
                        f"stale weights and silently corrupt output."
                    )

                allocation = registration.layer_allocations.get(param_name)
                if allocation is None:
                    raise RuntimeError(
                        f"Ring-buffer bind failed: no allocation recorded for "
                        f"streamed param '{param_name}' in block {block_idx} "
                        f"({block.block_name}); cannot rebind it to its slot view, "
                        f"so it would silently use stale weights."
                    )

                try:
                    # Create view into slot at the param's offset and redirect
                    # param data (O(1) pointer update).
                    param_view = self.ring_buffer.buffer[
                        slot.offset + start_offset : slot.offset + end_offset
                    ].view(allocation.dtype).view(allocation.shape)
                    param.data = param_view
                except Exception as e:
                    raise RuntimeError(
                        f"Ring-buffer bind failed for param '{param_name}' in block "
                        f"{block_idx} ({block.block_name}): "
                        f"slot.offset={slot.offset} range=[{start_offset},{end_offset}] "
                        f"dtype={allocation.dtype} shape={tuple(allocation.shape)}. "
                        f"Binding was aborted rather than silently using stale "
                        f"weights."
                    ) from e
            
            # Prefetch the next streamed blocks in STREAMED order.
            #
            # This used to queue `block_idx + 2` and give up if that block was
            # resident. Streamed blocks are stride-3 on GPT-2, so `+2` almost
            # always landed on a resident block, nothing was queued, and every
            # streamed block fell back to a synchronous load (2,816 times in one
            # gpt2-xl run).
            #
            # Running ahead is only safe now that slots are assigned by streamed
            # ordinal (ModelRegistration.slot_for_block). Under the old
            # `block_idx % num_slots` mapping, adjacent streamed blocks shared a
            # slot, so prefetching ahead overwrote the block that was still
            # binding and produced non-deterministic logits. Depth is capped at
            # slots-1 so the block currently binding can never be evicted.
            if self._region is not None:
                self._prefetch_region_future(current_is_streamed=True)
            elif self.streamer is not None:
                lookahead = _prefetch_lookahead(len(registration.streaming_slots))
                queued = 0
                if lookahead <= 0:
                    return  # pool too small to prefetch without self-eviction
                for next_idx in range(block_idx + 1, len(registration.blocks)):
                    if (registration.blocks[next_idx].is_resident
                            or next_idx in self._executed_blocks):
                        continue
                    try:
                        self.streamer.prefetch_block(self.model_id, next_idx)
                    except Exception as e:
                        logger.warning(f"Prefetch failed for block {next_idx}: {e}")
                        break
                    queued += 1
                    if queued >= lookahead:
                        break
        
        return pre_hook
    
    def _create_block_post_hook(self, block_idx: int) -> Callable:
        """
        Create a forward post-hook for a transformer block.
        
        Records slot.done_event on the compute stream after the block's forward
        has finished READING its weights. A subsequent prefetch into the same
        slot waits on this event before overwriting it (write-after-read guard).
        Resident blocks own no slot, so this is a no-op for them.
        """
        def post_hook(module, inputs, output):
            if self.streamer is None:
                return
            
            registration = self.ring_buffer.registrations.get(self.model_id)
            if not registration:
                return
            
            if block_idx >= len(registration.blocks):
                return
            
            if registration.blocks[block_idx].is_resident:
                return
            
            self.streamer.record_block_done(self.model_id, block_idx)
        
        return post_hook
    
    def _create_pre_hook(self, layer_name: str, layer_idx: int) -> Callable:
        """
        Create a forward pre-hook for a layer.
        
        This hook redirects module.weight to point to the ring buffer view
        before the forward pass executes. Handles both:
        - Resident layers: bind directly to fixed view
        - Streamed layers: wait for prefetch and bind to slot view
        
        For async pipelining, the hook also triggers prefetch of next layer.
        """
        def pre_hook(module, inputs):
            # Get model registration from ring buffer
            if self.model_id not in self.ring_buffer.registrations:
                logger.warning(f"Model {self.model_id} not registered in ring buffer")
                return
            
            registration = self.ring_buffer.registrations[self.model_id]
            
            # Find the weight parameter name for this layer
            # For most layers, it's just 'weight', but check all parameters
            weight_param_name = None
            for param_name in ['weight', 'weight_g', 'weight_v']:
                if hasattr(module, param_name) and getattr(module, param_name) is not None:
                    weight_param_name = param_name
                    break
            
            if weight_param_name is None:
                # No weight parameter to redirect
                return
            
            # Get the full parameter name (layer_name.weight)
            full_param_name = f"{layer_name}.{weight_param_name}" if layer_name else weight_param_name
            
            # Check if this weight is in the ring buffer
            if full_param_name in registration.layer_allocations:
                allocation = registration.layer_allocations[full_param_name]
                
                # Determine if this is a resident or streamed layer
                if allocation.is_resident:
                    # Resident layer: bind directly to fixed view
                    weight_view = self.ring_buffer.buffer[
                        allocation.offset : allocation.end_offset()
                    ].view(allocation.dtype).view(allocation.shape)
                else:
                    # Streamed layer: wait for prefetch and bind to slot
                    slot_id = registration.layer_to_slot.get(full_param_name)
                    if slot_id is None:
                        logger.error(
                            f"Streamed layer {full_param_name} not prefetched! "
                            f"This should not happen - prefetch should be triggered by previous layer."
                        )
                        # Emergency fallback: trigger synchronous prefetch
                        if self.streamer is not None:
                            self.streamer.prefetch_layer(
                                model_id=self.model_id,
                                layer_idx=layer_idx,
                                layer_name=full_param_name
                            )
                            slot_id = registration.layer_to_slot.get(full_param_name)
                        
                        if slot_id is None:
                            logger.error(f"Failed to prefetch {full_param_name}, skipping weight redirect")
                            return
                    
                    slot = registration.streaming_slots[slot_id]
                    
                    # Wait for prefetch to complete (GPU-side, no CPU blocking)
                    if slot.ready_event is not None:
                        torch.cuda.current_stream().wait_event(slot.ready_event)
                    
                    # Bind to slot view
                    weight_view = self.ring_buffer.buffer[
                        slot.offset : slot.offset + allocation.size_bytes
                    ].view(allocation.dtype).view(allocation.shape)
                
                # Redirect module's weight to point to ring buffer view.
                # Reuse the existing Parameter object and rebind its storage via
                # .data (an O(1) pointer update) instead of allocating a brand-new
                # nn.Parameter on every forward pass. requires_grad is carried by
                # the existing Parameter, so semantics are preserved.
                original_weight = getattr(module, weight_param_name)
                if isinstance(original_weight, torch.nn.Parameter):
                    original_weight.data = weight_view
                else:
                    setattr(module, weight_param_name, torch.nn.Parameter(
                        weight_view,
                        requires_grad=bool(getattr(original_weight, 'requires_grad', False))
                    ))
                
                # If streamer exists, trigger prefetch of next module's weights
                # We use module names here because hooks operate on modules
                if self.streamer is not None and layer_idx + 1 < len(self.layer_names):
                    next_module_name = self.layer_names[layer_idx + 1]
                    # Async prefetch all params of next module (non-blocking)
                    # The streamer will use module_to_params mapping to find all params
                    try:
                        self.streamer.prefetch_layer(
                            model_id=self.model_id,
                            layer_idx=layer_idx + 1,
                            layer_name=next_module_name  # This is a module name
                        )
                    except Exception as e:
                        logger.warning(f"Prefetch failed for {next_module_name}: {e}")
        
        return pre_hook
    
    def _extract_layer_names(self, model: nn.Module) -> List[str]:
        """
        Extract layer names from model by looking for weight parameters.
        
        Returns list of named parameters that have weights (typically
        linear/conv layers).
        """
        layer_names = []
        for name, module in model.named_modules():
            if hasattr(module, 'weight') and module.weight is not None:
                layer_names.append(name)
        return layer_names
    
    def _get_module_by_name(
        self,
        model: nn.Module,
        module_name: str
    ) -> Optional[nn.Module]:
        """Get a module by its dotted name."""
        parts = module_name.split('.')
        module = model
        
        for part in parts:
            if hasattr(module, part):
                module = getattr(module, part)
            else:
                return None
        
        return module
    
    def _get_param_by_name(
        self,
        model: nn.Module,
        param_name: str
    ) -> Optional[torch.nn.Parameter]:
        """Get a parameter by its dotted name."""
        parts = param_name.split('.')
        obj = model
        
        for part in parts:
            if hasattr(obj, part):
                obj = getattr(obj, part)
            else:
                return None
        
        if isinstance(obj, torch.nn.Parameter):
            return obj
        
        return None


def install_ring_buffer_hooks(
    model: nn.Module,
    ring_buffer,
    model_id: str,
    streamer=None,
    layer_names: Optional[List[str]] = None,
) -> RingBufferHookManager:
    """
    Install ring buffer hooks on a model.
    
    This enables automatic weight redirection from ring buffer during
    forward passes. Hooks run in pre-forward phase to redirect weights
    before computation.
    
    Args:
        model: PyTorch model
        ring_buffer: WeightRingBuffer instance
        model_id: Model ID (must be pre-registered with ring_buffer)
        streamer: WeightStreamer for async prefetching (optional)
        layer_names: Explicit layer names (if None, infers from model)
    
    Returns:
        RingBufferHookManager instance (can be used to remove hooks later)
    
    Example:
        ring_buffer = WeightRingBuffer(capacity_bytes=48*1024**3)
        ring_buffer.register_model('llama', model.state_dict())
        
        hook_mgr = install_ring_buffer_hooks(
            model,
            ring_buffer=ring_buffer,
            model_id='llama'
        )
        
        # Hooks now active
        output = model.forward(input)
        
        # Remove hooks when done
        hook_mgr.remove_hooks()
    """
    manager = RingBufferHookManager(
        model,
        ring_buffer=ring_buffer,
        model_id=model_id,
        streamer=streamer,
        layer_names=layer_names,
    )
    
    manager.install_hooks()
    return manager


def uninstall_ring_buffer_hooks(hook_manager: RingBufferHookManager) -> None:
    """Remove ring buffer hooks from a model."""
    hook_manager.remove_hooks()
