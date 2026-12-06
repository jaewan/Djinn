"""Alias-preserving placement adapter over existing PersistentStateStore movers.

Exact request holds belong to RemoteTensorRuntime, not to a second manager.
Methods run under its GPU guard in a joined worker and hold its metadata lock.
"""

import torch
from .persistent_state_store import PersistentStateStore, StatePlacementPublicationError


class PlacementRefused(RuntimeError):
    """Restore refused with the prior host backing still authoritative."""


class RemoteTensorResidency:
    def __init__(self, runtime):
        self.runtime = runtime
        self.store = PersistentStateStore(
            device=runtime.device, session_manager=None, host_capacity_bytes=runtime.host_capacity_bytes
        )
        self.parked = set()

    def _prepare_rebind(self, storage, flat, *, parked):
        """Build the complete affected alias closure without changing live state."""
        runtime = self.runtime
        replacements = []
        shared = runtime.shared.get(storage)
        shared_owners = shared[1] if shared is not None else None
        for record in runtime.sessions.values():
            if shared_owners is not None and id(record.lease) not in shared_owners:
                continue
            # The existing version table already records owned logical storage;
            # do not walk unrelated tenants' handle inventories to find owners.
            if storage not in record.versions:
                continue
            table = dict(record.handles)
            for handle, (sid, value) in table.items():
                if sid == storage:
                    table[handle] = (sid, flat.as_strided(value.shape, value.stride(), value.storage_offset()))
            replacements.append((record, table))
        if shared is not None:
            value, owners = shared
            shared = (flat.as_strided(value.shape, value.stride(), value.storage_offset()), owners)
        membership = self.parked | {storage} if parked else self.parked - {storage}

        def install():
            # Only prebuilt references cross the store's serialized commit.
            for record, table in replacements:
                record.handles = table
            if shared is not None:
                runtime.shared[storage] = shared
            self.parked = membership
        return install

    def has_retained_backing(self):
        return self.store.has_retained_backing()

    def resident_backings(self):
        return self.store.retained_resident_backings()

    def restore(self, storage):
        if not self.store.has_retained_backing(storage):
            return
        try:
            delta = self.store.get_parked_size_bytes(storage)
            if delta > 0:
                self.runtime._check_worker_capacity(self.runtime.resident_bytes(), delta)
            self.store._restore_adopted_backing(
                state_id=storage, session_id=storage,
                prepare_placement=lambda flat: self._prepare_rebind(storage, flat, parked=False),
            )
        except Exception as error:
            from .completion_safe_launch import assert_gpu_completion_known
            assert_gpu_completion_known()
            # Only a still-parked entry proves refusal before the store's
            # placement swap. Other failures retain unknown placement status.
            if (not isinstance(error, StatePlacementPublicationError)
                    and self.store.get_parked_size_bytes(storage) > 0):
                raise PlacementRefused(str(error)) from error
            raise
        self.store.release(state_id=storage, session_id=storage)

    def release(self, storage):
        # Actual entries retain custody even if a prior alias installation did
        # not reach the parked-set assignment. Prepare membership before release.
        membership = self.parked - {storage}
        self.store.release(state_id=storage, session_id=storage)
        self.parked = membership

    def release_record(self, record):
        """Retire leaf backing before the caller removes this exact record."""
        runtime = self.runtime
        private = {sid for sid, _ in record.handles.values()} - record.shared
        shared = tuple(record.shared)
        # Run every fallible leaf retirement before changing shared ownership.
        for storage in private:
            self.release(storage)
        for storage in shared:
            _, owners = runtime.shared[storage]
            if owners == {id(record.lease)}:
                self.release(storage)
        for storage in shared:
            _, owners = runtime.shared[storage]
            owners.discard(id(record.lease))
            if not owners:
                runtime._remove_shared(storage)

    def dependency_storages(self, record, request, *, validated_upload=None, transient_input_handle=None):
        """Resolve external storage dependencies before any placement mutation.

        Group temporaries may reference only earlier outputs; their inputs have
        already contributed external dependencies. No tensor data is read.
        Explicit restore remains whole-session placement.
        """
        from djinn.core.remote_tensor_contract import decode_tree, normalize_remote_operator_call, validate_remote_upload
        op = request.get("op")
        if op == "restore":
            return {sid for sid, _ in record.handles.values()}
        if op == "park":
            return set()
        dependencies = set()
        produced = set()
        def reference(handle):
            if type(handle) is not str:
                raise ValueError("invalid tensor dependency reference")
            if handle in record.handles:
                dependencies.add(record.handles[handle][0])
            elif handle not in produced:
                raise ValueError("stale, foreign, or forward tensor dependency")
            return None
        def inputs(node):
            _, args_tree, kwargs_tree = normalize_remote_operator_call(
                node["operator"], node["args"], node["kwargs"])
            args = decode_tree(args_tree, reference, device=self.runtime.device)
            kwargs = decode_tree(kwargs_tree, reference, device=self.runtime.device)
            if type(args) is not tuple or type(kwargs) is not dict:
                raise ValueError("invalid operator arguments")
        if op == "materialize":
            reference(request.get("handle"))
        elif op == "execute":
            inputs(request)
        elif op == "observe_many":
            invocations = request.get("invocations")
            if type(invocations) is not list:
                raise ValueError("invalid region invocation dependencies")
            for handles in invocations:
                if type(handles) is not list:
                    raise ValueError("invalid region invocation dependencies")
                for handle in handles:
                    reference(handle)
        elif op in ("group", "phase", "observe"):
            if op == "phase":
                # Terminal observation may reference an existing handle unused
                # by every node; its backing must still be restored first.
                reference(request.get("materialize_handle"))
            if request.get("region_plan_key") is not None:
                region = request.get("region")
                if type(region) is not dict or type(region.get("inputs")) is not list:
                    raise ValueError("invalid cached region dependencies")
                for handle in region["inputs"]:
                    if transient_input_handle is None or handle != transient_input_handle:
                        reference(handle)
            else:
                from .remote_tensor_groups import validate_group_request
                def group_inputs(node, earlier_outputs):
                    produced.clear()
                    produced.update(earlier_outputs)
                    inputs(node)
                validate_group_request(
                    self.runtime, record, request, inspect_inputs=group_inputs
                )
        elif op == "upload":
            _, _, _, shared_key = (validate_remote_upload(request, self.runtime.max_bytes)
                                   if validated_upload is None else validated_upload)
            if shared_key is not None:
                dependencies.add(shared_key)
        return dependencies

    def needs_restore(self, record, request, *, validated_upload=None, transient_input_handle=None):
        """Restore only referenced backing, not unrelated parked session state."""
        with self.runtime.lock:
            return any(storage in self.parked or self.store.has_retained_backing(storage) for storage in
                       self.dependency_storages(record, request, validated_upload=validated_upload,
                                                transient_input_handle=transient_input_handle))

    def terminal_park_plan(self, record, *, handles=None):
        """Snapshot exact resident backing this owner's terminal park can move."""
        with self.runtime.lock:
            own = {sid: value for sid, value in
                   (record.handles if handles is None else handles).values()}
            result = {}
            for storage, value in own.items():
                if self.store.retained_placement_state(storage) == 'parked':
                    continue
                if storage in self.runtime.shared and any(
                    owner is not record and not owner.idle
                    and any(sid == storage for sid, _ in owner.handles.values())
                    for owner in self.runtime.sessions.values()
                ):
                    continue
                result[storage] = value.untyped_storage().nbytes()
            return result

    def terminal_park_reservation(self, record, reserved_bytes):
        """Validate the current exact park set against admitted phase headroom.

        Ownership stays with the output lease until each completed host copy is
        published by the persistent store. This makes a failure before or
        during the off-thread park body ordinary lease rollback rather than an
        orphaned persistent quota charge.
        """
        plan = self.terminal_park_plan(record)
        total = sum(plan.values())
        if total > reserved_bytes:
            raise RuntimeError("terminal park exceeded its admitted host bound")
        return frozenset(plan)

    def prepare(self, record, request, *, reserved_state_ids=(), reservation_lease=None,
                validated_upload=None, transient_input_handle=None):
        with self.runtime.lock:
            op = request["op"]
            if op != "park":
                storages = self.dependency_storages(record, request, validated_upload=validated_upload,
                                                    transient_input_handle=transient_input_handle)
                record.idle = False
                for storage in sorted(storages):
                    self.restore(storage)
                return dict(phase="resident", failed_storages=[])
            record.idle = True
            own = {sid for sid, _ in record.handles.values()}
            failures = []
            moved = 0
            blocked = []
            for storage in sorted(own):
                if storage in self.runtime.shared and any(
                    not owner.idle and any(sid == storage for sid, _ in owner.handles.values())
                    for owner in self.runtime.sessions.values()
                ):
                    blocked.append(storage)
                    continue
                placement = self.store.retained_placement_state(storage)
                # Recovery during park must never allocate a device target.
                # A resident entry can rebind with delta zero; a parked entry
                # goes straight to metadata-only publication below.
                if placement == 'resident':
                    self.restore(storage)
                elif placement not in (None, 'parked'):
                    raise RuntimeError('unrecognized retained placement')
                value = next(value for sid, value in record.handles.values() if sid == storage)
                flat = value.as_strided((value.untyped_storage().nbytes() // value.element_size(),), (1,), 0)
                # Construct all descriptor geometry before committing the move.
                meta = torch.empty(flat.numel(), dtype=flat.dtype, device="meta")
                install = self._prepare_rebind(storage, meta, parked=True)
                if placement != 'parked':
                    self.store._adopt_completed_backing(state_id=storage, session_id=storage, tensor=flat)
                try:
                    self.store._park_adopted_backing(
                        state_id=storage, session_id=storage, install_placement=install,
                        reservation_lease=(reservation_lease if storage in reserved_state_ids else None),
                    )
                except StatePlacementPublicationError:
                    raise
                except Exception as error:
                    from .completion_safe_launch import assert_gpu_completion_known
                    assert_gpu_completion_known()
                    # Even constructing the explanatory publication exception
                    # can fail under allocation pressure. Actual placement,
                    # rather than exception type or the parked cache, decides
                    # whether this entry is still ordinary resident staging.
                    if self.store.retained_placement_state(storage) != 'resident':
                        raise
                    self.store.release(state_id=storage, session_id=storage)
                    failures.append(dict(state_id=storage, error=str(error)))
                    continue
                if placement != 'parked':
                    moved += flat.numel() * flat.element_size()
                # Do not retain obsolete device roots across the next storage.
                value = flat = install = None
            return dict(phase="idle", moved_bytes=moved, blocked_shared=blocked, failed_storages=failures)
