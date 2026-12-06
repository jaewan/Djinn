"""Bounded region specialization; never owns tensors, handles or custody."""
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
import threading

import torch
from djinn.core.remote_tensor_contract import (
    MAX_REGION_IR_BYTES, REMOTE_CALL_POLICY, normalize_remote_group_nodes,
)
from djinn.core.remote_tensor_region import (
    REGION_SCHEMA, framework_abi_version, rewrite_references,
)


@dataclass(frozen=True)
class RegionCacheEntry:
    """Cold-certified metadata and optional tensor-free executable code."""

    metadata: tuple
    ir_bytes: int
    executable: object | None = None
    call_policy: str = REMOTE_CALL_POLICY


def region_key(nodes, region):
    nodes = normalize_remote_group_nodes(nodes)
    names = {}
    for i, h in enumerate(region["inputs"]):
        names.setdefault(h, f"input:{i}")
    normalized = []
    for i, node in enumerate(nodes):
        args = rewrite_references(node["args"], names.__getitem__)
        kwargs = rewrite_references(node["kwargs"], names.__getitem__)
        for j, h in enumerate(node["outputs"]):
            names[h] = f"node:{i}:{j}"
        normalized.append(dict(operator=node["operator"], args=args, kwargs=kwargs,
                               outputs=[names[h] for h in node["outputs"]]))
    canonical = json.dumps(dict(nodes=normalized, guards=region["guards"],
        exports=[names[h] for h in region["exports"]], device=region["device"],
        effect=region["effect"], schema=REGION_SCHEMA,
        torch=framework_abi_version(), call_policy=REMOTE_CALL_POLICY),
        sort_keys=True, separators=(",", ":"))
    encoded = canonical.encode()
    if len(encoded) > MAX_REGION_IR_BYTES:
        raise ValueError("normalized region IR exceeds cache profile")
    return "sha256:" + hashlib.sha256(encoded).hexdigest(), len(encoded)


class RegionMetadataCache:
    def __init__(self, enabled=True, max_entries=64, max_bytes=2 * 1024**2):
        if (type(max_entries) is not int or max_entries <= 0
                or type(max_bytes) is not int or max_bytes <= 0):
            raise ValueError("region metadata cache limits must be positive integers")
        self.enabled = enabled
        self.max_entries, self.max_bytes = max_entries, max_bytes
        self.entries = OrderedDict()
        self.bytes = self.hits = self.misses = 0
        self.lock = threading.Lock()

    def get(self, key):
        with self.lock:
            if self.enabled and key in self.entries:
                entry = self.entries[key][0]
                if (getattr(entry, "call_policy", None) != REMOTE_CALL_POLICY
                        or (entry.executable is not None and
                            getattr(entry.executable, "call_policy", None) != REMOTE_CALL_POLICY)):
                    self.misses += 1
                    return None
                self.hits += 1
                self.entries.move_to_end(key)
                return self.entries[key][0]
            self.misses += 1
            return None

    def put(self, key, metadata, *, ir_bytes, executable=None):
        # Bound both count and encoded key/metadata budget. This charge is not
        # a measurement of Python heap RSS. Executable entries are generated
        # FX code with no parameters or buffers; the fixed code charge keeps
        # their count materially below the metadata-only limit.
        if type(ir_bytes) is not int or not 0 < ir_bytes <= MAX_REGION_IR_BYTES:
            raise ValueError("invalid region IR charge")
        charge = len(key.encode()) + ir_bytes + 512 * len(metadata)
        if executable is not None:
            charge += 65536 + 512 * executable.graph_nodes
            charge += getattr(executable, "input_guard_charge_bytes", 0)
            geometry = getattr(executable, "observation_geometry", None)
            if geometry is not None:
                charge += len(json.dumps(geometry).encode())
        if not self.enabled or len(key) > 65536 or charge > self.max_bytes:
            return False
        entry = RegionCacheEntry(tuple(metadata), ir_bytes, executable)
        with self.lock:
            if key in self.entries:
                _, previous = self.entries.pop(key)
                self.bytes -= previous
            while self.entries and (len(self.entries) >= self.max_entries or self.bytes + charge > self.max_bytes):
                _, (_, old_charge) = self.entries.popitem(last=False)
                self.bytes -= old_charge
            self.entries[key] = (entry, charge)
            self.bytes += charge
        return True

    def stats(self):
        with self.lock:
            bounds = [sum(item.output_bytes for item in entry.metadata)
                      for entry, _charge in self.entries.values()]
            return dict(enabled=self.enabled, entries=len(self.entries),
                        metadata_charge_bytes=self.bytes, hits=self.hits, misses=self.misses,
                        executable_entries=sum(
                            entry.executable is not None
                            for entry, _charge in self.entries.values()
                        ),
                        max_ir_bytes=max(
                            (entry.ir_bytes for entry, _charge in self.entries.values()),
                            default=0,
                        ),
                        max_region_allocation_upper_bound_bytes=max(bounds, default=0),
                        max_executable_allocation_bound_bytes=max(
                            (
                                entry.executable.allocation_upper_bound_bytes
                                for entry, _charge in self.entries.values()
                                if entry.executable is not None
                            ),
                            default=0,
                        ))
