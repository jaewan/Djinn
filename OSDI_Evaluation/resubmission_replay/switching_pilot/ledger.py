"""Lossless observer-copy transport/storage; no model, policy or timer changes.

The old worker constructs the same full metadata snapshot. Only its local
observer connection sends append-only copy deltas. The client validates their
prefix/hash/source/totals and exposes immutable prefix views to the unchanged
client algorithm. Each copy dictionary is retained once, never once per visit.
"""
from collections.abc import Sequence
import hashlib
import json
from types import MappingProxyType

DELTA = "r9ad-copy-ledger-delta/1"
REFERENCE = "r9ad-copy-ledger-prefix/1"
FIELDS = {"role", "direction", "bytes", "operation", "source_device", "target_device",
          "start_ns", "end_ns", "completion"}
TOTAL_KEYS = ("weight_h2d_bytes", "weight_d2h_bytes", "buffer_h2d_bytes", "buffer_d2h_bytes")


def signature(event):
    if not isinstance(event, dict) or set(event) != FIELDS:
        raise ValueError("copy event fields changed")
    if (event["role"] not in {"weight", "buffer"} or event["direction"] not in {"h2d", "d2h"}
            or type(event["bytes"]) is not int or event["bytes"] <= 0
            or type(event["start_ns"]) is not int or type(event["end_ns"]) is not int
            or not 0 <= event["start_ns"] < event["end_ns"]
            or any(not isinstance(event[k], str) for k in ("operation", "source_device", "target_device", "completion"))):
        raise ValueError("copy event values invalid")
    return tuple((key, event[key]) for key in sorted(event))


def encoded(event):
    signature(event)
    return json.dumps(event, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def owner(snapshot):
    result = (snapshot["worker_pid"], snapshot["worker_start_ticks"])
    if any(type(v) is not int or v <= 0 for v in result):
        raise ValueError("actual observer process identity required")
    return result


class Prefix(Sequence):
    def __init__(self, events, count, digest):
        self.events, self.count, self.digest = events, count, digest
    def __len__(self):
        return self.count
    def __getitem__(self, key):
        if isinstance(key, slice):
            return [MappingProxyType(self.events[i]) for i in range(*key.indices(self.count))]
        if key < 0:
            key += self.count
        if not 0 <= key < self.count:
            raise IndexError(key)
        return MappingProxyType(self.events[key])
    def __eq__(self, other):
        return isinstance(other, Sequence) and len(other) == self.count and all(a == b for a, b in zip(self, other))


class Encoder:
    def __init__(self):
        self.signatures, self.hash, self.identity = [], hashlib.sha256(), None
        self.frames, self.delta_events, self.logical_history_events = 0, 0, 0
    def snapshot(self, value):
        result, candidate = self.prepare(value)
        self.commit(candidate)
        return result
    def prepare(self, value):
        identity = owner(value)
        if self.identity is not None and identity != self.identity:
            raise ValueError("observer worker changed")
        events = value["copy_events"]
        if not isinstance(events, list) or type(value["copy_count"]) is not int or value["copy_count"] != len(events):
            raise ValueError("copy history/count mismatch")
        offset = len(self.signatures)
        if len(events) < offset or any(signature(event) != known for event, known in zip(events, self.signatures)):
            raise ValueError("observer copy prefix rewritten/truncated")
        before = self.hash.hexdigest()
        new = events[offset:]
        signatures, candidate_hash = [], self.hash.copy()
        for event in new:
            signatures.append(signature(event))
            candidate_hash.update(encoded(event))
        result = {**value, "copy_events": {"schema": DELTA, "frame": self.frames,
            "offset": offset, "prefix_sha256": before, "total": len(events), "suffix": new,
            "sha256": candidate_hash.hexdigest(), "worker": list(identity)}}
        return result, (signatures, candidate_hash, identity, len(events))
    def commit(self, candidate):
        signatures, self.hash, self.identity, history_length = candidate
        self.signatures.extend(signatures)
        self.frames += 1
        self.delta_events += len(signatures)
        self.logical_history_events += history_length


class Decoder:
    def __init__(self):
        self.events, self.hash, self.identity = [], hashlib.sha256(), None
        self.totals = dict.fromkeys(TOTAL_KEYS, 0)
        self.frames, self.delta_events = 0, 0
        self.prefix_hashes = {0: self.hash.hexdigest()}
    def snapshot(self, value):
        frame = value["copy_events"]
        identity = owner(value)
        if (not isinstance(frame, dict) or frame.get("schema") != DELTA
                or set(frame) != {"schema", "frame", "offset", "prefix_sha256", "total", "suffix", "sha256", "worker"}
                or any(type(frame[k]) is not int or frame[k] < 0 for k in ("frame", "offset", "total"))
                or type(value["copy_count"]) is not int or value["copy_count"] < 0
                or frame["frame"] != self.frames
                or self.identity is not None and identity != self.identity
                or frame["worker"] != list(identity)
                or frame["offset"] != len(self.events) or frame["prefix_sha256"] != self.hash.hexdigest()
                or not isinstance(frame["suffix"], list)
                or frame["total"] != frame["offset"] + len(frame["suffix"])
                or value["copy_count"] != frame["total"]):
            raise ValueError("copy delta skipped/replayed/foreign or malformed")
        candidate_hash, candidate_totals = self.hash.copy(), dict(self.totals)
        for event in frame["suffix"]:
            candidate_hash.update(encoded(event))
            candidate_totals[event["role"] + "_" + event["direction"] + "_bytes"] += event["bytes"]
        if candidate_hash.hexdigest() != frame["sha256"] or candidate_totals != value["copy_totals"]:
            raise ValueError("copy delta hash/totals contradiction")
        # Own each NEW dictionary exactly once; prior transport frames cannot
        # mutate a historical prefix after this ownership boundary.
        self.events.extend(dict(event) for event in frame["suffix"])
        self.hash, self.totals, self.identity = candidate_hash, candidate_totals, identity
        self.frames += 1
        self.delta_events += len(frame["suffix"])
        self.prefix_hashes[len(self.events)] = self.hash.hexdigest()
        return {**value, "copy_events": Prefix(self.events, len(self.events), self.hash.hexdigest())}
    def artifact(self):
        actual = hashlib.sha256()
        for event in self.events:
            actual.update(encoded(event))
        if actual.hexdigest() != self.hash.hexdigest():
            raise ValueError("decoded ledger mutated after observation")
        return {"schema": DELTA, "worker": list(self.identity) if self.identity else None,
            "events": self.events, "sha256": actual.hexdigest(), "totals": self.totals,
            "frames": self.frames, "transmitted_copy_events": self.delta_events,
            "wire_repeats_full_history": False}


def normalize(value):
    if isinstance(value, Prefix):
        return {"schema": REFERENCE, "ledger_file": "copy_ledger.json", "count": len(value), "sha256": value.digest}
    if isinstance(value, dict):
        return {key: normalize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [normalize(item) for item in value]
    return value


def resolver(artifact):
    events, running, hashes = artifact["events"], hashlib.sha256(), {}
    totals = dict.fromkeys(TOTAL_KEYS, 0)
    hashes[0] = running.hexdigest()
    for index, event in enumerate(events, 1):
        running.update(encoded(event))
        hashes[index] = running.hexdigest()
        totals[event["role"] + "_" + event["direction"] + "_bytes"] += event["bytes"]
    if (artifact["schema"] != DELTA or running.hexdigest() != artifact["sha256"]
            or totals != artifact["totals"] or artifact["transmitted_copy_events"] != len(events)
            or artifact["wire_repeats_full_history"] is not False):
        raise ValueError("saved copy ledger corrupted")
    def restore(value):
        if isinstance(value, dict) and value.get("schema") == REFERENCE:
            if (set(value) != {"schema", "ledger_file", "count", "sha256"}
                    or value["ledger_file"] != "copy_ledger.json"
                    or type(value["count"]) is not int or value["count"] not in hashes
                    or value["sha256"] != hashes[value["count"]]):
                raise ValueError("invalid saved copy-prefix reference")
            return Prefix(events, value["count"], value["sha256"])
        if isinstance(value, dict):
            return {key: restore(item) for key, item in value.items()}
        if isinstance(value, list):
            return [restore(item) for item in value]
        return value
    return restore


class SendingConnection:
    def __init__(self, raw, encoder):
        self.raw, self.encoder = raw, encoder
    def send(self, value):
        if value.get("ok") is True and isinstance(value.get("result"), dict) and "copy_events" in value["result"]:
            result, candidate = self.encoder.prepare(value["result"])
            response = self.raw.send({**value, "result": result})
            # A failed/partially delivered send terminates the capture. Never
            # relabel an attempted send as transmitted or retry it here.
            self.encoder.commit(candidate)
            return response
        return self.raw.send(value)
    def recv(self):
        return self.raw.recv()
    def __enter__(self):
        self.raw.__enter__()
        return self
    def __exit__(self, *args):
        return self.raw.__exit__(*args)


class SendingListener:
    def __init__(self, raw, encoder):
        self.raw, self.encoder = raw, encoder
    def __enter__(self):
        self.raw.__enter__()
        return self
    def __exit__(self, *args):
        return self.raw.__exit__(*args)
    def accept(self):
        return SendingConnection(self.raw.accept(), self.encoder)


class ReceivingConnection:
    def __init__(self, raw, decoder):
        self.raw, self.decoder = raw, decoder
    def send(self, value):
        return self.raw.send(value)
    def recv(self):
        value = self.raw.recv()
        if value.get("ok") is True and isinstance(value.get("result"), dict) and "copy_events" in value["result"]:
            return {**value, "result": self.decoder.snapshot(value["result"])}
        return value
    def close(self):
        return self.raw.close()
