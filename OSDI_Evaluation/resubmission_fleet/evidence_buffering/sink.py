"""Bounded client-only immutable evidence bytes; not a durability service.

Observation/serialization remains synchronous. Only new artifact-file writes
are deferred. A failed sink is terminal: no dropping, implicit early flush,
retry, truncation, or scientific qualification. Torch is imported only by the
explicit CPU tensor serializer, never on module import.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
from pathlib import Path
import time


MAX_BYTES = 512 * 1024**2
MAX_RECORDS = 4096
KV_KEYS = frozenset(('past_key_values', 'past_key_value', 'pkv'))


class SpoolError(RuntimeError):
    pass


class Sink:
    def __init__(self, out, *, limit_bytes=MAX_BYTES):
        self.root = Path(out).absolute()
        if (self.root.is_symlink() or self.root != self.root.resolve()
                or not self.root.is_dir()):
            raise SpoolError('existing canonical private capture directory required')
        if type(limit_bytes) is not int or not 0 < limit_bytes <= MAX_BYTES:
            raise SpoolError('explicit positive byte limit at most 512 MiB required')
        self.limit_bytes = limit_bytes
        self.state, self.failure = 'open', None
        self.buffered_bytes = 0
        self._records, self._payloads, self._files = [], [], {}

    @property
    def accepting(self):
        return self.state == 'open'

    def describe(self):
        return dict(state=self.state, failure=self.failure, limit_bytes=self.limit_bytes,
                    buffered_bytes=self.buffered_bytes, record_count=len(self._records))

    def _refuse(self, message):
        self.state, self.failure = 'failed', str(message)
        raise SpoolError(str(message))

    def _open(self):
        if not self.accepting:
            self._refuse('sink is terminal or already flushing: ' + self.state)

    def _path(self, name):
        if (type(name) is not str or not name or '\\' in name or '\x00' in name
                or Path(name).is_absolute() or Path(name).as_posix() != name
                or any(part in ('.', '..') for part in Path(name).parts)):
            self._refuse('artifact name must be a canonical relative file')
        target = self.root / name
        if self.root.is_symlink() or self.root != self.root.resolve():
            self._refuse('capture root changed')
        if not target.resolve().is_relative_to(self.root):
            self._refuse('artifact escapes capture')
        for parent in (target, *target.parents):
            if parent == self.root:
                break
            if parent.is_symlink():
                self._refuse('symlink in artifact path')
        if target.exists():
            self._refuse('buffered artifact already exists: ' + name)
        return target

    def _append(self, name, payload, kind, observed_ns):
        self._open()
        self._path(name)
        if type(payload) is not bytes:
            self._refuse('only owned immutable bytes may enter the spool')
        captured = time.monotonic_ns()
        if type(observed_ns) is not int or not 0 < observed_ns <= captured:
            self._refuse('observation timestamp is missing, invalid, or in the future')
        if len(self._records) >= MAX_RECORDS or self.buffered_bytes + len(payload) > self.limit_bytes:
            self._refuse('evidence buffer cap exceeded; no records dropped or flushed early')
        previous = self._files.get(name)
        if previous is not None and (kind != 'jsonl' or previous['kind'] != 'jsonl'):
            self._refuse('binary/JSON artifact names must be unique and cannot change kind')
        if previous is None:
            previous = self._files[name] = dict(kind=kind, bytes=0, record_indices=[])
        index = len(self._records)
        row = dict(index=index, path=name, kind=kind, observed_ns=observed_ns,
                   captured_ns=captured, offset=previous['bytes'], bytes=len(payload),
                   sha256=hashlib.sha256(payload).hexdigest())
        self._records.append(row)
        self._payloads.append(payload)
        previous['bytes'] += len(payload)
        previous['record_indices'].append(index)
        self.buffered_bytes += len(payload)
        return dict(row)

    def record(self, name, value, *, jsonl=True, observed_ns=None):
        self._open()
        observed = time.monotonic_ns() if observed_ns is None else observed_ns
        if type(jsonl) is not bool:
            self._refuse('JSONL choice must be an explicit Boolean')
        try:
            self._json_tree(value)
            payload = (json.dumps(value, allow_nan=False) + '\n').encode()
        except (TypeError, ValueError, RecursionError) as exc:
            self._refuse('non-primitive or invalid JSON observation: ' + str(exc))
        return self._append(name, payload, 'jsonl' if jsonl else 'json', observed)

    @staticmethod
    def _json_tree(value):
        if value is None or type(value) in (str, bool, int):
            return
        if type(value) is float and math.isfinite(value):
            return
        if type(value) in (list, tuple):
            for child in value:
                Sink._json_tree(child)
            return
        if type(value) is dict and all(type(key) is str for key in value):
            for child in value.values():
                Sink._json_tree(child)
            return
        raise TypeError('only finite JSON primitives may be observed')

    def binary(self, name, payload, *, observed_ns=None, kind='binary'):
        self._open()
        observed = time.monotonic_ns() if observed_ns is None else observed_ns
        if kind not in ('binary', 'torch_cpu_tree'):
            self._refuse('unsupported binary evidence kind')
        return self._append(name, payload, kind, observed)

    def tensor_tree(self, name, value, *, observed_ns=None):
        """Serialize now; no retained tensors and no implicit GPU-to-host copy."""
        self._open()
        observed = time.monotonic_ns() if observed_ns is None else observed_ns
        import torch
        storages = {}

        def inspect(node):
            if torch.is_tensor(node):
                if type(node) is not torch.Tensor or node.device.type != 'cpu':
                    raise ValueError('only ordinary CPU tensors may be serialized; CUDA/subclasses refused')
                storage = node.untyped_storage()
                storages[storage._cdata] = storage.nbytes()
                return
            if type(node) is dict:
                if any(type(key) is not str or key in KV_KEYS for key in node):
                    raise ValueError('KV-bearing or non-string-keyed response is refused')
                for child in node.values():
                    inspect(child)
                return
            if type(node) in (list, tuple):
                for child in node:
                    inspect(child)
                return
            self._json_tree(node)

        try:
            inspect(value)
            if sum(storages.values()) > self.limit_bytes - self.buffered_bytes:
                raise ValueError('tensor storage exceeds remaining evidence cap')
            with io.BytesIO() as stream:
                torch.save(value, stream)
                payload = stream.getvalue()
        except (TypeError, ValueError, RuntimeError, RecursionError) as exc:
            self._refuse('CPU evidence serialization failed: ' + str(exc))
        return self._append(name, payload, 'torch_cpu_tree', observed)

    def flush(self, *, service_complete_ns):
        """Persist each fresh file once, then return externally sealable facts.

        The caller durably writes this receipt and marks evidence-durable only
        afterward. This method never writes its own self-referential receipt.
        On failure, partial files remain untouched and the sink cannot retry.
        """
        self._open()
        started = time.monotonic_ns()
        if (not self._records or type(service_complete_ns) is not int
                or not max(row['captured_ns'] for row in self._records) <= service_complete_ns <= started):
            self._refuse('service-complete must follow every immutable capture and precede flushing')
        for name in self._files:
            self._path(name)
        self.state = 'flushing'
        files, directories = [], {self.root}
        try:
            for name, info in self._files.items():
                target = self._path(name)
                target.parent.mkdir(parents=True, exist_ok=True)
                directories.update(parent for parent in target.parents if parent.is_relative_to(self.root))
                begin, checksum = time.monotonic_ns(), hashlib.sha256()
                with target.open('xb') as stream:
                    for index in info['record_indices']:
                        payload = self._payloads[index]
                        if stream.write(payload) != len(payload):
                            raise OSError('partial evidence write: ' + name)
                        checksum.update(payload)
                    stream.flush()
                    os.fsync(stream.fileno())
                    durable = time.monotonic_ns()
                actual = hashlib.sha256()
                with target.open('rb') as stream:
                    for block in iter(lambda: stream.read(1024**2), b''):
                        actual.update(block)
                if target.stat().st_size != info['bytes'] or actual.hexdigest() != checksum.hexdigest():
                    raise OSError('persisted evidence differs from immutable bytes: ' + name)
                files.append(dict(path=name, kind=info['kind'], bytes=info['bytes'],
                    sha256=checksum.hexdigest(), record_indices=list(info['record_indices']),
                    write_started_ns=begin, fsync_completed_ns=durable))
            for directory in sorted(directories, key=lambda path: len(path.parts), reverse=True):
                fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
        except BaseException as exc:
            self.state, self.failure = 'failed', repr(exc)
            raise
        ended = time.monotonic_ns()
        self.state = 'flushed'
        self._payloads.clear()
        return dict(schema='r9y-byte-spool/1', success=True, limit_bytes=self.limit_bytes,
            buffered_bytes=self.buffered_bytes, record_count=len(self._records),
            service_complete_ns=service_complete_ns, flush_started_ns=started, flush_ended_ns=ended,
            records=[dict(row) for row in self._records], files=files,
            directory_entries_fsynced=True,
            scope='immutable client CPU evidence bytes; excludes Python bookkeeping overhead; not scientific qualification')
