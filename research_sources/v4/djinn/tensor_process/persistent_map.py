"""Immutable HAMT used by the V4 effect-once journal.

``assoc`` / ``dissoc`` allocate a new O(log32 n) path and leave the previous
map reachable and unchanged. Authority linearization is a single pointer
assignment of the resulting journal, so a failed allocation cannot publish a
partial update. This map never evicts; retention is the caller's policy.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any


_BITS = 5
_MASK = 31
_HASH_BITS = 32


def _hash(key: str) -> int:
    return hash(key) & 0xFFFFFFFF


def _bit(key_hash: int, shift: int) -> int:
    return 1 << ((key_hash >> shift) & _MASK)


def _index(bitmap: int, bit: int) -> int:
    return (bitmap & (bit - 1)).bit_count()


@dataclass(frozen=True, slots=True)
class _Leaf:
    key: str
    value: object
    key_hash: int


@dataclass(frozen=True, slots=True)
class _Collision:
    key_hash: int
    entries: tuple[tuple[str, object], ...]


@dataclass(frozen=True, slots=True)
class _Bitmap:
    bitmap: int
    children: tuple[object, ...]


def _find(node: object | None, key: str, key_hash: int, shift: int):
    while True:
        if node is None:
            return False, None
        if isinstance(node, _Leaf):
            if node.key == key:
                return True, node.value
            return False, None
        if isinstance(node, _Collision):
            if node.key_hash != key_hash:
                return False, None
            for stored_key, value in node.entries:
                if stored_key == key:
                    return True, value
            return False, None
        bit = _bit(key_hash, shift)
        if node.bitmap & bit == 0:
            return False, None
        node = node.children[_index(node.bitmap, bit)]
        shift += _BITS


def _merge_nodes(left: object, right: object, shift: int) -> object:
    left_hash = left.key_hash
    right_hash = right.key_hash
    if left_hash == right_hash:
        return _combine_same_hash(left, right)
    if shift >= _HASH_BITS:
        raise RuntimeError("HAMT exhausted hash bits with distinct hashes")
    left_bit = _bit(left_hash, shift)
    right_bit = _bit(right_hash, shift)
    if left_bit == right_bit:
        child = _merge_nodes(left, right, shift + _BITS)
        return _Bitmap(left_bit, (child,))
    if left_bit < right_bit:
        return _Bitmap(left_bit | right_bit, (left, right))
    return _Bitmap(left_bit | right_bit, (right, left))


def _combine_same_hash(left: object, right: object) -> _Collision:
    entries: list[tuple[str, object]] = []
    seen: set[str] = set()
    for node in (left, right):
        if isinstance(node, _Leaf):
            pairs = ((node.key, node.value),)
        else:
            pairs = node.entries
        for key, value in pairs:
            if key in seen:
                continue
            seen.add(key)
            entries.append((key, value))
    return _Collision(left.key_hash, tuple(entries))


def _assoc(
    node: object | None, key: str, value: object, key_hash: int, shift: int,
) -> tuple[object, bool]:
    """Return ``(new_node, added)``. ``added`` is false on replacement."""
    if node is None:
        return _Leaf(key, value, key_hash), True
    if isinstance(node, _Leaf):
        if node.key == key:
            if node.value is value:
                return node, False
            return _Leaf(key, value, key_hash), False
        return _merge_nodes(node, _Leaf(key, value, key_hash), shift), True
    if isinstance(node, _Collision):
        if node.key_hash != key_hash:
            return _merge_nodes(node, _Leaf(key, value, key_hash), shift), True
        for index, (stored_key, stored_value) in enumerate(node.entries):
            if stored_key != key:
                continue
            if stored_value is value:
                return node, False
            entries = (
                node.entries[:index]
                + ((key, value),)
                + node.entries[index + 1:]
            )
            return _Collision(key_hash, entries), False
        return _Collision(key_hash, node.entries + ((key, value),)), True
    bit = _bit(key_hash, shift)
    index = _index(node.bitmap, bit)
    if node.bitmap & bit == 0:
        child = _Leaf(key, value, key_hash)
        children = node.children[:index] + (child,) + node.children[index:]
        return _Bitmap(node.bitmap | bit, children), True
    old_child = node.children[index]
    new_child, added = _assoc(old_child, key, value, key_hash, shift + _BITS)
    if new_child is old_child:
        return node, added
    children = node.children[:index] + (new_child,) + node.children[index + 1:]
    return _Bitmap(node.bitmap, children), added


def _dissoc(
    node: object | None, key: str, key_hash: int, shift: int,
) -> tuple[object | None, bool]:
    if node is None:
        return None, False
    if isinstance(node, _Leaf):
        if node.key == key:
            return None, True
        return node, False
    if isinstance(node, _Collision):
        if node.key_hash != key_hash:
            return node, False
        entries = tuple(
            pair for pair in node.entries if pair[0] != key
        )
        if len(entries) == len(node.entries):
            return node, False
        if len(entries) == 1:
            stored_key, value = entries[0]
            return _Leaf(stored_key, value, key_hash), True
        if not entries:
            return None, True
        return _Collision(key_hash, entries), True
    bit = _bit(key_hash, shift)
    if node.bitmap & bit == 0:
        return node, False
    index = _index(node.bitmap, bit)
    old_child = node.children[index]
    new_child, removed = _dissoc(old_child, key, key_hash, shift + _BITS)
    if not removed:
        return node, False
    if new_child is None:
        new_bitmap = node.bitmap ^ bit
        if new_bitmap == 0:
            return None, True
        children = node.children[:index] + node.children[index + 1:]
        if new_bitmap.bit_count() == 1 and isinstance(children[0], _Leaf):
            return children[0], True
        return _Bitmap(new_bitmap, children), True
    children = node.children[:index] + (new_child,) + node.children[index + 1:]
    return _Bitmap(node.bitmap, children), True


def _iter_items(node: object | None) -> Iterator[tuple[str, object]]:
    if node is None:
        return
    stack = [node]
    while stack:
        current = stack.pop()
        if isinstance(current, _Leaf):
            yield current.key, current.value
        elif isinstance(current, _Collision):
            yield from current.entries
        else:
            stack.extend(current.children)


def _walk_nodes(node: object | None) -> Iterator[object]:
    if node is None:
        return
    stack = [node]
    seen: set[int] = set()
    while stack:
        current = stack.pop()
        marker = id(current)
        if marker in seen:
            continue
        seen.add(marker)
        yield current
        if isinstance(current, _Bitmap):
            stack.extend(current.children)


class PersistentMap(Mapping):
    """Persistent string-key map with O(log₃₂ n) lookup and path-copy update."""

    __slots__ = ("_root", "_count")

    def __init__(self, root: object | None = None, count: int = 0) -> None:
        if count < 0:
            raise ValueError("persistent map count must be non-negative")
        self._root = root
        self._count = count

    @classmethod
    def from_mapping(cls, values: Mapping[str, object]) -> "PersistentMap":
        result = cls()
        for key, value in values.items():
            result = result.assoc(key, value)
        return result

    def __len__(self) -> int:
        return self._count

    def __getitem__(self, key: str) -> Any:
        found, value = _find(self._root, key, _hash(key), 0)
        if not found:
            raise KeyError(key)
        return value

    def __contains__(self, key: object) -> bool:
        if type(key) is not str:
            return False
        found, _value = _find(self._root, key, _hash(key), 0)
        return found

    def __iter__(self) -> Iterator[str]:
        for key, _value in _iter_items(self._root):
            yield key

    def items(self):
        yield from _iter_items(self._root)

    def values(self):
        for _key, value in _iter_items(self._root):
            yield value

    def get(self, key: str, default: Any = None) -> Any:
        found, value = _find(self._root, key, _hash(key), 0)
        return value if found else default

    def assoc(self, key: str, value: object) -> "PersistentMap":
        if type(key) is not str:
            raise TypeError("persistent map keys must be strings")
        new_root, added = _assoc(self._root, key, value, _hash(key), 0)
        if new_root is self._root:
            return self
        return PersistentMap(new_root, self._count + int(added))

    def dissoc(self, key: str) -> "PersistentMap":
        if type(key) is not str:
            raise TypeError("persistent map keys must be strings")
        new_root, removed = _dissoc(self._root, key, _hash(key), 0)
        if not removed:
            return self
        return PersistentMap(new_root, self._count - 1)

    def debug_new_nodes_on_assoc(self, key: str, value: object) -> int:
        """Count newly allocated HAMT nodes for one ``assoc``."""
        before = {id(node) for node in _walk_nodes(self._root)}
        updated = self.assoc(key, value)
        after = {id(node) for node in _walk_nodes(updated._root)}
        return len(after - before)

    def __repr__(self) -> str:
        return f"PersistentMap(count={self._count})"
