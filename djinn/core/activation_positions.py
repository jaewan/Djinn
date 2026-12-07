"""Token coordinates shared by the activation API and the worker."""

from numbers import Integral
from typing import Optional, Sequence


def normalize_activation_positions(
    positions: Optional[Sequence[int]], sequence_length: Optional[int] = None,
) -> Optional[list[int]]:
    """Preserve row order and resolve negative indices once the sequence length is known."""
    if positions is None:
        return None
    if isinstance(positions, (str, bytes, bytearray)) or not isinstance(positions, Sequence):
        raise ValueError("positions must be a sequence of integers")
    if not positions:
        raise ValueError("positions is empty; use None for the whole activation")
    if type(positions) is list and set(map(type, positions)) == {int}:
        # Fast path (C-speed): an ascending contiguous range of in-bounds,
        # non-negative ints has no duplicates and needs no resolution.
        first, count = positions[0], len(positions)
        if (first >= 0 and (sequence_length is None or first + count <= sequence_length)
                and positions == list(range(first, first + count))):
            return list(positions)

    normalized = []
    seen = set()
    for raw in positions:
        if isinstance(raw, bool) or not isinstance(raw, Integral):
            raise ValueError(f"position {raw!r} is not an integer")
        index = int(raw)
        if sequence_length is not None:
            if index < 0:
                index += sequence_length
            if not 0 <= index < sequence_length:
                raise ValueError(f"position {raw!r} is outside the sequence length {sequence_length}")
        if index in seen:
            raise ValueError(f"duplicate token position {raw!r}")
        normalized.append(index)
        seen.add(index)
    return normalized
