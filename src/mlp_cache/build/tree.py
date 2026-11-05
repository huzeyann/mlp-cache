"""The candidate region tree: a binary trie over observed 128-bit addresses.

A node whose rows all share more bits than its parent's split can use several
prefixes with the same rows. The shortest one covers the most future inputs, so
that is the one kept. Regions start at a prefix depth of 24.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_DEPTH = 24
MIN_ROWS = 8  # The lowest rank is 2 and a rank-r predictor needs 4r rows.


def leading_zeros(values: np.ndarray) -> np.ndarray:
    result = np.zeros(values.shape, dtype=np.int64)
    current = values.copy()
    for shift in (32, 16, 8, 4, 2, 1):
        empty = (current >> np.uint64(64 - shift)) == 0
        result[empty] += shift
        current = np.where(empty, current << np.uint64(shift), current)
    return result + (current == 0)


def common_prefix(hi_a, lo_a, hi_b, lo_b) -> np.ndarray:
    hi_xor, lo_xor = hi_a ^ hi_b, lo_a ^ lo_b
    return np.where(hi_xor != 0, leading_zeros(hi_xor), 64 + leading_zeros(lo_xor))


def prefix_words(hi: int, lo: int, depth: int) -> tuple[int, int]:
    depth = int(depth)
    all_ones = (1 << 64) - 1
    keep_hi =all_ones if depth >= 64 else (all_ones << (64 - depth)) & all_ones
    keep_lo = 0 if depth <= 64 else (all_ones << (128 - depth)) & all_ones
    return int(hi) & keep_hi, int(lo) & keep_lo


@dataclass
class Forest:
    """Nodes own the rows [start, end) of the address-sorted data."""

    start: np.ndarray
    end: np.ndarray
    depth: np.ndarray
    prefix_hi: np.ndarray
    prefix_lo: np.ndarray
    left: np.ndarray  # -1 when the child has too few rows to keep
    right: np.ndarray
    parent: np.ndarray
    retainable: np.ndarray  # False for splits above MIN_DEPTH, which span several regions
    levels: list[np.ndarray]  # Node ids grouped so that children precede parents

    def __len__(self) -> int:
        return len(self.start)

    def owners(self, rows: int) -> np.ndarray:
        """For each row, the deepest kept node containing it, or -1."""
        owner = np.full(rows, -1, dtype=np.int64)
        for level in reversed(self.levels):
            for node in level:
                owner[self.start[node] : self.end[node]] = node
        return owner


def build_forest(hi: np.ndarray, lo: np.ndarray, *, min_rows: int = MIN_ROWS, min_depth: int = MIN_DEPTH) -> Forest:
    """Build the tree from uint64 address words sorted by (hi, lo)."""
    rows = len(hi)
    if rows == 0:
        empty = np.zeros(0, dtype=np.int64)
        return Forest(empty, empty, empty, np.zeros(0, np.uint64), np.zeros(0, np.uint64), empty, empty, empty, np.zeros(0, bool), [])
    is_new = np.r_[True, (hi[1:] != hi[:-1]) | (lo[1:] != lo[:-1])]
    first = np.flatnonzero(is_new)
    last = np.r_[first[1:], rows]
    leaves = len(first)
    splits = common_prefix(hi[first[:-1]], lo[first[:-1]], hi[first[1:]], lo[first[1:]])

    # A Cartesian tree over the split depths is the compressed trie. Internal node
    # i separates leaves i and i + 1, and its id is leaves + i.
    total = 2 * leaves - 1
    left = np.full(total, -1, dtype=np.int64)
    right = np.full(total, -1, dtype=np.int64)
    parent = np.full(total, -1, dtype=np.int64)
    stack: list[int] = []
    for index, split in enumerate(splits.tolist()):
        popped = -1
        while stack and splits[stack[-1]] > split:
            popped = stack.pop()
        left[leaves + index] = leaves + popped if popped >= 0 else index
        if stack:
            right[leaves + stack[-1]] = leaves + index
        stack.append(index)
    for index in range(leaves - 1):
        if right[leaves + index] < 0:
            right[leaves + index] = index + 1
    internal = np.arange(leaves, total)
    parent[left[internal]] = internal
    parent[right[internal]] = internal

    start = np.r_[first, np.zeros(leaves - 1, dtype=np.int64)]
    end = np.r_[last, np.zeros(leaves - 1, dtype=np.int64)]
    split_depth = np.r_[np.full(leaves, 128, dtype=np.int64), splits]
    order = leaves + np.argsort(-splits, kind="stable")  # Deeper splits come first.
    height = np.zeros(total, dtype=np.int64)
    for node in order.tolist():
        a, b = left[node], right[node]
        start[node], end[node] = start[a], end[b]
        height[node] = 1 + max(height[a], height[b])

    above = np.where(parent >= 0, split_depth[np.maximum(parent, 0)], -1)
    depth = np.maximum(min_depth, above + 1)
    keep = (end - start) >= min_rows
    new_id = np.full(total + 1, -1, dtype=np.int64)
    kept = np.flatnonzero(keep)
    new_id[kept] = np.arange(len(kept))
    words = [prefix_words(hi[start[node]], lo[start[node]], depth[node]) for node in kept.tolist()]
    levels = [new_id[kept[height[kept] == value]] for value in np.unique(height[kept])]
    return Forest(
        start=start[kept],
        end=end[kept],
        depth=depth[kept],
        prefix_hi=np.array([word[0] for word in words], dtype=np.uint64),
        prefix_lo=np.array([word[1] for word in words], dtype=np.uint64),
        left=new_id[left[kept]],
        right=new_id[right[kept]],
        parent=new_id[parent[kept]],
        retainable=split_depth[kept] >= min_depth,
        levels=levels,
    )
