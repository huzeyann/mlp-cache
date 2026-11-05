"""Choose which regions and ranks to keep, under memory and error budgets.

For fixed prices on error and memory, a bottom-up pass decides at each node
whether to fall back, keep a predictor, or defer to its children. A finite grid of
prices is searched, and the highest-coverage policy that meets both budgets wins.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .tree import Forest

ERROR_PRICES = (0, 1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 60, 80, 160, 320)
MEMORY_PRICE_POINTS = 97


@dataclass
class Policy:
    nodes: np.ndarray
    rank_positions: np.ndarray
    hit: float
    error: float
    bytes: int


def memory_prices(hit: np.ndarray, valid: np.ndarray, costs: np.ndarray, points: int) -> np.ndarray:
    ratios = np.where(valid, hit[:, None] / costs[None, :], 0.0)
    largest = max(float(ratios.max(initial=0.0)) * 2.0, np.finfo(np.float64).tiny)
    # The largest price empties the policy and the zero price ignores memory.
    return np.r_[largest, np.geomspace(largest / 2.0, largest * 1e-8, points - 2), 0.0]


def solve(forest: Forest, values: np.ndarray, costs: np.ndarray, price: float) -> tuple[np.ndarray, np.ndarray]:
    """Run one bottom-up pass and trace the kept nodes back from the roots."""
    size = len(forest)
    priced = values - price * costs[None, :]
    rank_position = priced.argmax(axis=1)  # Ties go to the lower rank.
    keep_value = priced[np.arange(size), rank_position]
    keep_value[~forest.retainable] = -np.inf
    utility = np.zeros(size + 1)  # The extra slot stands for a missing child.
    keep = np.zeros(size, dtype=bool)
    for level in forest.levels:
        children = utility[forest.left[level]] + utility[forest.right[level]]
        current = keep_value[level]
        keep[level] = (current > 0.0) & (current >= children)
        utility[level] = np.maximum(np.maximum(current, children), 0.0)
    covered = np.zeros(size + 1, dtype=bool)
    chosen = np.zeros(size, dtype=bool)
    for level in reversed(forest.levels):
        chosen[level] = keep[level] & ~covered[level]
        blocked = covered[level] | keep[level]
        covered[forest.left[level]] |= blocked
        covered[forest.right[level]] |= blocked
    return np.flatnonzero(chosen), rank_position


def select_policy(
    forest: Forest,
    hit: np.ndarray,
    errors: np.ndarray,
    costs: np.ndarray,
    total_weight: float,
    *,
    budget_bytes: float,
    error_budget: float,
    max_conditional_error: float = 0.1,
    log=None,
) -> Policy:
    """`hit` is [nodes]; `errors` and `costs` are per rank. NaN errors are unavailable."""
    with np.errstate(invalid="ignore", divide="ignore"):
        valid = np.isfinite(errors) & (errors / hit[:, None] <= max_conditional_error)
    safe_errors = np.where(valid, errors, 0.0)
    best = Policy(np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), 0.0, 0.0, 0)
    prices = memory_prices(hit, valid, costs, MEMORY_PRICE_POINTS)
    for error_price in ERROR_PRICES:
        values = np.where(valid, hit[:, None] - error_price * safe_errors, -np.inf)
        for price in prices:
            nodes, positions = solve(forest, values, costs, float(price))
            chosen = positions[nodes]
            total_hit = float(hit[nodes].sum())
            total_error = float(errors[nodes, chosen].sum())
            total_bytes = int(costs[chosen].sum())
            if total_bytes > budget_bytes or total_error > error_budget * total_weight:
                continue
            if (total_hit, -total_error, -total_bytes) > (best.hit, -best.error, -best.bytes):
                best = Policy(nodes, chosen, total_hit, total_error, total_bytes)
    if log:
        log(f"policy: {len(best.nodes):,} regions, estimated hit {best.hit / total_weight:.4f}, "
            f"estimated error {best.error / total_weight:.6f}, {best.bytes / 2**30:.3f} GiB")
    return best
