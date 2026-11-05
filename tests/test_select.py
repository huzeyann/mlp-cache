import numpy as np

from mlp_cache.build.select import select_policy
from mlp_cache.build.tree import build_forest, leading_zeros, prefix_words
from mlp_cache.table import predictor_bytes

RANK_COSTS = np.array([predictor_bytes(rank) for rank in (2, 4, 8, 16, 32)], dtype=np.float64)


def addresses(values):
    values = sorted(values)
    return (
        np.array([value >> 64 for value in values], dtype=np.uint64),
        np.array([value & ((1 << 64) - 1) for value in values], dtype=np.uint64),
    )


def test_leading_zeros():
    values = np.array([0, 1, 1 << 63, 1 << 40], dtype=np.uint64)
    assert leading_zeros(values).tolist() == [64, 63, 0, 23]


def test_prefix_words():
    assert prefix_words((1 << 64) - 1, (1 << 64) - 1, 4) == (0xF << 60, 0)
    assert prefix_words((1 << 64) - 1, (1 << 64) - 1, 68) == ((1 << 64) - 1, 0xF << 60)


def two_regions():
    """Two regions of 40 rows that split at bit 30 and share the first 30 bits."""
    base = 0b1 << 127
    low = [base + index for index in range(40)]
    high = [base + (1 << 97) + index for index in range(40)]
    return addresses(low + high)


def test_forest_keeps_shortest_prefix_and_split():
    forest = build_forest(*two_regions())
    root = int(np.flatnonzero(forest.parent < 0)[0])
    assert forest.depth[root] == 24
    assert (forest.end[root] - forest.start[root]) == 80
    children = [forest.left[root], forest.right[root]]
    assert all(forest.depth[child] == 31 for child in children)
    assert forest.retainable[children].all()


def test_forest_marks_splits_above_min_depth_as_not_retainable():
    low = [index for index in range(20)]
    high = [(1 << 127) + index for index in range(20)]
    forest = build_forest(*addresses(low + high))
    root = int(np.flatnonzero(forest.parent < 0)[0])
    assert not forest.retainable[root]


def policy_for(hit, errors, budget_bytes, tau, total=80.0):
    forest = build_forest(*two_regions())
    return forest, select_policy(forest, hit(forest), errors(forest), RANK_COSTS, total, budget_bytes=budget_bytes, error_budget=tau)


def test_policy_prefers_parent_when_error_budget_allows():
    def hit(forest):
        return (forest.end - forest.start).astype(float)

    def errors(forest):
        return np.tile(np.array([0.1, 0.1, 0.1, 0.1, 0.1]), (len(forest), 1))

    forest, policy = policy_for(hit, errors, 1 << 30, 0.01)
    assert len(policy.nodes) >= 1
    assert policy.hit == 80.0
    assert policy.bytes <= 2 * RANK_COSTS[0]


def test_policy_refines_when_parent_error_is_too_large():
    def hit(forest):
        return (forest.end - forest.start).astype(float)

    def errors(forest):
        result = np.tile(np.array([0.01, 0.01, 0.01, 0.01, 0.01]), (len(forest), 1))
        result[np.flatnonzero(forest.parent < 0)] = 5.0
        return result

    forest, policy = policy_for(hit, errors, 1 << 30, 0.001)
    assert len(policy.nodes) == 2
    assert (forest.parent[policy.nodes] >= 0).all()
    assert policy.hit == 80.0


def test_policy_respects_memory_budget():
    """Only one predictor fits, and the price grid picks the larger region."""
    base = 0b1 << 127
    words = addresses([base + index for index in range(60)] + [base + (1 << 97) + index for index in range(20)])
    forest = build_forest(*words)
    hit = (forest.end - forest.start).astype(float)
    errors = np.full((len(forest), 5), 0.01)
    errors[np.flatnonzero(forest.parent < 0)] = 5.0
    budget = RANK_COSTS[0] * 1.5
    policy = select_policy(forest, hit, errors, RANK_COSTS, 80.0, budget_bytes=budget, error_budget=0.001)
    assert policy.bytes <= budget
    assert len(policy.nodes) == 1
    assert policy.hit == 60.0


def test_policy_is_empty_when_nothing_fits():
    def hit(forest):
        return (forest.end - forest.start).astype(float)

    def errors(forest):
        return np.full((len(forest), 5), 5.0)

    _, policy = policy_for(hit, errors, 1 << 30, 0.0001)
    assert len(policy.nodes) == 0


def test_conditional_error_filter():
    def hit(forest):
        return (forest.end - forest.start).astype(float)

    def errors(forest):
        return (forest.end - forest.start)[:, None].astype(float) * np.full((1, 5), 0.2)

    _, policy = policy_for(hit, errors, 1 << 30, 1.0)
    assert len(policy.nodes) == 0
