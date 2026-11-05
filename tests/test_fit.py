import numpy as np
import torch

from mlp_cache.build.fit import RANKS, fit_full_output, fit_ranks, projection_matrix, selection_path


def moments(design, outputs, weights=None):
    weights = torch.ones(len(design), dtype=torch.float64) if weights is None else weights
    weighted = design * weights[:, None]
    return weighted.T @ design, weighted.T @ outputs, (weights * outputs.square().sum(dim=1)).sum()


def problem(rows=400, outputs=16, seed=0):
    generator = torch.Generator().manual_seed(seed)
    scores = torch.randn(rows, 127, generator=generator, dtype=torch.float64)
    weights = torch.randn(4, outputs, generator=generator, dtype=torch.float64)
    truth = [3, 40, 77, 120]
    y = 0.5 + scores[:, truth] @ weights + 1e-3 * torch.randn(rows, outputs, generator=generator, dtype=torch.float64)
    design = torch.cat((torch.ones(rows, 1, dtype=torch.float64), scores), dim=1)
    return design, y, truth


def test_selection_path_finds_informative_coordinates():
    design, y, truth = problem()
    gram, cross, _ = moments(design, y)
    path = selection_path(gram[None], cross[None], steps=4)
    assert sorted(path[0].tolist()) == truth


def test_fit_ranks_matches_direct_least_squares():
    design, y, _ = problem()
    gram, cross, energy = moments(design, y)
    errors, path = fit_ranks(gram[None], cross[None], energy[None], torch.tensor([len(design)]))
    for position, rank in enumerate(RANKS):
        columns = torch.cat((torch.zeros(1, dtype=torch.int64), path[0, :rank] + 1))
        solution = torch.linalg.lstsq(design[:, columns], y).solution
        direct = (design[:, columns] @ solution - y).square().sum()
        assert abs(float(errors[0, position]) - float(direct)) < 1e-6 * max(float(direct), 1.0)


def test_fit_ranks_marks_ranks_with_too_few_rows():
    design, y, _ = problem(rows=20)
    gram, cross, energy = moments(design, y)
    errors, _ = fit_ranks(gram[None], cross[None], energy[None], torch.tensor([20]))
    # 20 rows allow ranks 2 and 4 only, since rank r needs 4r rows.
    assert torch.isfinite(errors[0, :2]).all()
    assert torch.isnan(errors[0, 2:]).all()


def test_fit_full_output_recovers_the_function():
    design, y, truth = problem()
    weights = torch.ones(len(design), dtype=torch.float64)
    coordinates, coefficients = fit_full_output(design, y, weights, 4)
    assert sorted(coordinates.tolist()) == truth
    predicted = design[:, coordinates + 1].float().numpy() @ coefficients[1:] + coefficients[0]
    assert np.abs(predicted - y.float().numpy()).max() < 0.02


def test_projection_is_scaled_semi_orthogonal():
    matrix = projection_matrix(4096)
    product = matrix.T @ matrix
    assert np.allclose(product, np.eye(128) * 4096 / 128, atol=1e-2)
