import torch

from mlp_cache.build.spectral import affinity, append_one, arrowhead_coordinates, build_basis, farthest_point_sample, find_sigma, top_eigenpairs


def dense_reference(alpha, z, poles, count):
    """Solve the arrowhead problem directly and apply the same alignment."""
    size = len(poles) + 1
    matrix = torch.zeros(size, size, dtype=torch.float64)
    matrix[0, 0] = alpha
    matrix[0, 1:] = z
    matrix[1:, 0] = z
    matrix[1:, 1:] = torch.diag(poles)
    _, vectors = torch.linalg.eigh(matrix)
    vectors = vectors.flip(1)
    query, base = vectors[0], vectors[1:]
    excluded = int(query.abs().argmax())
    keep = [index for index in range(size) if index != excluded]
    chosen_query = query[keep]
    return (base[:, keep] @ chosen_query)[:count] / (1.0 - chosen_query.square().sum()).sqrt()


def test_arrowhead_matches_dense_solution():
    generator = torch.Generator().manual_seed(0)
    modes = 24
    poles = torch.rand(modes, generator=generator, dtype=torch.float64).sort(descending=True).values
    z = 0.05 * torch.randn(3, modes, generator=generator, dtype=torch.float64)
    alpha = 0.02 + 0.05 * torch.rand(3, generator=generator, dtype=torch.float64)
    result = arrowhead_coordinates(alpha, z, poles, count=10)
    for row in range(3):
        expected = dense_reference(alpha[row], z[row], poles, 10)
        assert torch.allclose(result[row], expected, atol=1e-8)


def test_top_eigenpairs_matches_dense_solver():
    generator = torch.Generator().manual_seed(1)
    points = torch.randn(900, 8, generator=generator)
    kernel = affinity(points, points, 3.0)
    scale = kernel.sum(1).sqrt().reciprocal()
    matrix = kernel * scale[:, None] * scale[None, :]
    values, vectors = top_eigenpairs(matrix, 40)
    exact = torch.linalg.eigvalsh(matrix.double()).flip(0)[:40]
    assert torch.allclose(values, exact, atol=1e-4)
    assert torch.allclose(vectors.T @ vectors, torch.eye(40, dtype=torch.float64), atol=1e-8)


def test_sigma_reaches_target_mean_affinity():
    points = torch.randn(500, 32, generator=torch.Generator().manual_seed(2))
    sigma = find_sigma(points)
    assert abs(affinity(points, points, sigma).mean().item() - 0.8) < 1e-3


def test_farthest_point_sample_returns_distinct_rows():
    points = torch.randn(300, 16, generator=torch.Generator().manual_seed(3))
    chosen = farthest_point_sample(points, 50)
    assert len(set(chosen.tolist())) == 50


def test_append_one_is_consistent_with_base_coordinates():
    """A new input near an anchor should land near that anchor's coordinates."""
    generator = torch.Generator().manual_seed(4)
    centers = torch.randn(10, 32, generator=generator) * 4.0
    points = centers[torch.randint(10, (500,), generator=generator)] + 0.3 * torch.randn(500, 32, generator=generator)
    basis = build_basis(points, torch.arange(400), modes=64)
    queries = points[:400][:20] + 1e-4 * torch.randn(20, 32, generator=generator)
    coordinates, support = append_one(basis, queries, scores=8)
    expected = basis.vectors[:20, 1:9]
    assert coordinates.shape == (20, 8)
    assert torch.isfinite(support).all()
    agreement = ((coordinates >= 0) == (expected >= 0)).float().mean()
    assert agreement > 0.9
