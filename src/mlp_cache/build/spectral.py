"""Graph-spectral coordinates: anchors, eigenvectors, and the append-one teacher.

The anchor graph uses an equal mix of Gaussian and Laplacian affinity, with the
bandwidth chosen so that the mean affinity is 0.8. Eigenvectors of the normalized
affinity give coordinates on anchors. A new input is appended to the fixed graph
on its own, which reduces to a small arrowhead eigenproblem solved in closed form.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

TARGET_MEAN_AFFINITY = 0.8
RETAINED_MODES = 255
SUPPORT_TOP_K = 16
EPSILON = 1e-8


def squared_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return ((a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * a @ b.T).clamp_min(0.0)


def affinity(a: torch.Tensor, b: torch.Tensor, sigma: float) -> torch.Tensor:
    squared = squared_distance(a, b)
    return 0.5 * torch.exp(-squared / (2.0 * sigma * sigma)) + 0.5 * torch.exp(-squared.sqrt() / sigma)


def find_sigma(points: torch.Tensor, *, sample: int = 1000, seed: int = 0) -> float:
    """Bisect the bandwidth so that the mean affinity on a sample reaches the target."""
    generator = torch.Generator().manual_seed(seed)
    chosen = torch.randperm(len(points), generator=generator)[:sample].to(points.device)
    subset = points[chosen]
    low, high = 1e-3, 1.0
    while affinity(subset, subset, high).mean().item() < TARGET_MEAN_AFFINITY:
        high *= 2.0
    for _ in range(60):
        middle = 0.5 * (low + high)
        if affinity(subset, subset, middle).mean().item() < TARGET_MEAN_AFFINITY:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def farthest_point_sample(points: torch.Tensor, count: int, *, dim: int = 64, seed: int = 0, chunk: int = 1 << 18) -> torch.Tensor:
    """Pick well-spread anchors. Distances use a random projection for speed."""
    generator = torch.Generator().manual_seed(seed)
    projection = torch.randn(points.shape[1], min(dim, points.shape[1]), generator=generator).to(points)
    reduced = torch.cat([points[start : start + chunk] @ projection for start in range(0, len(points), chunk)])
    chosen = torch.empty(count, dtype=torch.int64, device=points.device)
    nearest = torch.full((len(points),), float("inf"), device=points.device, dtype=reduced.dtype)
    current = int(torch.randint(len(points), (1,), generator=generator))
    for index in range(count):
        chosen[index] = current
        nearest = torch.minimum(nearest, (reduced - reduced[current]).square().sum(1))
        current = int(nearest.argmax())
    return chosen


def top_eigenpairs(matrix: torch.Tensor, count: int, *, steps: int = 4, restarts: int = 60, tol: float = 1e-5, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the largest eigenpairs in descending order, as FP64."""
    size = len(matrix)
    if size <= 4 * count + 512:
        values, vectors = torch.linalg.eigh(matrix.double())
        return values.flip(0)[:count], vectors.flip(1)[:, :count]
    width = count + 32
    generator = torch.Generator().manual_seed(seed)
    start = torch.randn(size, width, generator=generator, dtype=torch.float64).to(matrix.device)
    current = torch.linalg.qr(start).Q
    values = None
    for _ in range(restarts):
        blocks = [current]
        for _ in range(steps - 1):
            blocks.append((matrix @ blocks[-1].to(matrix.dtype)).double())
        basis = torch.linalg.qr(torch.cat(blocks, dim=1)).Q
        image = (matrix @ basis.to(matrix.dtype)).double()
        projected = basis.T @ image
        ritz, rotation = torch.linalg.eigh(0.5 * (projected + projected.T))
        ritz, rotation = ritz.flip(0)[:width], rotation.flip(1)[:, :width]
        current = basis @ rotation
        residual = image @ rotation - current * ritz
        values = ritz
        if residual[:, :count].norm(dim=0).max() <= tol * ritz[0]:
            break
    return values[:count], current[:, :count]


@dataclass
class Basis:
    """A frozen anchor graph. Column 0 of `vectors` is the trivial mode."""

    anchors: torch.Tensor
    sigma: float
    degrees: torch.Tensor
    values: torch.Tensor
    vectors: torch.Tensor
    support_targets: torch.Tensor


def build_basis(points: torch.Tensor, indices: torch.Tensor, *, modes: int = RETAINED_MODES, tile: int = 4096) -> Basis:
    """Solve the anchor graph for `points[indices]`, stored as a dense FP32 matrix."""
    anchors = points[indices].float()
    sigma = find_sigma(anchors)
    size = len(anchors)
    matrix = torch.empty(size, size, dtype=torch.float32, device=anchors.device)
    for start in range(0, size, tile):
        matrix[start : start + tile] = affinity(anchors[start : start + tile], anchors, sigma)
    top = matrix.topk(SUPPORT_TOP_K, dim=1).values.mean(dim=1)
    support_targets = torch.log(top + EPSILON)
    degrees = matrix.sum(1, dtype=torch.float64)
    scale = degrees.sqrt().reciprocal().float()
    matrix.mul_(scale[:, None]).mul_(scale[None, :])
    values, vectors = top_eigenpairs(matrix, modes)
    return Basis(anchors, sigma, degrees, values, vectors.float(), support_targets)


def arrowhead_coordinates(alpha: torch.Tensor, z: torch.Tensor, poles: torch.Tensor, *, count: int, iterations: int = 48) -> torch.Tensor:
    """Query coordinates on the first `count` base modes, after aligning to the base.

    `T = [[alpha, z], [z.T, diag(poles)]]` holds one query and the retained base
    modes. Its eigenvalues interlace the poles and are found by bisection on the
    secular equation. The closed form below is the query row of the eigenvectors,
    rotated by the Procrustes solution that best matches the frozen base axes.
    """
    alpha, z, poles = alpha.double(), z.double(), poles.double()
    batch, modes = z.shape
    above = torch.nextafter(poles, poles.new_tensor(float("inf")))
    below = torch.nextafter(poles, poles.new_tensor(float("-inf")))
    low = torch.empty(batch, modes + 1, dtype=z.dtype, device=z.device)
    high = torch.empty_like(low)
    spread = z.abs().sum(dim=1)
    low[:, 0] = above[0]
    high[:, 0] = torch.maximum(alpha, poles[0]) + spread + 1.0
    low[:, 1:modes] = above[1:]
    high[:, 1:modes] = below[:-1]
    low[:, modes] = torch.minimum(alpha, poles[-1]) - spread - 1.0
    high[:, modes] = below[-1]
    squared = z.square()
    for _ in range(iterations):
        middle = 0.5 * (low + high)
        secular = alpha[:, None] - middle + (squared[:, None, :] / (middle[:, :, None] - poles[None, None, :])).sum(dim=2)
        positive = secular > 0
        low = torch.where(positive, middle, low)
        high = torch.where(positive, high, middle)
    roots = 0.5 * (low + high)
    query = (1.0 + (z[:, :, None] / (roots[:, None, :] - poles[None, :, None])).square().sum(dim=1)).rsqrt()
    # The root dominated by the query itself has no matching base axis.
    excluded = query.abs().argmax(dim=1)
    index = torch.arange(modes + 1, device=z.device)[None, :].expand(batch, -1)
    selected = torch.where(index == excluded[:, None], modes + 1, index).sort(dim=1).values[:, :modes]
    chosen_query = query.gather(1, selected)
    chosen_roots = roots.gather(1, selected)
    margin = 64.0 * torch.finfo(chosen_query.dtype).eps
    length = (1.0 - chosen_query.square().sum(dim=1).clamp(max=1.0 - margin)).rsqrt()
    total = (chosen_query.square()[:, None, :] / (chosen_roots[:, None, :] - poles[None, :count, None])).sum(dim=2)
    return length[:, None] * z[:, :count] * total


@torch.no_grad()
def append_one(basis: Basis, queries: torch.Tensor, *, scores: int, batch_size: int = 2048) -> tuple[torch.Tensor, torch.Tensor]:
    """Return teacher coordinates and support targets for inputs outside the graph.

    The trivial mode is solved and dropped. Queries do not affect each other.
    """
    device = basis.anchors.device
    degrees = basis.degrees.float()
    coordinates, support = [], []
    for start in range(0, len(queries), batch_size):
        batch = queries[start : start + batch_size].to(device).float()
        kernel = affinity(batch, basis.anchors, basis.sigma)
        degree = (1.0 + kernel.sum(dim=1)).clamp_min(EPSILON)
        beta = kernel / (degree[:, None] * degrees[None, :]).sqrt()
        z = beta @ basis.vectors
        result = arrowhead_coordinates(1.0 / degree, z, basis.values, count=scores + 1)
        coordinates.append(result[:, 1:].float().cpu())
        support.append(torch.log(kernel.topk(SUPPORT_TOP_K, dim=1).values.mean(dim=1) + EPSILON).cpu())
    return torch.cat(coordinates), torch.cat(support)
