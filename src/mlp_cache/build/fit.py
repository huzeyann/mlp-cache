"""Fit local predictors from second moments, using nested orthogonal matching pursuit.

The design for a row is [1, s_1, ..., s_127]. Row 0 of each Gram matrix is the
unregularized intercept. A predictor of rank r selects r coordinates, and all
ranks at a node share one selection path.
"""
from __future__ import annotations

import numpy as np
import torch

RANKS = (2, 4, 8, 16, 32)
DESIGN = 128
RIDGE = 1e-8
DENOMINATOR_FLOOR = 1e-12


def selection_path(gram: torch.Tensor, cross: torch.Tensor, *, steps: int = RANKS[-1]) -> torch.Tensor:
    """Greedy forward selection over a batch of nodes.

    `gram` is [nodes, 128, 128] and `cross` is [nodes, 128, outputs]. After each
    choice, both are residualized against it, so a coordinate's gain is its
    remaining output covariance over its remaining variance. Returns [nodes, steps]
    of coordinate indices in 0..126.
    """
    batch = torch.arange(len(gram), device=gram.device)

    def sweep(residual_gram, residual_cross, pivot_index, pivot):
        column = residual_gram[batch, :, pivot_index]
        target = residual_cross[batch, pivot_index]
        residual_cross = residual_cross - column[:, :, None] * target[:, None, :] / pivot[:, None, None]
        residual_gram = residual_gram - column[:, :, None] * column[:, None, :] / pivot[:, None, None]
        return residual_gram, residual_cross

    available = torch.ones(gram.shape[:2], dtype=torch.bool, device=gram.device)
    available[:, 0] = False
    intercept = torch.zeros(len(gram), dtype=torch.int64, device=gram.device)
    residual_gram, residual_cross = sweep(gram, cross, intercept, gram[:, 0, 0].clamp_min(1e-300))
    chosen = []
    for _ in range(steps):
        variance = residual_gram.diagonal(dim1=1, dim2=2).clamp_min(0.0) + RIDGE
        gains = residual_cross.square().sum(dim=2) / variance
        gains = gains.masked_fill(~available, float("-inf"))
        pick = gains.argmax(dim=1)
        chosen.append(pick)
        available[batch, pick] = False
        residual_gram, residual_cross = sweep(residual_gram, residual_cross, pick, variance[batch, pick])
    return torch.stack(chosen, dim=1) - 1


def solve_selected(gram: torch.Tensor, cross: torch.Tensor, coordinates: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Ridge-solve on the selected columns plus the intercept.

    Returns coefficients [nodes, r + 1, outputs], the selected Gram and cross
    blocks needed to evaluate the prediction error, and a mask of successful solves.
    """
    batch = torch.arange(len(gram), device=gram.device)
    index = torch.cat((torch.zeros(len(gram), 1, dtype=torch.int64, device=gram.device), coordinates + 1), dim=1)
    selected_gram = gram[batch[:, None, None], index[:, :, None], index[:, None, :]]
    selected_cross = cross[batch[:, None], index]
    regularized = selected_gram.clone()
    diagonal = regularized.diagonal(dim1=1, dim2=2)
    diagonal[:, 1:] += RIDGE
    solution, info = torch.linalg.solve_ex(regularized, selected_cross)
    return solution, selected_gram, selected_cross, info == 0


def fit_ranks(gram: torch.Tensor, cross: torch.Tensor, energy: torch.Tensor, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the squared error [nodes, ranks] and the selection path.

    The error is NaN for ranks with fewer than 4r rows or a failed solve.
    """
    path = selection_path(gram, cross)
    errors = torch.full((len(gram), len(RANKS)), float("nan"), dtype=torch.float64, device=gram.device)
    for position, rank in enumerate(RANKS):
        eligible = rows >= 4 * rank
        if not eligible.any():
            continue
        solution, block_gram, block_cross, good = solve_selected(gram[eligible], cross[eligible], path[eligible, :rank])
        linear = 2.0 * (solution * block_cross).sum(dim=(1, 2))
        quadratic = ((block_gram @ solution) * solution).sum(dim=(1, 2))
        error = (energy[eligible] - linear + quadratic).clamp_min(0.0)
        errors[eligible, position] = torch.where(good & torch.isfinite(error), error, torch.nan)
    return errors, path


def projection_matrix(output_size: int, dim: int = 128, *, seed: int = 4_271_933) -> np.ndarray:
    """A fixed scaled semi-orthogonal projection used for candidate screening."""
    dim = min(dim, output_size)
    generator = np.random.Generator(np.random.PCG64(np.uint64(seed)))
    q, r = np.linalg.qr(generator.standard_normal((output_size, dim)), mode="reduced")
    signs = np.where(np.diag(r) < 0.0, -1.0, 1.0)
    return (q * signs[None, :] * np.sqrt(output_size / dim)).astype(np.float32)


def fit_full_output(design: torch.Tensor, outputs: torch.Tensor, weights: torch.Tensor, rank: int) -> tuple[np.ndarray, np.ndarray]:
    """Refit one retained region with all outputs. Returns coordinates and coefficients."""
    weighted = design * weights[:, None]
    gram = (weighted.T @ design)[None]
    cross = (weighted.T @ outputs)[None]
    path = selection_path(gram, cross, steps=rank)
    solution, *_ = solve_selected(gram, cross, path)
    return path[0].cpu().numpy(), solution[0].float().cpu().numpy()
