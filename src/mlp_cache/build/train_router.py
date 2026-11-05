"""Train a layer's Routers on spectral coordinates from the teacher."""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch

from ..router import MODALITY_NAMES, OTHER, SCORE_COUNT, VISION, Router, save_routers
from .activations import Activations
from .spectral import append_one, build_basis, farthest_point_sample

MIN_SIGN_AGREEMENT = 0.97
SUPPORT_QUANTILE = 0.01


@dataclass
class RouterSettings:
    anchors: int = 50_000
    hidden_size: int = 512
    epochs: int = 30
    batch_size: int = 1024
    learning_rate: float = 3e-4
    validation: float = 0.05
    seed: int = 0


def router_metrics(router: Router, x: torch.Tensor, target: torch.Tensor, chunk: int = 1 << 16) -> tuple[float, float]:
    """Return sign agreement and NMSE on the spectral coordinates."""
    errors, energy, agree = 0.0, 0.0, 0
    with torch.no_grad():
        for start in range(0, len(x), chunk):
            output = router(x[start : start + chunk].float())[:, :SCORE_COUNT]
            truth = target[start : start + chunk, :SCORE_COUNT]
            errors += (output - truth).square().sum().item()
            energy += truth.square().sum().item()
            agree += ((output >= 0) == (truth >= 0)).sum().item()
    return agree / (len(x) * SCORE_COUNT), errors / max(energy, 1e-30)


def fit_router(x: torch.Tensor, target: torch.Tensor, x_val: torch.Tensor, target_val: torch.Tensor, settings: RouterSettings, log=print) -> tuple[Router, dict]:
    """Minimize coordinate and support MSE. Keep the checkpoint with the lowest
    validation NMSE among epochs that reach the sign-agreement threshold."""
    generator = torch.Generator().manual_seed(settings.seed)
    router = Router(x.shape[1], settings.hidden_size).to(x.device)
    optimizer = torch.optim.Adam(router.parameters(), lr=settings.learning_rate)
    best, best_key, record = None, None, {}
    for epoch in range(settings.epochs):
        order = torch.randperm(len(x), generator=generator).to(x.device)
        for start in range(0, len(x), settings.batch_size):
            rows = order[start : start + settings.batch_size]
            output = router(x[rows].float())
            scores = (output[:, :SCORE_COUNT] - target[rows, :SCORE_COUNT]).square().mean(dim=1).mean()
            support = (output[:, SCORE_COUNT] - target[rows, SCORE_COUNT]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            (scores + support).backward()
            optimizer.step()
        sign, nmse = router_metrics(router, x_val, target_val)
        key = (sign >= MIN_SIGN_AGREEMENT, -nmse if sign >= MIN_SIGN_AGREEMENT else sign)
        if best_key is None or key > best_key:
            best, best_key = copy.deepcopy(router), key
            record = {"epoch": epoch + 1, "sign_agreement": sign, "nmse": nmse}
        log(f"  epoch {epoch + 1}/{settings.epochs}: sign agreement {sign:.4f}, NMSE {nmse:.5f}")
    if record["sign_agreement"] < MIN_SIGN_AGREEMENT:
        log(f"  warning: best sign agreement {record['sign_agreement']:.4f} is below {MIN_SIGN_AGREEMENT}")
    return best, record


def support_threshold(router: Router, x: torch.Tensor, chunk: int = 1 << 16) -> float:
    """The score below which the lowest 1% of validation rows fall."""
    with torch.no_grad():
        values = torch.cat([router(x[start : start + chunk].float())[:, SCORE_COUNT] for start in range(0, len(x), chunk)])
    ordered = values.sort().values
    return float(ordered[max(int(np.ceil(SUPPORT_QUANTILE * len(ordered))) - 1, 0)])


def train_routers(activations: Activations, rows: np.ndarray, output, *, settings: RouterSettings, device, log=print) -> None:
    """Build the anchor graph and train one Router per modality on `rows`."""
    routers, scales, thresholds, records = {}, {}, {}, {}
    rng = np.random.default_rng(settings.seed)
    groups = np.unique(activations.group[rows])
    validation_groups = rng.permutation(groups)[: max(1, int(round(len(groups) * settings.validation)))]
    is_validation = np.isin(activations.group[rows], validation_groups)
    for modality in (OTHER, VISION):
        name = MODALITY_NAMES[modality]
        mine = activations.modality[rows] == modality
        fit_rows, val_rows = np.sort(rows[mine & ~is_validation]), np.sort(rows[mine & is_validation])
        anchors = min(settings.anchors, len(fit_rows) // 2)
        log(f"{name}: {len(fit_rows):,} fitting rows, {len(val_rows):,} validation rows, {anchors:,} anchors")
        x_fit = activations.x(fit_rows).to(device)
        x_val = activations.x(val_rows).to(device)
        chosen = farthest_point_sample(x_fit.float(), anchors, seed=settings.seed)
        basis = build_basis(x_fit, chosen)
        log(f"{name}: sigma {basis.sigma:.4f}, second eigenvalue {float(basis.values[1]):.5f}")
        is_anchor = torch.zeros(len(x_fit), dtype=torch.bool, device=device)
        is_anchor[chosen] = True
        scores = torch.empty(len(x_fit), SCORE_COUNT)
        support = torch.empty(len(x_fit))
        rest = torch.nonzero(~is_anchor).flatten()
        scores[chosen.cpu()] = basis.vectors[:, 1 : SCORE_COUNT + 1].cpu()
        support[chosen.cpu()] = basis.support_targets.cpu()
        if len(rest):
            scores[rest.cpu()], support[rest.cpu()] = append_one(basis, x_fit[rest], scores=SCORE_COUNT)
        val_scores, val_support = append_one(basis, x_val, scores=SCORE_COUNT)
        scale = scores.std(dim=0).clamp_min(1e-30).reciprocal()
        del basis
        target = torch.cat((scores * scale, support[:, None]), dim=1).to(device)
        target_val = torch.cat((val_scores * scale, val_support[:, None]), dim=1).to(device)
        router, record = fit_router(x_fit, target, x_val, target_val, settings, log=log)
        routers[modality], scales[modality], records[name] = router, scale, record
        thresholds[modality] = support_threshold(router, x_val)
        log(f"{name}: kept epoch {record['epoch']}, sign agreement {record['sign_agreement']:.4f}, NMSE {record['nmse']:.5f}")
    save_routers(output, routers, layer=activations.layer, scales=scales, support_thresholds=thresholds, extra={"training": records, "anchors": settings.anchors})
