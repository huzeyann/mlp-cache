"""Turn activations and a Router into a layer table, in three passes.

1. Compute addresses and build the candidate tree.
2. Accumulate moments of a 128-dimensional output projection, fit every candidate
   on them, and select a policy under the budgets.
3. Refit the selected regions with all outputs, quantize them, and measure the
   stored predictors on the construction rows.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..router import OTHER, SCORE_COUNT, VISION, MODALITY_NAMES
from ..runtime import LayerCache
from ..table import Table, dequantize, pack_addresses, predictor_bytes, quantize, write_table
from .activations import Activations
from .fit import DENOMINATOR_FLOOR, DESIGN, RANKS, fit_full_output, fit_ranks, projection_matrix
from .select import Policy, select_policy
from .tree import Forest, build_forest

GIB = 2**30


@torch.no_grad()
def score_rows(routers, activations: Activations, rows: np.ndarray, *, device, chunk: int = 1 << 15) -> torch.Tensor:
    """Run Routers in BF16, as the runtime does. Returns FP32 outputs on the CPU."""
    modality = activations.modality[rows]
    output = torch.empty(len(rows), SCORE_COUNT + 1)
    for key in (OTHER, VISION):
        positions = np.flatnonzero(modality == key)
        router = routers[key].to(device=device, dtype=torch.bfloat16)
        for start in range(0, len(positions), chunk):
            part = positions[start : start + chunk]
            result = router(activations.x(rows[part]).to(device))
            output[torch.from_numpy(part)] = result.float().cpu()
    return output


def to_words(tensor: torch.Tensor) -> np.ndarray:
    return tensor.numpy().astype(np.int64).view(np.uint64)


class Rows:
    """Construction rows sorted by address, keeping the data the fits need in memory."""

    def __init__(self, activations: Activations, rows: np.ndarray, scores: torch.Tensor, thresholds: dict[str, float] | None) -> None:
        modality = torch.from_numpy(activations.modality[rows].astype(np.int64))
        finite = torch.isfinite(scores).all(dim=1)
        accepted = finite
        if thresholds is not None:
            limits = torch.tensor([thresholds["other"], thresholds["vision"]])
            accepted = finite & (scores[:, SCORE_COUNT] >= limits[modality])
        self.total = len(rows)
        served = torch.nonzero(accepted).flatten().numpy()
        hi, lo = pack_addresses(scores[served, :SCORE_COUNT], modality[served])
        hi_words, lo_words = to_words(hi), to_words(lo)
        order = np.lexsort((lo_words, hi_words))
        self.hi, self.lo = hi_words[order], lo_words[order]
        self.indices = rows[served[order]]
        self.scores = scores[served[order], :SCORE_COUNT]
        self.y = activations.y(self.indices).float()
        self.r = activations.r(self.indices).float()

    def __len__(self) -> int:
        return len(self.indices)


@torch.no_grad()
def fit_candidates(forest: Forest, data: Rows, *, device, chunk: int = 1 << 14, node_batch: int = 2048, log=print) -> tuple[np.ndarray, np.ndarray]:
    """Return hit mass per node and squared projected error per node and rank."""
    size = len(forest)
    projection = torch.from_numpy(projection_matrix(data.y.shape[1])).to(device)
    width = projection.shape[1]
    gram = torch.zeros(size, DESIGN, DESIGN, dtype=torch.float64)
    cross = torch.zeros(size, DESIGN, width, dtype=torch.float64)
    energy = torch.zeros(size, dtype=torch.float64)
    owner = torch.from_numpy(forest.owners(len(data)))
    for start in range(0, len(data), chunk):
        stop = min(start + chunk, len(data))
        who = owner[start:stop]
        mine = torch.nonzero(who >= 0).flatten()
        if not mine.numel():
            continue
        who = who[mine]
        y, r = data.y[start:stop][mine].to(device), data.r[start:stop][mine].to(device)
        scores = data.scores[start:stop][mine].to(device).double()
        design = torch.cat((torch.ones(len(mine), 1, dtype=torch.float64, device=device), scores), dim=1)
        target = (y @ projection).double()
        residual = ((r + y) @ projection).double()
        weight = residual.square().sum(dim=1).clamp_min(DENOMINATOR_FLOOR).reciprocal()
        unique, local = who.unique(return_inverse=True)
        local = local.to(device)
        weighted = design * weight[:, None]
        part_gram = torch.zeros(len(unique), DESIGN, DESIGN, dtype=torch.float64, device=device)
        part_gram.index_add_(0, local, weighted[:, :, None] * design[:, None, :])
        part_cross = torch.zeros(len(unique), DESIGN, width, dtype=torch.float64, device=device)
        part_cross.index_add_(0, local, weighted[:, :, None] * target[:, None, :])
        part_energy = torch.zeros(len(unique), dtype=torch.float64, device=device)
        part_energy.index_add_(0, local, weight * target.square().sum(dim=1))
        gram.index_add_(0, unique, part_gram.cpu())
        cross.index_add_(0, unique, part_cross.cpu())
        energy.index_add_(0, unique, part_energy.cpu())
    hit = (forest.end - forest.start).astype(np.float64)
    errors = np.full((size, len(RANKS)), np.nan)
    rows = torch.from_numpy(forest.end - forest.start)
    parents = torch.from_numpy(forest.parent)
    for level in forest.levels:
        ids = torch.from_numpy(level)
        retain = ids[torch.from_numpy(forest.retainable[level])]
        for start in range(0, len(retain), node_batch):
            part = retain[start : start + node_batch]
            error, _ = fit_ranks(gram[part].to(device), cross[part].to(device), energy[part].to(device), rows[part].to(device))
            errors[part.numpy()] = error.cpu().numpy()
        linked = ids[parents[ids] >= 0]
        if linked.numel():
            gram.index_add_(0, parents[linked], gram[linked])
            cross.index_add_(0, parents[linked], cross[linked])
            energy.index_add_(0, parents[linked], energy[linked])
    return hit, errors


@torch.no_grad()
def fit_policy(forest: Forest, policy: Policy, data: Rows, *, device) -> tuple[list[dict], float]:
    """Refit selected regions with full outputs. Returns entries and total stored error."""
    entries, total_error = [], 0.0
    output_size = data.y.shape[1]
    for node, position in zip(policy.nodes.tolist(), policy.rank_positions.tolist()):
        begin, stop = int(forest.start[node]), int(forest.end[node])
        scores = data.scores[begin:stop].to(device).double()
        y = data.y[begin:stop].to(device).double()
        target_energy = (data.r[begin:stop].to(device).double() + y).square().sum(dim=1)
        weight = target_energy.clamp_min(DENOMINATOR_FLOOR).reciprocal()
        design = torch.cat((torch.ones(len(scores), 1, dtype=torch.float64, device=device), scores), dim=1)
        coordinates, coefficients = fit_full_output(design, y, weight, RANKS[position])
        stored = torch.from_numpy(dequantize(np.frombuffer(quantize(coefficients), dtype=np.uint8), output_size)).to(device)
        selected = scores[:, torch.from_numpy(coordinates.astype(np.int64)).to(device)].float()
        predicted = selected @ stored[1:] + stored[0]
        total_error += float(((predicted.double() - y).square().sum(dim=1) * weight).sum())
        chosen = data.scores[begin:stop][:, torch.from_numpy(coordinates.astype(np.int64))]
        entries.append({
            "prefix_hi": int(forest.prefix_hi[node]),
            "prefix_lo": int(forest.prefix_lo[node]),
            "depth": int(forest.depth[node]),
            "coordinates": coordinates,
            "coefficients": coefficients,
            "support_min": chosen.min(dim=0).values.numpy(),
            "support_max": chosen.max(dim=0).values.numpy(),
        })
    return entries, total_error


def build_table(
    activations: Activations,
    rows: np.ndarray,
    routers,
    output,
    *,
    error_budget: float,
    budget_gib: float,
    support_width: float = 1.25,
    thresholds: dict[str, float] | None = None,
    device,
    retries: int = 3,
    log=print,
) -> Table:
    """Build one layer's table and check its measured error against the budget."""
    output = Path(output)
    output_size = activations.hidden_size
    scores = score_rows(routers, activations, rows, device=device)
    data = Rows(activations, rows, scores, thresholds)
    log(f"{data.total:,} construction rows, {len(data):,} accepted by the support score")
    forest = build_forest(data.hi, data.lo)
    log(f"{len(forest):,} candidate nodes")
    hit, errors = fit_candidates(forest, data, device=device, log=log)
    costs = np.array([predictor_bytes(rank, output_size) for rank in RANKS], dtype=np.float64)
    search_budget = error_budget
    for attempt in range(retries):
        policy = select_policy(forest, hit, errors, costs, data.total, budget_bytes=budget_gib * GIB, error_budget=search_budget, log=log)
        entries, stored_error = fit_policy(forest, policy, data, device=device)
        measured = stored_error / data.total
        log(f"stored predictors: error {measured:.6f}, budget {error_budget:.6f}")
        if measured <= error_budget or attempt == retries - 1:
            break
        # Projected-output estimates can be optimistic. Tighten the search and retry.
        search_budget *= 0.95 * error_budget / measured
    if measured > error_budget:
        log(f"warning: measured error {measured:.6f} is above the budget {error_budget:.6f}")
    return write_table(
        output,
        entries,
        layer=activations.layer,
        error_budget=error_budget,
        budget_gib=budget_gib,
        support_width=support_width,
        output_size=output_size,
        support_thresholds=thresholds,
        extra={
            "construction": {
                "rows": data.total,
                "hit_rate": float(hit[policy.nodes].sum()) / data.total,
                "residual_nmse": measured,
            }
        },
    )


@torch.no_grad()
def evaluate(table: Table, routers, activations: Activations, rows: np.ndarray, *, device, support_width=None, chunk: int = 1 << 15) -> dict:
    """Measure hit rate and residual NMSE on rows. Fallback counts as zero error."""
    cache = LayerCache(table, routers, device=device, support_width=support_width)
    hits, error = 0, 0.0
    per_modality = {MODALITY_NAMES[key]: [0, 0] for key in (OTHER, VISION)}
    for start in range(0, len(rows), chunk):
        part = rows[start : start + chunk]
        flat = activations.x(part).to(device)
        modality = torch.from_numpy(activations.modality[part]).to(device)
        result = cache.predict(flat, modality)
        served = result.rows.cpu().numpy()
        hits += len(served)
        for key in (OTHER, VISION):
            mine = modality == key
            per_modality[MODALITY_NAMES[key]][0] += int(result.served[mine].sum())
            per_modality[MODALITY_NAMES[key]][1] += int(mine.sum())
        if len(served):
            y = activations.y(part[served]).double()
            r = activations.r(part[served]).double()
            predicted = torch.from_numpy(result.outputs).double()
            denominator = (r + y).square().sum(dim=1).clamp_min(DENOMINATOR_FLOOR)
            error += float(((predicted - y).square().sum(dim=1) / denominator).sum())
    return {
        "rows": len(rows),
        "hit_rate": hits / max(len(rows), 1),
        "residual_nmse": error / max(len(rows), 1),
        "hit_rate_by_modality": {name: value[0] / max(value[1], 1) for name, value in per_modality.items()},
    }
