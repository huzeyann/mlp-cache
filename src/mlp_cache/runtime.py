"""Serve MLP calls from a table and fall back to the original MLP on a miss.

The Router and lookup run on the model's device. Predictor coefficients stay in
host memory, so hits are reconstructed on the CPU and copied back.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .models import decoder_layers, token_modality
from .router import OTHER, SCORE_COUNT, VISION, load_routers
from .table import MAX_RANK, AddressIndex, Table, pack_addresses


@dataclass
class Prediction:
    """The outcome of a lookup for a flat batch of rows."""

    served: torch.Tensor  # bool mask of rows answered by the table
    rows: torch.Tensor  # indices of served rows
    outputs: np.ndarray  # FP32 predictions for those rows, in `rows` order
    reasons: dict[str, torch.Tensor] = field(default_factory=dict)


class LayerCache:
    def __init__(self, table: Table, routers: dict[int, torch.nn.Module], *, device, dtype=torch.bfloat16, support_width=None) -> None:
        self.table = table
        self.layer = table.layer
        self.routers = {key: router.to(device=device, dtype=dtype).eval().requires_grad_(False) for key, router in routers.items()}
        self.dtype = dtype
        self.device = torch.device(device)
        self.output_size = table.output_size
        self.stats: Counter = Counter()
        control = table.control
        self.index = AddressIndex(control["prefix_hi"], control["prefix_lo"], control["depth"], device)
        self.coordinates = torch.from_numpy(control["coordinates"].astype(np.int64)).to(device)
        ranks = torch.from_numpy(control["rank"].astype(np.int64)).to(device)
        self.rank_mask = torch.arange(MAX_RANK, device=device)[None, :] < ranks[:, None]
        width = float(table.manifest["support_tau"] if support_width is None else support_width)
        lower = torch.from_numpy(control["support_min"]).to(device)
        upper = torch.from_numpy(control["support_max"]).to(device)
        center, radius = (lower + upper) * 0.5, (upper - lower) * 0.5 * width
        self.lower, self.upper = center - radius, center + radius
        gate = table.manifest.get("learned_gate", {})
        thresholds = gate.get("class_thresholds") if gate.get("mode") == "calibrated" else None
        self.thresholds = None if thresholds is None else torch.tensor([thresholds["other"], thresholds["vision"]], device=device)

    def score(self, flat: torch.Tensor, modality: torch.Tensor) -> torch.Tensor:
        """Run each row through the Router of its modality."""
        output = torch.empty((len(flat), SCORE_COUNT + 1), dtype=self.dtype, device=flat.device)
        for key in (OTHER, VISION):
            rows = torch.nonzero(modality == key, as_tuple=False).flatten()
            if rows.numel():
                output[rows] = self.routers[key](flat[rows].to(self.dtype))
        return output

    def predict(self, flat: torch.Tensor, modality: torch.Tensor) -> Prediction:
        scores = self.score(flat, modality)
        finite = torch.isfinite(scores[:, :SCORE_COUNT]).all(dim=1) & torch.isfinite(flat).all(dim=1)
        support_score = scores[:, SCORE_COUNT].float()
        if self.thresholds is None:
            accepted = torch.ones_like(finite)
        else:
            accepted = torch.isfinite(support_score) & (support_score >= self.thresholds[modality.long()])
        slot = self.index.lookup(*pack_addresses(scores[:, :SCORE_COUNT], modality))
        candidates = torch.nonzero(finite & accepted & (slot >= 0), as_tuple=False).flatten()
        entries = slot[candidates]
        selected = scores[candidates[:, None], self.coordinates[entries]]
        inside = ((selected >= self.lower[entries]) & (selected <= self.upper[entries])) | ~self.rank_mask[entries]
        supported = inside.all(dim=1)
        hit_rows = candidates[supported]
        hit_scores = selected[supported].float().cpu().numpy()
        hit_entries = entries[supported].cpu().numpy()
        outputs = self._reconstruct(hit_entries, hit_scores)
        good = np.isfinite(outputs).all(axis=1)
        keep = torch.from_numpy(good).to(flat.device)
        rows = hit_rows[keep]
        served = torch.zeros(len(flat), dtype=torch.bool, device=flat.device)
        served[rows] = True
        unsupported = torch.zeros_like(served)
        unsupported[candidates[~supported]] = True
        bad_output = torch.zeros_like(served)
        bad_output[hit_rows[~keep]] = True
        reasons = {
            "rows": torch.ones_like(served),
            "hit": served,
            "fallback_nonfinite_input": ~finite,
            "fallback_support_score": finite & ~accepted,
            "fallback_no_entry": finite & accepted & (slot < 0),
            "fallback_support_range": unsupported,
            "fallback_nonfinite_output": bad_output,
        }
        return Prediction(served, rows, outputs[good], reasons)

    def _reconstruct(self, entries: np.ndarray, scores: np.ndarray) -> np.ndarray:
        """Compute intercept + selected scores @ weights, decoding each entry once."""
        result = np.empty((len(entries), self.output_size), dtype=np.float32)
        if not len(entries):
            return result
        order = np.argsort(entries, kind="stable")
        bounds = np.flatnonzero(np.r_[True, np.diff(entries[order]) != 0, True])
        ranks = self.table.control["rank"]
        for start, stop in zip(bounds, bounds[1:]):
            visits = order[start:stop]
            entry = int(entries[visits[0]])
            coefficients = self.table.coefficients(entry)
            result[visits] = scores[visits, : int(ranks[entry])] @ coefficients[1:] + coefficients[0]
        return result

    def __call__(self, x: torch.Tensor, modality: torch.Tensor, mlp, phase: str) -> torch.Tensor:
        flat = x.reshape(-1, x.shape[-1])
        hit = self.predict(flat, modality)
        if hit.rows.numel():
            output = torch.empty_like(flat)
            output[hit.rows] = torch.from_numpy(hit.outputs).to(device=x.device, dtype=x.dtype)
            missed = torch.nonzero(~hit.served, as_tuple=False).flatten()
            if missed.numel():
                output[missed] = mlp(flat[missed])
            output = output.reshape(x.shape)
        else:
            output = mlp(x)
        for name, mask in hit.reasons.items():
            self.stats[f"{phase}/combined/{name}"] += int(mask.sum())
            self.stats[f"{phase}/other/{name}"] += int((mask & (modality == OTHER)).sum())
            self.stats[f"{phase}/vision/{name}"] += int((mask & (modality == VISION)).sum())
        return output


class CachedMLP(torch.nn.Module):
    """Stands in for a layer's MLP and asks its LayerCache first."""

    def __init__(self, original: torch.nn.Module, cache: LayerCache, handle: "CacheHandle") -> None:
        super().__init__()
        self.original = original
        self.cache = cache
        self.handle = handle

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cache(x, self.handle.modality, self.original, self.handle.phase)


class CacheHandle:
    """Returned by `attach`. Reports hit rates and restores the model on `detach`."""

    def __init__(self, model) -> None:
        self.model = model
        self.modality = None
        self.phase = None
        self.caches: list[LayerCache] = []
        self._originals: list[tuple[int, torch.nn.Module]] = []
        self._hook = model.register_forward_pre_hook(self._begin, with_kwargs=True)

    def _begin(self, module, args, kwargs) -> None:
        ids = kwargs.get("input_ids", args[0] if args else None)
        if ids is None or ids.ndim != 2:
            raise ValueError("The cache needs input_ids to tell image tokens from other tokens")
        self.phase = "prefill" if ids.shape[1] > 1 else "decode"
        self.modality = token_modality(self.model, ids)

    def stats(self) -> dict:
        def total(values: Counter, domain: str) -> dict:
            attempts = sum(values[f"{phase}/{domain}/rows"] for phase in ("prefill", "decode"))
            hits = sum(values[f"{phase}/{domain}/hit"] for phase in ("prefill", "decode"))
            return {"hits": hits, "attempts": attempts, "rate": hits / attempts if attempts else 0.0}

        merged = sum((cache.stats for cache in self.caches), Counter())
        return {
            "combined": total(merged, "combined"),
            "vision": total(merged, "vision"),
            "other": total(merged, "other"),
            "per_layer": {cache.layer: total(cache.stats, "combined") for cache in self.caches},
        }

    def reset_stats(self) -> None:
        for cache in self.caches:
            cache.stats.clear()

    def detach(self) -> None:
        layers = decoder_layers(self.model)
        for index, original in self._originals:
            layers[index].mlp = original
        self._originals.clear()
        self._hook.remove()

    def __enter__(self) -> "CacheHandle":
        return self

    def __exit__(self, *_) -> None:
        self.detach()


def find_table_dir(cache: Path, table: str | None) -> Path:
    if table is not None:
        return cache / table
    names = sorted(path.name for path in cache.glob("cache*") if path.is_dir())
    if len(names) != 1:
        raise ValueError(f"Choose one table with `table=`; found {names}")
    return cache / names[0]


def default_layers(cache: Path, table_dir: Path) -> list[int]:
    """Use every layer on disk, minus those the published mask disables."""
    present = sorted(int(path.name.split("_")[1]) for path in table_dir.glob("layer_*"))
    config = cache / "configs" / "paper.json"
    if not config.is_file():
        return present
    enabled = set(json.loads(config.read_text())["enabled_layers"])
    return [index for index in present if index in enabled]


def attach(model, cache: str | Path, *, table: str | None = None, layers=None, support_width=None, verify=False) -> CacheHandle:
    """Serve the given model's MLP calls from a cache directory until `detach`."""
    cache = Path(cache)
    table_dir = find_table_dir(cache, table)
    selected = default_layers(cache, table_dir) if layers is None else list(layers)
    device = next(model.parameters()).device
    all_layers = decoder_layers(model)
    handle = CacheHandle(model)
    try:
        for index in selected:
            routers = load_routers(cache / "routers" / f"layer_{index:02d}", device=device, verify=verify)
            loaded = Table.load(table_dir / f"layer_{index:02d}", verify=verify)
            layer_cache = LayerCache(loaded, routers, device=device, support_width=support_width)
            handle.caches.append(layer_cache)
            handle._originals.append((index, all_layers[index].mlp))
            all_layers[index].mlp = CachedMLP(all_layers[index].mlp, layer_cache, handle)
    except BaseException:
        handle.detach()
        raise
    return handle
