"""Read and write layer tables. The format is described in docs/FORMAT.md.

A table holds one predictor per retained region. A region is a sign prefix of
the 128-bit address: the modality bit followed by the 127 coordinate signs.
Regions in a table never overlap, so an address matches at most one entry.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .router import sha256

BLOCK = 128
MAX_RANK = 32


def row_bytes(output_size: int = 4096) -> int:
    """One stored vector: an INT8 code per output plus an FP16 scale per block."""
    return output_size + 2 * (output_size // BLOCK)


def predictor_bytes(rank: int, output_size: int = 4096) -> int:
    """A rank-r predictor stores r weight vectors and one intercept."""
    return (rank + 1) * row_bytes(output_size)


def quantize(coefficients: np.ndarray) -> bytes:
    """Encode FP32 vectors of shape [rows, output_size] as block-128 symmetric INT8."""
    rows, size = coefficients.shape
    blocks = np.asarray(coefficients, dtype=np.float32).reshape(rows, size // BLOCK, BLOCK)
    tiny = np.finfo(np.float16).tiny
    scales = np.maximum(np.abs(blocks).max(axis=2) / 127.0, tiny).astype(np.float16)
    codes = np.clip(np.rint(blocks / scales.astype(np.float32)[:, :, None]), -127, 127).astype(np.int8)
    return b"".join(codes[row].tobytes() + scales[row].astype("<f2").tobytes() for row in range(rows))


def dequantize(raw, output_size: int = 4096) -> np.ndarray:
    """Decode stored vectors to FP32, shape [rows, output_size]."""
    packed = np.ascontiguousarray(raw).reshape(-1, row_bytes(output_size))
    codes = packed[:, :output_size].view(np.int8).reshape(-1, output_size // BLOCK, BLOCK)
    scales = np.ascontiguousarray(packed[:, output_size:]).view("<f2").astype(np.float32)
    return (codes.astype(np.float32) * scales[:, :, None]).reshape(-1, output_size)


def pack_addresses(scores: torch.Tensor, modality: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Build 128-bit addresses as two int64 words holding the raw unsigned bits."""
    bits = torch.cat((modality.bool().reshape(-1, 1), scores >= 0), dim=1)
    shifts = torch.arange(63, -1, -1, dtype=torch.int64, device=scores.device)
    return (bits[:, :64].long() << shifts).sum(dim=1), (bits[:, 64:].long() << shifts).sum(dim=1)


def _as_signed(words: np.ndarray) -> torch.Tensor:
    """Map uint64 to int64 so that signed order equals unsigned order."""
    return torch.from_numpy((np.asarray(words, dtype=np.uint64) ^ np.uint64(1 << 63)).view(np.int64).copy())


class AddressIndex:
    """Find the sorted, non-overlapping prefix that contains each address."""

    def __init__(self, prefix_hi: np.ndarray, prefix_lo: np.ndarray, depth: np.ndarray, device="cpu") -> None:
        hi = np.asarray(prefix_hi, dtype=np.uint64)
        lo = np.asarray(prefix_lo, dtype=np.uint64)
        depth = np.asarray(depth, dtype=np.int64)
        all_ones = np.uint64((1 << 64) - 1)
        hi_free = np.clip(64 - depth, 0, 64).astype(np.uint64)
        lo_free = np.clip(128 - depth, 0, 64).astype(np.uint64)
        # Shifting a uint64 by 64 is undefined, so a whole free word is handled apart.
        hi_mask = np.where(hi_free == 64, all_ones, (np.uint64(1) << np.minimum(hi_free, np.uint64(63))) - np.uint64(1))
        lo_mask = np.where(lo_free == 64, all_ones, (np.uint64(1) << np.minimum(lo_free, np.uint64(63))) - np.uint64(1))
        self.count = len(hi)
        self.hi = _as_signed(hi).to(device)
        self.lo = _as_signed(lo).to(device)
        self.end_hi = _as_signed(hi | hi_mask).to(device)
        self.end_lo = _as_signed(lo | lo_mask).to(device)

    def lookup(self, hi: torch.Tensor, lo: torch.Tensor) -> torch.Tensor:
        """Return the entry index for each address, or -1 when none matches."""
        if not self.count:
            return torch.full_like(hi, -1)
        hi, lo = hi ^ -(1 << 63), lo ^ -(1 << 63)
        left, right = torch.zeros_like(hi), torch.full_like(hi, self.count)
        for _ in range(self.count.bit_length()):
            middle = (left + right) // 2
            probe = middle.clamp(max=self.count - 1)
            smaller = (self.hi[probe] < hi) | ((self.hi[probe] == hi) & (self.lo[probe] <= lo))
            active = left < right
            left = torch.where(active & smaller, middle + 1, left)
            right = torch.where(active & ~smaller, middle, right)
        slot = (left - 1).clamp(min=0)
        inside = (hi < self.end_hi[slot]) | ((hi == self.end_hi[slot]) & (lo <= self.end_lo[slot]))
        return torch.where((left > 0) & inside, slot, -1)


@dataclass
class Table:
    """One layer's predictors. The payload stays memory-mapped in host memory."""

    root: Path
    manifest: dict
    control: dict[str, np.ndarray]
    payload: np.ndarray
    output_size: int

    @classmethod
    def load(cls, root: str | Path, *, verify: bool = False) -> "Table":
        root = Path(root)
        manifest = json.loads((root / "manifest.json").read_text())
        if verify:
            for name, file in (("payload", "payload.bin"), ("control", "control.npz")):
                if sha256(root / file) != manifest[f"{name}_sha256"]:
                    raise ValueError(f"Table checksum differs: {root / file}")
        empty = (root / "payload.bin").stat().st_size == 0
        payload = np.zeros(0, dtype=np.uint8) if empty else np.memmap(root / "payload.bin", mode="r", dtype=np.uint8)
        with np.load(root / "control.npz", allow_pickle=False) as file:
            control = {key: file[key].copy() for key in file.files}
        return cls(root, manifest, control, payload, int(manifest.get("output_size", 4096)))

    @property
    def layer(self) -> int:
        return int(self.manifest["layer"])

    def __len__(self) -> int:
        return len(self.control["rank"])

    def coefficients(self, entry: int) -> np.ndarray:
        """Return [rank + 1, output_size] FP32 vectors; row 0 is the intercept."""
        start = int(self.control["offset"][entry])
        return dequantize(self.payload[start : start + int(self.control["bytes"][entry])], self.output_size)


def write_table(
    root: str | Path,
    entries: list[dict],
    *,
    layer: int,
    error_budget: float,
    budget_gib: float,
    support_width: float,
    output_size: int,
    support_thresholds: dict[str, float] | None,
    extra: dict | None = None,
) -> Table:
    """Write a table from fitted entries, sorted by address.

    Each entry has prefix_hi, prefix_lo, depth, coordinates, coefficients, support_min, support_max.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    entries = sorted(entries, key=lambda item: (item["prefix_hi"], item["prefix_lo"]))
    count = len(entries)
    coordinates = np.zeros((count, MAX_RANK), dtype=np.int16)
    support_min = np.zeros((count, MAX_RANK), dtype=np.float32)
    support_max = np.zeros((count, MAX_RANK), dtype=np.float32)
    offset = np.zeros(count, dtype=np.int64)
    size = np.zeros(count, dtype=np.int64)
    rank = np.zeros(count, dtype=np.int16)
    position = 0
    with open(root / "payload.bin", "wb") as file:
        for index, entry in enumerate(entries):
            data = quantize(entry["coefficients"])
            file.write(data)
            count_r = len(entry["coordinates"])
            rank[index] = count_r
            coordinates[index, :count_r] = entry["coordinates"]
            support_min[index, :count_r] = entry["support_min"]
            support_max[index, :count_r] = entry["support_max"]
            offset[index], size[index] = position, len(data)
            position += len(data)
    np.savez(
        root / "control.npz",
        prefix_hi=np.array([entry["prefix_hi"] for entry in entries], dtype=np.uint64),
        prefix_lo=np.array([entry["prefix_lo"] for entry in entries], dtype=np.uint64),
        depth=np.array([entry["depth"] for entry in entries], dtype=np.int16),
        rank=rank,
        coordinates=coordinates,
        support_min=support_min,
        support_max=support_max,
        offset=offset,
        bytes=size,
    )
    manifest = {
        "kind": "mlp-cache-table-v1",
        "layer": layer,
        "actions": count,
        "gate": error_budget,
        "budget_gib": budget_gib,
        "support_tau": support_width,
        "output_size": output_size,
        "serialized_cpu_bytes": position,
        "payload_sha256": sha256(root / "payload.bin"),
        "control_sha256": sha256(root / "control.npz"),
        "learned_gate": (
            {"mode": "calibrated", "class_thresholds": support_thresholds}
            if support_thresholds is not None
            else {"mode": "disabled_uncalibrated"}
        ),
    }
    if extra:
        manifest.update(extra)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return Table.load(root)
