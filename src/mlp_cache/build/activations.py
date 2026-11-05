"""Capture MLP activations from a real model and store them on disk.

For one layer, each row holds the MLP input x, the MLP output y, and r, the
residual before the normalization that precedes the MLP. Values stay in BF16 and
are stored as raw 16-bit words.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ..models import decoder_layers, generate, token_modality


class Activations:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.meta = json.loads((self.root / "meta.json").read_text())
        self.rows = int(self.meta["rows"])
        self.hidden_size = int(self.meta["hidden_size"])
        self.layer = int(self.meta["layer"])
        self.modality = np.fromfile(self.root / "modality.bin", dtype=np.uint8)
        self.group = np.fromfile(self.root / "group.bin", dtype=np.int32)

    def _read(self, name: str, rows: np.ndarray) -> torch.Tensor:
        words = np.memmap(self.root / f"{name}.bin", mode="r", dtype=np.uint16, shape=(self.rows, self.hidden_size))
        return torch.from_numpy(np.array(words[rows])).view(torch.bfloat16)

    def x(self, rows: np.ndarray) -> torch.Tensor:
        return self._read("x", rows)

    def y(self, rows: np.ndarray) -> torch.Tensor:
        return self._read("y", rows)

    def r(self, rows: np.ndarray) -> torch.Tensor:
        return self._read("r", rows)

    def split(self, holdout: float, *, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Split rows by group, so that rows of one image stay on one side."""
        groups = np.unique(self.group)
        shuffled = np.random.default_rng(seed).permutation(groups)
        held = set(shuffled[: int(round(len(groups) * holdout))].tolist())
        mask = np.isin(self.group, list(held))
        return np.flatnonzero(~mask), np.flatnonzero(mask)


class ActivationWriter:
    """Append rows to the activation files. Close it to write the metadata."""

    def __init__(self, root: str | Path, *, layer: int) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        if (self.root / "meta.json").exists():
            raise FileExistsError(f"Activations already exist in {self.root}")
        self.layer = layer
        self.rows = 0
        self.hidden_size = None
        self.files = {name: open(self.root / f"{name}.bin", "wb") for name in ("x", "y", "r", "modality", "group")}

    @staticmethod
    def _words(tensor: torch.Tensor) -> np.ndarray:
        return tensor.detach().to("cpu", torch.bfloat16).view(torch.uint16).numpy()

    def append(self, x: torch.Tensor, y: torch.Tensor, r: torch.Tensor, modality: torch.Tensor, group: int) -> None:
        self.hidden_size = x.shape[-1]
        for name, tensor in (("x", x), ("y", y), ("r", r)):
            self._words(tensor.reshape(-1, self.hidden_size)).tofile(self.files[name])
        rows = modality.numel()
        modality.detach().cpu().numpy().astype(np.uint8).tofile(self.files["modality"])
        np.full(rows, group, dtype=np.int32).tofile(self.files["group"])
        self.rows += rows

    def close(self, **extra) -> Activations:
        for file in self.files.values():
            file.close()
        meta = {"rows": self.rows, "hidden_size": self.hidden_size, "layer": self.layer, "dtype": "bf16-raw-u16", **extra}
        (self.root / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        return Activations(self.root)


def read_questions(path: str | Path) -> list[dict]:
    """Read a JSONL file. Each line has `question` and optionally `image`."""
    path = Path(path)
    rows = []
    with open(path) as file:
        for line in file:
            if line.strip():
                row = json.loads(line)
                if row.get("image") and not Path(row["image"]).is_absolute():
                    row["image"] = str(path.parent / row["image"])
                rows.append(row)
    return rows


@torch.inference_mode()
def capture(model, processor, questions: list[dict], *, layer: int, output: str | Path, limit: int, max_new_tokens: int = 64, progress=None) -> Activations:
    """Generate answers with the original model and record one layer's MLP calls.

    Recording stops at the first question boundary after `limit` rows.
    """
    target = decoder_layers(model)[layer]
    writer = ActivationWriter(output, layer=layer)
    state = {"group": 0, "modality": None, "r": None}

    def on_model(module, args, kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        state["modality"] = token_modality(model, ids)

    def on_norm(module, args):
        state["r"] = args[0]

    def on_mlp(module, args, result):
        writer.append(args[0], result, state["r"], state["modality"], state["group"])

    hooks = [
        model.register_forward_pre_hook(on_model, with_kwargs=True),
        target.post_attention_layernorm.register_forward_pre_hook(on_norm),
        target.mlp.register_forward_hook(on_mlp),
    ]
    groups: dict[str, int] = {}
    used = 0
    try:
        for index, row in enumerate(questions):
            if writer.rows >= limit:
                break
            key = row.get("image") or f"question-{index}"
            state["group"] = groups.setdefault(key, len(groups))
            generate(model, processor, row["question"], image=row.get("image"), max_new_tokens=max_new_tokens, question_id=str(row.get("id", index)))
            used = index + 1
            if progress:
                progress(used, writer.rows)
    finally:
        for hook in hooks:
            hook.remove()
    return writer.close(questions=used, max_new_tokens=max_new_tokens)
