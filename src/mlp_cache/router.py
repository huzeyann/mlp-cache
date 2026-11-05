"""The Router: a small SwiGLU MLP that predicts spectral coordinates.

One layer has two Routers, one for Vision tokens and one for all other tokens.
Each outputs 127 coordinates followed by one support score.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

SCORE_COUNT = 127
OUTPUT_SIZE = SCORE_COUNT + 1
OTHER, VISION = 0, 1
MODALITY_NAMES = {OTHER: "other", VISION: "vision"}


class Router(torch.nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 512) -> None:
        super().__init__()
        self.input_projection = torch.nn.Linear(input_size, 2 * hidden_size)
        self.output_projection = torch.nn.Linear(hidden_size, OUTPUT_SIZE)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.input_projection(x).chunk(2, dim=-1)
        return self.output_projection(torch.nn.functional.silu(gate) * up)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_routers(root: str | Path, *, device="cpu", dtype=torch.float32, verify: bool = False) -> dict[int, Router]:
    """Load the Vision and Other Routers of one layer from `root`."""
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    routers = {}
    for modality, name in MODALITY_NAMES.items():
        record = manifest["checkpoints"][name]
        path = root / record["path"]
        if verify and sha256(path) != record["sha256"]:
            raise ValueError(f"Router checksum differs: {path}")
        state = load_file(str(path), device="cpu")
        input_size = state["input_projection.weight"].shape[1]
        hidden_size = state["input_projection.weight"].shape[0] // 2
        router = Router(input_size, hidden_size)
        router.load_state_dict(state, strict=True)
        routers[modality] = router.to(device=device, dtype=dtype).eval()
    return routers


def save_routers(
    root: str | Path,
    routers: dict[int, Router],
    *,
    layer: int,
    scales: dict[int, torch.Tensor],
    support_thresholds: dict[int, float] | None = None,
    extra: dict | None = None,
) -> None:
    """Write Routers in the layout used by the published Hugging Face artifacts."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    checkpoints = {}
    for modality, name in MODALITY_NAMES.items():
        path = root / f"{name}.safetensors"
        state = {key: value.detach().float().cpu().contiguous() for key, value in routers[modality].state_dict().items()}
        save_file(state, str(path))
        checkpoints[name] = {
            "path": path.name,
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
            "spectral_scale_to_unit_std": [float(value) for value in scales[modality]],
        }
    first = routers[OTHER].input_projection
    manifest = {
        "kind": "mlp-cache-router-v1",
        "layer": layer,
        "model_hidden_size": first.weight.shape[1],
        "router_hidden_size": first.weight.shape[0] // 2,
        "spectral_score_count": SCORE_COUNT,
        "output_order": ["spectral_1..127", "log_gate"],
        "checkpoints": checkpoints,
    }
    if support_thresholds is not None:
        manifest["support_thresholds"] = {MODALITY_NAMES[key]: float(value) for key, value in support_thresholds.items()}
    if extra:
        manifest.update(extra)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
