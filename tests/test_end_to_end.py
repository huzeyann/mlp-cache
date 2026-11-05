"""Build and run a cache on a toy MLP, on the CPU, through the real code paths."""
import json

import numpy as np
import pytest
import torch

from mlp_cache.build.activations import Activations, ActivationWriter
from mlp_cache.build.table_builder import build_table, evaluate
from mlp_cache.build.train_router import RouterSettings, train_routers
from mlp_cache.router import load_routers
from mlp_cache.runtime import attach

HIDDEN = 256
IMAGE_TOKEN = 7


class ToyLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.post_attention_layernorm = torch.nn.Identity()
        self.mlp = torch.nn.Sequential(torch.nn.Linear(HIDDEN, 64), torch.nn.Tanh(), torch.nn.Linear(64, HIDDEN))


class ToyBackbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([ToyLayer()])


class ToyModel(torch.nn.Module):
    """Treats each token id as an index into a bank of fixed inputs."""

    def __init__(self, bank):
        super().__init__()
        self.model = ToyBackbone()
        self.bank = torch.nn.Parameter(bank, requires_grad=False)
        self.config = type("Config", (), {"image_token_id": IMAGE_TOKEN})()

    def forward(self, input_ids=None):
        x = self.bank[input_ids % len(self.bank)]
        layer = self.model.layers[0]
        return x + layer.mlp(layer.post_attention_layernorm(x))


def sample_inputs(rows, generator):
    centers = 6.0 * torch.randn(24, HIDDEN, generator=generator)
    which = torch.randint(24, (rows,), generator=generator)
    return centers[which] + 0.05 * torch.randn(rows, HIDDEN, generator=generator), which


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("cache")
    generator = torch.Generator().manual_seed(0)
    x, which = sample_inputs(3200, generator)
    torch.manual_seed(0)
    model = ToyModel(x[:64].clone())
    mlp = model.model.layers[0].mlp
    with torch.no_grad():
        y = mlp(x)
    residual = 20.0 * torch.randn(len(x), HIDDEN, generator=generator)
    writer = ActivationWriter(root / "activations", layer=0)
    modality = (which % 2).to(torch.uint8)
    for group, rows in enumerate(torch.arange(len(x)).split(8)):
        writer.append(x[rows], y[rows], residual[rows], modality[rows], group)
    activations = writer.close()
    train, held = activations.split(0.1)
    settings = RouterSettings(anchors=350, epochs=8, batch_size=64, validation=0.1)
    train_routers(activations, train, root / "routers" / "layer_00", settings=settings, device="cpu", log=lambda *_: None)
    routers = load_routers(root / "routers" / "layer_00")
    manifest = json.loads((root / "routers" / "layer_00" / "manifest.json").read_text())
    table = build_table(
        activations, train, routers, root / "cache" / "layer_00",
        error_budget=0.01, budget_gib=1.0,
        thresholds=None, device="cpu", log=lambda *_: None,
    )
    return root, model, activations, train, held, routers, table, manifest


def test_router_manifest_records_thresholds(built):
    *_, manifest = built
    assert set(manifest["support_thresholds"]) == {"other", "vision"}
    assert manifest["spectral_score_count"] == 127


def test_table_meets_error_budget_on_construction_rows(built):
    *_, table, _ = built
    assert len(table) > 0
    assert table.manifest["construction"]["residual_nmse"] <= 0.01
    assert table.manifest["construction"]["hit_rate"] > 0.1
    control = table.control
    assert (control["depth"] >= 24).all()
    assert np.all(np.diff(control["prefix_hi"].astype(np.float64)) >= 0)
    assert int(control["bytes"].sum()) == table.manifest["serialized_cpu_bytes"]


def test_evaluation_on_held_out_rows(built):
    _, _, activations, _, held, routers, table, _ = built
    result = evaluate(table, routers, activations, held, device="cpu")
    assert result["rows"] == len(held)
    assert 0.0 <= result["hit_rate"] <= 1.0
    assert result["residual_nmse"] < 0.05


def test_attached_model_replaces_hits_and_falls_back_on_misses(built):
    root, model, *_ = built
    ids = torch.arange(64)[None, :]
    original = model(input_ids=ids).detach()
    with attach(model, root) as handle:
        cached = model(input_ids=ids).detach()
        stats = handle.stats()
    assert stats["combined"]["attempts"] == 64
    assert stats["other"]["attempts"] + stats["vision"]["attempts"] == 64
    assert stats["per_layer"][0]["attempts"] == 64
    restored = model(input_ids=ids).detach()
    assert torch.equal(restored, original)
    assert cached.dtype == original.dtype
    served = stats["combined"]["hits"]
    changed = (cached != original).any(dim=-1).sum().item()
    assert changed == served
    # The toy target has a small error budget, so answers stay close to the original.
    relative = (cached - original).norm() / original.norm()
    assert relative < 0.2


def test_decode_tokens_count_as_other(built):
    root, model, *_ = built
    with attach(model, root) as handle:
        model(input_ids=torch.tensor([[IMAGE_TOKEN]]))
        stats = handle.stats()
    assert stats["vision"]["attempts"] == 0
    assert stats["other"]["attempts"] == 1


def test_detach_restores_original_modules(built):
    root, model, *_ = built
    before = model.model.layers[0].mlp
    handle = attach(model, root)
    assert model.model.layers[0].mlp is not before
    handle.detach()
    assert model.model.layers[0].mlp is before


def test_activation_files_round_trip(built):
    root, *_ = built
    activations = Activations(root / "activations")
    assert activations.rows == 3200
    assert activations.x(np.array([0, 1])).dtype == torch.bfloat16
