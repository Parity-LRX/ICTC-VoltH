import torch

from ictc_volth.models.mpnn_hamiltonian import (
    NodeEdgeBackbone,
    sample_geometry_token,
)


def _backbone() -> NodeEdgeBackbone:
    return NodeEdgeBackbone(
        hidden_dim=8,
        num_layers=1,
        radial_basis=4,
        cutoff=4.0,
        max_atomic_number=8,
        max_geometric_l=1,
    ).double()


def _sample(pos: torch.Tensor) -> dict[str, torch.Tensor]:
    return {
        "Z": torch.tensor([1, 1], dtype=torch.long, device=pos.device),
        "pos": pos,
    }


def test_eager_edge_cache_invalidates_after_in_place_coordinate_update() -> None:
    model = _backbone()
    sample = _sample(
        torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float64)
    )

    token_before = sample_geometry_token(sample)
    first = model(sample, torch.device("cpu"), torch.float64)["edge_dist"]
    sample["pos"][1, 0] = 2.0
    token_after = sample_geometry_token(sample)
    second = model(sample, torch.device("cpu"), torch.float64)["edge_dist"]

    assert token_before != token_after
    assert torch.allclose(first, torch.ones_like(first))
    assert torch.allclose(second, 2.0 * torch.ones_like(second))


def test_force_coordinates_bypass_detached_edge_cache_on_repeated_forward() -> None:
    model = _backbone()
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    sample = _sample(positions)

    for _ in range(2):
        distances = model(sample, torch.device("cpu"), torch.float64)["edge_dist"]
        gradient = torch.autograd.grad(distances.sum(), positions)[0]
        assert torch.isfinite(gradient).all()
        assert float(gradient.norm()) > 0.0

    assert sample.get("_backbone_filtered_edges_cache", {}) == {}
