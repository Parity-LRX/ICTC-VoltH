from __future__ import annotations

import torch

from ictc_volth.models.mpnn_hamiltonian import (
    _reference_edge_bond_coupling,
)


def test_two_stage_reference_cg_contraction_matches_three_input_einsum() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator = torch.Generator(device=device).manual_seed(20260830)
    edge_features = torch.randn(
        (7, 5, 3), generator=generator, device=device, dtype=torch.float64
    )
    bond_features = torch.randn(
        (7, 4), generator=generator, device=device, dtype=torch.float64
    )
    clebsch_gordan = torch.randn(
        (3, 4, 6), generator=generator, device=device, dtype=torch.float64
    )
    expected = torch.einsum(
        "eci,ej,ijm->ecm", edge_features, bond_features, clebsch_gordan
    )
    actual = _reference_edge_bond_coupling(
        edge_features, bond_features, clebsch_gordan
    )
    assert torch.allclose(actual, expected, atol=2.0e-12, rtol=2.0e-12)
