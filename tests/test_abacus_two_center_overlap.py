from __future__ import annotations

from pathlib import Path

import pytest
import torch

from ictc_volth.data.abacus.nao import (
    AbacusNumericalOrbitals,
    abacus_real_spherical_harmonics,
    interpolate_abacus_radial,
    parse_abacus_numerical_orbitals,
)
from ictc_volth.models import build_abacus_two_center_overlap_table


def _write_s_orbital(path, *, cutoff: float = 1.5, dr: float = 0.01) -> None:
    mesh = int(round(cutoff / dr)) + 1
    radius = torch.arange(mesh, dtype=torch.float64) * dr
    radial = (1.0 - radius / cutoff).clamp_min(0.0).square()
    value_lines = [
        " ".join(f"{value:.16e}" for value in radial[start : start + 4])
        for start in range(0, mesh, 4)
    ]
    path.write_text(
        "\n".join(
            [
                "Element H",
                "Energy Cutoff(Ry) 100",
                f"Radius Cutoff(a.u.) {cutoff}",
                "Lmax 0",
                "Number of Sorbital--> 1",
                "SUMMARY END",
                f"Mesh {mesh}",
                f"dr {dr}",
                "Type L N",
                "0 0 0",
                *value_lines,
            ]
        )
        + "\n"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA test")
def test_two_center_s_table_has_normalized_self_overlap_and_live_force(
    tmp_path,
) -> None:
    device = torch.device("cuda")
    orbital_path = tmp_path / "H.orb"
    _write_s_orbital(orbital_path)
    orbitals = parse_abacus_numerical_orbitals(orbital_path)
    built = build_abacus_two_center_overlap_table(
        {"H": orbitals},
        device=device,
        dtype=torch.float64,
        radial_oversampling=2,
        reciprocal_grid_points=2049,
        reciprocal_cutoff_bohr_inverse=120.0,
        distance_spacing_bohr=0.01,
        support_taper_width_bohr=0.08,
        transform_chunk_points=128,
        distance_chunk_points=128,
    )
    displacements = torch.tensor(
        [[0.0, 0.0, 0.0], [0.73, -0.41, 0.29]],
        device=device,
        dtype=torch.float64,
        requires_grad=True,
    )
    shell = ({"l": 0, "n": 1},)
    blocks = built.table.evaluate_atomic_block(
        "H", shell, "H", shell, displacements
    )
    assert blocks.shape == (2, 1, 1)
    assert abs(float(blocks[0, 0, 0].detach().cpu()) - 1.0) < 2.0e-5
    gradient = torch.autograd.grad(blocks[1, 0, 0], displacements)[0]
    assert torch.isfinite(gradient).all()
    assert gradient[1].norm() > 0.0
    assert built.table.semantics.endswith("two_center_overlap_v1")

    def value_force_curvature(radius: float) -> tuple[float, float, float]:
        vector = torch.tensor(
            [[radius, 0.0, 0.0]],
            device=device,
            dtype=torch.float64,
            requires_grad=True,
        )
        value = built.table.evaluate_atomic_block(
            "H", shell, "H", shell, vector
        )[0, 0, 0]
        force = torch.autograd.grad(value, vector, create_graph=True)[0][0, 0]
        curvature = torch.autograd.grad(force, vector)[0][0, 0]
        return (
            float(value.detach().cpu()),
            float(force.detach().cpu()),
            float(curvature.detach().cpu()),
        )

    epsilon = 1.0e-6
    left = value_force_curvature(3.0 - epsilon)
    at_support = value_force_curvature(3.0)
    outside = value_force_curvature(3.0 + epsilon)
    assert max(abs(value) for value in at_support + outside) < 2.0e-8
    assert max(abs(a - b) for a, b in zip(left, outside)) < 2.0e-6


def test_spd_blocks_match_direct_integration_and_their_own_derivative() -> None:
    """Two centers with s, p and d shells, against the integral of the two orbitals over a uniform grid."""
    torch.manual_seed(3)
    dr, cutoff, count = 0.01, 1.6, 161
    radius = torch.arange(count, dtype=torch.float64) * dr
    envelope = (1.0 - (radius / cutoff).square()).clamp_min(0.0).pow(4)
    radial = {}
    for symbol, scale in (("A", 1.0), ("B", 0.7)):
        for l in range(3):
            value = radius.pow(l) * envelope * torch.exp(-scale * radius)
            radial[symbol, l] = value / (value * radius).square().sum().mul(dr).sqrt()
    orbitals = {
        symbol: AbacusNumericalOrbitals(
            path=Path(symbol),
            element=symbol,
            mesh_size=count,
            dr_bohr=dr,
            declared_cutoff_bohr=cutoff,
            radial_functions={(l, 0): radial[symbol, l] for l in range(3)},
        )
        for symbol in "AB"
    }
    table = build_abacus_two_center_overlap_table(
        orbitals, device="cpu", reciprocal_grid_points=2049, support_taper_width_bohr=0.02
    ).table
    shells = tuple({"l": l, "n": 1} for l in range(3))
    # B sits at +d from A; the box holds both spheres, the grid is off the centers
    displacements = torch.tensor(
        [[0.62, -0.35, 0.81], [-0.9, 0.4, 0.1]], dtype=torch.float64, requires_grad=True
    )
    blocks = table.evaluate_atomic_block("A", shells, "B", shells, displacements)
    axis = torch.arange(-2.6, 2.6, 0.05, dtype=torch.float64) + 0.013
    grid = torch.cartesian_prod(axis, axis, axis)

    def on_grid(symbol: str, center: torch.Tensor) -> torch.Tensor:
        vectors = grid - center
        distance = vectors.norm(dim=-1)
        return torch.cat(
            [
                interpolate_abacus_radial(
                    orbitals[symbol], l, 0, distance, interpolation="natural_cubic_c2"
                )[:, None]
                * abacus_real_spherical_harmonics(l, vectors)
                for l in range(3)
            ],
            dim=-1,
        )

    for block, d in zip(blocks.detach(), displacements.detach()):
        direct = on_grid("A", 0.0 * d).T @ on_grid("B", d) * 0.05**3
        assert block.abs().max() > 0.1
        torch.testing.assert_close(block, direct, atol=1.0e-5, rtol=0.0)
    weights = torch.randn_like(blocks.detach())
    gradient = torch.autograd.grad((blocks * weights).sum(), displacements)[0]
    step = 1.0e-5
    for pair in range(2):
        for k in range(3):
            shift = torch.zeros_like(displacements)
            shift[pair, k] = step
            up, down = (
                (table.evaluate_atomic_block("A", shells, "B", shells, displacements.detach() + s) * weights).sum()
                for s in (shift, -shift)
            )
            assert abs(float((up - down) / (2 * step) - gradient[pair, k])) < 1.0e-6
