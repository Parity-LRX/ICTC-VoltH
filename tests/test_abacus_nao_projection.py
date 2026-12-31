from __future__ import annotations

import math

import torch

from ictc_volth.data.abacus.nao import (
    abacus_real_spherical_harmonics,
    interpolate_abacus_radial,
    parse_abacus_numerical_orbitals,
)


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


def test_abacus_orbital_parser_normalizes_R_not_rR(tmp_path) -> None:
    path = tmp_path / "H.orb"
    _write_s_orbital(path)
    orbitals = parse_abacus_numerical_orbitals(path)
    radial = orbitals.radial(0, 0)
    radius = torch.arange(orbitals.mesh_size, dtype=torch.float64) * orbitals.dr_bohr
    integrand = (radius * radial).square()
    norm = orbitals.dr_bohr / 3.0 * (
        integrand[0]
        + integrand[-1]
        + 4.0 * integrand[1:-1:2].sum()
        + 2.0 * integrand[2:-1:2].sum()
    )
    assert abs(float(norm) - 1.0) < 2.0e-13
    assert orbitals.cutoff_bohr == 1.5


def test_c2_radial_interpolation_is_smooth_at_knots_and_compact_support(
    tmp_path,
) -> None:
    path = tmp_path / "H.orb"
    _write_s_orbital(path, cutoff=1.5, dr=0.01)
    orbitals = parse_abacus_numerical_orbitals(path)

    def value_derivatives(radius: float) -> tuple[float, float, float]:
        coordinate = torch.tensor(radius, dtype=torch.float64, requires_grad=True)
        value = interpolate_abacus_radial(
            orbitals,
            0,
            0,
            coordinate,
            interpolation="natural_cubic_c2",
            compact_support_taper_points=8,
        )
        first = torch.autograd.grad(value, coordinate, create_graph=True)[0]
        second = torch.autograd.grad(first, coordinate)[0]
        return float(value), float(first), float(second)

    epsilon = 1.0e-7
    for boundary in (0.73, 1.5 - 8 * 0.01):
        left = value_derivatives(boundary - epsilon)
        right = value_derivatives(boundary + epsilon)
        assert max(abs(a - b) for a, b in zip(left, right)) < 2.0e-3

    at_cutoff = value_derivatives(1.5)
    outside = value_derivatives(1.5 + epsilon)
    assert max(abs(value) for value in at_cutoff) < 2.0e-10
    assert max(abs(value) for value in outside) < 2.0e-10


def test_abacus_real_harmonics_follow_zero_positive_negative_m_order() -> None:
    directions = torch.eye(3, dtype=torch.float64)
    harmonics = abacus_real_spherical_harmonics(1, directions)
    scale = math.sqrt(3.0 / (4.0 * math.pi))
    expected = torch.tensor(
        [
            [0.0, -scale, 0.0],
            [0.0, 0.0, -scale],
            [scale, 0.0, 0.0],
        ],
        dtype=torch.float64,
    )
    assert torch.allclose(harmonics, expected, atol=2.0e-14, rtol=2.0e-14)
