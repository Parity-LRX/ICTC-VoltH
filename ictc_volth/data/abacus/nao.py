from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import torch

from .basis import parse_orbital_shell_counts


@dataclass(frozen=True)
class AbacusNumericalOrbitals:
    """Normalized radial functions read from one ABACUS ``.orb`` file.

    ABACUS reads each tabulated array as the real-space radial function
    ``R_l(r)`` and normalizes it with ``integral r^2 |R_l(r)|^2 dr = 1``.
    The parser mirrors that convention rather than treating the file as
    ``r R_l(r)``.
    """

    path: Path
    element: str
    mesh_size: int
    dr_bohr: float
    declared_cutoff_bohr: float | None
    radial_functions: Mapping[tuple[int, int], torch.Tensor]
    radial_second_derivatives: Mapping[tuple[int, int], torch.Tensor] | None = None

    @property
    def mesh_cutoff_bohr(self) -> float:
        return float(self.mesh_size - 1) * float(self.dr_bohr)

    @property
    def cutoff_bohr(self) -> float:
        if self.declared_cutoff_bohr is None:
            return self.mesh_cutoff_bohr
        return float(self.declared_cutoff_bohr)

    def radial(self, l: int, zeta: int) -> torch.Tensor:
        key = (int(l), int(zeta))
        if key not in self.radial_functions:
            raise KeyError(f"orbital file {self.path} has no radial function {key}")
        return self.radial_functions[key]

    def radial_second_derivative(self, l: int, zeta: int) -> torch.Tensor:
        key = (int(l), int(zeta))
        if self.radial_second_derivatives is not None:
            if key not in self.radial_second_derivatives:
                raise KeyError(
                    f"orbital file {self.path} has no radial curvature {key}"
                )
            return self.radial_second_derivatives[key]
        return _natural_cubic_second_derivatives(
            self.radial(l, zeta), float(self.dr_bohr)
        )


def _uniform_simpson(values: torch.Tensor, spacing: float) -> torch.Tensor:
    """Composite Simpson integral, with a final trapezoid for an even mesh."""
    values = torch.as_tensor(values, dtype=torch.float64).reshape(-1)
    if values.numel() < 2:
        raise ValueError("a radial mesh must contain at least two points")
    if values.numel() == 2:
        return 0.5 * float(spacing) * (values[0] + values[1])
    simpson_count = values.numel() if values.numel() % 2 == 1 else values.numel() - 1
    subset = values[:simpson_count]
    result = float(spacing) / 3.0 * (
        subset[0]
        + subset[-1]
        + 4.0 * subset[1:-1:2].sum()
        + 2.0 * subset[2:-1:2].sum()
    )
    if simpson_count != values.numel():
        result = result + 0.5 * float(spacing) * (values[-2] + values[-1])
    return result


def _natural_cubic_second_derivatives(
    values: torch.Tensor,
    spacing: float,
) -> torch.Tensor:
    """Natural-cubic knot curvatures on a uniform one-dimensional mesh."""
    samples = torch.as_tensor(values).reshape(-1)
    if samples.numel() < 2:
        raise ValueError("a cubic radial mesh needs at least two points")
    if not samples.is_floating_point() or torch.is_complex(samples):
        raise TypeError("cubic radial samples must be explicitly real")
    h = float(spacing)
    if not math.isfinite(h) or h <= 0.0:
        raise ValueError("cubic radial spacing must be finite and positive")
    second = torch.zeros_like(samples)
    interior = int(samples.numel()) - 2
    if interior <= 0:
        return second

    rhs = 6.0 * (
        samples[2:] - 2.0 * samples[1:-1] + samples[:-2]
    ) / (h * h)
    # Thomas solve for the natural-spline system with diagonal 4 and
    # off-diagonals 1.  This is O(mesh) and is performed once while parsing.
    modified_upper = torch.empty_like(rhs)
    modified_rhs = torch.empty_like(rhs)
    denominator = rhs.new_tensor(4.0)
    modified_upper[0] = 0.0 if interior == 1 else 1.0 / denominator
    modified_rhs[0] = rhs[0] / denominator
    for index in range(1, interior):
        denominator = 4.0 - modified_upper[index - 1]
        modified_upper[index] = (
            0.0 if index == interior - 1 else 1.0 / denominator
        )
        modified_rhs[index] = (
            rhs[index] - modified_rhs[index - 1]
        ) / denominator
    solution = torch.empty_like(rhs)
    solution[-1] = modified_rhs[-1]
    for index in range(interior - 2, -1, -1):
        solution[index] = (
            modified_rhs[index]
            - modified_upper[index] * solution[index + 1]
        )
    second[1:-1] = solution
    return second


def parse_abacus_numerical_orbitals(
    path: str | Path,
    *,
    dtype: torch.dtype = torch.float64,
) -> AbacusNumericalOrbitals:
    """Parse and normalize all radial functions in an ABACUS ``.orb`` file."""
    path = Path(path).resolve()
    text = path.read_text(errors="strict")
    element_match = re.search(r"^\s*Element\s+([A-Za-z][A-Za-z]?)\s*$", text, re.MULTILINE)
    mesh_match = re.search(r"^\s*Mesh\s+([0-9]+)\s*$", text, re.MULTILINE)
    dr_match = re.search(
        r"^\s*dr\s+([+\-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+\-]?[0-9]+)?)\s*$",
        text,
        re.MULTILINE,
    )
    cutoff_match = re.search(
        r"Radius\s+Cutoff\(a\.u\.\)\s+([+\-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+\-]?[0-9]+)?)",
        text,
        re.IGNORECASE,
    )
    if element_match is None or mesh_match is None or dr_match is None:
        raise ValueError(f"incomplete ABACUS orbital header: {path}")
    element = element_match.group(1)
    mesh_size = int(mesh_match.group(1))
    dr_bohr = float(dr_match.group(1))
    if mesh_size < 2 or not math.isfinite(dr_bohr) or dr_bohr <= 0.0:
        raise ValueError("ABACUS orbital Mesh/dr must define a positive radial grid")
    declared_cutoff = None if cutoff_match is None else float(cutoff_match.group(1))
    if declared_cutoff is not None:
        tolerance = 1.0e-10 * max(1.0, abs(declared_cutoff))
        if abs((mesh_size - 1) * dr_bohr - declared_cutoff) > tolerance:
            raise ValueError(
                "orbital Radius Cutoff(a.u.) disagrees with (Mesh - 1) * dr"
            )

    shell_counts = parse_orbital_shell_counts(path)
    expected = sum(int(value) for value in shell_counts.values())
    lines = text[dr_match.end() :].splitlines()
    block_header = re.compile(r"^\s*([+\-]?[0-9]+)\s+([0-9]+)\s+([0-9]+)\s*$")
    functions: dict[tuple[int, int], torch.Tensor] = {}
    second_derivatives: dict[tuple[int, int], torch.Tensor] = {}
    cursor = 0
    while cursor < len(lines) and len(functions) < expected:
        match = block_header.match(lines[cursor])
        cursor += 1
        if match is None:
            continue
        _type_index, l_text, zeta_text = match.groups()
        l = int(l_text)
        zeta = int(zeta_text)
        values: list[float] = []
        while cursor < len(lines) and len(values) < mesh_size:
            tokens = lines[cursor].split()
            cursor += 1
            try:
                values.extend(float(token) for token in tokens)
            except ValueError as exc:
                raise ValueError(
                    f"non-numeric radial data for (l={l}, zeta={zeta}) in {path}"
                ) from exc
        if len(values) != mesh_size:
            raise ValueError(
                f"radial function (l={l}, zeta={zeta}) has {len(values)} values, "
                f"expected {mesh_size}"
            )
        key = (l, zeta)
        if key in functions:
            raise ValueError(f"duplicate radial function {key} in {path}")
        radial = torch.tensor(values, dtype=torch.float64)
        rgrid = torch.arange(mesh_size, dtype=torch.float64) * dr_bohr
        norm_sq = _uniform_simpson((rgrid * radial).square(), dr_bohr)
        if not torch.isfinite(norm_sq) or float(norm_sq) <= 0.0:
            raise ValueError(f"radial function {key} has non-positive norm")
        normalized = radial / norm_sq.sqrt()
        functions[key] = normalized.to(dtype=dtype)
        second_derivatives[key] = _natural_cubic_second_derivatives(
            normalized, dr_bohr
        ).to(dtype=dtype)

    expected_keys = {
        (int(l), zeta)
        for l, count in shell_counts.items()
        for zeta in range(int(count))
    }
    if set(functions) != expected_keys:
        raise ValueError(
            f"orbital radial blocks do not match header: missing="
            f"{sorted(expected_keys - set(functions))}, extra="
            f"{sorted(set(functions) - expected_keys)}"
        )
    return AbacusNumericalOrbitals(
        path=path,
        element=element,
        mesh_size=mesh_size,
        dr_bohr=dr_bohr,
        declared_cutoff_bohr=declared_cutoff,
        radial_functions=functions,
        radial_second_derivatives=second_derivatives,
    )


def abacus_real_spherical_harmonics(
    l: int,
    vectors: torch.Tensor,
) -> torch.Tensor:
    """Evaluate ABACUS-normalized real harmonics in ``0,+1,-1,...`` order."""
    l = int(l)
    if l < 0:
        raise ValueError("l must be non-negative")
    vectors = torch.as_tensor(vectors)
    if vectors.ndim < 2 or vectors.shape[-1] != 3:
        raise ValueError("vectors must have shape [...,3]")
    if not vectors.is_floating_point():
        vectors = vectors.to(dtype=torch.float64)
    radius = vectors.norm(dim=-1)
    nonzero = radius > 1.0e-14
    cost = torch.where(nonzero, vectors[..., 2] / radius.clamp_min(1.0e-14), 0.0)
    cost = cost.clamp(-1.0, 1.0)
    phi = torch.atan2(vectors[..., 1], vectors[..., 0])
    phi = torch.where(nonzero, phi, phi.new_full((), math.pi / 2.0))

    associated: dict[tuple[int, int], torch.Tensor] = {(0, 0): torch.ones_like(cost)}
    root = (1.0 - cost.square()).clamp_min(0.0).sqrt()
    for m in range(1, l + 1):
        associated[(m, m)] = -(2 * m - 1) * root * associated[(m - 1, m - 1)]
    for m in range(0, l):
        associated[(m + 1, m)] = (2 * m + 1) * cost * associated[(m, m)]
    for m in range(0, l + 1):
        for ell in range(m + 2, l + 1):
            associated[(ell, m)] = (
                (2 * ell - 1) * cost * associated[(ell - 1, m)]
                - (ell + m - 1) * associated[(ell - 2, m)]
            ) / float(ell - m)

    common = math.sqrt((2 * l + 1) / (4.0 * math.pi))
    output = [common * associated[(l, 0)]]
    for m in range(1, l + 1):
        scale = common * math.sqrt(
            2.0 * math.factorial(l - m) / math.factorial(l + m)
        )
        component = scale * associated[(l, m)]
        output.extend([component * torch.cos(m * phi), component * torch.sin(m * phi)])
    return torch.stack(output, dim=-1)


def abacus_real_solid_harmonics(
    l: int,
    vectors: torch.Tensor,
) -> torch.Tensor:
    r"""Evaluate ``r**l Y_lm`` as regular Cartesian polynomials.

    The component order and normalization are the same ``0,+1,-1,...``
    convention as :func:`abacus_real_spherical_harmonics`.  Unlike evaluating
    a unit-vector harmonic and multiplying by ``r**l``, the solid-harmonic
    recurrence has finite coordinate derivatives at the origin.  That is
    essential for self-atom overlap blocks in Hamiltonian MD.
    """

    l = int(l)
    if l < 0:
        raise ValueError("l must be non-negative")
    vectors = torch.as_tensor(vectors)
    if vectors.ndim < 2 or vectors.shape[-1] != 3:
        raise ValueError("vectors must have shape [...,3]")
    if not vectors.is_floating_point():
        vectors = vectors.to(dtype=torch.float64)
    x, y, z = vectors.unbind(dim=-1)
    radius_squared = vectors.square().sum(dim=-1)
    zero = torch.zeros_like(x)

    # Q_l^m = r^l P_l^m(z/r) exp(i m phi), represented by real/imaginary
    # components so the implementation remains a real autograd polynomial.
    solid: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {
        (0, 0): (torch.ones_like(x), zero)
    }
    for m in range(1, l + 1):
        previous_real, previous_imag = solid[(m - 1, m - 1)]
        factor = float(-(2 * m - 1))
        solid[(m, m)] = (
            factor * (x * previous_real - y * previous_imag),
            factor * (x * previous_imag + y * previous_real),
        )
    for m in range(0, l):
        real, imaginary = solid[(m, m)]
        scale = float(2 * m + 1) * z
        solid[(m + 1, m)] = (scale * real, scale * imaginary)
    for m in range(0, l + 1):
        for ell in range(m + 2, l + 1):
            previous_real, previous_imag = solid[(ell - 1, m)]
            earlier_real, earlier_imag = solid[(ell - 2, m)]
            numerator_scale = float(2 * ell - 1) * z
            earlier_scale = float(ell + m - 1) * radius_squared
            denominator = float(ell - m)
            solid[(ell, m)] = (
                (
                    numerator_scale * previous_real
                    - earlier_scale * earlier_real
                )
                / denominator,
                (
                    numerator_scale * previous_imag
                    - earlier_scale * earlier_imag
                )
                / denominator,
            )

    common = math.sqrt((2 * l + 1) / (4.0 * math.pi))
    output = [common * solid[(l, 0)][0]]
    for m in range(1, l + 1):
        scale = common * math.sqrt(
            2.0 * math.factorial(l - m) / math.factorial(l + m)
        )
        real, imaginary = solid[(l, m)]
        output.extend([scale * real, scale * imaginary])
    return torch.stack(output, dim=-1)


def interpolate_abacus_radial(
    orbitals: AbacusNumericalOrbitals,
    l: int,
    zeta: int,
    radii_bohr: torch.Tensor,
    *,
    interpolation: str = "linear",
    compact_support_taper_points: int = 8,
) -> torch.Tensor:
    """Interpolate a normalized ABACUS radial function.

    ``linear`` preserves the historical static-projection path.  The
    ``natural_cubic_c2`` path is intended for conservative dynamics: it is
    C2 at radial knots and is multiplied by a quintic compact-support taper
    whose value and first two derivatives vanish at the orbital cutoff.
    """
    radii = torch.as_tensor(radii_bohr)
    mode = str(interpolation).strip().lower()
    if mode not in {"linear", "natural_cubic_c2"}:
        raise ValueError(
            "interpolation must be 'linear' or 'natural_cubic_c2'"
        )
    taper_points = int(compact_support_taper_points)
    if taper_points < 1:
        raise ValueError("compact_support_taper_points must be positive")
    radial = orbitals.radial(l, zeta).to(device=radii.device, dtype=radii.dtype)
    coordinate = radii / float(orbitals.dr_bohr)
    lower = torch.floor(coordinate).to(dtype=torch.long)
    valid = (radii >= 0.0) & (radii <= float(orbitals.mesh_cutoff_bohr))
    lower_safe = lower.clamp(0, orbitals.mesh_size - 2)
    fraction = coordinate - lower_safe.to(dtype=coordinate.dtype)
    if mode == "linear":
        values = radial[lower_safe] + fraction * (
            radial[lower_safe + 1] - radial[lower_safe]
        )
        values = torch.where(
            radii >= float(orbitals.mesh_cutoff_bohr),
            radial[-1].expand_as(values),
            values,
        )
    else:
        curvature = orbitals.radial_second_derivative(l, zeta).to(
            device=radii.device, dtype=radii.dtype
        )
        one_minus = 1.0 - fraction
        spacing_squared = float(orbitals.dr_bohr) ** 2
        values = (
            one_minus * radial[lower_safe]
            + fraction * radial[lower_safe + 1]
            + spacing_squared
            / 6.0
            * (
                (one_minus.pow(3) - one_minus) * curvature[lower_safe]
                + (fraction.pow(3) - fraction)
                * curvature[lower_safe + 1]
            )
        )
        cutoff = float(orbitals.mesh_cutoff_bohr)
        taper_width = min(
            cutoff,
            float(taper_points) * float(orbitals.dr_bohr),
        )
        taper_start = cutoff - taper_width
        taper_coordinate = ((radii - taper_start) / taper_width).clamp(0.0, 1.0)
        envelope = (
            1.0
            - 10.0 * taper_coordinate.pow(3)
            + 15.0 * taper_coordinate.pow(4)
            - 6.0 * taper_coordinate.pow(5)
        )
        values = values * envelope
    return torch.where(valid, values, torch.zeros_like(values))

__all__ = [
    "AbacusNumericalOrbitals",
    "abacus_real_solid_harmonics",
    "abacus_real_spherical_harmonics",
    "interpolate_abacus_radial",
    "parse_abacus_numerical_orbitals",
]
