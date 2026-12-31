from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn

from ..data.abacus.nao import (
    AbacusNumericalOrbitals,
    abacus_real_solid_harmonics,
    abacus_real_spherical_harmonics,
    interpolate_abacus_radial,
)


ABACUS_TWO_CENTER_OVERLAP_TABLE_SEMANTICS = (
    "abacus_real_gaunt_unitary_spherical_bessel_c2_two_center_overlap_v1"
)


@dataclass(frozen=True)
class AbacusTwoCenterOverlapTableBuild:
    table: "AbacusTwoCenterOverlapTable"
    radial_shells: int
    radial_channels: int
    distance_grid_points: int
    reciprocal_grid_points: int
    real_radial_grid_points: int
    maximum_angular_channel: int
    reciprocal_cutoff_bohr_inverse: float
    distance_spacing_bohr: float
    support_taper_width_bohr: float
    semantics: str = ABACUS_TWO_CENTER_OVERLAP_TABLE_SEMANTICS


@dataclass(frozen=True)
class _AtomicBlockGeometryCache:
    displacements: torch.Tensor
    interpolated_radial_channels: torch.Tensor
    solid_harmonics: tuple[torch.Tensor, ...]
    angular_blocks: Mapping[tuple[int, int, int], torch.Tensor]


def _uniform_simpson_weights(
    count: int,
    spacing: float,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    count = int(count)
    if count < 2:
        raise ValueError("a quadrature grid needs at least two points")
    h = float(spacing)
    if not math.isfinite(h) or h <= 0.0:
        raise ValueError("quadrature spacing must be finite and positive")
    weights = torch.zeros(count, device=device, dtype=dtype)
    if count == 2:
        weights[:] = 0.5 * h
        return weights
    simpson_count = count if count % 2 == 1 else count - 1
    weights[0] += h / 3.0
    weights[simpson_count - 1] += h / 3.0
    weights[1 : simpson_count - 1 : 2] += 4.0 * h / 3.0
    weights[2 : simpson_count - 1 : 2] += 2.0 * h / 3.0
    if simpson_count != count:
        weights[-2:] += 0.5 * h
    return weights


def _odd_double_factorial(value: int) -> float:
    value = int(value)
    if value < -1 or value % 2 == 0:
        raise ValueError("odd double factorial requires an odd integer")
    output = 1.0
    for factor in range(value, 1, -2):
        output *= float(factor)
    return output


def _scaled_spherical_bessel_series(
    angular_momentum: int,
    argument: torch.Tensor,
    *,
    terms: int = 24,
) -> torch.Tensor:
    """Return ``j_l(x) / x**l`` through its regular power series."""

    l = int(angular_momentum)
    if l < 0:
        raise ValueError("angular_momentum must be non-negative")
    if int(terms) < 2:
        raise ValueError("the Bessel series needs at least two terms")
    x = torch.as_tensor(argument)
    term = torch.full_like(x, 1.0 / _odd_double_factorial(2 * l + 1))
    result = term
    squared = x.square()
    for order in range(1, int(terms)):
        term = term * (
            -squared
            / float(2 * order * (2 * l + 2 * order + 1))
        )
        result = result + term
    return result


def _spherical_bessel(
    angular_momentum: int,
    argument: torch.Tensor,
) -> torch.Tensor:
    """Stable real spherical Bessel values for the small NAO angular range."""

    l = int(angular_momentum)
    if l < 0:
        raise ValueError("angular_momentum must be non-negative")
    x = torch.as_tensor(argument)
    absolute = x.abs()
    series_mask = absolute <= 1.5
    series = _scaled_spherical_bessel_series(l, x) * x.pow(l)
    safe = torch.where(series_mask, torch.ones_like(x), x)
    j0 = torch.sin(safe) / safe
    if l == 0:
        recurrence = j0
    else:
        j1 = torch.sin(safe) / safe.square() - torch.cos(safe) / safe
        if l == 1:
            recurrence = j1
        else:
            previous, current = j0, j1
            for order in range(1, l):
                following = (2 * order + 1) * current / safe - previous
                previous, current = current, following
            recurrence = current
    return torch.where(series_mask, series, recurrence)


def _scaled_spherical_bessel(
    angular_momentum: int,
    argument: torch.Tensor,
) -> torch.Tensor:
    l = int(angular_momentum)
    x = torch.as_tensor(argument)
    series_mask = x.abs() <= 1.5
    series = _scaled_spherical_bessel_series(l, x)
    safe = torch.where(series_mask, torch.ones_like(x), x)
    recurrence = _spherical_bessel(l, safe) / safe.pow(l)
    return torch.where(series_mask, series, recurrence)


def _uniform_natural_cubic_curvatures(
    samples: torch.Tensor,
    spacing: float,
) -> torch.Tensor:
    """Natural-spline knot curvatures for a batch of uniform tables."""

    values = torch.as_tensor(samples)
    if values.ndim != 2 or values.shape[-1] < 2:
        raise ValueError("samples must have shape [channels,grid>=2]")
    if torch.is_complex(values) or not values.is_floating_point():
        raise TypeError("spline samples must use a real floating dtype")
    h = float(spacing)
    if not math.isfinite(h) or h <= 0.0:
        raise ValueError("spline spacing must be finite and positive")
    output = torch.zeros_like(values)
    interior = int(values.shape[-1]) - 2
    if interior <= 0:
        return output
    rhs = 6.0 * (
        values[:, 2:] - 2.0 * values[:, 1:-1] + values[:, :-2]
    ) / (h * h)
    modified_upper = values.new_empty(interior)
    modified_rhs = torch.empty_like(rhs)
    denominator = values.new_tensor(4.0)
    modified_upper[0] = 0.0 if interior == 1 else 1.0 / denominator
    modified_rhs[:, 0] = rhs[:, 0] / denominator
    for index in range(1, interior):
        denominator = 4.0 - modified_upper[index - 1]
        modified_upper[index] = (
            0.0 if index == interior - 1 else 1.0 / denominator
        )
        modified_rhs[:, index] = (
            rhs[:, index] - modified_rhs[:, index - 1]
        ) / denominator
    solution = torch.empty_like(rhs)
    solution[:, -1] = modified_rhs[:, -1]
    for index in range(interior - 2, -1, -1):
        solution[:, index] = (
            modified_rhs[:, index]
            - modified_upper[index] * solution[:, index + 1]
        )
    output[:, 1:-1] = solution
    return output


def _gauss_legendre(
    order: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Golub-Welsch Gauss-Legendre nodes and weights on ``[-1,1]``."""

    order = int(order)
    if order < 2:
        raise ValueError("Gauss-Legendre order must be at least two")
    indices = torch.arange(1, order, device=device, dtype=dtype)
    off_diagonal = indices / torch.sqrt(4.0 * indices.square() - 1.0)
    jacobi = torch.diag(off_diagonal, diagonal=1) + torch.diag(
        off_diagonal, diagonal=-1
    )
    nodes, eigenvectors = torch.linalg.eigh(jacobi)
    weights = 2.0 * eigenvectors[0].square()
    return nodes, weights


def _real_gaunt_tensor(
    l1: int,
    l2: int,
    coupled_l: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """ABACUS-order real Gaunt coefficients from exact-enough sphere quadrature."""

    l1, l2, coupled_l = int(l1), int(l2), int(coupled_l)
    maximum_degree = l1 + l2 + coupled_l
    theta_order = max(18, maximum_degree + 3)
    phi_order = max(40, 2 * maximum_degree + 3)
    cosine_theta, theta_weights = _gauss_legendre(
        theta_order, device=device, dtype=dtype
    )
    phi = (
        2.0
        * math.pi
        * torch.arange(phi_order, device=device, dtype=dtype)
        / float(phi_order)
    )
    sine_theta = (1.0 - cosine_theta.square()).clamp_min(0.0).sqrt()
    x = sine_theta[:, None] * torch.cos(phi)[None, :]
    y = sine_theta[:, None] * torch.sin(phi)[None, :]
    z = cosine_theta[:, None].expand(theta_order, phi_order)
    points = torch.stack((x, y, z), dim=-1).reshape(-1, 3)
    weights = (
        theta_weights[:, None]
        * (2.0 * math.pi / float(phi_order))
    ).expand(theta_order, phi_order).reshape(-1)
    first = abacus_real_spherical_harmonics(l1, points)
    second = abacus_real_spherical_harmonics(l2, points)
    coupled = abacus_real_spherical_harmonics(coupled_l, points)
    gaunt = torch.einsum(
        "pa,pb,pc,p->abc", first, second, coupled, weights
    )
    return torch.where(
        gaunt.abs() <= 5.0e-14,
        torch.zeros_like(gaunt),
        gaunt,
    )


class AbacusTwoCenterOverlapTable(nn.Module):
    """Differentiable ABACUS-convention two-center NAO overlap table.

    The radial table stores ``S_L(R) / R**L``. Runtime matrix elements use
    ABACUS-order real Gaunt coefficients and regular solid harmonics, matching
    ``TwoCenterIntegrator`` without calling an electronic-structure program.
    """

    def __init__(
        self,
        *,
        shell_keys: Sequence[tuple[str, int, int]],
        channel_keys: Sequence[tuple[int, int, int]],
        radial_values: torch.Tensor,
        radial_curvatures: torch.Tensor,
        channel_cutoffs_bohr: torch.Tensor,
        distance_spacing_bohr: float,
        gaunt_tensors: Mapping[tuple[int, int, int], torch.Tensor],
        support_taper_width_bohr: float,
        build_metadata: Mapping[str, Any],
    ) -> None:
        super().__init__()
        values = torch.as_tensor(radial_values)
        curvatures = torch.as_tensor(
            radial_curvatures, device=values.device, dtype=values.dtype
        )
        cutoffs = torch.as_tensor(
            channel_cutoffs_bohr, device=values.device, dtype=values.dtype
        ).reshape(-1)
        if (
            values.ndim != 2
            or values.shape[-1] < 3
            or curvatures.shape != values.shape
            or cutoffs.shape != values.shape[:1]
            or torch.is_complex(values)
            or not values.is_floating_point()
        ):
            raise ValueError("invalid two-center radial table tensors")
        if len(channel_keys) != int(values.shape[0]):
            raise ValueError("channel metadata does not match radial tables")
        spacing = float(distance_spacing_bohr)
        taper = float(support_taper_width_bohr)
        if not math.isfinite(spacing) or spacing <= 0.0:
            raise ValueError("distance_spacing_bohr must be positive")
        if not math.isfinite(taper) or taper <= 0.0:
            raise ValueError("support_taper_width_bohr must be positive")
        normalized_shell_keys = tuple(
            (str(symbol), int(l), int(zeta))
            for symbol, l, zeta in shell_keys
        )
        if len(set(normalized_shell_keys)) != len(normalized_shell_keys):
            raise ValueError("two-center shell keys must be unique")
        normalized_channel_keys = tuple(
            (int(left), int(right), int(coupled_l))
            for left, right, coupled_l in channel_keys
        )
        if len(set(normalized_channel_keys)) != len(normalized_channel_keys):
            raise ValueError("two-center channel keys must be unique")
        self.shell_keys = normalized_shell_keys
        self.channel_keys = normalized_channel_keys
        self.shell_index = {
            key: index for index, key in enumerate(self.shell_keys)
        }
        self.channel_index = {
            key: index for index, key in enumerate(self.channel_keys)
        }
        self.distance_spacing_bohr = spacing
        self.support_taper_width_bohr = taper
        self.build_metadata = dict(build_metadata)
        self.register_buffer("radial_values", values)
        self.register_buffer("radial_curvatures", curvatures)
        self.register_buffer("channel_cutoffs_bohr", cutoffs)
        self._gaunt_buffer_names: dict[tuple[int, int, int], str] = {}
        for key, tensor in sorted(gaunt_tensors.items()):
            normalized = tuple(int(value) for value in key)
            name = f"gaunt_{normalized[0]}_{normalized[1]}_{normalized[2]}"
            self.register_buffer(
                name,
                torch.as_tensor(
                    tensor, device=values.device, dtype=values.dtype
                ),
            )
            self._gaunt_buffer_names[normalized] = name

    @property
    def maximum_distance_bohr(self) -> float:
        return self.distance_spacing_bohr * (self.radial_values.shape[-1] - 1)

    @property
    def semantics(self) -> str:
        return ABACUS_TWO_CENTER_OVERLAP_TABLE_SEMANTICS

    def _gaunt(self, l1: int, l2: int, coupled_l: int) -> torch.Tensor:
        key = (int(l1), int(l2), int(coupled_l))
        name = self._gaunt_buffer_names.get(key)
        if name is None:
            raise KeyError(f"two-center table has no Gaunt tensor {key}")
        return getattr(self, name)

    def _channel_for_shells(
        self,
        row_key: tuple[str, int, int],
        col_key: tuple[str, int, int],
        coupled_l: int,
    ) -> int:
        row_index = self.shell_index[row_key]
        col_index = self.shell_index[col_key]
        key = (
            min(row_index, col_index),
            max(row_index, col_index),
            int(coupled_l),
        )
        return self.channel_index[key]

    def _prepare_atomic_block_geometry(
        self,
        displacements_bohr: torch.Tensor,
    ) -> _AtomicBlockGeometryCache:
        """Vectorize geometry work shared by many augmented shell blocks."""

        displacements = torch.as_tensor(displacements_bohr)
        if (
            displacements.ndim != 2
            or displacements.shape[-1] != 3
            or displacements.shape[0] < 1
            or torch.is_complex(displacements)
            or not displacements.is_floating_point()
            or displacements.device != self.radial_values.device
            or displacements.dtype != self.radial_values.dtype
        ):
            raise ValueError(
                "displacements_bohr must be real [pairs,3] on the table device"
            )
        distances = displacements.norm(dim=-1)
        coordinate = distances / self.distance_spacing_bohr
        lower = torch.floor(coordinate).to(dtype=torch.long)
        lower_safe = lower.clamp(0, self.radial_values.shape[-1] - 2)
        fraction = coordinate - lower_safe.to(dtype=coordinate.dtype)
        one_minus = 1.0 - fraction
        values_lower = self.radial_values[:, lower_safe]
        values_upper = self.radial_values[:, lower_safe + 1]
        curvature_lower = self.radial_curvatures[:, lower_safe]
        curvature_upper = self.radial_curvatures[:, lower_safe + 1]
        spacing_squared = self.distance_spacing_bohr**2
        interpolated = (
            one_minus.unsqueeze(0) * values_lower
            + fraction.unsqueeze(0) * values_upper
            + spacing_squared
            / 6.0
            * (
                (one_minus.pow(3) - one_minus).unsqueeze(0)
                * curvature_lower
                + (fraction.pow(3) - fraction).unsqueeze(0)
                * curvature_upper
            )
        )
        valid = (distances >= 0.0) & (
            distances <= self.maximum_distance_bohr
        )
        interpolated = torch.where(
            valid.unsqueeze(0),
            interpolated,
            torch.zeros_like(interpolated),
        )
        maximum_l = max(key[2] for key in self._gaunt_buffer_names)
        solid_harmonics = tuple(
            abacus_real_solid_harmonics(coupled_l, displacements)
            for coupled_l in range(maximum_l + 1)
        )
        angular_blocks = {
            key: torch.einsum(
                "abc,pc->pab",
                self._gaunt(*key),
                solid_harmonics[key[2]],
            )
            for key in self._gaunt_buffer_names
        }
        return _AtomicBlockGeometryCache(
            displacements=displacements,
            interpolated_radial_channels=interpolated,
            solid_harmonics=solid_harmonics,
            angular_blocks=angular_blocks,
        )

    def evaluate_atomic_block(
        self,
        row_symbol: str,
        row_shells: Sequence[Mapping[str, Any]],
        col_symbol: str,
        col_shells: Sequence[Mapping[str, Any]],
        displacements_bohr: torch.Tensor,
        *,
        _geometry_cache: _AtomicBlockGeometryCache | None = None,
    ) -> torch.Tensor:
        """Evaluate all local scalar AOs for a batch of atom-pair vectors."""

        displacements = torch.as_tensor(displacements_bohr)
        geometry = (
            self._prepare_atomic_block_geometry(displacements)
            if _geometry_cache is None
            else _geometry_cache
        )
        if (
            not isinstance(geometry, _AtomicBlockGeometryCache)
            or geometry.displacements is not displacements
            or geometry.interpolated_radial_channels.shape
            != (self.radial_values.shape[0], displacements.shape[0])
        ):
            raise ValueError(
                "atomic-block geometry cache does not match displacements"
            )
        row_shells = tuple(row_shells)
        col_shells = tuple(col_shells)
        row_width = sum(2 * int(shell["l"]) + 1 for shell in row_shells)
        col_width = sum(2 * int(shell["l"]) + 1 for shell in col_shells)
        if row_width < 1 or col_width < 1:
            raise ValueError("an atom must contain at least one NAO shell")
        output = displacements.new_zeros(
            (displacements.shape[0], row_width, col_width)
        )
        maximum_l = max(
            int(row["l"]) + int(col["l"])
            for row in row_shells
            for col in col_shells
        )
        if maximum_l >= len(geometry.solid_harmonics):
            raise ValueError("atomic-block geometry cache lacks angular channels")

        row_cursor = 0
        for row_shell in row_shells:
            l1 = int(row_shell["l"])
            zeta1 = int(row_shell.get("n", 1)) - 1
            row_size = 2 * l1 + 1
            row_key = (str(row_symbol), l1, zeta1)
            col_cursor = 0
            for col_shell in col_shells:
                l2 = int(col_shell["l"])
                zeta2 = int(col_shell.get("n", 1)) - 1
                col_size = 2 * l2 + 1
                col_key = (str(col_symbol), l2, zeta2)
                shell_block = output.new_zeros(
                    (displacements.shape[0], row_size, col_size)
                )
                for coupled_l in range(abs(l1 - l2), l1 + l2 + 1, 2):
                    channel = self._channel_for_shells(
                        row_key, col_key, coupled_l
                    )
                    radial = geometry.interpolated_radial_channels[channel]
                    angular = geometry.angular_blocks[
                        (l1, l2, coupled_l)
                    ]
                    exponent = (l1 - l2 - coupled_l) // 2
                    sign = 1.0 if exponent % 2 == 0 else -1.0
                    shell_block = shell_block + sign * radial[:, None, None] * angular
                output[
                    :,
                    row_cursor : row_cursor + row_size,
                    col_cursor : col_cursor + col_size,
                ] = shell_block
                col_cursor += col_size
            row_cursor += row_size
        return output


def build_abacus_two_center_overlap_table(
    orbitals_by_element: Mapping[str, AbacusNumericalOrbitals],
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.float64,
    radial_oversampling: int = 2,
    reciprocal_grid_points: int = 4097,
    reciprocal_cutoff_bohr_inverse: float = 120.0,
    distance_spacing_bohr: float = 0.01,
    support_taper_width_bohr: float = 0.08,
    transform_chunk_points: int = 256,
    distance_chunk_points: int = 256,
) -> AbacusTwoCenterOverlapTableBuild:
    """Tabulate all species/shell overlap channels from parsed ABACUS NAOs."""

    target_device = torch.device(device)
    if dtype not in {torch.float32, torch.float64}:
        raise TypeError("two-center overlap tables require float32 or float64")
    if not orbitals_by_element:
        raise ValueError("at least one ABACUS orbital set is required")
    if int(radial_oversampling) < 1:
        raise ValueError("radial_oversampling must be positive")
    if int(reciprocal_grid_points) < 5:
        raise ValueError("reciprocal_grid_points must be at least five")
    if int(transform_chunk_points) < 1 or int(distance_chunk_points) < 1:
        raise ValueError("two-center table chunk sizes must be positive")
    kmax = float(reciprocal_cutoff_bohr_inverse)
    distance_spacing = float(distance_spacing_bohr)
    taper_width = float(support_taper_width_bohr)
    if not math.isfinite(kmax) or kmax <= 0.0:
        raise ValueError("reciprocal cutoff must be finite and positive")
    if not math.isfinite(distance_spacing) or distance_spacing <= 0.0:
        raise ValueError("distance spacing must be finite and positive")
    if not math.isfinite(taper_width) or taper_width <= 0.0:
        raise ValueError("support taper width must be finite and positive")

    normalized_orbitals: dict[str, AbacusNumericalOrbitals] = {}
    for symbol, orbitals in sorted(orbitals_by_element.items()):
        if str(orbitals.element) != str(symbol):
            raise ValueError("orbital element and mapping key differ")
        normalized_orbitals[str(symbol)] = orbitals
    shell_keys = tuple(
        (symbol, int(l), int(zeta))
        for symbol, orbitals in normalized_orbitals.items()
        for l, zeta in sorted(orbitals.radial_functions)
    )
    shell_orbitals = [normalized_orbitals[key[0]] for key in shell_keys]
    minimum_input_spacing = min(
        float(orbitals.dr_bohr) for orbitals in normalized_orbitals.values()
    )
    maximum_orbital_cutoff = max(
        float(orbitals.cutoff_bohr) for orbitals in normalized_orbitals.values()
    )
    real_spacing = minimum_input_spacing / int(radial_oversampling)
    real_count = int(math.ceil(maximum_orbital_cutoff / real_spacing)) + 1
    real_radius = (
        torch.arange(real_count, device=target_device, dtype=dtype)
        * real_spacing
    )
    real_weights = _uniform_simpson_weights(
        real_count,
        real_spacing,
        device=target_device,
        dtype=dtype,
    )
    radial_samples = []
    for symbol, l, zeta in shell_keys:
        radial_samples.append(
            interpolate_abacus_radial(
                normalized_orbitals[symbol],
                l,
                zeta,
                real_radius,
                interpolation="natural_cubic_c2",
                compact_support_taper_points=8,
            )
        )
    radial_samples_tensor = torch.stack(radial_samples)

    reciprocal_count = int(reciprocal_grid_points)
    reciprocal_radius = torch.linspace(
        0.0,
        kmax,
        reciprocal_count,
        device=target_device,
        dtype=dtype,
    )
    reciprocal_spacing = kmax / float(reciprocal_count - 1)
    reciprocal_weights = _uniform_simpson_weights(
        reciprocal_count,
        reciprocal_spacing,
        device=target_device,
        dtype=dtype,
    )
    transformed = radial_samples_tensor.new_empty(
        (len(shell_keys), reciprocal_count)
    )
    shell_indices_by_l: dict[int, list[int]] = {}
    for index, (_, l, _) in enumerate(shell_keys):
        shell_indices_by_l.setdefault(int(l), []).append(index)
    radial_integrands = (
        radial_samples_tensor * real_radius.square() * real_weights
    )
    for l, shell_indices in shell_indices_by_l.items():
        selected = torch.tensor(
            shell_indices, device=target_device, dtype=torch.long
        )
        source = radial_integrands.index_select(0, selected)
        for start in range(0, reciprocal_count, int(transform_chunk_points)):
            stop = min(start + int(transform_chunk_points), reciprocal_count)
            arguments = reciprocal_radius[start:stop, None] * real_radius[None, :]
            bessel = _spherical_bessel(l, arguments)
            transformed[selected, start:stop] = math.sqrt(2.0 / math.pi) * (
                source @ bessel.transpose(0, 1)
            )

    maximum_pair_cutoff = 2.0 * maximum_orbital_cutoff
    distance_count = int(
        math.ceil(maximum_pair_cutoff / distance_spacing)
    ) + 1
    distances = (
        torch.arange(distance_count, device=target_device, dtype=dtype)
        * distance_spacing
    )
    channel_keys: list[tuple[int, int, int]] = []
    channel_cutoffs: list[float] = []
    channels_by_l: dict[int, list[tuple[int, int, int]]] = {}
    for left in range(len(shell_keys)):
        for right in range(left, len(shell_keys)):
            l1 = int(shell_keys[left][1])
            l2 = int(shell_keys[right][1])
            cutoff = float(shell_orbitals[left].cutoff_bohr) + float(
                shell_orbitals[right].cutoff_bohr
            )
            for coupled_l in range(abs(l1 - l2), l1 + l2 + 1, 2):
                channel_index = len(channel_keys)
                channel_keys.append((left, right, coupled_l))
                channel_cutoffs.append(cutoff)
                channels_by_l.setdefault(coupled_l, []).append(
                    (channel_index, left, right)
                )
    radial_tables = radial_samples_tensor.new_zeros(
        (len(channel_keys), distance_count)
    )
    for coupled_l, channel_records in channels_by_l.items():
        left_indices = torch.tensor(
            [record[1] for record in channel_records],
            device=target_device,
            dtype=torch.long,
        )
        right_indices = torch.tensor(
            [record[2] for record in channel_records],
            device=target_device,
            dtype=torch.long,
        )
        channel_indices = torch.tensor(
            [record[0] for record in channel_records],
            device=target_device,
            dtype=torch.long,
        )
        products = (
            transformed.index_select(0, left_indices)
            * transformed.index_select(0, right_indices)
            * reciprocal_radius.pow(coupled_l + 2)
            * reciprocal_weights
        )
        for start in range(0, distance_count, int(distance_chunk_points)):
            stop = min(start + int(distance_chunk_points), distance_count)
            arguments = (
                reciprocal_radius[:, None] * distances[None, start:stop]
            )
            scaled_bessel = _scaled_spherical_bessel(coupled_l, arguments)
            radial_tables[channel_indices, start:stop] = 4.0 * math.pi * (
                products @ scaled_bessel
            )

    cutoff_tensor = torch.tensor(
        channel_cutoffs, device=target_device, dtype=dtype
    )
    taper_start = (cutoff_tensor - taper_width).clamp_min(0.0)
    taper_coordinate = (
        (distances.unsqueeze(0) - taper_start.unsqueeze(1))
        / (cutoff_tensor - taper_start).clamp_min(torch.finfo(dtype).eps).unsqueeze(1)
    ).clamp(0.0, 1.0)
    envelope = (
        1.0
        - 10.0 * taper_coordinate.pow(3)
        + 15.0 * taper_coordinate.pow(4)
        - 6.0 * taper_coordinate.pow(5)
    )
    radial_tables = radial_tables * envelope
    radial_tables = torch.where(
        distances.unsqueeze(0) < cutoff_tensor.unsqueeze(1),
        radial_tables,
        torch.zeros_like(radial_tables),
    )
    radial_curvatures = _uniform_natural_cubic_curvatures(
        radial_tables, distance_spacing
    )

    gaunt_tensors: dict[tuple[int, int, int], torch.Tensor] = {}
    unique_angular_keys = {
        (
            int(shell_keys[left][1]),
            int(shell_keys[right][1]),
            int(coupled_l),
        )
        for left, right, coupled_l in channel_keys
    }
    unique_angular_keys.update(
        (l2, l1, coupled_l) for l1, l2, coupled_l in tuple(unique_angular_keys)
    )
    for key in sorted(unique_angular_keys):
        gaunt_tensors[key] = _real_gaunt_tensor(
            *key, device=target_device, dtype=dtype
        )

    metadata = {
        "semantics": ABACUS_TWO_CENTER_OVERLAP_TABLE_SEMANTICS,
        "radial_oversampling": int(radial_oversampling),
        "reciprocal_grid_points": reciprocal_count,
        "reciprocal_cutoff_bohr_inverse": kmax,
        "distance_spacing_bohr": distance_spacing,
        "support_taper_width_bohr": taper_width,
        "real_radial_spacing_bohr": real_spacing,
        "real_radial_grid_points": real_count,
        "radial_shells": len(shell_keys),
        "radial_channels": len(channel_keys),
    }
    table = AbacusTwoCenterOverlapTable(
        shell_keys=shell_keys,
        channel_keys=channel_keys,
        radial_values=radial_tables,
        radial_curvatures=radial_curvatures,
        channel_cutoffs_bohr=cutoff_tensor,
        distance_spacing_bohr=distance_spacing,
        gaunt_tensors=gaunt_tensors,
        support_taper_width_bohr=taper_width,
        build_metadata=metadata,
    )
    return AbacusTwoCenterOverlapTableBuild(
        table=table,
        radial_shells=len(shell_keys),
        radial_channels=len(channel_keys),
        distance_grid_points=distance_count,
        reciprocal_grid_points=reciprocal_count,
        real_radial_grid_points=real_count,
        maximum_angular_channel=max(channels_by_l),
        reciprocal_cutoff_bohr_inverse=kmax,
        distance_spacing_bohr=distance_spacing,
        support_taper_width_bohr=taper_width,
    )


__all__ = [
    "ABACUS_TWO_CENTER_OVERLAP_TABLE_SEMANTICS",
    "AbacusTwoCenterOverlapTable",
    "AbacusTwoCenterOverlapTableBuild",
    "build_abacus_two_center_overlap_table",
]
