from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from .hamiltonian_blocks import (
    FullPackedTargetCache,
    PackedBlockGroup,
    PackedBlockTarget,
    packed_target_subset,
)


ANGSTROM_TO_BOHR = 1.8897261246257702
HARTREE_TO_EV = 27.211386245988
PERIODIC_HODGE_RESPONSE_SEMANTICS = (
    "periodic_T3_gaussian_poisson_zero_harmonic_mulliken_complete_aij"
)
ATOMIC_CHARGE_COCHAIN_SEMANTICS = (
    "affine_atomic_0_cochain_fixed_total_charge_plus_reduced_C0_correction"
)
BRANCH_HODGE_RESPONSE_SEMANTICS = (
    "piecewise_linear_electron_hole_periodic_T3_Hodge_response"
)


def _reciprocal_integer_box(
    cell_bohr: torch.Tensor,
    reciprocal_cutoff_bohr_inverse: float,
    *,
    maximum_candidate_modes: int,
) -> tuple[tuple[int, int, int], int]:
    r"""Return a complete anisotropic integer box for a reciprocal sphere.

    For reciprocal rows ``b_i`` dual to direct rows ``a_i``, every retained
    vector ``k = sum_i n_i b_i`` obeys

    ``|n_i| = |k dot a_i| / (2 pi) <= cutoff * |a_i| / (2 pi)``.

    Independent per-axis bounds are therefore exact and avoid the potentially
    enormous isotropic cube implied by the smallest reciprocal singular value
    for elongated or slab supercells.  One guard index is retained on every
    side to make the construction insensitive to host rounding at the cutoff.
    """

    direct_norms = torch.linalg.vector_norm(cell_bohr, dim=-1)
    bounds = tuple(
        int(
            math.ceil(
                reciprocal_cutoff_bohr_inverse
                * float(norm.detach().cpu())
                / (2.0 * math.pi)
            )
        )
        + 1
        for norm in direct_norms
    )
    if len(bounds) != 3 or min(bounds) < 1:
        raise RuntimeError("failed to construct reciprocal integer bounds")
    candidate_count = math.prod(2 * bound + 1 for bound in bounds)
    if candidate_count > int(maximum_candidate_modes):
        raise ValueError(
            "reciprocal candidate box exceeds maximum_candidate_modes: "
            f"{candidate_count} > {int(maximum_candidate_modes)} "
            f"for axis bounds {bounds}"
        )
    return (int(bounds[0]), int(bounds[1]), int(bounds[2])), candidate_count


def _reciprocal_integer_vectors(
    cell_bohr: torch.Tensor,
    reciprocal_cutoff_bohr_inverse: float,
    *,
    maximum_candidate_modes: int,
) -> tuple[torch.Tensor, tuple[int, int, int], int]:
    bounds, candidate_count = _reciprocal_integer_box(
        cell_bohr,
        reciprocal_cutoff_bohr_inverse,
        maximum_candidate_modes=maximum_candidate_modes,
    )
    integer_ranges = tuple(
        torch.arange(
            -bound,
            bound + 1,
            device=cell_bohr.device,
            dtype=torch.long,
        )
        for bound in bounds
    )
    return torch.cartesian_prod(*integer_ranges), bounds, candidate_count


@dataclass(frozen=True)
class PeriodicGaussianHodgeGreenEvaluation:
    """Atomic restriction of the periodic zero-form Hodge Green operator."""

    green_matrix_ev: torch.Tensor
    reciprocal_mode_count: int
    reciprocal_cutoff_bohr_inverse: float
    gaussian_width_angstrom: float
    omitted_mode_attenuation_bound: float
    topology_label: str = "Hodge_Laplacian_0_on_T3_mod_H0"
    harmonic_zero_modes_removed: int = 1
    electronic_scf_iterations: int = 0
    density_hamiltonian_feedback_iterations: int = 0


@dataclass(frozen=True)
class PackedPeriodicHodgeResponseEvaluation:
    """One unit-electron physical response operator on complete Aij support."""

    atomic_profile: torch.Tensor
    atomic_potential_ev: torch.Tensor
    electrostatic_energy_ev: torch.Tensor
    electrostatic_inverse_compressibility_ev: torch.Tensor
    operator: PackedBlockTarget
    response_operator_semantics: str = PERIODIC_HODGE_RESPONSE_SEMANTICS
    atomic_charge_cochain_semantics: str = ATOMIC_CHARGE_COCHAIN_SEMANTICS
    electronic_scf_iterations: int = 0
    density_hamiltonian_feedback_iterations: int = 0


@dataclass(frozen=True)
class PackedPeriodicHodgeBranchResponseEvaluation:
    """Separately convex unit responses for the hole and electron branches."""

    negative: PackedPeriodicHodgeResponseEvaluation
    positive: PackedPeriodicHodgeResponseEvaluation
    branch_response_semantics: str = BRANCH_HODGE_RESPONSE_SEMANTICS
    branch_order: tuple[str, str] = (
        "negative_excess_electrons",
        "positive_excess_electrons",
    )
    electronic_scf_iterations: int = 0
    density_hamiltonian_feedback_iterations: int = 0

    @property
    def atomic_profile(self) -> torch.Tensor:
        return torch.stack(
            (self.negative.atomic_profile, self.positive.atomic_profile), dim=0
        )

    @property
    def atomic_potential_ev(self) -> torch.Tensor:
        return torch.stack(
            (self.negative.atomic_potential_ev, self.positive.atomic_potential_ev),
            dim=0,
        )

    @property
    def electrostatic_energy_ev(self) -> torch.Tensor:
        return torch.stack(
            (
                self.negative.electrostatic_energy_ev,
                self.positive.electrostatic_energy_ev,
            ),
            dim=0,
        )

    @property
    def electrostatic_inverse_compressibility_ev(self) -> torch.Tensor:
        return torch.stack(
            (
                self.negative.electrostatic_inverse_compressibility_ev,
                self.positive.electrostatic_inverse_compressibility_ev,
            ),
            dim=0,
        )


def periodic_gaussian_hodge_green(
    positions_angstrom: torch.Tensor,
    cell_angstrom: torch.Tensor,
    *,
    gaussian_width_angstrom: float = 0.75,
    reciprocal_attenuation_tolerance: float = 1.0e-8,
    maximum_candidate_modes: int = 4_000_000,
) -> PeriodicGaussianHodgeGreenEvaluation:
    r"""Invert the periodic scalar Hodge Laplacian in reciprocal space.

    The constant reciprocal mode is removed exactly.  This is the unique
    zero-mean solution for a charged periodic cell with a uniform compensating
    background, matching the boundary semantics of the canonical ABACUS
    teachers.  Gaussian source regularization makes the atomic restriction
    finite and supplies an explicit reciprocal truncation criterion.
    """

    positions = torch.as_tensor(positions_angstrom)
    cell = torch.as_tensor(
        cell_angstrom,
        device=positions.device,
        dtype=positions.dtype,
    )
    if (
        positions.ndim != 2
        or positions.shape[0] < 1
        or positions.shape[1] != 3
        or cell.shape != (3, 3)
        or torch.is_complex(positions)
        or not positions.is_floating_point()
    ):
        raise ValueError("positions/cell must be real floating [A,3] and [3,3]")
    if not bool(torch.isfinite(positions).all().detach().cpu()) or not bool(
        torch.isfinite(cell).all().detach().cpu()
    ):
        raise ValueError("positions and cell must be finite")
    width = float(gaussian_width_angstrom)
    tolerance = float(reciprocal_attenuation_tolerance)
    if not math.isfinite(width) or width <= 0.0:
        raise ValueError("gaussian_width_angstrom must be finite and positive")
    if not math.isfinite(tolerance) or not 0.0 < tolerance < 1.0:
        raise ValueError(
            "reciprocal_attenuation_tolerance must lie strictly between zero and one"
        )
    if int(maximum_candidate_modes) < 27:
        raise ValueError("maximum_candidate_modes must be at least 27")

    cell_bohr = cell * ANGSTROM_TO_BOHR
    positions_bohr = positions * ANGSTROM_TO_BOHR
    volume = torch.linalg.det(cell_bohr).abs()
    if float(volume.detach().cpu()) <= 1.0e-12:
        raise ValueError("cell vectors must span a nonzero volume")
    reciprocal_rows = (
        2.0 * math.pi * torch.linalg.inv(cell_bohr).transpose(-1, -2)
    )
    width_bohr = width * ANGSTROM_TO_BOHR
    reciprocal_cutoff = math.sqrt(-2.0 * math.log(tolerance)) / width_bohr
    minimum_singular_value = torch.linalg.svdvals(reciprocal_rows).amin()
    if float(minimum_singular_value.detach().cpu()) <= 1.0e-14:
        raise ValueError("reciprocal lattice is singular")
    integers, _integer_bounds, _candidate_count = _reciprocal_integer_vectors(
        cell_bohr,
        reciprocal_cutoff,
        maximum_candidate_modes=int(maximum_candidate_modes),
    )
    nonzero = integers.ne(0).any(dim=-1)
    vectors = integers.to(dtype=positions.dtype) @ reciprocal_rows
    squared_norm = vectors.square().sum(dim=-1)
    retained = nonzero & squared_norm.le(reciprocal_cutoff**2)
    vectors = vectors[retained]
    squared_norm = squared_norm[retained]
    if vectors.shape[0] < 1:
        raise RuntimeError("reciprocal cutoff retained no nonconstant modes")

    attenuation = torch.exp(-0.5 * width_bohr**2 * squared_norm)
    coefficients = (4.0 * math.pi / volume) * attenuation / squared_norm
    phases = positions_bohr @ vectors.transpose(-1, -2)
    square_root = coefficients.sqrt().unsqueeze(0)
    cosine = torch.cos(phases) * square_root
    sine = torch.sin(phases) * square_root
    green_hartree = cosine @ cosine.transpose(-1, -2) + sine @ sine.transpose(
        -1, -2
    )
    green_hartree = 0.5 * (
        green_hartree + green_hartree.transpose(-1, -2)
    )
    green_ev = HARTREE_TO_EV * green_hartree
    return PeriodicGaussianHodgeGreenEvaluation(
        green_matrix_ev=green_ev,
        reciprocal_mode_count=int(vectors.shape[0]),
        reciprocal_cutoff_bohr_inverse=reciprocal_cutoff,
        gaussian_width_angstrom=width,
        omitted_mode_attenuation_bound=tolerance,
    )


class InvariantAtomicChargeProfileHead(nn.Module):
    r"""Permutation-equivariant unit-charge atomic 0-cochain.

    Pairing with the constant ``H0`` mode fixes the conserved total charge.
    The declared prior is merely a chosen origin in that affine hyperplane,
    not a harmonic representative.  The learned scalar field is projected
    to reduced zero-cochains by removing its constant component.  Thus every
    output sums exactly to one while signed local polarization remains
    representable; an atomic response profile is not a probability vector.
    """

    def __init__(
        self,
        node_feature_dim: int,
        *,
        hidden_dim: int = 64,
        num_profiles: int = 1,
    ) -> None:
        super().__init__()
        if (
            int(node_feature_dim) < 1
            or int(hidden_dim) < 1
            or int(num_profiles) < 1
        ):
            raise ValueError(
                "node_feature_dim, hidden_dim, and num_profiles must be positive"
            )
        self.node_feature_dim = int(node_feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_profiles = int(num_profiles)
        self.node_encoder = nn.Sequential(
            nn.LayerNorm(self.node_feature_dim),
            nn.Linear(self.node_feature_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
        )
        self.logit_head = nn.Sequential(
            nn.Linear(2 * self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.num_profiles),
        )
        final = self.logit_head[-1]
        if not isinstance(final, nn.Linear):
            raise RuntimeError("atomic charge profile head lost its final linear map")
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)

    def forward(
        self,
        node_invariant_features: torch.Tensor,
        *,
        prior_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        features = torch.as_tensor(node_invariant_features)
        if (
            features.ndim != 2
            or features.shape[0] < 1
            or features.shape[1] != self.node_feature_dim
            or torch.is_complex(features)
            or not features.is_floating_point()
        ):
            raise ValueError(
                "node_invariant_features must be real floating [atoms,channels]"
            )
        encoded = self.node_encoder(features)
        global_environment = encoded.mean(dim=0, keepdim=True).expand_as(encoded)
        raw_correction = self.logit_head(
            torch.cat((encoded, global_environment), dim=-1)
        ).transpose(0, 1)
        if prior_weights is None:
            affine_origin = torch.full_like(
                raw_correction[0],
                1.0 / float(raw_correction.shape[-1]),
            )
        else:
            prior = torch.as_tensor(
                prior_weights,
                device=raw_correction.device,
                dtype=raw_correction.dtype,
            ).reshape(-1)
            if prior.shape != raw_correction.shape[-1:] or bool(
                (~torch.isfinite(prior) | (prior <= 0.0)).any().detach().cpu()
            ):
                raise ValueError("prior_weights must be finite positive per atom")
            affine_origin = prior / prior.sum()
        reduced_zero_cochain = raw_correction - raw_correction.mean(
            dim=-1, keepdim=True
        )
        profiles = affine_origin.unsqueeze(0) + reduced_zero_cochain
        return profiles[0] if self.num_profiles == 1 else profiles


@dataclass(frozen=True)
class PackedPeriodicHodgeResponseContext:
    """Geometry-only Green/overlap data used by a learned scalar profile."""

    green: PeriodicGaussianHodgeGreenEvaluation
    overlap_cache: FullPackedTargetCache
    row_atoms: torch.Tensor
    col_atoms: torch.Tensor
    overlap_operator_source: str
    response_operator_semantics: str = PERIODIC_HODGE_RESPONSE_SEMANTICS
    row_blocks: torch.Tensor | None = None
    col_blocks: torch.Tensor | None = None
    cell_shifts: torch.Tensor | None = None
    row_angular_momenta: torch.Tensor | None = None
    col_angular_momenta: torch.Tensor | None = None

    @property
    def num_atoms(self) -> int:
        return int(self.green.green_matrix_ev.shape[0])

    @property
    def num_block_pairs(self) -> int:
        return int(self.overlap_cache.full_packed.n_blocks)

    def validate_local_to_complete_mapping(
        self,
        compiled_local_table: Any,
        local_to_complete_indices: list[int] | tuple[int, ...] | torch.Tensor,
        *,
        block_pair_indices: list[int] | tuple[int, ...] | torch.Tensor | None = None,
    ) -> tuple[int, ...]:
        """Prove that a learned local view preserves complete-pair orientation."""

        if any(
            value is None
            for value in (
                self.row_blocks,
                self.col_blocks,
                self.cell_shifts,
                self.row_angular_momenta,
                self.col_angular_momenta,
            )
        ):
            raise ValueError(
                "complete packed assembly requires context pair-signature metadata"
            )
        if compiled_local_table is None:
            raise ValueError(
                "complete packed assembly requires the compiled local Aij table"
            )
        if isinstance(local_to_complete_indices, torch.Tensor):
            raw_mapping = (
                local_to_complete_indices.detach().cpu().reshape(-1).tolist()
            )
        else:
            raw_mapping = list(local_to_complete_indices)
        mapping = tuple(int(index) for index in raw_mapping)
        if (
            not mapping
            or len(set(mapping)) != len(mapping)
            or min(mapping) < 0
            or max(mapping) >= self.num_block_pairs
        ):
            raise ValueError(
                "local_to_complete_indices must be a unique nonempty complete-Aij subset"
            )

        local_count = int(getattr(compiled_local_table, "n_pairs", -1))
        if local_count < 1:
            raise ValueError("compiled local Aij table is empty or invalid")
        if block_pair_indices is None:
            local_positions = tuple(range(local_count))
        else:
            if isinstance(block_pair_indices, torch.Tensor):
                raw_positions = (
                    block_pair_indices.detach().cpu().reshape(-1).tolist()
                )
            else:
                raw_positions = list(block_pair_indices)
            local_positions = tuple(int(index) for index in raw_positions)
            if (
                not local_positions
                or len(set(local_positions)) != len(local_positions)
                or min(local_positions) < 0
                or max(local_positions) >= local_count
            ):
                raise ValueError(
                    "block_pair_indices must be a unique nonempty local-table subset"
                )
        if len(local_positions) != len(mapping):
            raise ValueError(
                "local-to-complete mapping must align with the decoded local view"
            )

        local_index = torch.tensor(local_positions, dtype=torch.long)
        complete_index = torch.tensor(mapping, dtype=torch.long)
        field_pairs = (
            ("row_block", self.row_blocks),
            ("col_block", self.col_blocks),
            ("row_atom", self.row_atoms),
            ("col_atom", self.col_atoms),
            ("cell_shift", self.cell_shifts),
            ("row_l", self.row_angular_momenta),
            ("col_l", self.col_angular_momenta),
        )
        for local_name, complete_value in field_pairs:
            local_value = torch.as_tensor(
                getattr(compiled_local_table, local_name), dtype=torch.long
            ).cpu()
            complete = torch.as_tensor(complete_value, dtype=torch.long).cpu()
            if (
                int(local_value.shape[0]) != local_count
                or int(complete.shape[0]) != self.num_block_pairs
            ):
                raise ValueError(
                    f"{local_name} metadata length changed during complete assembly"
                )
            if not torch.equal(
                local_value.index_select(0, local_index),
                complete.index_select(0, complete_index),
            ):
                raise ValueError(
                    "local-to-complete Aij mapping changes pair orientation, "
                    f"translation, atoms, or shell type ({local_name})"
                )
        return mapping

    def _selected_overlap_view(
        self,
        block_pair_indices: list[int] | None,
        *,
        device: torch.device,
    ) -> tuple[PackedBlockTarget, torch.Tensor, torch.Tensor]:
        if block_pair_indices is None:
            return (
                self.overlap_cache.full_packed,
                self.row_atoms.to(device=device),
                self.col_atoms.to(device=device),
            )
        selected = [int(index) for index in block_pair_indices]
        if (
            not selected
            or len(set(selected)) != len(selected)
            or min(selected) < 0
            or max(selected) >= self.num_block_pairs
        ):
            raise ValueError(
                "block_pair_indices must be unique, nonempty, and in range"
            )
        overlap_view = packed_target_subset(self.overlap_cache, selected)
        selected_tensor = torch.tensor(selected, device=device, dtype=torch.long)
        return (
            overlap_view,
            self.row_atoms.to(device=device).index_select(0, selected_tensor),
            self.col_atoms.to(device=device).index_select(0, selected_tensor),
        )

    def _validated_profile(self, atomic_profile: torch.Tensor) -> torch.Tensor:
        profile = torch.as_tensor(atomic_profile)
        if (
            profile.shape != (self.num_atoms,)
            or torch.is_complex(profile)
            or not profile.is_floating_point()
        ):
            raise ValueError("atomic_profile must be real floating [atoms]")
        if bool((~torch.isfinite(profile)).any().detach().cpu()):
            raise ValueError("atomic_profile must be finite")
        if not torch.allclose(
            profile.sum(),
            profile.new_ones(()),
            atol=2.0e-6,
            rtol=2.0e-6,
        ):
            raise ValueError("atomic_profile must sum to one electron")
        return profile

    def evaluate(
        self,
        atomic_profile: torch.Tensor,
        *,
        block_pair_indices: list[int] | None = None,
    ) -> PackedPeriodicHodgeResponseEvaluation:
        profile = self._validated_profile(atomic_profile)
        green = self.green.green_matrix_ev.to(
            device=profile.device,
            dtype=profile.dtype,
        )
        potential = green @ profile
        overlap_view, row_atoms, col_atoms = self._selected_overlap_view(
            block_pair_indices, device=profile.device
        )
        groups: list[PackedBlockGroup] = []
        for overlap_group in overlap_view.groups:
            indices = torch.tensor(
                overlap_group.indices,
                device=profile.device,
                dtype=torch.long,
            )
            factors = 0.5 * (
                potential.index_select(0, row_atoms.index_select(0, indices))
                + potential.index_select(0, col_atoms.index_select(0, indices))
            )
            overlap = overlap_group.target_to(
                device=profile.device,
                dtype=overlap_group.target.dtype,
            )
            operator = overlap * factors.to(
                dtype=overlap.real.dtype
            ).to(dtype=overlap.dtype)[:, None, None]
            groups.append(
                PackedBlockGroup(
                    shape=overlap_group.shape,
                    indices=overlap_group.indices,
                    target=operator,
                )
            )
        full = PackedBlockTarget(
            groups=groups,
            n_blocks=overlap_view.n_blocks,
            n_elements=overlap_view.n_elements,
        )
        inverse_compressibility = profile @ potential
        return PackedPeriodicHodgeResponseEvaluation(
            atomic_profile=profile,
            atomic_potential_ev=potential,
            electrostatic_energy_ev=0.5 * inverse_compressibility,
            electrostatic_inverse_compressibility_ev=inverse_compressibility,
            operator=full,
        )

    def evaluate_branches(
        self,
        atomic_profiles: torch.Tensor,
        *,
        block_pair_indices: list[int] | None = None,
    ) -> PackedPeriodicHodgeBranchResponseEvaluation:
        """Project conserved ``[hole,electron]`` profiles on complete Aij support."""

        profiles = torch.as_tensor(atomic_profiles)
        if profiles.shape != (2, self.num_atoms):
            raise ValueError(
                "atomic_profiles must have shape [2,atoms] in negative/positive order"
            )
        negative_profile = self._validated_profile(profiles[0])
        positive_profile = self._validated_profile(profiles[1])
        profiles = torch.stack((negative_profile, positive_profile), dim=0)
        green = self.green.green_matrix_ev.to(
            device=profiles.device,
            dtype=profiles.dtype,
        )
        potentials = profiles @ green.transpose(-1, -2)
        overlap_view, row_atoms, col_atoms = self._selected_overlap_view(
            block_pair_indices, device=profiles.device
        )
        negative_groups: list[PackedBlockGroup] = []
        positive_groups: list[PackedBlockGroup] = []
        for overlap_group in overlap_view.groups:
            indices = torch.tensor(
                overlap_group.indices,
                device=profiles.device,
                dtype=torch.long,
            )
            row = row_atoms.index_select(0, indices)
            col = col_atoms.index_select(0, indices)
            factors = 0.5 * (
                potentials.index_select(1, row)
                + potentials.index_select(1, col)
            )
            overlap = overlap_group.target_to(
                device=profiles.device,
                dtype=overlap_group.target.dtype,
            )
            operators = (
                overlap.unsqueeze(0)
                * factors.to(dtype=overlap.real.dtype)
                .to(dtype=overlap.dtype)
                .unsqueeze(-1)
                .unsqueeze(-1)
            )
            negative_groups.append(
                PackedBlockGroup(
                    shape=overlap_group.shape,
                    indices=overlap_group.indices,
                    target=operators[0],
                )
            )
            positive_groups.append(
                PackedBlockGroup(
                    shape=overlap_group.shape,
                    indices=overlap_group.indices,
                    target=operators[1],
                )
            )
        curvatures = torch.einsum("ba,ba->b", profiles, potentials)

        def evaluation(
            branch: int,
            groups: list[PackedBlockGroup],
        ) -> PackedPeriodicHodgeResponseEvaluation:
            return PackedPeriodicHodgeResponseEvaluation(
                atomic_profile=profiles[branch],
                atomic_potential_ev=potentials[branch],
                electrostatic_energy_ev=0.5 * curvatures[branch],
                electrostatic_inverse_compressibility_ev=curvatures[branch],
                operator=PackedBlockTarget(
                    groups=groups,
                    n_blocks=overlap_view.n_blocks,
                    n_elements=overlap_view.n_elements,
                ),
            )

        return PackedPeriodicHodgeBranchResponseEvaluation(
            negative=evaluation(0, negative_groups),
            positive=evaluation(1, positive_groups),
        )


def build_packed_periodic_hodge_response_context(
    sample: dict[str, Any],
    overlap_cache: FullPackedTargetCache,
    compiled_table: Any,
    *,
    gaussian_width_angstrom: float = 0.75,
    reciprocal_attenuation_tolerance: float = 1.0e-8,
    overlap_operator_source: str = "abacus_lcao_two_center_geometry_only",
) -> PackedPeriodicHodgeResponseContext:
    """Prepare the one-time physical context for a canonical geometry."""

    if not isinstance(overlap_cache, FullPackedTargetCache):
        raise TypeError("overlap_cache must be FullPackedTargetCache")
    if not str(overlap_operator_source).strip():
        raise ValueError("overlap_operator_source must be explicit")
    pbc = torch.as_tensor(sample.get("pbc"), dtype=torch.bool).reshape(-1)
    if pbc.shape != (3,) or not bool(pbc.all()):
        raise ValueError("periodic Hodge response requires three periodic axes")
    green = periodic_gaussian_hodge_green(
        torch.as_tensor(sample["pos"], dtype=torch.float64),
        torch.as_tensor(sample["cell"], dtype=torch.float64),
        gaussian_width_angstrom=float(gaussian_width_angstrom),
        reciprocal_attenuation_tolerance=float(
            reciprocal_attenuation_tolerance
        ),
    )
    row_atoms = torch.as_tensor(compiled_table.row_atom, dtype=torch.long).cpu()
    col_atoms = torch.as_tensor(compiled_table.col_atom, dtype=torch.long).cpu()
    if (
        row_atoms.shape != (overlap_cache.full_packed.n_blocks,)
        or col_atoms.shape != row_atoms.shape
        or int(torch.maximum(row_atoms.max(), col_atoms.max())) >= (
            green.green_matrix_ev.shape[0]
        )
    ):
        raise ValueError("compiled Aij atom indices do not match the geometry")

    def optional_compiled_field(name: str) -> torch.Tensor | None:
        value = getattr(compiled_table, name, None)
        if value is None:
            return None
        tensor = torch.as_tensor(value, dtype=torch.long).cpu()
        if int(tensor.shape[0]) != overlap_cache.full_packed.n_blocks:
            raise ValueError(
                f"compiled Aij {name} does not match the complete overlap support"
            )
        return tensor

    return PackedPeriodicHodgeResponseContext(
        green=green,
        overlap_cache=overlap_cache,
        row_atoms=row_atoms,
        col_atoms=col_atoms,
        overlap_operator_source=str(overlap_operator_source),
        row_blocks=optional_compiled_field("row_block"),
        col_blocks=optional_compiled_field("col_block"),
        cell_shifts=optional_compiled_field("cell_shift"),
        row_angular_momenta=optional_compiled_field("row_l"),
        col_angular_momenta=optional_compiled_field("col_l"),
    )


__all__ = [
    "ANGSTROM_TO_BOHR",
    "ATOMIC_CHARGE_COCHAIN_SEMANTICS",
    "BRANCH_HODGE_RESPONSE_SEMANTICS",
    "HARTREE_TO_EV",
    "InvariantAtomicChargeProfileHead",
    "PERIODIC_HODGE_RESPONSE_SEMANTICS",
    "PackedPeriodicHodgeResponseContext",
    "PackedPeriodicHodgeBranchResponseEvaluation",
    "PackedPeriodicHodgeResponseEvaluation",
    "PeriodicGaussianHodgeGreenEvaluation",
    "build_packed_periodic_hodge_response_context",
    "periodic_gaussian_hodge_green",
]
