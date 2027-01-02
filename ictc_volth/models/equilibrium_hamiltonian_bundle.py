from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from .hamiltonian_blocks import (
    PackedBlockPrediction,
    PackedBlockPredictionGroup,
    PackedBlockTarget,
    embed_packed_prediction_on_complete_support,
    hermitize,
    packed_target_to_prediction,
    project_packed_prediction_spinful_time_reversal,
)
from .mpnn_hamiltonian import (
    DoubleCoverHamiltonianMPNN,
    _IdentityBackwardAffine,
    _ReferenceCarrierLinear,
)
from .onsite_neighbour_sums import OnsiteNeighbourSums
from .monotone_charge_spline import (
    MonotoneChargeSplineEvaluation,
    MonotoneChargeSplineFunctional,
)
from .periodic_hodge_charge_operator import (
    InvariantAtomicChargeProfileHead,
    PackedPeriodicHodgeBranchResponseEvaluation,
    PackedPeriodicHodgeResponseContext,
    PackedPeriodicHodgeResponseEvaluation,
)


COMPLETE_AIJ_HAMILTONIAN_SEMANTICS = (
    "local_double_cover_prediction_plus_complete_aij_periodic_Hodge_tail"
)
THERMODYNAMIC_HAMILTONIAN_CLOSURE_SEMANTICS = (
    "H_transfer(q)=Q(q)+mu(q)S; "
    "Q(q)=H_reference_preserving(q)-mu(reference)S"
)


@dataclass(frozen=True)
class DenseEquilibriumHamiltonianBundleEvaluation:
    """One-shot Hamiltonians on a scalar control manifold."""

    excess_electron_number: torch.Tensor
    nonlinear_coefficients: torch.Tensor
    hamiltonians: torch.Tensor


@dataclass(frozen=True)
class PackedEquilibriumHamiltonianBundleEvaluation:
    """Packed complete-support analogue of the dense bundle evaluation."""

    excess_electron_number: torch.Tensor
    nonlinear_coefficients: torch.Tensor
    predictions: tuple[PackedBlockPrediction, ...]


@dataclass(frozen=True)
class SharedReferenceControlSweepPrediction:
    """Many controls decoded from one shared Reference/Fusion carrier."""

    excess_electron_number: torch.Tensor
    raw_nonlinear_knot_values: torch.Tensor
    nonlinear_coefficients: torch.Tensor
    predictions: tuple[PackedBlockPrediction, ...]
    large_operator_response_heads: int
    operator_decode_calls: int
    operator_decode_mode: str
    physical_response: (
        PackedPeriodicHodgeResponseEvaluation
        | PackedPeriodicHodgeBranchResponseEvaluation
        | None
    ) = None


@dataclass(frozen=True)
class SharedReferenceCompleteControlSweepPrediction:
    """Complete-Aij Hamiltonians assembled from one learned local decode.

    ``learned_local_bundle`` contains only the neutral/local/nonlinear learned
    section.  Its entries overwrite an explicitly chosen complete neutral
    background, after which the analytic branch response is added exactly once
    on every complete Aij block.
    """

    learned_local_bundle: SharedReferenceControlSweepPrediction
    predictions: tuple[PackedBlockPrediction, ...]
    complete_overlap_operator: PackedBlockTarget
    local_to_complete_indices: tuple[int, ...]
    outside_local_policy: str
    physical_response: PackedPeriodicHodgeBranchResponseEvaluation
    hamiltonian_semantics: str = COMPLETE_AIJ_HAMILTONIAN_SEMANTICS
    electronic_scf_iterations: int = 0
    density_hamiltonian_feedback_iterations: int = 0
    analytic_physical_tail_complete_support: bool = True

    @property
    def excess_electron_number(self) -> torch.Tensor:
        return self.learned_local_bundle.excess_electron_number

    @property
    def raw_nonlinear_knot_values(self) -> torch.Tensor:
        return self.learned_local_bundle.raw_nonlinear_knot_values

    @property
    def nonlinear_coefficients(self) -> torch.Tensor:
        return self.learned_local_bundle.nonlinear_coefficients

    @property
    def large_operator_response_heads(self) -> int:
        return self.learned_local_bundle.large_operator_response_heads

    @property
    def operator_decode_calls(self) -> int:
        return self.learned_local_bundle.operator_decode_calls

    @property
    def operator_decode_mode(self) -> str:
        return self.learned_local_bundle.operator_decode_mode

    @property
    def complete_block_pair_count(self) -> int:
        return int(self.complete_overlap_operator.n_blocks)

    @property
    def learned_local_block_pair_count(self) -> int:
        return len(self.local_to_complete_indices)

    @property
    def outside_local_block_pair_count(self) -> int:
        return self.complete_block_pair_count - self.learned_local_block_pair_count

    def assemble_k_hamiltonians(
        self,
        assembly_plan: Any,
        kpoints_fractional: Any,
        *,
        dtype: torch.dtype | None = None,
        phase_sign: int = -1,
        hermitize: bool = True,
    ) -> torch.Tensor:
        """Fourier-assemble ``[control,k,ao,ao]`` on complete support."""

        assemble_packed = getattr(assembly_plan, "assemble_packed", None)
        if not callable(assemble_packed):
            raise TypeError("assembly_plan must provide assemble_packed")
        return torch.stack(
            tuple(
                assemble_packed(
                    prediction,
                    kpoints_fractional,
                    dtype=dtype,
                    phase_sign=int(phase_sign),
                    hermitize=bool(hermitize),
                )
                for prediction in self.predictions
            ),
            dim=0,
        )

    def assemble_k_overlap(
        self,
        assembly_plan: Any,
        kpoints_fractional: Any,
        *,
        dtype: torch.dtype | None = None,
        phase_sign: int = -1,
        hermitize: bool = True,
    ) -> torch.Tensor:
        """Fourier-assemble the complete geometry-only overlap operator."""

        assemble_packed = getattr(assembly_plan, "assemble_packed", None)
        if not callable(assemble_packed):
            raise TypeError("assembly_plan must provide assemble_packed")
        return assemble_packed(
            packed_target_to_prediction(self.complete_overlap_operator),
            kpoints_fractional,
            dtype=dtype,
            phase_sign=int(phase_sign),
            hermitize=bool(hermitize),
        )


@dataclass(frozen=True)
class SharedReferenceFixedControlPrediction:
    """Fixed-N or fixed-mu Hamiltonians from one geometry evaluation.

    The scalar charge dual selects ``q`` analytically.  The Hamiltonian bundle
    is then read at that charge without feeding a density, spectrum, or output
    operator back into the network.
    """

    charge_thermodynamics: MonotoneChargeSplineEvaluation
    hamiltonian_bundle: SharedReferenceControlSweepPrediction
    raw_inverse_compressibility_knots: torch.Tensor
    reference_chemical_potential: torch.Tensor
    reference_free_energy: torch.Tensor
    electronic_scf_iterations: int = 0
    density_hamiltonian_feedback_iterations: int = 0
    geometry_forward_calls: int = 1
    physical_inverse_compressibility_ev: torch.Tensor | None = None
    physical_thermodynamic_closure: bool = False
    operator_reference_bundle: SharedReferenceControlSweepPrediction | None = None
    quotient_hamiltonian_bundle: SharedReferenceControlSweepPrediction | None = None
    thermodynamic_hamiltonian_closure: bool = False
    thermodynamic_hamiltonian_semantics: str | None = None
    affine_gauge_reference_shift_ev: torch.Tensor | None = None
    affine_gauge_inverse_compressibility_correction_ev: torch.Tensor | None = None
    gate_electron_potentials_ev: torch.Tensor | None = None
    raw_fermi_levels_ev: torch.Tensor | None = None
    gate_affine_coefficients_ev: torch.Tensor | None = None


@dataclass(frozen=True)
class SharedReferenceCompleteFixedControlPrediction:
    """Fixed-N or fixed-mu complete Hamiltonians with analytic scalar dual."""

    charge_thermodynamics: MonotoneChargeSplineEvaluation
    hamiltonian_bundle: SharedReferenceCompleteControlSweepPrediction
    raw_inverse_compressibility_knots: torch.Tensor
    reference_chemical_potential: torch.Tensor
    reference_free_energy: torch.Tensor
    electronic_scf_iterations: int = 0
    density_hamiltonian_feedback_iterations: int = 0
    geometry_forward_calls: int = 1
    physical_inverse_compressibility_ev: torch.Tensor | None = None
    physical_thermodynamic_closure: bool = True
    operator_reference_bundle: (
        SharedReferenceCompleteControlSweepPrediction | None
    ) = None
    quotient_hamiltonian_bundle: (
        SharedReferenceCompleteControlSweepPrediction | None
    ) = None
    thermodynamic_hamiltonian_closure: bool = False
    thermodynamic_hamiltonian_semantics: str | None = None
    affine_gauge_reference_shift_ev: torch.Tensor | None = None
    affine_gauge_inverse_compressibility_correction_ev: torch.Tensor | None = None
    gate_electron_potentials_ev: torch.Tensor | None = None
    raw_fermi_levels_ev: torch.Tensor | None = None
    gate_affine_coefficients_ev: torch.Tensor | None = None


class NaturalCubicControlBasis(nn.Module):
    r"""Fixed natural-cubic cardinal basis with linear endpoint extension.

    The basis is linear in its knot values and therefore combines operator
    sections without mixing representation components.  Natural boundary
    conditions make the interpolation C2 on the declared interval; outside
    it, the endpoint value and derivative are extended linearly rather than
    continuing an unconstrained cubic.

    ``anchored_nonlinear_weights`` quotients out the value and tangent at the
    exact zero knot.  Any section assembled with those weights consequently
    satisfies ``A(0)=0`` and ``dA/dq(0)=0`` by construction.
    """

    def __init__(self, control_knots: torch.Tensor) -> None:
        super().__init__()
        knots = torch.as_tensor(control_knots)
        if (
            knots.ndim != 1
            or knots.numel() < 3
            or torch.is_complex(knots)
            or not knots.is_floating_point()
        ):
            raise ValueError(
                "control_knots must be a real floating vector of length at least 3"
            )
        if not bool(torch.isfinite(knots).all().detach().cpu()):
            raise ValueError("control_knots must be finite")
        if not bool((knots[1:] > knots[:-1]).all().detach().cpu()):
            raise ValueError("control_knots must be strictly increasing")
        zero = torch.nonzero(knots == 0.0, as_tuple=False).reshape(-1)
        if zero.numel() != 1:
            raise ValueError("control_knots must contain exactly one exact zero")
        self.zero_knot_index = int(zero.item())
        self.register_buffer("control_knots", knots.detach().clone())

        count = int(knots.numel())
        work = knots.detach().to(dtype=torch.float64, device="cpu")
        widths = work[1:] - work[:-1]
        system = torch.eye(count, dtype=torch.float64)
        rhs_map = torch.zeros((count, count), dtype=torch.float64)
        for index in range(1, count - 1):
            left = widths[index - 1]
            right = widths[index]
            system[index].zero_()
            system[index, index - 1] = left
            system[index, index] = 2.0 * (left + right)
            system[index, index + 1] = right
            rhs_map[index, index - 1] = 6.0 / left
            rhs_map[index, index] = -6.0 * (1.0 / left + 1.0 / right)
            rhs_map[index, index + 1] = 6.0 / right
        second_derivative_map = torch.linalg.solve(system, rhs_map)
        self.register_buffer(
            "second_derivative_map",
            second_derivative_map.to(dtype=knots.dtype),
        )

    @property
    def num_knots(self) -> int:
        return int(self.control_knots.numel())

    def _controls(self, controls: torch.Tensor) -> torch.Tensor:
        value = torch.as_tensor(controls)
        if torch.is_complex(value) or not value.is_floating_point():
            raise TypeError("controls must be real and floating")
        if value.numel() < 1 or not bool(
            torch.isfinite(value).all().detach().cpu()
        ):
            raise ValueError("controls must be nonempty and finite")
        return value

    def _basis_and_derivative(
        self, controls: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        value = self._controls(controls)
        shape = tuple(value.shape)
        flat = value.reshape(-1)
        device = flat.device
        dtype = flat.dtype
        knots = self.control_knots.to(device=device, dtype=dtype)
        second_map = self.second_derivative_map.to(
            device=device, dtype=dtype
        )
        count = self.num_knots
        eye = torch.eye(count, device=device, dtype=dtype)
        interval = torch.searchsorted(knots, flat, right=True) - 1
        interval = interval.clamp(0, count - 2)
        left_knot = knots.index_select(0, interval)
        right_knot = knots.index_select(0, interval + 1)
        width = right_knot - left_knot
        right_fraction = (flat - left_knot) / width
        left_fraction = 1.0 - right_fraction
        left_eye = eye.index_select(0, interval)
        right_eye = eye.index_select(0, interval + 1)
        left_second = second_map.index_select(0, interval)
        right_second = second_map.index_select(0, interval + 1)

        weights = (
            left_fraction.unsqueeze(-1) * left_eye
            + right_fraction.unsqueeze(-1) * right_eye
            + (width.square() / 6.0).unsqueeze(-1)
            * (
                (left_fraction.pow(3) - left_fraction).unsqueeze(-1)
                * left_second
                + (right_fraction.pow(3) - right_fraction).unsqueeze(-1)
                * right_second
            )
        )
        derivative = (
            (right_eye - left_eye) / width.unsqueeze(-1)
            + (width / 6.0).unsqueeze(-1)
            * (
                (1.0 - 3.0 * left_fraction.square()).unsqueeze(-1)
                * left_second
                + (3.0 * right_fraction.square() - 1.0).unsqueeze(-1)
                * right_second
            )
        )

        left_width = knots[1] - knots[0]
        left_slope = (
            (eye[1] - eye[0]) / left_width
            - (left_width / 6.0)
            * (2.0 * second_map[0] + second_map[1])
        )
        right_width = knots[-1] - knots[-2]
        right_slope = (
            (eye[-1] - eye[-2]) / right_width
            + (right_width / 6.0)
            * (second_map[-2] + 2.0 * second_map[-1])
        )
        left_mask = flat < knots[0]
        right_mask = flat > knots[-1]
        weights = torch.where(
            left_mask.unsqueeze(-1),
            eye[0] + (flat - knots[0]).unsqueeze(-1) * left_slope,
            weights,
        )
        derivative = torch.where(
            left_mask.unsqueeze(-1), left_slope.expand_as(derivative), derivative
        )
        weights = torch.where(
            right_mask.unsqueeze(-1),
            eye[-1] + (flat - knots[-1]).unsqueeze(-1) * right_slope,
            weights,
        )
        derivative = torch.where(
            right_mask.unsqueeze(-1),
            right_slope.expand_as(derivative),
            derivative,
        )
        return (
            weights.reshape(*shape, count),
            derivative.reshape(*shape, count),
        )

    def basis_weights(self, controls: torch.Tensor) -> torch.Tensor:
        return self._basis_and_derivative(controls)[0]

    def derivative_weights(self, controls: torch.Tensor) -> torch.Tensor:
        return self._basis_and_derivative(controls)[1]

    def anchored_nonlinear_weights(
        self, controls: torch.Tensor
    ) -> torch.Tensor:
        value = self._controls(controls)
        weights = self.basis_weights(value)
        knots = self.control_knots.to(device=value.device, dtype=value.dtype)
        zero = knots.new_zeros(())
        zero_weights = self.basis_weights(zero)
        zero_derivative = self.derivative_weights(zero)
        return (
            weights
            - zero_weights
            - value.unsqueeze(-1) * zero_derivative
        )

    def evaluate(
        self,
        knot_values: torch.Tensor,
        controls: torch.Tensor,
        *,
        remove_value_and_tangent_at_zero: bool = False,
    ) -> torch.Tensor:
        values = torch.as_tensor(knot_values)
        if values.ndim < 1 or int(values.shape[0]) != self.num_knots:
            raise ValueError(
                "knot_values must have the control-knot axis first"
            )
        weights = (
            self.anchored_nonlinear_weights(controls)
            if remove_value_and_tangent_at_zero
            else self.basis_weights(controls)
        )
        return torch.tensordot(
            weights.to(device=values.device, dtype=values.real.dtype).to(
                dtype=values.dtype
            ),
            values,
            dims=([-1], [0]),
        )

    def curvature_penalty(self, knot_values: torch.Tensor) -> torch.Tensor:
        """Mean integrated squared second derivative of spline sections."""
        values = torch.as_tensor(knot_values)
        if values.ndim < 1 or int(values.shape[0]) != self.num_knots:
            raise ValueError(
                "knot_values must have the control-knot axis first"
            )
        second_map = self.second_derivative_map.to(
            device=values.device, dtype=values.real.dtype
        ).to(dtype=values.dtype)
        second = torch.tensordot(second_map, values, dims=([1], [0]))
        widths = self.control_knots[1:] - self.control_knots[:-1]
        widths = widths.to(device=values.device, dtype=values.real.dtype)
        left = second[:-1]
        right = second[1:]
        if torch.is_complex(second):
            square_left = left.abs().square()
            square_right = right.abs().square()
            cross = (left.conj() * right).real
        else:
            square_left = left.square()
            square_right = right.square()
            cross = left * right
        view_shape = (int(widths.numel()),) + (1,) * (values.ndim - 1)
        integral = (
            widths.reshape(view_shape)
            * (square_left + cross + square_right)
            / 3.0
        )
        return integral.mean()


class InvariantSplineCoefficientHead(nn.Module):
    r"""Tiny permutation-invariant head for nonlinear control amplitudes.

    The final layer starts from discrete degree-2, degree-3, ... control
    patterns after projecting out constant and linear components.  This
    breaks the otherwise singular zero-times-zero initialization of a
    bilinear ``amplitude * operator`` factorization.  Geometry-dependent
    corrections start at zero and are learned from pooled invariant node
    features.
    """

    def __init__(
        self,
        node_feature_dim: int,
        control_knots: torch.Tensor,
        *,
        nonlinear_modes: int = 2,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        if int(node_feature_dim) < 1 or int(hidden_dim) < 1:
            raise ValueError("node_feature_dim and hidden_dim must be positive")
        knots = torch.as_tensor(control_knots)
        modes = int(nonlinear_modes)
        if modes < 1 or modes > int(knots.numel()) - 2:
            raise ValueError(
                "nonlinear_modes must lie in [1, number_of_knots-2]"
            )
        self.node_feature_dim = int(node_feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.nonlinear_modes = modes
        self.num_knots = int(knots.numel())
        self.node_encoder = nn.Sequential(
            nn.LayerNorm(self.node_feature_dim),
            nn.Linear(self.node_feature_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
        )
        self.output = nn.Linear(
            self.hidden_dim, self.nonlinear_modes * self.num_knots
        )
        nn.init.zeros_(self.output.weight)

        work = knots.detach().to(dtype=torch.float64, device="cpu")
        affine = torch.stack((torch.ones_like(work), work), dim=-1)
        candidates = torch.stack(
            [work.pow(degree) for degree in range(2, 2 + modes)], dim=-1
        )
        candidates = candidates - affine @ (
            torch.linalg.pinv(affine) @ candidates
        )
        orthonormal = torch.linalg.qr(candidates, mode="reduced").Q.transpose(
            0, 1
        )
        with torch.no_grad():
            self.output.bias.copy_(
                orthonormal.to(dtype=self.output.bias.dtype).reshape(-1)
            )

    def forward(self, node_invariant_features: torch.Tensor) -> torch.Tensor:
        features = torch.as_tensor(node_invariant_features)
        if (
            features.ndim != 2
            or features.shape[0] < 1
            or int(features.shape[1]) != self.node_feature_dim
            or torch.is_complex(features)
            or not features.is_floating_point()
        ):
            raise ValueError(
                "node_invariant_features must be real floating [atoms,channels]"
            )
        if not bool(torch.isfinite(features).all().detach().cpu()):
            raise ValueError("node_invariant_features must be finite")
        pooled = self.node_encoder(features).mean(dim=0)
        return self.output(pooled).reshape(
            self.nonlinear_modes, self.num_knots
        )


class InvariantChargeThermodynamicHead(nn.Module):
    r"""Geometry-only scalar head for a strictly convex charge dual.

    Reference free energy is an extensive atomic sum.  Reference chemical
    potential and the raw inverse-compressibility knots are intensive atomic
    means.  None of these outputs consumes a Hamiltonian eigensystem or an
    electronic density.  The positivity map itself remains the responsibility
    of :class:`MonotoneChargeSplineFunctional`.
    """

    def __init__(
        self,
        node_feature_dim: int,
        num_control_knots: int,
        *,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        if min(
            int(node_feature_dim), int(num_control_knots), int(hidden_dim)
        ) < 1:
            raise ValueError(
                "node_feature_dim, num_control_knots, and hidden_dim must be positive"
            )
        self.node_feature_dim = int(node_feature_dim)
        self.num_control_knots = int(num_control_knots)
        self.hidden_dim = int(hidden_dim)
        self.node_encoder = nn.Sequential(
            nn.LayerNorm(self.node_feature_dim),
            nn.Linear(self.node_feature_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
        )
        self.node_output = nn.Linear(
            self.hidden_dim, 2 + self.num_control_knots
        )
        nn.init.zeros_(self.node_output.weight)
        nn.init.zeros_(self.node_output.bias)

    def forward(
        self, node_invariant_features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = torch.as_tensor(node_invariant_features)
        if (
            features.ndim != 2
            or features.shape[0] < 1
            or int(features.shape[1]) != self.node_feature_dim
            or torch.is_complex(features)
            or not features.is_floating_point()
        ):
            raise ValueError(
                "node_invariant_features must be real floating [atoms,channels]"
            )
        if not bool(torch.isfinite(features).all().detach().cpu()):
            raise ValueError("node_invariant_features must be finite")
        atomic = self.node_output(self.node_encoder(features))
        reference_free_energy = atomic[:, 0].sum()
        reference_chemical_potential = atomic[:, 1].mean()
        raw_inverse_compressibility = atomic[:, 2:].mean(dim=0)
        return (
            reference_free_energy,
            reference_chemical_potential,
            raw_inverse_compressibility,
        )


class LowRankEquilibriumHamiltonianBundle(nn.Module):
    r"""Assemble a learned equilibrium Hamiltonian section without SCF.

    ``H(q) = H0 + q (B_phys + B_local) + sum_r a_r(q) C_r``.

    The physical operator may span complete Aij support.  ``B_local`` and
    ``C_r`` are separately learned double-cover O(3) operator sections.  The
    nonlinear amplitudes are natural-cubic scalar sections with their neutral
    value and tangent removed exactly.  Nothing in this map consumes its own
    eigensystem, density, or output Hamiltonian.
    """

    def __init__(
        self,
        control_knots: torch.Tensor,
        *,
        nonlinear_modes: int = 2,
    ) -> None:
        super().__init__()
        self.control_basis = NaturalCubicControlBasis(control_knots)
        self.nonlinear_modes = int(nonlinear_modes)
        if (
            self.nonlinear_modes < 1
            or self.nonlinear_modes > self.control_basis.num_knots - 2
        ):
            raise ValueError(
                "nonlinear_modes must lie in [1, number_of_knots-2]"
            )

    def nonlinear_coefficients(
        self,
        raw_nonlinear_knot_values: torch.Tensor,
        excess_electron_number: torch.Tensor,
    ) -> torch.Tensor:
        raw = torch.as_tensor(raw_nonlinear_knot_values)
        if raw.shape != (self.nonlinear_modes, self.control_basis.num_knots):
            raise ValueError(
                "raw nonlinear knot values must have shape "
                f"{(self.nonlinear_modes, self.control_basis.num_knots)}"
            )
        return self.control_basis.evaluate(
            raw.transpose(0, 1),
            excess_electron_number,
            remove_value_and_tangent_at_zero=True,
        )

    def curvature_penalty(
        self, raw_nonlinear_knot_values: torch.Tensor
    ) -> torch.Tensor:
        raw = torch.as_tensor(raw_nonlinear_knot_values)
        if raw.shape != (self.nonlinear_modes, self.control_basis.num_knots):
            raise ValueError(
                "raw nonlinear knot values have an incompatible shape"
            )
        return self.control_basis.curvature_penalty(raw.transpose(0, 1))

    def evaluate_dense(
        self,
        core_hamiltonians: torch.Tensor,
        physical_linear_operator: torch.Tensor,
        local_linear_operator: torch.Tensor,
        nonlinear_operators: torch.Tensor,
        raw_nonlinear_knot_values: torch.Tensor,
        excess_electron_number: torch.Tensor,
    ) -> DenseEquilibriumHamiltonianBundleEvaluation:
        core = torch.as_tensor(core_hamiltonians)
        physical = torch.as_tensor(
            physical_linear_operator, device=core.device, dtype=core.dtype
        )
        local = torch.as_tensor(
            local_linear_operator, device=core.device, dtype=core.dtype
        )
        nonlinear = torch.as_tensor(
            nonlinear_operators, device=core.device, dtype=core.dtype
        )
        if (
            core.ndim != 3
            or core.shape[-1] != core.shape[-2]
            or physical.shape != core.shape
            or local.shape != core.shape
            or nonlinear.shape != (self.nonlinear_modes, *core.shape)
        ):
            raise ValueError(
                "dense operators must share [K,N,N], with nonlinear [modes,K,N,N]"
            )
        charge = torch.as_tensor(
            excess_electron_number,
            device=core.device,
            dtype=core.real.dtype,
        ).reshape(-1)
        coefficients = self.nonlinear_coefficients(
            torch.as_tensor(
                raw_nonlinear_knot_values,
                device=core.device,
                dtype=core.real.dtype,
            ),
            charge,
        )
        hamiltonians = hermitize(
            core.unsqueeze(0)
            + charge[:, None, None, None].to(dtype=core.dtype)
            * (physical + local).unsqueeze(0)
            + torch.einsum(
                "bm,mkij->bkij",
                coefficients.to(dtype=core.dtype),
                nonlinear,
            )
        )
        return DenseEquilibriumHamiltonianBundleEvaluation(
            excess_electron_number=charge,
            nonlinear_coefficients=coefficients,
            hamiltonians=hamiltonians,
        )

    @staticmethod
    def _prediction_group_map(
        prediction: PackedBlockPrediction,
        *,
        label: str,
    ) -> dict[tuple[int, ...], PackedBlockPredictionGroup]:
        if not isinstance(prediction, PackedBlockPrediction):
            raise TypeError(f"{label} must be PackedBlockPrediction")
        groups = {group.indices: group for group in prediction.groups}
        if len(groups) != len(prediction.groups):
            raise ValueError(f"{label} contains duplicate packed groups")
        return groups

    def evaluate_packed(
        self,
        core_prediction: PackedBlockPrediction,
        physical_linear_operator: PackedBlockTarget,
        local_linear_prediction: PackedBlockPrediction,
        nonlinear_predictions: tuple[PackedBlockPrediction, ...],
        raw_nonlinear_knot_values: torch.Tensor,
        excess_electron_number: torch.Tensor,
    ) -> PackedEquilibriumHamiltonianBundleEvaluation:
        if not isinstance(physical_linear_operator, PackedBlockTarget):
            raise TypeError("physical_linear_operator must be PackedBlockTarget")
        if len(nonlinear_predictions) != self.nonlinear_modes:
            raise ValueError("nonlinear prediction count does not match mode count")
        components = (
            ("local linear prediction", local_linear_prediction),
            *tuple(
                (f"nonlinear prediction {index}", prediction)
                for index, prediction in enumerate(nonlinear_predictions)
            ),
        )
        core_groups = self._prediction_group_map(
            core_prediction, label="core prediction"
        )
        component_groups = [
            self._prediction_group_map(prediction, label=label)
            for label, prediction in components
        ]
        physical_groups = {
            group.indices: group for group in physical_linear_operator.groups
        }
        if len(physical_groups) != len(physical_linear_operator.groups):
            raise ValueError("physical linear operator contains duplicate groups")
        layout = set(core_groups)
        if set(physical_groups) != layout or any(
            set(groups) != layout for groups in component_groups
        ):
            raise ValueError("all packed operator sections must share one layout")
        expected_counts = (
            core_prediction.n_blocks,
            core_prediction.n_elements,
        )
        if (
            (physical_linear_operator.n_blocks, physical_linear_operator.n_elements)
            != expected_counts
            or any(
                (prediction.n_blocks, prediction.n_elements) != expected_counts
                for _label, prediction in components
            )
        ):
            raise ValueError("all packed operator sections must share support")

        sample_group = next(iter(core_groups.values()))
        charge = torch.as_tensor(
            excess_electron_number,
            device=sample_group.values.device,
            dtype=sample_group.values.real.dtype,
        ).reshape(-1)
        coefficients = self.nonlinear_coefficients(
            torch.as_tensor(
                raw_nonlinear_knot_values,
                device=charge.device,
                dtype=charge.dtype,
            ),
            charge,
        )
        predictions: list[PackedBlockPrediction] = []
        for control_index, control in enumerate(charge):
            groups: list[PackedBlockPredictionGroup] = []
            for indices, core_group in core_groups.items():
                values = core_group.values
                physical = physical_groups[indices].target_to(
                    device=values.device, dtype=values.dtype
                )
                local = component_groups[0][indices].values.to(
                    device=values.device, dtype=values.dtype
                )
                nonlinear_values = torch.stack(
                    [
                        group_map[indices].values.to(
                            device=values.device, dtype=values.dtype
                        )
                        for group_map in component_groups[1:]
                    ],
                    dim=0,
                )
                if (
                    physical.shape != values.shape
                    or local.shape != values.shape
                    or nonlinear_values.shape
                    != (self.nonlinear_modes, *values.shape)
                ):
                    raise ValueError("packed group tensor shapes do not match")
                combined = (
                    values
                    + control.to(dtype=values.real.dtype).to(dtype=values.dtype)
                    * (physical + local)
                    + torch.einsum(
                        "m,mbij->bij",
                        coefficients[control_index].to(dtype=values.dtype),
                        nonlinear_values,
                    )
                )
                groups.append(
                    PackedBlockPredictionGroup(
                        shape=core_group.shape,
                        indices=indices,
                        values=combined,
                    )
                )
            predictions.append(
                PackedBlockPrediction(
                    groups=groups,
                    n_blocks=core_prediction.n_blocks,
                    n_elements=core_prediction.n_elements,
                )
            )
        return PackedEquilibriumHamiltonianBundleEvaluation(
            excess_electron_number=charge,
            nonlinear_coefficients=coefficients,
            predictions=tuple(predictions),
        )


class SharedReferenceEquilibriumHamiltonian(nn.Module):
    r"""Low-rank charge readout on one exact Reference/Fusion trunk call.

    The wrapped neutral model remains the only geometry encoder.  One local
    tangent readout and ``nonlinear_modes`` operator readouts act on the same
    final refined O(3) edge carrier as its neutral head.  Scalar nonlinear
    amplitudes come from pooled invariant node features.  For every control,
    carrier addition happens before the fixed double-cover decoder, so only
    one AO decode is needed per requested Hamiltonian and covariance is exact.

    The legacy packed methods may add a selected physical view for sampled
    training.  The ``predict_complete_packed_*`` methods instead prove the
    local-to-source mapping, embed the learned operator under an explicit
    cutoff-exterior policy, and add the physical branch once on every retained
    complete-Aij block before optional Fourier assembly.
    """

    def __init__(
        self,
        geometry_model: DoubleCoverHamiltonianMPNN,
        control_knots: torch.Tensor,
        *,
        nonlinear_modes: int = 2,
        coefficient_hidden_dim: int = 64,
        thermodynamic_hidden_dim: int = 64,
        minimum_inverse_compressibility: float = 1.0e-6,
        periodic_hodge_charge_profile: bool = False,
        physical_charge_profile_hidden_dim: int = 64,
        local_response_cutoff_angstrom: float | None = None,
        local_response_cutoff_mode: str = "hard",
        local_response_cutoff_transition_fraction: float = 0.8,
        enforce_spinful_time_reversal: bool = False,
        thermodynamic_hamiltonian_closure: bool = False,
        reference_energy_baseline_ev: float = 0.0,
        reference_chemical_potential_baseline_ev: float = 0.0,
        raw_inverse_compressibility_baseline: torch.Tensor | None = None,
        reference_operator_overlap_baseline_ev: float = 0.0,
        reference_operator_residual_head: nn.Module | None = None,
        reference_operator_feature_enricher: nn.Module | None = None,
        reference_operator_residual_trainable: bool = True,
        charge_energy_residual_head: nn.Module | None = None,
        affine_charge_gauge_correction_head: nn.Module | None = None,
        reference_operator_onsite_sums: OnsiteNeighbourSums | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(geometry_model, DoubleCoverHamiltonianMPNN):
            raise TypeError("geometry_model must be DoubleCoverHamiltonianMPNN")
        neutral_readout = geometry_model.reference_direct_readout
        if (
            not geometry_model.ictd_fusion_reference_direct_head
            or not isinstance(neutral_readout, _ReferenceCarrierLinear)
        ):
            raise ValueError(
                "shared charge response requires the exact Reference direct head"
            )
        if int(geometry_model.operator_mp_layers) != 0:
            raise ValueError(
                "shared low-rank charge decoding requires operator_mp_layers=0 "
                "so the fixed double-cover AO decoder is linear in its direct carrier"
            )
        self.geometry_model = geometry_model
        self.enforce_spinful_time_reversal = bool(enforce_spinful_time_reversal)
        self.thermodynamic_hamiltonian_closure = bool(
            thermodynamic_hamiltonian_closure
        )
        baseline = float(reference_energy_baseline_ev)
        if not math.isfinite(baseline):
            raise ValueError("reference_energy_baseline_ev must be finite")
        # The fixed-composition least-squares zero is configuration metadata,
        # not a learned tensor.  Keeping it non-persistent preserves strict
        # loading of legacy state dicts while new checkpoint manifests record
        # the scalar explicitly.
        self.register_buffer(
            "reference_energy_baseline_ev",
            torch.tensor(baseline, dtype=torch.float64),
            persistent=False,
        )
        chemical_potential_baseline = float(
            reference_chemical_potential_baseline_ev
        )
        if not math.isfinite(chemical_potential_baseline):
            raise ValueError(
                "reference_chemical_potential_baseline_ev must be finite"
            )
        self.register_buffer(
            "reference_chemical_potential_baseline_ev",
            torch.tensor(chemical_potential_baseline, dtype=torch.float64),
            persistent=False,
        )
        inverse_baseline = (
            torch.zeros_like(torch.as_tensor(control_knots), dtype=torch.float64)
            if raw_inverse_compressibility_baseline is None
            else torch.as_tensor(
                raw_inverse_compressibility_baseline, dtype=torch.float64
            )
        )
        if inverse_baseline.shape != torch.as_tensor(control_knots).shape or not bool(
            torch.isfinite(inverse_baseline).all()
        ):
            raise ValueError(
                "raw_inverse_compressibility_baseline must be finite and "
                "match the control knots"
            )
        self.register_buffer(
            "raw_inverse_compressibility_baseline",
            inverse_baseline.detach().clone(),
            persistent=False,
        )
        operator_overlap_baseline = float(reference_operator_overlap_baseline_ev)
        if not math.isfinite(operator_overlap_baseline):
            raise ValueError("reference_operator_overlap_baseline_ev must be finite")
        if operator_overlap_baseline != 0.0 and not self.thermodynamic_hamiltonian_closure:
            raise ValueError(
                "a reference-operator overlap baseline requires thermodynamic "
                "Hamiltonian closure and its explicit overlap"
            )
        self.register_buffer(
            "reference_operator_overlap_baseline_ev",
            torch.tensor(operator_overlap_baseline, dtype=torch.float64),
            persistent=False,
        )
        if reference_operator_residual_head is not None and not isinstance(
            reference_operator_residual_head, nn.Module
        ):
            raise TypeError("reference_operator_residual_head must be an nn.Module")
        if reference_operator_feature_enricher is not None and (
            reference_operator_residual_head is None
            or not isinstance(reference_operator_feature_enricher, nn.Module)
        ):
            raise TypeError(
                "reference_operator_feature_enricher requires an operator "
                "residual head and must be an nn.Module"
            )
        if not isinstance(reference_operator_residual_trainable, bool):
            raise TypeError("reference_operator_residual_trainable must be bool")
        backbone = getattr(geometry_model, "backbone", None)
        for part in (reference_operator_residual_head, reference_operator_feature_enricher):
            shared = getattr(part, "shared_norm", None)
            if shared is not None and shared != (getattr(backbone, "equivariant_norm", None) == "shared"):
                raise ValueError(
                    f"{type(part).__name__} has shared_norm {shared}, the decoder's norm is "
                    f"{getattr(backbone, 'equivariant_norm', None)!r}"
                )
        self.reference_operator_residual_head = reference_operator_residual_head
        self.reference_operator_feature_enricher = (
            reference_operator_feature_enricher
        )
        self.reference_operator_residual_trainable = bool(
            reference_operator_residual_trainable
        )
        # The on-site carriers a strict self loop cannot hold (None: none is
        # missing, or the network is one of before this option). Registered
        # only if there is one, so older checkpoints load as they are.
        if reference_operator_onsite_sums is not None and not isinstance(
            reference_operator_onsite_sums, OnsiteNeighbourSums
        ):
            raise TypeError(
                "reference_operator_onsite_sums must be OnsiteNeighbourSums"
            )
        self.reference_operator_onsite_sums = reference_operator_onsite_sums
        if (
            self.reference_operator_residual_head is not None
            and not self.reference_operator_residual_trainable
        ):
            self.reference_operator_residual_head.requires_grad_(False)
            if self.reference_operator_feature_enricher is not None:
                self.reference_operator_feature_enricher.requires_grad_(False)
        if charge_energy_residual_head is not None and not isinstance(
            charge_energy_residual_head, nn.Module
        ):
            raise TypeError("charge_energy_residual_head must be an nn.Module")
        self.charge_energy_residual_head = charge_energy_residual_head
        if affine_charge_gauge_correction_head is not None and not isinstance(
            affine_charge_gauge_correction_head, nn.Module
        ):
            raise TypeError(
                "affine_charge_gauge_correction_head must be an nn.Module"
            )
        if (
            affine_charge_gauge_correction_head is not None
            and charge_energy_residual_head is None
        ):
            raise ValueError(
                "affine charge gauge correction requires a charge-energy "
                "residual head with the same atomic feature bank"
            )
        if affine_charge_gauge_correction_head is not None and (
            int(
                getattr(
                    affine_charge_gauge_correction_head,
                    "atomic_feature_dim",
                    -1,
                )
            )
            != int(getattr(charge_energy_residual_head, "atomic_feature_dim", -2))
            or not callable(
                getattr(charge_energy_residual_head, "atomic_features_tensor", None)
            )
            or not callable(
                getattr(
                    charge_energy_residual_head,
                    "forward_atomic_features_tensor",
                    None,
                )
            )
            or not callable(
                getattr(
                    affine_charge_gauge_correction_head,
                    "forward_atomic_features_tensor",
                    None,
                )
            )
        ):
            raise ValueError(
                "affine gauge and charge-energy residual must share one "
                "deployable atomic feature bank"
            )
        self.affine_charge_gauge_correction_head = (
            affine_charge_gauge_correction_head
        )
        self.bundle = LowRankEquilibriumHamiltonianBundle(
            control_knots, nonlinear_modes=int(nonlinear_modes)
        )
        self.coefficient_head = InvariantSplineCoefficientHead(
            geometry_model.head_hidden_dim,
            control_knots,
            nonlinear_modes=int(nonlinear_modes),
            hidden_dim=int(coefficient_hidden_dim),
        )
        self.charge_functional = MonotoneChargeSplineFunctional(
            torch.as_tensor(control_knots),
            minimum_inverse_compressibility=float(
                minimum_inverse_compressibility
            ),
            energy_unit="eV",
        )
        self.charge_thermodynamic_head = InvariantChargeThermodynamicHead(
            geometry_model.head_hidden_dim,
            self.bundle.control_basis.num_knots,
            hidden_dim=int(thermodynamic_hidden_dim),
        )
        self.physical_charge_profile_head = (
            InvariantAtomicChargeProfileHead(
                geometry_model.head_hidden_dim,
                hidden_dim=int(physical_charge_profile_hidden_dim),
                num_profiles=2,
            )
            if bool(periodic_hodge_charge_profile)
            else None
        )
        self.local_response_cutoff_angstrom = (
            None
            if local_response_cutoff_angstrom is None
            else float(local_response_cutoff_angstrom)
        )
        if self.local_response_cutoff_angstrom is not None and (
            not math.isfinite(self.local_response_cutoff_angstrom)
            or self.local_response_cutoff_angstrom <= 0.0
        ):
            raise ValueError(
                "local_response_cutoff_angstrom must be finite and positive"
            )
        self.local_response_cutoff_mode = str(local_response_cutoff_mode)
        if self.local_response_cutoff_mode not in {"hard", "quintic"}:
            raise ValueError("local_response_cutoff_mode must be hard or quintic")
        self.local_response_cutoff_transition_fraction = float(
            local_response_cutoff_transition_fraction
        )
        if not 0.0 < self.local_response_cutoff_transition_fraction < 1.0:
            raise ValueError(
                "local_response_cutoff_transition_fraction must lie in (0,1)"
            )

        def response_readout() -> _ReferenceCarrierLinear:
            readout = _ReferenceCarrierLinear(
                neutral_readout.in_widths,
                neutral_readout.out_widths,
                bias_0e=True,
            )
            for linear in readout.linears.values():
                nn.init.zeros_(linear.weight)
                if linear.bias is not None:
                    nn.init.zeros_(linear.bias)
            return readout

        self.local_linear_readout = response_readout()
        self.nonlinear_readouts = nn.ModuleList(
            [response_readout() for _ in range(self.bundle.nonlinear_modes)]
        )

    def _charge_energy_residual_values(
        self,
        node_features: torch.Tensor,
        nonscalar_carriers: tuple[torch.Tensor, ...],
        positions: torch.Tensor,
        cell: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Evaluate the joint residual and its post-functional affine gauge.

        The final two scalars are ``delta0`` and ``delta1`` in physical eV
        units.  ``delta1`` is deliberately not added to the pre-softplus raw
        inverse knots: it is an additive physical inverse-compressibility
        correction and must remain exact after the monotone transform.
        """

        joint = self.charge_energy_residual_head
        zero = node_features.new_zeros(())
        if joint is None:
            if self.affine_charge_gauge_correction_head is not None:
                raise ValueError(
                    "affine charge gauge correction requires a charge-energy "
                    "residual head"
                )
            return (
                zero,
                zero,
                node_features.new_zeros(self.bundle.control_basis.num_knots),
                None,
                zero,
                zero,
            )

        gauge = self.affine_charge_gauge_correction_head
        atomic_features_tensor = getattr(joint, "atomic_features_tensor", None)
        forward_atomic_features_tensor = getattr(
            joint, "forward_atomic_features_tensor", None
        )
        if gauge is not None:
            gauge_forward = getattr(gauge, "forward_atomic_features_tensor", None)
            if not callable(atomic_features_tensor) or not callable(
                forward_atomic_features_tensor
            ) or not callable(gauge_forward):
                raise TypeError(
                    "affine charge gauge correction requires a joint residual "
                    "with atomic_features_tensor/forward_atomic_features_tensor "
                    "and a gauge head with forward_atomic_features_tensor"
                )
            atomic_features = atomic_features_tensor(
                node_features,
                nonscalar_carriers,
                positions,
                cell,
            )
            energy_delta, mu_delta, inverse_delta, gate_coefficients = (
                forward_atomic_features_tensor(atomic_features)
            )
            delta0, delta1 = gauge_forward(atomic_features)
            if gate_coefficients.shape != (2,):
                raise RuntimeError(
                    "affine gauge correction requires two gate coefficients"
                )
            gauge_coefficients = torch.stack(
                (
                    delta0.to(
                        device=gate_coefficients.device,
                        dtype=gate_coefficients.dtype,
                    ),
                    delta1.to(
                        device=gate_coefficients.device,
                        dtype=gate_coefficients.dtype,
                    ),
                )
            )
            gate_coefficients = gate_coefficients - gauge_coefficients
            mu_delta = mu_delta + delta0.to(
                device=mu_delta.device, dtype=mu_delta.dtype
            )
        else:
            forward_tensor = getattr(joint, "forward_tensor", None)
            if not callable(forward_tensor):
                raise TypeError(
                    "joint charge-energy residual must implement forward_tensor"
                )
            energy_delta, mu_delta, inverse_delta, gate_coefficients = (
                forward_tensor(
                    node_features,
                    nonscalar_carriers,
                    positions,
                    cell,
                )
            )
            delta0, delta1 = zero, zero
        return (
            energy_delta,
            mu_delta,
            inverse_delta,
            gate_coefficients,
            delta0,
            delta1,
        )

    def _thermodynamic_head_values_with_observer(
        self,
        node_features: torch.Tensor,
        *,
        sample: dict[str, Any] | None = None,
        features: dict[str, Any] | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
    ]:
        residual, reference_mu, raw_inverse = (
            self.charge_thermodynamic_head(node_features)
        )
        baseline = self.reference_energy_baseline_ev.to(
            device=residual.device,
        )
        reference_free_energy = residual.to(dtype=baseline.dtype) + baseline
        mu_baseline = self.reference_chemical_potential_baseline_ev.to(
            device=reference_mu.device, dtype=reference_mu.dtype
        )
        inverse_baseline = self.raw_inverse_compressibility_baseline.to(
            device=raw_inverse.device, dtype=raw_inverse.dtype
        )
        reference_mu = reference_mu + mu_baseline
        raw_inverse = raw_inverse + inverse_baseline
        joint = self.charge_energy_residual_head
        gate_coefficients: torch.Tensor | None = None
        delta0 = node_features.new_zeros(())
        delta1 = node_features.new_zeros(())
        if joint is not None:
            if sample is None or features is None:
                raise ValueError(
                    "joint charge-energy residual requires sample and backbone features"
                )
            carrier_map = features.get("node_equiv_o3_reference")
            if not isinstance(carrier_map, dict):
                raise RuntimeError(
                    "joint charge-energy residual requires final Reference node carriers"
                )
            layout = self.geometry_model.geometry_node_nonscalar_carrier_layout()
            carriers = tuple(
                carrier_map[(l_value, parity)]
                for l_value, parity, _width in layout
            )
            (
                energy_delta,
                mu_delta,
                inverse_delta,
                gate_coefficients,
                delta0,
                delta1,
            ) = self._charge_energy_residual_values(
                node_features,
                carriers,
                torch.as_tensor(sample["pos"]),
                torch.as_tensor(sample["cell"]),
            )
            if inverse_delta.shape != raw_inverse.shape:
                raise RuntimeError(
                    "joint charge-energy inverse-knot width differs from the functional"
                )
            reference_free_energy = reference_free_energy + energy_delta.to(
                device=reference_free_energy.device,
                dtype=reference_free_energy.dtype,
            )
            reference_mu = reference_mu + mu_delta.to(
                device=reference_mu.device, dtype=reference_mu.dtype
            )
            raw_inverse = raw_inverse + inverse_delta.to(
                device=raw_inverse.device, dtype=raw_inverse.dtype
            )
        elif self.affine_charge_gauge_correction_head is not None:
            raise ValueError(
                "affine charge gauge correction requires a charge-energy "
                "residual head"
            )
        return (
            reference_free_energy,
            reference_mu,
            raw_inverse,
            delta0,
            delta1,
            gate_coefficients,
        )

    def _add_reference_operator_residual(
        self,
        raw_edge: dict[tuple[int, int], torch.Tensor],
        neutral_edge: dict[tuple[int, int], torch.Tensor],
        features: dict[str, Any],
    ) -> dict[tuple[int, int], torch.Tensor]:
        """Fuse an inherited physical Anchor correction before AO decoding.

        The optional head consumes the same final Reference/Fusion carrier as
        the neutral decoder.  Its output is already in physical carrier units,
        so the neutral affine must not be applied a second time.  This keeps
        a trained ``private decoder + Anchor`` initializer intact while
        retaining exactly one geometry-network forward.
        """

        head = self.reference_operator_residual_head
        if head is None:
            return self._with_onsite_sums(neutral_edge, features)
        enriched = (
            raw_edge
            if self.reference_operator_feature_enricher is None
            else self.reference_operator_feature_enricher(raw_edge)
        )
        prepare = getattr(head, "prepare_features", None)
        forward_prepared = getattr(head, "forward_prepared", None)
        if not callable(prepare) or not callable(forward_prepared):
            raise TypeError(
                "reference operator residual head must implement "
                "prepare_features and forward_prepared"
            )
        correction = forward_prepared(prepare(enriched))
        if set(correction) != set(neutral_edge):
            raise RuntimeError(
                "reference operator residual changed the O(3) carrier layout"
            )
        if self.geometry_model.ictd_fusion_smooth_cutoff:
            envelope = features.get("edge_cutoff_envelope")
            if envelope is None:
                raise RuntimeError(
                    "reference operator residual requires the backbone cutoff envelope"
                )
            envelope = envelope.reshape(-1, 1, 1)
            correction = {
                carrier: value
                * envelope.to(device=value.device, dtype=value.dtype)
                for carrier, value in correction.items()
            }
        result: dict[tuple[int, int], torch.Tensor] = {}
        for carrier, base in neutral_edge.items():
            residual = correction[carrier]
            if residual.shape != base.shape or residual.dtype != base.dtype:
                raise RuntimeError(
                    "reference operator residual carrier shape or dtype changed"
                )
            result[carrier] = base + residual
        return self._with_onsite_sums(result, features)

    def _with_onsite_sums(
        self,
        edge: dict[tuple[int, int], torch.Tensor],
        features: dict[str, Any],
    ) -> dict[tuple[int, int], torch.Tensor]:
        """The carriers a strict self loop cannot hold, there from sums over the
        neighbours instead of the residual head, in physical carrier units."""
        sums = self.reference_operator_onsite_sums
        return edge if sums is None else sums(edge, features)

    @property
    def large_operator_response_heads(self) -> int:
        return 1 + self.bundle.nonlinear_modes

    def curvature_penalty(
        self, raw_nonlinear_knot_values: torch.Tensor
    ) -> torch.Tensor:
        return self.bundle.curvature_penalty(raw_nonlinear_knot_values)

    def _calibrate_response_edge(
        self,
        sample: dict[str, Any],
        features: dict[str, Any],
        direct: dict[tuple[int, int], torch.Tensor],
    ) -> dict[tuple[int, int], torch.Tensor]:
        """Apply neutral target scales but never neutral target shifts."""
        model = self.geometry_model
        calibrated = direct
        if (
            model._reference_direct_edge_affine_enabled
            and model.shift_scale is not None
            and model.shift_scale.known_buckets()
            and model._coeff_stats_collector is None
        ):
            sample_block = next(iter(direct.values()))
            banks = model._reference_direct_affine_banks(
                sample,
                device=sample_block.device,
                dtype=sample_block.dtype,
            )
            src = features["edge_src"]
            dst = features["edge_dst"]
            edge_shifts = features["edge_shifts"]
            species = features["compact_species"]
            onsite = src.eq(dst) & edge_shifts.eq(0).all(dim=-1)
            species_row = species.index_select(0, src).to(dtype=torch.long)
            species_col = species.index_select(0, dst).to(dtype=torch.long)
            num_species = int(model.shift_scale.num_species)
            bank_row = (
                onsite.to(dtype=torch.long) * (num_species * num_species)
                + species_row * num_species
                + species_col
            )
            calibrated = {}
            for carrier, block in direct.items():
                scale_bank, _shift_bank = banks[carrier]
                flat_scale = scale_bank.reshape(
                    2 * num_species * num_species, -1
                )
                if int(flat_scale.shape[1]) != int(block.shape[1]):
                    raise RuntimeError(
                        "response direct scale width does not match carrier"
                    )
                scale_edge = flat_scale.index_select(0, bank_row).unsqueeze(-1)
                calibrated[carrier] = _IdentityBackwardAffine.apply(
                    block, scale_edge, torch.zeros_like(scale_edge)
                )
        if model.ictd_fusion_smooth_cutoff:
            envelope = features.get("edge_cutoff_envelope")
            if envelope is None:
                raise RuntimeError(
                    "smooth local response requires the edge cutoff envelope"
                )
            envelope = envelope.reshape(-1, 1, 1)
            calibrated = {
                carrier: block
                * envelope.to(device=block.device, dtype=block.dtype)
                for carrier, block in calibrated.items()
            }
        if self.local_response_cutoff_angstrom is not None:
            distance = features.get("edge_dist")
            if distance is None:
                raise RuntimeError(
                    "local response cutoff requires backbone edge distances"
                )
            distance = distance.reshape(-1)
            cutoff = self.local_response_cutoff_angstrom
            if self.local_response_cutoff_mode == "hard":
                local_envelope = distance.le(cutoff).to(dtype=distance.dtype)
            else:
                inner = (
                    self.local_response_cutoff_transition_fraction * cutoff
                )
                coordinate = ((distance - inner) / (cutoff - inner)).clamp(
                    0.0,
                    1.0,
                )
                local_envelope = 1.0 - (
                    10.0 * coordinate.pow(3)
                    - 15.0 * coordinate.pow(4)
                    + 6.0 * coordinate.pow(5)
                )
            local_envelope = local_envelope.reshape(-1, 1, 1)
            calibrated = {
                carrier: block
                * local_envelope.to(device=block.device, dtype=block.dtype)
                for carrier, block in calibrated.items()
            }
        return calibrated

    @staticmethod
    def _combine_direct_edges(
        neutral: dict[tuple[int, int], torch.Tensor],
        local_linear: dict[tuple[int, int], torch.Tensor],
        nonlinear: tuple[dict[tuple[int, int], torch.Tensor], ...],
        charge: torch.Tensor,
        nonlinear_coefficients: torch.Tensor,
    ) -> dict[tuple[int, int], torch.Tensor]:
        if set(local_linear) != set(neutral) or any(
            set(mode) != set(neutral) for mode in nonlinear
        ):
            raise RuntimeError("charge response readouts changed O(3) carriers")
        combined: dict[tuple[int, int], torch.Tensor] = {}
        for carrier, base in neutral.items():
            value = base + charge.to(
                device=base.device, dtype=base.dtype
            ) * local_linear[carrier]
            for coefficient, mode in zip(nonlinear_coefficients, nonlinear):
                value = value + coefficient.to(
                    device=base.device, dtype=base.dtype
                ) * mode[carrier]
            combined[carrier] = value
        return combined

    @staticmethod
    def _add_physical_linear_operator(
        prediction: PackedBlockPrediction,
        physical: PackedBlockTarget,
        charge: torch.Tensor,
    ) -> PackedBlockPrediction:
        if (
            prediction.n_blocks != physical.n_blocks
            or prediction.n_elements != physical.n_elements
        ):
            raise ValueError(
                "predicted and physical packed supports must match"
            )
        physical_groups = {group.indices: group for group in physical.groups}
        if len(physical_groups) != len(physical.groups) or set(
            physical_groups
        ) != {group.indices for group in prediction.groups}:
            raise ValueError(
                "predicted and physical packed group layouts must match"
            )
        groups: list[PackedBlockPredictionGroup] = []
        for group in prediction.groups:
            values = group.values
            operator = physical_groups[group.indices].target_to(
                device=values.device, dtype=values.dtype
            )
            if operator.shape != values.shape:
                raise ValueError("physical packed group shape does not match")
            groups.append(
                PackedBlockPredictionGroup(
                    shape=group.shape,
                    indices=group.indices,
                    values=(
                        values
                        + charge.to(
                            device=values.device, dtype=values.real.dtype
                        ).to(dtype=values.dtype)
                        * operator
                    ),
                )
            )
        return PackedBlockPrediction(
            groups=groups,
            n_blocks=prediction.n_blocks,
            n_elements=prediction.n_elements,
        )

    @classmethod
    def _shift_control_sweep_by_overlap(
        cls,
        bundle: SharedReferenceControlSweepPrediction,
        overlap: PackedBlockTarget,
        shifts_ev: torch.Tensor,
    ) -> SharedReferenceControlSweepPrediction:
        """Add one declared scalar ``c S`` to each control analytically."""

        shifts = torch.as_tensor(
            shifts_ev,
            device=bundle.excess_electron_number.device,
            dtype=bundle.excess_electron_number.dtype,
        ).reshape(-1)
        if shifts.shape != bundle.excess_electron_number.shape:
            raise ValueError(
                "thermodynamic overlap shifts must match the control batch"
            )
        predictions = tuple(
            cls._add_physical_linear_operator(prediction, overlap, shift)
            for prediction, shift in zip(bundle.predictions, shifts)
        )
        return SharedReferenceControlSweepPrediction(
            excess_electron_number=bundle.excess_electron_number,
            raw_nonlinear_knot_values=bundle.raw_nonlinear_knot_values,
            nonlinear_coefficients=bundle.nonlinear_coefficients,
            predictions=predictions,
            large_operator_response_heads=bundle.large_operator_response_heads,
            operator_decode_calls=bundle.operator_decode_calls,
            operator_decode_mode=bundle.operator_decode_mode,
            physical_response=bundle.physical_response,
        )

    @classmethod
    def _shift_complete_control_sweep_by_overlap(
        cls,
        bundle: SharedReferenceCompleteControlSweepPrediction,
        shifts_ev: torch.Tensor,
    ) -> SharedReferenceCompleteControlSweepPrediction:
        """Complete-support analogue of the thermodynamic ``c S`` shift."""

        shifts = torch.as_tensor(
            shifts_ev,
            device=bundle.excess_electron_number.device,
            dtype=bundle.excess_electron_number.dtype,
        ).reshape(-1)
        if shifts.shape != bundle.excess_electron_number.shape:
            raise ValueError(
                "thermodynamic overlap shifts must match the control batch"
            )
        predictions = tuple(
            cls._add_physical_linear_operator(
                prediction,
                bundle.complete_overlap_operator,
                shift,
            )
            for prediction, shift in zip(bundle.predictions, shifts)
        )
        return SharedReferenceCompleteControlSweepPrediction(
            learned_local_bundle=bundle.learned_local_bundle,
            predictions=predictions,
            complete_overlap_operator=bundle.complete_overlap_operator,
            local_to_complete_indices=bundle.local_to_complete_indices,
            outside_local_policy=bundle.outside_local_policy,
            physical_response=bundle.physical_response,
            hamiltonian_semantics=bundle.hamiltonian_semantics,
            electronic_scf_iterations=bundle.electronic_scf_iterations,
            density_hamiltonian_feedback_iterations=(
                bundle.density_hamiltonian_feedback_iterations
            ),
            analytic_physical_tail_complete_support=(
                bundle.analytic_physical_tail_complete_support
            ),
        )

    @staticmethod
    def _add_physical_branch_operator(
        prediction: PackedBlockPrediction,
        negative: PackedBlockTarget,
        positive: PackedBlockTarget,
        charge: torch.Tensor,
    ) -> PackedBlockPrediction:
        """Add ``q B_-`` or ``q B_+`` without a device synchronization."""

        if any(
            prediction.n_blocks != operator.n_blocks
            or prediction.n_elements != operator.n_elements
            for operator in (negative, positive)
        ):
            raise ValueError(
                "predicted and physical branch packed supports must match"
            )
        negative_groups = {group.indices: group for group in negative.groups}
        positive_groups = {group.indices: group for group in positive.groups}
        prediction_layout = {group.indices for group in prediction.groups}
        if (
            len(negative_groups) != len(negative.groups)
            or len(positive_groups) != len(positive.groups)
            or set(negative_groups) != prediction_layout
            or set(positive_groups) != prediction_layout
        ):
            raise ValueError(
                "predicted and physical branch packed group layouts must match"
            )
        groups: list[PackedBlockPredictionGroup] = []
        for group in prediction.groups:
            values = group.values
            negative_operator = negative_groups[group.indices].target_to(
                device=values.device, dtype=values.dtype
            )
            positive_operator = positive_groups[group.indices].target_to(
                device=values.device, dtype=values.dtype
            )
            if (
                negative_operator.shape != values.shape
                or positive_operator.shape != values.shape
            ):
                raise ValueError("physical branch packed group shape does not match")
            real_charge = charge.to(device=values.device, dtype=values.real.dtype)
            operator = torch.where(
                real_charge < 0.0,
                negative_operator,
                positive_operator,
            )
            groups.append(
                PackedBlockPredictionGroup(
                    shape=group.shape,
                    indices=group.indices,
                    values=values + real_charge.to(dtype=values.dtype) * operator,
                )
            )
        return PackedBlockPrediction(
            groups=groups,
            n_blocks=prediction.n_blocks,
            n_elements=prediction.n_elements,
        )

    @staticmethod
    def _linear_combine_packed_predictions(
        neutral: PackedBlockPrediction,
        response_basis: tuple[PackedBlockPrediction, ...],
        coefficients: torch.Tensor,
    ) -> PackedBlockPrediction:
        """Combine already decoded covariant basis operators exactly once."""

        if coefficients.shape != (len(response_basis),):
            raise ValueError("response coefficients do not align with decoded bases")
        for response in response_basis:
            if (
                response.n_blocks != neutral.n_blocks
                or response.n_elements != neutral.n_elements
            ):
                raise ValueError("decoded response basis changed packed support")
        response_groups = tuple(
            {group.indices: group for group in response.groups}
            for response in response_basis
        )
        neutral_layout = {group.indices for group in neutral.groups}
        if any(
            len(groups) != len(response_basis[index].groups)
            or set(groups) != neutral_layout
            for index, groups in enumerate(response_groups)
        ):
            raise ValueError("decoded response basis changed packed group layout")
        groups: list[PackedBlockPredictionGroup] = []
        for neutral_group in neutral.groups:
            values = neutral_group.values
            combined = values
            for coefficient, basis_groups in zip(coefficients, response_groups):
                basis = basis_groups[neutral_group.indices].values
                if basis.shape != values.shape:
                    raise ValueError("decoded response basis changed block shape")
                combined = combined + coefficient.to(
                    device=values.device,
                    dtype=values.real.dtype,
                ).to(dtype=values.dtype) * basis
            groups.append(
                PackedBlockPredictionGroup(
                    shape=neutral_group.shape,
                    indices=neutral_group.indices,
                    values=combined,
                )
            )
        return PackedBlockPrediction(
            groups=groups,
            n_blocks=neutral.n_blocks,
            n_elements=neutral.n_elements,
        )

    def _decode_direct_edge_basis(
        self,
        sample: dict[str, Any],
        features: dict[str, Any],
        direct_edge: dict[tuple[int, int], torch.Tensor],
        *,
        target_kind: str,
        baseline_kind: str | None,
        shift_mode: str | None,
        block_pairs: list[dict[str, Any]] | None,
        block_pair_indices: list[int] | torch.Tensor | None,
        compiled_table: Any | None,
    ) -> PackedBlockPrediction:
        conditioned = dict(features)
        conditioned["edge_equiv_o3_direct"] = direct_edge
        if features.get("pair_equiv_o3_wide") is not None:
            conditioned["pair_equiv_o3_wide"] = (
                self.geometry_model._build_pair_equiv_o3_wide(
                    sample,
                    conditioned,
                )
            )
        return self.geometry_model.predict_packed_block_values_sample(
            sample,
            target_kind=target_kind,
            baseline_kind=baseline_kind,
            shift_mode=shift_mode,
            features=conditioned,
            block_pairs=block_pairs,
            block_pair_indices=block_pair_indices,
            compiled_table=compiled_table,
        )

    def _backbone_features(
        self,
        sample: dict[str, Any],
        *,
        block_pairs: list[dict[str, Any]] | None = None,
        block_pair_indices: list[int] | torch.Tensor | None = None,
        compiled_table: Any | None = None,
    ) -> dict[str, Any]:
        model = self.geometry_model
        parameter = next(model.parameters())
        return model._backbone_features(
            sample,
            parameter.device,
            parameter.dtype,
            block_pairs=block_pairs,
            block_pair_indices=block_pair_indices,
            compiled_table=compiled_table,
        )

    def _physical_response_from_features(
        self,
        sample: dict[str, Any],
        features: dict[str, Any],
        physical_response_context: PackedPeriodicHodgeResponseContext | None,
        block_pair_indices: list[int] | torch.Tensor | None,
        physical_block_pair_indices: list[int] | torch.Tensor | None = None,
    ) -> PackedPeriodicHodgeBranchResponseEvaluation | None:
        if physical_response_context is None:
            return None
        if self.physical_charge_profile_head is None:
            raise ValueError(
                "periodic Hodge response requires an enabled charge-profile head"
            )
        prior = sample.get("ionic_valence_charges")
        physical_profile = self.physical_charge_profile_head(
            features["node_attr"],
            prior_weights=(None if prior is None else torch.as_tensor(prior)),
        )
        return physical_response_context.evaluate_branches(
            physical_profile,
            block_pair_indices=(
                None
                if (
                    physical_block_pair_indices is None
                    and block_pair_indices is None
                )
                else [
                    int(index)
                    for index in (
                        block_pair_indices
                        if physical_block_pair_indices is None
                        else physical_block_pair_indices
                    )
                ]
            ),
        )

    def _predict_packed_from_features(
        self,
        sample: dict[str, Any],
        features: dict[str, Any],
        excess_electron_number: torch.Tensor,
        *,
        physical_linear_operator: PackedBlockTarget | None,
        physical_response_context: PackedPeriodicHodgeResponseContext | None,
        target_kind: str,
        baseline_kind: str | None,
        shift_mode: str | None,
        block_pairs: list[dict[str, Any]] | None,
        block_pair_indices: list[int] | torch.Tensor | None,
        physical_block_pair_indices: list[int] | torch.Tensor | None = None,
        compiled_table: Any | None = None,
        precomputed_physical_response: (
            PackedPeriodicHodgeResponseEvaluation
            | PackedPeriodicHodgeBranchResponseEvaluation
            | None
        ) = None,
    ) -> SharedReferenceControlSweepPrediction:
        raw_edge = features.get("edge_equiv_o3_reference_refined")
        neutral_edge = features.get("edge_equiv_o3_direct")
        if not raw_edge or not neutral_edge:
            raise RuntimeError(
                "shared charge response lost the final Reference carrier"
            )
        neutral_edge = self._add_reference_operator_residual(
            raw_edge, neutral_edge, features
        )
        raw_knots = self.coefficient_head(features["node_attr"])
        charge = torch.as_tensor(
            excess_electron_number,
            device=features["node_attr"].device,
            dtype=features["node_attr"].dtype,
        ).reshape(-1)
        if charge.numel() < 1 or bool((~torch.isfinite(charge)).any().detach().cpu()):
            raise ValueError("excess_electron_number must be a nonempty finite vector")
        coefficients = self.bundle.nonlinear_coefficients(raw_knots, charge)
        local_linear_edge = self._calibrate_response_edge(
            sample, features, self.local_linear_readout(raw_edge)
        )
        nonlinear_edges = tuple(
            self._calibrate_response_edge(sample, features, readout(raw_edge))
            for readout in self.nonlinear_readouts
        )
        if (
            physical_linear_operator is not None
            and (
                physical_response_context is not None
                or precomputed_physical_response is not None
            )
        ):
            raise ValueError(
                "external and periodic-Hodge physical operators are mutually exclusive"
            )
        if (
            precomputed_physical_response is not None
            and physical_response_context is None
        ):
            raise ValueError(
                "a precomputed physical response requires its declared context"
            )
        physical_response = precomputed_physical_response
        if physical_response is None:
            physical_response = self._physical_response_from_features(
                sample,
                features,
                physical_response_context,
                block_pair_indices,
                physical_block_pair_indices,
            )
        if isinstance(physical_response, PackedPeriodicHodgeResponseEvaluation):
            physical_linear_operator = physical_response.operator

        decoded_basis_count = 2 + len(nonlinear_edges)
        reuse_decoded_basis = int(charge.numel()) > decoded_basis_count
        predictions: list[PackedBlockPrediction] = []
        if reuse_decoded_basis:
            neutral_prediction = self._decode_direct_edge_basis(
                sample,
                features,
                neutral_edge,
                target_kind=target_kind,
                baseline_kind=baseline_kind,
                shift_mode=shift_mode,
                block_pairs=block_pairs,
                block_pair_indices=block_pair_indices,
                compiled_table=compiled_table,
            )
            response_predictions = tuple(
                self._decode_direct_edge_basis(
                    sample,
                    features,
                    response_edge,
                    target_kind=target_kind,
                    baseline_kind="none",
                    shift_mode="none",
                    block_pairs=block_pairs,
                    block_pair_indices=block_pair_indices,
                    compiled_table=compiled_table,
                )
                for response_edge in (local_linear_edge, *nonlinear_edges)
            )
            for control_index, control in enumerate(charge):
                response_coefficients = torch.cat(
                    (
                        control.reshape(1),
                        coefficients[control_index].reshape(-1),
                    )
                )
                predictions.append(
                    self._linear_combine_packed_predictions(
                        neutral_prediction,
                        response_predictions,
                        response_coefficients,
                    )
                )
            operator_decode_calls = decoded_basis_count
            operator_decode_mode = "linear_basis_reuse"
        else:
            for control_index, control in enumerate(charge):
                direct_edge = self._combine_direct_edges(
                    neutral_edge,
                    local_linear_edge,
                    nonlinear_edges,
                    control,
                    coefficients[control_index],
                )
                predictions.append(
                    self._decode_direct_edge_basis(
                        sample,
                        features,
                        direct_edge,
                        target_kind=target_kind,
                        baseline_kind=baseline_kind,
                        shift_mode=shift_mode,
                        block_pairs=block_pairs,
                        block_pair_indices=block_pair_indices,
                        compiled_table=compiled_table,
                    )
                )
            operator_decode_calls = int(charge.numel())
            operator_decode_mode = "per_control"

        if isinstance(
            physical_response, PackedPeriodicHodgeBranchResponseEvaluation
        ):
            predictions = [
                self._add_physical_branch_operator(
                    prediction,
                    physical_response.negative.operator,
                    physical_response.positive.operator,
                    control,
                )
                for prediction, control in zip(predictions, charge)
            ]
        elif physical_linear_operator is not None:
            predictions = [
                self._add_physical_linear_operator(
                    prediction,
                    physical_linear_operator,
                    control,
                )
                for prediction, control in zip(predictions, charge)
            ]
        if self.enforce_spinful_time_reversal:
            if str(sample.get("spin_layout", "")).strip().lower() != (
                "block_up_then_down"
            ):
                raise ValueError(
                    "spinful time-reversal projection requires "
                    "sample spin_layout=block_up_then_down"
                )
            predictions = [
                project_packed_prediction_spinful_time_reversal(prediction)
                for prediction in predictions
            ]
        return SharedReferenceControlSweepPrediction(
            excess_electron_number=charge,
            raw_nonlinear_knot_values=raw_knots,
            nonlinear_coefficients=coefficients,
            predictions=tuple(predictions),
            large_operator_response_heads=self.large_operator_response_heads,
            operator_decode_calls=operator_decode_calls,
            operator_decode_mode=operator_decode_mode,
            physical_response=physical_response,
        )

    def _predict_complete_packed_from_features(
        self,
        sample: dict[str, Any],
        features: dict[str, Any],
        excess_electron_number: torch.Tensor,
        *,
        physical_response_context: PackedPeriodicHodgeResponseContext,
        local_to_complete_indices: list[int] | tuple[int, ...] | torch.Tensor,
        outside_local_policy: str,
        complete_baseline_operator: (
            PackedBlockTarget | PackedBlockPrediction | None
        ),
        target_kind: str,
        baseline_kind: str | None,
        shift_mode: str | None,
        block_pairs: list[dict[str, Any]] | None,
        block_pair_indices: list[int] | torch.Tensor | None,
        compiled_table: Any,
        precomputed_physical_response: (
            PackedPeriodicHodgeBranchResponseEvaluation | None
        ) = None,
    ) -> SharedReferenceCompleteControlSweepPrediction:
        """Decode locally, embed explicitly, then add one complete Hodge tail."""

        if not isinstance(
            physical_response_context, PackedPeriodicHodgeResponseContext
        ):
            raise TypeError(
                "complete packed prediction requires PackedPeriodicHodgeResponseContext"
            )
        mapping = physical_response_context.validate_local_to_complete_mapping(
            compiled_table,
            local_to_complete_indices,
            block_pair_indices=block_pair_indices,
        )
        physical_response = precomputed_physical_response
        if physical_response is None:
            physical_response = self._physical_response_from_features(
                sample,
                features,
                physical_response_context,
                block_pair_indices=None,
                physical_block_pair_indices=None,
            )
        if not isinstance(
            physical_response, PackedPeriodicHodgeBranchResponseEvaluation
        ):
            raise RuntimeError(
                "complete packed prediction requires full electron/hole Hodge branches"
            )
        complete_layout = physical_response_context.overlap_cache.full_packed
        if any(
            operator.n_blocks != complete_layout.n_blocks
            or operator.n_elements != complete_layout.n_elements
            for operator in (
                physical_response.negative.operator,
                physical_response.positive.operator,
            )
        ):
            raise RuntimeError(
                "physical response did not retain the complete overlap support"
            )

        learned_local = self._predict_packed_from_features(
            sample,
            features,
            excess_electron_number,
            physical_linear_operator=None,
            physical_response_context=None,
            target_kind=target_kind,
            baseline_kind=baseline_kind,
            shift_mode=shift_mode,
            block_pairs=block_pairs,
            block_pair_indices=block_pair_indices,
            physical_block_pair_indices=None,
            compiled_table=compiled_table,
        )
        if any(
            prediction.n_blocks != len(mapping)
            for prediction in learned_local.predictions
        ):
            raise RuntimeError(
                "decoded local Hamiltonian support does not match its complete mapping"
            )
        complete_predictions = tuple(
            self._add_physical_branch_operator(
                embed_packed_prediction_on_complete_support(
                    local_prediction,
                    complete_layout,
                    mapping,
                    outside_local_policy=outside_local_policy,
                    complete_baseline=complete_baseline_operator,
                ),
                physical_response.negative.operator,
                physical_response.positive.operator,
                charge,
            )
            for local_prediction, charge in zip(
                learned_local.predictions,
                learned_local.excess_electron_number,
            )
        )
        if self.enforce_spinful_time_reversal:
            complete_predictions = tuple(
                project_packed_prediction_spinful_time_reversal(prediction)
                for prediction in complete_predictions
            )
        return SharedReferenceCompleteControlSweepPrediction(
            learned_local_bundle=learned_local,
            predictions=complete_predictions,
            complete_overlap_operator=complete_layout,
            local_to_complete_indices=mapping,
            outside_local_policy=str(outside_local_policy).strip().lower(),
            physical_response=physical_response,
        )

    def predict_packed_control_sweep_sample(
        self,
        sample: dict[str, Any],
        excess_electron_number: torch.Tensor,
        *,
        physical_linear_operator: PackedBlockTarget | None = None,
        physical_response_context: PackedPeriodicHodgeResponseContext | None = None,
        target_kind: str = "fock",
        baseline_kind: str | None = "auto",
        shift_mode: str | None = "auto",
        block_pairs: list[dict[str, Any]] | None = None,
        block_pair_indices: list[int] | torch.Tensor | None = None,
        physical_block_pair_indices: list[int] | torch.Tensor | None = None,
        compiled_table: Any | None = None,
    ) -> SharedReferenceControlSweepPrediction:
        features = self._backbone_features(
            sample,
            block_pairs=block_pairs,
            block_pair_indices=block_pair_indices,
            compiled_table=compiled_table,
        )
        return self._predict_packed_from_features(
            sample,
            features,
            excess_electron_number,
            physical_linear_operator=physical_linear_operator,
            physical_response_context=physical_response_context,
            target_kind=target_kind,
            baseline_kind=baseline_kind,
            shift_mode=shift_mode,
            block_pairs=block_pairs,
            block_pair_indices=block_pair_indices,
            physical_block_pair_indices=physical_block_pair_indices,
            compiled_table=compiled_table,
        )

    @staticmethod
    def _neutral_electron_number(
        sample: dict[str, Any],
        explicit_value: float | torch.Tensor | None,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if explicit_value is None:
            ionic = sample.get("ionic_valence_charges")
            source = str(sample.get("neutral_valence_electron_source", ""))
            if ionic is not None:
                explicit_value = torch.as_tensor(ionic).sum()
            elif source.startswith("upf_pp_header") and (
                "neutral_valence_electron_number" in sample
            ):
                explicit_value = sample["neutral_valence_electron_number"]
            else:
                raise ValueError(
                    "fixed-control inference requires an analytic neutral electron "
                    "count from declared ionic valences"
                )
        value = torch.as_tensor(explicit_value, device=device, dtype=dtype)
        if value.numel() != 1 or not bool(
            torch.isfinite(value).all().detach().cpu()
        ) or float(value.detach().cpu()) <= 0.0:
            raise ValueError("neutral electron number must be one finite positive scalar")
        return value.reshape(())

    def _fixed_control_prediction(
        self,
        sample: dict[str, Any],
        features: dict[str, Any],
        thermodynamics: MonotoneChargeSplineEvaluation,
        raw_inverse_compressibility_knots: torch.Tensor,
        reference_chemical_potential: torch.Tensor,
        reference_free_energy: torch.Tensor,
        affine_gauge_reference_shift: torch.Tensor,
        affine_gauge_inverse_correction: torch.Tensor,
        gate_coefficients: torch.Tensor | None,
        *,
        physical_linear_operator: PackedBlockTarget | None,
        physical_response_context: PackedPeriodicHodgeResponseContext | None,
        thermodynamic_overlap_operator: PackedBlockTarget | None,
        precomputed_physical_response: (
            PackedPeriodicHodgeResponseEvaluation
            | PackedPeriodicHodgeBranchResponseEvaluation
            | None
        ),
        target_kind: str,
        baseline_kind: str | None,
        shift_mode: str | None,
        block_pairs: list[dict[str, Any]] | None,
        block_pair_indices: list[int] | torch.Tensor | None,
        physical_block_pair_indices: list[int] | torch.Tensor | None,
        compiled_table: Any | None,
    ) -> SharedReferenceFixedControlPrediction:
        bundle = self._predict_packed_from_features(
            sample,
            features,
            thermodynamics.excess_electron_number,
            physical_linear_operator=physical_linear_operator,
            physical_response_context=physical_response_context,
            target_kind=target_kind,
            baseline_kind=baseline_kind,
            shift_mode=shift_mode,
            block_pairs=block_pairs,
            block_pair_indices=block_pair_indices,
            physical_block_pair_indices=physical_block_pair_indices,
            compiled_table=compiled_table,
            precomputed_physical_response=precomputed_physical_response,
        )
        operator_reference_bundle = bundle
        quotient_bundle: SharedReferenceControlSweepPrediction | None = None
        if self.thermodynamic_hamiltonian_closure:
            if thermodynamic_overlap_operator is None:
                raise ValueError(
                    "thermodynamic Hamiltonian closure requires the complete "
                    "geometry overlap operator"
                )
            operator_reference_bundle = self._shift_control_sweep_by_overlap(
                bundle,
                thermodynamic_overlap_operator,
                (
                    self.reference_operator_overlap_baseline_ev.to(
                        device=affine_gauge_reference_shift.device,
                        dtype=affine_gauge_reference_shift.dtype,
                    )
                    + affine_gauge_reference_shift
                ).expand_as(thermodynamics.chemical_potential),
            )
            reference_mu = reference_chemical_potential.to(
                device=thermodynamics.chemical_potential.device,
                dtype=thermodynamics.chemical_potential.dtype,
            ).reshape(())
            quotient_bundle = self._shift_control_sweep_by_overlap(
                operator_reference_bundle,
                thermodynamic_overlap_operator,
                -reference_mu.expand_as(thermodynamics.chemical_potential),
            )
            bundle = self._shift_control_sweep_by_overlap(
                quotient_bundle,
                thermodynamic_overlap_operator,
                thermodynamics.chemical_potential,
            )
        elif thermodynamic_overlap_operator is not None:
            raise ValueError(
                "thermodynamic_overlap_operator is only valid when the model "
                "enables thermodynamic Hamiltonian closure"
            )
        elif self.affine_charge_gauge_correction_head is not None:
            raise ValueError(
                "Hamiltonian affine-gauge closure requires "
                "thermodynamic_hamiltonian_closure"
            )
        gate_potentials = None
        raw_fermi = None
        if gate_coefficients is not None:
            excess = thermodynamics.excess_electron_number.to(
                device=gate_coefficients.device,
                dtype=gate_coefficients.dtype,
            )
            gate_potentials = gate_coefficients[0] + excess * gate_coefficients[1]
            raw_fermi = thermodynamics.chemical_potential.to(
                device=gate_potentials.device,
                dtype=gate_potentials.dtype,
            ) + gate_potentials
        return SharedReferenceFixedControlPrediction(
            charge_thermodynamics=thermodynamics,
            hamiltonian_bundle=bundle,
            raw_inverse_compressibility_knots=raw_inverse_compressibility_knots,
            reference_chemical_potential=reference_chemical_potential,
            reference_free_energy=reference_free_energy,
            physical_inverse_compressibility_ev=(
                None
                if precomputed_physical_response is None
                else precomputed_physical_response.electrostatic_inverse_compressibility_ev
            ),
            physical_thermodynamic_closure=(
                precomputed_physical_response is not None
            ),
            operator_reference_bundle=(
                operator_reference_bundle
                if self.thermodynamic_hamiltonian_closure
                else None
            ),
            quotient_hamiltonian_bundle=quotient_bundle,
            thermodynamic_hamiltonian_closure=(
                self.thermodynamic_hamiltonian_closure
            ),
            thermodynamic_hamiltonian_semantics=(
                THERMODYNAMIC_HAMILTONIAN_CLOSURE_SEMANTICS
                if self.thermodynamic_hamiltonian_closure
                else None
            ),
            affine_gauge_reference_shift_ev=affine_gauge_reference_shift,
            affine_gauge_inverse_compressibility_correction_ev=(
                affine_gauge_inverse_correction
            ),
            gate_electron_potentials_ev=gate_potentials,
            raw_fermi_levels_ev=raw_fermi,
            gate_affine_coefficients_ev=gate_coefficients,
        )

    def _complete_fixed_control_prediction(
        self,
        sample: dict[str, Any],
        features: dict[str, Any],
        thermodynamics: MonotoneChargeSplineEvaluation,
        raw_inverse_compressibility_knots: torch.Tensor,
        reference_chemical_potential: torch.Tensor,
        reference_free_energy: torch.Tensor,
        affine_gauge_reference_shift: torch.Tensor,
        affine_gauge_inverse_correction: torch.Tensor,
        gate_coefficients: torch.Tensor | None,
        *,
        physical_response_context: PackedPeriodicHodgeResponseContext,
        physical_response: PackedPeriodicHodgeBranchResponseEvaluation,
        local_to_complete_indices: list[int] | tuple[int, ...] | torch.Tensor,
        outside_local_policy: str,
        complete_baseline_operator: (
            PackedBlockTarget | PackedBlockPrediction | None
        ),
        target_kind: str,
        baseline_kind: str | None,
        shift_mode: str | None,
        block_pairs: list[dict[str, Any]] | None,
        block_pair_indices: list[int] | torch.Tensor | None,
        compiled_table: Any,
    ) -> SharedReferenceCompleteFixedControlPrediction:
        bundle = self._predict_complete_packed_from_features(
            sample,
            features,
            thermodynamics.excess_electron_number,
            physical_response_context=physical_response_context,
            local_to_complete_indices=local_to_complete_indices,
            outside_local_policy=outside_local_policy,
            complete_baseline_operator=complete_baseline_operator,
            target_kind=target_kind,
            baseline_kind=baseline_kind,
            shift_mode=shift_mode,
            block_pairs=block_pairs,
            block_pair_indices=block_pair_indices,
            compiled_table=compiled_table,
            precomputed_physical_response=physical_response,
        )
        operator_reference_bundle = bundle
        quotient_bundle: (
            SharedReferenceCompleteControlSweepPrediction | None
        ) = None
        if self.thermodynamic_hamiltonian_closure:
            operator_reference_bundle = self._shift_complete_control_sweep_by_overlap(
                bundle,
                (
                    self.reference_operator_overlap_baseline_ev.to(
                        device=affine_gauge_reference_shift.device,
                        dtype=affine_gauge_reference_shift.dtype,
                    )
                    + affine_gauge_reference_shift
                ).expand_as(thermodynamics.chemical_potential),
            )
            reference_mu = reference_chemical_potential.to(
                device=thermodynamics.chemical_potential.device,
                dtype=thermodynamics.chemical_potential.dtype,
            ).reshape(())
            quotient_bundle = self._shift_complete_control_sweep_by_overlap(
                operator_reference_bundle,
                -reference_mu.expand_as(thermodynamics.chemical_potential),
            )
            bundle = self._shift_complete_control_sweep_by_overlap(
                quotient_bundle,
                thermodynamics.chemical_potential,
            )
        elif self.affine_charge_gauge_correction_head is not None:
            raise ValueError(
                "Hamiltonian affine-gauge closure requires "
                "thermodynamic_hamiltonian_closure"
            )
        gate_potentials = None
        raw_fermi = None
        if gate_coefficients is not None:
            excess = thermodynamics.excess_electron_number.to(
                device=gate_coefficients.device,
                dtype=gate_coefficients.dtype,
            )
            gate_potentials = gate_coefficients[0] + excess * gate_coefficients[1]
            raw_fermi = thermodynamics.chemical_potential.to(
                device=gate_potentials.device,
                dtype=gate_potentials.dtype,
            ) + gate_potentials
        return SharedReferenceCompleteFixedControlPrediction(
            charge_thermodynamics=thermodynamics,
            hamiltonian_bundle=bundle,
            raw_inverse_compressibility_knots=(
                raw_inverse_compressibility_knots
            ),
            reference_chemical_potential=reference_chemical_potential,
            reference_free_energy=reference_free_energy,
            physical_inverse_compressibility_ev=(
                physical_response.electrostatic_inverse_compressibility_ev
            ),
            operator_reference_bundle=(
                operator_reference_bundle
                if self.thermodynamic_hamiltonian_closure
                else None
            ),
            quotient_hamiltonian_bundle=quotient_bundle,
            thermodynamic_hamiltonian_closure=(
                self.thermodynamic_hamiltonian_closure
            ),
            thermodynamic_hamiltonian_semantics=(
                THERMODYNAMIC_HAMILTONIAN_CLOSURE_SEMANTICS
                if self.thermodynamic_hamiltonian_closure
                else None
            ),
            affine_gauge_reference_shift_ev=affine_gauge_reference_shift,
            affine_gauge_inverse_compressibility_correction_ev=(
                affine_gauge_inverse_correction
            ),
            gate_electron_potentials_ev=gate_potentials,
            raw_fermi_levels_ev=raw_fermi,
            gate_affine_coefficients_ev=gate_coefficients,
        )

    def predict_packed_fixed_mu_sample(
        self,
        sample: dict[str, Any],
        chemical_potentials: torch.Tensor,
        *,
        reference_electron_number: float | torch.Tensor | None = None,
        physical_linear_operator: PackedBlockTarget | None = None,
        physical_response_context: PackedPeriodicHodgeResponseContext | None = None,
        thermodynamic_overlap_operator: PackedBlockTarget | None = None,
        target_kind: str = "fock",
        baseline_kind: str | None = "auto",
        shift_mode: str | None = "auto",
        block_pairs: list[dict[str, Any]] | None = None,
        block_pair_indices: list[int] | torch.Tensor | None = None,
        physical_block_pair_indices: list[int] | torch.Tensor | None = None,
        compiled_table: Any | None = None,
    ) -> SharedReferenceFixedControlPrediction:
        """Predict fixed-mu Hamiltonians with one trunk and no SCF/eigensolve."""
        features = self._backbone_features(
            sample,
            block_pairs=block_pairs,
            block_pair_indices=block_pair_indices,
            compiled_table=compiled_table,
        )
        node_features = features["node_attr"]
        (
            reference_free_energy,
            reference_mu,
            raw_inverse,
            affine_gauge_reference_shift,
            affine_gauge_inverse_correction,
            gate_coefficients,
        ) = self._thermodynamic_head_values_with_observer(
            node_features, sample=sample, features=features
        )
        electron_number0 = self._neutral_electron_number(
            sample,
            reference_electron_number,
            device=node_features.device,
            dtype=node_features.dtype,
        )
        if (
            physical_linear_operator is not None
            and physical_response_context is not None
        ):
            raise ValueError(
                "external and periodic-Hodge physical operators are mutually exclusive"
            )
        physical_response = self._physical_response_from_features(
            sample,
            features,
            physical_response_context,
            block_pair_indices,
            physical_block_pair_indices,
        )
        physical_curvature: float | torch.Tensor = affine_gauge_inverse_correction
        if physical_response is not None:
            physical_curvature = (
                physical_response.electrostatic_inverse_compressibility_ev
                + affine_gauge_inverse_correction
            )
        thermodynamics = self.charge_functional.evaluate_fixed_mu(
            raw_inverse,
            torch.as_tensor(
                chemical_potentials,
                device=node_features.device,
                dtype=node_features.dtype,
            ),
            reference_chemical_potential=reference_mu,
            reference_free_energy=reference_free_energy,
            reference_electron_number=electron_number0,
            additive_inverse_compressibility=physical_curvature,
        )
        return self._fixed_control_prediction(
            sample,
            features,
            thermodynamics,
            raw_inverse,
            reference_mu,
            reference_free_energy,
            affine_gauge_reference_shift,
            affine_gauge_inverse_correction,
            gate_coefficients,
            physical_linear_operator=physical_linear_operator,
            physical_response_context=physical_response_context,
            thermodynamic_overlap_operator=thermodynamic_overlap_operator,
            precomputed_physical_response=physical_response,
            target_kind=target_kind,
            baseline_kind=baseline_kind,
            shift_mode=shift_mode,
            block_pairs=block_pairs,
            block_pair_indices=block_pair_indices,
            physical_block_pair_indices=physical_block_pair_indices,
            compiled_table=compiled_table,
        )

    def predict_packed_fixed_charge_sample(
        self,
        sample: dict[str, Any],
        target_electron_numbers: torch.Tensor,
        *,
        reference_electron_number: float | torch.Tensor | None = None,
        physical_linear_operator: PackedBlockTarget | None = None,
        physical_response_context: PackedPeriodicHodgeResponseContext | None = None,
        thermodynamic_overlap_operator: PackedBlockTarget | None = None,
        target_kind: str = "fock",
        baseline_kind: str | None = "auto",
        shift_mode: str | None = "auto",
        block_pairs: list[dict[str, Any]] | None = None,
        block_pair_indices: list[int] | torch.Tensor | None = None,
        physical_block_pair_indices: list[int] | torch.Tensor | None = None,
        compiled_table: Any | None = None,
    ) -> SharedReferenceFixedControlPrediction:
        """Predict fixed-N Hamiltonians with the same one-shot geometry state."""
        features = self._backbone_features(
            sample,
            block_pairs=block_pairs,
            block_pair_indices=block_pair_indices,
            compiled_table=compiled_table,
        )
        return self._predict_packed_fixed_charge_from_features(
            sample,
            features,
            target_electron_numbers,
            reference_electron_number=reference_electron_number,
            physical_linear_operator=physical_linear_operator,
            physical_response_context=physical_response_context,
            thermodynamic_overlap_operator=thermodynamic_overlap_operator,
            target_kind=target_kind,
            baseline_kind=baseline_kind,
            shift_mode=shift_mode,
            block_pairs=block_pairs,
            block_pair_indices=block_pair_indices,
            physical_block_pair_indices=physical_block_pair_indices,
            compiled_table=compiled_table,
        )

    def _predict_packed_fixed_charge_from_features(
        self,
        sample: dict[str, Any],
        features: dict[str, Any],
        target_electron_numbers: torch.Tensor,
        *,
        reference_electron_number: float | torch.Tensor | None = None,
        physical_linear_operator: PackedBlockTarget | None = None,
        physical_response_context: PackedPeriodicHodgeResponseContext | None = None,
        thermodynamic_overlap_operator: PackedBlockTarget | None = None,
        target_kind: str = "fock",
        baseline_kind: str | None = "auto",
        shift_mode: str | None = "auto",
        block_pairs: list[dict[str, Any]] | None = None,
        block_pair_indices: list[int] | torch.Tensor | None = None,
        physical_block_pair_indices: list[int] | torch.Tensor | None = None,
        compiled_table: Any | None = None,
    ) -> SharedReferenceFixedControlPrediction:
        """Evaluate fixed-N heads from one caller-owned geometry state."""
        node_features = features["node_attr"]
        (
            reference_free_energy,
            reference_mu,
            raw_inverse,
            affine_gauge_reference_shift,
            affine_gauge_inverse_correction,
            gate_coefficients,
        ) = self._thermodynamic_head_values_with_observer(
            node_features, sample=sample, features=features
        )
        electron_number0 = self._neutral_electron_number(
            sample,
            reference_electron_number,
            device=node_features.device,
            dtype=node_features.dtype,
        )
        if (
            physical_linear_operator is not None
            and physical_response_context is not None
        ):
            raise ValueError(
                "external and periodic-Hodge physical operators are mutually exclusive"
            )
        physical_response = self._physical_response_from_features(
            sample,
            features,
            physical_response_context,
            block_pair_indices,
            physical_block_pair_indices,
        )
        physical_curvature: float | torch.Tensor = affine_gauge_inverse_correction
        if physical_response is not None:
            physical_curvature = (
                physical_response.electrostatic_inverse_compressibility_ev
                + affine_gauge_inverse_correction
            )
        thermodynamics = self.charge_functional.evaluate_fixed_charge(
            raw_inverse,
            torch.as_tensor(
                target_electron_numbers,
                device=node_features.device,
                dtype=node_features.dtype,
            ),
            reference_chemical_potential=reference_mu,
            reference_free_energy=reference_free_energy,
            reference_electron_number=electron_number0,
            additive_inverse_compressibility=physical_curvature,
        )
        return self._fixed_control_prediction(
            sample,
            features,
            thermodynamics,
            raw_inverse,
            reference_mu,
            reference_free_energy,
            affine_gauge_reference_shift,
            affine_gauge_inverse_correction,
            gate_coefficients,
            physical_linear_operator=physical_linear_operator,
            physical_response_context=physical_response_context,
            thermodynamic_overlap_operator=thermodynamic_overlap_operator,
            precomputed_physical_response=physical_response,
            target_kind=target_kind,
            baseline_kind=baseline_kind,
            shift_mode=shift_mode,
            block_pairs=block_pairs,
            block_pair_indices=block_pair_indices,
            physical_block_pair_indices=physical_block_pair_indices,
            compiled_table=compiled_table,
        )

    def predict_complete_packed_fixed_mu_sample(
        self,
        sample: dict[str, Any],
        chemical_potentials: torch.Tensor,
        *,
        physical_response_context: PackedPeriodicHodgeResponseContext,
        local_to_complete_indices: list[int] | tuple[int, ...] | torch.Tensor,
        outside_local_policy: str,
        complete_baseline_operator: (
            PackedBlockTarget | PackedBlockPrediction | None
        ) = None,
        reference_electron_number: float | torch.Tensor | None = None,
        target_kind: str = "fock",
        baseline_kind: str | None = "auto",
        shift_mode: str | None = "auto",
        block_pairs: list[dict[str, Any]] | None = None,
        block_pair_indices: list[int] | torch.Tensor | None = None,
        compiled_table: Any = None,
    ) -> SharedReferenceCompleteFixedControlPrediction:
        """Complete fixed-mu Hamiltonians with one trunk and analytic dual."""

        features = self._backbone_features(
            sample,
            block_pairs=block_pairs,
            block_pair_indices=block_pair_indices,
            compiled_table=compiled_table,
        )
        node_features = features["node_attr"]
        (
            reference_free_energy,
            reference_mu,
            raw_inverse,
            affine_gauge_reference_shift,
            affine_gauge_inverse_correction,
            gate_coefficients,
        ) = self._thermodynamic_head_values_with_observer(
            node_features, sample=sample, features=features
        )
        electron_number0 = self._neutral_electron_number(
            sample,
            reference_electron_number,
            device=node_features.device,
            dtype=node_features.dtype,
        )
        physical_response = self._physical_response_from_features(
            sample,
            features,
            physical_response_context,
            block_pair_indices=None,
            physical_block_pair_indices=None,
        )
        if not isinstance(
            physical_response, PackedPeriodicHodgeBranchResponseEvaluation
        ):
            raise RuntimeError(
                "complete fixed-mu inference requires full Hodge response branches"
            )
        thermodynamics = self.charge_functional.evaluate_fixed_mu(
            raw_inverse,
            torch.as_tensor(
                chemical_potentials,
                device=node_features.device,
                dtype=node_features.dtype,
            ),
            reference_chemical_potential=reference_mu,
            reference_free_energy=reference_free_energy,
            reference_electron_number=electron_number0,
            additive_inverse_compressibility=(
                physical_response.electrostatic_inverse_compressibility_ev
                + affine_gauge_inverse_correction
            ),
        )
        return self._complete_fixed_control_prediction(
            sample,
            features,
            thermodynamics,
            raw_inverse,
            reference_mu,
            reference_free_energy,
            affine_gauge_reference_shift,
            affine_gauge_inverse_correction,
            gate_coefficients,
            physical_response_context=physical_response_context,
            physical_response=physical_response,
            local_to_complete_indices=local_to_complete_indices,
            outside_local_policy=outside_local_policy,
            complete_baseline_operator=complete_baseline_operator,
            target_kind=target_kind,
            baseline_kind=baseline_kind,
            shift_mode=shift_mode,
            block_pairs=block_pairs,
            block_pair_indices=block_pair_indices,
            compiled_table=compiled_table,
        )

    def predict_complete_packed_fixed_charge_sample(
        self,
        sample: dict[str, Any],
        target_electron_numbers: torch.Tensor,
        *,
        physical_response_context: PackedPeriodicHodgeResponseContext,
        local_to_complete_indices: list[int] | tuple[int, ...] | torch.Tensor,
        outside_local_policy: str,
        complete_baseline_operator: (
            PackedBlockTarget | PackedBlockPrediction | None
        ) = None,
        reference_electron_number: float | torch.Tensor | None = None,
        target_kind: str = "fock",
        baseline_kind: str | None = "auto",
        shift_mode: str | None = "auto",
        block_pairs: list[dict[str, Any]] | None = None,
        block_pair_indices: list[int] | torch.Tensor | None = None,
        compiled_table: Any = None,
    ) -> SharedReferenceCompleteFixedControlPrediction:
        """Complete fixed-N Hamiltonians with the same one-shot geometry."""

        features = self._backbone_features(
            sample,
            block_pairs=block_pairs,
            block_pair_indices=block_pair_indices,
            compiled_table=compiled_table,
        )
        node_features = features["node_attr"]
        (
            reference_free_energy,
            reference_mu,
            raw_inverse,
            affine_gauge_reference_shift,
            affine_gauge_inverse_correction,
            gate_coefficients,
        ) = self._thermodynamic_head_values_with_observer(
            node_features, sample=sample, features=features
        )
        electron_number0 = self._neutral_electron_number(
            sample,
            reference_electron_number,
            device=node_features.device,
            dtype=node_features.dtype,
        )
        physical_response = self._physical_response_from_features(
            sample,
            features,
            physical_response_context,
            block_pair_indices=None,
            physical_block_pair_indices=None,
        )
        if not isinstance(
            physical_response, PackedPeriodicHodgeBranchResponseEvaluation
        ):
            raise RuntimeError(
                "complete fixed-N inference requires full Hodge response branches"
            )
        thermodynamics = self.charge_functional.evaluate_fixed_charge(
            raw_inverse,
            torch.as_tensor(
                target_electron_numbers,
                device=node_features.device,
                dtype=node_features.dtype,
            ),
            reference_chemical_potential=reference_mu,
            reference_free_energy=reference_free_energy,
            reference_electron_number=electron_number0,
            additive_inverse_compressibility=(
                physical_response.electrostatic_inverse_compressibility_ev
                + affine_gauge_inverse_correction
            ),
        )
        return self._complete_fixed_control_prediction(
            sample,
            features,
            thermodynamics,
            raw_inverse,
            reference_mu,
            reference_free_energy,
            affine_gauge_reference_shift,
            affine_gauge_inverse_correction,
            gate_coefficients,
            physical_response_context=physical_response_context,
            physical_response=physical_response,
            local_to_complete_indices=local_to_complete_indices,
            outside_local_policy=outside_local_policy,
            complete_baseline_operator=complete_baseline_operator,
            target_kind=target_kind,
            baseline_kind=baseline_kind,
            shift_mode=shift_mode,
            block_pairs=block_pairs,
            block_pair_indices=block_pair_indices,
            compiled_table=compiled_table,
        )


__all__ = [
    "COMPLETE_AIJ_HAMILTONIAN_SEMANTICS",
    "DenseEquilibriumHamiltonianBundleEvaluation",
    "InvariantChargeThermodynamicHead",
    "InvariantSplineCoefficientHead",
    "LowRankEquilibriumHamiltonianBundle",
    "NaturalCubicControlBasis",
    "PackedEquilibriumHamiltonianBundleEvaluation",
    "SharedReferenceControlSweepPrediction",
    "SharedReferenceCompleteControlSweepPrediction",
    "SharedReferenceCompleteFixedControlPrediction",
    "SharedReferenceEquilibriumHamiltonian",
    "SharedReferenceFixedControlPrediction",
    "THERMODYNAMIC_HAMILTONIAN_CLOSURE_SEMANTICS",
]
