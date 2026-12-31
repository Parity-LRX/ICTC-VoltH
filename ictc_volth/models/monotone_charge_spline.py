from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .energy_units import canonical_energy_unit


@dataclass(frozen=True)
class MonotoneChargeSplineEvaluation:
    """Thermodynamic dual outputs of one analytic charge spline."""

    control_ensemble: str
    excess_electron_number: torch.Tensor
    electron_number: torch.Tensor
    chemical_potential: torch.Tensor
    helmholtz_free_energy: torch.Tensor
    grand_potential: torch.Tensor
    inverse_compressibility: torch.Tensor
    electronic_compressibility: torch.Tensor
    chemical_potential_knots: torch.Tensor
    helmholtz_free_energy_knots: torch.Tensor
    inverse_compressibility_knots: torch.Tensor
    reference_one_sided_inverse_compressibility: torch.Tensor
    additive_inverse_compressibility_branches: torch.Tensor


class MonotoneChargeSplineFunctional(nn.Module):
    r"""Strictly convex canonical charge functional with analytic dual.

    The fixed excess-charge knots ``q_j`` include ``q=0``. A geometry network
    supplies the reference chemical potential and unconstrained knot values;
    softplus maps the latter to positive inverse compressibilities
    ``s_j=d mu/dq``. Linear interpolation of ``s(q)`` makes ``mu(q)``
    piecewise quadratic and ``F(q)`` piecewise cubic. Consequently the base
    ``F`` is twice continuously differentiable and strictly convex.  An
    optional electron/hole quadratic pair keeps ``F`` continuously
    differentiable and strictly convex but permits distinct one-sided second
    derivatives at ``q=0``.

    At fixed charge, ``mu=dF/dN`` is evaluated directly. At fixed chemical
    potential, each monotone quadratic segment is inverted with the quadratic
    formula. There is no root search, latent optimization, or electronic SCF.
    Linear endpoint extrapolation preserves positive curvature outside the
    declared knot range instead of imposing a hard charge cutoff.
    """

    def __init__(
        self,
        excess_charge_knots: torch.Tensor,
        *,
        minimum_inverse_compressibility: float = 1.0e-6,
        energy_unit: str = "eV",
    ) -> None:
        super().__init__()
        knots = torch.as_tensor(excess_charge_knots)
        if (
            knots.ndim != 1
            or knots.numel() < 3
            or torch.is_complex(knots)
            or not knots.is_floating_point()
        ):
            raise ValueError(
                "excess_charge_knots must be a real floating vector of length >= 3"
            )
        if not bool(torch.isfinite(knots).all().detach().cpu()):
            raise ValueError("excess_charge_knots must be finite")
        if not bool((knots[1:] > knots[:-1]).all().detach().cpu()):
            raise ValueError("excess_charge_knots must be strictly increasing")
        zero_indices = torch.nonzero(knots == 0.0, as_tuple=False).reshape(-1)
        if zero_indices.numel() != 1:
            raise ValueError("excess_charge_knots must contain exactly one exact zero")
        if not math.isfinite(float(minimum_inverse_compressibility)) or float(
            minimum_inverse_compressibility
        ) <= 0.0:
            raise ValueError(
                "minimum_inverse_compressibility must be finite and positive"
            )
        self.minimum_inverse_compressibility = float(
            minimum_inverse_compressibility
        )
        self.energy_unit = canonical_energy_unit(energy_unit)
        self.zero_knot_index = int(zero_indices.item())
        self.register_buffer("excess_charge_knots", knots.detach().clone())

    @property
    def num_knots(self) -> int:
        return int(self.excess_charge_knots.numel())

    @staticmethod
    def _finite_scalar(
        value: float | torch.Tensor,
        *,
        name: str,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        tensor = torch.as_tensor(value, device=device, dtype=dtype)
        if tensor.numel() != 1 or not bool(
            torch.isfinite(tensor).all().detach().cpu()
        ):
            raise ValueError(f"{name} must be one finite scalar")
        return tensor.reshape(())

    @staticmethod
    def _finite_controls(
        value: torch.Tensor,
        *,
        name: str,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        tensor = torch.as_tensor(value, device=device, dtype=dtype).reshape(-1)
        if tensor.numel() < 1 or not bool(
            torch.isfinite(tensor).all().detach().cpu()
        ):
            raise ValueError(f"{name} must be a nonempty finite vector")
        return tensor

    @staticmethod
    def _additive_branch_curvatures(
        value: float | torch.Tensor,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return ``[q<0, q>=0]`` nonnegative quadratic curvatures."""

        tensor = torch.as_tensor(value, device=device, dtype=dtype).reshape(-1)
        if tensor.numel() not in {1, 2} or bool(
            ((~torch.isfinite(tensor)) | (tensor < 0.0)).any().detach().cpu()
        ):
            raise ValueError(
                "additive_inverse_compressibility must be one scalar or a "
                "finite nonnegative [negative,positive] pair"
            )
        return tensor.expand(2) if tensor.numel() == 1 else tensor

    def _knot_thermodynamics(
        self,
        raw_inverse_compressibility_knots: torch.Tensor,
        reference_chemical_potential: float | torch.Tensor,
        reference_free_energy: float | torch.Tensor,
        additive_inverse_compressibility: float | torch.Tensor = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = torch.as_tensor(raw_inverse_compressibility_knots)
        if (
            raw.shape != (self.num_knots,)
            or torch.is_complex(raw)
            or not raw.is_floating_point()
            or not bool(torch.isfinite(raw).all().detach().cpu())
        ):
            raise ValueError(
                "raw_inverse_compressibility_knots must be one finite real "
                f"vector of shape {(self.num_knots,)}"
            )
        device = raw.device
        # Geometry networks are commonly evaluated in float32 while the
        # low-dimensional thermodynamic knots are intentionally stored in
        # float64.  The Legendre inversion is especially sensitive when a
        # small excess charge is added to a large neutral electron count, so
        # never silently demote the functional to the network dtype.
        dtype = torch.promote_types(raw.dtype, self.excess_charge_knots.dtype)
        raw = raw.to(dtype=dtype)
        knots = self.excess_charge_knots.to(device=device, dtype=dtype)
        additive_curvature = torch.as_tensor(
            additive_inverse_compressibility,
            device=device,
            dtype=dtype,
        )
        if additive_curvature.numel() != 1 or not bool(
            torch.isfinite(additive_curvature).all().detach().cpu()
        ) or bool((additive_curvature < 0.0).any().detach().cpu()):
            raise ValueError(
                "additive_inverse_compressibility must be one finite nonnegative scalar"
            )
        additive_curvature = additive_curvature.reshape(())
        slopes = (
            F.softplus(raw)
            + self.minimum_inverse_compressibility
            + additive_curvature
        )
        reference_mu = self._finite_scalar(
            reference_chemical_potential,
            name="reference_chemical_potential",
            device=device,
            dtype=dtype,
        )
        reference_energy = self._finite_scalar(
            reference_free_energy,
            name="reference_free_energy",
            device=device,
            dtype=dtype,
        )
        widths = knots[1:] - knots[:-1]
        delta_mu = 0.5 * widths * (slopes[:-1] + slopes[1:])

        mu_values: list[torch.Tensor | None] = [None] * self.num_knots
        mu_values[self.zero_knot_index] = reference_mu
        for index in range(self.zero_knot_index, self.num_knots - 1):
            current = mu_values[index]
            if current is None:
                raise RuntimeError("failed to construct forward chemical-potential knots")
            mu_values[index + 1] = current + delta_mu[index]
        for index in range(self.zero_knot_index - 1, -1, -1):
            following = mu_values[index + 1]
            if following is None:
                raise RuntimeError("failed to construct backward chemical-potential knots")
            mu_values[index] = following - delta_mu[index]
        chemical_potential_knots = torch.stack(
            [value for value in mu_values if value is not None]
        )

        delta_slopes = slopes[1:] - slopes[:-1]
        interval_free_energy = (
            widths * chemical_potential_knots[:-1]
            + widths.square()
            * (0.5 * slopes[:-1] + delta_slopes / 6.0)
        )
        energy_values: list[torch.Tensor | None] = [None] * self.num_knots
        energy_values[self.zero_knot_index] = reference_energy
        for index in range(self.zero_knot_index, self.num_knots - 1):
            current = energy_values[index]
            if current is None:
                raise RuntimeError("failed to construct forward free-energy knots")
            energy_values[index + 1] = current + interval_free_energy[index]
        for index in range(self.zero_knot_index - 1, -1, -1):
            following = energy_values[index + 1]
            if following is None:
                raise RuntimeError("failed to construct backward free-energy knots")
            energy_values[index] = following - interval_free_energy[index]
        free_energy_knots = torch.stack(
            [value for value in energy_values if value is not None]
        )
        return knots, slopes, chemical_potential_knots, free_energy_knots

    @staticmethod
    def _evaluate_excess_charge(
        excess_charge: torch.Tensor,
        knots: torch.Tensor,
        slopes: torch.Tensor,
        chemical_potential_knots: torch.Tensor,
        free_energy_knots: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        interval = torch.searchsorted(knots, excess_charge, right=True) - 1
        interval = interval.clamp(0, knots.numel() - 2)
        left_q = knots.index_select(0, interval)
        right_q = knots.index_select(0, interval + 1)
        width = right_q - left_q
        left_slope = slopes.index_select(0, interval)
        right_slope = slopes.index_select(0, interval + 1)
        delta_slope = right_slope - left_slope
        left_mu = chemical_potential_knots.index_select(0, interval)
        left_energy = free_energy_knots.index_select(0, interval)
        coordinate = (excess_charge - left_q) / width
        chemical_potential = left_mu + width * (
            left_slope * coordinate
            + 0.5 * delta_slope * coordinate.square()
        )
        free_energy = left_energy + width * left_mu * coordinate + width.square() * (
            0.5 * left_slope * coordinate.square()
            + (delta_slope / 6.0) * coordinate.pow(3)
        )
        inverse_compressibility = left_slope + delta_slope * coordinate

        left_distance = excess_charge - knots[0]
        left_mu_extrapolated = (
            chemical_potential_knots[0] + slopes[0] * left_distance
        )
        left_energy_extrapolated = (
            free_energy_knots[0]
            + chemical_potential_knots[0] * left_distance
            + 0.5 * slopes[0] * left_distance.square()
        )
        left_mask = excess_charge < knots[0]
        chemical_potential = torch.where(
            left_mask, left_mu_extrapolated, chemical_potential
        )
        free_energy = torch.where(
            left_mask, left_energy_extrapolated, free_energy
        )
        inverse_compressibility = torch.where(
            left_mask, slopes[0].expand_as(excess_charge), inverse_compressibility
        )

        right_distance = excess_charge - knots[-1]
        right_mu_extrapolated = (
            chemical_potential_knots[-1] + slopes[-1] * right_distance
        )
        right_energy_extrapolated = (
            free_energy_knots[-1]
            + chemical_potential_knots[-1] * right_distance
            + 0.5 * slopes[-1] * right_distance.square()
        )
        right_mask = excess_charge > knots[-1]
        chemical_potential = torch.where(
            right_mask, right_mu_extrapolated, chemical_potential
        )
        free_energy = torch.where(
            right_mask, right_energy_extrapolated, free_energy
        )
        inverse_compressibility = torch.where(
            right_mask,
            slopes[-1].expand_as(excess_charge),
            inverse_compressibility,
        )
        return chemical_potential, free_energy, inverse_compressibility

    @staticmethod
    def _invert_chemical_potential(
        chemical_potential: torch.Tensor,
        knots: torch.Tensor,
        slopes: torch.Tensor,
        chemical_potential_knots: torch.Tensor,
    ) -> torch.Tensor:
        interval = (
            torch.searchsorted(
                chemical_potential_knots,
                chemical_potential,
                right=True,
            )
            - 1
        )
        interval = interval.clamp(0, knots.numel() - 2)
        left_q = knots.index_select(0, interval)
        right_q = knots.index_select(0, interval + 1)
        width = right_q - left_q
        left_slope = slopes.index_select(0, interval)
        right_slope = slopes.index_select(0, interval + 1)
        delta_slope = right_slope - left_slope
        left_mu = chemical_potential_knots.index_select(0, interval)
        scaled_delta_mu = (chemical_potential - left_mu) / width
        discriminant = (
            left_slope.square() + 2.0 * delta_slope * scaled_delta_mu
        ).clamp_min(torch.finfo(slopes.dtype).tiny)
        quadratic_coordinate = (
            2.0
            * scaled_delta_mu
            / (left_slope + discriminant.sqrt())
        )
        linear_coordinate = scaled_delta_mu / left_slope
        linear_tolerance = math.sqrt(torch.finfo(slopes.dtype).eps) * (
            1.0 + left_slope.abs() + right_slope.abs()
        )
        coordinate = torch.where(
            delta_slope.abs() <= linear_tolerance,
            linear_coordinate,
            quadratic_coordinate,
        )
        excess_charge = left_q + width * coordinate

        left_mask = chemical_potential < chemical_potential_knots[0]
        left_charge = knots[0] + (
            chemical_potential - chemical_potential_knots[0]
        ) / slopes[0]
        excess_charge = torch.where(left_mask, left_charge, excess_charge)
        right_mask = chemical_potential > chemical_potential_knots[-1]
        right_charge = knots[-1] + (
            chemical_potential - chemical_potential_knots[-1]
        ) / slopes[-1]
        return torch.where(right_mask, right_charge, excess_charge)

    def evaluate_fixed_charge(
        self,
        raw_inverse_compressibility_knots: torch.Tensor,
        target_electron_numbers: torch.Tensor,
        *,
        reference_chemical_potential: float | torch.Tensor,
        reference_free_energy: float | torch.Tensor,
        reference_electron_number: float | torch.Tensor,
        additive_inverse_compressibility: float | torch.Tensor = 0.0,
    ) -> MonotoneChargeSplineEvaluation:
        """Evaluate fixed charge, including an optional exact quadratic sector.

        A scalar nonnegative additive inverse compressibility represents
        ``k q^2 / 2``.  A two-vector represents the separately convex
        electron/hole sectors ``[k_-, k_+]``.  Both are integrated before
        evaluating ``mu=dF/dq`` rather than appended as unrelated Hamiltonian
        corrections.
        """
        raw = torch.as_tensor(raw_inverse_compressibility_knots)
        branch_curvatures = self._additive_branch_curvatures(
            additive_inverse_compressibility,
            device=raw.device,
            dtype=raw.dtype,
        )
        negative_data = self._knot_thermodynamics(
            raw_inverse_compressibility_knots,
            reference_chemical_potential,
            reference_free_energy,
            branch_curvatures[0],
        )
        positive_data = self._knot_thermodynamics(
            raw_inverse_compressibility_knots,
            reference_chemical_potential,
            reference_free_energy,
            branch_curvatures[1],
        )
        knots, negative_slopes, negative_mu_knots, negative_energy_knots = (
            negative_data
        )
        (
            _positive_knots,
            positive_slopes,
            positive_mu_knots,
            positive_energy_knots,
        ) = positive_data
        number0 = self._finite_scalar(
            reference_electron_number,
            name="reference_electron_number",
            device=negative_slopes.device,
            dtype=negative_slopes.dtype,
        )
        electron_number = self._finite_controls(
            target_electron_numbers,
            name="target_electron_numbers",
            device=negative_slopes.device,
            dtype=negative_slopes.dtype,
        )
        excess_charge = electron_number - number0
        negative_values = self._evaluate_excess_charge(
            excess_charge,
            knots,
            negative_slopes,
            negative_mu_knots,
            negative_energy_knots,
        )
        positive_values = self._evaluate_excess_charge(
            excess_charge,
            knots,
            positive_slopes,
            positive_mu_knots,
            positive_energy_knots,
        )
        negative_mask = excess_charge < 0.0
        chemical_potential, free_energy, inverse_compressibility = tuple(
            torch.where(negative_mask, negative, positive)
            for negative, positive in zip(negative_values, positive_values)
        )
        negative_knot_mask = knots < 0.0
        mu_knots = torch.where(
            negative_knot_mask, negative_mu_knots, positive_mu_knots
        )
        energy_knots = torch.where(
            negative_knot_mask, negative_energy_knots, positive_energy_knots
        )
        slopes = torch.where(
            negative_knot_mask, negative_slopes, positive_slopes
        )
        grand_potential = free_energy - chemical_potential * electron_number
        return MonotoneChargeSplineEvaluation(
            control_ensemble="fixed_electron_number",
            excess_electron_number=excess_charge,
            electron_number=electron_number,
            chemical_potential=chemical_potential,
            helmholtz_free_energy=free_energy,
            grand_potential=grand_potential,
            inverse_compressibility=inverse_compressibility,
            electronic_compressibility=inverse_compressibility.reciprocal(),
            chemical_potential_knots=mu_knots,
            helmholtz_free_energy_knots=energy_knots,
            inverse_compressibility_knots=slopes,
            reference_one_sided_inverse_compressibility=torch.stack(
                (
                    negative_slopes[self.zero_knot_index],
                    positive_slopes[self.zero_knot_index],
                )
            ),
            additive_inverse_compressibility_branches=branch_curvatures,
        )

    def evaluate_fixed_mu(
        self,
        raw_inverse_compressibility_knots: torch.Tensor,
        chemical_potentials: torch.Tensor,
        *,
        reference_chemical_potential: float | torch.Tensor,
        reference_free_energy: float | torch.Tensor,
        reference_electron_number: float | torch.Tensor,
        additive_inverse_compressibility: float | torch.Tensor = 0.0,
    ) -> MonotoneChargeSplineEvaluation:
        """Invert the total convex dual including exact branch quadratics."""
        raw = torch.as_tensor(raw_inverse_compressibility_knots)
        branch_curvatures = self._additive_branch_curvatures(
            additive_inverse_compressibility,
            device=raw.device,
            dtype=raw.dtype,
        )
        negative_data = self._knot_thermodynamics(
            raw_inverse_compressibility_knots,
            reference_chemical_potential,
            reference_free_energy,
            branch_curvatures[0],
        )
        positive_data = self._knot_thermodynamics(
            raw_inverse_compressibility_knots,
            reference_chemical_potential,
            reference_free_energy,
            branch_curvatures[1],
        )
        knots, negative_slopes, negative_mu_knots, negative_energy_knots = (
            negative_data
        )
        (
            _positive_knots,
            positive_slopes,
            positive_mu_knots,
            positive_energy_knots,
        ) = positive_data
        number0 = self._finite_scalar(
            reference_electron_number,
            name="reference_electron_number",
            device=negative_slopes.device,
            dtype=negative_slopes.dtype,
        )
        chemical_potential = self._finite_controls(
            chemical_potentials,
            name="chemical_potentials",
            device=negative_slopes.device,
            dtype=negative_slopes.dtype,
        )
        negative_charge = self._invert_chemical_potential(
            chemical_potential,
            knots,
            negative_slopes,
            negative_mu_knots,
        )
        positive_charge = self._invert_chemical_potential(
            chemical_potential,
            knots,
            positive_slopes,
            positive_mu_knots,
        )
        reference_mu = negative_mu_knots[self.zero_knot_index]
        negative_mask = chemical_potential < reference_mu
        excess_charge = torch.where(
            negative_mask, negative_charge, positive_charge
        )
        negative_values = self._evaluate_excess_charge(
            negative_charge,
            knots,
            negative_slopes,
            negative_mu_knots,
            negative_energy_knots,
        )
        positive_values = self._evaluate_excess_charge(
            positive_charge,
            knots,
            positive_slopes,
            positive_mu_knots,
            positive_energy_knots,
        )
        _reconstructed_mu, free_energy, inverse_compressibility = tuple(
            torch.where(negative_mask, negative, positive)
            for negative, positive in zip(negative_values, positive_values)
        )
        negative_knot_mask = knots < 0.0
        mu_knots = torch.where(
            negative_knot_mask, negative_mu_knots, positive_mu_knots
        )
        energy_knots = torch.where(
            negative_knot_mask, negative_energy_knots, positive_energy_knots
        )
        slopes = torch.where(
            negative_knot_mask, negative_slopes, positive_slopes
        )
        electron_number = number0 + excess_charge
        grand_potential = free_energy - chemical_potential * electron_number
        return MonotoneChargeSplineEvaluation(
            control_ensemble="fixed_mu",
            excess_electron_number=excess_charge,
            electron_number=electron_number,
            chemical_potential=chemical_potential,
            helmholtz_free_energy=free_energy,
            grand_potential=grand_potential,
            inverse_compressibility=inverse_compressibility,
            electronic_compressibility=inverse_compressibility.reciprocal(),
            chemical_potential_knots=mu_knots,
            helmholtz_free_energy_knots=energy_knots,
            inverse_compressibility_knots=slopes,
            reference_one_sided_inverse_compressibility=torch.stack(
                (
                    negative_slopes[self.zero_knot_index],
                    positive_slopes[self.zero_knot_index],
                )
            ),
            additive_inverse_compressibility_branches=branch_curvatures,
        )


__all__ = [
    "MonotoneChargeSplineEvaluation",
    "MonotoneChargeSplineFunctional",
]
