from __future__ import annotations

import pytest
import torch

from ictc_volth.models import MonotoneChargeSplineFunctional


DTYPE = torch.float64


def _functional() -> MonotoneChargeSplineFunctional:
    return MonotoneChargeSplineFunctional(
        torch.tensor([-2.0, -1.0, 0.0, 0.5, 1.5, 3.0], dtype=DTYPE),
        minimum_inverse_compressibility=0.05,
    )


def _raw_slopes(*, requires_grad: bool = False) -> torch.Tensor:
    return torch.tensor(
        [-0.8, -0.1, 0.7, -0.4, 1.1, 0.2],
        dtype=DTYPE,
        requires_grad=requires_grad,
    )


def test_fixed_charge_and_fixed_mu_are_exact_analytic_duals() -> None:
    functional = _functional()
    electron_numbers = torch.tensor(
        [153.5, 154.0, 154.7, 156.0, 156.2, 157.5, 158.8, 159.5],
        dtype=DTYPE,
    )
    canonical = functional.evaluate_fixed_charge(
        _raw_slopes(),
        electron_numbers,
        reference_chemical_potential=4.2,
        reference_free_energy=-100.0,
        reference_electron_number=156.0,
    )
    grand_canonical = functional.evaluate_fixed_mu(
        _raw_slopes(),
        canonical.chemical_potential,
        reference_chemical_potential=4.2,
        reference_free_energy=-100.0,
        reference_electron_number=156.0,
    )
    assert canonical.control_ensemble == "fixed_electron_number"
    assert grand_canonical.control_ensemble == "fixed_mu"
    assert torch.allclose(
        grand_canonical.electron_number,
        canonical.electron_number,
        atol=2.0e-12,
        rtol=2.0e-12,
    )
    assert torch.allclose(
        grand_canonical.helmholtz_free_energy,
        canonical.helmholtz_free_energy,
        atol=2.0e-12,
        rtol=2.0e-12,
    )
    assert torch.allclose(
        grand_canonical.grand_potential,
        grand_canonical.helmholtz_free_energy
        - grand_canonical.chemical_potential
        * grand_canonical.electron_number,
        atol=2.0e-12,
        rtol=2.0e-12,
    )
    assert bool((canonical.inverse_compressibility > 0.0).all())
    assert canonical.inverse_compressibility.max() > (
        1.5 * canonical.inverse_compressibility.min()
    )


def test_float32_network_outputs_keep_float64_legendre_precision() -> None:
    functional = _functional()
    raw = _raw_slopes().to(dtype=torch.float32).requires_grad_(True)
    electron_numbers = torch.tensor(
        [155.5, 156.0, 156.5], dtype=torch.float32
    )
    canonical = functional.evaluate_fixed_charge(
        raw,
        electron_numbers,
        reference_chemical_potential=torch.tensor(4.2, dtype=torch.float32),
        reference_free_energy=torch.tensor(-100.0, dtype=torch.float32),
        reference_electron_number=torch.tensor(156.0, dtype=torch.float32),
    )
    grand_canonical = functional.evaluate_fixed_mu(
        raw,
        canonical.chemical_potential,
        reference_chemical_potential=torch.tensor(4.2, dtype=torch.float32),
        reference_free_energy=torch.tensor(-100.0, dtype=torch.float32),
        reference_electron_number=torch.tensor(156.0, dtype=torch.float32),
    )

    assert canonical.electron_number.dtype == torch.float64
    assert grand_canonical.electron_number.dtype == torch.float64
    torch.testing.assert_close(
        grand_canonical.electron_number,
        canonical.electron_number,
        atol=2.0e-12,
        rtol=2.0e-12,
    )
    grand_canonical.grand_potential.sum().backward()
    assert raw.grad is not None
    assert raw.grad.dtype == torch.float32
    assert bool(torch.isfinite(raw.grad).all())


def test_spline_obeys_envelope_derivatives_without_a_root_solve() -> None:
    functional = _functional()
    raw = _raw_slopes(requires_grad=True)
    numbers = torch.tensor(
        [153.7, 154.4, 155.2, 156.1, 156.8, 158.1, 159.4],
        dtype=DTYPE,
        requires_grad=True,
    )
    canonical = functional.evaluate_fixed_charge(
        raw,
        numbers,
        reference_chemical_potential=4.2,
        reference_free_energy=-100.0,
        reference_electron_number=156.0,
    )
    derivative_free_energy = torch.autograd.grad(
        canonical.helmholtz_free_energy.sum(),
        numbers,
        create_graph=True,
    )[0]
    assert torch.allclose(
        derivative_free_energy,
        canonical.chemical_potential,
        atol=3.0e-12,
        rtol=3.0e-12,
    )

    mus = canonical.chemical_potential.detach().requires_grad_(True)
    grand_canonical = functional.evaluate_fixed_mu(
        raw,
        mus,
        reference_chemical_potential=4.2,
        reference_free_energy=-100.0,
        reference_electron_number=156.0,
    )
    derivative_grand_potential = torch.autograd.grad(
        grand_canonical.grand_potential.sum(),
        mus,
        create_graph=True,
    )[0]
    assert torch.allclose(
        -derivative_grand_potential,
        grand_canonical.electron_number,
        atol=5.0e-11,
        rtol=5.0e-11,
    )
    differential_number = torch.autograd.grad(
        grand_canonical.electron_number.sum(),
        mus,
        retain_graph=True,
    )[0]
    assert torch.allclose(
        differential_number,
        grand_canonical.electronic_compressibility,
        atol=5.0e-11,
        rtol=5.0e-11,
    )
    loss = (
        grand_canonical.grand_potential.square().mean()
        + canonical.helmholtz_free_energy.square().mean()
    )
    loss.backward()
    assert raw.grad is not None
    assert bool(torch.isfinite(raw.grad).all())


def test_exact_quadratic_sector_is_integrated_into_the_same_legendre_dual() -> None:
    functional = _functional()
    numbers = torch.tensor([154.5, 155.5, 156.0, 156.75, 158.0], dtype=DTYPE)
    curvature = torch.tensor(1.7, dtype=DTYPE, requires_grad=True)
    base = functional.evaluate_fixed_charge(
        _raw_slopes(),
        numbers,
        reference_chemical_potential=4.2,
        reference_free_energy=-100.0,
        reference_electron_number=156.0,
    )
    coupled = functional.evaluate_fixed_charge(
        _raw_slopes(),
        numbers,
        reference_chemical_potential=4.2,
        reference_free_energy=-100.0,
        reference_electron_number=156.0,
        additive_inverse_compressibility=curvature,
    )
    q = numbers - 156.0
    torch.testing.assert_close(
        coupled.chemical_potential - base.chemical_potential,
        curvature * q,
    )
    torch.testing.assert_close(
        coupled.helmholtz_free_energy - base.helmholtz_free_energy,
        0.5 * curvature * q.square(),
    )
    torch.testing.assert_close(
        coupled.inverse_compressibility - base.inverse_compressibility,
        curvature.expand_as(q),
    )
    inverted = functional.evaluate_fixed_mu(
        _raw_slopes(),
        coupled.chemical_potential,
        reference_chemical_potential=4.2,
        reference_free_energy=-100.0,
        reference_electron_number=156.0,
        additive_inverse_compressibility=curvature,
    )
    torch.testing.assert_close(inverted.electron_number, numbers)
    coupled.helmholtz_free_energy.sum().backward()
    assert curvature.grad is not None
    torch.testing.assert_close(curvature.grad, 0.5 * q.square().sum())

    with pytest.raises(ValueError, match="nonnegative"):
        functional.evaluate_fixed_charge(
            _raw_slopes(),
            numbers,
            reference_chemical_potential=4.2,
            reference_free_energy=-100.0,
            reference_electron_number=156.0,
            additive_inverse_compressibility=-0.1,
        )


def test_electron_hole_quadratic_sectors_remain_exact_analytic_duals() -> None:
    functional = _functional()
    numbers = torch.tensor(
        [153.5, 155.5, 156.0, 156.5, 158.5], dtype=DTYPE
    )
    branch_curvatures = torch.tensor(
        [2.1, 0.35], dtype=DTYPE, requires_grad=True
    )
    base = functional.evaluate_fixed_charge(
        _raw_slopes(),
        numbers,
        reference_chemical_potential=4.2,
        reference_free_energy=-100.0,
        reference_electron_number=156.0,
    )
    coupled = functional.evaluate_fixed_charge(
        _raw_slopes(),
        numbers,
        reference_chemical_potential=4.2,
        reference_free_energy=-100.0,
        reference_electron_number=156.0,
        additive_inverse_compressibility=branch_curvatures,
    )
    q = numbers - 156.0
    selected = torch.where(q < 0.0, branch_curvatures[0], branch_curvatures[1])
    torch.testing.assert_close(
        coupled.chemical_potential - base.chemical_potential,
        selected * q,
    )
    torch.testing.assert_close(
        coupled.helmholtz_free_energy - base.helmholtz_free_energy,
        0.5 * selected * q.square(),
    )
    torch.testing.assert_close(
        coupled.inverse_compressibility - base.inverse_compressibility,
        selected,
    )
    torch.testing.assert_close(
        coupled.additive_inverse_compressibility_branches,
        branch_curvatures,
    )
    torch.testing.assert_close(
        coupled.reference_one_sided_inverse_compressibility
        - base.reference_one_sided_inverse_compressibility,
        branch_curvatures,
    )
    inverted = functional.evaluate_fixed_mu(
        _raw_slopes(),
        coupled.chemical_potential,
        reference_chemical_potential=4.2,
        reference_free_energy=-100.0,
        reference_electron_number=156.0,
        additive_inverse_compressibility=branch_curvatures,
    )
    torch.testing.assert_close(inverted.electron_number, numbers)
    torch.testing.assert_close(
        inverted.helmholtz_free_energy, coupled.helmholtz_free_energy
    )
    coupled.helmholtz_free_energy.sum().backward()
    assert branch_curvatures.grad is not None
    expected_gradient = torch.stack(
        (
            0.5 * q[q < 0.0].square().sum(),
            0.5 * q[q >= 0.0].square().sum(),
        )
    )
    torch.testing.assert_close(branch_curvatures.grad, expected_gradient)


def test_charge_spline_rejects_nonphysical_knot_contracts() -> None:
    with pytest.raises(ValueError, match="exactly one exact zero"):
        MonotoneChargeSplineFunctional(
            torch.tensor([-2.0, -1.0, 1.0], dtype=DTYPE)
        )
    with pytest.raises(ValueError, match="strictly increasing"):
        MonotoneChargeSplineFunctional(
            torch.tensor([-1.0, 0.0, 0.0, 1.0], dtype=DTYPE)
        )
    with pytest.raises(ValueError, match="shape"):
        _functional().evaluate_fixed_mu(
            torch.zeros(3, dtype=DTYPE),
            torch.zeros(1, dtype=DTYPE),
            reference_chemical_potential=0.0,
            reference_free_energy=0.0,
            reference_electron_number=0.0,
        )
