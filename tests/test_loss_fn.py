"""Regression tests for the ``loss_fn={mse, mae}`` option on the
packed Hamiltonian-block loss functions."""
from __future__ import annotations

import pytest
import torch

from ictc_volth.models.hamiltonian_blocks import (
    _abs_pow_sum,
    PackedBlockGroup,
    PackedBlockPrediction,
    PackedBlockTarget,
    packed_prediction_hamiltonian_loss,
)


def _make_pair(diff_value: float, n_blocks: int = 4, shape=(2, 2), complex_dtype=torch.complex128):
    """Helper: prediction and target groups where every element has the
    given complex difference. Used to dial in a known residual magnitude
    so the loss can be checked analytically."""
    target = torch.zeros(n_blocks, *shape, dtype=complex_dtype)
    pred = torch.full_like(target, fill_value=complex(diff_value, 0))
    indices = tuple(range(n_blocks))
    target_group = PackedBlockGroup(shape=shape, indices=indices, target=target)
    pred_group = PackedBlockGroup(shape=shape, indices=indices, target=pred)  # reuse storage
    pred_obj = PackedBlockPrediction(
        groups=[type("PG", (), {"indices": indices, "values": pred})()],
        n_blocks=n_blocks,
        n_elements=int(target.numel()),
    )
    target_obj = PackedBlockTarget(
        groups=[target_group], n_blocks=n_blocks, n_elements=int(target.numel()),
    )
    return pred_obj, target_obj


def test_packed_loss_mae_vs_mse_unnormalised():
    """With ``normalization='none'`` the loss is just mean(|diff|^p). Use a
    constant residual so MAE / MSE are trivially predictable.

    diff = 0.5 (real-valued complex 0.5+0j), n_elements = 16, complex_loss=abs2.
      MSE = mean(|diff|^2)  = 0.25
      MAE = mean(|diff|)    = 0.5
    """
    pred, target = _make_pair(diff_value=0.5)
    mse = packed_prediction_hamiltonian_loss(
        pred, target, normalization="none", complex_loss="abs2", loss_fn="mse",
    )
    mae = packed_prediction_hamiltonian_loss(
        pred, target, normalization="none", complex_loss="abs2", loss_fn="mae",
    )
    assert mse.item() == pytest.approx(0.25, rel=1e-6)
    assert mae.item() == pytest.approx(0.5, rel=1e-6)


def test_packed_loss_normalised_loss_dimensionless():
    """For both MSE and MAE under ``target-rms`` normalisation, the
    normalised loss is ``mean(|diff|^p) / mean(|target|^p)`` and is
    dimensionless. Hand-pick target/diff magnitudes so the answer is
    predictable.

    target = 2 (constant), diff = 1 (constant), all complex 2+0j, 1+0j.
      MSE / RMS_target^2 = 1 / 4 = 0.25
      MAE / mean|target| = 1 / 2 = 0.5
    """
    n = 16
    target_vals = torch.full((4, 2, 2), complex(2.0, 0), dtype=torch.complex128)
    pred_vals = torch.full((4, 2, 2), complex(3.0, 0), dtype=torch.complex128)  # diff = 1
    indices = tuple(range(4))
    target = PackedBlockTarget(
        groups=[PackedBlockGroup(shape=(2, 2), indices=indices, target=target_vals)],
        n_blocks=4, n_elements=n,
    )
    pred = PackedBlockPrediction(
        groups=[type("PG", (), {"indices": indices, "values": pred_vals})()],
        n_blocks=4, n_elements=n,
    )
    mse = packed_prediction_hamiltonian_loss(
        pred, target, normalization="target-rms", complex_loss="abs2", loss_fn="mse",
    )
    mae = packed_prediction_hamiltonian_loss(
        pred, target, normalization="target-rms", complex_loss="abs2", loss_fn="mae",
    )
    assert mse.item() == pytest.approx(0.25, rel=1e-6)
    assert mae.item() == pytest.approx(0.5, rel=1e-6)


def test_packed_loss_mae_gives_uniform_gradient_to_small_elements():
    """MAE's whole point: small residuals get the same gradient
    magnitude as large residuals. Verify with autograd."""
    target_vals = torch.tensor(
        [[15.0 + 0j, 0.001 + 0j]], dtype=torch.complex128,
    ).unsqueeze(0)  # one block, shape (1, 2)
    pred_vals = torch.tensor(
        [[14.0 + 0j, 0.0 + 0j]], dtype=torch.complex128, requires_grad=True,
    )
    pred_vals_b = pred_vals.unsqueeze(0)  # shape (1, 1, 2)
    indices = (0,)
    target = PackedBlockTarget(
        groups=[PackedBlockGroup(shape=(1, 2), indices=indices, target=target_vals)],
        n_blocks=1, n_elements=2,
    )

    # MSE gradient ∝ residual: big element gets ~1000x the gradient of small.
    pred_obj = PackedBlockPrediction(
        groups=[type("PG", (), {"indices": indices, "values": pred_vals_b})()],
        n_blocks=1, n_elements=2,
    )
    loss_mse = packed_prediction_hamiltonian_loss(
        pred_obj, target, normalization="none", complex_loss="packed", loss_fn="mse",
    )
    g_mse = torch.autograd.grad(loss_mse, pred_vals, retain_graph=False)[0]
    big_grad_mse = g_mse[0, 0].abs().item()
    small_grad_mse = g_mse[0, 1].abs().item()
    # MSE: gradient ratio matches residual ratio (1.0 / 0.001 = 1000x).
    assert big_grad_mse / small_grad_mse > 100

    # MAE gradient = constant per element: big and small get same magnitude.
    pred_vals2 = torch.tensor(
        [[14.0 + 0j, 0.0 + 0j]], dtype=torch.complex128, requires_grad=True,
    )
    pred_vals2_b = pred_vals2.unsqueeze(0)
    pred_obj2 = PackedBlockPrediction(
        groups=[type("PG", (), {"indices": indices, "values": pred_vals2_b})()],
        n_blocks=1, n_elements=2,
    )
    loss_mae = packed_prediction_hamiltonian_loss(
        pred_obj2, target, normalization="none", complex_loss="packed", loss_fn="mae",
    )
    g_mae = torch.autograd.grad(loss_mae, pred_vals2, retain_graph=False)[0]
    big_grad_mae = g_mae[0, 0].abs().item()
    small_grad_mae = g_mae[0, 1].abs().item()
    # MAE: gradient magnitudes equal — the whole point of switching to MAE.
    assert abs(big_grad_mae - small_grad_mae) < 1e-10, (
        f"MAE grads should be equal: big={big_grad_mae}, small={small_grad_mae}"
    )


def test_abs_pow_sum_real_mse_and_mae():
    """Sanity: power=2 squares, power=1 abs. Real tensor path."""
    x = torch.tensor([-3.0, 1.0, -4.0])
    assert _abs_pow_sum(x, power=2).item() == pytest.approx(9.0 + 1.0 + 16.0)
    assert _abs_pow_sum(x, power=1).item() == pytest.approx(3.0 + 1.0 + 4.0)


def test_abs_pow_sum_complex_abs2_vs_packed():
    """For complex tensors, 'abs2' uses sqrt(re^2 + im^2) per element;
    'packed' splits into (|re|, |im|) and sums independently. At power=2
    the two agree; at power=1 they differ for non-axis-aligned values."""
    x = torch.tensor([complex(3, 4), complex(-1, 0)], dtype=torch.complex128)
    # Power=2: |3+4i|^2 + |-1|^2 = 25 + 1 = 26 (both forms agree)
    assert _abs_pow_sum(x, power=2, complex_loss="abs2").item() == pytest.approx(26.0)
    assert _abs_pow_sum(x, power=2, complex_loss="packed").item() == pytest.approx(26.0)
    # Power=1: |3+4i| + |-1| = 5 + 1 = 6  (abs2)
    assert _abs_pow_sum(x, power=1, complex_loss="abs2").item() == pytest.approx(6.0)
    # Power=1 packed: |3| + |4| + |-1| + |0| = 8
    assert _abs_pow_sum(x, power=1, complex_loss="packed").item() == pytest.approx(8.0)
