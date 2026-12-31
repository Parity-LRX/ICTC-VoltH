import torch

from ictc_volth.models.hamiltonian_blocks import (
    PackedBlockPrediction,
    PackedBlockPredictionGroup,
    project_packed_prediction_spinful_time_reversal,
    spinful_time_reversal_rectangular_operator,
)


def test_rectangular_spinful_time_reversal_is_an_involution() -> None:
    torch.manual_seed(420)
    real = torch.randn(3, 4, 6, dtype=torch.float64)
    imaginary = torch.randn(3, 4, 6, dtype=torch.float64)
    operator = (real + 1j * imaginary).to(torch.complex128)
    transformed = spinful_time_reversal_rectangular_operator(operator)
    torch.testing.assert_close(
        spinful_time_reversal_rectangular_operator(transformed),
        operator,
    )


def test_packed_spinful_time_reversal_projector_is_exact_and_differentiable() -> None:
    torch.manual_seed(421)
    values = (
        torch.randn(2, 4, 6, dtype=torch.float64)
        + 1j * torch.randn(2, 4, 6, dtype=torch.float64)
    ).to(torch.complex128)
    values.requires_grad_(True)
    prediction = PackedBlockPrediction(
        groups=[
            PackedBlockPredictionGroup(
                shape=(4, 6),
                indices=(0, 1),
                values=values,
            )
        ],
        n_blocks=2,
        n_elements=48,
    )
    projected = project_packed_prediction_spinful_time_reversal(prediction)
    projected_values = projected.groups[0].values
    torch.testing.assert_close(
        spinful_time_reversal_rectangular_operator(projected_values),
        projected_values,
    )
    repeated = project_packed_prediction_spinful_time_reversal(projected)
    torch.testing.assert_close(repeated.groups[0].values, projected_values)
    projected_values.abs().square().sum().backward()
    assert values.grad is not None
    assert bool(torch.isfinite(values.grad).all())
