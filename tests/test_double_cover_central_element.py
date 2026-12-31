"""The double cover: a turn by 2 pi is -1 on half-integer irreps and 1 on integer ones."""
import math

import torch

from ictc_volth.backends import (
    DoubleCoverO3Irrep,
    double_cover_o3_inversion,
    double_cover_o3_rotation,
)


def test_half_integer_central_element_2pi_4pi_and_inversion():
    axis = torch.tensor([0.3, 0.5, -0.2], dtype=torch.float64)
    for parity in (-1, 1):
        for backend in (
            DoubleCoverO3Irrep(parent_l=0, two_j=1, parity=parity, two_s=1),
            DoubleCoverO3Irrep(parent_l=1, two_j=3, parity=parity, two_s=1),   # j = 3/2 of a p shell
        ):
            two_pi = double_cover_o3_rotation(backend, axis, 2.0 * math.pi)
            four_pi = double_cover_o3_rotation(backend, axis, 4.0 * math.pi)
            inversion = double_cover_o3_inversion(backend)
            eye = torch.eye(backend.dim, dtype=torch.complex128)
            assert torch.allclose(two_pi, -eye, atol=1.0e-10, rtol=1.0e-10)
            assert torch.allclose(four_pi, eye, atol=1.0e-10, rtol=1.0e-10)
            assert torch.equal(inversion, parity * eye)


def test_integer_irrep_returns_to_identity_at_2pi():
    axis = torch.tensor([0.3, 0.5, -0.2], dtype=torch.float64)
    backend = DoubleCoverO3Irrep(parent_l=2, two_j=4, parity=1, two_s=0)
    eye = torch.eye(backend.dim, dtype=torch.complex128)
    assert torch.allclose(double_cover_o3_rotation(backend, axis, 2.0 * math.pi), eye, atol=1.0e-10, rtol=1.0e-10)
