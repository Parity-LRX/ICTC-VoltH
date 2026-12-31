from __future__ import annotations

import torch
import torch.nn as nn

from ictc_volth.models import (
    cast_module_scientific_precision,
)


class _MixedPrecisionState(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([1.0], dtype=torch.float32))
        self.register_buffer(
            "complex_basis",
            torch.tensor([1.0 + 2.0j], dtype=torch.complex64),
        )
        self.register_buffer("indices", torch.tensor([3], dtype=torch.long))


def test_scientific_precision_cast_preserves_complex_basis() -> None:
    module = cast_module_scientific_precision(
        _MixedPrecisionState(), torch.float64
    )
    assert module.weight.dtype == torch.float64
    assert module.complex_basis.dtype == torch.complex128
    assert module.complex_basis.imag.item() == 2.0
    assert module.indices.dtype == torch.long
