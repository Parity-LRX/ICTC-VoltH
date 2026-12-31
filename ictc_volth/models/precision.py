from __future__ import annotations

import torch
import torch.nn as nn


def complex_dtype_for_real(dtype: torch.dtype) -> torch.dtype:
    if dtype == torch.float32:
        return torch.complex64
    if dtype == torch.float64:
        return torch.complex128
    raise TypeError("scientific model precision must be float32 or float64")


def cast_module_scientific_precision(
    module: nn.Module,
    real_dtype: torch.dtype,
    *,
    device: torch.device | str | None = None,
) -> nn.Module:
    """Cast real and complex state without discarding imaginary components.

    ``nn.Module.to(dtype=torch.float64)`` casts complex buffers to real and
    therefore destroys the imaginary part of double-cover CG/matrix bases.
    This helper maps float32/complex64 together and float64/complex128
    together while leaving integer and boolean state discrete.
    """
    complex_dtype = complex_dtype_for_real(real_dtype)
    resolved_device = None if device is None else torch.device(device)

    def convert(value: torch.Tensor) -> torch.Tensor:
        target_dtype = (
            complex_dtype
            if torch.is_complex(value)
            else real_dtype
            if value.is_floating_point()
            else value.dtype
        )
        return value.to(device=resolved_device, dtype=target_dtype)

    return module._apply(convert)


__all__ = [
    "cast_module_scientific_precision",
    "complex_dtype_for_real",
]
