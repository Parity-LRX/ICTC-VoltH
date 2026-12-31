"""Exact execution specialization for already-admitted direct-head indices."""
from __future__ import annotations

import torch


class PreparedDirectGroupContraction:
    """Fixed index plan, NOT cached geometry features or learned coefficients.

    Each specification contains (carrier, bank_shape, edge_rows, channels,
    complex_width, output_rows, norms). Validate the integer topology once;
    the hot path still performs the original complex normalization and
    fixed-basis GEMM. The caller owns invalidation when topology, shell
    layout, device, dtype, or normalization buffers change.
    """

    def __init__(self, specifications, basis, *, batch_size, matrix_shape):
        if not specifications or basis.ndim != 2 or basis.requires_grad or batch_size < 0:
            raise ValueError("nonempty fixed direct contraction plan required")
        if len(matrix_shape) != 2 or basis.shape[1] != matrix_shape[0]*matrix_shape[1]:
            raise ValueError("flat basis and output matrix layout differ")
        self.basis, self.batch_size, self.matrix_shape = basis, batch_size, tuple(matrix_shape)
        self.parts = []
        columns = 0
        for carrier, shape, rows, channels, width, output_rows, norms in specifications:
            if (len(shape) != 3 or shape[1] < 2*width or width < 1 or rows.ndim != 1 or
                    channels.ndim != 2 or channels.shape[0] != rows.numel() or
                    output_rows.shape != rows.shape or norms.shape != (channels.shape[1],) or
                    norms.requires_grad or any(x.dtype != torch.long for x in (rows, channels, output_rows)) or
                    any(x.device != basis.device for x in (rows, channels, output_rows, norms))):
                raise ValueError("admitted fixed row/channel/norm layout required")
            if (not bool(((rows >= 0) & (rows < shape[0])).all()) or
                    not bool(((channels >= 0) & (channels < width)).all()) or
                    not bool(((output_rows >= 0) & (output_rows < batch_size)).all()) or
                    output_rows.unique().numel() != output_rows.numel()):
                raise ValueError("invalid or duplicate direct plan output/index rows")
            if not bool(torch.isfinite(norms).all()):
                raise ValueError("finite fixed path norms required")
            identity = torch.equal(output_rows, torch.arange(batch_size, device=output_rows.device))
            # Clone metadata so later caller-side index mutation cannot alter
            # an already admitted plan. No carrier values are retained.
            self.parts.append((carrier, tuple(shape), rows[:, None].clone(), channels.clone(),
                               (channels+width).clone(), output_rows.clone(), norms.clone(), identity))
            columns += channels.shape[1]*shape[2]
        if columns != basis.shape[0]:
            raise ValueError("coefficient and flat basis dimensions differ")

    def __call__(self, banks):
        coefficients = []
        for carrier, shape, rows, real_channels, imaginary_channels, output_rows, norms, identity in self.parts:
            bank = banks[carrier]
            if (tuple(bank.shape) != shape or bank.device != self.basis.device or bank.is_complex() or
                    bank.dtype != norms.dtype):
                raise ValueError("direct bank changed after fixed plan admission")
            selected = torch.complex(bank[rows, real_channels], bank[rows, imaginary_channels])
            if not identity:
                selected = selected.new_zeros((self.batch_size, shape[2], real_channels.shape[1])).index_copy(
                    0, output_rows, selected.permute(0, 2, 1)).permute(0, 2, 1)
            # Keep normalization separate from the basis: fusing it into
            # that basis would change float32 multiplication/reduction order.
            coefficients.append((selected*norms[None, :, None]).reshape(self.batch_size, real_channels.shape[1]*shape[2]))
        matrix = torch.cat(coefficients, dim=1).to(self.basis.dtype)
        return (matrix@self.basis).reshape(self.batch_size, *self.matrix_shape)


def select_reference_direct_channels(bank, directed_rows, channels, *, complex_width):
    """Select row AND channel before expanding orbital-pair coefficient data.

    bank[E,C,q] -> selected[B,paths,q], instead of first materializing
    bank[directed_rows] with shape[B,C,q]. The decoder's admitted channel
    plan supplies nonnegative in-range indices; no magnetic components are
    mixed and no parameters, paths, or mathematical operations are dropped.
    Advanced indexing supports a strided bank without flattening/copying it.
    """
    if (bank.ndim != 3 or bank.is_complex() or directed_rows.ndim != 1 or channels.ndim != 2 or
            channels.shape[0] != directed_rows.numel() or directed_rows.dtype != torch.long or channels.dtype != torch.long or
            complex_width < 1 or bank.shape[1] < 2*complex_width):
        raise ValueError("admitted real edge bank and aligned row/channel index layout required")
    # Advanced indexing normally wraps negative indices. Preserve the
    # legacy gather/index_select fail-closed behavior instead of reading a
    # different physical channel if an invalid plan reaches this boundary.
    rows = torch.where((directed_rows >= 0) & (directed_rows < bank.shape[0]), directed_rows, bank.shape[0])[:, None]
    channels = torch.where((channels >= 0) & (channels < complex_width), channels, bank.shape[1])
    real = bank[rows, channels]
    imaginary = bank[rows, channels+complex_width]
    return torch.complex(real, imaginary)
