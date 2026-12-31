"""Coordinate adjoint for fixed-CG indexed graph tensor products.

This module is loaded only for opt-in geometric gradients. The layout matches
_banked_graph_tp._pack and _projected_sum. The same angular map can appear in
several source, destination and edge paths. Accumulate their contributions
before applying its constant CG transpose, retaining gradients with respect to
every input spherical harmonic. No Cartesian displacement is reconstructed.
"""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["E", "NODE_WIDTH", "EDGE_WIDTH", "BOND_WIDTH", "OUT_WIDTH"])
def _angular_adjoint(
    GRAD, NODE, EDGE, SRC, DST, PATHS, ANGULAR_GRAD, E,
    NODE_WIDTH, EDGE_WIDTH, BOND_WIDTH, OUT_WIDTH,
    PROJECTED: tl.constexpr, M: tl.constexpr,
    ROWS: tl.constexpr, C_TILE: tl.constexpr, K_TILE: tl.constexpr, M_TILE: tl.constexpr,
):
    path = tl.program_id(1)
    stream = tl.load(PATHS + path * 6)
    offset = tl.load(PATHS + path * 6 + 1)
    channels = tl.load(PATHS + path * 6 + 2)
    components = tl.load(PATHS + path * 6 + 3)
    angular = tl.load(PATHS + path * 6 + 4)
    column = tl.load(PATHS + path * 6 + 5)
    stride = column if PROJECTED else channels
    first = tl.program_id(2) * K_TILE
    if first < components:
        row = (tl.program_id(0) * ROWS + tl.arange(0, ROWS)).to(tl.int64)
        k = first + tl.arange(0, K_TILE)
        m = tl.arange(0, M_TILE)
        if stream == 2:
            x = EDGE + row * EDGE_WIDTH
        elif stream == 0:
            node = tl.load(SRC + row, row < E, 0)
            x = NODE + node * NODE_WIDTH
        else:
            node = tl.load(DST + row, row < E, 0)
            x = NODE + node * NODE_WIDTH
        x = x[:, None] + offset + k[None, :] * stride
        g = (row[:, None] * M + m[None, :]) * OUT_WIDTH + (0 if PROJECTED else column)
        values = tl.full((ROWS, K_TILE, M_TILE), 0, tl.float32)
        for start in range(0, channels, C_TILE):
            c = start + tl.arange(0, C_TILE)
            valid = (row[:, None, None] < E) & (c[None, None, :] < channels)
            feature = tl.load(
                x[:, :, None] + c[None, None, :], valid & (k[None, :, None] < components), 0,
            )
            gradient = tl.load(
                GRAD + g[:, :, None] + c[None, None, :], valid & (m[None, :, None] < M), 0,
            )
            values += tl.sum(feature[:, :, None, :] * gradient[:, None, :, :], axis=3)
        dst = row[:, None, None] * BOND_WIDTH + angular + k[None, :, None] * M + m[None, None, :]
        mask = (row[:, None, None] < E) & (k[None, :, None] < components) & (m[None, None, :] < M)
        tl.atomic_add(ANGULAR_GRAD + dst, values, mask, sem="relaxed")


def add_bond_gradient(bank, result, maps, gradient, node, edge, src, dst):
    """Add a tile's harmonic adjoint. Reuse maps after the feature adjoint."""
    channels = min(32, triton.next_power_of_2(bank.max_channels))
    inputs = min(4, triton.next_power_of_2(bank.max_input))
    outputs = triton.next_power_of_2(bank.magnetic)
    rows = max(1, 2048 // (channels * inputs * outputs))
    grid = (triton.cdiv(src.numel(), rows), len(bank.paths), triton.cdiv(bank.max_input, inputs))
    with torch.cuda.device(result.device):
        _angular_adjoint[grid](
            gradient.contiguous(), node, edge, src, dst, bank.metadata, maps.zero_(), src.numel(),
            node.shape[1], edge.shape[1], maps.shape[1], bank.width, bank.projected, bank.magnetic,
            rows, channels, inputs, outputs, num_warps=4, enable_fp_fusion=True,
        )
        result.addmm_(maps, bank.cg.T)
