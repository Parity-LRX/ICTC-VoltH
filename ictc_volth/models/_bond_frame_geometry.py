"""Coordinate derivative of a frozen O(3) tensor product in the bond frame.

For an equivariant map o = T(x, r), an infinitesimal rotation gives

    d_r L[J r] = <grad_o, J o> - <grad_x, J x>.

Use the two transverse generators in the frame where r points along +z.
The third derivative is zero and radial derivatives flow through the
existing filters. Project back to Cartesian vectors without differentiating
Euler angles. The formulas remain regular at both poles. Strict self edges
have exactly zero angular derivative and retain the model's l=0 interaction.
"""

from collections import defaultdict
from dataclasses import dataclass
import math

import numpy as np
import torch
import triton
import triton.language as tl

from ..backends.ictd_orbital import harmonic_values
from ._bond_frame_tp import (
    _axial_odd,
    _bank_slices,
    _gemms,
    _magnetic_basis,
    _pack_tile,
    _plan,
    _rotation,
    _source_groups,
    _tile_shape,
    _tile_span,
    _tiles,
    frame_graph_tp,
)
from ._bond_frame_training import _replay, _source_adjoint, _streams, _target_adjoint
from .hp_runtime import _generators, eager_launch_device


# This path needs the unmodified packed values in addition to their gradients.
# The scratch size stays bounded regardless of the number of atom pairs.
_WORKSPACE_BYTES = 96 * 2**20


@dataclass(frozen=True)
class _Terms:
    indices: torch.Tensor
    coefficients: torch.Tensor


@dataclass(frozen=True)
class _TorquePlan:
    source: _Terms | None
    target: _Terms | None
    transverse: torch.Tensor
    cartesian: torch.Tensor


def _terms(module, plan, device, *, source):
    """Pack the nonzero entries above the diagonal of the two skew generators."""
    offsets = defaultdict(list)
    widths = {}
    for bank, (src, dst, cin, cout) in zip(plan.banks, _bank_slices(module), strict=True):
        base = bank.source_offset if source else bank.target_offset
        channels = cin if source else cout
        for key, block in (src if source else dst).items():
            if key is None:
                continue  # Scalar gates have zero angular momentum.
            widths[key] = block.stop - block.start
            for i in range(bank.multiplicity):
                offsets[key].append((base, channels * bank.multiplicity, block.start + i * channels))
    columns, values = [], []
    for key, table in offsets.items():
        carrier = key[1] if source else key
        rank = carrier[0]
        if not rank:
            continue
        assert len(table) == 2 * rank + 1
        basis = _magnetic_basis(carrier)
        generators = basis.T @ _generators(rank)[:2] @ basis
        generators = .5 * (generators - generators.transpose(-1, -2))
        # Column vectors transform by the transpose of the polynomial
        # generators. For row features the transformed rows are x @ G.
        for i, row in enumerate(table):
            for j in range(i + 1, len(table)):
                coefficient = generators[:, i, j]
                if float(coefficient.abs().max()) < 1.e-11:
                    continue
                width = widths[key]
                entries = np.tile(np.array((*row, *table[j]), dtype=np.int32), (width, 1))
                channels = np.arange(width, dtype=np.int32)
                entries[:, 2] += channels
                entries[:, 5] += channels
                columns.append(entries)
                values.append(np.broadcast_to(coefficient.numpy(), (width, 2)))
    if not columns:
        return None
    return _Terms(
        torch.as_tensor(np.ascontiguousarray(np.concatenate(columns).T), device=device),
        torch.as_tensor(np.ascontiguousarray(np.concatenate(values).T, dtype=np.float32), device=device),
    )


@torch.inference_mode(False)
@torch.no_grad()
def _torque_plan(module, plan, device):
    stream = torch.cuda.current_stream(device).cuda_stream
    cached = getattr(module, "_hp_torque_plan", None)
    if cached is not None and cached[0] is plan and cached[1] == stream:
        return cached[2]
    eye = torch.eye(3, dtype=torch.float64, device="cpu")
    to_basis = harmonic_values(1, eye, normalize=False)
    if not torch.allclose(to_basis.T @ to_basis, eye, rtol=0., atol=1.e-12):
        return None
    # For angular moment (a,b,0), the local tangential gradient of the unit
    # direction is (b,-a,0). Convert from Cartesian to the rank-one frame.
    cross_z = eye[[1, 0]].clone()
    cross_z[0].neg_()
    transverse = cross_z @ to_basis @ _magnetic_basis((1, -1))
    result = _TorquePlan(
        _terms(module, plan, device, source=True),
        _terms(module, plan, device, source=False),
        transverse.to(device=device, dtype=torch.float32),
        to_basis.T.contiguous().to(device=device, dtype=torch.float32),
    )
    module._hp_torque_plan = plan, stream, result
    return result


@triton.jit(do_not_specialize=["E", "P"])
def _moment(X, DX, INDEX, COEF, OUT, E, P, ROWS: tl.constexpr, WIDTH: tl.constexpr):
    row = (tl.program_id(0) * ROWS + tl.arange(0, ROWS)).to(tl.int64)
    t = tl.program_id(1) * WIDTH + tl.arange(0, WIDTH)
    valid = t < P
    ia = tl.load(INDEX + t, valid, 0).to(tl.int64) * E + tl.load(INDEX + 2 * P + t, valid, 0)
    ib = tl.load(INDEX + 3 * P + t, valid, 0).to(tl.int64) * E + tl.load(INDEX + 5 * P + t, valid, 0)
    stride_a = tl.load(INDEX + P + t, valid, 0)
    stride_b = tl.load(INDEX + 4 * P + t, valid, 0)
    a = ia[None, :] + row[:, None] * stride_a[None, :]
    b = ib[None, :] + row[:, None] * stride_b[None, :]
    mask = (row[:, None] < E) & valid[None, :]
    diff = tl.load(X + a, mask, 0.) * tl.load(DX + b, mask, 0.)
    diff -= tl.load(X + b, mask, 0.) * tl.load(DX + a, mask, 0.)
    x = tl.sum(diff * tl.load(COEF + t, valid, 0.)[None, :], axis=1)
    y = tl.sum(diff * tl.load(COEF + P + t, valid, 0.)[None, :], axis=1)
    offset = (tl.program_id(1) * E + row) * 2
    tl.store(OUT + offset, x, row < E)
    tl.store(OUT + offset + 1, y, row < E)


def _moment_sum(terms, x, dx, n):
    if terms is None:
        return 0.
    columns = terms.indices.shape[1]
    width = min(256, triton.next_power_of_2(columns))
    rows = max(1, 1024 // width)
    groups = triton.cdiv(columns, width)
    partial = x.new_empty(groups, n, 2)
    _moment[(triton.cdiv(n, rows), groups)](
        x, dx, terms.indices, terms.coefficients, partial, n, columns, rows, width, num_warps=4,
    )
    return partial[0] if groups == 1 else partial.sum(dim=0)


def _transpose_gemms(plan, source_grad, target_grad, count, *, at_zero=False):
    """Apply W-transpose in each magnetic block. The weights are frozen."""
    for bank in plan.banks:
        matrix = bank.zero_weights if at_zero else bank.weights
        cin, cout = matrix.shape
        if not cin:
            continue
        rows = count * bank.multiplicity
        dy = target_grad.narrow(0, count * bank.target_offset, rows * cout).view(rows, cout)
        dx = source_grad.narrow(0, count * bank.source_offset, rows * cin).view(rows, cin)
        torch.mm(dy, matrix.T, out=dx)


def _cartesian_gradient(tables, moment, rotation, vectors, lookup):
    local = moment @ tables.transverse
    spherical = torch.bmm(rotation, local.unsqueeze(-1)).squeeze(-1)
    xyz = spherical @ tables.cartesian
    nonzero = lookup.lt(0).unsqueeze(-1)
    radius = vectors.norm(dim=-1, keepdim=True)
    # Excluded short nonzero directions are dispatched to the angular TP.
    return torch.where(nonzero, xyz / radius.clamp_min(torch.finfo(radius.dtype).eps), 0.)


def _coordinate_adjoint(module, plan, tables, bond, keys, features, src, dst, vectors, radial, gradients):
    carriers = dict(zip(module.output_widths, gradients, strict=True))
    gate_active = any(c[0] and grad is not None for c, grad in carriers.items())
    active = {
        (2 if stream == 2 else 0, source)
        for stream, source, _, kind, target, _ in module.path_specs
        if (gate_active if kind == "gate" else carriers[target] is not None)
    }
    dx = {
        key: a.new_zeros(a.shape[0], a.shape[2], a.shape[1])
        for key, a in zip(keys, features, strict=True) if a.requires_grad and key in active
    }
    span = _tile_span(module, vectors, plan, src.numel(), workspace=_WORKSPACE_BYTES)
    source = vectors.new_empty(span * plan.source_width)
    target = vectors.new_empty(span * plan.target_width)
    dsource = torch.empty_like(source)
    saved = torch.empty_like(target)
    dv = torch.empty_like(vectors)
    gate_stride = plan.banks[0].weights.shape[1]
    groups = tuple(_source_groups(plan, _streams(features, keys)))
    dr = torch.empty_like(radial) if radial is not None and radial.requires_grad else None
    radial_stride = radial.stride(0) if radial is not None else 0
    with eager_launch_device(vectors):
        for tile, count, rotations, lookup, first, zeros in _tiles(plan, bond, src.numel(), span):
            indices = src[tile], dst[tile]
            zero_source = vectors.new_empty(zeros * plan.source_width) if zeros else source
            zero_target = vectors.new_empty(zeros * plan.target_width) if zeros else target
            _pack_tile(groups, rotations, source, zero_source, lookup, indices, tile, count, zeros, first)
            _gemms(plan, source, target, count)
            if zeros:
                _gemms(plan, zero_source, zero_target, zeros, at_zero=True)
            # The target adjoint works in place. Retain the local tensor
            # before activation for the angular derivative. l=0 and gates
            # do not rotate, so their nonlinearities need no angular term.
            length = count * plan.target_width
            saved[:length].copy_(target[:length])
            for l, group in plan.target_groups.items():
                d = 2 * l + 1
                for carrier, table, gate, radial_col in group:
                    grad = carriers[carrier]
                    block = target if grad is None else grad[tile]
                    channels = module.output_widths[carrier]
                    grid, tiles = _tile_shape(channels, d, count)
                    _target_adjoint[grid](
                        block, target, zero_target, lookup, target if not l else rotations[l], table,
                        target if radial is None else radial[tile], target if dr is None else dr[tile],
                        count, channels, *(block.stride() if grad is not None else (0, 0, 0)),
                        gate, gate_stride, zeros, first, radial_col, radial_stride, d, *tiles,
                        _axial_odd(carrier), grad is not None, radial is not None, dr is not None, num_warps=4,
                    )
            _transpose_gemms(plan, dsource, target, count)
            if zeros:
                _transpose_gemms(plan, zero_source, zero_target, zeros, at_zero=True)
            # Both terms are evaluated per directed edge, before accumulating
            # the local node adjoints back into the source/destination atoms.
            moment = _moment_sum(tables.target, saved, target, count)
            moment = moment - _moment_sum(tables.source, source, dsource, count)
            rotation = rotations.get(1)
            if rotation is None:
                if 1 in bond.rotations:
                    rotation = bond.rotations[1][tile]
                else:
                    z, y = bond.phases
                    rotation = _rotation(z[tile], y[tile], 1)
            dv[tile] = _cartesian_gradient(tables, moment, rotation, vectors[tile], lookup)
            for (l, magnetic), group in plan.source_groups.items():
                d = 2 * l + 1
                for stream, carrier, table in group:
                    grad = dx.get((2 if stream == 2 else 0, carrier))
                    if grad is None:
                        continue
                    block = grad[tile] if stream == 2 else grad
                    channels = grad.shape[2]
                    grid, tiles = _tile_shape(channels, d, count)
                    _source_adjoint[grid](
                        block, dsource, zero_source, lookup, dsource if not l else rotations[l], table,
                        indices[stream % 2], count, channels, zeros, first, d, magnetic, *tiles,
                        _axial_odd(carrier), stream < 2, num_warps=4,
                    )
    feature_grads = tuple(dx[key].transpose(1, 2) if key in dx else None for key in keys)
    return dv, dr, *feature_grads


def _higher_order(module, frozen, bond, keys, features, src, dst, vectors, radial, gradients):
    # These input views must remain independent for a local partial
    # derivative, even though they originate from the same coordinates.
    vectors = vectors.view_as(vectors)
    radial = None if radial is None else radial.view_as(radial)
    features = tuple(a.view_as(a) for a in features)
    zero = bond.zero_lookup.ge(0).unsqueeze(-1)
    safe = torch.where(zero, vectors.new_tensor([1., 0., 0.]), vectors)
    harmonics = {}
    for l, scale in enumerate(bond.scales):
        values = scale * harmonic_values(l, safe, normalize=True)
        harmonics[l] = (torch.where(zero, 0., values) if l else values).unsqueeze(-2)
    # Use the original differentiable TP for double backward. No derivative
    # passes through the phase convention or the discrete frame tables.
    n = len(module.path_specs)
    products = [(a * b).to(vectors) for a, b in zip(frozen[:n], frozen[n:2 * n], strict=True)]
    out = _replay(module, _streams(features, keys), products, harmonics, frozen[2 * n:], src, dst, radial)
    selected = [(y, dy) for y, dy in zip(out.values(), gradients, strict=True)
                if dy is not None and y.requires_grad]
    inputs = (vectors, radial, *features)
    if not selected:
        return (None,) * len(inputs)
    needed = tuple(x for x in inputs if x is not None and x.requires_grad)
    grads = iter(torch.autograd.grad(
        tuple(y for y, _ in selected), needed, tuple(dy for _, dy in selected),
        allow_unused=True, create_graph=True,
    ))
    return tuple(next(grads) if x is not None and x.requires_grad else None for x in inputs)


class _GeometryFrameTP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, module, plan, tables, bond, keys, src, dst, vectors, radial, *features):
        output = frame_graph_tp(
            module, _streams(features, keys), bond, src, dst, radial_weights=radial,
            plan=plan, workspace=_WORKSPACE_BYTES,
        )
        ctx.set_materialize_grads(False)
        ctx.module, ctx.plan, ctx.tables, ctx.bond, ctx.keys = module, plan, tables, bond, keys
        # Save the frozen factors and coupling tables as well, by path: higher derivatives are those of the forward pass, and a
        # change in place since then is an error.
        frozen = *module.left_weights, *module.right_weights, *(getattr(module, f"cg_{k}") for k in range(len(module.path_specs)))
        ctx.save_for_backward(src, dst, vectors, radial, *features, *frozen)
        return tuple(output.values())

    @staticmethod
    def backward(ctx, *gradients):
        src, dst, vectors, radial, *saved = ctx.saved_tensors
        features = saved[:len(ctx.keys)]
        args = ctx.bond, ctx.keys, features, src, dst, vectors, radial, gradients
        if torch.is_grad_enabled():
            result = _higher_order(ctx.module, saved[len(ctx.keys):], *args)
        else:
            result = _coordinate_adjoint(ctx.module, ctx.plan, ctx.tables, *args)
        return None, None, None, None, None, None, None, *result


def geometry_frame_graph_tp(module, streams, bond, src, dst, *, radial_weights=None):
    """Frozen-directional TP for MD. Return None for the general CG adjoint.

    The bond harmonics are those of bond.vectors: whatever else they depend on gets no gradient here.
    """
    if not module.path_specs or streams[0] is not streams[1]:
        return None
    if radial_weights is not None and not radial_weights.is_contiguous():
        return None
    # A DataParallel replica keeps its weights as plain tensors, which parameters() does not list.
    if any(p.requires_grad for p in (*module.parameters(), *module.left_weights, *module.right_weights)):
        return None
    # A truncated input magnetic table can lose the derivative from the
    # adjacent order even when the forward value is exact.
    max_source = max(c[0] for widths in module.input_stream_widths for c in widths)
    max_output = max(c[0] for c in module.output_widths)
    if max_source > max_output or max_output == 0:
        return None
    plan = _plan(module, src.device, bond.scales)
    if plan is None:
        return None
    tables = _torque_plan(module, plan, src.device)
    if tables is None:
        return None
    keys = tuple((s, c) for s in (0, 2) for c in module.input_stream_widths[s])
    features = tuple(streams[s][c] for s, c in keys)
    output = _GeometryFrameTP.apply(
        module, plan, tables, bond, keys, src, dst, bond.vectors, radial_weights, *features,
    )
    return dict(zip(module.output_widths, output, strict=True))
