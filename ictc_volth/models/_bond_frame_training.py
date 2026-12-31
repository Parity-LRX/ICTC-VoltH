"""Live channel matrices and adjoints for the eager bond-frame tensor product."""

from dataclasses import dataclass, replace

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ._banked_graph_tp import _FactorPlan, _FactorProducts
from ._bond_frame_tp import (
    _Plan,
    _axial_odd,
    _axis_paths,
    _bank_slices,
    _gemms,
    _layout,
    _pack_tile,
    _source_groups,
    _tile_shape,
    _tile_span,
    _tiles,
    frame_graph_tp,
)
from .hp_runtime import eager_launch_device


_TRAINING_WORKSPACE_BYTES = 512 * 2**20


@dataclass(frozen=True)
class _WeightMap:
    template: _Plan
    factors: _FactorPlan
    sizes: tuple[int, ...]
    products: torch.Tensor
    destinations: torch.Tensor
    coefficients: torch.Tensor

    def compose(self, products):
        size = sum(self.sizes)
        flat = products.new_zeros(2 * size)
        flat.index_add_(0, self.destinations, products.index_select(0, self.products) * self.coefficients)
        regular, zero = flat[:size], flat[size:]
        banks = tuple(
            replace(bank, weights=w.view_as(bank.weights), zero_weights=z.view_as(bank.zero_weights))
            for bank, w, z in zip(self.template.banks, regular.split(self.sizes), zero.split(self.sizes), strict=True)
        )
        return replace(self.template, banks=banks), flat

    def pullback(self, gradients):
        result = gradients.new_zeros(sum(self.factors.sizes))
        return result.index_add_(
            0, self.products, gradients.index_select(0, self.destinations) * self.coefficients,
        )


def _build_weight_map(module, cgs, scales, device):
    paths = _axis_paths(module, cgs, scales)
    if paths is None:
        return None
    factors = _FactorPlan.prepare(module, device)
    product_slices = np.split(np.arange(sum(factors.sizes), dtype=np.int32), np.cumsum(factors.sizes)[:-1])
    shapes = [(cin, cout) for _, _, cin, cout in _bank_slices(module)]
    sizes = tuple(cin * cout for cin, cout in shapes)
    total = sum(sizes)
    products, destinations, coefficients = [], [], []
    offset = 0
    for m, (source, target, cin, cout) in enumerate(_bank_slices(module)):
        cells = np.arange(offset, offset + sizes[m], dtype=np.int32).reshape(cin, cout)
        for (src, dst, rank, values, scale), indices in zip(paths, product_slices, strict=True):
            if m >= len(values) or values[m] == 0:
                continue
            dest = cells[source[src], target[dst]].reshape(-1)
            coef = np.full(indices.size, scale * values[m], dtype=np.float32)
            products.append(indices)
            destinations.append(dest)
            coefficients.append(coef)
            if rank == 0:
                products.append(indices)
                destinations.append(dest + total)
                coefficients.append(coef)
        offset += sizes[m]
    # Only the shapes of these tensors are used. Each forward supplies fresh weights.
    empty_banks = [(torch.empty(shape, device="meta"), torch.empty(shape, device="meta")) for shape in shapes]
    return _WeightMap(
        _layout(module, device, empty_banks), factors, sizes,
        torch.as_tensor(np.concatenate(products), device=device),
        torch.as_tensor(np.concatenate(destinations), device=device),
        torch.as_tensor(np.concatenate(coefficients), device=device),
    )


@torch.no_grad()
def _weight_map(module, device, scales, cgs):
    # Discard weights materialized during an earlier frozen evaluation.
    # Re-entering training can change them without bumping their version.
    module.__dict__.pop("_bond_frame_plan", None)
    module.__dict__.pop("_hp_torque_plan", None)
    key = device, torch.cuda.current_stream(device).cuda_stream, scales, tuple(
        (cg._version, cg.data_ptr()) for cg in cgs
    )
    cached = getattr(module, "_training_frame_plan", None)
    if cached is None or cached[0] != key or any(a is not b for a, b in zip(cached[1], cgs, strict=True)):
        cached = key, cgs, _build_weight_map(module, cgs, scales, device)
        module._training_frame_plan = cached
    return cached[2]


@triton.jit(do_not_specialize=[
    "E", "C", "S0", "S1", "S2", "GATE", "GATE_STRIDE", "Z", "FIRST", "RADIAL_COL", "RADIAL_STRIDE",
])
def _target_adjoint(
    GRAD, TARGET, ZERO_TARGET, LOOKUP, R, TABLE, RADIAL, D_RADIAL, E, C, S0, S1, S2,
    GATE, GATE_STRIDE, Z, FIRST, RADIAL_COL, RADIAL_STRIDE,
    D: tl.constexpr, TM: tl.constexpr, TE: tl.constexpr, TC: tl.constexpr, ODD: tl.constexpr, ACTIVE: tl.constexpr,
    WITH_RADIAL: tl.constexpr, WRITE_RADIAL_GRAD: tl.constexpr,
):
    edge = (tl.program_id(0) * TE + tl.arange(0, TE)).to(tl.int64)
    ch = tl.program_id(1) * TC + tl.arange(0, TC)
    m = tl.arange(0, TM)
    valid = (edge[:, None] < E) & (ch[None, :] < C)
    zero = tl.full((TE,), -1, tl.int32)
    if Z > 0:
        zero = tl.load(LOOKUP + edge, edge < E, -1) - FIRST
    use_zero = zero >= 0
    base = tl.load(TABLE + m * 3, m < D, 0).to(tl.int64)
    stride = tl.load(TABLE + m * 3 + 1, m < D, 0)
    col = tl.load(TABLE + m * 3 + 2, m < D, 0)[None, :, None] + ch[None, None, :]
    normal = TARGET + base[None, :, None] * E + edge[:, None, None] * stride[None, :, None] + col
    special = ZERO_TARGET + base[None, :, None] * Z + zero[:, None, None] * stride[None, :, None] + col
    valid_m = valid[:, None, :] & (m[None, :, None] < D)
    value = tl.full((TE, TM, TC), 0., tl.float32)
    radial_col = edge[:, None] * RADIAL_STRIDE + RADIAL_COL + ch[None, :]
    radial_grad = tl.full((TE, TC), 0., tl.float32)
    weight = tl.full((TE, TC), 1., tl.float32)
    if ACTIVE:
        if WITH_RADIAL:
            weight = tl.load(RADIAL + radial_col, valid, 0.)
        g = GRAD + edge[:, None] * S0 + ch[None, :] * S1
        if D == 1:
            value = tl.load(g, valid, 0.)[:, None, :]
        else:
            local = tl.where(m == 0, 0, tl.where(m % 2 == 1, m + 1, m - 1)) if ODD else m
            for k in tl.static_range(D):
                coefficient = tl.load(
                    R + (edge[:, None] * D + k) * D + local[None, :],
                    (edge[:, None] < E) & (m[None, :] < D), 0.,
                )
                value += tl.load(g + k * S2, valid, 0.)[:, None, :] * coefficient[:, :, None]
            if ODD:
                value = tl.where((m[None, :, None] > 0) & (m[None, :, None] % 2 == 0), -value, value)
        raw = tl.load(tl.where(use_zero[:, None, None], special, normal), valid_m, 0.)
    if D > 1:
        gate = TARGET + edge[:, None] * GATE_STRIDE + GATE + ch[None, :]
        zero_gate = ZERO_TARGET + zero[:, None] * GATE_STRIDE + GATE + ch[None, :]
        dgate = tl.full((TE, TC), 0., tl.float32)
        if ACTIVE:
            sigma = tl.sigmoid(tl.load(tl.where(use_zero[:, None], zero_gate, gate), valid, 0.))
            radial_grad = tl.sum(value * raw, axis=1) * sigma
            dgate = radial_grad * (1. - sigma) * weight
            value *= (sigma * weight)[:, None, :]
        tl.store(gate, tl.where(use_zero[:, None], 0., dgate), valid)
        if Z > 0:
            tl.store(zero_gate, dgate, valid & use_zero[:, None])
    elif ACTIVE:
        if ODD:
            tanh = libdevice.tanh(raw)
            if WRITE_RADIAL_GRAD:
                radial_grad = tl.sum(value * tanh, axis=1)
            value *= 1. - tanh * tanh
        else:
            sigma = tl.sigmoid(raw)
            if WRITE_RADIAL_GRAD:
                radial_grad = tl.sum(value * raw * sigma, axis=1)
            value *= sigma * (1. + raw * (1. - sigma))
        value *= weight[:, None, :]
    if WRITE_RADIAL_GRAD:
        tl.store(D_RADIAL + radial_col, radial_grad, valid)
    tl.store(normal, tl.where(use_zero[:, None, None], 0., value), valid_m)
    if Z > 0:
        tl.store(special, value, valid_m & use_zero[:, None, None])


@triton.jit(do_not_specialize=["E", "C", "Z", "FIRST"])
def _source_adjoint(
    GRAD, SOURCE, ZERO_SOURCE, LOOKUP, R, TABLE, INDEX, E, C, Z, FIRST,
    D: tl.constexpr, M: tl.constexpr, TM: tl.constexpr, TE: tl.constexpr, TC: tl.constexpr,
    ODD: tl.constexpr, INDEXED: tl.constexpr,
):
    edge = (tl.program_id(0) * TE + tl.arange(0, TE)).to(tl.int64)
    ch = tl.program_id(1) * TC + tl.arange(0, TC)
    physical = tl.arange(0, TM)
    valid = (edge[:, None] < E) & (ch[None, :] < C)
    zero = tl.full((TE,), -1, tl.int32)
    if Z > 0:
        zero = tl.load(LOOKUP + edge, edge < E, -1) - FIRST
    value = tl.full((TE, TM, TC), 0., tl.float32)
    for k in tl.static_range(M):
        base = tl.load(TABLE + k * 3).to(tl.int64)
        stride = tl.load(TABLE + k * 3 + 1)
        col = tl.load(TABLE + k * 3 + 2) + ch[None, :]
        normal = SOURCE + base * E + edge[:, None] * stride + col
        special = ZERO_SOURCE + base * Z + zero[:, None] * stride + col
        x = tl.load(tl.where(zero[:, None] >= 0, special, normal), valid, 0.)
        if D == 1:
            value = x[:, None, :]
        else:
            local = (0 if k == 0 else (k + 1 if k % 2 else k - 1)) if ODD else k
            coef = tl.load(
                R + (edge[:, None] * D + physical[None, :]) * D + local,
                (edge[:, None] < E) & (physical[None, :] < D), 0.,
            )
            if ODD and (k > 0 and k % 2 == 0):
                x = -x
            value += coef[:, :, None] * x[:, None, :]
    row = tl.load(INDEX + edge, edge < E, 0) if INDEXED else edge
    out = GRAD + (row[:, None, None] * D + physical[None, :, None]) * C + ch[None, None, :]
    valid_d = valid[:, None, :] & (physical[None, :, None] < D)
    if INDEXED:
        tl.atomic_add(out, value, valid_d, sem="relaxed")
    else:
        tl.store(out, value, valid_d)


def _matrix_adjoint(plan, source, target, count, gradients, *, at_zero=False):
    for bank, grad in zip(plan.banks, gradients, strict=True):
        weight = bank.zero_weights if at_zero else bank.weights
        cin, cout = weight.shape
        if not cin:
            continue
        rows = count * bank.multiplicity
        inputs = source.narrow(0, count * bank.source_offset, rows * cin).view(rows, cin)
        outputs = target.narrow(0, count * bank.target_offset, rows * cout).view(rows, cout)
        grad.addmm_(inputs.T, outputs)
        torch.mm(outputs, weight.T, out=inputs)


def _streams(features, keys):
    node, edge = {}, {}
    for (stream, carrier), value in zip(keys, features, strict=True):
        (edge if stream == 2 else node)[carrier] = value
    return node, node, edge


def _replay(module, streams, products, bond, cgs, src, dst, radial):
    """The gated TP by plain differentiable operations, of the given channel matrices and coupling tables: those saved in the
    forward pass, whatever the module holds by now."""
    out = dict.fromkeys(module.output_widths)
    gate = None
    for (stream, carrier, rank, kind, target, scale), product, cg in zip(
        module.path_specs, products, cgs, strict=True,
    ):
        x = streams[stream][carrier]
        if stream < 2:
            x = x.index_select(0, (src, dst)[stream])
        coupling = torch.einsum("ej,ijm->eim", bond[rank].squeeze(1), cg.to(x))
        coupled = torch.einsum("eci,eim->ecm", x, coupling)
        value = scale * torch.einsum("ecm,co->eom", coupled, product)
        if kind == "gate":
            gate = value if gate is None else gate + value
        else:
            out[target] = value if out[target] is None else out[target] + value
    sample = next(iter(streams[2].values()))
    for carrier, width in module.output_widths.items():
        if out[carrier] is None:
            out[carrier] = sample.new_zeros(src.numel(), width, 2 * carrier[0] + 1)
    if gate is None and module.gate_width:
        gate = sample.new_zeros(src.numel(), module.gate_width, 1)
    out = module._activate_paths(out, gate)
    if radial is not None:
        for carrier, weight in zip(out, radial.split(tuple(module.output_widths.values()), dim=1), strict=True):
            out[carrier] = out[carrier] * weight.unsqueeze(-1)
    return out


def _higher_order(module, keys, features, products, bond, cgs, src, dst, radial, gradients):
    # Keep the derivative of each input slot independent if two slots alias.
    features = tuple(value.view_as(value) for value in features)
    products = tuple(value.view_as(value) for value in products)
    radial = None if radial is None else radial.view_as(radial)
    out = _replay(module, _streams(features, keys), products, bond, cgs, src, dst, radial)
    selected = [
        (value, grad) for value, grad in zip(out.values(), gradients, strict=True)
        if grad is not None and value.requires_grad
    ]
    inputs = (radial, *features, *products)
    if not selected:
        return (None,) * len(inputs)
    needed = tuple(value for value in inputs if value is not None and value.requires_grad)
    derivatives = iter(torch.autograd.grad(
        tuple(value for value, _ in selected), needed, tuple(grad for _, grad in selected),
        allow_unused=True, create_graph=True,
    ))
    return tuple(next(derivatives) if value is not None and value.requires_grad else None for value in inputs)


class _BondFrameTP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, module, mapping, bond, cgs, keys, src, dst, radial, *values):
        n = len(keys)
        features, products = values[:n], values[n:]
        plan, weights = mapping.compose(torch.cat([value.flatten() for value in products]))
        streams = _streams(features, keys)
        result = frame_graph_tp(
            module, streams, bond, src, dst, radial_weights=radial, plan=plan,
            workspace=_TRAINING_WORKSPACE_BYTES,
        )
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(src, dst, weights, radial, *values, *cgs, *bond.values())
        ctx.bond = bond
        ctx.num_values = len(values)
        ctx.module, ctx.mapping, ctx.plan, ctx.keys = module, mapping, plan, keys
        return tuple(result.values())

    @staticmethod
    def backward(ctx, *gradients):
        src, dst, weights, radial, *saved = ctx.saved_tensors
        module, mapping, plan, keys = ctx.module, ctx.mapping, ctx.plan, ctx.keys
        bond = ctx.bond
        features, products = saved[:len(keys)], saved[len(keys):ctx.num_values]
        if torch.is_grad_enabled():
            stop = ctx.num_values + len(module.path_specs)
            grad_inputs = _higher_order(
                module, keys, features, products, dict(zip(bond, saved[stop:], strict=True)),
                saved[ctx.num_values:stop], src, dst, radial, gradients,
            )
        else:
            streams = _streams(features, keys)
            grad_inputs = _adjoint(
                module, mapping, plan, streams, bond, keys, features, products, src, dst, weights, radial, gradients,
            )
        return None, None, None, None, None, None, None, *grad_inputs


def _adjoint(module, mapping, plan, streams, bond, keys, features, products, src, dst, weights, radial, gradients):
    carriers = dict(zip(module.output_widths, gradients, strict=True))
    gate_active = any(key[0] and grad is not None for key, grad in carriers.items())
    active = {
        (2 if stream == 2 else 0, source)
        for stream, source, _, kind, target, _ in module.path_specs
        if (gate_active if kind == "gate" else carriers[target] is not None)
    }
    dx = {
        key: x.new_zeros(x.shape[0], x.shape[2], x.shape[1])
        for key, x in zip(keys, features, strict=True) if x.requires_grad and key in active
    }
    dw = torch.zeros_like(weights)
    total = sum(mapping.sizes)
    normal_grad, zero_grad = (
        tuple(block.view_as(bank.weights) for bank, block in zip(plan.banks, flat.split(mapping.sizes), strict=True))
        for flat in (dw[:total], dw[total:])
    )
    rows = src.numel()
    sample = features[-1]
    span = _tile_span(module, sample, plan, rows, workspace=_TRAINING_WORKSPACE_BYTES)
    source = sample.new_empty(span * plan.source_width)
    target = sample.new_empty(span * plan.target_width)
    gate_stride = plan.banks[0].weights.shape[1]
    source_groups = tuple(_source_groups(plan, streams))
    radial_grad = torch.empty_like(radial) if radial is not None and radial.requires_grad else None
    radial_stride = radial.stride(0) if radial is not None else 0
    with eager_launch_device(sample):
        for tile, count, rotations, lookup, first, zeros in _tiles(plan, bond, rows, span):
            indices = src[tile], dst[tile]
            zero_source = sample.new_empty(zeros * plan.source_width) if zeros else source
            zero_target = sample.new_empty(zeros * plan.target_width) if zeros else target
            _pack_tile(source_groups, rotations, source, zero_source, lookup, indices, tile, count, zeros, first)
            _gemms(plan, source, target, count)
            if zeros:
                _gemms(plan, zero_source, zero_target, zeros, at_zero=True)
            for l, group in plan.target_groups.items():
                d = 2 * l + 1
                for carrier, table, gate, radial_col in group:
                    grad = carriers[carrier]
                    block = target if grad is None else grad[tile]
                    channels = module.output_widths[carrier]
                    grid, tiles = _tile_shape(channels, d, count)
                    _target_adjoint[grid](
                        block, target, zero_target, lookup, target if not l else rotations[l], table,
                        target if radial is None else radial[tile], target if radial_grad is None else radial_grad[tile],
                        count, channels, *(block.stride() if grad is not None else (0, 0, 0)),
                        gate, gate_stride, zeros, first, radial_col, radial_stride, d, *tiles,
                        _axial_odd(carrier), grad is not None, radial is not None, radial_grad is not None, num_warps=4,
                    )
            _matrix_adjoint(plan, source, target, count, normal_grad)
            if zeros:
                _matrix_adjoint(plan, zero_source, zero_target, zeros, zero_grad, at_zero=True)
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
                        block, source, zero_source, lookup, source if not l else rotations[l], table,
                        indices[stream % 2], count, channels, zeros, first, d, magnetic, *tiles,
                        _axial_odd(carrier), stream < 2, num_warps=4,
                    )
    del source, target
    feature_grads = tuple(dx[key].transpose(1, 2) if key in dx else None for key in keys)
    product_grads = tuple(
        grad.view_as(value) if value.requires_grad and (gate_active if kind == "gate" else carriers[output] is not None) else None
        for grad, value, (_, _, _, kind, output, _) in zip(
            mapping.pullback(dw).split(mapping.factors.sizes), products, module.path_specs, strict=True,
        )
    )
    return (radial_grad, *feature_grads, *product_grads)


def training_frame_graph_tp(module, streams, bond, src, dst, *, radial_weights=None):
    if not module.path_specs or streams[0] is not streams[1]:
        return None
    if radial_weights is not None and not radial_weights.is_contiguous():
        return None
    cgs = tuple(getattr(module, f"cg_{index}") for index in range(len(module.path_specs)))
    if any(cg.requires_grad or cg.is_inference() for cg in cgs) or any(value.requires_grad for value in bond.values()):
        return None
    mapping = _weight_map(module, src.device, bond.scales, cgs)
    if mapping is None:
        return None
    keys = tuple((stream, carrier) for stream in (0, 2) for carrier in module.input_stream_widths[stream])
    features = tuple(streams[stream][carrier] for stream, carrier in keys)
    products = _FactorProducts.apply(mapping.factors, *module.left_weights, *module.right_weights)
    output = _BondFrameTP.apply(module, mapping, bond, cgs, keys, src, dst, radial_weights, *features, *products)
    return dict(zip(module.output_widths, output, strict=True))
