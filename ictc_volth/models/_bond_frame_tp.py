"""Bond-aligned SO(2) contractions for the eager Hamiltonian graph TP.

At the bond axis the spherical harmonic has magnetic order zero. Each
magnetic order can therefore combine its angular paths into one channel
matrix. Reflection in the bond frame fixes the two real coordinates of
each nonzero order, allowing them to share that matrix.
"""

from bisect import bisect_left
from dataclasses import dataclass
from functools import lru_cache
from math import prod, sqrt

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ..backends.ictd_orbital import _harmonic_rotation_generator_cpu_f64, harmonic_values
from .hp_runtime import eager_launch_device


_WORKSPACE_BYTES = 128 * 2**20
_SMALL_CANONICAL_WORKSPACE_BYTES = 192 * 2**20
_FRAME_CACHE_BYTES = 192 * 2**20


@lru_cache(maxsize=None)
def _rotation_basis(l):
    """Magnetic basis and Fourier coefficients of the z/y rotations."""
    z = _harmonic_rotation_generator_cpu_f64(l, "z")
    y = _harmonic_rotation_generator_cpu_f64(l, "y")
    identity = torch.eye(2 * l + 1, dtype=torch.float64, device="cpu")
    reflection_even = (identity + (-1)**l * torch.matrix_exp(torch.pi * y)) / 2
    columns = []
    spectra = []
    for generator in (z, y):
        _, vectors = torch.linalg.eigh(1j * generator)
        scalar = vectors[:, l]
        axial = (scalar[:, None] * scalar.conj()).real
        coefficients = [axial]
        if generator is z:
            axis = axial[:, axial.diag().argmax()]
            columns.append(axis / axis.norm())
        for order in range(1, l + 1):
            vector = vectors[:, l + order]
            projector = vector[:, None] * vector.conj()
            cosine, sine = 2 * projector.real, 2 * projector.imag
            coefficients.extend((cosine, sine))
            if generator is z:
                even = reflection_even @ cosine @ reflection_even
                axis = even[:, even.diag().argmax()]
                axis = axis / axis.norm()
                columns.extend((axis, z @ axis / order))
        spectra.append(torch.stack(coefficients).transpose(1, 2))
    magnetic = torch.stack(columns, dim=1)
    return magnetic, spectra[0].flatten(1), (spectra[1] @ magnetic).flatten(1)


@lru_cache(maxsize=None)
def _rotation_matrices(l, device):
    _, z, y = _rotation_basis(l)
    return z.to(device=device, dtype=torch.float32), y.to(device=device, dtype=torch.float32)


@triton.jit(do_not_specialize=["N", "S0", "S1"])
def _phase_tables(V, Z, Y, FLAGS, N, S0, S1, L: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    valid = row < N
    x = tl.load(V + row * S0, valid, 0.0)
    y = tl.load(V + row * S0 + S1, valid, 0.0)
    z = tl.load(V + row * S0 + 2 * S1, valid, 0.0)
    # Check the raw bits before normalization, including subnormal values.
    bits = x.to(tl.int32, bitcast=True) | y.to(tl.int32, bitcast=True) | z.to(tl.int32, bitcast=True)
    zero = (bits & 0x7fffffff) == 0
    scale = tl.maximum(tl.abs(x), tl.maximum(tl.abs(y), tl.abs(z)))
    safe_scale = tl.where(scale > 0, scale, 1.0)
    x, y, z = x / safe_scale, y / safe_scale, z / safe_scale
    xy = tl.sqrt(x * x + y * y)
    norm = tl.sqrt(xy * xy + z * z)
    flag = tl.where(zero, 1, tl.where(scale * norm < EPS, -1, 0))
    tl.store(FLAGS + row, flag, valid)
    cos_phi = tl.where(xy > 0, x / xy, 1.0)
    sin_phi = tl.where(xy > 0, y / xy, 0.0)
    cos_theta = tl.where(norm > 0, z / norm, 1.0)
    sin_theta = tl.where(norm > 0, xy / norm, 0.0)
    phi_real = tl.full((BLOCK,), 1.0, tl.float32)
    phi_imag = tl.full((BLOCK,), 0.0, tl.float32)
    theta_real = tl.full((BLOCK,), 1.0, tl.float32)
    theta_imag = tl.full((BLOCK,), 0.0, tl.float32)
    width = 2 * L + 1
    tl.store(Z + row * width, 1.0, valid)
    tl.store(Y + row * width, 1.0, valid)
    for k in tl.static_range(1, L + 1):
        next_phi = phi_real * cos_phi - phi_imag * sin_phi
        phi_imag = phi_imag * cos_phi + phi_real * sin_phi
        phi_real = next_phi
        next_theta = theta_real * cos_theta - theta_imag * sin_theta
        theta_imag = theta_imag * cos_theta + theta_real * sin_theta
        theta_real = next_theta
        tl.store(Z + row * width + 2 * k - 1, phi_real, valid)
        tl.store(Z + row * width + 2 * k, phi_imag, valid)
        tl.store(Y + row * width + 2 * k - 1, theta_real, valid)
        tl.store(Y + row * width + 2 * k, theta_imag, valid)



class _BondFrames(dict):
    def __init__(self, bond, geometry, scales):
        super().__init__(bond)
        self.rotations, self.phases, self.zero_lookup, self.zero_indices = geometry
        self.scales = scales


def _rotation(z, y, l):
    width = 2 * l + 1
    z_coefficients, y_coefficients = _rotation_matrices(l, z.device)
    rz = (z[:, :width] @ z_coefficients).reshape(-1, width, width)
    ry = (y[:, :width] @ y_coefficients).reshape(-1, width, width)
    return torch.bmm(rz, ry)


def _stored_rank(vectors, lmax):
    row_bytes = vectors.shape[0] * vectors.element_size()
    matrix_widths = [(2 * l + 1)**2 for l in range(1, lmax + 1)]
    if row_bytes * sum(matrix_widths) <= _FRAME_CACHE_BYTES:
        return lmax
    # Keep the rotation phases and materialize larger matrices per TP tile.
    remaining = _FRAME_CACHE_BYTES - 2 * (2 * lmax + 1) * row_bytes
    for l, width in enumerate(matrix_widths, 1):
        remaining -= width * row_bytes
        if remaining < 0:
            return l - 1
    return lmax


def _frame_geometry(vectors, lmax, stored_rank, strict_self=None):
    rows = vectors.shape[0]
    z = vectors.new_empty(rows, 2 * lmax + 1)
    y = torch.empty_like(z)
    flags = torch.empty(rows, device=vectors.device, dtype=torch.int8)
    with eager_launch_device(vectors):
        _phase_tables[(triton.cdiv(rows, 256),)](
            vectors, z, y, flags, rows, *vectors.stride(), lmax,
            torch.finfo(vectors.dtype).eps * 1.001, 256, num_warps=4,
        )
    if strict_self is not None:
        # Only the graph's (i,i,0) entries have identically zero displacement.
        # A coincident pair of distinct atoms keeps the native Jacobian.
        flags.masked_fill_(strict_self.ne(flags > 0), -1)
    codes = flags.cpu().numpy()
    # The ordinary normalization clamps very short nonzero bonds.
    if (codes < 0).any():
        return None
    zero_indices = np.flatnonzero(codes > 0)
    lookup = np.full(rows, -1, dtype=np.int32)
    lookup[zero_indices] = np.arange(zero_indices.size, dtype=np.int32)
    zero_lookup = torch.as_tensor(lookup, device=vectors.device)
    rotations = {l: _rotation(z, y, l) for l in range(1, stored_rank + 1)}
    phases = None if stored_rank == lmax else (z, y)
    return rotations, phases, zero_lookup, zero_indices.tolist()


def with_bond_frames(backbone, vectors, bond, *, cache_owner=None, topology=None):
    from .hp_runtime import eager_cuda_fp32

    training = torch.is_grad_enabled()
    lmax = getattr(backbone, "_hp_training_frame_lmax" if training else "_hp_bond_frame_lmax", None)
    if vectors.requires_grad:
        if not training or topology is None:
            return bond
        lmax = getattr(backbone, "_hp_geometry_frame_lmax", None)
    if (
        lmax is None or (backbone.training and not training)
        or torch.are_deterministic_algorithms_enabled()
        or vectors.shape[0] < 2048 or not eager_cuda_fp32(vectors)
    ):
        return bond
    stored_rank = _stored_rank(vectors, lmax)
    if vectors.requires_grad:
        src, dst, shifts = topology
        strict_self = src.eq(dst) & shifts.eq(0).all(dim=-1)
        geometry = _frame_geometry(vectors, lmax, stored_rank, strict_self)
        if geometry is None:
            return bond
        framed = _BondFrames(bond, geometry, tuple(backbone.bond_component_scales))
        # The coordinate Function is explicitly differentiable in vectors.
        # Direction-dependent tables live for this call only.
        framed.vectors = vectors
        return framed
    phase_bytes = 2 * (2 * lmax + 1) * vectors.shape[0] * vectors.element_size()
    reuse_geometry = cache_owner is not None and not vectors.is_inference() and (
        stored_rank == lmax or phase_bytes <= _FRAME_CACHE_BYTES
    )
    if not reuse_geometry:
        if cache_owner is not None:
            cache_owner.__dict__.pop("_bond_frame_geometry", None)
        geometry = _frame_geometry(vectors, lmax, stored_rank)
    else:
        key = (
            lmax, stored_rank, vectors._version, vectors.data_ptr(),
            torch.cuda.current_stream(vectors.device).cuda_stream,
        )
        cached = getattr(cache_owner, "_bond_frame_geometry", None)
        if cached is not None and cached[0] is vectors and cached[1] == key:
            geometry = cached[2]
        else:
            cache_owner._bond_frame_geometry = None
            del cached
            geometry = _frame_geometry(vectors, lmax, stored_rank)
            cache_owner._bond_frame_geometry = (vectors, key, geometry)
    return bond if geometry is None else _BondFrames(bond, geometry, tuple(backbone.bond_component_scales))


def _axial_odd(carrier):
    l, parity = carrier
    return parity != (-1)**l


@lru_cache(maxsize=None)
def _magnetic_basis(carrier):
    basis = _rotation_basis(carrier[0])[0]
    if not _axial_odd(carrier):
        return basis
    # Swapping cosine and sine aligns reflection parity for axial carriers.
    result = basis.clone()
    result[:, 1::2] = basis[:, 2::2]
    result[:, 2::2] = -basis[:, 1::2]
    return result


@lru_cache(maxsize=None)
def _axis_harmonic(l):
    axis = torch.tensor([[0., 0., 1.]], dtype=torch.float64, device="cpu")
    return harmonic_values(l, axis, normalize=False).flatten() * sqrt(prod(range(1, 2 * l + 2, 2)))


def _axial_coefficients(source, rank, target, cg):
    axis = _axis_harmonic(rank)
    matrix = _magnetic_basis(source).T @ torch.einsum("j,ijm->im", axis, cg.double()) @ _magnetic_basis(target)
    same_order = torch.zeros_like(matrix)
    same_order[0, 0] = matrix[0, 0]
    coefficients = [float(matrix[0, 0])]
    for order in range(1, min(source[0], target[0]) + 1):
        i = 2 * order - 1
        value = (matrix[i, i] + matrix[i + 1, i + 1]) / 2
        same_order[i, i] = same_order[i + 1, i + 1] = value
        coefficients.append(float(value))
    if not torch.allclose(matrix, same_order, atol=1e-6, rtol=1e-6):
        return None
    return coefficients


def _slices(widths):
    result, start = {}, 0
    for key, width in widths.items():
        result[key] = slice(start, start + width)
        start += width
    return result, start


def _cpu_values(values):
    return [
        block.reshape(value.shape) for block, value in zip(
            torch.cat([value.flatten() for value in values]).cpu().split([value.numel() for value in values]),
            values, strict=True,
        )
    ]


@dataclass(frozen=True)
class _Bank:
    source_offset: int
    target_offset: int
    multiplicity: int
    weights: torch.Tensor
    zero_weights: torch.Tensor


@dataclass(frozen=True)
class _Plan:
    banks: tuple[_Bank, ...]
    source_width: int
    target_width: int
    source_groups: dict
    target_groups: dict


def _bank_slices(module):
    source_widths = {
        (stream, carrier): width for stream, widths in enumerate(module.input_stream_widths)
        for carrier, width in widths.items()
    }
    target_widths = dict(module.output_widths)
    if module.gate_width:
        target_widths[None] = module.gate_width
    for m in range(max(carrier[0] for carrier in module.output_widths) + 1):
        source, cin = _slices({key: width for key, width in source_widths.items() if key[1][0] >= m})
        target, cout = _slices({
            key: width for key, width in target_widths.items()
            if (m == 0 if key is None else key[0] >= m)
        })
        yield source, target, cin, cout


def _axis_paths(module, cgs, scales):
    paths = []
    for spec, cg in zip(module.path_specs, _cpu_values(cgs), strict=True):
        stream, source, rank, kind, target, scale = spec
        coefficients = _axial_coefficients(source, rank, target, cg)
        if coefficients is None:
            return None
        harmonic_scale = scales[rank] / sqrt(prod(range(1, 2 * rank + 2, 2)))
        paths.append(((stream, source), None if kind == "gate" else target, rank, coefficients, scale * harmonic_scale))
    return paths


def _layout(module, device, weights):
    banks, source_tables, target_tables = [], {}, {}
    source_offset = target_offset = gate_offset = 0
    for m, ((source, target, cin, cout), (weight, at_zero)) in enumerate(zip(_bank_slices(module), weights, strict=True)):
        multiplicity = 1 if m == 0 else 2
        banks.append(_Bank(source_offset, target_offset, multiplicity, weight, at_zero))
        for coordinate in range(multiplicity):
            for key, columns in source.items():
                source_tables.setdefault(key, []).append(
                    (source_offset, multiplicity * cin, coordinate * cin + columns.start)
                )
            for key, columns in target.items():
                if key is None:
                    gate_offset = columns.start
                else:
                    target_tables.setdefault(key, []).append(
                        (target_offset, multiplicity * cout, coordinate * cout + columns.start)
                    )
        source_offset += multiplicity * cin
        target_offset += multiplicity * cout

    source_groups = {}
    for (stream, carrier), rows in source_tables.items():
        table = torch.tensor(rows, device=device, dtype=torch.int32)
        source_groups.setdefault((carrier[0], len(rows)), []).append((stream, carrier, table))
    target_groups = {}
    radial_offset = 0
    for carrier, width in module.output_widths.items():
        l = carrier[0]
        table = torch.tensor(target_tables[carrier], device=device, dtype=torch.int32)
        target_groups.setdefault(l, []).append((carrier, table, gate_offset, radial_offset))
        gate_offset += width if l else 0
        radial_offset += width
    return _Plan(tuple(banks), source_offset, target_offset, source_groups, target_groups)


def _build_plan(module, cgs, device, scales):
    paths = _axis_paths(module, cgs, scales)
    if paths is None:
        return None
    products = _cpu_values(torch._foreach_mul(list(module.left_weights), list(module.right_weights)))
    products = [value * path[-1] for value, path in zip(products, paths, strict=True)]
    weights = []
    for m, (source, target, cin, cout) in enumerate(_bank_slices(module)):
        weight = torch.zeros((cin, cout), dtype=torch.float32, device="cpu")
        at_zero = torch.zeros_like(weight)
        for (src, dst, rank, coefficients, _), product in zip(paths, products, strict=True):
            if m < len(coefficients) and coefficients[m] != 0:
                weight[source[src], target[dst]].add_(product, alpha=coefficients[m])
                if rank == 0:
                    at_zero[source[src], target[dst]].add_(product, alpha=coefficients[m])
        weights.append((weight.to(device), at_zero.to(device)))
    return _layout(module, device, weights)


@torch.inference_mode(False)
@torch.no_grad()
def _live_plan(module, cgs, device, scales):
    """Recompose trainable weights on-device, sharing only the CG layout."""
    from ._bond_frame_training import _weight_map

    mapping = _weight_map(module, device, scales, cgs)
    if mapping is None:
        return None
    products = torch._foreach_mul(list(module.left_weights), list(module.right_weights))
    matrices, _ = mapping.compose(torch.cat([p.flatten() for p in products]))
    return matrices


def _plan(module, device, scales):
    # Fused optimizers can update parameters without changing their version.
    # In particular eval() and no_grad() do not imply permanently frozen
    # weights. Reuse their topology, never their effective channel matrices.
    if not module.path_specs:
        return None
    cgs = tuple(getattr(module, f"cg_{index}") for index in range(len(module.path_specs)))
    params = (*module.left_weights, *module.right_weights)
    tensors = (*params, *cgs)
    if any(tensor.is_inference() for tensor in tensors):
        return None
    if any(p.requires_grad for p in params):
        module.__dict__.pop("_bond_frame_plan", None)
        module.__dict__.pop("_hp_torque_plan", None)
        return _live_plan(module, cgs, device, scales)
    versions = tuple((tensor._version, tensor.data_ptr()) for tensor in tensors)
    key = device, torch.cuda.current_stream(device).cuda_stream, scales, versions
    cached = getattr(module, "_bond_frame_plan", None)
    if cached is not None and cached[0] == key and all(a is b for a, b in zip(cached[1], tensors, strict=True)):
        return cached[2]
    plan = _build_plan(module, cgs, device, scales)
    module._bond_frame_plan = (key, tensors, plan)
    return plan


@triton.jit(do_not_specialize=["E", "S0", "S1", "S2", "C", "M", "Z", "FIRST_ZERO"])
def _rotate_pack(
    X, R, INDEX, TABLE, PACK, ZERO_PACK, ZERO_LOOKUP, E, S0, S1, S2, C, M, Z, FIRST_ZERO,
    D: tl.constexpr, TILE_M: tl.constexpr, TILE_E: tl.constexpr, TILE_C: tl.constexpr,
    INDEXED: tl.constexpr, AXIAL_ODD: tl.constexpr,
):
    edge = (tl.program_id(0) * TILE_E + tl.arange(0, TILE_E)).to(tl.int64)
    channel = tl.program_id(1) * TILE_C + tl.arange(0, TILE_C)
    magnetic = tl.arange(0, TILE_M)
    row = tl.load(INDEX + edge, edge < E, 0) if INDEXED else edge
    valid = (edge[:, None] < E) & (channel[None, :] < C)
    feature = X + row[:, None] * S0 + channel[None, :] * S1
    if D == 1:
        value = tl.load(feature, valid, 0)[:, None, :]
    else:
        local = tl.where(magnetic == 0, 0, tl.where(magnetic % 2 == 1, magnetic + 1, magnetic - 1)) if AXIAL_ODD else magnetic
        value = tl.full((TILE_E, TILE_M, TILE_C), 0, tl.float32)
        for k in tl.static_range(D):
            coefficient = tl.load(
                R + (edge[:, None] * D + k) * D + local[None, :],
                (edge[:, None] < E) & (magnetic[None, :] < M), 0,
            )
            x = tl.load(feature + k * S2, valid, 0)
            value += x[:, None, :] * coefficient[:, :, None]
        if AXIAL_ODD:
            value = tl.where((magnetic[None, :, None] > 0) & (magnetic[None, :, None] % 2 == 0), -value, value)
    base = tl.load(TABLE + magnetic * 3, magnetic < M, 0).to(tl.int64)
    stride = tl.load(TABLE + magnetic * 3 + 1, magnetic < M, 0)
    offset = tl.load(TABLE + magnetic * 3 + 2, magnetic < M, 0)
    column = offset[None, :, None] + channel[None, None, :]
    valid_output = valid[:, None, :] & (magnetic[None, :, None] < M)
    target = PACK + base[None, :, None] * E + edge[:, None, None] * stride[None, :, None]
    tl.store(target + column, value, valid_output)
    if Z > 0:
        zero_row = tl.load(ZERO_LOOKUP + edge, edge < E, -1) - FIRST_ZERO
        target_zero = ZERO_PACK + base[None, :, None] * Z + zero_row[:, None, None] * stride[None, :, None]
        tl.store(target_zero + column, value, valid_output & (zero_row[:, None, None] >= 0))


@triton.jit(do_not_specialize=["E", "C", "GATE_OFFSET", "GATE_STRIDE", "Z", "FIRST_ZERO"])
def _unpack_rotate(
    PACK, ZERO_PACK, ZERO_LOOKUP, R, TABLE, OUT, RADIAL, E, C,
    GATE_OFFSET, GATE_STRIDE, RADIAL_OFFSET, RADIAL_STRIDE, Z, FIRST_ZERO,
    D: tl.constexpr, TILE_M: tl.constexpr, TILE_E: tl.constexpr, TILE_C: tl.constexpr,
    AXIAL_ODD: tl.constexpr, WITH_RADIAL: tl.constexpr,
):
    edge = (tl.program_id(0) * TILE_E + tl.arange(0, TILE_E)).to(tl.int64)
    channel = tl.program_id(1) * TILE_C + tl.arange(0, TILE_C)
    magnetic = tl.arange(0, TILE_M)
    valid = (edge[:, None] < E) & (channel[None, :] < C)
    zero_row = tl.full((TILE_E,), -1, tl.int32)
    if Z > 0:
        zero_row = tl.load(ZERO_LOOKUP + edge, edge < E, -1) - FIRST_ZERO
    value = tl.full((TILE_E, TILE_M, TILE_C), 0, tl.float32)
    for k in tl.static_range(D):
        base = tl.load(TABLE + k * 3).to(tl.int64)
        stride = tl.load(TABLE + k * 3 + 1)
        offset = tl.load(TABLE + k * 3 + 2)
        inputs = tl.where(
            zero_row[:, None] >= 0,
            ZERO_PACK + base * Z + zero_row[:, None] * stride,
            PACK + base * E + edge[:, None] * stride,
        )
        x = tl.load(inputs + offset + channel[None, :], valid, 0)
        if D == 1:
            value = x[:, None, :]
        else:
            local = (0 if k == 0 else (k + 1 if k % 2 else k - 1)) if AXIAL_ODD else k
            coefficient = tl.load(
                R + (edge[:, None] * D + magnetic[None, :]) * D + local,
                (edge[:, None] < E) & (magnetic[None, :] < D), 0,
            )
            if AXIAL_ODD and (k > 0 and k % 2 == 0):
                x = -x
            value += x[:, None, :] * coefficient[:, :, None]
    if D > 1:
        gates = tl.where(
            zero_row[:, None] >= 0,
            ZERO_PACK + zero_row[:, None] * GATE_STRIDE,
            PACK + edge[:, None] * GATE_STRIDE,
        )
        gate = tl.load(gates + GATE_OFFSET + channel[None, :], valid, 0)
        value *= tl.sigmoid(gate)[:, None, :]
    elif AXIAL_ODD:
        value = libdevice.tanh(value)
    else:
        value *= tl.sigmoid(value)
    if WITH_RADIAL:
        weight = tl.load(
            RADIAL + edge[:, None] * RADIAL_STRIDE + RADIAL_OFFSET + channel[None, :], valid, 0,
        )
        value *= weight[:, None, :]
    target = OUT + (edge[:, None, None] * D + magnetic[None, :, None]) * C + channel[None, None, :]
    tl.store(target, value, valid[:, None, :] & (magnetic[None, :, None] < D))


@triton.jit(do_not_specialize=["E", "Z", "FIRST_ZERO", "STRIDES", "CHANNELS"])
def _pack_group(
    X, STRIDES, CHANNELS, INDEX, TABLES, R, PACK, ZERO_PACK, ZERO_LOOKUP, E, Z, FIRST_ZERO,
    D: tl.constexpr, M: tl.constexpr, TM: tl.constexpr, TE: tl.constexpr, TC: tl.constexpr,
    INDEXED: tl.constexpr, ODD: tl.constexpr,
):
    group = tl.program_id(2)
    for i in tl.static_range(len(X)):
        if group == i:
            s0, s1, s2 = STRIDES[i]
            _rotate_pack(
                X[i], R, INDEX[i], TABLES[i], PACK, ZERO_PACK, ZERO_LOOKUP, E, s0, s1, s2, CHANNELS[i], M,
                Z, FIRST_ZERO, D, TM, TE, TC, ((INDEXED >> i) & 1) != 0, ((ODD >> i) & 1) != 0,
            )


@triton.jit(do_not_specialize=["E", "Z", "FIRST_ZERO", "CHANNELS", "GATES", "RADIAL_OFFSETS", "GATE_STRIDE", "RADIAL_STRIDE"])
def _unpack_group(
    PACK, ZERO_PACK, ZERO_LOOKUP, R, TABLES, OUTS, RADIAL, E, CHANNELS, GATES, GATE_STRIDE,
    RADIAL_OFFSETS, RADIAL_STRIDE, Z, FIRST_ZERO,
    D: tl.constexpr, TM: tl.constexpr, TE: tl.constexpr, TC: tl.constexpr,
    ODD: tl.constexpr, WITH_RADIAL: tl.constexpr,
):
    group = tl.program_id(2)
    for i in tl.static_range(len(OUTS)):
        if group == i:
            _unpack_rotate(
                PACK, ZERO_PACK, ZERO_LOOKUP, R, TABLES[i], OUTS[i], RADIAL, E, CHANNELS[i],
                GATES[i], GATE_STRIDE, RADIAL_OFFSETS[i], RADIAL_STRIDE, Z, FIRST_ZERO,
                D, TM, TE, TC, ((ODD >> i) & 1) != 0, WITH_RADIAL,
            )


def _tile_shape(channels, components, rows):
    c = min(32, triton.next_power_of_2(channels))
    m = triton.next_power_of_2(components)
    e = max(1, 2048 // (c * m))
    return (triton.cdiv(rows, e), triton.cdiv(channels, c)), (m, e, c)


def _gemms(plan, source, target, count, *, at_zero=False):
    for bank in plan.banks:
        cin, cout = bank.weights.shape
        rows = count * bank.multiplicity
        result = target.narrow(0, count * bank.target_offset, rows * cout).view(rows, cout)
        if not cin:
            result.zero_()
            continue
        values = source.narrow(0, count * bank.source_offset, rows * cin).view(rows, cin)
        weights = bank.zero_weights if at_zero else bank.weights
        torch.mm(values, weights, out=result)


def _tile_rotations(bond, tile, ranks):
    rotations = {0: None}
    for l in ranks:
        if l in bond.rotations:
            rotations[l] = bond.rotations[l][tile]
        else:
            z, y = bond.phases
            rotations[l] = _rotation(z[tile], y[tile], l)
    return rotations


def _tile_span(module, sample, plan, rows, *, workspace=None):
    row_bytes = (plan.source_width + plan.target_width) * sample.element_size()
    if workspace is None:
        workspace = _WORKSPACE_BYTES
        if rows <= 65536 and getattr(module, "_hp_canonical_frame_tiles", False):
            workspace = _SMALL_CANONICAL_WORKSPACE_BYTES
    span = min(rows, max(1, workspace // row_bytes))
    if span < rows and span >= 128:
        span = span // 128 * 128
    return span


def _source_groups(plan, streams):
    for (l, magnetic), group in plan.source_groups.items():
        yield (
            l, magnetic, tuple(stream for stream, _, _ in group),
            tuple(streams[stream][carrier] for stream, carrier, _ in group),
            tuple(table for _, _, table in group),
            sum((stream < 2) << i for i, (stream, _, _) in enumerate(group)),
            sum(_axial_odd(carrier) << i for i, (_, carrier, _) in enumerate(group)),
        )


def _pack_tile(groups, rotations, source, zero_source, zero_lookup, indices, tile, count, zero_count, first):
    for l, magnetic, streams, features, tables, indexed, odd in groups:
        blocks = tuple(x[tile] if stream == 2 else x for x, stream in zip(features, streams, strict=True))
        channels = tuple(x.shape[1] for x in features)
        grid, tiles = _tile_shape(max(channels), magnetic, count)
        _pack_group[(*grid, len(blocks))](
            blocks, tuple(x.stride() for x in blocks), channels,
            tuple(indices[stream % 2] for stream in streams), tables,
            source if l == 0 else rotations[l], source, zero_source, zero_lookup, count, zero_count, first,
            2 * l + 1, magnetic, *tiles, indexed, odd, num_warps=4,
        )


def _tiles(plan, bond, rows, span):
    ranks = sorted(({l for l, _ in plan.source_groups} | plan.target_groups.keys()) - {0})
    first = 0
    for start in range(0, rows, span):
        stop = min(rows, start + span)
        tile = slice(start, stop)
        last = bisect_left(bond.zero_indices, stop, first)
        yield tile, stop - start, _tile_rotations(bond, tile, ranks), bond.zero_lookup[tile], first, last - first
        first = last


def frame_graph_tp(module, streams, bond, src, dst, *, radial_weights=None, plan=None, workspace=None):
    """Return gated TP carriers, or let the ordinary banked path run."""
    if plan is None:
        plan = _plan(module, src.device, bond.scales)
        if plan is None:
            return None
    sample = next(iter(streams[2].values()))
    rows = src.numel()
    outputs = {
        carrier: sample.new_empty(rows, 2 * carrier[0] + 1, width)
        for carrier, width in module.output_widths.items()
    }
    span = _tile_span(module, sample, plan, rows, workspace=workspace)
    source = sample.new_empty(span * plan.source_width)
    target = sample.new_empty(span * plan.target_width)
    gate_stride = plan.banks[0].weights.shape[1]
    source_groups = tuple(_source_groups(plan, streams))
    target_groups = []
    for l, group in plan.target_groups.items():
        target_groups.append((
            l, tuple(outputs[carrier] for carrier, _, _, _ in group),
            tuple(table for _, table, _, _ in group),
            tuple(gate for _, _, gate, _ in group), tuple(offset for _, _, _, offset in group),
            sum(_axial_odd(carrier) << i for i, (carrier, _, _, _) in enumerate(group)),
        ))
    with eager_launch_device(sample):
        for tile, count, rotations, zero_lookup, first, zero_count in _tiles(plan, bond, rows, span):
            indices = src[tile], dst[tile]
            zero_source = sample.new_empty(zero_count * plan.source_width) if zero_count else source
            zero_target = sample.new_empty(zero_count * plan.target_width) if zero_count else target
            _pack_tile(source_groups, rotations, source, zero_source, zero_lookup, indices, tile, count, zero_count, first)
            _gemms(plan, source, target, count)
            if zero_count:
                _gemms(plan, zero_source, zero_target, zero_count, at_zero=True)
            radial = target if radial_weights is None else radial_weights[tile]
            for l, blocks, tables, gates, radial_offsets, odd in target_groups:
                degree = 2 * l + 1
                channels = tuple(x.shape[2] for x in blocks)
                grid, tiles = _tile_shape(max(channels), degree, count)
                rotation = target if l == 0 else rotations[l]
                _unpack_group[(*grid, len(blocks))](
                    target, zero_target, zero_lookup, rotation, tables, tuple(x[tile] for x in blocks),
                    radial, count, channels, gates, gate_stride, radial_offsets, radial.stride(0),
                    zero_count, first, degree, *tiles, odd, radial_weights is not None, num_warps=4,
                )
    return {carrier: output.transpose(1, 2) for carrier, output in outputs.items()}
