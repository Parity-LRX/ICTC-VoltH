from __future__ import annotations

import hashlib
import math
import os
import time
from typing import Any, Dict, List, Mapping, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ictc_volth.models.reference_direct_gather import (
    PreparedDirectGroupContraction, select_reference_direct_channels,
)

# Geometry cutoffs whose full-O(3) Fusion layout constants (Gaussian128
# spacing, per-l edge-multiplicity padding, scale banks) have passed the
# constructor-level validation battery.  Any other value fails closed.  The DeepH-reference layout takes
# any cutoff: only its Gaussian grids and envelopes depend on it.
VALIDATED_LAYOUT_CUTOFFS_ANGSTROM = (7.2, 8.0)

from ictc_volth.backends import (
    DoubleCoverO3Irrep,
    build_double_cover_o3_cg,
    build_double_cover_o3_matrix_basis,
    flush_matrix_basis_disk_cache,
    orbital_spinor_basis,
)
from ictc_volth.backends.ictd_orbital import (
    ABACUS_AO_CONVENTION,
    abacus_spherical_to_ictd_transform,
    harmonic_values,
    openmx_to_pyscf_perm,
    openmx_spherical_to_ictd_transform,
    pyscf_spherical_to_ictd_transform,
)
from ictc_volth.data.electronic_state import (
    ELECTRONIC_STATE_CONDITION_DIM,
    electronic_state_condition_tensor,
)
from ictc_volth.data.periodic import (
    ZERO_SHIFT,
    cell_matrix,
    cell_shift_tensor,
    is_periodic_sample,
    is_zero_shift,
    normalize_cell_shift,
    pair_key,
    periodic_displacement,
    reverse_pair_meta,
    reverse_pair_key,
)
from ictc_volth.data.schema import select_block_pairs, target_key_name
from ictc_volth.models.shared_norm import EPS as SHARED_RMS_EPS, shared_rms
from ictc_volth.models.ictd_layers import (
    Carrier,
    _build_equivariant_norm,
    _lookup_dense_edge_index_table,
    ICTDEdgeUpdateBlock,
    OrbitalIrrepTensorProduct,
    ParityAwareEquivariantRMSNorm,
    PathParityAwareLinearSO3,
    PathPreservingLinearSO3,
    ShellPairLatentMP,
    SpeciesAwareLinearSO3,
    StandaloneE3NNStyleLinearSO3,
    StandaloneEquivariantChannelLinearSO3Rect,
    StandaloneICTDBridgeUFusionMixBlockSO3,
    StandaloneICTDBridgeUProductBasisBlockSO3,
    StandaloneICTDPureUContraction,
    StandaloneICTDPureUFusionMixBlockSO3,
    StandaloneICTDPureUProductBasisBlockSO3,
    _merge_carrier_flat,
    _merge_flat_irreps,
    _integer_orbital_cg_cpu_f64,
    _split_carrier_flat,
    _split_flat_irreps,
    carrier_total_dim,
    make_o3_carriers,
)
from ictc_volth.models.hamiltonian_blocks import (
    AOGroupIndexer,
    BatchedOperatorBundle,
    PackedBlockPrediction,
    PackedBlockPredictionGroup,
    assemble_hermitian_blocks,
    assemble_periodic_k_matrix,
    baseline_from_sample,
    block_hamiltonian_loss,
    extract_pair_block,
    hamiltonian_loss,
    hermitian_error,
    resolve_baseline_kind,
    resolve_shift_mode,
    target_from_sample,
)


# Explicit one-body spin-operator carrier.  The geometry trunk remains an
# integer-O(3) network keyed by ``Carrier == (J, parity)`` because its inputs
# are only coordinates and atomic species.  At the Hamiltonian boundary the
# multiplicity space has additional physical structure: orbital rank L and
# spin-operator rank S_op (0 for the identity branch, 1 for the Pauli-vector
# branch) are coupled to total J.  Keep that structure as an explicit label
# instead of treating all equal-(J, parity) copies as anonymous channels.
# Fields are ``(orbital_l, two_s_op, two_j, parity)``.
SpinOperatorCarrier = Tuple[int, int, int, int]


def _format_o3_carrier(carrier: Carrier) -> str:
    l_value, parity = carrier
    return f"{int(l_value)}{'e' if int(parity) > 0 else 'o'}"


def _parse_final_node_carrier_spec(
    spec: str | None,
    *,
    channels_by_l: List[int] | Tuple[int, ...],
    max_l: int,
) -> Dict[Carrier, int] | None:
    """Parse a ragged final-node carrier specification.

    ``None``/empty/``none`` disables completion.  ``auto`` is represented by
    a ``None`` return value so the caller can resolve it against the actual
    input carrier sets.  Explicit entries use ``<l><e|o>[:channels]``, for
    example ``1e:32,2o:16``.  Width defaults to ``channels_by_l[l]``.
    """

    text = "" if spec is None else str(spec).strip().lower()
    if text in {"", "none"}:
        return {}
    if text == "auto":
        return None
    resolved: Dict[Carrier, int] = {}
    for raw_entry in text.split(","):
        entry = raw_entry.strip()
        if not entry:
            raise ValueError(
                "final node carrier specification contains an empty entry"
            )
        label, separator, width_text = entry.partition(":")
        if len(label) < 2 or label[-1] not in {"e", "o"}:
            raise ValueError(
                "final node carriers must use <l><e|o>[:channels], "
                f"got {raw_entry!r}"
            )
        try:
            l_value = int(label[:-1])
        except ValueError as exc:
            raise ValueError(
                f"invalid angular momentum in final node carrier {raw_entry!r}"
            ) from exc
        if not 0 <= l_value <= int(max_l):
            raise ValueError(
                f"final node carrier l={l_value} is outside 0..{int(max_l)}"
            )
        parity = 1 if label[-1] == "e" else -1
        carrier = (l_value, parity)
        if carrier in resolved:
            raise ValueError(
                f"duplicate final node carrier {_format_o3_carrier(carrier)}"
            )
        if separator:
            try:
                width = int(width_text)
            except ValueError as exc:
                raise ValueError(
                    f"invalid channel width in final node carrier {raw_entry!r}"
                ) from exc
        else:
            width = int(channels_by_l[l_value])
        if width < 1:
            raise ValueError(
                f"final node carrier {raw_entry!r} must have positive channels"
            )
        resolved[carrier] = width
    return resolved


def _carrier_reachable_through_reference_tp(
    carrier: Carrier,
    input_stream_widths: List[Dict[Carrier, int]],
    *,
    bond_lmax: int,
) -> bool:
    """Return whether the reference node TP has a physical path to carrier."""

    l_out, p_out = (int(carrier[0]), int(carrier[1]))
    for stream_widths in input_stream_widths:
        for l_in, p_in in stream_widths:
            for bond_l in range(int(bond_lmax) + 1):
                bond_parity = 1 if bond_l % 2 == 0 else -1
                if int(p_in) * bond_parity != p_out:
                    continue
                if abs(int(l_in) - bond_l) <= l_out <= int(l_in) + bond_l:
                    return True
    return False


def _compact_shell_zeta_indices(
    basis_blocks: List[Dict[str, Any]],
) -> Tuple[int, ...]:
    """Return a lossless, zero-based radial-shell index within each ``(atom, l)``.

    ABACUS stores the seven Bi/Te shells with global shell ids (three s,
    two p, two d).  Using those ids directly makes every CG path allocate an
    8x8 bank even though no angular-momentum sector has more than three
    radial copies.  The order of ``basis_blocks`` is the AO basis order, so
    counting shells independently for every atom and ``l`` gives a one-to-one
    ``zeta`` label without merging any target shell.
    """

    next_zeta: Dict[Tuple[int, int], int] = {}
    indices: List[int] = []
    for block in basis_blocks:
        key = (
            int(block.get("atom_index", -1)),
            int(block.get("l", 0)),
        )
        zeta = next_zeta.get(key, 0)
        indices.append(zeta)
        next_zeta[key] = zeta + 1
    return tuple(indices)


def _tensor_identity_and_version(value: Any) -> tuple[int, int | None]:
    """Return a cheap mutation token without reading tensor contents."""

    if isinstance(value, torch.Tensor):
        return id(value), int(value._version)
    return id(value), None


def sample_geometry_token(sample: Dict[str, Any]) -> tuple[Any, ...]:
    """Identify eager geometry changes without reading coordinate values.

    Object identity catches replacement of ``pos``/``cell`` and PyTorch's
    mutation counter catches in-place updates. ``_geometry_version`` is an
    explicit escape hatch for array-like inputs whose mutations cannot be
    observed cheaply. CUDA-graph replay still reuses its warm-up cache.
    """

    return (
        _tensor_identity_and_version(sample.get("pos")),
        _tensor_identity_and_version(sample.get("cell")),
        sample.get("_geometry_version", 0),
    )


def _cached_filtered_edges(
    sample: Dict[str, Any] | None,
    pos: torch.Tensor,
    edge_scope: set[Tuple[int, int, Tuple[int, int, int]]] | None,
    cutoff: float,
    *,
    is_periodic: bool,
    include_self_loops: bool = False,
    cutoff_mode: str = "hard",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Hash-lookup for the full ``_edges`` output (after cutoff filter).

    For fixed-position training (the CUDA Graphs benchmark scenario), cache
    the final filtered ``(src, dst, vec, dist, edge_shifts)`` tuple under a
    mutation-aware sample geometry token. Without this, every forward reruns
    the gather→subtract→
    norm→threshold→5-masked-selects chain whose output is identical step
    after step — that's pure waste, and (more importantly) it bloats the
    captured CUDA graph with kernels that produce data already known at
    capture time.

    ``include_self_loops`` is part of the key because the self-loop
    readout decides whether strict (i, i, (0,0,0)) self-loop edges live in the
    result: without it a cached edge set without self-loops could be returned
    to a call that needs them.

    Autograd-enabled coordinates deliberately bypass this cache because its
    stored geometry tensors are detached. Returns ``None`` on miss; callers
    fall through to the slow path.
    """
    if sample is None or pos.requires_grad:
        return None
    cache = sample.setdefault("_backbone_filtered_edges_cache", {})
    # NOTE: key by ``id(sample)``, NOT ``id(pos)``. Inside a CUDA Graph
    # capture, ``sample["pos"].to(device=device, dtype=dtype)`` will allocate
    # a fresh tensor every call (the caching allocator runs in private-pool
    # mode and ``.to`` returns a captured-pool view), so ``id(pos)`` is no
    # longer stable across forwards even when the data is identical. The
    # sample dict, on the other hand, is the same Python object every call.
    cache_key = (
        id(sample),
        sample_geometry_token(sample),
        id(edge_scope) if edge_scope is not None else None,
        bool(is_periodic),
        float(cutoff),
        str(pos.device),
        str(pos.dtype),
        bool(include_self_loops),
        str(cutoff_mode),
    )
    return cache.get(cache_key)


def _store_filtered_edges(
    sample: Dict[str, Any] | None,
    pos: torch.Tensor,
    edge_scope: set[Tuple[int, int, Tuple[int, int, int]]] | None,
    cutoff: float,
    is_periodic: bool,
    value: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    include_self_loops: bool = False,
    cutoff_mode: str = "hard",
) -> None:
    if sample is None or pos.requires_grad:
        return
    cache = sample.setdefault("_backbone_filtered_edges_cache", {})
    # NOTE: key by ``id(sample)``, NOT ``id(pos)``. Inside a CUDA Graph
    # capture, ``sample["pos"].to(device=device, dtype=dtype)`` will allocate
    # a fresh tensor every call (the caching allocator runs in private-pool
    # mode and ``.to`` returns a captured-pool view), so ``id(pos)`` is no
    # longer stable across forwards even when the data is identical. The
    # sample dict, on the other hand, is the same Python object every call.
    cache_key = (
        id(sample),
        sample_geometry_token(sample),
        id(edge_scope) if edge_scope is not None else None,
        bool(is_periodic),
        float(cutoff),
        str(pos.device),
        str(pos.dtype),
        bool(include_self_loops),
        str(cutoff_mode),
    )
    # Detach the geometry tensors for the non-gradient inference/training
    # path. Force-bearing calls bypass this store above.
    src, dst, vec, dist, edge_shifts = value
    cache[cache_key] = (
        src.detach(),
        dst.detach(),
        vec.detach(),
        dist.detach(),
        edge_shifts.detach(),
    )


def _bond_harmonic_values(
    l: int,
    vectors: torch.Tensor,
    source: torch.Tensor,
    destination: torch.Tensor,
    cell_shifts: torch.Tensor,
) -> torch.Tensor:
    """Evaluate bond harmonics with the exact self-loop Jacobian.

    A strict ``(i,i,0)`` edge has no direction and remains identically zero
    under every nuclear displacement.  Evaluating normalized harmonics at its
    zero vector first and relying on the two gathers of ``R_i - R_i`` to
    cancel is numerically unsafe: the normalization Jacobian scales as
    ``1 / eps`` and the subsequent scatter can leave a finite spurious force.
    Replace only those rows by a constant direction before evaluation and
    then set every ``l>0`` value to exact zero.  Nonzero periodic self images
    retain their physical direction and coordinate response.
    """

    strict_self = source.eq(destination) & cell_shifts.eq(0).all(dim=-1)
    constant_direction = vectors.new_tensor((1.0, 0.0, 0.0)).expand_as(
        vectors
    )
    safe_vectors = torch.where(
        strict_self.unsqueeze(-1), constant_direction, vectors
    )
    values = harmonic_values(int(l), safe_vectors, normalize=True)
    if int(l) > 0:
        values = torch.where(
            strict_self.unsqueeze(-1), torch.zeros_like(values), values
        )
    return values


def _exact_zero_vector_norm(
    vectors: torch.Tensor,
    exact_zero: torch.Tensor,
) -> torch.Tensor:
    """Vector norm with an exact zero Jacobian/Hessian on declared zero rows.

    ``torch.linalg.vector_norm`` is nondifferentiable at the zero vector.  A
    strict periodic self loop has displacement ``R_i - R_i == 0`` identically,
    so its physical distance and every coordinate derivative are exactly zero.
    Evaluating ``norm(0)`` anyway gives a finite first derivative but a NaN
    second derivative in PyTorch.  Route only those topology-declared rows
    through a constant unit vector before the norm and replace their values by
    constant zero afterwards.  Coincident *distinct* atoms are intentionally
    not hidden by this helper.
    """

    mask = exact_zero.to(device=vectors.device, dtype=torch.bool).reshape(-1)
    if vectors.ndim != 2 or vectors.shape[-1] != 3 or mask.shape != vectors.shape[:1]:
        raise ValueError("vectors must have shape [N,3] and exact_zero shape [N]")
    constant_direction = torch.zeros_like(vectors)
    constant_direction[:, 0] = 1.0
    safe_vectors = torch.where(mask.unsqueeze(-1), constant_direction, vectors)
    distances = torch.linalg.vector_norm(safe_vectors, dim=-1)
    return torch.where(mask, torch.zeros_like(distances), distances)


def _build_scope_edges_cached(
    sample: Dict[str, Any] | None,
    pos: torch.Tensor,
    edge_scope: set[Tuple[int, int, Tuple[int, int, int]]],
    *,
    include_self_loops: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build ``(src, dst, edge_shifts)`` tensors from an edge scope, cached.

    The scope itself is cached on the sample (in ``_edge_scope_cache``), so we
    can key the tensor cache by ``id(edge_scope)`` and avoid hashing the whole
    frozenset on every forward (which was an O(N) cost per call).

    ``include_self_loops`` (default False): mirror of the
    ``_build_full_edges_cached`` flag. When False, strict self-loops
    ``(i, i, (0,0,0))`` are dropped from the returned edge set. When True (self-loop readout,
    ``head_onsite_source=edge_equiv_self_loop``), self-loops are preserved
    so the downstream ``node_equiv_from_self_edge`` gather has non-zero
    edge entries to read from.
    """
    cache = sample.setdefault("_backbone_edges_cache", {}) if sample is not None else None
    cache_key = (
        "scope_edges",
        id(edge_scope),
        str(pos.device),
        str(pos.dtype),
        bool(include_self_loops),
    )
    cached = cache.get(cache_key) if cache is not None else None
    if cached is not None:
        return cached
    src_items: List[int] = []
    dst_items: List[int] = []
    shift_items: List[Tuple[int, int, int]] = []
    for src_i, dst_i, shift in sorted(edge_scope):
        if (
            is_zero_shift(shift)
            and int(src_i) == int(dst_i)
            and not include_self_loops
        ):
            continue
        src_items.append(int(src_i))
        dst_items.append(int(dst_i))
        shift_items.append(normalize_cell_shift(shift))
    if not src_items:
        empty_i = torch.empty(0, device=pos.device, dtype=torch.long)
        empty_v = torch.empty(0, 3, device=pos.device, dtype=pos.dtype)
        result = (empty_i, empty_i, empty_v)
    else:
        result = (
            torch.tensor(src_items, device=pos.device, dtype=torch.long),
            torch.tensor(dst_items, device=pos.device, dtype=torch.long),
            torch.tensor(shift_items, device=pos.device, dtype=pos.dtype),
        )
    if cache is not None:
        cache[cache_key] = result
    return result


def _build_full_edges_cached(
    sample: Dict[str, Any] | None,
    pos: torch.Tensor,
    n: int,
    *,
    include_self_loops: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the full atom-atom edge list (no scope filter) on GPU and cache.

    The original implementation re-ran a per-cell-shift Python loop with a
    fresh ``torch.where(torch.ones(n, n))`` dense materialization every
    forward — wasted work, and the dense materialization made the dispatch
    sequence vary across steps so CUDA Graph capture would never succeed.
    This helper does the construction once per (sample, n_atoms, device,
    dtype, cell_shifts) and reuses the cached ``(src, dst, edge_shifts)``
    on every subsequent forward.

    ``include_self_loops`` (default False): Whether to include strict
    self-loop edges ``(i, i, (0, 0, 0))`` in the output edge set. Default
    False drops them from the message passing, as MACE-H does. Set True when downstream needs self-loop entries in
    ``edge_state_flat`` — e.g. the self-loop readout (``head_onsite_source=
    edge_equiv_self_loop``) gathers from edge_equiv at self-loop positions
    to build per-atom onsite features. Without self-loops in the edge set
    the gather returns zeros without an error.
    """
    is_periodic = sample is not None and is_periodic_sample(sample)
    if is_periodic:
        shifts = tuple(
            normalize_cell_shift(s) for s in sample.get("cell_shifts", [ZERO_SHIFT])
        )
    else:
        shifts = (ZERO_SHIFT,)
    cache_key = (
        "full_edges",
        int(n),
        str(pos.device),
        str(pos.dtype),
        shifts,
        bool(include_self_loops),
    )
    cache = sample.setdefault("_backbone_edges_cache", {}) if sample is not None else None
    cached = cache.get(cache_key) if cache is not None else None
    if cached is not None:
        return cached
    device = pos.device
    src_parts: List[torch.Tensor] = []
    dst_parts: List[torch.Tensor] = []
    shift_parts: List[torch.Tensor] = []
    arange = torch.arange(n, device=device, dtype=torch.long)
    # Single (n, n) index grid built once, reused for each cell shift.
    grid_src = arange.view(-1, 1).expand(n, n).reshape(-1)
    grid_dst = arange.view(1, -1).expand(n, n).reshape(-1)
    for shift in shifts:
        if is_zero_shift(shift):
            if include_self_loops:
                # Keep all (i, j) including i == j for the zero-shift slab.
                cur_src = grid_src
                cur_dst = grid_dst
            else:
                mask = grid_src != grid_dst
                cur_src = grid_src[mask]
                cur_dst = grid_dst[mask]
        else:
            cur_src = grid_src
            cur_dst = grid_dst
        if cur_src.numel() == 0:
            continue
        src_parts.append(cur_src)
        dst_parts.append(cur_dst)
        shift_t = torch.tensor(shift, device=device, dtype=pos.dtype).expand(cur_src.numel(), 3)
        shift_parts.append(shift_t)
    if not src_parts:
        empty_i = torch.empty(0, device=device, dtype=torch.long)
        empty_v = torch.empty(0, 3, device=device, dtype=pos.dtype)
        result = (empty_i, empty_i, empty_v)
    else:
        result = (
            torch.cat(src_parts, dim=0),
            torch.cat(dst_parts, dim=0),
            torch.cat(shift_parts, dim=0),
        )
    if cache is not None:
        cache[cache_key] = result
    return result


def _build_edge_lookup_cached(
    sample: Dict[str, Any] | None,
    src: torch.Tensor,
    dst: torch.Tensor,
    edge_shifts: torch.Tensor,
) -> Dict[Tuple[int, int, Tuple[int, int, int]], int]:
    """Build ``{(src, dst, shift): edge_idx}`` lookup once and cache on sample.

    The downstream head paths read this via ``.get(...)``, then convert to a
    dense GPU index table. Building the dict requires ``.cpu().tolist()`` on
    ``src``/``dst``/``edge_shifts`` which is a host-device sync — fine the
    first time, but a repeat each forward both wastes work and would abort
    CUDA Graph capture. Cache on ``sample["_edge_lookup_cache"]`` keyed by
    the *identity* of the (immutable, cached) edge tensors.
    """
    if sample is None:
        cache_key = None
    else:
        # ``_store_filtered_edges`` keeps detached views of the tensors
        # returned by the first geometry call.  Those views have different
        # Python identities but share the exact immutable storage.  Keying by
        # ``id(tensor)`` therefore built two multi-thousand-entry dictionaries
        # before settling onto the cached path.  Storage identity plus layout
        # and version distinguishes the actual topology while making the
        # first result and its detached cache view share one lookup.
        cache_key = tuple(
            (
                str(value.device),
                str(value.dtype),
                int(value.data_ptr()),
                int(value.storage_offset()),
                tuple(int(item) for item in value.shape),
                tuple(int(item) for item in value.stride()),
                int(value._version),
            )
            for value in (src, dst, edge_shifts)
        )
    cache = sample.setdefault("_edge_lookup_cache", {}) if sample is not None else None
    if cache is not None and cache_key in cache:
        return cache[cache_key]
    edge_lookup: Dict[Tuple[int, int, Tuple[int, int, int]], int] = {
        (int(s), int(d), normalize_cell_shift(shift)): idx
        for idx, (s, d, shift) in enumerate(
            zip(
                src.detach().cpu().tolist(),
                dst.detach().cpu().tolist(),
                edge_shifts.detach().cpu().tolist(),
            )
        )
    }
    edge_lookup.update(
        {(s, d): idx for (s, d, shift), idx in edge_lookup.items() if shift == ZERO_SHIFT}
    )
    if cache is not None:
        cache[cache_key] = edge_lookup
    return edge_lookup


def _quintic_transition_envelope(
    distances: torch.Tensor,
    start: float,
    cutoff: float,
) -> torch.Tensor:
    """C2 switch from one at ``start`` to exact zero at ``cutoff``."""

    start_value = float(start)
    cutoff_value = float(cutoff)
    if not math.isfinite(start_value) or start_value < 0.0:
        raise ValueError(f"start must be finite and nonnegative, got {start}")
    if not math.isfinite(cutoff_value) or cutoff_value <= start_value:
        raise ValueError(
            "cutoff must be finite and strictly greater than start, got "
            f"start={start}, cutoff={cutoff}"
        )
    # Evaluate the small tail directly. In FP32, subtracting a polynomial
    # close to one can produce negative edge weights and noisy derivatives
    # just before the neighbor disappears. Use the same branch for the
    # distance and result so autograd keeps the slope at the midpoint.
    outer = distances > 0.5 * (start_value + cutoff_value)
    margin = torch.where(outer, cutoff_value - distances, distances - start_value)
    t = margin.clamp_min(0.0) / (cutoff_value - start_value)
    tail = t.pow(3) * (10.0 + t * (6.0 * t - 15.0))
    return torch.where(outer, tail, 1.0 - tail)


def _quintic_cutoff_envelope(
    distances: torch.Tensor,
    cutoff: float,
    *,
    transition_fraction: float = 0.8,
) -> torch.Tensor:
    """C2 switch that is one in the inner region and zero at the cutoff.

    The transition uses ``1 - 10 t^3 + 15 t^4 - 6 t^5`` with
    ``t=(r-r_on)/(r_cut-r_on)``.  Its value and first two derivatives match
    the constant branches at both endpoints. Evaluating the outer half in
    distance to the cutoff gives exact zero outside the graph support.
    """

    cutoff_value = float(cutoff)
    fraction = float(transition_fraction)
    if not math.isfinite(cutoff_value) or cutoff_value <= 0.0:
        raise ValueError(f"cutoff must be finite and positive, got {cutoff}")
    if not math.isfinite(fraction) or not 0.0 <= fraction < 1.0:
        raise ValueError(
            "transition_fraction must satisfy 0 <= value < 1, got "
            f"{transition_fraction}"
        )
    return _quintic_transition_envelope(
        distances,
        fraction * cutoff_value,
        cutoff_value,
    )


class RadialBasis(nn.Module):
    """Selectable Bessel or MACE-H Gaussian distance expansion.

    ``bessel`` retains the smooth C^(p-1) polynomial cutoff implementation.
    ``gaussian`` matches MACE-H's configured GaussianBasis: evenly spaced
    offsets from zero through the graph cutoff, one-standard-deviation spacing,
    and trainable offsets/widths. The graph builder itself enforces the cutoff,
    just as MACE-H does before evaluating this basis.

    Bessel ``r=0`` is protected against ``sin(0)/0`` for strict self-loops.
    Gaussian widths use an absolute-value floor in the denominator, avoiding
    singular gradients if a trainable width crosses zero.
    """

    def __init__(
        self,
        num_basis: int = 16,
        cutoff: float = 6.0,
        p: int = 5,
        *,
        basis_type: str = "bessel",
        gaussian_trainable: bool = True,
    ):
        super().__init__()
        self.num_basis = int(num_basis)
        if self.num_basis < 1:
            raise ValueError(f"num_basis must be positive, got {num_basis}")
        self.cutoff = float(cutoff)
        self.p = int(p)
        self.basis_type = str(basis_type).lower()
        if self.basis_type not in {"bessel", "gaussian"}:
            raise ValueError(
                "basis_type must be 'bessel' or 'gaussian', got "
                f"{basis_type!r}"
            )
        if self.basis_type == "bessel":
            self.prefactor = 2.0 / self.cutoff
            bessel_weights = (
                torch.linspace(start=1.0, end=self.num_basis, steps=self.num_basis)
                * math.pi
            )
            self.bessel_weights = nn.Parameter(bessel_weights)
        else:
            offsets = torch.linspace(0.0, self.cutoff, self.num_basis)
            spacing = (
                offsets[1] - offsets[0]
                if self.num_basis > 1
                else offsets.new_tensor(max(self.cutoff, 1.0))
            )
            widths = spacing.expand_as(offsets).clone()
            if gaussian_trainable:
                self.gaussian_offsets = nn.Parameter(offsets)
                self.gaussian_widths = nn.Parameter(widths)
            else:
                self.register_buffer("gaussian_offsets", offsets)
                self.register_buffer("gaussian_widths", widths)

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        if self.basis_type == "gaussian":
            offsets = self.gaussian_offsets.to(
                device=distances.device, dtype=distances.dtype,
            )
            widths = self.gaussian_widths.to(
                device=distances.device, dtype=distances.dtype,
            ).abs().clamp_min(1.0e-8)
            scaled = (distances.unsqueeze(-1) - offsets) / widths
            return torch.exp(-0.5 * scaled.square())
        x = distances.unsqueeze(-1)
        # Clamp away from 0 to avoid sin(0)/0 → NaN for self-loop / padded edges.
        # 1e-12 is well below the smallest atomic separation (~ 0.5 Å);
        # downstream this contributes a near-zero, numerically harmless value.
        x_safe = x.clamp(min=1.0e-12)
        bessel = self.prefactor * torch.sin(self.bessel_weights * x_safe / self.cutoff) / x_safe
        ratio = distances / self.cutoff
        p = float(self.p)
        envelope = (
            1.0
            - ((p + 1.0) * (p + 2.0) / 2.0) * ratio.pow(self.p)
            + p * (p + 2.0) * ratio.pow(self.p + 1)
            - (p * (p + 1.0) / 2.0) * ratio.pow(self.p + 2)
        )
        envelope = envelope * (distances < self.cutoff).to(envelope.dtype)
        return bessel * envelope.unsqueeze(-1)


# First positive zeros of j_l(x), l=0..5.  DeepH-E3's SphericalBasis uses
# DimeNet's normalized first spherical-Bessel mode independently for each l
# (multiplicity one in its Bi2Te3 configuration).
_DEEPH_SBF_FIRST_ZEROS = (
    math.pi,
    4.493409457909064,
    5.76345919689455,
    6.98793200050052,
    8.18256145257124,
    9.35581211104275,
)


def _spherical_bessel_j_scalar(l: int, x: float) -> float:
    """Small scalar helper used only to construct fixed SBF normalizers."""
    order = int(l)
    value = float(x)
    if abs(value) < 1.0e-12:
        return 1.0 if order == 0 else 0.0
    j0 = math.sin(value) / value
    if order == 0:
        return j0
    j1 = math.sin(value) / (value * value) - math.cos(value) / value
    if order == 1:
        return j1
    jm1, j = j0, j1
    for ell in range(1, order):
        jp1 = ((2 * ell + 1) / value) * j - jm1
        jm1, j = j, jp1
    return j


_DEEPH_SBF_NORMALIZERS = tuple(
    math.sqrt(2.0)
    / abs(_spherical_bessel_j_scalar(l + 1, zero))
    for l, zero in enumerate(_DEEPH_SBF_FIRST_ZEROS)
)


def deeph_spherical_basis_factor(
    l: int,
    distances: torch.Tensor,
    cutoff: float,
) -> torch.Tensor:
    """DeepH-E3's fixed radial multiplier for the rank-l bond harmonic.

    This reproduces ``SphericalBasis`` with one frequency per irrep:
    normalized ``j_l(z_l * (r + 1e-7) / cutoff)`` times the p=6 polynomial
    cutoff.  It is separate from the Gaussian128 filter used by EquiConv.
    """
    order = int(l)
    if order < 0 or order >= len(_DEEPH_SBF_FIRST_ZEROS):
        raise ValueError(
            "DeepH spherical basis is tabulated for l=0..5, got "
            f"l={order}"
        )
    cutoff_value = float(cutoff)
    if cutoff_value <= 0.0:
        raise ValueError(f"cutoff must be positive, got {cutoff_value}")
    zero = distances.new_tensor(_DEEPH_SBF_FIRST_ZEROS[order])
    argument = zero * (distances + 1.0e-7) / cutoff_value
    safe = argument.abs().clamp_min(1.0e-4)
    j0 = torch.sin(safe) / safe
    if order == 0:
        bessel = j0
    else:
        j1 = torch.sin(safe) / safe.square() - torch.cos(safe) / safe
        if order == 1:
            bessel = j1
        else:
            jm1, current = j0, j1
            for ell in range(1, order):
                nxt = ((2 * ell + 1) / safe) * current - jm1
                jm1, current = current, nxt
            bessel = current
        # The upward recurrence loses precision near zero; use the exact
        # leading series j_l(x)=x^l/(2l+1)!! there.  DeepH adds 1e-7 before
        # evaluating, so this also matches its finite self-loop behaviour.
        odd_double_factorial = math.prod(range(1, 2 * order + 2, 2))
        small_series = argument.pow(order) / float(odd_double_factorial)
        bessel = torch.where(argument.abs() < 1.0e-3, small_series, bessel)
    normalizer = distances.new_tensor(_DEEPH_SBF_NORMALIZERS[order])
    ratio = distances / cutoff_value
    envelope = (
        1.0
        - 28.0 * ratio.pow(6)
        + 48.0 * ratio.pow(7)
        - 21.0 * ratio.pow(8)
    )
    envelope = envelope * (distances < cutoff_value).to(envelope.dtype)
    return normalizer * bessel * envelope


class NodeEdgeBackbone(nn.Module):
    """HamGNN-style scalar node/edge backbone with equivariant edge coefficients.

    The expensive representation algebra stays in the double-cover Hamiltonian
    head.  This backbone still mirrors the important HamGNN design choice that
    offsite predictions should consume learned edge states, not only two atom
    embeddings.  For each geometric rank ``k`` it also exposes coefficient
    channels multiplying ICTC harmonic values, which are strict SO(3) carriers.
    """

    def __init__(
        self,
        *,
        hidden_dim: int,
        num_layers: int,
        radial_basis: int,
        cutoff: float,
        max_atomic_number: int,
        max_geometric_l: int,
        equiv_channels: int | None = None,
        radial_basis_type: str = "bessel",
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.cutoff = float(cutoff)
        self.max_geometric_l = int(max_geometric_l)
        self.equiv_channels = (
            max(4, self.hidden_dim // 4) if equiv_channels is None else int(equiv_channels)
        )
        if self.max_geometric_l < 0:
            raise ValueError(f"max_geometric_l must be non-negative, got {max_geometric_l}")
        if self.equiv_channels < 1:
            raise ValueError(f"equiv_channels must be positive, got {equiv_channels}")

        self.embedding = nn.Embedding(int(max_atomic_number) + 1, self.hidden_dim)
        self.state_mlp = nn.Sequential(
            nn.Linear(ELECTRONIC_STATE_CONDITION_DIM, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.radial = RadialBasis(
            radial_basis, cutoff, basis_type=radial_basis_type,
        )
        self.edge_init = nn.Sequential(
            nn.Linear(2 * self.hidden_dim + int(radial_basis), self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.layers = nn.ModuleList()
        for _ in range(int(num_layers)):
            self.layers.append(
                nn.ModuleDict(
                    {
                        "edge_update": nn.Sequential(
                            nn.Linear(3 * self.hidden_dim + int(radial_basis), self.hidden_dim),
                            nn.SiLU(),
                            nn.Linear(self.hidden_dim, self.hidden_dim),
                        ),
                        "message": nn.Sequential(
                            nn.Linear(3 * self.hidden_dim, self.hidden_dim),
                            nn.SiLU(),
                            nn.Linear(self.hidden_dim, self.hidden_dim),
                        ),
                        "node_update": nn.Sequential(
                            nn.Linear(2 * self.hidden_dim, self.hidden_dim),
                            nn.SiLU(),
                            nn.Linear(self.hidden_dim, self.hidden_dim),
                        ),
                    }
                )
            )
        self.edge_equiv_gates = nn.ModuleDict(
            {
                str(k): nn.Sequential(
                    nn.Linear(self.hidden_dim, self.hidden_dim),
                    nn.SiLU(),
                    nn.Linear(self.hidden_dim, self.equiv_channels),
                )
                for k in range(self.max_geometric_l + 1)
            }
        )

    def _edges(
        self,
        pos: torch.Tensor,
        sample: Dict[str, Any] | None = None,
        edge_scope: set[Tuple[int, int, Tuple[int, int, int]]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        is_periodic = sample is not None and is_periodic_sample(sample)
        cached = _cached_filtered_edges(
            sample, pos, edge_scope, self.cutoff, is_periodic=is_periodic,
        )
        if cached is not None:
            return cached
        n = pos.shape[0]
        if edge_scope is not None:
            src, dst, edge_shifts = _build_scope_edges_cached(sample, pos, edge_scope)
            vec = pos[dst] - pos[src]
            if is_periodic:
                cell = cell_matrix(sample, device=pos.device, dtype=pos.dtype)
                vec = vec + torch.einsum("ni,ij->nj", edge_shifts, cell)
        else:
            src, dst, edge_shifts = _build_full_edges_cached(sample, pos, n)
            if is_periodic:
                cell = cell_matrix(sample, device=pos.device, dtype=pos.dtype)
                vec = pos[dst] - pos[src] + torch.einsum("ni,ij->nj", edge_shifts, cell)
            else:
                vec = pos[dst] - pos[src]
        strict_self = src.eq(dst) & edge_shifts.eq(0).all(dim=-1)
        dist = _exact_zero_vector_norm(vec, strict_self)
        keep = dist <= self.cutoff
        result = (src[keep], dst[keep], vec[keep], dist[keep], edge_shifts[keep])
        _store_filtered_edges(sample, pos, edge_scope, self.cutoff, is_periodic, result)
        return result

    def forward(
        self,
        sample: Dict[str, Any],
        device: torch.device,
        dtype: torch.dtype,
        *,
        edge_scope: set[Tuple[int, int, Tuple[int, int, int]]] | None = None,
    ) -> Dict[str, Any]:
        z = sample["Z"].to(device=device, dtype=torch.long)
        pos = sample["pos"].to(device=device, dtype=dtype)
        state_condition = electronic_state_condition_tensor(sample, device=device, dtype=self.embedding.weight.dtype)
        state_attr = self.state_mlp(state_condition).to(dtype=self.embedding.weight.dtype)
        h = self.embedding(z) + state_attr.unsqueeze(0)
        src, dst, vec, dist, edge_shifts = self._edges(pos, sample, edge_scope=edge_scope)
        rbf = self.radial(dist.to(dtype=h.dtype))
        if src.numel() == 0:
            edge_attr = h.new_zeros((0, self.hidden_dim))
        else:
            edge_attr = self.edge_init(torch.cat([h[src], h[dst], rbf], dim=-1))
            for layer in self.layers:
                edge_attr = edge_attr + layer["edge_update"](
                    torch.cat([edge_attr, h[src], h[dst], rbf], dim=-1)
                )
                msg = layer["message"](torch.cat([edge_attr, h[src], h[dst]], dim=-1))
                agg = torch.zeros_like(h)
                agg.index_add_(0, dst, msg)
                h = h + layer["node_update"](torch.cat([h, agg], dim=-1))

        edge_equiv: Dict[int, torch.Tensor] = {}
        node_equiv: Dict[int, torch.Tensor] = {}
        for k in range(self.max_geometric_l + 1):
            dim = 2 * k + 1
            node_k = h.new_zeros((h.shape[0], self.equiv_channels, dim))
            if src.numel() == 0:
                edge_k = h.new_zeros((0, self.equiv_channels, dim))
            else:
                values = harmonic_values(k, vec, normalize=True).to(device=device, dtype=h.dtype)
                gates = self.edge_equiv_gates[str(k)](edge_attr)
                edge_k = gates.unsqueeze(-1) * values.unsqueeze(-2)
                # Onsite environment at atom i uses vectors i -> neighbor, so
                # aggregate directed edges by their source atom.
                node_k.index_add_(0, src, edge_k)
            edge_equiv[k] = edge_k
            node_equiv[k] = node_k

        edge_lookup = _build_edge_lookup_cached(sample, src, dst, edge_shifts)
        return {
            "node_attr": h,
            "state_attr": state_attr,
            "state_condition": state_condition,
            "edge_attr": edge_attr,
            "edge_src": src,
            "edge_dst": dst,
            "edge_vec": vec,
            "edge_shifts": edge_shifts,
            "edge_dist": dist,
            "edge_rbf": rbf,
            "edge_lookup": edge_lookup,
            "edge_equiv": edge_equiv,
            "node_equiv": node_equiv,
            "pos": pos,
        }


class ICTDEdgeNodeInteractionBlock(nn.Module):
    """MLFF-aligned ICTC interaction driven directly by edge geometry.

    The residual interaction block of MACE-ICTC:

    1. ``linear_up`` — equivariant per-l channel-mixing Linear on the
       incoming node features (mirrors MLFF's ``self.linear_up``).
    2. ``fc`` — 4-layer scalar MLP taking only the radial basis as
       input, producing ``num_paths × channels`` scalar weights per
       edge (one filter coefficient per allowed TP path, per channel).
       The gate is **baked directly into each TP path** during the
       contraction; no post-TP per-l multiplier.
    3. ``tp`` — :class:`OrbitalIrrepTensorProduct` called in
       ``path_preserving=True`` mode with the per-path gates: each
       allowed (l1, l2, l3) path writes to its own ``channels``-wide
       slice of the output l-block, so per-path identity is preserved.
    4. Scatter the path-preserved edge contributions to destination
       nodes, normalise by avg neighbour count.
    5. ``message_linear`` — :class:`PathPreservingLinearSO3` mixes the
       per-path multiplicities back down to ``channels`` per l.
    6. ``self_connection`` — :class:`SpeciesAwareLinearSO3` on the
       node features **before** ``linear_up`` (MLFF convention). Optional
       (off for the first layer, on for the rest).

    Equivariance preservation: every operation either acts on the
    channel index (linear_up, message_linear, sc), uses CG-correct
    contraction (tp), or applies scalar gates (fc) — the ``(2l+1)``
    representation index is never directly indexed by a learned weight.
    """

    def __init__(
        self,
        *,
        channels: int,
        lmax: int,
        radial_basis: int,
        num_elements: int,
        use_self_connection: bool = True,
        emit_expansion_seed: bool = False,
        include_edge_state: bool = False,
        opposite_output_l: int | None = None,
        use_equivariant_gate: bool = False,
        fc_hidden: int = 64,
    ):
        super().__init__()
        self.channels = int(channels)
        self.lmax = int(lmax)
        self.radial_basis = int(radial_basis)
        self.num_elements = int(num_elements)
        self.use_self_connection = bool(use_self_connection)
        self.emit_expansion_seed = bool(emit_expansion_seed)
        self.include_edge_state = bool(include_edge_state)
        self.use_equivariant_gate = bool(use_equivariant_gate)
        self.opposite_output_l = (
            None if opposite_output_l is None else int(opposite_output_l)
        )
        if self.opposite_output_l is not None:
            if self.opposite_output_l < 1 or self.opposite_output_l > self.lmax:
                raise ValueError(
                    "opposite_output_l must be in [1, lmax], got "
                    f"opposite_output_l={self.opposite_output_l}, lmax={self.lmax}"
                )
            if self.emit_expansion_seed:
                raise ValueError(
                    "opposite_output_l is only supported on the final node "
                    "interaction, which cannot emit the layer-0 expansion seed"
                )
        self.input_stream_factor = 3 if self.include_edge_state else 1
        self.linear_up = StandaloneE3NNStyleLinearSO3(self.channels, self.lmax)
        canonical_carriers = [
            (l, 1 if l % 2 == 0 else -1)
            for l in range(self.lmax + 1)
        ]
        self.output_carriers: List[Carrier] = list(canonical_carriers)
        if self.opposite_output_l is not None:
            opposite_parity = -(
                1 if self.opposite_output_l % 2 == 0 else -1
            )
            self.opposite_output_carrier: Carrier | None = (
                self.opposite_output_l,
                opposite_parity,
            )
            self.output_carriers.append(self.opposite_output_carrier)
        else:
            self.opposite_output_carrier = None
        self.tp = OrbitalIrrepTensorProduct(
            max_l=self.lmax,
            channels=self.channels,
            path_normalization=True,
            output_parity_modes=(
                "both" if self.opposite_output_l is not None else "canonical"
            ),
            allowed_output_carriers=(
                self.output_carriers
                if self.opposite_output_l is not None
                else None
            ),
        )
        # The native ICTC path uses dynamic radial weights inside every TP
        # path.  DeepH instead performs a static TP channel mix, applies its
        # feature-dependent Gate per edge, and only then multiplies each
        # physical output multiplicity by a radial filter.  Keep both orders
        # explicit: they are not interchangeable across the nonlinear Gate.
        radial_output_width = (
            len(self.output_carriers) * self.channels
            if self.use_equivariant_gate
            else self.tp.num_paths * self.channels
        )
        if self.use_equivariant_gate:
            # Exact DeepH EquiConv radial MLP: two hidden layers.
            self.fc = nn.Sequential(
                nn.Linear(self.radial_basis, fc_hidden),
                nn.SiLU(),
                nn.Linear(fc_hidden, fc_hidden),
                nn.SiLU(),
                nn.Linear(fc_hidden, radial_output_width),
            )
        else:
            # Preserve the established ICTC interaction unchanged.
            self.fc = nn.Sequential(
                nn.Linear(self.radial_basis, fc_hidden),
                nn.SiLU(),
                nn.Linear(fc_hidden, fc_hidden),
                nn.SiLU(),
                nn.Linear(fc_hidden, fc_hidden),
                nn.SiLU(),
                nn.Linear(fc_hidden, radial_output_width),
            )
        # Path-preserving Linear: input per l has
        # ``num_paths_with_l × channels`` channels (one path-block per
        # allowed CG path producing that l); output is ``channels`` per
        # l. Mirrors MLFF's `PathPreservingLinearSO3`.
        if self.opposite_output_l is not None:
            self.message_linear_carrier = PathParityAwareLinearSO3(
                in_channels_by_carrier={
                    carrier: self.input_stream_factor
                    * int(self.tp.path_counts_by_l_parity.get(carrier, 0))
                    * self.channels
                    for carrier in self.output_carriers
                },
                out_channels=self.channels,
            )
            self.message_linear = None
        else:
            self.message_linear_carrier = None
            self.message_linear = PathPreservingLinearSO3(
                in_channels_by_l={
                    l: self.input_stream_factor
                    * int(self.tp.path_counts_by_l.get(l, 0))
                    * self.channels
                    for l in range(self.lmax + 1)
                },
                out_channels=self.channels,
                lmax=self.lmax,
            )
        self.gated_output_carriers: List[Carrier] = [
            (int(l), int(p))
            for l, p in self.output_carriers
            if int(l) > 0
        ]
        if self.use_equivariant_gate and self.gated_output_carriers:
            gate_in_channels = self.input_stream_factor * int(
                self.tp.path_counts_by_l_parity.get((0, 1), 0)
                if self.opposite_output_l is not None
                else self.tp.path_counts_by_l.get(0, 0)
            ) * self.channels
            if gate_in_channels < 1:
                raise RuntimeError(
                    "DeepH node Gate requires at least one invariant 0e TP path"
                )
            self.tp_equivariant_gate = nn.Linear(
                gate_in_channels,
                len(self.gated_output_carriers) * self.channels,
                bias=False,
            )
        else:
            self.tp_equivariant_gate = None
        # MACE-H's first ``InteractionBlockUp`` applies a second, independent
        # equivariant linear to the same aggregated pre-product message.  That
        # branch, not the product output, initializes NodeDegreeExpansion.
        # Only layer 0 owns it; later interactions do not emit an NDE seed.
        self.expansion_seed_linear = (
            PathPreservingLinearSO3(
                in_channels_by_l={
                    l: self.input_stream_factor
                    * int(self.tp.path_counts_by_l.get(l, 0))
                    * self.channels
                    for l in range(self.lmax + 1)
                },
                out_channels=self.channels,
                lmax=self.lmax,
            )
            if self.emit_expansion_seed
            else None
        )
        if self.use_self_connection:
            self.self_connection = SpeciesAwareLinearSO3(
                self.num_elements, self.channels, self.lmax,
            )
        else:
            self.self_connection = None

    def forward(
        self,
        *,
        node_feats: torch.Tensor,
        edge_attrs: Dict[int, torch.Tensor],
        edge_feats: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_state_flat: torch.Tensor | None = None,
        num_nodes: int,
        atom_indices: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """``edge_feats``: raw radial-basis features (E, radial_basis).
        The interaction's ``fc`` MLP maps these to per-path × per-channel
        scalar filters used inside the TP.  The default path needs no learned
        edge input; ``include_edge_state`` additionally consumes the previous
        recurrent edge state and both endpoint node states."""
        node_feats_for_sc = node_feats
        node_feats = self.linear_up(node_feats)
        if self.include_edge_state and edge_state_flat is None:
            raise ValueError(
                "include_edge_state=True requires the recurrent edge state"
            )
        if edge_src.numel() == 0:
            # Empty-edge path: no TP contributions; emit zeros at the
            # correct shapes downstream consumers expect.
            # message_linear expects path-preserved channel widths
            # ``n_paths_l × channels`` per l (matches the TP's
            # path_preserving=True output), so the zero placeholder
            # must use the same shape — not ``self.channels``.
            if self.opposite_output_l is not None:
                message_blocks_carrier = {
                    carrier: node_feats.new_zeros(
                        (
                            int(num_nodes),
                            self.input_stream_factor
                            * int(
                                self.tp.path_counts_by_l_parity.get(
                                    carrier, 0,
                                )
                            )
                            * self.channels,
                            2 * int(carrier[0]) + 1,
                        )
                    )
                    for carrier in self.output_carriers
                }
                assert self.message_linear_carrier is not None
                collapsed = self.message_linear_carrier(
                    message_blocks_carrier
                )
                canonical_blocks = {
                    l: collapsed[(l, 1 if l % 2 == 0 else -1)]
                    for l in range(self.lmax + 1)
                }
                message = _merge_flat_irreps(
                    canonical_blocks, self.channels, self.lmax,
                )
                assert self.opposite_output_carrier is not None
                opposite_message = collapsed[self.opposite_output_carrier]
                message_blocks = None
            else:
                message_blocks = {
                    l: node_feats.new_zeros(
                        (
                            int(num_nodes),
                            self.input_stream_factor
                            * int(self.tp.path_counts_by_l.get(l, 0))
                            * self.channels,
                            2 * l + 1,
                        )
                    )
                    for l in range(self.lmax + 1)
                }
                assert self.message_linear is not None
                message = self.message_linear(message_blocks)
                opposite_message = None
            expansion_seed = (
                self.expansion_seed_linear(message_blocks)
                if self.expansion_seed_linear is not None
                and message_blocks is not None
                else None
            )
            sc = (
                self.self_connection(node_feats_for_sc, atom_indices)
                if self.self_connection is not None
                else None
            )
            return message, sc, expansion_seed, opposite_message

        # Native ICTC: dynamic radial coefficients live inside every TP path.
        # DeepH order: this tensor is instead one radial coefficient per
        # physical output multiplicity and is applied after the feature Gate.
        radial_or_path_weights = self.fc(edge_feats).to(dtype=node_feats.dtype)
        tp_gates = None if self.use_equivariant_gate else radial_or_path_weights
        # Split node feats into per-l blocks and gather at the endpoints.
        # DeepH-E3 concatenates [node_i, node_j, previous edge_state] before
        # the tensor product.  Keeping those inputs as separate TP
        # multiplicities is algebraically the same direct sum, while avoiding
        # a rank-C sum bottleneck before the learned path collapse.
        node_blocks = _split_flat_irreps(node_feats, self.channels, self.lmax)
        src_blocks = {
            l: node_blocks[l].index_select(0, edge_src)
            for l in range(self.lmax + 1)
        }
        tp_input_streams = [src_blocks]
        if self.include_edge_state:
            dst_blocks = {
                l: node_blocks[l].index_select(0, edge_dst)
                for l in range(self.lmax + 1)
            }
            assert edge_state_flat is not None
            edge_state_blocks = _split_flat_irreps(
                edge_state_flat, self.channels, self.lmax,
            )
            tp_input_streams.extend([dst_blocks, edge_state_blocks])
        # Path-preserving TP with per-path gates baked in.  In DeepH mode,
        # output l has 3 × num_paths_with_l × channels multiplicities.
        tp_parts = [
            self.tp(stream, edge_attrs, tp_gates, path_preserving=True)
            for stream in tp_input_streams
        ]
        if self.use_equivariant_gate:
            radial_offset = 0
            gate_offset = 0
            if self.opposite_output_l is not None:
                edge_blocks_carrier = {
                    carrier: torch.cat(
                        [part[carrier] for part in tp_parts], dim=-2,
                    )
                    for carrier in self.output_carriers
                }
                assert self.message_linear_carrier is not None
                collapsed_edge = self.message_linear_carrier(
                    edge_blocks_carrier
                )
                assert self.tp_equivariant_gate is not None
                invariant_paths = edge_blocks_carrier[(0, 1)].squeeze(-1)
                feature_gates = torch.sigmoid(
                    self.tp_equivariant_gate(invariant_paths)
                )
                gated_edge: Dict[Carrier, torch.Tensor] = {}
                for carrier in self.output_carriers:
                    l, p = carrier
                    value = collapsed_edge[carrier]
                    if int(l) == 0:
                        value = (
                            F.silu(value)
                            if int(p) > 0
                            else torch.tanh(value)
                        )
                    else:
                        value = value * feature_gates[
                            ...,
                            gate_offset : gate_offset + self.channels,
                        ].unsqueeze(-1)
                        gate_offset += self.channels
                    value = value * radial_or_path_weights[
                        ...,
                        radial_offset : radial_offset + self.channels,
                    ].unsqueeze(-1)
                    radial_offset += self.channels
                    gated_edge[carrier] = value

                collapsed_node: Dict[Carrier, torch.Tensor] = {}
                for carrier, edge_block in gated_edge.items():
                    l, _p = carrier
                    agg = node_feats.new_zeros(
                        (
                            int(num_nodes),
                            self.channels,
                            2 * int(l) + 1,
                        )
                    )
                    # DeepH NodeUpdateBlock uses scatter(..., reduce='add')
                    # without dividing by the mean graph degree.
                    agg.index_add_(0, edge_dst, edge_block)
                    collapsed_node[carrier] = agg
                canonical_blocks = {
                    l: collapsed_node[(l, 1 if l % 2 == 0 else -1)]
                    for l in range(self.lmax + 1)
                }
                message = _merge_flat_irreps(
                    canonical_blocks, self.channels, self.lmax,
                )
                assert self.opposite_output_carrier is not None
                opposite_message = collapsed_node[
                    self.opposite_output_carrier
                ]
            else:
                edge_blocks = {
                    l: torch.cat([part[l] for part in tp_parts], dim=-2)
                    for l in range(self.lmax + 1)
                }
                assert self.message_linear is not None
                collapsed_edge_flat = self.message_linear(edge_blocks)
                collapsed_edge = _split_flat_irreps(
                    collapsed_edge_flat, self.channels, self.lmax,
                )
                assert self.tp_equivariant_gate is not None
                invariant_paths = edge_blocks[0].squeeze(-1)
                feature_gates = torch.sigmoid(
                    self.tp_equivariant_gate(invariant_paths)
                )
                gated_edge: Dict[int, torch.Tensor] = {}
                for l in range(self.lmax + 1):
                    value = collapsed_edge[l]
                    if int(l) == 0:
                        value = F.silu(value)
                    else:
                        value = value * feature_gates[
                            ...,
                            gate_offset : gate_offset + self.channels,
                        ].unsqueeze(-1)
                        gate_offset += self.channels
                    value = value * radial_or_path_weights[
                        ...,
                        radial_offset : radial_offset + self.channels,
                    ].unsqueeze(-1)
                    radial_offset += self.channels
                    gated_edge[l] = value
                message_blocks = {}
                for l, edge_block in gated_edge.items():
                    agg = node_feats.new_zeros(
                        (
                            int(num_nodes),
                            self.channels,
                            2 * int(l) + 1,
                        )
                    )
                    agg.index_add_(0, edge_dst, edge_block)
                    message_blocks[l] = agg
                message = _merge_flat_irreps(
                    message_blocks, self.channels, self.lmax,
                )
                opposite_message = None
            # NDE belongs to the native MACE-style path and is deliberately
            # not synthesized from a differently ordered DeepH convolution.
            expansion_seed = None
            sc = (
                self.self_connection(node_feats_for_sc, atom_indices)
                if self.self_connection is not None
                else None
            )
            return message, sc, expansion_seed, opposite_message

        avg_num_neighbors = max(
            float(edge_src.numel()) / float(max(int(num_nodes), 1)), 1.0e-8,
        )
        if self.opposite_output_l is not None:
            edge_blocks_carrier = {
                carrier: torch.cat(
                    [part[carrier] for part in tp_parts], dim=-2,
                )
                for carrier in self.output_carriers
            }
            message_blocks_carrier: Dict[Carrier, torch.Tensor] = {}
            for carrier, edge_block in edge_blocks_carrier.items():
                l, _p = carrier
                agg = node_feats.new_zeros(
                    (
                        int(num_nodes),
                        edge_block.shape[-2],
                        2 * int(l) + 1,
                    )
                )
                agg.index_add_(0, edge_dst, edge_block)
                message_blocks_carrier[carrier] = agg / avg_num_neighbors
            assert self.message_linear_carrier is not None
            collapsed = self.message_linear_carrier(message_blocks_carrier)
            canonical_blocks = {
                l: collapsed[(l, 1 if l % 2 == 0 else -1)]
                for l in range(self.lmax + 1)
            }
            message = _merge_flat_irreps(
                canonical_blocks, self.channels, self.lmax,
            )
            assert self.opposite_output_carrier is not None
            opposite_message = collapsed[self.opposite_output_carrier]
            message_blocks_pp = None
        else:
            edge_blocks = {
                l: torch.cat([part[l] for part in tp_parts], dim=-2)
                for l in range(self.lmax + 1)
            }
            # Scatter to destination nodes.
            message_blocks_pp = {}
            for l in range(self.lmax + 1):
                agg_channels = edge_blocks[l].shape[-2]
                agg = node_feats.new_zeros(
                    (int(num_nodes), agg_channels, 2 * l + 1)
                )
                agg.index_add_(0, edge_dst, edge_blocks[l])
                message_blocks_pp[l] = agg / avg_num_neighbors
            # Mix path multiplicities → channels per l. Returns flat
            # (N, C*Σ(2l+1)).
            assert self.message_linear is not None
            message = self.message_linear(message_blocks_pp)
            opposite_message = None
        expansion_seed = (
            self.expansion_seed_linear(message_blocks_pp)
            if self.expansion_seed_linear is not None
            and message_blocks_pp is not None
            else None
        )
        sc = (
            self.self_connection(node_feats_for_sc, atom_indices)
            if self.self_connection is not None
            else None
        )
        return message, sc, expansion_seed, opposite_message


class TargetMultiplicityEdgeReadout(nn.Module):
    """Final full-O(3) edge convolution with target-sized multiplicities.

    The compact ICTC trunk keeps ``channels`` copies per carrier.  DeepH-E3's
    Bi2Te3 network does something deliberately asymmetric in its
    last edge update: only that layer expands to the target representation
    multiplicities (up to 106 copies), while the preceding node/edge layers
    stay narrow.  This module implements the same accuracy-oriented shape.

    Three input streams -- edge, source node, destination node -- remain
    independent through the CG tensor product.  Canonical and opposite input
    carriers are contracted separately with canonical bond harmonics, then
    relabelled and concatenated only on the multiplicity axis.  Every learned
    map acts on multiplicities; no map touches the representation axis.
    """

    def __init__(
        self,
        *,
        channels: int,
        lmax: int,
        radial_basis: int,
        num_elements: int,
        output_channels_by_l: Dict[int, int],
        use_equivariant_gate: bool = False,
        fc_hidden: int = 64,
    ):
        super().__init__()
        self.channels = int(channels)
        self.lmax = int(lmax)
        self.radial_basis = int(radial_basis)
        self.num_elements = int(num_elements)
        self.use_equivariant_gate = bool(use_equivariant_gate)
        if self.num_elements < 1:
            raise ValueError(
                f"num_elements must be positive, got {self.num_elements}"
            )
        self.carriers: List[Carrier] = make_o3_carriers(
            self.lmax, include_l0_opposite=True,
        )
        self.output_channels_by_l = {
            int(l): int(output_channels_by_l[int(l)])
            for l in range(self.lmax + 1)
        }
        if any(width < 1 for width in self.output_channels_by_l.values()):
            raise ValueError(
                "target edge multiplicities must all be positive, got "
                f"{self.output_channels_by_l}"
            )

        in_by_carrier = {carrier: self.channels for carrier in self.carriers}
        self.lin_edge = PathParityAwareLinearSO3(
            in_channels_by_carrier=in_by_carrier,
            out_channels=self.channels,
        )
        self.lin_src = PathParityAwareLinearSO3(
            in_channels_by_carrier=in_by_carrier,
            out_channels=self.channels,
        )
        self.lin_dst = PathParityAwareLinearSO3(
            in_channels_by_carrier=in_by_carrier,
            out_channels=self.channels,
        )
        self.tp = OrbitalIrrepTensorProduct(
            max_l=self.lmax,
            channels=self.channels,
            path_normalization=True,
            output_parity_modes="both",
        )
        self.tp.path_log_scales.requires_grad_(False)

        # For an actual output (l,p), canonical inputs contribute raw (l,p)
        # TP paths and opposite inputs contribute raw (l,-p) paths after the
        # parity relabel.  Each of the three endpoint/edge streams owns both
        # sectors independently.
        self.mix_weights = nn.ParameterDict()
        for l, p in self.carriers:
            path_count = int(
                self.tp.path_counts_by_l_parity.get((l, p), 0)
            ) + int(
                self.tp.path_counts_by_l_parity.get((l, -p), 0)
            )
            in_width = 3 * path_count * self.channels
            out_width = self.output_channels_by_l[l]
            weight = nn.Parameter(torch.empty(out_width, in_width))
            nn.init.normal_(
                weight,
                mean=0.0,
                std=1.0 / math.sqrt(float(max(in_width, 1))),
            )
            key = f"l{l}_{'p' if p > 0 else 'n'}"
            self.mix_weights[key] = weight

        # DeepH's apparently ``nonlin=False`` EdgeUpdate still enables the
        # Gate inside EquiConv: ``conv_nonlin = not nonlin``.  The gate must
        # act on each edge after the static tensor-product channel mix and
        # before the radial element-wise filter; applying it after scatter or
        # graph norm is not equivalent because the sigmoid is nonlinear.
        #
        # Gate scalars are independent 0e tensor-product outputs.  Reuse the
        # complete path-preserved 0e direct sum as their input, but give the
        # gates a separate learned projection from the physical 0e output.
        # This is the ICTC-CG analogue of e3nn Gate's extra ``0e`` irreps.
        self.gated_carriers: List[Carrier] = [
            (int(l), int(p)) for l, p in self.carriers if int(l) > 0
        ]
        if self.use_equivariant_gate and self.gated_carriers:
            gate_path_count = int(
                self.tp.path_counts_by_l_parity.get((0, 1), 0)
            ) + int(self.tp.path_counts_by_l_parity.get((0, -1), 0))
            gate_in_width = 3 * gate_path_count * self.channels
            if gate_in_width < 1:
                raise RuntimeError(
                    "target edge Gate requires at least one invariant 0e TP path"
                )
            gate_out_width = sum(
                self.output_channels_by_l[l]
                for l, _p in self.gated_carriers
            )
            self.equivariant_gate_weight = nn.Parameter(
                torch.empty(gate_out_width, gate_in_width)
            )
            nn.init.normal_(
                self.equivariant_gate_weight,
                mean=0.0,
                std=1.0 / math.sqrt(float(gate_in_width)),
            )
        else:
            self.register_parameter("equivariant_gate_weight", None)

        self.total_output_channels = sum(
            self.output_channels_by_l[l] for l, _p in self.carriers
        )
        self.radial_filter = nn.Sequential(
            nn.Linear(self.radial_basis, fc_hidden),
            nn.SiLU(),
            nn.Linear(fc_hidden, fc_hidden),
            nn.SiLU(),
            nn.Linear(fc_hidden, fc_hidden),
            nn.SiLU(),
            nn.Linear(fc_hidden, self.total_output_channels),
        )
        self.post_linears = nn.ModuleDict(
            {
                f"l{l}_{'p' if p > 0 else 'n'}": nn.Linear(
                    self.output_channels_by_l[l],
                    self.output_channels_by_l[l],
                    bias=bool(l == 0 and p > 0),
                )
                for l, p in self.carriers
            }
        )

        # DeepH's final EdgeUpdateBlock has two independent old-edge routes:
        # a species-pair self connection is added before graph norm, while a
        # learned SkipConnection projection is added after graph norm.  The
        # previous implementation omitted both routes and replaced them with
        # a Gate that DeepH-E3 does not enable.  Besides
        # making the layer unnecessarily nonlinear, the per-edge RMS norm then
        # erased the bond-amplitude information carried by the incoming edge.
        # Keep rectangular C_in -> C_out maps per exact O(3) carrier instead.
        self.species_sc_weights = nn.ParameterDict()
        self.skip_weights = nn.ParameterDict()
        self.norm_scales = nn.ParameterDict()
        for l, p in self.carriers:
            width = self.output_channels_by_l[l]
            key = self._key((l, p))
            species_weight = nn.Parameter(
                torch.empty(
                    self.num_elements * self.num_elements,
                    width,
                    self.channels,
                )
            )
            skip_weight = nn.Parameter(torch.empty(width, self.channels))
            nn.init.normal_(
                species_weight,
                mean=0.0,
                std=1.0 / math.sqrt(float(max(self.channels, 1))),
            )
            nn.init.normal_(
                skip_weight,
                mean=0.0,
                std=1.0 / math.sqrt(float(max(self.channels, 1))),
            )
            self.species_sc_weights[key] = species_weight
            self.skip_weights[key] = skip_weight
            self.norm_scales[key] = nn.Parameter(torch.ones(width))
        self.norm_bias_0e = nn.Parameter(
            torch.zeros(self.output_channels_by_l[0])
        )

    @staticmethod
    def _key(carrier: Carrier) -> str:
        l, p = carrier
        return f"l{int(l)}_{'p' if int(p) > 0 else 'n'}"

    def _parity_sector(
        self,
        blocks: Dict[Carrier, torch.Tensor],
        *,
        opposite: bool,
        sample: torch.Tensor,
    ) -> Dict[int, torch.Tensor]:
        out: Dict[int, torch.Tensor] = {}
        for l in range(self.lmax + 1):
            cp = 1 if l % 2 == 0 else -1
            p = -cp if opposite else cp
            out[l] = blocks.get(
                (l, p),
                sample.new_zeros(
                    sample.shape[0], self.channels, 2 * l + 1,
                ),
            )
        return out

    def forward(
        self,
        *,
        node_state_flat: torch.Tensor,
        edge_state_flat: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_attrs: Dict[int, torch.Tensor],
        edge_feats: torch.Tensor,
        z_src: torch.Tensor,
        z_dst: torch.Tensor,
    ) -> Dict[Carrier, torch.Tensor]:
        n_edges = int(edge_state_flat.shape[0])
        if n_edges == 0:
            return {
                (l, p): edge_state_flat.new_zeros(
                    0, self.output_channels_by_l[l], 2 * l + 1,
                )
                for l, p in self.carriers
            }
        edge_blocks = _split_carrier_flat(
            edge_state_flat, self.carriers, self.channels,
        )
        node_blocks = _split_carrier_flat(
            node_state_flat, self.carriers, self.channels,
        )
        src_blocks = {
            carrier: block.index_select(0, edge_src)
            for carrier, block in node_blocks.items()
        }
        dst_blocks = {
            carrier: block.index_select(0, edge_dst)
            for carrier, block in node_blocks.items()
        }
        streams = (
            self.lin_edge(edge_blocks),
            self.lin_src(src_blocks),
            self.lin_dst(dst_blocks),
        )

        contributions: Dict[Carrier, List[torch.Tensor]] = {
            carrier: [] for carrier in self.carriers
        }
        sample = edge_state_flat
        for stream in streams:
            canonical = self._parity_sector(
                stream, opposite=False, sample=sample,
            )
            opposite = self._parity_sector(
                stream, opposite=True, sample=sample,
            )
            canonical_out = self.tp(
                canonical, edge_attrs, path_preserving=True,
            )
            opposite_raw = self.tp(
                opposite, edge_attrs, path_preserving=True,
            )
            for raw_carrier, value in canonical_out.items():
                contributions[(int(raw_carrier[0]), int(raw_carrier[1]))].append(
                    value
                )
            for (l, p), value in opposite_raw.items():
                contributions[(int(l), -int(p))].append(value)

        mixed: Dict[Carrier, torch.Tensor] = {}
        path_features_by_carrier: Dict[Carrier, torch.Tensor] = {}
        for carrier in self.carriers:
            pieces = contributions[carrier]
            if not pieces:
                raise RuntimeError(
                    f"target edge readout has no TP path for carrier {carrier}"
                )
            path_features = torch.cat(pieces, dim=-2)
            path_features_by_carrier[carrier] = path_features
            weight = self.mix_weights[self._key(carrier)].to(
                device=path_features.device,
                dtype=path_features.dtype,
            )
            mixed[carrier] = torch.einsum(
                "...ki,ok->...oi", path_features, weight,
            )

        equivariant_gates: torch.Tensor | None = None
        if self.equivariant_gate_weight is not None:
            invariant_paths = path_features_by_carrier[(0, 1)]
            gate_weight = self.equivariant_gate_weight.to(
                device=invariant_paths.device,
                dtype=invariant_paths.dtype,
            )
            equivariant_gates = torch.sigmoid(
                torch.einsum(
                    "...ki,ok->...oi", invariant_paths, gate_weight,
                )
            )

        radial = self.radial_filter(edge_feats).to(edge_state_flat.dtype)
        radial_offset = 0
        equivariant_gate_offset = 0
        pair_idx = z_src * self.num_elements + z_dst
        edge_input = _split_carrier_flat(
            edge_state_flat, self.carriers, self.channels,
        )
        update: Dict[Carrier, torch.Tensor] = {}
        skip: Dict[Carrier, torch.Tensor] = {}
        for l, p in self.carriers:
            width = self.output_channels_by_l[l]
            value = mixed[(l, p)]
            if self.use_equivariant_gate:
                if int(l) == 0:
                    # DeepH uses SiLU for 0e and tanh for 0o scalar outputs.
                    value = F.silu(value) if int(p) > 0 else torch.tanh(value)
                else:
                    assert equivariant_gates is not None
                    value = value * equivariant_gates[
                        ...,
                        equivariant_gate_offset : equivariant_gate_offset + width,
                        :,
                    ]
                    equivariant_gate_offset += width
            value = value * radial[
                ..., radial_offset : radial_offset + width
            ].unsqueeze(-1)
            radial_offset += width
            post = self.post_linears[self._key((l, p))]
            value = post(
                value.transpose(-2, -1)
            ).transpose(-2, -1)

            key = self._key((l, p))
            old = edge_input[(l, p)]
            # Do not materialize an (E, C_out, C_in) weight tensor.  With
            # many edges that gather alone would retain much memory for
            # backward.  There are only num_species**2 distinct matrices, so
            # apply each to its edge subset and scatter the result instead.
            species_weights = self.species_sc_weights[key].to(
                device=old.device, dtype=old.dtype,
            )
            species_sc = old.new_zeros(
                old.shape[0], width, old.shape[-1],
            )
            for species_pair in range(
                self.num_elements * self.num_elements
            ):
                pair_edges = torch.where(pair_idx == species_pair)[0]
                if pair_edges.numel() == 0:
                    continue
                pair_old = old.index_select(0, pair_edges)
                pair_value = torch.einsum(
                    "oi,eim->eom",
                    species_weights[species_pair],
                    pair_old,
                )
                species_sc.index_copy_(0, pair_edges, pair_value)
            value = value + species_sc

            skip_weight = self.skip_weights[key].to(
                device=old.device, dtype=old.dtype,
            )
            skip[(l, p)] = torch.einsum(
                "oi,eim->eom", skip_weight, old,
            )
            update[(l, p)] = value

        # Match DeepH's e3LayerNorm scope.  The graph mean is shared across
        # edges and multiplicities; only scalar carriers are divided by a
        # graph-wide RMS.  Non-scalars retain their learned bond magnitude.
        # A bias is legal only for the true scalar 0e carrier.
        normed: Dict[Carrier, torch.Tensor] = {}
        for l, p in self.carriers:
            key = self._key((l, p))
            value = update[(l, p)]
            value = value - value.mean(dim=(0, 1), keepdim=True)
            if int(l) == 0:
                graph_rms = (
                    value.pow(2).mean() + 1.0e-10
                ).sqrt()
                value = value / graph_rms
            scale = self.norm_scales[key].to(
                device=value.device, dtype=value.dtype,
            ).view(1, -1, 1)
            value = value * scale
            if int(l) == 0 and int(p) > 0:
                value = value + self.norm_bias_0e.to(
                    device=value.device, dtype=value.dtype,
                ).view(1, -1, 1)
            normed[(l, p)] = skip[(l, p)] + value
        return normed


class LmaxExpansionLayer(nn.Module):
    """Lift an edge_state from ``in_lmax`` to ``out_lmax`` via TP × edge_sh.

    MACE-H pattern: backbone runs at a smaller lmax (e.g., lmax=2 in MACE-H,
    lmax=3 for us), then a single layer of TP with the bond spherical
    harmonics expanded up to ``out_lmax`` produces higher-l output channels
    that the head needs. Equivalent to one ICTDEdgeUpdateBlock's inner-TP
    path but with asymmetric in/out lmax — input has only l ≤ in_lmax
    populated (higher-l slots zero-padded before TP), output spans
    0..out_lmax.

    When ``use_opposite_parity=True``:
      * Internal TP uses ``output_parity_modes='both'``: every triangle-
        allowed ``(l1, l2, l3)`` path is enumerated regardless of parity.
      * ``message_linear`` becomes :class:`PathParityAwareLinearSO3`
        (per-(l, p) carrier).
      * ``norm`` becomes :class:`ParityAwareEquivariantRMSNorm`.
      * Output flat layout is keyed by the carrier list
        :func:`make_o3_carriers` (``[(0,+), (1,-), (1,+), (2,+), (2,-),
        ..., (out_lmax, ±)]``) — see :func:`carrier_total_dim` for width.
      * Residual skip still applies, but only to the canonical
        ``(l, (-1)^l)`` slots that existed in the backbone output;
        opposite-parity slots start from the TP contribution alone.

    When ``use_opposite_parity=False`` (default), the canonical-only path is used and
    the output is the standard per-l flat layout
    ``(E, channels * Σ_{l=0..out_lmax}(2l+1))``.

    Equivariance: TP uses :class:`OrbitalIrrepTensorProduct` (CG-correct);
    the per-carrier Linear acts on channel dim only; the per-carrier RMS
    norm divides by a rotation/parity-invariant scalar; residual skip on
    canonical slots is shape- and parity-compatible.
    """

    def __init__(
        self,
        *,
        channels: int,
        in_lmax: int,
        out_lmax: int,
        radial_basis: int,
        equivariant_norm: str = "per-l",
        fc_hidden: int = 64,
        use_opposite_parity: bool = False,
    ):
        super().__init__()
        if int(out_lmax) <= int(in_lmax):
            raise ValueError(
                f"LmaxExpansionLayer requires out_lmax > in_lmax, "
                f"got in_lmax={in_lmax}, out_lmax={out_lmax}"
            )
        self.channels = int(channels)
        self.in_lmax = int(in_lmax)
        self.out_lmax = int(out_lmax)
        self.radial_basis = int(radial_basis)
        self.use_opposite_parity = bool(use_opposite_parity)
        # TP at out_lmax — enumerates all (l1, l2, l3) paths with l3 ≤ out_lmax.
        # When x1 has zero blocks at l > in_lmax (we pad), only paths with
        # l1 ≤ in_lmax contribute. Output spans 0..out_lmax via l2 = edge_sh
        # reaching the higher slots. In opposite-parity mode we also keep
        # paths where p1 * p2 != canonical(l3), routed to (l3, -canonical(l3)).
        tp_mode = "both" if self.use_opposite_parity else "canonical"
        self.tp = OrbitalIrrepTensorProduct(
            max_l=self.out_lmax,
            channels=self.channels,
            path_normalization=True,
            output_parity_modes=tp_mode,
        )
        self.fc = nn.Sequential(
            nn.Linear(self.radial_basis, fc_hidden),
            nn.SiLU(),
            nn.Linear(fc_hidden, fc_hidden),
            nn.SiLU(),
            nn.Linear(fc_hidden, self.tp.num_paths * self.channels),
        )
        if self.use_opposite_parity:
            # Carrier list for the OUTPUT layout: (l, ±parity) for l=0..out_lmax
            # following make_o3_carriers order (canonical before opposite at
            # each l, (0, -1) omitted).
            self.out_carriers: List[Carrier] = make_o3_carriers(self.out_lmax)
            # Message linear: per-(l, p) — input dim = n_paths_for_(l,p) × channels
            self.message_linear = PathParityAwareLinearSO3(
                in_channels_by_carrier={
                    (l, p): int(self.tp.path_counts_by_l_parity.get((l, p), 0)) * self.channels
                    for (l, p) in self.out_carriers
                },
                out_channels=self.channels,
            )
            # Per-carrier RMS norm (one γ scalar per (l, p) slot)
            self.norm = ParityAwareEquivariantRMSNorm(carriers=self.out_carriers)
        else:
            # Canonical-only carrier list
            self.out_carriers = [
                (l, 1 if l % 2 == 0 else -1) for l in range(self.out_lmax + 1)
            ]
            self.message_linear = PathPreservingLinearSO3(
                in_channels_by_l={
                    l: int(self.tp.path_counts_by_l.get(l, 0)) * self.channels
                    for l in range(self.out_lmax + 1)
                },
                out_channels=self.channels,
                lmax=self.out_lmax,
            )
            self.norm = _build_equivariant_norm(
                self.channels, self.out_lmax, equivariant_norm,
            )

    @property
    def output_flat_dim(self) -> int:
        """Trailing-dim width of the flat tensor returned by ``forward``.

        In canonical mode: ``channels * Σ_{l=0..out_lmax}(2l+1)`` (same as
        the legacy per-l flat width).

        In opposite-parity mode: ``carrier_total_dim(out_carriers,
        channels)`` — strictly larger because each l>0 contributes BOTH
        a canonical and an opposite slot.
        """
        return carrier_total_dim(self.out_carriers, self.channels)

    def forward(
        self,
        edge_state_in: torch.Tensor,
        edge_attrs: Dict[int, torch.Tensor],
        edge_feats: torch.Tensor,
    ) -> torch.Tensor:
        """``edge_state_in``: (E, channels * Σ_{l=0..in_lmax}(2l+1)) — backbone
        output, canonical-only flat layout.

        ``edge_attrs``: dict {l: (E, 1, 2l+1)} for l = 0..out_lmax (or higher).
        ``edge_feats``: (E, radial_basis) — RBF for per-path gates.

        Returns: flat tensor of shape ``(E, self.output_flat_dim)``. Layout
        depends on ``use_opposite_parity`` — see the property docstring.
        """
        n_edges = int(edge_state_in.shape[0])
        out_dim = self.output_flat_dim
        if n_edges == 0:
            return edge_state_in.new_zeros((0, out_dim))
        in_blocks = _split_flat_irreps(edge_state_in, self.channels, self.in_lmax)
        # Zero-pad to out_lmax for the TP. The TP iterates over its full
        # ``max_l = out_lmax`` path list; paths that need x1[l > in_lmax]
        # contribute zero (input is zero there). The valuable paths are
        # those with l1 ≤ in_lmax and l2 spanning up to out_lmax — they
        # populate the previously-empty l3 ∈ (in_lmax, out_lmax] slots.
        padded_blocks = dict(in_blocks)
        for l in range(self.in_lmax + 1, self.out_lmax + 1):
            padded_blocks[l] = edge_state_in.new_zeros(
                (n_edges, self.channels, 2 * l + 1),
            )
        gates = self.fc(edge_feats).to(dtype=edge_state_in.dtype)

        if self.use_opposite_parity:
            # tp_out: Dict[(l, p), tensor (E, n_paths_for_(l,p) * channels, 2l+1)]
            tp_out = self.tp(padded_blocks, edge_attrs, gates, path_preserving=True)
            normed = self.norm(self.message_linear(tp_out))
            # Residual skip: only the canonical (l, (-1)^l) slots get the
            # backbone's existing canonical values added — opposite-parity
            # slots start from zero baseline (no canonical counterpart in
            # the input flat tensor).
            for l in range(self.in_lmax + 1):
                cp = 1 if l % 2 == 0 else -1
                if (l, cp) in normed:
                    normed[(l, cp)] = normed[(l, cp)] + in_blocks[l]
            return _merge_carrier_flat(normed, self.out_carriers, self.channels)
        else:
            tp_out = self.tp(padded_blocks, edge_attrs, gates, path_preserving=True)
            out_flat = self.message_linear(tp_out)
            out_flat = self.norm(out_flat)
            # Residual skip for the pre-existing 0..in_lmax slots so the
            # expansion is purely additive on the channels it can preserve.
            out_blocks = _split_flat_irreps(out_flat, self.channels, self.out_lmax)
            for l in range(self.in_lmax + 1):
                out_blocks[l] = out_blocks[l] + in_blocks[l]
            return _merge_flat_irreps(out_blocks, self.channels, self.out_lmax)


class ICTDFusionGeometryBackbone(nn.Module):
    """Standalone ICTC-style SO(3) fusion geometry backbone.

    This version keeps the public model option but builds the geometry
    representation entirely inside this package:

    * edge harmonics and radial features drive each ICTC interaction directly,
      matching the MACE/MLFF data flow `(node_feats, edge_attrs, edge_feats)`.
    * standalone ICTC pure-U product blocks perform MACE-style symmetric
      product-basis contractions on the scattered edge messages.
    * a standalone ICTC pure-U fusion mix contracts concatenated interaction
      states into a cross-depth fusion state.

    The module still stops before any energy readout; it only returns geometry
    features consumed by the double-cover Hamiltonian head.
    """

    def __init__(
        self,
        *,
        hidden_dim: int,
        num_layers: int,
        radial_basis: int,
        cutoff: float,
        max_atomic_number: int,
        max_geometric_l: int,
        equiv_channels: int | None = None,
        num_interaction: int = 2,
        save_contraction_order: int = 3,
        function_type: str = "gaussian",
        species_list: List[int] | None = None,
        equivariant_norm: str = "per-l",
        pre_product_equivariant_norm: str | None = None,
        edge_update_mode: str = "multi",
        edge_state_route: str = "recurrent",
        node_update_style: str = "ictd-product",
        node_readout_mode: str = "fusion-mix",
        exclude_self_loops_from_node_mp: bool = False,
        node_interaction_use_edge_state: bool = False,
        node_equivariant_gate: bool = False,
        edge_equivariant_gate: bool = False,
        edge_post_linear: bool = False,
        edge_tp_preserve_streams: bool = False,
        radial_basis_type: str = "bessel",
        angular_basis_type: str = "harmonic",
        post_backbone_edge_mp_layers: int = 0,
        use_pre_product_norm: bool = True,
        backbone_max_l: int | None = None,
        use_opposite_parity: bool = False,
        final_node_opposite_l1: bool = False,
        final_edge_multiplicities: List[int] | None = None,
        cutoff_mode: str = "hard",
    ):
        super().__init__()
        if edge_update_mode not in {"multi", "no-multi"}:
            raise ValueError(
                "edge_update_mode must be 'multi' or 'no-multi', "
                f"got {edge_update_mode!r}"
            )
        self.edge_update_mode = str(edge_update_mode)
        if edge_state_route not in {"recurrent", "post-only"}:
            raise ValueError(
                "edge_state_route must be 'recurrent' or 'post-only', "
                f"got {edge_state_route!r}"
            )
        self.edge_state_route = str(edge_state_route)
        if node_update_style not in {"ictd-product", "deeph-residual"}:
            raise ValueError(
                "node_update_style must be 'ictd-product' or "
                f"'deeph-residual', got {node_update_style!r}"
            )
        self.node_update_style = str(node_update_style)
        self.node_interaction_use_edge_state = bool(
            node_interaction_use_edge_state
        )
        self.node_equivariant_gate = bool(node_equivariant_gate)
        if angular_basis_type not in {"harmonic", "deeph-sbf"}:
            raise ValueError(
                "angular_basis_type must be 'harmonic' or 'deeph-sbf', "
                f"got {angular_basis_type!r}"
            )
        self.angular_basis_type = str(angular_basis_type)
        if (
            self.node_interaction_use_edge_state
            and self.edge_state_route != "recurrent"
        ):
            raise ValueError(
                "node_interaction_use_edge_state=True requires "
                "edge_state_route='recurrent'"
            )
        if self.node_equivariant_gate and self.node_update_style != "deeph-residual":
            raise ValueError(
                "node_equivariant_gate=True requires "
                "node_update_style='deeph-residual'"
            )
        if self.node_equivariant_gate and node_readout_mode in (
            "nde-chain", "nde-chain-attn",
        ):
            raise ValueError(
                "node_equivariant_gate=True is a DeepH convolution and "
                "cannot emit the MACE-specific NDE expansion seed"
            )
        if int(post_backbone_edge_mp_layers) < 0:
            raise ValueError(
                "post_backbone_edge_mp_layers must be >=0, got "
                f"{post_backbone_edge_mp_layers}"
            )
        # tiered lmax: shrink the backbone to a smaller lmax for
        # parameter efficiency (MACE-H runs backbone at lmax=2 and expands
        # to lmax=4 via NDE, then to lmax=5 via EdgeUpdate). When
        # backbone_max_l < max_geometric_l, the backbone modules
        # (interactions, products, in-loop edge_update_blocks, fusion_mix,
        # layer/pre-product norms, edge_init_sh_proj, fusion_input_scales,
        # node_per_layer_readouts) are sized for backbone_max_l, while the
        # head-side modules (edge_equiv_project, post_backbone_edge_mp,
        # neighbor_agg) stay at max_geometric_l. A new
        # ``LmaxExpansionLayer`` lifts the backbone's edge_state from
        # backbone_max_l to max_geometric_l after the main loop, so the
        # head receives full-lmax features.
        if backbone_max_l is None:
            backbone_max_l = int(max_geometric_l)
        backbone_max_l = int(backbone_max_l)
        if backbone_max_l < 0:
            raise ValueError(f"backbone_max_l must be >=0, got {backbone_max_l}")
        if backbone_max_l > int(max_geometric_l):
            raise ValueError(
                f"backbone_max_l ({backbone_max_l}) cannot exceed "
                f"max_geometric_l ({max_geometric_l})"
            )
        self.backbone_max_l = backbone_max_l
        # add explicit flag so callers can disable the
        # pre_product_norms RMSNorm at runtime (e.g., when evaluating an
        # old ckpt that was trained before the
        # pre-norm was added — its missing buffers fresh-init with gamma=1, but
        # RMSNorm still rescales magnitudes which corrupts the
        # forward). The module list is ALWAYS created so that
        # state_dict shapes don't depend on the flag (avoids fragile
        # load-time logic); the forward branches on this boolean.
        self.use_pre_product_norm = bool(use_pre_product_norm)
        self.pre_product_equivariant_norm = (
            str(equivariant_norm)
            if pre_product_equivariant_norm is None
            else str(pre_product_equivariant_norm)
        )
        self.post_backbone_edge_mp_layers = int(post_backbone_edge_mp_layers)
        if self.edge_state_route == "post-only" and self.post_backbone_edge_mp_layers < 1:
            raise ValueError(
                "edge_state_route='post-only' requires at least one "
                "post-backbone edge layer"
            )
        # The main ICTC Pure-U backbone remains in the compact canonical
        # carrier layout.  When enabled, the post-backbone edge chain is
        # widened to explicit (l, parity) carriers and propagates both
        # parities.  This is the first point where the Hamiltonian-specific
        # output needs the full O(3) direct sum used by DeepH/MACE-H.
        self.use_opposite_parity = bool(use_opposite_parity)
        self.final_node_opposite_l1 = bool(final_node_opposite_l1)
        if self.final_node_opposite_l1 and not self.use_opposite_parity:
            raise ValueError(
                "final_node_opposite_l1=True requires "
                "use_opposite_parity=True"
            )
        if self.final_node_opposite_l1 and self.backbone_max_l < 1:
            raise ValueError(
                "final_node_opposite_l1=True requires backbone_max_l >= 1"
            )
        self.final_edge_multiplicities = (
            None
            if final_edge_multiplicities is None
            else [int(v) for v in final_edge_multiplicities]
        )
        if self.final_edge_multiplicities is not None:
            if not self.use_opposite_parity:
                raise ValueError(
                    "final_edge_multiplicities requires use_opposite_parity=True"
                )
            expected = int(max_geometric_l) + 1
            if len(self.final_edge_multiplicities) != expected:
                raise ValueError(
                    "final_edge_multiplicities must provide one width for "
                    f"every l=0..{int(max_geometric_l)}; expected {expected}, "
                    f"got {self.final_edge_multiplicities}"
                )
            if any(width < 1 for width in self.final_edge_multiplicities):
                raise ValueError(
                    "final_edge_multiplicities must all be positive, got "
                    f"{self.final_edge_multiplicities}"
                )
        direct_target_closes_o3 = (
            self.final_edge_multiplicities is not None
            and self.final_node_opposite_l1
            and self.edge_state_route == "recurrent"
        )
        if (
            self.use_opposite_parity
            and self.post_backbone_edge_mp_layers < 2
            and not direct_target_closes_o3
        ):
            raise ValueError(
                "use_opposite_parity=True requires at least two "
                "post_backbone_edge_mp_layers. One canonical×bond tensor "
                "product can create opposite-parity l>0 carriers, but a "
                "second carrier-aware layer is required to close the O(3) "
                "carrier set and generate the (l=0, parity=-1) pseudoscalar. "
                "The exception is a target-multiplicity final edge fed by "
                "the explicit final 1e node carrier, which generates 0o in "
                "that final tensor product exactly as DeepH-E3 does."
            )
        # node readout mode.
        # - "fusion-mix" (default): concat all L layer outputs along channel
        #   dim, then reduce 192->96 + Pure-U symmetric_contractions +
        #   linear + RMS norm. Single-shot cross-layer mix.
        # - "per-layer-sum": per-layer StandaloneEquivariantChannelLinearSO3Rect
        #   readout (hidden_dim -> equiv_channels) + learnable per-layer
        #   scale + sum across layers + RMS norm. Equivalent to MACE
        #   classical energy readout (sum_i Linear_i(h_i)). No bottleneck
        #   reduce, each layer has dedicated readout weights.
        if node_readout_mode not in {"fusion-mix", "per-layer-sum", "nde-chain", "nde-chain-attn"}:
            raise ValueError(
                "node_readout_mode must be 'fusion-mix', 'per-layer-sum', "
                f"'nde-chain', or 'nde-chain-attn', got {node_readout_mode!r}"
            )
        self.node_readout_mode = str(node_readout_mode)
        # MACE-H keeps strict self-loop edges for the Hamiltonian edge
        # decoder but removes them from the main MACE node interactions.
        # Keep this opt-in for checkpoint/curve compatibility; the full edge
        # tensors below still retain self-loops for edge-state propagation and
        # the onsite head.
        self.exclude_self_loops_from_node_mp = bool(
            exclude_self_loops_from_node_mp
        )
        self.edge_equivariant_gate = bool(edge_equivariant_gate)
        self.edge_post_linear = bool(edge_post_linear)
        self.edge_tp_preserve_streams = bool(edge_tp_preserve_streams)
        # Neighbor aggregation: per-layer edge_state → equiv_channels projection,
        # per-atom neighbor aggregation, per-layer equivariant Linear + scale,
        # sum across layers, equivariant norm. Produces a per-atom feature that
        # represents "atom_i's view of incoming edges, processed by every
        # interaction layer's edge chain". Toggled by
        # ``head_onsite_source=edge_neighbor_agg`` (which sets
        # ``enable_neighbor_agg`` on this backbone). Modules built unconditionally
        # (~120k params) to keep the API simple — runtime cost is only paid when
        # the flag is on.
        self.enable_neighbor_agg = False
        self.hidden_dim = int(hidden_dim)
        self.cutoff = float(cutoff)
        self.cutoff_mode = str(cutoff_mode)
        if self.cutoff_mode not in {"hard", "full-aij"}:
            raise ValueError(
                "cutoff_mode must be 'hard' or 'full-aij', "
                f"got {cutoff_mode!r}"
            )
        self.max_atomic_number = int(max_atomic_number)
        self.max_geometric_l = int(max_geometric_l)
        self.equiv_channels = (
            max(4, self.hidden_dim // 4) if equiv_channels is None else int(equiv_channels)
        )
        self.num_interaction = int(num_interaction)
        if self.num_interaction < 2:
            raise ValueError(f"num_interaction must be >= 2, got {num_interaction}")
        self.save_contraction_order = int(save_contraction_order)
        self.number_of_basis = int(radial_basis)
        self.radial_basis_type = str(radial_basis_type).lower()
        if self.cutoff_mode == "full-aij" and self.radial_basis_type != "gaussian":
            raise ValueError(
                "cutoff_mode='full-aij' requires a Gaussian radial basis "
                "whose values remain defined beyond cutoff"
            )
        self.function_type = str(function_type)
        # Species indexing. ``species_list`` (when given) compacts the
        # per-element embeddings / U-tensors / sc weights to just the
        # Z values actually present in the dataset. Without it we fall
        # back to the legacy "Z is the index" mode where ``num_elements
        # = max_atomic_number + 1`` (mostly dead rows). Compact mode
        # matches DeepH-E3's ``num_species`` convention.
        if species_list is not None and len(species_list) > 0:
            sorted_species = sorted({int(z) for z in species_list})
            self.species_list: List[int] = sorted_species
            self.num_elements = len(sorted_species)
            max_z = max(sorted_species)
            species_map = torch.full((int(max_z) + 1,), -1, dtype=torch.long)
            for compact_idx, z in enumerate(sorted_species):
                species_map[int(z)] = int(compact_idx)
        else:
            self.species_list = None
            self.num_elements = self.max_atomic_number + 1
            # Identity mapping so the forward path can always do
            # ``species_map.index_select(0, z)`` without branching.
            species_map = torch.arange(self.num_elements, dtype=torch.long)
        self.register_buffer("species_map", species_map, persistent=True)

        self.embedding = nn.Embedding(self.num_elements, self.hidden_dim)
        self.state_mlp = nn.Sequential(
            nn.Linear(ELECTRONIC_STATE_CONDITION_DIM, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.radial = RadialBasis(
            self.number_of_basis,
            self.cutoff,
            basis_type=self.radial_basis_type,
        )
        self.edge_scalar_mlp = nn.Sequential(
            nn.Linear(2 * self.hidden_dim + self.number_of_basis, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        # MLFF-aligned interactions. Each layer's gate filter is computed
        # inside the interaction from raw RBF via a 4-layer MLP; no
        # backbone-level ``edge_attr`` is fed in. First layer has no
        # self-connection (mirrors MLFF's ``use_self_connection=(layer_idx > 0)``).
        self.interactions = nn.ModuleList(
            [
                ICTDEdgeNodeInteractionBlock(
                    channels=self.hidden_dim,
                    lmax=self.backbone_max_l,  # tiered: backbone runs at smaller lmax
                    radial_basis=self.number_of_basis,
                    num_elements=self.num_elements,
                    use_self_connection=(
                        self.node_update_style == "deeph-residual"
                        or layer_idx > 0
                    ),
                    emit_expansion_seed=(
                        layer_idx == 0
                        and self.node_readout_mode in ("nde-chain", "nde-chain-attn")
                    ),
                    include_edge_state=self.node_interaction_use_edge_state,
                    use_equivariant_gate=self.node_equivariant_gate,
                    opposite_output_l=(
                        1
                        if self.final_node_opposite_l1
                        and layer_idx == self.num_interaction - 1
                        else None
                    ),
                )
                for layer_idx in range(self.num_interaction)
            ]
        )
        # DeepH-E3's refined final node irreps add only ``32x1e`` to the
        # otherwise canonical node state.  The extra carrier is created by
        # the final node convolution above, then receives its own equivariant
        # channel map and RMS norm.  It is used only to condition the full-O(3)
        # edge decoder; the compact canonical ICTC trunk stays unchanged.
        if self.final_node_opposite_l1:
            self.final_node_opposite_post = nn.Linear(
                self.hidden_dim, self.hidden_dim, bias=False,
            )
            self.final_node_opposite_norm = ParityAwareEquivariantRMSNorm(
                carriers=[(1, 1)],
            )
        else:
            self.final_node_opposite_post = None
            self.final_node_opposite_norm = None
        # DeepH-E3 applies an equivariant Linear after each node convolution,
        # then graph norm and an identity/projection skip.  Keep that route
        # separate from the ICTC Pure-U product path so an accuracy ablation
        # does not retain dead multi-body parameters.
        self.deeph_node_post = nn.ModuleList(
            [
                StandaloneEquivariantChannelLinearSO3Rect(
                    in_channels=self.hidden_dim,
                    out_channels=self.hidden_dim,
                    lmax=self.backbone_max_l,
                    bias=True,
                )
                for _ in range(self.num_interaction)
            ]
            if self.node_update_style == "deeph-residual"
            else []
        )
        # Legacy recurrent equivariant edge route (DeepH-E3
        # ``EdgeUpdateBlock``-style). One block follows each node product,
        # except that a target-multiplicity final block replaces the last
        # compact update instead of being appended as an extra fourth block.
        # ``post-only`` omits this entire bank because none of these edge
        # states conditions a later node interaction; the NDE-conditioned
        # post-edge chain becomes the sole learned edge route instead.
        if self.edge_state_route == "recurrent":
            recurrent_edge_block_count = self.num_interaction - (
                1 if self.final_edge_multiplicities is not None else 0
            )
            self.edge_update_blocks = nn.ModuleList(
                [
                    ICTDEdgeUpdateBlock(
                        channels=self.hidden_dim,
                        lmax=self.backbone_max_l,
                        radial_basis=self.number_of_basis,
                        num_elements=self.num_elements,
                        edge_contraction_order=self.save_contraction_order,
                        equivariant_norm=equivariant_norm,
                        edge_update_mode=self.edge_update_mode,
                        use_equivariant_gate=self.edge_equivariant_gate,
                        use_post_linear=self.edge_post_linear,
                        preserve_input_streams=self.edge_tp_preserve_streams,
                    )
                    for _ in range(recurrent_edge_block_count)
                ]
            )
        else:
            # MACE-H updates the edge state only after NodeDegreeExpansion.
            # Omitting the three ICTC in-loop modules removes parameters and
            # computation from a state that the node backbone never reads.
            self.edge_update_blocks = nn.ModuleList()
        # PostBackboneEdgeMP: edge refinement after the node backbone. In the
        # ``nde-chain`` readout, round i is conditioned by NDE_i, matching the
        # ordering of MACE-H's three NDE -> EdgeUpdate pairs. The historical
        # in-loop ICTC edge updates remain a separate, earlier recurrent edge
        # path; unlike MACE-H they do not feed the node backbone and must not be
        # counted as additional MACE-H blocks. Reuses ICTDEdgeUpdateBlock with
        # edge_contraction_order=0
        # (no Pure-U multi-body) and edge_update_mode='no-multi' for the
        # cheapest per-layer cost — per-l channel mix + inner TP × bond-SH
        # + species-pair sc + norm + skip. Each layer holds
        # per-edge tensors only. Default 0 keeps existing
        # behaviour.
        if self.post_backbone_edge_mp_layers > 0:
            self.post_backbone_edge_mp = nn.ModuleList(
                [
                    ICTDEdgeUpdateBlock(
                        channels=self.hidden_dim,
                        lmax=self.max_geometric_l,
                        radial_basis=self.number_of_basis,
                        num_elements=self.num_elements,
                        edge_contraction_order=0,        # no multi-body
                        equivariant_norm=equivariant_norm,
                        edge_update_mode="no-multi",     # explicit skip path
                        use_opposite_parity=self.use_opposite_parity,
                        use_equivariant_gate=self.edge_equivariant_gate,
                        use_post_linear=self.edge_post_linear,
                        preserve_input_streams=self.edge_tp_preserve_streams,
                    )
                    for _ in range(self.post_backbone_edge_mp_layers)
                ]
            )
        else:
            self.post_backbone_edge_mp = None
        self.target_multiplicity_edge_readout = (
            TargetMultiplicityEdgeReadout(
                channels=self.hidden_dim,
                lmax=self.max_geometric_l,
                radial_basis=self.number_of_basis,
                num_elements=self.num_elements,
                output_channels_by_l={
                    l: self.final_edge_multiplicities[l]
                    for l in range(self.max_geometric_l + 1)
                },
                use_equivariant_gate=self.edge_equivariant_gate,
            )
            if self.final_edge_multiplicities is not None
            else None
        )
        # Per-l projection of the bond spherical-harmonic ``(E, 1, 2l+1)``
        # to ``(E, C, 2l+1)`` for initialising the l>0 edge-state slots
        # with bond geometry. Without this the l>0 slots start zero and
        # only warm up after the first inner-TP pass — initialising from
        # bond-SH shortens the path to high-l edge features and matches
        # DeepH-E3's edge-state initialisation. ``bias=False`` keeps the
        # projection equivariant for l>0 (a bias would inject a constant
        # to the ``(2l+1)`` index, which is not rotation-invariant).
        # This SH initializer belongs only to the recurrent route, whose edge
        # state lives at backbone_max_l. Post-only starts from a radial scalar
        # directly at max_geometric_l and lets edge tensor products create the
        # non-scalar carriers.
        self.edge_init_sh_proj = nn.ModuleDict(
            {
                str(l): nn.Linear(1, self.hidden_dim, bias=False)
                for l in range(1, self.backbone_max_l + 1)
            }
            if self.edge_state_route == "recurrent"
            else {}
        )
        self.post_edge_radial_init = (
            nn.Linear(self.number_of_basis, self.hidden_dim, bias=False)
            if self.edge_state_route == "post-only"
            else None
        )
        # Projection of the final propagated edge state to the head's
        # ``equiv_channels`` width — per l, channel-only Linear
        # (equivariance preserved trivially).
        self.edge_equiv_project = nn.ModuleDict(
            {
                str(k): nn.Linear(
                    self.hidden_dim,
                    self.equiv_channels,
                    bias=False,
                )
                for k in range(self.max_geometric_l + 1)
            }
        )
        if self.use_opposite_parity:
            self.o3_edge_carriers: List[Carrier] = make_o3_carriers(
                self.max_geometric_l, include_l0_opposite=True,
            )
            self.edge_equiv_project_o3 = nn.ModuleDict(
                {
                    f"l{k}_{'p' if p > 0 else 'n'}": nn.Linear(
                        self.hidden_dim,
                        self.equiv_channels,
                        bias=False,
                    )
                    for k, p in self.o3_edge_carriers
                }
            )
        else:
            # Preserve the exact default parameter/state-dict surface.  Full
            # O(3) projection banks only exist in the explicitly opted-in
            # model; otherwise old checkpoints do not acquire dead parameters.
            self.o3_edge_carriers = []
            self.edge_equiv_project_o3 = nn.ModuleDict()
        # tiered: backbone Pure-U / fusion runs at backbone_max_l. The
        # ``> 3`` test picks Bridge-U for high orbital l where Pure-U U
        # tensor construction is impractical. Backbone tier uses
        # backbone_max_l for this gating.
        product_cls = (
            StandaloneICTDBridgeUProductBasisBlockSO3
            if self.backbone_max_l > 3
            else StandaloneICTDPureUProductBasisBlockSO3
        )
        fusion_mix_cls = (
            StandaloneICTDBridgeUFusionMixBlockSO3
            if self.backbone_max_l > 3
            else StandaloneICTDPureUFusionMixBlockSO3
        )
        self.ictd_fusion_product_backend = "ictd-bridge-u" if self.backbone_max_l > 3 else "ictd-pure-u"
        self.pure_u_products = nn.ModuleList(
            [
                product_cls(
                    num_elements=self.num_elements,
                    channels=self.hidden_dim,
                    lmax=self.backbone_max_l,
                    target_lmax=self.backbone_max_l,
                    correlation=self.save_contraction_order,
                )
                for _ in range(self.num_interaction)
            ]
            if self.node_update_style == "ictd-product"
            else [nn.Identity() for _ in range(self.num_interaction)]
        )
        self.fusion_channels = max(1, (self.hidden_dim * self.num_interaction + 1) // 2)
        self.pure_u_fusion_mix = fusion_mix_cls(
            num_elements=self.num_elements,
            in_channels=self.hidden_dim * self.num_interaction,
            hidden_channels=self.fusion_channels,
            lmax=self.backbone_max_l,
            correlation=self.save_contraction_order,
        )
        self._init_geometry_pure_u_stable_()
        self.fusion_input_scales = nn.Parameter(
            torch.ones(self.num_interaction)
        )
        # Backbone-side norms (operate on backbone hidden state at backbone_max_l)
        self.layer_rms_norms = nn.ModuleList(
            [
                _build_equivariant_norm(self.hidden_dim, self.backbone_max_l, equivariant_norm)
                for _ in range(self.num_interaction)
            ]
        )
        # The interaction outputs grow with depth, and the product squares
        # them. A `pre_product_norms` RMSNorm on the
        # interaction message BEFORE the product brings the product's input
        # back to std≈1, so the product output stays of order one.
        # Bypassed on layer 0, which has no product.
        self.pre_product_norms = nn.ModuleList(
            [
                _build_equivariant_norm(
                    self.hidden_dim,
                    self.backbone_max_l,
                    self.pre_product_equivariant_norm,
                )
                for _ in range(self.num_interaction)
            ]
            if self.node_update_style == "ictd-product"
            else [nn.Identity() for _ in range(self.num_interaction)]
        )
        self.fusion_rms_norm = _build_equivariant_norm(
            self.fusion_channels, self.backbone_max_l, equivariant_norm,
        )
        # tiered lmax: optional LmaxExpansionLayer to lift edge_state from
        # backbone_max_l to max_geometric_l. Built only when
        # backbone_max_l < max_geometric_l. Bypassed (set to None) in the
        # uniform-lmax case so existing ckpts and behaviour are preserved.
        if (
            self.edge_state_route == "recurrent"
            and self.backbone_max_l < self.max_geometric_l
        ):
            self.lmax_expansion_layer = LmaxExpansionLayer(
                channels=self.hidden_dim,
                in_lmax=self.backbone_max_l,
                out_lmax=self.max_geometric_l,
                radial_basis=self.number_of_basis,
                equivariant_norm=equivariant_norm,
            )
        else:
            self.lmax_expansion_layer = None
        # Backbone now emits ONLY the fusion (gmix) output — no per-layer
        # concat. Trust gmix's cross-layer contraction as a complete
        # multi-layer summary; downstream adapter ``Linear`` plays the
        # role of ``linear_up`` before the head.
        if self.node_readout_mode == "per-layer-sum":
            # per-layer dedicated equivariant readout +
            # learnable per-layer scale + sum. No bottleneck reduce.
            # ``StandaloneEquivariantChannelLinearSO3Rect`` is per-l
            # nn.Linear under the hood (bias=False) — equivariance
            # preserved trivially (acts only on channel axis).
            self.node_per_layer_readouts = nn.ModuleList(
                [
                    StandaloneEquivariantChannelLinearSO3Rect(
                        in_channels=self.hidden_dim,
                        out_channels=self.equiv_channels,
                        lmax=self.max_geometric_l,
                        bias=False,
                    )
                    for _ in range(self.num_interaction)
                ]
            )
            self.node_readout_scales = nn.Parameter(
                torch.ones(self.num_interaction)
            )
            # final sc+contraction at the readout (mirror of what
            # fusion_mix's symmetric_contractions provided). Reuses
            # ``StandaloneICTDPureUProductBasisBlockSO3`` (same module
            # as per-layer ``pure_u_products[i]``) at the head end. The
            # sc input is the per-layer-summed features themselves, so
            # the block acts as: ``out = linear(symcontract(summed)) + summed``.
            # Default on for F1 to preserve fusion_mix's multi-body
            # expressivity.
            readout_product_cls = (
                StandaloneICTDBridgeUProductBasisBlockSO3
                if self.max_geometric_l > 3
                else StandaloneICTDPureUProductBasisBlockSO3
            )
            self.node_readout_product = readout_product_cls(
                num_elements=self.num_elements,
                channels=self.equiv_channels,
                lmax=self.max_geometric_l,
                target_lmax=self.max_geometric_l,
                correlation=self.save_contraction_order,
            )
            self.node_readout_norm = _build_equivariant_norm(
                self.equiv_channels, self.max_geometric_l, equivariant_norm,
            )
            self.output_scalar_dim = self.equiv_channels
            self.output_equiv_dim = self.equiv_channels
        elif self.node_readout_mode in ("nde-chain", "nde-chain-attn"):
            # MACE-H-style NodeDegreeExpansion chain. Per layer i:
            #   h_i' = hidden_linear_i(layer_state_i)
            #   u_i' = up_linear_i(up_i)
            #   z_i  = norm_i(lin_post_i(TP_i(h_i', u_i'))
            #               + sc_species_i(layer_state_i))
            #   up_{i+1} = z_i + skip_i(layer_state_i)
            # ``up_0`` is the first interaction's independent projection of
            # its aggregated pre-product message, matching MACE-H's
            # ``InteractionBlockUp.linear_up_expansion`` branch.
            #
            # Final ``up_N`` is normalized and projected to ``equiv_channels``
            # via the same per-layer-sum readout path (lin → norm), so the
            # downstream head sees a tensor of identical shape to
            # ``per-layer-sum`` or ``fusion-mix`` outputs. No head changes
            # needed.
            #
            # The TP remains the ICTC-native ``OrbitalIrrepTensorProduct``
            # rather than e3nn's ``SeparateWeightTensorProduct``. MACE-H's
            # Gate nonlinearity is intentionally not approximated here: a
            # scalar-only activation/gate with a different irrep allocation
            # would be a separate architectural variable. All surrounding
            # linear, species-aware self-connection, normalization and skip
            # operations follow the reference order.
            self.nde_chain_hidden_pre = nn.ModuleList(
                [
                    StandaloneEquivariantChannelLinearSO3Rect(
                        in_channels=self.hidden_dim,
                        out_channels=self.hidden_dim,
                        lmax=self.max_geometric_l,
                        bias=False,
                    )
                    for _ in range(self.num_interaction)
                ]
            )
            self.nde_chain_up_pre = nn.ModuleList(
                [
                    StandaloneEquivariantChannelLinearSO3Rect(
                        in_channels=self.hidden_dim,
                        out_channels=self.hidden_dim,
                        lmax=self.max_geometric_l,
                        bias=False,
                    )
                    for _ in range(self.num_interaction)
                ]
            )
            self.nde_chain_tps = nn.ModuleList(
                [
                    OrbitalIrrepTensorProduct(
                        max_l=self.max_geometric_l,
                        channels=self.hidden_dim,
                        path_normalization=True,
                    )
                    for _ in range(self.num_interaction)
                ]
            )
            self.nde_chain_lin_post = nn.ModuleList(
                [
                    StandaloneEquivariantChannelLinearSO3Rect(
                        in_channels=self.hidden_dim,
                        out_channels=self.hidden_dim,
                        lmax=self.max_geometric_l,
                        bias=True,
                    )
                    for _ in range(self.num_interaction)
                ]
            )
            self.nde_chain_self_connections = nn.ModuleList(
                [
                    SpeciesAwareLinearSO3(
                        self.num_elements,
                        self.hidden_dim,
                        self.max_geometric_l,
                    )
                    for _ in range(self.num_interaction)
                ]
            )
            self.nde_chain_block_norms = nn.ModuleList(
                [
                    _build_equivariant_norm(
                        self.hidden_dim,
                        self.max_geometric_l,
                        equivariant_norm,
                    )
                    for _ in range(self.num_interaction)
                ]
            )
            self.nde_chain_skips = nn.ModuleList(
                [
                    StandaloneEquivariantChannelLinearSO3Rect(
                        in_channels=self.hidden_dim,
                        out_channels=self.hidden_dim,
                        lmax=self.max_geometric_l,
                        bias=False,
                    )
                    for _ in range(self.num_interaction)
                ]
            )
            # Final hidden_dim -> equiv_channels projection + norm,
            # matching per-layer-sum's output shape contract.
            self.nde_chain_final_readout = StandaloneEquivariantChannelLinearSO3Rect(
                in_channels=self.hidden_dim,
                out_channels=self.equiv_channels,
                lmax=self.max_geometric_l,
                bias=False,
            )
            self.nde_chain_norm = _build_equivariant_norm(
                self.equiv_channels, self.max_geometric_l, equivariant_norm,
            )
            if self.node_readout_mode == "nde-chain-attn":
                # Per-atom soft attention over the NDE chain outputs: the
                # l=0 scalars of an atom's first layer give one softmax weight
                # per (atom, chain step), so each atom has its own mixture of
                # the N chain outputs. (The NDE of MACE-H weights all layers
                # uniformly.)
                self.nde_atom_gate = nn.Sequential(
                    nn.Linear(self.hidden_dim, self.hidden_dim),
                    nn.SiLU(),
                    nn.Linear(self.hidden_dim, self.num_interaction),
                )
            else:
                self.nde_atom_gate = None
            self.output_scalar_dim = self.equiv_channels
            self.output_equiv_dim = self.equiv_channels
        else:
            self.node_per_layer_readouts = None
            self.node_readout_scales = None
            self.node_readout_product = None
            self.node_readout_norm = None
            self.output_scalar_dim = self.fusion_channels
            self.output_equiv_dim = self.fusion_channels

        # Per-layer neighbor aggregation: edge_state → equiv aggregation modules.
        # Built unconditionally so they're part of state_dict even when
        # ``enable_neighbor_agg`` is later toggled on per-run.
        #
        # Equivariance preservation:
        #   1. project hidden_dim → equiv_channels: per-l ``nn.Linear`` on
        #      the channel axis (bias=False; equivariant because the spatial
        #      ``(2l+1)`` axis is untouched).
        #   2. scatter_add over destination atom: linear combination of
        #      equivariant tensors → still equivariant.
        #   3. ``StandaloneEquivariantChannelLinearSO3Rect(bias=False)``:
        #      per-l channel mix, equivariance preserved.
        #   4. learnable scalar gate × equivariant tensor: still equivariant.
        #   5. sum across layers: same irreps → equivariant.
        self.neighbor_agg_per_layer_projects = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        str(k): nn.Linear(self.hidden_dim, self.equiv_channels, bias=False)
                        for k in range(self.max_geometric_l + 1)
                    }
                )
                for _ in range(self.num_interaction)
            ]
        )
        self.neighbor_agg_per_layer_linears = nn.ModuleList(
            [
                StandaloneEquivariantChannelLinearSO3Rect(
                    in_channels=self.equiv_channels,
                    out_channels=self.equiv_channels,
                    lmax=self.max_geometric_l,
                    bias=False,
                )
                for _ in range(self.num_interaction)
            ]
        )
        self.neighbor_agg_per_layer_scales = nn.Parameter(
            torch.ones(self.num_interaction)
        )
        self.neighbor_agg_post_norm = _build_equivariant_norm(
            self.equiv_channels, self.max_geometric_l, equivariant_norm,
        )

    def _edges(
        self,
        pos: torch.Tensor,
        sample: Dict[str, Any] | None = None,
        edge_scope: set[Tuple[int, int, Tuple[int, int, int]]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        explicit_src = (
            None if sample is None else sample.get("_runtime_edge_src")
        )
        explicit_dst = (
            None if sample is None else sample.get("_runtime_edge_dst")
        )
        explicit_shifts = (
            None if sample is None else sample.get("_runtime_edge_shifts")
        )
        if any(
            value is not None
            for value in (explicit_src, explicit_dst, explicit_shifts)
        ):
            if any(
                value is None
                for value in (explicit_src, explicit_dst, explicit_shifts)
            ):
                raise ValueError(
                    "runtime edge source, destination, and shifts must be "
                    "provided together"
                )
            src = torch.as_tensor(explicit_src, device=pos.device).to(
                dtype=torch.long
            )
            dst = torch.as_tensor(explicit_dst, device=pos.device).to(
                dtype=torch.long
            )
            edge_shifts = torch.as_tensor(
                explicit_shifts, device=pos.device, dtype=pos.dtype
            )
            cell = cell_matrix(sample, device=pos.device, dtype=pos.dtype)
            vec = (
                pos.index_select(0, dst)
                - pos.index_select(0, src)
                + edge_shifts @ cell
            )
            strict_self = src.eq(dst) & edge_shifts.eq(0).all(dim=-1)
            dist = _exact_zero_vector_norm(vec, strict_self)
            # The MFFTorch/LAMMPS caller owns the full neighbor topology and
            # supplies edges through the registered environment cutoff.  Do
            # not apply a second data-dependent mask inside the AOTI graph.
            return src, dst, vec, dist, edge_shifts
        is_periodic = sample is not None and is_periodic_sample(sample)
        # The self-loop readout sets self.include_self_loops_in_edges; it is
        # part of the filtered_edges cache key, so that an edge set without
        # self-loops is never returned to a call that needs them.
        include_self_loops = bool(getattr(self, "include_self_loops_in_edges", False))
        cached = _cached_filtered_edges(
            sample, pos, edge_scope, self.cutoff,
            is_periodic=is_periodic,
            include_self_loops=include_self_loops,
            cutoff_mode=self.cutoff_mode,
        )
        if cached is not None:
            return cached
        n = pos.shape[0]
        if edge_scope is not None:
            # include_self_loops is part of the scope-edges cache as well.
            # Without it the per-pair-list eager path (e.g. diagnostic
            # forwards with ``block_pair_indices=[idx]``) drops self-loops.
            src, dst, edge_shifts = _build_scope_edges_cached(
                sample, pos, edge_scope,
                include_self_loops=include_self_loops,
            )
            vec = pos[dst] - pos[src]
            if is_periodic:
                cell = cell_matrix(sample, device=pos.device, dtype=pos.dtype)
                vec = vec + torch.einsum("ni,ij->nj", edge_shifts, cell)
        else:
            # The self-loop readout needs ``(i, i, (0,0,0))`` self-loops in the edge set
            # so the downstream ``node_equiv_from_self_edge`` gather is
            # non-zero. The default ``_build_full_edges_cached`` excludes
            # them (matches MACE-H "drop self-loop from MP"). Toggle via
            # backbone attribute set in ``ICTDFusionGeometryBackbone.__init__``.
            src, dst, edge_shifts = _build_full_edges_cached(
                sample, pos, n, include_self_loops=include_self_loops,
            )
            if is_periodic:
                cell = cell_matrix(sample, device=pos.device, dtype=pos.dtype)
                vec = pos[dst] - pos[src] + torch.einsum("ni,ij->nj", edge_shifts, cell)
            else:
                vec = pos[dst] - pos[src]
        strict_self = src.eq(dst) & edge_shifts.eq(0).all(dim=-1)
        dist = _exact_zero_vector_norm(vec, strict_self)
        if self.cutoff_mode == "full-aij":
            result = (src, dst, vec, dist, edge_shifts)
        else:
            keep = dist <= self.cutoff
            result = (
                src[keep],
                dst[keep],
                vec[keep],
                dist[keep],
                edge_shifts[keep],
            )
        _store_filtered_edges(
            sample, pos, edge_scope, self.cutoff, is_periodic, result,
            include_self_loops=include_self_loops,
            cutoff_mode=self.cutoff_mode,
        )
        return result

    def _node_mp_edge_indices(
        self,
        sample: Dict[str, Any],
        src: torch.Tensor,
        dst: torch.Tensor,
        edge_shifts: torch.Tensor,
    ) -> torch.Tensor | None:
        """Return cached non-self-loop indices for the node interactions.

        ``None`` means use the historical full edge set.  A long-index tensor
        keeps the filtered shape static for CUDA Graph capture, unlike
        applying a boolean mask inside the captured region.
        """

        if not self.exclude_self_loops_from_node_mp:
            return None
        cache = sample.setdefault("_node_mp_edge_indices_cache", {})
        cache_key = (id(src), id(dst), id(edge_shifts), str(src.device))
        cached = cache.get(cache_key)
        if cached is not None:
            return cached
        strict_self_loop = src.eq(dst) & edge_shifts.eq(0).all(dim=-1)
        indices = torch.where(~strict_self_loop)[0].contiguous()
        cache[cache_key] = indices
        return indices

    def _blocks(
        self,
        x: torch.Tensor,
        channels: int,
        *,
        lmax: int | None = None,
    ) -> Dict[int, torch.Tensor]:
        channels = int(channels)
        lmax = int(self.max_geometric_l if lmax is None else lmax)
        out: Dict[int, torch.Tensor] = {}
        offset = 0
        for k in range(lmax + 1):
            width = channels * (2 * k + 1)
            block = x[..., offset : offset + width].reshape(x.shape[0], channels, 2 * k + 1)
            out[k] = block
            offset += width
        if offset != x.shape[-1]:
            raise ValueError(
                f"Flattened irrep width mismatch (lmax={lmax}): consumed {offset}, "
                f"tensor has {x.shape[-1]}"
            )
        return out

    def _flatten_blocks(
        self,
        blocks: Dict[int, torch.Tensor],
        *,
        lmax: int | None = None,
    ) -> torch.Tensor:
        lmax = int(self.max_geometric_l if lmax is None else lmax)
        return torch.cat(
            [blocks[k].reshape(blocks[k].shape[0], -1) for k in range(lmax + 1)],
            dim=-1,
        )

    def _pad_blocks_to_lmax(
        self,
        blocks: Dict[int, torch.Tensor],
        target_lmax: int,
        channels: int,
        *,
        n_rows: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Dict[int, torch.Tensor]:
        """Pad a per-l block dict with zero tensors up to ``target_lmax``.

        Used to bridge backbone-tier features (at backbone_max_l) into
        head-tier consumers (at max_geometric_l). Zero blocks are SO(3)
        scalars by construction — equivariance is preserved trivially.
        """
        out = dict(blocks)
        for k in range(target_lmax + 1):
            if k not in out:
                out[k] = torch.zeros(
                    (n_rows, int(channels), 2 * k + 1),
                    device=device, dtype=dtype,
                )
        return out

    def _run_nde_chain(
        self,
        layer_states: List[torch.Tensor],
        expansion_seed: torch.Tensor | None,
        compact_species: torch.Tensor,
    ) -> List[torch.Tensor]:
        """Run the MACE-H-style node-degree expansion at head-tier lmax.

        The interaction backbone may deliberately stop at ``backbone_max_l``
        while the NDE tensor products are built for ``max_geometric_l``.  The
        old inline implementation decoded every tiered layer state as though it
        already had the wider layout, which either raised a width mismatch or
        made the NDE path unusable in the MACE-aligned tiered configuration.

        Zero-padding the *input carrier set* is equivariant.  Subsequent tensor
        products can then populate higher-l canonical carriers recursively,
        exactly the role of MACE-H's NodeDegreeExpansion chain.  Returning every
        chain state lets the matching post-edge update consume NDE_i rather than
        reusing one final node conditioner for all edge layers.
        """
        if not layer_states:
            return []
        if expansion_seed is None:
            raise RuntimeError(
                "nde-chain requires the first interaction's expansion seed"
            )

        padded_layer_states: List[torch.Tensor] = []
        for hidden_flat in layer_states:
            hidden_tier = self._blocks(
                hidden_flat, self.hidden_dim, lmax=self.backbone_max_l,
            )
            hidden_full = self._pad_blocks_to_lmax(
                hidden_tier,
                self.max_geometric_l,
                self.hidden_dim,
                n_rows=hidden_flat.shape[0],
                device=hidden_flat.device,
                dtype=hidden_flat.dtype,
            )
            padded_layer_states.append(
                self._flatten_blocks(hidden_full, lmax=self.max_geometric_l)
            )

        seed_tier = self._blocks(
            expansion_seed,
            self.hidden_dim,
            lmax=self.backbone_max_l,
        )
        seed_full = self._pad_blocks_to_lmax(
            seed_tier,
            self.max_geometric_l,
            self.hidden_dim,
            n_rows=expansion_seed.shape[0],
            device=expansion_seed.device,
            dtype=expansion_seed.dtype,
        )
        up_flat = self._flatten_blocks(
            seed_full,
            lmax=self.max_geometric_l,
        )
        nde_states: List[torch.Tensor] = []
        for i, hidden_flat in enumerate(padded_layer_states):
            hidden_pre = self.nde_chain_hidden_pre[i](hidden_flat)
            up_pre = self.nde_chain_up_pre[i](up_flat)
            hidden_blocks = self._blocks(
                hidden_pre, self.hidden_dim, lmax=self.max_geometric_l,
            )
            up_blocks = self._blocks(
                up_pre, self.hidden_dim, lmax=self.max_geometric_l,
            )
            mixed_blocks = self.nde_chain_tps[i](hidden_blocks, up_blocks)
            mixed_flat = self._flatten_blocks(
                mixed_blocks, lmax=self.max_geometric_l,
            )
            mixed_flat = self.nde_chain_lin_post[i](mixed_flat)
            sc_flat = self.nde_chain_self_connections[i](
                hidden_flat,
                compact_species,
            )
            skip_flat = self.nde_chain_skips[i](hidden_flat)
            up_flat = self.nde_chain_block_norms[i](mixed_flat + sc_flat)
            up_flat = up_flat + skip_flat
            nde_states.append(up_flat)
        return nde_states

    def _pad_flat_to_lmax(
        self,
        flat: torch.Tensor,
        source_lmax: int,
        target_lmax: int,
        channels: int,
    ) -> torch.Tensor:
        """Pad a flat (E, channels * sum(2l+1) for l<=source_lmax) tensor
        to (E, channels * sum(2l+1) for l<=target_lmax) by appending
        zero-blocks for l in (source_lmax, target_lmax]."""
        if source_lmax >= target_lmax:
            return flat
        extra_dim = int(channels) * sum(
            2 * l + 1 for l in range(source_lmax + 1, target_lmax + 1)
        )
        zeros = flat.new_zeros((flat.shape[0], extra_dim))
        return torch.cat([flat, zeros], dim=-1)

    def _initial_state(self, node_attr: torch.Tensor) -> torch.Tensor:
        # tiered: node state lives at backbone_max_l throughout the backbone.
        blocks: Dict[int, torch.Tensor] = {}
        for k in range(self.backbone_max_l + 1):
            block = node_attr.new_zeros((node_attr.shape[0], self.hidden_dim, 2 * k + 1))
            if k == 0:
                block[..., 0] = node_attr
            blocks[k] = block
        return self._flatten_blocks(blocks, lmax=self.backbone_max_l)

    def _compact_indices(
        self, sample: Dict[str, Any], device: torch.device,
    ) -> torch.Tensor:
        """Return per-atom ``compact_idx`` (0..num_elements-1). Maps raw
        atomic number ``Z`` through ``species_map``; clamps to 0 for
        any unrecognised species (a soft fallback rather than a crash —
        a separate sanity check at the top of ``_forward_actual`` already
        ensures inference samples only contain known species when the
        compact mode is active)."""
        z_raw = sample["Z"].to(device=device, dtype=torch.long).clamp(
            min=0, max=int(self.species_map.shape[0]) - 1,
        )
        compact = self.species_map.to(device=device).index_select(0, z_raw)
        return compact.clamp_min(0)

    def _node_attrs(self, sample: Dict[str, Any], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        compact = self._compact_indices(sample, device)
        return F.one_hot(compact, num_classes=self.num_elements).to(dtype=dtype)

    def _build_self_loop_lookup_cached(
        self,
        sample: Dict[str, Any],
        src: torch.Tensor,
        dst: torch.Tensor,
        edge_shifts: torch.Tensor,
        *,
        n_atoms: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Self-loop edge lookup, cached per (sample, edge-set).

        ``masked_select`` / ``torch.nonzero`` are dynamic-shape ops and
        cannot run inside a cuda-graph capture region. They DO run fine
        eagerly. The cache is filled by the first eager call (warm-up
        iterations come before a capture); later calls hit the cache and
        skip the compute entirely.

        Cache key = (id(src), id(dst), id(edge_shifts), n_atoms,
        str(device)). The id()'s of src/dst/edge_shifts are stable per
        sample because ``_edges`` returns cached tensors (same storage
        every forward).
        """
        cache_key = (id(src), id(dst), id(edge_shifts), int(n_atoms), str(device))
        cache_store = sample.setdefault("_self_loop_lookup_cache", {})
        cached = cache_store.get(cache_key)
        if cached is not None:
            return cached
        # First-call compute (eager mode, dynamic-shape ops OK).
        if src.numel() > 0:
            self_loop_mask = (src == dst) & (edge_shifts == 0).all(dim=-1)
            sl_atom = src.masked_select(self_loop_mask).contiguous()
            sl_pos = torch.nonzero(self_loop_mask, as_tuple=False).squeeze(-1).contiguous()
        else:
            sl_atom = src.new_zeros((0,), dtype=torch.long)
            sl_pos = src.new_zeros((0,), dtype=torch.long)
        self_loop_edge_idx = torch.zeros(
            (n_atoms,), dtype=torch.long, device=device,
        )
        self_loop_present = torch.zeros(
            (n_atoms,), dtype=torch.bool, device=device,
        )
        if sl_atom.numel() > 0:
            self_loop_edge_idx.scatter_(0, sl_atom, sl_pos)
            self_loop_present.scatter_(
                0, sl_atom,
                torch.ones_like(sl_atom, dtype=torch.bool),
            )
        result = (
            self_loop_edge_idx.contiguous(),
            self_loop_present.contiguous(),
        )
        cache_store[cache_key] = result
        return result

    def _init_geometry_pure_u_stable_(self) -> None:
        """Use small trainable pure-U corrections in the Hamiltonian geometry backbone.

        The standalone pure-U blocks themselves keep parent-compatible state_dict
        layouts. Inside this backbone we start them as stable residual/fusion
        corrections so random initialization cannot dominate the Hamiltonian head.
        """
        modules: List[nn.Module] = list(self.pure_u_products) + [self.pure_u_fusion_mix]
        with torch.no_grad():
            for module in modules:
                for submodule in module.modules():
                    if isinstance(submodule, StandaloneICTDPureUContraction):
                        submodule.weights_max.normal_(mean=0.0, std=0.02)
                        for weight in submodule.weights:
                            weight.normal_(mean=0.0, std=0.02)
                    elif isinstance(submodule, StandaloneE3NNStyleLinearSO3):
                        submodule.weight.normal_(mean=0.0, std=0.02)

    def _fusion_blocks(
        self,
        layer_blocks: List[Dict[int, torch.Tensor]],
        node_attrs: torch.Tensor,
    ) -> Dict[int, torch.Tensor]:
        # tiered: fusion runs at backbone_max_l (layer_blocks come from
        # backbone hidden state).
        scales = self.fusion_input_scales  # shape (num_interaction,)
        packed = {
            k: torch.cat(
                [scales[i] * layer_blocks[i][k] for i in range(len(layer_blocks))],
                dim=-2,
            )
            for k in range(self.backbone_max_l + 1)
        }
        flat = self._flatten_blocks(packed, lmax=self.backbone_max_l)
        fused_flat = self.pure_u_fusion_mix(flat, node_attrs)
        return self._blocks(fused_flat, self.fusion_channels, lmax=self.backbone_max_l)

    def forward(
        self,
        sample: Dict[str, Any],
        device: torch.device,
        dtype: torch.dtype,
        *,
        edge_scope: set[Tuple[int, int, Tuple[int, int, int]]] | None = None,
    ) -> Dict[str, Any]:
        # ``z`` is the compact species index (0..num_elements-1), not the
        # raw atomic number. With ``species_list`` set, this maps Bi(83) /
        # Te(52) onto a 2-element table; without it, it's the identity
        # over [0, max_atomic_number].
        z = self._compact_indices(sample, device)
        pos = sample["pos"].to(device=device, dtype=dtype)
        state_condition = electronic_state_condition_tensor(sample, device=device, dtype=self.embedding.weight.dtype)
        state_attr = self.state_mlp(state_condition).to(dtype=self.embedding.weight.dtype)
        node_seed = self.embedding(z) + state_attr.unsqueeze(0)
        node_attrs_onehot = self._node_attrs(sample, device, dtype)
        src, dst, vec, dist, edge_shifts = self._edges(pos, sample, edge_scope=edge_scope)
        edge_feats = self.radial(dist.to(dtype=node_seed.dtype))
        edge_attrs = {}
        for k in range(self.max_geometric_l + 1):
            harmonic = _bond_harmonic_values(
                k, vec, src, dst, edge_shifts,
            ).to(device=device, dtype=node_seed.dtype).unsqueeze(-2)
            if self.angular_basis_type == "deeph-sbf":
                radial_factor = deeph_spherical_basis_factor(
                    k,
                    dist.to(dtype=node_seed.dtype),
                    self.cutoff,
                ).view(-1, 1, 1)
                harmonic = harmonic * radial_factor
            edge_attrs[k] = harmonic
        node_mp_edge_indices = self._node_mp_edge_indices(
            sample, src, dst, edge_shifts,
        )
        if node_mp_edge_indices is None:
            node_mp_src = src
            node_mp_dst = dst
            node_mp_edge_feats = edge_feats
            node_mp_edge_attrs = edge_attrs
        else:
            node_mp_src = src.index_select(0, node_mp_edge_indices)
            node_mp_dst = dst.index_select(0, node_mp_edge_indices)
            node_mp_edge_feats = edge_feats.index_select(0, node_mp_edge_indices)
            node_mp_edge_attrs = {
                k: value.index_select(0, node_mp_edge_indices)
                for k, value in edge_attrs.items()
            }
        # Backbone-level ``edge_attr`` is kept ONLY for the head's
        # downstream pair-MP module (``ShellPairLatentMP``); the
        # interactions consume raw ``edge_feats`` (RBF) and compute their
        # own per-path gates inside ``fc``.
        if src.numel() == 0:
            edge_attr = node_seed.new_zeros((0, self.hidden_dim))
        else:
            edge_attr = self.edge_scalar_mlp(
                torch.cat([node_seed[src], node_seed[dst], edge_feats], dim=-1)
            )

        current = self._initial_state(node_seed)
        layer_blocks: List[Dict[int, torch.Tensor]] = []
        layer_states: List[torch.Tensor] = []
        nde_expansion_seed: torch.Tensor | None = None
        edge_states_per_layer: List[torch.Tensor] = []   # for the neighbor aggregation
        # The legacy recurrent route starts a backbone-tier edge state from
        # species/radial scalars plus bond harmonics, then refreshes it after
        # every node layer. The MACE-H-aligned post-only route instead starts
        # directly at head-tier lmax from a radial scalar representation; its
        # higher-l carriers are generated by the NDE-conditioned edge chain.
        edge_init_lmax = (
            self.backbone_max_l
            if self.edge_state_route == "recurrent"
            else self.max_geometric_l
        )
        edge_init_irrep_dim = sum(2 * l + 1 for l in range(edge_init_lmax + 1))
        if src.numel() == 0:
            edge_state_flat = node_seed.new_zeros(
                (0, self.hidden_dim * edge_init_irrep_dim),
            )
        elif self.edge_state_route == "post-only":
            if self.post_edge_radial_init is None:
                raise RuntimeError("post-only edge route has no radial initializer")
            radial_scalar = self.post_edge_radial_init(edge_feats)
            init_blocks = {
                k: (
                    radial_scalar.unsqueeze(-1)
                    if k == 0
                    else node_seed.new_zeros(
                        (src.numel(), self.hidden_dim, 2 * k + 1),
                    )
                )
                for k in range(self.max_geometric_l + 1)
            }
            edge_state_flat = self._flatten_blocks(
                init_blocks,
                lmax=self.max_geometric_l,
            )
        else:
            init_blocks = {}
            for k in range(self.backbone_max_l + 1):
                if k == 0:
                    block = node_seed.new_zeros((src.numel(), self.hidden_dim, 1))
                    block[..., 0] = edge_attr
                else:
                    # ``edge_attrs[k]`` is ``(E, 1, 2k+1)``. Project the
                    # single SH channel to C via per-l Linear (no bias —
                    # bias on l>0 breaks rotation equivariance).
                    sh = edge_attrs[k]
                    block = self.edge_init_sh_proj[str(k)](
                        sh.transpose(-2, -1)
                    ).transpose(-2, -1)
                init_blocks[k] = block
            edge_state_flat = self._flatten_blocks(
                init_blocks,
                lmax=self.backbone_max_l,
            )
        # Compact species indices per edge endpoint — used by the
        # per-block species-pair self-connection inside the edge update.
        compact_z = self._compact_indices(sample, device)
        z_src = compact_z.index_select(0, src) if src.numel() > 0 else compact_z.new_zeros(0)
        z_dst = compact_z.index_select(0, dst) if dst.numel() > 0 else compact_z.new_zeros(0)
        final_opposite_node: torch.Tensor | None = None
        for layer_idx, (interaction, product, pre_norm, rms_norm) in enumerate(zip(
            self.interactions,
            self.pure_u_products,
            self.pre_product_norms,
            self.layer_rms_norms,
        )):
            node_mp_edge_state = (
                edge_state_flat
                if node_mp_edge_indices is None
                else edge_state_flat.index_select(0, node_mp_edge_indices)
            )
            message, sc, expansion_seed, opposite_message = interaction(
                node_feats=current,
                edge_attrs=node_mp_edge_attrs,
                edge_feats=node_mp_edge_feats,
                edge_src=node_mp_src,
                edge_dst=node_mp_dst,
                edge_state_flat=node_mp_edge_state,
                num_nodes=int(node_seed.shape[0]),
                atom_indices=z,
            )
            if opposite_message is not None:
                if layer_idx != self.num_interaction - 1:
                    raise RuntimeError(
                        "opposite node carrier emitted before final interaction"
                    )
                if (
                    self.final_node_opposite_post is None
                    or self.final_node_opposite_norm is None
                ):
                    raise RuntimeError(
                        "opposite node carrier emitted without its post modules"
                    )
                opposite_post = self.final_node_opposite_post(
                    opposite_message.transpose(-2, -1)
                ).transpose(-2, -1)
                final_opposite_node = self.final_node_opposite_norm(
                    {(1, 1): opposite_post}
                )[(1, 1)]
            if expansion_seed is not None:
                if nde_expansion_seed is not None:
                    raise RuntimeError("multiple NDE expansion seeds were emitted")
                nde_expansion_seed = expansion_seed
            if self.node_update_style == "deeph-residual":
                # DeepH-E3: convolution -> equivariant Linear -> species
                # self-connection -> norm -> skip.  The incoming and outgoing
                # canonical irreps have identical uniform width here, so its
                # SkipConnection projection is exactly the identity.
                update = self.deeph_node_post[layer_idx](message)
                if sc is not None:
                    update = update + sc
                update = rms_norm(update)
                current = current + update
            # Layer 0: the first interaction's job is "lifting"
            # scalar embedding → equiv features. Its output (``message``) is
            # naturally small because (1) it's a single TP from a
            # near-zero-init weight matrix and (2) avg_num_neighbors division
            # in the interaction scatter shrinks magnitudes by the
            # number of neighbours.
            #
            # The default ``product`` is a 2-body symmetric contraction that
            # SQUARES the small message magnitude. RMSNorm then hits
            # its eps floor. Layer 0's
            # post-norm output is essentially zero -> layer 0 contributes no
            # node-side signal -> the backbone is effectively one layer shorter.
            #
            # Bypassing the multi-body contraction on layer 0 only (keeping
            # ``product.linear`` for per-l channel mixing + adding the
            # self-connection ``sc``) lets RMSNorm normalize the message
            # to its full ``gamma`` scale. Layer 1 then sees a real
            # equivariant signal instead of near-zero noise.
            elif layer_idx == 0 and hasattr(product, "linear"):
                current = product.linear(message)
                if sc is not None:
                    if sc.shape[-1] == current.shape[-1]:
                        current = current + sc
                    elif product.target_lmax == 0 and sc.shape[-1] == product.channels:
                        current = current + sc
                current = rms_norm(current)
            else:
                # Normalize the message BEFORE the
                # bilinear product so the product's quadratic input doesn't
                # explode. Bypassed when
                # ``use_pre_product_norm=False``, which checkpoints
                # without this norm need.
                if self.use_pre_product_norm:
                    message_normed = pre_norm(message)
                else:
                    message_normed = message
                current = product(node_feats=message_normed, sc=sc, node_attrs=node_attrs_onehot)
                # Equivariant RMS-norm after the bilinear Pure-U product, to
                # bound feature magnitude entering the next interaction layer.
                current = rms_norm(current)
            # tiered: current is at backbone_max_l (product targets backbone_max_l).
            layer_blocks.append(self._blocks(current, self.hidden_dim, lmax=self.backbone_max_l))
            layer_states.append(current)
            if (
                self.edge_state_route == "recurrent"
                and layer_idx < len(self.edge_update_blocks)
            ):
                # Refresh the legacy propagated edge state. The post-only
                # route deliberately has no edge work in this loop because
                # the node interactions never consume that state.  When a
                # target-multiplicity final edge is configured, it replaces
                # (rather than follows) the final compact recurrent edge
                # block, matching DeepH's two mid-width + one wide sequence.
                edge_update = self.edge_update_blocks[layer_idx]
                edge_state_flat = edge_update(
                    node_state_flat=current,
                    edge_state_flat=edge_state_flat,
                    edge_src=src,
                    edge_dst=dst,
                    edge_attrs=edge_attrs,
                    edge_feats=edge_feats,
                    z_src=z_src,
                    z_dst=z_dst,
                )
                # Per-layer snapshots exist only for the recurrent route.
                edge_states_per_layer.append(edge_state_flat)

        # MACE-H does not collapse its three node layers before the edge
        # decoder.  It recursively expands node degree and feeds NDE_i to
        # EdgeUpdate_i.  Materialize those states here, before the post-edge
        # chain, so ``nde-chain`` changes the actual edge representation used
        # by offsite Hamiltonian blocks rather than only a late onsite readout.
        nde_states: List[torch.Tensor] = []
        if self.node_readout_mode in ("nde-chain", "nde-chain-attn"):
            nde_states = self._run_nde_chain(
                layer_states,
                nde_expansion_seed,
                z,
            )

        # PostBackboneEdgeMP: MACE-H-aligned post-backbone edge
        # refinement chain. With ``nde-chain`` each round i consumes NDE_i,
        # matching MACE-H's paired NodeDegreeExpansion_i -> EdgeUpdate_i.
        # Other readout modes retain the historical fixed-final-node path.
        # Each round mirrors what MACE-H's EdgeUpdate does (per-l channel
        # mix on edge_state, gather node_src/node_dst, inner TP with bond
        # SH, species-pair sc, RMSNorm, skip). Closes the architectural
        # gap vs MACE-H which has [3 backbone] + [3 EdgeUpdate] = 6 total
        # edge processing rounds. The earlier in-loop ICTC edge updates are a
        # separate recurrent edge path, not part of the MACE-H sequence.
        # Bypassed when post_backbone_edge_mp is None (default).
        #
        # The refined edge_state also goes to the per-layer neighbor
        # aggregation: edge_states_per_layer holds snapshots from inside the
        # loop, so its LAST entry is replaced by the refined state below. The
        # number and sizes of the neighbor_agg modules stay the same, and the
        # onsite signal of the aggregation sees the refinement as that of the
        # self-loop readout does through edge_equiv_project(edge_state_flat).
        # tiered lmax: backbone finished at backbone_max_l. Before any
        # head-side processing (post_backbone_edge_mp / edge_equiv_project)
        # we lift edge_state_flat from backbone_max_l → max_geometric_l so
        # downstream consumers see full-lmax features (l>backbone_max_l
        # slots populated via TP × edge_sh in the expansion).
        if self.lmax_expansion_layer is not None and src.numel() > 0:
            edge_state_flat = self.lmax_expansion_layer(
                edge_state_flat, edge_attrs, edge_feats,
            )
        elif self.lmax_expansion_layer is not None and src.numel() == 0:
            # Empty-edge fast path: just reshape zeros to the wider dim.
            out_dim = self.hidden_dim * sum(
                2 * l + 1 for l in range(self.max_geometric_l + 1)
            )
            edge_state_flat = edge_state_flat.new_zeros(
                (edge_state_flat.shape[0], out_dim),
            )

        # Widen the final canonical edge state to an explicit O(3) carrier
        # direct sum before the parity-aware post-MP chain. Canonical slots
        # retain the learned backbone state; opposite slots start at zero and
        # are generated by tensor products with bond harmonics. Keeping the
        # conversion here avoids doubling the expensive Pure-U backbone.
        if self.use_opposite_parity:
            canonical_edge_blocks = _split_flat_irreps(
                edge_state_flat, self.hidden_dim, self.max_geometric_l,
            )
            carrier_edge_blocks: Dict[Carrier, torch.Tensor] = {}
            for k, p in self.o3_edge_carriers:
                canonical_p = 1 if int(k) % 2 == 0 else -1
                if int(p) == canonical_p:
                    carrier_edge_blocks[(int(k), int(p))] = canonical_edge_blocks[int(k)]
                else:
                    carrier_edge_blocks[(int(k), int(p))] = edge_state_flat.new_zeros(
                        edge_state_flat.shape[0], self.hidden_dim, 2 * int(k) + 1,
                    )
            edge_state_flat = _merge_carrier_flat(
                carrier_edge_blocks, self.o3_edge_carriers, self.hidden_dim,
            )

        final_node_state_for_target_edge: torch.Tensor | None = None
        if self.target_multiplicity_edge_readout is not None:
            # DeepH's third (wide) edge block consumes the final canonical
            # node state plus its sole extra 1e carrier directly.  That 1e ×
            # bond-1o path already creates the missing 0o pseudoscalar, so the
            # wide target block does not require two additional compact O(3)
            # edge rounds.  Materialise this direct-sum conditioner here;
            # when compact post layers are explicitly requested below they
            # may still replace it with their historical aggregated state.
            canonical_node_for_target = self._pad_flat_to_lmax(
                current,
                self.backbone_max_l,
                self.max_geometric_l,
                self.hidden_dim,
            )
            canonical_target_blocks = _split_flat_irreps(
                canonical_node_for_target,
                self.hidden_dim,
                self.max_geometric_l,
            )
            target_node_carriers: Dict[Carrier, torch.Tensor] = {}
            for k, p in self.o3_edge_carriers:
                canonical_p = 1 if int(k) % 2 == 0 else -1
                if int(p) == canonical_p:
                    block = canonical_target_blocks[int(k)]
                elif (
                    final_opposite_node is not None
                    and int(k) == 1
                    and int(p) == 1
                ):
                    block = final_opposite_node
                else:
                    block = canonical_node_for_target.new_zeros(
                        canonical_node_for_target.shape[0],
                        self.hidden_dim,
                        2 * int(k) + 1,
                    )
                target_node_carriers[(int(k), int(p))] = block
            final_node_state_for_target_edge = _merge_carrier_flat(
                target_node_carriers,
                self.o3_edge_carriers,
                self.hidden_dim,
            )
        if self.post_backbone_edge_mp is not None and src.numel() > 0:
            # tiered lmax: post-MP layers expect node_state at max_geometric_l
            # (their lin_src/lin_dst are sized for max_geometric_l). The
            # non-NDE fallback pads final ``current``; NDE states are already
            # produced at the head-tier lmax.
            final_node_for_post = self._pad_flat_to_lmax(
                current, self.backbone_max_l, self.max_geometric_l, self.hidden_dim,
            )
            legacy_o3_nodes: Dict[Carrier, torch.Tensor] | None = None
            for post_idx, post_layer in enumerate(self.post_backbone_edge_mp):
                if nde_states:
                    canonical_node_for_post = nde_states[
                        min(post_idx, len(nde_states) - 1)
                    ]
                else:
                    canonical_node_for_post = final_node_for_post

                if self.use_opposite_parity:
                    canonical_post_nodes = _split_flat_irreps(
                        canonical_node_for_post,
                        self.hidden_dim,
                        self.max_geometric_l,
                    )
                    base_post_node_carriers: Dict[Carrier, torch.Tensor] = {}
                    for k, p in self.o3_edge_carriers:
                        canonical_p = 1 if int(k) % 2 == 0 else -1
                        if int(p) == canonical_p:
                            block = canonical_post_nodes[int(k)]
                        elif (
                            final_opposite_node is not None
                            and int(k) == 1
                            and int(p) == 1
                        ):
                            block = final_opposite_node
                        else:
                            block = canonical_node_for_post.new_zeros(
                                canonical_node_for_post.shape[0],
                                self.hidden_dim,
                                2 * int(k) + 1,
                            )
                        base_post_node_carriers[(int(k), int(p))] = block
                    if not nde_states and legacy_o3_nodes is not None:
                        node_carriers_for_post = legacy_o3_nodes
                    else:
                        node_carriers_for_post = base_post_node_carriers
                    current_for_post_mp = _merge_carrier_flat(
                        node_carriers_for_post,
                        self.o3_edge_carriers,
                        self.hidden_dim,
                    )
                else:
                    current_for_post_mp = canonical_node_for_post

                final_node_state_for_target_edge = current_for_post_mp

                edge_state_flat = post_layer(
                    node_state_flat=current_for_post_mp,
                    edge_state_flat=edge_state_flat,
                    edge_src=src,
                    edge_dst=dst,
                    edge_attrs=edge_attrs,
                    edge_feats=edge_feats,
                    z_src=z_src,
                    z_dst=z_dst,
                )
                if self.use_opposite_parity and not nde_states:
                    # Feed multi-neighbor parity information back to the next
                    # post-edge layer on the historical fixed-node readout
                    # path. The NDE path deliberately does not do this:
                    # MACE-H's EdgeUpdate_i consumes NDE_i and returns only an
                    # edge state, so no EdgeUpdate_i -> NDE_{i+1} graph edge
                    # exists in the reference architecture.
                    edge_carriers = _split_carrier_flat(
                        edge_state_flat,
                        self.o3_edge_carriers,
                        self.hidden_dim,
                    )
                    avg_num_neighbors = max(
                        float(dst.numel())
                        / float(max(current_for_post_mp.shape[0], 1)),
                        1.0e-8,
                    )
                    aggregated_node_carriers: Dict[Carrier, torch.Tensor] = {}
                    for carrier, edge_block in edge_carriers.items():
                        k, _p = carrier
                        zero_template = edge_block.new_zeros(
                            current_for_post_mp.shape[0],
                            self.hidden_dim,
                            2 * int(k) + 1,
                        )
                        aggregated = zero_template.index_add(0, dst, edge_block)
                        aggregated_node_carriers[carrier] = (
                            aggregated / avg_num_neighbors
                        )
                    # Preserve the historical full-O(3) path exactly for
                    # fusion/per-layer readouts: fixed final node features
                    # plus the complete (both-parity) edge aggregation.
                    legacy_o3_nodes = {
                        carrier: base_post_node_carriers[carrier]
                        + aggregated_node_carriers[carrier]
                        for carrier in self.o3_edge_carriers
                    }
            # Backfill the last per-layer snapshot with the refined state, so
            # that the neighbor aggregation also sees the refinement.
            if edge_states_per_layer and not self.use_opposite_parity:
                edge_states_per_layer[-1] = edge_state_flat

        edge_equiv_o3_wide: Dict[Carrier, torch.Tensor] = {}
        if self.target_multiplicity_edge_readout is not None:
            if src.numel() > 0:
                if final_node_state_for_target_edge is None:
                    raise RuntimeError(
                        "target-multiplicity edge readout has no full-O(3) "
                        "node conditioner"
                    )
                edge_equiv_o3_wide = self.target_multiplicity_edge_readout(
                    node_state_flat=final_node_state_for_target_edge,
                    edge_state_flat=edge_state_flat,
                    edge_src=src,
                    edge_dst=dst,
                    edge_attrs=edge_attrs,
                    edge_feats=edge_feats,
                    z_src=z_src,
                    z_dst=z_dst,
                )
            else:
                edge_equiv_o3_wide = {
                    (l, p): edge_state_flat.new_zeros(
                        0,
                        self.final_edge_multiplicities[l],
                        2 * l + 1,
                    )
                    for l, p in self.o3_edge_carriers
                }

        if self.node_readout_mode == "per-layer-sum":
            # per-layer ICTC-equivariant Linear readout + learnable
            # per-layer scale + sum (= MACE classical readout). Each layer
            # state has dedicated readout weights → no fusion-mix
            # bottleneck; early layers are not
            # squashed by a global concat-reduce. Equivariance preserved
            # via per-l Linear acting only on channel axis (bias=False).
            summary_flat = None
            for i, state in enumerate(layer_states):
                scaled = self.node_readout_scales[i] * self.node_per_layer_readouts[i](state)
                summary_flat = scaled if summary_flat is None else summary_flat + scaled
            if summary_flat is None:
                # Degenerate empty-edge / no-layer path; fall back to zero.
                summary_flat = node_seed.new_zeros(
                    (node_seed.shape[0], self.equiv_channels * total_irrep_dim),
                )
            # With the final sc+contraction: after per-layer
            # sum, optionally apply one more Pure-U product (= MACE-style
            # 2-body contraction + sc residual). Recovers the multi-body
            # cross-layer expressivity that fusion_mix's contraction was
            # providing, but on the per-layer-summed features instead of
            # a concat-reduce. Mathematically: ``contraction(sum_i W_i h_i)``
            # ≡ what fusion_mix did (``contraction(reduce(concat(h_i)))``)
            # since reduce(concat(.)) is just a sum of per-layer linears.
            if self.node_readout_product is not None:
                summary_flat = self.node_readout_product(
                    node_feats=summary_flat,
                    sc=summary_flat,   # self-connection = the summed features
                    node_attrs=node_attrs_onehot,
                )
            summary_flat = self.node_readout_norm(summary_flat)
            summary_blocks = self._blocks(summary_flat, self.equiv_channels)
            node_scalar = summary_blocks[0].squeeze(-1)
            node_attr = node_scalar
            node_equiv = {
                k: summary_blocks[k] for k in range(self.max_geometric_l + 1)
            }
            # ``fusion_state`` retained as alias for downstream diagnostics
            # (``ictd_fusion_state`` key in the returned features dict)
            # — F1 path uses the per-layer-summed normed tensor as the
            # diagnostic "cross-layer summary" state.
            fusion_state = summary_flat
        elif self.node_readout_mode in ("nde-chain", "nde-chain-attn"):
            # The chain was run before post-edge refinement so its state i
            # could condition edge update i. Reuse the same tensors here;
            # recomputing would duplicate both autograd work and activation
            # memory, and the historical inline path was invalid when
            # backbone_max_l < max_geometric_l.
            if not nde_states:
                summary_flat = node_seed.new_zeros(
                    (node_seed.shape[0], self.equiv_channels * total_irrep_dim),
                )
            elif self.node_readout_mode == "nde-chain-attn":
                gate_input_scalar = self._blocks(
                    layer_states[0],
                    self.hidden_dim,
                    lmax=self.backbone_max_l,
                )[0].squeeze(-1)
                layer_weights = torch.softmax(
                    self.nde_atom_gate(gate_input_scalar), dim=-1,
                )
                up_stack = torch.stack(nde_states, dim=0)
                weighted_sum = (
                    layer_weights.t().unsqueeze(-1) * up_stack
                ).sum(dim=0)
                summary_flat = self.nde_chain_final_readout(weighted_sum)
            else:
                summary_flat = self.nde_chain_final_readout(nde_states[-1])
            if nde_states:
                summary_flat = self.nde_chain_norm(summary_flat)
            summary_blocks = self._blocks(summary_flat, self.equiv_channels)
            node_scalar = summary_blocks[0].squeeze(-1)
            node_attr = node_scalar
            node_equiv = {
                k: summary_blocks[k] for k in range(self.max_geometric_l + 1)
            }
            fusion_state = summary_flat
        else:
            # tiered: fusion runs at backbone_max_l (input layer_blocks are
            # backbone-tier). Output is also backbone_max_l; pad to
            # max_geometric_l for head consumption with zero blocks.
            fusion_blocks = self._fusion_blocks(layer_blocks, node_attrs_onehot)
            fusion_state = self._flatten_blocks(fusion_blocks, lmax=self.backbone_max_l)
            fusion_state = self.fusion_rms_norm(fusion_state)
            fusion_blocks = self._blocks(
                fusion_state, self.fusion_channels, lmax=self.backbone_max_l,
            )
            node_scalar = fusion_blocks[0].squeeze(-1)
            node_attr = node_scalar
            fusion_blocks_padded = self._pad_blocks_to_lmax(
                fusion_blocks, self.max_geometric_l, self.fusion_channels,
                n_rows=fusion_state.shape[0],
                device=fusion_state.device, dtype=fusion_state.dtype,
            )
            node_equiv = {
                k: fusion_blocks_padded[k] for k in range(self.max_geometric_l + 1)
            }
        # Final propagated edge state. In full-O(3) mode keep independent
        # projections for every (l, parity) multiplicity slot; the legacy
        # ``edge_equiv[k]`` view remains the canonical subset for callers that
        # have not opted into parity-aware Hamiltonian output.
        edge_equiv: Dict[int, torch.Tensor] = {}
        edge_equiv_o3: Dict[Carrier, torch.Tensor] = {}
        if self.use_opposite_parity:
            edge_state_carriers = _split_carrier_flat(
                edge_state_flat, self.o3_edge_carriers, self.hidden_dim,
            )
            for k, p in self.o3_edge_carriers:
                key = f"l{k}_{'p' if p > 0 else 'n'}"
                projected = self.edge_equiv_project_o3[key](
                    edge_state_carriers[(k, p)].transpose(-2, -1)
                ).transpose(-2, -1)
                edge_equiv_o3[(k, p)] = projected
                if p == (1 if k % 2 == 0 else -1):
                    edge_equiv[k] = projected
        else:
            edge_state_blocks = _split_flat_irreps(
                edge_state_flat, self.hidden_dim, self.max_geometric_l,
            )
            for k in range(self.max_geometric_l + 1):
                edge_equiv[k] = self.edge_equiv_project[str(k)](
                    edge_state_blocks[k].transpose(-2, -1)
                ).transpose(-2, -1)
        edge_lookup = _build_edge_lookup_cached(sample, src, dst, edge_shifts)

        # Self-loop readout: per-atom equivariant feature gathered from
        # the self-loop edge entries of ``edge_equiv``. Mirrors MACE-H's
        # approach where onsite predictions go through the same edge-side
        # pipeline (self-loop edges with vec=0). ``_edges`` keeps
        # self-loops (``keep = dist <= cutoff`` admits dist=0), so each
        # atom has a corresponding entry in edge_equiv. We build a
        # per-atom lookup ``self_loop_edge_idx`` and gather edge_equiv
        # at those positions to form ``node_equiv_from_self_edge``,
        # exposed in the features dict for the head to use (or for the
        # adapter in ``_backbone_features`` to swap into ``node_equiv``).
        #
        # CUDA-graph safety: ``masked_select`` and ``torch.nonzero``
        # produce dynamic-shape outputs which are forbidden inside a
        # cuda graph capture. We compute the lookup once per sample
        # (during the warmup eager iterations) and cache the resulting
        # static-shape tensors on ``sample`` — subsequent graph-replay
        # forwards hit the cache and skip the compute entirely.
        n_atoms = int(node_seed.shape[0])
        self_loop_edge_idx, self_loop_present = self._build_self_loop_lookup_cached(
            sample, src, dst, edge_shifts, n_atoms=n_atoms, device=pos.device,
        )
        node_equiv_from_self_edge: Dict[int, torch.Tensor] = {}
        for k in range(self.max_geometric_l + 1):
            ee_k = edge_equiv[k]
            if ee_k.shape[0] > 0:
                gathered = ee_k.index_select(0, self_loop_edge_idx)
            else:
                gathered = ee_k.new_zeros(
                    (n_atoms, self.equiv_channels, 2 * k + 1),
                )
            # Zero out atoms without a self-loop edge entry. Defensive —
            # in normal Bi2Te3 training every atom has its self-loop
            # since ``_edges`` admits dist=0, but cell-shift-filtered
            # subsets could theoretically miss some.
            mask = self_loop_present.to(gathered.dtype).view(n_atoms, 1, 1)
            node_equiv_from_self_edge[k] = gathered * mask

        node_equiv_from_self_edge_o3: Dict[Carrier, torch.Tensor] = {}
        for carrier, ee_k in edge_equiv_o3.items():
            k, _p = carrier
            if ee_k.shape[0] > 0:
                gathered = ee_k.index_select(0, self_loop_edge_idx)
            else:
                gathered = ee_k.new_zeros(
                    (n_atoms, self.equiv_channels, 2 * int(k) + 1),
                )
            mask = self_loop_present.to(gathered.dtype).view(n_atoms, 1, 1)
            node_equiv_from_self_edge_o3[carrier] = gathered * mask

        # A strict self-loop has zero displacement, hence all l>0 bond
        # harmonics vanish on it.  Reading only the self-loop edge therefore
        # cannot produce the opposite-parity onsite carriers needed by blocks
        # with odd l_row+l_col.  Aggregate the fully parity-resolved post-edge
        # state over incoming edges instead.  Scatter/mean acts only on the
        # graph axis and consequently preserves every (l, parity) irrep.
        node_equiv_from_edge_agg_o3: Dict[Carrier, torch.Tensor] = {}
        if self.use_opposite_parity:
            avg_num_neighbors = max(
                float(dst.numel()) / float(max(n_atoms, 1)), 1.0e-8,
            )
            for carrier, ee_k in edge_equiv_o3.items():
                k, _p = carrier
                zero_template = ee_k.new_zeros(
                    (n_atoms, self.equiv_channels, 2 * int(k) + 1),
                )
                if ee_k.shape[0] > 0:
                    aggregated = zero_template.index_add(0, dst, ee_k)
                else:
                    aggregated = zero_template
                node_equiv_from_edge_agg_o3[carrier] = (
                    aggregated / avg_num_neighbors
                )

        # Per-layer neighbor aggregation of edge_equiv. For each
        # layer's edge_state, project hidden_dim → equiv_channels per-l,
        # scatter into atoms via ``dst`` (each atom collects its incoming
        # edges' processed features), pass through a per-layer ICTC
        # equivariant Linear, apply a per-layer learnable scalar gate,
        # then sum across layers and finally norm.
        node_equiv_from_neighbor_agg: Dict[int, torch.Tensor] = {}
        if self.enable_neighbor_agg and len(edge_states_per_layer) > 0:
            # Normalize the neighbor scatter_add by
            # avg_num_neighbors (the convention of the interaction blocks and
            # of MACE). Without this, atoms with more neighbors get
            # systematically larger pre-norm magnitudes, and the
            # downstream RMSNorm hides degree information by rescaling
            # everyone to std~1. With the divisor, pre-norm magnitudes
            # are degree-independent and the post-norm preserves
            # information about how strongly the local environment
            # contributes vs. a "typical" environment.
            avg_num_neighbors = max(
                float(dst.numel()) / float(max(n_atoms, 1)), 1.0e-8,
            )
            total_flat: torch.Tensor | None = None
            for i, ed_state in enumerate(edge_states_per_layer):
                # tiered lmax: in-loop snapshots are at backbone_max_l (smaller
                # dim). Pad to max_geometric_l with zeros so the head-side
                # neighbor_agg modules (sized for max_geometric_l) can split
                # uniformly. The refined last entry is already
                # at max_geometric_l → padding is a no-op there. The
                # neighbor_agg's per-l projects for l > backbone_max_l see
                # zeros from earlier layers but the post-MP-refined last
                # layer provides real signal.
                ed_state_padded = self._pad_flat_to_lmax(
                    ed_state, self.backbone_max_l, self.max_geometric_l, self.hidden_dim,
                ) if i != len(edge_states_per_layer) - 1 or self.post_backbone_edge_mp is None else ed_state
                if ed_state_padded.shape[-1] != self.hidden_dim * sum(
                    2 * l + 1 for l in range(self.max_geometric_l + 1)
                ):
                    # Fallback pad (the last entry is not refined if src is empty)
                    ed_state_padded = self._pad_flat_to_lmax(
                        ed_state, self.backbone_max_l, self.max_geometric_l, self.hidden_dim,
                    )
                ed_blocks = _split_flat_irreps(
                    ed_state_padded, self.hidden_dim, self.max_geometric_l,
                )
                agg_blocks: Dict[int, torch.Tensor] = {}
                for k in range(self.max_geometric_l + 1):
                    # (1) per-layer project hidden_dim -> equiv_channels
                    e_proj = self.neighbor_agg_per_layer_projects[i][str(k)](
                        ed_blocks[k].transpose(-2, -1)
                    ).transpose(-2, -1)  # (n_edges, equiv_channels, 2k+1)
                    # (2) scatter into atoms by destination. Use the
                    # functional ``index_add`` (no trailing underscore) so
                    # the gradient chain is preserved back to ``e_proj``
                    # and through to the per-layer projects Linear.
                    # ``index_add_`` in-place on a fresh ``new_zeros`` leaf
                    # tensor can drop the chain to the source.
                    zero_template = e_proj.new_zeros(
                        (n_atoms, self.equiv_channels, 2 * k + 1),
                    )
                    if e_proj.shape[0] > 0:
                        agg_k = zero_template.index_add(0, dst, e_proj)
                    else:
                        agg_k = zero_template
                    # Divide by avg_num_neighbors (per-forward scalar,
                    # same across layers and k), as in the interaction:
                    # ``message_blocks_pp[l] / avg_num_neighbors``.
                    agg_k = agg_k / avg_num_neighbors
                    agg_blocks[k] = agg_k
                agg_flat = self._flatten_blocks(agg_blocks)
                # (3) per-layer equivariant Linear (bias=False, channel-only)
                linear_out_flat = self.neighbor_agg_per_layer_linears[i](agg_flat)
                # (4) scale + sum
                scaled = self.neighbor_agg_per_layer_scales[i] * linear_out_flat
                total_flat = scaled if total_flat is None else total_flat + scaled
            assert total_flat is not None
            # (5) post-sum equivariant norm (per-l RMS, scale-only — keeps equivariance)
            total_flat = self.neighbor_agg_post_norm(total_flat)
            total_blocks = self._blocks(total_flat, self.equiv_channels)
            for k in range(self.max_geometric_l + 1):
                node_equiv_from_neighbor_agg[k] = total_blocks[k]

        return {
            "node_attr": node_attr,
            "node_scalar": node_scalar,
            "node_equiv": node_equiv,
            "node_equiv_from_self_edge": node_equiv_from_self_edge,
            "node_equiv_from_self_edge_o3": node_equiv_from_self_edge_o3,
            "node_equiv_from_edge_agg_o3": node_equiv_from_edge_agg_o3,
            "node_equiv_from_neighbor_agg": node_equiv_from_neighbor_agg,
            "self_loop_edge_idx": self_loop_edge_idx,
            "self_loop_present": self_loop_present,
            "edge_attr": edge_attr,
            "edge_src": src,
            "edge_dst": dst,
            "edge_vec": vec,
            "edge_dist": dist,
            "edge_shifts": edge_shifts,
            "edge_lookup": edge_lookup,
            "edge_equiv": edge_equiv,
            "edge_equiv_o3": edge_equiv_o3,
            "edge_equiv_o3_wide": edge_equiv_o3_wide,
            "ictd_layer_states": layer_states,
            "ictd_fusion_state": fusion_state,
            "state_attr": state_attr,
            "state_condition": state_condition,
            "pos": pos,
            # Compact species index per atom (0..num_species-1). The
            # downstream head uses it to gather per-species-pair head
            # weights for DeepH-E3-style per-(Z_row, Z_col)
            # specialisation.
            "compact_species": z,
        }


def _reference_carrier_key(carrier: Carrier) -> str:
    l, p = carrier
    return f"l{int(l)}_{'p' if int(p) > 0 else 'n'}"


def _reference_sample_block(
    blocks: Dict[Carrier, torch.Tensor],
) -> torch.Tensor:
    if not blocks:
        raise ValueError("reference carrier operation requires a non-empty block dict")
    return next(iter(blocks.values()))


def _reference_zero_carrier_rows(
    sample: torch.Tensor,
    channels: int,
    components: int,
) -> torch.Tensor:
    """Return zero carrier rows without materialising the leading row count.

    PyTorch 2.7 symbolic ``make_fx`` can expose a concrete size for a derived
    ``index_select`` tensor even when the source atom/edge axes are symbolic.
    Feeding that size to ``new_zeros`` bakes the example graph into the force
    graph.  Slicing preserves the complete leading axis and ``expand(-1, ...)``
    leaves it runtime-dynamic, while ``zeros_like`` keeps device and dtype.
    """

    return torch.zeros_like(sample[:, :1, :1]).expand(
        -1, int(channels), int(components)
    )


def _reference_edge_bond_coupling(
    edge_features: torch.Tensor,
    bond_features: torch.Tensor,
    clebsch_gordan: torch.Tensor,
) -> torch.Tensor:
    """Contract ``eci,ej,ijm->ecm`` without specializing the edge axis."""

    bond_cg = torch.einsum(
        "ej,ijm->eim", bond_features, clebsch_gordan
    )
    return torch.einsum("eci,eim->ecm", edge_features, bond_cg)


class _ReferenceCarrierLinear(nn.Module):
    """Channel-only linear for a non-uniform direct sum of O(3) carriers."""

    def __init__(
        self,
        in_widths: Dict[Carrier, int],
        out_widths: Dict[Carrier, int],
        *,
        bias_0e: bool = False,
    ) -> None:
        super().__init__()
        self.in_widths = {
            (int(l), int(p)): int(c) for (l, p), c in in_widths.items()
        }
        self.out_widths = {
            (int(l), int(p)): int(c) for (l, p), c in out_widths.items()
        }
        self.linears = nn.ModuleDict()
        self._weight_scales: Dict[Carrier, float] = {}
        for carrier, out_channels in self.out_widths.items():
            in_channels = self.in_widths.get(carrier, 0)
            if in_channels > 0:
                linear = nn.Linear(
                    in_channels,
                    out_channels,
                    bias=bool(bias_0e and carrier == (0, 1)),
                )
                # e3nn Linear stores N(0,1) path weights and applies
                # 1/sqrt(input multiplicity * paths-to-output) at runtime.
                # There is one grouped input instruction per carrier here.
                nn.init.normal_(linear.weight)
                if linear.bias is not None:
                    nn.init.zeros_(linear.bias)
                self.linears[_reference_carrier_key(carrier)] = linear
                self._weight_scales[carrier] = 1.0 / math.sqrt(
                    float(in_channels)
                )

    def forward(
        self,
        blocks: Dict[Carrier, torch.Tensor],
    ) -> Dict[Carrier, torch.Tensor]:
        sample = _reference_sample_block(blocks)
        out: Dict[Carrier, torch.Tensor] = {}
        for carrier, channels in self.out_widths.items():
            block = blocks.get(carrier)
            key = _reference_carrier_key(carrier)
            if block is None or key not in self.linears:
                out[carrier] = _reference_zero_carrier_rows(
                    sample, channels, 2 * int(carrier[0]) + 1,
                )
            else:
                linear = self.linears[key]
                # Apply the channel map to every magnetic component.  The
                # MFFTorch exporter supplies a genuinely dynamic FakeTensor
                # row axis before make_fx materialises autograd, so the
                # internal flatten/restore remains symbolic for both atom and
                # edge carriers while retaining the optimized GEMM path.
                out[carrier] = F.linear(
                    block.transpose(-2, -1),
                    linear.weight * float(self._weight_scales[carrier]),
                    linear.bias,
                ).transpose(-2, -1)
        return out


class _ReferenceSpeciesCarrierLinear(nn.Module):
    """DeepH FullyConnectedTP(x, species one-hot) for variable widths."""

    def __init__(
        self,
        num_species: int,
        in_widths: Dict[Carrier, int],
        out_widths: Dict[Carrier, int],
    ) -> None:
        super().__init__()
        self.num_species = int(num_species)
        self.in_widths = dict(in_widths)
        self.out_widths = dict(out_widths)
        self.weights = nn.ParameterDict()
        self._weight_scales: Dict[Carrier, float] = {}
        for carrier, out_channels in self.out_widths.items():
            in_channels = int(self.in_widths.get(carrier, 0))
            if in_channels < 1:
                continue
            weight = torch.empty(
                self.num_species, in_channels, int(out_channels),
            )
            nn.init.normal_(weight)
            self.weights[_reference_carrier_key(carrier)] = nn.Parameter(weight)
            # FullyConnectedTensorProduct uses one ``uvw`` instruction for
            # this carrier.  Its runtime normalization includes both input
            # multiplicities: feature copies and the full species one-hot.
            self._weight_scales[carrier] = 1.0 / math.sqrt(
                float(in_channels * self.num_species)
            )

    def forward(
        self,
        blocks: Dict[Carrier, torch.Tensor],
        species: torch.Tensor,
    ) -> Dict[Carrier, torch.Tensor]:
        sample = _reference_sample_block(blocks)
        out: Dict[Carrier, torch.Tensor] = {}
        for carrier, out_channels in self.out_widths.items():
            block = blocks.get(carrier)
            key = _reference_carrier_key(carrier)
            if block is None or key not in self.weights:
                out[carrier] = _reference_zero_carrier_rows(
                    sample, int(out_channels), 2 * int(carrier[0]) + 1,
                )
                continue
            weight = self.weights[key].index_select(0, species).to(
                device=block.device, dtype=block.dtype,
            )
            out[carrier] = float(self._weight_scales[carrier]) * torch.einsum(
                "ncm,nco->nom", block, weight,
            )
        return out


class _ReferenceCarrierGraphNorm(nn.Module):
    """One-graph form of DeepH-E3's e3LayerNorm.

    ``zero_below_squared=None`` is the exact reference operation.  Full-O(3)
    trunks may opt into a tiny invariant dead-carrier threshold: a parity
    carrier whose centered graph mean-square is below that threshold is kept
    at exact zero instead of turning float32 cancellation noise into a
    recurrent signal.  The decision depends only on an O(3)-invariant norm.
    """

    def __init__(
        self,
        widths: Dict[Carrier, int],
        eps: float = 1.0e-5,
        *,
        zero_below_squared: float | None = None,
    ) -> None:
        super().__init__()
        self.carriers = [(int(l), int(p)) for l, p in widths]
        self.eps = float(eps)
        self.zero_below_squared = (
            None
            if zero_below_squared is None
            else float(zero_below_squared)
        )
        if (
            self.zero_below_squared is not None
            and self.zero_below_squared < 0.0
        ):
            raise ValueError(
                "zero_below_squared must be non-negative or None, got "
                f"{zero_below_squared}"
            )
        self.scale = nn.ParameterDict(
            {
                _reference_carrier_key(carrier): nn.Parameter(
                    torch.ones(int(widths[carrier]))
                )
                for carrier in self.carriers
            }
        )
        self.bias_0e = nn.Parameter(
            torch.zeros(int(widths.get((0, 1), 0)))
        )

    def forward(
        self,
        blocks: Dict[Carrier, torch.Tensor],
        row_weights: torch.Tensor | None = None,
    ) -> Dict[Carrier, torch.Tensor]:
        out: Dict[Carrier, torch.Tensor] = {}
        for carrier in self.carriers:
            block = blocks[carrier]
            if block.shape[0] == 0:
                out[carrier] = block
                continue
            if row_weights is None:
                value = block - block.mean(dim=(0, 1), keepdim=True)
                centered_mean_square = value.square().mean()
            else:
                weights = row_weights.to(
                    device=block.device, dtype=block.dtype,
                ).reshape(-1, 1, 1)
                weight_rows = weights.shape[0]
                block_rows = block.shape[0]
                # Preserve the eager diagnostic without converting a
                # symbolic edge extent to Python ``int``.  The latter emits
                # an equality-to-the-example guard in make_fx and bakes E
                # into the materialised force graph.  In symbolic mode the
                # multiplication below already enforces row compatibility.
                if (
                    isinstance(weight_rows, int)
                    and isinstance(block_rows, int)
                    and weight_rows != block_rows
                ):
                    raise ValueError(
                        "row_weights length must match carrier rows: "
                        f"{weight_rows} != {block_rows}"
                    )
                weight_sum = weights.sum().clamp_min(
                    torch.finfo(block.dtype).eps
                )
                channel_count = float(block.shape[1])
                component_count = float(block.shape[2])
                mean = (weights * block).sum(dim=(0, 1), keepdim=True) / (
                    weight_sum * channel_count
                )
                value = block - mean
                centered_mean_square = (
                    (weights * value.square()).sum()
                    / (weight_sum * channel_count * component_count)
                )
            if int(carrier[0]) == 0:
                # ``sqrt(0)`` has an infinite derivative.  A later mask alone
                # is insufficient because autograd can still form
                # ``0 * inf == nan`` for an exactly dead scalar carrier.
                # Thresholded full-O(3) mode clamps the branch it will mask;
                # the exact-reference path below handles only the mathematical
                # zero limit and leaves every positive input unchanged.
                denominator_square = centered_mean_square
                if (
                    self.zero_below_squared is not None
                    and self.zero_below_squared > 0.0
                ):
                    denominator_square = denominator_square.clamp_min(
                        self.zero_below_squared
                    )
                    value = value / (denominator_square.sqrt() + self.eps)
                else:
                    # The reference expression is analytically differentiable
                    # at an exactly dead centered scalar carrier, but applying
                    # sqrt first makes autograd evaluate 0 * inf in backward.
                    # Keep the reference formula bit-for-bit for every positive
                    # mean square and supply its linear limit only at the exact
                    # origin.  The inactive sqrt branch receives one, so it has
                    # no singular derivative to contaminate the selected path.
                    positive = denominator_square > 0.0
                    safe_square = torch.where(
                        positive,
                        denominator_square,
                        torch.ones_like(denominator_square),
                    )
                    reference_value = value / (safe_square.sqrt() + self.eps)
                    value = torch.where(
                        positive,
                        reference_value,
                        value / self.eps,
                    )
            if self.zero_below_squared is not None:
                active = centered_mean_square >= self.zero_below_squared
                value = torch.where(active, value, torch.zeros_like(value))
            scale = self.scale[_reference_carrier_key(carrier)].to(
                device=block.device, dtype=block.dtype,
            ).view(1, -1, 1)
            value = value * scale
            if carrier == (0, 1):
                value = value + self.bias_0e.to(
                    device=block.device, dtype=block.dtype,
                ).view(1, -1, 1)
            out[carrier] = value
        return out

    def forward_edge_sharded(
        self,
        blocks: Dict[Carrier, torch.Tensor],
        row_weights: torch.Tensor | None = None,
    ) -> Dict[Carrier, torch.Tensor]:
        """Exact graph norm for a disjoint edge shard on every rank.

        Edge updates are the only Reference operations whose graph-normalizer
        rows are partitioned by the model-parallel backend.  One packed
        collective carries all first and second sufficient statistics for the
        layer, avoiding one latency-bearing MPI call per O(3) carrier.  The
        algebra is the global form of :meth:`forward`; its gradients traverse
        the same all-reduce, so conservative forces include normalization
        response across rank boundaries.
        """

        from .mfftorch_model_parallel import allreduce_sum

        sample = _reference_sample_block(blocks)
        if row_weights is None:
            local_weight = sample.new_ones((sample.shape[0],)).sum().reshape(1)
        else:
            local_weight = row_weights.to(
                device=sample.device, dtype=sample.dtype,
            ).reshape(-1).sum().reshape(1)

        statistics = [local_weight]
        component_counts: list[int] = []
        for carrier in self.carriers:
            block = blocks[carrier]
            component_count = int(block.shape[2])
            component_counts.append(component_count)
            if row_weights is None:
                first = block.sum(dim=(0, 1))
                second = block.square().sum().reshape(1)
            else:
                weights = row_weights.to(
                    device=block.device, dtype=block.dtype,
                ).reshape(-1, 1, 1)
                first = (weights * block).sum(dim=(0, 1))
                second = (weights * block.square()).sum().reshape(1)
            statistics.extend((first.reshape(-1), second))
        reduced = allreduce_sum(torch.cat(statistics, dim=0))

        global_weight = reduced[0]
        cursor = 1
        out: Dict[Carrier, torch.Tensor] = {}
        for carrier, component_count in zip(self.carriers, component_counts):
            block = blocks[carrier]
            first = reduced[cursor : cursor + component_count]
            cursor += component_count
            second = reduced[cursor]
            cursor += 1
            channel_count = float(block.shape[1])
            denominator_rows = global_weight * channel_count
            mean = first / denominator_rows.clamp_min(
                torch.finfo(block.dtype).eps
            )
            value = block - mean.reshape(1, 1, component_count)
            centered_sum_square = (
                second
                - 2.0 * torch.sum(mean * first)
                + denominator_rows * torch.sum(mean.square())
            )
            centered_mean_square = centered_sum_square / (
                denominator_rows * float(component_count)
            ).clamp_min(torch.finfo(block.dtype).eps)

            if int(carrier[0]) == 0:
                denominator_square = centered_mean_square
                if (
                    self.zero_below_squared is not None
                    and self.zero_below_squared > 0.0
                ):
                    denominator_square = denominator_square.clamp_min(
                        self.zero_below_squared
                    )
                    value = value / (denominator_square.sqrt() + self.eps)
                else:
                    positive = denominator_square > 0.0
                    safe_square = torch.where(
                        positive,
                        denominator_square,
                        torch.ones_like(denominator_square),
                    )
                    reference_value = value / (safe_square.sqrt() + self.eps)
                    value = torch.where(
                        positive,
                        reference_value,
                        value / self.eps,
                    )
            if self.zero_below_squared is not None:
                active = centered_mean_square >= self.zero_below_squared
                value = torch.where(active, value, torch.zeros_like(value))
            scale = self.scale[_reference_carrier_key(carrier)].to(
                device=block.device, dtype=block.dtype,
            ).view(1, -1, 1)
            value = value * scale
            if carrier == (0, 1):
                value = value + self.bias_0e.to(
                    device=block.device, dtype=block.dtype,
                ).view(1, -1, 1)
            out[carrier] = value
        return out


class _ReferenceCarrierRMSNorm(nn.Module):
    """Per-row RMS norm for the reference backbone's ragged O(3) carriers.

    The generic ICTC backbone represents one canonical carrier per ``l`` in
    a flat tensor and uses :class:`EquivariantRMSNorm`.  The DeepH-reference
    backbone instead keeps a ragged ``(l, parity) -> (N, C_l, 2l+1)`` map, so
    reusing its DeepH graph norm would make ``--norm per-l`` a no-op.  This is the same normalization scope as the generic per-l path:
    every row and carrier is divided by its RMS over multiplicity and irrep
    components.  A single learned scalar is shared by both parities at the
    same ``l``; no non-scalar bias is introduced.

    ``channel_affine=True`` implements the CLI's ``hybrid`` alternative with
    a per-channel scale and an even-scalar bias while retaining the same
    rotation-invariant RMS denominator.
    """

    def __init__(
        self,
        widths: Dict[Carrier, int],
        *,
        channel_affine: bool = False,
        eps: float = 1.0e-5,
    ) -> None:
        super().__init__()
        self.carriers = [(int(l), int(p)) for l, p in widths]
        self.widths = {
            (int(l), int(p)): int(channels)
            for (l, p), channels in widths.items()
        }
        self.channel_affine = bool(channel_affine)
        self.eps = float(eps)
        self.max_l = max((carrier[0] for carrier in self.carriers), default=0)
        if self.channel_affine:
            self.channel_scale = nn.ParameterDict(
                {
                    _reference_carrier_key(carrier): nn.Parameter(
                        torch.ones(self.widths[carrier])
                    )
                    for carrier in self.carriers
                }
            )
            self.bias_0e = nn.Parameter(
                torch.zeros(self.widths.get((0, 1), 0))
            )
            self.register_parameter("scale", None)
        else:
            self.scale = nn.Parameter(torch.ones(self.max_l + 1))
            self.channel_scale = nn.ParameterDict()
            self.register_parameter("bias_0e", None)

    def forward(
        self,
        blocks: Dict[Carrier, torch.Tensor],
    ) -> Dict[Carrier, torch.Tensor]:
        out: Dict[Carrier, torch.Tensor] = {}
        for carrier in self.carriers:
            block = blocks[carrier]
            if block.shape[0] == 0:
                out[carrier] = block
                continue
            rms = (
                block.square().mean(dim=(-2, -1), keepdim=True)
                .clamp_min(self.eps)
                .sqrt()
            )
            value = block / rms
            if self.channel_affine:
                channel_scale = self.channel_scale[
                    _reference_carrier_key(carrier)
                ].to(device=block.device, dtype=block.dtype).view(1, -1, 1)
                value = value * channel_scale
                if carrier == (0, 1):
                    value = value + self.bias_0e.to(
                        device=block.device, dtype=block.dtype,
                    ).view(1, -1, 1)
            else:
                value = value * self.scale[int(carrier[0])].to(
                    device=block.device, dtype=block.dtype,
                )
            out[carrier] = value
        return out


class _ReferenceCarrierSharedNorm(_ReferenceCarrierRMSNorm):
    """Norm 'shared': the parameters of 'hybrid', but one RMS per row for all
    carriers together (:func:`shared_rms`), so that a carrier which vanishes
    by symmetry is not enlarged."""

    def __init__(self, widths: Dict[Carrier, int]) -> None:
        super().__init__(widths, channel_affine=True, eps=SHARED_RMS_EPS)

    def forward(
        self,
        blocks: Dict[Carrier, torch.Tensor],
    ) -> Dict[Carrier, torch.Tensor]:
        blocks = {carrier: blocks[carrier] for carrier in self.carriers}
        rms = shared_rms(blocks, self.eps)
        out: Dict[Carrier, torch.Tensor] = {}
        for carrier, block in blocks.items():
            scale = self.channel_scale[_reference_carrier_key(carrier)]
            value = block / rms * scale.to(block).view(1, -1, 1)
            if carrier == (0, 1):
                value = value + self.bias_0e.to(block).view(1, -1, 1)
            out[carrier] = value
        return out


def _build_reference_carrier_norm(
    widths: Dict[Carrier, int],
    norm_type: str,
) -> "_ReferenceCarrierGraphNorm | _ReferenceCarrierRMSNorm":
    """Build the requested norm without silently ignoring the CLI value."""

    norm_type = str(norm_type)
    if norm_type == "graph":
        return _ReferenceCarrierGraphNorm(widths)
    if norm_type == "per-l":
        return _ReferenceCarrierRMSNorm(widths, channel_affine=False)
    if norm_type == "hybrid":
        return _ReferenceCarrierRMSNorm(widths, channel_affine=True)
    if norm_type == "shared":
        return _ReferenceCarrierSharedNorm(widths)
    raise ValueError(f"Unsupported reference equivariant norm: {norm_type!r}")


class _ReferenceSeparateWeightTP(nn.Module):
    """DeepH factorized SeparateWeightTP evaluated with ICTC real CGs.

    DeepH passes ``source node + target node + old edge`` as an *unsimplified*
    direct sum.  Its SeparateWeightTensorProduct therefore creates a distinct
    factorized instruction for each stream even when two entries carry the
    same irrep.  Preserve that instruction topology here instead of merging
    equal carriers into one wide input: merging leaves the function space
    similar but incorrectly shares the right factor and changes optimization.

    The bond basis has multiplicity one for every l.  Learned matrices act
    only on multiplicities; all representation components are contracted by
    fixed ICTC CG tensors, so every output slot remains a strict O(3) irrep.
    """

    def __init__(
        self,
        input_stream_widths: List[Dict[Carrier, int]],
        output_widths: Dict[Carrier, int],
        *,
        bond_lmax: int = 4,
    ) -> None:
        super().__init__()
        self.input_stream_widths = [dict(widths) for widths in input_stream_widths]
        self.output_widths = dict(output_widths)
        self.bond_lmax = int(bond_lmax)
        self.gated_carriers = [
            carrier for carrier in self.output_widths if int(carrier[0]) > 0
        ]
        self.gate_width = sum(
            int(self.output_widths[carrier]) for carrier in self.gated_carriers
        )
        raw_specs: List[
            Tuple[int, Carrier, int, str, Carrier, int, int, int]
        ] = []
        path_elements: Dict[Tuple[str, Carrier], int] = {}

        for out_carrier, out_channels in self.output_widths.items():
            l_out, p_out = out_carrier
            for stream_idx, stream_widths in enumerate(self.input_stream_widths):
                for in_carrier, in_channels in stream_widths.items():
                    l_in, p_in = in_carrier
                    for bond_l in range(self.bond_lmax + 1):
                        bond_p = 1 if bond_l % 2 == 0 else -1
                        if int(p_in) * bond_p != int(p_out):
                            continue
                        if not abs(int(l_in) - bond_l) <= int(l_out) <= int(l_in) + bond_l:
                            continue
                        key = ("physical", out_carrier)
                        # e3nn TensorProduct's default ``element`` path
                        # normalization sums ``mul_in1 * mul_in2`` over every
                        # instruction feeding the same output irrep.  The
                        # spherical-harmonic multiplicity is one, hence each
                        # instruction contributes its input carrier width.
                        path_elements[key] = (
                            path_elements.get(key, 0) + int(in_channels)
                        )
                        raw_specs.append(
                            (
                                int(stream_idx), in_carrier, bond_l,
                                "physical", out_carrier, int(in_channels),
                                int(out_channels), int(l_out),
                            )
                        )

        if self.gate_width > 0:
            gate_carrier = (0, 1)
            for stream_idx, stream_widths in enumerate(self.input_stream_widths):
                for in_carrier, in_channels in stream_widths.items():
                    l_in, p_in = in_carrier
                    bond_l = int(l_in)
                    if bond_l > self.bond_lmax:
                        continue
                    bond_p = 1 if bond_l % 2 == 0 else -1
                    if int(p_in) * bond_p != 1:
                        continue
                    key = ("gate", gate_carrier)
                    path_elements[key] = (
                        path_elements.get(key, 0) + int(in_channels)
                    )
                    raw_specs.append(
                        (
                            int(stream_idx), in_carrier, bond_l,
                            "gate", gate_carrier, int(in_channels),
                            int(self.gate_width), 0,
                        )
                    )

        self.left_weights = nn.ParameterList()
        self.right_weights = nn.ParameterList()
        self.path_specs: List[
            Tuple[int, Carrier, int, str, Carrier, float]
        ] = []
        for path_idx, (
            stream_idx, in_carrier, bond_l, kind, out_carrier,
            in_channels, out_channels, l_out,
        ) in enumerate(raw_specs):
            left = nn.Parameter(torch.randn(in_channels, out_channels))
            right = nn.Parameter(torch.randn(1, out_channels))
            self.left_weights.append(left)
            self.right_weights.append(right)
            cg = _integer_orbital_cg_cpu_f64(
                int(in_carrier[0]), int(bond_l), int(l_out), "component",
            )
            self.register_buffer(
                f"cg_{path_idx}", cg.to(dtype=torch.float64), persistent=False,
            )
            total_elements = path_elements[(kind, out_carrier)]
            scale = 1.0 / math.sqrt(float(max(total_elements, 1)))
            self.path_specs.append(
                (
                    int(stream_idx), in_carrier, int(bond_l), kind,
                    out_carrier, scale,
                )
            )

    def forward(
        self,
        input_streams: List[Dict[Carrier, torch.Tensor]],
        bond: Dict[int, torch.Tensor],
        *,
        node_indices: Tuple[torch.Tensor, torch.Tensor] | None = None,
        banked_angular: bool = False,
        radial_weights: torch.Tensor | None = None,
    ) -> Dict[Carrier, torch.Tensor]:
        if len(input_streams) != len(self.input_stream_widths):
            raise ValueError(
                "reference SeparateWeightTP input stream count mismatch: "
                f"got {len(input_streams)}, expected {len(self.input_stream_widths)}"
            )
        if node_indices is not None:
            if banked_angular:
                from ._banked_graph_tp import banked_graph_tp

                return banked_graph_tp(
                    self, input_streams, bond, node_indices, radial_weights=radial_weights,
                )
            from ._ordered_tp_training import ordered_training_tp

            return ordered_training_tp(self, input_streams, bond, node_indices)
        sample = _reference_sample_block(input_streams[0])
        out = {
            carrier: _reference_zero_carrier_rows(
                sample, int(channels), 2 * int(carrier[0]) + 1,
            )
            for carrier, channels in self.output_widths.items()
        }
        gate = (
            _reference_zero_carrier_rows(sample, self.gate_width, 1)
            if self.gate_width > 0
            else None
        )
        for path_idx, (
            stream_idx, in_carrier, bond_l, kind, out_carrier, scale,
        ) in enumerate(self.path_specs):
            x = input_streams[stream_idx][in_carrier]
            y = bond[bond_l].squeeze(-2)
            cg = getattr(self, f"cg_{path_idx}").to(
                device=x.device, dtype=x.dtype,
            )
            # Spell out the optimal two-stage contraction.  The three-input
            # einsum asks opt_einsum to choose a path from concrete runtime
            # sizes; torch.export consequently guards ``E`` to the example
            # edge count and defeats an N/E-dynamic AOTI package.  Contracting
            # the multiplicity-one bond with the fixed CG tensor first is the
            # same algebra, avoids the large ``(E,C,I,J)`` outer product, and
            # keeps the leading edge dimension symbolic.
            coupled = _reference_edge_bond_coupling(x, y, cg)
            weight = (
                self.left_weights[path_idx]
                * self.right_weights[path_idx]
            ).to(device=x.device, dtype=x.dtype)
            contribution = float(scale) * torch.einsum(
                "ecm,co->eom", coupled, weight,
            )
            if kind == "gate":
                assert gate is not None
                gate = gate + contribution
            else:
                out[out_carrier] = out[out_carrier] + contribution

        return self._activate_paths(out, gate)

    def _activate_paths(self, out, gate, *, owned=False):
        gate_offset = 0
        for carrier in self.output_widths:
            value = out[carrier]
            l, p = carrier
            if int(l) == 0:
                if int(p) > 0:
                    value = F.silu(value, inplace=owned)
                else:
                    value = value.tanh_() if owned else torch.tanh(value)
            else:
                assert gate is not None
                channels = int(self.output_widths[carrier])
                carrier_gate = gate[:, gate_offset : gate_offset + channels]
                value = value.mul_(carrier_gate.sigmoid_()) if owned else value * torch.sigmoid(carrier_gate)
                gate_offset += channels
            out[carrier] = value
        if gate_offset != self.gate_width:
            raise RuntimeError(
                f"reference Gate consumed {gate_offset}, expected {self.gate_width}"
            )
        return out


class _ReferenceEquiConv(nn.Module):
    """ICTC TP -> DeepH Gate -> Gaussian radial element-wise filter."""

    def __init__(
        self,
        input_stream_widths: List[Dict[Carrier, int]],
        output_widths: Dict[Carrier, int],
        radial_basis: int,
        *,
        bond_lmax: int = 4,
    ) -> None:
        super().__init__()
        self.output_widths = dict(output_widths)
        self.tp = _ReferenceSeparateWeightTP(
            input_stream_widths, output_widths, bond_lmax=bond_lmax,
        )
        self.radial_slices: Dict[Carrier, slice] = {}
        offset = 0
        for carrier, channels in self.output_widths.items():
            self.radial_slices[carrier] = slice(offset, offset + int(channels))
            offset += int(channels)
        self.radial_mlp = nn.Sequential(
            nn.Linear(int(radial_basis), 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, offset),
        )

    def _weights(self, radial, cutoff_envelope):
        weights = self.radial_mlp(radial)
        if cutoff_envelope is not None:
            weights = weights * cutoff_envelope.to(
                device=weights.device, dtype=weights.dtype,
            ).unsqueeze(-1)
        return weights

    def forward(
        self,
        input_streams: List[Dict[Carrier, torch.Tensor]],
        bond: Dict[int, torch.Tensor],
        radial: torch.Tensor,
        cutoff_envelope: torch.Tensor | None = None,
        *,
        node_indices: Tuple[torch.Tensor, torch.Tensor] | None = None,
        banked_angular: bool = False,
    ) -> Dict[Carrier, torch.Tensor]:
        if (
            banked_angular and hasattr(bond, "rotations")
            and radial.shape[0] * self.radial_mlp[-1].out_features * radial.element_size() <= 32 * 2**20
        ):
            return self.tp(
                input_streams, bond, node_indices=node_indices, banked_angular=True,
                radial_weights=self._weights(radial, cutoff_envelope),
            )
        out = self.tp(input_streams, bond) if node_indices is None else self.tp(
            input_streams, bond, node_indices=node_indices, banked_angular=banked_angular,
        )
        weights = self._weights(radial, cutoff_envelope)
        owned = banked_angular and not torch.is_grad_enabled()
        for carrier, value in out.items():
            weight = weights[:, self.radial_slices[carrier]].unsqueeze(-1)
            out[carrier] = value.mul_(weight) if owned else value * weight
        return out

    def forward_graph(self, node, edge, bond, radial, src, dst, cutoff_envelope):
        if getattr(self.tp, "indexed_graph_fast_path", False) and not torch.compiler.is_compiling():
            from .hp_runtime import try_graph_tp

            out = try_graph_tp(self, node, edge, bond, radial, src, dst, cutoff_envelope)
            if out is not None:
                return out
        src_stream = {key: block.index_select(0, src) for key, block in node.items()}
        dst_stream = {key: block.index_select(0, dst) for key, block in node.items()}
        return self([src_stream, dst_stream, edge], bond, radial, cutoff_envelope)


class _ReferenceNodeUpdate(nn.Module):
    def __init__(
        self,
        *,
        num_species: int,
        radial_basis: int,
        node_in: Dict[Carrier, int],
        edge_in: Dict[Carrier, int],
        node_out: Dict[Carrier, int],
        equivariant_norm: str,
        bond_lmax: int = 4,
    ) -> None:
        super().__init__()
        self.node_in = dict(node_in)
        self.edge_in = dict(edge_in)
        self.node_out = dict(node_out)
        self.node_pre = _ReferenceCarrierLinear(
            self.node_in, self.node_in, bias_0e=True,
        )
        self.conv = _ReferenceEquiConv(
            [self.node_in, self.node_in, self.edge_in],
            self.node_out,
            radial_basis,
            bond_lmax=bond_lmax,
        )
        self.post = _ReferenceCarrierLinear(
            self.node_out, self.node_out, bias_0e=True,
        )
        self.sc = _ReferenceSpeciesCarrierLinear(
            num_species, self.node_in, self.node_out,
        )
        self.norm = _build_reference_carrier_norm(
            self.node_out, equivariant_norm,
        )
        # DeepH SkipConnection is an exact identity when the irrep lists are
        # unchanged and learns a Linear only across width/layout changes.
        self.skip = (
            None
            if self.node_in == self.node_out
            else _ReferenceCarrierLinear(
                self.node_in, self.node_out, bias_0e=False,
            )
        )

    def local_message(
        self,
        node: Dict[Carrier, torch.Tensor],
        edge: Dict[Carrier, torch.Tensor],
        bond: Dict[int, torch.Tensor],
        radial: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        cutoff_envelope: torch.Tensor | None = None,
    ) -> Dict[Carrier, torch.Tensor]:
        node_pre = self.node_pre(node)
        edge_message = self.conv.forward_graph(
            node_pre, edge, bond, radial, src, dst, cutoff_envelope,
        )
        message: Dict[Carrier, torch.Tensor] = {}
        node_sample = _reference_sample_block(node)
        for carrier, edge_block in edge_message.items():
            aggregate = _reference_zero_carrier_rows(
                node_sample,
                self.node_out[carrier],
                2 * int(carrier[0]) + 1,
            ).clone(memory_format=torch.contiguous_format)
            # PyTorch 2.7 AOTInductor can miscompile index_add when its base
            # is a zero-stride expanded view and that view is not itself a
            # graph output.  Materialise only this scatter base; the leading
            # row axis remains symbolic and the eager algebra is unchanged.
            # DeepH's edge_index[0] is the central/row atom and receives the
            # directed i->j message.  Our src has that exact convention.
            message[carrier] = aggregate.index_add(0, src, edge_block)
        return message

    def finish(
        self,
        old: Dict[Carrier, torch.Tensor],
        message: Dict[Carrier, torch.Tensor],
        species: torch.Tensor,
    ) -> Dict[Carrier, torch.Tensor]:
        update = self.post(message)
        sc = self.sc(old, species)
        update = {
            carrier: update[carrier] + sc[carrier]
            for carrier in self.node_out
        }
        update = self.norm(update)
        skip = old if self.skip is None else self.skip(old)
        return {
            carrier: skip[carrier] + update[carrier]
            for carrier in self.node_out
        }

    def forward_edge_sharded(
        self,
        node: Dict[Carrier, torch.Tensor],
        edge: Dict[Carrier, torch.Tensor],
        bond: Dict[int, torch.Tensor],
        radial: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        species: torch.Tensor,
        cutoff_envelope: torch.Tensor | None = None,
    ) -> Dict[Carrier, torch.Tensor]:
        """Node update from disjoint edge shards and replicated node rows."""

        from .mfftorch_model_parallel import allreduce_sum

        local = self.local_message(
            node,
            edge,
            bond,
            radial,
            src,
            dst,
            cutoff_envelope,
        )
        carriers = list(self.node_out)
        atom_count = _reference_sample_block(node).shape[0]
        widths = [
            int(self.node_out[carrier]) * (2 * int(carrier[0]) + 1)
            for carrier in carriers
        ]
        packed = torch.cat(
            [local[carrier].reshape(atom_count, width) for carrier, width in zip(carriers, widths)],
            dim=-1,
        )
        reduced = allreduce_sum(packed)
        message: Dict[Carrier, torch.Tensor] = {}
        cursor = 0
        for carrier, width in zip(carriers, widths):
            channels = int(self.node_out[carrier])
            components = 2 * int(carrier[0]) + 1
            message[carrier] = reduced[:, cursor : cursor + width].reshape(
                atom_count, channels, components
            )
            cursor += width
        return self.finish(node, message, species)

    def forward(
        self,
        node: Dict[Carrier, torch.Tensor],
        edge: Dict[Carrier, torch.Tensor],
        bond: Dict[int, torch.Tensor],
        radial: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        species: torch.Tensor,
        cutoff_envelope: torch.Tensor | None = None,
    ) -> Dict[Carrier, torch.Tensor]:
        message = self.local_message(
            node,
            edge,
            bond,
            radial,
            src,
            dst,
            cutoff_envelope,
        )
        return self.finish(node, message, species)


class _ReferenceEdgeUpdate(nn.Module):
    def __init__(
        self,
        *,
        num_species: int,
        radial_basis: int,
        node_in: Dict[Carrier, int],
        edge_in: Dict[Carrier, int],
        edge_out: Dict[Carrier, int],
        equivariant_norm: str,
        bond_lmax: int = 4,
    ) -> None:
        super().__init__()
        self.node_in = dict(node_in)
        self.edge_in = dict(edge_in)
        self.edge_out = dict(edge_out)
        self.edge_pre = _ReferenceCarrierLinear(
            self.edge_in, self.edge_in, bias_0e=True,
        )
        self.conv = _ReferenceEquiConv(
            [self.node_in, self.node_in, self.edge_in],
            self.edge_out,
            radial_basis,
            bond_lmax=bond_lmax,
        )
        self.post = _ReferenceCarrierLinear(
            self.edge_out, self.edge_out, bias_0e=True,
        )
        self.sc = _ReferenceSpeciesCarrierLinear(
            num_species * num_species, self.edge_in, self.edge_out,
        )
        self.norm = _build_reference_carrier_norm(
            self.edge_out, equivariant_norm,
        )
        self.skip = (
            None
            if self.edge_in == self.edge_out
            else _ReferenceCarrierLinear(
                self.edge_in, self.edge_out, bias_0e=False,
            )
        )
        self.num_species = int(num_species)

    def unnormalized_update(
        self,
        node: Dict[Carrier, torch.Tensor],
        edge: Dict[Carrier, torch.Tensor],
        bond: Dict[int, torch.Tensor],
        radial: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        species: torch.Tensor,
        cutoff_envelope: torch.Tensor | None = None,
    ) -> Dict[Carrier, torch.Tensor]:
        edge_pre = self.edge_pre(edge)
        update = self.post(
            self.conv.forward_graph(
                node, edge_pre, bond, radial, src, dst, cutoff_envelope,
            )
        )
        pair_species = (
            self.num_species * species.index_select(0, src)
            + species.index_select(0, dst)
        )
        sc = self.sc(edge, pair_species)
        update = {
            carrier: update[carrier] + sc[carrier]
            for carrier in self.edge_out
        }
        return update

    def finish(
        self,
        old: Dict[Carrier, torch.Tensor],
        update: Dict[Carrier, torch.Tensor],
        cutoff_envelope: torch.Tensor | None = None,
        *,
        edge_sharded: bool = False,
    ) -> Dict[Carrier, torch.Tensor]:
        if (
            cutoff_envelope is not None
            and isinstance(self.norm, _ReferenceCarrierGraphNorm)
        ):
            if edge_sharded:
                update = self.norm.forward_edge_sharded(
                    update, row_weights=cutoff_envelope
                )
            else:
                update = self.norm(update, row_weights=cutoff_envelope)
        elif edge_sharded and isinstance(self.norm, _ReferenceCarrierGraphNorm):
            update = self.norm.forward_edge_sharded(update)
        else:
            update = self.norm(update)
        skip = old if self.skip is None else self.skip(old)
        return {
            carrier: skip[carrier] + update[carrier]
            for carrier in self.edge_out
        }

    def forward_edge_sharded(
        self,
        node: Dict[Carrier, torch.Tensor],
        edge: Dict[Carrier, torch.Tensor],
        bond: Dict[int, torch.Tensor],
        radial: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        species: torch.Tensor,
        cutoff_envelope: torch.Tensor | None = None,
    ) -> Dict[Carrier, torch.Tensor]:
        update = self.unnormalized_update(
            node,
            edge,
            bond,
            radial,
            src,
            dst,
            species,
            cutoff_envelope,
        )
        return self.finish(
            edge,
            update,
            cutoff_envelope,
            edge_sharded=True,
        )

    def forward(
        self,
        node: Dict[Carrier, torch.Tensor],
        edge: Dict[Carrier, torch.Tensor],
        bond: Dict[int, torch.Tensor],
        radial: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        species: torch.Tensor,
        cutoff_envelope: torch.Tensor | None = None,
    ) -> Dict[Carrier, torch.Tensor]:
        update = self.unnormalized_update(
            node,
            edge,
            bond,
            radial,
            src,
            dst,
            species,
            cutoff_envelope,
        )
        return self.finish(edge, update, cutoff_envelope)


class ICTDDeepHReferenceBackbone(ICTDFusionGeometryBackbone):
    """DeepH topology reproduced with ICTC CGs and true O(3) carriers.

    This is deliberately a separate accuracy path.  It does not construct
    the legacy uniform-width Pure-U/fusion modules, so its parameter count is
    the actual reference topology rather than the reference plus dead legacy
    banks.  No old checkpoint compatibility is attempted.

    ``backbone_max_l``: the largest degree L of the trunk, one for the bond
    harmonics, the atoms' and the edges' features.  DeepH's is 4, the default
    and the only one of the ``authoritative-parity`` layout; ``carrier_tables``
    gives the tables of any other, from 1 to 11.  The final edge carriers are
    what the operator head reads: they follow from the orbitals, not from L.
    Where products with harmonics up to L cannot fill all of them (f shells
    and L < 4, d shells and L < 3) the last edge update alone takes more
    harmonics, as many as it needs (``final_edge_bond_lmax``).
    """

    REGISTERED_MAX_L = 4
    HIGHEST_MAX_L = 11          # e3nn's harmonics, which the coupling tables are made with, end there

    MID_WIDTHS: Dict[Carrier, int] = {
        (0, 1): 64,
        (1, -1): 32,
        (2, 1): 16,
        (3, -1): 8,
        (4, 1): 8,
    }
    FINAL_NODE_WIDTHS: Dict[Carrier, int] = {
        **MID_WIDTHS,
        (1, 1): 32,
    }
    # Exact DeepH-E3 Bi2Te3 final edge irreps.  The existing CG head accepts
    # one max width per l; forward pads only its interface, not these learned
    # carrier widths, so absent/dead channels add no backbone parameters.
    FINAL_EDGE_WIDTHS: Dict[Carrier, int] = {
        (0, -1): 40,
        (0, 1): 50,
        (1, -1): 96,
        (1, 1): 106,
        (2, -1): 88,
        (2, 1): 104,
        (3, -1): 48,
        (3, 1): 64,
        (4, -1): 16,
        (4, 1): 24,
        (5, 1): 8,
    }
    # Minimal parity-complete boundary for a physical s/p/d/f AO basis.  The
    # original DeepH Bi2Te3 reference stops at physical d shells and is kept
    # bit-for-bit unchanged above.  f-containing bases additionally require
    # d-f ranks 5o/6o and f-f ranks 6e/7e.  These multiplicities mirror the
    # declining high-rank capacity of the saved reference (5e has width 8);
    # they are an explicit Reference-f extension, not part of the historical
    # DeepH architecture.
    F_EXTENSION_FINAL_NODE_WIDTHS: Dict[Carrier, int] = {
        **FINAL_NODE_WIDTHS,
        (2, -1): 16,
        (3, 1): 8,
    }
    F_EXTENSION_FINAL_EDGE_WIDTHS: Dict[Carrier, int] = {
        **FINAL_EDGE_WIDTHS,
        (5, -1): 8,
        (6, -1): 4,
        (6, 1): 4,
        (7, 1): 2,
    }

    @classmethod
    def carrier_tables(
        cls, max_l: int = REGISTERED_MAX_L, *, f_shells: bool = True,
    ) -> Tuple[Dict[Carrier, int], Dict[Carrier, int], Dict[Carrier, int]]:
        """Carriers and default widths of a trunk of largest degree ``max_l``:
        (between the updates, last atom update, last edge update).

        At the registered degree they are the tables above, in their order
        (the order of the parameters).  Any other degree has the same
        pattern: natural carriers (l, (-1)^l) up to max_l everywhere, and in
        the last atom update opposite ones, which the head's unnatural
        carriers are made from, (1, +1) and with f shells all below max_l.
        The widths go on as they fall up to 4, by pairs of l: 64, 32, 16, 8,
        8, 4, 4, 2, 2, 1; an opposite carrier has those of its l.
        """

        max_l, last = int(max_l), cls.REGISTERED_MAX_L

        def width(l):
            if l <= last:
                return cls.MID_WIDTHS[(l, (-1) ** l)]
            return max(1, cls.MID_WIDTHS[(last, 1)] >> ((l - last + 1) // 2))

        mid = {(l, (-1) ** l): width(l) for l in range(max_l + 1)}
        top = max(max_l, 2) if f_shells else 2
        node = {**mid, **{(l, -((-1) ** l)): width(l) for l in range(1, top)}}
        edge = cls.F_EXTENSION_FINAL_EDGE_WIDTHS if f_shells else cls.FINAL_EDGE_WIDTHS
        return mid, node, dict(edge)

    @staticmethod
    def _dead_carriers(
        node_updates, edge_updates, max_l: int, final_edge_max_l: int,
    ) -> List[Carrier]:
        """Carriers of the updates' tables that no product with bond harmonics
        up to ``max_l`` (``final_edge_max_l`` in the last edge update) can
        fill: they would stay zero for every weight."""

        def made(held, out, top):
            return {
                (l, p) for l, p in out
                if any(
                    p == q * (-1) ** j and abs(k - j) <= l <= k + j
                    for k, q in held for j in range(int(top) + 1)
                )
            }

        node, edge, dead = {(0, 1)}, {(0, 1)}, []
        tops = [max_l] * (len(edge_updates) - 1) + [final_edge_max_l]
        for node_out, edge_out, top in zip(node_updates, edge_updates, tops):
            node = made(node | edge, node_out, max_l)
            dead += sorted(set(node_out) - node)
            edge = made(node | edge, edge_out, top)
            dead += sorted(set(edge_out) - edge)
        return dead

    @staticmethod
    def _validated_width_override(
        override: Optional[Mapping[Any, int]],
        authoritative: Dict[Carrier, int],
        *,
        name: str,
    ) -> Dict[Carrier, int]:
        """Validate a scalable width override against an authoritative table.

        The carrier key set is the parity-complete operator boundary and is
        physics, not capacity: overrides may change only the per-carrier
        widths, and must cover exactly the authoritative carriers.
        """

        if override is None:
            return dict(authoritative)
        if not isinstance(override, Mapping):
            raise TypeError(f"{name} must be a mapping of carriers to widths")
        keys = {(int(l), int(p)) for l, p in override.keys()}
        expected = set(authoritative.keys())
        if keys != expected:
            raise ValueError(
                f"{name} must carry exactly the authoritative carrier set "
                f"{sorted(expected)}; got {sorted(keys)}. The carriers follow "
                "from the trunk's degree (the last edge update's from the orbitals), "
                "not from the widths."
            )
        validated: Dict[Carrier, int] = {}
        for (l, p), width in override.items():
            width = int(width)
            if width < 1:
                raise ValueError(
                    f"{name}[({l}, {p})] must be a positive width, got {width}"
                )
            validated[(int(l), int(p))] = width
        return validated

    def __init__(
        self,
        *,
        hidden_dim: int,
        num_layers: int,
        radial_basis: int,
        cutoff: float,
        max_atomic_number: int,
        max_geometric_l: int,
        equiv_channels: int | None = None,
        num_interaction: int = 3,
        species_list: List[int] | None = None,
        radial_basis_type: str = "gaussian",
        angular_basis_type: str = "harmonic",
        final_edge_multiplicities: List[int] | None = None,
        equivariant_norm: str = "graph",
        reference_early_opposite_l1: bool = False,
        smooth_cutoff: bool = False,
        cutoff_transition_fraction: float = 0.8,
        environment_skin_angstrom: float = 0.0,
        node_message_transition_fraction: float | None = None,
        radial_grids_to_environment: bool = False,
        distance_basis: int = 64,
        cutoff_mode: str = "hard",
        layout_contract: str = "authoritative-parity",
        mid_widths: Optional[Mapping[Any, int]] = None,
        final_node_widths_override: Optional[Mapping[Any, int]] = None,
        final_edge_widths_override: Optional[Mapping[Any, int]] = None,
        backbone_max_l: Optional[int] = None,
        **_unused: Any,
    ) -> None:
        nn.Module.__init__(self)
        # Two registered layout contracts.  ``authoritative-parity`` keeps
        # the DeepH-E3 topology for Bi2Te3 (widths, Gaussian128 radial
        # basis, interface multiplicities).  ``scalable`` keeps every
        # physics- and structure-bearing constraint (three interaction
        # blocks, harmonic angular basis, head lmax in {5, 7},
        # parity-complete carrier sets) but lets channel widths, the numbers
        # of Gaussians and the trunk's largest degree be set by the caller.
        contract = str(layout_contract).strip().lower()
        if contract not in {"authoritative-parity", "scalable"}:
            raise ValueError(
                "layout_contract must be 'authoritative-parity' or 'scalable'"
            )
        self.layout_contract = contract
        degree = self.REGISTERED_MAX_L if backbone_max_l is None else backbone_max_l
        if (
            isinstance(degree, bool) or int(degree) != degree
            or not 1 <= degree <= self.HIGHEST_MAX_L
        ):
            raise ValueError(
                "backbone_max_l must be a whole number from 1 to "
                f"{self.HIGHEST_MAX_L}, got {backbone_max_l}"
            )
        self.backbone_max_l = int(degree)
        if int(num_interaction) != 3 or int(num_layers) != 3:
            raise ValueError(
                "DeepH reference layout requires exactly three blocks "
                "(structural in both layout contracts)"
            )
        if contract == "authoritative-parity":
            if (
                mid_widths is not None
                or final_node_widths_override is not None
                or final_edge_widths_override is not None
            ):
                raise ValueError(
                    "the authoritative-parity layout contract forbids "
                    "width overrides"
                )
            if self.backbone_max_l != self.REGISTERED_MAX_L:
                raise ValueError(
                    "the authoritative-parity layout contract has "
                    f"backbone_max_l={self.REGISTERED_MAX_L}, got "
                    f"{self.backbone_max_l}"
                )
            if int(radial_basis) != 128 or str(radial_basis_type) != "gaussian":
                raise ValueError(
                    "DeepH reference layout requires fixed Gaussian128 "
                    "radial basis"
                )
            if int(distance_basis) != 64:
                raise ValueError(
                    "DeepH reference layout starts its edges from 64 Gaussians"
                )
        else:
            if int(radial_basis) < 1:
                raise ValueError("radial_basis must be a positive count")
            if int(distance_basis) < 1:
                raise ValueError("distance_basis must be a positive count")
            if str(radial_basis_type) != "gaussian":
                raise ValueError(
                    "DeepH reference layout implements only the Gaussian "
                    "radial basis"
                )
        self.radial_basis_count = int(radial_basis)
        self.distance_basis_count = int(distance_basis)
        # As DeepH-E3 with ``use_sbf=False``: every convolution sees
        # component-normalized spherical harmonics without the additional
        # SphericalBasis radial multiplier.  Gaussian128 is the separate
        # learned radial filter below.
        if str(angular_basis_type) != "harmonic":
            raise ValueError("DeepH reference layout requires angular_basis=harmonic")
        self.angular_basis_type = str(angular_basis_type)
        if int(max_geometric_l) not in {5, 7}:
            raise ValueError(
                "DeepH reference layout requires head lmax=5 for s/p/d or "
                "the explicit Reference-f extension lmax=7 for s/p/d/f"
            )
        self.reference_f_extension = int(max_geometric_l) == 7
        if not math.isfinite(float(cutoff)) or float(cutoff) <= 0.0:
            raise ValueError(f"cutoff must be finite and positive, got {cutoff}")
        mid_table, final_node_table, final_edge_table = self.carrier_tables(
            self.backbone_max_l, f_shells=self.reference_f_extension,
        )
        self.final_edge_widths = dict(
            self._validated_width_override(
                final_edge_widths_override,
                final_edge_table,
                name="final_edge_widths_override",
            )
        )
        self.mid_widths_effective = dict(
            self._validated_width_override(
                mid_widths,
                mid_table,
                name="mid_widths",
            )
        )
        self.final_node_widths_effective = dict(
            self._validated_width_override(
                final_node_widths_override,
                final_node_table,
                name="final_node_widths_override",
            )
        )
        # The CG head interface takes one width per l; the expected values
        # are the per-l maxima of the effective edge carrier widths, so a
        # scalable layout with reduced carriers admits the matching reduced
        # interface instead of the authoritative padding.
        expected_padding = [
            max(
                width
                for (carrier_l, _parity), width in self.final_edge_widths.items()
                if carrier_l == interface_l
            )
            for interface_l in range(int(max_geometric_l) + 1)
        ]
        if (
            final_edge_multiplicities is not None
            and [int(v) for v in final_edge_multiplicities] != expected_padding
        ):
            raise ValueError(
                "DeepH reference layout requires final edge interface widths "
                f"{expected_padding} (per-l maxima of the effective edge "
                f"carrier widths under the {contract} contract), got "
                f"{final_edge_multiplicities}"
            )
        self.hidden_dim = int(hidden_dim)
        self.equiv_channels = (
            int(hidden_dim) if equiv_channels is None else int(equiv_channels)
        )
        self.output_scalar_dim = self.equiv_channels
        self.output_equiv_dim = self.equiv_channels
        self.cutoff = float(cutoff)
        self.cutoff_mode = str(cutoff_mode)
        if self.cutoff_mode not in {"hard", "full-aij"}:
            raise ValueError(
                "cutoff_mode must be 'hard' or 'full-aij', "
                f"got {cutoff_mode!r}"
            )
        self.max_atomic_number = int(max_atomic_number)
        self.max_geometric_l = int(max_geometric_l)
        self.num_interaction = 3
        self.equivariant_norm = str(equivariant_norm)
        self.reference_early_opposite_l1 = bool(reference_early_opposite_l1)
        self.smooth_cutoff = bool(smooth_cutoff)
        self.cutoff_transition_fraction = float(cutoff_transition_fraction)
        if (
            not math.isfinite(self.cutoff_transition_fraction)
            or not 0.0 <= self.cutoff_transition_fraction < 1.0
        ):
            raise ValueError(
                "cutoff_transition_fraction must satisfy 0 <= value < 1, "
                f"got {cutoff_transition_fraction}"
            )
        self.environment_skin_angstrom = float(environment_skin_angstrom)
        if (
            not math.isfinite(self.environment_skin_angstrom)
            or self.environment_skin_angstrom < 0.0
        ):
            raise ValueError(
                "environment_skin_angstrom must be finite and nonnegative, "
                f"got {environment_skin_angstrom}"
            )
        if self.environment_skin_angstrom > 0.0 and (
            self.cutoff_mode != "full-aij" or not self.smooth_cutoff
        ):
            raise ValueError(
                "a positive environment_skin_angstrom requires a smooth "
                "full-aij Reference environment"
            )
        self.environment_cutoff_angstrom = (
            self.cutoff + self.environment_skin_angstrom
        )
        # Pairs near the cutoff carry weak edge rows which the per-row norm
        # brings to unit size. With a fraction f the messages to the atoms
        # fade from f * cutoff on (C2, zero at the environment cutoff); the
        # edge convolutions and the direct head keep their envelopes. None:
        # the node convolutions share the edges' envelope.
        self.node_message_transition_fraction = (
            None
            if node_message_transition_fraction is None
            else float(node_message_transition_fraction)
        )
        self.radial_grids_to_environment = bool(radial_grids_to_environment)
        if self.environment_skin_angstrom <= 0.0 and (
            self.node_message_transition_fraction is not None
            or self.radial_grids_to_environment
        ):
            raise ValueError(
                "node_message_transition_fraction and "
                "radial_grids_to_environment require a positive "
                "environment_skin_angstrom"
            )
        if self.node_message_transition_fraction is not None and not (
            0.0 <= self.node_message_transition_fraction <= 1.0
        ):
            raise ValueError(
                "node_message_transition_fraction must lie in [0, 1], got "
                f"{node_message_transition_fraction}"
            )
        self.include_self_loops_in_edges = True
        self.enable_neighbor_agg = False

        if species_list:
            species = sorted({int(value) for value in species_list})
        else:
            species = list(range(self.max_atomic_number + 1))
        self.species_list = species if species_list else None
        self.num_elements = len(species)
        max_z = max(species) if species else self.max_atomic_number
        species_map = torch.full((max_z + 1,), -1, dtype=torch.long)
        for index, atomic_number in enumerate(species):
            species_map[int(atomic_number)] = int(index)
        self.register_buffer("species_map", species_map, persistent=True)

        self.embedding = nn.Embedding(self.num_elements, 64)
        # DeepH uses e3nn Linear("num_species x 0e", "64 x 0e") on a
        # one-hot species vector.  e3nn stores unit-normal weights and applies
        # path normalization at runtime, so selecting one species row carries
        # an additional 1/sqrt(num_species) factor compared with a bare
        # nn.Embedding lookup.
        self.embedding_scale = 1.0 / math.sqrt(float(self.num_elements))
        # The smallest degree, from the trunk's own on, with which the last
        # edge update can fill every carrier it has.
        tables = (
            [self.mid_widths_effective] * 2 + [self.final_node_widths_effective],
            [self.mid_widths_effective] * 2 + [self.final_edge_widths],
        )
        enough = [
            top for top in range(
                self.backbone_max_l, self.backbone_max_l + self.max_geometric_l + 1,
            )
            if not self._dead_carriers(*tables, self.backbone_max_l, top)
        ]
        if not enough:
            raise ValueError(
                f"with backbone_max_l={self.backbone_max_l} nothing can fill "
                "the carriers (l, parity) "
                f"{self._dead_carriers(*tables, self.backbone_max_l, self.backbone_max_l)}"
            )
        self.final_edge_bond_lmax = enough[0]
        # ``harmonic_values`` is Gaussian-orthonormal in the ICTC polynomial
        # basis.  Restricted to the unit sphere its per-component variance is
        # 1/(2l+1)!!.  DeepH's SphericalHarmonics uses component
        # normalization (unit variance per component), therefore the exact
        # basis-independent counterpart is sqrt((2l+1)!!) times the ICTC
        # harmonic.  This scale matters to e3nn TP path normalization even
        # though it does not change equivariance or representation rank.
        self.bond_component_scales = tuple(
            math.sqrt(float(math.prod(range(1, 2 * l + 2, 2))))
            for l in range(self.final_edge_bond_lmax + 1)
        )
        # DeepH's two GaussianBasis instances use trainable=False.  Keep both
        # grids fixed in the reference path; allowing their offsets/widths to
        # drift is a different optimizer and was also needless parameter
        # overhead.
        # DeepH's grids end at the cutoff and at 6 A, inside the messages'
        # range; ``radial_grids_to_environment`` spreads the Gaussians up to
        # the distance where the messages vanish. Their numbers are the
        # caller's (128 and 64 in the authoritative layout).
        whole = self.radial_grids_to_environment
        self.radial = RadialBasis(
            self.radial_basis_count,
            self.environment_cutoff_angstrom if whole else self.cutoff,
            basis_type="gaussian", gaussian_trainable=False,
        )
        self.distance_expansion = RadialBasis(
            self.distance_basis_count,
            self.environment_cutoff_angstrom if whole else 6.0,
            basis_type="gaussian", gaussian_trainable=False,
        )
        self.edge_attr_projection = nn.Linear(
            self.distance_basis_count, self.hidden_dim,
        )

        initial_node = {(0, 1): 64}
        initial_edge = {(0, 1): self.distance_basis_count}
        # Accuracy ablation: the exact DeepH reference introduces 32x1e only
        # for the final node-to-edge update.  Retain it from the second node
        # update onward so the second and third edge updates can consume it.
        # Do not put 1e in the first node output: a 0e initial state coupled
        # to one polar bond harmonic cannot produce an axial 1e carrier, so
        # that slot would be identically zero and its gate would be dead
        # overhead.  The second node update has non-scalar natural-parity
        # inputs and can generate 1e legitimately.
        early_node_widths = dict(self.mid_widths_effective)
        if self.reference_early_opposite_l1:
            early_node_widths[(1, 1)] = 32
        node_widths = [
            initial_node,
            dict(self.mid_widths_effective),
            dict(early_node_widths),
        ]
        self.final_node_widths = dict(self.final_node_widths_effective)
        node_outputs = [
            dict(self.mid_widths_effective),
            dict(early_node_widths),
            dict(self.final_node_widths),
        ]
        edge_widths = [
            initial_edge,
            dict(self.mid_widths_effective),
            dict(self.mid_widths_effective),
        ]
        edge_outputs = [
            dict(self.mid_widths_effective),
            dict(self.mid_widths_effective),
            dict(self.final_edge_widths),
        ]
        self.node_updates = nn.ModuleList(
            [
                _ReferenceNodeUpdate(
                    num_species=self.num_elements,
                    radial_basis=self.radial_basis_count,
                    node_in=node_widths[i],
                    edge_in=edge_widths[i],
                    node_out=node_outputs[i],
                    equivariant_norm=self.equivariant_norm,
                    bond_lmax=self.backbone_max_l,
                )
                for i in range(3)
            ]
        )
        self.edge_updates = nn.ModuleList(
            [
                _ReferenceEdgeUpdate(
                    num_species=self.num_elements,
                    radial_basis=self.radial_basis_count,
                    node_in=node_outputs[i],
                    edge_in=edge_widths[i],
                    edge_out=edge_outputs[i],
                    equivariant_norm=self.equivariant_norm,
                    bond_lmax=(
                        self.final_edge_bond_lmax if i == 2 else self.backbone_max_l
                    ),
                )
                for i in range(3)
            ]
        )
        self.node_output_projection = _ReferenceCarrierLinear(
            self.final_node_widths,
            {
                carrier: self.equiv_channels
                for carrier in self.final_node_widths
            },
        )
        self.edge_output_projection = _ReferenceCarrierLinear(
            self.final_edge_widths,
            {
                carrier: self.equiv_channels
                for carrier in self.final_edge_widths
            },
        )
        self.final_edge_interface_widths = expected_padding

    def forward(
        self,
        sample: Dict[str, Any],
        device: torch.device,
        dtype: torch.dtype,
        *,
        edge_scope: set[Tuple[int, int, Tuple[int, int, int]]] | None = None,
        node_invariants_only: bool = False,
        edge_model_parallel: bool = False,
    ) -> Dict[str, Any]:
        species = self._compact_indices(sample, device)
        pos = sample["pos"].to(device=device, dtype=dtype)
        src, dst, vec, dist, edge_shifts = self._edges(
            pos, sample, edge_scope=edge_scope,
        )
        radial = self.radial(dist.to(dtype=self.embedding.weight.dtype))
        # The direct operator and the message graph have distinct boundaries.
        # The direct block is C2-zero at ``cutoff``. A scalable full-Aij MD
        # graph may retain environment messages through a second C2 shell and
        # make them zero at ``cutoff + environment_skin_angstrom``; the
        # Verlet list then carries a separate guard skin outside that shell.
        cutoff_envelope = (
            _quintic_cutoff_envelope(
                dist.to(dtype=self.embedding.weight.dtype),
                self.cutoff,
                transition_fraction=self.cutoff_transition_fraction,
            )
            if self.smooth_cutoff
            else None
        )
        if self.cutoff_mode == "hard":
            message_cutoff_envelope = cutoff_envelope
        elif self.environment_skin_angstrom > 0.0:
            message_cutoff_envelope = _quintic_transition_envelope(
                dist.to(dtype=self.embedding.weight.dtype),
                self.cutoff,
                self.environment_cutoff_angstrom,
            )
        else:
            message_cutoff_envelope = None
        node_cutoff_envelope = (
            message_cutoff_envelope
            if self.node_message_transition_fraction is None
            else _quintic_transition_envelope(
                dist.to(dtype=self.embedding.weight.dtype),
                self.node_message_transition_fraction * self.cutoff,
                self.environment_cutoff_angstrom,
            )
        )
        bond: Dict[int, torch.Tensor] = {}
        for l in range((
            self.backbone_max_l if bool(node_invariants_only)
            else self.final_edge_bond_lmax
        ) + 1):
            harmonic = (
                float(self.bond_component_scales[l])
                * _bond_harmonic_values(
                    l, vec, src, dst, edge_shifts
                )
            ).to(device=device, dtype=self.embedding.weight.dtype)
            bond[l] = harmonic.unsqueeze(-2)

        if (
            getattr(self, "_hp_bond_frame_lmax", None) is not None
            or getattr(self, "_hp_training_frame_lmax", None) is not None
            or getattr(self, "_hp_geometry_frame_lmax", None) is not None
        ) and not torch.compiler.is_compiling():
            from ._bond_frame_tp import with_bond_frames

            bond = with_bond_frames(self, vec, bond, topology=(src, dst, edge_shifts))

        node_scalar = float(self.embedding_scale) * self.embedding(species)
        node: Dict[Carrier, torch.Tensor] = {
            (0, 1): node_scalar.unsqueeze(-1),
        }
        edge_scalar = self.distance_expansion(
            dist.to(dtype=self.embedding.weight.dtype)
        )
        edge: Dict[Carrier, torch.Tensor] = {
            (0, 1): edge_scalar.unsqueeze(-1),
        }
        final_layer = len(self.node_updates) - 1
        for layer_index, (node_update, edge_update) in enumerate(zip(
            self.node_updates, self.edge_updates,
        )):
            if bool(edge_model_parallel):
                node = node_update.forward_edge_sharded(
                    node,
                    edge,
                    bond,
                    radial,
                    src,
                    dst,
                    species,
                    node_cutoff_envelope,
                )
            else:
                node = node_update(
                    node,
                    edge,
                    bond,
                    radial,
                    src,
                    dst,
                    species,
                    node_cutoff_envelope,
                )
            if not (bool(node_invariants_only) and layer_index == final_layer):
                if bool(edge_model_parallel):
                    edge = edge_update.forward_edge_sharded(
                        node,
                        edge,
                        bond,
                        radial,
                        src,
                        dst,
                        species,
                        message_cutoff_envelope,
                    )
                else:
                    edge = edge_update(
                        node,
                        edge,
                        bond,
                        radial,
                        src,
                        dst,
                        species,
                        message_cutoff_envelope,
                    )

        projected_node = self.node_output_projection(node)
        if bool(node_invariants_only):
            return {
                "node_attr": projected_node[(0, 1)].squeeze(-1),
                # The scalar MD path normally consumes only ``node_attr``.
                # Retain the already-computed final O(3) node carriers as a
                # private feature-bank interface for conservative invariant
                # energy readouts.  This does not execute another interaction
                # or the final operator-only edge update.
                "node_equiv_o3_reference": projected_node,
            }
        projected_edge = self.edge_output_projection(edge)
        n_atoms = int(pos.shape[0])
        n_edges = int(src.numel())
        node_equiv: Dict[int, torch.Tensor] = {}
        edge_equiv: Dict[int, torch.Tensor] = {}
        edge_equiv_o3: Dict[Carrier, torch.Tensor] = {}
        for l in range(self.max_geometric_l + 1):
            canonical = (l, 1 if l % 2 == 0 else -1)
            node_equiv[l] = projected_node.get(
                canonical,
                node_scalar.new_zeros(n_atoms, self.equiv_channels, 2 * l + 1),
            )
            edge_equiv[l] = projected_edge.get(
                canonical,
                edge_scalar.new_zeros(n_edges, self.equiv_channels, 2 * l + 1),
            )
            for parity in (-1, 1):
                carrier = (l, parity)
                edge_equiv_o3[carrier] = projected_edge.get(
                    carrier,
                    edge_scalar.new_zeros(
                        n_edges, self.equiv_channels, 2 * l + 1,
                    ),
                )

        edge_equiv_o3_wide: Dict[Carrier, torch.Tensor] = {}
        for l in range(self.max_geometric_l + 1):
            interface_width = self.final_edge_interface_widths[l]
            for parity in (-1, 1):
                carrier = (l, parity)
                physical = edge.get(carrier)
                padded = edge_scalar.new_zeros(
                    n_edges, interface_width, 2 * l + 1,
                )
                if physical is not None:
                    padded[:, : physical.shape[-2]] = physical
                edge_equiv_o3_wide[carrier] = padded

        edge_lookup = _build_edge_lookup_cached(
            sample, src, dst, edge_shifts,
        )
        self_loop_edge_idx, self_loop_present = self._build_self_loop_lookup_cached(
            sample, src, dst, edge_shifts,
            n_atoms=n_atoms, device=device,
        )
        mask = self_loop_present.to(node_scalar.dtype).view(n_atoms, 1, 1)
        node_equiv_from_self_edge: Dict[int, torch.Tensor] = {}
        node_equiv_from_self_edge_o3: Dict[Carrier, torch.Tensor] = {}
        for l, block in edge_equiv.items():
            gathered = (
                block.index_select(0, self_loop_edge_idx)
                if n_edges > 0
                else block.new_zeros(n_atoms, self.equiv_channels, 2 * l + 1)
            )
            node_equiv_from_self_edge[l] = gathered * mask
        for carrier, block in edge_equiv_o3.items():
            l, _p = carrier
            gathered = (
                block.index_select(0, self_loop_edge_idx)
                if n_edges > 0
                else block.new_zeros(n_atoms, self.equiv_channels, 2 * l + 1)
            )
            node_equiv_from_self_edge_o3[carrier] = gathered * mask

        # DeepH predicts onsite blocks from the final self-loop edge state.
        # Feed those same parity-resolved carriers into the full-O(3) onsite
        # route; using a neighbour average here would be a different model.
        node_equiv_for_o3_onsite = dict(node_equiv_from_self_edge_o3)
        node_attr = projected_node[(0, 1)].squeeze(-1)
        edge_attr = self.edge_attr_projection(edge_scalar)
        state_attr = node_attr.new_zeros(self.hidden_dim)
        return {
            "node_attr": node_attr,
            "node_scalar": node_attr,
            # Keep the same final Reference node-carrier bank available on
            # the full Hamiltonian-decoder path as on the invariant-only MD
            # path.  Joint thermodynamic/gauge readouts must consume these
            # already-computed carriers so closing H = Q + mu S does not
            # require a second geometry pass.
            "node_equiv_o3_reference": projected_node,
            "node_equiv": node_equiv,
            "node_equiv_from_self_edge": node_equiv_from_self_edge,
            "node_equiv_from_self_edge_o3": node_equiv_from_self_edge_o3,
            "node_equiv_from_edge_agg_o3": node_equiv_for_o3_onsite,
            "node_equiv_from_neighbor_agg": {},
            "self_loop_edge_idx": self_loop_edge_idx,
            "self_loop_present": self_loop_present,
            "edge_attr": edge_attr,
            "edge_src": src,
            "edge_dst": dst,
            "edge_vec": vec,
            "edge_dist": dist,
            "edge_cutoff_envelope": (
                torch.ones_like(dist)
                if cutoff_envelope is None
                else cutoff_envelope
            ),
            "edge_environment_cutoff_envelope": (
                torch.ones_like(dist)
                if message_cutoff_envelope is None
                else message_cutoff_envelope
            ),
            "edge_shifts": edge_shifts,
            "edge_lookup": edge_lookup,
            "edge_equiv": edge_equiv,
            "edge_equiv_o3": edge_equiv_o3,
            "edge_equiv_o3_wide": edge_equiv_o3_wide,
            # Exact non-uniform final carrier state, before the historical
            # max-width padding/projection interfaces.
            "edge_equiv_o3_reference": edge,
            "ictd_layer_states": [],
            "ictd_fusion_state": node_attr,
            "state_attr": state_attr,
            "state_condition": node_attr.new_zeros(
                ELECTRONIC_STATE_CONDITION_DIM,
            ),
            "pos": pos,
            "compact_species": species,
        }


class _CanonicalOnsiteSelfTpHead(nn.Module):
    """Path-preserving quadratic map for canonical O(3) carriers.

    The compact trunk keeps only ``(l, (-1)^l)``.  Its multiplicity-reduced
    state has one common rank at every ``l``.  Evaluate one canonical ICTC
    tensor product while retaining every CG path until a learned
    multiplicity-only map, rather than allocating the three identically-zero
    opposite-parity sectors used by the full-O(3) implementation.
    """

    def __init__(self, *, max_l: int, channels: int) -> None:
        super().__init__()
        self.max_l = int(max_l)
        self.channels = int(channels)
        self.tp = OrbitalIrrepTensorProduct(
            max_l=self.max_l,
            channels=self.channels,
            normalization="component",
            path_normalization=True,
            output_parity_modes="canonical",
        )
        self.channel_mix = PathParityAwareLinearSO3(
            in_channels_by_carrier={
                (l, 1 if l % 2 == 0 else -1): (
                    int(self.tp.path_counts_by_l.get(l, 0)) * self.channels
                )
                for l in range(self.max_l + 1)
            },
            out_channels=self.channels,
        )
        for weight in self.channel_mix.weights.values():
            nn.init.zeros_(weight)

    def forward(
        self,
        first: Dict[Carrier, torch.Tensor],
        second: Dict[Carrier, torch.Tensor] | None = None,
    ) -> Dict[Carrier, torch.Tensor]:
        first_l = {int(l): block for (l, _parity), block in first.items()}
        second_l = (
            None
            if second is None
            else {int(l): block for (l, _parity), block in second.items()}
        )
        if second_l is None:
            second_l = first_l
        path_blocks = self.tp(
            first_l,
            second_l,
            path_preserving=True,
        )
        carrier_blocks = {
            (int(l), 1 if int(l) % 2 == 0 else -1): block
            for l, block in path_blocks.items()
        }
        return self.channel_mix(carrier_blocks)


class _FullO3RaggedSymmetricProduct(nn.Module):
    """Low-rank O(3) product basis for ragged carrier widths.

    The persistent node state keeps an independent multiplicity ``C_l`` for
    every angular momentum.  The default closed mode keeps both inversion
    parities.  A canonical-only carrier set is also accepted for the compact
    trunk of the late-parity-completion ablation.  Only the contraction
    latent is projected to a common rank; learned maps touch multiplicity
    axes only.
    """

    def __init__(
        self,
        *,
        widths: Dict[Carrier, int],
        num_species: int,
        rank: int,
        correlation: int = 2,
        cubic_rank: int | None = None,
        residual_scale: float = 0.1,
        rms_floor_squared: float = 1.0e-2,
    ) -> None:
        super().__init__()
        self.widths = {
            (int(l), int(p)): int(channels)
            for (l, p), channels in widths.items()
        }
        self.max_l = max(l for l, _p in self.widths)
        self.rank = int(rank)
        if self.rank < 1:
            raise ValueError(f"full-O(3) product rank must be positive, got {rank}")
        self.correlation = int(correlation)
        if self.correlation not in {2, 3}:
            raise ValueError(
                "ragged full-O(3) product supports correlation 2 or 3, "
                f"got {correlation}"
            )
        self.cubic_rank = (
            None
            if self.correlation == 2
            else int(max(1, self.rank // 2) if cubic_rank is None else cubic_rank)
        )
        if self.cubic_rank is not None and self.cubic_rank < 1:
            raise ValueError(
                f"full-O(3) cubic rank must be positive, got {cubic_rank}"
            )
        full_expected = set(
            make_o3_carriers(self.max_l, include_l0_opposite=True)
        )
        canonical_expected = {
            (l, 1 if l % 2 == 0 else -1)
            for l in range(self.max_l + 1)
        }
        actual = set(self.widths)
        if actual == full_expected:
            self.carrier_mode = "full"
            product_type = O3OnsiteSelfTpHead
        elif actual == canonical_expected:
            self.carrier_mode = "canonical"
            product_type = _CanonicalOnsiteSelfTpHead
        else:
            raise ValueError(
                "ragged symmetric product requires either the closed full-O(3) "
                "carrier set or exactly one canonical carrier per l; "
                f"actual={sorted(actual)}"
            )
        rank_widths = {carrier: self.rank for carrier in self.widths}
        # RMS is deliberately inside every product in addition to the
        # recurrent stable-RMS boundary. Polynomial contractions are
        # otherwise very sensitive to carrier magnitude and can park on a
        # flat plateau.
        self.pre_product_rms = _ReferenceCarrierRMSNorm(
            self.widths,
            channel_affine=False,
            eps=float(rms_floor_squared),
        )
        self.reduce = _ReferenceCarrierLinear(
            self.widths, rank_widths, bias_0e=False,
        )
        self.symmetric_contractions = product_type(
            max_l=self.max_l, channels=self.rank,
        )
        # The onsite residual version is zero-initialised by design.  A
        # backbone product must be active from step zero; initialise each
        # path/carrier mix at stable fan-in scale instead.
        active_product_weights = (
            self.symmetric_contractions.channel_mix.weights.values()
        )
        for weight in active_product_weights:
            fan_in = max(int(weight.shape[-1]), 1)
            nn.init.normal_(weight, mean=0.0, std=1.0 / math.sqrt(fan_in))
        self.expand = _ReferenceSpeciesCarrierLinear(
            int(num_species), rank_widths, self.widths,
        )
        # Normalize the update branch rather than the persistent residual
        # state. A carrier opened for the first time by correlation-2 should
        # enter at ``residual_scale`` amplitude instead of being promoted to
        # O(1) by a post-addition RMS.
        self.update_rms = _ReferenceCarrierRMSNorm(
            self.widths,
            channel_affine=False,
            eps=float(rms_floor_squared),
        )
        # A single fixed residual amplitude assumes that every angular
        # momentum and inversion parity needs the same amount of polynomial
        # correction.  They are inequivalent O(3) irreps, so no symmetry
        # requires that tying.  Give every carrier its own scalar intertwiner
        # while retaining the calibrated 0.1 step-zero forward exactly.
        # Four products x ten carriers adds only 40 parameters to the full
        # Fusion trunk and does not touch multiplicity or magnetic axes.
        self.residual_scale = float(residual_scale)
        self.residual_scale_carriers = tuple(sorted(self.widths))
        # Store an exactly representable unit factor, rather than a float32
        # tensor containing 0.1.  Then converting a freshly built module to
        # float64 still evaluates the identical Python-float residual used by
        # the previous fixed-scale implementation at step zero.
        self.residual_scale_factors = nn.Parameter(
            torch.ones(len(self.residual_scale_carriers))
        )

        # Correlation three is a factorised, parameter-controlled cubic
        # branch Q(x, x) x x.  Q is the complete parity-resolved quadratic
        # state above; both Q and x are projected only along multiplicity
        # axes before another ICTC-CG tensor product.  Thus all eight input
        # parity combinations remain present and every output is still a
        # bona-fide (l, p) O(3) carrier.  A half-rank cubic branch costs far
        # less than a dense C_l x C_l' x C_l'' x C_L contraction.
        #
        # Build optional modules after every correlation-2 module, and
        # restore the RNG afterwards.  A correlation-3 model therefore has
        # bit-identical common parameters and step-zero output to a model
        # constructed with the same seed at correlation two.  The cubic TP
        # output mix retains O3OnsiteSelfTpHead's exact zero init: it gets a
        # gradient on the first step and opens the remaining cubic weights
        # from the second step without perturbing the calibrated baseline.
        if self.correlation == 3:
            rng_state = torch.random.get_rng_state()
            private_seed = int.from_bytes(
                hashlib.sha256(
                    rng_state.numpy().tobytes() + b"full-o3-cubic"
                ).digest()[:8],
                byteorder="little",
            ) % (2**63 - 1)
            try:
                torch.manual_seed(private_seed)
                cubic_widths = {
                    carrier: int(self.cubic_rank) for carrier in self.widths
                }
                self.cubic_quadratic_rms = _ReferenceCarrierRMSNorm(
                    rank_widths,
                    channel_affine=False,
                    eps=float(rms_floor_squared),
                )
                self.cubic_input_rms = _ReferenceCarrierRMSNorm(
                    rank_widths,
                    channel_affine=False,
                    eps=float(rms_floor_squared),
                )
                self.cubic_quadratic_reduce = _ReferenceCarrierLinear(
                    rank_widths, cubic_widths, bias_0e=False,
                )
                self.cubic_input_reduce = _ReferenceCarrierLinear(
                    rank_widths, cubic_widths, bias_0e=False,
                )
                self.cubic_contractions = product_type(
                    max_l=self.max_l, channels=int(self.cubic_rank),
                )
                self.cubic_expand = _ReferenceSpeciesCarrierLinear(
                    int(num_species), cubic_widths, self.widths,
                )
                self.cubic_update_rms = _ReferenceCarrierRMSNorm(
                    self.widths,
                    channel_affine=False,
                    eps=float(rms_floor_squared),
                )
                self.cubic_residual_scale_factors = nn.Parameter(
                    torch.ones(len(self.residual_scale_carriers))
                )
            finally:
                torch.random.set_rng_state(rng_state)

    @property
    def residual_scales(self) -> torch.Tensor:
        return self.residual_scale * self.residual_scale_factors

    @property
    def cubic_residual_scales(self) -> torch.Tensor | None:
        if self.correlation != 3:
            return None
        return self.residual_scale * self.cubic_residual_scale_factors

    def forward(
        self,
        blocks: Dict[Carrier, torch.Tensor],
        species: torch.Tensor,
    ) -> Dict[Carrier, torch.Tensor]:
        normalized = self.pre_product_rms(blocks)
        latent = self.reduce(normalized)
        contracted = self.symmetric_contractions(latent)
        update = self.update_rms(self.expand(contracted, species))
        residual_scales = self.residual_scales
        output = {
            carrier: (
                blocks[carrier]
                + residual_scales[index] * update[carrier]
            )
            for index, carrier in enumerate(self.residual_scale_carriers)
        }
        if self.correlation == 3:
            cubic_quadratic = self.cubic_quadratic_reduce(
                self.cubic_quadratic_rms(contracted)
            )
            cubic_input = self.cubic_input_reduce(
                self.cubic_input_rms(latent)
            )
            cubic_contracted = self.cubic_contractions(
                cubic_quadratic, cubic_input,
            )
            cubic_update = self.cubic_update_rms(
                self.cubic_expand(cubic_contracted, species)
            )
            cubic_scales = self.cubic_residual_scales
            assert cubic_scales is not None
            output = {
                carrier: (
                    output[carrier]
                    + cubic_scales[index] * cubic_update[carrier]
                )
                for index, carrier in enumerate(self.residual_scale_carriers)
            }
        return output


class _ReferenceDirectFullO3Refiner(nn.Module):
    """Zero-start full-O(3) correction on the exact DeepH edge carriers.

    This module keeps the exact reference carrier state and learns only an
    additive, parity-closed ICTC-CG correction.  Its final carrier map is
    exactly zero at construction, so enabling the refiner preserves the
    reference forward bit-for-bit while still giving that final map a first
    step gradient.  The inner quadratic/cubic weights open from the second
    optimiser step.

    Only l=0..4 are refined.  This is the same parity-closed angular range as
    :class:`ICTDFullO3FusionBackbone`; the reference l=5 natural-parity slot is
    passed through unchanged for the physical d-d decoder boundary.
    """

    def __init__(
        self,
        *,
        input_widths: Dict[Carrier, int],
        channels_by_l: List[int],
        num_species: int,
        product_rank: int,
        cubic_rank: int,
        rms_floor_squared: float = 1.0e-2,
    ) -> None:
        super().__init__()
        resolved_channels = [int(value) for value in channels_by_l]
        if len(resolved_channels) != 5 or any(
            value < 1 for value in resolved_channels
        ):
            raise ValueError(
                "reference full-O(3) refiner channels_by_l must contain "
                f"five positive widths for l=0..4, got {resolved_channels}"
            )
        self.channels_by_l = tuple(resolved_channels)
        self.refined_carriers = tuple(
            (l, parity) for l in range(5) for parity in (-1, 1)
        )
        missing = set(self.refined_carriers) - set(input_widths)
        if missing:
            raise ValueError(
                "reference full-O(3) refiner requires both parities for "
                f"l=0..4; missing={sorted(missing)}"
            )
        self.input_widths = {
            carrier: int(input_widths[carrier])
            for carrier in self.refined_carriers
        }
        self.refiner_widths = {
            (l, parity): int(self.channels_by_l[l])
            for l, parity in self.refined_carriers
        }
        self.input_reduce = _ReferenceCarrierLinear(
            self.input_widths, self.refiner_widths, bias_0e=False,
        )
        self.product = _FullO3RaggedSymmetricProduct(
            widths=self.refiner_widths,
            num_species=int(num_species),
            rank=int(product_rank),
            correlation=3,
            cubic_rank=int(cubic_rank),
            rms_floor_squared=float(rms_floor_squared),
        )
        self.output_correction = _ReferenceCarrierLinear(
            self.refiner_widths, self.input_widths, bias_0e=False,
        )
        for linear in self.output_correction.linears.values():
            nn.init.zeros_(linear.weight)
            if linear.bias is not None:
                nn.init.zeros_(linear.bias)

    def forward(
        self,
        blocks: Dict[Carrier, torch.Tensor],
        edge_species: torch.Tensor,
    ) -> Dict[Carrier, torch.Tensor]:
        selected = {
            carrier: blocks[carrier] for carrier in self.refined_carriers
        }
        latent = self.input_reduce(selected)
        refined = self.product(latent, edge_species)
        correction = self.output_correction(refined)
        output = dict(blocks)
        for carrier in self.refined_carriers:
            output[carrier] = blocks[carrier] + correction[carrier]
        return output


class ICTDFullO3FusionBackbone(ICTDFusionGeometryBackbone):
    """ICTC Fusion with an exact parity-resolved Hamiltonian boundary.

    The default propagates full-O(3) carriers through every node and edge
    update.  ``canonical_trunk=True`` is a controlled late-completion
    ablation: all node states and the first edge state keep only
    ``(l,(-1)^l)``; the second edge update opens both parities and the final
    wide edge update closes the carrier set, including ``0o``.  Thus the
    physical Hamiltonian boundary remains strict O(3), while the expensive
    symmetric-product trunk avoids doubled parity multiplicities.

    Internal multiplicities are ragged by ``l``; the public head interface
    is projected to uniform ``equiv_channels`` only at the boundary.
    """

    FINAL_EDGE_WIDTHS: Dict[Carrier, int] = {
        (0, -1): 40,
        (0, 1): 50,
        (1, -1): 96,
        (1, 1): 106,
        (2, -1): 88,
        (2, 1): 104,
        (3, -1): 48,
        (3, 1): 64,
        (4, -1): 16,
        (4, 1): 24,
        (5, 1): 8,
    }
    F_EXTENSION_FINAL_EDGE_WIDTHS: Dict[Carrier, int] = {
        **FINAL_EDGE_WIDTHS,
        (5, -1): 8,
        (6, -1): 4,
        (6, 1): 4,
        (7, 1): 2,
    }

    def __init__(
        self,
        *,
        hidden_dim: int,
        num_layers: int,
        radial_basis: int,
        cutoff: float,
        max_atomic_number: int,
        max_geometric_l: int,
        equiv_channels: int | None = None,
        num_interaction: int = 3,
        save_contraction_order: int = 2,
        species_list: List[int] | None = None,
        radial_basis_type: str = "gaussian",
        angular_basis_type: str = "harmonic",
        equivariant_norm: str = "graph",
        backbone_max_l: int | None = 4,
        channels_by_l: List[int] | None = None,
        product_rank: int | None = None,
        cubic_rank: int | None = None,
        canonical_trunk: bool = False,
        final_node_opposite_l1: bool = False,
        final_node_carriers: str | None = None,
        final_edge_multiplicities: List[int] | None = None,
        smooth_cutoff: bool = False,
        cutoff_transition_fraction: float = 0.8,
        environment_skin_angstrom: float = 0.0,
        cutoff_mode: str = "hard",
        **_unused: Any,
    ) -> None:
        nn.Module.__init__(self)
        if int(num_interaction) != 3 or int(num_layers) != 3:
            raise ValueError("full-O(3) Fusion currently requires three blocks")
        if int(save_contraction_order) not in {2, 3}:
            raise ValueError(
                "full-O(3) Fusion implements correlation order 2 or 3; "
                f"got {save_contraction_order}"
            )
        if int(radial_basis) != 128 or str(radial_basis_type) != "gaussian":
            raise ValueError("full-O(3) Fusion requires Gaussian128 radial basis")
        if str(angular_basis_type) != "harmonic":
            raise ValueError("full-O(3) Fusion requires plain component harmonics")
        if int(max_geometric_l) not in {5, 7}:
            raise ValueError(
                "full-O(3) Fusion requires head lmax=5 for s/p/d or the "
                "explicit Fusion-f extension lmax=7 for s/p/d/f"
            )
        self.fusion_f_extension = int(max_geometric_l) == 7
        if backbone_max_l is None:
            backbone_max_l = 4
        if int(backbone_max_l) != 4:
            raise ValueError("full-O(3) Fusion currently requires backbone_max_l=4")
        if not any(
            abs(float(cutoff) - value) <= 1.0e-12
            for value in VALIDATED_LAYOUT_CUTOFFS_ANGSTROM
        ):
            raise ValueError(
                "full-O(3) Fusion layout is validated only for cutoffs "
                f"{VALIDATED_LAYOUT_CUTOFFS_ANGSTROM} A"
            )
        expected_padding = (
            [50, 106, 104, 64, 24, 8, 4, 2]
            if self.fusion_f_extension
            else [50, 106, 104, 64, 24, 8]
        )
        if (
            final_edge_multiplicities is not None
            and [int(v) for v in final_edge_multiplicities] != expected_padding
        ):
            raise ValueError(
                "full-O(3) Fusion requires final edge interface widths "
                f"{expected_padding}, got {final_edge_multiplicities}"
            )

        default_channels = [32, 32, 24, 16, 8]
        resolved_channels = (
            default_channels
            if channels_by_l is None
            else [int(value) for value in channels_by_l]
        )
        if len(resolved_channels) != 5 or any(value < 1 for value in resolved_channels):
            raise ValueError(
                "full-O(3) Fusion channels_by_l must contain five positive "
                f"widths for l=0..4, got {resolved_channels}"
            )
        self.channels_by_l = tuple(resolved_channels)
        self.canonical_trunk = bool(canonical_trunk)
        self.final_node_opposite_l1 = bool(final_node_opposite_l1)
        requested_completion = (
            "" if final_node_carriers is None else str(final_node_carriers)
        )
        if self.final_node_opposite_l1:
            if requested_completion.strip().lower() not in {"", "none", "1e"}:
                raise ValueError(
                    "legacy final_node_opposite_l1 cannot be combined with "
                    f"final_node_carriers={requested_completion!r}"
                )
            requested_completion = "1e"
        self.final_node_carrier_spec = requested_completion.strip().lower()
        if self.final_node_carrier_spec not in {"", "none"} and not self.canonical_trunk:
            raise ValueError(
                "final node carrier completion is a canonical late-completion "
                "ablation; the full-O(3) trunk already propagates 1e"
            )
        self.product_rank = int(
            min(24, max(self.channels_by_l))
            if product_rank is None
            else product_rank
        )
        if self.product_rank < 1:
            raise ValueError(
                f"full-O(3) Fusion product_rank must be positive, got {product_rank}"
            )
        self.save_contraction_order = int(save_contraction_order)
        self.cubic_rank = (
            None
            if self.save_contraction_order == 2
            else int(
                max(1, self.product_rank // 2)
                if cubic_rank is None
                else cubic_rank
            )
        )
        if self.cubic_rank is not None and self.cubic_rank < 1:
            raise ValueError(
                f"full-O(3) Fusion cubic_rank must be positive, got {cubic_rank}"
            )

        self.hidden_dim = int(hidden_dim)
        self.equiv_channels = (
            int(hidden_dim) if equiv_channels is None else int(equiv_channels)
        )
        self.output_scalar_dim = self.equiv_channels
        self.output_equiv_dim = self.equiv_channels
        self.cutoff = float(cutoff)
        self.cutoff_mode = str(cutoff_mode)
        if self.cutoff_mode not in {"hard", "full-aij"}:
            raise ValueError(
                "cutoff_mode must be 'hard' or 'full-aij', "
                f"got {cutoff_mode!r}"
            )
        self.smooth_cutoff = bool(smooth_cutoff)
        self.cutoff_transition_fraction = float(cutoff_transition_fraction)
        if (
            not math.isfinite(self.cutoff_transition_fraction)
            or not 0.0 <= self.cutoff_transition_fraction < 1.0
        ):
            raise ValueError(
                "cutoff_transition_fraction must satisfy 0 <= value < 1, "
                f"got {cutoff_transition_fraction}"
            )
        self.environment_skin_angstrom = float(environment_skin_angstrom)
        if (
            not math.isfinite(self.environment_skin_angstrom)
            or self.environment_skin_angstrom < 0.0
        ):
            raise ValueError(
                "environment_skin_angstrom must be finite and nonnegative, "
                f"got {environment_skin_angstrom}"
            )
        if self.environment_skin_angstrom > 0.0 and (
            self.cutoff_mode != "full-aij" or not self.smooth_cutoff
        ):
            raise ValueError(
                "a positive environment_skin_angstrom requires a smooth "
                "full-aij Fusion environment"
            )
        self.environment_cutoff_angstrom = (
            self.cutoff + self.environment_skin_angstrom
        )
        self.max_atomic_number = int(max_atomic_number)
        self.max_geometric_l = int(max_geometric_l)
        self.backbone_max_l = 4
        self.num_interaction = 3
        self.requested_equivariant_norm = str(equivariant_norm)
        if self.requested_equivariant_norm not in {"per-l", "hybrid", "graph"}:
            raise ValueError(
                "full-O(3) Fusion recurrent norm must be per-l, hybrid, or "
                f"graph, got {equivariant_norm!r}"
            )
        self.equivariant_norm = self.requested_equivariant_norm
        # A newly opened parity carrier is often numerically close to zero.
        # Conventional RMSNorm with eps=1e-5 can amplify float32 noise by
        # 1 / sqrt(eps) at every recurrent stage.  Use a 0.1 RMS floor (10x maximum
        # gain) throughout this new trunk; active O(1) carriers retain the
        # usual RMS normalization, while absent carriers are not promoted to
        # unit amplitude solely because of rounding noise.
        self.rms_floor_squared = 1.0e-2
        self.graph_zero_below_squared = 1.0e-12
        self.angular_basis_type = str(angular_basis_type)
        self.include_self_loops_in_edges = True
        self.enable_neighbor_agg = False

        if species_list:
            species = sorted({int(value) for value in species_list})
        else:
            species = list(range(self.max_atomic_number + 1))
        self.species_list = species if species_list else None
        self.num_elements = len(species)
        max_z = max(species) if species else self.max_atomic_number
        species_map = torch.full((max_z + 1,), -1, dtype=torch.long)
        for index, atomic_number in enumerate(species):
            species_map[int(atomic_number)] = int(index)
        self.register_buffer("species_map", species_map, persistent=True)

        self.embedding = nn.Embedding(self.num_elements, self.channels_by_l[0])
        self.embedding_scale = 1.0 / math.sqrt(float(self.num_elements))
        self.bond_component_scales = tuple(
            math.sqrt(float(math.prod(range(1, 2 * l + 2, 2))))
            for l in range(5)
        )
        self.radial = RadialBasis(
            128, self.cutoff, basis_type="gaussian", gaussian_trainable=False,
        )
        self.distance_expansion = RadialBasis(
            64, 6.0, basis_type="gaussian", gaussian_trainable=False,
        )
        self.edge_attr_projection = nn.Linear(64, self.hidden_dim)

        self.full_trunk_widths: Dict[Carrier, int] = {
            (l, parity): int(self.channels_by_l[l])
            for l in range(5)
            for parity in (-1, 1)
        }
        self.canonical_trunk_widths: Dict[Carrier, int] = {
            (l, 1 if l % 2 == 0 else -1): int(self.channels_by_l[l])
            for l in range(5)
        }
        self.trunk_widths = (
            self.canonical_trunk_widths
            if self.canonical_trunk
            else self.full_trunk_widths
        )
        # A canonical input coupled to canonical bond harmonics opens every
        # required opposite carrier with l>0, but cannot create 0o in a
        # single TP.  Open both parities in edge block 2, then let the final
        # carrier-aware edge block generate 0o and project to physical widths.
        edge_stage_widths: List[Dict[Carrier, int]] = (
            [
                self.canonical_trunk_widths,
                self.full_trunk_widths,
            ]
            if self.canonical_trunk
            else [self.full_trunk_widths, self.full_trunk_widths]
        )
        initial_node = {(0, 1): int(self.channels_by_l[0])}
        initial_edge = {(0, 1): 64}
        self.node_updates = nn.ModuleList(
            [
                _ReferenceNodeUpdate(
                    num_species=self.num_elements,
                    radial_basis=128,
                    node_in=(initial_node if layer_idx == 0 else self.trunk_widths),
                    edge_in=(
                        initial_edge
                        if layer_idx == 0
                        else edge_stage_widths[layer_idx - 1]
                    ),
                    node_out=self.trunk_widths,
                    equivariant_norm=self.equivariant_norm,
                )
                for layer_idx in range(3)
            ]
        )

        def recurrent_norm(widths: Dict[Carrier, int]) -> nn.Module:
            if self.equivariant_norm == "graph":
                return _ReferenceCarrierGraphNorm(
                    widths,
                    zero_below_squared=self.graph_zero_below_squared,
                )
            return _ReferenceCarrierRMSNorm(
                widths,
                channel_affine=self.equivariant_norm == "hybrid",
                eps=self.rms_floor_squared,
            )

        for update in self.node_updates:
            update.norm = recurrent_norm(update.node_out)
        self.node_products = nn.ModuleList(
            [
                _FullO3RaggedSymmetricProduct(
                    widths=self.trunk_widths,
                    num_species=self.num_elements,
                    rank=self.product_rank,
                    correlation=self.save_contraction_order,
                    cubic_rank=self.cubic_rank,
                    rms_floor_squared=self.rms_floor_squared,
                )
                for _ in range(3)
            ]
        )
        self.node_product_norms = nn.ModuleList(
            [
                # Full O(3) introduces an early pseudoscalar (0o) whose
                # variance is legitimately near zero at initialization.
                # DeepH's graph norm was designed for its canonical carrier
                # set; centering and dividing that new 0o slot by a tiny
                # graph-wide standard deviation amplifies float32 reduction
                # noise by orders of magnitude and makes grad/no-grad
                # forwards disagree.  A per-row carrier RMS is invariant,
                # bounded below and is the intended post-product stabilizer.
                _ReferenceCarrierRMSNorm(
                    self.trunk_widths,
                    channel_affine=False,
                    eps=self.rms_floor_squared,
                )
                # Post-addition state normalization is deliberately disabled;
                # product.update_rms normalizes only the residual branch.
                for _ in range(0)
            ]
        )

        self.final_edge_widths = dict(
            self.F_EXTENSION_FINAL_EDGE_WIDTHS
            if self.fusion_f_extension
            else self.FINAL_EDGE_WIDTHS
        )
        self.final_node_widths = dict(self.trunk_widths)
        parsed_completion = _parse_final_node_carrier_spec(
            self.final_node_carrier_spec,
            channels_by_l=self.channels_by_l,
            max_l=self.backbone_max_l,
        )
        missing_carriers = {
            carrier: int(self.channels_by_l[int(carrier[0])])
            for carrier in self.full_trunk_widths
            if carrier not in self.trunk_widths
        }
        completion_inputs = [
            self.trunk_widths,
            self.trunk_widths,
            self.full_trunk_widths,
        ]
        if parsed_completion is None:
            # ``auto`` closes every missing carrier that the actual final
            # node TP can generate from canonical nodes, the parity-complete
            # recurrent edge state and bond harmonics.  This is a late
            # ragged supernet, not a doubled three-block trunk.
            resolved_completion = {
                carrier: width
                for carrier, width in missing_carriers.items()
                if _carrier_reachable_through_reference_tp(
                    carrier, completion_inputs, bond_lmax=4,
                )
            }
        else:
            resolved_completion = dict(parsed_completion)
        duplicate_carriers = sorted(
            set(resolved_completion).intersection(self.trunk_widths)
        )
        if duplicate_carriers:
            raise ValueError(
                "final node completion must contain only carriers missing "
                "from the canonical trunk, got "
                + ",".join(
                    _format_o3_carrier(carrier)
                    for carrier in duplicate_carriers
                )
            )
        unreachable_carriers = sorted(
            carrier
            for carrier in resolved_completion
            if not _carrier_reachable_through_reference_tp(
                carrier, completion_inputs, bond_lmax=4,
            )
        )
        if unreachable_carriers:
            raise ValueError(
                "final node carriers are unreachable in one completion "
                "update: "
                + ",".join(
                    _format_o3_carrier(carrier)
                    for carrier in unreachable_carriers
                )
            )
        self.final_node_completion_widths = resolved_completion
        self.final_node_widths.update(self.final_node_completion_widths)
        required_f_sources = {(2, -1), (3, 1)}
        if (
            self.fusion_f_extension
            and not required_f_sources.issubset(self.final_node_widths)
        ):
            missing_labels = ",".join(
                _format_o3_carrier(carrier)
                for carrier in sorted(
                    required_f_sources - set(self.final_node_widths)
                )
            )
            raise ValueError(
                "canonical Fusion-f requires final-node carrier sources "
                f"2o and 3e before the k<=7 decoder; missing={missing_labels}. "
                "Use ictd_fusion_final_node_carriers='2o,3e' or 'auto'."
            )
        if self.final_node_completion_widths:
            # Generate all requested missing carriers from a genuine
            # neighbourhood aggregation after the compact Fusion product.
            # The expensive symmetric-product trunk remains canonical.
            self.final_node_completion_update: nn.Module | None = (
                _ReferenceNodeUpdate(
                    num_species=self.num_elements,
                    radial_basis=128,
                    node_in=self.trunk_widths,
                    edge_in=self.full_trunk_widths,
                    node_out=self.final_node_completion_widths,
                    equivariant_norm=self.equivariant_norm,
                )
            )
        else:
            self.final_node_completion_update = None
        # Temporary source-level alias for the 1e variant and its
        # tests. New code should use ``final_node_completion_update``.
        self.final_node_opposite_update = self.final_node_completion_update
        self.final_node_opposite_l1 = (1, 1) in self.final_node_completion_widths
        self.edge_updates = nn.ModuleList(
            [
                _ReferenceEdgeUpdate(
                    num_species=self.num_elements,
                    radial_basis=128,
                    node_in=(
                        self.final_node_widths
                        if layer_idx == 2
                        else self.trunk_widths
                    ),
                    edge_in=(
                        initial_edge
                        if layer_idx == 0
                        else edge_stage_widths[layer_idx - 1]
                    ),
                    edge_out=(
                        self.final_edge_widths
                        if layer_idx == 2
                        else edge_stage_widths[layer_idx]
                    ),
                    equivariant_norm=self.equivariant_norm,
                )
                for layer_idx in range(3)
            ]
        )
        for update in self.edge_updates:
            update.norm = recurrent_norm(update.edge_out)

        fusion_input_widths = {
            carrier: 3 * channels
            for carrier, channels in self.trunk_widths.items()
        }
        self.fusion_reduce = _ReferenceCarrierLinear(
            fusion_input_widths, self.trunk_widths, bias_0e=False,
        )
        self.fusion_product = _FullO3RaggedSymmetricProduct(
            widths=self.trunk_widths,
            num_species=self.num_elements,
            rank=self.product_rank,
            correlation=self.save_contraction_order,
            cubic_rank=self.cubic_rank,
            rms_floor_squared=self.rms_floor_squared,
        )
        self.fusion_norm = nn.Identity()
        self.node_output_projection = _ReferenceCarrierLinear(
            self.trunk_widths,
            {carrier: self.equiv_channels for carrier in self.trunk_widths},
        )
        self.edge_output_projection = _ReferenceCarrierLinear(
            self.final_edge_widths,
            {carrier: self.equiv_channels for carrier in self.final_edge_widths},
        )
        self.final_edge_interface_widths = expected_padding

    def forward(
        self,
        sample: Dict[str, Any],
        device: torch.device,
        dtype: torch.dtype,
        *,
        edge_scope: set[Tuple[int, int, Tuple[int, int, int]]] | None = None,
        node_invariants_only: bool = False,
    ) -> Dict[str, Any]:
        species = self._compact_indices(sample, device)
        pos = sample["pos"].to(device=device, dtype=dtype)
        src, dst, vec, dist, edge_shifts = self._edges(
            pos, sample, edge_scope=edge_scope,
        )
        radial = self.radial(dist.to(dtype=self.embedding.weight.dtype))
        if self.cutoff_mode == "hard" and self.smooth_cutoff:
            message_cutoff_envelope = _quintic_cutoff_envelope(
                dist.to(dtype=self.embedding.weight.dtype),
                self.cutoff,
                transition_fraction=self.cutoff_transition_fraction,
            )
        elif (
            self.cutoff_mode == "full-aij"
            and self.environment_skin_angstrom > 0.0
        ):
            message_cutoff_envelope = _quintic_transition_envelope(
                dist.to(dtype=self.embedding.weight.dtype),
                self.cutoff,
                self.environment_cutoff_angstrom,
            )
        else:
            message_cutoff_envelope = None
        bond: Dict[int, torch.Tensor] = {}
        for l in range(5):
            harmonic = (
                float(self.bond_component_scales[l])
                * _bond_harmonic_values(
                    l, vec, src, dst, edge_shifts
                )
            ).to(device=device, dtype=self.embedding.weight.dtype)
            bond[l] = harmonic.unsqueeze(-2)

        if (
            getattr(self, "_hp_bond_frame_lmax", None) is not None
            or getattr(self, "_hp_training_frame_lmax", None) is not None
            or getattr(self, "_hp_geometry_frame_lmax", None) is not None
        ) and not torch.compiler.is_compiling():
            from ._bond_frame_tp import with_bond_frames

            bond = with_bond_frames(self, vec, bond, topology=(src, dst, edge_shifts))

        node_scalar = float(self.embedding_scale) * self.embedding(species)
        node: Dict[Carrier, torch.Tensor] = {(0, 1): node_scalar.unsqueeze(-1)}
        edge_scalar = self.distance_expansion(
            dist.to(dtype=self.embedding.weight.dtype)
        )
        edge: Dict[Carrier, torch.Tensor] = {(0, 1): edge_scalar.unsqueeze(-1)}
        layer_states: List[Dict[Carrier, torch.Tensor]] = []
        for layer_idx, (node_update, product) in enumerate(
            zip(self.node_updates, self.node_products)
        ):
            node = node_update(
                node,
                edge,
                bond,
                radial,
                src,
                dst,
                species,
                message_cutoff_envelope,
            )
            node = product(node, species)
            layer_states.append(node)
            if layer_idx < 2:
                edge = self.edge_updates[layer_idx](
                    node,
                    edge,
                    bond,
                    radial,
                    src,
                    dst,
                    species,
                    message_cutoff_envelope,
                )

        fusion_input = {
            carrier: torch.cat(
                [state[carrier] for state in layer_states], dim=-2,
            )
            for carrier in self.trunk_widths
        }
        fused_node = self.fusion_reduce(fusion_input)
        fused_node = self.fusion_product(fused_node, species)
        if bool(node_invariants_only):
            projected_node = self.node_output_projection(fused_node)
            return {
                "node_attr": projected_node[(0, 1)].squeeze(-1),
            }
        final_node = fused_node
        if self.final_node_completion_update is not None:
            completed_node = self.final_node_completion_update(
                fused_node,
                edge,
                bond,
                radial,
                src,
                dst,
                species,
                message_cutoff_envelope,
            )
            final_node = dict(fused_node)
            final_node.update(completed_node)
        edge = self.edge_updates[2](
            final_node,
            edge,
            bond,
            radial,
            src,
            dst,
            species,
            message_cutoff_envelope,
        )

        projected_node = self.node_output_projection(fused_node)
        projected_edge = self.edge_output_projection(edge)
        n_atoms = int(pos.shape[0])
        n_edges = int(src.numel())
        node_equiv: Dict[int, torch.Tensor] = {}
        edge_equiv: Dict[int, torch.Tensor] = {}
        edge_equiv_o3: Dict[Carrier, torch.Tensor] = {}
        for l in range(self.max_geometric_l + 1):
            canonical = (l, 1 if l % 2 == 0 else -1)
            node_equiv[l] = projected_node.get(
                canonical,
                node_scalar.new_zeros(n_atoms, self.equiv_channels, 2 * l + 1),
            )
            edge_equiv[l] = projected_edge.get(
                canonical,
                edge_scalar.new_zeros(n_edges, self.equiv_channels, 2 * l + 1),
            )
            for parity in (-1, 1):
                carrier = (l, parity)
                edge_equiv_o3[carrier] = projected_edge.get(
                    carrier,
                    edge_scalar.new_zeros(
                        n_edges, self.equiv_channels, 2 * l + 1,
                    ),
                )

        edge_equiv_o3_wide: Dict[Carrier, torch.Tensor] = {}
        for l in range(self.max_geometric_l + 1):
            interface_width = self.final_edge_interface_widths[l]
            for parity in (-1, 1):
                carrier = (l, parity)
                physical = edge.get(carrier)
                padded = edge_scalar.new_zeros(
                    n_edges, interface_width, 2 * l + 1,
                )
                if physical is not None:
                    padded[:, : physical.shape[-2]] = physical
                edge_equiv_o3_wide[carrier] = padded

        edge_lookup = _build_edge_lookup_cached(sample, src, dst, edge_shifts)
        self_loop_edge_idx, self_loop_present = self._build_self_loop_lookup_cached(
            sample, src, dst, edge_shifts, n_atoms=n_atoms, device=device,
        )
        mask = self_loop_present.to(node_scalar.dtype).view(n_atoms, 1, 1)
        node_equiv_from_self_edge: Dict[int, torch.Tensor] = {}
        node_equiv_from_self_edge_o3: Dict[Carrier, torch.Tensor] = {}
        for l, block in edge_equiv.items():
            gathered = (
                block.index_select(0, self_loop_edge_idx)
                if n_edges > 0
                else block.new_zeros(n_atoms, self.equiv_channels, 2 * l + 1)
            )
            node_equiv_from_self_edge[l] = gathered * mask
        for carrier, block in edge_equiv_o3.items():
            l, _p = carrier
            gathered = (
                block.index_select(0, self_loop_edge_idx)
                if n_edges > 0
                else block.new_zeros(n_atoms, self.equiv_channels, 2 * l + 1)
            )
            node_equiv_from_self_edge_o3[carrier] = gathered * mask

        node_attr = projected_node[(0, 1)].squeeze(-1)
        edge_attr = self.edge_attr_projection(edge_scalar)
        state_attr = node_attr.new_zeros(self.hidden_dim)
        return {
            "node_attr": node_attr,
            "node_scalar": node_attr,
            "node_equiv": node_equiv,
            "node_equiv_from_self_edge": node_equiv_from_self_edge,
            "node_equiv_from_self_edge_o3": node_equiv_from_self_edge_o3,
            "node_equiv_from_edge_agg_o3": dict(node_equiv_from_self_edge_o3),
            "node_equiv_from_neighbor_agg": {},
            "self_loop_edge_idx": self_loop_edge_idx,
            "self_loop_present": self_loop_present,
            "edge_attr": edge_attr,
            "edge_src": src,
            "edge_dst": dst,
            "edge_vec": vec,
            "edge_dist": dist,
            "edge_environment_cutoff_envelope": (
                torch.ones_like(dist)
                if message_cutoff_envelope is None
                else message_cutoff_envelope
            ),
            "edge_shifts": edge_shifts,
            "edge_lookup": edge_lookup,
            "edge_equiv": edge_equiv,
            "edge_equiv_o3": edge_equiv_o3,
            "edge_equiv_o3_wide": edge_equiv_o3_wide,
            "edge_equiv_o3_reference": edge,
            "ictd_layer_states": [],
            "ictd_fusion_state": node_attr,
            "state_attr": state_attr,
            "state_condition": node_attr.new_zeros(
                ELECTRONIC_STATE_CONDITION_DIM,
            ),
            "pos": pos,
            "compact_species": species,
        }


class CGOnlyEquivProjection(nn.Module):
    """DeepH-E3-style head projection: shared-per-output-l channel mixing
    with **optional per-species-pair specialisation**.

    Replaces the ``BankedScalarHead + BankedLinear path_equiv_mix`` combo
    (which has both a ``amp * Y_k(bond)`` scalar-amplitude pathway and a
    per-path equivariant correction) with a single per-output-l Linear
    that's shared across every CG path producing that l. Mirrors
    DeepH-E3's ``lin_edge`` followed by Wigner-3j decoding —
    ``matrix_basis`` plays the role of the (SOC-aware) Wigner-3j.

    Species-pair specialisation
    ---------------------------
    We allow separate heads per ``(Z_row, Z_col)`` atom-pair type by storing
    ``W`` with a leading
    ``(num_species, num_species)`` index and gathering the right
    ``(species_row, species_col)`` slice at runtime. For Bi2Te3 with two
    species (Te, Bi) this multiplies the per-l head weight count by 4
    but lets the network express ``Bi-Bi``, ``Bi-Te``, ``Te-Bi`` and
    ``Te-Te`` couplings with independent parameters.

    Optional shell-pair specialisation
    ----------------------------------
    DeepH-E3 and MACE-H allocate distinct output-irrep copies for the radial
    shell targets.  With ``shell_specialized=True`` this projection mirrors
    that behaviour using a leading ``(n_row, n_col)`` bank.  Shell/species
    labels only select a channel weight; they never index or mix the
    ``2k+1`` representation axis, so double-cover O(3) equivariance is
    unchanged.

    Onsite species compaction
    -------------------------
    ``diagonal_species_only=True`` stores one species axis instead of a
    Cartesian species-pair bank.  This mode is exact for onsite blocks:
    both basis blocks belong to the same atom, so cross-species onsite
    entries cannot occur.  The offsite projection keeps the full ordered
    species-pair bank.

    Backward compatible: with ``num_species=1`` the gather collapses
    back to the single shared weight.

    Equivariance preservation
    -------------------------
    For each k, ``W[s_row, s_col, :, :]`` has shape
    ``(n_paths_with_l=k, channels)`` and acts only on the channel dim
    of ``pair_equiv[k]`` (shape ``(N, channels, 2k+1)``). The ``2k+1``
    index is the SO(3) representation index and is untouched. Species
    gather is a discrete index lookup, not a continuous transformation —
    it commutes with SO(3) trivially.

    No bias (parity / equivariance preserved trivially without bias on
    irreps of l ≥ 1; for l=0 bias would break gauge but we omit it for
    uniformity).
    """

    def __init__(
        self,
        paths_by_l: Dict[int, List[int]],
        channels: int,
        path_idx_in_l: Dict[int, int],
        channels_by_l: Dict[int, int] | None = None,
        num_species: int = 1,
        shell_specialized: bool = False,
        max_n: int = 8,
        diagonal_species_only: bool = False,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.channels_by_l = {
            int(k): int(
                self.channels
                if channels_by_l is None
                else channels_by_l.get(int(k), self.channels)
            )
            for k in paths_by_l
        }
        self.num_species = max(1, int(num_species))
        self.shell_specialized = bool(shell_specialized)
        self.max_n = max(1, int(max_n))
        self.diagonal_species_only = bool(diagonal_species_only)
        self.paths_by_l: Dict[int, List[int]] = {
            int(k): list(v) for k, v in paths_by_l.items()
        }
        self.path_idx_in_l: Dict[int, int] = {
            int(k): int(v) for k, v in path_idx_in_l.items()
        }
        # Path coefficients are complex: ``coeff = W_re + i * W_im``.
        # ICTC goes through the (j, m_j) carrier basis, so the
        # matrix-basis SVD null space is 1-complex-dim (= 2 real-dim,
        # spanned by ``{basis, i * basis}``). Real-only coefficients
        # would cover only the ``basis`` half of that subspace and SOC
        # data ends up systematically driving residual into the ``i *
        # basis`` half, parking specific (j_R, j_C, k) paths in a
        # gradient-orthogonal local minimum. Storing the imaginary
        # part as a separate real Parameter avoids the optimizer /
        # AdamW / CUDA Graph fragility of native complex Parameters.
        #
        # Historical shape per path: ``(num_species, num_species,
        # n_paths_l, channels)``. Shell-specialized shape prepends
        # ``(max_n, max_n)``. With the option disabled the tensor shape is
        # bit-for-bit checkpoint compatible with the legacy head.
        self.weights = nn.ParameterDict()      # Re(W)
        self.weights_im = nn.ParameterDict()   # Im(W)
        for k, paths in self.paths_by_l.items():
            n = len(paths)
            channels_k = self.channels_by_l[int(k)]
            bound = 1.0 / math.sqrt(max(1, channels_k))
            if self.shell_specialized:
                if self.diagonal_species_only:
                    shape = (
                        self.max_n,
                        self.max_n,
                        self.num_species,
                        n,
                        channels_k,
                    )
                else:
                    shape = (
                        self.max_n,
                        self.max_n,
                        self.num_species,
                        self.num_species,
                        n,
                        channels_k,
                    )
            else:
                shape = (
                    (self.num_species, n, channels_k)
                    if self.diagonal_species_only
                    else (self.num_species, self.num_species, n, channels_k)
                )
            w_re = nn.Parameter(torch.empty(*shape))
            w_im = nn.Parameter(torch.empty(*shape))
            nn.init.uniform_(w_re, -bound, bound)
            nn.init.uniform_(w_im, -bound, bound)
            self.weights[str(int(k))] = w_re
            self.weights_im[str(int(k))] = w_im

    def project_batch(
        self,
        k: int,
        equiv: torch.Tensor,
        species_row: torch.Tensor | None = None,
        species_col: torch.Tensor | None = None,
        shell_row: torch.Tensor | None = None,
        shell_col: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project all paths with output l = k from a batch of equivariant
        features.

        Parameters
        ----------
        k : int
            Output angular momentum (and the corresponding key into
            ``pair_equiv`` / ``node_equiv``).
        equiv : (B, channels, 2k+1) tensor
        species_row, species_col : (B,) long tensors or ``None``
            Per-batch compact species indices. When ``None`` (or
            ``num_species == 1``), uses the ``[0, 0]`` weight slot.

        Returns
        -------
        (B, n_paths_with_l=k, 2k+1) **complex** tensor — coefficients for
        every path with output l = k. The complex result is required to
        span the full equivariant subspace of the matrix basis (see
        class docstring on real-vs-complex coefficients).
        """
        w_re = self.weights[str(int(k))]
        w_im = self.weights_im[str(int(k))]
        w = torch.complex(w_re, w_im)
        # einsum requires matching dtypes — cast the real equivariant
        # feature to the same complex dtype (zero-fills the imag part).
        equiv_c = equiv.to(w.dtype)
        if self.shell_specialized:
            if shell_row is None or shell_col is None:
                raise ValueError("shell-specialized projection requires shell indices")
            sr = torch.zeros_like(shell_row) if species_row is None else species_row
            if self.diagonal_species_only:
                # Onsite row/column blocks belong to the same atom, hence
                # species_row == species_col by construction. Cross-species
                # onsite weights are unreachable and are not stored.
                w_batch = w[shell_row, shell_col, sr]
                return torch.einsum("bkc,bcq->bkq", w_batch, equiv_c)
            sc = torch.zeros_like(shell_col) if species_col is None else species_col
            w_batch = w[shell_row, shell_col, sr, sc]
            return torch.einsum("bkc,bcq->bkq", w_batch, equiv_c)
        if self.diagonal_species_only:
            if species_row is None or self.num_species == 1:
                w_shared = w[0]
                return torch.einsum("kc,bcq->bkq", w_shared, equiv_c)
            w_batch = w[species_row]
            return torch.einsum("bkc,bcq->bkq", w_batch, equiv_c)
        if species_row is None or species_col is None or self.num_species == 1:
            w_shared = w[0, 0]  # (n_paths, channels) complex
            return torch.einsum("kc,bcq->bkq", w_shared, equiv_c)
        w_batch = w[species_row, species_col]  # (B, n_paths, channels) complex
        return torch.einsum("bkc,bcq->bkq", w_batch, equiv_c)

    def get_path_weight(
        self,
        global_path_idx: int,
        k: int,
        species_row: int | torch.Tensor | None = None,
        species_col: int | torch.Tensor | None = None,
        shell_row: int | torch.Tensor | None = None,
        shell_col: int | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the ``(channels,)`` **complex** projection vector for a
        single CG path — used by the slow per-pair fallback in
        ``_predict_coupled_block``."""
        local = self.path_idx_in_l[int(global_path_idx)]
        w_re = self.weights[str(int(k))]
        w_im = self.weights_im[str(int(k))]
        if self.shell_specialized:
            if shell_row is None or shell_col is None:
                raise ValueError("shell-specialized projection requires shell indices")
            sr = 0 if species_row is None else int(species_row)
            if self.diagonal_species_only:
                return torch.complex(
                    w_re[int(shell_row), int(shell_col), sr, local],
                    w_im[int(shell_row), int(shell_col), sr, local],
                )
            sc = 0 if species_col is None else int(species_col)
            return torch.complex(
                w_re[int(shell_row), int(shell_col), sr, sc, local],
                w_im[int(shell_row), int(shell_col), sr, sc, local],
            )
        if self.diagonal_species_only:
            sr = 0 if species_row is None else int(species_row)
            return torch.complex(w_re[sr, local], w_im[sr, local])
        if (
            species_row is None or species_col is None or self.num_species == 1
        ):
            return torch.complex(w_re[0, 0, local], w_im[0, 0, local])
        return torch.complex(
            w_re[int(species_row), int(species_col), local],
            w_im[int(species_row), int(species_col), local],
        )


class OnsiteSelfTpHead(nn.Module):
    """MACE-H-style node × node self-TP for the onsite head.

    The cg-only onsite branch currently feeds ``node_equiv[atom_r]``
    (real equivariant features, shape ``(B, C, 2k+1)``) directly into
    a per-l Linear projection (``CGOnlyEquivProjection``). That makes
    the head **linear** in node features — given a node embedding
    ``h``, the predicted onsite coefficient at l=k is ``W_onsite[k] @
    h[k]``.

    MACE-H's ``SelfEquiConv`` (macehmodules.py:199-263) instead does
    ``h × h`` via a uvw-weighted TP, giving a **quadratic** map
    ``coeff = W @ (h ⊗ h)``. This is the head-side analog of MACE's
    multi-body backbone contractions and is what lets MACE-H learn
    onsite blocks of large magnitude, which a linear head cannot fit.

    This module wraps an :class:`OrbitalIrrepTensorProduct` (channel-
    preserving uuu with per-path log-scale) followed by a per-l linear
    channel mix. The mix is **zero-initialised** so that turning the
    feature on (``head_onsite_self_tp=True``) leaves the model output
    *identical* at step 0 — gradient flows immediately into the mix
    weights, but no checkpoint compatibility break vs. the same model
    trained without self-TP.

    Output layout matches ``features["node_equiv"]``: a Dict[int,
    Tensor] keyed by output l in ``[0, max_l]`` with shape ``(N, C,
    2l+1)``. The cg-only onsite branch adds this dict's per-k entry
    to ``env_selected`` before the W_onsite einsum.

    CUDA Graph compatibility: ``OrbitalIrrepTensorProduct`` is already
    used by ``ICTDFusionGeometryBackbone`` under cuda-graph capture
    (every fixed-shape einsum), and ``nn.Linear`` is graph-safe.
    """

    def __init__(self, *, max_l: int, channels: int):
        super().__init__()
        self.max_l = int(max_l)
        self.channels = int(channels)
        self.tp = OrbitalIrrepTensorProduct(
            max_l=self.max_l,
            channels=self.channels,
            normalization="component",
            path_normalization=True,
        )
        # Per-l linear channel mix. bias=False keeps equivariance for
        # l>=1; for l=0 a scalar bias would be equivariance-safe but
        # we drop it for uniformity (and because the cg-only head's
        # complex coefficient absorbs any constant shift via
        # shift_scale).
        self.channel_mix = nn.ModuleDict(
            {
                str(l): nn.Linear(self.channels, self.channels, bias=False)
                for l in range(self.max_l + 1)
            }
        )
        # Zero-init so the self-TP starts as a no-op (matches no-self-tp
        # baseline at step 0). Gradients still flow because the TP
        # output is non-zero and the input multiplier (W) is the
        # learnable channel_mix.weight.
        for m in self.channel_mix.values():
            nn.init.zeros_(m.weight)

    def forward(
        self,
        node_equiv: Dict[int, torch.Tensor],
    ) -> Dict[int, torch.Tensor]:
        tp_out = self.tp(node_equiv, node_equiv)
        result: Dict[int, torch.Tensor] = {}
        for l in range(self.max_l + 1):
            x = tp_out.get(l)
            if x is None:
                continue
            # x shape: (..., C, 2l+1). nn.Linear operates on last dim;
            # transpose so C ends up last, mix, transpose back.
            mixed = self.channel_mix[str(l)](x.transpose(-2, -1)).transpose(-2, -1)
            result[l] = mixed
        return result


class O3OnsiteSelfTpHead(nn.Module):
    """Parity-resolved bilinear feature map for full O(3).

    ``OrbitalIrrepTensorProduct(output_parity_modes='both')`` knows the CG
    algebra for canonical ``(l,(-1)^l)`` inputs.  A full-O(3) node state has
    a second multiplicity ``(l,-(-1)^l)``.  We therefore evaluate the four
    parity-sector products ``cc``, ``co``, ``oc`` and ``oo``.  Cross-sector
    products flip the parity label of the canonical TP result; equal-sector
    products retain it.  The exact TP paths remain separate until a learned
    per-output-carrier channel map, so no distinct parity or multiplicity is
    silently pooled.

    With one argument it is a self product; the optional second argument
    enables a genuine bilinear product between two full-O(3) states.  The
    output mix is zero-initialised, preserving the no-TP forward at step zero
    while immediately receiving gradients.  All learned maps act only on
    channel/path axes.  Consequently each returned ``(l,p)`` block transforms
    as that O(3) irrep, including the pseudoscalar ``(0,-1)``.
    """

    _SECTORS: Tuple[Tuple[bool, bool, int], ...] = (
        (False, False, 1),
        (False, True, -1),
        (True, False, -1),
        (True, True, 1),
    )

    def __init__(
        self,
        *,
        max_l: int,
        channels: int,
        batch_parity_sectors: bool = True,
    ):
        super().__init__()
        self.max_l = int(max_l)
        self.channels = int(channels)
        # The four parity sectors are independent batch members of the same
        # ICTC tensor product.  Evaluating them in one batched call preserves
        # every path and output ordering while replacing four launches per CG
        # path with one larger launch.  Keep the legacy route available for
        # strict forward/backward equivalence audits; this flag is
        # non-persistent and does not change checkpoint structure.
        self.batch_parity_sectors = bool(batch_parity_sectors)
        self.carriers: List[Carrier] = make_o3_carriers(
            self.max_l, include_l0_opposite=True,
        )
        self.tp = OrbitalIrrepTensorProduct(
            max_l=self.max_l,
            channels=self.channels,
            normalization="component",
            path_normalization=True,
            output_parity_modes="both",
        )

        # Each sector contributes its path-preserved channels to the actual
        # output parity.  Count those columns up front for a static module
        # layout (also required by CUDA Graph capture).
        in_channels_by_carrier: Dict[Carrier, int] = {
            carrier: 0 for carrier in self.carriers
        }
        for _first_opp, _second_opp, parity_factor in self._SECTORS:
            for (l_out, raw_parity), n_paths in self.tp.path_counts_by_l_parity.items():
                out_carrier = (int(l_out), int(raw_parity) * int(parity_factor))
                in_channels_by_carrier[out_carrier] += int(n_paths) * self.channels
        self.channel_mix = PathParityAwareLinearSO3(
            in_channels_by_carrier=in_channels_by_carrier,
            out_channels=self.channels,
        )
        for weight in self.channel_mix.weights.values():
            nn.init.zeros_(weight)

    def _sector_input(
        self,
        node_o3: Dict[Carrier, torch.Tensor],
        *,
        opposite: bool,
        sample: torch.Tensor,
    ) -> Dict[int, torch.Tensor]:
        blocks: Dict[int, torch.Tensor] = {}
        for l in range(self.max_l + 1):
            canonical_p = 1 if l % 2 == 0 else -1
            parity = -canonical_p if opposite else canonical_p
            block = node_o3.get((int(l), int(parity)))
            if block is None:
                block = _reference_zero_carrier_rows(
                    sample, self.channels, 2 * int(l) + 1,
                )
            blocks[int(l)] = block
        return blocks

    def _forward_legacy(
        self,
        node_o3: Dict[Carrier, torch.Tensor],
        second_o3: Dict[Carrier, torch.Tensor] | None = None,
    ) -> Dict[Carrier, torch.Tensor]:
        sample = next(iter(node_o3.values()), None)
        if second_o3 is None:
            second_o3 = node_o3
        if sample is None:
            sample = next(iter(second_o3.values()), None)
        if sample is None:
            return {}
        first_canonical = self._sector_input(
            node_o3, opposite=False, sample=sample,
        )
        first_opposite = self._sector_input(
            node_o3, opposite=True, sample=sample,
        )
        second_canonical = self._sector_input(
            second_o3, opposite=False, sample=sample,
        )
        second_opposite = self._sector_input(
            second_o3, opposite=True, sample=sample,
        )
        contributions: Dict[Carrier, List[torch.Tensor]] = {
            carrier: [] for carrier in self.carriers
        }
        for first_opp, second_opp, parity_factor in self._SECTORS:
            first = first_opposite if first_opp else first_canonical
            second = second_opposite if second_opp else second_canonical
            sector_out = self.tp(first, second, path_preserving=True)
            for (l_out, raw_parity), value in sector_out.items():
                out_carrier = (
                    int(l_out), int(raw_parity) * int(parity_factor),
                )
                contributions[out_carrier].append(value)

        concatenated: Dict[Carrier, torch.Tensor] = {}
        for carrier, parts in contributions.items():
            if parts:
                concatenated[carrier] = torch.cat(parts, dim=-2)
        return self.channel_mix(concatenated)

    def _forward_batched_sectors(
        self,
        node_o3: Dict[Carrier, torch.Tensor],
        second_o3: Dict[Carrier, torch.Tensor] | None = None,
    ) -> Dict[Carrier, torch.Tensor]:
        sample = next(iter(node_o3.values()), None)
        if second_o3 is None:
            second_o3 = node_o3
        if sample is None:
            sample = next(iter(second_o3.values()), None)
        if sample is None:
            return {}

        first_canonical = self._sector_input(
            node_o3, opposite=False, sample=sample,
        )
        first_opposite = self._sector_input(
            node_o3, opposite=True, sample=sample,
        )
        second_canonical = self._sector_input(
            second_o3, opposite=False, sample=sample,
        )
        second_opposite = self._sector_input(
            second_o3, opposite=True, sample=sample,
        )

        # Insert the sector axis immediately before (channels, magnetic).
        # OrbitalIrrepTensorProduct treats every leading axis as a batch axis,
        # so each CG path now launches once for all cc/co/oc/oo sectors.
        first_by_sector = {
            l: torch.stack(
                (
                    first_canonical[l],
                    first_canonical[l],
                    first_opposite[l],
                    first_opposite[l],
                ),
                dim=-3,
            )
            for l in range(self.max_l + 1)
        }
        second_by_sector = {
            l: torch.stack(
                (
                    second_canonical[l],
                    second_opposite[l],
                    second_canonical[l],
                    second_opposite[l],
                ),
                dim=-3,
            )
            for l in range(self.max_l + 1)
        }
        sector_out = self.tp(
            first_by_sector,
            second_by_sector,
            path_preserving=True,
        )

        # Reproduce the legacy concatenation order exactly: sector order is
        # cc, co, oc, oo and path order inside each raw-parity bucket remains
        # OrbitalIrrepTensorProduct's registered order.
        contributions: Dict[Carrier, List[torch.Tensor]] = {
            carrier: [] for carrier in self.carriers
        }
        for sector_idx, (
            _first_opp,
            _second_opp,
            parity_factor,
        ) in enumerate(self._SECTORS):
            for (l_out, raw_parity), value in sector_out.items():
                out_carrier = (
                    int(l_out), int(raw_parity) * int(parity_factor),
                )
                contributions[out_carrier].append(
                    value.select(dim=-3, index=sector_idx)
                )

        concatenated: Dict[Carrier, torch.Tensor] = {}
        for carrier, parts in contributions.items():
            if parts:
                concatenated[carrier] = torch.cat(parts, dim=-2)
        return self.channel_mix(concatenated)

    def forward(
        self,
        node_o3: Dict[Carrier, torch.Tensor],
        second_o3: Dict[Carrier, torch.Tensor] | None = None,
    ) -> Dict[Carrier, torch.Tensor]:
        if self.batch_parity_sectors:
            return self._forward_batched_sectors(node_o3, second_o3)
        return self._forward_legacy(node_o3, second_o3)


class BankedLinear(nn.Module):
    """Banked nn.Linear over N keys.

    Replaces ``nn.ModuleDict({key: nn.Linear(in_dim, out_dim)})`` with a
    single ``nn.Parameter`` of shape ``(n_keys, out_dim, in_dim)`` (and
    optional bias of shape ``(n_keys, out_dim)``). Per-call gather is one
    ``index_select`` instead of a stack-of-views, which removes the per-key
    SelectBackward edges that show up as a hot spot when the model has many
    keys (thousands of small select_backward ops in the autograd graph
    with SOC).
    """

    def __init__(
        self,
        n_keys: int,
        in_dim: int,
        out_dim: int,
        bias: bool = True,
        zero_init: bool = False,
    ) -> None:
        super().__init__()
        self.n_keys = int(n_keys)
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.weight = nn.Parameter(torch.empty(self.n_keys, self.out_dim, self.in_dim))
        if bias:
            self.bias = nn.Parameter(torch.zeros(self.n_keys, self.out_dim))
        else:
            self.register_parameter("bias", None)
        if zero_init:
            nn.init.zeros_(self.weight)
            if bias:
                nn.init.zeros_(self.bias)
        else:
            # Match nn.Linear's default init: kaiming_uniform_(a=sqrt(5)) on
            # weight, uniform with bound 1/sqrt(fan_in) on bias.
            bound = 1.0 / math.sqrt(max(1, self.in_dim))
            nn.init.uniform_(self.weight, -bound, bound)
            if bias:
                nn.init.uniform_(self.bias, -bound, bound)

    def forward_single(self, key_idx: int, x: torch.Tensor) -> torch.Tensor:
        """Slow per-key forward (equivalent to nn.Linear). Used by the
        per-pair fallback in mixed onsite/offsite groups."""
        w = self.weight[int(key_idx)]
        b = self.bias[int(key_idx)] if self.bias is not None else None
        return F.linear(x, w, b)


class _IdentityBackwardAffine(torch.autograd.Function):
    """Fused fixed affine whose derivative with respect to values is one.

    ``scale`` and ``shift`` are target-statistics buffers, not learned
    variables.  A custom backward implements the MACE-H detach convention
    without materialising ``value * (scale - 1)``, then two additional large
    additions.  This matters for the wide direct atomic-edge carrier.
    """

    @staticmethod
    def forward(
        ctx: Any,
        value: torch.Tensor,
        scale: torch.Tensor,
        shift: torch.Tensor,
    ) -> torch.Tensor:
        del ctx
        return torch.addcmul(shift, value, scale)

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor,
    ) -> Tuple[torch.Tensor, None, None]:
        del ctx
        return grad_output, None, None


class CGOnlyPerLShiftScale(nn.Module):
    """O(3)-safe output-multiplicity shift+scale, applied at
    the irrep-coefficient level inside the cg-only head.

    Why this lives at the coefficient level (not the matrix block level)
    --------------------------------------------------------------------
    ICTC's cg-only head produces, for each output l=k, a coefficient tensor
    ``coeff_all`` of shape ``(B, 2k+1, n_keys)`` where the ``2k+1`` axis is
    the SO(3) irrep m-index and ``n_keys`` is the number of CG paths
    contributing to that output l. These coefficients are then linearly
    combined with a *fixed* matrix basis (Wigner-3j-like) to produce the
    matrix block. By scaling at the coefficient level — and applying the
    SAME scalar across all 2k+1 m-components for a given path — we preserve
    SO(3) equivariance exactly: a rotation of the input rotates each irrep
    by D^k(R), and uniformly scaling each irrep commutes with D^k(R).

    A naive per-matrix-element shift would NOT be equivariant for non-square
    offsite blocks (the matrix elements transform as a tensor product under
    rotation, not as scalars). That's why we host shift_scale here instead
    of after the matrix decoding.

    Granularity
    -----------
    The legacy mode pools all CG paths in a ``(onsite, l_row, l_col, k,
    shell_pair, species_pair)`` bucket.  With ``per_path=True`` every exact
    CG path/output multiplicity gets an independent scalar scale, matching
    target-specific DeepH/MACE-H output copies.  In either mode the same
    scale is broadcast over all ``2k+1`` representation components, so it
    commutes with O(3).  A complex shift is allowed only for an even-parity
    ``k == 0`` carrier.  Under full O(3), ``k == 0`` with
    ``(-1)^(l_row+l_col) == -1`` is a pseudoscalar; a constant shift of that
    carrier would violate inversion covariance just as shifting ``k > 0``
    violates rotation covariance.

    Both ``scale`` and ``shift`` are fixed buffers, not learned. They are
    seeded once from a warm-up forward pass over the training set (the model
    method ``register_and_init_shift_scale`` orchestrates this) and never
    update during training.

    MACE-H detach trick
    -------------------
    Forward computes ``new = coeff * scale + shift`` so the magnitude
    matches the target distribution. Backward gradient on ``coeff`` is ``1``
    (not ``scale``), implemented via:

        scaled_correction = (coeff * (scale - 1)).detach()
        new = coeff + scaled_correction + shift

    Without this, a large ``scale`` (e.g. on eV-magnitude onsite blocks)
    would shrink the upstream head-weight gradients by the same factor and
    starve those blocks of training signal.
    """

    def __init__(
        self,
        num_species: int,
        max_n: int = 8,
        coarse_n: bool = False,
        per_path: bool = False,
    ) -> None:
        super().__init__()
        self.num_species = max(1, int(num_species))
        # ``max_n`` controls the size of the (n_row, n_col) index dimension
        # of each scale/shift buffer. n is the shell index within an atom
        # (sequential across all shells, e.g., for Bi2Te3 Te/Bi: 7 shells
        # so max n=6, use max_n=8 for safety).
        # ``coarse_n``: when True, drop the (n_r, n_c) dimensions in
        # shift_scale buffers — calibrate per (onsite, l_r, l_c, k,
        # species_pair) only. Trades fine-grained per-shell calibration
        # for a smaller buffer. Stats are pooled via
        # weighted mean over (n_r, n_c) entries.
        self.max_n = max(1, int(max_n))
        self.coarse_n = bool(coarse_n)
        self.per_path = bool(per_path)
        # Paths are enumerated later in HamiltonianMPNN.__init__.  Buffers
        # themselves are lazy, so configuring this after enumeration keeps
        # the legacy construction/state-dict order intact.
        self.num_paths = 0
        self.path_signature: Tuple[str, ...] = ()
        # Optional physical output bucket for every global path.  The model
        # supplies ``(l_row, l_col, k)`` so each shift/scale buffer can store
        # only paths that can occur in that bucket.  Standalone construction
        # may omit this metadata and retain a full path axis.
        self._path_buckets: Tuple[Tuple[int, int, int], ...] | None = None
        self._bucket_path_index_cache: Dict[
            Tuple[int, int, int], Tuple[int, ...]
        ] = {}
        self._bucket_global_to_local_device_cache: Dict[
            Tuple[int, int, int, str], torch.Tensor
        ] = {}
        # Effective buffer dimension on the (n_r, n_c) axes. When coarse,
        # buffer collapses to (1, 1, num_species, num_species) and all
        # n_r/n_c lookups index slot [0, 0].
        self._effective_max_n = 1 if self.coarse_n else self.max_n
        # Tracks which ``(onsite_bool, l_row, l_col, k)`` buckets have
        # buffers allocated. Legacy buffers have shape ``(N,N,S,S)``;
        # per-path buffers append a bucket-local path axis ``P_bucket``.
        # Per-(l_row, l_col, n_row, n_col) granularity lets each
        # (orbital_l_pair, shell_pair) combination have its own baseline.
        # Needed for onsite blocks whose shell combinations have targets
        # of very different size.
        self._buckets: List[Tuple[bool, int, int, int]] = []

    def configure_paths(
        self,
        path_keys: List[str] | Tuple[str, ...],
        path_buckets: (
            List[Tuple[int, int, int]]
            | Tuple[Tuple[int, int, int], ...]
            | None
        ) = None,
    ) -> None:
        """Freeze the global CG-path axis before any bucket is allocated."""
        keys = tuple(str(k) for k in path_keys)
        if self._buckets:
            raise RuntimeError("cannot reconfigure shift_scale paths after buffer allocation")
        if len(set(keys)) != len(keys):
            raise ValueError("CG path keys must be globally unique")
        if path_buckets is not None and len(path_buckets) != len(keys):
            raise ValueError("path_buckets must have one (l_row, l_col, k) entry per path")
        self.path_signature = keys
        self.num_paths = len(keys)
        self._path_buckets = (
            tuple((int(lr), int(lc), int(k)) for lr, lc, k in path_buckets)
            if path_buckets is not None
            else None
        )
        self._bucket_path_index_cache.clear()
        self._bucket_global_to_local_device_cache.clear()
        if self.per_path and self.num_paths < 1:
            raise ValueError("per-path shift_scale requires at least one CG path")

    def _bucket_path_indices(
        self, l_row: int, l_col: int, k: int,
    ) -> Tuple[int, ...]:
        """Return global path indices physically present in one bucket."""
        bucket = (int(l_row), int(l_col), int(k))
        cached = self._bucket_path_index_cache.get(bucket)
        if cached is not None:
            return cached
        if self._path_buckets is None:
            out = tuple(range(self.num_paths))
        else:
            out = tuple(
                idx for idx, path_bucket in enumerate(self._path_buckets)
                if path_bucket == bucket
            )
        if self.per_path and not out:
            raise ValueError(f"shift_scale bucket {bucket} has no configured CG paths")
        self._bucket_path_index_cache[bucket] = out
        return out

    def _bucket_global_to_local(
        self,
        l_row: int,
        l_col: int,
        k: int,
        *,
        device: torch.device,
    ) -> torch.Tensor:
        """Return a device lookup from global path index to local slot."""
        bucket = (int(l_row), int(l_col), int(k))
        cache_key = (*bucket, str(device))
        cached = self._bucket_global_to_local_device_cache.get(cache_key)
        if cached is not None:
            return cached
        lookup = torch.full(
            (self.num_paths,), -1, device=device, dtype=torch.long,
        )
        global_indices = self._bucket_path_indices(*bucket)
        global_t = torch.tensor(global_indices, device=device, dtype=torch.long)
        lookup[global_t] = torch.arange(
            len(global_indices), device=device, dtype=torch.long,
        )
        self._bucket_global_to_local_device_cache[cache_key] = lookup
        return lookup

    @staticmethod
    def _scale_buf(onsite: bool, l_row: int, l_col: int, k: int) -> str:
        return f"scale_{'on' if onsite else 'off'}_lr{int(l_row)}_lc{int(l_col)}_k{int(k)}"

    @staticmethod
    def _shift_re_buf(onsite: bool, l_row: int, l_col: int) -> str:
        return f"shift_{'on' if onsite else 'off'}_lr{int(l_row)}_lc{int(l_col)}_k0_re"

    @staticmethod
    def _shift_im_buf(onsite: bool, l_row: int, l_col: int) -> str:
        return f"shift_{'on' if onsite else 'off'}_lr{int(l_row)}_lc{int(l_col)}_k0_im"

    @staticmethod
    def _allows_shift(l_row: int, l_col: int, k: int) -> bool:
        """Only the true O(3) scalar (0e), never a pseudoscalar (0o)."""
        return int(k) == 0 and (int(l_row) + int(l_col)) % 2 == 0

    def has_bucket(self, onsite: bool, l_row: int, l_col: int, k: int) -> bool:
        return hasattr(self, self._scale_buf(onsite, l_row, l_col, k))

    def known_buckets(self) -> List[Tuple[bool, int, int, int]]:
        return list(self._buckets)

    def register_buckets(
        self,
        buckets: List[Tuple[bool, int, int, int]],
        *,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        """Allocate scale (and 0e shift) buffers for every bucket.

        ``buckets`` is a list of ``(onsite, l_row, l_col, k)`` tuples.
        Idempotent. Call before any CUDA Graph capture so the buffer set
        is fixed at graph build time. Buffer shapes are ``(N,N,S,S)`` in
        pooled mode and ``(N,N,S,S,P_bucket)`` in per-path mode.
        """
        S = self.num_species
        N = self._effective_max_n  # 1 in coarse_n mode, self.max_n otherwise
        if self.per_path and self.num_paths < 1:
            raise RuntimeError("configure_paths() must precede per-path buffer registration")
        for onsite, l_row, l_col, k in buckets:
            if self.has_bucket(onsite, l_row, l_col, k):
                continue
            local_paths = (
                len(self._bucket_path_indices(l_row, l_col, k))
                if self.per_path
                else 0
            )
            shape = (N, N, S, S, local_paths) if self.per_path else (N, N, S, S)
            scale = torch.ones(shape, dtype=dtype, device=device)
            self.register_buffer(self._scale_buf(onsite, l_row, l_col, k), scale)
            if self._allows_shift(l_row, l_col, k):
                self.register_buffer(
                    self._shift_re_buf(onsite, l_row, l_col),
                    torch.zeros(shape, dtype=dtype, device=device),
                )
                self.register_buffer(
                    self._shift_im_buf(onsite, l_row, l_col),
                    torch.zeros(shape, dtype=dtype, device=device),
                )
            self._buckets.append((bool(onsite), int(l_row), int(l_col), int(k)))

    @torch.no_grad()
    def init_from_stats(
        self,
        stats: Dict[Tuple[bool, int, int, int], Dict[Tuple[int, int, int, int], Dict[str, torch.Tensor]]],
    ) -> None:
        """Seed buffers from ``stats[(onsite, l_row, l_col, k)][(n_r, n_c, sp_r, sp_c)]``
        = dict containing per-(n_r, n_c, sp_r, sp_c) ``scale`` (0-dim) and
        (for k=0) ``mean_re`` / ``mean_im`` (0-dim). Buckets / (n_r, n_c,
        sp_r, sp_c) slots with no statistics keep the default unit scale /
        zero shift (a safe no-op).
        """
        for (onsite, l_row, l_col, k), per_slot in stats.items():
            if not self.has_bucket(onsite, l_row, l_col, k):
                continue
            local_path_map = (
                {
                    global_idx: local_idx
                    for local_idx, global_idx in enumerate(
                        self._bucket_path_indices(l_row, l_col, k)
                    )
                }
                if self.per_path
                else {}
            )
            scale_buf = getattr(self, self._scale_buf(onsite, l_row, l_col, k))
            if self._allows_shift(l_row, l_col, k):
                sh_re_buf = getattr(self, self._shift_re_buf(onsite, l_row, l_col))
                sh_im_buf = getattr(self, self._shift_im_buf(onsite, l_row, l_col))
            if self.coarse_n:
                # Pool stats across (n_r, n_c) per (sp_r, sp_c). Each entry
                # ``s`` has ``scale`` (std-like) and (for k=0) ``mean_re``,
                # ``mean_im``. We use the count (``n``) as weight; if
                # absent, equal weight. Pooled mean = Σ w_i μ_i / Σ w_i;
                # pooled var = Σ w_i (σ_i² + μ_i²) / Σ w_i − μ_pooled².
                # If counts are unavailable, use 1 for each.
                from collections import defaultdict
                pooled: Dict[Tuple[int, ...], Dict[str, float]] = defaultdict(
                    lambda: {"w": 0.0, "wm_re": 0.0, "wm_im": 0.0, "ws2": 0.0}
                )
                def _as_float(v):
                    return float(v.item()) if isinstance(v, torch.Tensor) else float(v)
                for slot_key, s in per_slot.items():
                    n_r, n_c, sp_r, sp_c = slot_key[:4]
                    path_idx = int(slot_key[4]) if self.per_path else None
                    if not (0 <= sp_r < self.num_species and 0 <= sp_c < self.num_species):
                        continue
                    if self.per_path and int(path_idx) not in local_path_map:
                        continue
                    w = _as_float(s.get("n", s.get("count", 1)))
                    mu_re = _as_float(s.get("mean_re", 0.0))
                    mu_im = _as_float(s.get("mean_im", 0.0))
                    sig = _as_float(s.get("scale", 1.0))
                    pool_key = (sp_r, sp_c, int(path_idx)) if self.per_path else (sp_r, sp_c)
                    pp = pooled[pool_key]
                    pp["w"] += w
                    pp["wm_re"] += w * mu_re
                    pp["wm_im"] += w * mu_im
                    # ``sig`` is the residual RMS in the complex plane, so
                    # reconstruct E|x|² with both real and imaginary means.
                    pp["ws2"] += w * (sig * sig + mu_re * mu_re + mu_im * mu_im)
                for pool_key, pp in pooled.items():
                    sp_r, sp_c = pool_key[:2]
                    path_idx = int(pool_key[2]) if self.per_path else None
                    if pp["w"] <= 0:
                        continue
                    pooled_mean_re = pp["wm_re"] / pp["w"]
                    pooled_mean_im = pp["wm_im"] / pp["w"]
                    pooled_var = max(
                        0.0,
                        pp["ws2"] / pp["w"]
                        - pooled_mean_re * pooled_mean_re
                        - pooled_mean_im * pooled_mean_im,
                    )
                    pooled_scale = (pooled_var ** 0.5) if pooled_var > 0 else 1.0
                    # Coarse buffer: single slot at [0, 0, sp_r, sp_c].
                    local_path_idx = local_path_map[path_idx] if self.per_path else None
                    out_idx = (
                        (0, 0, sp_r, sp_c, local_path_idx)
                        if self.per_path
                        else (0, 0, sp_r, sp_c)
                    )
                    scale_buf[out_idx] = torch.tensor(pooled_scale, dtype=scale_buf.dtype)
                    if self._allows_shift(l_row, l_col, k):
                        sh_re_buf[out_idx] = torch.tensor(pooled_mean_re, dtype=sh_re_buf.dtype)
                        sh_im_buf[out_idx] = torch.tensor(pooled_mean_im, dtype=sh_im_buf.dtype)
            else:
                for slot_key, s in per_slot.items():
                    n_r, n_c, sp_r, sp_c = slot_key[:4]
                    path_idx = int(slot_key[4]) if self.per_path else None
                    if not (0 <= n_r < self.max_n and 0 <= n_c < self.max_n):
                        continue
                    if not (0 <= sp_r < self.num_species and 0 <= sp_c < self.num_species):
                        continue
                    if self.per_path and int(path_idx) not in local_path_map:
                        continue
                    local_path_idx = local_path_map[path_idx] if self.per_path else None
                    out_idx = (
                        (n_r, n_c, sp_r, sp_c, local_path_idx)
                        if self.per_path
                        else (n_r, n_c, sp_r, sp_c)
                    )
                    scale_buf[out_idx] = s["scale"].to(scale_buf.dtype)
                    if self._allows_shift(l_row, l_col, k):
                        sh_re_buf[out_idx] = s["mean_re"].to(sh_re_buf.dtype)
                        sh_im_buf[out_idx] = s["mean_im"].to(sh_im_buf.dtype)

    def apply_coeff(
        self,
        coeff: torch.Tensor,
        *,
        l_row: int,
        l_col: int,
        k: int,
        onsite: bool,
        n_row: torch.Tensor | None,
        n_col: torch.Tensor | None,
        species_row: torch.Tensor | None,
        species_col: torch.Tensor | None,
        path_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply scale plus an O(3)-safe even-parity ``k=0`` shift.

        ``coeff`` is ``(B, 2k+1, n_keys)`` complex. ``n_row``/``n_col``
        are ``(B,)`` long tensors of shell indices per pair. When any of
        ``n_row``/``n_col``/``species_row``/``species_col`` is ``None``
        we fall back to the ``[0, 0, 0, 0]`` slot.

        In per-path mode, ``path_indices=None`` declares that the trailing
        coefficient axis is already in this bucket's canonical local order.
        This is the model hot path and permits one contiguous gather over the
        compact buffer.  Explicit global indices remain supported for tests
        and noncanonical subsets.

        Uses the MACE-H detach trick: ``d(new)/d(coeff) = 1``.
        """
        if not self.has_bucket(onsite, l_row, l_col, k):
            return coeff
        scale_buf = getattr(self, self._scale_buf(onsite, l_row, l_col, k))
        real_dtype = coeff.real.dtype
        local_path_indices: torch.Tensor | None = None
        if self.per_path:
            bucket_path_count = len(self._bucket_path_indices(l_row, l_col, k))
            if path_indices is None:
                if int(coeff.shape[-1]) != bucket_path_count:
                    raise ValueError(
                        "canonical per-path shift_scale input must contain every "
                        f"bucket path ({bucket_path_count}), got {int(coeff.shape[-1])}"
                    )
            else:
                if int(path_indices.numel()) != int(coeff.shape[-1]):
                    raise ValueError(
                        "per-path shift_scale needs one global path index per coefficient path"
                    )
                path_indices = path_indices.to(
                    device=scale_buf.device, dtype=torch.long,
                )
                lookup = self._bucket_global_to_local(
                    l_row, l_col, k, device=scale_buf.device,
                )
                local_path_indices = lookup.index_select(0, path_indices)
                if bool((local_path_indices < 0).any()):
                    raise ValueError(
                        "path_indices contains a path outside the requested shift_scale bucket"
                    )
        full_idx = (
            n_row is not None and n_col is not None
            and species_row is not None and species_col is not None
            and self.num_species > 0
        )
        if not full_idx:
            scale_val = scale_buf[0, 0, 0, 0].to(real_dtype)
            if self.per_path and local_path_indices is not None:
                scale_val = scale_val.index_select(0, local_path_indices)
            if self.per_path:
                scale_b = scale_val.view(1, 1, -1)
            else:
                scale_b = scale_val
        else:
            # scale_buf shape: (effective_max_n, effective_max_n, S, S).
            # When coarse_n=True, effective_max_n=1 and we ignore the
            # caller's n_row/n_col, always indexing slot [0, 0].
            if self.coarse_n:
                n_zero = torch.zeros_like(n_row)
                nr_idx, nc_idx = n_zero, n_zero
            else:
                nr_idx, nc_idx = n_row, n_col
            if self.per_path:
                # Four-index gather preserves the compact bucket-local path
                # axis as a contiguous trailing dimension.  The old five-
                # index broadcast read sparse columns from a global 1932-
                # path buffer and dominated the direct-head runtime.
                scale_per_pair = scale_buf[
                    nr_idx, nc_idx, species_row, species_col,
                ].to(real_dtype)
                if local_path_indices is not None:
                    scale_per_pair = scale_per_pair.index_select(
                        1, local_path_indices,
                    )
                scale_b = scale_per_pair.unsqueeze(1)  # (B, 1, n_keys)
            else:
                scale_per_pair = scale_buf[nr_idx, nc_idx, species_row, species_col].to(real_dtype)
                scale_b = scale_per_pair.view(-1, 1, 1)
        scaled_correction = (coeff * (scale_b - 1.0)).detach()
        new = coeff + scaled_correction
        if self._allows_shift(l_row, l_col, k):
            sh_re_buf = getattr(self, self._shift_re_buf(onsite, l_row, l_col))
            sh_im_buf = getattr(self, self._shift_im_buf(onsite, l_row, l_col))
            if not full_idx:
                sh_re = sh_re_buf[0, 0, 0, 0].to(real_dtype)
                sh_im = sh_im_buf[0, 0, 0, 0].to(real_dtype)
                if self.per_path and local_path_indices is not None:
                    sh_re = sh_re.index_select(0, local_path_indices)
                    sh_im = sh_im.index_select(0, local_path_indices)
                shift_c = torch.complex(sh_re, sh_im).to(coeff.dtype)
                new = new + (shift_c.view(1, 1, -1) if self.per_path else shift_c)
            else:
                if self.coarse_n:
                    n_zero = torch.zeros_like(n_row)
                    nr_idx, nc_idx = n_zero, n_zero
                else:
                    nr_idx, nc_idx = n_row, n_col
                if self.per_path:
                    gather_idx = (nr_idx, nc_idx, species_row, species_col)
                    sh_re_b = sh_re_buf[gather_idx].to(real_dtype)
                    sh_im_b = sh_im_buf[gather_idx].to(real_dtype)
                    if local_path_indices is not None:
                        sh_re_b = sh_re_b.index_select(1, local_path_indices)
                        sh_im_b = sh_im_b.index_select(1, local_path_indices)
                else:
                    sh_re_b = sh_re_buf[nr_idx, nc_idx, species_row, species_col].to(real_dtype)
                    sh_im_b = sh_im_buf[nr_idx, nc_idx, species_row, species_col].to(real_dtype)
                shift_c = torch.complex(sh_re_b, sh_im_b).to(coeff.dtype)
                new = new + (shift_c.unsqueeze(1) if self.per_path else shift_c.view(-1, 1, 1))
        return new


class _CoeffStatsAccumulator:
    """Helper used during the warm-up pass to accumulate ``coeff_all``
    statistics per ``(onsite, l_row, l_col, k, n_row, n_col, sp_row, sp_col)``.

    Lives outside the ``nn.Module`` so it doesn't pollute ``state_dict``
    or perturb autograd. Use float64 internally to avoid catastrophic
    cancellation when ``mean(|x|²)`` and ``|mean(x)|²`` are nearly equal
    (the residual RMS we want is their square-root difference).
    """

    def __init__(self, num_species: int, per_path: bool = False) -> None:
        self.num_species = max(1, int(num_species))
        self.per_path = bool(per_path)
        # accum[(onsite, l_row, l_col, k)][(n_row, n_col, sp_row, sp_col)] -> stats dict
        self.accum: Dict[
            Tuple[bool, int, int, int], Dict[Tuple[int, ...], Dict[str, Any]]
        ] = {}

    def _slot(self, onsite: bool, l_row: int, l_col: int, k: int,
              n_r: int, n_c: int, sp_r: int, sp_c: int,
              path_idx: int | None = None) -> Dict[str, Any]:
        bucket = self.accum.setdefault((bool(onsite), int(l_row), int(l_col), int(k)), {})
        if self.per_path:
            if path_idx is None or int(path_idx) < 0:
                raise ValueError("per-path statistics require a global path index")
            slot_key = (n_r, n_c, sp_r, sp_c, int(path_idx))
        else:
            slot_key = (n_r, n_c, sp_r, sp_c)
        s = bucket.get(slot_key)
        if s is None:
            s = {"sum_re": 0.0, "sum_im": 0.0, "sum_sq": 0.0, "n": 0}
            bucket[slot_key] = s
        return s

    def record(
        self,
        coeff: torch.Tensor,
        *,
        l_row: int,
        l_col: int,
        k: int,
        onsite: bool,
        n_row: int,
        n_col: int,
        species_row: torch.Tensor | None,
        species_col: torch.Tensor | None,
        path_indices: torch.Tensor | None = None,
    ) -> None:
        """Accumulate sum, sum-of-squares, count of complex elements of
        ``coeff`` (B, 2k+1, n_keys) for each ``(sp_row, sp_col)`` slice
        of the batch, keyed by (onsite, l_row, l_col, k, n_row, n_col).

        Caller is expected to invoke with constant (n_row, n_col) per
        call (because pairs are bucketed by row_block_id/col_block_id in
        ``_accumulate_target_coeff_stats``, so n is uniform per batch).
        """
        with torch.no_grad():
            coeff64 = coeff.detach().to(torch.complex128).cpu()
            re = coeff64.real
            im = coeff64.imag
            if self.per_path:
                if path_indices is None or int(path_indices.numel()) != int(coeff.shape[-1]):
                    raise ValueError("one global path index is required for each coefficient path")
                path_ids = path_indices.detach().cpu().to(torch.long).tolist()
            else:
                path_ids = [None]
            if species_row is None or species_col is None or self.num_species == 1:
                for local_idx, path_idx in enumerate(path_ids):
                    sub_re = re[..., local_idx] if self.per_path else re
                    sub_im = im[..., local_idx] if self.per_path else im
                    slot = self._slot(
                        onsite, l_row, l_col, k, int(n_row), int(n_col), 0, 0,
                        path_idx=path_idx,
                    )
                    slot["sum_re"] += float(sub_re.sum().item())
                    slot["sum_im"] += float(sub_im.sum().item())
                    slot["sum_sq"] += float((sub_re * sub_re + sub_im * sub_im).sum().item())
                    slot["n"] += int(sub_re.numel())
                return
            sr_cpu = species_row.detach().cpu().to(torch.long)
            sc_cpu = species_col.detach().cpu().to(torch.long)
            for sp_r in range(self.num_species):
                for sp_c in range(self.num_species):
                    mask = (sr_cpu == sp_r) & (sc_cpu == sp_c)
                    n_match = int(mask.sum().item())
                    if n_match == 0:
                        continue
                    masked_re = re[mask]
                    masked_im = im[mask]
                    for local_idx, path_idx in enumerate(path_ids):
                        sub_re = masked_re[..., local_idx] if self.per_path else masked_re
                        sub_im = masked_im[..., local_idx] if self.per_path else masked_im
                        slot = self._slot(
                            onsite, l_row, l_col, k, int(n_row), int(n_col), sp_r, sp_c,
                            path_idx=path_idx,
                        )
                        slot["sum_re"] += float(sub_re.sum().item())
                        slot["sum_im"] += float(sub_im.sum().item())
                        slot["sum_sq"] += float((sub_re * sub_re + sub_im * sub_im).sum().item())
                        slot["n"] += int(sub_re.numel())

    def to_stats(
        self,
    ) -> Dict[Tuple[bool, int, int, int], Dict[Tuple[int, ...], Dict[str, torch.Tensor]]]:
        """Compute ``(scale, mean_re, mean_im)`` per bucket × (n_r, n_c, sp_r, sp_c).

        ``scale = sqrt(mean(|x|²) - |mean(x)|²)`` (residual RMS) so the model
        sees a unit-variance target after subtracting the per-slot mean.
        ``mean_re`` and ``mean_im`` are only used by k=0 buckets (where a
        non-zero mean is equivariance-safe).
        """
        out: Dict[Tuple[bool, int, int, int], Dict[Tuple[int, ...], Dict[str, torch.Tensor]]] = {}
        for bucket_key, per_slot in self.accum.items():
            out_per_slot: Dict[Tuple[int, ...], Dict[str, torch.Tensor]] = {}
            for slot_key, s in per_slot.items():
                n = max(1, int(s["n"]))
                mean_re = s["sum_re"] / n
                mean_im = s["sum_im"] / n
                mean_sq = s["sum_sq"] / n
                var = max(mean_sq - (mean_re ** 2 + mean_im ** 2), 0.0)
                scale_val = var ** 0.5
                if scale_val < 1.0e-12:
                    scale_val = 1.0
                out_per_slot[slot_key] = {
                    "scale": torch.tensor(scale_val, dtype=torch.float32),
                    "mean_re": torch.tensor(mean_re, dtype=torch.float32),
                    "mean_im": torch.tensor(mean_im, dtype=torch.float32),
                    "n": torch.tensor(n, dtype=torch.long),
                }
            out[bucket_key] = out_per_slot
        return out


class BankedScalarHead(nn.Module):
    """Banked replacement for ``nn.Sequential[Linear, SiLU, Linear]`` per key.

    Layer 0: (in_dim -> hidden_dim, bias=True)
    Layer 1: (hidden_dim -> 1, bias=True), zero-initialised so initial output
    is zero (matches the legacy ``_zero_init_last_linear`` behaviour).
    """

    def __init__(self, n_keys: int, in_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.layer0 = BankedLinear(n_keys, in_dim, hidden_dim, bias=True)
        self.layer1 = BankedLinear(n_keys, hidden_dim, 1, bias=True, zero_init=True)

    def forward_single(self, key_idx: int, x: torch.Tensor) -> torch.Tensor:
        """Slow per-key forward. Used by the per-pair fallback."""
        return self.layer1.forward_single(key_idx, F.silu(self.layer0.forward_single(key_idx, x)))

    def batched_forward(
        self, key_indices: torch.Tensor, x: torch.Tensor,
    ) -> torch.Tensor:
        """Vectorised per-key MLP application.

        Inputs
        ------
        key_indices : (K,) long tensor of path indices.
        x : (B, in_dim) batch of scalar features.

        Returns
        -------
        (B, K) tensor — MLP[k](x[b]) for each (b, k).
        """
        w1 = self.layer0.weight.index_select(0, key_indices)              # (K, hidden, in)
        b1 = self.layer0.bias.index_select(0, key_indices)                # (K, hidden)
        w2 = self.layer1.weight.index_select(0, key_indices).squeeze(1)   # (K, hidden)
        b2 = self.layer1.bias.index_select(0, key_indices).squeeze(1)     # (K,)
        hidden = F.silu(torch.einsum("bi,poi->bpo", x, w1) + b1.unsqueeze(0))
        return torch.einsum("bpo,po->bp", hidden, w2) + b2.unsqueeze(0)


class SharedScalarHead(nn.Module):
    """Path-conditioned shared MLP — order-of-magnitude lighter than
    :class:`BankedScalarHead`.

    Architecture
    ------------
    A single ``Linear -> SiLU -> Linear`` MLP shared across all CG paths,
    conditioned on a learnable path embedding ``E[k] in R^{path_emb_dim}``
    concatenated to the input scalar features. Conceptually equivalent
    to BankedScalarHead's per-path MLP, but most weights are shared so
    each path only adds ``path_emb_dim`` learnable parameters.

    Algebraic factorisation
    -----------------------
    The first linear acts on ``[x; E[k]]``: ``W [x; E[k]] + b
    = W_x x + W_e E[k] + b``. We store ``W_x`` and ``W_e`` separately and
    compute ``h_x = W_x x`` once (B-shared) and ``h_e[k] = W_e E[k]``
    once (path-shared), so the hot path never materialises a
    ``(B, K, in_dim + emb_dim)`` tensor — only ``(B, K, hidden_dim)``,
    same as BankedScalarHead.

    Parameter budget (vs BankedScalarHead)
    --------------------------------------
    n_keys=245, in_dim=393, hidden_dim=128, emb_dim=32:
        BankedScalarHead:   245 * (393*128 + 128) + 245 * 128 ≈ 12.4M
        SharedScalarHead:   245*32 + (393*128 + 128) + 32*128 + 128 ≈ 62K
    (~200x reduction.)
    """

    def __init__(
        self,
        n_keys: int,
        in_dim: int,
        hidden_dim: int,
        path_emb_dim: int = 32,
    ) -> None:
        super().__init__()
        self.n_keys = int(n_keys)
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.path_emb_dim = int(path_emb_dim)
        # Path-conditioning embedding. Init small so that the shared MLP
        # dominates early training.
        self.path_emb = nn.Embedding(self.n_keys, self.path_emb_dim)
        nn.init.normal_(self.path_emb.weight, std=0.02)
        # First-layer factorisation: layer0 = linear_x ⊕ linear_emb.
        self.linear_x = nn.Linear(self.in_dim, self.hidden_dim, bias=True)
        self.linear_emb = nn.Linear(self.path_emb_dim, self.hidden_dim, bias=False)
        # Zero-init last layer so initial output is zero (parity with
        # ``BankedScalarHead`` and the legacy ``_zero_init_last_linear``
        # behaviour).
        self.layer1 = nn.Linear(self.hidden_dim, 1, bias=True)
        nn.init.zeros_(self.layer1.weight)
        nn.init.zeros_(self.layer1.bias)

    def forward_single(self, key_idx: int, x: torch.Tensor) -> torch.Tensor:
        """Slow per-key forward. Used by the per-pair fallback.

        Supports 1-D or 2-D ``x`` — embedding adds along the last dim.
        """
        emb = self.path_emb.weight[int(key_idx)]
        h_e = self.linear_emb(emb)  # (hidden,)
        h_x = self.linear_x(x)  # (..., hidden)
        h = F.silu(h_x + h_e)
        return self.layer1(h)

    def batched_forward(
        self, key_indices: torch.Tensor, x: torch.Tensor,
    ) -> torch.Tensor:
        """Same contract as ``BankedScalarHead.batched_forward``: takes
        ``(K,)`` path indices and ``(B, in_dim)`` features, returns
        ``(B, K)``."""
        h_x = self.linear_x(x)  # (B, hidden) — shared across paths
        emb = self.path_emb(key_indices)  # (K, emb_dim)
        h_e = self.linear_emb(emb)  # (K, hidden) — shared across batch
        h = F.silu(h_x.unsqueeze(1) + h_e.unsqueeze(0))  # (B, K, hidden)
        return self.layer1(h).squeeze(-1)  # (B, K)


def _zero_init_last_linear(module: nn.Module) -> None:
    last_linear = None
    for child in module.modules():
        if isinstance(child, nn.Linear):
            last_linear = child
    if last_linear is not None:
        nn.init.zeros_(last_linear.weight)
        if last_linear.bias is not None:
            nn.init.zeros_(last_linear.bias)


def _complex_dtype_for_real(real_dtype: torch.dtype) -> torch.dtype:
    return torch.complex64 if real_dtype == torch.float32 else torch.complex128


def _shell_carriers(l: int) -> Tuple[DoubleCoverO3Irrep, ...]:
    l = int(l)
    if l < 0:
        raise ValueError(f"l must be non-negative, got {l}")
    parity = 1 if l % 2 == 0 else -1
    return tuple(
        DoubleCoverO3Irrep(l, two_j, parity, two_s=1)
        for two_j in range(abs(2 * l - 1), 2 * l + 2, 2)
    )


def infer_max_l_from_samples(samples: Dict[str, Any] | List[Dict[str, Any]]) -> int:
    if isinstance(samples, dict):
        iterable = [samples]
    else:
        iterable = list(samples)
    max_l = 0
    for sample in iterable:
        for block in sample.get("basis_blocks", []):
            max_l = max(max_l, int(block.get("l", 0)))
    return int(max_l)


def infer_hamiltonian_size(sample: Dict[str, Any], target_kind: str | None = None) -> int:
    if target_kind is not None:
        try:
            return int(target_from_sample(sample, target_kind).shape[-1])
        except KeyError:
            pass
    for key in ("S", "overlap", "H", "hamiltonian", "x2c_fock", "x2c_hcore"):
        value = sample.get(key)
        if isinstance(value, torch.Tensor) and value.ndim >= 2:
            return int(value.shape[-1])
    if "hamiltonian_shape" in sample:
        return int(sample["hamiltonian_shape"][-1])
    max_idx = -1
    for block in sample.get("basis_blocks", []):
        idx = list(map(int, block.get("spin_orbital_indices", [])))
        if idx:
            max_idx = max(max_idx, max(idx))
    if max_idx >= 0:
        return int(max_idx + 1)
    raise KeyError("Cannot infer Hamiltonian size from target, S/overlap, or basis block indices")


def infer_nao_from_sample(sample: Dict[str, Any]) -> int:
    if "ao_labels" in sample:
        return len(sample["ao_labels"])
    return infer_hamiltonian_size(sample, None) // 2


def target_blocks_from_sample(
    sample: Dict[str, Any],
    target: str,
    block_pairs: List[Dict[str, Any]] | None = None,
    *,
    strict: bool = True,
) -> List[torch.Tensor] | None:
    key = target_key_name(target)
    target_blocks = sample.get("target_blocks", {})
    blocks = target_blocks.get(key)
    if blocks is None:
        flat_targets = sample.get("target_blocks_flat", {})
        if isinstance(flat_targets, dict):
            blocks = flat_targets.get(key)
    if blocks is None:
        if strict:
            raise KeyError(f"Sample does not contain target_blocks for {target!r} / key {key!r}")
        return None
    # Fast path for ``BlockPairsFlat`` with source indices already set:
    # use the underlying SoA tensors directly via ``.tolist()`` (cheap, one
    # CPU transfer per field) instead of iterating ``__iter__`` which
    # materialises one Python dict per pair.
    from ictc_volth.data.schema import (
        BlockPairsFlat as _BPF,
        _BLOCK_PAIR_OP_REVERSE as _BPOR,
    )
    if (
        block_pairs is not None
        and isinstance(block_pairs, _BPF)
        and block_pairs.source_block_pair_index is not None
    ):
        src_idx = block_pairs.source_block_pair_index.tolist()
        if all(idx >= 0 for idx in src_idx):
            src_op = (
                block_pairs.source_block_pair_op.tolist()
                if block_pairs.source_block_pair_op is not None
                else None
            )
            out: List[torch.Tensor] = []
            for i, idx in enumerate(src_idx):
                block = blocks[idx]
                if src_op is not None and src_op[i] == _BPOR:
                    block = block.conj().T
                out.append(block)
            return out
    if block_pairs is not None:
        source_indices = [pair.get("_sample_block_pair_index") for pair in block_pairs]
        if source_indices and all(idx is not None for idx in source_indices):
            out = []
            for pair, idx in zip(block_pairs, source_indices):
                block = blocks[int(idx)]
                if pair.get("_sample_block_pair_op", "direct") == "reverse":
                    block = block.conj().T
                out.append(block)
            return out
        sample_pairs = sample.get("block_pairs", [])
        if len(blocks) != len(block_pairs) or len(sample_pairs) != len(block_pairs):
            return _blocks_aligned_from_sample(
                sample,
                blocks,
                sample_pairs,
                block_pairs,
                strict=strict,
                label="target_blocks",
            )
        for lhs, rhs in zip(sample_pairs, block_pairs):
            if pair_key(lhs) != pair_key(rhs):
                return _blocks_aligned_from_sample(
                    sample,
                    blocks,
                    sample_pairs,
                    block_pairs,
                    strict=strict,
                    label="target_blocks",
                )
        return list(blocks)
    return list(blocks)


def _block_pair_identity(
    sample: Dict[str, Any],
    block_pairs: List[Dict[str, Any]],
) -> int:
    """Return a collision-safe sample-local identity for a pair sequence.

    The old global signature memo retained one O(N-pairs) tuple for every
    geometry ever seen.  A 76-geometry full-Aij epoch could therefore grow a
    multi-gigabyte process-global cache.  Sample-local caches only need object
    identity; retaining the sequence in this sample prevents Python id reuse
    while avoiding both the O(N) key construction and the global leak.
    """

    cache = sample.setdefault("_block_pair_identity_cache", {})
    identity = id(block_pairs)
    cached = cache.get(identity)
    if cached is not block_pairs:
        cache[identity] = block_pairs
    return identity


def _block_alignment_cache(sample: Dict[str, Any]) -> Dict[tuple, tuple]:
    cache = sample.get("_block_alignment_cache")
    if cache is None:
        cache = {}
        sample["_block_alignment_cache"] = cache
    return cache


def _compiled_pair_cache(sample: Dict[str, Any]) -> Dict[tuple, Dict[str, Any]]:
    cache = sample.get("_compiled_pair_cache")
    if cache is None:
        cache = {}
        sample["_compiled_pair_cache"] = cache
    return cache


def _build_block_alignment_plan(
    sample_pairs: List[Dict[str, Any]],
    block_pairs: List[Dict[str, Any]],
) -> tuple:
    direct: Dict[tuple, int] = {}
    reverse: Dict[tuple, int] = {}
    for idx, pair in enumerate(sample_pairs):
        direct[pair_key(pair)] = idx
        reverse[reverse_pair_key(pair)] = idx
    plan = []
    for pair in block_pairs:
        key = pair_key(pair)
        if key in direct:
            plan.append(("direct", direct[key], 0, 0))
        elif key in reverse:
            plan.append(("reverse", reverse[key], 0, 0))
        else:
            plan.append(("zero", -1, len(pair["row_indices"]), len(pair["col_indices"])))
    return tuple(plan)


def _blocks_aligned_from_sample(
    sample: Dict[str, Any],
    blocks: List[torch.Tensor],
    sample_pairs: List[Dict[str, Any]],
    block_pairs: List[Dict[str, Any]],
    *,
    strict: bool,
    label: str,
) -> List[torch.Tensor] | None:
    if len(blocks) != len(sample_pairs):
        if strict:
            raise ValueError(f"{label} are not aligned with sample block_pairs")
        return None
    if not blocks and block_pairs:
        if strict:
            raise ValueError(f"{label} are empty but requested block_pairs are not")
        return None
    cache_key = (
        label,
        _block_pair_identity(sample, sample_pairs),
        _block_pair_identity(sample, block_pairs),
    )
    cache = _block_alignment_cache(sample)
    plan = cache.get(cache_key)
    if plan is None:
        plan = _build_block_alignment_plan(sample_pairs, block_pairs)
        cache[cache_key] = plan
    out: List[torch.Tensor] = []
    reference = blocks[0] if blocks else torch.empty(0)
    for op, idx, rows, cols in plan:
        if op == "direct":
            out.append(blocks[int(idx)])
        elif op == "reverse":
            out.append(blocks[int(idx)].conj().T)
        else:
            out.append(torch.zeros(int(rows), int(cols), device=reference.device, dtype=reference.dtype))
    return out


def overlap_blocks_from_sample(
    sample: Dict[str, Any],
    block_pairs: List[Dict[str, Any]] | None = None,
    *,
    strict: bool = False,
) -> List[torch.Tensor] | None:
    blocks = sample.get("overlap_blocks")
    if blocks is None:
        blocks = sample.get("overlap_blocks_flat")
    if blocks is None:
        if strict:
            raise KeyError("Sample does not contain overlap_blocks")
        return None
    from ictc_volth.data.schema import (
        BlockPairsFlat as _BPF,
        _BLOCK_PAIR_OP_REVERSE as _BPOR,
    )

    if (
        block_pairs is not None
        and isinstance(block_pairs, _BPF)
        and block_pairs.source_block_pair_index is not None
    ):
        source_indices = block_pairs.source_block_pair_index.tolist()
        if all(index >= 0 for index in source_indices):
            source_operations = (
                block_pairs.source_block_pair_op.tolist()
                if block_pairs.source_block_pair_op is not None
                else None
            )
            aligned: List[torch.Tensor] = []
            for pair_index, source_index in enumerate(source_indices):
                block = blocks[source_index]
                if (
                    source_operations is not None
                    and source_operations[pair_index] == _BPOR
                ):
                    block = block.conj().T
                aligned.append(block)
            return aligned
    if block_pairs is not None:
        sample_pairs = sample.get("block_pairs", [])
        if len(blocks) != len(block_pairs) or len(sample_pairs) != len(block_pairs):
            return _blocks_aligned_from_sample(
                sample,
                blocks,
                sample_pairs,
                block_pairs,
                strict=strict,
                label="overlap_blocks",
            )
        for lhs, rhs in zip(sample_pairs, block_pairs):
            if pair_key(lhs) != pair_key(rhs):
                return _blocks_aligned_from_sample(
                    sample,
                    blocks,
                    sample_pairs,
                    block_pairs,
                    strict=strict,
                    label="overlap_blocks",
                )
    return list(blocks)


def _path_key(row_l: int, col_l: int, row_idx: int, col_idx: int, k: int) -> str:
    return f"r{int(row_l)}_c{int(col_l)}_ri{int(row_idx)}_ci{int(col_idx)}_k{int(k)}"


_DEEPH_REFERENCE_HARMONIC_BRIDGE_CACHE: Dict[int, torch.Tensor] = {}
_DEEPH_REFERENCE_DECODER_BASIS_CACHE: Dict[
    Tuple[int, int], Dict[int, Tuple[torch.Tensor, ...]]
] = {}
_DEEPH_REFERENCE_DECODER_CARRIER_CACHE: Dict[
    Tuple[int, int], Dict[int, Tuple[SpinOperatorCarrier, ...]]
] = {}
_SPINOR_PAIR_RECOUPLED_DECODER_BASIS_CACHE: Dict[
    Tuple[int, int], Dict[int, Tuple[torch.Tensor, ...]]
] = {}


def _deeph_reference_harmonic_bridge(l: int) -> torch.Tensor:
    """Return ``Q_l`` with ``Y_ICTD @ Q_l == Y_e3nn``.

    The DeepH-reference backbone stores every carrier in the ICTC harmonic
    component basis, while DeepH's saved spinful decoder consumes e3nn's
    ``(y,z,x)`` real-harmonic components.  The bridge is fixed, orthogonal and
    independent of data/model weights.  Fit it deterministically once in
    float64; this is the same bridge audited separately under rotations.
    """

    l = int(l)
    cached = _DEEPH_REFERENCE_HARMONIC_BRIDGE_CACHE.get(l)
    if cached is not None:
        return cached
    try:
        from e3nn import o3
    except ImportError as exc:  # pragma: no cover - reference env has e3nn
        raise RuntimeError(
            "DeepH-native reference decoding requires e3nn for fixed Wigner bases"
        ) from exc
    generator = torch.Generator(device="cpu")
    generator.manual_seed(20260715 + l)
    directions = torch.randn(4096, 3, generator=generator, dtype=torch.float64)
    directions = directions / directions.norm(dim=-1, keepdim=True)
    component_scale = math.sqrt(
        float(math.prod(range(1, 2 * l + 2, 2)))
    )
    ictd = component_scale * harmonic_values(
        l, directions, normalize=True,
    )
    deeph = o3.spherical_harmonics(
        l,
        directions[:, [1, 2, 0]],
        normalize=True,
        normalization="component",
    ).to(dtype=torch.float64)
    u, _singular, vh = torch.linalg.svd(ictd.T @ deeph)
    bridge = (u @ vh).contiguous()
    fit_error = float((ictd @ bridge - deeph).abs().max())
    orth_error = float(
        (
            bridge.T @ bridge
            - torch.eye(2 * l + 1, dtype=torch.float64)
        ).abs().max()
    )
    if fit_error > 5.0e-11 or orth_error > 5.0e-12:
        raise RuntimeError(
            f"l={l}: failed to construct ICTC/e3nn harmonic bridge: "
            f"fit={fit_error:.3e}, orth={orth_error:.3e}"
        )
    _DEEPH_REFERENCE_HARMONIC_BRIDGE_CACHE[l] = bridge
    return bridge


def _deeph_reference_coupled_to_openmx(l: int) -> torch.Tensor:
    """DeepH-reference coupled carrier coordinates -> OpenMX spin-major AO."""

    l = int(l)
    orbital_to_ao = openmx_spherical_to_ictd_transform(
        l, dtype=torch.float64,
    )
    orbital_dim = 2 * l + 1
    product_to_ao = torch.zeros(
        2 * orbital_dim, 2 * orbital_dim, dtype=torch.complex128,
    )
    for ao_index in range(orbital_dim):
        for ictd_component in range(orbital_dim):
            for ictd_spin in (0, 1):
                # ICTC's canonical spin generator orders weights as
                # m_s=(-1/2,+1/2).  OpenMX/DeepH spin-major matrices order
                # (+1/2,-1/2), i.e. (up,down).  Keeping these indices equal
                # silently reverses the physical spin blocks even though a
                # self-consistent ICTC-only covariance check still passes.
                ao_spin = 1 - ictd_spin
                product_to_ao[
                    ao_spin * orbital_dim + ao_index,
                    2 * ictd_component + ictd_spin,
                ] = orbital_to_ao[ao_index, ictd_component]
    coupled_to_product = torch.cat(
        [
            orbital_spinor_basis(
                carrier, device="cpu", dtype=torch.complex128,
            )
            for carrier in _shell_carriers(l)
        ],
        dim=-1,
    )
    return (product_to_ao @ coupled_to_product).contiguous()


def _deeph_reference_openmx_state_rotation(
    l: int,
    rotation_xyz: torch.Tensor,
) -> torch.Tensor:
    """Active OpenMX AO-state rotation used by DeepH's spinful decoder.

    DeepH/e3nn output coefficients are tensor *carrier* coordinates, whereas
    Hamiltonian row/column indices are AO *state* coordinates.  Their rotation
    matrices are related by the fixed LS decoder but are not interchangeable;
    in particular the spin-1/2 state uses the conventional up/down SU(2)
    representation.  Keep this explicit so double-cover validation checks the
    physical AO action instead of reusing the internal ICTC carrier action.
    """

    l = int(l)
    try:
        from e3nn import o3
    except ImportError as exc:  # pragma: no cover - reference env has e3nn
        raise RuntimeError(
            "DeepH-native reference rotation requires e3nn"
        ) from exc
    rotation_xyz = rotation_xyz.to(device="cpu", dtype=torch.float64)
    if rotation_xyz.shape != (3, 3):
        raise ValueError(
            f"rotation_xyz must have shape (3, 3), got {tuple(rotation_xyz.shape)}"
        )
    determinant = float(torch.linalg.det(rotation_xyz))
    if abs(determinant - 1.0) > 5.0e-10:
        raise ValueError(
            "DeepH AO-state helper accepts proper rotations only; "
            f"got determinant={determinant:.12e}"
        )

    xyz_to_yzx = torch.eye(3, dtype=torch.float64)[[1, 2, 0]]
    rotation_e3nn = xyz_to_yzx @ rotation_xyz @ xyz_to_yzx.T
    orbital = o3.Irrep(l, 1).D_from_matrix(rotation_e3nn).to(torch.complex128)
    alpha, beta, gamma = o3.matrix_to_angles(rotation_e3nn)

    def spin_z(angle: torch.Tensor) -> torch.Tensor:
        frequencies = torch.tensor([0.5, -0.5], dtype=torch.float64)
        return torch.diag(torch.exp(-1.0j * frequencies * angle))

    spin_y_bridge = torch.tensor(
        [[1.0, 1.0], [1.0j, -1.0j]], dtype=torch.complex128,
    ) / math.sqrt(2.0)
    spin = (
        spin_z(alpha)
        @ spin_y_bridge
        @ spin_z(beta)
        @ spin_y_bridge.conj().T
        @ spin_z(gamma)
    )
    wiki_state = torch.kron(spin.contiguous(), orbital.contiguous())
    openmx_to_wiki_orbital = torch.eye(2 * l + 1, dtype=torch.float64)[
        openmx_to_pyscf_perm(l)
    ].to(torch.complex128)
    openmx_to_wiki = torch.block_diag(
        openmx_to_wiki_orbital, openmx_to_wiki_orbital,
    )
    return (
        openmx_to_wiki.T @ wiki_state @ openmx_to_wiki
    ).contiguous()


def _deeph_reference_native_decoder_carriers(
    row_l: int,
    col_l: int,
) -> Dict[int, Tuple[SpinOperatorCarrier, ...]]:
    """Return the physical LS label for every DeepH decoder copy.

    DeepH's spinful decoder first forms an orbital tensor of rank ``L`` and
    then couples either the spin scalar ``S_op=0`` or Pauli-vector
    ``S_op=1`` to total rank ``J``.  Several such copies can transform as the
    same ordinary O(3) ``(J, parity)`` irrep; retaining only that outer label
    loses the information needed to inspect or supervise spin-dependent
    matrix components.  This function mirrors the exact append order in
    :func:`_deeph_reference_native_decoder_bases` without changing any basis
    tensor or learned parameter.
    """

    row_l, col_l = int(row_l), int(col_l)
    cache_key = (row_l, col_l)
    cached = _DEEPH_REFERENCE_DECODER_CARRIER_CACHE.get(cache_key)
    if cached is not None:
        return cached
    parity = 1 if (row_l + col_l) % 2 == 0 else -1
    carriers_by_j: Dict[int, List[SpinOperatorCarrier]] = {}
    orbital_ranks = range(abs(row_l - col_l), row_l + col_l + 1)

    # S_op=0: total J equals orbital L.
    for orbital_l in orbital_ranks:
        carrier = DoubleCoverO3Irrep(
            orbital_l, 2 * orbital_l, parity=parity, two_s=0,
        )
        carriers_by_j.setdefault(orbital_l, []).append(
            (
                int(carrier.parent_l),
                int(carrier.two_s),
                int(carrier.two_j),
                int(carrier.parity),
            )
        )

    # S_op=1: couple orbital L with the Pauli-vector rank one.
    for orbital_l in orbital_ranks:
        for total_j in range(abs(orbital_l - 1), orbital_l + 2):
            carrier = DoubleCoverO3Irrep(
                orbital_l, 2 * total_j, parity=parity, two_s=2,
            )
            carriers_by_j.setdefault(total_j, []).append(
                (
                    int(carrier.parent_l),
                    int(carrier.two_s),
                    int(carrier.two_j),
                    int(carrier.parity),
                )
            )

    result = {
        int(total_j): tuple(carriers)
        for total_j, carriers in carriers_by_j.items()
    }
    _DEEPH_REFERENCE_DECODER_CARRIER_CACHE[cache_key] = result
    return result


def _deeph_reference_native_decoder_bases(
    row_l: int,
    col_l: int,
) -> Dict[int, Tuple[torch.Tensor, ...]]:
    """DeepH spinful LS decoder, expressed in ICTC coupled coordinates.

    DeepH first couples the two orbital tensors to ``L`` and then couples the
    spin scalar/vector to total ``k``.  The existing generic head instead
    couples row/column spinors directly (jj coordinates).  Both are complete,
    but their multiplicity coordinates and column norms differ.  Reproducing
    DeepH's fixed LS decoder here gives a like-for-like optimizer without
    changing the ICTC backbone or adding learned parameters.
    """

    row_l, col_l = int(row_l), int(col_l)
    cache_key = (row_l, col_l)
    cached = _DEEPH_REFERENCE_DECODER_BASIS_CACHE.get(cache_key)
    if cached is not None:
        return cached
    try:
        from e3nn import o3
    except ImportError as exc:  # pragma: no cover - reference env has e3nn
        raise RuntimeError(
            "DeepH-native reference decoding requires e3nn for fixed Wigner bases"
        ) from exc

    dtype = torch.float64
    cdtype = torch.complex128
    row_dim = 2 * row_l + 1
    col_dim = 2 * col_l + 1
    openmx_to_wiki_row = torch.eye(row_dim, dtype=dtype)[
        openmx_to_pyscf_perm(row_l)
    ]
    openmx_to_wiki_col = torch.eye(col_dim, dtype=dtype)[
        openmx_to_pyscf_perm(col_l)
    ]
    sqrt2 = math.sqrt(2.0)
    # DeepH e3TensorDecomp.oyzx2spin: columns are spin scalar, y, z, x;
    # rows are uu, ud, du, dd.
    spin_decoder = torch.tensor(
        [
            [1.0, 0.0, 1.0, 0.0],
            [0.0, -1.0j, 0.0, 1.0],
            [0.0, 1.0j, 0.0, 1.0],
            [1.0, 0.0, -1.0, 0.0],
        ],
        dtype=cdtype,
    ) / sqrt2

    orbital_wigners = {
        orbital_l: o3.wigner_3j(
            row_l, col_l, orbital_l, dtype=dtype,
        ).to(cdtype)
        for orbital_l in range(abs(row_l - col_l), row_l + col_l + 1)
    }
    openmx_bases_by_k: Dict[int, List[torch.Tensor]] = {}

    def append_openmx_basis(k: int, wiki_basis: torch.Tensor) -> None:
        # wiki_basis: (2k+1, 4, row_orbital, col_orbital)
        openmx = torch.einsum(
            "ar,qsrt,tc->qsac",
            openmx_to_wiki_row.T.to(cdtype),
            wiki_basis,
            openmx_to_wiki_col.to(cdtype),
        )
        matrix = torch.zeros(
            2 * k + 1, 2 * row_dim, 2 * col_dim, dtype=cdtype,
        )
        spin_pairs = ((0, 0), (0, 1), (1, 0), (1, 1))
        for spin_component, (row_spin, col_spin) in enumerate(spin_pairs):
            matrix[
                :,
                row_spin * row_dim : (row_spin + 1) * row_dim,
                col_spin * col_dim : (col_spin + 1) * col_dim,
            ] = openmx[:, spin_component]
        # Network carrier components are ICTC coordinates.  Move the fixed
        # decoder's e3nn output-component axis back through Q_k so the runtime
        # coefficient can stay in the ICTC basis.
        q_bridge = _deeph_reference_harmonic_bridge(k).to(cdtype)
        matrix_ictd_coeff = torch.einsum(
            "pq,qrc->prc", q_bridge, matrix,
        )
        openmx_bases_by_k.setdefault(k, []).append(matrix_ictd_coeff)

    # S=0 branch: DeepH passes each orbital-L coefficient straight through
    # to spin column zero, without a second Wigner contraction.
    for orbital_l, orbital_wigner in orbital_wigners.items():
        wiki = torch.einsum(
            "abq,s->qsab", orbital_wigner, spin_decoder[:, 0],
        )
        append_openmx_basis(orbital_l, wiki)

    # S=1 branch: for every orbital L, couple its vector-spin components to k.
    for orbital_l, orbital_wigner in orbital_wigners.items():
        for k in range(abs(orbital_l - 1), orbital_l + 2):
            spin_wigner = o3.wigner_3j(
                orbital_l, 1, k, dtype=dtype,
            ).to(cdtype)
            wiki = torch.einsum(
                "abm,mnq,sn->qsab",
                orbital_wigner,
                spin_wigner,
                spin_decoder[:, 1:],
            )
            append_openmx_basis(k, wiki)

    row_transform = _deeph_reference_coupled_to_openmx(row_l)
    col_transform = _deeph_reference_coupled_to_openmx(col_l)
    coupled_by_k: Dict[int, Tuple[torch.Tensor, ...]] = {}
    for k, bases in openmx_bases_by_k.items():
        coupled_by_k[k] = tuple(
            torch.einsum(
                "ar,qab,bs->qrs",
                row_transform.conj(),
                basis,
                col_transform,
            ).contiguous()
            for basis in bases
        )
    carrier_layout = _deeph_reference_native_decoder_carriers(row_l, col_l)
    layout_mismatch = {
        int(k): (len(coupled_by_k.get(k, ())), len(carrier_layout.get(k, ())))
        for k in sorted(set(coupled_by_k) | set(carrier_layout))
        if len(coupled_by_k.get(k, ())) != len(carrier_layout.get(k, ()))
    }
    if layout_mismatch:
        raise RuntimeError(
            "DeepH native decoder basis/spin-carrier layout mismatch: "
            f"shell={row_l}x{col_l} counts={layout_mismatch}"
        )
    _DEEPH_REFERENCE_DECODER_BASIS_CACHE[cache_key] = coupled_by_k
    return coupled_by_k


def _spinor_pair_recoupled_decoder_bases(
    row_l: int,
    col_l: int,
) -> Dict[int, Tuple[torch.Tensor, ...]]:
    """Re-express the physical ``L x S_op`` decoder in spinor-pair paths.

    A raw jj matrix basis from the generic backend lives in the backend's
    internal spinor gauge.  The reference direct head, however, is tied to
    the physical OpenMX/AO convention.  Inserting the raw basis into that
    head silently breaks physical rotation covariance even though all tensor
    shapes agree.

    Build the gauge-independent four-leg recoupling in the backend's own
    product coordinates, then apply only its multiplicity-space unitary to
    the already validated physical ``L x S_op`` bases.  This changes the
    coupling order

        ``((l_r s) j_r, (l_c s) j_c) -> J``

    versus

        ``((l_r l_c*) L, (s s*) S_op) -> J``

    without changing the physical AO map, output-irrep component axis,
    parameter count, or normalization.
    """

    row_l, col_l = int(row_l), int(col_l)
    cache_key = (row_l, col_l)
    cached = _SPINOR_PAIR_RECOUPLED_DECODER_BASIS_CACHE.get(cache_key)
    if cached is not None:
        return cached

    parity = 1 if (row_l + col_l) % 2 == 0 else -1
    row_orbital = DoubleCoverO3Irrep(
        row_l, 2 * row_l,
        parity=1 if row_l % 2 == 0 else -1,
        two_s=0,
    )
    col_orbital = DoubleCoverO3Irrep(
        col_l, 2 * col_l,
        parity=1 if col_l % 2 == 0 else -1,
        two_s=0,
    )
    spin_half = DoubleCoverO3Irrep(
        0, 1, parity=1, two_s=1,
    )
    row_spinors = tuple(_shell_carriers(row_l))
    col_spinors = tuple(_shell_carriers(col_l))

    jj_paths_by_j: Dict[
        int, List[Tuple[DoubleCoverO3Irrep, DoubleCoverO3Irrep]]
    ] = {}
    for row_ir in row_spinors:
        for col_ir in col_spinors:
            min_j = abs(int(row_ir.two_j) - int(col_ir.two_j)) // 2
            max_j = (int(row_ir.two_j) + int(col_ir.two_j)) // 2
            for total_j in range(min_j, max_j + 1):
                jj_paths_by_j.setdefault(total_j, []).append(
                    (row_ir, col_ir)
                )

    native_bases = _deeph_reference_native_decoder_bases(
        row_l, col_l,
    )
    native_carriers = _deeph_reference_native_decoder_carriers(
        row_l, col_l,
    )
    recoupled: Dict[int, Tuple[torch.Tensor, ...]] = {}
    for total_j in sorted(native_bases):
        out_ir = DoubleCoverO3Irrep(
            total_j, 2 * total_j, parity=parity, two_s=0,
        )
        ls_tensors: List[torch.Tensor] = []
        for orbital_l, two_s_op, _two_j, _path_parity in native_carriers[
            total_j
        ]:
            spin_rank = int(two_s_op) // 2
            orbital_ir = DoubleCoverO3Irrep(
                int(orbital_l), 2 * int(orbital_l),
                parity=parity, two_s=0,
            )
            spin_ir = DoubleCoverO3Irrep(
                spin_rank, 2 * spin_rank, parity=1, two_s=0,
            )
            orbital_basis = build_double_cover_o3_matrix_basis(
                row_orbital, col_orbital, orbital_ir,
                normalization="norm",
            )
            spin_basis = build_double_cover_o3_matrix_basis(
                spin_half, spin_half, spin_ir,
                normalization="norm",
            )
            couple = build_double_cover_o3_cg(
                orbital_ir, spin_ir, out_ir,
                normalization="component",
            )
            tensor = torch.einsum(
                "mac,nbd,mnq->qabcd",
                orbital_basis,
                spin_basis,
                couple,
            ).contiguous()
            ls_tensors.append(tensor / tensor.norm())

        jj_tensors: List[torch.Tensor] = []
        for row_ir, col_ir in jj_paths_by_j.get(total_j, []):
            row_embed = orbital_spinor_basis(
                row_ir, dtype=torch.complex128,
            ).reshape(2 * row_l + 1, 2, row_ir.dim)
            col_embed = orbital_spinor_basis(
                col_ir, dtype=torch.complex128,
            ).reshape(2 * col_l + 1, 2, col_ir.dim)
            jj_basis = build_double_cover_o3_matrix_basis(
                row_ir, col_ir, out_ir, normalization="norm",
            )
            tensor = torch.einsum(
                "abm,qmn,cdn->qabcd",
                row_embed,
                jj_basis,
                col_embed.conj(),
            ).contiguous()
            jj_tensors.append(tensor / tensor.norm())

        if len(jj_tensors) != len(ls_tensors):
            raise RuntimeError(
                "spinor-pair/orbital-spin path-count mismatch for "
                f"shell={row_l}x{col_l}, J={total_j}: "
                f"jj={len(jj_tensors)}, LS={len(ls_tensors)}"
            )
        recoupling = torch.stack(
            [
                torch.stack(
                    [
                        torch.vdot(ls_tensor.reshape(-1), jj_tensor.reshape(-1))
                        for ls_tensor in ls_tensors
                    ]
                )
                for jj_tensor in jj_tensors
            ]
        )
        identity = torch.eye(
            recoupling.shape[0], dtype=recoupling.dtype,
        )
        unitary_error = float(
            (
                recoupling @ recoupling.conj().T - identity
            ).abs().max()
        )
        if unitary_error > 2.0e-10:
            raise RuntimeError(
                "double-cover spinor-pair recoupling is not unitary for "
                f"shell={row_l}x{col_l}, J={total_j}: "
                f"error={unitary_error:.3e}"
            )
        native_stack = torch.stack(native_bases[total_j], dim=0)
        transformed = torch.einsum(
            "ab,bqrc->aqrc",
            recoupling.to(dtype=native_stack.dtype),
            native_stack,
        )
        recoupled[total_j] = tuple(
            transformed[path_idx].contiguous()
            for path_idx in range(transformed.shape[0])
        )

    _SPINOR_PAIR_RECOUPLED_DECODER_BASIS_CACHE[cache_key] = recoupled
    return recoupled


_AO_ORDERS = {name: order for order, names in (
    ("openmx", ("openmx", "openmx_real")),
    ("abacus", ("abacus", "abacus_m_0_pos_neg", "abacus_real")),
    ("pyscf", ("pyscf", "pyscf_real", "pyscf_spherical")),
) for name in names}


def _ao_order(block: Dict[str, Any]) -> str:
    """The order of a block's orbitals. A missing or unknown name is refused, also where a transform is cached."""
    order = _AO_ORDERS.get(str(block.get("ao_order")).lower())
    if order is None:
        raise ValueError(f"a basis block's ao_order is {block.get('ao_order')!r}: name the order of its orbitals")
    return order


def _block_ao_to_product_matrix(sample: Dict[str, Any], block: Dict[str, Any]) -> torch.Tensor:
    """Transform from ICTC product order `(harmonic component, spin)` to sample AO spin order.

    ``block["ao_order"]`` selects the real-spherical convention of the AO
    indices (which determines how ``ao_local`` indexes physical m-values):

    * ``"pyscf_spherical"`` (also ``"pyscf"``) — PySCF's ``gto.cart2sph(l)`` row order:
      m = -l..+l, but x, y, z for p.
    * ``"openmx_real"`` — OpenMX / DeepH-E3 datasets. Tabulated by
      :data:`_OPENMX_TO_PYSCF_PERM` (from DeepH-E3's
      ``Us_openmx2wiki``). Wiring uses the **inverse** permutation
      because we need the row that holds the matching m-component.
    * ``"abacus_m_0_pos_neg"`` — ABACUS m-ordering
      ``[0, +1, -1, +2, -2, ...]`` (from
      :func:`ictc_volth.data.abacus.basis.abacus_m_order`).

    Any other name, or none, is refused: a wrong order gives a Hamiltonian
    in another basis that no symmetry check notices.
    """
    ao_indices = list(map(int, block["ao_indices"]))
    spin_indices = list(map(int, block["spin_orbital_indices"]))
    l = int(block.get("l", 0))
    expected = 2 * l + 1
    if len(ao_indices) != expected:
        raise ValueError(f"Expected {expected} AO indices for l={l}, got {len(ao_indices)}")
    nao = infer_nao_from_sample(sample)
    global_to_local = {idx: local for local, idx in enumerate(spin_indices)}
    ao_order = _ao_order(block)
    if ao_order == "openmx":
        orbital_to_ao = openmx_spherical_to_ictd_transform(l, dtype=torch.float64)
    elif ao_order == "abacus":
        orbital_to_ao = abacus_spherical_to_ictd_transform(l, dtype=torch.float64)
    else:
        orbital_to_ao = pyscf_spherical_to_ictd_transform(l, dtype=torch.float64)
    out = torch.zeros(len(spin_indices), expected * 2, dtype=torch.complex128)
    for ao_local, ao_idx in enumerate(ao_indices):
        for ictd_comp in range(expected):
            for ictd_spin in (0, 1):
                product_col = ictd_comp * 2 + ictd_spin
                # ICTC weights are (-1/2,+1/2); AO spin blocks are
                # conventionally (up,down)=(+1/2,-1/2).
                ao_spin = 1 - ictd_spin
                global_idx = int(ao_idx) + (nao if ao_spin == 1 else 0)
                out[global_to_local[global_idx], product_col] = orbital_to_ao[ao_local, ictd_comp]
    return out


def block_coupled_transform(sample: Dict[str, Any], block: Dict[str, Any]) -> torch.Tensor:
    """Return U with `AO_block = U @ coupled_carrier_block`."""
    l = int(block.get("l", 0))
    product_to_ao = _block_ao_to_product_matrix(sample, block)
    embeds = [orbital_spinor_basis(ir, device="cpu", dtype=torch.complex128) for ir in _shell_carriers(l)]
    coupled_to_product = torch.cat(embeds, dim=-1)
    return (product_to_ao @ coupled_to_product).contiguous()


def _block_transform_key(sample: Dict[str, Any], block: Dict[str, Any]) -> Tuple[Any, ...]:
    return (
        int(infer_nao_from_sample(sample)),
        int(block.get("l", 0)),
        tuple(int(idx) for idx in block["ao_indices"]),
        tuple(int(idx) for idx in block["spin_orbital_indices"]),
        # Cache must invalidate when the AO convention changes: two
        # importers can produce the same (nao, l, ao_indices) but
        # different ``ao_order``, which drives a different
        # ``_block_ao_to_product_matrix`` output and hence a different
        # ``cached_block_coupled_transform``. Without this field a
        # mid-session ao_order patch (e.g. by a diagnostic script) would
        # silently re-use the stale transform.
        _ao_order(block),
        # Serialized samples from both conventions use the same ao_order.
        ABACUS_AO_CONVENTION,
    )


def _coupled_transform_cache(sample: Dict[str, Any]) -> Dict[Tuple[Any, ...], torch.Tensor]:
    cache = sample.get("_coupled_transform_cache")
    if cache is None:
        cache = {}
        sample["_coupled_transform_cache"] = cache
    return cache


def cached_block_coupled_transform(
    sample: Dict[str, Any],
    block: Dict[str, Any],
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Cached `coupled -> AO` block transform for repeated shell-pair predictions."""
    base_key = _block_transform_key(sample, block)
    dev = None if device is None else str(torch.device(device))
    dtype_key = None if dtype is None else str(dtype)
    cache_key = base_key + (dev, dtype_key)
    cache = _coupled_transform_cache(sample)
    cached = cache.get(cache_key)
    if cached is not None:
        return cached
    cpu_key = base_key + ("cpu", "torch.complex128")
    cpu_cached = cache.get(cpu_key)
    if cpu_cached is None:
        cpu_cached = block_coupled_transform(sample, block)
        cache[cpu_key] = cpu_cached
    moved = cpu_cached.to(device=device, dtype=dtype)
    cache[cache_key] = moved
    return moved


def warm_coupled_transform_cache(
    sample: Dict[str, Any],
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> None:
    for block in sample.get("basis_blocks", []):
        cached_block_coupled_transform(sample, block, device=device, dtype=dtype)


class DoubleCoverHamiltonianMPNN(nn.Module):
    """HamGNN-style block Hamiltonian head using double-cover O(3) matrix bases."""

    @classmethod
    def from_samples(
        cls,
        samples: Dict[str, Any] | List[Dict[str, Any]],
        *,
        max_l: int | str = "auto",
        **kwargs,
    ) -> "DoubleCoverHamiltonianMPNN":
        resolved_l = infer_max_l_from_samples(samples) if str(max_l).lower() == "auto" else int(max_l)
        return cls(max_l=resolved_l, **kwargs)

    def __init__(
        self,
        *,
        hidden_dim: int = 64,
        num_layers: int = 3,
        radial_basis: int = 16,
        radial_basis_type: str = "bessel",
        cutoff: float = 6.0,
        cutoff_mode: str = "hard",
        max_atomic_number: int = 118,
        max_l: int | str = 1,
        max_coupling_l: int | str | None = "exact",
        block_cutoff: float | None = None,
        path_normalization: str = "none",
        shift_mode: str = "auto",
        equiv_channels: int | None = None,
        pair_mp_layers: int = 2,
        head_mode: str = "operator-mp",
        head_backend: str = "banked",
        operator_mp_layers: int = 2,
        operator_mp_residual_scale: float = 0.1,
        backbone_type: str = "ictd-fusion",
        ictd_fusion_lmax: int | str | None = None,
        reference_layout_contract: str = "authoritative-parity",
        reference_layout_width_overrides: Optional[
            Mapping[str, Mapping[Any, int]]
        ] = None,
        ictd_fusion_channels: int | None = None,
        ictd_fusion_channels_by_l: List[int] | None = None,
        ictd_fusion_product_rank: int | None = None,
        ictd_fusion_cubic_rank: int | None = None,
        ictd_fusion_full_o3_trunk: bool = False,
        ictd_fusion_canonical_o3_trunk: bool = False,
        ictd_fusion_num_interaction: int = 2,
        ictd_fusion_contraction_order: int = 3,
        equivariant_norm: str = "per-l",
        pre_product_equivariant_norm: str | None = None,
        edge_update_mode: str = "multi",
        ictd_fusion_edge_state_route: str = "recurrent",
        ictd_fusion_node_update_style: str = "ictd-product",
        ictd_fusion_exclude_self_loops_from_node_mp: bool = False,
        ictd_fusion_node_interaction_use_edge_state: bool = False,
        ictd_fusion_node_equivariant_gate: bool = False,
        ictd_fusion_final_node_opposite_l1: bool = False,
        ictd_fusion_final_node_carriers: str | None = None,
        ictd_fusion_final_edge_multiplicities: List[int] | None = None,
        ictd_fusion_wide_head_random_init: bool = False,
        ictd_fusion_reference_shared_head_species: bool = False,
        ictd_fusion_reference_direct_head: bool = False,
        ictd_fusion_reference_direct_init_scale: float = 1.0,
        ictd_fusion_reference_shell_multiplicities: List[int] | None = None,
        ictd_fusion_reference_full_o3_refiner: bool = False,
        ictd_fusion_reference_refiner_channels_by_l: List[int] | None = None,
        ictd_fusion_reference_refiner_product_rank: int = 12,
        ictd_fusion_reference_refiner_cubic_rank: int = 6,
        ictd_fusion_edge_equivariant_gate: bool = False,
        ictd_fusion_edge_post_linear: bool = False,
        ictd_fusion_edge_tp_preserve_streams: bool = False,
        ictd_fusion_angular_basis_type: str = "harmonic",
        ictd_fusion_deeph_reference_layout: bool = False,
        ictd_fusion_reference_early_opposite_l1: bool = False,
        ictd_fusion_smooth_cutoff: bool = False,
        ictd_fusion_cutoff_transition_fraction: float = 0.8,
        ictd_fusion_environment_skin_angstrom: float = 0.0,
        ictd_fusion_node_message_transition_fraction: float | None = None,
        ictd_fusion_radial_grids_to_environment: bool = False,
        ictd_fusion_distance_basis: int = 64,
        ictd_pair_carrier_residual: bool = False,
        species_list: List[int] | None = None,
        head_hidden_dim: int | None = None,
        head_style: str = "banked",
        head_path_emb_dim: int = 32,
        matrix_basis_normalization: str = "unit",
        operator_coupling_basis: str = "auto",
        head_shift_scale: bool = False,
        head_shift_scale_use_shift: bool = True,
        head_shift_scale_coarse_n: bool = False,
        head_shift_scale_per_path: bool = False,
        head_shell_specialization: bool = False,
        head_shell_index_mode: str = "absolute",
        head_shell_max_multiplicity: int = 8,
        head_onsite_self_tp: bool = False,
        head_onsite_hermitize: bool = False,
        ictd_fusion_node_readout_mode: str = "fusion-mix",
        head_onsite_source: str = "node_equiv",
        post_backbone_edge_mp_layers: int = 0,
        use_pre_product_norm: bool = True,
        backbone_max_l: int | None = None,
        use_opposite_parity: bool = False,
    ):
        super().__init__()
        # Full-O(3) mode keeps the physical AO shell decomposition unchanged
        # and instead propagates independent geometric (l, parity) carriers.
        # The operator head later selects parity (-1)^(l_row+l_col) for every
        # rank k.  The default canonical-only path stays checkpoint-compatible.
        self.use_opposite_parity = bool(use_opposite_parity)
        self.cutoff_mode = str(cutoff_mode)
        if self.cutoff_mode not in {"hard", "full-aij"}:
            raise ValueError(
                "cutoff_mode must be 'hard' or 'full-aij', "
                f"got {cutoff_mode!r}"
            )
        self.ictd_fusion_deeph_reference_layout = bool(
            ictd_fusion_deeph_reference_layout
        )
        self.reference_layout_contract = str(
            reference_layout_contract
        ).strip().lower()
        if self.reference_layout_contract not in {
            "authoritative-parity",
            "scalable",
        }:
            raise ValueError(
                "reference_layout_contract must be 'authoritative-parity' "
                "or 'scalable'"
            )
        self.reference_layout_width_overrides: Dict[str, Dict[Any, int]] = {}
        if reference_layout_width_overrides is not None:
            if not isinstance(reference_layout_width_overrides, Mapping):
                raise TypeError(
                    "reference_layout_width_overrides must be a mapping"
                )
            allowed = {
                "mid_widths",
                "final_node_widths",
                "final_edge_widths",
            }
            unknown = set(map(str, reference_layout_width_overrides)) - allowed
            if unknown:
                raise ValueError(
                    "reference_layout_width_overrides supports only "
                    f"{sorted(allowed)}; got {sorted(unknown)}"
                )
            # ``model_config`` serializes the absence of overrides as an
            # empty mapping.  Reloading that authoritative Reference model
            # must remain a no-op; only a nonempty override actually selects
            # the scalable layout contract.
            if (
                reference_layout_width_overrides
                and self.reference_layout_contract != "scalable"
            ):
                raise ValueError(
                    "reference_layout_width_overrides require the "
                    "scalable layout contract"
                )
            def _carrier_table(value: Any) -> Dict[Any, int]:
                table: Dict[Any, int] = {}
                for carrier, width in dict(value).items():
                    parts = [int(x) for x in str(carrier).split(",")]
                    if len(parts) != 2:
                        raise ValueError(
                            "carrier keys must be 'l,parity' strings or "
                            "(l, parity) tuples"
                        )
                    table[tuple(parts)] = int(width)
                return table

            if reference_layout_width_overrides:
                self.reference_layout_width_overrides = {
                    str(key): _carrier_table(value)
                    for key, value in reference_layout_width_overrides.items()
                }
        self.ictd_fusion_full_o3_trunk = bool(ictd_fusion_full_o3_trunk)
        self.ictd_fusion_canonical_o3_trunk = bool(
            ictd_fusion_canonical_o3_trunk
        )
        self.ictd_fusion_final_node_carriers = (
            ""
            if ictd_fusion_final_node_carriers is None
            else str(ictd_fusion_final_node_carriers).strip().lower()
        )
        self.ictd_fusion_channels_by_l = (
            None
            if ictd_fusion_channels_by_l is None
            else [int(value) for value in ictd_fusion_channels_by_l]
        )
        self.ictd_fusion_product_rank = (
            None
            if ictd_fusion_product_rank is None
            else int(ictd_fusion_product_rank)
        )
        self.ictd_fusion_cubic_rank = (
            None
            if ictd_fusion_cubic_rank is None
            else int(ictd_fusion_cubic_rank)
        )
        if self.ictd_fusion_full_o3_trunk and not self.use_opposite_parity:
            raise ValueError(
                "ictd_fusion_full_o3_trunk=True requires use_opposite_parity=True"
            )
        if (
            self.ictd_fusion_canonical_o3_trunk
            and not self.ictd_fusion_full_o3_trunk
        ):
            raise ValueError(
                "ictd_fusion_canonical_o3_trunk=True requires "
                "ictd_fusion_full_o3_trunk=True"
            )
        if (
            self.ictd_fusion_full_o3_trunk
            and self.ictd_fusion_deeph_reference_layout
        ):
            raise ValueError(
                "full-O(3) Fusion and the DeepH reference layout are "
                "distinct backbones and cannot both be enabled"
            )
        self.ictd_fusion_reference_early_opposite_l1 = bool(
            ictd_fusion_reference_early_opposite_l1
        )
        self.ictd_fusion_smooth_cutoff = bool(
            ictd_fusion_smooth_cutoff
        )
        self.ictd_fusion_cutoff_transition_fraction = float(
            ictd_fusion_cutoff_transition_fraction
        )
        if (
            not math.isfinite(self.ictd_fusion_cutoff_transition_fraction)
            or not 0.0 <= self.ictd_fusion_cutoff_transition_fraction < 1.0
        ):
            raise ValueError(
                "ictd_fusion_cutoff_transition_fraction must satisfy "
                "0 <= value < 1, got "
                f"{ictd_fusion_cutoff_transition_fraction}"
            )
        self.ictd_fusion_environment_skin_angstrom = float(
            ictd_fusion_environment_skin_angstrom
        )
        if (
            not math.isfinite(self.ictd_fusion_environment_skin_angstrom)
            or self.ictd_fusion_environment_skin_angstrom < 0.0
        ):
            raise ValueError(
                "ictd_fusion_environment_skin_angstrom must be finite and "
                f"nonnegative, got {ictd_fusion_environment_skin_angstrom}"
            )
        self.ictd_fusion_node_message_transition_fraction = (
            None
            if ictd_fusion_node_message_transition_fraction is None
            else float(ictd_fusion_node_message_transition_fraction)
        )
        self.ictd_fusion_radial_grids_to_environment = bool(
            ictd_fusion_radial_grids_to_environment
        )
        self.ictd_fusion_distance_basis = int(ictd_fusion_distance_basis)
        if (
            self.ictd_fusion_node_message_transition_fraction is not None
            or self.ictd_fusion_radial_grids_to_environment
            or self.ictd_fusion_distance_basis != 64
        ) and not self.ictd_fusion_deeph_reference_layout:
            raise ValueError(
                "ictd_fusion_node_message_transition_fraction, "
                "ictd_fusion_radial_grids_to_environment and "
                "ictd_fusion_distance_basis are options of the "
                "Reference backbone (ictd_fusion_deeph_reference_layout)"
            )
        if self.ictd_fusion_deeph_reference_layout and not self.use_opposite_parity:
            raise ValueError(
                "ictd_fusion_deeph_reference_layout=True requires "
                "use_opposite_parity=True"
            )
        if (
            self.ictd_fusion_reference_early_opposite_l1
            and not self.ictd_fusion_deeph_reference_layout
        ):
            raise ValueError(
                "ictd_fusion_reference_early_opposite_l1=True requires "
                "ictd_fusion_deeph_reference_layout=True"
            )
        self.ictd_fusion_final_edge_multiplicities = (
            None
            if ictd_fusion_final_edge_multiplicities is None
            else [int(v) for v in ictd_fusion_final_edge_multiplicities]
        )
        self.ictd_fusion_wide_head_random_init = bool(
            ictd_fusion_wide_head_random_init
        )
        self.ictd_fusion_reference_shared_head_species = bool(
            ictd_fusion_reference_shared_head_species
        )
        self.ictd_fusion_reference_direct_head = bool(
            ictd_fusion_reference_direct_head
        )
        # The exact Reference head can contract all of its fixed CG basis
        # rows for one (l_row, l_col) group in a single matrix multiply.  Keep
        # the legacy slice implementation reachable for numerical audits.
        self._reference_direct_flat_contraction_enabled = True
        if (
            self.ictd_fusion_smooth_cutoff
            and not self.ictd_fusion_reference_direct_head
        ):
            raise ValueError(
                "ictd_fusion_smooth_cutoff=True requires the direct "
                "double-cover O(3) Hamiltonian head"
            )
        if self.ictd_fusion_environment_skin_angstrom > 0.0:
            if self.cutoff_mode != "full-aij":
                raise ValueError(
                    "ictd_fusion_environment_skin_angstrom requires "
                    "cutoff_mode='full-aij'"
                )
            if not self.ictd_fusion_smooth_cutoff:
                raise ValueError(
                    "ictd_fusion_environment_skin_angstrom requires the C2 "
                    "direct prediction cutoff"
                )
            if not (
                self.ictd_fusion_deeph_reference_layout
                or self.ictd_fusion_full_o3_trunk
            ):
                raise ValueError(
                    "the C2 full-Aij environment shell is implemented only "
                    "for the Reference and full-O(3) Fusion backbones"
                )
        self.ictd_fusion_reference_full_o3_refiner = bool(
            ictd_fusion_reference_full_o3_refiner
        )
        resolved_reference_refiner_channels = (
            [16, 16, 12, 8, 4]
            if ictd_fusion_reference_refiner_channels_by_l is None
            else [
                int(value)
                for value in ictd_fusion_reference_refiner_channels_by_l
            ]
        )
        if len(resolved_reference_refiner_channels) != 5 or any(
            value < 1 for value in resolved_reference_refiner_channels
        ):
            raise ValueError(
                "ictd_fusion_reference_refiner_channels_by_l must contain "
                "five positive widths for l=0..4, got "
                f"{resolved_reference_refiner_channels}"
            )
        self.ictd_fusion_reference_refiner_channels_by_l = (
            resolved_reference_refiner_channels
        )
        self.ictd_fusion_reference_refiner_product_rank = int(
            ictd_fusion_reference_refiner_product_rank
        )
        self.ictd_fusion_reference_refiner_cubic_rank = int(
            ictd_fusion_reference_refiner_cubic_rank
        )
        if self.ictd_fusion_reference_refiner_product_rank < 1:
            raise ValueError(
                "ictd_fusion_reference_refiner_product_rank must be positive"
            )
        if self.ictd_fusion_reference_refiner_cubic_rank < 1:
            raise ValueError(
                "ictd_fusion_reference_refiner_cubic_rank must be positive"
            )
        # Preserve the historical DeepH-reference atomic-wide route while
        # allowing the new full-O(3) Fusion to opt into the same topology via
        # its explicit direct-head flag.  Using only the new flag here would
        # silently change legacy reference-layout runs that use the learned
        # CG projection instead of the fixed target-copy decoder.
        self._uses_atomic_wide_head = bool(
            self.ictd_fusion_deeph_reference_layout
            or self.ictd_fusion_reference_direct_head
        )
        self.ictd_fusion_reference_direct_init_scale = float(
            ictd_fusion_reference_direct_init_scale
        )
        requested_physical_max_l = (
            1 if str(max_l).lower() == "auto" else int(max_l)
        )
        if ictd_fusion_reference_shell_multiplicities is None:
            # Historical Bi2Te3 direct-head layout.  Training entry points
            # now pass the dataset-derived values explicitly; this fallback
            # keeps old checkpoint construction stable.
            if (
                self.ictd_fusion_reference_direct_head
                and requested_physical_max_l != 2
            ):
                raise ValueError(
                    "ictd_fusion_reference_shell_multiplicities must be "
                    "explicit for a direct Reference head outside the "
                    "historical physical max_l=2 layout"
                )
            resolved_reference_shell_multiplicities = [3, 2, 2]
        else:
            resolved_reference_shell_multiplicities = [
                int(value)
                for value in ictd_fusion_reference_shell_multiplicities
            ]
        if (
            any(value < 1 for value in resolved_reference_shell_multiplicities)
            or (
                self.ictd_fusion_reference_direct_head
                and len(resolved_reference_shell_multiplicities)
                != requested_physical_max_l + 1
            )
        ):
            raise ValueError(
                "ictd_fusion_reference_shell_multiplicities must contain "
                "one positive maximum for every physical l=0..max_l; got "
                f"{resolved_reference_shell_multiplicities}"
            )
        self.ictd_fusion_reference_shell_multiplicities = (
            resolved_reference_shell_multiplicities
        )
        if (
            not math.isfinite(self.ictd_fusion_reference_direct_init_scale)
            or self.ictd_fusion_reference_direct_init_scale < 0.0
        ):
            raise ValueError(
                "ictd_fusion_reference_direct_init_scale must be finite and "
                "non-negative, "
                f"got {ictd_fusion_reference_direct_init_scale}"
            )
        if (
            self.ictd_fusion_reference_shared_head_species
            and not self.ictd_fusion_deeph_reference_layout
        ):
            raise ValueError(
                "ictd_fusion_reference_shared_head_species=True requires "
                "ictd_fusion_deeph_reference_layout=True"
            )
        if (
            self.ictd_fusion_reference_direct_head
            and not (
                self.ictd_fusion_deeph_reference_layout
                or self.ictd_fusion_full_o3_trunk
            )
        ):
            raise ValueError(
                "ictd_fusion_reference_direct_head=True requires either "
                "the DeepH reference layout or the full-O(3) Fusion trunk"
            )
        if (
            self.ictd_fusion_reference_full_o3_refiner
            and not self.ictd_fusion_deeph_reference_layout
        ):
            raise ValueError(
                "ictd_fusion_reference_full_o3_refiner=True requires the "
                "DeepH reference layout"
            )
        if (
            self.ictd_fusion_reference_full_o3_refiner
            and not self.ictd_fusion_reference_direct_head
        ):
            raise ValueError(
                "ictd_fusion_reference_full_o3_refiner=True requires the "
                "reference direct head"
            )
        if (
            self.ictd_fusion_reference_direct_head
            and str(head_shell_index_mode) != "within-l"
        ):
            raise ValueError(
                "The DeepH direct head requires head_shell_index_mode='within-l'"
            )
        if (
            self.ictd_fusion_final_edge_multiplicities is not None
            and str(head_style) != "cg-only"
        ):
            raise ValueError(
                "target-multiplicity final edge readout currently requires "
                "head_style='cg-only'"
            )
        self.radial_basis_type = str(radial_basis_type).lower()
        if self.radial_basis_type not in {"bessel", "gaussian"}:
            raise ValueError(
                "radial_basis_type must be 'bessel' or 'gaussian', got "
                f"{radial_basis_type!r}"
            )
        if self.cutoff_mode == "full-aij" and self.radial_basis_type != "gaussian":
            raise ValueError(
                "cutoff_mode='full-aij' requires radial_basis_type='gaussian'"
            )
        self.ictd_pair_carrier_residual = bool(ictd_pair_carrier_residual)
        if self.ictd_pair_carrier_residual and not self.use_opposite_parity:
            raise ValueError(
                "ictd_pair_carrier_residual=True requires "
                "use_opposite_parity=True"
            )
        if path_normalization not in {"path", "none"}:
            raise ValueError(f"path_normalization must be 'path' or 'none', got {path_normalization!r}")
        if matrix_basis_normalization not in {"unit", "component"}:
            raise ValueError(
                "matrix_basis_normalization must be 'unit' or 'component', "
                f"got {matrix_basis_normalization!r}"
            )
        self.matrix_basis_normalization = str(matrix_basis_normalization)
        requested_operator_coupling_basis = str(
            operator_coupling_basis
        ).strip().lower()
        if requested_operator_coupling_basis not in {
            "auto", "orbital-spin", "spinor-pair",
        }:
            raise ValueError(
                "operator_coupling_basis must be 'auto', 'orbital-spin', "
                f"or 'spinor-pair', got {operator_coupling_basis!r}"
            )
        # The historical direct reference head is already an integer
        # orbital-rank x spin-operator-rank (L x S_op, S_op=0/1) decoder.
        # All other heads historically use the jj-coupled double-cover
        # matrix basis.  ``auto`` preserves both behaviours exactly while
        # the explicit ``spinor-pair`` choice makes the direct head a clean
        # basis-coordinate ablation with the same trunk, paths and readout
        # parameter count.
        self.requested_operator_coupling_basis = (
            requested_operator_coupling_basis
        )
        self.operator_coupling_basis = (
            "orbital-spin"
            if (
                requested_operator_coupling_basis == "auto"
                and self.ictd_fusion_reference_direct_head
            )
            else (
                "spinor-pair"
                if requested_operator_coupling_basis == "auto"
                else requested_operator_coupling_basis
            )
        )
        if (
            self.operator_coupling_basis == "orbital-spin"
            and not self.ictd_fusion_reference_direct_head
        ):
            raise ValueError(
                "operator_coupling_basis='orbital-spin' currently requires "
                "ictd_fusion_reference_direct_head=True because its fixed "
                "basis spans the complete shell-pair block"
            )
        if head_mode not in {"operator-mp", "direct"}:
            raise ValueError(f"head_mode must be 'operator-mp' or 'direct', got {head_mode!r}")
        if head_backend not in {"banked", "legacy"}:
            raise ValueError(f"head_backend must be 'banked' or 'legacy', got {head_backend!r}")
        if head_style not in {"banked", "shared", "cg-only"}:
            raise ValueError(f"head_style must be 'banked' or 'shared', got {head_style!r}")
        self.head_style = str(head_style)
        self.head_path_emb_dim = int(head_path_emb_dim)
        if head_shell_index_mode not in {"absolute", "within-l"}:
            raise ValueError(
                "head_shell_index_mode must be 'absolute' or 'within-l', "
                f"got {head_shell_index_mode!r}"
            )
        self.head_shell_index_mode = str(head_shell_index_mode)
        self.head_shell_max_multiplicity = int(head_shell_max_multiplicity)
        if self.head_shell_max_multiplicity < 1:
            raise ValueError(
                "head_shell_max_multiplicity must be positive, got "
                f"{head_shell_max_multiplicity}"
            )
        if backbone_type not in {"lightweight", "ictd-fusion"}:
            raise ValueError(
                f"backbone_type must be 'lightweight' or 'ictd-fusion', got {backbone_type!r}"
            )
        if self.cutoff_mode == "full-aij" and backbone_type != "ictd-fusion":
            raise ValueError(
                "cutoff_mode='full-aij' currently requires "
                "backbone_type='ictd-fusion'"
            )
        if self.use_opposite_parity and backbone_type != "ictd-fusion":
            raise ValueError(
                "use_opposite_parity=True currently requires "
                "backbone_type='ictd-fusion'; the lightweight backbone does "
                "not emit parity-resolved post-edge carriers"
            )
        if str(max_l).lower() == "auto":
            max_l = 1
        self.max_l = int(max_l)
        if self.max_l < 0:
            raise ValueError(f"max_l must be non-negative, got {max_l}")
        if self.ictd_fusion_reference_direct_head and self.max_l not in {2, 3}:
            raise ValueError(
                "The DeepH direct head supports the historical physical "
                "max_l=2 layout or the explicit Reference-f max_l=3 extension"
            )
        if max_coupling_l is None or str(max_coupling_l).lower() == "exact":
            self.max_coupling_l = None
        else:
            self.max_coupling_l = int(max_coupling_l)
            if self.max_coupling_l < 0:
                raise ValueError(f"max_coupling_l must be non-negative, got {max_coupling_l}")
        if (
            self.ictd_fusion_reference_direct_head
            and self.max_coupling_l is not None
        ):
            raise ValueError(
                "the native-LS direct Reference decoder requires exact "
                "angular coupling; truncating max_coupling_l would remove "
                "physical matrix-basis sectors"
            )
        self.hidden_dim = int(hidden_dim)
        self.head_hidden_dim = (
            self.hidden_dim if head_hidden_dim is None else int(head_hidden_dim)
        )
        if self.head_hidden_dim < 1:
            raise ValueError(
                f"head_hidden_dim must be positive, got {head_hidden_dim}"
            )
        self.cutoff = float(cutoff)
        self.block_cutoff = None if block_cutoff is None else float(block_cutoff)
        if self.block_cutoff is not None and (
            not math.isfinite(self.block_cutoff) or self.block_cutoff <= 0.0
        ):
            raise ValueError("block_cutoff must be finite and positive")
        if (
            self.ictd_fusion_smooth_cutoff
            and (
                self.block_cutoff is None
                or abs(self.block_cutoff - self.cutoff) > 1.0e-12
            )
        ):
            raise ValueError(
                "smooth prediction cutoff requires block_cutoff == cutoff so "
                "the zero-extended Hamiltonian support closes continuously"
            )
        self.ictd_fusion_environment_cutoff_angstrom = (
            self.cutoff + self.ictd_fusion_environment_skin_angstrom
        )
        self.path_normalization = str(path_normalization)
        self.default_shift_mode = str(shift_mode)
        self.equiv_channels = (
            self.head_hidden_dim if equiv_channels is None else int(equiv_channels)
        )
        self.pair_mp_layers = int(pair_mp_layers)
        if self.pair_mp_layers < 0:
            raise ValueError(f"pair_mp_layers must be non-negative, got {pair_mp_layers}")
        if self.use_opposite_parity and self.pair_mp_layers != 0:
            raise ValueError(
                "use_opposite_parity=True requires pair_mp_layers=0; the "
                "legacy shell-pair recurrent tensor product is keyed only by "
                "k and would merge the two inversion-parity multiplicities"
            )
        self.head_mode = str(head_mode)
        self.head_backend = str(head_backend)
        self.backbone_type = str(backbone_type)
        default_backbone_l = (
            2 * self.max_l + 1 if self.max_coupling_l is None else min(2 * self.max_l + 1, self.max_coupling_l)
        )
        if ictd_fusion_lmax is None or str(ictd_fusion_lmax).lower() == "auto":
            self.max_backbone_l = int(default_backbone_l)
        else:
            self.max_backbone_l = int(ictd_fusion_lmax)
        if self.max_backbone_l < 0:
            raise ValueError(f"ictd_fusion_lmax must be non-negative, got {ictd_fusion_lmax}")
        if (
            self.ictd_fusion_reference_direct_head
            and self.max_backbone_l != 2 * self.max_l + 1
        ):
            raise ValueError(
                "the direct Reference decoder requires ictd_fusion_lmax="
                f"{2 * self.max_l + 1} for physical max_l={self.max_l}, got "
                f"{self.max_backbone_l}"
            )
        if self.ictd_pair_carrier_residual:
            # One bounded-capacity adapter gain per explicit O(3) carrier.
            # Zero init makes enabling the path exactly reproduce the baseline
            # forward, while gradients can selectively open only useful ranks
            # and parities. Production lmax=5 costs just 12 scalar parameters.
            self.pair_carrier_residual_gain = nn.Parameter(
                torch.zeros(self.max_backbone_l + 1, 2)
            )
        else:
            self.register_parameter("pair_carrier_residual_gain", None)
        self.ictd_fusion_channels = self.hidden_dim if ictd_fusion_channels is None else int(ictd_fusion_channels)
        if self.ictd_fusion_channels < 1:
            raise ValueError(f"ictd_fusion_channels must be positive, got {ictd_fusion_channels}")
        self.ictd_fusion_num_interaction = int(ictd_fusion_num_interaction)
        if self.ictd_fusion_num_interaction < 2:
            raise ValueError(
                f"ictd_fusion_num_interaction must be >= 2, got {ictd_fusion_num_interaction}"
            )
        self.ictd_fusion_contraction_order = int(ictd_fusion_contraction_order)
        if self.ictd_fusion_contraction_order < 1:
            raise ValueError(
                "ictd_fusion_contraction_order must be >= 1, "
                f"got {ictd_fusion_contraction_order}"
            )
        self.operator_mp_layers = int(operator_mp_layers)
        if self.operator_mp_layers < 0:
            raise ValueError(f"operator_mp_layers must be non-negative, got {operator_mp_layers}")
        self.operator_mp_residual_scale = float(operator_mp_residual_scale)
        if self.operator_mp_residual_scale < 0.0:
            raise ValueError(
                "operator_mp_residual_scale must be non-negative, "
                f"got {operator_mp_residual_scale}"
            )
        if backbone_max_l is not None and (
            isinstance(backbone_max_l, bool) or int(backbone_max_l) != backbone_max_l
        ):
            raise ValueError(
                f"backbone_max_l must be a whole number, got {backbone_max_l}"
            )
        self.model_config = {
            "hidden_dim": int(hidden_dim),
            "head_hidden_dim": self.head_hidden_dim,
            "num_layers": int(num_layers),
            "radial_basis": int(radial_basis),
            "radial_basis_type": self.radial_basis_type,
            "cutoff": float(cutoff),
            "cutoff_mode": self.cutoff_mode,
            "max_atomic_number": int(max_atomic_number),
            "max_l": self.max_l,
            "max_coupling_l": "exact" if self.max_coupling_l is None else self.max_coupling_l,
            "block_cutoff": self.block_cutoff,
            "path_normalization": self.path_normalization,
            "shift_mode": self.default_shift_mode,
            "equiv_channels": self.equiv_channels,
            "max_backbone_l": self.max_backbone_l,
            "state_condition_dim": ELECTRONIC_STATE_CONDITION_DIM,
            "pair_mp_layers": self.pair_mp_layers,
            "head_mode": self.head_mode,
            "head_backend": self.head_backend,
            "operator_mp_layers": self.operator_mp_layers,
            "operator_mp_residual_scale": self.operator_mp_residual_scale,
            "backbone_type": self.backbone_type,
            "ictd_fusion_lmax": self.max_backbone_l,
            "reference_layout_contract": self.reference_layout_contract,
            "reference_layout_width_overrides": {
                key: {f"{l},{p}": width for (l, p), width in table.items()}
                for key, table in self.reference_layout_width_overrides.items()
            },
            "ictd_fusion_channels": self.ictd_fusion_channels,
            "ictd_fusion_channels_by_l": self.ictd_fusion_channels_by_l,
            "ictd_fusion_product_rank": self.ictd_fusion_product_rank,
            "ictd_fusion_cubic_rank": self.ictd_fusion_cubic_rank,
            "ictd_fusion_full_o3_trunk": self.ictd_fusion_full_o3_trunk,
            "ictd_fusion_canonical_o3_trunk": (
                self.ictd_fusion_canonical_o3_trunk
            ),
            "ictd_fusion_num_interaction": self.ictd_fusion_num_interaction,
            "ictd_fusion_contraction_order": self.ictd_fusion_contraction_order,
            "equivariant_norm": equivariant_norm,
            "pre_product_equivariant_norm": (
                str(equivariant_norm)
                if pre_product_equivariant_norm is None
                else str(pre_product_equivariant_norm)
            ),
            "edge_update_mode": str(edge_update_mode),
            "ictd_fusion_edge_state_route": str(ictd_fusion_edge_state_route),
            "ictd_fusion_exclude_self_loops_from_node_mp": bool(
                ictd_fusion_exclude_self_loops_from_node_mp
            ),
            "ictd_fusion_edge_equivariant_gate": bool(
                ictd_fusion_edge_equivariant_gate
            ),
            "ictd_fusion_edge_post_linear": bool(
                ictd_fusion_edge_post_linear
            ),
            "ictd_fusion_node_interaction_use_edge_state": bool(
                ictd_fusion_node_interaction_use_edge_state
            ),
            "ictd_fusion_node_equivariant_gate": bool(
                ictd_fusion_node_equivariant_gate
            ),
            "ictd_fusion_deeph_reference_layout": bool(
                self.ictd_fusion_deeph_reference_layout
            ),
            "ictd_fusion_reference_early_opposite_l1": bool(
                self.ictd_fusion_reference_early_opposite_l1
            ),
            "ictd_fusion_smooth_cutoff": bool(
                self.ictd_fusion_smooth_cutoff
            ),
            "ictd_fusion_cutoff_transition_fraction": float(
                self.ictd_fusion_cutoff_transition_fraction
            ),
            "ictd_fusion_environment_skin_angstrom": float(
                self.ictd_fusion_environment_skin_angstrom
            ),
            "ictd_fusion_final_node_opposite_l1": bool(
                ictd_fusion_final_node_opposite_l1
            ),
            "ictd_fusion_final_node_carriers": (
                self.ictd_fusion_final_node_carriers
            ),
            "ictd_fusion_final_edge_multiplicities": (
                None
                if ictd_fusion_final_edge_multiplicities is None
                else [int(v) for v in ictd_fusion_final_edge_multiplicities]
            ),
            "ictd_fusion_wide_head_random_init": bool(
                self.ictd_fusion_wide_head_random_init
            ),
            "ictd_fusion_reference_shared_head_species": bool(
                self.ictd_fusion_reference_shared_head_species
            ),
            "ictd_fusion_reference_direct_head": bool(
                self.ictd_fusion_reference_direct_head
            ),
            "explicit_spin_operator_layout": bool(
                self.operator_coupling_basis == "orbital-spin"
            ),
            "ictd_fusion_reference_direct_init_scale": float(
                self.ictd_fusion_reference_direct_init_scale
            ),
            "ictd_fusion_reference_shell_multiplicities": list(
                self.ictd_fusion_reference_shell_multiplicities
            ),
            "ictd_fusion_reference_full_o3_refiner": bool(
                self.ictd_fusion_reference_full_o3_refiner
            ),
            "ictd_fusion_reference_refiner_channels_by_l": list(
                self.ictd_fusion_reference_refiner_channels_by_l
            ),
            "ictd_fusion_reference_refiner_product_rank": int(
                self.ictd_fusion_reference_refiner_product_rank
            ),
            "ictd_fusion_reference_refiner_cubic_rank": int(
                self.ictd_fusion_reference_refiner_cubic_rank
            ),
            "ictd_fusion_edge_tp_preserve_streams": bool(
                ictd_fusion_edge_tp_preserve_streams
            ),
            "ictd_fusion_angular_basis_type": str(
                ictd_fusion_angular_basis_type
            ),
            "ictd_pair_carrier_residual": self.ictd_pair_carrier_residual,
            "head_style": self.head_style,
            "head_path_emb_dim": self.head_path_emb_dim,
            "species_list": list(species_list) if species_list is not None else None,
            "matrix_basis_normalization": self.matrix_basis_normalization,
            "operator_coupling_basis": self.operator_coupling_basis,
            "head_shift_scale": bool(head_shift_scale),
            "head_shift_scale_use_shift": bool(head_shift_scale_use_shift),
            "head_shift_scale_coarse_n": bool(head_shift_scale_coarse_n),
            "head_shift_scale_per_path": bool(head_shift_scale_per_path),
            "head_shell_specialization": bool(head_shell_specialization),
            "head_shell_index_mode": self.head_shell_index_mode,
            "head_shell_max_multiplicity": self.head_shell_max_multiplicity,
            "head_onsite_self_tp": bool(head_onsite_self_tp),
            "head_onsite_hermitize": bool(head_onsite_hermitize),
            "ictd_fusion_node_readout_mode": str(ictd_fusion_node_readout_mode),
            "ictd_fusion_node_update_style": str(
                ictd_fusion_node_update_style
            ),
            "head_onsite_source": str(head_onsite_source),
            "post_backbone_edge_mp_layers": int(post_backbone_edge_mp_layers),
            "use_pre_product_norm": bool(use_pre_product_norm),
            "backbone_max_l": (int(backbone_max_l) if backbone_max_l is not None else None),
            "use_opposite_parity": self.use_opposite_parity,
        }
        # Named only where they are not the defaults: the records of the
        # networks from before these options stay as they are.
        if self.ictd_fusion_node_message_transition_fraction is not None:
            self.model_config["ictd_fusion_node_message_transition_fraction"] = (
                self.ictd_fusion_node_message_transition_fraction
            )
        if self.ictd_fusion_radial_grids_to_environment:
            self.model_config["ictd_fusion_radial_grids_to_environment"] = True
        if self.ictd_fusion_distance_basis != 64:
            self.model_config["ictd_fusion_distance_basis"] = (
                self.ictd_fusion_distance_basis
            )
        # Which feature source feeds the onsite head.
        # - "node_equiv" (default): uses
        #   features["node_equiv"] (fusion_mix output OR per-layer-sum
        #   output depending on ictd_fusion_node_readout_mode).
        # - "edge_equiv_self_loop": MACE-H-aligned, replaces
        #   features["node_equiv"] with per-atom features gathered from
        #   edge_equiv at each atom's self-loop edge index. The
        #   ICTDEdgeUpdateBlock residual chain over L layers gives a
        #   richer per-atom signal than the fusion_mix single-shot
        #   summary. Mirrors MACE-H's unified edge_fea pipeline (where
        #   self-loop edges are how onsite predictions enter).
        # - "concat": both summed. Uses the same channel layout as
        #   node_equiv since both inputs have shape (N, equiv_channels,
        #   2k+1). The head's W_onsite then learns to combine.
        if head_onsite_source not in {
            "node_equiv", "edge_equiv_self_loop", "concat", "edge_neighbor_agg",
        }:
            raise ValueError(
                "head_onsite_source must be 'node_equiv', "
                "'edge_equiv_self_loop', 'concat', or 'edge_neighbor_agg', "
                f"got {head_onsite_source!r}"
            )
        self.head_onsite_source = str(head_onsite_source)
        if (
            str(ictd_fusion_edge_state_route) == "post-only"
            and self.head_onsite_source == "edge_neighbor_agg"
        ):
            raise ValueError(
                "post-only edge state route has no in-loop edge snapshots; "
                "head_onsite_source='edge_neighbor_agg' is unsupported"
            )
        # When the self-loop readout needs edge_equiv at
        # self-loop entries, the backbone MUST include strict
        # ``(i, i, (0,0,0))`` self-loops in its edge set. Default
        # ``_build_full_edges_cached`` excludes them (matching MACE-H
        # "drop self-loop from MP" convention). Without self-loops in
        # the edge set, ``node_equiv_from_self_edge`` gathers from
        # non-existent entries → returns zeros → onsite head input
        # becomes 0 → silently broken. Set the toggle so backbone
        # constructs the right edge set.
        self._needs_self_loop_edges = (
            self.head_onsite_source in {"edge_equiv_self_loop", "concat"}
        )
        # strict-Hermitian projection on onsite
        # blocks at AO-assembly time. See
        # _coupled_operator_blocks_to_packed_prediction for
        # the hook.
        self.head_onsite_hermitize = bool(head_onsite_hermitize)
        # MACE-H aligned per-(species_pair, output_l) shift+scale at the
        # cg-only head's irrep-coefficient level. See
        # :class:`CGOnlyPerLShiftScale` docstring. Buckets are registered
        # lazily by :meth:`register_and_init_shift_scale` (warm-up pass
        # over training data).
        self.head_shift_scale = bool(head_shift_scale)
        # ``head_shift_scale_use_shift`` is plumbed through for CLI
        # compatibility but has no effect on this module: shift is always
        # disabled for k>0 and for odd-parity k=0 pseudoscalars, and enabled
        # only for even-parity k=0 scalars. The flag is retained as an
        # "advanced override" — set to False to skip even the 0e shift,
        # e.g. for sanity comparisons.
        self._head_shift_scale_use_shift = bool(head_shift_scale_use_shift)
        if self.head_shift_scale:
            species_count = (
                len(species_list) if species_list is not None else 1
            )
            self.shift_scale = CGOnlyPerLShiftScale(
                num_species=species_count,
                coarse_n=bool(head_shift_scale_coarse_n),
                per_path=bool(head_shift_scale_per_path),
            )
        else:
            self.shift_scale = None
        # During the warm-up pass, this holds a ``_CoeffStatsAccumulator``
        # so ``_batched_coupled_operator_blocks_for_group`` records each
        # ``coeff_all`` instead of applying ``self.shift_scale``. ``None``
        # everywhere else (training, inference).
        self._coeff_stats_collector: Any = None
        backbone_hidden_dim = (
            self.ictd_fusion_channels
            if self.backbone_type == "ictd-fusion"
            else self.hidden_dim
        )
        backbone_kwargs = {
            "hidden_dim": backbone_hidden_dim,
            "num_layers": int(num_layers),
            "radial_basis": int(radial_basis),
            "radial_basis_type": self.radial_basis_type,
            "cutoff": float(cutoff),
            "cutoff_mode": self.cutoff_mode,
            "max_atomic_number": int(max_atomic_number),
            "max_geometric_l": self.max_backbone_l,
            "equiv_channels": self.equiv_channels,
        }
        if self.backbone_type == "ictd-fusion":
            backbone_class = (
                ICTDDeepHReferenceBackbone
                if self.ictd_fusion_deeph_reference_layout
                else (
                    ICTDFullO3FusionBackbone
                    if self.ictd_fusion_full_o3_trunk
                    else ICTDFusionGeometryBackbone
                )
            )
            reference_backbone_kwargs = (
                {
                    "reference_early_opposite_l1": bool(
                        self.ictd_fusion_reference_early_opposite_l1
                    ),
                    "smooth_cutoff": bool(
                        self.ictd_fusion_smooth_cutoff
                    ),
                    "cutoff_transition_fraction": float(
                        self.ictd_fusion_cutoff_transition_fraction
                    ),
                    "cutoff_transition_fraction": float(
                        self.ictd_fusion_cutoff_transition_fraction
                    ),
                    "environment_skin_angstrom": float(
                        self.ictd_fusion_environment_skin_angstrom
                    ),
                    "node_message_transition_fraction": (
                        self.ictd_fusion_node_message_transition_fraction
                    ),
                    "radial_grids_to_environment": (
                        self.ictd_fusion_radial_grids_to_environment
                    ),
                    "distance_basis": self.ictd_fusion_distance_basis,
                    "layout_contract": self.reference_layout_contract,
                    **{
                        key: value
                        for key, value in (
                            (
                                "mid_widths",
                                self.reference_layout_width_overrides.get(
                                    "mid_widths"
                                ),
                            ),
                            (
                                "final_node_widths_override",
                                self.reference_layout_width_overrides.get(
                                    "final_node_widths"
                                ),
                            ),
                            (
                                "final_edge_widths_override",
                                self.reference_layout_width_overrides.get(
                                    "final_edge_widths"
                                ),
                            ),
                        )
                        if value is not None
                    },
                }
                if self.ictd_fusion_deeph_reference_layout
                else {}
            )
            full_o3_fusion_kwargs = (
                {
                    "channels_by_l": self.ictd_fusion_channels_by_l,
                    "product_rank": self.ictd_fusion_product_rank,
                    "cubic_rank": self.ictd_fusion_cubic_rank,
                    "canonical_trunk": self.ictd_fusion_canonical_o3_trunk,
                    "final_node_carriers": (
                        self.ictd_fusion_final_node_carriers
                    ),
                    "smooth_cutoff": bool(
                        self.ictd_fusion_smooth_cutoff
                    ),
                    "environment_skin_angstrom": float(
                        self.ictd_fusion_environment_skin_angstrom
                    ),
                }
                if self.ictd_fusion_full_o3_trunk
                else {}
            )
            self.backbone = backbone_class(
                **backbone_kwargs,
                num_interaction=self.ictd_fusion_num_interaction,
                save_contraction_order=self.ictd_fusion_contraction_order,
                species_list=list(species_list) if species_list is not None else None,
                equivariant_norm=equivariant_norm,
                pre_product_equivariant_norm=pre_product_equivariant_norm,
                edge_update_mode=str(edge_update_mode),
                edge_state_route=str(ictd_fusion_edge_state_route),
                node_update_style=str(ictd_fusion_node_update_style),
                node_readout_mode=str(ictd_fusion_node_readout_mode),
                exclude_self_loops_from_node_mp=bool(
                    ictd_fusion_exclude_self_loops_from_node_mp
                ),
                node_interaction_use_edge_state=bool(
                    ictd_fusion_node_interaction_use_edge_state
                ),
                node_equivariant_gate=bool(
                    ictd_fusion_node_equivariant_gate
                ),
                final_node_opposite_l1=bool(
                    ictd_fusion_final_node_opposite_l1
                ),
                final_edge_multiplicities=(
                    None
                    if ictd_fusion_final_edge_multiplicities is None
                    else [int(v) for v in ictd_fusion_final_edge_multiplicities]
                ),
                edge_equivariant_gate=bool(
                    ictd_fusion_edge_equivariant_gate
                ),
                edge_post_linear=bool(
                    ictd_fusion_edge_post_linear
                ),
                edge_tp_preserve_streams=bool(
                    ictd_fusion_edge_tp_preserve_streams
                ),
                angular_basis_type=str(
                    ictd_fusion_angular_basis_type
                ),
                post_backbone_edge_mp_layers=int(post_backbone_edge_mp_layers),
                use_pre_product_norm=bool(use_pre_product_norm),
                backbone_max_l=(int(backbone_max_l) if backbone_max_l is not None else None),
                use_opposite_parity=self.use_opposite_parity,
                **full_o3_fusion_kwargs,
                **reference_backbone_kwargs,
            )
            # Flag the backbone to include self-loop edges in its edge set
            # when the self-loop readout needs them.
            self.backbone.include_self_loops_in_edges = bool(self._needs_self_loop_edges)
            # Flag the backbone to run the per-layer neighbor
            # aggregation when ``head_onsite_source == 'edge_neighbor_agg'``.
            self.backbone.enable_neighbor_agg = bool(
                self.head_onsite_source == "edge_neighbor_agg"
            )
        else:
            # ``cutoff_mode`` selects the ictd-fusion-only full-aij path (see
            # the validation above); NodeEdgeBackbone has no such kwarg, so
            # strip it instead of forwarding the shared kwargs dict.
            lightweight_kwargs = {
                key: value
                for key, value in backbone_kwargs.items()
                if key != "cutoff_mode"
            }
            self.backbone = NodeEdgeBackbone(**lightweight_kwargs)
        # Adapters from the backbone's raw outputs into the head's working
        # dims. The fusion backbone now emits the RAW concat of every layer
        # product + gmix; ``head_hidden_dim`` controls how aggressively we
        # compress that into the head's scalar working dim. ``equiv_channels``
        # similarly controls the per-l adapter target. By default these are
        # both equal to ``hidden_dim`` which reproduces the legacy behaviour.
        if self.backbone_type == "ictd-fusion":
            backbone_scalar_in = int(self.backbone.output_scalar_dim)
            backbone_equiv_in = int(self.backbone.output_equiv_dim)
            self.backbone_node_adapter = nn.Linear(backbone_scalar_in, self.head_hidden_dim)
            # edge_attr is NOT raw — it's still hidden_dim-channel (the
            # backbone's scalar mlp output). Adapter just brings it to
            # head_hidden_dim if those differ.
            if self.hidden_dim == self.head_hidden_dim:
                self.backbone_edge_adapter = nn.Identity()
            else:
                self.backbone_edge_adapter = nn.Linear(self.hidden_dim, self.head_hidden_dim)
            # Per-l adapter that brings the raw node_equiv (288 in
            # arch-aligned config) down to equiv_channels.
            self.backbone_node_equiv_adapter = nn.ModuleDict(
                {
                    str(k): nn.Linear(backbone_equiv_in, self.equiv_channels, bias=False)
                    for k in range(self.max_backbone_l + 1)
                }
            )
        else:
            # Non-fusion backbone keeps its legacy contract (node_attr
            # already at hidden_dim, node_equiv already at equiv_channels).
            if self.hidden_dim == self.head_hidden_dim:
                self.backbone_node_adapter = nn.Identity()
                self.backbone_edge_adapter = nn.Identity()
            else:
                self.backbone_node_adapter = nn.Linear(self.hidden_dim, self.head_hidden_dim)
                self.backbone_edge_adapter = nn.Linear(self.hidden_dim, self.head_hidden_dim)
            self.backbone_node_equiv_adapter = None
        self.shell_pair_mp = ShellPairLatentMP(
            hidden_dim=self.head_hidden_dim,
            radial_basis=int(radial_basis),
            max_l=self.max_l,
            max_geometric_l=self.max_backbone_l,
            equiv_channels=self.equiv_channels,
            pair_mp_layers=self.pair_mp_layers,
        )
        # Keep this alias for the block head and older tests/scripts that inspect
        # the radial encoder through the Hamiltonian model.
        self.radial = self.backbone.radial
        self.shift_head = nn.Sequential(
            nn.Linear(self.head_hidden_dim, self.head_hidden_dim),
            nn.SiLU(),
            nn.Linear(self.head_hidden_dim, 1),
        )
        _zero_init_last_linear(self.shift_head)
        pair_dim = 3 * self.head_hidden_dim + radial_basis + 1
        self.operator_mp_gates = nn.ModuleList()
        for _ in range(self.operator_mp_layers):
            gate = nn.Sequential(
                nn.Linear(self.head_hidden_dim, self.head_hidden_dim),
                nn.SiLU(),
                nn.Linear(self.head_hidden_dim, 1),
            )
            _zero_init_last_linear(gate)
            self.operator_mp_gates.append(gate)
        self._operator_mp_plan_cache: Dict[Tuple[Tuple[int, int, int, int], ...], Dict[str, Any]] = {}
        self._operator_mp_gate_lookup_cache: Dict[Tuple[int, int, str], Tuple[torch.Tensor, torch.Tensor, int]] = {}
        self._coupled_path_plan_cache: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._runtime_matrix_basis_cache: Dict[Tuple[str, str, str], torch.Tensor] = {}
        self._path_specs: List[Tuple[int, int, int, int, int, DoubleCoverO3Irrep, DoubleCoverO3Irrep, DoubleCoverO3Irrep]] = []
        self._path_spin_operator_carriers: List[
            SpinOperatorCarrier | None
        ] = []
        pending_keys: List[Tuple[str, int, int]] = []
        # Per-(row_l, col_l) progress logging during the matrix-basis precompute
        # — at lmax=4 + SOC carriers, this loop calls
        # ``build_double_cover_o3_matrix_basis`` hundreds of times and each
        # cold call does a complex128 SVD of a large matrix.
        # Cached results are loaded from disk if available.
        import time as _time
        _path_t0 = _time.perf_counter()
        _verbose = os.environ.get("ICTD_HEAD_PATH_VERBOSE", "1") != "0"
        # Translate the model-level flag into the builder's normalization
        # convention so the basis is normalized BEFORE it lands in the disk
        # cache. Otherwise we'd hit the cache with one convention and patch
        # the tensor in-place here, and a different process can never tell
        # whether the cached entry was changed or raw.
        #   ``"unit"``      — builder returns ``||basis||_F = 1`` ("norm").
        #     This is the DeepH-E3 output-decoder convention:
        #     ``e3TensorDecomp.get_H`` contracts network coefficients with
        #     the raw e3nn Wigner-3j tensor, whose full Frobenius norm is one.
        #     Do not confuse this output basis with the component-normalized
        #     spherical harmonics used inside the message-passing TP.
        #   ``"component"`` — builder returns ``||basis||_F = sqrt(2k+1)``.
        #     This is a useful non-reference ablation, but it changes the
        #     matrix-space gradient scale by output rank and is not the saved
        #     DeepH model's decoder normalization.
        basis_builder_norm = (
            "norm" if self.matrix_basis_normalization == "unit" else "component"
        )
        # AO shells have their physical parity (-1)^l; they must not be
        # duplicated as fictitious opposite-parity orbital carriers.  Full
        # O(3) support belongs in the *geometric coefficient feature* selected
        # for each output path, whose parity is (-1)^(l_r+l_c).  The previous
        # implementation of ``use_opposite_parity`` duplicated row/column
        # carriers here but still fed one canonical ``pair_equiv[k]`` tensor;
        # that added linearly dependent matrix bases without fixing inversion
        # equivariance.  Keep the exact physical AO decomposition for both
        # modes and route parity-aware features in the forward path below.
        carrier_fn = _shell_carriers
        for row_l in range(self.max_l + 1):
            row_carriers = tuple(carrier_fn(row_l))
            for col_l in range(self.max_l + 1):
                col_carriers = tuple(carrier_fn(col_l))
                _pair_t0 = _time.perf_counter()
                _added = 0
                native_decoder_bases = (
                    (
                        _deeph_reference_native_decoder_bases(row_l, col_l)
                        if self.operator_coupling_basis == "orbital-spin"
                        else _spinor_pair_recoupled_decoder_bases(
                            row_l, col_l,
                        )
                    )
                    if self.ictd_fusion_reference_direct_head
                    else None
                )
                native_decoder_carriers = (
                    _deeph_reference_native_decoder_carriers(row_l, col_l)
                    if self.operator_coupling_basis == "orbital-spin"
                    else None
                )
                native_decoder_offsets: Dict[int, int] = {}
                _h_block_parity = 1 if (int(row_l) + int(col_l)) % 2 == 0 else -1
                for row_idx, row_ir in enumerate(row_carriers):
                    for col_idx, col_ir in enumerate(col_carriers):
                        # Reject cross-parity combos that would inject
                        # anti-parity signal into the physical H block.
                        # The check is a no-op when use_opposite_parity=False
                        # (all carriers canonical → product is always
                        # canonical(l_r+l_c) = h_block_parity).
                        if (int(row_ir.parity) * int(col_ir.parity)
                                != _h_block_parity):
                            continue
                        min_k = abs(int(row_ir.two_j) - int(col_ir.two_j)) // 2
                        max_k = (int(row_ir.two_j) + int(col_ir.two_j)) // 2
                        if self.max_coupling_l is not None:
                            max_k = min(max_k, self.max_coupling_l)
                        for k in range(min_k, max_k + 1):
                            out_ir = DoubleCoverO3Irrep(
                                k,
                                2 * k,
                                parity=int(row_ir.parity) * int(col_ir.parity),
                                two_s=0,
                            )
                            if native_decoder_bases is None:
                                basis = build_double_cover_o3_matrix_basis(
                                    row_ir, col_ir, out_ir,
                                    normalization=basis_builder_norm,
                                )
                                spin_operator_carrier = None
                            else:
                                # Preserve the existing deterministic path
                                # keys/channel lookup, but interpret copies of
                                # the same k in DeepH's LS multiplicity basis.
                                # The resulting basis spans the full coupled
                                # block rather than one jj carrier slice.
                                native_offset = native_decoder_offsets.get(k, 0)
                                available = native_decoder_bases.get(k, ())
                                if (
                                    native_offset >= len(available)
                                ):
                                    raise RuntimeError(
                                        "Direct decoder path count is smaller "
                                        "than the enumerated spinor-pair path "
                                        "count for "
                                        f"shell={row_l}x{col_l}, k={k}"
                                    )
                                basis = available[native_offset]
                                spin_operator_carrier = (
                                    None
                                    if native_decoder_carriers is None
                                    else native_decoder_carriers[k][native_offset]
                                )
                                native_decoder_offsets[k] = native_offset + 1
                            if float(basis.abs().max()) == 0.0:
                                continue
                            key = _path_key(row_l, col_l, row_idx, col_idx, k)
                            self._path_specs.append((row_l, col_l, row_idx, col_idx, k, row_ir, col_ir, out_ir))
                            self._path_spin_operator_carriers.append(
                                spin_operator_carrier
                            )
                            pending_keys.append((key, row_l, col_l))
                            self.register_buffer(f"matrix_basis_{key}", basis, persistent=False)
                            _added += 1
                if native_decoder_bases is not None:
                    unused = {
                        int(k): len(values) - native_decoder_offsets.get(int(k), 0)
                        for k, values in native_decoder_bases.items()
                        if len(values) != native_decoder_offsets.get(int(k), 0)
                    }
                    if unused:
                        raise RuntimeError(
                            f"DeepH native decoder has unmatched paths for "
                            f"shell={row_l}x{col_l}: {unused}"
                        )
                    if native_decoder_carriers is not None:
                        unused_carriers = {
                            int(k): len(values) - native_decoder_offsets.get(int(k), 0)
                            for k, values in native_decoder_carriers.items()
                            if len(values) != native_decoder_offsets.get(int(k), 0)
                        }
                        if unused_carriers:
                            raise RuntimeError(
                                "orbital-spin decoder has unmatched explicit "
                                "spin-operator carriers for "
                                f"shell={row_l}x{col_l}: {unused_carriers}"
                            )
                if _added > 0:
                    # Persist new matrix-basis cache entries after each
                    # (row_l, col_l) pair so a kill mid-loop only loses
                    # the in-flight pair, not the whole session.
                    flush_matrix_basis_disk_cache()
                if _verbose:
                    print(
                        f"[head-path] (row_l={row_l}, col_l={col_l}) "
                        f"+{_added} paths in {_time.perf_counter() - _pair_t0:.1f}s "
                        f"(total {len(pending_keys)})",
                        flush=True,
                    )
        if _verbose:
            print(
                f"[head-path] DONE: {len(pending_keys)} paths in "
                f"{_time.perf_counter() - _path_t0:.1f}s",
                flush=True,
            )

        # Banked head parameters: one Parameter per layer for all path keys,
        # gathered via index_select at forward time. Avoids the per-key
        # stack-of-views pattern that creates ~thousands of small
        # SelectBackward edges in the autograd graph.
        self._path_key_to_idx: Dict[str, int] = {key: i for i, (key, _r, _c) in enumerate(pending_keys)}
        if len(self._path_spin_operator_carriers) != len(self._path_specs):
            raise RuntimeError(
                "spin-operator/path specification enumeration is inconsistent"
            )
        spin_operator_paths: Dict[SpinOperatorCarrier, List[int]] = {}
        for path_idx, carrier in enumerate(self._path_spin_operator_carriers):
            if carrier is not None:
                spin_operator_paths.setdefault(carrier, []).append(path_idx)
        self._spin_operator_paths_by_carrier: Dict[
            SpinOperatorCarrier, Tuple[int, ...]
        ] = {
            carrier: tuple(indices)
            for carrier, indices in spin_operator_paths.items()
        }
        if self.shift_scale is not None:
            if len(self._path_specs) != len(pending_keys):
                raise RuntimeError("path specification/key enumeration is inconsistent")
            self.shift_scale.configure_paths(
                [key for key, _r, _c in pending_keys],
                [
                    (int(spec[0]), int(spec[1]), int(spec[4]))
                    for spec in self._path_specs
                ],
            )
        # ``_path_key_indices`` is hit thousands of times per forward; cache
        # the (keys_tuple → tensor) conversion so we don't allocate+memcpy a
        # fresh tensor each call.
        self._path_key_indices_cache: Dict[Tuple[Tuple[str, ...], str], torch.Tensor] = {}
        n_keys = len(pending_keys)
        # Build path → output-l grouping (used by cg-only head, and useful
        # diagnostically for any head_style).
        paths_by_out_l: Dict[int, List[int]] = {}
        path_idx_in_out_l: Dict[int, int] = {}
        for global_idx, spec in enumerate(self._path_specs):
            _row_l, _col_l, _row_idx, _col_idx, k_out, _row_ir, _col_ir, _out_ir = spec
            bucket = paths_by_out_l.setdefault(int(k_out), [])
            path_idx_in_out_l[global_idx] = len(bucket)
            bucket.append(global_idx)
        self._paths_by_out_l: Dict[int, List[int]] = paths_by_out_l
        self._path_idx_in_out_l: Dict[int, int] = path_idx_in_out_l

        if self.head_style == "cg-only":
            # DeepH-E3-style: no scalar amp × Y_k pathway, no per-path
            # MLP, no per-path log scale. Just two shared-per-l Linear
            # projections (one for onsite atom features, one for offsite
            # pair features) — channel mixing only, equivariance via the
            # untouched (2k+1) index. ``matrix_basis`` does the double
            # cover decoding (same as before).
            self.path_heads = None
            self.onsite_heads = None
            self.path_equiv_mix = None
            self.onsite_equiv_mix = None
            self.path_log_scales = None
            self.reference_direct_readout: nn.Module | None = None
            self.reference_direct_full_o3_refiner: nn.Module | None = None
            self._reference_direct_complex_widths: Dict[Carrier, int] = {}
            self._reference_direct_targets_by_carrier: Dict[
                Carrier, Tuple[Tuple[int, int, int], ...]
            ] = {}
            # The direct readout is produced once per atomic edge, while the
            # AO decoder reuses that edge for many shell blocks.  Fixed target
            # affine calibration can therefore be applied on the edge carrier
            # once and skipped in the expanded block head.  Keep a switch for
            # strict fast/slow equivalence audits; production leaves it on.
            self._reference_direct_edge_affine_enabled = True
            self._reference_direct_affine_bank_cache: Dict[
                Tuple[Any, ...], Dict[Carrier, Tuple[torch.Tensor, torch.Tensor]]
            ] = {}
            if self.ictd_fusion_reference_direct_head:
                # DeepH's spinful net_out is ``[all real copies | all
                # imaginary copies]``.  Its lin_edge maps the final carrier
                # multiplicities to those target copies once per atomic
                # edge, after which e3TensorDecomp is fixed.  Reproduce that
                # topology with one real channel Linear per exact (l,p)
                # carrier and a static target-copy lookup below.
                carrier_input_widths = dict(
                    getattr(
                        self.backbone,
                        "final_edge_widths",
                        ICTDDeepHReferenceBackbone.FINAL_EDGE_WIDTHS,
                    )
                )
                # Species sharing happens before net_out construction, so
                # every complex target copy is indexed by the physical CG
                # path and the maximum shell multiplicities present in this
                # dataset.  Atoms with fewer shells simply never select the
                # unused output slots.
                shell_multiplicity = {
                    l_value: int(
                        self.ictd_fusion_reference_shell_multiplicities[l_value]
                    )
                    for l_value in range(self.max_l + 1)
                }
                channel_map = torch.full(
                    (
                        n_keys,
                        self.head_shell_max_multiplicity,
                        self.head_shell_max_multiplicity,
                    ),
                    -1,
                    dtype=torch.long,
                )
                targets_by_carrier: Dict[
                    Carrier, List[Tuple[int, int, int]]
                ] = {}
                for global_idx, spec in enumerate(self._path_specs):
                    row_l, col_l, _ri, _ci, k_out, _r_ir, _c_ir, _o_ir = spec
                    parity = 1 if (int(row_l) + int(col_l)) % 2 == 0 else -1
                    carrier = (int(k_out), int(parity))
                    for shell_row in range(shell_multiplicity[int(row_l)]):
                        for shell_col in range(shell_multiplicity[int(col_l)]):
                            targets_by_carrier.setdefault(carrier, []).append(
                                (int(global_idx), int(shell_row), int(shell_col))
                            )
                missing_target_carriers = sorted(
                    set(targets_by_carrier).difference(carrier_input_widths)
                )
                if missing_target_carriers:
                    raise ValueError(
                        "direct Reference decoder targets require absent O(3) "
                        "edge carriers: "
                        + ",".join(
                            _format_o3_carrier(carrier)
                            for carrier in missing_target_carriers
                        )
                    )
                carrier_output_widths = {
                    carrier: 2 * len(targets_by_carrier.get(carrier, []))
                    for carrier in carrier_input_widths
                }
                self.reference_direct_readout = _ReferenceCarrierLinear(
                    carrier_input_widths,
                    carrier_output_widths,
                    bias_0e=True,
                )
                if not self.ictd_fusion_wide_head_random_init:
                    for linear in self.reference_direct_readout.linears.values():
                        nn.init.zeros_(linear.weight)
                        if linear.bias is not None:
                            nn.init.zeros_(linear.bias)
                elif self.ictd_fusion_reference_direct_init_scale != 1.0:
                    with torch.no_grad():
                        for linear in self.reference_direct_readout.linears.values():
                            linear.weight.mul_(
                                self.ictd_fusion_reference_direct_init_scale
                            )

                if self.ictd_fusion_reference_full_o3_refiner:
                    rng_state = torch.random.get_rng_state()
                    private_seed = int.from_bytes(
                        hashlib.sha256(
                            rng_state.numpy().tobytes()
                            + b"reference-direct-full-o3-refiner"
                        ).digest()[:8],
                        byteorder="little",
                    ) % (2**63 - 1)
                    try:
                        torch.manual_seed(private_seed)
                        refiner_num_species = (
                            len(sorted({int(value) for value in species_list}))
                            if species_list
                            else int(max_atomic_number) + 1
                        )
                        self.reference_direct_full_o3_refiner = (
                            _ReferenceDirectFullO3Refiner(
                                input_widths=carrier_input_widths,
                                channels_by_l=(
                                    self.ictd_fusion_reference_refiner_channels_by_l
                                ),
                                num_species=refiner_num_species,
                                product_rank=(
                                    self.ictd_fusion_reference_refiner_product_rank
                                ),
                                cubic_rank=(
                                    self.ictd_fusion_reference_refiner_cubic_rank
                                ),
                            )
                        )
                    finally:
                        torch.random.set_rng_state(rng_state)

                for carrier, width in carrier_output_widths.items():
                    targets = targets_by_carrier.get(carrier, [])
                    if int(width) != 2 * len(targets):
                        raise RuntimeError(
                            "DeepH direct-head target-copy count mismatch for "
                            f"carrier={carrier}: final_width={width}, "
                            f"complex_targets={len(targets)}"
                        )
                    self._reference_direct_complex_widths[carrier] = len(targets)
                    self._reference_direct_targets_by_carrier[carrier] = tuple(targets)
                    for channel_idx, (global_idx, shell_row, shell_col) in enumerate(targets):
                        channel_map[global_idx, shell_row, shell_col] = int(channel_idx)
                self.register_buffer(
                    "_reference_direct_channel_map",
                    channel_map,
                    persistent=False,
                )
                self.cg_only_offsite_proj = None
                self.cg_only_onsite_proj = None
            else:
                self.register_buffer(
                    "_reference_direct_channel_map",
                    torch.empty(0, dtype=torch.long),
                    persistent=False,
                )
            # The historical head allocates a separate projection bank per
            # ordered species pair.  DeepH itself does not: its target list
            # shares one ``lin_edge`` across Bi-Bi, Bi-Te, Te-Bi and Te-Te;
            # species dependence is already encoded by the node embedding
            # and species-conditioned residual tensor products.  The
            # richer bank stays the default; the exact shared topology is an
            # explicit option.
            if not self.ictd_fusion_reference_direct_head:
                if (
                    self.ictd_fusion_deeph_reference_layout
                    and self.ictd_fusion_reference_shared_head_species
                ):
                    head_num_species = 1
                else:
                    head_num_species = (
                        len(species_list)
                        if species_list is not None and len(species_list) > 0
                        else 1
                    )
                wide_channels_by_l = (
                    None
                    if self.ictd_fusion_final_edge_multiplicities is None
                    else {
                        l: self.ictd_fusion_final_edge_multiplicities[l]
                        for l in range(len(
                            self.ictd_fusion_final_edge_multiplicities
                        ))
                    }
                )
                self.cg_only_offsite_proj = CGOnlyEquivProjection(
                    paths_by_out_l, self.equiv_channels, path_idx_in_out_l,
                    channels_by_l=wide_channels_by_l,
                    num_species=head_num_species,
                    shell_specialized=bool(head_shell_specialization),
                    max_n=self.head_shell_max_multiplicity,
                )
                if (
                    self.ictd_fusion_final_edge_multiplicities is not None
                    and not self.ictd_fusion_wide_head_random_init
                ):
                    # The target-multiplicity route is trained in standardized
                    # coordinates and the per-path shift already supplies the
                    # target mean.  A normally initialized wide projector emits
                    # O(1) standardized noise, which is immediately expanded by
                    # each path's target RMS.  Zero is the stable affine-readout
                    # initialization for this legacy projection bank.
                    for weight in self.cg_only_offsite_proj.weights.values():
                        nn.init.zeros_(weight)
                    for weight in self.cg_only_offsite_proj.weights_im.values():
                        nn.init.zeros_(weight)
                if self.ictd_fusion_deeph_reference_layout:
                    self.cg_only_onsite_proj = self.cg_only_offsite_proj
                else:
                    self.cg_only_onsite_proj = CGOnlyEquivProjection(
                        paths_by_out_l, self.equiv_channels, path_idx_in_out_l,
                        num_species=head_num_species,
                        shell_specialized=bool(head_shell_specialization),
                        max_n=self.head_shell_max_multiplicity,
                        diagonal_species_only=True,
                    )
            # MACE-H-style node × node self-TP at
            # the head. Enriches the *input* to cg_only_onsite_proj so
            # the same per-l Linear projection sees both ``node_equiv``
            # (linear in h) and ``selfTP(node_equiv, node_equiv)``
            # (quadratic in h). See :class:`OnsiteSelfTpHead`.
            #
            # Only meaningful for ``head_style='cg-only'`` — banked /
            # shared heads have their own onsite_equiv_mix path and a
            # separate scalar-amp pathway.
            if bool(head_onsite_self_tp):
                if self.use_opposite_parity:
                    self.onsite_self_tp = O3OnsiteSelfTpHead(
                        max_l=self.max_backbone_l,
                        channels=self.equiv_channels,
                    )
                else:
                    self.onsite_self_tp = OnsiteSelfTpHead(
                        max_l=self.max_backbone_l,
                        channels=self.equiv_channels,
                    )
            else:
                self.onsite_self_tp = None
        else:
            self.reference_direct_readout = None
            self.reference_direct_full_o3_refiner = None
            self._reference_direct_complex_widths = {}
            self.register_buffer(
                "_reference_direct_channel_map",
                torch.empty(0, dtype=torch.long),
                persistent=False,
            )
            self.cg_only_offsite_proj = None
            self.cg_only_onsite_proj = None
            self.onsite_self_tp = None
            if self.head_style == "shared":
                self.path_heads = SharedScalarHead(
                    n_keys, pair_dim, self.head_hidden_dim,
                    path_emb_dim=self.head_path_emb_dim,
                )
                self.onsite_heads = SharedScalarHead(
                    n_keys, self.head_hidden_dim, self.head_hidden_dim,
                    path_emb_dim=self.head_path_emb_dim,
                )
            else:
                self.path_heads = BankedScalarHead(n_keys, pair_dim, self.head_hidden_dim)
                self.onsite_heads = BankedScalarHead(n_keys, self.head_hidden_dim, self.head_hidden_dim)
            self.path_equiv_mix = BankedLinear(
                n_keys, self.equiv_channels, 1, bias=False, zero_init=True,
            )
            self.onsite_equiv_mix = BankedLinear(
                n_keys, self.equiv_channels, 1, bias=False, zero_init=True,
            )
            self.path_log_scales = nn.Parameter(torch.zeros(n_keys))

        group_counts: Dict[Tuple[int, int], int] = {}
        for _key, row_l, col_l in pending_keys:
            group_counts[(row_l, col_l)] = group_counts.get((row_l, col_l), 0) + 1
        path_norms = torch.empty(n_keys, dtype=torch.get_default_dtype())
        for i, (_key, row_l, col_l) in enumerate(pending_keys):
            path_norms[i] = (
                1.0 if self.path_normalization == "none"
                else float(group_counts[(row_l, col_l)]) ** -0.5
            )
        self.register_buffer("path_norms", path_norms, persistent=False)
        # Per-path local index within its output-l bucket — used by
        # ``head_style='cg-only'`` to index into the shared per-l weight
        # matrix on the GPU without a host-side dict lookup.
        local_idx_in_l = torch.tensor(
            [int(path_idx_in_out_l[i]) for i in range(n_keys)],
            dtype=torch.long,
        )
        self.register_buffer("_path_local_idx_in_l_buf", local_idx_in_l, persistent=False)
        if str(equivariant_norm) == "shared":
            # No norm of another kind may stay on the way to the matrix: it
            # would enlarge the rounding noise the shared one leaves small.
            others = sorted(
                name for name, module in self.named_modules()
                if "Norm" in type(module).__name__
                and type(module) not in (_ReferenceCarrierSharedNorm, nn.LayerNorm)
            )
            if others:
                raise ValueError(
                    "equivariant_norm='shared' is not implemented for "
                    f"{', '.join(others)}"
                )

    def spin_operator_path_layout(self) -> Tuple[Dict[str, int], ...]:
        """Return the explicit LS-coupled spin semantics of decoder paths.

        The integer-O(3) geometry trunk is intentionally spinless.  This
        boundary layout identifies how each learned total-J coefficient is
        decoded into the spin-scalar or Pauli-vector part of the one-body
        Hamiltonian.  Returning plain integers keeps the metadata portable in
        logs/checkpoint tooling while ``spin_rank`` gives the physical
        ``S_op`` directly (0 or 1 for a spin-1/2 one-body operator).
        """

        layout: List[Dict[str, int]] = []
        for path_index, (spec, carrier) in enumerate(
            zip(self._path_specs, self._path_spin_operator_carriers)
        ):
            if carrier is None:
                continue
            row_l, col_l, row_idx, col_idx, total_j, *_rest = spec
            orbital_l, two_s_op, two_j, parity = carrier
            layout.append(
                {
                    "path_index": int(path_index),
                    "row_l": int(row_l),
                    "col_l": int(col_l),
                    "row_copy": int(row_idx),
                    "col_copy": int(col_idx),
                    "orbital_l": int(orbital_l),
                    "two_s_op": int(two_s_op),
                    "spin_rank": int(two_s_op) // 2,
                    "two_j": int(two_j),
                    "total_j": int(total_j),
                    "parity": int(parity),
                }
            )
        return tuple(layout)

    def _runtime_matrix_basis(self, key: str, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        cache_key = (str(key), str(device), str(dtype))
        cached = self._runtime_matrix_basis_cache.get(cache_key)
        if cached is not None:
            return cached
        basis = self.get_buffer(f"matrix_basis_{key}").to(device=device, dtype=dtype)
        self._runtime_matrix_basis_cache[cache_key] = basis
        return basis

    def _cached_slice_bases_stack(
        self,
        row_l: int,
        col_l: int,
        slice_key: Tuple[int, int, int, int],
        k_val: int,
        path_keys: Tuple[str, ...],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Cached `torch.stack([_runtime_matrix_basis(k) for k in path_keys])`.

        plan["paths_by_slice"] is fixed per (row_l, col_l) and the matrix
        bases are constant buffers, so the stack is reusable across calls.
        """
        cache_key = (
            int(row_l), int(col_l), tuple(slice_key), int(k_val), path_keys,
            str(device), str(dtype),
        )
        cache = getattr(self, "_slice_bases_stack_cache", None)
        if cache is None:
            cache = {}
            self._slice_bases_stack_cache = cache
        cached = cache.get(cache_key)
        if cached is not None:
            return cached
        stacked = torch.stack(
            [self._runtime_matrix_basis(key, device=device, dtype=dtype) for key in path_keys],
            dim=0,
        )
        cache[cache_key] = stacked
        return stacked

    def _cached_slice_spec_idx_t(
        self,
        row_l: int,
        col_l: int,
        slice_key: Tuple[int, int, int, int],
        k_val: int,
        slice_keys: Tuple[str, ...],
        *,
        device: torch.device,
    ) -> torch.Tensor:
        """Cached ``torch.tensor(spec_indices, device=device, dtype=long)``
        used by the slice contraction inside ``_batched_coupled_operator_blocks_for_group``.

        ``spec_indices[i]`` is the position of ``slice_keys[i]`` in
        ``plan["paths_by_k"][k_val]``. Both the plan and the slice_keys are
        determined by (row_l, col_l, slice_key, k_val), so caching this
        tensor avoids the per-step host-to-device memcpy that blocks CUDA
        Graph capture.
        """
        cache_key = (
            int(row_l), int(col_l), tuple(slice_key), int(k_val),
            slice_keys, str(device),
        )
        cache = getattr(self, "_slice_spec_idx_cache", None)
        if cache is None:
            cache = {}
            self._slice_spec_idx_cache = cache
        cached = cache.get(cache_key)
        if cached is not None:
            return cached
        plan = self._coupled_path_plan(int(row_l), int(col_l))
        keys_for_k = [spec["key"] for spec in plan["paths_by_k"][int(k_val)]]
        key_to_pos = {key: idx for idx, key in enumerate(keys_for_k)}
        spec_indices = [key_to_pos[key] for key in slice_keys]
        idx_t = torch.tensor(spec_indices, device=device, dtype=torch.long)
        cache[cache_key] = idx_t
        return idx_t

    def _cached_reference_direct_flat_basis(
        self,
        row_l: int,
        col_l: int,
        paths_by_k: Tuple[Tuple[int, Tuple[str, ...]], ...],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Flatten the fixed direct-head CG basis into one GEMM operand."""

        cache_key = (
            int(row_l),
            int(col_l),
            paths_by_k,
            str(device),
            str(dtype),
        )
        cache = getattr(self, "_reference_direct_flat_basis_cache", None)
        if cache is None:
            cache = {}
            self._reference_direct_flat_basis_cache = cache
        cached = cache.get(cache_key)
        if cached is not None:
            return cached
        plan = self._coupled_path_plan(int(row_l), int(col_l))
        row_dim = int(plan["row_dim"])
        col_dim = int(plan["col_dim"])
        full_slice = (0, row_dim, 0, col_dim)
        flattened = []
        for k_val, path_keys in paths_by_k:
            bases = self._cached_slice_bases_stack(
                row_l,
                col_l,
                full_slice,
                int(k_val),
                path_keys,
                device=device,
                dtype=dtype,
            )
            flattened.append(bases.reshape(-1, row_dim * col_dim))
        out = torch.cat(flattened, dim=0).contiguous()
        cache[cache_key] = out
        return out

    def register_and_init_shift_scale(
        self,
        samples: List[Dict[str, Any]],
        *,
        target_kind: str,
        block_cutoff: float | None,
        device: torch.device | None = None,
        stat_pairs_per_sample: int = 2000,
        cache_path: str | None = None,
    ) -> Dict[Tuple[bool, int, int, int], Dict[Tuple[int, int, int, int], int]]:
        """MACE-H-aligned shift_scale init: decompose target matrix blocks
        directly into per-path equivariant coefficients via the inverse of
        the matrix-basis decoding, then seed per-(species_pair, l_row, l_col,
        output_l) scale + (for k=0) shift from the resulting statistics.
        No forward pass through the model — startup is O(N_pairs × matrix_ops),
        seconds rather than minutes.

        Algorithm (per pair)
        --------------------
        1. Coupled-basis project: ``coupled = u_row.conj().T @ H @ u_col``
           where ``u_row``, ``u_col`` are the same SOC-aware carrier-basis
           transforms used in the forward path
           (``cached_block_coupled_transform``). This rotates the AO-basis
           target ``H`` into the (j_row, j_col) coupled representation
           where each sub-block transforms as a fixed pair of irreps.
        2. For each (slice, k) entry in the path plan, gather the bases
           stack ``B`` of shape ``(P, 2k+1, sr, sc)``, flatten to
           ``(P*(2k+1), sr*sc)``, and solve ``B.T @ coeff = coupled[slice]``
           for ``coeff`` via ``torch.linalg.lstsq``. ``coeff`` reshaped to
           ``(P, 2k+1)`` IS exactly what ``coeff_all`` would have been if
           the model had perfectly predicted this pair's target.
        3. Accumulate ``coeff`` values per ``(onsite, k, species_pair)``
           bucket.

        Equivariance: the inverse uses the same fixed equivariant transforms
        as the forward, so per-path coefficients live in the correct irrep
        space. Per-bucket stats then mirror MACE-H's ``get_mean_std_tensor``:
        scale = std of all coefficients in the bucket, shift (k=0 only) =
        mean. Same as the forward-based warm-up output if the model could
        already produce ground-truth predictions.

        ``stat_pairs_per_sample`` caps pairs per sample. ``0`` (default)
        uses every pair, which is now affordable since we skip the forward.
        Set to a small value (e.g. 4000) only if datasets are extreme.

        Must be called BEFORE CUDA Graph capture so buffers are stable.
        """
        import random as _random_local
        import os as _os
        if self.shift_scale is None:
            return {}
        if device is None:
            device = next(self.parameters()).device
        real_dtype = next(self.parameters()).dtype
        cdtype = torch.complex64 if real_dtype == torch.float32 else torch.complex128

        # Compact species mapping: Z -> [0, num_species). Falls back to the
        # shared [0, 0] slot when species_list isn't set (legacy mode).
        species_list = self.model_config.get("species_list")
        if species_list and self.shift_scale.num_species > 1:
            z_to_compact = {int(z): i for i, z in enumerate(sorted(set(int(z) for z in species_list)))}
        else:
            z_to_compact = None

        # Optional disk cache: shift_scale init is determined by the
        # samples + target_kind + block_cutoff + max_n + num_species and
        # (in per-path mode) the exact ordered CG-path signature.  Structural
        # metadata is checked here; the user still owns invalidation if the
        # contents of a same-sized dataset change. It is invariant under
        # model weights / training step. Caching it
        # avoids re-running the lstsq warm-up on every job restart, which
        # is the dominant startup cost for large training datasets.
        # The user owns invalidation by deleting the cache file when
        # samples or config change.
        cache_hit = False
        cache_stats = None
        cache_counts = None
        if cache_path and _os.path.isfile(cache_path):
            try:
                cached = torch.load(cache_path, map_location="cpu", weights_only=False)
                exp_max_n = int(self.shift_scale.max_n)
                exp_num_sp = int(self.shift_scale.num_species)
                exp_per_path = bool(self.shift_scale.per_path)
                cached_per_path = bool(cached.get("per_path", False))
                cached_cutoff = cached.get("block_cutoff", None)
                expected_cutoff = None if block_cutoff is None else float(block_cutoff)
                path_metadata_matches = (
                    not exp_per_path
                    or (
                        int(cached.get("num_paths", -1)) == int(self.shift_scale.num_paths)
                        and tuple(cached.get("path_signature", ()))
                        == tuple(self.shift_scale.path_signature)
                    )
                )
                if (
                    # The targets are projected as U_row† H U_col. Old
                    # statistics lack the signed AO convention tag.
                    cached.get("ao_convention") == ABACUS_AO_CONVENTION
                    and int(cached.get("max_n", -1)) == exp_max_n
                    and int(cached.get("num_species", -1)) == exp_num_sp
                    and bool(cached.get("coarse_n", False)) == bool(self.shift_scale.coarse_n)
                    and cached_per_path == exp_per_path
                    and path_metadata_matches
                    and str(cached.get("target_kind", "")) == str(target_kind)
                    and cached_cutoff == expected_cutoff
                    and int(cached.get("n_samples", -1)) == int(len(samples))
                    and len(cached.get("stats", {})) > 0
                ):
                    cache_stats = cached["stats"]
                    cache_counts = cached.get("counts", {})
                    cache_hit = True
                    print(
                        f"[shift_scale] cache HIT {cache_path}: "
                        f"{len(cache_stats)} buckets, "
                        f"{sum(len(v) for v in cache_stats.values())} slots, "
                        f"skipping {len(samples)}-sample warm-up",
                        flush=True,
                    )
            except Exception as _e:
                print(f"[shift_scale] cache load failed ({_e!r}), recomputing", flush=True)

        if cache_hit:
            stats = cache_stats
        else:
            collector = _CoeffStatsAccumulator(
                num_species=self.shift_scale.num_species,
                per_path=self.shift_scale.per_path,
            )
            was_training = self.training
            self.eval()
            try:
                with torch.no_grad():
                    for sample in samples:
                        self._accumulate_target_coeff_stats(
                            sample,
                            target_kind=target_kind,
                            block_cutoff=block_cutoff,
                            device=device,
                            cdtype=cdtype,
                            z_to_compact=z_to_compact,
                            stat_pairs_per_sample=stat_pairs_per_sample,
                            collector=collector,
                        )
            finally:
                if was_training:
                    self.train()
            stats = collector.to_stats()

        buckets = list(stats.keys())
        if not buckets:
            return {}
        self.shift_scale.register_buckets(buckets, device=device)
        if not self._head_shift_scale_use_shift:
            for bucket_key in list(stats.keys()):
                # bucket_key = (onsite, l_row, l_col, k); index 3 is k
                if int(bucket_key[3]) == 0:
                    for sp_key in list(stats[bucket_key].keys()):
                        stats[bucket_key][sp_key]["mean_re"] = torch.tensor(0.0, dtype=torch.float32)
                        stats[bucket_key][sp_key]["mean_im"] = torch.tensor(0.0, dtype=torch.float32)
        self.shift_scale.init_from_stats(stats)
        out_counts: Dict[Tuple[bool, int, int, int], Dict[Tuple[int, int, int, int], int]] = {}
        if cache_hit and cache_counts is not None:
            # Trust the cached counts (must come from a matching warm-up).
            out_counts = {
                tuple(k): {tuple(sk): int(sv) for sk, sv in v.items()}
                for k, v in cache_counts.items()
            }
        else:
            for bucket_key, per_slot in collector.accum.items():
                out_counts[bucket_key] = {
                    slot_key: int(s["n"]) for slot_key, s in per_slot.items()
                }
            # Persist cache only after a successful compute. Path may be
            # in a directory that doesn't exist yet (e.g. fresh job out dir).
            if cache_path:
                try:
                    cache_dir = _os.path.dirname(cache_path)
                    if cache_dir:
                        _os.makedirs(cache_dir, exist_ok=True)
                    payload = {
                        "stats": stats,
                        "counts": out_counts,
                        "ao_convention": ABACUS_AO_CONVENTION,
                        "max_n": int(self.shift_scale.max_n),
                        "num_species": int(self.shift_scale.num_species),
                        "coarse_n": bool(self.shift_scale.coarse_n),
                        "per_path": bool(self.shift_scale.per_path),
                        "num_paths": int(self.shift_scale.num_paths),
                        "path_signature": tuple(self.shift_scale.path_signature),
                        "target_kind": str(target_kind),
                        "block_cutoff": (
                            None if block_cutoff is None else float(block_cutoff)
                        ),
                        "n_samples": int(len(samples)),
                    }
                    torch.save(payload, cache_path)
                    print(
                        f"[shift_scale] cache SAVED → {cache_path} "
                        f"({len(stats)} buckets, "
                        f"{sum(len(v) for v in stats.values())} slots)",
                        flush=True,
                    )
                except Exception as _e:
                    print(f"[shift_scale] cache save failed ({_e!r})", flush=True)
        return out_counts

    def _accumulate_target_coeff_stats(
        self,
        sample: Dict[str, Any],
        *,
        target_kind: str,
        block_cutoff: float | None,
        device: torch.device,
        cdtype: torch.dtype,
        z_to_compact: Dict[int, int] | None,
        stat_pairs_per_sample: int,
        collector: "_CoeffStatsAccumulator",
    ) -> None:
        """For each (selected) pair in ``sample``: invert matrix-basis on
        the target block and feed per-(onsite, k, species_pair) coefficients
        to ``collector``.

        Pairs are bucketed by ``(row_block_id, col_block_id, same_atom)`` so
        the matmul ``u_row.conj().T @ H_batch @ u_col`` and the lstsq decode
        per slice are batched. ``u_row``/``u_col`` are constants within a
        bucket (they're determined by ``basis_blocks``).
        """
        import random as _random_local

        pairs = select_block_pairs(sample, block_cutoff=block_cutoff)
        target_blocks = target_blocks_from_sample(sample, target_kind, pairs, strict=True)
        n_pairs_total = len(pairs)
        if n_pairs_total == 0:
            return
        Z = sample.get("Z")
        basis_blocks = sample["basis_blocks"]

        # First: bucket ALL pairs by (row_block_id, col_block_id, onsite).
        # Each bucket is one (atom_r, l_r, n_r, atom_c, l_c, n_c, onsite)
        # combination — so to cover every (n_r, n_c) shell-pair we MUST
        # see at least one pair per bucket. Then stratified-sample up to
        # ``stat_pairs_per_sample`` per bucket (or all if 0/larger). This
        # replaces the previous global-random subsample, which silently
        # dropped (n_r, n_c) combinations from the lstsq seed when total
        # pairs >> ``stat_pairs_per_sample``.
        #
        # Fast path: when ``pairs`` is a ``BlockPairsFlat`` we pre-download
        # the per-pair fields with one ``.tolist()`` call each instead of
        # paying one ``.item()`` per field per pair via ``pairs[idx]``
        # (CPU iteration over native Python ints, no CUDA→host round-trip
        # per element).
        buckets_all: Dict[Tuple[int, int, bool], List[int]] = {}
        from ictc_volth.data.schema import BlockPairsFlat as _BPF
        if isinstance(pairs, _BPF):
            row_block_arr = pairs.row_block.tolist()
            col_block_arr = pairs.col_block.tolist()
            row_atom_arr = pairs.row_atom.tolist()
            col_atom_arr = pairs.col_atom.tolist()
            if pairs.periodic:
                # is_zero_shift == all three components are zero.
                is_zero_arr = (pairs.cell_shift == 0).all(dim=1).tolist()
            else:
                is_zero_arr = [True] * n_pairs_total
            for idx in range(n_pairs_total):
                if target_blocks[idx] is None:
                    continue
                onsite = (row_atom_arr[idx] == col_atom_arr[idx]) and is_zero_arr[idx]
                buckets_all.setdefault(
                    (row_block_arr[idx], col_block_arr[idx], onsite), []
                ).append(idx)
        else:
            # Legacy list-of-dict path (kept for non-flat samples).
            for idx in range(n_pairs_total):
                pair = pairs[idx]
                block = target_blocks[idx]
                if block is None:
                    continue
                row_block_id = int(pair["row_block"])
                col_block_id = int(pair["col_block"])
                atom_i = int(pair["row_atom"])
                atom_j = int(pair["col_atom"])
                cell_shift = pair.get("cell_shift")
                onsite = (
                    atom_i == atom_j
                    and is_zero_shift(normalize_cell_shift(cell_shift))
                )
                buckets_all.setdefault((row_block_id, col_block_id, onsite), []).append(idx)

        # Per-bucket subsample: 0 = take all; otherwise cap per bucket.
        buckets: Dict[Tuple[int, int, bool], List[int]] = {}
        rng = _random_local.Random(0)
        for key, idxs in buckets_all.items():
            if stat_pairs_per_sample <= 0 or len(idxs) <= stat_pairs_per_sample:
                buckets[key] = idxs
            else:
                buckets[key] = rng.sample(idxs, stat_pairs_per_sample)

        # Two-phase batched lstsq. Phase 1: per bucket compute slice_flat
        # and bin by (row_l, col_l, slice_key, k_val). Phase 2: one lstsq
        # per bin on the concatenated slice_flat from all buckets in that
        # bin (Bmat is the same per bin so the same QR can solve every
        # bucket simultaneously). This needs one call per bin
        # instead of one per bucket and (slice, k).
        # ``bin_entries`` value: list of
        # (bucket_key, slice_flat (B, S), row_n, col_n, sp_r_int, sp_c_int).
        # ``sp_r``/``sp_c`` are scalars (each bucket has a single fixed
        # row_block_id / col_block_id, so the species is uniform across
        # all pairs in the bucket). Storing them as ints lets Phase 2
        # accumulate per-slot without one ``.item()`` per bucket.
        bin_entries: Dict[
            Tuple[int, int, Tuple[int, int, int, int], int],
            List[Tuple[Tuple[int, int, bool], torch.Tensor, int, int, int, int]],
        ] = {}

        # === Optimisations ===
        # (1) Pre-fetch u_row, u_col for every unique row/col basis-block
        #     ONCE per sample. ``cached_block_coupled_transform`` is
        #     internally cached but the cache *key* construction
        #     (``_block_transform_key`` → ``infer_nao_from_sample`` +
        #     ``tuple(int(idx) for idx in block["ao_indices"])`` etc.)
        #     was firing per-bucket. Hashing by ``id(basis_blocks[i])`` skips that.
        # (2) Group buckets by ``(row_l, col_l)``: all buckets in the
        #     group share the same H shape, plan, and Bmat — so we can
        #     stack all H_batches into one big tensor, do ONE big batched
        #     matmul instead of one per bucket, and slice the
        #     resulting coupled tensor for every (slice, k) once. Saves
        #     per-bucket kernel-launch / ``.to(device)`` overhead.
        # (3) Pre-cache atom_index and species per basis-block id.
        # (4) ``Z`` tolist once.
        Z_list = (
            Z.tolist() if isinstance(Z, torch.Tensor) else list(Z)
            if Z is not None else None
        )
        u_row_h_cache: Dict[int, torch.Tensor] = {}
        u_col_cache: Dict[int, torch.Tensor] = {}
        species_cache: Dict[int, int] = {}
        block_n_cache: Dict[int, int] = {}
        block_l_cache: Dict[int, int] = {}
        for rbid, cbid, _ in buckets:
            if rbid not in u_row_h_cache:
                rb = basis_blocks[rbid]
                u_row_h_cache[rbid] = cached_block_coupled_transform(
                    sample, rb, device=device, dtype=cdtype
                ).conj().T
                block_l_cache[rbid] = int(rb.get("l", 0))
                block_n_cache[rbid] = int(rb.get("n", 0))
                if z_to_compact is not None and Z_list is not None:
                    atom_r = int(rb.get("atom_index", 0))
                    species_cache[rbid] = int(
                        z_to_compact.get(int(Z_list[atom_r]), 0)
                    )
                else:
                    species_cache[rbid] = 0
            if cbid not in u_col_cache:
                cb = basis_blocks[cbid]
                u_col_cache[cbid] = cached_block_coupled_transform(
                    sample, cb, device=device, dtype=cdtype
                )
                block_l_cache[cbid] = int(cb.get("l", 0))
                block_n_cache[cbid] = int(cb.get("n", 0))
                if z_to_compact is not None and Z_list is not None:
                    atom_c = int(cb.get("atom_index", 0))
                    species_cache[cbid] = int(
                        z_to_compact.get(int(Z_list[atom_c]), 0)
                    )
                else:
                    species_cache[cbid] = 0

        # Group buckets by (row_l, col_l) so we can batch the H @ U
        # matmul across all buckets of the same l-pair.
        ll_groups: Dict[Tuple[int, int], List[Tuple[int, int, bool]]] = {}
        for bkey in buckets:
            rbid, cbid, _ = bkey
            ll_groups.setdefault(
                (block_l_cache[rbid], block_l_cache[cbid]), []
            ).append(bkey)

        for (row_l, col_l), bucket_keys in ll_groups.items():
            # Collect per-bucket meta + the index of each pair into the
            # concatenated H stack.
            per_bucket_blocks: List[torch.Tensor] = []
            per_bucket_idx_for_u: List[int] = []
            per_bucket_meta: List[Tuple[Tuple[int, int, bool], int, int, int, int, int]] = []
            u_row_h_per_bucket: List[torch.Tensor] = []
            u_col_per_bucket: List[torch.Tensor] = []
            for bi, bkey in enumerate(bucket_keys):
                rbid, cbid, onsite = bkey
                idxs = buckets[bkey]
                if not idxs:
                    continue
                Bi = len(idxs)
                per_bucket_blocks.extend(target_blocks[i] for i in idxs)
                per_bucket_idx_for_u.extend([len(u_row_h_per_bucket)] * Bi)
                u_row_h_per_bucket.append(u_row_h_cache[rbid])
                u_col_per_bucket.append(u_col_cache[cbid])
                per_bucket_meta.append(
                    (bkey, Bi,
                     block_n_cache[rbid], block_n_cache[cbid],
                     species_cache[rbid], species_cache[cbid])
                )
            if not per_bucket_meta:
                continue

            # ONE stack + ONE H→D for the whole (l_r, l_c) group.
            H_big_cpu = torch.stack(per_bucket_blocks, dim=0)
            H_big = H_big_cpu.to(device=device, dtype=cdtype)  # (sum_B, n_ao_r, n_ao_c)

            # Build per-pair U via index_select on the stacked U buckets.
            # ``u_row_h_per_bucket`` / ``u_col_per_bucket`` are small
            # (~num_buckets_in_group ≤ ~5k) tensors; .stack once is cheap.
            u_row_h_stack = torch.stack(u_row_h_per_bucket, dim=0)  # (n_buckets, n_car_r, n_ao_r)
            u_col_stack = torch.stack(u_col_per_bucket, dim=0)      # (n_buckets, n_ao_c, n_car_c)
            bucket_idx_t = torch.tensor(per_bucket_idx_for_u, device=device, dtype=torch.long)
            u_row_h_pp = u_row_h_stack.index_select(0, bucket_idx_t)  # (sum_B, n_car_r, n_ao_r)
            u_col_pp = u_col_stack.index_select(0, bucket_idx_t)      # (sum_B, n_ao_c, n_car_c)

            # ONE batched matmul over sum_B pairs.
            coupled_big = torch.matmul(
                torch.matmul(u_row_h_pp, H_big), u_col_pp,
            )  # (sum_B, n_car_r, n_car_c)
            sum_B = coupled_big.shape[0]

            plan = self._coupled_path_plan(row_l, col_l)
            for slice_key, slice_paths in plan["paths_by_slice"].items():
                if not slice_paths:
                    continue
                row_start, row_stop, col_start, col_stop = slice_key
                sr_dim = row_stop - row_start
                sc_dim = col_stop - col_start
                slice_flat_big = coupled_big[
                    :, row_start:row_stop, col_start:col_stop
                ].reshape(sum_B, sr_dim * sc_dim)  # (sum_B, S)

                k_vals: List[int] = sorted({int(spec["k"]) for spec in slice_paths})
                cursor = 0
                for bkey, Bi, row_n, col_n, sp_r, sp_c in per_bucket_meta:
                    slice_flat_b = slice_flat_big[cursor:cursor + Bi]  # view
                    for k_val in k_vals:
                        bin_entries.setdefault(
                            (row_l, col_l, slice_key, int(k_val)), []
                        ).append(
                            (bkey, slice_flat_b, row_n, col_n, sp_r, sp_c)
                        )
                    cursor += Bi

        # Phase 2: batched lstsq per bin.
        for (row_l, col_l, slice_key, k_val), entries in bin_entries.items():
            plan = self._coupled_path_plan(row_l, col_l)
            slice_paths = plan["paths_by_slice"][slice_key]
            slice_keys_tup = tuple(p["key"] for p in slice_paths if int(p["k"]) == k_val)
            bases = self._cached_slice_bases_stack(
                row_l, col_l, slice_key, int(k_val), slice_keys_tup,
                device=device, dtype=cdtype,
            )  # (P, qdim, sr, sc)
            P, qdim = int(bases.shape[0]), int(bases.shape[1])
            n_coeffs = P * qdim
            row_start, row_stop, col_start, col_stop = slice_key
            sr_dim = row_stop - row_start
            sc_dim = col_stop - col_start
            Bmat = bases.reshape(n_coeffs, sr_dim * sc_dim)  # (n_coeffs, S)

            # Concat slice_flat across all bucket entries in this bin.
            per_entry_B = [e[1].shape[0] for e in entries]
            all_slice_flat = torch.cat([e[1] for e in entries], dim=0)  # (sum_B, S)
            # ``Bmat`` is row-orthonormal up to a constant factor c = 1/(2k+1):
            # ``Bmat @ Bmat.conj().T == c * I_n_coeffs`` (
            # exactly the MACE-H ``wigner_3j(...) * (2l+1)`` analytical
            # inverse — see ``maceh/e3modules.py:262`` comment on
            # CG-vs-3j normalisation). That gives
            # ``pinv(Bmat.T) = (1/c) * Bmat.conj() = (2k+1) * Bmat.conj()``.
            # So ``lstsq(Bmat.T, slice_flat.T) == (2k+1) * Bmat.conj() @ slice_flat.T``,
            # a single matmul instead of a per-bin QR factorisation.
            k_factor = float(2 * int(k_val) + 1)
            coeff_flat_T_all = k_factor * (Bmat.conj() @ all_slice_flat.T)  # (n_coeffs, sum_B)

            # Vectorized per-pair sum / sum-of-squares across the whole bin.
            # Each "pair" is a column of ``coeff_flat_T_all`` ((n_coeffs,)
            # for that pair). We need ``sum(coeff.real)``, ``sum(coeff.imag)``,
            # ``sum(|coeff|^2)`` per pair to feed the per-slot accumulator.
            # The three small (sum_B,) tensors go to the CPU once per bin,
            # without a sync and a species-mask Python loop per bucket.
            re_pp = coeff_flat_T_all.real.to(torch.float64)
            im_pp = coeff_flat_T_all.imag.to(torch.float64)
            if collector.per_path:
                # The flattened basis order is (path, q).  Preserve the
                # multiplicity axis and pool only over the representation
                # components q, otherwise physically distinct output copies
                # with very different amplitudes contaminate one another.
                re_pp = re_pp.reshape(P, qdim, -1)
                im_pp = im_pp.reshape(P, qdim, -1)
                sum_re_per_pair = re_pp.sum(dim=1)             # (P, sum_B)
                sum_im_per_pair = im_pp.sum(dim=1)
                sum_sq_per_pair = (re_pp * re_pp + im_pp * im_pp).sum(dim=1)
                global_path_indices = [self._path_key_to_idx[key] for key in slice_keys_tup]
            else:
                sum_re_per_pair = re_pp.sum(dim=0)             # (sum_B,)
                sum_im_per_pair = im_pp.sum(dim=0)
                sum_sq_per_pair = (re_pp * re_pp + im_pp * im_pp).sum(dim=0)
            # To the CPU once per bin.
            sre_list = sum_re_per_pair.cpu().tolist()
            sim_list = sum_im_per_pair.cpu().tolist()
            ssq_list = sum_sq_per_pair.cpu().tolist()
            elems_per_pair = int(qdim) if collector.per_path else int(qdim) * int(P)

            cursor = 0
            for entry, Bi in zip(entries, per_entry_B):
                bucket_key, _slice_flat, row_n, col_n, sp_r, sp_c = entry
                onsite_b = bool(bucket_key[2])
                if collector.per_path:
                    for local_path_idx, global_path_idx in enumerate(global_path_indices):
                        slot = collector._slot(
                            onsite_b, int(row_l), int(col_l), int(k_val),
                            int(row_n), int(col_n), int(sp_r), int(sp_c),
                            path_idx=int(global_path_idx),
                        )
                        slot["sum_re"] += sum(sre_list[local_path_idx][cursor:cursor + Bi])
                        slot["sum_im"] += sum(sim_list[local_path_idx][cursor:cursor + Bi])
                        slot["sum_sq"] += sum(ssq_list[local_path_idx][cursor:cursor + Bi])
                        slot["n"] += int(Bi) * elems_per_pair
                else:
                    slot = collector._slot(
                        onsite_b, int(row_l), int(col_l), int(k_val),
                        int(row_n), int(col_n), int(sp_r), int(sp_c),
                    )
                    # Python ``sum(list[a:b])`` is C-loop fast — no per-bucket
                    # GPU sync, no torch kernel launch.
                    slot["sum_re"] += sum(sre_list[cursor:cursor + Bi])
                    slot["sum_im"] += sum(sim_list[cursor:cursor + Bi])
                    slot["sum_sq"] += sum(ssq_list[cursor:cursor + Bi])
                    slot["n"] += int(Bi) * elems_per_pair
                cursor += Bi

    def _backbone_features(
        self,
        sample: Dict[str, Any],
        device: torch.device,
        dtype: torch.dtype,
        block_pairs: List[Dict[str, Any]] | None = None,
        block_pair_indices: List[int] | None = None,
        compiled_table: Any | None = None,
    ) -> Dict[str, Any]:
        """Build backbone + shell-pair features.

        When ``compiled_table`` and ``block_pair_indices`` are both provided,
        the hot path avoids materializing ``block_pairs`` list-of-dict and uses
        tensor-based lookups throughout.
        """
        use_table = compiled_table is not None and block_pair_indices is not None
        if block_pairs is None:
            if use_table:
                # Fast path: keep block_pairs as None, downstream will use table.
                pass
            else:
                block_pairs = select_block_pairs(sample, block_cutoff=self.block_cutoff)
        edge_scope = self._edge_scope_from_block_pairs(
            sample, block_pairs, block_pair_indices=block_pair_indices, compiled_table=compiled_table,
        )
        if isinstance(self.backbone, ICTDFusionGeometryBackbone):
            features = self.backbone(sample, device, dtype, edge_scope=edge_scope)
        else:
            features = self.backbone(sample, device, dtype)
        features = self._adapt_backbone_feature_dims(features)
        if self.ictd_fusion_reference_direct_head:
            raw_reference_edge = features.get("edge_equiv_o3_reference")
            if not raw_reference_edge or self.reference_direct_readout is None:
                raise RuntimeError(
                    "DeepH direct head requires the unpadded final reference edge state"
                )
            features = dict(features)
            if self.reference_direct_full_o3_refiner is not None:
                compact_species = features.get("compact_species")
                edge_src = features.get("edge_src")
                if compact_species is None or edge_src is None:
                    raise RuntimeError(
                        "reference full-O(3) refiner requires compact edge "
                        "source species"
                    )
                edge_species = compact_species.index_select(0, edge_src)
                raw_reference_edge = self.reference_direct_full_o3_refiner(
                    raw_reference_edge, edge_species,
                )
            # Retain the final covariant carrier before the neutral readout.
            # Charge-conditioned low-rank operator heads reuse this tensor so
            # a whole fixed-geometry control sweep requires exactly one
            # Reference/Fusion trunk evaluation.
            features["edge_equiv_o3_reference_refined"] = raw_reference_edge
            direct_edge = self.reference_direct_readout(raw_reference_edge)
            features["edge_equiv_o3_direct"] = direct_edge
            self._apply_reference_direct_edge_affine(sample, features)
            if self.ictd_fusion_smooth_cutoff:
                cutoff_envelope = features.get("edge_cutoff_envelope")
                if cutoff_envelope is None:
                    edge_distance = features.get("edge_dist")
                    if edge_distance is None:
                        raise RuntimeError(
                            "smooth direct head requires live backbone edge "
                            "distances"
                        )
                    cutoff_envelope = _quintic_cutoff_envelope(
                        edge_distance,
                        float(self.block_cutoff),
                        transition_fraction=(
                            self.ictd_fusion_cutoff_transition_fraction
                        ),
                    )
                    # Response-operator heads consume the pre-readout edge
                    # carrier and therefore apply this same envelope
                    # independently. Publish the live tensor in the common
                    # feature contract just as the Reference backbone does.
                    features["edge_cutoff_envelope"] = cutoff_envelope
                cutoff_envelope = cutoff_envelope.reshape(-1, 1, 1)
                features["edge_equiv_o3_direct"] = {
                    carrier: block * cutoff_envelope.to(
                        device=block.device, dtype=block.dtype,
                    )
                    for carrier, block in features[
                        "edge_equiv_o3_direct"
                    ].items()
                }
        # Convert block_pair_indices → tensor exactly once per (indices, device);
        # a fresh ``torch.tensor`` each call is a host-to-device memcpy that
        # both wastes work and aborts CUDA Graph capture.
        #
        # When the caller already provides a ``torch.Tensor``, use it
        # directly — this enables CUDA-graph chunked training, where the
        # anchor holds a fixed-size (K,) indices tensor whose *values* are
        # rewritten between replays (the captured graph reads from the
        # same address each replay).
        block_pair_indices_tensor: torch.Tensor | None = None
        if use_table:
            if isinstance(block_pair_indices, torch.Tensor):
                block_pair_indices_tensor = block_pair_indices
            else:
                idx_cache = sample.setdefault("_block_pair_indices_tensor_cache", {})
                idx_key = (
                    block_pair_indices
                    if isinstance(block_pair_indices, tuple)
                    else tuple(int(i) for i in block_pair_indices)
                )
                block_pair_indices_tensor = idx_cache.get(idx_key)
                if block_pair_indices_tensor is None:
                    block_pair_indices_tensor = torch.tensor(
                        list(idx_key),
                        dtype=torch.long,
                        device=compiled_table.row_block.device,
                    )
                    idx_cache[idx_key] = block_pair_indices_tensor
        # The exact DeepH-reference head reads the final wide edge carrier
        # for both onsite and offsite blocks.  Its output is independent of
        # the legacy shell/pair MLP and compact pair-irrep stream.  Those
        # unused tensors would only hold autograd memory, so use the table's
        # identical directed-pair order while materialising metadata only.  The non-table path remains the
        # full implementation for diagnostics and covariance audits.
        reference_atomic_edge = (
            features.get("edge_equiv_o3_direct")
            if self.ictd_fusion_reference_direct_head
            else features.get("edge_equiv_o3_wide")
        )
        reference_wide_only = bool(
            self._uses_atomic_wide_head
            and self.head_style == "cg-only"
            and use_table
            and reference_atomic_edge
        )
        if reference_wide_only:
            # The compiled operator groups already carry row/column shells,
            # atoms and cell shifts.  Once the wide carrier is read directly
            # from atomic edges, no shell-pair tensor or Python lookup is
            # needed at all on this path.
            pair_features = {}
        else:
            pair_features = self.shell_pair_mp(
                sample=sample,
                atom_features=features["node_attr"],
                atom_backbone=features,
                radial=self.radial,
                block_pairs=None if use_table else block_pairs,
                device=device,
                dtype=dtype,
                block_pair_indices=block_pair_indices_tensor,
                compiled_table=compiled_table if use_table else None,
            )
        features.update(pair_features)
        if self.use_opposite_parity:
            if not reference_wide_only:
                features["pair_equiv_o3"] = self._build_pair_equiv_o3(
                    sample, features,
                )
            if reference_atomic_edge:
                if reference_wide_only:
                    # The compiled reference head can index the final atomic
                    # edge carrier directly.  Materialising the same carrier
                    # once per shell pair repeats each atomic edge many
                    # times and retains the corresponding gather
                    # graph through backward, although the head immediately
                    # selects those rows again.  The group context below
                    # composes shell-pair metadata with ``edge_lookup`` and
                    # therefore gives exactly the same source row.
                    features["reference_direct_edge_o3_wide"] = True
                else:
                    features["pair_equiv_o3_wide"] = (
                        self._build_pair_equiv_o3_wide(sample, features)
                    )
        features["selected_block_pairs"] = block_pairs
        # Self-loop readout: swap ``node_equiv`` for the per-atom
        # feature gathered from ``edge_equiv`` at each atom's self-loop
        # edge, when ``head_onsite_source="edge_equiv_self_loop"``.
        # This routes onsite head input through the edge-side
        # residual chain (L rounds of ICTDEdgeUpdateBlock) instead of
        # the fusion_mix single-shot bottleneck. Mirrors MACE-H's
        # unified edge_fea pipeline.
        if self.head_onsite_source == "edge_equiv_self_loop":
            node_equiv_from_self_edge = features.get("node_equiv_from_self_edge")
            if node_equiv_from_self_edge is not None:
                features["node_equiv"] = node_equiv_from_self_edge
        elif self.head_onsite_source == "edge_neighbor_agg":
            # Per-layer neighbor aggregation of edge_equiv. The
            # backbone built ``node_equiv_from_neighbor_agg`` (per-atom,
            # equivariant) when ``enable_neighbor_agg`` was True. Swap
            # ``features['node_equiv']`` so the onsite head reads it.
            # No self-loop edge needed — uses real neighbor edges.
            neighbor_agg = features.get("node_equiv_from_neighbor_agg")
            if neighbor_agg is not None and len(neighbor_agg) > 0:
                features["node_equiv"] = neighbor_agg
        elif self.head_onsite_source == "concat":
            # Sum the two sources (= concat then identity Linear; head's
            # W_onsite absorbs the cross-source mix). Same channel
            # layout, no shape change.
            node_equiv_from_self_edge = features.get("node_equiv_from_self_edge")
            node_equiv_current = features.get("node_equiv")
            if (
                node_equiv_from_self_edge is not None
                and node_equiv_current is not None
            ):
                merged: Dict[int, torch.Tensor] = {}
                for k, v in node_equiv_current.items():
                    other = node_equiv_from_self_edge.get(k)
                    merged[k] = v if other is None else (v + other)
                features["node_equiv"] = merged
        if self.use_opposite_parity:
            # Canonical onsite carriers may use the configured legacy node
            # source (fusion/self-loop/concat).  Opposite-parity carriers must
            # come from the incoming-edge O(3) aggregation: a zero-displacement
            # self-loop cannot create them because its l>0 harmonics vanish.
            canonical_node = features.get("node_equiv", {})
            edge_agg_o3 = features.get("node_equiv_from_edge_agg_o3", {})
            node_equiv_o3: Dict[Carrier, torch.Tensor] = {}
            for k in range(self.max_backbone_l + 1):
                canonical_p = 1 if int(k) % 2 == 0 else -1
                canonical_block = canonical_node.get(k)
                if canonical_block is not None:
                    node_equiv_o3[(int(k), int(canonical_p))] = canonical_block
                opposite = edge_agg_o3.get((int(k), int(-canonical_p)))
                if opposite is not None:
                    node_equiv_o3[(int(k), int(-canonical_p))] = opposite
            features["node_equiv_o3"] = node_equiv_o3
        # Pre-compute the node self-TP feature once per backbone forward.
        # Full O(3) stores a separate ``(k,parity)`` result; canonical mode
        # retains the legacy k-only dict. Single materialization avoids
        # re-running the TP for every (row_l,col_l,k) head call.
        # Note: runs AFTER the swap above, so the self-TP operates on
        # whichever node_equiv source the head is using.
        if getattr(self, "onsite_self_tp", None) is not None:
            if self.use_opposite_parity:
                node_equiv_o3 = features.get("node_equiv_o3")
                if node_equiv_o3 is not None:
                    features["node_self_tp_o3"] = self.onsite_self_tp(
                        node_equiv_o3,
                    )
            else:
                node_equiv = features.get("node_equiv")
                if node_equiv is not None:
                    features["node_self_tp"] = self.onsite_self_tp(node_equiv)
        return features

    def _build_pair_equiv_o3(
        self,
        sample: Dict[str, Any],
        features: Dict[str, Any],
    ) -> Dict[Carrier, torch.Tensor]:
        """Lift shell-pair features to explicit ``(k, parity)`` carriers.

        The canonical slots reuse ``ShellPairLatentMP.pair_equiv`` in full,
        including its direct bond harmonic and canonical edge/node terms.
        Opposite slots are gathered from the parity-aware post-backbone edge
        chain and modulated by the same shell-pair scalar gate.  An optional
        residual adapter preserves the ungated edge/node carrier for both
        canonical and opposite slots alongside the conditioned contribution.
        Its scalar gain is learned independently per ``(l, parity)`` and starts
        at zero, so the initial forward exactly matches the baseline.  This
        keeps all discrete shell/species conditioning on the channel axis and
        all inversion parity in a separate carrier slot.

        Full-O(3) mode currently requires ``pair_mp_layers == 0``.  The
        legacy pair-irrep TP is keyed only by ``k`` and would merge parities;
        silently running it would undo the separation established here.
        """
        if self.pair_mp_layers != 0:
            raise ValueError(
                "use_opposite_parity=True currently requires pair_mp_layers=0; "
                "the shell-pair recurrent TP is not parity-carrier-aware"
            )
        canonical = features.get("pair_equiv", {})
        pair_attr = features.get("pair_attr")
        row_atom = features.get("pair_row_atom")
        col_atom = features.get("pair_col_atom")
        cell_shift = features.get("pair_cell_shift")
        if (
            pair_attr is None or row_atom is None or col_atom is None
            or cell_shift is None
        ):
            return {
                (int(k), 1 if int(k) % 2 == 0 else -1): value
                for k, value in canonical.items()
            }

        edge_o3: Dict[Carrier, torch.Tensor] = features.get("edge_equiv_o3", {})
        node_o3: Dict[Carrier, torch.Tensor] = features.get(
            "node_equiv_from_edge_agg_o3", {}
        )
        edge_lookup = features.get("edge_lookup", {})
        device = pair_attr.device
        pair_count = int(pair_attr.shape[0])

        cache = sample.setdefault("_pair_o3_gather_cache", {})
        cache_key = (
            id(row_atom), id(col_atom), id(cell_shift), id(edge_lookup), str(device),
        )
        gather = cache.get(cache_key)
        if gather is None:
            same = row_atom.eq(col_atom) & cell_shift.eq(0).all(dim=-1)
            onsite_idx = torch.where(same)[0].contiguous()
            offsite_idx = torch.where(~same)[0].contiguous()
            if offsite_idx.numel() > 0 and edge_lookup:
                eit_cache = sample.setdefault("_edge_index_table_cache", {})
                eit_key = (id(edge_lookup), str(device))
                edge_index_table = eit_cache.get(eit_key)
                if edge_index_table is None:
                    edge_index_table = self.shell_pair_mp._build_edge_index_table(
                        edge_lookup, device,
                    )
                    eit_cache[eit_key] = edge_index_table
                edge_idx, valid = _lookup_dense_edge_index_table(
                    edge_index_table,
                    row_atom.index_select(0, offsite_idx),
                    col_atom.index_select(0, offsite_idx),
                    cell_shift.index_select(0, offsite_idx),
                )
                valid_pos = torch.where(valid)[0]
                valid_pair_idx = offsite_idx.index_select(0, valid_pos).contiguous()
                valid_edge_idx = edge_idx.index_select(0, valid_pos).contiguous()
            else:
                valid_pair_idx = torch.empty(0, device=device, dtype=torch.long)
                valid_edge_idx = torch.empty(0, device=device, dtype=torch.long)
            gather = (onsite_idx, valid_pair_idx, valid_edge_idx)
            cache[cache_key] = gather
        onsite_idx, valid_pair_idx, valid_edge_idx = gather

        out: Dict[Carrier, torch.Tensor] = {}
        for k in range(self.max_backbone_l + 1):
            cp = 1 if k % 2 == 0 else -1
            gate = self.shell_pair_mp.pair_equiv_gates[str(k)](pair_attr)
            for parity in (cp, -cp):
                carrier = (int(k), int(parity))
                is_canonical = int(parity) == int(cp) and k in canonical
                if is_canonical:
                    block = canonical[k]
                    if self.ictd_pair_carrier_residual:
                        # Do not mutate the legacy canonical feature stored in
                        # ``features['pair_equiv']`` when adding the direct path.
                        block = block.clone()
                else:
                    block = pair_attr.new_zeros(
                        (pair_count, self.equiv_channels, 2 * k + 1)
                    )
                residual_gain = (
                    self.pair_carrier_residual_gain[
                        int(k), 1 if int(parity) > 0 else 0
                    ].to(dtype=block.dtype)
                    if self.ictd_pair_carrier_residual
                    else None
                )
                edge_block = edge_o3.get(carrier)
                if edge_block is not None and valid_pair_idx.numel() > 0:
                    edge_selected = edge_block.index_select(
                        0, valid_edge_idx,
                    ).to(block.dtype)
                    # Canonical ``pair_equiv`` already contains its gated edge
                    # contribution. Opposite carriers are constructed here and
                    # still need that term.
                    if is_canonical:
                        if self.ictd_pair_carrier_residual:
                            block.index_add_(
                                0, valid_pair_idx,
                                residual_gain * edge_selected,
                            )
                    else:
                        contribution = (
                            gate.index_select(0, valid_pair_idx).unsqueeze(-1)
                            * edge_selected
                        )
                        if self.ictd_pair_carrier_residual:
                            contribution = (
                                contribution + residual_gain * edge_selected
                            )
                        block.index_copy_(0, valid_pair_idx, contribution)
                node_block = node_o3.get(carrier)
                if node_block is not None and onsite_idx.numel() > 0:
                    onsite_atoms = row_atom.index_select(0, onsite_idx)
                    node_selected = node_block.index_select(
                        0, onsite_atoms,
                    ).to(block.dtype)
                    if is_canonical:
                        if self.ictd_pair_carrier_residual:
                            block.index_add_(
                                0, onsite_idx,
                                residual_gain * node_selected,
                            )
                    else:
                        contribution = (
                            gate.index_select(0, onsite_idx).unsqueeze(-1)
                            * node_selected
                        )
                        if self.ictd_pair_carrier_residual:
                            contribution = (
                                contribution + residual_gain * node_selected
                            )
                        block.index_copy_(0, onsite_idx, contribution)
                out[carrier] = block
        return out

    def _build_pair_equiv_o3_wide(
        self,
        sample: Dict[str, Any],
        features: Dict[str, Any],
    ) -> Dict[Carrier, torch.Tensor]:
        """Gather target-multiplicity edge carriers onto offsite shell pairs.

        DeepH's final edge representation is already target-specific; it is
        not compressed through a shared shell-pair C=32 gate before output.
        Discrete shell/species selection remains in the CG head weights.  The
        exact reference layout gathers this representation for every target
        pair, including onsite self-loop rows.  The legacy target-multiplicity
        layout keeps its offsite-only behavior.
        """
        edge_wide: Dict[Carrier, torch.Tensor] = features.get(
            "edge_equiv_o3_direct"
            if self.ictd_fusion_reference_direct_head
            else "edge_equiv_o3_wide",
            {},
        )
        row_atom = features.get("pair_row_atom")
        col_atom = features.get("pair_col_atom")
        cell_shift = features.get("pair_cell_shift")
        edge_lookup = features.get("edge_lookup", {})
        if (
            not edge_wide
            or row_atom is None
            or col_atom is None
            or cell_shift is None
        ):
            return {}
        device = row_atom.device
        pair_count = int(row_atom.numel())
        cache = sample.setdefault("_pair_o3_wide_gather_cache", {})
        cache_key = (
            id(row_atom), id(col_atom), id(cell_shift), id(edge_lookup),
            str(device), bool(self._uses_atomic_wide_head),
        )
        gather = cache.get(cache_key)
        if gather is None:
            same = row_atom.eq(col_atom) & cell_shift.eq(0).all(dim=-1)
            selected_idx = (
                torch.arange(pair_count, device=device, dtype=torch.long)
                if self._uses_atomic_wide_head
                else torch.where(~same)[0].contiguous()
            )
            if selected_idx.numel() > 0 and edge_lookup:
                edge_index_table = self.shell_pair_mp._build_edge_index_table(
                    edge_lookup, device,
                )
                edge_idx, valid = _lookup_dense_edge_index_table(
                    edge_index_table,
                    row_atom.index_select(0, selected_idx),
                    col_atom.index_select(0, selected_idx),
                    cell_shift.index_select(0, selected_idx),
                )
                valid_pos = torch.where(valid)[0]
                valid_pair_idx = selected_idx.index_select(
                    0, valid_pos,
                ).contiguous()
                valid_edge_idx = edge_idx.index_select(
                    0, valid_pos,
                ).contiguous()
            else:
                valid_pair_idx = torch.empty(
                    0, device=device, dtype=torch.long,
                )
                valid_edge_idx = torch.empty(
                    0, device=device, dtype=torch.long,
                )
            gather = (valid_pair_idx, valid_edge_idx)
            cache[cache_key] = gather
        valid_pair_idx, valid_edge_idx = gather

        out: Dict[Carrier, torch.Tensor] = {}
        for (l, p), edge_block in edge_wide.items():
            block = edge_block.new_zeros(
                pair_count, edge_block.shape[-2], 2 * int(l) + 1,
            )
            if valid_pair_idx.numel() > 0:
                block.index_copy_(
                    0,
                    valid_pair_idx,
                    edge_block.index_select(0, valid_edge_idx),
                )
            out[(int(l), int(p))] = block
        return out

    def _adapt_backbone_feature_dims(self, features: Dict[str, Any]) -> Dict[str, Any]:
        # Fast path: everything is identity and there's no equivariant
        # adapter — pass through unchanged.
        if (
            isinstance(self.backbone_node_adapter, nn.Identity)
            and isinstance(self.backbone_edge_adapter, nn.Identity)
            and self.backbone_node_equiv_adapter is None
        ):
            return features
        out = dict(features)
        out["node_attr"] = self.backbone_node_adapter(out["node_attr"])
        edge_attr = out.get("edge_attr")
        if edge_attr is not None:
            out["edge_attr"] = self.backbone_edge_adapter(edge_attr)
        # For the fusion backbone, ``node_equiv`` is the raw per-l concat
        # of every layer's equivariant block + gmix output. Bring it down
        # to ``equiv_channels`` (the head's expected per-l width).
        if self.backbone_node_equiv_adapter is not None:
            node_equiv = out.get("node_equiv")
            if node_equiv is not None:
                new_equiv: Dict[int, torch.Tensor] = {}
                for k, v in node_equiv.items():
                    key = str(k)
                    if key not in self.backbone_node_equiv_adapter:
                        new_equiv[k] = v
                        continue
                    adapter = self.backbone_node_equiv_adapter[key]
                    if True:
                        # v: (N, C_raw, 2k+1); apply Linear over channel dim.
                        new_equiv[k] = adapter(
                            v.transpose(-2, -1)
                        ).transpose(-2, -1)
                out["node_equiv"] = new_equiv
        return out

    def _edge_scope_from_block_pairs(
        self,
        sample: Dict[str, Any],
        block_pairs: List[Dict[str, Any]],
        block_pair_indices: List[int] | None = None,
        compiled_table: Any | None = None,
    ) -> set[Tuple[int, int, Tuple[int, int, int]]] | None:
        if self.cutoff_mode == "full-aij":
            # The graph is the exact atomic support induced by the
            # authoritative *topology* table supplied to the model. During
            # training and moving-geometry MD this is a geometry-rebuilt
            # environment-plus-guard table, not the physically sparse source
            # Hamiltonian export. Never take it from a prediction/head chunk:
            # that would make hidden states depend on requested targets.
            scope_cache = sample.setdefault("_edge_scope_cache", {})
            # This must be the canonical *unfiltered model-support* table.
            # The caller's compiled table and ``block_pairs`` may contain only
            # the finite prediction subset (or one training chunk).
            full_pairs = select_block_pairs(sample, block_cutoff=None)
            scope_key = (
                "full-aij",
                id(full_pairs),
                bool(
                    getattr(
                        self.backbone,
                        "include_self_loops_in_edges",
                        False,
                    )
                ),
            )
            cached_scope = scope_cache.get(scope_key)
            if cached_scope is not None:
                return cached_scope

            if (
                hasattr(full_pairs, "row_atom")
                and hasattr(full_pairs, "col_atom")
                and hasattr(full_pairs, "cell_shift")
            ):
                row_atom = full_pairs.row_atom.to(
                    device="cpu", dtype=torch.long,
                )
                col_atom = full_pairs.col_atom.to(
                    device="cpu", dtype=torch.long,
                )
                cell_shift = full_pairs.cell_shift.to(
                    device="cpu", dtype=torch.long,
                )
            else:
                row_atom = torch.tensor(
                    [int(pair["row_atom"]) for pair in full_pairs],
                    dtype=torch.long,
                )
                col_atom = torch.tensor(
                    [int(pair["col_atom"]) for pair in full_pairs],
                    dtype=torch.long,
                )
                cell_shift = torch.tensor(
                    [
                        normalize_cell_shift(pair.get("cell_shift"))
                        for pair in full_pairs
                    ],
                    dtype=torch.long,
                )

            forward = torch.cat(
                [row_atom[:, None], col_atom[:, None], cell_shift],
                dim=1,
            )
            reverse = torch.cat(
                [col_atom[:, None], row_atom[:, None], -cell_shift],
                dim=1,
            )
            directed = torch.unique(
                torch.cat([forward, reverse], dim=0),
                dim=0,
            )
            keep_self_loops = bool(
                getattr(
                    self.backbone,
                    "include_self_loops_in_edges",
                    False,
                )
            )
            scope: set[
                Tuple[int, int, Tuple[int, int, int]]
            ] = set()
            for src, dst, sx, sy, sz in directed.tolist():
                shift = (int(sx), int(sy), int(sz))
                if (
                    int(src) == int(dst)
                    and is_zero_shift(shift)
                    and not keep_self_loops
                ):
                    continue
                scope.add((int(src), int(dst), shift))
            scope_cache[scope_key] = scope
            return scope

        # Finite-cutoff backbones must not depend on which output blocks the
        # caller happens to request.  The compiled-table path has always used
        # the complete geometry graph and applied ``block_pair_indices`` only
        # in the operator head.  The legacy list path used to rebuild a
        # smaller graph from a requested block subset, so chunking the same
        # sample changed hidden states, predictions, and gradients.  Use the
        # complete cutoff graph for both paths.  ``full-aij`` remains the one
        # exception above because its graph support is defined by the Aij
        # table rather than by a geometric radius.
        return None

    def geometry_node_invariant_features_graph(
        self,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_shifts: torch.Tensor,
        cell: torch.Tensor,
        *,
        strict_self_loops_already_present: bool = False,
        include_nonscalar_carriers: bool = False,
        edge_model_parallel: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """Tensor-only invariant trunk for the MFFTorch/LAMMPS graph ABI.

        ``edge_shifts`` are integer lattice coefficients, as in MFFTorch.  The
        input graph must be a directed full neighbor list already truncated at
        the registered environment cutoff.  Strict zero-shift self loops are
        appended internally when the Reference/Fusion layout requires them,
        unless ``strict_self_loops_already_present=True``.  The latter is the
        production MFFTorch contract: C++ adds exactly one ``(i,i,0)`` row per
        atom, making the complete message-edge dimension a direct dynamic input
        rather than the derived symbolic sum ``E_neighbors + N``.
        """

        if not isinstance(
            self.backbone,
            (ICTDDeepHReferenceBackbone, ICTDFullO3FusionBackbone),
        ):
            raise ValueError(
                "the tensor-only MD trunk currently supports Reference and "
                "full-O(3) Fusion backbones"
            )
        if bool(include_nonscalar_carriers) and not isinstance(
            self.backbone, ICTDDeepHReferenceBackbone
        ):
            raise ValueError(
                "non-scalar node-carrier export currently requires the "
                "Reference backbone"
            )
        if bool(edge_model_parallel) and not isinstance(
            self.backbone, ICTDDeepHReferenceBackbone
        ):
            raise ValueError(
                "edge-model-parallel MD currently requires the Reference backbone"
            )
        pos = torch.as_tensor(positions)
        z = torch.as_tensor(atomic_numbers, device=pos.device).to(
            dtype=torch.long
        )
        src = torch.as_tensor(edge_src, device=pos.device).to(dtype=torch.long)
        dst = torch.as_tensor(edge_dst, device=pos.device).to(dtype=torch.long)
        shifts = torch.as_tensor(
            edge_shifts, device=pos.device, dtype=pos.dtype
        )
        if (
            bool(getattr(self.backbone, "include_self_loops_in_edges", False))
            and not bool(strict_self_loops_already_present)
        ):
            atoms = torch.arange(pos.shape[0], device=pos.device, dtype=torch.long)
            src = torch.cat([src, atoms], dim=0)
            dst = torch.cat([dst, atoms], dim=0)
            shifts = torch.cat(
                [shifts, pos.new_zeros((pos.shape[0], 3))], dim=0
            )
        runtime_sample = {
            "pos": pos,
            "Z": z,
            "cell": torch.as_tensor(
                cell, device=pos.device, dtype=pos.dtype
            ).reshape(3, 3),
            "periodic": True,
            "_runtime_edge_src": src,
            "_runtime_edge_dst": dst,
            "_runtime_edge_shifts": shifts,
        }
        if isinstance(self.backbone, ICTDDeepHReferenceBackbone):
            features = self.backbone(
                runtime_sample,
                pos.device,
                pos.dtype,
                edge_scope=None,
                node_invariants_only=True,
                edge_model_parallel=bool(edge_model_parallel),
            )
        else:
            features = self.backbone(
                runtime_sample,
                pos.device,
                pos.dtype,
                edge_scope=None,
                node_invariants_only=True,
            )
        node_attr = features.get("node_attr")
        if node_attr is None:
            raise RuntimeError("geometry backbone omitted invariant node features")
        adapted = self.backbone_node_adapter(node_attr)
        if not bool(include_nonscalar_carriers):
            return adapted
        carrier_map = features.get("node_equiv_o3_reference")
        if not isinstance(carrier_map, dict):
            raise RuntimeError("Reference backbone omitted final node carriers")
        layout = self.geometry_node_nonscalar_carrier_layout()
        blocks = tuple(carrier_map[(l_value, parity)] for l_value, parity, _ in layout)
        return adapted, blocks

    def geometry_node_nonscalar_carrier_layout(
        self,
    ) -> tuple[tuple[int, int, int], ...]:
        """Return the stable non-scalar Reference-node carrier layout.

        Each entry is ``(l, parity, multiplicity)``.  The magnetic-component
        axis is deliberately absent from the metadata because its size is
        fixed by ``2*l+1``.  Callers may contract that axis to O(3) scalars but
        must not treat individual components as invariant features.
        """

        if not isinstance(self.backbone, ICTDDeepHReferenceBackbone):
            raise ValueError(
                "non-scalar node-carrier layout currently requires the "
                "Reference backbone"
            )
        return tuple(
            (
                int(l_value),
                int(parity),
                int(self.backbone.equiv_channels),
            )
            for l_value, parity in sorted(self.backbone.final_node_widths)
            if int(l_value) > 0
        )

    def _environment_harmonic(
        self,
        pos: torch.Tensor,
        atom_idx: int,
        k: int,
    ) -> torch.Tensor:
        """Per-atom environment harmonic, weight-normalized.

        Returns the weighted *mean* (not sum) of harmonic values over all
        other atoms, with exp(-dist / cutoff) as the weight kernel.

        Dividing by ``weights.sum()`` makes the output a weighted average
        that is approximately size-invariant: extra distant atoms beyond
        the exp tail contribute equally to numerator and denominator.
        """
        others = torch.arange(pos.shape[0], device=pos.device)
        others = others[others != int(atom_idx)]
        if others.numel() == 0:
            if int(k) == 0:
                return torch.ones(1, device=pos.device, dtype=pos.dtype)
            return torch.zeros(2 * int(k) + 1, device=pos.device, dtype=pos.dtype)
        vec = pos[others] - pos[int(atom_idx)]
        dist = vec.norm(dim=-1).clamp_min(torch.finfo(pos.dtype).eps)
        values = harmonic_values(int(k), vec, normalize=True)
        weights = torch.exp(-dist / max(self.cutoff, 1.0)).unsqueeze(-1)
        # Normalise to a weighted average — magnitude no longer scales
        # with cell size, restoring size-transferability of the onsite
        # coefficient pathway.
        w_sum = weights.sum(dim=0).clamp_min(torch.finfo(pos.dtype).eps)
        return (values * weights).sum(dim=0) / w_sum

    def _environment_harmonics_for_atoms(
        self,
        features: Dict[str, Any],
        atom_indices: torch.Tensor,
        k: int,
        dtype: torch.dtype,
        sample: Dict[str, Any] | None = None,
    ) -> torch.Tensor:
        # Build (and cache) a complete (N_atoms, qdim) stack of harmonic values
        # once per (k, device, dtype). Each forward then resolves via a single
        # ``index_select`` on GPU.
        # IMPORTANT: cache on ``sample``, not on the per-forward ``features``
        # dict. The latter is rebuilt every forward so caching there reruns
        # ``_environment_harmonic(pos, atom_idx, k)`` for every atom every
        # forward — and that helper does a boolean-mask index
        # (``others = others[others != atom_idx]``) which aborts CUDA Graph
        # capture.
        device = features["pos"].device
        pos = features["pos"]
        n_atoms = int(pos.shape[0])
        cache_allowed = sample is not None and not pos.requires_grad
        stack_cache = (
            sample.setdefault("_environment_harmonic_stack_cache", {})
            if cache_allowed
            else {}
        )
        stack_key = (
            int(k),
            str(device),
            str(dtype),
            sample_geometry_token(sample) if sample is not None else None,
        )
        complete_stack = stack_cache.get(stack_key)
        if complete_stack is None:
            per_atom = [
                self._environment_harmonic(pos, atom_idx, int(k)).to(device=device, dtype=dtype)
                for atom_idx in range(n_atoms)
            ]
            complete_stack = torch.stack(per_atom, dim=0)
            stack_cache[stack_key] = complete_stack
        return complete_stack.index_select(
            0, atom_indices.to(device=device, dtype=torch.long)
        )

    def _carrier_slices(
        self, l: int,
    ) -> Tuple[List[DoubleCoverO3Irrep], List[slice], int]:
        """Return physical SOC carriers and slices for one AO shell.

        AO parity is fixed by the orbital shell and is not a learnable or
        duplicated multiplicity. Full-O(3) mode adds opposite-parity
        *geometric coefficient* carriers, not fictitious AO carriers.
        """
        l_int = int(l)
        canonical_carriers = list(_shell_carriers(l_int))
        slices: List[slice] = []
        start = 0
        for ir in canonical_carriers:
            stop = start + ir.dim
            slices.append(slice(start, stop))
            start = stop
        block_dim = int(start)
        return canonical_carriers, slices, block_dim

    def _coupled_operator_block(
        self,
        sample: Dict[str, Any],
        pair_meta: Dict[str, Any],
        features: Dict[str, Any],
        real_dtype: torch.dtype,
    ) -> torch.Tensor:
        h_node = features["node_attr"]
        pos = features["pos"]
        device = h_node.device
        cdtype = _complex_dtype_for_real(real_dtype)
        row_block = sample["basis_blocks"][int(pair_meta["row_block"])]
        col_block = sample["basis_blocks"][int(pair_meta["col_block"])]
        row_l = int(row_block.get("l", 0))
        col_l = int(col_block.get("l", 0))
        if row_l > self.max_l or col_l > self.max_l:
            raise ValueError(
                f"Encountered block pair l=({row_l},{col_l}) but model max_l={self.max_l}; "
                "set the model's max_l to cover both shells."
            )
        row_carriers, row_slices, row_dim = self._carrier_slices(row_l)
        col_carriers, col_slices, col_dim = self._carrier_slices(col_l)
        coupled_block = torch.zeros(row_dim, col_dim, device=device, dtype=cdtype)
        shell_attr = features.get("shell_attr")
        pair_attr = features.get("pair_attr")
        pair_lookup = features.get("pair_lookup", {})
        if shell_attr is None or pair_attr is None:
            features = dict(features)
            features.update(
                self.shell_pair_mp(
                    sample=sample,
                    atom_features=h_node,
                    atom_backbone=features,
                    radial=self.radial,
                    block_pairs=select_block_pairs(sample, block_cutoff=self.block_cutoff),
                    device=device,
                    dtype=real_dtype,
                )
            )
            shell_attr = features["shell_attr"]
            pair_attr = features["pair_attr"]
            pair_lookup = features["pair_lookup"]
        atom_r = int(row_block["atom_index"])
        atom_c = int(col_block["atom_index"])
        vec_rc = periodic_displacement(
            pos,
            atom_r,
            atom_c,
            cell=cell_matrix(sample, device=device, dtype=real_dtype) if is_periodic_sample(sample) else None,
            cell_shift=pair_meta.get("cell_shift"),
        )
        distance = vec_rc.norm().unsqueeze(0)
        rbf = self.radial(distance).reshape(-1)
        same_atom = torch.tensor(
            [float(atom_r == atom_c and is_zero_shift(pair_meta.get("cell_shift")))],
            device=device,
            dtype=real_dtype,
        )
        row_block_idx = int(pair_meta["row_block"])
        col_block_idx = int(pair_meta["col_block"])
        directed_pair_idx = pair_lookup.get((row_block_idx, col_block_idx, normalize_cell_shift(pair_meta.get("cell_shift"))))
        if directed_pair_idx is None and is_zero_shift(pair_meta.get("cell_shift")):
            directed_pair_idx = pair_lookup.get((row_block_idx, col_block_idx))
        if directed_pair_idx is None:
            pair_state = h_node.new_zeros(self.head_hidden_dim)
        else:
            pair_state = pair_attr[int(directed_pair_idx)]
        pair_feat = torch.cat(
            [
                shell_attr[row_block_idx],
                shell_attr[col_block_idx],
                pair_state,
                rbf,
                same_atom,
            ],
            dim=-1,
        )
        for row_idx, row_ir in enumerate(row_carriers):
            for col_idx, col_ir in enumerate(col_carriers):
                for k in range(abs(int(row_ir.two_j) - int(col_ir.two_j)) // 2, (int(row_ir.two_j) + int(col_ir.two_j)) // 2 + 1):
                    key = _path_key(row_l, col_l, row_idx, col_idx, k)
                    key_idx = self._path_key_to_idx.get(key)
                    if key_idx is None:
                        continue
                    basis = self._runtime_matrix_basis(key, device=device, dtype=cdtype)
                    if self.head_style == "cg-only":
                        # DeepH-E3-style: no scalar amp × Y_k, no per-path
                        # log scale. All directional information flows
                        # through the backbone's equivariant features and
                        # is decoded via the FIXED ``matrix_basis``
                        # (double-cover-correct CG). Only one trainable
                        # piece per path: the per-l channel-mix vector
                        # ``w_path`` of shape ``(channels,)``, shared
                        # across every path producing the same output l.
                        # Resolve (species_row, species_col) for per-pair
                        # head specialisation. Falls back silently to the
                        # ``[0, 0]`` slice if ``compact_species`` isn't in
                        # features.
                        compact_species_slow = features.get("compact_species")
                        if compact_species_slow is not None:
                            sp_row = int(compact_species_slow[atom_r].item())
                            sp_col = int(compact_species_slow[atom_c].item())
                        else:
                            sp_row = None
                            sp_col = None
                        # ``get_path_weight`` returns a complex ``(channels,)``
                        # vector (W_re + i * W_im). Don't cast to real_dtype
                        # — the imaginary half is what unlocks the otherwise
                        # unreachable ``i * basis`` half of the equivariant
                        # subspace.
                        # einsum below mixes complex ``w_path`` with the
                        # real features — cast features to ``cdtype`` so
                        # PyTorch doesn't reject the mismatched dtypes.
                        if self.use_opposite_parity:
                            output_parity = (
                                1 if (int(row_l) + int(col_l)) % 2 == 0 else -1
                            )
                            pair_source = features.get("pair_equiv_o3", {})
                            if (
                                (
                                    self._uses_atomic_wide_head
                                    or not (
                                        atom_r == atom_c
                                        and is_zero_shift(pair_meta.get("cell_shift"))
                                    )
                                )
                                and features.get("pair_equiv_o3_wide")
                            ):
                                pair_source = features["pair_equiv_o3_wide"]
                            pair_equiv_for_path = pair_source.get(
                                (int(k), int(output_parity))
                            )
                            env_for_path = (
                                None
                                if self._uses_atomic_wide_head
                                else features.get("node_equiv_o3", {}).get(
                                    (int(k), int(output_parity))
                                )
                            )
                            if pair_equiv_for_path is None:
                                raise RuntimeError(
                                    "Full-O(3) slow head is missing pair carrier "
                                    f"(k={k}, parity={output_parity})"
                                )
                            if (
                                atom_r == atom_c
                                and is_zero_shift(pair_meta.get("cell_shift"))
                                and env_for_path is None
                                and not self._uses_atomic_wide_head
                            ):
                                raise RuntimeError(
                                    "Full-O(3) slow onsite head is missing node "
                                    f"carrier (k={k}, parity={output_parity})"
                                )
                        else:
                            pair_equiv_for_path = features["pair_equiv"].get(k)
                            env_for_path = features["node_equiv"].get(k)
                        if (
                            self.ictd_fusion_reference_direct_head
                            or self.cg_only_offsite_proj.shell_specialized
                        ):
                            head_shell_indices = self._head_shell_indices(sample)
                            shell_row_idx = head_shell_indices[row_block_idx]
                            shell_col_idx = head_shell_indices[col_block_idx]
                        else:
                            # Ignored by the non-specialized projection; keep
                            # historical arguments for checkpoint parity.
                            shell_row_idx = int(row_block.get("n", 0))
                            shell_col_idx = int(col_block.get("n", 0))
                        if self.ictd_fusion_reference_direct_head:
                            coeff_real = torch.zeros(
                                2 * int(k) + 1,
                                device=device,
                                dtype=cdtype,
                            )
                            if (
                                directed_pair_idx is not None
                                and pair_equiv_for_path is not None
                            ):
                                direct_channel = int(
                                    self._reference_direct_channel_map[
                                        int(key_idx),
                                        int(shell_row_idx),
                                        int(shell_col_idx),
                                    ].item()
                                )
                                complex_width = int(
                                    self._reference_direct_complex_widths[
                                        (int(k), int(output_parity))
                                    ]
                                )
                                pair_row = pair_equiv_for_path[
                                    int(directed_pair_idx)
                                ]
                                coeff_real = torch.complex(
                                    pair_row[direct_channel],
                                    pair_row[direct_channel + complex_width],
                                )
                        else:
                            if atom_r == atom_c and is_zero_shift(pair_meta.get("cell_shift")):
                                w_path = self.cg_only_onsite_proj.get_path_weight(
                                    key_idx, k, sp_row, sp_col,
                                    shell_row_idx,
                                    shell_col_idx,
                                ).to(device=device)
                                coeff_real = w_path.new_zeros(2 * int(k) + 1)  # complex
                                if env_for_path is not None:
                                    coeff_real = coeff_real + torch.einsum(
                                        "c,cq->q",
                                        w_path,
                                        env_for_path[atom_r].to(cdtype),
                                    )
                                if (
                                    directed_pair_idx is not None
                                    and pair_equiv_for_path is not None
                                ):
                                    coeff_real = coeff_real + torch.einsum(
                                        "c,cq->q",
                                        w_path,
                                        pair_equiv_for_path[int(directed_pair_idx)].to(cdtype),
                                    )
                            else:
                                w_path = self.cg_only_offsite_proj.get_path_weight(
                                    key_idx, k, sp_row, sp_col,
                                    shell_row_idx,
                                    shell_col_idx,
                                ).to(device=device)
                                coeff_real = w_path.new_zeros(2 * int(k) + 1)  # complex
                                if (
                                    directed_pair_idx is not None
                                    and pair_equiv_for_path is not None
                                ):
                                    coeff_real = torch.einsum(
                                        "c,cq->q",
                                        w_path,
                                        pair_equiv_for_path[int(directed_pair_idx)].to(cdtype),
                                    )
                        path_norm = self.path_norms[key_idx].to(device=device, dtype=real_dtype)
                        coeff_real = coeff_real * path_norm
                    elif atom_r == atom_c and is_zero_shift(pair_meta.get("cell_shift")):
                        amp = self.onsite_heads.forward_single(key_idx, pair_state).squeeze(-1)
                        coeff_real = amp * self._environment_harmonic(pos, atom_r, k).to(device=device, dtype=real_dtype)
                        env = features["node_equiv"].get(k)
                        if env is not None:
                            mixed_env = self.onsite_equiv_mix.forward_single(
                                key_idx, env[atom_r].transpose(0, 1),
                            ).squeeze(-1)
                            coeff_real = coeff_real + mixed_env
                        pair_equiv = features["pair_equiv"].get(k)
                        if directed_pair_idx is not None and pair_equiv is not None:
                            mixed_pair = self.onsite_equiv_mix.forward_single(
                                key_idx, pair_equiv[int(directed_pair_idx)].transpose(0, 1),
                            ).squeeze(-1)
                            coeff_real = coeff_real + mixed_pair
                        path_norm = self.path_norms[key_idx].to(device=device, dtype=real_dtype)
                        coeff_real = coeff_real * path_norm * self.path_log_scales[key_idx].exp().to(device=device, dtype=real_dtype)
                    else:
                        amp = self.path_heads.forward_single(key_idx, pair_feat).squeeze(-1)
                        vec = vec_rc.unsqueeze(0)
                        coeff_real = amp * harmonic_values(k, vec, normalize=True).reshape(-1).to(device=device, dtype=real_dtype)
                        pair_equiv = features["pair_equiv"].get(k)
                        if directed_pair_idx is not None and pair_equiv is not None:
                            mixed_edge = self.path_equiv_mix.forward_single(
                                key_idx, pair_equiv[int(directed_pair_idx)].transpose(0, 1),
                            ).squeeze(-1)
                            coeff_real = coeff_real + mixed_edge
                        path_norm = self.path_norms[key_idx].to(device=device, dtype=real_dtype)
                        coeff_real = coeff_real * path_norm * self.path_log_scales[key_idx].exp().to(device=device, dtype=real_dtype)
                    coeff = coeff_real.to(dtype=cdtype)
                    block = torch.einsum("q,qrc->rc", coeff, basis)
                    if self.ictd_fusion_reference_direct_head:
                        coupled_block = coupled_block + block
                    else:
                        coupled_block[row_slices[row_idx], col_slices[col_idx]] = (
                            coupled_block[row_slices[row_idx], col_slices[col_idx]] + block
                        )
        return coupled_block

    def _coupled_path_plan(self, row_l: int, col_l: int) -> Dict[str, Any]:
        cache_key = (int(row_l), int(col_l))
        cached = self._coupled_path_plan_cache.get(cache_key)
        if cached is not None:
            return cached

        row_carriers, row_slices, row_dim = self._carrier_slices(int(row_l))
        col_carriers, col_slices, col_dim = self._carrier_slices(int(col_l))
        paths = []
        paths_by_k: Dict[int, List[Dict[str, Any]]] = {}
        for row_idx, row_ir in enumerate(row_carriers):
            for col_idx, col_ir in enumerate(col_carriers):
                min_k = abs(int(row_ir.two_j) - int(col_ir.two_j)) // 2
                max_k = (int(row_ir.two_j) + int(col_ir.two_j)) // 2
                for k in range(min_k, max_k + 1):
                    key = _path_key(row_l, col_l, row_idx, col_idx, k)
                    if key not in self._path_key_to_idx:
                        continue
                    spec = {
                        "key": key,
                        "row_idx": int(row_idx),
                        "col_idx": int(col_idx),
                        "k": int(k),
                        "row_start": (
                            0 if self.ictd_fusion_reference_direct_head
                            else int(row_slices[row_idx].start)
                        ),
                        "row_stop": (
                            int(row_dim) if self.ictd_fusion_reference_direct_head
                            else int(row_slices[row_idx].stop)
                        ),
                        "col_start": (
                            0 if self.ictd_fusion_reference_direct_head
                            else int(col_slices[col_idx].start)
                        ),
                        "col_stop": (
                            int(col_dim) if self.ictd_fusion_reference_direct_head
                            else int(col_slices[col_idx].stop)
                        ),
                    }
                    paths.append(spec)
                    paths_by_k.setdefault(int(k), []).append(spec)
        paths_by_slice: Dict[Tuple[int, int, int, int], List[Dict[str, Any]]] = {}
        for spec in paths:
            slice_key = (spec["row_start"], spec["row_stop"], spec["col_start"], spec["col_stop"])
            paths_by_slice.setdefault(slice_key, []).append(spec)

        plan = {
            "row_dim": int(row_dim),
            "col_dim": int(col_dim),
            "paths": paths,
            "paths_by_k": paths_by_k,
            "paths_by_slice": paths_by_slice,
        }
        self._coupled_path_plan_cache[cache_key] = plan
        return plan

    def _ensure_shell_pair_features(
        self,
        sample: Dict[str, Any],
        features: Dict[str, Any],
        real_dtype: torch.dtype,
    ) -> Dict[str, Any]:
        if (
            self._uses_atomic_wide_head
            and self.head_style == "cg-only"
            and (
                (
                    features.get("reference_direct_edge_o3_wide")
                    and (
                        features.get("edge_equiv_o3_direct")
                        if self.ictd_fusion_reference_direct_head
                        else features.get("edge_equiv_o3_wide")
                    )
                )
                or (
                    features.get("pair_lookup") is not None
                    and features.get("pair_equiv_o3_wide")
                )
            )
        ):
            return features
        if features.get("shell_attr") is not None and features.get("pair_attr") is not None:
            return features
        out = dict(features)
        out.update(
            self.shell_pair_mp(
                sample=sample,
                atom_features=features["node_attr"],
                atom_backbone=features,
                radial=self.radial,
                block_pairs=select_block_pairs(sample, block_cutoff=self.block_cutoff),
                device=features["node_attr"].device,
                dtype=real_dtype,
            )
        )
        return out

    def _pair_batch_context(
        self,
        sample: Dict[str, Any],
        pair_metas: List[Dict[str, Any]] | None,
        features: Dict[str, Any],
        real_dtype: torch.dtype,
        compiled_group: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        h_node = features["node_attr"]
        pos = features["pos"]
        device = h_node.device
        pair_lookup = features.get("pair_lookup", {})
        direct_edge_wide = bool(
            self._uses_atomic_wide_head
            and self.head_style == "cg-only"
            and features.get("reference_direct_edge_o3_wide")
            and (
                features.get("edge_equiv_o3_direct")
                if self.ictd_fusion_reference_direct_head
                else features.get("edge_equiv_o3_wide")
            )
        )

        if compiled_group is None:
            row_block_indices = [int(pair["row_block"]) for pair in pair_metas]
            col_block_indices = [int(pair["col_block"]) for pair in pair_metas]
            atom_r = torch.tensor(
                [int(sample["basis_blocks"][idx]["atom_index"]) for idx in row_block_indices],
                device=device,
                dtype=torch.long,
            )
            atom_c = torch.tensor(
                [int(sample["basis_blocks"][idx]["atom_index"]) for idx in col_block_indices],
                device=device,
                dtype=torch.long,
            )
            pair_shifts = [normalize_cell_shift(pair.get("cell_shift")) for pair in pair_metas]
            zero_shift = torch.tensor([is_zero_shift(s) for s in pair_shifts], device=device, dtype=torch.bool)
            same_atom = atom_r.eq(atom_c) & zero_shift
            row_block_tensor = torch.tensor(row_block_indices, device=device, dtype=torch.long)
            col_block_tensor = torch.tensor(col_block_indices, device=device, dtype=torch.long)
            shift_tensor = torch.tensor(pair_shifts, device=device, dtype=pos.dtype)
        else:
            row_block_source = compiled_group["row_block_indices"]
            col_block_source = compiled_group["col_block_indices"]
            pair_shift_source = compiled_group["pair_shifts"]
            row_block_indices = (
                row_block_source
                if isinstance(row_block_source, torch.Tensor)
                else list(row_block_source)
            )
            col_block_indices = (
                col_block_source
                if isinstance(col_block_source, torch.Tensor)
                else list(col_block_source)
            )
            pair_shifts = (
                pair_shift_source
                if isinstance(pair_shift_source, torch.Tensor)
                else list(pair_shift_source)
            )
            tensors = self._compiled_group_tensors(compiled_group, device=device, dtype=pos.dtype)
            atom_r = tensors["atom_r"]
            atom_c = tensors["atom_c"]
            same_atom = tensors["same_atom"]
            row_block_tensor = tensors["row_block_indices"]
            col_block_tensor = tensors["col_block_indices"]
            shift_tensor = tensors["cell_shift_tensor"]
        pair_count = int(atom_r.numel())
        # Cache directed_indices + valid_*_idx tensors.  The reference fast
        # path maps each shell-pair target directly to its atomic edge row;
        # all other layouts retain the historical shell-pair lookup.
        if compiled_group is not None:
            dc = compiled_group["device_cache"]
            valid_key = (
                str(device),
                "valid_edge_indices" if direct_edge_wide else "valid_indices",
                id(features.get("edge_lookup")) if direct_edge_wide else id(pair_lookup),
            )
            cached_valid = dc.get(valid_key)
        else:
            cached_valid = None
            dc = None
            valid_key = None
        if cached_valid is None:
            if direct_edge_wide:
                edge_lookup = features.get("edge_lookup", {})
                directed_indices = None
                if edge_lookup and atom_r.numel() > 0:
                    # Every shell-pair group queries the same
                    # atomic-edge topology.  Its dense index table is
                    # geometry-only,
                    # so share the same sample-local cache already used by the
                    # shell-pair paths.
                    edge_index_table_cache = sample.setdefault(
                        "_edge_index_table_cache", {}
                    )
                    edge_index_table_key = (id(edge_lookup), str(device))
                    edge_index_table = edge_index_table_cache.get(
                        edge_index_table_key
                    )
                    if edge_index_table is None:
                        edge_index_table = (
                            self.shell_pair_mp._build_edge_index_table(
                                edge_lookup, device,
                            )
                        )
                        edge_index_table_cache[edge_index_table_key] = (
                            edge_index_table
                        )
                    edge_idx, valid = _lookup_dense_edge_index_table(
                        edge_index_table,
                        atom_r,
                        atom_c,
                        shift_tensor,
                    )
                    valid_local_idx = torch.where(valid)[0].contiguous()
                    valid_directed_idx = edge_idx.index_select(
                        0, valid_local_idx,
                    ).contiguous()
                else:
                    valid_local_idx = torch.empty(
                        0, device=device, dtype=torch.long,
                    )
                    valid_directed_idx = torch.empty(
                        0, device=device, dtype=torch.long,
                    )
            else:
                directed_indices = []
                for row_idx, col_idx, shift in zip(row_block_indices, col_block_indices, pair_shifts):
                    directed_idx = pair_lookup.get((row_idx, col_idx, normalize_cell_shift(shift)))
                    if directed_idx is None and is_zero_shift(shift):
                        directed_idx = pair_lookup.get((row_idx, col_idx))
                    directed_indices.append(None if directed_idx is None else int(directed_idx))
                valid_positions = [
                    (local_idx, directed_idx)
                    for local_idx, directed_idx in enumerate(directed_indices)
                    if directed_idx is not None
                ]
                if valid_positions:
                    valid_local_idx = torch.tensor([item[0] for item in valid_positions], device=device, dtype=torch.long)
                    valid_directed_idx = torch.tensor([item[1] for item in valid_positions], device=device, dtype=torch.long)
                else:
                    valid_local_idx = torch.empty(0, device=device, dtype=torch.long)
                    valid_directed_idx = torch.empty(0, device=device, dtype=torch.long)
            cached_valid = (directed_indices, valid_local_idx, valid_directed_idx)
            if dc is not None and valid_key is not None:
                dc[valid_key] = cached_valid
        directed_indices, valid_local_idx, valid_directed_idx = cached_valid

        if (
            self._uses_atomic_wide_head
            and self.head_style == "cg-only"
        ):
            # The reference CG-only branch below consumes only atom/species,
            # shell labels and the gathered wide carrier.  Avoid recreating
            # scalar pair states, RBFs and pair-head inputs that cannot affect
            # its coefficients.
            return {
                "row_block_indices": row_block_indices,
                "col_block_indices": col_block_indices,
                "row_block_tensor": row_block_tensor,
                "col_block_tensor": col_block_tensor,
                "atom_r": atom_r,
                "atom_c": atom_c,
                "same_atom": same_atom,
                "cell_shifts": pair_shifts,
                "directed_indices": directed_indices,
                "valid_local_idx": valid_local_idx,
                "valid_directed_idx": valid_directed_idx,
            }

        shell_attr = features["shell_attr"]
        pair_attr = features["pair_attr"]
        vec = pos.index_select(0, atom_c) - pos.index_select(0, atom_r)
        if is_periodic_sample(sample):
            cell = cell_matrix(sample, device=device, dtype=pos.dtype)
            vec = vec + torch.einsum("ni,ij->nj", shift_tensor, cell)
        distance = _exact_zero_vector_norm(vec, same_atom)
        rbf = self.radial(distance).reshape(pair_count, -1)

        # Build pair_state using vectorized index_select + scatter; avoids the
        # per-pair Python iteration that would otherwise dispatch one
        # ``pair_attr[int(idx)]`` slice per pair (thousands of selects).
        pair_state = h_node.new_zeros(pair_count, self.head_hidden_dim)
        if valid_local_idx.numel() > 0:
            pair_state.index_copy_(
                0,
                valid_local_idx,
                pair_attr.index_select(0, valid_directed_idx),
            )

        pair_feat = torch.cat(
            [
                shell_attr.index_select(0, row_block_tensor),
                shell_attr.index_select(0, col_block_tensor),
                pair_state,
                rbf,
                same_atom.to(dtype=real_dtype).unsqueeze(-1),
            ],
            dim=-1,
        )
        return {
            "row_block_indices": row_block_indices,
            "col_block_indices": col_block_indices,
            "row_block_tensor": row_block_tensor,
            "col_block_tensor": col_block_tensor,
            "atom_r": atom_r,
            "atom_c": atom_c,
            "same_atom": same_atom,
            "vec": vec,
            "cell_shifts": pair_shifts,
            "pair_state": pair_state,
            "pair_feat": pair_feat,
            "directed_indices": directed_indices,
            "valid_local_idx": valid_local_idx,
            "valid_directed_idx": valid_directed_idx,
        }

    def _path_key_indices(
        self, keys: List[str], device: torch.device,
    ) -> torch.Tensor:
        """Convert a list of path keys to the index tensor used by banked
        gathers (BankedLinear / banked path_log_scales / banked path_norms).

        Cached per ``(keys_tuple, device)`` on the module instance so the per-
        call cost is a dict lookup. Without the cache each call would build a
        fresh ``torch.tensor([...], device='cuda')``, which is a CPU→GPU
        memcpy and aborts CUDA Graph capture.
        """
        cache_key = (tuple(keys), str(device))
        cached = self._path_key_indices_cache.get(cache_key)
        if cached is not None:
            return cached
        out = torch.tensor(
            [self._path_key_to_idx[k] for k in keys],
            device=device, dtype=torch.long,
        )
        self._path_key_indices_cache[cache_key] = out
        return out

    def _reference_direct_channels_for_keys(
        self,
        keys: List[str],
        shell_row: torch.Tensor,
        shell_col: torch.Tensor,
    ) -> torch.Tensor:
        """Map each ``(path, zeta_row, zeta_col)`` to DeepH net-out copy.

        The first half of every exact reference carrier stores real target
        coefficients and the second half stores the matching imaginary
        coefficients.  This lookup is sample-discrete and fixed; the only
        learned operation is the shared carrier Linear applied once per
        atomic edge in :meth:`_backbone_features`.
        """

        if not self.ictd_fusion_reference_direct_head:
            raise RuntimeError("reference direct channel lookup requires the direct head")
        device = shell_row.device
        key_idx = self._path_key_indices(keys, device)
        max_n = int(self.head_shell_max_multiplicity)
        flat_idx = (
            (
                key_idx.reshape(1, -1) * max_n
                + shell_row.to(dtype=torch.long).reshape(-1, 1)
            )
            * max_n
            + shell_col.to(dtype=torch.long).reshape(-1, 1)
        )
        return self._reference_direct_channel_map.reshape(-1).index_select(
            0, flat_idx.reshape(-1),
        ).reshape(flat_idx.shape)

    def _reference_direct_shell_n_layout(
        self, sample: Dict[str, Any],
    ) -> Tuple[Tuple[Tuple[int, int, int], int], ...]:
        """Map ``(compact_species, l, zeta)`` to the absolute stats ``n``.

        Direct readout channels use compact within-l zeta indices, whereas
        the historical target-statistics cache is keyed by the absolute shell
        ``n`` stored in ``basis_blocks``.  The mapping is species-dependent
        in principle, so derive and validate it from the actual sample rather
        than assuming Bi and Te share an orbital ordering.
        """
        if self.shift_scale is None:
            return ()
        z_raw = tuple(
            int(value)
            for value in sample["Z"].detach().cpu().reshape(-1).tolist()
        )
        configured_species = self.model_config.get("species_list")
        if configured_species:
            z_to_compact = {
                int(z): idx
                for idx, z in enumerate(
                    sorted(set(int(value) for value in configured_species))
                )
            }
        elif self.shift_scale.num_species == 1:
            z_to_compact = {int(z): 0 for z in set(z_raw)}
        else:
            raise RuntimeError(
                "species-conditioned direct shift_scale needs species_list"
            )

        basis_blocks = sample.get("basis_blocks", [])
        zeta_indices = _compact_shell_zeta_indices(basis_blocks)
        layout: Dict[Tuple[int, int, int], int] = {}
        for block, zeta in zip(basis_blocks, zeta_indices):
            atom_idx = int(block.get("atom_index", -1))
            if not (0 <= atom_idx < len(z_raw)):
                raise RuntimeError("basis block has an invalid atom index")
            atomic_number = z_raw[atom_idx]
            if atomic_number not in z_to_compact:
                raise RuntimeError(
                    f"basis block species Z={atomic_number} is not configured"
                )
            key = (
                int(z_to_compact[atomic_number]),
                int(block.get("l", 0)),
                int(zeta),
            )
            absolute_n = int(block.get("n", 0))
            previous = layout.get(key)
            if previous is not None and previous != absolute_n:
                raise RuntimeError(
                    "inconsistent absolute shell n across atoms of the same "
                    f"species for key={key}: {previous} vs {absolute_n}"
                )
            layout[key] = absolute_n
        return tuple(sorted(layout.items()))

    def _reference_direct_affine_banks(
        self,
        sample: Dict[str, Any],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Dict[Carrier, Tuple[torch.Tensor, torch.Tensor]]:
        """Build fixed ``(scale, shift)`` banks in direct carrier channels.

        Banks have shape ``(off/on, species_row, species_col, real_width)``.
        ``real_width`` contains DeepH's concatenated real and imaginary target
        copies.  Building them once per basis layout moves the exact same
        affine from millions of expanded AO path rows to the much smaller
        atomic-edge carrier.
        """
        if self.shift_scale is None:
            return {}
        layout_signature = self._reference_direct_shell_n_layout(sample)
        layout = dict(layout_signature)
        source_items = tuple(
            sorted(self.shift_scale.named_buffers(), key=lambda item: item[0])
        )
        source_versions = tuple(
            (name, int(buffer._version)) for name, buffer in source_items
        )
        cache_key = (
            layout_signature,
            str(device),
            str(dtype),
            source_versions,
        )
        cached = self._reference_direct_affine_bank_cache.get(cache_key)
        if cached is not None:
            return cached

        # Source buffers are small after bucket compaction.  Copy each once,
        # fill all scalar channel tables on CPU, then issue one device copy per
        # carrier instead of thousands of scalar CUDA assignments.
        source_cpu = {
            name: buffer.detach().cpu() for name, buffer in source_items
        }
        source_dtype = (
            next(iter(source_cpu.values())).dtype
            if source_cpu
            else torch.float32
        )
        path_norm_cpu = self.path_norms.detach().cpu()
        num_species = int(self.shift_scale.num_species)
        banks: Dict[Carrier, Tuple[torch.Tensor, torch.Tensor]] = {}
        local_path_maps: Dict[Tuple[int, int, int], Dict[int, int]] = {}

        for carrier, targets in self._reference_direct_targets_by_carrier.items():
            complex_width = len(targets)
            scale = torch.ones(
                (2, num_species, num_species, complex_width),
                dtype=source_dtype,
            )
            shift_re = torch.zeros_like(scale)
            shift_im = torch.zeros_like(scale)
            for channel_idx, (global_idx, shell_row, shell_col) in enumerate(targets):
                row_l, col_l, _ri, _ci, k, *_rest = self._path_specs[global_idx]
                path_bucket = (int(row_l), int(col_l), int(k))
                if self.shift_scale.per_path:
                    local_map = local_path_maps.get(path_bucket)
                    if local_map is None:
                        local_map = {
                            global_path: local_path
                            for local_path, global_path in enumerate(
                                self.shift_scale._bucket_path_indices(*path_bucket)
                            )
                        }
                        local_path_maps[path_bucket] = local_map
                    if int(global_idx) not in local_map:
                        raise RuntimeError(
                            f"direct path {global_idx} is absent from bucket {path_bucket}"
                        )
                    local_path_idx: int | None = local_map[int(global_idx)]
                else:
                    local_path_idx = None

                norm = float(path_norm_cpu[int(global_idx)])
                if norm == 0.0:
                    raise RuntimeError("direct path normalization cannot be zero")
                for onsite_idx, onsite in enumerate((False, True)):
                    if not self.shift_scale.has_bucket(
                        onsite, int(row_l), int(col_l), int(k)
                    ):
                        continue
                    scale_buf = source_cpu[
                        self.shift_scale._scale_buf(
                            onsite, int(row_l), int(col_l), int(k)
                        )
                    ]
                    shift_allowed = self.shift_scale._allows_shift(
                        int(row_l), int(col_l), int(k)
                    )
                    sh_re_buf = (
                        source_cpu[
                            self.shift_scale._shift_re_buf(
                                onsite, int(row_l), int(col_l)
                            )
                        ]
                        if shift_allowed
                        else None
                    )
                    sh_im_buf = (
                        source_cpu[
                            self.shift_scale._shift_im_buf(
                                onsite, int(row_l), int(col_l)
                            )
                        ]
                        if shift_allowed
                        else None
                    )
                    for species_row in range(num_species):
                        absolute_row = layout.get(
                            (species_row, int(row_l), int(shell_row))
                        )
                        if absolute_row is None:
                            continue
                        for species_col in range(num_species):
                            absolute_col = layout.get(
                                (species_col, int(col_l), int(shell_col))
                            )
                            if absolute_col is None:
                                continue
                            nr = 0 if self.shift_scale.coarse_n else int(absolute_row)
                            nc = 0 if self.shift_scale.coarse_n else int(absolute_col)
                            if not (
                                0 <= nr < int(scale_buf.shape[0])
                                and 0 <= nc < int(scale_buf.shape[1])
                            ):
                                continue
                            source_idx = (
                                (nr, nc, species_row, species_col, local_path_idx)
                                if self.shift_scale.per_path
                                else (nr, nc, species_row, species_col)
                            )
                            target_idx = (
                                onsite_idx, species_row, species_col, channel_idx
                            )
                            scale[target_idx] = scale_buf[source_idx]
                            if shift_allowed:
                                # The block head multiplies path_norm after
                                # reading the edge carrier.  Divide the early
                                # shift so that the final physical shift stays
                                # identical for non-unit path normalization.
                                shift_re[target_idx] = sh_re_buf[source_idx] / norm
                                shift_im[target_idx] = sh_im_buf[source_idx] / norm

            scale_full = torch.cat((scale, scale), dim=-1).to(
                device=device, dtype=dtype,
            )
            shift_full = torch.cat((shift_re, shift_im), dim=-1).to(
                device=device, dtype=dtype,
            )
            banks[carrier] = (scale_full, shift_full)

        # Buffers are fixed after initialization/load.  Retain only the most
        # recent version so a deliberate in-place test mutation cannot leave
        # stale device banks or grow the cache without bound.
        self._reference_direct_affine_bank_cache.clear()
        self._reference_direct_affine_bank_cache[cache_key] = banks
        return banks

    def _apply_reference_direct_edge_affine(
        self,
        sample: Dict[str, Any],
        features: Dict[str, Any],
    ) -> None:
        """Apply target affine once per atomic edge with identity backward."""
        if (
            not self._reference_direct_edge_affine_enabled
            or self.shift_scale is None
            or not self.shift_scale.known_buckets()
            or self._coeff_stats_collector is not None
        ):
            return
        direct = features.get("edge_equiv_o3_direct")
        if not direct:
            return
        profile_limit = max(0, int(os.environ.get("ICTD_PROFILE_STEPS", "0")))
        profile_index = int(getattr(self, "_edge_affine_profile_calls", 0))
        profile = profile_index < profile_limit
        if profile:
            self._edge_affine_profile_calls = profile_index + 1
            if next(iter(direct.values())).device.type == "cuda":
                torch.cuda.synchronize(next(iter(direct.values())).device)
            import time as _time
            profile_start = _time.perf_counter()
        sample_block = next(iter(direct.values()))
        banks = self._reference_direct_affine_banks(
            sample,
            device=sample_block.device,
            dtype=sample_block.dtype,
        )
        if profile and sample_block.device.type == "cuda":
            torch.cuda.synchronize(sample_block.device)
        if profile:
            profile_banks_end = _time.perf_counter()
        src = features["edge_src"]
        dst = features["edge_dst"]
        edge_shifts = features["edge_shifts"]
        species = features["compact_species"]
        onsite = src.eq(dst) & edge_shifts.eq(0).all(dim=-1)
        species_row = species.index_select(0, src).to(dtype=torch.long)
        species_col = species.index_select(0, dst).to(dtype=torch.long)
        num_species = int(self.shift_scale.num_species)
        bank_row = (
            onsite.to(dtype=torch.long) * (num_species * num_species)
            + species_row * num_species
            + species_col
        )
        if profile and sample_block.device.type == "cuda":
            torch.cuda.synchronize(sample_block.device)
        if profile:
            profile_index_end = _time.perf_counter()

        calibrated: Dict[Carrier, torch.Tensor] = {}
        profile_carriers: List[Tuple[Carrier, float, Tuple[int, ...]]] = []
        for carrier, block in direct.items():
            if profile:
                carrier_start = _time.perf_counter()
            scale_bank, shift_bank = banks[carrier]
            width = int(block.shape[1])
            flat_scale = scale_bank.reshape(2 * num_species * num_species, -1)
            flat_shift = shift_bank.reshape(2 * num_species * num_species, -1)
            if int(flat_scale.shape[1]) != width:
                raise RuntimeError(
                    f"direct affine width mismatch for carrier={carrier}: "
                    f"bank={int(flat_scale.shape[1])}, edge={width}"
                )
            scale_edge = flat_scale.index_select(0, bank_row).unsqueeze(-1)
            shift_edge = flat_shift.index_select(0, bank_row).unsqueeze(-1)
            # MACE-H detach trick, now before shell-block expansion.  The
            # forward is scale*block+shift and the exact backward derivative
            # with respect to the learned direct carrier remains identity.
            calibrated[carrier] = _IdentityBackwardAffine.apply(
                block, scale_edge, shift_edge,
            )
            if profile and block.device.type == "cuda":
                torch.cuda.synchronize(block.device)
            if profile:
                profile_carriers.append(
                    (carrier, _time.perf_counter() - carrier_start, tuple(block.shape))
                )
        features["edge_equiv_o3_direct"] = calibrated
        features["reference_direct_shift_scale_applied"] = True
        if profile:
            profile_end = _time.perf_counter()
            carrier_text = ",".join(
                f"{carrier}:{elapsed:.6f}s:{shape}"
                for carrier, elapsed, shape in profile_carriers
            )
            print(
                "[edge-affine-profile] "
                f"call={profile_index + 1} edges={int(src.numel())} "
                f"banks_s={profile_banks_end-profile_start:.6f} "
                f"index_s={profile_index_end-profile_banks_end:.6f} "
                f"carrier_total_s={profile_end-profile_index_end:.6f} "
                f"carriers={carrier_text}",
                flush=True,
            )

    def _head_shell_indices(self, sample: Dict[str, Any]) -> Tuple[int, ...]:
        """Resolve and validate the shell-bank index for every basis block.

        ``absolute`` preserves historical checkpoints.  ``within-l`` uses a
        compact radial ``zeta`` ordinal and therefore needs only
        ``max_l multiplicity`` slots rather than ``max(global n)+1`` slots.
        The result is sample-static and cached as CPU integers; device tensor
        caching remains in the vectorized caller.
        """

        basis_blocks = sample.get("basis_blocks", [])
        cache = sample.setdefault("_head_shell_indices_cache", {})
        cache_key = (
            self.head_shell_index_mode,
            self.head_shell_max_multiplicity,
            id(basis_blocks),
        )
        cached = cache.get(cache_key)
        if cached is not None:
            return cached
        if self.head_shell_index_mode == "within-l":
            indices = _compact_shell_zeta_indices(basis_blocks)
        else:
            indices = tuple(int(block.get("n", 0)) for block in basis_blocks)
        invalid = [
            (idx, value)
            for idx, value in enumerate(indices)
            if value < 0 or value >= self.head_shell_max_multiplicity
        ]
        if invalid:
            block_idx, value = invalid[0]
            raise ValueError(
                "CG shell-bank index exceeds configured multiplicity: "
                f"basis_block={block_idx}, index={value}, "
                f"mode={self.head_shell_index_mode!r}, "
                f"head_shell_max_multiplicity={self.head_shell_max_multiplicity}"
            )
        cache[cache_key] = indices
        return indices

    def _batched_scalar_heads(
        self,
        keys: List[str],
        x: torch.Tensor,
        *,
        onsite: bool,
    ) -> torch.Tensor:
        if not keys:
            return x.new_zeros(x.shape[0], 0)
        heads = self.onsite_heads if onsite else self.path_heads
        idx = self._path_key_indices(keys, x.device)
        return heads.batched_forward(idx, x)

    def _batched_equiv_mix(
        self,
        keys: List[str],
        x: torch.Tensor,
        *,
        onsite: bool,
    ) -> torch.Tensor:
        """Banked counterpart of ``{onsite,path}_equiv_mix[key](x.transpose(1, 2)).squeeze(-1)``.

        Input x shape: ``(n, equiv_channels, qdim)`` — feed pre-transpose so
        the einsum absorbs the dimension swap and avoids the contiguous copy
        ``nn.Linear`` would force on the transposed view. Returns
        ``(n, qdim, K)``.
        """
        if not keys:
            qdim = int(x.shape[2]) if x.dim() >= 3 else 0
            return x.new_zeros(x.shape[0], qdim, 0)
        mix = self.onsite_equiv_mix if onsite else self.path_equiv_mix
        idx = self._path_key_indices(keys, x.device)
        # Banked weight has shape (K, 1, equiv_channels); squeeze(1) → (K, equiv_channels).
        weights = mix.weight.index_select(0, idx).squeeze(1)
        return torch.einsum("ncq,kc->nqk", x, weights)

    def _cg_only_weights_for_keys(
        self,
        keys: List[str],
        k_out: int,
        device: torch.device,
        *,
        onsite: bool,
        species_row: torch.Tensor | None = None,
        species_col: torch.Tensor | None = None,
        shell_row: torch.Tensor | None = None,
        shell_col: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Gather the per-l weight rows corresponding to ``keys`` (which
        all share the same output l = ``k_out``) from the CG-only
        projection.

        When ``species_row`` and ``species_col`` (both ``(B,)`` long
        tensors of compact species indices) are provided AND the
        projection has ``num_species > 1``, the per-pair specialised
        weights are gathered — output shape ``(B, n_keys, channels)``.
        Otherwise returns the shared ``(n_keys, channels)`` weights.
        """
        proj = self.cg_only_onsite_proj if onsite else self.cg_only_offsite_proj
        # Build the complex weight tensor from real + imaginary parts.
        # PyTorch's matmul / einsum auto-promotes when one operand is
        # complex and the other (``pair_equiv``) is real, so downstream
        # einsums need no dtype change.
        full_re = proj.weights[str(int(k_out))]
        full_im = proj.weights_im[str(int(k_out))]
        full = torch.complex(full_re, full_im)
        idx = self._path_key_indices(keys, device)
        local_idx = self._path_local_idx_in_l_buf.to(device=device).index_select(0, idx)
        if proj.shell_specialized:
            if shell_row is None or shell_col is None:
                raise ValueError("shell-specialized CG head requires n_row/n_col")
            if species_row is None:
                species_row = torch.zeros_like(shell_row)
            if proj.diagonal_species_only:
                # Onsite compact layout: (N, N, S, n_paths, channels).
                n_species = proj.num_species
                flat_w = full.reshape(
                    proj.max_n * proj.max_n * n_species,
                    full.shape[-2],
                    full.shape[-1],
                )
                flat_w = flat_w.index_select(1, local_idx)
                flat_idx = (
                    shell_row.to(dtype=torch.long) * int(proj.max_n)
                    + shell_col.to(dtype=torch.long)
                ) * int(n_species) + species_row.to(dtype=torch.long)
                return flat_w.index_select(0, flat_idx)
            if species_col is None:
                species_col = torch.zeros_like(shell_col)
            # full: (N, N, S, S, n_paths, channels). Collapse all
            # discrete labels into one bank axis, then gather the bank and
            # path axes with index_select. The remaining channel/m action is
            # unchanged, so this specialization commutes with O(3).
            n_species = proj.num_species
            flat_w = full.reshape(
                proj.max_n * proj.max_n * n_species * n_species,
                full.shape[-2],
                full.shape[-1],
            )
            flat_w = flat_w.index_select(1, local_idx)
            flat_idx = (
                (
                    shell_row.to(dtype=torch.long) * int(proj.max_n)
                    + shell_col.to(dtype=torch.long)
                )
                * int(n_species)
                + species_row.to(dtype=torch.long)
            ) * int(n_species) + species_col.to(dtype=torch.long)
            return flat_w.index_select(0, flat_idx)
        if proj.diagonal_species_only:
            selected = full.index_select(1, local_idx)
            if species_row is None or proj.num_species == 1:
                return selected[0]
            return selected.index_select(0, species_row.to(dtype=torch.long))
        if (
            species_row is None or species_col is None or proj.num_species == 1
        ):
            return full[0, 0].index_select(0, local_idx)
        # Per-pair gather. Flatten the leading ``(S, S)`` species-pair
        # dims and use a single ``index_select`` over the flat species-
        # pair axis instead of 2D advanced indexing. ``index_select``
        # ships a single CUDA kernel and is much cheaper than
        # ``w[species_row, species_col]`` (which dispatches multiple
        # kernels for 2D advanced indexing). Both have the same gather
        # pattern and produce identical results, but the flat form gets
        # the kernel-launch overhead reduced and stays CUDA-Graph-clean.
        n_species = proj.num_species
        # ``full.reshape(...)`` is a view (no copy) since the species
        # dims are the outermost contiguous axes.
        flat_w = full.reshape(
            n_species * n_species, full.shape[2], full.shape[3],
        )  # (S², n_paths, channels)
        flat_w = flat_w.index_select(1, local_idx)  # (S², n_keys, channels)
        flat_idx = species_row.to(dtype=torch.long) * int(n_species) + species_col.to(dtype=torch.long)
        return flat_w.index_select(0, flat_idx)     # (B, n_keys, channels)

    def _batched_coupled_operator_blocks_for_group(
        self,
        sample: Dict[str, Any],
        pair_metas: List[Dict[str, Any]] | None,
        features: Dict[str, Any],
        real_dtype: torch.dtype,
        compiled_group: Dict[str, Any] | None = None,
    ) -> torch.Tensor:
        if compiled_group is None and not pair_metas:
            h_node = features["node_attr"]
            return h_node.new_zeros((0, 0, 0), dtype=_complex_dtype_for_real(real_dtype))
        h_node = features["node_attr"]
        device = h_node.device
        cdtype = _complex_dtype_for_real(real_dtype)
        if (
            self.ictd_fusion_reference_direct_head
            and self._reference_direct_edge_affine_enabled
            and self.shift_scale is not None
            and self.shift_scale.known_buckets()
            and not features.get("reference_direct_shift_scale_applied", False)
        ):
            raise RuntimeError(
                "direct shift_scale must be applied once on the atomic-edge "
                "carrier before AO block expansion"
            )
        if compiled_group is not None:
            row_l = int(compiled_group["group_key"][0])
            col_l = int(compiled_group["group_key"][1])
            batch_size = len(compiled_group["row_block_indices"])
        else:
            assert pair_metas is not None
            row_block = sample["basis_blocks"][int(pair_metas[0]["row_block"])]
            col_block = sample["basis_blocks"][int(pair_metas[0]["col_block"])]
            row_l = int(row_block.get("l", 0))
            col_l = int(col_block.get("l", 0))
            batch_size = len(pair_metas)
        plan = self._coupled_path_plan(row_l, col_l)
        prepared_specifications = None
        if (
            getattr(self, "_reference_direct_prepared_contraction", False)
            and self.ictd_fusion_reference_direct_head
            and self._reference_direct_flat_contraction_enabled
            and self._uses_atomic_wide_head
            and self.head_style == "cg-only"
            and self.use_opposite_parity
            and compiled_group is not None
            and features.get("reference_direct_edge_o3_wide")
            and (
                features.get("reference_direct_shift_scale_applied", False)
                or self.shift_scale is None
                or not self.shift_scale.known_buckets()
            )
            and self._coeff_stats_collector is None
            and not self.path_norms.requires_grad
            and plan["paths"]
        ):
            # Only topology, fixed path norms and the already-cached CG basis
            # enter this plan. Geometry features and all physical coefficients
            # are supplied anew on every call, including geometry derivatives.
            prepared_cache = compiled_group.setdefault("prepared_direct_cache", {})
            prepared_key = (
                id(self), id(features.get("edge_lookup")), id(sample.get("basis_blocks")),
                str(device), str(real_dtype), id(self.path_norms), self.path_norms._version,
                self.head_shell_index_mode, self.head_shell_max_multiplicity,
            )
            prepared = prepared_cache.get(prepared_key)
            if prepared is not None:
                return prepared(features["edge_equiv_o3_direct"])
            prepared_specifications = []
        coupled = h_node.new_zeros(
            (batch_size, int(plan["row_dim"]), int(plan["col_dim"])),
            dtype=cdtype,
        )
        if not plan["paths"]:
            return coupled

        ctx = self._pair_batch_context(sample, pair_metas, features, real_dtype, compiled_group=compiled_group)

        # Mixed onsite/offsite groups still hit the per-pair fallback. The
        # vectorized path below handles all-onsite or all-offsite groups.
        # ``_compiled_pair_batch`` groups by (row_l, col_l, same_atom) so
        # within a group ``same_atom`` is uniform: we read the bool from the
        # group_key tuple directly instead of calling ``.any()/.all()`` on the
        # GPU tensor — those would force a host-device sync every step and
        # block CUDA Graph capture.
        if compiled_group is not None:
            same_atom_all = bool(compiled_group["group_key"][2])
            same_atom_any = same_atom_all
        else:
            same_atom_all = bool(ctx["same_atom"].all())
            same_atom_any = bool(ctx["same_atom"].any())
        if same_atom_any and not same_atom_all:
            out = []
            assert pair_metas is not None
            for pair_meta in pair_metas:
                out.append(self._coupled_operator_block(sample, pair_meta, features, real_dtype))
            return torch.stack(out, dim=0)

        # Bank coeffs per output l (k_val): one (N_keys_for_k, B, qdim) tensor.
        # Bases can't be stacked across all keys of a k_val because each path
        # writes to a distinct (R_slice, C_slice) — keep their stack inside
        # the per-(slice, k_val) loop. They're constant buffers anyway, so
        # stacking them doesn't introduce new autograd edges.
        coeff_per_k: Dict[int, torch.Tensor] = {}

        # Build per-pair (n_row, n_col) target-statistic tensors once per call.
        # ``block_n_t`` (per-basis-block absolute shell index) is sample-static and
        # cached on the sample dict to avoid re-allocation per forward.
        # Shift/scale continues to use this historical absolute n label. The
        # CG head may independently use the compact within-l radial zeta below.
        n_tensor_cache = sample.setdefault('_block_n_cache', {})
        n_cache_key = (str(device), id(sample.get('basis_blocks')))
        block_n_t = n_tensor_cache.get(n_cache_key)
        if block_n_t is None:
            basis_blocks_ = sample.get('basis_blocks', [])
            block_n_t = torch.tensor(
                [int(b.get('n', 0)) for b in basis_blocks_],
                device=device, dtype=torch.long,
            )
            n_tensor_cache[n_cache_key] = block_n_t
        n_row_t = block_n_t.index_select(0, ctx['row_block_tensor'])
        n_col_t = block_n_t.index_select(0, ctx['col_block_tensor'])

        head_shell_row_t = n_row_t
        head_shell_col_t = n_col_t
        proj_for_shell = (
            self.cg_only_onsite_proj if same_atom_all
            else self.cg_only_offsite_proj
        )
        if (
            self.head_style == "cg-only"
            and (
                self.ictd_fusion_reference_direct_head
                or (
                    proj_for_shell is not None
                    and proj_for_shell.shell_specialized
                )
            )
        ):
            head_shell_cache = sample.setdefault('_head_shell_tensor_cache', {})
            head_shell_cache_key = (
                str(device),
                self.head_shell_index_mode,
                self.head_shell_max_multiplicity,
                id(sample.get('basis_blocks')),
            )
            block_head_shell_t = head_shell_cache.get(head_shell_cache_key)
            if block_head_shell_t is None:
                block_head_shell_t = torch.tensor(
                    self._head_shell_indices(sample),
                    device=device,
                    dtype=torch.long,
                )
                head_shell_cache[head_shell_cache_key] = block_head_shell_t
            head_shell_row_t = block_head_shell_t.index_select(
                0, ctx['row_block_tensor']
            )
            head_shell_col_t = block_head_shell_t.index_select(
                0, ctx['col_block_tensor']
            )

        for k, path_specs in plan["paths_by_k"].items():
            if not path_specs:
                continue
            qdim = 2 * int(k) + 1
            if self.use_opposite_parity:
                # Every irreducible component of an (l_r,l_c) operator block
                # has parity p_r*p_c=(-1)^(l_r+l_c), independent of its rank
                # k. Selecting by k alone silently feeds the wrong inversion
                # carrier whenever (-1)^k differs from the block parity.
                output_parity = (
                    1 if (int(row_l) + int(col_l)) % 2 == 0 else -1
                )
                pair_o3_source = features.get("pair_equiv_o3", {})
                if features.get("reference_direct_edge_o3_wide"):
                    pair_o3_source = (
                        features["edge_equiv_o3_direct"]
                        if self.ictd_fusion_reference_direct_head
                        else features["edge_equiv_o3_wide"]
                    )
                elif (
                    (not same_atom_all or self._uses_atomic_wide_head)
                    and features.get("pair_equiv_o3_wide")
                ):
                    pair_o3_source = features["pair_equiv_o3_wide"]
                pair_equiv = pair_o3_source.get(
                    (int(k), int(output_parity))
                )
                env = (
                    None
                    if self._uses_atomic_wide_head
                    else features.get("node_equiv_o3", {}).get(
                        (int(k), int(output_parity))
                    )
                )
                if pair_equiv is None:
                    raise RuntimeError(
                        "Full-O(3) head is missing pair carrier "
                        f"(k={k}, parity={output_parity})"
                    )
                if (
                    same_atom_all
                    and env is None
                    and not self._uses_atomic_wide_head
                ):
                    raise RuntimeError(
                        "Full-O(3) onsite head is missing node carrier "
                        f"(k={k}, parity={output_parity})"
                    )
            else:
                pair_equiv = features["pair_equiv"].get(k)
                env = features["node_equiv"].get(k)
            keys = [spec["key"] for spec in path_specs]
            n_keys = len(keys)
            # Defaults so the shift_scale hook below has well-defined
            # locals on non-cg-only branches (banked head etc.). The
            # cg-only block re-assigns these from ``compact_species``.
            species_row: torch.Tensor | None = None
            species_col: torch.Tensor | None = None

            if self.head_style == "cg-only":
                # DeepH-E3-style: no scalar amp × Y_k. coeff = sum of
                # equiv-channel projections from node_equiv (onsite) or
                # pair_equiv (offsite + onsite contribution).
                #
                # Species-pair specialisation: when the projection has
                # ``num_species > 1`` we gather a separate ``W_k`` slice
                # per (species_row, species_col) atom-pair type. Without
                # ``compact_species`` in features (legacy mode) the
                # gather collapses to the shared ``[0, 0]`` weight.
                compact_species = features.get("compact_species")
                proj_for_check = (
                    self.cg_only_onsite_proj if same_atom_all
                    else self.cg_only_offsite_proj
                )
                # Target shift/scale remains species-conditioned even when
                # the DeepH-compatible projection weights are shared.  These
                # are two independent decisions: collapsing the head bank to
                # one species must not silently route every Bi/Te target
                # statistic through slot zero.
                if compact_species is not None:
                    species_row = compact_species.index_select(0, ctx["atom_r"])
                    species_col = compact_species.index_select(0, ctx["atom_c"])
                else:
                    species_row = None
                    species_col = None
                coeff_all = h_node.new_zeros(
                    (batch_size, qdim, n_keys), dtype=cdtype,
                )
                if self.ictd_fusion_reference_direct_head:
                    # Exact DeepH topology: select one real/imaginary target
                    # copy from the already linearly mixed atomic-edge
                    # carrier.  There is no second per-path/species learned
                    # projection and no separate node contribution onsite;
                    # self blocks read the atomic self-loop edge exactly as
                    # DeepH's final ``lin_edge`` does.
                    direct_channels = self._reference_direct_channels_for_keys(
                        keys, head_shell_row_t, head_shell_col_t,
                    )
                    if pair_equiv is not None and ctx["valid_local_idx"].numel() > 0:
                        valid_local_idx = ctx["valid_local_idx"]
                        channel_valid = direct_channels.index_select(
                            0, valid_local_idx,
                        )
                        complex_width = int(
                            self._reference_direct_complex_widths[
                                (int(k), int(output_parity))
                            ]
                        )
                        if getattr(self, "_reference_direct_select_before_expand", False):
                            pair_contrib_valid = select_reference_direct_channels(
                                pair_equiv, ctx["valid_directed_idx"], channel_valid,
                                complex_width=complex_width,
                            ).permute(0, 2, 1)
                        else:
                            pair_selected = pair_equiv.index_select(0, ctx["valid_directed_idx"])
                            gather_idx = channel_valid.unsqueeze(-1).expand(-1, -1, qdim)
                            real_part = torch.gather(pair_selected, 1, gather_idx)
                            imag_part = torch.gather(pair_selected, 1, gather_idx+complex_width)
                            pair_contrib_valid = torch.complex(real_part, imag_part).permute(0, 2, 1)
                        coeff_all.index_copy_(
                            0, valid_local_idx, pair_contrib_valid,
                        )
                else:
                    use_species_split = (
                        species_row is not None
                        and proj_for_check is not None
                        and proj_for_check.num_species > 1
                    )
                    if use_species_split:
                        weight_species_row = species_row
                        weight_species_col = species_col
                    else:
                        weight_species_row = None
                        weight_species_col = None
                    w_keys = self._cg_only_weights_for_keys(
                        keys, int(k), device, onsite=same_atom_all,
                        species_row=weight_species_row,
                        species_col=weight_species_col,
                        shell_row=head_shell_row_t,
                        shell_col=head_shell_col_t,
                    )  # (B, n_keys, channels) if species split, else (n_keys, channels)
                    # ``einsum_pattern`` switches between shared- and per-pair
                    # weight modes. Both produce the same ``(B, qdim, n_keys)``
                    # output.
                    einsum_pattern = (
                        "bcq,bkc->bqk" if w_keys.dim() == 3 else "bcq,kc->bqk"
                    )
                    # ``w_keys`` is complex; cast real equivariant features
                    # before einsum (PyTorch rejects mixed dtypes).
                    if same_atom_all:
                        if env is not None:
                            env_selected = env.index_select(0, ctx["atom_r"]).to(cdtype)
                            # Enrich env with the
                            # node × node self-TP feature when enabled.
                            if self.use_opposite_parity:
                                nstp = features.get("node_self_tp_o3")
                                nstp_key: int | Carrier = (
                                    int(k), int(output_parity),
                                )
                            else:
                                nstp = features.get("node_self_tp")
                                nstp_key = int(k)
                            if nstp is not None and nstp_key in nstp:
                                nstp_sel = nstp[nstp_key].index_select(
                                    0, ctx["atom_r"]
                                ).to(cdtype)
                                env_selected = env_selected + nstp_sel
                            coeff_all = coeff_all + torch.einsum(
                                einsum_pattern, env_selected, w_keys,
                            )
                        if pair_equiv is not None and ctx["valid_local_idx"].numel() > 0:
                            pair_selected = pair_equiv.index_select(
                                0, ctx["valid_directed_idx"],
                            ).to(cdtype)
                            # ``w_keys`` is batch-shaped on the full pair_metas
                            # axis. Slice it to the valid pair rows.
                            if w_keys.dim() == 3:
                                w_valid = w_keys.index_select(0, ctx["valid_local_idx"])
                            else:
                                w_valid = w_keys
                            pair_contrib_valid = torch.einsum(
                                einsum_pattern, pair_selected, w_valid,
                            )
                            pair_full = pair_equiv.new_zeros(
                                (batch_size, qdim, n_keys), dtype=cdtype,
                            )
                            pair_full.index_copy_(
                                0, ctx["valid_local_idx"], pair_contrib_valid,
                            )
                            coeff_all = coeff_all + pair_full
                    else:
                        if pair_equiv is not None and ctx["valid_local_idx"].numel() > 0:
                            pair_selected = pair_equiv.index_select(
                                0, ctx["valid_directed_idx"],
                            ).to(cdtype)
                            if w_keys.dim() == 3:
                                w_valid = w_keys.index_select(0, ctx["valid_local_idx"])
                            else:
                                w_valid = w_keys
                            pair_contrib_valid = torch.einsum(
                                einsum_pattern, pair_selected, w_valid,
                            )
                            coeff_all.index_copy_(
                                0, ctx["valid_local_idx"], pair_contrib_valid,
                            )
            elif same_atom_all:
                env_harmonics = self._environment_harmonics_for_atoms(
                    features, ctx["atom_r"], int(k), real_dtype, sample=sample,
                )  # (B, qdim)
                amps = self._batched_scalar_heads(keys, ctx["pair_state"], onsite=True)  # (B, N_keys)
                # (B, 1, N_keys) * (B, qdim, 1) -> (B, qdim, N_keys)
                coeff_all = amps.unsqueeze(1) * env_harmonics.unsqueeze(-1)
                if env is not None:
                    env_selected = env.index_select(0, ctx["atom_r"])  # (B, equiv_channels, qdim)
                    coeff_all = coeff_all + self._batched_equiv_mix(keys, env_selected, onsite=True)
                if pair_equiv is not None:
                    pair_mix_full = pair_equiv.new_zeros(
                        (batch_size, qdim, n_keys), dtype=real_dtype,
                    )
                    if ctx["valid_local_idx"].numel() > 0:
                        pair_selected = pair_equiv.index_select(0, ctx["valid_directed_idx"])  # (n_valid, equiv_channels, qdim)
                        pair_mix_full.index_copy_(
                            0,
                            ctx["valid_local_idx"],
                            self._batched_equiv_mix(keys, pair_selected, onsite=True),
                        )
                    coeff_all = coeff_all + pair_mix_full
            else:
                # All offsite branch (same_atom is all False).
                harmonics = harmonic_values(k, ctx["vec"], normalize=True).to(
                    device=device, dtype=real_dtype,
                )  # (B, qdim)
                amps = self._batched_scalar_heads(keys, ctx["pair_feat"], onsite=False)  # (B, N_keys)
                coeff_all = amps.unsqueeze(1) * harmonics.unsqueeze(-1)
                if pair_equiv is not None:
                    pair_mix_full = pair_equiv.new_zeros(
                        (batch_size, qdim, n_keys), dtype=real_dtype,
                    )
                    if ctx["valid_local_idx"].numel() > 0:
                        pair_selected = pair_equiv.index_select(0, ctx["valid_directed_idx"])
                        pair_mix_full.index_copy_(
                            0,
                            ctx["valid_local_idx"],
                            self._batched_equiv_mix(keys, pair_selected, onsite=False),
                        )
                    coeff_all = coeff_all + pair_mix_full

            # Apply path normalization. For cg-only there is no log scale
            # (the per-l weight matrix can absorb any path-specific gain).
            key_idx = self._path_key_indices(keys, device)
            norms = self.path_norms.index_select(0, key_idx).to(dtype=real_dtype)
            if prepared_specifications is not None:
                carrier = (int(k), int(output_parity))
                prepared_specifications.append((
                    carrier, tuple(pair_equiv.shape), ctx["valid_directed_idx"],
                    direct_channels.index_select(0, ctx["valid_local_idx"]),
                    int(self._reference_direct_complex_widths[carrier]), ctx["valid_local_idx"], norms,
                ))
            if self.head_style == "cg-only":
                coeff_all = coeff_all * norms.reshape(1, 1, -1)
            else:
                log_scales = self.path_log_scales.index_select(0, key_idx).to(dtype=real_dtype).exp()
                coeff_all = coeff_all * (norms * log_scales).reshape(1, 1, -1)

            # MACE-H aligned shift+scale hook.
            # - Warm-up pass: ``_coeff_stats_collector`` is non-None and we
            #   record raw coeff_all into it instead of applying scale.
            # - Training / inference: apply ``self.shift_scale`` which
            #   multiplies per (onsite, k, species_pair) and (for k=0) adds
            #   a shift. Both use the MACE-H detach trick so backward
            #   gradient on coeff_all is 1 (not scale).
            # ``species_row`` / ``species_col`` are target-statistic labels,
            # independent of whether the CG projection itself has a shared
            # or species-split weight bank.
            _ss_species_row = species_row if self.head_style == "cg-only" else None
            _ss_species_col = species_col if self.head_style == "cg-only" else None
            if self._coeff_stats_collector is not None:
                # NOTE: this branch is dead (collector is set only via
                # _accumulate_target_coeff_stats, which uses its own per-
                # (row_block_id, col_block_id) batching). Kept for API
                # parity. n_row/n_col here are batch tensors — caller
                # must split by (n_row, n_col) if reactivated.
                self._coeff_stats_collector.record(
                    coeff_all.to(cdtype),
                    l_row=int(row_l),
                    l_col=int(col_l),
                    k=int(k),
                    n_row=int(n_row_t[0].item()) if n_row_t.numel() else 0,
                    n_col=int(n_col_t[0].item()) if n_col_t.numel() else 0,
                    onsite=bool(same_atom_all),
                    species_row=_ss_species_row,
                    species_col=_ss_species_col,
                    path_indices=key_idx,
                )
            elif (
                not features.get("reference_direct_shift_scale_applied", False)
                and self.shift_scale is not None
                and self.shift_scale.has_bucket(
                    bool(same_atom_all), int(row_l), int(col_l), int(k)
                )
            ):
                coeff_all = self.shift_scale.apply_coeff(
                    coeff_all.to(cdtype),
                    l_row=int(row_l),
                    l_col=int(col_l),
                    k=int(k),
                    onsite=bool(same_atom_all),
                    n_row=n_row_t,
                    n_col=n_col_t,
                    species_row=_ss_species_row,
                    species_col=_ss_species_col,
                    # ``keys`` is the complete canonical path list for this
                    # (l_row, l_col, k) bucket.  Let the compact per-path
                    # buffer keep its local axis instead of remapping through
                    # the global 1932-path index on every forward.
                    path_indices=(
                        None if self.shift_scale.per_path else key_idx
                    ),
                )

            coeff_per_k[int(k)] = coeff_all.permute(2, 0, 1).to(cdtype).contiguous()  # (N_keys, B, qdim)

        if (
            self.ictd_fusion_reference_direct_head
            and self._reference_direct_flat_contraction_enabled
        ):
            paths_by_k = tuple(
                (
                    int(k_val),
                    tuple(spec["key"] for spec in path_specs),
                )
                for k_val, path_specs in plan["paths_by_k"].items()
            )
            coefficient_matrix = torch.cat(
                [
                    coeff_per_k[k_val]
                    .permute(1, 0, 2)
                    .reshape(batch_size, -1)
                    for k_val, _path_keys in paths_by_k
                ],
                dim=1,
            )
            flat_basis = self._cached_reference_direct_flat_basis(
                row_l,
                col_l,
                paths_by_k,
                device=device,
                dtype=cdtype,
            )
            if prepared_specifications is not None:
                prepared_cache[prepared_key] = PreparedDirectGroupContraction(
                    prepared_specifications, flat_basis, batch_size=batch_size,
                    matrix_shape=(int(plan["row_dim"]), int(plan["col_dim"])),
                )
            return torch.matmul(coefficient_matrix, flat_basis).reshape(
                batch_size,
                int(plan["row_dim"]),
                int(plan["col_dim"]),
            )

        # Slice contraction: collect per-(slice, k_val) einsum results into a
        # list and sum once at slice end, then write the slice (NOT read+write)
        # to avoid the SelectBackward edge that the read side would create.
        # bases_sub stacks are cached per (row_l, col_l, slice_key, k_val,
        # device, dtype) since plan["paths_by_slice"] is fixed per (row_l,
        # col_l) and _runtime_matrix_basis values are constant buffers.
        for slice_key, slice_paths in plan["paths_by_slice"].items():
            row_start, row_stop, col_start, col_stop = slice_key
            k_groups: Dict[int, List[Dict[str, Any]]] = {}
            for spec in slice_paths:
                k_groups.setdefault(int(spec["k"]), []).append(spec)

            parts: List[torch.Tensor] = []
            for k_val, k_paths in k_groups.items():
                slice_keys = tuple(p["key"] for p in k_paths)
                idx_t = self._cached_slice_spec_idx_t(
                    row_l, col_l, slice_key, int(k_val), slice_keys, device=device,
                )
                coeffs_sub = coeff_per_k[k_val].index_select(0, idx_t)
                bases_sub = self._cached_slice_bases_stack(
                    row_l, col_l, slice_key, int(k_val), slice_keys,
                    device=device, dtype=cdtype,
                )
                parts.append(torch.einsum("pbq,pqrc->brc", coeffs_sub, bases_sub))

            slice_result = parts[0] if len(parts) == 1 else sum(parts[1:], parts[0])
            coupled[:, row_start:row_stop, col_start:col_stop] = slice_result

        return coupled

    @staticmethod
    def _reverse_pair_meta(pair_meta: Dict[str, Any]) -> Dict[str, Any]:
        return reverse_pair_meta(pair_meta)

    def _directed_block_pairs(
        self,
        block_pairs: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        # Emit all forwards first, then all reverses. Matches the layout
        # ``_compiled_pair_batch_from_table`` produces (``[forwards | reverses]``),
        # so the bundle's ``pair_key_to_pos`` assignment is identical
        # across both code paths and cached AO indexers stay valid.
        directed: List[Dict[str, Any]] = []
        seen: set[Tuple[int, int, Tuple[int, int, int]]] = set()
        for pair in block_pairs:
            key = pair_key(pair)
            if key in seen:
                continue
            seen.add(key)
            directed.append(pair)
        for pair in block_pairs:
            if bool(pair.get("is_diagonal", False)):
                continue
            rev = self._reverse_pair_meta(pair)
            key = pair_key(rev)
            if key in seen:
                continue
            seen.add(key)
            directed.append(rev)
        return directed

    def _compiled_pair_batch(
        self,
        sample: Dict[str, Any],
        block_pairs: List[Dict[str, Any]],
        block_pair_indices: List[int] | None = None,
        compiled_table: Any | None = None,
    ) -> Dict[str, Any]:
        # Table fast path: use compiled table to group pairs directly.
        # The result depends only on ``(id(table), indices)`` so cache it
        # on the sample dict — _compiled_pair_batch_from_table does heavy
        # Python list building + .tolist() syncs that we don't want to pay
        # every forward, and would also block CUDA Graph capture.
        if compiled_table is not None and block_pair_indices is not None:
            index_key = (
                block_pair_indices
                if isinstance(block_pair_indices, tuple)
                else tuple(int(i) for i in block_pair_indices)
            )
            cache_key = (
                "compiled_pair_batch_table",
                id(compiled_table),
                index_key,
            )
            cache = _compiled_pair_cache(sample)
            cached = cache.get(cache_key)
            if cached is not None:
                return cached
            compiled = self._compiled_pair_batch_from_table(
                sample, block_pair_indices, compiled_table,
            )
            cache[cache_key] = compiled
            return compiled

        cache_key = (
            "compiled_pair_batch",
            _block_pair_identity(sample, block_pairs),
        )
        cache = _compiled_pair_cache(sample)
        cached = cache.get(cache_key)
        if cached is not None:
            return cached

        groups: Dict[Tuple[int, int, bool], List[Dict[str, Any]]] = {}
        pair_meta_by_key: Dict[Tuple[int, int, Tuple[int, int, int]], Dict[str, Any]] = {}
        directed_pairs = self._directed_block_pairs(block_pairs)
        for pair_meta in directed_pairs:
            row_block = sample["basis_blocks"][int(pair_meta["row_block"])]
            col_block = sample["basis_blocks"][int(pair_meta["col_block"])]
            row_l = int(row_block.get("l", 0))
            col_l = int(col_block.get("l", 0))
            same_atom = int(row_block["atom_index"]) == int(col_block["atom_index"]) and is_zero_shift(
                pair_meta.get("cell_shift")
            )
            groups.setdefault((row_l, col_l, same_atom), []).append(pair_meta)
            pair_meta_by_key[pair_key(pair_meta)] = pair_meta

        compiled_groups = []
        # Sort groups by (row_l, col_l, int(same_atom)) so this path and
        # ``_compiled_pair_batch_from_table`` (which sorts via torch.unique)
        # produce identical bundle structure. AO indexers cached on
        # block_pair_signature then stay valid across both code paths.
        for group_key in sorted(groups.keys(), key=lambda k: (k[0], k[1], int(k[2]))):
            pair_metas = groups[group_key]
            row_block_indices = [int(pair["row_block"]) for pair in pair_metas]
            col_block_indices = [int(pair["col_block"]) for pair in pair_metas]
            atom_r = [int(sample["basis_blocks"][idx]["atom_index"]) for idx in row_block_indices]
            atom_c = [int(sample["basis_blocks"][idx]["atom_index"]) for idx in col_block_indices]
            pair_shifts = [normalize_cell_shift(pair.get("cell_shift")) for pair in pair_metas]
            compiled_groups.append(
                {
                    "group_key": group_key,
                    "pair_metas": pair_metas,
                    "row_block_indices": row_block_indices,
                    "col_block_indices": col_block_indices,
                    "atom_r": atom_r,
                    "atom_c": atom_c,
                    "pair_shifts": pair_shifts,
                    "device_cache": {},
                }
            )

        compiled = {
            "groups": compiled_groups,
            "pair_meta_by_key": pair_meta_by_key,
        }
        cache[cache_key] = compiled
        return compiled

    def _compiled_pair_batch_from_table(
        self,
        sample: Dict[str, Any],
        block_pair_indices: List[int],
        compiled_table: Any,
    ) -> Dict[str, Any]:
        """Build compiled pair batch directly from ``CompiledBlockPairTable``."""
        indices_t = torch.tensor(
            block_pair_indices, dtype=torch.long,
            device=compiled_table.row_block.device,
        )
        # Gather selected fields
        row_block = compiled_table.row_block.index_select(0, indices_t)
        col_block = compiled_table.col_block.index_select(0, indices_t)
        row_atom = compiled_table.row_atom.index_select(0, indices_t)
        col_atom = compiled_table.col_atom.index_select(0, indices_t)
        cell_shift = compiled_table.cell_shift.index_select(0, indices_t)
        is_diag = compiled_table.is_diagonal.index_select(0, indices_t)
        row_l = compiled_table.row_l.index_select(0, indices_t)
        col_l = compiled_table.col_l.index_select(0, indices_t)

        # Build directed: forward always, add reverse for off-diagonal
        mask_offdiag = ~is_diag
        n_fwd = indices_t.numel()
        has_rev = bool(mask_offdiag.any().item())
        if has_rev:
            rev_row_block = col_block[mask_offdiag]
            rev_col_block = row_block[mask_offdiag]
            rev_row_atom = col_atom[mask_offdiag]
            rev_col_atom = row_atom[mask_offdiag]
            rev_cell_shift = -cell_shift[mask_offdiag]
            rev_row_l = col_l[mask_offdiag]
            rev_col_l = row_l[mask_offdiag]
            rev_is_diag = is_diag[mask_offdiag]

            dir_row_block = torch.cat([row_block, rev_row_block], dim=0)
            dir_col_block = torch.cat([col_block, rev_col_block], dim=0)
            dir_row_atom = torch.cat([row_atom, rev_row_atom], dim=0)
            dir_col_atom = torch.cat([col_atom, rev_col_atom], dim=0)
            dir_cell_shift = torch.cat([cell_shift, rev_cell_shift], dim=0)
            dir_row_l = torch.cat([row_l, rev_row_l], dim=0)
            dir_col_l = torch.cat([col_l, rev_col_l], dim=0)
            dir_is_diag = torch.cat([is_diag, rev_is_diag], dim=0)
        else:
            dir_row_block = row_block
            dir_col_block = col_block
            dir_row_atom = row_atom
            dir_col_atom = col_atom
            dir_cell_shift = cell_shift
            dir_row_l = row_l
            dir_col_l = col_l
            dir_is_diag = is_diag

        same_atom = dir_row_atom.eq(dir_col_atom) & dir_cell_shift.eq(0).all(dim=-1)
        group_keys = torch.stack([dir_row_l, dir_col_l, same_atom.long()], dim=-1)
        unique_groups, inverse = torch.unique(group_keys, dim=0, return_inverse=True)
        directed_group_index = torch.empty_like(inverse)
        directed_local_index = torch.empty_like(inverse)
        compact_direct_layout = bool(
            self.ictd_fusion_reference_direct_head
            and self._uses_atomic_wide_head
            and self.head_style == "cg-only"
            and self.head_mode != "operator-mp"
        )

        basis_blocks = sample.get("basis_blocks", [])
        # Pre-fetch atom indices from basis_blocks. Match device of indices_t
        # so the index_select calls below stay device-consistent.
        basis_atom_map = torch.tensor(
            [int(b.get("atom_index", 0)) for b in basis_blocks],
            dtype=torch.long,
            device=indices_t.device,
        )

        compiled_groups = []
        pair_meta_by_key: Dict[Tuple[int, int, Tuple[int, int, int]], Dict[str, Any]] = {}
        for ug_idx in range(unique_groups.shape[0]):
            mask = inverse == ug_idx
            positions = torch.where(mask)[0]
            directed_group_index.index_fill_(0, positions, int(ug_idx))
            directed_local_index.index_copy_(
                0,
                positions,
                torch.arange(
                    positions.numel(),
                    dtype=torch.long,
                    device=positions.device,
                ),
            )
            r_l = int(unique_groups[ug_idx, 0].item())
            c_l = int(unique_groups[ug_idx, 1].item())
            sa = bool(unique_groups[ug_idx, 2].item())
            group_key = (r_l, c_l, sa)

            g_row_block = dir_row_block[positions]
            g_col_block = dir_col_block[positions]
            g_row_atom = dir_row_atom[positions]
            g_col_atom = dir_col_atom[positions]
            g_cell_shift = dir_cell_shift[positions]

            if compact_direct_layout:
                # The exact Reference direct head consumes only tensor
                # metadata.  Keeping one dict plus several tuple/list copies
                # for every directed shell pair retained many Python
                # objects per geometry.  Preserve
                # the legacy objects only for heads that actually read them.
                pair_metas = None
                row_block_values = g_row_block.contiguous()
                col_block_values = g_col_block.contiguous()
                atom_r = g_row_atom.contiguous()
                atom_c = g_col_atom.contiguous()
                pair_shifts = g_cell_shift.contiguous()
            else:
                pair_metas = []
                row_block_values = g_row_block.tolist()
                col_block_values = g_col_block.tolist()
                cell_shift_list = g_cell_shift.tolist()
                for local_i in range(positions.numel()):
                    rb = row_block_values[local_i]
                    cb = col_block_values[local_i]
                    sh = normalize_cell_shift(cell_shift_list[local_i])
                    meta = {
                        "row_block": rb,
                        "col_block": cb,
                        "cell_shift": list(sh),
                        "is_diagonal": rb == cb and sh == ZERO_SHIFT,
                    }
                    pair_metas.append(meta)
                    pair_meta_by_key[(rb, cb, sh)] = meta

                atom_r = basis_atom_map.index_select(0, g_row_block).tolist()
                atom_c = basis_atom_map.index_select(0, g_col_block).tolist()
                pair_shifts = [
                    normalize_cell_shift(s) for s in cell_shift_list
                ]

            compiled_groups.append(
                {
                    "group_key": group_key,
                    "pair_metas": pair_metas,
                    "row_block_indices": row_block_values,
                    "col_block_indices": col_block_values,
                    "atom_r": atom_r,
                    "atom_c": atom_c,
                    "pair_shifts": pair_shifts,
                    "device_cache": {},
                }
            )

        compiled = {
            "groups": compiled_groups,
            "pair_meta_by_key": pair_meta_by_key,
            "compact_direct_layout": compact_direct_layout,
            "table_forward_layout": {
                "group_index": directed_group_index[:n_fwd].contiguous(),
                "local_index": directed_local_index[:n_fwd].contiguous(),
                "row_block": row_block.contiguous(),
                "col_block": col_block.contiguous(),
                "is_diagonal": is_diag.contiguous(),
                "directed_group_index": directed_group_index.contiguous(),
                "directed_local_index": directed_local_index.contiguous(),
            },
        }
        return compiled

    def _compiled_group_tensors(
        self,
        group: Dict[str, Any],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Dict[str, torch.Tensor]:
        cache_key = (str(device), str(dtype))
        cached = group["device_cache"].get(cache_key)
        if cached is not None:
            return cached
        pair_shift_source = group["pair_shifts"]
        atom_r_source = group["atom_r"]
        atom_c_source = group["atom_c"]
        row_block_source = group["row_block_indices"]
        col_block_source = group["col_block_indices"]
        if isinstance(pair_shift_source, torch.Tensor):
            cell_shift_tensor = pair_shift_source.to(
                device=device, dtype=dtype
            )
            atom_r = atom_r_source.to(device=device, dtype=torch.long)
            atom_c = atom_c_source.to(device=device, dtype=torch.long)
            row_block_indices = row_block_source.to(
                device=device, dtype=torch.long
            )
            col_block_indices = col_block_source.to(
                device=device, dtype=torch.long
            )
            zero_shift = cell_shift_tensor.eq(0).all(dim=-1)
        else:
            pair_shifts = list(pair_shift_source)
            atom_r = torch.tensor(
                atom_r_source, device=device, dtype=torch.long
            )
            atom_c = torch.tensor(
                atom_c_source, device=device, dtype=torch.long
            )
            zero_shift = torch.tensor(
                [is_zero_shift(s) for s in pair_shifts],
                device=device,
                dtype=torch.bool,
            )
            row_block_indices = torch.tensor(
                row_block_source, device=device, dtype=torch.long
            )
            col_block_indices = torch.tensor(
                col_block_source, device=device, dtype=torch.long
            )
            cell_shift_tensor = torch.tensor(
                pair_shifts, device=device, dtype=dtype
            )
        out = {
            "atom_r": atom_r,
            "atom_c": atom_c,
            "zero_shift": zero_shift,
            "same_atom": atom_r.eq(atom_c) & zero_shift,
            "row_block_indices": row_block_indices,
            "col_block_indices": col_block_indices,
            "cell_shift_tensor": cell_shift_tensor,
        }
        group["device_cache"][cache_key] = out
        return out

    @staticmethod
    def _sync_operator_hermitian(
        operators: Dict[Tuple[int, int, Tuple[int, int, int]], torch.Tensor],
    ) -> Dict[Tuple[int, int, Tuple[int, int, int]], torch.Tensor]:
        if not operators:
            return dict(operators)

        # Bucket self-pairs by shape and cross-pairs by (shape, rev_shape) so
        # we can run hermitization as one batched op per bucket instead of per
        # operator. Same semantics as the per-key loop: skip self-pairs whose
        # shape isn't square; for cross pairs only the key < rev_key direction
        # drives the average and assigns rev_key = avg.conj().T.
        self_buckets: Dict[Tuple[int, int], List[Tuple[int, int, Tuple[int, int, int]]]] = {}
        cross_buckets: Dict[
            Tuple[Tuple[int, int], Tuple[int, int]],
            List[Tuple[Tuple[int, int, Tuple[int, int, int]], Tuple[int, int, Tuple[int, int, int]]]],
        ] = {}
        for key in operators.keys():
            row, col, shift = key
            op = operators[key]
            if row == col and shift == ZERO_SHIFT:
                if op.shape[-2] == op.shape[-1]:
                    shape = (int(op.shape[-2]), int(op.shape[-1]))
                    self_buckets.setdefault(shape, []).append(key)
                continue
            rev_key = (col, row, tuple(-x for x in shift))
            if key < rev_key and rev_key in operators:
                rev_op = operators[rev_key]
                shape = (int(op.shape[-2]), int(op.shape[-1]))
                rev_shape = (int(rev_op.shape[-2]), int(rev_op.shape[-1]))
                cross_buckets.setdefault((shape, rev_shape), []).append((key, rev_key))

        synced = dict(operators)
        for _shape, keys in self_buckets.items():
            stack = torch.stack([operators[k] for k in keys], dim=0)
            avg = 0.5 * (stack + stack.transpose(-2, -1).conj())
            for i, k in enumerate(keys):
                synced[k] = avg[i]
        for _shapes, pair_list in cross_buckets.items():
            stack_a = torch.stack([operators[k] for k, _rk in pair_list], dim=0)
            stack_b = torch.stack([operators[rk] for _k, rk in pair_list], dim=0)
            avg = 0.5 * (stack_a + stack_b.transpose(-2, -1).conj())
            avg_T = avg.transpose(-2, -1).conj()
            for i, (k, rk) in enumerate(pair_list):
                synced[k] = avg[i]
                synced[rk] = avg_T[i]
        return synced

    def _sync_operator_hermitian_bundle(
        self,
        bundle: BatchedOperatorBundle,
        *,
        sample: Dict[str, Any] | None = None,
        block_pairs: List[Dict[str, Any]] | None = None,
    ) -> BatchedOperatorBundle:
        if not bundle.groups:
            return bundle

        # Stage all per-group updates (self pairs + cross pairs), then apply
        # them with one clone + one or more index_copy_ per touched group.
        # Self-pair indices and cross-pair indices within a group are disjoint
        # (self requires row==col & ZERO_SHIFT; cross excludes that), and each
        # pair_key falls into at most one cross bucket, so all indices
        # accumulated for a single group are distinct.
        #
        # Index tensors (self_idx, cross idx_a/idx_b) are cached on the sample
        # dict keyed by pair-sequence identity and device so the per-forward
        # path has no host-to-device memcpy. CUDA Graph capture would
        # otherwise abort the moment one of these ``torch.tensor([list])``
        # calls runs inside the captured region.
        device0 = bundle.groups[0][1].device
        table_layout = bundle.table_forward_layout
        compact_table_layout = bool(
            table_layout is not None and not bundle.pair_key_to_pos
        )
        hermitian_cache_key: Tuple[Any, ...] | None = None
        # Cache as long as we have ``sample`` — for the table fast path
        # ``block_pairs`` is None, but ``bundle.pair_key_to_pos`` comes from
        # ``_bundle_structure_cache`` (stable id) so we can key on that.
        if sample is not None:
            if compact_table_layout:
                hermitian_cache_key = (
                    "hermitian_indexers_compact_table",
                    id(table_layout),
                    str(device0),
                )
            elif block_pairs is not None:
                hermitian_cache_key = (
                    "hermitian_indexers",
                    _block_pair_identity(sample, block_pairs),
                    str(device0),
                )
            else:
                hermitian_cache_key = (
                    "hermitian_indexers_table",
                    id(bundle.pair_key_to_pos),
                    str(device0),
                )
            cache_store = sample.setdefault("_hermitian_indexers_cache", {})
            cached = cache_store.get(hermitian_cache_key)
        else:
            cache_store = None
            cached = None

        if cached is None:
            self_idx_per_group: Dict[int, torch.Tensor] = {}
            cross_idx_pairs: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
            if compact_table_layout:
                assert table_layout is not None
                forward_group = table_layout["group_index"].to(
                    device="cpu", dtype=torch.long
                )
                forward_local = table_layout["local_index"].to(
                    device="cpu", dtype=torch.long
                )
                is_diagonal = table_layout["is_diagonal"].to(
                    device="cpu", dtype=torch.bool
                )
                directed_group = table_layout["directed_group_index"].to(
                    device="cpu", dtype=torch.long
                )
                directed_local = table_layout["directed_local_index"].to(
                    device="cpu", dtype=torch.long
                )
                diagonal_positions = torch.where(is_diagonal)[0]
                if diagonal_positions.numel() > 0:
                    diagonal_groups = forward_group.index_select(
                        0, diagonal_positions
                    )
                    for g_idx in torch.unique(
                        diagonal_groups, sorted=True
                    ).tolist():
                        if (
                            bundle.groups[int(g_idx)][1].shape[-2]
                            != bundle.groups[int(g_idx)][1].shape[-1]
                        ):
                            continue
                        selected = diagonal_positions[
                            diagonal_groups == int(g_idx)
                        ]
                        self_idx_per_group[int(g_idx)] = (
                            forward_local.index_select(0, selected).to(
                                device=bundle.groups[int(g_idx)][1].device,
                                dtype=torch.long,
                            )
                        )

                offsite_positions = torch.where(~is_diagonal)[0]
                forward_count = int(is_diagonal.numel())
                reverse_positions = torch.arange(
                    forward_count,
                    forward_count + int(offsite_positions.numel()),
                    dtype=torch.long,
                )
                if int(directed_group.numel()) != int(
                    forward_count + offsite_positions.numel()
                ):
                    raise RuntimeError(
                        "compact directed pair layout has an invalid reverse axis"
                    )
                if offsite_positions.numel() > 0:
                    group_a = forward_group.index_select(
                        0, offsite_positions
                    )
                    group_b = directed_group.index_select(
                        0, reverse_positions
                    )
                    local_a = forward_local.index_select(
                        0, offsite_positions
                    )
                    local_b = directed_local.index_select(
                        0, reverse_positions
                    )
                    group_pairs = torch.stack([group_a, group_b], dim=1)
                    for group_pair in torch.unique(
                        group_pairs, dim=0, sorted=True
                    ):
                        g_a, g_b = (int(value) for value in group_pair.tolist())
                        selected = group_pairs.eq(group_pair).all(dim=1)
                        device = bundle.groups[g_a][1].device
                        cross_idx_pairs[(g_a, g_b)] = (
                            local_a[selected].to(
                                device=device, dtype=torch.long
                            ),
                            local_b[selected].to(
                                device=device, dtype=torch.long
                            ),
                        )
            else:
                for g_idx, (_group_key, tensor, pair_keys) in enumerate(
                    bundle.groups
                ):
                    if tensor.shape[-2] != tensor.shape[-1]:
                        continue
                    self_indices = [
                        idx
                        for idx, key in enumerate(pair_keys)
                        if key[0] == key[1] and key[2] == ZERO_SHIFT
                    ]
                    if not self_indices:
                        continue
                    self_idx_per_group[g_idx] = torch.tensor(
                        self_indices, device=tensor.device, dtype=torch.long,
                    )

                cross_pos: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
                seen: set[Tuple[int, int, Tuple[int, int, int]]] = set()
                for key, (g_a, l_a) in bundle.pair_key_to_pos.items():
                    if key in seen:
                        continue
                    row, col, shift = key
                    if row == col and shift == ZERO_SHIFT:
                        continue
                    rev_key = (col, row, tuple(-x for x in shift))
                    rev_pos = bundle.pair_key_to_pos.get(rev_key)
                    if rev_pos is None or key >= rev_key:
                        continue
                    g_b, l_b = rev_pos
                    cross_pos.setdefault((g_a, g_b), []).append((l_a, l_b))
                    seen.add(key)
                    seen.add(rev_key)

                for (g_a, g_b), pos_list in cross_pos.items():
                    device = bundle.groups[g_a][1].device
                    idx_a = torch.tensor(
                        [a for a, _b in pos_list],
                        device=device,
                        dtype=torch.long,
                    )
                    idx_b = torch.tensor(
                        [b for _a, b in pos_list],
                        device=device,
                        dtype=torch.long,
                    )
                    cross_idx_pairs[(g_a, g_b)] = (idx_a, idx_b)

            cached = (self_idx_per_group, cross_idx_pairs)
            if cache_store is not None and hermitian_cache_key is not None:
                cache_store[hermitian_cache_key] = cached

        self_idx_per_group, cross_idx_pairs = cached

        pending: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]] = {}
        for g_idx, idx_t in self_idx_per_group.items():
            tensor = bundle.groups[g_idx][1]
            selected = tensor.index_select(0, idx_t)
            avg = 0.5 * (selected + selected.transpose(-2, -1).conj())
            pending.setdefault(g_idx, []).append((idx_t, avg))

        for (g_a, g_b), (idx_a, idx_b) in cross_idx_pairs.items():
            tensor_a = bundle.groups[g_a][1]
            tensor_b = bundle.groups[g_b][1]
            op_a = tensor_a.index_select(0, idx_a)
            op_b = tensor_b.index_select(0, idx_b)
            avg = 0.5 * (op_a + op_b.transpose(-2, -1).conj())
            avg_t = avg.transpose(-2, -1).conj()
            pending.setdefault(g_a, []).append((idx_a, avg))
            pending.setdefault(g_b, []).append((idx_b, avg_t))

        new_tensors: Dict[int, torch.Tensor] = {
            g_idx: tensor for g_idx, (_gk, tensor, _pk) in enumerate(bundle.groups)
        }
        for g_idx, updates in pending.items():
            out = new_tensors[g_idx].clone()
            for idx_t, val in updates:
                out.index_copy_(0, idx_t, val)
            new_tensors[g_idx] = out

        new_groups = [
            (group_key, new_tensors[g_idx], pair_keys)
            for g_idx, (group_key, _tensor, pair_keys) in enumerate(bundle.groups)
        ]
        return BatchedOperatorBundle(
            groups=new_groups,
            pair_key_to_pos=bundle.pair_key_to_pos,
            pair_meta_by_key=bundle.pair_meta_by_key,
            table_forward_layout=bundle.table_forward_layout,
        )

    @staticmethod
    def _operators_from_bundle(
        bundle: BatchedOperatorBundle,
    ) -> Dict[Tuple[int, int, Tuple[int, int, int]], torch.Tensor]:
        return {key: bundle.get(key) for key in bundle.pair_key_to_pos}

    @staticmethod
    def _bundle_from_operator_dict(
        operators: Dict[Tuple[int, int, Tuple[int, int, int]], torch.Tensor],
        template: BatchedOperatorBundle,
    ) -> BatchedOperatorBundle:
        groups = []
        for group_key, _tensor, pair_keys in template.groups:
            groups.append((group_key, torch.stack([operators[key] for key in pair_keys], dim=0), pair_keys))
        return BatchedOperatorBundle(
            groups=groups,
            pair_key_to_pos=template.pair_key_to_pos,
            pair_meta_by_key=template.pair_meta_by_key,
            table_forward_layout=template.table_forward_layout,
        )

    def _initial_coupled_operator_blocks(
        self,
        sample: Dict[str, Any],
        features: Dict[str, Any],
        block_pairs: List[Dict[str, Any]] | None,
        real_dtype: torch.dtype,
        block_pair_indices: List[int] | None = None,
        compiled_table: Any | None = None,
    ) -> Tuple[
        BatchedOperatorBundle,
        Dict[Tuple[int, int, Tuple[int, int, int]], Dict[str, Any]],
    ]:
        features = self._ensure_shell_pair_features(sample, features, real_dtype)
        compiled = self._compiled_pair_batch(
            sample, block_pairs,
            block_pair_indices=block_pair_indices, compiled_table=compiled_table,
        )
        for compiled_group in compiled["groups"]:
            row_l, col_l, _same_atom = compiled_group["group_key"]
            if int(row_l) > self.max_l or int(col_l) > self.max_l:
                raise ValueError(
                    f"Encountered block pair l=({row_l},{col_l}) but model max_l={self.max_l}; "
                    "set the model's max_l to cover both shells."
                )

        # Cache the bundle's structural fields — ``pair_keys`` tuples (one per
        # group) and the flat ``pair_key_to_pos`` dict — keyed on the
        # ``compiled`` object's identity. ``compiled`` is itself cached by
        # ``_compiled_pair_batch`` per (table, indices), so ``id(compiled)``
        # is stable across forwards. The downstream consumers
        # (``_sync_operator_hermitian_bundle``, ``_ao_indexers_for_bundle``,
        # etc.) all key off the *structure* of the bundle, not the tensor
        # values, so reusing the cached structure is correctness-neutral.
        if bool(compiled.get("compact_direct_layout", False)):
            group_pair_keys_list = [tuple() for _ in compiled["groups"]]
            pair_key_to_pos = {}
        else:
            bundle_struct_cache = sample.setdefault(
                "_bundle_structure_cache", {}
            )
            struct_key = id(compiled)
            struct = bundle_struct_cache.get(struct_key)
            if struct is None:
                group_pair_keys_list = []
                pair_key_to_pos_built: Dict[
                    Tuple[int, int, Tuple[int, int, int]], Tuple[int, int]
                ] = {}
                for g_idx, compiled_group in enumerate(compiled["groups"]):
                    pair_keys = tuple(
                        pair_key(pair_meta)
                        for pair_meta in compiled_group["pair_metas"]
                    )
                    group_pair_keys_list.append(pair_keys)
                    for local_idx, key in enumerate(pair_keys):
                        pair_key_to_pos_built[key] = (g_idx, local_idx)
                struct = (group_pair_keys_list, pair_key_to_pos_built)
                bundle_struct_cache[struct_key] = struct
            group_pair_keys_list, pair_key_to_pos = struct

        groups = []
        for g_idx, compiled_group in enumerate(compiled["groups"]):
            group_pairs = compiled_group["pair_metas"]
            batched = self._batched_coupled_operator_blocks_for_group(
                sample,
                group_pairs,
                features,
                real_dtype,
                compiled_group=compiled_group,
            )
            groups.append((compiled_group["group_key"], batched, group_pair_keys_list[g_idx]))
        bundle = BatchedOperatorBundle(
            groups=groups,
            pair_key_to_pos=pair_key_to_pos,
            pair_meta_by_key=compiled["pair_meta_by_key"],
            table_forward_layout=compiled.get("table_forward_layout"),
        )
        return self._sync_operator_hermitian_bundle(bundle, sample=sample, block_pairs=block_pairs), compiled["pair_meta_by_key"]

    def _operator_mp_blocks(
        self,
        operators: Dict[Tuple[int, int, Tuple[int, int, int]], torch.Tensor] | BatchedOperatorBundle,
        features: Dict[str, Any],
    ) -> Dict[Tuple[int, int, Tuple[int, int, int]], torch.Tensor] | BatchedOperatorBundle:
        template_bundle = operators if isinstance(operators, BatchedOperatorBundle) else None
        if template_bundle is not None:
            operators = self._operators_from_bundle(template_bundle)
        if self.operator_mp_layers == 0:
            synced = self._sync_operator_hermitian(operators)
            if template_bundle is not None:
                return self._bundle_from_operator_dict(synced, template_bundle)
            return synced
        plan = self._operator_mp_plan(operators)
        current_list = self._sync_operator_hermitian_list(
            [operators[key] for key in plan["keys"]],
            plan,
        )
        for layer_idx, gate in enumerate(self.operator_mp_gates):
            msg_list = self._batched_operator_mp_messages(current_list, plan)
            gate_values = self._operator_mp_gate_values(gate, plan, features, current_list[0].dtype)
            updated_list = []
            for op_idx, base in enumerate(current_list):
                count = int(plan["contrib_counts"][op_idx])
                if count > 0:
                    msg = msg_list[op_idx] / float(count) ** 0.5
                else:
                    msg = msg_list[op_idx]
                updated_list.append(
                    base
                    + self.operator_mp_residual_scale
                    * gate_values[op_idx]
                    * msg
                )
            current_list = self._sync_operator_hermitian_list(updated_list, plan)
        out = {key: current_list[idx] for idx, key in enumerate(plan["keys"])}
        if template_bundle is not None:
            return self._bundle_from_operator_dict(out, template_bundle)
        return out

    def _operator_mp_plan(
        self,
        operators: Dict[Tuple[int, int, Tuple[int, int, int]], torch.Tensor],
    ) -> Dict[str, Any]:
        signature = tuple(
            (
                int(row),
                int(col),
                normalize_cell_shift(shift),
                int(operators[(row, col, normalize_cell_shift(shift))].shape[-2]),
                int(operators[(row, col, normalize_cell_shift(shift))].shape[-1]),
            )
            for row, col, shift in sorted(operators.keys())
        )
        cached = self._operator_mp_plan_cache.get(signature)
        if cached is not None:
            return cached

        keys = [(row, col, shift) for row, col, shift, _dr, _dc in signature]
        key_to_index = {key: idx for idx, key in enumerate(keys)}
        shell_ids = sorted({idx for row, col, _shift in keys for idx in (row, col)})
        groups_by_shape: Dict[Tuple[int, int, int], List[Tuple[int, int, int]]] = {}
        contrib_counts = [0 for _ in keys]
        for out_idx, (row, col, shift) in enumerate(keys):
            out_op = operators[(row, col, shift)]
            row_dim = int(out_op.shape[-2])
            col_dim = int(out_op.shape[-1])
            if shift != ZERO_SHIFT:
                continue
            for mid in shell_ids:
                left_idx = key_to_index.get((row, mid, ZERO_SHIFT))
                right_idx = key_to_index.get((mid, col, ZERO_SHIFT))
                if left_idx is None or right_idx is None:
                    continue
                mid_dim = int(operators[(row, mid, ZERO_SHIFT)].shape[-1])
                groups_by_shape.setdefault((row_dim, mid_dim, col_dim), []).append(
                    (out_idx, left_idx, right_idx)
                )
                contrib_counts[out_idx] += 1

        # Resolve target device once from any operator tensor so the
        # per-group ``inverse_outputs`` int64 lookup tensor can be built
        # on the same device the bmm will run on. Without this the call
        # in ``_batched_operator_mp_messages`` recreates the tensor via
        # ``torch.tensor([...], device=cuda)`` on every forward — a
        # host→device memcpy that CUDA Graph capture forbids and that
        # stalled a single-sample run indefinitely at capture
        # time. ``op_device`` is None only when the operators dict is
        # empty (degenerate case), in which case we keep the cached
        # tensor on CPU as a last-resort fallback.
        any_op = next(iter(operators.values()), None)
        op_device = None if any_op is None else any_op.device
        groups = []
        for shape, triplets in sorted(groups_by_shape.items()):
            unique_outputs = sorted({out_idx for out_idx, _left_idx, _right_idx in triplets})
            output_to_local = {out_idx: local for local, out_idx in enumerate(unique_outputs)}
            inverse_outputs_list = [
                output_to_local[out_idx] for out_idx, _left_idx, _right_idx in triplets
            ]
            inverse_outputs_t = torch.tensor(
                inverse_outputs_list,
                dtype=torch.long,
                device=op_device if op_device is not None else torch.device("cpu"),
            )
            groups.append(
                {
                    "shape": shape,
                    "out_indices": [out_idx for out_idx, _left_idx, _right_idx in triplets],
                    "left_indices": [left_idx for _out_idx, left_idx, _right_idx in triplets],
                    "right_indices": [right_idx for _out_idx, _left_idx, right_idx in triplets],
                    "unique_outputs": unique_outputs,
                    "inverse_outputs": inverse_outputs_list,
                    # Persistent device tensor (CUDA Graph-safe — built once
                    # at plan time, never recreated during forward).
                    "inverse_outputs_t": inverse_outputs_t,
                }
            )

        diag_indices = []
        offdiag_pairs = []
        for idx, (row, col, shift) in enumerate(keys):
            if row == col and shift == ZERO_SHIFT:
                diag_indices.append(idx)
            else:
                rev_key = (col, row, tuple(-x for x in shift))
                if (row, col, shift) < rev_key and rev_key in key_to_index:
                    offdiag_pairs.append((idx, key_to_index[rev_key]))

        plan: Dict[str, Any] = {
            "keys": keys,
            "key_to_index": key_to_index,
            "groups": groups,
            "contrib_counts": contrib_counts,
            "diag_indices": diag_indices,
            "offdiag_pairs": offdiag_pairs,
        }
        self._operator_mp_plan_cache[signature] = plan
        return plan

    @staticmethod
    def _sync_operator_hermitian_list(
        op_list: List[torch.Tensor],
        plan: Dict[str, Any],
    ) -> List[torch.Tensor]:
        out = list(op_list)
        for idx in plan["diag_indices"]:
            op = out[idx]
            if op.shape[-2] == op.shape[-1]:
                out[idx] = 0.5 * (op + op.conj().T)
        for idx_ab, idx_ba in plan["offdiag_pairs"]:
            avg = 0.5 * (out[idx_ab] + out[idx_ba].conj().T)
            out[idx_ab] = avg
            out[idx_ba] = avg.conj().T
        return out

    @staticmethod
    def _batched_operator_mp_messages(
        op_list: List[torch.Tensor],
        plan: Dict[str, Any],
    ) -> List[torch.Tensor]:
        msg_list = [torch.zeros_like(op) for op in op_list]
        for group in plan["groups"]:
            left = torch.stack([op_list[idx] for idx in group["left_indices"]], dim=0)
            right = torch.stack([op_list[idx] for idx in group["right_indices"]], dim=0)
            prod = torch.bmm(left, right).reshape(left.shape[0], -1)
            unique_outputs = group["unique_outputs"]
            accum = prod.new_zeros(len(unique_outputs), prod.shape[-1])
            # Reuse the pre-built device tensor from the cached plan rather
            # than recreating it every forward — see ``_operator_mp_plan``.
            inverse = group["inverse_outputs_t"]
            if inverse.device != prod.device:
                inverse = inverse.to(device=prod.device)
                group["inverse_outputs_t"] = inverse
            accum.index_add_(0, inverse, prod)
            for local_idx, out_idx in enumerate(unique_outputs):
                msg_list[out_idx] = msg_list[out_idx] + accum[local_idx].reshape_as(msg_list[out_idx])
        return msg_list

    def _operator_mp_gate_values(
        self,
        gate: nn.Module,
        plan: Dict[str, Any],
        features: Dict[str, Any],
        cdtype: torch.dtype,
    ) -> List[torch.Tensor]:
        pair_attr = features.get("pair_attr")
        pair_lookup = features.get("pair_lookup", {})
        if pair_attr is None:
            sample = next(self.parameters())
            zero = sample.new_zeros((), dtype=cdtype)
            return [zero for _ in plan["keys"]]
        # Cache (valid_local, valid_directed) index tensors per
        # (plan, pair_lookup, device). pair_lookup content is stable per
        # sample (cached on the sample dict by the backbone), so id() is a
        # safe cache key. Without this cache every forward iterates
        # plan["keys"] in Python and builds torch.tensor([...], device='cuda')
        # — an H->D memcpy that aborts CUDA Graph capture.
        device = pair_attr.device
        cache_key = (id(plan), id(pair_lookup), str(device))
        cached = self._operator_mp_gate_lookup_cache.get(cache_key)
        if cached is None:
            valid_local: List[int] = []
            valid_directed: List[int] = []
            for local_idx, key in enumerate(plan["keys"]):
                directed_idx = pair_lookup.get(key)
                if directed_idx is None:
                    continue
                valid_local.append(local_idx)
                valid_directed.append(int(directed_idx))
            valid_local_t = torch.tensor(valid_local, device=device, dtype=torch.long)
            valid_directed_t = torch.tensor(valid_directed, device=device, dtype=torch.long)
            cached = (valid_local_t, valid_directed_t, len(plan["keys"]))
            self._operator_mp_gate_lookup_cache[cache_key] = cached
        valid_local_t, valid_directed_t, n_keys = cached
        gate_input = pair_attr.new_zeros(n_keys, pair_attr.shape[-1])
        if valid_local_t.numel() > 0:
            gate_input.index_copy_(
                0,
                valid_local_t,
                pair_attr.index_select(0, valid_directed_t),
            )
        gate_out = torch.tanh(gate(gate_input).squeeze(-1)).to(dtype=cdtype)
        return [value for value in gate_out]

    def _ao_indexers_for_bundle(
        self,
        sample: Dict[str, Any],
        bundle: BatchedOperatorBundle,
        block_pairs: List[Dict[str, Any]],
        *,
        device: torch.device,
        cdtype: torch.dtype,
    ) -> List[AOGroupIndexer]:
        """Build (or fetch cached) per-bundle-group AO indexers.

        Cached on the sample dict keyed by pair-sequence identity, device and
        dtype.
        For full-pair training the indexers are constant across all training
        steps; caching avoids the per-forward host-to-device memcpy used by
        ``torch.tensor([list], device='cuda')``, which is forbidden inside a
        CUDA Graph capture region.
        """
        table_layout = bundle.table_forward_layout
        cache_key = (
            (
                "ao_indexers_table",
                id(table_layout),
                str(device),
                str(cdtype),
            )
            if table_layout is not None
            else (
                "ao_indexers",
                _block_pair_identity(sample, block_pairs),
                str(device),
                str(cdtype),
            )
        )
        # Indexers carry stacked bases, so an old hit bypasses the per-block key.
        orders = tuple(_ao_order(b) for b in sample["basis_blocks"])
        cache_key = (ABACUS_AO_CONVENTION, orders, *cache_key)
        cache = sample.setdefault("_predict_ao_indexers_cache", {})
        cached = cache.get(cache_key)
        if cached is not None:
            return cached

        # Bucket each requested forward block by its uniform-shape bundle
        # group.  The compiled-table path already owns this relation as dense
        # tensors; using it avoids BlockPairsFlat.__getitem__ plus pair-key
        # normalization for every block.
        g_to_entries: Dict[int, List[Tuple[int, int, int, int]]] = {}
        if table_layout is not None:
            group_index = table_layout["group_index"].to(
                device="cpu", dtype=torch.long
            )
            local_index = table_layout["local_index"].to(
                device="cpu", dtype=torch.long
            )
            row_block = table_layout["row_block"].to(
                device="cpu", dtype=torch.long
            )
            col_block = table_layout["col_block"].to(
                device="cpu", dtype=torch.long
            )
            for g_idx in torch.unique(group_index, sorted=True).tolist():
                positions = torch.where(group_index == int(g_idx))[0]
                g_to_entries[int(g_idx)] = list(
                    zip(
                        positions.tolist(),
                        local_index.index_select(0, positions).tolist(),
                        row_block.index_select(0, positions).tolist(),
                        col_block.index_select(0, positions).tolist(),
                    )
                )
        else:
            for block_idx, pair_meta in enumerate(block_pairs):
                g_idx, local_idx = bundle.pair_key_to_pos[pair_key(pair_meta)]
                g_to_entries.setdefault(g_idx, []).append((
                    block_idx, local_idx,
                    int(pair_meta["row_block"]), int(pair_meta["col_block"]),
                ))

        indexers: List[AOGroupIndexer] = []
        for g_idx, entries in g_to_entries.items():
            local_idxs = [e[1] for e in entries]
            row_block_ids = [e[2] for e in entries]
            col_block_ids = [e[3] for e in entries]

            unique_row = sorted(set(row_block_ids))
            row_to_local = {bid: i for i, bid in enumerate(unique_row)}
            u_row_stacked = torch.stack(
                [
                    cached_block_coupled_transform(
                        sample, sample["basis_blocks"][bid],
                        device=device, dtype=cdtype,
                    )
                    for bid in unique_row
                ],
                dim=0,
            )
            unique_col = sorted(set(col_block_ids))
            col_to_local = {bid: i for i, bid in enumerate(unique_col)}
            u_col_stacked = torch.stack(
                [
                    cached_block_coupled_transform(
                        sample, sample["basis_blocks"][bid],
                        device=device, dtype=cdtype,
                    )
                    for bid in unique_col
                ],
                dim=0,
            )

            # Mask: per-entry True iff strict onsite (same atom,
            # same shell, zero shift => pair_meta["is_diagonal"]) AND the
            # resulting AO block is square (row_block == col_block).
            # Bundle entries within one g_idx share coupled shape; AO row
            # vs col can still differ across entries within an indexer
            # (different (row_block, col_block) shells share a coupled
            # shape group), so we keep the mask per-entry rather than per
            # indexer.
            if table_layout is not None:
                table_diagonal = table_layout["is_diagonal"].to(
                    device="cpu", dtype=torch.bool
                )
                diag_flags = [
                    bool(table_diagonal[e[0]]) and (e[2] == e[3])
                    for e in entries
                ]
            else:
                diag_flags = [
                    bool(block_pairs[e[0]].get("is_diagonal", False))
                    and (e[2] == e[3])
                    for e in entries
                ]
            if any(diag_flags):
                is_diag_mask_t = torch.tensor(
                    diag_flags, device=device, dtype=torch.bool,
                )
            else:
                is_diag_mask_t = None
            indexers.append(
                AOGroupIndexer(
                    g_idx=int(g_idx),
                    output_block_indices=tuple(int(e[0]) for e in entries),
                    local_idx_t=torch.tensor(local_idxs, device=device, dtype=torch.long),
                    row_idx_t=torch.tensor(
                        [row_to_local[bid] for bid in row_block_ids],
                        device=device, dtype=torch.long,
                    ),
                    col_idx_t=torch.tensor(
                        [col_to_local[bid] for bid in col_block_ids],
                        device=device, dtype=torch.long,
                    ),
                    u_row_stacked=u_row_stacked,
                    u_col_stacked=u_col_stacked,
                    is_diagonal_mask_t=is_diag_mask_t,
                )
            )

        cache[cache_key] = indexers
        return indexers

    def _coupled_operator_blocks_to_ao(
        self,
        sample: Dict[str, Any],
        operators: Dict[Tuple[int, int, Tuple[int, int, int]], torch.Tensor] | BatchedOperatorBundle,
        block_pairs: List[Dict[str, Any]],
        device: torch.device,
        cdtype: torch.dtype,
    ) -> List[tuple[Dict[str, Any], torch.Tensor]]:
        if not isinstance(operators, BatchedOperatorBundle):
            block_values: List[tuple[Dict[str, Any], torch.Tensor]] = []
            for pair_meta in block_pairs:
                coupled_block = operators[pair_key(pair_meta)]
                row_block = sample["basis_blocks"][int(pair_meta["row_block"])]
                col_block = sample["basis_blocks"][int(pair_meta["col_block"])]
                u_row = cached_block_coupled_transform(sample, row_block, device=device, dtype=cdtype)
                u_col = cached_block_coupled_transform(sample, col_block, device=device, dtype=cdtype)
                ao_block = u_row @ coupled_block @ u_col.conj().T
                # per-pair Hermitian projection for is_diagonal
                # blocks (square by construction since row_block ==
                # col_block when is_diagonal=True).
                if (
                    self.head_onsite_hermitize
                    and bool(pair_meta.get("is_diagonal", False))
                    and ao_block.shape[-2] == ao_block.shape[-1]
                ):
                    ao_block = 0.5 * (ao_block + ao_block.conj().transpose(-2, -1))
                block_values.append((pair_meta, ao_block))
            return block_values

        # Bundle path: use cached per-bundle-group AO indexers so the inner
        # forward has no per-pair Python iteration or host-to-device memcpy.
        indexers = self._ao_indexers_for_bundle(
            sample, operators, block_pairs, device=device, cdtype=cdtype,
        )
        out_by_block_idx: Dict[int, torch.Tensor] = {}
        for indexer in indexers:
            coupled_g = operators.groups[indexer.g_idx][1]
            coupled = coupled_g.index_select(0, indexer.local_idx_t)
            u_row_per_pair = indexer.u_row_stacked.index_select(0, indexer.row_idx_t)
            u_col_per_pair = indexer.u_col_stacked.index_select(0, indexer.col_idx_t)
            result = torch.einsum(
                "bia,bac,bjc->bij",
                u_row_per_pair,
                coupled,
                u_col_per_pair.conj(),
            )
            for local_pos, output_block_idx in enumerate(indexer.output_block_indices):
                out_by_block_idx[output_block_idx] = result[local_pos]
        return [(block_pairs[idx], out_by_block_idx[idx]) for idx in range(len(block_pairs))]

    def _coupled_operator_blocks_to_packed_prediction(
        self,
        sample: Dict[str, Any],
        operators: Dict[Tuple[int, int, Tuple[int, int, int]], torch.Tensor] | BatchedOperatorBundle,
        block_pairs: List[Dict[str, Any]],
        device: torch.device,
        cdtype: torch.dtype,
    ) -> PackedBlockPrediction:
        # Bundle path: group block_pairs by bundle group_idx. Within a bundle
        # group all pairs share the same coupled shape (the bundle was built
        # that way). Different (row_block, col_block) shells inside the group
        # need different u_row / u_col, so we build a per-pair u via
        # index_select over the dedup'd shells, then run ONE batched
        # u_row[i] @ coupled[i] @ u_col[i].conj().T as a single big bmm
        # chain per bundle group instead of one bmm pair per shell bucket.
        # Falls back to the legacy bucket-by-shell path for the dict-typed
        # operators map (only kept for backwards compat / tests).
        shape_to_chunks: Dict[Tuple[int, int], List[Tuple[Tuple[int, ...], torch.Tensor]]] = {}
        n_elements = 0

        if isinstance(operators, BatchedOperatorBundle):
            indexers = self._ao_indexers_for_bundle(
                sample, operators, block_pairs, device=device, cdtype=cdtype,
            )
            for indexer in indexers:
                coupled_g = operators.groups[indexer.g_idx][1]
                coupled = coupled_g.index_select(0, indexer.local_idx_t)
                u_row_per_pair = indexer.u_row_stacked.index_select(0, indexer.row_idx_t)
                u_col_per_pair = indexer.u_col_stacked.index_select(0, indexer.col_idx_t)
                result = torch.einsum(
                    "bia,bac,bjc->bij",
                    u_row_per_pair,
                    coupled,
                    u_col_per_pair.conj(),
                )
                # strict-Hermitian projection on is_diagonal
                # (same-atom, same-shell, zero-shift) blocks. ``result``
                # has shape (B, R, C); ``is_diagonal_mask_t`` is True only
                # at positions where the block is square AND strictly
                # onsite, so the project ``0.5*(b + b.conj().T)`` is
                # always well-defined where the mask is True. ``where``
                # passes through ``result`` unchanged where the mask is
                # False (cross-shell, periodic image, offsite).
                if (
                    self.head_onsite_hermitize
                    and indexer.is_diagonal_mask_t is not None
                    and result.shape[1] == result.shape[2]
                ):
                    herm = 0.5 * (result + result.conj().transpose(-2, -1))
                    result = torch.where(
                        indexer.is_diagonal_mask_t.view(-1, 1, 1),
                        herm,
                        result,
                    )
                out_shape = (int(result.shape[1]), int(result.shape[2]))
                shape_to_chunks.setdefault(out_shape, []).append(
                    (indexer.output_block_indices, result)
                )
                n_elements += int(result.numel())
        else:
            buckets: Dict[Tuple[int, int], List[Tuple[int, Dict[str, Any]]]] = {}
            for block_idx, pair_meta in enumerate(block_pairs):
                key = (int(pair_meta["row_block"]), int(pair_meta["col_block"]))
                buckets.setdefault(key, []).append((block_idx, pair_meta))

            for (row_id, col_id), entries in buckets.items():
                row_block = sample["basis_blocks"][row_id]
                col_block = sample["basis_blocks"][col_id]
                u_row = cached_block_coupled_transform(sample, row_block, device=device, dtype=cdtype)
                u_col = cached_block_coupled_transform(sample, col_block, device=device, dtype=cdtype)
                u_col_conj_T = u_col.conj().T
                coupled_stack = torch.stack(
                    [operators[pair_key(pair_meta)] for _block_idx, pair_meta in entries],
                    dim=0,
                )
                result = torch.matmul(torch.matmul(u_row, coupled_stack), u_col_conj_T)
                # dict-path mirror of bundle-path projection.
                # Only applies when row_block == col_block (square AO
                # block) and entries include at least one is_diagonal.
                if (
                    self.head_onsite_hermitize
                    and row_id == col_id
                    and result.shape[1] == result.shape[2]
                ):
                    diag_flags = [
                        bool(pair_meta.get("is_diagonal", False))
                        for _block_idx, pair_meta in entries
                    ]
                    if any(diag_flags):
                        diag_mask = torch.tensor(
                            diag_flags, device=result.device, dtype=torch.bool,
                        )
                        herm = 0.5 * (result + result.conj().transpose(-2, -1))
                        result = torch.where(
                            diag_mask.view(-1, 1, 1), herm, result,
                        )
                out_shape = tuple(int(x) for x in result.shape[1:])
                indices = tuple(int(block_idx) for block_idx, _pm in entries)
                shape_to_chunks.setdefault(out_shape, []).append((indices, result))
                n_elements += int(result.numel())

        # Cache the per-shape (indices, perm_t) layout — these are pure
        # functions of ``raw_indices`` (which is determined by block_pairs)
        # and stay valid for the lifetime of the sample. Without caching we
        # rebuild the Python sort and call ``torch.tensor(perm, device=cuda)``
        # every forward; the latter is a H→D memcpy that aborts CUDA Graph
        # capture.
        perm_cache = sample.setdefault("_packed_prediction_perm_cache", {})

        groups: List[PackedBlockPredictionGroup] = []
        for shape, chunks in sorted(shape_to_chunks.items()):
            if len(chunks) == 1:
                raw_indices, values = chunks[0]
            else:
                raw_indices = tuple(idx for chunk_indices, _ in chunks for idx in chunk_indices)
                values = torch.cat([t for _, t in chunks], dim=0)
            layout_key = (raw_indices, str(values.device))
            layout = perm_cache.get(layout_key)
            if layout is None:
                perm = sorted(range(len(raw_indices)), key=raw_indices.__getitem__)
                if perm != list(range(len(raw_indices))):
                    indices_out = tuple(raw_indices[i] for i in perm)
                    perm_t = torch.tensor(perm, device=values.device, dtype=torch.long)
                    layout = (indices_out, perm_t)
                else:
                    layout = (raw_indices, None)
                perm_cache[layout_key] = layout
            indices, perm_t = layout
            if perm_t is not None:
                values = values.index_select(0, perm_t).contiguous()
            else:
                values = values.contiguous()
            groups.append(
                PackedBlockPredictionGroup(shape=shape, indices=indices, values=values)
            )
        return PackedBlockPrediction(groups=groups, n_blocks=len(block_pairs), n_elements=n_elements)

    @staticmethod
    def _packed_prediction_to_block_values(
        pred: PackedBlockPrediction,
        block_pairs: List[Dict[str, Any]],
    ) -> List[tuple[Dict[str, Any], torch.Tensor]]:
        values: List[torch.Tensor | None] = [None for _ in range(pred.n_blocks)]
        for group in pred.groups:
            for local_idx, block_idx in enumerate(group.indices):
                values[int(block_idx)] = group.values[local_idx]
        if any(block is None for block in values):
            raise RuntimeError("Internal error: packed prediction is missing block values")
        return [(block_pairs[idx], block) for idx, block in enumerate(values) if block is not None]

    def _add_block_source_to_packed_prediction(
        self,
        pred: PackedBlockPrediction,
        block_pairs: List[Dict[str, Any]],
        source: torch.Tensor | List[torch.Tensor],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> PackedBlockPrediction:
        out_groups = []
        for group in pred.groups:
            additions = []
            for block_idx in group.indices:
                if isinstance(source, list):
                    additions.append(source[int(block_idx)].to(device=device, dtype=dtype))
                else:
                    additions.append(extract_pair_block(source, block_pairs[int(block_idx)]).to(device=device, dtype=dtype))
            out_groups.append(
                PackedBlockPredictionGroup(
                    shape=group.shape,
                    indices=group.indices,
                    values=group.values + torch.stack(additions, dim=0),
                )
            )
        return PackedBlockPrediction(groups=out_groups, n_blocks=pred.n_blocks, n_elements=pred.n_elements)

    def scalar_shift(
        self,
        h_node: torch.Tensor,
        *,
        target_kind: str = "fock",
        shift_mode: str | None = "auto",
    ) -> torch.Tensor:
        mode = resolve_shift_mode(target_kind, self.default_shift_mode if shift_mode == "auto" else shift_mode)
        if mode == "none":
            return h_node.new_zeros(())
        pooled = h_node.mean(dim=0)
        return self.shift_head(pooled).squeeze(-1)

    def scalar_shift_sample(
        self,
        sample: Dict[str, Any],
        *,
        target_kind: str = "fock",
        shift_mode: str | None = "auto",
    ) -> torch.Tensor:
        param = next(self.parameters())
        h_node = self._backbone_features(sample, param.device, param.dtype)["node_attr"]
        return self.scalar_shift(h_node, target_kind=target_kind, shift_mode=shift_mode)

    def forward_sample(
        self,
        sample: Dict[str, Any],
        *,
        target_kind: str = "fock",
        baseline_kind: str | None = "auto",
        shift_mode: str | None = "auto",
    ) -> torch.Tensor:
        param = next(self.parameters())
        device = param.device
        real_dtype = param.dtype
        features = self._backbone_features(sample, device, real_dtype)
        nspin = infer_hamiltonian_size(sample, target_kind)
        block_values = self.predict_block_values_sample(
            sample,
            target_kind=target_kind,
            baseline_kind=baseline_kind,
            shift_mode=shift_mode,
            features=features,
        )
        if is_periodic_sample(sample):
            k_frac = sample.get("k_frac", torch.zeros(3, dtype=real_dtype))
            return assemble_periodic_k_matrix(
                nspin,
                block_values,
                k_frac,
                device=device,
                dtype=_complex_dtype_for_real(real_dtype),
            )
        delta = assemble_hermitian_blocks(
            nspin,
            block_values,
            device=device,
            dtype=_complex_dtype_for_real(real_dtype),
        )
        return delta

    def predict_packed_block_values_sample(
        self,
        sample: Dict[str, Any],
        *,
        target_kind: str = "fock",
        baseline_kind: str | None = "auto",
        shift_mode: str | None = "auto",
        h_node: torch.Tensor | None = None,
        pos: torch.Tensor | None = None,
        features: Dict[str, Any] | None = None,
        block_pairs: List[Dict[str, Any]] | None = None,
        block_pair_indices: List[int] | None = None,
        compiled_table: Any | None = None,
        profile_phases: bool = False,
    ) -> PackedBlockPrediction:
        param = next(self.parameters())
        device = param.device
        real_dtype = param.dtype
        cdtype = _complex_dtype_for_real(real_dtype)

        def profile_sync() -> None:
            if profile_phases and device.type == "cuda":
                torch.cuda.synchronize(device)

        profile_sync()
        profile_start = time.perf_counter()
        use_table = compiled_table is not None and block_pair_indices is not None
        if block_pairs is None:
            if use_table:
                pass  # keep None, downstream uses table
            else:
                block_pairs = select_block_pairs(sample, block_cutoff=self.block_cutoff)
        if features is None:
            features = self._backbone_features(
                sample, device, real_dtype, block_pairs=block_pairs,
                block_pair_indices=block_pair_indices, compiled_table=compiled_table,
            )
            if h_node is not None:
                features = dict(features)
                features["node_attr"] = h_node
            if pos is not None:
                features = dict(features)
                features["pos"] = pos
        h_node = features["node_attr"]

        # Materialize block_pairs lazily only when needed for baseline/shift/AO-transform.
        # Cache the sliced list on the sample dict so we do not pay the
        # O(N_pairs) Python list comprehension on every forward.
        def _ensure_block_pairs():
            nonlocal block_pairs
            if block_pairs is None:
                full_pairs = select_block_pairs(sample, block_cutoff=self.block_cutoff)
                slice_cache = sample.setdefault("_sliced_block_pairs_cache", {})
                index_key = (
                    block_pair_indices
                    if isinstance(block_pair_indices, tuple)
                    else tuple(int(i) for i in block_pair_indices)
                )
                slice_key = (id(full_pairs), index_key)
                cached = slice_cache.get(slice_key)
                if cached is None:
                    cached = [full_pairs[i] for i in block_pair_indices]
                    slice_cache[slice_key] = cached
                block_pairs = cached

        baseline = baseline_from_sample(sample, target_kind, baseline_kind, strict=False)
        baseline = None if baseline is None else baseline.to(device=device, dtype=cdtype)
        baseline_blocks = None
        resolved_baseline = resolve_baseline_kind(target_kind, baseline_kind)
        if baseline is None and resolved_baseline is not None:
            _ensure_block_pairs()
            baseline_blocks = target_blocks_from_sample(sample, resolved_baseline, block_pairs, strict=False)
        shift_matrix: torch.Tensor | None = None
        shift_blocks: List[torch.Tensor] | None = None
        mode = resolve_shift_mode(target_kind, self.default_shift_mode if shift_mode == "auto" else shift_mode)
        if mode == "learned" and "S" in sample:
            shift = self.scalar_shift(h_node, target_kind=target_kind, shift_mode=mode).to(dtype=cdtype)
            shift_matrix = shift * sample["S"].to(device=device, dtype=cdtype)
        elif mode == "learned":
            _ensure_block_pairs()
            raw_overlap_blocks = overlap_blocks_from_sample(sample, block_pairs, strict=False)
            if raw_overlap_blocks is not None:
                shift = self.scalar_shift(h_node, target_kind=target_kind, shift_mode=mode).to(dtype=cdtype)
                shift_blocks = [shift * block.to(device=device, dtype=cdtype) for block in raw_overlap_blocks]

        profile_sync()
        coupled_start = time.perf_counter()
        operators, _pair_meta_by_key = self._initial_coupled_operator_blocks(
            sample,
            features,
            block_pairs,
            real_dtype,
            block_pair_indices=block_pair_indices,
            compiled_table=compiled_table,
        )
        if self.head_mode == "operator-mp":
            operators = self._operator_mp_blocks(operators, features)

        profile_sync()
        coupled_end = time.perf_counter()
        _ensure_block_pairs()
        materialized_end = time.perf_counter()
        pred = self._coupled_operator_blocks_to_packed_prediction(
            sample,
            operators,
            block_pairs,
            device,
            cdtype,
        )
        profile_sync()
        packed_end = time.perf_counter()
        # NOTE: ``self.shift_scale`` (when enabled) is applied INSIDE
        # ``_batched_coupled_operator_blocks_for_group`` at the
        # coefficient level (``coeff_all`` before matrix-basis decoding),
        # not here at the matrix block level. See
        # :class:`CGOnlyPerLShiftScale` for why.
        if baseline is not None:
            pred = self._add_block_source_to_packed_prediction(pred, block_pairs, baseline, device=device, dtype=cdtype)
        elif baseline_blocks is not None:
            pred = self._add_block_source_to_packed_prediction(pred, block_pairs, baseline_blocks, device=device, dtype=cdtype)
        if shift_matrix is not None:
            pred = self._add_block_source_to_packed_prediction(pred, block_pairs, shift_matrix, device=device, dtype=cdtype)
        elif shift_blocks is not None:
            pred = self._add_block_source_to_packed_prediction(pred, block_pairs, shift_blocks, device=device, dtype=cdtype)
        profile_sync()
        source_end = time.perf_counter()
        if profile_phases:
            self._last_packed_prediction_phase_seconds = {
                "setup": float(coupled_start - profile_start),
                "coupled_operator_head": float(coupled_end - coupled_start),
                "block_pair_materialization": float(
                    materialized_end - coupled_end
                ),
                "coupled_to_ao_packed": float(packed_end - materialized_end),
                "optional_sources": float(source_end - packed_end),
            }
        return pred

    def predict_block_values_sample(
        self,
        sample: Dict[str, Any],
        *,
        target_kind: str = "fock",
        baseline_kind: str | None = "auto",
        shift_mode: str | None = "auto",
        h_node: torch.Tensor | None = None,
        pos: torch.Tensor | None = None,
        features: Dict[str, Any] | None = None,
        block_pairs: List[Dict[str, Any]] | None = None,
        block_pair_indices: List[int] | None = None,
        compiled_table: Any | None = None,
    ) -> List[tuple[Dict[str, Any], torch.Tensor]]:
        if block_pairs is None:
            if block_pair_indices is not None and compiled_table is not None:
                full_pairs = select_block_pairs(sample, block_cutoff=self.block_cutoff)
                block_pairs = [full_pairs[i] for i in block_pair_indices]
            else:
                block_pairs = select_block_pairs(sample, block_cutoff=self.block_cutoff)
        pred = self.predict_packed_block_values_sample(
            sample,
            target_kind=target_kind,
            baseline_kind=baseline_kind,
            shift_mode=shift_mode,
            h_node=h_node,
            pos=pos,
            features=features,
            block_pairs=block_pairs,
            block_pair_indices=block_pair_indices,
            compiled_table=compiled_table,
        )
        return self._packed_prediction_to_block_values(pred, block_pairs)

    def predict_sample(
        self,
        sample: Dict[str, Any],
        *,
        target_kind: str = "fock",
        baseline_kind: str | None = "auto",
        shift_mode: str | None = "auto",
    ) -> torch.Tensor:
        return self.forward_sample(
            sample,
            target_kind=target_kind,
            baseline_kind=baseline_kind,
            shift_mode=shift_mode,
        )

    def forward(
        self,
        samples: Dict[str, Any] | List[Dict[str, Any]],
        *,
        target_kind: str = "fock",
        baseline_kind: str | None = "auto",
        shift_mode: str | None = "auto",
    ) -> torch.Tensor:
        if isinstance(samples, dict):
            return self.forward_sample(
                samples,
                target_kind=target_kind,
                baseline_kind=baseline_kind,
                shift_mode=shift_mode,
            )
        outs = [
            self.forward_sample(
                sample,
                target_kind=target_kind,
                baseline_kind=baseline_kind,
                shift_mode=shift_mode,
            )
            for sample in samples
        ]
        shapes = {tuple(x.shape) for x in outs}
        if len(shapes) != 1:
            raise ValueError(f"Batch contains variable Hamiltonian shapes: {sorted(shapes)}")
        return torch.stack(outs, dim=0)


HamiltonianMPNN = DoubleCoverHamiltonianMPNN
