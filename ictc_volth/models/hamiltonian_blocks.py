from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

import torch

from ictc_volth.data.periodic import assemble_k_matrix
from ictc_volth.data.schema import target_key_name


def hermitize(matrix: torch.Tensor) -> torch.Tensor:
    """Return the Hermitian part of a square matrix or matrix batch."""
    if matrix.ndim < 2 or matrix.shape[-1] != matrix.shape[-2]:
        raise ValueError(f"matrix must be square, got shape {tuple(matrix.shape)}")
    return 0.5 * (matrix + matrix.conj().transpose(-1, -2))


def _complex_abs2(x: torch.Tensor) -> torch.Tensor:
    return x.real.square() + x.imag.square()


def _abs_pow_sum(
    x: torch.Tensor, *, power: int = 2, complex_loss: str = "abs2",
) -> torch.Tensor:
    """Sum of ``|x|^power`` over all elements.

    ``power=2`` is the classic squared loss; ``power=1`` is the absolute
    (MAE-style) loss. Complex tensors are reduced either via the modulus
    (``complex_loss='abs2'`` — true ``|z|^power``) or by treating real
    and imaginary parts as two independent reals (``complex_loss='packed'``
    — sum of ``|re|^p + |im|^p``). The ``packed`` form is autograd-friendly
    for power=2 because it avoids materialising a complex temporary; for
    power=1 we use ``abs`` directly which handles complex correctly.
    """
    if power not in (1, 2):
        raise ValueError(f"power must be 1 or 2, got {power!r}")
    if complex_loss not in {"abs2", "packed"}:
        raise ValueError(f"complex_loss must be 'abs2' or 'packed', got {complex_loss!r}")
    if torch.is_complex(x):
        if power == 2:
            # |z|^2 = re^2 + im^2 (identical for 'abs2' and 'packed').
            if complex_loss == "packed":
                return torch.view_as_real(x).square().sum()
            return _complex_abs2(x).sum()
        # power == 1
        if complex_loss == "abs2":
            return x.abs().sum()  # sqrt(re^2 + im^2) summed
        return torch.view_as_real(x).abs().sum()  # |re| + |im|
    # real tensor
    if power == 2:
        return x.square().sum()
    return x.abs().sum()


@dataclass
class PackedBlockGroup:
    """Shape-homogeneous target blocks for vectorized block loss."""

    shape: Tuple[int, int]
    indices: Tuple[int, ...]
    target: torch.Tensor
    baseline: torch.Tensor | None = None
    _target_cache: Dict[Tuple[str, str], torch.Tensor] = field(default_factory=dict, init=False, repr=False)
    _baseline_cache: Dict[Tuple[str, str], torch.Tensor] = field(default_factory=dict, init=False, repr=False)

    def target_to(self, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (str(device), str(dtype))
        cached = self._target_cache.get(key)
        if cached is None:
            cached = self.target.to(device=device, dtype=dtype)
            self._target_cache[key] = cached
        return cached

    def baseline_to(self, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor | None:
        if self.baseline is None:
            return None
        key = (str(device), str(dtype))
        cached = self._baseline_cache.get(key)
        if cached is None:
            cached = self.baseline.to(device=device, dtype=dtype)
            self._baseline_cache[key] = cached
        return cached

@dataclass
class PackedBlockTarget:
    """Target block cache grouped by block shape.

    Complex targets stay complex in storage, but packed loss uses
    `torch.view_as_real` so real and imaginary SOC channels are reduced by
    contiguous floating-point kernels.
    """

    groups: List[PackedBlockGroup]
    n_blocks: int
    n_elements: int


@dataclass
class PackedBlockPredictionGroup:
    shape: Tuple[int, int]
    indices: Tuple[int, ...]
    values: torch.Tensor


@dataclass
class PackedBlockPrediction:
    groups: List[PackedBlockPredictionGroup]
    n_blocks: int
    n_elements: int


def spinful_time_reversal_rectangular_operator(
    operator: torch.Tensor,
) -> torch.Tensor:
    r"""Apply spin-1/2 time reversal to a rectangular AO operator block.

    Both row and column axes must use local block-up-then-down ordering.  In
    2x2 spin-block notation the map sends (Auu, Aud; Adu, Add) to
    (Add*, -Adu*; -Aud*, Auu*).  It permits unequal row and column orbital
    dimensions and preserves all leading batch axes.
    """

    matrix = torch.as_tensor(operator)
    if (
        matrix.ndim < 2
        or int(matrix.shape[-2]) < 2
        or int(matrix.shape[-1]) < 2
        or int(matrix.shape[-2]) % 2
        or int(matrix.shape[-1]) % 2
    ):
        raise ValueError("operator must have shape [...,2M,2N]")
    if matrix.dtype not in (torch.complex64, torch.complex128):
        raise TypeError("operator must use complex64 or complex128")
    row_orbitals = int(matrix.shape[-2]) // 2
    col_orbitals = int(matrix.shape[-1]) // 2
    up_up = matrix[..., :row_orbitals, :col_orbitals].conj()
    up_down = matrix[..., :row_orbitals, col_orbitals:].conj()
    down_up = matrix[..., row_orbitals:, :col_orbitals].conj()
    down_down = matrix[..., row_orbitals:, col_orbitals:].conj()
    return torch.cat(
        (
            torch.cat((down_down, -down_up), dim=-1),
            torch.cat((-up_down, up_up), dim=-1),
        ),
        dim=-2,
    )


def project_packed_prediction_spinful_time_reversal(
    prediction: PackedBlockPrediction,
) -> PackedBlockPrediction:
    """Apply the exact nonmagnetic spinful-TR projector to every Aij block."""

    if not isinstance(prediction, PackedBlockPrediction):
        raise TypeError("prediction must be PackedBlockPrediction")
    groups: List[PackedBlockPredictionGroup] = []
    for group in prediction.groups:
        shape = tuple(int(value) for value in group.shape)
        if len(shape) != 2 or shape[0] % 2 or shape[1] % 2:
            raise ValueError(
                "spinful time reversal requires even row/column block dimensions"
            )
        values = group.values
        if tuple(values.shape) != (len(group.indices), *shape):
            raise ValueError("packed prediction group shape is inconsistent")
        projected = 0.5 * (
            values + spinful_time_reversal_rectangular_operator(values)
        )
        groups.append(
            PackedBlockPredictionGroup(
                shape=group.shape,
                indices=group.indices,
                values=projected,
            )
        )
    result = PackedBlockPrediction(
        groups=groups,
        n_blocks=prediction.n_blocks,
        n_elements=prediction.n_elements,
    )
    _packed_index_records(result, label="time-reversal-projected prediction")
    return result


@dataclass
class BatchedOperatorBundle:
    """Batched coupled operators grouped by shell-pair type.

    ``get`` returns a single-pair view and is intended for compatibility paths
    and tests only; hot paths should gather whole batches from ``groups``.
    """

    groups: List[
        Tuple[
            Tuple[int, int, bool],
            torch.Tensor,
            Tuple[Tuple[int, int, Tuple[int, int, int]], ...],
        ]
    ]
    pair_key_to_pos: Dict[Tuple[int, int, Tuple[int, int, int]], Tuple[int, int]]
    pair_meta_by_key: Dict[Tuple[int, int, Tuple[int, int, int]], Dict[str, Any]]
    # Tensor-native map from each requested forward block to its position in
    # ``groups``.  Present on the compiled-table path; legacy callers retain
    # the key dictionaries above.  This avoids reconstructing 100k+ pair
    # dictionaries solely to prepare the AO projection gather.
    table_forward_layout: Dict[str, torch.Tensor] | None = None

    def get(self, key: Tuple[int, int, Tuple[int, int, int]]) -> torch.Tensor:
        g_idx, local_idx = self.pair_key_to_pos[key]
        return self.groups[g_idx][1][local_idx]


@dataclass
class AOGroupIndexer:
    """Pre-built tensors for AO projection of one bundle group.

    Determined entirely by (sample, block_pair_signature) — no dependence on
    learned features. Caching avoids per-forward host-to-device memcpy
    (forbidden inside a CUDA Graph capture region).
    """

    g_idx: int
    output_block_indices: Tuple[int, ...]  # which positions in caller's block_pairs
    local_idx_t: torch.Tensor  # (B,) Long — index_select into bundle.groups[g_idx][1]
    row_idx_t: torch.Tensor  # (B,) Long — index_select into u_row_stacked
    col_idx_t: torch.Tensor  # (B,) Long — index_select into u_col_stacked
    u_row_stacked: torch.Tensor  # (n_unique_row, R_ao, R_c)
    u_col_stacked: torch.Tensor  # (n_unique_col, C_ao, C_c)
    # per-pair flag for strict-onsite blocks
    # (``pair_meta["is_diagonal"]`` AND row_block == col_block). The
    # ``_coupled_operator_blocks_to_packed_prediction`` Hermitization hook
    # uses this as the ``torch.where`` mask to project ``result`` to its
    # Hermitian part. CUDA-graph safe: tensor address is fixed per cache
    # entry, values precomputed at indexer build.
    #
    # ``None`` means "no diagonal entries in this indexer" — the
    # Hermitization hook then skips the whole indexer to avoid the
    # 0.5*(b+b†) compute.
    is_diagonal_mask_t: torch.Tensor | None = None  # (B,) bool, or None


@dataclass
class FullPackedTargetCache:
    """Pre-built full packed target with index mapping for fast subset extraction.

    Built once per (sample, target, block_cutoff) then subsets are extracted
    via :func:`packed_target_subset` using only index gather operations.
    """

    full_packed: PackedBlockTarget
    global_to_group_local: Dict[int, Tuple[int, int]]


def build_full_packed_target_cache(
    block_pairs: List[Dict[str, Any]],
    target_blocks: List[torch.Tensor],
    *,
    baseline_blocks: List[torch.Tensor] | None = None,
) -> FullPackedTargetCache:
    full_packed = pack_block_targets(block_pairs, target_blocks, baseline_blocks=baseline_blocks)
    global_to_group_local: Dict[int, Tuple[int, int]] = {}
    for g_idx, group in enumerate(full_packed.groups):
        for local_idx, global_idx in enumerate(group.indices):
            global_to_group_local[global_idx] = (g_idx, local_idx)
    return FullPackedTargetCache(full_packed=full_packed, global_to_group_local=global_to_group_local)


def packed_target_subset(
    full_cache: FullPackedTargetCache,
    sampled_indices: List[int],
) -> PackedBlockTarget:
    """Extract a subset of the full packed target given sampled global indices.

    Returns a ``PackedBlockTarget`` with the same structure as if
    ``pack_block_targets`` had been called on just the sampled block pairs,
    but using only index gather from pre-built tensors.
    """
    pos_by_group: Dict[int, List[Tuple[int, int]]] = {}
    for sampled_pos, global_idx in enumerate(sampled_indices):
        g_idx, local_idx = full_cache.global_to_group_local[global_idx]
        pos_by_group.setdefault(g_idx, []).append((sampled_pos, local_idx))

    groups: List[PackedBlockGroup] = []
    n_elements = 0
    for g_idx, entries in sorted(pos_by_group.items()):
        full_group = full_cache.full_packed.groups[g_idx]
        sampled_positions = tuple(p for p, _ in entries)
        local_indices = torch.tensor(
            [l for _, l in entries], device=full_group.target.device, dtype=torch.long,
        )
        target = full_group.target.index_select(0, local_indices)
        baseline = None
        if full_group.baseline is not None:
            baseline = full_group.baseline.index_select(0, local_indices)
        groups.append(
            PackedBlockGroup(
                shape=full_group.shape,
                indices=sampled_positions,
                target=target,
                baseline=baseline,
            )
        )
        n_elements += int(target.numel())

    return PackedBlockTarget(groups=groups, n_blocks=len(sampled_indices), n_elements=n_elements)


def _packed_index_records(
    packed: PackedBlockTarget | PackedBlockPrediction,
    *,
    label: str,
) -> Dict[int, Tuple[Tuple[int, int], torch.Tensor, int]]:
    """Validate a packed partition and expose one record per block index."""

    if not isinstance(packed, (PackedBlockTarget, PackedBlockPrediction)):
        raise TypeError(
            f"{label} must be PackedBlockTarget or PackedBlockPrediction"
        )
    if int(packed.n_blocks) < 1:
        raise ValueError(f"{label} must contain at least one block")
    records: Dict[int, Tuple[Tuple[int, int], torch.Tensor, int]] = {}
    counted_elements = 0
    for group in packed.groups:
        shape = tuple(int(value) for value in group.shape)
        if len(shape) != 2 or min(shape) < 1:
            raise ValueError(f"{label} contains an invalid block shape")
        values = group.target if isinstance(group, PackedBlockGroup) else group.values
        if tuple(values.shape) != (len(group.indices), *shape):
            raise ValueError(
                f"{label} group values do not match its indices and shape"
            )
        for group_position, raw_index in enumerate(group.indices):
            index = int(raw_index)
            if index in records:
                raise ValueError(f"{label} contains duplicate block indices")
            records[index] = (shape, values, group_position)
        counted_elements += len(group.indices) * shape[0] * shape[1]
    if set(records) != set(range(int(packed.n_blocks))):
        raise ValueError(
            f"{label} groups must partition block indices [0,n_blocks)"
        )
    if counted_elements != int(packed.n_elements):
        raise ValueError(f"{label} n_elements does not match its packed groups")
    return records


def packed_target_to_prediction(
    target: PackedBlockTarget,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    validate: bool = True,
) -> PackedBlockPrediction:
    """Expose a packed target as an immutable-layout prediction adapter."""

    if not isinstance(validate, bool):
        raise TypeError("validate must be Boolean")
    if validate:
        _packed_index_records(target, label="packed target")
    groups: List[PackedBlockPredictionGroup] = []
    for group in target.groups:
        values = group.target
        if device is not None or dtype is not None:
            values = values.to(
                device=(values.device if device is None else device),
                dtype=(values.dtype if dtype is None else dtype),
            )
        groups.append(
            PackedBlockPredictionGroup(
                shape=group.shape,
                indices=group.indices,
                values=values,
            )
        )
    return PackedBlockPrediction(
        groups=groups,
        n_blocks=target.n_blocks,
        n_elements=target.n_elements,
    )


def embed_packed_prediction_on_complete_support(
    local_prediction: PackedBlockPrediction,
    complete_layout: PackedBlockTarget,
    local_to_complete_indices: Sequence[int] | torch.Tensor,
    *,
    outside_local_policy: str,
    complete_baseline: PackedBlockTarget | PackedBlockPrediction | None = None,
) -> PackedBlockPrediction:
    """Embed a learned local operator into an explicitly complete Aij layout.

    The local values overwrite their mapped entries.  Every entry outside the
    learned support is either exactly zero or taken from a separately supplied
    complete baseline.  Requiring the policy as an explicit keyword prevents a
    truncated learned operator from being mistaken for a complete Hamiltonian.
    """

    policy = str(outside_local_policy).strip().lower()
    if policy not in {"zero", "supplied"}:
        raise ValueError("outside_local_policy must be 'zero' or 'supplied'")
    if policy == "zero" and complete_baseline is not None:
        raise ValueError(
            "complete_baseline must be omitted when outside_local_policy='zero'"
        )
    if policy == "supplied" and complete_baseline is None:
        raise ValueError(
            "outside_local_policy='supplied' requires complete_baseline"
        )

    local_records = _packed_index_records(
        local_prediction, label="local prediction"
    )
    complete_records = _packed_index_records(
        complete_layout, label="complete layout"
    )
    if isinstance(local_to_complete_indices, torch.Tensor):
        raw_mapping = local_to_complete_indices.detach().cpu().reshape(-1).tolist()
    else:
        raw_mapping = list(local_to_complete_indices)
    mapping = tuple(int(index) for index in raw_mapping)
    if len(mapping) != local_prediction.n_blocks:
        raise ValueError(
            "local_to_complete_indices must align with every local block"
        )
    if (
        len(set(mapping)) != len(mapping)
        or min(mapping) < 0
        or max(mapping) >= complete_layout.n_blocks
    ):
        raise ValueError(
            "local_to_complete_indices must be a unique in-range subset"
        )

    baseline_records: Dict[int, Tuple[Tuple[int, int], torch.Tensor, int]] | None = None
    if complete_baseline is not None:
        baseline_records = _packed_index_records(
            complete_baseline, label="complete baseline"
        )
        if (
            complete_baseline.n_blocks != complete_layout.n_blocks
            or complete_baseline.n_elements != complete_layout.n_elements
            or set(baseline_records) != set(complete_records)
        ):
            raise ValueError(
                "complete baseline must share the complete Aij support"
            )

    sample_group = local_prediction.groups[0]
    target_device = sample_group.values.device
    target_dtype = sample_group.values.dtype
    replacement_by_complete = {
        complete_index: local_records[local_index]
        for local_index, complete_index in enumerate(mapping)
    }
    groups: List[PackedBlockPredictionGroup] = []
    for complete_group in complete_layout.groups:
        shape = tuple(int(value) for value in complete_group.shape)
        if baseline_records is None:
            values = torch.zeros(
                (len(complete_group.indices), *shape),
                device=target_device,
                dtype=target_dtype,
            )
        else:
            baseline_blocks: List[torch.Tensor] = []
            for complete_index in complete_group.indices:
                baseline_shape, baseline_values, baseline_position = (
                    baseline_records[int(complete_index)]
                )
                if baseline_shape != shape:
                    raise ValueError(
                        "complete baseline block shape disagrees with complete layout"
                    )
                baseline_blocks.append(baseline_values[baseline_position])
            values = torch.stack(baseline_blocks, dim=0).to(
                device=target_device,
                dtype=target_dtype,
            )

        replacement_positions: List[int] = []
        replacement_blocks: List[torch.Tensor] = []
        for complete_position, raw_complete_index in enumerate(
            complete_group.indices
        ):
            replacement = replacement_by_complete.get(int(raw_complete_index))
            if replacement is None:
                continue
            local_shape, local_values, local_position = replacement
            if local_shape != shape:
                raise ValueError(
                    "mapped local block shape disagrees with complete layout"
                )
            replacement_positions.append(complete_position)
            replacement_blocks.append(local_values[local_position])
        if replacement_positions:
            positions = torch.tensor(
                replacement_positions,
                device=target_device,
                dtype=torch.long,
            )
            replacements = torch.stack(replacement_blocks, dim=0).to(
                device=target_device,
                dtype=target_dtype,
            )
            values = values.index_copy(0, positions, replacements)
        groups.append(
            PackedBlockPredictionGroup(
                shape=complete_group.shape,
                indices=complete_group.indices,
                values=values,
            )
        )
    return PackedBlockPrediction(
        groups=groups,
        n_blocks=complete_layout.n_blocks,
        n_elements=complete_layout.n_elements,
    )


def pack_block_targets(
    block_pairs: List[Dict[str, Any]],
    target_blocks: List[torch.Tensor],
    *,
    baseline_blocks: List[torch.Tensor] | None = None,
) -> PackedBlockTarget:
    if len(block_pairs) != len(target_blocks):
        raise ValueError("block_pairs and target_blocks must have the same length")
    if baseline_blocks is not None and len(baseline_blocks) != len(target_blocks):
        raise ValueError("baseline_blocks and target_blocks must have the same length")
    # Bucket-by-shape via plain dict-of-index-lists. This drops two per-element
    # Python costs that show up with many pairs:
    # (1) ``block.detach()`` — at warm-up time the target blocks are leaf
    #     CPU tensors without autograd history, so ``.detach()`` returns
    #     the same tensor; we just skip the per-element call.
    # (2) ``tuple(int(x) for x in block.shape)`` — replaced by direct
    #     ``shape[-2]`` / ``shape[-1]`` getter (C-level, no generator
    #     comprehension overhead).
    # What is left is the ``torch.stack`` per shape group.
    grouped_indices: Dict[Tuple[int, int], List[int]] = {}
    for idx, block in enumerate(target_blocks):
        shape_t = block.shape
        key = (int(shape_t[-2]), int(shape_t[-1]))
        bucket = grouped_indices.get(key)
        if bucket is None:
            bucket = []
            grouped_indices[key] = bucket
        bucket.append(idx)
    groups: List[PackedBlockGroup] = []
    n_elements = 0
    for shape in sorted(grouped_indices.keys()):
        idx_list = grouped_indices[shape]
        target = torch.stack(
            [target_blocks[i] for i in idx_list], dim=0,
        ).contiguous()
        baseline = None
        if baseline_blocks is not None:
            baseline = torch.stack(
                [baseline_blocks[i] for i in idx_list], dim=0,
            ).contiguous()
        groups.append(
            PackedBlockGroup(
                shape=shape, indices=tuple(idx_list),
                target=target, baseline=baseline,
            )
        )
        n_elements += int(target.numel())
    return PackedBlockTarget(groups=groups, n_blocks=len(target_blocks), n_elements=n_elements)


def packed_prediction_hamiltonian_loss(
    pred: PackedBlockPrediction,
    target: PackedBlockTarget,
    *,
    normalization: str = "none",
    eps: float = 1.0e-8,
    complex_loss: str = "packed",
    loss_fn: str = "mse",
) -> torch.Tensor:
    """Aggregate per-block Hamiltonian loss with optional normalization.

    ``loss_fn``:
        - ``'mse'`` (default): mean of ``|diff|^2`` — classic squared loss.
          Gradient is proportional to the residual magnitude, so large
          matrix elements (e.g. ~15 eV diagonals) dominate.
        - ``'mae'``: mean of ``|diff|`` — every element contributes a
          constant-magnitude gradient. Small off-diagonals (~meV) get the
          same signal as the diagonal block, which is the right
          optimization target when the eval metric is MAE in meV.

    ``normalization`` modes:
        - ``'none'``: plain mean over all packed block elements.
        - ``'target-rms'``: globally ``Σ|diff|^p / Σ|target|^p`` —
          dimensionless, equals ~1.0 at random init. Still magnitude-
          dominated (a big block contributes more to both num and den).
        - ``'residual-rms'``: same as target-rms but uses ``target -
          baseline`` (e.g. linear regression baseline) in the denominator.
        - ``'per-shape-target-rms'``: **average across shape groups of
          per-shape ratios** ``mean_g (|diff|^p_g / |target|^p_g)``. Each
          shape contributes equally regardless of element count, so
          small-magnitude blocks (e.g. ~meV long-range couplings) get the
          same training signal as the large diagonals. Directly attacks
          the dominance of the O(eV) diagonals in the plain MSE /
          target-rms losses. Drops the implicit
          element-count weight that DeepH-E3-style summed losses have.
    """
    if loss_fn not in {"mse", "mae"}:
        raise ValueError(f"loss_fn must be 'mse' or 'mae', got {loss_fn!r}")
    if normalization == "residual-rms" and any(
        group.baseline is None for group in target.groups
    ):
        raise ValueError(
            "normalization='residual-rms' requires a baseline for every target block"
        )
    power = 2 if loss_fn == "mse" else 1
    if pred.n_blocks != target.n_blocks:
        raise ValueError(f"Packed target has {target.n_blocks} blocks but prediction has {pred.n_blocks}")
    pred_by_indices = {group.indices: group for group in pred.groups}
    value_sum = None
    scale_sum = None
    n_values = 0
    per_shape_ratio_sum = None
    n_shape_groups = 0
    for target_group in target.groups:
        pred_group = pred_by_indices.get(target_group.indices)
        if pred_group is None:
            raise ValueError(f"Missing prediction group for target indices {target_group.indices[:3]}...")
        pred_values = pred_group.values
        target_values = target_group.target_to(device=pred_values.device, dtype=pred_values.dtype)
        diff = pred_values - target_values
        group_value = _abs_pow_sum(diff, power=power, complex_loss=complex_loss)
        value_sum = group_value if value_sum is None else value_sum + group_value
        n_values += int(diff.numel())
        if normalization == "target-rms":
            group_scale = _abs_pow_sum(target_values, power=power, complex_loss=complex_loss)
            scale_sum = group_scale if scale_sum is None else scale_sum + group_scale
        elif normalization == "residual-rms":
            baseline_values = target_group.baseline_to(device=pred_values.device, dtype=pred_values.dtype)
            assert baseline_values is not None
            group_scale = _abs_pow_sum(
                target_values - baseline_values,
                power=power, complex_loss=complex_loss,
            )
            scale_sum = group_scale if scale_sum is None else scale_sum + group_scale
        elif normalization == "per-shape-target-rms":
            # Per-shape ratio: ``Σ|diff|^p / Σ|target|^p`` within the
            # group. Each shape group contributes one ratio to the mean,
            # regardless of how many elements it contains.
            group_scale = _abs_pow_sum(target_values, power=power, complex_loss=complex_loss)
            group_ratio = group_value / group_scale.clamp_min(float(eps))
            per_shape_ratio_sum = (
                group_ratio if per_shape_ratio_sum is None
                else per_shape_ratio_sum + group_ratio
            )
            n_shape_groups += 1
        elif normalization != "none":
            raise ValueError(
                "normalization must be 'none', 'target-rms', 'residual-rms', "
                f"or 'per-shape-target-rms', got {normalization!r}"
            )
    if value_sum is None or n_values == 0:
        raise ValueError("packed_prediction_hamiltonian_loss received no block elements")
    if normalization == "none":
        return value_sum / float(n_values)
    if normalization == "per-shape-target-rms":
        assert per_shape_ratio_sum is not None and n_shape_groups > 0
        return per_shape_ratio_sum / float(n_shape_groups)
    assert scale_sum is not None
    # Normalised loss = mean(|diff|^p) / mean(|target|^p). The simple
    # form ``value_sum / scale_sum`` is equivalent and avoids any sqrt /
    # squaring that would otherwise be power-dependent.
    return value_sum / scale_sum.clamp_min(float(eps))


def target_from_sample(sample: Dict[str, Any], target: str) -> torch.Tensor:
    key = target_key_name(str(target))
    if key not in sample:
        raise KeyError(f"Sample does not contain target {target!r} / key {key!r}")
    return sample[key]


def hamiltonian_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    normalization: str = "none",
    baseline: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    eps: float = 1.0e-8,
) -> torch.Tensor:
    target = target.to(device=pred.device, dtype=pred.dtype)
    diff = pred - target
    if mask is not None:
        mask = mask.to(device=pred.device, dtype=torch.bool)
        while mask.ndim < diff.ndim:
            mask = mask.unsqueeze(0)
    if normalization == "none":
        values = _complex_abs2(diff)
        return values.masked_select(mask).mean() if mask is not None else values.mean()
    if normalization == "target-rms":
        scale_src = target
    elif normalization == "residual-rms":
        if baseline is None:
            raise ValueError(
                "normalization='residual-rms' requires a baseline tensor"
            )
        scale_src = target - baseline.to(device=pred.device, dtype=pred.dtype)
    else:
        raise ValueError(
            "normalization must be 'none', 'target-rms', or 'residual-rms', "
            f"got {normalization!r}"
        )
    scale_values = _complex_abs2(scale_src)
    if mask is None:
        scale = scale_values.mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(float(eps))
        return _complex_abs2(diff / scale).mean()
    scale_mask = mask.to(device=scale_values.device, dtype=torch.bool)
    denom = scale_mask.sum(dim=(-2, -1), keepdim=True).clamp_min(1)
    scale = (
        scale_values.masked_fill(~scale_mask, 0.0).sum(dim=(-2, -1), keepdim=True) / denom
    ).sqrt().clamp_min(float(eps))
    values = _complex_abs2(diff / scale)
    return values.masked_select(scale_mask).mean()


def hermitian_error(h: torch.Tensor) -> torch.Tensor:
    return (h - h.conj().transpose(-1, -2)).abs().max()


def resolve_baseline_kind(target_kind: str, baseline_kind: str | None = "auto") -> str | None:
    if baseline_kind is None or str(baseline_kind).lower() in {"none", "null", "false", "0"}:
        return None
    if str(baseline_kind).lower() != "auto":
        return str(baseline_kind)
    if str(target_kind) in {"fock", "x2c_fock"}:
        return "hcore"
    return None


def baseline_from_sample(
    sample: Dict[str, Any],
    target_kind: str,
    baseline_kind: str | None = "auto",
    *,
    strict: bool = True,
) -> torch.Tensor | None:
    resolved = resolve_baseline_kind(target_kind, baseline_kind)
    if resolved is None:
        return None
    try:
        return target_from_sample(sample, resolved)
    except KeyError:
        if strict:
            raise
        return None


def resolve_shift_mode(target_kind: str, shift_mode: str | None = "auto") -> str:
    if shift_mode is None or str(shift_mode).lower() in {"none", "null", "false", "0"}:
        return "none"
    if str(shift_mode).lower() != "auto":
        mode = str(shift_mode).lower()
        if mode not in {"learned", "none"}:
            raise ValueError(f"shift_mode must be auto, learned, or none; got {shift_mode!r}")
        return mode
    return "learned" if str(target_kind) in {"fock", "x2c_fock"} else "none"


def assemble_hermitian_blocks(
    n: int,
    block_values: List[tuple[Dict[str, Any], torch.Tensor]],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    h = torch.zeros(n, n, device=device, dtype=dtype)
    for pair, block in block_values:
        rows = torch.tensor(pair["row_indices"], device=device, dtype=torch.long)
        cols = torch.tensor(pair["col_indices"], device=device, dtype=torch.long)
        if bool(pair.get("is_diagonal", False)):
            block = 0.5 * (block + block.conj().T)
            h[rows[:, None], cols[None, :]] = block
        else:
            h[rows[:, None], cols[None, :]] = block
            h[cols[:, None], rows[None, :]] = block.conj().T
    return 0.5 * (h + h.conj().T)


def assemble_periodic_k_matrix(
    n: int,
    block_values: List[tuple[Dict[str, Any], torch.Tensor]],
    k_frac: torch.Tensor | List[float] | Tuple[float, float, float],
    *,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    hermitize: bool = True,
) -> torch.Tensor:
    return assemble_k_matrix(
        n,
        block_values,
        k_frac,
        device=device,
        dtype=dtype,
        hermitize=hermitize,
    )


def extract_pair_block(matrix: torch.Tensor, pair: Dict[str, Any]) -> torch.Tensor:
    rows = torch.tensor(pair["row_indices"], device=matrix.device, dtype=torch.long)
    cols = torch.tensor(pair["col_indices"], device=matrix.device, dtype=torch.long)
    return matrix[rows[:, None], cols[None, :]]


def block_hamiltonian_loss(
    block_values: List[tuple[Dict[str, Any], torch.Tensor]],
    target: torch.Tensor | List[torch.Tensor],
    *,
    normalization: str = "none",
    baseline: torch.Tensor | List[torch.Tensor] | None = None,
    eps: float = 1.0e-8,
) -> torch.Tensor:
    """Matrix loss over predicted shell-pair blocks without dense assembly."""
    if not block_values:
        raise ValueError("block_hamiltonian_loss received no block_values")
    if normalization == "residual-rms" and baseline is None:
        raise ValueError(
            "normalization='residual-rms' requires a baseline for every target block"
        )
    device = block_values[0][1].device
    dtype = block_values[0][1].dtype
    real_dtype = block_values[0][1].real.dtype
    target_dense = None
    target_list = None
    if isinstance(target, list):
        target_list = [block.to(device=device, dtype=dtype) for block in target]
    else:
        target_dense = target.to(device=device, dtype=dtype)
    baseline_dense = None
    baseline_list = None
    if isinstance(baseline, list):
        baseline_list = [block.to(device=device, dtype=dtype) for block in baseline]
    elif baseline is not None:
        baseline_dense = baseline.to(device=device, dtype=dtype)
    groups: Dict[Tuple[int, int], List[tuple[int, Dict[str, Any], torch.Tensor]]] = defaultdict(list)
    for block_idx, (pair, pred_block) in enumerate(block_values):
        groups[tuple(pred_block.shape)].append((block_idx, pair, pred_block))

    value_sum = torch.zeros((), device=device, dtype=real_dtype)
    scale_sum = torch.zeros((), device=device, dtype=real_dtype)
    n_values = 0
    for _shape, entries in groups.items():
        pred_group = torch.stack([pred_block for _idx, _pair, pred_block in entries], dim=0)
        target_group = []
        baseline_group = []
        for block_idx, pair, pred_block in entries:
            target_block = (
                target_list[block_idx]
                if target_list is not None
                else extract_pair_block(target_dense, pair).to(dtype=pred_block.dtype)
            )
            target_group.append(target_block)
            if normalization == "residual-rms":
                if baseline_list is not None:
                    baseline_group.append(baseline_list[block_idx])
                elif baseline_dense is not None:
                    baseline_group.append(extract_pair_block(baseline_dense, pair).to(dtype=pred_block.dtype))
                else:
                    baseline_group.append(None)
        target_group_t = torch.stack(target_group, dim=0).to(device=device, dtype=dtype)
        diff = pred_group - target_group_t
        value_sum = value_sum + _complex_abs2(diff).sum()
        n_values += int(diff.numel())
        if normalization == "target-rms":
            scale_sum = scale_sum + _complex_abs2(target_group_t).sum()
        elif normalization == "residual-rms":
            baseline_group_t = torch.stack(
                [item for item in baseline_group if item is not None],
                dim=0,
            ).to(device=device, dtype=dtype)
            scale_sum = scale_sum + _complex_abs2(
                target_group_t - baseline_group_t
            ).sum()
        elif normalization != "none":
            raise ValueError(
                "normalization must be 'none', 'target-rms', or 'residual-rms', "
                f"got {normalization!r}"
            )
    if n_values == 0:
        raise ValueError("block_hamiltonian_loss received no block elements")
    if normalization == "none":
        return value_sum / float(n_values)
    scale = (scale_sum / float(n_values)).sqrt().clamp_min(float(eps))
    return value_sum / float(n_values) / scale.square()


def packed_block_hamiltonian_loss(
    block_values: List[tuple[Dict[str, Any], torch.Tensor]],
    target: PackedBlockTarget,
    *,
    normalization: str = "none",
    eps: float = 1.0e-8,
    complex_loss: str = "packed",
    loss_fn: str = "mse",
) -> torch.Tensor:
    """Matrix loss over block predictions using prepacked target blocks.

    See :func:`packed_prediction_hamiltonian_loss` for ``loss_fn``
    semantics — ``'mse'`` (default) and ``'mae'`` produce squared and
    absolute losses respectively, with the normalisation generalising
    to ``mean(|diff|^p) / mean(|target|^p)``.
    """
    if loss_fn not in {"mse", "mae"}:
        raise ValueError(f"loss_fn must be 'mse' or 'mae', got {loss_fn!r}")
    power = 2 if loss_fn == "mse" else 1
    if not block_values:
        raise ValueError("packed_block_hamiltonian_loss received no block_values")
    if normalization == "residual-rms" and any(
        group.baseline is None for group in target.groups
    ):
        raise ValueError(
            "normalization='residual-rms' requires a baseline for every target block"
        )
    if len(block_values) != target.n_blocks:
        raise ValueError(f"Packed target has {target.n_blocks} blocks but predictions have {len(block_values)}")
    device = block_values[0][1].device
    dtype = block_values[0][1].dtype
    real_dtype = block_values[0][1].real.dtype
    value_sum = torch.zeros((), device=device, dtype=real_dtype)
    scale_sum = torch.zeros((), device=device, dtype=real_dtype)
    n_values = 0
    for group in target.groups:
        pred_group = torch.stack([block_values[idx][1] for idx in group.indices], dim=0)
        target_group = group.target_to(device=device, dtype=dtype)
        diff = pred_group - target_group
        value_sum = value_sum + _abs_pow_sum(diff, power=power, complex_loss=complex_loss)
        n_values += int(diff.numel())
        if normalization == "target-rms":
            scale_sum = scale_sum + _abs_pow_sum(
                target_group, power=power, complex_loss=complex_loss,
            )
        elif normalization == "residual-rms":
            baseline_group = group.baseline_to(device=device, dtype=dtype)
            assert baseline_group is not None
            scale_sum = scale_sum + _abs_pow_sum(
                target_group - baseline_group,
                power=power, complex_loss=complex_loss,
            )
        elif normalization != "none":
            raise ValueError(
                "normalization must be 'none', 'target-rms', or 'residual-rms', "
                f"got {normalization!r}"
            )
    if n_values == 0:
        raise ValueError("packed_block_hamiltonian_loss received no block elements")
    if normalization == "none":
        return value_sum / float(n_values)
    return value_sum / scale_sum.clamp_min(float(eps))
