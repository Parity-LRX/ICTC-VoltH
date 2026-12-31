from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import torch

from .periodic import (
    ZERO_SHIFT,
    cell_matrix,
    default_cell_shifts,
    is_periodic_sample,
    is_zero_shift,
    normalize_cell_shift,
    pair_key,
)


TARGET_KEY_ALIASES = {
    "hcore": "x2c_hcore",
    "x2c_hcore": "x2c_hcore",
    "fock": "x2c_fock",
    "x2c_fock": "x2c_fock",
    "hamiltonian": "hamiltonian",
}


def target_key_name(target: str) -> str:
    return TARGET_KEY_ALIASES.get(str(target), str(target))


def build_block_pairs(
    basis_blocks: List[Dict[str, Any]],
    *,
    pos: torch.Tensor | None = None,
    cell: torch.Tensor | None = None,
    periodic: bool = False,
    cell_shifts: Iterable[Sequence[int]] | None = None,
    block_cutoff: float | None = None,
) -> List[Dict[str, Any]]:
    """Return upper-triangular block-pair metadata for Hermitian assembly.

    Atom-pair distances for every cell shift are computed in a single
    batched ``torch`` op on CPU rather than one
    ``displacement.norm().item()`` per ``(i, j, shift)`` triple.
    That removes O(n_blocks**2 * n_shifts) host-device syncs that were
    making setup take minutes on large structures.
    """
    if not basis_blocks:
        return []

    shifts = [
        normalize_cell_shift(s)
        for s in (cell_shifts if cell_shifts is not None else [ZERO_SHIFT])
    ]
    if not periodic:
        shifts = [ZERO_SHIFT]

    # Per-block metadata cached as plain Python; basis_blocks count is small
    # (typically <100) so the up-front extraction is cheap.
    n = len(basis_blocks)
    row_idx_list: List[List[int]] = [
        list(map(int, b.get("spin_orbital_indices", []))) for b in basis_blocks
    ]
    has_idx: List[bool] = [bool(idxs) for idxs in row_idx_list]
    atom_idx_list: List[int] = [int(b.get("atom_index", -1)) for b in basis_blocks]
    l_list: List[int] = [int(b.get("l", 0)) for b in basis_blocks]
    parity_list: List[int] = [int(b.get("parity", 1)) for b in basis_blocks]

    # Pre-compute pairwise displacements for ALL shifts in one batched op,
    # entirely on CPU so the inner Python loop does no GPU↔CPU work.
    pos_cpu: torch.Tensor | None = None
    cell_cpu: torch.Tensor | None = None
    dist_arr = None  # numpy-like accessor for distances
    disp_t: torch.Tensor | None = None  # shape (n_atoms, n_atoms, K, 3)
    if pos is not None:
        pos_cpu = pos.detach().cpu() if isinstance(pos, torch.Tensor) else torch.as_tensor(pos)
        if pos_cpu.ndim == 1:
            pos_cpu = pos_cpu.reshape(-1, 3)
        n_atoms = pos_cpu.shape[0]
        if periodic and cell is not None:
            cell_cpu = cell.detach().cpu() if isinstance(cell, torch.Tensor) else torch.as_tensor(cell)
            if cell_cpu.shape != (3, 3):
                cell_cpu = cell_cpu.reshape(3, 3)
            shift_t = torch.tensor(
                [list(s) for s in shifts], dtype=pos_cpu.dtype,
            )  # (K, 3)
            shift_cart = shift_t @ cell_cpu  # (K, 3)
        else:
            shift_cart = torch.zeros(len(shifts), 3, dtype=pos_cpu.dtype)
        # diff[a, b, k] = pos[b] + shift_cart[k] - pos[a]
        disp_t = (
            pos_cpu.unsqueeze(0).unsqueeze(2)  # (1, n_atoms, 1, 3) → col side
            + shift_cart.unsqueeze(0).unsqueeze(0)  # (1, 1, K, 3)
            - pos_cpu.unsqueeze(1).unsqueeze(2)  # (n_atoms, 1, 1, 3) → row side
        )  # (n_atoms, n_atoms, K, 3)
        dist_arr = disp_t.norm(dim=-1).numpy()  # (n_atoms, n_atoms, K) — CPU array

    pairs: List[Dict[str, Any]] = []
    for i in range(n):
        if not has_idx[i]:
            continue
        row_atom = atom_idx_list[i]
        row_l = l_list[i]
        row_parity = parity_list[i]
        row_idx = row_idx_list[i]
        for j in range(n):
            if not periodic and j < i:
                continue
            if not has_idx[j]:
                continue
            col_atom = atom_idx_list[j]
            col_l = l_list[j]
            col_parity = parity_list[j]
            col_idx = row_idx_list[j]
            for k_shift, shift in enumerate(shifts):
                if not periodic and shift != ZERO_SHIFT:
                    continue
                if periodic:
                    rev_key = (j, i, tuple(-x for x in shift))
                    fwd_key = (i, j, shift)
                    if fwd_key > rev_key:
                        continue
                if dist_arr is not None:
                    distance = float(dist_arr[row_atom, col_atom, k_shift])
                else:
                    distance = None
                is_diagonal = bool(i == j and (not periodic or is_zero_shift(shift)))
                if block_cutoff is not None and distance is not None:
                    if (not is_diagonal) and distance > float(block_cutoff):
                        continue
                pair = {
                    "row_block": i,
                    "col_block": j,
                    "row_atom": row_atom,
                    "col_atom": col_atom,
                    "row_indices": row_idx,
                    "col_indices": col_idx,
                    "row_l": row_l,
                    "col_l": col_l,
                    "parity": row_parity * col_parity,
                    "distance": distance,
                    "is_diagonal": is_diagonal,
                }
                if periodic:
                    pair["cell_shift"] = list(shift)
                    if disp_t is not None:
                        pair["displacement"] = disp_t[row_atom, col_atom, k_shift].clone()
                pairs.append(pair)
    return pairs


def select_block_pairs(
    sample: Dict[str, Any],
    *,
    block_cutoff: float | None = None,
) -> "BlockPairsFlat | List[Dict[str, Any]]":
    """Return the block-pair set for ``sample``, filtered by ``block_cutoff``.

    Returns a :class:`BlockPairsFlat` when the sample's canonical pairs live in
    flat form (post-load datasets), otherwise the legacy ``List[Dict]`` form.
    Both support ``len()`` / iteration / indexing, so callers that read pair
    fields keep working unchanged; the flat path avoids materializing 10⁷-scale
    dict-lists in RAM.
    """
    legacy_full = sample.get("block_pairs")
    flat_full = sample.get("block_pairs_flat")
    if block_cutoff is None:
        if isinstance(flat_full, BlockPairsFlat):
            # ``flat_full`` is the canonical pair order of the sample, so its
            # target alignment is identity.  Cutoff-filtered subsets already
            # install this side channel in ``_filter_flat_by_cutoff``; doing
            # the same for the unfiltered table is required by full-support
            # training, where legacy ``sample["block_pairs"]`` has been
            # intentionally dropped to avoid millions of Python dicts.
            if flat_full.source_block_pair_index is None:
                n_full = len(flat_full)
                flat_full.set_source_indices(
                    torch.arange(n_full, dtype=torch.long),
                    torch.full(
                        (n_full,),
                        _BLOCK_PAIR_OP_DIRECT,
                        dtype=torch.int8,
                    ),
                )
            return flat_full
        if legacy_full:
            return legacy_full

    # Fast path for flat-format samples: filter canonical BlockPairsFlat by
    # cutoff distance instead of rebuilding from basis_blocks.  This guarantees
    # the cutoff-subset is a strict sub-set of the importer's h5-based canonical
    # set, so every pair maps back via source_block_pair_index — no orphan pairs
    # that would cause ``target_blocks are not aligned`` errors.
    if isinstance(flat_full, BlockPairsFlat) and block_cutoff is not None:
        cache_key_flat = (float(block_cutoff), id(flat_full))
        cache = sample.get("_selected_block_pairs_cache")
        if cache is None:
            cache = {}
            sample["_selected_block_pairs_cache"] = cache
        cached = cache.get(cache_key_flat)
        if cached is not None:
            return cached
        pairs_filtered = _filter_flat_by_cutoff(flat_full, float(block_cutoff))
        cache[cache_key_flat] = pairs_filtered
        return pairs_filtered

    # The legacy dict-list path must obey the same invariant as the flat path:
    # a local prediction view is a strict subset of the sample's canonical
    # Aij table. Rebuilding pairs from basis blocks can change orientation or
    # introduce/remove periodic images, making the selected targets depend on
    # serialization format. Only fall back to geometric construction when the
    # legacy table genuinely lacks distance metadata.
    if (
        isinstance(legacy_full, list)
        and legacy_full
        and block_cutoff is not None
        and all(pair.get("distance") is not None for pair in legacy_full)
    ):
        cache_key_legacy = (
            "canonical-aij-subset",
            float(block_cutoff),
            id(legacy_full),
        )
        cache = sample.get("_selected_block_pairs_cache")
        if cache is None:
            cache = {}
            sample["_selected_block_pairs_cache"] = cache
        cached = cache.get(cache_key_legacy)
        if cached is not None:
            return cached
        selected: List[Dict[str, Any]] = []
        for source_index, pair in enumerate(legacy_full):
            if not (
                bool(pair.get("is_diagonal", False))
                or float(pair["distance"]) <= float(block_cutoff)
            ):
                continue
            item = dict(pair)
            item["_sample_block_pair_index"] = int(source_index)
            item["_sample_block_pair_op"] = "direct"
            selected.append(item)
        cache[cache_key_legacy] = selected
        return selected

    pos = sample.get("pos")
    periodic = is_periodic_sample(sample)
    cell = cell_matrix(sample) if periodic else None
    cell_shifts = default_cell_shifts(sample) if periodic else None
    cache_key = (
        None if block_cutoff is None else float(block_cutoff),
        periodic,
        _tensor_identity(pos),
        _tensor_identity(cell),
        tuple(normalize_cell_shift(s) for s in cell_shifts) if cell_shifts is not None else None,
        id(sample.get("basis_blocks")),
    )
    cache = sample.get("_selected_block_pairs_cache")
    if cache is None:
        cache = {}
        sample["_selected_block_pairs_cache"] = cache
    cached = cache.get(cache_key)
    if cached is not None:
        return cached
    pairs_dict = build_block_pairs(
        sample.get("basis_blocks", []),
        pos=pos,
        cell=cell,
        periodic=periodic,
        cell_shifts=cell_shifts,
        block_cutoff=block_cutoff,
    )
    # Drop the freshly-built dict-list as soon as the flat copy exists so
    # the cache stores tensors (a few MB) rather than millions of dicts.
    pairs_flat = BlockPairsFlat.from_dict_list(pairs_dict, periodic=periodic)
    pairs_dict_for_indexing = pairs_dict  # keep ephemeral ref for pair_key iteration
    _attach_source_block_pair_indices(sample, pairs_flat, pairs_dict=pairs_dict_for_indexing)
    del pairs_dict_for_indexing
    del pairs_dict
    cache[cache_key] = pairs_flat
    return pairs_flat


def _filter_flat_by_cutoff(flat: "BlockPairsFlat", block_cutoff: float) -> "BlockPairsFlat":
    """Return a BlockPairsFlat containing only pairs within ``block_cutoff``.

    Diagonal pairs (is_diagonal=True) are always kept.  Source indices are
    set to the original indices so target_blocks alignment is always correct.
    """
    n = len(flat)
    if n == 0:
        return flat
    keep = flat.is_diagonal | (flat.distance <= block_cutoff)
    # Also keep pairs with sentinel distance=-1 (no position data available).
    if (flat.distance < 0).any():
        keep = keep | (flat.distance < 0)
    indices = keep.nonzero(as_tuple=True)[0]
    if len(indices) == n:
        # All pairs pass — set source indices to identity and return a copy.
        result = BlockPairsFlat(
            row_block=flat.row_block,
            col_block=flat.col_block,
            row_atom=flat.row_atom,
            col_atom=flat.col_atom,
            row_l=flat.row_l,
            col_l=flat.col_l,
            parity=flat.parity,
            is_diagonal=flat.is_diagonal,
            distance=flat.distance,
            cell_shift=flat.cell_shift,
            displacement=flat.displacement,
            row_indices_values=flat.row_indices_values,
            row_indices_offsets=flat.row_indices_offsets,
            col_indices_values=flat.col_indices_values,
            col_indices_offsets=flat.col_indices_offsets,
            periodic=flat.periodic,
        )
        identity = torch.arange(n, dtype=torch.long)
        op = torch.full((n,), _BLOCK_PAIR_OP_DIRECT, dtype=torch.int8)
        result.set_source_indices(identity, op)
        return result
    m = len(indices)
    # Build new CSR offsets for the filtered subset.
    r_lens = (flat.row_indices_offsets[1:] - flat.row_indices_offsets[:-1])[indices]
    c_lens = (flat.col_indices_offsets[1:] - flat.col_indices_offsets[:-1])[indices]
    r_offsets_new = torch.zeros(m + 1, dtype=torch.long)
    c_offsets_new = torch.zeros(m + 1, dtype=torch.long)
    torch.cumsum(r_lens, dim=0, out=r_offsets_new[1:])
    torch.cumsum(c_lens, dim=0, out=c_offsets_new[1:])
    # Vectorised CSR gather: bucketize flat-value positions back to pair index,
    # then mask by keep — no Python loops over the pairs.
    r_offsets = flat.row_indices_offsets
    c_offsets = flat.col_indices_offsets
    if r_offsets[-1] > 0:
        r_positions = torch.arange(int(r_offsets[-1]), dtype=torch.long)
        r_pair_ids = torch.bucketize(
            r_positions, r_offsets[1:].contiguous(), right=True,
        )
        r_vals_new = flat.row_indices_values[keep[r_pair_ids]]
    else:
        r_vals_new = flat.row_indices_values.new_empty(0)
    if c_offsets[-1] > 0:
        c_positions = torch.arange(int(c_offsets[-1]), dtype=torch.long)
        c_pair_ids = torch.bucketize(
            c_positions, c_offsets[1:].contiguous(), right=True,
        )
        c_vals_new = flat.col_indices_values[keep[c_pair_ids]]
    else:
        c_vals_new = flat.col_indices_values.new_empty(0)
    result = BlockPairsFlat(
        row_block=flat.row_block[indices],
        col_block=flat.col_block[indices],
        row_atom=flat.row_atom[indices],
        col_atom=flat.col_atom[indices],
        row_l=flat.row_l[indices],
        col_l=flat.col_l[indices],
        parity=flat.parity[indices],
        is_diagonal=flat.is_diagonal[indices],
        distance=flat.distance[indices],
        cell_shift=flat.cell_shift[indices],
        displacement=flat.displacement[indices],
        row_indices_values=r_vals_new,
        row_indices_offsets=r_offsets_new,
        col_indices_values=c_vals_new,
        col_indices_offsets=c_offsets_new,
        periodic=flat.periodic,
    )
    src_idx = indices.to(dtype=torch.long)
    op = torch.full((m,), _BLOCK_PAIR_OP_DIRECT, dtype=torch.int8)
    result.set_source_indices(src_idx, op)
    return result


def _attach_source_block_pair_indices(
    sample: Dict[str, Any],
    target: "BlockPairsFlat | List[Dict[str, Any]]",
    *,
    pairs_dict: List[Dict[str, Any]] | None = None,
) -> None:
    """Map every pair in ``target`` back to its index in the canonical full set.

    Reads the canonical set from ``sample['block_pairs_flat']`` when present,
    otherwise from ``sample['block_pairs']``. Writes the mapping into either:
      - ``target.source_block_pair_index`` / ``source_block_pair_op`` when
        ``target`` is a :class:`BlockPairsFlat` (side-channel tensors,
        ``-1`` / ``_BLOCK_PAIR_OP_NONE`` for unmapped entries), or
      - the individual dicts via ``_sample_block_pair_index`` / ``_op`` keys
        when ``target`` is a dict-list (legacy mutation behavior).

    ``pairs_dict`` is an optional ephemeral dict-list mirror of ``target``
    when ``target`` is a :class:`BlockPairsFlat`; pair_key iteration uses it
    to avoid double-converting CSR offsets back to tuples for every pair.
    """
    if not sample.get("target_blocks"):
        return
    flat_full = sample.get("block_pairs_flat")
    if isinstance(flat_full, BlockPairsFlat):
        direct, reverse = _direct_reverse_maps_from_flat(flat_full)
    else:
        source_pairs = sample.get("block_pairs")
        if not source_pairs:
            return
        direct = {}
        reverse = {}
        for idx, source in enumerate(source_pairs):
            direct[pair_key(source)] = int(idx)
            row, col, shift = pair_key(source)
            reverse[(col, row, tuple(-x for x in shift))] = int(idx)

    if isinstance(target, BlockPairsFlat):
        n = len(target)
        index = torch.full((n,), -1, dtype=torch.long)
        op = torch.full((n,), _BLOCK_PAIR_OP_NONE, dtype=torch.int8)
        if pairs_dict is not None:
            for i, pair in enumerate(pairs_dict):
                key = pair_key(pair)
                if key in direct:
                    index[i] = direct[key]
                    op[i] = _BLOCK_PAIR_OP_DIRECT
                elif key in reverse:
                    index[i] = reverse[key]
                    op[i] = _BLOCK_PAIR_OP_REVERSE
        else:
            rb = target.row_block.tolist()
            cb = target.col_block.tolist()
            cs = target.cell_shift.tolist() if target.periodic else [[0, 0, 0]] * n
            for i in range(n):
                shift = (int(cs[i][0]), int(cs[i][1]), int(cs[i][2]))
                key = (int(rb[i]), int(cb[i]), shift)
                if key in direct:
                    index[i] = direct[key]
                    op[i] = _BLOCK_PAIR_OP_DIRECT
                elif key in reverse:
                    index[i] = reverse[key]
                    op[i] = _BLOCK_PAIR_OP_REVERSE
        target.set_source_indices(index, op)
        return

    for pair in target:
        key = pair_key(pair)
        if key in direct:
            pair["_sample_block_pair_index"] = direct[key]
            pair["_sample_block_pair_op"] = "direct"
        elif key in reverse:
            pair["_sample_block_pair_index"] = reverse[key]
            pair["_sample_block_pair_op"] = "reverse"


def _direct_reverse_maps_from_flat(flat: "BlockPairsFlat") -> tuple[Dict[tuple, int], Dict[tuple, int]]:
    rb = flat.row_block.tolist()
    cb = flat.col_block.tolist()
    if flat.periodic:
        cs = flat.cell_shift.tolist()
    else:
        cs = [[0, 0, 0]] * len(flat)
    direct: Dict[tuple, int] = {}
    reverse: Dict[tuple, int] = {}
    for i in range(len(flat)):
        shift = (int(cs[i][0]), int(cs[i][1]), int(cs[i][2]))
        direct[(int(rb[i]), int(cb[i]), shift)] = i
        reverse[(int(cb[i]), int(rb[i]), tuple(-x for x in shift))] = i
    return direct, reverse


def _tensor_identity(value: Any) -> tuple[Any, ...]:
    if isinstance(value, torch.Tensor):
        data_ptr = value.data_ptr() if value.device.type != "meta" else None
        return (
            "tensor",
            str(value.device),
            str(value.dtype),
            tuple(value.shape),
            int(data_ptr) if data_ptr is not None else None,
            int(value._version),
        )
    return ("object", id(value))


def matrix_blocks_from_pairs(matrix: torch.Tensor, block_pairs: List[Dict[str, Any]]) -> List[torch.Tensor]:
    blocks: List[torch.Tensor] = []
    for pair in block_pairs:
        rows = torch.tensor(pair["row_indices"], dtype=torch.long)
        cols = torch.tensor(pair["col_indices"], dtype=torch.long)
        blocks.append(matrix[rows[:, None], cols[None, :]].contiguous())
    return blocks


def attach_block_targets(
    sample: Dict[str, Any],
    *,
    target_keys: Iterable[str] | None = None,
    block_cutoff: float | None = None,
    drop_dense: bool = False,
) -> Dict[str, Any]:
    """Attach block-sparse target matrices aligned with `sample["block_pairs"]`.

    `target_blocks[key][i]` corresponds to `sample["block_pairs"][i]`.
    """
    shape_source = None
    for key in ("H", "hamiltonian", "x2c_fock", "x2c_hcore", "S", "overlap"):
        value = sample.get(key)
        if isinstance(value, torch.Tensor) and value.ndim >= 2:
            shape_source = value
            break
    if shape_source is not None:
        sample["hamiltonian_shape"] = tuple(shape_source.shape[-2:])
    block_pairs = select_block_pairs(sample, block_cutoff=block_cutoff)
    sample["block_pairs"] = block_pairs
    sample["block_cutoff"] = block_cutoff
    if target_keys is None:
        target_keys = ["x2c_hcore", "x2c_fock", "hamiltonian", "H"]
    seen: set[str] = set()
    target_blocks = sample.setdefault("target_blocks", {})
    for key in target_keys:
        actual = target_key_name(key)
        if actual in seen:
            continue
        seen.add(actual)
        if actual in sample and isinstance(sample[actual], torch.Tensor):
            target_blocks[actual] = matrix_blocks_from_pairs(sample[actual], block_pairs)
    if "S" in sample and isinstance(sample["S"], torch.Tensor):
        sample["overlap_blocks"] = matrix_blocks_from_pairs(sample["S"], block_pairs)
    elif "overlap" in sample and isinstance(sample["overlap"], torch.Tensor):
        sample["overlap_blocks"] = matrix_blocks_from_pairs(sample["overlap"], block_pairs)
    if drop_dense:
        for key in ["x2c_hcore", "x2c_fock", "hamiltonian", "H", "S", "overlap"]:
            sample.pop(key, None)
    return sample


def attach_hamgnn_style_schema(sample: Dict[str, Any], *, target_key: str = "x2c_hcore") -> Dict[str, Any]:
    """Attach lightweight HamGNN-style Hamiltonian schema fields in-place."""
    if target_key not in sample:
        raise KeyError(f"sample is missing target_key={target_key!r}")
    h = sample[target_key]
    sample["H"] = h
    sample["S"] = sample.get("overlap", torch.eye(h.shape[-1], dtype=torch.float64))
    sample["hamiltonian"] = sample.get("hamiltonian", h)
    sample["block_pairs"] = build_block_pairs(
        sample.get("basis_blocks", []),
        pos=sample.get("pos"),
        cell=cell_matrix(sample) if is_periodic_sample(sample) else None,
        periodic=is_periodic_sample(sample),
        cell_shifts=default_cell_shifts(sample) if is_periodic_sample(sample) else None,
    )
    sample["hamiltonian_shape"] = tuple(h.shape)
    return sample


@dataclass
class CompiledBlockPairTable:
    """Pre-built block-pair metadata as tensors for fast index-based access.

    Built once per sample via :func:`compile_block_pair_table` then reused
    across training steps so downstream code avoids ``list[dict]`` iteration.
    """

    row_block: torch.LongTensor
    col_block: torch.LongTensor
    row_atom: torch.LongTensor
    col_atom: torch.LongTensor
    cell_shift: torch.LongTensor
    is_diagonal: torch.BoolTensor
    row_l: torch.LongTensor
    col_l: torch.LongTensor
    shape_id: torch.LongTensor
    n_pairs: int
    key_to_index: Dict[Tuple[int, int, Tuple[int, int, int]], int]


def compile_block_pair_table(
    sample: Dict[str, Any],
    block_cutoff: float | None = None,
) -> CompiledBlockPairTable:
    pairs = select_block_pairs(sample, block_cutoff=block_cutoff)
    n = len(pairs)
    if n == 0:
        return CompiledBlockPairTable(
            row_block=torch.empty(0, dtype=torch.long),
            col_block=torch.empty(0, dtype=torch.long),
            row_atom=torch.empty(0, dtype=torch.long),
            col_atom=torch.empty(0, dtype=torch.long),
            cell_shift=torch.empty(0, 3, dtype=torch.long),
            is_diagonal=torch.empty(0, dtype=torch.bool),
            row_l=torch.empty(0, dtype=torch.long),
            col_l=torch.empty(0, dtype=torch.long),
            shape_id=torch.empty(0, dtype=torch.long),
            n_pairs=0,
            key_to_index={},
        )

    if isinstance(pairs, BlockPairsFlat):
        # Fast path: read tensors directly from SoA storage — no dict iteration.
        row_block = pairs.row_block
        col_block = pairs.col_block
        row_atom = pairs.row_atom
        col_atom = pairs.col_atom
        cell_shift = pairs.cell_shift
        is_diag = pairs.is_diagonal
        row_l = pairs.row_l
        col_l = pairs.col_l
    else:
        row_block = torch.tensor([int(p["row_block"]) for p in pairs], dtype=torch.long)
        col_block = torch.tensor([int(p["col_block"]) for p in pairs], dtype=torch.long)
        row_atom = torch.tensor([int(p["row_atom"]) for p in pairs], dtype=torch.long)
        col_atom = torch.tensor([int(p["col_atom"]) for p in pairs], dtype=torch.long)
        cell_shift = torch.tensor(
            [list(normalize_cell_shift(p.get("cell_shift"))) for p in pairs],
            dtype=torch.long,
        )
        is_diag = torch.tensor([bool(p.get("is_diagonal", False)) for p in pairs], dtype=torch.bool)
        row_l = torch.tensor([int(p.get("row_l", 0)) for p in pairs], dtype=torch.long)
        col_l = torch.tensor([int(p.get("col_l", 0)) for p in pairs], dtype=torch.long)

    # shape_id via torch.unique over the pairs of angular momenta.
    rl_cl = torch.stack([row_l, col_l], dim=1)  # (N, 2)
    _unique_rows, shape_id = torch.unique(rl_cl, dim=0, return_inverse=True)
    shape_id = shape_id.to(dtype=torch.long)

    # ``key_to_index`` is declared on the dataclass but never consumed by
    # any downstream code . Building it with
    # a dict comprehension over all pairs is slow. Return an empty dict so the dataclass schema stays
    # backwards-compatible without paying the construction cost.
    key_to_index: Dict[Tuple[int, int, Tuple[int, int, int]], int] = {}

    return CompiledBlockPairTable(
        row_block=row_block,
        col_block=col_block,
        row_atom=row_atom,
        col_atom=col_atom,
        cell_shift=cell_shift,
        is_diagonal=is_diag,
        row_l=row_l,
        col_l=col_l,
        shape_id=shape_id,
        n_pairs=n,
        key_to_index=key_to_index,
    )


_BLOCK_PAIR_OP_NONE = 0
_BLOCK_PAIR_OP_DIRECT = 1
_BLOCK_PAIR_OP_REVERSE = 2


@dataclass
class BlockPairsFlat:
    """Compact flat-tensor representation of a sample's block_pairs list.

    Stores the same information as ``List[Dict[str, Any]]`` but as
    Structure-of-Arrays so ``torch.save`` writes one tensor blob per field
    instead of millions of small Python dicts. Variable-length
    ``row_indices`` / ``col_indices`` use CSR-style layout
    (``values`` + ``offsets``). Round-trips losslessly via
    :meth:`from_dict_list` / :meth:`as_dict_list`.

    Implements ``__len__`` / ``__getitem__`` / ``__iter__`` so it can stand in
    for ``List[Dict[str, Any]]`` directly — iteration yields one ephemeral
    dict at a time, keeping peak memory O(1) per pair instead of O(N).

    ``source_block_pair_index`` / ``source_block_pair_op`` are an optional
    side-channel for the cutoff-subset → canonical-set mapping previously
    written into individual dicts by :func:`_attach_source_block_pair_indices`.
    Unset entries store ``-1`` (index) / ``_BLOCK_PAIR_OP_NONE`` (op).
    """

    row_block: torch.Tensor
    col_block: torch.Tensor
    row_atom: torch.Tensor
    col_atom: torch.Tensor
    row_l: torch.Tensor
    col_l: torch.Tensor
    parity: torch.Tensor
    is_diagonal: torch.Tensor
    distance: torch.Tensor
    cell_shift: torch.Tensor
    displacement: torch.Tensor
    row_indices_values: torch.Tensor
    row_indices_offsets: torch.Tensor
    col_indices_values: torch.Tensor
    col_indices_offsets: torch.Tensor
    periodic: bool
    source_block_pair_index: torch.Tensor | None = None
    source_block_pair_op: torch.Tensor | None = None

    def __len__(self) -> int:
        return int(self.row_block.shape[0])

    def __iter__(self) -> Iterable[Dict[str, Any]]:
        n = len(self)
        if n == 0:
            return
        # ``tolist()`` once per field is much cheaper than 13 ``.item()`` calls
        # per pair, and lets the generator yield one dict at a time so callers
        # who don't retain references keep peak memory at O(1) instead of O(N).
        row_block = self.row_block.tolist()
        col_block = self.col_block.tolist()
        row_atom = self.row_atom.tolist()
        col_atom = self.col_atom.tolist()
        row_l = self.row_l.tolist()
        col_l = self.col_l.tolist()
        parity = self.parity.tolist()
        is_diag = self.is_diagonal.tolist()
        distance = self.distance.tolist()
        r_off = self.row_indices_offsets.tolist()
        c_off = self.col_indices_offsets.tolist()
        r_vals = self.row_indices_values.tolist()
        c_vals = self.col_indices_values.tolist()
        cs = self.cell_shift.tolist() if self.periodic else None
        disp = self.displacement if self.periodic else None
        src_idx = self.source_block_pair_index.tolist() if self.source_block_pair_index is not None else None
        src_op = self.source_block_pair_op.tolist() if self.source_block_pair_op is not None else None
        for i in range(n):
            d_i: float | None = distance[i]
            if d_i is not None and d_i < 0.0:
                d_i = None
            pair: Dict[str, Any] = {
                "row_block": row_block[i],
                "col_block": col_block[i],
                "row_atom": row_atom[i],
                "col_atom": col_atom[i],
                "row_indices": r_vals[r_off[i] : r_off[i + 1]],
                "col_indices": c_vals[c_off[i] : c_off[i + 1]],
                "row_l": row_l[i],
                "col_l": col_l[i],
                "parity": int(parity[i]),
                "distance": d_i,
                "is_diagonal": bool(is_diag[i]),
            }
            if self.periodic and cs is not None and disp is not None:
                pair["cell_shift"] = list(cs[i])
                pair["displacement"] = disp[i].clone()
            if src_idx is not None and src_idx[i] >= 0:
                pair["_sample_block_pair_index"] = int(src_idx[i])
                if src_op is not None:
                    code = int(src_op[i])
                    if code == _BLOCK_PAIR_OP_DIRECT:
                        pair["_sample_block_pair_op"] = "direct"
                    elif code == _BLOCK_PAIR_OP_REVERSE:
                        pair["_sample_block_pair_op"] = "reverse"
            yield pair

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        n = len(self)
        i = int(idx)
        if i < 0:
            i += n
        if i < 0 or i >= n:
            raise IndexError(f"BlockPairsFlat index {idx} out of range for n_pairs={n}")
        r_off_i = int(self.row_indices_offsets[i].item())
        r_off_n = int(self.row_indices_offsets[i + 1].item())
        c_off_i = int(self.col_indices_offsets[i].item())
        c_off_n = int(self.col_indices_offsets[i + 1].item())
        dist = float(self.distance[i].item())
        pair: Dict[str, Any] = {
            "row_block": int(self.row_block[i].item()),
            "col_block": int(self.col_block[i].item()),
            "row_atom": int(self.row_atom[i].item()),
            "col_atom": int(self.col_atom[i].item()),
            "row_indices": self.row_indices_values[r_off_i:r_off_n].tolist(),
            "col_indices": self.col_indices_values[c_off_i:c_off_n].tolist(),
            "row_l": int(self.row_l[i].item()),
            "col_l": int(self.col_l[i].item()),
            "parity": int(self.parity[i].item()),
            "distance": None if dist < 0.0 else dist,
            "is_diagonal": bool(self.is_diagonal[i].item()),
        }
        if self.periodic:
            pair["cell_shift"] = [int(v) for v in self.cell_shift[i].tolist()]
            pair["displacement"] = self.displacement[i].clone()
        if self.source_block_pair_index is not None:
            src = int(self.source_block_pair_index[i].item())
            if src >= 0:
                pair["_sample_block_pair_index"] = src
                if self.source_block_pair_op is not None:
                    op_code = int(self.source_block_pair_op[i].item())
                    if op_code == _BLOCK_PAIR_OP_DIRECT:
                        pair["_sample_block_pair_op"] = "direct"
                    elif op_code == _BLOCK_PAIR_OP_REVERSE:
                        pair["_sample_block_pair_op"] = "reverse"
        return pair

    @property
    def n_pairs(self) -> int:
        return len(self)

    @classmethod
    def empty(cls, *, periodic: bool = False) -> "BlockPairsFlat":
        z_long = torch.empty(0, dtype=torch.long)
        return cls(
            row_block=z_long,
            col_block=z_long.clone(),
            row_atom=z_long.clone(),
            col_atom=z_long.clone(),
            row_l=z_long.clone(),
            col_l=z_long.clone(),
            parity=torch.empty(0, dtype=torch.int8),
            is_diagonal=torch.empty(0, dtype=torch.bool),
            distance=torch.empty(0, dtype=torch.float64),
            cell_shift=torch.empty(0, 3, dtype=torch.long),
            displacement=torch.empty(0, 3, dtype=torch.float64),
            row_indices_values=z_long.clone(),
            row_indices_offsets=torch.zeros(1, dtype=torch.long),
            col_indices_values=z_long.clone(),
            col_indices_offsets=torch.zeros(1, dtype=torch.long),
            periodic=bool(periodic),
        )

    @classmethod
    def from_dict_list(
        cls,
        pairs: Sequence[Dict[str, Any]],
        *,
        periodic: bool = False,
    ) -> "BlockPairsFlat":
        if not pairs:
            return cls.empty(periodic=periodic)
        n = len(pairs)

        row_block = torch.tensor([int(p["row_block"]) for p in pairs], dtype=torch.long)
        col_block = torch.tensor([int(p["col_block"]) for p in pairs], dtype=torch.long)
        row_atom = torch.tensor([int(p["row_atom"]) for p in pairs], dtype=torch.long)
        col_atom = torch.tensor([int(p["col_atom"]) for p in pairs], dtype=torch.long)
        row_l = torch.tensor([int(p.get("row_l", 0)) for p in pairs], dtype=torch.long)
        col_l = torch.tensor([int(p.get("col_l", 0)) for p in pairs], dtype=torch.long)
        parity = torch.tensor([int(p.get("parity", 1)) for p in pairs], dtype=torch.int8)
        is_diag = torch.tensor([bool(p.get("is_diagonal", False)) for p in pairs], dtype=torch.bool)
        # ``distance`` may be None for non-periodic samples without positions —
        # store a sentinel (-1.0) rather than NaN so the value round-trips
        # without surprising callers that compare distance to a float cutoff.
        distance = torch.tensor(
            [float(p["distance"]) if p.get("distance") is not None else -1.0 for p in pairs],
            dtype=torch.float64,
        )

        if periodic:
            shifts = [list(normalize_cell_shift(p.get("cell_shift"))) for p in pairs]
            cell_shift = torch.tensor(shifts, dtype=torch.long)
            disp_list = []
            has_any_disp = False
            for p in pairs:
                d = p.get("displacement")
                if d is None:
                    disp_list.append(torch.zeros(3, dtype=torch.float64))
                else:
                    has_any_disp = True
                    if isinstance(d, torch.Tensor):
                        disp_list.append(d.detach().to(dtype=torch.float64).cpu().reshape(3))
                    else:
                        disp_list.append(torch.as_tensor(d, dtype=torch.float64).reshape(3))
            displacement = (
                torch.stack(disp_list, dim=0)
                if has_any_disp
                else torch.zeros(n, 3, dtype=torch.float64)
            )
        else:
            cell_shift = torch.zeros(n, 3, dtype=torch.long)
            displacement = torch.zeros(n, 3, dtype=torch.float64)

        row_lengths = [len(p["row_indices"]) for p in pairs]
        col_lengths = [len(p["col_indices"]) for p in pairs]
        row_indices_offsets = torch.zeros(n + 1, dtype=torch.long)
        col_indices_offsets = torch.zeros(n + 1, dtype=torch.long)
        torch.cumsum(torch.tensor(row_lengths, dtype=torch.long), dim=0, out=row_indices_offsets[1:])
        torch.cumsum(torch.tensor(col_lengths, dtype=torch.long), dim=0, out=col_indices_offsets[1:])
        row_total = int(row_indices_offsets[-1].item())
        col_total = int(col_indices_offsets[-1].item())
        row_values = torch.empty(row_total, dtype=torch.long)
        col_values = torch.empty(col_total, dtype=torch.long)
        r_cursor = 0
        c_cursor = 0
        for p, rl, cl in zip(pairs, row_lengths, col_lengths):
            if rl:
                row_values[r_cursor : r_cursor + rl] = torch.as_tensor(p["row_indices"], dtype=torch.long)
                r_cursor += rl
            if cl:
                col_values[c_cursor : c_cursor + cl] = torch.as_tensor(p["col_indices"], dtype=torch.long)
                c_cursor += cl

        return cls(
            row_block=row_block,
            col_block=col_block,
            row_atom=row_atom,
            col_atom=col_atom,
            row_l=row_l,
            col_l=col_l,
            parity=parity,
            is_diagonal=is_diag,
            distance=distance,
            cell_shift=cell_shift,
            displacement=displacement,
            row_indices_values=row_values,
            row_indices_offsets=row_indices_offsets,
            col_indices_values=col_values,
            col_indices_offsets=col_indices_offsets,
            periodic=bool(periodic),
        )

    def as_dict_list(self) -> List[Dict[str, Any]]:
        n = self.n_pairs
        if n == 0:
            return []
        row_block = self.row_block.tolist()
        col_block = self.col_block.tolist()
        row_atom = self.row_atom.tolist()
        col_atom = self.col_atom.tolist()
        row_l = self.row_l.tolist()
        col_l = self.col_l.tolist()
        parity = self.parity.tolist()
        is_diag = self.is_diagonal.tolist()
        distance = self.distance.tolist()
        r_off = self.row_indices_offsets.tolist()
        c_off = self.col_indices_offsets.tolist()
        r_vals = self.row_indices_values.tolist()
        c_vals = self.col_indices_values.tolist()
        cell_shift = self.cell_shift.tolist() if self.periodic else None
        displacement = self.displacement if self.periodic else None
        source_idx = (
            self.source_block_pair_index.tolist()
            if self.source_block_pair_index is not None
            else None
        )
        source_op = (
            self.source_block_pair_op.tolist()
            if self.source_block_pair_op is not None
            else None
        )

        out: List[Dict[str, Any]] = []
        for i in range(n):
            d_i: float | None = distance[i]
            if d_i is not None and d_i < 0.0:
                d_i = None
            pair: Dict[str, Any] = {
                "row_block": row_block[i],
                "col_block": col_block[i],
                "row_atom": row_atom[i],
                "col_atom": col_atom[i],
                "row_indices": r_vals[r_off[i] : r_off[i + 1]],
                "col_indices": c_vals[c_off[i] : c_off[i + 1]],
                "row_l": row_l[i],
                "col_l": col_l[i],
                "parity": int(parity[i]),
                "distance": d_i,
                "is_diagonal": bool(is_diag[i]),
            }
            if self.periodic and cell_shift is not None and displacement is not None:
                pair["cell_shift"] = list(cell_shift[i])
                pair["displacement"] = displacement[i].clone()
            if source_idx is not None and source_idx[i] >= 0:
                pair["_sample_block_pair_index"] = int(source_idx[i])
                if source_op is not None:
                    code = int(source_op[i])
                    if code == _BLOCK_PAIR_OP_DIRECT:
                        pair["_sample_block_pair_op"] = "direct"
                    elif code == _BLOCK_PAIR_OP_REVERSE:
                        pair["_sample_block_pair_op"] = "reverse"
            out.append(pair)
        return out

    def set_source_indices(
        self,
        direct_index: torch.Tensor,
        op_code: torch.Tensor,
    ) -> None:
        """Attach the cutoff-subset → canonical-set mapping previously
        materialized as dict mutations by ``_attach_source_block_pair_indices``.

        ``direct_index[i] = -1`` and ``op_code[i] = _BLOCK_PAIR_OP_NONE`` mark
        entries that have no mapping into the canonical set.
        """
        if direct_index.shape != (self.n_pairs,):
            raise ValueError(
                f"direct_index shape {tuple(direct_index.shape)} does not match n_pairs={self.n_pairs}"
            )
        if op_code.shape != (self.n_pairs,):
            raise ValueError(
                f"op_code shape {tuple(op_code.shape)} does not match n_pairs={self.n_pairs}"
            )
        self.source_block_pair_index = direct_index.to(dtype=torch.long)
        self.source_block_pair_op = op_code.to(dtype=torch.int8)
