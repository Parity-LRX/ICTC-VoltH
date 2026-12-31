from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import torch


ZERO_SHIFT = (0, 0, 0)


def normalize_cell_shift(value: Any | None) -> Tuple[int, int, int]:
    if value is None:
        return ZERO_SHIFT
    if isinstance(value, torch.Tensor):
        vals = value.detach().cpu().reshape(-1).tolist()
    else:
        vals = list(value)
    if len(vals) != 3:
        raise ValueError(f"cell_shift must contain 3 integers, got {value!r}")
    return tuple(int(round(float(x))) for x in vals)


def cell_shift_tensor(value: Any | None, *, device=None, dtype=None) -> torch.Tensor:
    dtype = torch.float64 if dtype is None else dtype
    return torch.tensor(normalize_cell_shift(value), device=device, dtype=dtype)


def is_zero_shift(value: Any | None) -> bool:
    return normalize_cell_shift(value) == ZERO_SHIFT


def is_periodic_sample(sample: Dict[str, Any]) -> bool:
    return bool(sample.get("periodic", False)) or sample.get("cell") is not None


def cell_matrix(sample_or_cell: Dict[str, Any] | torch.Tensor, *, device=None, dtype=None) -> torch.Tensor:
    cell = sample_or_cell.get("cell") if isinstance(sample_or_cell, dict) else sample_or_cell
    if cell is None:
        raise KeyError("periodic sample is missing cell")
    out = torch.as_tensor(cell, device=device, dtype=dtype)
    if out.shape != (3, 3):
        out = out.reshape(3, 3)
    return out


def shift_cartesian(cell: torch.Tensor, cell_shift: Any | None) -> torch.Tensor:
    shift = cell_shift_tensor(cell_shift, device=cell.device, dtype=cell.dtype)
    return torch.einsum("i,ij->j", shift, cell)


def periodic_displacement(
    pos: torch.Tensor,
    row_atom: int,
    col_atom: int,
    *,
    cell: torch.Tensor | None = None,
    cell_shift: Any | None = None,
) -> torch.Tensor:
    vec = pos[int(col_atom)] - pos[int(row_atom)]
    if cell is not None:
        vec = vec + shift_cartesian(cell.to(device=pos.device, dtype=pos.dtype), cell_shift)
    return vec


def pair_key(pair: Dict[str, Any]) -> tuple:
    return (int(pair["row_block"]), int(pair["col_block"]), normalize_cell_shift(pair.get("cell_shift")))


def reverse_pair_key(pair: Dict[str, Any]) -> tuple:
    sx, sy, sz = normalize_cell_shift(pair.get("cell_shift"))
    return (int(pair["col_block"]), int(pair["row_block"]), (-sx, -sy, -sz))


def reverse_pair_meta(pair: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(pair)
    out["row_block"] = int(pair["col_block"])
    out["col_block"] = int(pair["row_block"])
    out["row_indices"] = list(pair["col_indices"])
    out["col_indices"] = list(pair["row_indices"])
    if "row_atom" in pair:
        out["row_atom"] = int(pair["col_atom"])
    if "col_atom" in pair:
        out["col_atom"] = int(pair["row_atom"])
    sx, sy, sz = normalize_cell_shift(pair.get("cell_shift"))
    out["cell_shift"] = [-sx, -sy, -sz]
    out["displacement"] = (
        -torch.as_tensor(pair["displacement"]).clone()
        if isinstance(pair.get("displacement"), torch.Tensor)
        else None
    )
    out["is_diagonal"] = bool(
        int(out["row_block"]) == int(out["col_block"]) and is_zero_shift(out.get("cell_shift"))
    )
    return out


def default_cell_shifts(sample: Dict[str, Any]) -> List[Tuple[int, int, int]]:
    shifts = sample.get("cell_shifts")
    if shifts is None:
        return [ZERO_SHIFT]
    return [normalize_cell_shift(s) for s in shifts]


def phase_from_cell_shift(k_frac: torch.Tensor, cell_shift: Any | None, *, sign: int = -1) -> torch.Tensor:
    shift = cell_shift_tensor(cell_shift, device=k_frac.device, dtype=k_frac.real.dtype)
    angle = float(sign) * 2.0 * math.pi * torch.dot(k_frac.to(dtype=shift.dtype), shift)
    return torch.exp(1j * angle.to(dtype=k_frac.real.dtype))


def assemble_k_matrix(
    n: int,
    block_values: Iterable[tuple[Dict[str, Any], torch.Tensor]],
    k_frac: Sequence[float] | torch.Tensor,
    *,
    device=None,
    dtype: torch.dtype | None = None,
    phase_sign: int = -1,
    hermitize: bool = True,
) -> torch.Tensor:
    block_values = list(block_values)
    if not block_values:
        if dtype is None:
            dtype = torch.complex128
        return torch.zeros(int(n), int(n), device=device, dtype=dtype)
    first = block_values[0][1]
    device = first.device if device is None else device
    dtype = first.dtype if dtype is None else dtype
    k = torch.as_tensor(k_frac, device=device, dtype=torch.float64).reshape(3)
    out = torch.zeros(int(n), int(n), device=device, dtype=dtype)
    for pair, block in block_values:
        rows = torch.tensor(pair["row_indices"], device=device, dtype=torch.long)
        cols = torch.tensor(pair["col_indices"], device=device, dtype=torch.long)
        phase = phase_from_cell_shift(k, pair.get("cell_shift"), sign=phase_sign).to(device=device, dtype=dtype)
        out[rows[:, None], cols[None, :]] = out[rows[:, None], cols[None, :]] + phase * block.to(device=device, dtype=dtype)
    if hermitize:
        out = 0.5 * (out + out.conj().T)
    return out


class PeriodicBlockFourierAssembler:
    """Vectorized repeated Fourier assembly for a fixed periodic block table.

    The legacy :func:`assemble_k_matrix` is intentionally simple, but it
    creates row/column tensors and launches one update per block and per k
    point.  That becomes the dominant inference cost for complete ABACUS Aij
    tables.  This reusable plan flattens every block entry once, then performs
    chunked phase evaluation and ``scatter_add`` over all k points.  It changes
    neither support nor Hermitian conventions and remains differentiable with
    respect to every supplied block value.
    """

    def __init__(
        self,
        dimension: int,
        block_pairs: Sequence[Dict[str, Any]],
        *,
        device: torch.device | str | None = None,
        entry_chunk_size: int = 2_000_000,
    ) -> None:
        if int(dimension) < 1:
            raise ValueError("dimension must be positive")
        if int(entry_chunk_size) < 1:
            raise ValueError("entry_chunk_size must be positive")
        self.dimension = int(dimension)
        self.entry_chunk_size = int(entry_chunk_size)
        self.block_count = len(block_pairs)
        target_device = torch.device("cpu" if device is None else device)
        flat_plan = self._flat_pair_plan(block_pairs)
        if flat_plan is not None:
            (
                flat_matrix_indices,
                entry_cell_shifts,
                block_numels_tensor,
                block_offsets_tensor,
            ) = flat_plan
            self.flat_matrix_indices = flat_matrix_indices.to(
                device=target_device
            )
            self.entry_cell_shifts = entry_cell_shifts.to(
                device=target_device
            )
            self.block_numels = tuple(
                int(value) for value in block_numels_tensor.tolist()
            )
            self.block_entry_offsets = block_offsets_tensor[:-1].to(
                device=target_device
            )
        else:
            flat_indices: list[torch.Tensor] = []
            repeated_shifts: list[torch.Tensor] = []
            block_numels: list[int] = []
            block_offsets: list[int] = [0]
            for pair in block_pairs:
                rows = torch.as_tensor(
                    pair["row_indices"], dtype=torch.long
                ).reshape(-1)
                cols = torch.as_tensor(
                    pair["col_indices"], dtype=torch.long
                ).reshape(-1)
                if rows.numel() == 0 or cols.numel() == 0:
                    raise ValueError(
                        "periodic block rows and columns must be nonempty"
                    )
                if bool(((rows < 0) | (rows >= self.dimension)).any()) or bool(
                    ((cols < 0) | (cols >= self.dimension)).any()
                ):
                    raise ValueError("periodic block indices are out of range")
                entry_indices = (
                    rows[:, None] * self.dimension + cols[None, :]
                ).reshape(-1)
                numel = int(entry_indices.numel())
                shift = torch.tensor(
                    normalize_cell_shift(pair.get("cell_shift")),
                    dtype=torch.int32,
                ).reshape(1, 3)
                flat_indices.append(entry_indices)
                repeated_shifts.append(shift.expand(numel, -1))
                block_numels.append(numel)
                block_offsets.append(block_offsets[-1] + numel)
            if flat_indices:
                self.flat_matrix_indices = torch.cat(flat_indices).to(
                    device=target_device
                )
                self.entry_cell_shifts = torch.cat(repeated_shifts).to(
                    device=target_device
                )
            else:
                self.flat_matrix_indices = torch.empty(
                    0, device=target_device, dtype=torch.long
                )
                self.entry_cell_shifts = torch.empty(
                    (0, 3), device=target_device, dtype=torch.int32
                )
            self.block_numels = tuple(block_numels)
            self.block_entry_offsets = torch.tensor(
                block_offsets[:-1], device=target_device, dtype=torch.long
            )
        self._packed_group_layout_cache: dict[
            tuple[int, Tuple[int, int]],
            tuple[tuple[int, ...], torch.Tensor, torch.Tensor],
        ] = {}
        self._validated_packed_partition: tuple[int, ...] | None = None

    def _flat_pair_plan(
        self,
        block_pairs: Sequence[Dict[str, Any]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Compile a flat SoA pair table with one operation per block shape.

        ``BlockPairsFlat`` deliberately exposes the legacy sequence protocol,
        but iterating it still creates one ephemeral dictionary and several
        Python lists per pair.  Complete periodic tables contain hundreds of
        thousands of pairs.  Detect the flat tensor fields structurally here
        (an explicit import would create a schema/periodic import cycle) and
        build the entry plan through grouped ragged Cartesian products.
        """

        required_names = (
            "row_indices_values",
            "row_indices_offsets",
            "col_indices_values",
            "col_indices_offsets",
            "cell_shift",
        )
        fields = [getattr(block_pairs, name, None) for name in required_names]
        if not all(isinstance(value, torch.Tensor) for value in fields):
            return None
        (
            raw_row_values,
            raw_row_offsets,
            raw_col_values,
            raw_col_offsets,
            raw_cell_shifts,
        ) = fields
        pair_count = int(self.block_count)
        row_values = raw_row_values.detach().to(device="cpu", dtype=torch.long)
        col_values = raw_col_values.detach().to(device="cpu", dtype=torch.long)
        row_offsets = raw_row_offsets.detach().to(device="cpu", dtype=torch.long)
        col_offsets = raw_col_offsets.detach().to(device="cpu", dtype=torch.long)
        cell_shifts = raw_cell_shifts.detach().to(
            device="cpu", dtype=torch.int32
        )
        if row_offsets.shape != (pair_count + 1,) or col_offsets.shape != (
            pair_count + 1,
        ):
            raise ValueError("flat periodic block offsets have the wrong shape")
        if cell_shifts.shape != (pair_count, 3):
            raise ValueError("flat periodic block shifts have the wrong shape")
        if (
            int(row_offsets[0]) != 0
            or int(col_offsets[0]) != 0
            or int(row_offsets[-1]) != int(row_values.numel())
            or int(col_offsets[-1]) != int(col_values.numel())
            or bool((row_offsets[1:] < row_offsets[:-1]).any())
            or bool((col_offsets[1:] < col_offsets[:-1]).any())
        ):
            raise ValueError("flat periodic block offsets are invalid")
        row_lengths = row_offsets[1:] - row_offsets[:-1]
        col_lengths = col_offsets[1:] - col_offsets[:-1]
        if pair_count and bool(((row_lengths < 1) | (col_lengths < 1)).any()):
            raise ValueError("periodic block rows and columns must be nonempty")
        if row_values.numel() and bool(
            ((row_values < 0) | (row_values >= self.dimension)).any()
        ):
            raise ValueError("periodic block row indices are out of range")
        if col_values.numel() and bool(
            ((col_values < 0) | (col_values >= self.dimension)).any()
        ):
            raise ValueError("periodic block column indices are out of range")

        block_numels = row_lengths * col_lengths
        block_offsets = torch.zeros(pair_count + 1, dtype=torch.long)
        if pair_count:
            torch.cumsum(block_numels, dim=0, out=block_offsets[1:])
        total_entries = int(block_offsets[-1])
        matrix_indices = torch.empty(total_entries, dtype=torch.long)
        entry_shifts = torch.empty((total_entries, 3), dtype=torch.int32)
        if pair_count == 0:
            return matrix_indices, entry_shifts, block_numels, block_offsets

        shapes = torch.stack((row_lengths, col_lengths), dim=-1)
        for raw_shape in torch.unique(shapes, dim=0, sorted=True):
            row_length, col_length = (
                int(value) for value in raw_shape.tolist()
            )
            pair_indices = torch.nonzero(
                (row_lengths == row_length) & (col_lengths == col_length),
                as_tuple=True,
            )[0]
            row_positions = row_offsets.index_select(0, pair_indices)[:, None]
            row_positions = row_positions + torch.arange(
                row_length, dtype=torch.long
            )[None, :]
            col_positions = col_offsets.index_select(0, pair_indices)[:, None]
            col_positions = col_positions + torch.arange(
                col_length, dtype=torch.long
            )[None, :]
            rows = row_values.index_select(0, row_positions.reshape(-1)).reshape(
                -1, row_length
            )
            columns = col_values.index_select(
                0, col_positions.reshape(-1)
            ).reshape(-1, col_length)
            group_matrix_indices = (
                rows[:, :, None] * self.dimension + columns[:, None, :]
            ).reshape(pair_indices.numel(), -1)
            entries_per_pair = row_length * col_length
            entry_positions = block_offsets.index_select(
                0, pair_indices
            )[:, None] + torch.arange(entries_per_pair, dtype=torch.long)[None, :]
            flat_positions = entry_positions.reshape(-1)
            matrix_indices.index_copy_(
                0, flat_positions, group_matrix_indices.reshape(-1)
            )
            group_shifts = cell_shifts.index_select(0, pair_indices)
            group_shifts = group_shifts[:, None, :].expand(
                -1, entries_per_pair, -1
            )
            entry_shifts.index_copy_(
                0, flat_positions, group_shifts.reshape(-1, 3)
            )
        return matrix_indices, entry_shifts, block_numels, block_offsets

    @property
    def device(self) -> torch.device:
        return self.flat_matrix_indices.device

    @property
    def num_entries(self) -> int:
        return int(self.flat_matrix_indices.numel())

    @property
    def plan_storage_bytes(self) -> int:
        return int(
            self.flat_matrix_indices.numel()
            * self.flat_matrix_indices.element_size()
            + self.entry_cell_shifts.numel()
            * self.entry_cell_shifts.element_size()
        )

    def assemble(
        self,
        block_values: Sequence[torch.Tensor],
        kpoints_fractional: Sequence[Sequence[float]] | torch.Tensor,
        *,
        dtype: torch.dtype | None = None,
        phase_sign: int = -1,
        hermitize: bool = True,
    ) -> torch.Tensor:
        if int(phase_sign) not in {-1, 1}:
            raise ValueError("phase_sign must be -1 or +1")
        if len(block_values) != self.block_count:
            raise ValueError(
                "block_values must have the same length as the compiled block table"
            )
        if block_values:
            first = torch.as_tensor(block_values[0])
            if dtype is None:
                if first.dtype in {torch.complex64, torch.float32}:
                    dtype = torch.complex64
                elif first.dtype in {torch.complex128, torch.float64}:
                    dtype = torch.complex128
                else:
                    raise TypeError(
                        "Fourier assembly values must use float32, float64, "
                        "complex64, or complex128"
                    )
        elif dtype is None:
            dtype = torch.complex128
        if dtype not in {torch.complex64, torch.complex128}:
            raise TypeError("Fourier assembly dtype must be complex64 or complex128")
        real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64
        kpoints = torch.as_tensor(
            kpoints_fractional, device=self.device, dtype=real_dtype
        ).reshape(-1, 3)
        if kpoints.shape[0] < 1 or not bool(torch.isfinite(kpoints).all()):
            raise ValueError("kpoints_fractional must be finite and nonempty")
        if not block_values:
            return torch.zeros(
                (kpoints.shape[0], self.dimension, self.dimension),
                device=self.device,
                dtype=dtype,
            )
        flattened: list[torch.Tensor] = []
        for index, (block, expected_numel) in enumerate(
            zip(block_values, self.block_numels)
        ):
            value = torch.as_tensor(block, device=self.device, dtype=dtype)
            if value.numel() != expected_numel:
                raise ValueError(
                    f"block {index} has {value.numel()} entries; expected "
                    f"{expected_numel}"
                )
            flattened.append(value.reshape(-1))
        values = torch.cat(flattened)
        out = torch.zeros(
            (kpoints.shape[0], self.dimension * self.dimension),
            device=self.device,
            dtype=dtype,
        )
        for start in range(0, self.num_entries, self.entry_chunk_size):
            stop = min(self.num_entries, start + self.entry_chunk_size)
            shifts = self.entry_cell_shifts[start:stop].to(dtype=real_dtype)
            angles = (
                float(phase_sign)
                * 2.0
                * math.pi
                * (kpoints @ shifts.transpose(-1, -2))
            )
            phases = torch.polar(torch.ones_like(angles), angles).to(dtype=dtype)
            contribution = phases * values[start:stop].unsqueeze(0)
            indices = self.flat_matrix_indices[start:stop].unsqueeze(0).expand(
                kpoints.shape[0], -1
            )
            out.scatter_add_(1, indices, contribution)
        matrices = out.reshape(
            kpoints.shape[0], self.dimension, self.dimension
        )
        if hermitize:
            matrices = 0.5 * (matrices + matrices.transpose(-1, -2).conj())
        return matrices

    def assemble_packed(
        self,
        prediction: Any,
        kpoints_fractional: Sequence[Sequence[float]] | torch.Tensor,
        *,
        dtype: torch.dtype | None = None,
        phase_sign: int = -1,
        hermitize: bool = True,
    ) -> torch.Tensor:
        """Assemble a shape-grouped packed prediction without block unpacking."""
        groups = getattr(prediction, "groups", None)
        n_blocks = getattr(prediction, "n_blocks", None)
        if groups is None or n_blocks is None or int(n_blocks) != self.block_count:
            raise ValueError(
                "prediction must expose groups and match the compiled block count"
            )
        if int(phase_sign) not in {-1, 1}:
            raise ValueError("phase_sign must be -1 or +1")
        if not groups:
            return self.assemble(
                [],
                kpoints_fractional,
                dtype=dtype,
                phase_sign=phase_sign,
                hermitize=hermitize,
            )
        first_values = torch.as_tensor(groups[0].values)
        if dtype is None:
            if first_values.dtype in {torch.complex64, torch.float32}:
                dtype = torch.complex64
            elif first_values.dtype in {torch.complex128, torch.float64}:
                dtype = torch.complex128
            else:
                raise TypeError(
                    "packed Fourier assembly values must use float32, float64, "
                    "complex64, or complex128"
                )
        if dtype not in {torch.complex64, torch.complex128}:
            raise TypeError("Fourier assembly dtype must be complex64 or complex128")
        real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64
        kpoints = torch.as_tensor(
            kpoints_fractional, device=self.device, dtype=real_dtype
        ).reshape(-1, 3)
        if kpoints.shape[0] < 1 or not bool(torch.isfinite(kpoints).all()):
            raise ValueError("kpoints_fractional must be finite and nonempty")

        partition_signature = tuple(id(group.indices) for group in groups)
        if self._validated_packed_partition != partition_signature:
            indices = [
                int(index) for group in groups for index in group.indices
            ]
            if len(indices) != self.block_count or set(indices) != set(
                range(self.block_count)
            ):
                raise ValueError(
                    "packed prediction groups must partition all compiled blocks"
                )
            self._validated_packed_partition = partition_signature

        out = torch.zeros(
            (kpoints.shape[0], self.dimension * self.dimension),
            device=self.device,
            dtype=dtype,
        )
        for group in groups:
            shape = tuple(int(value) for value in group.shape)
            if len(shape) != 2:
                raise ValueError("packed prediction group shape must be two-dimensional")
            values = torch.as_tensor(
                group.values, device=self.device, dtype=dtype
            )
            if tuple(values.shape) != (len(group.indices), *shape):
                raise ValueError(
                    "packed prediction values do not match group indices/shape"
                )
            group_numel = int(shape[0] * shape[1])
            layout_key = (id(group.indices), shape)
            cached = self._packed_group_layout_cache.get(layout_key)
            if cached is None:
                block_indices = torch.tensor(
                    group.indices, device=self.device, dtype=torch.long
                )
                expected_numels = torch.tensor(
                    [self.block_numels[int(index)] for index in group.indices],
                    device=self.device,
                    dtype=torch.long,
                )
                if bool((expected_numels != group_numel).any()):
                    raise ValueError(
                        "packed group shape disagrees with compiled block shapes"
                    )
                entry_positions = (
                    self.block_entry_offsets.index_select(0, block_indices)[:, None]
                    + torch.arange(
                        group_numel, device=self.device, dtype=torch.long
                    )[None, :]
                ).reshape(-1)
                matrix_indices = self.flat_matrix_indices.index_select(
                    0, entry_positions
                )
                shifts = self.entry_cell_shifts.index_select(0, entry_positions)
                cached = (group.indices, matrix_indices, shifts)
                self._packed_group_layout_cache[layout_key] = cached
            _indices_owner, matrix_indices, entry_shifts = cached
            flat_values = values.reshape(-1)
            for start in range(0, flat_values.numel(), self.entry_chunk_size):
                stop = min(flat_values.numel(), start + self.entry_chunk_size)
                shifts = entry_shifts[start:stop].to(dtype=real_dtype)
                angles = (
                    float(phase_sign)
                    * 2.0
                    * math.pi
                    * (kpoints @ shifts.transpose(-1, -2))
                )
                phases = torch.polar(torch.ones_like(angles), angles).to(
                    dtype=dtype
                )
                contribution = phases * flat_values[start:stop].unsqueeze(0)
                scatter_indices = matrix_indices[start:stop].unsqueeze(0).expand(
                    kpoints.shape[0], -1
                )
                out.scatter_add_(1, scatter_indices, contribution)
        matrices = out.reshape(
            kpoints.shape[0], self.dimension, self.dimension
        )
        if hermitize:
            matrices = 0.5 * (matrices + matrices.transpose(-1, -2).conj())
        return matrices
