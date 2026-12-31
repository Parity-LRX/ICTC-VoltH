from __future__ import annotations

import math
import collections
from functools import lru_cache
from typing import Any, Dict, List, Tuple, Union

import opt_einsum_fx
import torch
import torch.nn as nn
from e3nn import o3

from ictc_volth.backends import DoubleCoverO3Irrep
from ictc_volth.backends.ictd_orbital import (
    _harmonic_rotation_generator_cpu_f64,
    harmonic_values,
)
from ictc_volth.data.periodic import (
    ZERO_SHIFT,
    cell_matrix,
    is_periodic_sample,
    is_zero_shift,
    normalize_cell_shift,
    pair_key,
    reverse_pair_meta,
)


_CONTRACTION_BATCH_EXAMPLE = 10
_CONTRACTION_ALPHABET = ["w", "x", "v", "n", "z", "r", "t", "y", "u", "o", "p", "s"]
_TP = collections.namedtuple("_TP", "op, args")
_INPUT = collections.namedtuple("_INPUT", "tensor, start, stop")


def _lookup_dense_edge_index_table(
    edge_index_table: torch.Tensor,
    row_atom: torch.Tensor,
    col_atom: torch.Tensor,
    cell_shift: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Look up exact periodic-image edges in a dynamically sized dense table.

    The last table dimension stores a cubic shift grid with odd side length
    ``2 * max_shift + 1``.  Queries outside either the atom or shift range are
    marked invalid instead of being clamped onto an unrelated edge.
    """
    if edge_index_table.ndim != 3:
        raise ValueError(
            "edge_index_table must have shape [n_atoms, n_atoms, n_shift_slots], "
            f"got {tuple(edge_index_table.shape)}"
        )
    num_shift_slots = int(edge_index_table.shape[2])
    shift_side = int(round(float(num_shift_slots) ** (1.0 / 3.0)))
    if shift_side < 1 or shift_side % 2 != 1 or shift_side**3 != num_shift_slots:
        raise ValueError(
            "edge_index_table shift dimension must be an odd perfect cube, "
            f"got {num_shift_slots}"
        )
    shift_radius = shift_side // 2
    shifts = cell_shift.to(dtype=torch.long)
    shift_valid = shifts.abs().le(shift_radius).all(dim=-1)
    safe_shifts = shifts.clamp(-shift_radius, shift_radius) + shift_radius
    shift_id = (
        safe_shifts[:, 0] * shift_side * shift_side
        + safe_shifts[:, 1] * shift_side
        + safe_shifts[:, 2]
    )

    n_atoms = int(edge_index_table.shape[0])
    atom_valid = (
        row_atom.ge(0)
        & row_atom.lt(n_atoms)
        & col_atom.ge(0)
        & col_atom.lt(n_atoms)
    )
    safe_row_atom = row_atom.clamp(0, max(n_atoms - 1, 0))
    safe_col_atom = col_atom.clamp(0, max(n_atoms - 1, 0))
    edge_index = edge_index_table[safe_row_atom, safe_col_atom, shift_id]
    valid = atom_valid & shift_valid & edge_index.ge(0)
    return edge_index, valid


def _canonical_orbital_parity(l: int) -> int:
    return 1 if int(l) % 2 == 0 else -1


def _canonical_orbital_irrep(l: int) -> DoubleCoverO3Irrep:
    """Integer O(3) carrier used for geometry features in ICTC harmonic basis."""
    l = int(l)
    return DoubleCoverO3Irrep(l, 2 * l, _canonical_orbital_parity(l), two_s=0)


def _apply_orbital_cg_normalization(
    cg: torch.Tensor,
    l_out: int,
    normalization: str,
) -> torch.Tensor:
    norm = cg.norm().item()
    if str(normalization) == "component" and norm > 1.0e-30:
        return cg * (math.sqrt(2 * int(l_out) + 1) / norm)
    if str(normalization) == "norm" and norm > 1.0e-30:
        return cg * (1.0 / norm)
    if str(normalization) in {"component", "norm", "none"}:
        return cg
    raise ValueError(f"Unsupported CG normalization={normalization!r}")


@lru_cache(maxsize=None)
def _ictd_to_e3nn_q_cpu_f64(l: int) -> torch.Tensor:
    """Per-l orthogonal bridge from ICTC harmonic coordinates to e3nn coordinates."""
    l = int(l)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(20260426 + l)
    dirs = torch.randn(max(8192, 128 * (2 * l + 1)), 3, generator=generator, dtype=torch.float64)
    dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1.0e-12)
    y_ictd = harmonic_values(l, dirs, normalize=True).to(dtype=torch.float64)
    y_e3nn = o3.spherical_harmonics(
        l,
        dirs,
        normalize=True,
        normalization="component",
    ).to(dtype=torch.float64)
    u, _, vh = torch.linalg.svd(y_ictd.T @ y_e3nn)
    return (u @ vh).contiguous()


@lru_cache(maxsize=None)
def _bridge_orbital_cg_cpu_f64(l1: int, l2: int, l3: int, normalization: str) -> torch.Tensor:
    """CG tensor in the ICTC basis, bridged through e3nn for high-l paths."""
    l1, l2, l3 = int(l1), int(l2), int(l3)
    if not (abs(l1 - l2) <= l3 <= l1 + l2):
        return torch.zeros(2 * l1 + 1, 2 * l2 + 1, 2 * l3 + 1, dtype=torch.float64)
    cg_e3nn = o3.wigner_3j(l1, l2, l3, dtype=torch.float64)
    q1 = _ictd_to_e3nn_q_cpu_f64(l1)
    q2 = _ictd_to_e3nn_q_cpu_f64(l2)
    q3 = _ictd_to_e3nn_q_cpu_f64(l3)
    cg = torch.einsum("ia,jb,abc,kc->ijk", q1, q2, cg_e3nn, q3)
    cg = _apply_orbital_cg_normalization(cg, l3, normalization)
    max_idx = int(cg.abs().argmax().item())
    if cg.flatten()[max_idx] < 0:
        cg = -cg
    return cg.contiguous()


@lru_cache(maxsize=None)
def _parent_style_full_cg_so3_cpu_f64(l1: int, l2: int, l3: int) -> torch.Tensor:
    """Full integer SO(3) CG tensor in the ICTC harmonic basis.

    This mirrors the parent ICTC full-CG construction: solve the infinitesimal
    intertwiner nullspace in real harmonic coordinates, then fix the global
    phase by making the largest component positive.  It covers both natural and
    antisymmetric paths, e.g. ``1 x 1 -> 1``.
    """
    l1, l2, l3 = int(l1), int(l2), int(l3)
    if not (abs(l1 - l2) <= l3 <= l1 + l2):
        return torch.zeros(2 * l1 + 1, 2 * l2 + 1, 2 * l3 + 1, dtype=torch.float64)

    d1, d2, d3 = 2 * l1 + 1, 2 * l2 + 1, 2 * l3 + 1
    n_unknown = d3 * d1 * d2
    equations: List[torch.Tensor] = []
    eye1 = torch.eye(d1, dtype=torch.float64)
    eye2 = torch.eye(d2, dtype=torch.float64)
    for axis in ("x", "y", "z"):
        j1 = _harmonic_rotation_generator_cpu_f64(l1, axis)
        j2 = _harmonic_rotation_generator_cpu_f64(l2, axis)
        j3 = _harmonic_rotation_generator_cpu_f64(l3, axis)
        jin = torch.kron(j1, eye2) + torch.kron(eye1, j2)
        a = torch.zeros(d3 * d1 * d2, n_unknown, dtype=torch.float64)
        col = 0
        for q in range(d3):
            for r in range(d1 * d2):
                cmat = torch.zeros(d3, d1 * d2, dtype=torch.float64)
                cmat[q, r] = 1.0
                a[:, col] = (j3 @ cmat - cmat @ jin).reshape(-1)
                col += 1
        equations.append(a)

    constraint = torch.cat(equations, dim=0)
    try:
        _, _, vh = torch.linalg.svd(constraint)
        vector = vh[-1]
    except RuntimeError:
        normal = constraint.T @ constraint
        normal = 0.5 * (normal + normal.T)
        _, evecs = torch.linalg.eigh(normal)
        vector = evecs[:, 0]
    cmat = vector.reshape(d3, d1 * d2)
    cg = cmat.T.reshape(d1, d2, d3).contiguous()
    max_idx = int(cg.abs().argmax().item())
    if cg.flatten()[max_idx] < 0:
        cg = -cg
    return cg.contiguous()


@lru_cache(maxsize=None)
def _integer_orbital_cg_cpu_f64(
    l1: int,
    l2: int,
    l3: int,
    normalization: str,
) -> torch.Tensor:
    """CG tensor for integer ICTC orbital carriers, in the harmonic basis.

    This uses the same full-CG Lie-algebra nullspace convention as the SO3 ICTC
    pure-U backend: it includes antisymmetric paths and fixes a deterministic
    real global phase.
    """
    l1, l2, l3 = int(l1), int(l2), int(l3)
    normalization = str(normalization)
    if max(l1, l2, l3) > 3:
        return _bridge_orbital_cg_cpu_f64(l1, l2, l3, normalization)
    cg = _parent_style_full_cg_so3_cpu_f64(l1, l2, l3)
    return _apply_orbital_cg_normalization(cg, l3, normalization).to(dtype=torch.float64).contiguous()


class OrbitalIrrepTensorProduct(nn.Module):
    """Channel-preserving O(3) tensor product for integer ICTC geometry irreps.

    The structural CG tensors use the same real full-CG convention as the
    standalone pure-U tensors. Inputs are dictionaries keyed by ``l``, each
    block shaped ``(..., channels, 2*l+1)``.

    The ``forward`` accepts two extra optional kwargs to support MLFF-style
    interactions:

    * ``gates`` — per-path × per-channel scalar weights, of shape
      ``(..., num_paths, channels)`` or flattened ``(..., num_paths *
      channels)``. Each path's contribution is multiplied channel-wise
      by its own gate slice **before** the path-norm × log-scale scale
      is applied. This is how the MLFF ``EdgeWeightedPathPreservingTP``
      bakes radial filters directly into each TP path rather than
      sharing a single per-output-l multiplier.
    * ``path_preserving`` — when ``True``, each path writes to its own
      non-overlapping ``channels``-wide slice of the output l-block
      (output channel dim becomes ``num_paths_with_l * channels``)
      instead of summing into a single ``channels``-wide block. Matches
      MLFF's MACE-style multiplicity layout where the per-path identity
      is preserved through the interaction and only mixed downstream
      by :class:`PathPreservingLinearSO3`.

    Default behaviour (no ``gates``, ``path_preserving=False``) is
    unchanged — all paths sum into a single ``channels``-wide output.
    """

    def __init__(
        self,
        *,
        max_l: int,
        channels: int,
        normalization: str = "component",
        path_normalization: bool = True,
        output_parity_modes: str = "canonical",
        allowed_output_carriers: List[Tuple[int, int]] | None = None,
        path_preserving_concat: bool = True,
        group_paths_by_input_pair: bool = True,
    ):
        super().__init__()
        self.max_l = int(max_l)
        self.channels = int(channels)
        self.normalization = str(normalization)
        self.path_normalization = bool(path_normalization)
        # A path-preserving output assigns every TP path to a disjoint channel
        # slice. Building that result by concatenating path contributions is
        # mathematically identical to the historical zero-allocation plus a
        # chain of slice writes, but removes the large CopySlices autograd
        # graph. Keep the old route selectable for A/B equivalence tests. This
        # flag is not persistent and does not alter checkpoint structure.
        self.path_preserving_concat = bool(path_preserving_concat)
        # Paths with the same (l1, l2) consume identical input blocks and
        # differ only in their output l3 CG columns. Pack those fixed CG
        # tensors and contract all l3 outputs together. This reduces dozens
        # of tiny per-path einsums to at most one contraction per input pair.
        # The packed matrices are derived runtime caches rather than buffers,
        # so existing checkpoints keep exactly the same schema.
        self.group_paths_by_input_pair = bool(group_paths_by_input_pair)
        # output_parity_modes:
        #   "canonical": only keep paths where p1*p2 == canonical_parity(l3),
        #                i.e., l1+l2+l3 is EVEN. Default.
        #   "opposite":  only keep paths where p1*p2 != canonical_parity(l3),
        #                i.e., l1+l2+l3 is ODD. Produces e.g. 1e from 1o⊗1o,
        #                2o from 1o⊗2e, etc. — the "physical" opposite-parity
        #                channels that MACE-H's tiered irreps_out_edge layout
        #                explicitly carries.
        #   "both":      keep all triangle-allowed paths regardless of parity.
        if output_parity_modes not in {"canonical", "opposite", "both"}:
            raise ValueError(
                "output_parity_modes must be 'canonical', 'opposite', or 'both', "
                f"got {output_parity_modes!r}"
            )
        self.output_parity_modes = str(output_parity_modes)
        self.allowed_output_carriers = (
            None
            if allowed_output_carriers is None
            else {
                (int(l), int(p)) for l, p in allowed_output_carriers
            }
        )
        if self.allowed_output_carriers is not None:
            invalid = [
                (l, p)
                for l, p in self.allowed_output_carriers
                if l < 0 or l > self.max_l or p not in {-1, 1}
            ]
            if invalid:
                raise ValueError(
                    "allowed_output_carriers contains invalid (l, parity) "
                    f"entries for max_l={self.max_l}: {invalid}"
                )
        self.paths: List[Tuple[int, int, int]] = []
        # path_output_parities[i] = +1 (canonical) or -1 (opposite) for path i
        self.path_output_parities: List[int] = []
        paths_by_out = {k: 0 for k in range(self.max_l + 1)}
        # paths_by_out_parity[(l3, parity_sign)] counts paths producing that
        # specific (l, parity) output. Used by downstream consumers that want
        # to separate canonical vs opposite channels.
        paths_by_out_parity: Dict[Tuple[int, int], int] = {}
        path_offsets: List[int] = []
        for l1 in range(self.max_l + 1):
            ir1 = _canonical_orbital_irrep(l1)
            for l2 in range(self.max_l + 1):
                ir2 = _canonical_orbital_irrep(l2)
                for l3 in range(abs(l1 - l2), min(self.max_l, l1 + l2) + 1):
                    p_out = int(ir1.parity) * int(ir2.parity)
                    canonical_p = _canonical_orbital_parity(l3)
                    is_canonical = (p_out == canonical_p)
                    if (
                        self.allowed_output_carriers is not None
                        and (int(l3), int(p_out))
                        not in self.allowed_output_carriers
                    ):
                        continue
                    if self.output_parity_modes == "canonical" and not is_canonical:
                        continue
                    if self.output_parity_modes == "opposite" and is_canonical:
                        continue
                    cg = _integer_orbital_cg_cpu_f64(l1, l2, l3, self.normalization)
                    if cg.abs().max().item() == 0.0:
                        continue
                    path_idx = len(self.paths)
                    path_offsets.append(paths_by_out[l3])
                    self.paths.append((l1, l2, l3))
                    self.path_output_parities.append(int(p_out))
                    paths_by_out[l3] += 1
                    paths_by_out_parity[(int(l3), int(p_out))] = (
                        paths_by_out_parity.get((int(l3), int(p_out)), 0) + 1
                    )
                    self.register_buffer(
                        f"cg_{path_idx}",
                        cg.real.to(dtype=torch.float64).contiguous(),
                        persistent=False,
                    )
        self.path_counts_by_l_parity: Dict[Tuple[int, int], int] = dict(paths_by_out_parity)
        self.num_paths = len(self.paths)
        self.path_counts_by_l: Dict[int, int] = dict(paths_by_out)
        self.path_offsets: List[int] = path_offsets
        # ``path_offsets_by_parity[i]`` = offset of path i within its
        # ``(l3, p_out)`` slot, used by ``path_preserving=True`` +
        # mode='both' forward path so each (l, p) carrier receives a
        # contiguous ``channels``-wide channel segment per path.
        path_offsets_by_parity: List[int] = []
        _bucket_counter: Dict[Tuple[int, int], int] = {}
        for (l1, l2, l3), p_out in zip(self.paths, self.path_output_parities):
            key = (int(l3), int(p_out))
            path_offsets_by_parity.append(_bucket_counter.get(key, 0))
            _bucket_counter[key] = _bucket_counter.get(key, 0) + 1
        self.path_offsets_by_parity: List[int] = path_offsets_by_parity
        self.path_log_scales = nn.Parameter(torch.zeros(len(self.paths), dtype=torch.get_default_dtype()))
        norms = []
        for (_, _, l3), p_out in zip(
            self.paths, self.path_output_parities,
        ):
            # In carrier-aware mode the two inversion parities are distinct
            # output irreps and must not dilute each other's path norm.  The
            # old per-l denominator incorrectly shrank every canonical path
            # merely because an opposite-parity carrier was requested.
            count = max(
                1,
                int(
                    paths_by_out_parity.get((int(l3), int(p_out)), 0)
                    if self.output_parity_modes == "both"
                    else paths_by_out[l3]
                ),
            )
            norms.append(1.0 / math.sqrt(float(count)) if self.path_normalization else 1.0)
        self.register_buffer(
            "path_norm",
            torch.tensor(norms, dtype=torch.get_default_dtype()),
            persistent=False,
        )
        grouped_paths: Dict[
            Tuple[int, int], List[Tuple[int, int, int, int]]
        ] = {}
        group_widths: Dict[Tuple[int, int], int] = {}
        for path_idx, (l1, l2, l3) in enumerate(self.paths):
            key = (int(l1), int(l2))
            start = group_widths.get(key, 0)
            stop = start + 2 * int(l3) + 1
            grouped_paths.setdefault(key, []).append(
                (int(path_idx), int(l3), int(start), int(stop))
            )
            group_widths[key] = int(stop)
        self._path_groups: List[
            Tuple[int, int, Tuple[Tuple[int, int, int, int], ...]]
        ] = [
            (l1, l2, tuple(segments))
            for (l1, l2), segments in grouped_paths.items()
        ]
        self._group_output_path_indices: List[Tuple[int, ...]] = [
            tuple(
                path_idx
                for path_idx, _l3, start, stop in segments
                for _ in range(int(stop) - int(start))
            )
            for _l1, _l2, segments in self._path_groups
        ]
        self._group_cg_cache: Dict[
            Tuple[int, torch.device, torch.dtype], torch.Tensor
        ] = {}
        self._group_index_cache: Dict[
            Tuple[int, torch.device], torch.Tensor
        ] = {}

    def _packed_group_cg(
        self,
        group_idx: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        cache_key = (int(group_idx), torch.device(device), dtype)
        cached = self._group_cg_cache.get(cache_key)
        if cached is not None:
            return cached
        l1, l2, segments = self._path_groups[int(group_idx)]
        pieces = [
            self.get_buffer(f"cg_{path_idx}").to(device=device, dtype=dtype)
            for path_idx, _l3, _start, _stop in segments
        ]
        packed = torch.cat(pieces, dim=-1).reshape(
            2 * int(l1) + 1,
            2 * int(l2) + 1,
            -1,
        ).contiguous()
        self._group_cg_cache[cache_key] = packed
        return packed

    def _packed_group_output_path_index(
        self,
        group_idx: int,
        *,
        device: torch.device,
    ) -> torch.Tensor:
        cache_key = (int(group_idx), torch.device(device))
        cached = self._group_index_cache.get(cache_key)
        if cached is not None:
            return cached
        index = torch.tensor(
            self._group_output_path_indices[int(group_idx)],
            device=device,
            dtype=torch.long,
        )
        self._group_index_cache[cache_key] = index
        return index

    def forward(
        self,
        x1: Dict[int, torch.Tensor],
        x2: Dict[int, torch.Tensor],
        gates: torch.Tensor | None = None,
        *,
        path_preserving: bool = False,
    ) -> "Dict[int, torch.Tensor] | Dict[Tuple[int, int], torch.Tensor]":
        """Forward.

        Output layout depends on (output_parity_modes, path_preserving):

        * ``path_preserving=True`` and mode ∈ {"canonical", "opposite"}:
          ``{l: tensor (..., channels * n_paths_for_l, 2l+1)}``. Each
          path's contribution lives in its own ``channels``-wide slice
          indexed by ``self.path_offsets[path_idx]``. Down-stream
          :class:`PathPreservingLinearSO3` reduces over the path dim.

        * ``path_preserving=True`` and mode = "both":
          ``{(l, p): tensor (..., channels * n_paths_for_(l,p), 2l+1)}``.
          Each path's slice is sized by its (l3, p_out) bucket via
          ``self.path_offsets_by_parity[path_idx]`` — so each carrier
          slot is independently path-preserving. Down-stream
          :class:`PathParityAwareLinearSO3` consumes this.

        * ``path_preserving=False`` and mode ∈ {"canonical", "opposite"}:
          ``{l: tensor (..., channels, 2l+1)}``. All retained paths for
          the same l3 carry the SAME output parity (the mode constraint),
          so summing them preserves a single irrep per l. Default
          behaviour — backbone, edge_update and head all rely on it.

        * ``path_preserving=False`` and mode = "both":
          ``{(l, p): tensor (..., channels, 2l+1)}``. Canonical paths
          (``p_out = (-1)^l``) accumulate into ``(l, (-1)^l)``; opposite
          paths (``p_out = (-1)^(l+1)``) accumulate into ``(l, (-1)^(l+1))``.
          The two parities NEVER share a slot, so the result transforms
          as a direct sum of distinct ``(l, p)`` irreps under O(3) — i.e.
          inversion equivariance holds slot-by-slot. Keys with zero paths
          are absent (e.g. ``(0, -1)`` is never present because no odd
          ``l1+l2+0`` triples exist).
        """
        sample = next(iter(x1.values()), None)
        if sample is None:
            sample = next(iter(x2.values()), None)
        if sample is None:
            raise ValueError("OrbitalIrrepTensorProduct requires at least one input block")
        batch_shape = sample.shape[:-2]
        device = sample.device
        dtype = sample.dtype

        # Normalise gates to (..., num_paths, channels) once up-front so
        # the inner loop is allocation-free.
        if gates is not None:
            if gates.device != device or gates.dtype != dtype:
                gates = gates.to(device=device, dtype=dtype)
            if gates.shape[-1] == self.num_paths * self.channels:
                gates = gates.view(*gates.shape[:-1], self.num_paths, self.channels)
            elif gates.shape[-2:] != (self.num_paths, self.channels):
                raise ValueError(
                    f"Expected gates shape (..., {self.num_paths * self.channels}) or "
                    f"(..., {self.num_paths}, {self.channels}), got {tuple(gates.shape)}"
                )

        # Decide output layout up-front so the inner loop is branch-light.
        # ``carrier_aware`` == True iff we're in mode='both' — output keys
        # are (l, p) tuples in that case; otherwise plain ints.
        carrier_aware = self.output_parity_modes == "both"

        concatenate_paths = bool(path_preserving and self.path_preserving_concat)
        path_parts: Dict[Union[int, Tuple[int, int]], List[torch.Tensor]] = {}
        if concatenate_paths and carrier_aware:
            path_parts = {
                (int(l_key), int(p_key)): []
                for (l_key, p_key), cnt in self.path_counts_by_l_parity.items()
                if cnt > 0
            }
            out = {}
        elif concatenate_paths:
            path_parts = {
                int(l): []
                for l in range(self.max_l + 1)
            }
            out = {}
        elif path_preserving and carrier_aware:
            # path_preserving + both: each (l, p) slot has its OWN path
            # accumulator with width n_paths_for_(l,p) * channels.
            out: Dict[Tuple[int, int], torch.Tensor] = {
                (int(l_key), int(p_key)): sample.new_zeros(
                    *batch_shape, int(cnt) * self.channels, 2 * int(l_key) + 1,
                )
                for (l_key, p_key), cnt in self.path_counts_by_l_parity.items()
                if cnt > 0
            }
        elif path_preserving:
            out: Dict[int, torch.Tensor] = {
                l: sample.new_zeros(
                    *batch_shape,
                    int(self.path_counts_by_l.get(l, 0)) * self.channels,
                    2 * l + 1,
                )
                for l in range(self.max_l + 1)
            }
        elif carrier_aware:
            out = {
                (int(l_key), int(p_key)): sample.new_zeros(
                    *batch_shape, self.channels, 2 * int(l_key) + 1,
                )
                for (l_key, p_key), cnt in self.path_counts_by_l_parity.items()
                if cnt > 0
            }
        else:
            out = {
                l: sample.new_zeros(*batch_shape, self.channels, 2 * l + 1)
                for l in range(self.max_l + 1)
            }

        def scaled_contributions():
            if self.group_paths_by_input_pair:
                path_scales = self.path_norm.to(
                    device=device, dtype=dtype,
                ) * (
                    1.0 + self.path_log_scales.tanh()
                ).to(device=device, dtype=dtype)
                for group_idx, (l1, l2, segments) in enumerate(
                    self._path_groups
                ):
                    if l1 not in x1 or l2 not in x2:
                        for path_idx, l3, _start, _stop in segments:
                            yield path_idx, l3, None
                        continue
                    a = x1[l1]
                    b = x2[l2].to(device=a.device, dtype=a.dtype)
                    if a.shape[-2] != self.channels:
                        raise ValueError(
                            f"x1[{l1}] has channel dim {a.shape[-2]}, "
                            f"expected {self.channels}"
                        )
                    if b.shape[-2] == 1:
                        b = b.expand(
                            *a.shape[:-2], self.channels, b.shape[-1],
                        )
                    elif b.shape[-2] != self.channels:
                        raise ValueError(
                            f"x2[{l2}] has channel dim {b.shape[-2]}, "
                            f"expected 1 or {self.channels}"
                        )
                    packed_cg = self._packed_group_cg(
                        group_idx,
                        device=a.device,
                        dtype=a.dtype,
                    )
                    packed = torch.einsum(
                        "...ci,...cj,ijp->...cp", a, b, packed_cg,
                    )
                    output_path_index = (
                        self._packed_group_output_path_index(
                            group_idx,
                            device=a.device,
                        )
                    )
                    if gates is not None:
                        packed = packed * gates.index_select(
                            -2, output_path_index,
                        ).movedim(-1, -2)
                    packed = packed * path_scales.index_select(
                        0, output_path_index,
                    )
                    for path_idx, l3, start, stop in segments:
                        contrib = packed[..., int(start): int(stop)]
                        yield path_idx, l3, contrib
                return

            for path_idx, (l1, l2, l3) in enumerate(self.paths):
                if l1 not in x1 or l2 not in x2:
                    yield path_idx, l3, None
                    continue
                a = x1[l1]
                b = x2[l2].to(device=a.device, dtype=a.dtype)
                if a.shape[-2] != self.channels:
                    raise ValueError(
                        f"x1[{l1}] has channel dim {a.shape[-2]}, "
                        f"expected {self.channels}"
                    )
                if b.shape[-2] == 1:
                    b = b.expand(
                        *a.shape[:-2], self.channels, b.shape[-1],
                    )
                elif b.shape[-2] != self.channels:
                    raise ValueError(
                        f"x2[{l2}] has channel dim {b.shape[-2]}, "
                        f"expected 1 or {self.channels}"
                    )
                cg = self.get_buffer(f"cg_{path_idx}").to(
                    device=a.device, dtype=a.dtype,
                )
                contrib = torch.einsum(
                    "...ci,...cj,ijk->...ck", a, b, cg,
                )
                if gates is not None:
                    contrib = (
                        contrib * gates[..., path_idx, :].unsqueeze(-1)
                    )
                scale = (
                    self.path_norm[path_idx].to(
                        device=a.device, dtype=a.dtype,
                    )
                    * (
                        1.0 + self.path_log_scales[path_idx].tanh()
                    ).to(device=a.device, dtype=a.dtype)
                )
                yield path_idx, l3, scale * contrib

        for path_idx, l3, scaled in scaled_contributions():
            if scaled is None:
                if concatenate_paths:
                    key = (
                        (int(l3), int(self.path_output_parities[path_idx]))
                        if carrier_aware
                        else int(l3)
                    )
                    path_parts[key].append(
                        sample.new_zeros(
                            *batch_shape, self.channels, 2 * int(l3) + 1,
                        )
                    )
                continue
            if concatenate_paths:
                key = (
                    (int(l3), int(self.path_output_parities[path_idx]))
                    if carrier_aware
                    else int(l3)
                )
                path_parts[key].append(scaled)
            elif path_preserving and carrier_aware:
                key = (int(l3), int(self.path_output_parities[path_idx]))
                c0 = int(self.path_offsets_by_parity[path_idx]) * self.channels
                c1 = c0 + self.channels
                out[key][..., c0:c1, :] = out[key][..., c0:c1, :] + scaled
            elif path_preserving:
                c0 = int(self.path_offsets[path_idx]) * self.channels
                c1 = c0 + self.channels
                out[l3][..., c0:c1, :] = out[l3][..., c0:c1, :] + scaled
            elif carrier_aware:
                key = (int(l3), int(self.path_output_parities[path_idx]))
                out[key] = out[key] + scaled
            else:
                out[l3] = out[l3] + scaled
        if concatenate_paths:
            return {
                key: (
                    torch.cat(parts, dim=-2)
                    if parts
                    else sample.new_zeros(
                        *batch_shape, 0, 2 * int(key) + 1,
                    )
                )
                for key, parts in path_parts.items()
            }
        return out


def _irrep_total_dim(channels: int, lmax: int) -> int:
    return int(channels) * sum(2 * l + 1 for l in range(int(lmax) + 1))


def _split_flat_irreps(x: torch.Tensor, channels: int, lmax: int) -> Dict[int, torch.Tensor]:
    channels = int(channels)
    lmax = int(lmax)
    out: Dict[int, torch.Tensor] = {}
    offset = 0
    for l in range(lmax + 1):
        width = channels * (2 * l + 1)
        out[l] = x[..., offset : offset + width].reshape(*x.shape[:-1], channels, 2 * l + 1)
        offset += width
    if offset != x.shape[-1]:
        raise ValueError(f"Flat SO3 width mismatch: expected {offset}, got {x.shape[-1]}")
    return out


def _merge_flat_irreps(blocks: Dict[int, torch.Tensor], channels: int, lmax: int) -> torch.Tensor:
    return torch.cat(
        [blocks[l].reshape(*blocks[l].shape[:-2], int(channels) * (2 * l + 1)) for l in range(int(lmax) + 1)],
        dim=-1,
    )


# =============================================================================
# Carrier-aware utilities (for both-parity LmaxExpansion / post-MP)
# =============================================================================
# A "carrier" is a (l, parity) pair. The default backbone uses canonical
# carriers only (parity = (-1)^l per l), which is equivalent to indexing by
# just ``l``. The expansion layer + post-MP need to carry BOTH
# parities per l, so we add a parallel set of utilities keyed by ``(l, p)``.

Carrier = Tuple[int, int]


def _carrier_key(l: int, p: int) -> str:
    """Stable ``ParameterDict`` key for a ``(l, parity)`` carrier.

    Encodes the sign of ``parity`` as ``'p'`` (+1) or ``'n'`` (-1) to keep
    the key valid as a Python identifier (``nn.ParameterDict`` does not
    accept e.g. ``"l1_-1"``).
    """
    return f"l{int(l)}_{'p' if int(p) > 0 else 'n'}"


def carrier_total_dim(carriers: List[Carrier], channels: int) -> int:
    """Total trailing-dim width when ``carriers`` are packed into a flat tensor
    with ``channels`` channels each."""
    return int(channels) * sum(2 * int(l) + 1 for l, _ in carriers)


def make_o3_carriers(
    max_l: int,
    *,
    include_l0_opposite: bool = False,
) -> List[Carrier]:
    """Generate the canonical O(3) carrier list for ``l ∈ 0..max_l``.

    Order: by ``l`` ascending, then canonical (``(-1)^l``) before opposite
    (``(-1)^(l+1)``) within each ``l``. This is the deterministic order
    used by every carrier-aware module at the backbone↔expansion boundary.

    By default ``(0, -1)`` is omitted because no canonical-only TP path
    produces it (no odd ``l1+l2+0`` triples). Pass
    ``include_l0_opposite=True`` to force-include it for explicit testing.
    """
    out: List[Carrier] = []
    for l in range(int(max_l) + 1):
        cp = 1 if l % 2 == 0 else -1
        out.append((int(l), int(cp)))
        if l > 0 or include_l0_opposite:
            out.append((int(l), int(-cp)))
    return out


def _split_carrier_flat(
    x: torch.Tensor,
    carriers: List[Carrier],
    channels: int,
) -> Dict[Carrier, torch.Tensor]:
    """Split a flat tensor into per-``(l, p)`` blocks following ``carriers`` order.

    Each carrier ``(l, p)`` consumes ``channels * (2l+1)`` columns from the
    trailing dim. The split is strict — the caller's carrier list determines
    which slots exist and how the columns are partitioned.
    """
    channels = int(channels)
    out: Dict[Carrier, torch.Tensor] = {}
    offset = 0
    for l, p in carriers:
        l = int(l)
        p = int(p)
        width = channels * (2 * l + 1)
        out[(l, p)] = x[..., offset : offset + width].reshape(
            *x.shape[:-1], channels, 2 * l + 1,
        )
        offset += width
    if offset != x.shape[-1]:
        raise ValueError(
            f"Carrier flat width mismatch: expected {offset} columns for "
            f"carriers={carriers} × channels={channels}, got {x.shape[-1]}"
        )
    return out


def _merge_carrier_flat(
    blocks: Dict[Carrier, torch.Tensor],
    carriers: List[Carrier],
    channels: int,
) -> torch.Tensor:
    """Inverse of :func:`_split_carrier_flat`. Missing carriers are zero-filled
    so the resulting flat layout is consistent regardless of which keys
    happened to be populated in ``blocks``.
    """
    channels = int(channels)
    sample = next(iter(blocks.values()), None)
    if sample is None:
        raise ValueError("_merge_carrier_flat: blocks dict is empty")
    batch_shape = sample.shape[:-2]
    parts: List[torch.Tensor] = []
    for l, p in carriers:
        l = int(l)
        p = int(p)
        width = channels * (2 * l + 1)
        block = blocks.get((l, p))
        if block is None:
            parts.append(sample.new_zeros(*batch_shape, width))
        else:
            parts.append(block.reshape(*block.shape[:-2], width))
    return torch.cat(parts, dim=-1)


class PathParityAwareLinearSO3(nn.Module):
    """Per-``(l, parity)`` equivariant Linear.

    Drop-in sibling of :class:`PathPreservingLinearSO3` keyed by
    ``(l, parity)`` carriers instead of just ``l``. For each carrier with
    ``in_channels_for_carrier > 0`` a separate
    ``(out_channels, in_channels_for_carrier)`` weight matrix acts on the
    channel axis only — the ``(2l+1)`` representation index and the parity
    slot are both untouched. So SO(3) rotation AND O(3) inversion
    equivariance are preserved slot-by-slot.

    Returns a ``{(l, p): tensor}`` dict — caller decides whether to merge
    back to a flat tensor via :func:`_merge_carrier_flat`.
    """

    def __init__(
        self,
        in_channels_by_carrier: Dict[Carrier, int],
        out_channels: int,
    ):
        super().__init__()
        self.in_channels_by_carrier: Dict[Carrier, int] = {
            (int(l), int(p)): int(c) for (l, p), c in in_channels_by_carrier.items()
        }
        self.out_channels = int(out_channels)
        self.weights = nn.ParameterDict()
        for (l, p), in_channels in self.in_channels_by_carrier.items():
            weight = nn.Parameter(torch.empty(self.out_channels, int(in_channels)))
            if int(in_channels) > 0:
                # Match PathPreservingLinearSO3's init (unit-output-variance
                # when inputs have unit variance).
                nn.init.normal_(
                    weight, mean=0.0, std=1.0 / math.sqrt(float(in_channels)),
                )
            else:
                nn.init.zeros_(weight)
            self.weights[_carrier_key(l, p)] = weight

    def forward(
        self,
        blocks: Dict[Carrier, torch.Tensor],
    ) -> Dict[Carrier, torch.Tensor]:
        out: Dict[Carrier, torch.Tensor] = {}
        sample = next(iter(blocks.values()), None)
        if sample is None:
            return out
        for (l, p), in_channels in self.in_channels_by_carrier.items():
            if int(in_channels) == 0:
                continue
            block = blocks.get((l, p))
            if block is None or block.shape[-2] == 0:
                # Slot empty in this forward — emit zeros so carrier-aware
                # downstream consumers always see the slot.
                out[(l, p)] = sample.new_zeros(
                    *sample.shape[:-2], self.out_channels, 2 * l + 1,
                )
                continue
            w = self.weights[_carrier_key(l, p)].to(
                device=block.device, dtype=block.dtype,
            )
            out[(l, p)] = torch.einsum("...ki,ok->...oi", block, w)
        return out


class ParityAwareEquivariantRMSNorm(nn.Module):
    """Per-``(l, parity)`` carrier RMS norm.

    Parity-extended sibling of :class:`EquivariantRMSNorm`: one learnable
    γ scalar per carrier; divides each ``(l, p)`` block by its own RMS
    over the ``(channels, 2l+1)`` dims. Equivariance-safe (the RMS is a
    rotation- and parity-invariant scalar).
    """

    def __init__(
        self,
        carriers: List[Carrier],
        eps: float = 1e-5,
    ):
        super().__init__()
        self.carriers: List[Carrier] = [(int(l), int(p)) for l, p in carriers]
        self.eps = float(eps)
        self.scale = nn.Parameter(torch.ones(len(self.carriers)))

    def forward(
        self,
        blocks: Dict[Carrier, torch.Tensor],
    ) -> Dict[Carrier, torch.Tensor]:
        out: Dict[Carrier, torch.Tensor] = {}
        for i, (l, p) in enumerate(self.carriers):
            block = blocks.get((l, p))
            if block is None:
                continue
            rms = (
                block.pow(2).mean(dim=(-2, -1), keepdim=True)
                .clamp_min(self.eps).sqrt()
            )
            gamma = self.scale[i].to(device=block.device, dtype=block.dtype)
            out[(l, p)] = block / rms * gamma
        return out


class ParityAwareEquivariantGraphNorm(nn.Module):
    """DeepH/MACE-style graph norm for explicit ``(l, parity)`` carriers.

    The graph mean is shared across rows *and multiplicity channels*, exactly
    matching ``e3LayerNorm``'s ``scatter(...).mean(dim=1) / degree`` scope.
    Only ``l=0`` carriers are divided by a graph RMS.  Non-scalar carrier
    magnitudes are retained after centering; affine weights act only on the
    multiplicity axis, and only the true scalar ``(0,+1)`` receives a bias.
    """

    def __init__(
        self,
        carriers: List[Carrier],
        channels: int,
        eps: float = 1e-5,
    ):
        super().__init__()
        self.carriers: List[Carrier] = [(int(l), int(p)) for l, p in carriers]
        self.channels = int(channels)
        self.eps = float(eps)
        self.scale = nn.Parameter(
            torch.ones(len(self.carriers), self.channels)
        )
        self.bias_0e = nn.Parameter(torch.zeros(self.channels))

    def forward(
        self,
        blocks: Dict[Carrier, torch.Tensor],
    ) -> Dict[Carrier, torch.Tensor]:
        out: Dict[Carrier, torch.Tensor] = {}
        for i, (l, p) in enumerate(self.carriers):
            block = blocks.get((l, p))
            if block is None:
                continue
            if block.shape[0] == 0:
                out[(l, p)] = block
                continue
            centred = block - block.mean(dim=(0, 1), keepdim=True)
            if int(l) == 0:
                # Full O(3) introduces a pseudoscalar 0o carrier that is
                # exactly zero before the second edge update.  ``sqrt(x)``
                # has an infinite derivative at x=0, so adding epsilon only
                # *after* sqrt keeps the forward finite but produces NaN
                # gradients.  Standard RMS stabilisation under the square
                # root is indistinguishable away from zero and keeps the
                # zero-carrier backward finite.
                graph_rms = (
                    centred.pow(2).mean() + self.eps * self.eps
                ).sqrt()
                centred = centred / graph_rms
            scale = self.scale[i].to(
                device=block.device, dtype=block.dtype,
            ).view(1, -1, 1)
            value = centred * scale
            if int(l) == 0 and int(p) > 0:
                value = value + self.bias_0e.to(
                    device=block.device, dtype=block.dtype,
                ).view(1, -1, 1)
            out[(l, p)] = value
        return out


def _so3_flat_to_pure_u_features(x: torch.Tensor, channels: int, lmax: int) -> torch.Tensor:
    blocks = _split_flat_irreps(x, int(channels), int(lmax))
    return torch.cat([blocks[l] for l in range(int(lmax) + 1)], dim=-1)


def _natural_irreps(lmax: int) -> o3.Irreps:
    return o3.Irreps(" + ".join(f"1x{l}{'e' if l % 2 == 0 else 'o'}" for l in range(int(lmax) + 1)))


def _single_l_irreps(l: int) -> o3.Irreps:
    l = int(l)
    return o3.Irreps(f"1x{l}{'e' if l % 2 == 0 else 'o'}")


# _mace_wigner_nj and _mace_u_matrix_real are adapted from mace/tools/cg.py of MACE (Ilyes Batatia), which is based on e3nn (Mario Geiger).
# MIT License: LICENSES/MACE-MIT.txt, LICENSES/e3nn-MIT.txt
def _mace_wigner_nj(
    irrepss: List[o3.Irreps],
    normalization: str = "component",
    filter_ir_mid=None,
    dtype=None,
):
    irrepss = [o3.Irreps(irreps) for irreps in irrepss]
    if filter_ir_mid is not None:
        filter_ir_mid = [o3.Irrep(ir) for ir in filter_ir_mid]

    if len(irrepss) == 1:
        (irreps,) = irrepss
        ret = []
        eye = torch.eye(irreps.dim, dtype=dtype)
        i = 0
        for mul, ir in irreps:
            for _ in range(mul):
                sl = slice(i, i + ir.dim)
                ret += [(ir, _INPUT(0, sl.start, sl.stop), eye[sl])]
                i += ir.dim
        return ret

    *irrepss_left, irreps_right = irrepss
    ret = []
    for ir_left, path_left, c_left in _mace_wigner_nj(
        irrepss_left,
        normalization=normalization,
        filter_ir_mid=filter_ir_mid,
        dtype=dtype,
    ):
        i = 0
        for mul, ir in irreps_right:
            for ir_out in ir_left * ir:
                if filter_ir_mid is not None and ir_out not in filter_ir_mid:
                    continue
                c = o3.wigner_3j(ir_out.l, ir_left.l, ir.l, dtype=dtype)
                if normalization == "component":
                    c = c * (ir_out.dim ** 0.5)
                elif normalization == "norm":
                    c = c * (ir_left.dim ** 0.5) * (ir.dim ** 0.5)
                c = torch.einsum("jk,ijl->ikl", c_left.flatten(1), c)
                c = c.reshape(ir_out.dim, *(irreps.dim for irreps in irrepss_left), ir.dim)
                for u in range(mul):
                    e = torch.zeros(
                        ir_out.dim,
                        *(irreps.dim for irreps in irrepss_left),
                        irreps_right.dim,
                        dtype=dtype,
                    )
                    sl = slice(i + u * ir.dim, i + (u + 1) * ir.dim)
                    e[..., sl] = c
                    ret += [
                        (
                            ir_out,
                            _TP(
                                op=(ir_left, ir, ir_out),
                                args=(path_left, _INPUT(len(irrepss_left), sl.start, sl.stop)),
                            ),
                            e,
                        )
                    ]
            i += mul * ir.dim
    return sorted(ret, key=lambda x: x[0])


def _mace_u_matrix_real(
    irreps_in: Union[str, o3.Irreps],
    irreps_out: Union[str, o3.Irreps],
    correlation: int,
    normalization: str = "component",
    filter_ir_mid=None,
    dtype=None,
) -> torch.Tensor:
    irreps_out = o3.Irreps(irreps_out)
    irrepss = [o3.Irreps(irreps_in)] * int(correlation)
    if int(correlation) == 4:
        filter_ir_mid = [(i, 1 if i % 2 == 0 else -1) for i in range(12)]
    wigners = _mace_wigner_nj(irrepss, normalization, filter_ir_mid, dtype)
    current_ir = wigners[0][0]
    out = []
    stack = torch.tensor([], dtype=dtype)
    for ir, _, base_o3 in wigners:
        if ir in irreps_out and ir == current_ir:
            stack = torch.cat((stack, base_o3.squeeze().unsqueeze(-1)), dim=-1)
            last_ir = current_ir
        elif ir in irreps_out and ir != current_ir:
            if len(stack) != 0:
                out += [last_ir, stack]
            stack = base_o3.squeeze().unsqueeze(-1)
            current_ir, last_ir = ir, ir
        else:
            current_ir = ir
    try:
        out += [last_ir, stack]
    except UnboundLocalError:
        first_dim = irreps_out.dim
        if first_dim != 1:
            size = [first_dim] + [o3.Irreps(irreps_in).dim] * int(correlation) + [1]
        else:
            size = [o3.Irreps(irreps_in).dim] * int(correlation) + [1]
        out = [str(irreps_out)[:-2], torch.zeros(size, dtype=dtype)]
    return out[-1].contiguous()


@lru_cache(maxsize=None)
def _standalone_ictd_so3_coupled_basis(
    lmax: int,
    correlation: int,
    irrep_normalization: str,
    dtype_name: str,
) -> Tuple[Tuple[int, int, torch.Tensor], ...]:
    if dtype_name == "float64":
        dtype = torch.float64
    elif dtype_name == "float32":
        dtype = torch.float32
    else:
        raise ValueError(f"Unsupported dtype_name={dtype_name!r}")
    lmax = int(lmax)
    correlation = int(correlation)
    if correlation < 1:
        raise ValueError(f"correlation must be >= 1, got {correlation}")
    dim = sum(2 * l + 1 for l in range(lmax + 1))
    starts: Dict[int, int] = {}
    offset = 0
    for l in range(lmax + 1):
        starts[l] = offset
        offset += 2 * l + 1

    basis: List[Tuple[int, int, torch.Tensor]] = []
    eye = torch.eye(dim, dtype=dtype)
    for l in range(lmax + 1):
        start = starts[l]
        stop = start + 2 * l + 1
        basis.append((l, _canonical_orbital_parity(l), eye[start:stop].contiguous()))
    if correlation == 1:
        return tuple(basis)

    for _order in range(2, correlation + 1):
        next_basis: List[Tuple[int, int, torch.Tensor]] = []
        for l_left, p_left, left_tensor in basis:
            left_tensor = left_tensor.to(dtype=dtype)
            for l_right in range(lmax + 1):
                right_start = starts[l_right]
                right_stop = right_start + 2 * l_right + 1
                for l_out in range(abs(l_left - l_right), l_left + l_right + 1):
                    p_out = int(p_left) * _canonical_orbital_parity(l_right)
                    cg = _integer_orbital_cg_cpu_f64(
                        int(l_left),
                        int(l_right),
                        int(l_out),
                        str(irrep_normalization),
                    ).to(dtype=dtype)
                    flat_left = left_tensor.reshape(2 * l_left + 1, -1)
                    coupled = torch.einsum("ar,abq->qrb", flat_left, cg)
                    full = torch.zeros(
                        2 * l_out + 1,
                        flat_left.shape[1],
                        dim,
                        dtype=dtype,
                    )
                    full[:, :, right_start:right_stop] = coupled
                    full = full.reshape(2 * l_out + 1, *left_tensor.shape[1:], dim)
                    next_basis.append((l_out, p_out, full.contiguous()))
        basis = sorted(next_basis, key=lambda item: (item[0], item[1]))
    return tuple(basis)


@lru_cache(maxsize=None)
def _standalone_ictd_u_matrix_so3_cached(
    lmax: int,
    output_l: int,
    correlation: int,
    irrep_normalization: str,
    dtype_name: str,
) -> torch.Tensor:
    basis = _standalone_ictd_so3_coupled_basis(
        int(lmax),
        int(correlation),
        str(irrep_normalization),
        str(dtype_name),
    )
    target_parity = _canonical_orbital_parity(int(output_l))
    tensors = [
        tensor
        for l_out, parity, tensor in basis
        if int(l_out) == int(output_l) and int(parity) == int(target_parity)
    ]
    dim = sum(2 * l + 1 for l in range(int(lmax) + 1))
    dtype = torch.float64 if dtype_name == "float64" else torch.float32
    if not tensors:
        if int(output_l) == 0:
            return torch.zeros(*([dim] * int(correlation)), 1, dtype=dtype)
        return torch.zeros(2 * int(output_l) + 1, *([dim] * int(correlation)), 1, dtype=dtype)
    if int(output_l) == 0:
        tensors = [tensor.squeeze(0) for tensor in tensors]
    return torch.stack(tensors, dim=-1).contiguous()


def standalone_ictd_u_matrix_so3(
    *,
    lmax: int,
    output_l: int,
    correlation: int,
    irrep_normalization: str = "component",
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    dtype = torch.get_default_dtype() if dtype is None else dtype
    dtype_name = "float64" if dtype == torch.float64 else "float32"
    return _standalone_ictd_u_matrix_so3_cached(
        int(lmax),
        int(output_l),
        int(correlation),
        str(irrep_normalization),
        dtype_name,
    )


class StandaloneICTDPureUContraction(nn.Module):
    """Symmetric contraction over standalone ICTC U tensors, adapted from mace/modules/symmetric_contraction.py of MACE (Ilyes Batatia).

    MIT License: LICENSES/MACE-MIT.txt
    """

    def __init__(
        self,
        *,
        u_tensors: Dict[int, torch.Tensor],
        output_l: int,
        num_elements: int,
        num_features: int,
    ):
        super().__init__()
        self.output_l = int(output_l)
        self.correlation = int(max(u_tensors))
        self.num_elements = int(num_elements)
        self.num_features = int(num_features)
        for nu in range(1, self.correlation + 1):
            self.register_buffer(f"U_matrix_{nu}", u_tensors[nu].contiguous())

        self.contractions_weighting = nn.ModuleList()
        self.contractions_features = nn.ModuleList()
        self.weights = nn.ParameterList([])

        for i in range(self.correlation, 0, -1):
            u_i = self.U_tensors(i)
            num_params = u_i.size()[-1]
            num_equivariance = 2 * self.output_l + 1
            num_ell = u_i.size()[-2]

            if i == self.correlation:
                parse_subscript_main = (
                    [_CONTRACTION_ALPHABET[j] for j in range(i + min(self.output_l, 1) - 1)]
                    + ["ik,ekc,bci,be -> bc"]
                    + [_CONTRACTION_ALPHABET[j] for j in range(i + min(self.output_l, 1) - 1)]
                )
                graph_module_main = torch.fx.symbolic_trace(
                    lambda x, y, w, z: torch.einsum("".join(parse_subscript_main), x, y, w, z)
                )
                self.graph_opt_main = opt_einsum_fx.optimize_einsums_full(
                    model=graph_module_main,
                    example_inputs=(
                        torch.randn([num_equivariance] + [num_ell] * i + [num_params]).squeeze(0),
                        torch.randn((self.num_elements, num_params, self.num_features)),
                        torch.randn((_CONTRACTION_BATCH_EXAMPLE, self.num_features, num_ell)),
                        torch.randn((_CONTRACTION_BATCH_EXAMPLE, self.num_elements)),
                    ),
                )
                self.weights_max = nn.Parameter(
                    torch.randn((self.num_elements, num_params, self.num_features)) / max(num_params, 1)
                )
            else:
                parse_subscript_weighting = (
                    [_CONTRACTION_ALPHABET[j] for j in range(i + min(self.output_l, 1))]
                    + ["k,ekc,be->bc"]
                    + [_CONTRACTION_ALPHABET[j] for j in range(i + min(self.output_l, 1))]
                )
                parse_subscript_features = (
                    ["bc"]
                    + [_CONTRACTION_ALPHABET[j] for j in range(i - 1 + min(self.output_l, 1))]
                    + ["i,bci->bc"]
                    + [_CONTRACTION_ALPHABET[j] for j in range(i - 1 + min(self.output_l, 1))]
                )
                graph_module_weighting = torch.fx.symbolic_trace(
                    lambda x, y, z: torch.einsum("".join(parse_subscript_weighting), x, y, z)
                )
                graph_module_features = torch.fx.symbolic_trace(
                    lambda x, y: torch.einsum("".join(parse_subscript_features), x, y)
                )
                self.contractions_weighting.append(
                    opt_einsum_fx.optimize_einsums_full(
                        model=graph_module_weighting,
                        example_inputs=(
                            torch.randn([num_equivariance] + [num_ell] * i + [num_params]).squeeze(0),
                            torch.randn((self.num_elements, num_params, self.num_features)),
                            torch.randn((_CONTRACTION_BATCH_EXAMPLE, self.num_elements)),
                        ),
                    )
                )
                self.contractions_features.append(
                    opt_einsum_fx.optimize_einsums_full(
                        model=graph_module_features,
                        example_inputs=(
                            torch.randn(
                                [_CONTRACTION_BATCH_EXAMPLE, self.num_features, num_equivariance]
                                + [num_ell] * i
                            ).squeeze(2),
                            torch.randn((_CONTRACTION_BATCH_EXAMPLE, self.num_features, num_ell)),
                        ),
                    )
                )
                self.weights.append(
                    nn.Parameter(torch.randn((self.num_elements, num_params, self.num_features)) / max(num_params, 1))
                )

    def U_tensors(self, nu: int) -> torch.Tensor:
        return getattr(self, f"U_matrix_{int(nu)}")

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = self.graph_opt_main(self.U_tensors(self.correlation), self.weights_max, x, y)
        for i, (weight, contract_weights, contract_features) in enumerate(
            zip(self.weights, self.contractions_weighting, self.contractions_features)
        ):
            c_tensor = contract_weights(self.U_tensors(self.correlation - i - 1), weight, y)
            c_tensor = c_tensor + out
            out = contract_features(c_tensor, x)
        return out.view(out.shape[0], -1)


class StandaloneEquivariantChannelLinearSO3Rect(nn.Module):
    """Per-l channel linear in the standalone ICTC harmonic basis.

    ``bias=True`` follows the e3nn ``Linear`` contract: a bias is permitted
    only on the invariant ``l=0`` block.  Broadcasting an ordinary channel
    bias over the representation axis of any ``l>0`` block injects a fixed
    laboratory-frame tensor and breaks both rotation and inversion
    equivariance.  The former implementation did exactly that in the NDE
    ``lin_post`` path.
    """

    def __init__(self, in_channels: int, out_channels: int, lmax: int, bias: bool = False):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.lmax = int(lmax)
        self.adapters = nn.ModuleList(
            [
                nn.Linear(
                    self.in_channels,
                    self.out_channels,
                    bias=bool(bias and l == 0),
                )
                for l in range(self.lmax + 1)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        blocks = _split_flat_irreps(x, self.in_channels, self.lmax)
        out_blocks: Dict[int, torch.Tensor] = {}
        for l in range(self.lmax + 1):
            block = blocks[l]
            out_blocks[l] = self.adapters[l](block.transpose(-2, -1)).transpose(-2, -1)
        return _merge_flat_irreps(out_blocks, self.out_channels, self.lmax)


class StandaloneE3NNStyleLinearSO3(nn.Module):
    """e3nn Linear-compatible per-l channel linear for equal SO3 irreps.

    e3nn stores one flat ``weight`` parameter for the instruction list. For
    ``C x 0e + C x 1o + ...`` to itself this is equivalent to one ``C x C``
    channel matrix per ``l`` shared across the ``m`` components.
    """

    def __init__(self, channels: int, lmax: int):
        super().__init__()
        self.channels = int(channels)
        self.lmax = int(lmax)
        self.weight = nn.Parameter(
            torch.randn((self.lmax + 1) * self.channels * self.channels, dtype=torch.get_default_dtype())
        )
        self.register_buffer("bias", torch.empty(0, dtype=torch.get_default_dtype()), persistent=True)
        self.register_buffer(
            "output_mask",
            torch.ones(_irrep_total_dim(self.channels, self.lmax), dtype=torch.get_default_dtype()),
            persistent=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        blocks = _split_flat_irreps(x, self.channels, self.lmax)
        out_blocks: Dict[int, torch.Tensor] = {}
        offset = 0
        path_weight = 1.0 / math.sqrt(float(max(self.channels, 1)))
        for l in range(self.lmax + 1):
            stop = offset + self.channels * self.channels
            weight = self.weight[offset:stop].reshape(self.channels, self.channels).to(
                device=x.device,
                dtype=x.dtype,
            )
            out_blocks[l] = path_weight * torch.einsum("io,nim->nom", weight, blocks[l])
            offset = stop
        out = _merge_flat_irreps(out_blocks, self.channels, self.lmax)
        return out * self.output_mask.to(device=x.device, dtype=x.dtype)


class EquivariantRMSNorm(nn.Module):
    """SO(3)-equivariant RMS-norm.

    For each l, normalizes the per-node feature by the per-l RMS over
    ``(channels, 2l+1)``. Since the Frobenius norm of a representation
    is rotation-invariant, dividing by it is equivariance-safe (we're
    multiplying every component of the l-block by the same scalar).

    A learnable per-l scale ``γ_l`` is applied after normalization.
    No bias — a bias on l > 0 would break parity, and we omit it for
    l = 0 too for uniformity (LayerNorm-like).

    Purpose: caps the forward Lipschitz constant of the bilinear /
    body-order contractions in the backbone. Without RMS-norm, feature
    magnitudes can drift to large values during training, and any
    bilinear op (Pure-U product, fusion gmix) amplifies parameter
    sensitivity quadratically — manifests as "tiny gradient, huge loss
    jump" cliffs in the loss landscape.
    """

    def __init__(self, channels: int, lmax: int, eps: float = 1e-5):
        super().__init__()
        self.channels = int(channels)
        self.lmax = int(lmax)
        self.eps = float(eps)
        self.scale = nn.Parameter(torch.ones(self.lmax + 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        blocks = _split_flat_irreps(x, self.channels, self.lmax)
        out_blocks: Dict[int, torch.Tensor] = {}
        for l in range(self.lmax + 1):
            block = blocks[l]
            rms = (
                block.pow(2).mean(dim=(-2, -1), keepdim=True)
                .clamp_min(self.eps)
                .sqrt()
            )
            gamma = self.scale[l].to(device=block.device, dtype=block.dtype)
            out_blocks[l] = block / rms * gamma
        return _merge_flat_irreps(out_blocks, self.channels, self.lmax)


class EquivariantLayerNorm(nn.Module):
    """SO(3)-equivariant LayerNorm-style norm (hybrid, optional alternative).

    Per-(l, block) RMS (same conservative scope as EquivariantRMSNorm) but
    with per-(l, channel) scale and a per-channel bias on l=0, modelled on
    ``e3nn.nn.BatchNorm(instance=True)``.

    Offers more affine flexibility than the default EquivariantRMSNorm at
    the cost of many more norm parameters. ``--norm hybrid`` of scripts/train_h0.py
    (the default there is ``shared``).
    """

    def __init__(self, channels: int, lmax: int, eps: float = 1e-5):
        super().__init__()
        self.channels = int(channels)
        self.lmax = int(lmax)
        self.eps = float(eps)
        self.scale = nn.Parameter(torch.ones(self.lmax + 1, self.channels))
        self.bias_l0 = nn.Parameter(torch.zeros(self.channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        blocks = _split_flat_irreps(x, self.channels, self.lmax)
        out_blocks: Dict[int, torch.Tensor] = {}
        for l in range(self.lmax + 1):
            block = blocks[l]
            rms = (
                block.pow(2).mean(dim=(-2, -1), keepdim=True)
                .clamp_min(self.eps)
                .sqrt()
            )
            scale = self.scale[l].to(device=block.device, dtype=block.dtype).view(1, -1, 1)
            out = block / rms * scale
            if l == 0:
                bias = self.bias_l0.to(device=block.device, dtype=block.dtype).view(1, -1, 1)
                out = out + bias
            out_blocks[l] = out
        return _merge_flat_irreps(out_blocks, self.channels, self.lmax)


class EquivariantGraphNorm(nn.Module):
    """DeepH-E3-style graph norm that preserves non-scalar magnitudes.

    The existing :class:`EquivariantRMSNorm` normalises every individual
    node/edge and every ``l`` block to unit RMS.  That operation is
    equivariant, but it removes the absolute magnitude of a non-scalar
    feature from the recurrent state.  For Hamiltonian learning that
    magnitude can carry distance, coordination and bond-strength
    information.

    This module follows the normalization scope used by DeepH-E3:

    * centre every irrep over the rows of the current graph;
    * divide only the scalar ``l=0`` block by a graph-wide RMS;
    * retain the centred magnitude for every ``l>0`` block;
    * apply a learned channel scale, plus a bias for ``l=0`` only.

    All reductions produce scalars or tensors transforming in the same
    irrep as the input.  Channel-only affine maps never mix representation
    components, and no bias is applied to ``l>0``.  The operation therefore
    preserves O(3) equivariance (and is compatible with the downstream
    double-cover decoder).

    A model forward processes one structure at a time, so the leading
    dimension is exactly the graph membership used for these statistics.
    """

    def __init__(self, channels: int, lmax: int, eps: float = 1e-5):
        super().__init__()
        self.channels = int(channels)
        self.lmax = int(lmax)
        self.eps = float(eps)
        self.scale = nn.Parameter(torch.ones(self.lmax + 1, self.channels))
        self.bias_l0 = nn.Parameter(torch.zeros(self.channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        blocks = _split_flat_irreps(x, self.channels, self.lmax)
        out_blocks: Dict[int, torch.Tensor] = {}
        for l in range(self.lmax + 1):
            block = blocks[l]
            if block.shape[0] == 0:
                out_blocks[l] = block
                continue

            # Match DeepH/MACE e3LayerNorm exactly: the graph mean is shared
            # across rows AND multiplicity channels, leaving only the irrep
            # component axis.  A per-channel graph mean (the historical
            # implementation here) is equivariant too, but it is a different
            # normalization.
            out = block - block.mean(dim=(0, 1), keepdim=True)
            if l == 0:
                rms = (out.pow(2).mean() + self.eps * self.eps).sqrt()
                out = out / rms

            scale = self.scale[l].to(
                device=block.device, dtype=block.dtype,
            ).view(1, -1, 1)
            out = out * scale
            if l == 0:
                bias = self.bias_l0.to(
                    device=block.device, dtype=block.dtype,
                ).view(1, -1, 1)
                out = out + bias
            out_blocks[l] = out
        return _merge_flat_irreps(out_blocks, self.channels, self.lmax)


def _build_equivariant_norm(
    channels: int,
    lmax: int,
    norm_type: str = "per-l",
) -> "EquivariantRMSNorm | EquivariantLayerNorm | EquivariantGraphNorm":
    """Factory: return the requested equivariant norm module.

    ``norm_type``:
      * ``"per-l"`` (default) — :class:`EquivariantRMSNorm`, per-l scalar scale.
      * ``"hybrid"``           — :class:`EquivariantLayerNorm`, per-(l, c) scale
                                  + l=0 bias.
      * ``"graph"``            — :class:`EquivariantGraphNorm`, graph-level
                                  centering with scalar-only RMS division.
    """
    if norm_type == "hybrid":
        return EquivariantLayerNorm(channels, lmax)
    if norm_type == "graph":
        return EquivariantGraphNorm(channels, lmax)
    if norm_type != "per-l":
        raise ValueError(f"Unsupported equivariant norm: {norm_type!r}")
    return EquivariantRMSNorm(channels, lmax)


class ICTDEdgeUpdateBlock(nn.Module):
    """Equivariant per-edge state update — DeepH-E3 ``EdgeUpdateBlock`` equivalent.

    Maintains an equivariant ``edge_state`` tensor of shape
    ``(n_edges, channels * Σ(2l+1))`` (flat) across MP layers. After
    every interaction layer the caller invokes this block to:

    1. Mix the current ``edge_state`` with the updated source / destination
       node features via per-l channel-mixing Linears.
    2. **Inner TP × bond-SH** (when ``radial_basis`` is provided): re-inject
       fresh bond-direction geometry by contracting the current edge state
       against the bond spherical-harmonic attributes. Static equivariant
       path mixing is followed by an RBF-driven gate per output carrier and
       channel, matching MACE-H/DeepH's ``TP -> multiplicity gate`` order.
    3. Apply :class:`EquivariantRMSNorm` to bound the magnitude of the
       update.
    4. Skip-connect back to the previous ``edge_state``.

    Equivariance: every linear acts only on the channel dim (per l), and
    the TP is CG-correct, so the SO(3) action on the ``(2l+1)``
    representation index is preserved everywhere.

    Without the inner TP, geometric (bond-direction) information only
    enters the edge state indirectly through the node features mixed
    in at each layer — l>0 slots warm up slowly across layers. With the
    inner TP, every layer multiplies the bond SH directly into the edge
    state, matching DeepH-E3's behaviour and shortening the path from
    bond geometry to high-l edge features.
    """

    def __init__(
        self,
        *,
        channels: int,
        lmax: int,
        radial_basis: int | None = None,
        num_elements: int | None = None,
        edge_contraction_order: int = 0,
        fc_hidden: int = 64,
        equivariant_norm: str = "per-l",
        edge_update_mode: str = "multi",
        use_opposite_parity: bool = False,
        use_equivariant_gate: bool = False,
        use_post_linear: bool = False,
        preserve_input_streams: bool = False,
    ):
        super().__init__()
        if edge_update_mode not in {"multi", "no-multi"}:
            raise ValueError(
                "edge_update_mode must be 'multi' or 'no-multi', "
                f"got {edge_update_mode!r}"
            )
        self.edge_update_mode = str(edge_update_mode)
        self.channels = int(channels)
        self.lmax = int(lmax)
        self.use_opposite_parity = bool(use_opposite_parity)
        self.use_equivariant_gate = bool(use_equivariant_gate)
        self.use_post_linear = bool(use_post_linear)
        self.preserve_input_streams = bool(preserve_input_streams)
        if self.use_opposite_parity and edge_contraction_order > 0:
            raise ValueError(
                "ICTDEdgeUpdateBlock(use_opposite_parity=True) does NOT support "
                "multi-body Pure-U (edge_contraction_order > 0) yet — the Pure-U "
                "U-tensor is built for a single canonical-parity carrier list. "
                "Use edge_contraction_order=0 with use_opposite_parity=True, "
                "which is the supported configuration for post-MP layers."
            )
        # Carrier list — drives the layout of every internal per-l / per-(l,p)
        # module. Canonical mode: one carrier per l ((l, (-1)^l)). Full-O(3)
        # mode carries both parities for every l, including the pseudoscalar
        # (0, -1).  A single canonical×bond TP cannot create (0, -1), but a
        # second carrier-aware update can create it from an opposite-parity
        # l>0 state.  Omitting the slot would therefore make a multi-layer
        # O(3) edge chain non-closed under tensor products.
        if self.use_opposite_parity:
            self.carriers: List[Carrier] = make_o3_carriers(
                self.lmax, include_l0_opposite=True,
            )
        else:
            self.carriers = [(l, 1 if l % 2 == 0 else -1) for l in range(self.lmax + 1)]
        # Per-carrier ``(C, C)`` channel-mix Linears for [edge_state, src_node,
        # dst_node]. Canonical mode uses StandaloneE3NNStyleLinearSO3 (the
        # legacy per-l module) to preserve bit-identical behaviour for
        # existing checkpoints/jobs that don't set use_opposite_parity.
        # Opposite-parity mode uses PathParityAwareLinearSO3 with C→C per
        # carrier — same channel-mix-only structure, but indexed by (l, p).
        if self.use_opposite_parity:
            self.lin_edge_c = PathParityAwareLinearSO3(
                in_channels_by_carrier={c: self.channels for c in self.carriers},
                out_channels=self.channels,
            )
            self.lin_src_c = PathParityAwareLinearSO3(
                in_channels_by_carrier={c: self.channels for c in self.carriers},
                out_channels=self.channels,
            )
            self.lin_dst_c = PathParityAwareLinearSO3(
                in_channels_by_carrier={c: self.channels for c in self.carriers},
                out_channels=self.channels,
            )
            self.norm_c = (
                ParityAwareEquivariantGraphNorm(
                    carriers=self.carriers,
                    channels=self.channels,
                )
                if str(equivariant_norm) == "graph"
                else ParityAwareEquivariantRMSNorm(carriers=self.carriers)
            )
        else:
            self.lin_edge = StandaloneE3NNStyleLinearSO3(self.channels, self.lmax)
            self.lin_src = StandaloneE3NNStyleLinearSO3(self.channels, self.lmax)
            self.lin_dst = StandaloneE3NNStyleLinearSO3(self.channels, self.lmax)
            self.norm = _build_equivariant_norm(self.channels, self.lmax, equivariant_norm)
        # Multi-body symmetric contraction on the edge state. Mirrors what
        # ``pure_u_products`` does on node features at every interaction
        # layer — gives the edge state the same many-body expressive
        # power. Indexed by species **pair** (Z_src × num_species + Z_dst),
        # so each bond type has its own multi-body coefficients.
        #
        # Two modes, chosen via ``edge_update_mode``:
        #
        # * ``"multi"`` (default): multi-body Pure-U IS the new edge
        #   state — its ``sc=edge_state`` argument carries the residual
        #   internally and there is no external additive skip. Mirrors
        #   node-side ``pure_u_products``.
        #
        # * ``"no-multi"`` (1+tanh gate): multi-body
        #   Pure-U is disabled on the edge. The edge update is the classic
        #   channel-mix + inner TP + species-pair sc, finished with
        #   ``norm(update) + edge_state`` skip. Node-side multi-body
        #   ``pure_u_products`` is unaffected.
        self.use_multi_body = (
            self.edge_update_mode == "multi"
            and edge_contraction_order > 0
            and num_elements is not None
        )
        if self.use_multi_body:
            self.num_species = int(num_elements)
            product_cls = (
                StandaloneICTDBridgeUProductBasisBlockSO3
                if self.lmax > 3
                else StandaloneICTDPureUProductBasisBlockSO3
            )
            self.edge_pure_u_product = product_cls(
                num_elements=self.num_species * self.num_species,
                channels=self.channels,
                lmax=self.lmax,
                target_lmax=self.lmax,
                correlation=int(edge_contraction_order),
            )
            self.multi_body_pre_norm = _build_equivariant_norm(self.channels, self.lmax, equivariant_norm)
            self.multi_body_post_norm = _build_equivariant_norm(self.channels, self.lmax, equivariant_norm)
            # No gate: Pure-U IS the edge update (mirrors node-side
            # pure_u_products). The self-connection is handled inside the
            # Pure-U product via the ``sc`` argument; no external additive
            # residual or scaling factor is needed.
        # Inner TP × bond-SH path. Mirrors the interaction's TP: each
        # allowed (l1, l2, l3) path writes to its own slice, gated by an
        # RBF-driven scalar filter, then ``message_linear`` collapses the
        # path multiplicities back to ``channels`` per l.
        self.use_inner_tp = radial_basis is not None
        if self.use_inner_tp:
            self.radial_basis = int(radial_basis)
            tp_mode = "both" if self.use_opposite_parity else "canonical"
            self.tp = OrbitalIrrepTensorProduct(
                max_l=self.lmax,
                channels=self.channels,
                path_normalization=False,
                output_parity_modes=tp_mode,
            )
            # Freeze path_log_scales: the RBF-MLP gates already provide
            # per-edge dynamic scaling; a learnable global exp() multiplier
            # on top adds an unbounded degree of freedom that destabilises
            # the edge state. Fixed at exp(0)=1 the TP is still fully
            # expressive via the gates.
            self.tp.path_log_scales.requires_grad_(False)
            # MACE-H's e3ElementWise radial filter acts on the OUTPUT irrep
            # multiplicities after the tensor product.  Emitting one gate per
            # TP-path × channel (the historical implementation) duplicated
            # the same output-carrier role across 111 paths at lmax=5 and
            # dominated the parameter count.  Carrier gates preserve every
            # static TP path in ``tp_message_linear{,_c,_opp_c}`` while using
            # only one dynamic scalar per output multiplicity.
            radial_gate_slots = len(self.carriers) * self.channels
            self.fc = nn.Sequential(
                nn.Linear(self.radial_basis, fc_hidden),
                nn.SiLU(),
                nn.Linear(fc_hidden, fc_hidden),
                nn.SiLU(),
                nn.Linear(fc_hidden, fc_hidden),
                nn.SiLU(),
                nn.Linear(fc_hidden, radial_gate_slots),
            )
            if self.use_opposite_parity:
                stream_factor = 3 if self.preserve_input_streams else 1
                # Canonical input carrier × canonical bond-SH.  The TP's
                # built-in parity labels are exact for this branch.
                self.tp_message_linear_c = PathParityAwareLinearSO3(
                    in_channels_by_carrier={
                        (l, p): stream_factor
                        * int(self.tp.path_counts_by_l_parity.get((l, p), 0))
                        * self.channels
                        for (l, p) in self.carriers
                    },
                    out_channels=self.channels,
                )
                # Opposite input carrier × canonical bond-SH. Numerically the
                # same CG tensors apply, but every output parity is flipped.
                # Keep an independent channel mix because these are distinct
                # O(3) multiplicity spaces (as in DeepH/MACE-H).
                self.tp_message_linear_opp_c = PathParityAwareLinearSO3(
                    in_channels_by_carrier={
                        (l, p): stream_factor * int(
                            self.tp.path_counts_by_l_parity.get((l, -int(p)), 0)
                        ) * self.channels
                        for (l, p) in self.carriers
                    },
                    out_channels=self.channels,
                )
                self.tp_post_linear_c = (
                    PathParityAwareLinearSO3(
                        in_channels_by_carrier={
                            carrier: self.channels for carrier in self.carriers
                        },
                        out_channels=self.channels,
                    )
                    if self.use_post_linear
                    else None
                )
            else:
                stream_factor = 3 if self.preserve_input_streams else 1
                self.tp_message_linear = PathPreservingLinearSO3(
                    in_channels_by_l={
                        l: stream_factor
                        * int(self.tp.path_counts_by_l.get(l, 0))
                        * self.channels
                        for l in range(self.lmax + 1)
                    },
                    out_channels=self.channels,
                    lmax=self.lmax,
                )
                self.tp_post_linear = (
                    StandaloneE3NNStyleLinearSO3(
                        self.channels, self.lmax,
                    )
                    if self.use_post_linear
                    else None
                )
            # DeepH-E3 and MACE-H allocate extra invariant 0e channels in
            # their tensor-product output and use them to gate every
            # non-scalar irrep.  Keep the same information flow without
            # touching the representation axis: gather the path-preserved
            # 0e TP multiplicities, mix only their channel axis, and emit one
            # invariant scalar per gated carrier/channel.  The gate is
            # deliberately separate from the radial filter above: the former
            # depends on equivariant state, while the latter depends only on
            # bond length.
            self.gated_carriers: List[Carrier] = [
                (int(l), int(p)) for l, p in self.carriers if int(l) > 0
            ]
            if self.use_equivariant_gate and self.gated_carriers:
                if self.use_opposite_parity:
                    gate_in_channels = stream_factor * int(
                        self.tp.path_counts_by_l_parity.get((0, 1), 0)
                    ) * self.channels
                else:
                    gate_in_channels = stream_factor * int(
                        self.tp.path_counts_by_l.get(0, 0)
                    ) * self.channels
                if gate_in_channels < 1:
                    raise RuntimeError(
                        "equivariant edge Gate requires at least one 0e "
                        "tensor-product path"
                    )
                self.tp_equivariant_gate = nn.Linear(
                    gate_in_channels,
                    len(self.gated_carriers) * self.channels,
                    bias=False,
                )
            else:
                self.tp_equivariant_gate = None
        # Species-pair self-connection: lets the network specialise the
        # edge update per (Z_src, Z_dst) bond type. DeepH-E3's third
        # contribution on top of the channel-mixes and inner TP.
        self.use_species_pair_sc = num_elements is not None
        if self.use_species_pair_sc:
            if self.use_opposite_parity:
                self.species_pair_sc_c = SpeciesPairAwareLinearSO3Carrier(
                    num_elements=int(num_elements),
                    channels=self.channels,
                    carriers=self.carriers,
                )
            else:
                self.species_pair_sc = SpeciesPairAwareLinearSO3(
                    num_elements=int(num_elements),
                    channels=self.channels,
                    lmax=self.lmax,
                )

    def forward(
        self,
        *,
        node_state_flat: torch.Tensor,
        edge_state_flat: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_attrs: Dict[int, torch.Tensor] | None = None,
        edge_feats: torch.Tensor | None = None,
        z_src: torch.Tensor | None = None,
        z_dst: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Returns the **updated** flat edge state of the same shape.

        ``node_state_flat`` : ``(N_nodes, C * Σ(2l+1))``
        ``edge_state_flat`` : ``(N_edges, C * Σ(2l+1))``
        ``edge_attrs``      : per-l bond spherical harmonics, dict of
                              ``(E, 1, 2l+1)``. Required when the block
                              was built with ``radial_basis`` (inner TP).
        ``edge_feats``      : raw radial-basis features ``(E, radial_basis)``.
                              Required when the block was built with
                              ``radial_basis`` (inner TP).
        ``z_src`` / ``z_dst`` : per-edge compact species indices. Required
                              when the block was built with
                              ``num_elements`` (species-pair sc).
        """
        if edge_src.numel() == 0:
            return edge_state_flat
        if self.use_opposite_parity:
            # Carrier-aware path: edge_state_flat is keyed by carrier list
            # (canonical + opposite).  The first post-backbone layer may
            # receive a canonical-only node state; later layers receive the
            # carrier-aware neighbor aggregation produced by the previous
            # edge layer.  Supporting both layouts is essential: without the
            # cross-edge node feedback, repeatedly multiplying an edge by
            # harmonics of the same bond direction cannot form a pseudoscalar.
            edge_blocks = _split_carrier_flat(edge_state_flat, self.carriers, self.channels)
            canonical_node_width = _irrep_total_dim(self.channels, self.lmax)
            carrier_node_width = carrier_total_dim(self.carriers, self.channels)
            node_blocks_all: Dict[Carrier, torch.Tensor]
            if node_state_flat.shape[-1] == carrier_node_width:
                node_blocks_all = _split_carrier_flat(
                    node_state_flat, self.carriers, self.channels,
                )
            elif node_state_flat.shape[-1] == canonical_node_width:
                node_blocks_canon = _split_flat_irreps(
                    node_state_flat, self.channels, self.lmax,
                )
                node_blocks_all = {}
                for l, p in self.carriers:
                    cp = 1 if l % 2 == 0 else -1
                    if p == cp:
                        node_blocks_all[(l, p)] = node_blocks_canon[l]
                    else:
                        node_blocks_all[(l, p)] = node_state_flat.new_zeros(
                            node_state_flat.shape[0], self.channels, 2 * l + 1,
                        )
            else:
                raise ValueError(
                    "Parity-aware edge update expected node_state_flat width "
                    f"{canonical_node_width} (canonical) or {carrier_node_width} "
                    f"(full O(3)), got {node_state_flat.shape[-1]}"
                )
            src_blocks_c: Dict[Carrier, torch.Tensor] = {}
            dst_blocks_c: Dict[Carrier, torch.Tensor] = {}
            for (l, p) in self.carriers:
                src_blocks_c[(l, p)] = node_blocks_all[(l, p)].index_select(
                    0, edge_src,
                )
                dst_blocks_c[(l, p)] = node_blocks_all[(l, p)].index_select(
                    0, edge_dst,
                )
            mix_edge = self.lin_edge_c(edge_blocks)
            mix_src = self.lin_src_c(src_blocks_c)
            mix_dst = self.lin_dst_c(dst_blocks_c)
            update: Dict[Carrier, torch.Tensor] = {}
            for (l, p) in self.carriers:
                update[(l, p)] = (
                    mix_edge.get((l, p), 0) + mix_src.get((l, p), 0) + mix_dst.get((l, p), 0)
                )
            if self.use_inner_tp:
                if edge_attrs is None or edge_feats is None:
                    raise ValueError(
                        "ICTDEdgeUpdateBlock built with radial_basis but called "
                        "without edge_attrs/edge_feats"
                    )
                # Run the TP separately on canonical and opposite input
                # carriers.  For the opposite branch, relabel (l,p)->(l,-p):
                # the CG numbers depend only on l, while inversion parity is
                # p_input * (-1)^l_bond.  This lets opposite parity propagate
                # across layers and, from the second layer onward, generates
                # the pseudoscalar (0,-1) channel as required for full O(3).
                # DeepH/MACE-H preserve [edge, node_i, node_j] as distinct TP
                # multiplicities. Summing first imposes a rank-C factorisation
                # shared across every CG path. The opt-in path runs the same
                # fixed TP on each stream and concatenates only the multiplicity
                # axis before the learned path collapse.
                tp_input_streams = (
                    (mix_edge, mix_src, mix_dst)
                    if self.preserve_input_streams
                    else (update,)
                )
                tp_out_parts: List[Dict[Carrier, torch.Tensor]] = []
                tp_out_opp_parts: List[Dict[Carrier, torch.Tensor]] = []
                for stream in tp_input_streams:
                    stream_perl: Dict[int, torch.Tensor] = {}
                    stream_perl_opp: Dict[int, torch.Tensor] = {}
                    for l in range(self.lmax + 1):
                        cp = 1 if l % 2 == 0 else -1
                        zero = edge_state_flat.new_zeros(
                            edge_src.shape[0], self.channels, 2 * l + 1,
                        )
                        stream_perl[l] = stream.get((l, cp), zero)
                        stream_perl_opp[l] = stream.get((l, -cp), zero)
                    tp_out_parts.append(
                        self.tp(stream_perl, edge_attrs, path_preserving=True)
                    )
                    raw_opp = self.tp(
                        stream_perl_opp, edge_attrs, path_preserving=True,
                    )
                    tp_out_opp_parts.append(
                        {
                            (int(l), -int(p)): value
                            for (l, p), value in raw_opp.items()
                        }
                    )
                radial_gates = self.fc(edge_feats).to(dtype=edge_state_flat.dtype)
                tp_out = {
                    carrier: torch.cat(
                        [part[carrier] for part in tp_out_parts], dim=-2,
                    )
                    for carrier in tp_out_parts[0]
                }
                tp_msg = self.tp_message_linear_c(tp_out)
                tp_out_opp = {
                    carrier: torch.cat(
                        [part[carrier] for part in tp_out_opp_parts], dim=-2,
                    )
                    for carrier in tp_out_opp_parts[0]
                }
                tp_msg_opp = self.tp_message_linear_opp_c(tp_out_opp)
                equivariant_gates = None
                if self.tp_equivariant_gate is not None:
                    gate_source = tp_out.get((0, 1))
                    if gate_source is None:
                        raise RuntimeError(
                            "full-O(3) edge Gate did not receive its 0e TP carrier"
                        )
                    equivariant_gates = torch.sigmoid(
                        self.tp_equivariant_gate(gate_source.squeeze(-1))
                    ).to(dtype=edge_state_flat.dtype)
                filtered_tp: Dict[Carrier, torch.Tensor] = {}
                for carrier_idx, (l, p) in enumerate(self.carriers):
                    tp_combined = update[(l, p)].new_zeros(
                        update[(l, p)].shape,
                    )
                    if (l, p) in tp_msg:
                        tp_combined = tp_combined + tp_msg[(l, p)]
                    if (l, p) in tp_msg_opp:
                        tp_combined = tp_combined + tp_msg_opp[(l, p)]
                    if self.tp_equivariant_gate is not None:
                        if int(l) == 0:
                            # A parity-even scalar may use an arbitrary scalar
                            # activation; a pseudoscalar must use an odd
                            # activation to preserve inversion covariance.
                            tp_combined = (
                                torch.nn.functional.silu(tp_combined)
                                if int(p) > 0
                                else torch.tanh(tp_combined)
                            )
                        else:
                            assert equivariant_gates is not None
                            gated_idx = self.gated_carriers.index((int(l), int(p)))
                            gate_start_nl = gated_idx * self.channels
                            gate_end_nl = gate_start_nl + self.channels
                            tp_combined = tp_combined * equivariant_gates[
                                ..., gate_start_nl:gate_end_nl
                            ].unsqueeze(-1)
                    gate_start = carrier_idx * self.channels
                    gate_end = gate_start + self.channels
                    carrier_gate = radial_gates[
                        ..., gate_start:gate_end
                    ].unsqueeze(-1)
                    filtered_tp[(l, p)] = tp_combined * carrier_gate
                # MACE-H applies an equivariant Linear after its radial
                # e3ElementWise filter.  Without this map the radial channel
                # basis cannot be remixed until the next edge layer (and the
                # final layer cannot remix it at all before projection).
                if self.tp_post_linear_c is not None:
                    filtered_tp = self.tp_post_linear_c(filtered_tp)
                for l, p in self.carriers:
                    update[(l, p)] = update[(l, p)] + filtered_tp[(l, p)]
            if self.use_species_pair_sc:
                if z_src is None or z_dst is None:
                    raise ValueError(
                        "ICTDEdgeUpdateBlock built with num_elements but called "
                        "without z_src/z_dst"
                    )
                sc_out = self.species_pair_sc_c(edge_blocks, z_src, z_dst)
                for (l, p) in self.carriers:
                    if (l, p) in sc_out:
                        update[(l, p)] = update[(l, p)] + sc_out[(l, p)]
            update = self.norm_c(update)
            # Residual: edge_state_flat + update, per carrier slot
            out_blocks: Dict[Carrier, torch.Tensor] = {}
            for (l, p) in self.carriers:
                out_blocks[(l, p)] = edge_blocks[(l, p)] + update.get(
                    (l, p),
                    edge_blocks[(l, p)].new_zeros(edge_blocks[(l, p)].shape),
                )
            return _merge_carrier_flat(out_blocks, self.carriers, self.channels)
        # === legacy canonical-only path (use_opposite_parity=False) ===
        # Mix the existing edge state in-place (per-l channel-mix).
        mix_edge = self.lin_edge(edge_state_flat)
        # Gather node features at edge endpoints and run them through
        # per-l channel-mix Linears. Indexing on the flat axis is fine
        # because Standalone Linear's per-l split is independent of the
        # batch dimension.
        src_flat = node_state_flat.index_select(0, edge_src)
        dst_flat = node_state_flat.index_select(0, edge_dst)
        mix_src = self.lin_src(src_flat)
        mix_dst = self.lin_dst(dst_flat)
        update = mix_edge + mix_src + mix_dst
        # Inner TP × bond-SH: contract first, collapse static TP paths, then
        # apply the MACE-H-style RBF gate to each output-l multiplicity.
        if self.use_inner_tp:
            if edge_attrs is None or edge_feats is None:
                raise ValueError(
                    "ICTDEdgeUpdateBlock built with radial_basis but called "
                    "without edge_attrs/edge_feats"
                )
            edge_blocks = _split_flat_irreps(edge_state_flat, self.channels, self.lmax)
            radial_gates = self.fc(edge_feats).to(dtype=edge_state_flat.dtype)
            if self.preserve_input_streams:
                tp_parts = [
                    self.tp(
                        _split_flat_irreps(stream, self.channels, self.lmax),
                        edge_attrs,
                        path_preserving=True,
                    )
                    for stream in (mix_edge, mix_src, mix_dst)
                ]
                tp_out = {
                    l: torch.cat([part[l] for part in tp_parts], dim=-2)
                    for l in tp_parts[0]
                }
            else:
                tp_out = self.tp(
                    edge_blocks, edge_attrs, path_preserving=True,
                )
            tp_message = self.tp_message_linear(tp_out)
            tp_blocks = _split_flat_irreps(
                tp_message, self.channels, self.lmax,
            )
            equivariant_gates = None
            if self.tp_equivariant_gate is not None:
                gate_source = tp_out.get(0)
                if gate_source is None:
                    raise RuntimeError(
                        "canonical edge Gate did not receive its 0e TP carrier"
                    )
                equivariant_gates = torch.sigmoid(
                    self.tp_equivariant_gate(gate_source.squeeze(-1))
                ).to(dtype=edge_state_flat.dtype)
                tp_blocks[0] = torch.nn.functional.silu(tp_blocks[0])
            for l in range(self.lmax + 1):
                if int(l) > 0 and equivariant_gates is not None:
                    gated_idx = self.gated_carriers.index(
                        (int(l), _canonical_orbital_parity(int(l)))
                    )
                    gate_start_nl = gated_idx * self.channels
                    gate_end_nl = gate_start_nl + self.channels
                    tp_blocks[l] = tp_blocks[l] * equivariant_gates[
                        ..., gate_start_nl:gate_end_nl
                    ].unsqueeze(-1)
                gate_start = l * self.channels
                gate_end = gate_start + self.channels
                tp_blocks[l] = tp_blocks[l] * radial_gates[
                    ..., gate_start:gate_end
                ].unsqueeze(-1)
            filtered_tp_flat = _merge_flat_irreps(
                tp_blocks, self.channels, self.lmax,
            )
            if self.tp_post_linear is not None:
                filtered_tp_flat = self.tp_post_linear(filtered_tp_flat)
            update = update + filtered_tp_flat
        # Species-pair self-connection: per-bond-type (Z_src, Z_dst)
        # channel-mix on the current edge state.
        if self.use_species_pair_sc:
            if z_src is None or z_dst is None:
                raise ValueError(
                    "ICTDEdgeUpdateBlock built with num_elements but called "
                    "without z_src/z_dst"
                )
            update = update + self.species_pair_sc(edge_state_flat, z_src, z_dst)
        # Multi-body: Pure-U contraction IS the new edge state.
        # Mirrors node-side pure_u_products exactly:
        #   node_feats = pre-normed 2-body aggregation (the ``update``)
        #   sc         = original edge state (self-connection, added inside)
        # Output goes directly to the next layer — no external skip needed
        # because the sc argument already provides the residual path.
        if self.use_multi_body:
            if z_src is None or z_dst is None:
                raise ValueError(
                    "ICTDEdgeUpdateBlock built with edge_contraction_order "
                    "but called without z_src/z_dst"
                )
            pair_idx = z_src * self.num_species + z_dst
            pair_attrs = torch.nn.functional.one_hot(
                pair_idx, num_classes=self.num_species * self.num_species,
            ).to(dtype=edge_state_flat.dtype)
            combined = self.multi_body_pre_norm(update)
            new_edge = self.edge_pure_u_product(combined, edge_state_flat, pair_attrs)
            return self.multi_body_post_norm(new_edge)
        update = self.norm(update)
        return edge_state_flat + update


class PathPreservingLinearSO3(nn.Module):
    """Per-l equivariant Linear with separate input channel counts per l.

    Mirrors MLFF's :class:`PathPreservingLinearSO3` from
    ``pure_cartesian_ictd_fix``. Designed to consume the output of
    :class:`OrbitalIrrepTensorProduct` in path-preserving mode, where
    each output l has ``num_paths_with_l * channels`` channels and the
    network mixes those path multiplicities into a single
    ``out_channels``-wide output per l.

    Equivariance preserved: each l has its own ``(out_channels,
    in_channels_for_l)`` Linear acting on the channel index only; the
    ``(2l+1)`` representation index is untouched.

    Output layout is a flat tensor of shape ``(..., out_channels *
    Σ_l (2l+1))`` matching the convention used by the rest of the
    backbone (compatible with ``_split_flat_irreps`` /
    ``_merge_flat_irreps``).
    """

    def __init__(
        self,
        in_channels_by_l: Dict[int, int],
        out_channels: int,
        lmax: int,
    ):
        super().__init__()
        self.in_channels_by_l: Dict[int, int] = {
            int(k): int(v) for k, v in in_channels_by_l.items()
        }
        self.out_channels = int(out_channels)
        self.lmax = int(lmax)
        self.weights = nn.ParameterDict()
        for l in range(self.lmax + 1):
            in_channels = int(self.in_channels_by_l.get(l, 0))
            weight = nn.Parameter(torch.empty(self.out_channels, in_channels))
            if in_channels > 0:
                # MLFF init: normal(0, 1 / sqrt(in_channels)) so the
                # output channel variance is ~1 when inputs are unit.
                nn.init.normal_(
                    weight, mean=0.0, std=1.0 / math.sqrt(float(in_channels)),
                )
            else:
                nn.init.zeros_(weight)
            self.weights[str(l)] = weight

    def forward(self, blocks: Dict[int, torch.Tensor]) -> torch.Tensor:
        out_blocks: Dict[int, torch.Tensor] = {}
        sample = next(iter(blocks.values()))
        for l in range(self.lmax + 1):
            w = self.weights[str(l)].to(device=sample.device, dtype=sample.dtype)
            block = blocks.get(l)
            if block is None or block.shape[-2] == 0 or w.shape[-1] == 0:
                # Path was empty or unused — emit zeros for this l.
                out_blocks[l] = sample.new_zeros(
                    *sample.shape[:-2], self.out_channels, 2 * l + 1,
                )
                continue
            # block: (..., in_channels_l, 2l+1); w: (out_channels, in_channels_l)
            # → einsum on channel dim, leave (2l+1) untouched.
            out_blocks[l] = torch.einsum("...ki,ok->...oi", block, w)
        return _merge_flat_irreps(out_blocks, self.out_channels, self.lmax)


class SpeciesAwareLinearSO3(nn.Module):
    """Species-conditioned per-l channel linear.

    Mirrors DeepH-E3's ``sc = FullyConnectedTensorProduct(prev,
    species_one_hot)``: every atomic species has its own
    ``(channels, channels)`` mixing matrix per output l, gathered per
    atom from a single ``(num_elements, ...)`` parameter via
    ``index_select``. SO(3) equivariance is preserved trivially —
    weights act only on the channel dim, leaving the ``(2l+1)``
    representation index untouched.
    """

    def __init__(self, num_elements: int, channels: int, lmax: int):
        super().__init__()
        self.num_elements = int(num_elements)
        self.channels = int(channels)
        self.lmax = int(lmax)
        n_per_elem = (self.lmax + 1) * self.channels * self.channels
        # Init each element's weight tile with ``randn`` (std=1), matching
        # ``StandaloneE3NNStyleLinearSO3``. The forward path multiplies
        # by ``path_weight = 1/sqrt(C)``, so the effective output scale
        # is ``x_std`` — preserving signal magnitude. With a compact
        # ``species_list`` (only the species actually in the dataset),
        # each row trains; with the non-compact mode dead rows are
        # untouched but inert.
        self.weight = nn.Parameter(
            torch.randn(self.num_elements, n_per_elem, dtype=torch.get_default_dtype())
        )
        self.register_buffer(
            "output_mask",
            torch.ones(_irrep_total_dim(self.channels, self.lmax), dtype=torch.get_default_dtype()),
            persistent=True,
        )

    def forward(self, x: torch.Tensor, atom_indices: torch.Tensor) -> torch.Tensor:
        """``x``: ``(N_atoms, total_flat_dim)`` — flattened per-atom irrep
        features. ``atom_indices``: ``(N_atoms,)`` long tensor of species
        indices in ``[0, num_elements)``.
        """
        blocks = _split_flat_irreps(x, self.channels, self.lmax)
        # Gather per-atom weights → ``(N, lmax+1, C, C)``. ``index_select``
        # keeps autograd happy and gives O(N C^2) memory.
        per_atom_weight = self.weight.index_select(0, atom_indices)
        per_atom_weight = per_atom_weight.reshape(
            x.shape[0], self.lmax + 1, self.channels, self.channels,
        ).to(device=x.device, dtype=x.dtype)
        out_blocks: Dict[int, torch.Tensor] = {}
        path_weight = 1.0 / math.sqrt(float(max(self.channels, 1)))
        for l in range(self.lmax + 1):
            w_l = per_atom_weight[:, l]  # (N, C, C)
            # out[n, o, m] = sum_i w[n, i, o] * x[n, i, m]   (matches the
            # ``"io,nim->nom"`` convention of ``StandaloneE3NNStyleLinearSO3``)
            out_blocks[l] = path_weight * torch.einsum("nio,nim->nom", w_l, blocks[l])
        out = _merge_flat_irreps(out_blocks, self.channels, self.lmax)
        return out * self.output_mask.to(device=x.device, dtype=x.dtype)


class SpeciesPairAwareLinearSO3Carrier(nn.Module):
    """Species-pair-conditioned per-(l, parity) channel linear for edge features.

    Carrier-aware sibling of :class:`SpeciesPairAwareLinearSO3`: instead of
    one ``(lmax+1, C, C)`` tile per species pair, this owns
    ``(num_carriers, C, C)`` per pair. Used by post-MP layers in the
    both-parity flow where each ``(l, parity)`` slot wants its
    own bond-type-specialised channel mix.

    SO(3) equivariance preserved trivially: weights act on the channel
    dim only. Parity equivariance preserved trivially: each (l, p) slot
    has its OWN weight, so the parity tag goes through unchanged.
    """

    def __init__(
        self,
        num_elements: int,
        channels: int,
        carriers: List[Carrier],
    ):
        super().__init__()
        self.num_elements = int(num_elements)
        self.channels = int(channels)
        self.carriers: List[Carrier] = [(int(l), int(p)) for l, p in carriers]
        n_pairs = self.num_elements * self.num_elements
        n_per_pair = len(self.carriers) * self.channels * self.channels
        # randn init + 1/sqrt(C) path_weight at forward (same as the per-l version).
        self.weight = nn.Parameter(
            torch.randn(n_pairs, n_per_pair, dtype=torch.get_default_dtype())
        )

    def forward(
        self,
        blocks: Dict[Carrier, torch.Tensor],
        z_src: torch.Tensor,
        z_dst: torch.Tensor,
    ) -> Dict[Carrier, torch.Tensor]:
        """``blocks``: ``{(l, p): tensor (E, C, 2l+1)}`` per-edge.
        ``z_src`` / ``z_dst``: ``(E,)`` long tensors of compact species indices.
        Returns ``{(l, p): tensor (E, C, 2l+1)}`` with species-pair channel mix.
        """
        sample = next(iter(blocks.values()), None)
        if sample is None:
            return {}
        n_edges = sample.shape[0]
        pair_idx = z_src * self.num_elements + z_dst
        per_edge_w = self.weight.index_select(0, pair_idx)
        per_edge_w = per_edge_w.reshape(
            n_edges, len(self.carriers), self.channels, self.channels,
        ).to(device=sample.device, dtype=sample.dtype)
        out: Dict[Carrier, torch.Tensor] = {}
        path_weight = 1.0 / math.sqrt(float(max(self.channels, 1)))
        for i, (l, p) in enumerate(self.carriers):
            block = blocks.get((l, p))
            if block is None:
                continue
            w_lp = per_edge_w[:, i]  # (E, C, C)
            out[(l, p)] = path_weight * torch.einsum("nio,nim->nom", w_lp, block)
        return out


class SpeciesPairAwareLinearSO3(nn.Module):
    """Species-pair-conditioned per-l channel linear for edge features.

    Mirrors :class:`SpeciesAwareLinearSO3` but indexes by **ordered pairs**
    ``(Z_src, Z_dst)`` instead of a single atom species. Each species pair
    owns its own ``(lmax+1, C, C)`` weight tile, gathered per edge via
    ``index_select`` on a flat pair index ``z_src * num_elements + z_dst``.

    This is DeepH-E3's species-pair self-connection — letting the network
    specialise the edge update per bond type (e.g. Bi-Te vs Te-Te). With
    ``num_elements^2`` rows the parameter cost is quadratic in the number
    of distinct species; for typical 2-3 species datasets the overhead is
    negligible.

    SO(3) equivariance preserved trivially: weights act only on the
    channel dim per l, never on the ``(2l+1)`` representation index.
    """

    def __init__(self, num_elements: int, channels: int, lmax: int):
        super().__init__()
        self.num_elements = int(num_elements)
        self.channels = int(channels)
        self.lmax = int(lmax)
        n_pairs = self.num_elements * self.num_elements
        n_per_pair = (self.lmax + 1) * self.channels * self.channels
        # Each (Z_src, Z_dst) pair has its own (lmax+1, C, C) weight tile.
        # Init: ``randn`` (std=1) — combined with the ``1/sqrt(C)``
        # path_weight in forward this preserves signal magnitude.
        self.weight = nn.Parameter(
            torch.randn(n_pairs, n_per_pair, dtype=torch.get_default_dtype())
        )
        self.register_buffer(
            "output_mask",
            torch.ones(_irrep_total_dim(self.channels, self.lmax), dtype=torch.get_default_dtype()),
            persistent=True,
        )

    def forward(
        self, x: torch.Tensor, z_src: torch.Tensor, z_dst: torch.Tensor,
    ) -> torch.Tensor:
        """``x`` : ``(E, total_flat_dim)`` flat per-edge irrep features.
        ``z_src`` / ``z_dst`` : ``(E,)`` long tensors of compact species
        indices in ``[0, num_elements)``.
        """
        blocks = _split_flat_irreps(x, self.channels, self.lmax)
        pair_idx = z_src * self.num_elements + z_dst
        per_edge_weight = self.weight.index_select(0, pair_idx)
        per_edge_weight = per_edge_weight.reshape(
            x.shape[0], self.lmax + 1, self.channels, self.channels,
        ).to(device=x.device, dtype=x.dtype)
        out_blocks: Dict[int, torch.Tensor] = {}
        path_weight = 1.0 / math.sqrt(float(max(self.channels, 1)))
        for l in range(self.lmax + 1):
            w_l = per_edge_weight[:, l]  # (E, C, C)
            out_blocks[l] = path_weight * torch.einsum("nio,nim->nom", w_l, blocks[l])
        out = _merge_flat_irreps(out_blocks, self.channels, self.lmax)
        return out * self.output_mask.to(device=x.device, dtype=x.dtype)


class StandaloneICTDPureUSymmetricContractionSO3(nn.Module):
    """Pure ICTC U-matrix symmetric contraction without e3nn or parent imports."""

    def __init__(
        self,
        *,
        num_elements: int,
        channels: int,
        lmax: int,
        target_lmax: int,
        correlation: int = 3,
    ):
        super().__init__()
        self.channels = int(channels)
        self.lmax = int(lmax)
        self.target_lmax = int(target_lmax)
        self.contractions = nn.ModuleList()
        dtype = torch.get_default_dtype()
        for output_l in range(self.target_lmax + 1):
            u_tensors = {
                nu: standalone_ictd_u_matrix_so3(
                    lmax=self.lmax,
                    output_l=output_l,
                    correlation=nu,
                    irrep_normalization="component",
                    dtype=dtype,
                )
                for nu in range(1, int(correlation) + 1)
            }
            self.contractions.append(
                StandaloneICTDPureUContraction(
                    u_tensors=u_tensors,
                    output_l=output_l,
                    num_elements=int(num_elements),
                    num_features=self.channels,
                )
            )

    def forward(self, node_feats: torch.Tensor, node_attrs: torch.Tensor) -> torch.Tensor:
        x = _so3_flat_to_pure_u_features(node_feats, self.channels, self.lmax)
        return torch.cat([contraction(x, node_attrs) for contraction in self.contractions], dim=-1)


class StandaloneICTDBridgeUSymmetricContractionSO3(nn.Module):
    """MACE-style U contraction folded into the ICTC harmonic basis.

    High-l pure ICTC U construction requires many full-CG nullspace solves.  For
    lmax > 3 this becomes prohibitively slow, so this bridge constructs MACE/e3nn
    U tensors and folds the fixed per-l e3nn<->ICTC basis change into those
    tensors once at initialization.
    """

    def __init__(
        self,
        *,
        num_elements: int,
        channels: int,
        lmax: int,
        target_lmax: int,
        correlation: int = 3,
    ):
        super().__init__()
        self.channels = int(channels)
        self.lmax = int(lmax)
        self.target_lmax = int(target_lmax)
        self.contractions = nn.ModuleList()
        dtype = torch.get_default_dtype()
        irreps_in = _natural_irreps(self.lmax)
        for output_l in range(self.target_lmax + 1):
            irreps_out = _single_l_irreps(output_l)
            u_tensors = {
                nu: self._transform_u_tensor(
                    _mace_u_matrix_real(
                        irreps_in=irreps_in,
                        irreps_out=irreps_out,
                        correlation=nu,
                        normalization="component",
                        dtype=dtype,
                    ),
                    output_l=output_l,
                )
                for nu in range(1, int(correlation) + 1)
            }
            self.contractions.append(
                StandaloneICTDPureUContraction(
                    u_tensors=u_tensors,
                    output_l=output_l,
                    num_elements=int(num_elements),
                    num_features=self.channels,
                )
            )

    def _input_q(self, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        return torch.block_diag(
            *[_ictd_to_e3nn_q_cpu_f64(l).to(dtype=dtype, device=device) for l in range(self.lmax + 1)]
        )

    def _transform_u_tensor(self, u_tensor: torch.Tensor, output_l: int) -> torch.Tensor:
        dtype = u_tensor.dtype
        device = u_tensor.device
        q_in = self._input_q(dtype=dtype, device=device)
        output_l = int(output_l)
        nu = int(u_tensor.dim() - 1) if output_l == 0 else int(u_tensor.dim() - 2)
        if output_l == 0:
            if nu == 1:
                return torch.einsum("ai,ip->ap", q_in, u_tensor)
            if nu == 2:
                return torch.einsum("ai,bj,ijp->abp", q_in, q_in, u_tensor)
            if nu == 3:
                return torch.einsum("ai,bj,ck,ijkp->abcp", q_in, q_in, q_in, u_tensor)
        q_out = _ictd_to_e3nn_q_cpu_f64(output_l).to(dtype=dtype, device=device)
        if nu == 1:
            return torch.einsum("ro,ai,oip->rap", q_out, q_in, u_tensor)
        if nu == 2:
            return torch.einsum("ro,ai,bj,oijp->rabp", q_out, q_in, q_in, u_tensor)
        if nu == 3:
            return torch.einsum("ro,ai,bj,ck,oijkp->rabcp", q_out, q_in, q_in, q_in, u_tensor)
        raise NotImplementedError(f"Bridge-U currently supports correlation<=3, got nu={nu}")

    def forward(self, node_feats: torch.Tensor, node_attrs: torch.Tensor) -> torch.Tensor:
        x = _so3_flat_to_pure_u_features(node_feats, self.channels, self.lmax)
        return torch.cat([contraction(x, node_attrs) for contraction in self.contractions], dim=-1)


class StandaloneICTDPureUProductBasisBlockSO3(nn.Module):
    """Standalone version of the pure-U product-basis block used by ICTD-fix."""

    def __init__(
        self,
        *,
        num_elements: int,
        channels: int,
        lmax: int,
        target_lmax: int,
        correlation: int = 3,
    ):
        super().__init__()
        self.channels = int(channels)
        self.lmax = int(lmax)
        self.target_lmax = int(target_lmax)
        self.symmetric_contractions = StandaloneICTDPureUSymmetricContractionSO3(
            num_elements=int(num_elements),
            channels=self.channels,
            lmax=self.lmax,
            target_lmax=self.target_lmax,
            correlation=int(correlation),
        )
        self.linear = StandaloneE3NNStyleLinearSO3(self.channels, self.target_lmax)

    def forward(self, node_feats: torch.Tensor, sc: torch.Tensor | None, node_attrs: torch.Tensor) -> torch.Tensor:
        out = self.linear(self.symmetric_contractions(node_feats, node_attrs))
        if sc is not None:
            if sc.shape[-1] == out.shape[-1]:
                out = out + sc
            elif self.target_lmax == 0 and sc.shape[-1] == self.channels:
                out = out + sc
            elif self.target_lmax == 0:
                out = out + _split_flat_irreps(sc, self.channels, self.lmax)[0].squeeze(-1)
            else:
                raise ValueError(f"Cannot add sc shape {tuple(sc.shape)} to pure-U output {tuple(out.shape)}")
        return out


class StandaloneICTDBridgeUProductBasisBlockSO3(nn.Module):
    """Bridge-U product-basis block for high-l ICTC fusion backbones."""

    def __init__(
        self,
        *,
        num_elements: int,
        channels: int,
        lmax: int,
        target_lmax: int,
        correlation: int = 3,
    ):
        super().__init__()
        self.channels = int(channels)
        self.lmax = int(lmax)
        self.target_lmax = int(target_lmax)
        self.symmetric_contractions = StandaloneICTDBridgeUSymmetricContractionSO3(
            num_elements=int(num_elements),
            channels=self.channels,
            lmax=self.lmax,
            target_lmax=self.target_lmax,
            correlation=int(correlation),
        )
        self.linear = StandaloneE3NNStyleLinearSO3(self.channels, self.target_lmax)

    def forward(self, node_feats: torch.Tensor, sc: torch.Tensor | None, node_attrs: torch.Tensor) -> torch.Tensor:
        out = self.linear(self.symmetric_contractions(node_feats, node_attrs))
        if sc is not None:
            if sc.shape[-1] == out.shape[-1]:
                out = out + sc
            elif self.target_lmax == 0 and sc.shape[-1] == self.channels:
                out = out + sc
            elif self.target_lmax == 0:
                out = out + _split_flat_irreps(sc, self.channels, self.lmax)[0].squeeze(-1)
            else:
                raise ValueError(f"Cannot add sc shape {tuple(sc.shape)} to bridge-U output {tuple(out.shape)}")
        return out


class StandaloneICTDPureUFusionMixBlockSO3(nn.Module):
    """Standalone full-CG ICTC pure-U fusion mix block."""

    def __init__(
        self,
        *,
        num_elements: int,
        in_channels: int,
        hidden_channels: int,
        lmax: int,
        correlation: int = 3,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.hidden_channels = int(hidden_channels)
        self.lmax = int(lmax)
        self.reduce = StandaloneEquivariantChannelLinearSO3Rect(
            self.in_channels,
            self.hidden_channels,
            self.lmax,
            bias=False,
        )
        self.symmetric_contractions = StandaloneICTDPureUSymmetricContractionSO3(
            num_elements=int(num_elements),
            channels=self.hidden_channels,
            lmax=self.lmax,
            target_lmax=self.lmax,
            correlation=int(correlation),
        )
        self.linear = StandaloneE3NNStyleLinearSO3(self.hidden_channels, self.lmax)

    def forward(self, x: torch.Tensor, node_attrs: torch.Tensor) -> torch.Tensor:
        reduced = self.reduce(x)
        return self.linear(self.symmetric_contractions(reduced, node_attrs))


class StandaloneICTDBridgeUFusionMixBlockSO3(nn.Module):
    """Bridge-U fusion mix block for high-l ICTC fusion backbones."""

    def __init__(
        self,
        *,
        num_elements: int,
        in_channels: int,
        hidden_channels: int,
        lmax: int,
        correlation: int = 3,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.hidden_channels = int(hidden_channels)
        self.lmax = int(lmax)
        self.reduce = StandaloneEquivariantChannelLinearSO3Rect(
            self.in_channels,
            self.hidden_channels,
            self.lmax,
            bias=False,
        )
        self.symmetric_contractions = StandaloneICTDBridgeUSymmetricContractionSO3(
            num_elements=int(num_elements),
            channels=self.hidden_channels,
            lmax=self.lmax,
            target_lmax=self.lmax,
            correlation=int(correlation),
        )
        self.linear = StandaloneE3NNStyleLinearSO3(self.hidden_channels, self.lmax)

    def forward(self, x: torch.Tensor, node_attrs: torch.Tensor) -> torch.Tensor:
        reduced = self.reduce(x)
        return self.linear(self.symmetric_contractions(reduced, node_attrs))


class ShellPairLatentMP(nn.Module):
    """Directed shell/pair latent updater before the Hamiltonian block head."""

    def __init__(
        self,
        *,
        hidden_dim: int,
        radial_basis: int,
        max_l: int,
        max_geometric_l: int,
        equiv_channels: int,
        pair_mp_layers: int,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.max_l = int(max_l)
        self.max_geometric_l = int(max_geometric_l)
        self.equiv_channels = int(equiv_channels)
        self.pair_mp_layers = int(pair_mp_layers)
        if self.pair_mp_layers < 0:
            raise ValueError(f"pair_mp_layers must be non-negative, got {pair_mp_layers}")
        self.equiv_norm_dim = self.max_geometric_l + 1

        meta_dim = max(4, self.hidden_dim // 4)
        self.shell_n_embedding = nn.Embedding(32, meta_dim)
        self.shell_l_embedding = nn.Embedding(self.max_l + 1, meta_dim)
        self.shell_parity_embedding = nn.Embedding(2, meta_dim)
        self.shell_init = nn.Sequential(
            nn.Linear(self.hidden_dim + 3 * meta_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        pair_dim = 3 * self.hidden_dim + int(radial_basis) + 1
        self.pair_init = nn.Sequential(
            nn.Linear(pair_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.layers = nn.ModuleList()
        for _ in range(self.pair_mp_layers):
            self.layers.append(
                nn.ModuleDict(
                    {
                        "pair_message": nn.Sequential(
                            nn.Linear(self.hidden_dim + self.equiv_norm_dim, self.hidden_dim),
                            nn.SiLU(),
                            nn.Linear(self.hidden_dim, self.hidden_dim),
                        ),
                        "shell_update": nn.Sequential(
                            nn.Linear(2 * self.hidden_dim, self.hidden_dim),
                            nn.SiLU(),
                            nn.Linear(self.hidden_dim, self.hidden_dim),
                        ),
                        "pair_update": nn.Sequential(
                            nn.Linear(pair_dim + self.equiv_norm_dim, self.hidden_dim),
                            nn.SiLU(),
                            nn.Linear(self.hidden_dim, self.hidden_dim),
                        ),
                    }
                )
            )
        self.pair_equiv_gates = nn.ModuleDict(
            {
                str(k): nn.Sequential(
                    nn.Linear(self.hidden_dim, self.hidden_dim),
                    nn.SiLU(),
                    nn.Linear(self.hidden_dim, self.equiv_channels),
                )
                for k in range(self.max_geometric_l + 1)
            }
        )
        self.shell_irrep_gates = nn.ModuleDict(
            {
                str(k): nn.Sequential(
                    nn.Linear(self.hidden_dim, self.hidden_dim),
                    nn.SiLU(),
                    nn.Linear(self.hidden_dim, self.equiv_channels),
                )
                for k in range(self.max_geometric_l + 1)
            }
        )
        self.pair_irrep_tps = nn.ModuleList()
        self.shell_irrep_tps = nn.ModuleList()
        self.pair_irrep_mixes = nn.ModuleList()
        self.shell_irrep_mixes = nn.ModuleList()
        self.pair_equiv_update_gates = nn.ModuleList()
        self.pair_equiv_channel_mixes = nn.ModuleList()
        for _ in range(self.pair_mp_layers):
            self.pair_irrep_tps.append(
                OrbitalIrrepTensorProduct(max_l=self.max_geometric_l, channels=self.equiv_channels)
            )
            self.shell_irrep_tps.append(
                OrbitalIrrepTensorProduct(max_l=self.max_geometric_l, channels=self.equiv_channels)
            )
            pair_irrep_mix = nn.ModuleDict()
            shell_irrep_mix = nn.ModuleDict()
            gates = nn.ModuleDict()
            mixes = nn.ModuleDict()
            for k in range(self.max_geometric_l + 1):
                gates[str(k)] = nn.Sequential(
                    nn.Linear(self.hidden_dim, self.hidden_dim),
                    nn.SiLU(),
                    nn.Linear(self.hidden_dim, self.equiv_channels),
                )
                mix = nn.Linear(self.equiv_channels, self.equiv_channels, bias=False)
                nn.init.zeros_(mix.weight)
                mixes[str(k)] = mix
                pair_mix = nn.Linear(self.equiv_channels, self.equiv_channels, bias=False)
                shell_mix = nn.Linear(self.equiv_channels, self.equiv_channels, bias=False)
                nn.init.normal_(pair_mix.weight, mean=0.0, std=0.02)
                nn.init.normal_(shell_mix.weight, mean=0.0, std=0.02)
                pair_irrep_mix[str(k)] = pair_mix
                shell_irrep_mix[str(k)] = shell_mix
            self.pair_equiv_update_gates.append(gates)
            self.pair_equiv_channel_mixes.append(mixes)
            self.pair_irrep_mixes.append(pair_irrep_mix)
            self.shell_irrep_mixes.append(shell_irrep_mix)

    def _directed_pairs(
        self,
        block_pairs: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        directed: List[Dict[str, Any]] = []
        seen: set[Tuple[int, int, Tuple[int, int, int]]] = set()
        for pair in block_pairs:
            candidates = [pair]
            if not bool(pair.get("is_diagonal", False)):
                candidates.append(reverse_pair_meta(pair))
            for candidate in candidates:
                key = pair_key(candidate)
                if key in seen:
                    continue
                seen.add(key)
                directed.append(candidate)
        return directed

    @staticmethod
    def _directed_pair_tensors_from_table(
        table: Any,
        block_pair_indices: torch.Tensor,
        device: torch.device,
        sample: Dict[str, Any] | None = None,
    ) -> Dict[str, torch.Tensor]:
        """Build directed-pair tensors from a compiled block-pair table.

        Gathers on CPU then moves to *device* in one batch per output tensor.
        When ``sample`` is provided, the result is cached on the sample dict
        keyed by tensor identities so subsequent forwards skip both the gather
        and the ``mask_offdiag.any()`` host-device sync — making this path
        valid inside a CUDA Graph capture region.
        """
        cache_key = (
            id(table),
            id(block_pair_indices),
            str(device),
        )
        cache = sample.setdefault("_directed_pair_tensors_cache", {}) if sample is not None else None
        if cache is not None:
            cached = cache.get(cache_key)
            if cached is not None:
                return cached

        n_sampled = block_pair_indices.numel()
        # Gather selected fields from CPU table
        idx = block_pair_indices.to(device=table.row_block.device)
        row_block = table.row_block.index_select(0, idx)
        col_block = table.col_block.index_select(0, idx)
        row_atom = table.row_atom.index_select(0, idx)
        col_atom = table.col_atom.index_select(0, idx)
        cell_shift = table.cell_shift.index_select(0, idx)
        is_diagonal = table.is_diagonal.index_select(0, idx)

        mask_offdiag = ~is_diagonal
        if not mask_offdiag.any():
            result = {
                "row_block": row_block.to(device=device),
                "col_block": col_block.to(device=device),
                "row_atom": row_atom.to(device=device),
                "col_atom": col_atom.to(device=device),
                "cell_shift": cell_shift.to(device=device),
                "n_forward": n_sampled,
                "n_directed": n_sampled,
            }
            if cache is not None:
                cache[cache_key] = result
            return result

        # Build directed: concat forward + reverse, then move to device once
        rev_cell_shift = -cell_shift[mask_offdiag]
        directed_row_block = torch.cat([row_block, col_block[mask_offdiag]], dim=0).to(device=device)
        directed_col_block = torch.cat([col_block, row_block[mask_offdiag]], dim=0).to(device=device)
        directed_row_atom = torch.cat([row_atom, col_atom[mask_offdiag]], dim=0).to(device=device)
        directed_col_atom = torch.cat([col_atom, row_atom[mask_offdiag]], dim=0).to(device=device)
        directed_cell_shift = torch.cat([cell_shift, rev_cell_shift], dim=0).to(device=device)
        result = {
            "row_block": directed_row_block,
            "col_block": directed_col_block,
            "row_atom": directed_row_atom,
            "col_atom": directed_col_atom,
            "cell_shift": directed_cell_shift,
            "n_forward": n_sampled,
            "n_directed": directed_row_block.numel(),
        }
        if cache is not None:
            cache[cache_key] = result
        return result

    def _forward_from_table(
        self,
        *,
        sample: Dict[str, Any],
        atom_features: torch.Tensor,
        atom_backbone: Dict[str, Any],
        radial: RadialBasis,
        shell_attr: torch.Tensor,
        shell_irreps: Dict[int, torch.Tensor],
        atom_idx: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
        block_pair_indices: torch.Tensor,
        compiled_table: Any,
    ) -> Dict[str, Any]:
        """Fast forward path using compiled block-pair table tensors."""
        basis_blocks = sample.get("basis_blocks", [])
        num_shells = len(basis_blocks)

        d = self._directed_pair_tensors_from_table(
            compiled_table, block_pair_indices, device, sample=sample,
        )
        n_directed = d["n_directed"]
        if n_directed == 0:
            empty_pair = atom_features.new_zeros((0, self.hidden_dim))
            empty_pair_irreps = self._empty_irreps(0, like=atom_features)
            return {
                "shell_attr": shell_attr,
                "pair_attr": empty_pair,
                "shell_irreps": shell_irreps,
                "pair_irreps": empty_pair_irreps,
                "pair_row": torch.empty(0, device=device, dtype=torch.long),
                "pair_col": torch.empty(0, device=device, dtype=torch.long),
                "pair_row_atom": torch.empty(0, device=device, dtype=torch.long),
                "pair_col_atom": torch.empty(0, device=device, dtype=torch.long),
                "pair_cell_shift": torch.empty(0, 3, device=device, dtype=torch.long),
                "pair_rbf": atom_features.new_zeros((0, radial.num_basis)),
                "pair_same": atom_features.new_zeros((0, 1)),
                "pair_lookup": {},
                "pair_equiv": empty_pair_irreps,
                "pair_equiv_norms": atom_features.new_zeros((0, self.equiv_norm_dim)),
            }

        pair_row = d["row_block"]
        pair_col = d["col_block"]
        row_atom = d["row_atom"]
        col_atom = d["col_atom"]
        cell_shift = d["cell_shift"]  # [N_directed, 3] on device

        pos = atom_backbone["pos"]
        vec = pos.index_select(0, col_atom) - pos.index_select(0, row_atom)
        if is_periodic_sample(sample):
            cell = cell_matrix(sample, device=device, dtype=pos.dtype)
            shifts_t = cell_shift.to(dtype=pos.dtype)
            vec = vec + torch.einsum("ni,ij->nj", shifts_t, cell)
        dist = vec.norm(dim=-1)
        pair_rbf = radial(dist.to(dtype=atom_features.dtype))

        # Pure tensor: zero_shift = all cell_shift components are zero
        zero_shift = cell_shift.eq(0).all(dim=-1)
        same_mask = (row_atom == col_atom) & zero_shift
        pair_same = same_mask.to(dtype=atom_features.dtype).unsqueeze(-1)

        # Tensor-based edge-state lookup using pre-built index table.
        # IMPORTANT: cache on ``sample`` not ``atom_backbone``. The latter is
        # the per-forward ``features`` dict and gets rebuilt every call, so
        # caching there reruns ``_build_edge_index_table`` (Python loop +
        # per-element ``table[ar, ac, sid] = ei`` writes) every forward —
        # both wasted work and a CUDA Graph capture aborter.
        edge_attr = atom_backbone.get("edge_attr")
        edge_lookup_dict = atom_backbone.get("edge_lookup", {})
        edge_states = atom_features.new_zeros((pair_row.numel(), self.hidden_dim))
        if edge_attr is not None and edge_lookup_dict:
            eit_cache = sample.setdefault("_edge_index_table_cache", {})
            eit_key = (id(edge_lookup_dict), str(device))
            edge_index_table = eit_cache.get(eit_key)
            if edge_index_table is None:
                edge_index_table = self._build_edge_index_table(edge_lookup_dict, device)
                eit_cache[eit_key] = edge_index_table
            # The whole (v_off, v_ei) computation chain is a pure function of
            # ``(same_mask, cell_shift, row_atom, col_atom, edge_index_table)``,
            # all of which are sample-static. Cache the final indices on
            # ``sample`` so the capture-time path only does the
            # ``index_copy_(0, v_off, edge_attr.index_select(0, v_ei))`` step,
            # which uses only the cached fixed-shape index tensors plus the
            # per-forward ``edge_attr`` — no ``torch.where`` (dynamic length)
            # and no boolean mask indexing inside the captured region.
            # ``row_atom`` / ``col_atom`` / ``cell_shift`` come from the cached
            # ``_directed_pair_tensors_from_table`` tuple so their ids ARE
            # stable across forwards (unlike ``same_mask`` which is recomputed
            # each call). Key the chain cache off those + the edge index table.
            chain_cache = sample.setdefault("_edge_state_chain_cache", {})
            chain_key = (
                id(row_atom), id(col_atom), id(cell_shift),
                id(edge_index_table), str(device),
            )
            chain = chain_cache.get(chain_key)
            if chain is None:
                offsite = ~same_mask
                off_idx = torch.where(offsite)[0]
                ei, valid = _lookup_dense_edge_index_table(
                    edge_index_table,
                    row_atom.index_select(0, off_idx),
                    col_atom.index_select(0, off_idx),
                    cell_shift.index_select(0, off_idx),
                )
                chain = (off_idx[valid].contiguous(), ei[valid].contiguous())
                chain_cache[chain_key] = chain
            v_off, v_ei = chain
            edge_states.index_copy_(0, v_off, edge_attr.index_select(0, v_ei))

        pair_input = torch.cat(
            [shell_attr[pair_row], shell_attr[pair_col], edge_states, pair_rbf, pair_same],
            dim=-1,
        )
        pair_attr = self.pair_init(pair_input)

        pair_equiv = self._build_pair_equiv_tensor(
            pair_attr=pair_attr,
            row_atom=row_atom,
            col_atom=col_atom,
            vec=vec,
            same_mask=same_mask,
            directed_cell_shifts=cell_shift,
            atom_backbone=atom_backbone,
            gates=self.pair_equiv_gates,
            device=device,
            dtype=atom_features.dtype,
            sample=sample,
        )
        pair_irreps = pair_equiv

        # Remaining forward code mirrors the original path
        pair_geometry_irreps = self._pair_geometry_irreps(
            vec,
            like=pair_attr,
            device=device,
            dtype=atom_features.dtype,
        )
        node_geometry_irreps = self._node_geometry_irreps(
            atom_idx=atom_idx,
            atom_backbone=atom_backbone,
            like=shell_attr,
            device=device,
            dtype=atom_features.dtype,
        )
        for layer_idx, layer in enumerate(self.layers):
            equiv_norms = self._pair_equiv_norms(pair_irreps, like=pair_attr)
            msg = layer["pair_message"](torch.cat([pair_attr, equiv_norms], dim=-1))
            agg = torch.zeros_like(shell_attr)
            agg.index_add_(0, pair_row, msg)
            shell_attr = shell_attr + layer["shell_update"](torch.cat([shell_attr, agg], dim=-1))
            pair_attr = pair_attr + layer["pair_update"](
                torch.cat(
                    [pair_attr, shell_attr[pair_row], shell_attr[pair_col], pair_rbf, pair_same, equiv_norms],
                    dim=-1,
                )
            )
            pair_source_update = self._build_pair_equiv_tensor(
                pair_attr=pair_attr,
                row_atom=row_atom,
                col_atom=col_atom,
                vec=vec,
                same_mask=same_mask,
                directed_cell_shifts=d["cell_shift"],
                atom_backbone=atom_backbone,
                gates=self.pair_equiv_update_gates[layer_idx],
                channel_mixes=self.pair_equiv_channel_mixes[layer_idx],
                previous=pair_irreps,
                sample=sample,
                device=device,
                dtype=atom_features.dtype,
            )
            pair_tp_update = self.pair_irrep_tps[layer_idx](pair_irreps, pair_geometry_irreps)
            shell_seed = self._shell_seed_for_pairs(shell_irreps, pair_row, pair_col)
            shell_to_pair_update = self.pair_irrep_tps[layer_idx](shell_seed, pair_geometry_irreps)
            mixed_pair_update = self._apply_irrep_mixes(
                {k: pair_tp_update[k] + shell_to_pair_update[k] for k in range(self.max_geometric_l + 1)},
                self.pair_irrep_mixes[layer_idx],
            )
            pair_equiv = {k: pair_irreps[k] + pair_source_update[k] + mixed_pair_update[k] for k in range(self.max_geometric_l + 1)}
            pair_irreps = pair_equiv
            pair_to_shell = self._aggregate_pair_irreps_to_shell(pair_irreps, pair_row, num_shells)
            shell_tp_update = self.shell_irrep_tps[layer_idx](shell_irreps, node_geometry_irreps)
            mixed_shell_update = self._apply_irrep_mixes(
                {k: pair_to_shell[k] + shell_tp_update[k] for k in range(self.max_geometric_l + 1)},
                self.shell_irrep_mixes[layer_idx],
            )
            shell_irreps = {k: shell_irreps[k] + mixed_shell_update[k] for k in range(self.max_geometric_l + 1)}

        # Build pair_lookup from directed pair tensors (needed by operator head).
        # Cached on the sample because the directed tensors are deterministic
        # per (table, block_pair_indices); without caching this would do three
        # ``.cpu().tolist()`` host-device syncs each forward (plus heavy Python
        # dict construction) — both wasted work and a blocker for CUDA Graph
        # capture.
        pair_lookup_cache = sample.setdefault("_pair_lookup_table_cache", {})
        pair_lookup_key = (id(pair_row), id(pair_col), id(cell_shift))
        pair_lookup = pair_lookup_cache.get(pair_lookup_key)
        if pair_lookup is None:
            pair_shifts_cpu = cell_shift.cpu().tolist()
            pair_lookup = {
                (int(r), int(c), normalize_cell_shift(s)): i
                for i, (r, c, s) in enumerate(
                    zip(pair_row.cpu().tolist(), pair_col.cpu().tolist(), pair_shifts_cpu)
                )
            }
            pair_lookup.update(
                {(r, c): i for (r, c, shift), i in pair_lookup.items() if shift == ZERO_SHIFT}
            )
            pair_lookup_cache[pair_lookup_key] = pair_lookup
        return {
            "shell_attr": shell_attr,
            "pair_attr": pair_attr,
            "shell_irreps": shell_irreps,
            "pair_irreps": pair_irreps,
            "pair_row": pair_row,
            "pair_col": pair_col,
            "pair_row_atom": row_atom,
            "pair_col_atom": col_atom,
            "pair_cell_shift": cell_shift,
            "pair_rbf": pair_rbf,
            "pair_same": pair_same,
            "pair_lookup": pair_lookup,
            "pair_equiv": pair_irreps,
            "pair_equiv_norms": self._pair_equiv_norms(pair_irreps, like=pair_attr),
        }

    @staticmethod
    def _build_edge_index_table(
        edge_lookup: dict,
        device: torch.device,
    ) -> torch.Tensor:
        """Convert ``edge_lookup`` to a dense exact-image GPU lookup table.

        The shift axis grows to ``(2 * max_abs_shift + 1) ** 3`` slots, so
        imported periodic samples with shifts beyond the nearest 27 images do
        not require a separate slow path.
        """
        max_atom = 0
        entries = []
        max_abs_shift = 0
        for key, ei in edge_lookup.items():
            if len(key) == 2:
                ar, ac = key
                shift = (0, 0, 0)
            else:
                if len(key) != 3:
                    raise ValueError(
                        "edge_lookup keys must be (row_atom, col_atom) or "
                        f"(row_atom, col_atom, shift), got {key!r}"
                    )
                ar, ac, shift = key
            shift = normalize_cell_shift(shift)
            max_abs_shift = max(
                max_abs_shift,
                max(abs(int(value)) for value in shift),
            )
            max_atom = max(max_atom, ar, ac)
            entries.append((int(ar), int(ac), shift, int(ei)))

        shift_side = 2 * max_abs_shift + 1
        table = torch.full(
            (max_atom + 1, max_atom + 1, shift_side**3),
            -1,
            device=device,
            dtype=torch.long,
        )
        for ar, ac, shift, ei in entries:
            sx, sy, sz = (int(value) + max_abs_shift for value in shift)
            sid = sx * shift_side * shift_side + sy * shift_side + sz
            table[ar, ac, sid] = ei
        return table

    def _build_pair_equiv_tensor(
        self,
        *,
        pair_attr: torch.Tensor,
        row_atom: torch.Tensor,
        col_atom: torch.Tensor,
        vec: torch.Tensor,
        same_mask: torch.Tensor,
        directed_cell_shifts: torch.Tensor,
        pair_shifts_list: List[Tuple[int, int, int]] | None = None,
        atom_backbone: Dict[str, Any],
        gates: nn.ModuleDict,
        channel_mixes: nn.ModuleDict | None = None,
        previous: Dict[int, torch.Tensor] | None = None,
        device: torch.device,
        dtype: torch.dtype,
        sample: Dict[str, Any] | None = None,
    ) -> Dict[int, torch.Tensor]:
        """Tensor-first build_pair_equiv using pre-built tensors."""
        pair_count = int(pair_attr.shape[0])
        pair_equiv = self._empty_pair_equiv(pair_count, like=pair_attr)
        if pair_count == 0:
            return pair_equiv

        onsite = same_mask
        offsite = ~onsite
        node_equiv = atom_backbone.get("node_equiv", {})
        edge_equiv_by_k = atom_backbone.get("edge_equiv", {})
        edge_lookup = atom_backbone.get("edge_lookup", {})
        # Replace every boolean-mask indexing (block[offsite], vec[offsite],
        # gate[offsite] ...) with the equivalent ``index_select`` /
        # ``index_add_`` over precomputed ``offsite_idx`` / ``onsite_idx``
        # long-index tensors. Boolean indexing produces dynamic-shape outputs
        # (output length depends on the mask), which is forbidden inside a
        # CUDA Graph capture region; long-index variants have known shapes.
        # The index tensors themselves only depend on sample-static inputs
        # (row_atom / col_atom / cell_shift, all cached upstream), so we cache
        # them too.
        idx_cache = sample.setdefault("_pair_equiv_idx_cache", {}) if sample is not None else None
        idx_key = (id(row_atom), id(col_atom), id(directed_cell_shifts), str(device)) if idx_cache is not None else None
        idx_pack = idx_cache.get(idx_key) if idx_cache is not None else None
        if idx_pack is None:
            offsite_idx = torch.where(offsite)[0]
            onsite_idx = torch.where(onsite)[0]
            row_atom_onsite = row_atom.index_select(0, onsite_idx)
            idx_pack = (offsite_idx, onsite_idx, row_atom_onsite)
            if idx_cache is not None:
                idx_cache[idx_key] = idx_pack
        offsite_idx, onsite_idx, row_atom_onsite = idx_pack

        # Per-(k, offsite_idx) edge_index_table lookup: caches v_off, v_ei.
        edge_chain_cache = sample.setdefault("_pair_equiv_edge_chain_cache", {}) if sample is not None else None
        for k in range(self.max_geometric_l + 1):
            gate = gates[str(k)](pair_attr)
            block = pair_equiv[k]
            vec_offsite = vec.index_select(0, offsite_idx)
            values = harmonic_values(k, vec_offsite, normalize=True).to(device=device, dtype=dtype)
            gate_offsite = gate.index_select(0, offsite_idx)
            block.index_add_(0, offsite_idx, gate_offsite.unsqueeze(-1) * values.unsqueeze(-2))
            edge_equiv = edge_equiv_by_k.get(k)
            if edge_equiv is not None and edge_equiv.shape[1] == self.equiv_channels and edge_lookup:
                if sample is not None:
                    eit_cache = sample.setdefault("_edge_index_table_cache", {})
                    eit_key = (id(edge_lookup), str(device))
                    edge_index_table = eit_cache.get(eit_key)
                    if edge_index_table is None:
                        edge_index_table = self._build_edge_index_table(edge_lookup, device)
                        eit_cache[eit_key] = edge_index_table
                else:
                    edge_index_table = atom_backbone.get("_edge_index_table")
                    if edge_index_table is None:
                        edge_index_table = self._build_edge_index_table(edge_lookup, device)
                        atom_backbone["_edge_index_table"] = edge_index_table
                chain_key = (id(offsite_idx), id(edge_index_table)) if edge_chain_cache is not None else None
                chain = edge_chain_cache.get(chain_key) if edge_chain_cache is not None else None
                if chain is None:
                    ei, valid = _lookup_dense_edge_index_table(
                        edge_index_table,
                        row_atom.index_select(0, offsite_idx),
                        col_atom.index_select(0, offsite_idx),
                        directed_cell_shifts.index_select(0, offsite_idx),
                    )
                    v_off = offsite_idx.index_select(0, torch.where(valid)[0])
                    v_ei = ei.index_select(0, torch.where(valid)[0])
                    chain = (v_off.contiguous(), v_ei.contiguous())
                    if edge_chain_cache is not None:
                        edge_chain_cache[chain_key] = chain
                v_off, v_ei = chain
                block.index_add_(
                    0,
                    v_off,
                    gate.index_select(0, v_off).unsqueeze(-1)
                    * edge_equiv.index_select(0, v_ei).to(device=device, dtype=dtype),
                )
            gate_onsite = gate.index_select(0, onsite_idx)
            if k == 0:
                block.index_add_(0, onsite_idx, gate_onsite.unsqueeze(-1))
            env = node_equiv.get(k)
            if env is not None and env.shape[1] == self.equiv_channels:
                env_block = env.index_select(0, row_atom_onsite).to(device=device, dtype=dtype)
                block.index_add_(0, onsite_idx, gate_onsite.unsqueeze(-1) * env_block)
            if previous is not None and channel_mixes is not None:
                block = block + self._channel_mix_pair_equiv(previous[k], channel_mixes[str(k)])
            pair_equiv[k] = block
        return pair_equiv

    def _empty_pair_equiv(
        self,
        pair_count: int,
        *,
        like: torch.Tensor,
    ) -> Dict[int, torch.Tensor]:
        return {
            k: like.new_zeros((int(pair_count), self.equiv_channels, 2 * k + 1))
            for k in range(self.max_geometric_l + 1)
        }

    def _empty_irreps(
        self,
        count: int,
        *,
        like: torch.Tensor,
    ) -> Dict[int, torch.Tensor]:
        return self._empty_pair_equiv(int(count), like=like)

    def _pair_equiv_norms(
        self,
        pair_equiv: Dict[int, torch.Tensor],
        *,
        like: torch.Tensor,
    ) -> torch.Tensor:
        pair_count = int(like.shape[0])
        if pair_count == 0:
            return like.new_zeros((0, self.equiv_norm_dim))
        norms = []
        for k in range(self.max_geometric_l + 1):
            block = pair_equiv.get(k)
            if block is None or block.numel() == 0:
                norms.append(like.new_zeros((pair_count,)))
            else:
                norms.append(block.square().mean(dim=(-2, -1)))
        return torch.stack(norms, dim=-1)

    def _channel_mix_pair_equiv(
        self,
        block: torch.Tensor,
        linear: nn.Linear,
    ) -> torch.Tensor:
        return linear(block.transpose(-2, -1)).transpose(-2, -1)

    def _apply_irrep_mixes(
        self,
        blocks: Dict[int, torch.Tensor],
        mixes: nn.ModuleDict,
    ) -> Dict[int, torch.Tensor]:
        return {
            k: self._channel_mix_pair_equiv(block, mixes[str(k)])
            for k, block in blocks.items()
        }

    def _pair_geometry_irreps(
        self,
        vec: torch.Tensor,
        *,
        like: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Dict[int, torch.Tensor]:
        return {
            k: harmonic_values(k, vec, normalize=True).to(device=device, dtype=dtype).unsqueeze(-2)
            for k in range(self.max_geometric_l + 1)
        }

    def _node_geometry_irreps(
        self,
        *,
        atom_idx: torch.Tensor,
        atom_backbone: Dict[str, Any],
        like: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Dict[int, torch.Tensor]:
        node_equiv = atom_backbone.get("node_equiv", {})
        out: Dict[int, torch.Tensor] = {}
        for k in range(self.max_geometric_l + 1):
            env = node_equiv.get(k)
            if env is not None and env.shape[1] == self.equiv_channels:
                out[k] = env.index_select(0, atom_idx).to(device=device, dtype=dtype)
            else:
                out[k] = like.new_zeros((atom_idx.numel(), 1, 2 * k + 1))
                if k == 0:
                    out[k][..., 0] = 1.0
        return out

    def _build_shell_irreps(
        self,
        *,
        shell_attr: torch.Tensor,
        atom_idx: torch.Tensor,
        atom_backbone: Dict[str, Any],
        device: torch.device,
        dtype: torch.dtype,
    ) -> Dict[int, torch.Tensor]:
        shell_irreps = self._empty_irreps(shell_attr.shape[0], like=shell_attr)
        node_equiv = atom_backbone.get("node_equiv", {})
        for k in range(self.max_geometric_l + 1):
            gate = self.shell_irrep_gates[str(k)](shell_attr)
            block = shell_irreps[k]
            if k == 0:
                block = block + gate.unsqueeze(-1)
            env = node_equiv.get(k)
            if env is not None and env.shape[1] == self.equiv_channels:
                block = block + gate.unsqueeze(-1) * env.index_select(0, atom_idx).to(
                    device=device, dtype=dtype
                )
            shell_irreps[k] = block
        return shell_irreps

    def _shell_seed_for_pairs(
        self,
        shell_irreps: Dict[int, torch.Tensor],
        pair_row: torch.Tensor,
        pair_col: torch.Tensor,
    ) -> Dict[int, torch.Tensor]:
        return {
            k: shell_irreps[k].index_select(0, pair_row) + shell_irreps[k].index_select(0, pair_col)
            for k in range(self.max_geometric_l + 1)
        }

    def _aggregate_pair_irreps_to_shell(
        self,
        pair_irreps: Dict[int, torch.Tensor],
        pair_row: torch.Tensor,
        num_shells: int,
    ) -> Dict[int, torch.Tensor]:
        out: Dict[int, torch.Tensor] = {}
        for k in range(self.max_geometric_l + 1):
            block = pair_irreps[k]
            agg = block.new_zeros((int(num_shells), self.equiv_channels, 2 * k + 1))
            if pair_row.numel() > 0:
                agg.index_add_(0, pair_row, block)
            out[k] = agg
        return out

    def _build_pair_equiv(
        self,
        *,
        pair_attr: torch.Tensor,
        row_atom: torch.Tensor,
        col_atom: torch.Tensor,
        vec: torch.Tensor,
        same_pair: torch.Tensor | None = None,
        cell_shifts: List[Tuple[int, int, int]] | None = None,
        atom_backbone: Dict[str, Any],
        gates: nn.ModuleDict,
        channel_mixes: nn.ModuleDict | None = None,
        previous: Dict[int, torch.Tensor] | None = None,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Dict[int, torch.Tensor]:
        pair_count = int(pair_attr.shape[0])
        pair_equiv = self._empty_pair_equiv(pair_count, like=pair_attr)
        if pair_count == 0:
            return pair_equiv

        onsite = row_atom == col_atom if same_pair is None else same_pair.to(device=device, dtype=torch.bool)
        offsite = ~onsite
        node_equiv = atom_backbone.get("node_equiv", {})
        edge_equiv_by_k = atom_backbone.get("edge_equiv", {})
        edge_lookup = atom_backbone.get("edge_lookup", {})
        for k in range(self.max_geometric_l + 1):
            gate = gates[str(k)](pair_attr)
            block = pair_equiv[k]
            if bool(offsite.any().item()):
                values = harmonic_values(k, vec[offsite], normalize=True).to(device=device, dtype=dtype)
                block[offsite] = block[offsite] + gate[offsite].unsqueeze(-1) * values.unsqueeze(-2)
                edge_equiv = edge_equiv_by_k.get(k)
                if edge_equiv is not None and edge_equiv.shape[1] == self.equiv_channels:
                    shifts = cell_shifts or [ZERO_SHIFT for _ in range(int(row_atom.numel()))]
                    edge_positions = []
                    for local_idx, (ar, ac, shift) in enumerate(
                        zip(row_atom.detach().cpu().tolist(), col_atom.detach().cpu().tolist(), shifts)
                    ):
                        if bool(onsite[local_idx].item()):
                            continue
                        edge_idx = edge_lookup.get((int(ar), int(ac), normalize_cell_shift(shift)))
                        if edge_idx is None and is_zero_shift(shift):
                            edge_idx = edge_lookup.get((int(ar), int(ac)))
                        edge_positions.append((local_idx, edge_idx))
                    edge_positions = [
                        (local_idx, edge_idx)
                        for local_idx, edge_idx in edge_positions
                        if edge_idx is not None
                    ]
                    if edge_positions:
                        local_idx = torch.tensor(
                            [item[0] for item in edge_positions],
                            device=device,
                            dtype=torch.long,
                        )
                        edge_idx = torch.tensor(
                            [item[1] for item in edge_positions],
                            device=device,
                            dtype=torch.long,
                        )
                        block.index_add_(
                            0,
                            local_idx,
                            gate.index_select(0, local_idx).unsqueeze(-1)
                            * edge_equiv.index_select(0, edge_idx).to(device=device, dtype=dtype),
                        )
            if bool(onsite.any().item()):
                if k == 0:
                    block[onsite] = block[onsite] + gate[onsite].unsqueeze(-1)
                env = node_equiv.get(k)
                if env is not None and env.shape[1] == self.equiv_channels:
                    env_block = env[row_atom[onsite]].to(device=device, dtype=dtype)
                    block[onsite] = block[onsite] + gate[onsite].unsqueeze(-1) * env_block
            if previous is not None and channel_mixes is not None:
                block = block + self._channel_mix_pair_equiv(previous[k], channel_mixes[str(k)])
            pair_equiv[k] = block
        return pair_equiv

    def forward(
        self,
        *,
        sample: Dict[str, Any],
        atom_features: torch.Tensor,
        atom_backbone: Dict[str, Any],
        radial: RadialBasis,
        block_pairs: List[Dict[str, Any]],
        device: torch.device,
        dtype: torch.dtype,
        block_pair_indices: torch.Tensor | None = None,
        compiled_table: Any | None = None,
    ) -> Dict[str, Any]:
        basis_blocks = sample.get("basis_blocks", [])
        num_shells = len(basis_blocks)
        if num_shells == 0:
            empty_shell = atom_features.new_zeros((0, self.hidden_dim))
            empty_pair = atom_features.new_zeros((0, self.hidden_dim))
            empty_shell_irreps = self._empty_irreps(0, like=atom_features)
            empty_pair_irreps = self._empty_irreps(0, like=atom_features)
            return {
                "shell_attr": empty_shell,
                "pair_attr": empty_pair,
                "shell_irreps": empty_shell_irreps,
                "pair_irreps": empty_pair_irreps,
                "pair_row": torch.empty(0, device=device, dtype=torch.long),
                "pair_col": torch.empty(0, device=device, dtype=torch.long),
                "pair_row_atom": torch.empty(0, device=device, dtype=torch.long),
                "pair_col_atom": torch.empty(0, device=device, dtype=torch.long),
                "pair_cell_shift": torch.empty(0, 3, device=device, dtype=torch.long),
                "pair_rbf": atom_features.new_zeros((0, radial.num_basis)),
                "pair_same": atom_features.new_zeros((0, 1)),
                "pair_lookup": {},
                "pair_equiv": empty_pair_irreps,
                "pair_equiv_norms": atom_features.new_zeros((0, self.equiv_norm_dim)),
            }

        # Cache the per-basis-block index tensors. These are pure functions of
        # ``basis_blocks`` (sample-level), so every forward would otherwise pay
        # four ``torch.tensor([list], device='cuda')`` host-to-device memcpys —
        # and those memcpys abort CUDA Graph capture.
        shell_idx_cache = sample.setdefault("_shell_pair_idx_cache", {})
        idx_cache_key = (
            id(basis_blocks),
            str(device),
            int(self.shell_n_embedding.num_embeddings),
            int(self.shell_l_embedding.num_embeddings),
        )
        idx_pack = shell_idx_cache.get(idx_cache_key)
        if idx_pack is None:
            atom_idx = torch.tensor(
                [int(block.get("atom_index", 0)) for block in basis_blocks],
                device=device,
                dtype=torch.long,
            )
            n_idx = torch.tensor(
                [int(block.get("n", 0)) for block in basis_blocks],
                device=device,
                dtype=torch.long,
            ).clamp(min=0, max=self.shell_n_embedding.num_embeddings - 1)
            l_idx = torch.tensor(
                [int(block.get("l", 0)) for block in basis_blocks],
                device=device,
                dtype=torch.long,
            ).clamp(min=0, max=self.shell_l_embedding.num_embeddings - 1)
            parity_idx = torch.tensor(
                [1 if int(block.get("parity", 1)) > 0 else 0 for block in basis_blocks],
                device=device,
                dtype=torch.long,
            )
            idx_pack = (atom_idx, n_idx, l_idx, parity_idx)
            shell_idx_cache[idx_cache_key] = idx_pack
        atom_idx, n_idx, l_idx, parity_idx = idx_pack
        shell_attr = self.shell_init(
            torch.cat(
                [
                    atom_features[atom_idx],
                    self.shell_n_embedding(n_idx),
                    self.shell_l_embedding(l_idx),
                    self.shell_parity_embedding(parity_idx),
                ],
                dim=-1,
            )
        )
        shell_irreps = self._build_shell_irreps(
            shell_attr=shell_attr,
            atom_idx=atom_idx,
            atom_backbone=atom_backbone,
            device=device,
            dtype=atom_features.dtype,
        )

        # Fast path: use compiled table tensors to avoid dict iteration
        if compiled_table is not None and block_pair_indices is not None:
            return self._forward_from_table(
                sample=sample,
                atom_features=atom_features,
                atom_backbone=atom_backbone,
                radial=radial,
                shell_attr=shell_attr,
                shell_irreps=shell_irreps,
                atom_idx=atom_idx,
                device=device,
                dtype=dtype,
                block_pair_indices=block_pair_indices,
                compiled_table=compiled_table,
            )

        directed_pairs = self._directed_pairs(block_pairs)
        if not directed_pairs:
            empty_pair = atom_features.new_zeros((0, self.hidden_dim))
            empty_pair_irreps = self._empty_irreps(0, like=atom_features)
            return {
                "shell_attr": shell_attr,
                "pair_attr": empty_pair,
                "shell_irreps": shell_irreps,
                "pair_irreps": empty_pair_irreps,
                "pair_row": torch.empty(0, device=device, dtype=torch.long),
                "pair_col": torch.empty(0, device=device, dtype=torch.long),
                "pair_row_atom": torch.empty(0, device=device, dtype=torch.long),
                "pair_col_atom": torch.empty(0, device=device, dtype=torch.long),
                "pair_cell_shift": torch.empty(0, 3, device=device, dtype=torch.long),
                "pair_rbf": atom_features.new_zeros((0, radial.num_basis)),
                "pair_same": atom_features.new_zeros((0, 1)),
                "pair_lookup": {},
                "pair_equiv": empty_pair_irreps,
                "pair_equiv_norms": atom_features.new_zeros((0, self.equiv_norm_dim)),
            }

        pair_rows = [int(pair["row_block"]) for pair in directed_pairs]
        pair_cols = [int(pair["col_block"]) for pair in directed_pairs]
        pair_shifts = [normalize_cell_shift(pair.get("cell_shift")) for pair in directed_pairs]
        pair_row = torch.tensor(pair_rows, device=device, dtype=torch.long)
        pair_col = torch.tensor(pair_cols, device=device, dtype=torch.long)
        pos = atom_backbone["pos"]
        row_atom = atom_idx[pair_row]
        col_atom = atom_idx[pair_col]
        vec = pos[col_atom] - pos[row_atom]
        if is_periodic_sample(sample):
            cell = cell_matrix(sample, device=device, dtype=pos.dtype)
            shifts_t = torch.tensor(pair_shifts, device=device, dtype=pos.dtype)
            vec = vec + torch.einsum("ni,ij->nj", shifts_t, cell)
        dist = vec.norm(dim=-1)
        pair_rbf = radial(dist.to(dtype=atom_features.dtype))
        zero_shift = torch.tensor(
            [is_zero_shift(shift) for shift in pair_shifts],
            device=device,
            dtype=torch.bool,
        )
        same_mask = (row_atom == col_atom) & zero_shift
        pair_same = same_mask.to(dtype=atom_features.dtype).unsqueeze(-1)

        edge_states = atom_features.new_zeros((pair_row.numel(), self.hidden_dim))
        edge_lookup = atom_backbone.get("edge_lookup", {})
        edge_attr = atom_backbone.get("edge_attr")
        if edge_attr is not None:
            for idx, (ar, ac, shift) in enumerate(
                zip(row_atom.detach().cpu().tolist(), col_atom.detach().cpu().tolist(), pair_shifts)
            ):
                if int(ar) == int(ac) and is_zero_shift(shift):
                    continue
                edge_idx = edge_lookup.get((int(ar), int(ac), normalize_cell_shift(shift)))
                if edge_idx is None and is_zero_shift(shift):
                    edge_idx = edge_lookup.get((int(ar), int(ac)))
                if edge_idx is not None:
                    edge_states[idx] = edge_attr[int(edge_idx)]

        pair_input = torch.cat(
            [shell_attr[pair_row], shell_attr[pair_col], edge_states, pair_rbf, pair_same],
            dim=-1,
        )
        pair_attr = self.pair_init(pair_input)
        pair_equiv = self._build_pair_equiv(
            pair_attr=pair_attr,
            row_atom=row_atom,
            col_atom=col_atom,
            vec=vec,
            same_pair=same_mask,
            cell_shifts=pair_shifts,
            atom_backbone=atom_backbone,
            gates=self.pair_equiv_gates,
            device=device,
            dtype=atom_features.dtype,
        )
        pair_irreps = pair_equiv
        pair_geometry_irreps = self._pair_geometry_irreps(
            vec,
            like=pair_attr,
            device=device,
            dtype=atom_features.dtype,
        )
        node_geometry_irreps = self._node_geometry_irreps(
            atom_idx=atom_idx,
            atom_backbone=atom_backbone,
            like=shell_attr,
            device=device,
            dtype=atom_features.dtype,
        )
        for layer_idx, layer in enumerate(self.layers):
            equiv_norms = self._pair_equiv_norms(pair_irreps, like=pair_attr)
            msg = layer["pair_message"](torch.cat([pair_attr, equiv_norms], dim=-1))
            agg = torch.zeros_like(shell_attr)
            agg.index_add_(0, pair_row, msg)
            shell_attr = shell_attr + layer["shell_update"](torch.cat([shell_attr, agg], dim=-1))
            pair_attr = pair_attr + layer["pair_update"](
                torch.cat(
                    [
                        pair_attr,
                        shell_attr[pair_row],
                        shell_attr[pair_col],
                        pair_rbf,
                        pair_same,
                        equiv_norms,
                    ],
                    dim=-1,
                )
            )
            pair_source_update = self._build_pair_equiv(
                pair_attr=pair_attr,
                row_atom=row_atom,
                col_atom=col_atom,
                vec=vec,
                same_pair=same_mask,
                cell_shifts=pair_shifts,
                atom_backbone=atom_backbone,
                gates=self.pair_equiv_update_gates[layer_idx],
                channel_mixes=self.pair_equiv_channel_mixes[layer_idx],
                previous=pair_irreps,
                device=device,
                dtype=atom_features.dtype,
            )
            pair_tp_update = self.pair_irrep_tps[layer_idx](pair_irreps, pair_geometry_irreps)
            shell_seed = self._shell_seed_for_pairs(shell_irreps, pair_row, pair_col)
            shell_to_pair_update = self.pair_irrep_tps[layer_idx](shell_seed, pair_geometry_irreps)
            mixed_pair_update = self._apply_irrep_mixes(
                {
                    k: pair_tp_update[k] + shell_to_pair_update[k]
                    for k in range(self.max_geometric_l + 1)
                },
                self.pair_irrep_mixes[layer_idx],
            )
            pair_equiv = {
                k: pair_irreps[k] + pair_source_update[k] + mixed_pair_update[k]
                for k in range(self.max_geometric_l + 1)
            }
            pair_irreps = pair_equiv

            pair_to_shell = self._aggregate_pair_irreps_to_shell(
                pair_irreps,
                pair_row,
                num_shells,
            )
            shell_tp_update = self.shell_irrep_tps[layer_idx](shell_irreps, node_geometry_irreps)
            mixed_shell_update = self._apply_irrep_mixes(
                {
                    k: pair_to_shell[k] + shell_tp_update[k]
                    for k in range(self.max_geometric_l + 1)
                },
                self.shell_irrep_mixes[layer_idx],
            )
            shell_irreps = {
                k: shell_irreps[k] + mixed_shell_update[k]
                for k in range(self.max_geometric_l + 1)
            }

        pair_lookup = {
            (int(r), int(c), normalize_cell_shift(s)): i
            for i, (r, c, s) in enumerate(zip(pair_rows, pair_cols, pair_shifts))
        }
        pair_lookup.update({(r, c): i for (r, c, shift), i in pair_lookup.items() if shift == ZERO_SHIFT})
        return {
            "shell_attr": shell_attr,
            "pair_attr": pair_attr,
            "shell_irreps": shell_irreps,
            "pair_irreps": pair_irreps,
            "pair_row": pair_row,
            "pair_col": pair_col,
            "pair_row_atom": row_atom,
            "pair_col_atom": col_atom,
            "pair_cell_shift": torch.tensor(
                pair_shifts, device=device, dtype=torch.long,
            ),
            "pair_rbf": pair_rbf,
            "pair_same": pair_same,
            "pair_lookup": pair_lookup,
            "pair_equiv": pair_irreps,
            "pair_equiv_norms": self._pair_equiv_norms(pair_irreps, like=pair_attr),
        }
