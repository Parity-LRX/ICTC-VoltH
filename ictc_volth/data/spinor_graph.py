"""Neighbor graphs for standalone periodic spinor-field models."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.metadata
from math import prod

import torch


_INTEGER_DTYPES = (
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)

PERIODIC_RADIUS_GRAPH_DENSE_BACKEND = "dense_all_pairs"
PERIODIC_RADIUS_GRAPH_VESIN_BACKEND = "vesin_torch_cell_list"


@dataclass(frozen=True)
class PeriodicRadiusGraph:
    """A directed periodic graph using source-image cell shifts.

    ``edge_index[0]`` contains source nodes and ``edge_index[1]`` contains
    destination nodes.  The Cartesian displacement for edge ``e`` is

    ``pos[src[e]] + cell_shift[e] @ cell[batch[src[e]]] - pos[dst[e]]``.
    """

    edge_index: torch.Tensor
    cell_shift: torch.Tensor
    batch: torch.Tensor
    backend: str = PERIODIC_RADIUS_GRAPH_DENSE_BACKEND


def _validate_batch(
    batch: torch.Tensor | None,
    *,
    n_nodes: int,
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    if batch is None:
        return torch.zeros(n_nodes, dtype=torch.long, device=device), 1
    if not isinstance(batch, torch.Tensor):
        raise TypeError("batch must be a torch.Tensor or None")
    if batch.device != device:
        raise ValueError("batch must be on the same device as pos")
    if batch.dtype not in _INTEGER_DTYPES:
        raise TypeError(f"batch must have integer dtype, got {batch.dtype}")
    if batch.shape != (n_nodes,):
        raise ValueError(f"batch must have shape [{n_nodes}], got {tuple(batch.shape)}")
    batch_long = batch.to(dtype=torch.long)
    if int(batch_long.min()) < 0:
        raise ValueError("batch entries must be non-negative")
    num_structures = int(batch_long.max()) + 1
    present = torch.zeros(num_structures, dtype=torch.bool, device=device)
    present[batch_long] = True
    if not bool(present.all()):
        raise ValueError("batch values must be contiguous from 0 to B-1")
    return batch_long, num_structures


def _validate_cells(
    cell: torch.Tensor,
    *,
    num_structures: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if not isinstance(cell, torch.Tensor):
        raise TypeError("cell must be a torch.Tensor")
    if cell.device != device:
        raise ValueError("cell must be on the same device as pos")
    if torch.is_complex(cell) or not cell.dtype.is_floating_point:
        raise TypeError(f"cell must have real floating dtype, got {cell.dtype}")
    if cell.shape == (3, 3):
        if num_structures != 1:
            raise ValueError("a batched graph requires cell shape [B, 3, 3]")
        cells = cell.unsqueeze(0)
    elif cell.shape == (num_structures, 3, 3):
        cells = cell
    else:
        raise ValueError(
            "cell must have shape [3, 3] for one structure or "
            f"[{num_structures}, 3, 3] for a batch, got {tuple(cell.shape)}"
        )
    if not bool(torch.isfinite(cells).all()):
        raise ValueError("cell contains NaN or Inf")
    cells = cells.detach().to(dtype=dtype)
    if bool((torch.linalg.det(cells).abs() == 0).any()):
        raise ValueError("cell must be non-singular")
    return cells


def _validate_pbc(
    pbc: torch.Tensor | None,
    *,
    num_structures: int,
    device: torch.device,
) -> torch.Tensor:
    if pbc is None:
        return torch.ones(num_structures, 3, dtype=torch.bool, device=device)
    if not isinstance(pbc, torch.Tensor):
        raise TypeError("pbc must be a torch.Tensor or None")
    if pbc.device != device:
        raise ValueError("pbc must be on the same device as pos")
    if pbc.dtype != torch.bool:
        raise TypeError(f"pbc must have bool dtype, got {pbc.dtype}")
    if pbc.shape == (3,):
        return pbc.unsqueeze(0).expand(num_structures, -1)
    if pbc.shape != (num_structures, 3):
        raise ValueError(
            f"pbc must have shape [3] or [{num_structures}, 3], "
            f"got {tuple(pbc.shape)}"
        )
    return pbc


def periodic_radius_graph(
    pos: torch.Tensor,
    cell: torch.Tensor,
    cutoff: float,
    *,
    batch: torch.Tensor | None = None,
    pbc: torch.Tensor | None = None,
    image_chunk_size: int = 32,
    max_cell_images: int | None = 100_000,
    backend: str = PERIODIC_RADIUS_GRAPH_DENSE_BACKEND,
) -> PeriodicRadiusGraph:
    """Build a complete directed cutoff graph over all required cell images.

    The enumeration bound is derived from reciprocal-cell column norms and the
    fractional-coordinate span of each structure.  It is therefore complete
    for triclinic cells, cutoffs larger than a lattice-vector length, and
    coordinates outside the reference cell.  Topology construction is
    intentionally non-differentiable; the model recomputes differentiable edge
    displacements after receiving ``edge_index`` and ``cell_shift``.
    """

    if not isinstance(pos, torch.Tensor):
        raise TypeError("pos must be a torch.Tensor")
    if pos.ndim != 2 or pos.shape[-1] != 3:
        raise ValueError(f"pos must have shape [N, 3], got {tuple(pos.shape)}")
    if pos.shape[0] <= 0:
        raise ValueError("periodic_radius_graph requires at least one node")
    if torch.is_complex(pos) or not pos.dtype.is_floating_point:
        raise TypeError(f"pos must have real floating dtype, got {pos.dtype}")
    if not bool(torch.isfinite(pos).all()):
        raise ValueError("pos contains NaN or Inf")
    cutoff_value = float(cutoff)
    if not cutoff_value > 0:
        raise ValueError(f"cutoff must be positive, got {cutoff}")
    if int(image_chunk_size) <= 0:
        raise ValueError("image_chunk_size must be positive")
    if max_cell_images is not None and int(max_cell_images) <= 0:
        raise ValueError("max_cell_images must be positive or None")
    resolved_backend = str(backend).strip().lower()
    if resolved_backend not in {
        PERIODIC_RADIUS_GRAPH_DENSE_BACKEND,
        PERIODIC_RADIUS_GRAPH_VESIN_BACKEND,
    }:
        raise ValueError(
            "periodic radius-graph backend must be "
            f"{PERIODIC_RADIUS_GRAPH_DENSE_BACKEND!r} or "
            f"{PERIODIC_RADIUS_GRAPH_VESIN_BACKEND!r}"
        )

    batch_long, num_structures = _validate_batch(
        batch,
        n_nodes=int(pos.shape[0]),
        device=pos.device,
    )
    cells = _validate_cells(
        cell,
        num_structures=num_structures,
        device=pos.device,
        dtype=pos.dtype,
    )
    periodic_axes = _validate_pbc(
        pbc,
        num_structures=num_structures,
        device=pos.device,
    )

    edge_src_parts: list[torch.Tensor] = []
    edge_dst_parts: list[torch.Tensor] = []
    cell_shift_parts: list[torch.Tensor] = []
    cutoff_squared = cutoff_value * cutoff_value
    pos_topology = pos.detach()
    vesin_neighbor_list = None
    if resolved_backend == PERIODIC_RADIUS_GRAPH_VESIN_BACKEND:
        try:
            import vesin_torch
        except ImportError as error:
            raise ImportError(
                "the cell-list periodic graph requires the optional 'pme' "
                "dependency"
            ) from error
        version = importlib.metadata.version("vesin-torch")
        major_minor = tuple(int(part) for part in version.split(".")[:2])
        if major_minor != (0, 6):
            raise RuntimeError(
                "the certified cell-list graph requires vesin-torch 0.6.x"
            )
        vesin_neighbor_list = vesin_torch.NeighborList(
            cutoff=cutoff_value,
            full_list=True,
            sorted=False,
            algorithm="cell_list",
            skin=0.0,
        )

    for structure in range(num_structures):
        node_index = torch.nonzero(batch_long == structure, as_tuple=False).flatten()
        structure_pos = pos_topology.index_select(0, node_index)
        structure_cell = cells[structure]
        inverse_cell = torch.linalg.inv(structure_cell)
        fractional = structure_pos @ inverse_cell
        fractional_span = fractional.amax(dim=0) - fractional.amin(dim=0)
        reciprocal_norm = inverse_cell.norm(dim=0)
        # For q = displacement @ inverse_cell, Cauchy-Schwarz gives
        # |q_i| <= cutoff * ||inverse_cell[:, i]||.  Since
        # q_i = fractional_source_i - fractional_destination_i + shift_i,
        # adding the observed fractional span bounds every admissible integer
        # shift without assuming an orthogonal or reduced cell.
        limits = torch.ceil(cutoff_value * reciprocal_norm + fractional_span).to(
            dtype=torch.long
        )
        limits = torch.where(
            periodic_axes[structure],
            limits,
            torch.zeros_like(limits),
        )
        limit_values = [int(value) for value in limits]
        num_images = prod(2 * value + 1 for value in limit_values)
        if max_cell_images is not None and num_images > int(max_cell_images):
            raise ValueError(
                f"periodic image enumeration requires {num_images} cell shifts, "
                f"exceeding max_cell_images={int(max_cell_images)}"
            )
        if vesin_neighbor_list is not None:
            pairs, shifts, distances = vesin_neighbor_list.compute(
                points=structure_pos,
                box=structure_cell,
                periodic=periodic_axes[structure],
                quantities="PSd",
            )
            pairs = torch.as_tensor(
                pairs, device=pos.device, dtype=torch.long
            ).reshape(-1, 2)
            shifts = torch.as_tensor(
                shifts, device=pos.device, dtype=torch.long
            ).reshape(-1, 3)
            distances = torch.as_tensor(
                distances, device=pos.device, dtype=pos.dtype
            ).reshape(-1)
            if not (
                pairs.shape[0] == shifts.shape[0] == distances.shape[0]
            ):
                raise RuntimeError(
                    "vesin returned inconsistent periodic neighbor arrays"
                )
            strict_self = pairs[:, 0].eq(pairs[:, 1]) & shifts.eq(0).all(
                dim=-1
            )
            keep = distances.lt(cutoff_value) & ~strict_self
            pairs = pairs[keep]
            shifts = shifts[keep]
            distances = distances[keep]
            if bool(distances.eq(0).any().detach().cpu()):
                raise ValueError(
                    "periodic graph contains coincident distinct atom images"
                )
            if pairs.numel() > 0:
                # Vesin defines D = r_j - r_i + S @ cell.  This module's
                # directed convention is r_src + S @ cell - r_dst, hence
                # src=j and dst=i with the same integer shift.
                edge_src_parts.append(
                    node_index.index_select(0, pairs[:, 1])
                )
                edge_dst_parts.append(
                    node_index.index_select(0, pairs[:, 0])
                )
                cell_shift_parts.append(shifts)
            continue
        shift_axes = [
            torch.arange(
                -limit,
                limit + 1,
                dtype=torch.long,
                device=pos.device,
            )
            for limit in limit_values
        ]
        shifts = torch.cartesian_prod(*shift_axes).reshape(-1, 3)
        identity = torch.eye(
            int(node_index.shape[0]), dtype=torch.bool, device=pos.device
        )

        for shift_start in range(0, num_images, int(image_chunk_size)):
            shift_block = shifts[shift_start : shift_start + int(image_chunk_size)]
            shift_cartesian = shift_block.to(dtype=pos.dtype) @ structure_cell
            vectors = (
                structure_pos[None, :, None, :]
                + shift_cartesian[:, None, None, :]
                - structure_pos[None, None, :, :]
            )
            distance_squared = vectors.square().sum(dim=-1)
            zero_shift = shift_block.eq(0).all(dim=-1)
            allowed_zero = zero_shift[:, None, None] & identity[None, :, :]
            invalid_zero = distance_squared.eq(0) & ~allowed_zero
            if bool(invalid_zero.any()):
                raise ValueError(
                    "periodic graph contains coincident distinct atom images"
                )
            within_cutoff = (distance_squared < cutoff_squared) & ~allowed_zero
            shift_local, source_local, destination_local = torch.nonzero(
                within_cutoff, as_tuple=True
            )
            if shift_local.numel() == 0:
                continue
            edge_src_parts.append(node_index.index_select(0, source_local))
            edge_dst_parts.append(node_index.index_select(0, destination_local))
            cell_shift_parts.append(shift_block.index_select(0, shift_local))

    if not edge_src_parts:
        edge_index = torch.empty(2, 0, dtype=torch.long, device=pos.device)
        cell_shift = torch.empty(0, 3, dtype=torch.long, device=pos.device)
    else:
        edge_index = torch.stack([torch.cat(edge_src_parts), torch.cat(edge_dst_parts)])
        cell_shift = torch.cat(cell_shift_parts)
    return PeriodicRadiusGraph(
        edge_index=edge_index,
        cell_shift=cell_shift,
        batch=batch_long,
        backend=resolved_backend,
    )


__all__ = [
    "PERIODIC_RADIUS_GRAPH_DENSE_BACKEND",
    "PERIODIC_RADIUS_GRAPH_VESIN_BACKEND",
    "PeriodicRadiusGraph",
    "periodic_radius_graph",
]
