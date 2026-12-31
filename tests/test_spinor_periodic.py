import itertools

import pytest
import torch

from ictc_volth.data.spinor_graph import (
    PERIODIC_RADIUS_GRAPH_DENSE_BACKEND,
    PERIODIC_RADIUS_GRAPH_VESIN_BACKEND,
    periodic_radius_graph,
)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _edge_key_set(
    edge_index: torch.Tensor,
    cell_shift: torch.Tensor,
) -> set[tuple[int, int, int, int, int]]:
    return {
        (int(src), int(dst), int(sx), int(sy), int(sz))
        for (src, dst), (sx, sy, sz) in zip(edge_index.T.tolist(), cell_shift.tolist())
    }


def test_periodic_radius_graph_finds_only_across_boundary_neighbors():
    device = _device()
    pos = torch.tensor(
        [[0.1, 0.0, 0.0], [2.3, 0.0, 0.0]],
        dtype=torch.float64,
        device=device,
    )
    cell = torch.diag(torch.tensor([2.5, 3.0, 4.0], dtype=pos.dtype, device=device))
    graph = periodic_radius_graph(pos, cell, 0.5)
    assert _edge_key_set(graph.edge_index, graph.cell_shift) == {
        (1, 0, -1, 0, 0),
        (0, 1, 1, 0, 0),
    }


def test_periodic_radius_graph_matches_brute_force_for_triclinic_cell():
    device = _device()
    cell = torch.tensor(
        [[1.4, 0.0, 0.0], [0.6, 1.2, 0.0], [0.2, 0.3, 1.1]],
        dtype=torch.float64,
        device=device,
    )
    fractional = torch.tensor(
        [[0.05, 0.10, 0.20], [0.85, 0.80, 0.90], [0.40, 0.25, 0.65]],
        dtype=cell.dtype,
        device=device,
    )
    pos = fractional @ cell
    cutoff = 1.35
    graph = periodic_radius_graph(pos, cell, cutoff, image_chunk_size=3)

    expected = set()
    for shift in itertools.product(range(-4, 5), repeat=3):
        shift_tensor = torch.tensor(shift, dtype=pos.dtype, device=device)
        for source in range(pos.shape[0]):
            for destination in range(pos.shape[0]):
                if source == destination and shift == (0, 0, 0):
                    continue
                vector = pos[source] + shift_tensor @ cell - pos[destination]
                if 0 < float(vector.norm()) < cutoff:
                    expected.add((source, destination, *shift))
    assert _edge_key_set(graph.edge_index, graph.cell_shift) == expected


def test_vesin_cell_list_periodic_graph_matches_dense_triclinic_graph():
    pytest.importorskip("vesin_torch")
    device = _device()
    cell = torch.tensor(
        [[3.4, 0.0, 0.0], [0.6, 3.2, 0.0], [0.2, 0.3, 3.1]],
        dtype=torch.float64,
        device=device,
    )
    fractional = torch.tensor(
        [[0.05, 0.10, 0.20], [0.85, 0.80, 0.90], [0.40, 0.25, 0.65]],
        dtype=cell.dtype,
        device=device,
    )
    positions = fractional @ cell
    dense = periodic_radius_graph(
        positions,
        cell,
        1.45,
        backend=PERIODIC_RADIUS_GRAPH_DENSE_BACKEND,
    )
    cell_list = periodic_radius_graph(
        positions,
        cell,
        1.45,
        backend=PERIODIC_RADIUS_GRAPH_VESIN_BACKEND,
    )

    assert cell_list.backend == PERIODIC_RADIUS_GRAPH_VESIN_BACKEND
    assert _edge_key_set(
        cell_list.edge_index, cell_list.cell_shift
    ) == _edge_key_set(dense.edge_index, dense.cell_shift)


def test_periodic_radius_graph_includes_multiple_self_images_and_respects_pbc():
    device = _device()
    pos = torch.zeros(1, 3, dtype=torch.float64, device=device)
    cell = torch.diag(torch.tensor([0.8, 1.1, 2.0], dtype=pos.dtype, device=device))
    pbc = torch.tensor([True, False, False], device=device)
    graph = periodic_radius_graph(pos, cell, 1.7, pbc=pbc)
    assert _edge_key_set(graph.edge_index, graph.cell_shift) == {
        (0, 0, -2, 0, 0),
        (0, 0, -1, 0, 0),
        (0, 0, 1, 0, 0),
        (0, 0, 2, 0, 0),
    }


def test_periodic_radius_graph_rejects_invalid_inputs_and_image_explosion():
    pos = torch.zeros(1, 3)
    with pytest.raises(ValueError, match="positive"):
        periodic_radius_graph(pos, torch.eye(3), 0.0)
    with pytest.raises(ValueError, match="non-singular"):
        periodic_radius_graph(pos, torch.zeros(3, 3), 1.0)
    with pytest.raises(TypeError, match="bool"):
        periodic_radius_graph(pos, torch.eye(3), 1.0, pbc=torch.ones(3))
    with pytest.raises(ValueError, match="max_cell_images"):
        periodic_radius_graph(
            pos,
            torch.eye(3) * 0.1,
            2.0,
            max_cell_images=100,
        )
