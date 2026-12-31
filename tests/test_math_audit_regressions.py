from __future__ import annotations

import math

import torch
from e3nn import o3

from ictc_volth.backends.ictd_orbital import harmonic_values
from ictc_volth.models.ictd_layers import (
    ShellPairLatentMP,
    _ictd_to_e3nn_q_cpu_f64,
    _lookup_dense_edge_index_table,
)


def test_legacy_27_image_edge_table_encoding_is_unchanged():
    edge_lookup = {}
    edge_index = 0
    for sx in (-1, 0, 1):
        for sy in (-1, 0, 1):
            for sz in (-1, 0, 1):
                edge_lookup[(0, 1, (sx, sy, sz))] = edge_index
                edge_index += 1

    table = ShellPairLatentMP._build_edge_index_table(
        edge_lookup, torch.device("cpu"),
    )
    assert table.shape == (2, 2, 27)
    for shift, expected in (
        (key[2], value) for key, value in edge_lookup.items()
    ):
        sx, sy, sz = shift
        legacy_shift_id = (sx + 1) * 9 + (sy + 1) * 3 + (sz + 1)
        assert int(table[0, 1, legacy_shift_id]) == expected


def test_edge_table_supports_large_shifts_without_clamping_wrong_image():
    edge_lookup = {
        (0, 1, (1, -1, 0)): 3,
        (0, 1, (2, -1, 0)): 7,
        (1, 0, (-2, 1, 0)): 11,
    }
    table = ShellPairLatentMP._build_edge_index_table(
        edge_lookup, torch.device("cpu"),
    )
    assert table.shape == (2, 2, 125)

    edge_index, valid = _lookup_dense_edge_index_table(
        table,
        torch.tensor([0, 0, 1, 0, 2]),
        torch.tensor([1, 1, 0, 1, 1]),
        torch.tensor(
            [
                [1, -1, 0],
                [2, -1, 0],
                [-2, 1, 0],
                [3, -1, 0],
                [1, -1, 0],
            ]
        ),
    )
    assert edge_index[:3].tolist() == [3, 7, 11]
    assert valid.tolist() == [True, True, True, False, False]


def test_high_l_harmonic_bridge_is_exact_out_of_sample_through_l5():
    generator = torch.Generator(device="cpu")
    generator.manual_seed(20260718)
    directions = torch.randn(257, 3, generator=generator, dtype=torch.float64)
    directions = directions / directions.norm(dim=-1, keepdim=True)

    for l in range(6):
        component_scale = math.sqrt(
            float(math.prod(range(1, 2 * l + 2, 2)))
        )
        ictd = component_scale * harmonic_values(
            l, directions, normalize=True,
        ).to(torch.float64)
        e3nn = o3.spherical_harmonics(
            l,
            directions,
            normalize=True,
            normalization="component",
        ).to(torch.float64)
        bridge = _ictd_to_e3nn_q_cpu_f64(l)
        identity = torch.eye(2 * l + 1, dtype=torch.float64)
        assert torch.allclose(bridge.T @ bridge, identity, atol=3.0e-12, rtol=0.0)
        assert torch.allclose(ictd @ bridge, e3nn, atol=3.0e-11, rtol=0.0)
