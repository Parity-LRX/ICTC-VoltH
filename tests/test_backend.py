import sys

import pytest
import torch

from ictc_volth.backends import ictd_orbital
from ictc_volth.backends import (
    DoubleCoverO3Irrep,
    build_double_cover_o3_cg,
    build_double_cover_o3_matrix_basis,
    check_double_cover_o3_equivariance,
    double_cover_o3_rotation,
)
from ictc_volth.backends.ictd_orbital import harmonic_values
from ictc_volth.backends.ictd_orbital import pyscf_spherical_to_ictd_transform
from ictc_volth.models.ictd_layers import (
    EquivariantGraphNorm,
    ICTDEdgeUpdateBlock,
    ParityAwareEquivariantGraphNorm,
    StandaloneEquivariantChannelLinearSO3Rect,
    _merge_carrier_flat,
    _merge_flat_irreps,
    _split_carrier_flat,
    _split_flat_irreps,
    make_o3_carriers,
)


def test_rectangular_equivariant_linear_bias_is_scalar_only():
    linear = StandaloneEquivariantChannelLinearSO3Rect(
        in_channels=3,
        out_channels=5,
        lmax=3,
        bias=True,
    )
    assert linear.adapters[0].bias is not None
    assert all(adapter.bias is None for adapter in linear.adapters[1:])


def test_double_cover_backend_equivariance_cpu():
    result = check_double_cover_o3_equivariance(
        DoubleCoverO3Irrep(0, 1, 1),
        DoubleCoverO3Irrep(1, 2, -1, two_s=0),
        DoubleCoverO3Irrep(1, 3, -1),
        device="cpu",
        dtype=torch.complex128,
        ntrials=3,
    )
    assert result["passed"], result


def test_arbitrary_spin_cg_shape():
    ir1 = DoubleCoverO3Irrep(2, 2, 1, two_s=2)
    ir2 = DoubleCoverO3Irrep(1, 2, -1, two_s=0)
    ir3 = DoubleCoverO3Irrep(2, 4, -1, two_s=2)
    cg = build_double_cover_o3_cg(ir1, ir2, ir3)
    assert cg.shape == (3, 3, 5)
    assert torch.is_complex(cg)
    assert float(cg.abs().max()) > 0.0


def test_double_cover_matrix_basis_equivariance_cpu():
    paths = [
        (DoubleCoverO3Irrep(0, 1, 1), DoubleCoverO3Irrep(0, 1, 1), DoubleCoverO3Irrep(0, 0, 1, two_s=0)),
        (DoubleCoverO3Irrep(0, 1, 1), DoubleCoverO3Irrep(1, 1, -1), DoubleCoverO3Irrep(1, 2, -1, two_s=0)),
        (DoubleCoverO3Irrep(1, 1, -1), DoubleCoverO3Irrep(1, 3, -1), DoubleCoverO3Irrep(1, 2, 1, two_s=0)),
    ]
    axis = torch.tensor([0.2, 0.3, 0.4], dtype=torch.float64)
    for row_ir, col_ir, out_ir in paths:
        basis = build_double_cover_o3_matrix_basis(row_ir, col_ir, out_ir)
        dr = double_cover_o3_rotation(row_ir, axis, 0.37)
        dc = double_cover_o3_rotation(col_ir, axis, 0.37)
        dout = double_cover_o3_rotation(out_ir, axis, 0.37)
        errs = []
        for q in range(out_ir.dim):
            lhs = dr @ basis[q] @ dc.conj().T
            rhs = sum(dout[p, q] * basis[p] for p in range(out_ir.dim))
            errs.append(float((lhs - rhs).abs().max()))
        assert max(errs) < 1.0e-8


def test_pyscf_spherical_to_ictd_transform_orthogonal_l0_to_l4():
    for l in range(5):
        transform = pyscf_spherical_to_ictd_transform(l)
        eye = torch.eye(2 * l + 1, dtype=transform.dtype)
        assert transform.shape == (2 * l + 1, 2 * l + 1)
        assert float((transform.T @ transform - eye).abs().max()) < 1.0e-10


def test_supported_orbital_transforms_do_not_import_pyscf(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyscf", None)
    ictd_orbital._pyscf_spherical_to_ictd_cpu_f64.cache_clear()
    ictd_orbital._openmx_spherical_to_ictd_cpu_f64.cache_clear()
    ictd_orbital._abacus_spherical_to_ictd_cpu_f64.cache_clear()
    for l in range(5):
        transform = ictd_orbital.pyscf_spherical_to_ictd_transform(l)
        assert transform.shape == (2 * l + 1, 2 * l + 1)
    for l in range(4):
        transform = ictd_orbital.openmx_spherical_to_ictd_transform(l)
        assert transform.shape == (2 * l + 1, 2 * l + 1)
    for l in range(5):
        transform = ictd_orbital.abacus_spherical_to_ictd_transform(l)
        assert transform.shape == (2 * l + 1, 2 * l + 1)


def test_builtin_cart2sph_table_matches_pyscf_when_available():
    pyscf_gto = pytest.importorskip("pyscf.gto")
    for l in range(5):
        expected = torch.as_tensor(pyscf_gto.cart2sph(l), dtype=torch.float64)
        observed = ictd_orbital._pyscf_cart2sph_builtin_cpu_f64(l)
        assert torch.equal(observed, expected)


def test_double_cover_electron_shell_carriers_exhaust_product_dims_l0_to_l4():
    for l in range(5):
        parity = 1 if l % 2 == 0 else -1
        dims = [
            DoubleCoverO3Irrep(l, two_j, parity, two_s=1).dim
            for two_j in range(abs(2 * l - 1), 2 * l + 2, 2)
        ]
        assert sum(dims) == (2 * l + 1) * 2


def test_higher_l_matrix_basis_equivariance_smoke():
    paths = [
        (DoubleCoverO3Irrep(0, 1, 1), DoubleCoverO3Irrep(2, 3, 1), DoubleCoverO3Irrep(2, 4, 1, two_s=0)),
        (DoubleCoverO3Irrep(1, 1, -1), DoubleCoverO3Irrep(2, 5, 1), DoubleCoverO3Irrep(2, 4, -1, two_s=0)),
        (DoubleCoverO3Irrep(2, 3, 1), DoubleCoverO3Irrep(2, 5, 1), DoubleCoverO3Irrep(1, 2, 1, two_s=0)),
        (DoubleCoverO3Irrep(3, 5, -1), DoubleCoverO3Irrep(3, 7, -1), DoubleCoverO3Irrep(1, 2, 1, two_s=0)),
    ]
    axis = torch.tensor([0.1, 0.7, -0.2], dtype=torch.float64)
    for row_ir, col_ir, out_ir in paths:
        basis = build_double_cover_o3_matrix_basis(row_ir, col_ir, out_ir)
        dr = double_cover_o3_rotation(row_ir, axis, -0.19)
        dc = double_cover_o3_rotation(col_ir, axis, -0.19)
        dout = double_cover_o3_rotation(out_ir, axis, -0.19)
        errs = []
        for q in range(out_ir.dim):
            lhs = dr @ basis[q] @ dc.conj().T
            rhs = sum(dout[p, q] * basis[p] for p in range(out_ir.dim))
            errs.append(float((lhs - rhs).abs().max()))
        assert max(errs) < 1.0e-8


def test_harmonic_values_rotation_equivariance_cpu():
    vectors = torch.randn(8, 3, dtype=torch.float64)
    axis = torch.tensor([0.4, -0.1, 0.2], dtype=torch.float64)
    angle = -0.23
    d1 = double_cover_o3_rotation(DoubleCoverO3Irrep(1, 2, -1, two_s=0), axis, angle).real
    perm = torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float64)
    r_xyz = perm.T @ d1 @ perm
    for l in [0, 1, 2]:
        d_l = double_cover_o3_rotation(
            DoubleCoverO3Irrep(l, 2 * l, 1 if l % 2 == 0 else -1, two_s=0),
            axis,
            angle,
        ).real
        lhs = harmonic_values(l, vectors @ r_xyz.T)
        rhs = harmonic_values(l, vectors) @ d_l.T
        assert float((lhs - rhs).abs().max()) < 1.0e-8


def test_graph_norm_preserves_o3_equivariance_and_high_l_magnitude():
    torch.manual_seed(7)
    channels = 3
    lmax = 3
    blocks = {
        l: torch.randn(11, channels, 2 * l + 1, dtype=torch.float64)
        for l in range(lmax + 1)
    }
    x = _merge_flat_irreps(blocks, channels, lmax)
    norm = EquivariantGraphNorm(channels, lmax).to(dtype=torch.float64)

    axis = torch.tensor([0.3, -0.4, 0.2], dtype=torch.float64)
    rotated_blocks = {}
    rotations = {}
    for l, block in blocks.items():
        ir = DoubleCoverO3Irrep(
            l, 2 * l, 1 if l % 2 == 0 else -1, two_s=0,
        )
        d_l = double_cover_o3_rotation(ir, axis, 0.41).real
        rotations[l] = d_l
        rotated_blocks[l] = block @ d_l.T
    x_rot = _merge_flat_irreps(rotated_blocks, channels, lmax)

    y = _split_flat_irreps(norm(x), channels, lmax)
    y_rot = _split_flat_irreps(norm(x_rot), channels, lmax)
    for l in range(lmax + 1):
        assert torch.allclose(
            y_rot[l], y[l] @ rotations[l].T, atol=1.0e-10, rtol=1.0e-10,
        )
        assert torch.allclose(
            y[l].mean(dim=(0, 1)), torch.zeros_like(y[l].mean(dim=(0, 1))),
            atol=1.0e-12, rtol=0.0,
        )

    # l=0 is graph-RMS normalised, whereas every non-scalar block retains
    # the norm of its graph-centred input at the identity affine setting.
    expected_scalar_rms = torch.tensor(
        1.0, dtype=y[0].dtype,
    )
    assert torch.allclose(
        y[0].pow(2).mean(), expected_scalar_rms,
        atol=3.0e-5, rtol=0.0,
    )
    for l in range(1, lmax + 1):
        centred = blocks[l] - blocks[l].mean(dim=(0, 1), keepdim=True)
        assert torch.allclose(y[l].norm(), centred.norm(), atol=1.0e-12, rtol=1.0e-12)


def test_parity_aware_graph_norm_matches_reference_scope_and_inversion():
    torch.manual_seed(11)
    channels = 3
    carriers = make_o3_carriers(2, include_l0_opposite=True)
    blocks = {
        carrier: torch.randn(
            9, channels, 2 * carrier[0] + 1, dtype=torch.float64,
        )
        for carrier in carriers
    }
    norm = ParityAwareEquivariantGraphNorm(
        carriers, channels,
    ).to(dtype=torch.float64)
    out = norm(blocks)
    inverted = norm({
        carrier: int(carrier[1]) * block
        for carrier, block in blocks.items()
    })
    for carrier in carriers:
        assert torch.allclose(
            out[carrier].mean(dim=(0, 1)),
            torch.zeros_like(out[carrier].mean(dim=(0, 1))),
            atol=1.0e-12,
            rtol=0.0,
        )
        assert torch.allclose(
            inverted[carrier],
            int(carrier[1]) * out[carrier],
            atol=1.0e-12,
            rtol=1.0e-12,
        )
        if carrier[0] > 0:
            centred = blocks[carrier] - blocks[carrier].mean(
                dim=(0, 1), keepdim=True,
            )
            assert torch.allclose(
                out[carrier].norm(), centred.norm(),
                atol=1.0e-12, rtol=1.0e-12,
            )

    edge_layer = ICTDEdgeUpdateBlock(
        channels=channels,
        lmax=2,
        radial_basis=4,
        edge_update_mode="no-multi",
        use_opposite_parity=True,
        equivariant_norm="graph",
        use_post_linear=True,
    )
    assert isinstance(edge_layer.norm_c, ParityAwareEquivariantGraphNorm)
    assert edge_layer.tp_post_linear_c is not None


def test_graph_norm_zero_scalar_carriers_have_finite_backward():
    """RMS stabilisation must cover the sqrt derivative at exact zero."""
    channels = 3
    lmax = 2

    flat = torch.zeros(
        7,
        channels * sum(2 * l + 1 for l in range(lmax + 1)),
        dtype=torch.float64,
        requires_grad=True,
    )
    canonical = EquivariantGraphNorm(channels, lmax).to(dtype=torch.float64)
    # Unit upstream gradient is stricter than a squared-zero loss, whose
    # own zero derivative can accidentally mask an infinite sqrt derivative.
    canonical(flat).sum().backward()
    assert flat.grad is not None
    assert torch.isfinite(flat.grad).all()

    carriers = make_o3_carriers(lmax, include_l0_opposite=True)
    blocks = {
        carrier: torch.zeros(
            7,
            channels,
            2 * carrier[0] + 1,
            dtype=torch.float64,
            requires_grad=True,
        )
        for carrier in carriers
    }
    parity = ParityAwareEquivariantGraphNorm(
        carriers, channels,
    ).to(dtype=torch.float64)
    sum(value.sum() for value in parity(blocks).values()).backward()
    for block in blocks.values():
        assert block.grad is not None
        assert torch.isfinite(block.grad).all()


def test_two_layer_parity_aware_edge_update_is_inversion_equivariant():
    """The full carrier chain must transform slot-by-slot under inversion.

    A first canonical×bond TP creates opposite-parity l>0 slots.  A second
    carrier-aware TP is necessary to create the pseudoscalar (0,-1) slot;
    this is the channel that a rotation-only test cannot exercise.
    """
    torch.manual_seed(19)
    channels = 2
    lmax = 2
    carriers = make_o3_carriers(lmax, include_l0_opposite=True)
    layers = [
        ICTDEdgeUpdateBlock(
            channels=channels,
            lmax=lmax,
            radial_basis=4,
            edge_contraction_order=0,
            edge_update_mode="no-multi",
            use_opposite_parity=True,
            use_equivariant_gate=True,
            use_post_linear=True,
            preserve_input_streams=True,
        ).to(dtype=torch.float64)
        for _ in range(2)
    ]
    assert all(
        layer.fc[-1].out_features == len(carriers) * channels
        for layer in layers
    )
    assert all(
        layer.fc[-1].out_features < layer.tp.num_paths * channels
        for layer in layers
    )
    assert all(layer.tp_equivariant_gate is not None for layer in layers)
    assert all(layer.tp_post_linear_c is not None for layer in layers)
    assert all(
        layer.tp_equivariant_gate.in_features
        == 3 * layer.tp.path_counts_by_l_parity[(0, 1)] * channels
        for layer in layers
    )
    assert all(
        layer.tp_equivariant_gate.out_features
        == len([carrier for carrier in carriers if carrier[0] > 0]) * channels
        for layer in layers
    )
    assert all(layer.preserve_input_streams for layer in layers)
    assert all(
        layer.tp_message_linear_c.in_channels_by_carrier[(l, p)]
        == 3 * layer.tp.path_counts_by_l_parity.get((l, p), 0) * channels
        for layer in layers
        for l, p in carriers
    )

    node_blocks = {
        l: torch.randn(3, channels, 2 * l + 1, dtype=torch.float64)
        for l in range(lmax + 1)
    }
    node_state = _merge_flat_irreps(node_blocks, channels, lmax)
    edge_blocks = {}
    for l, parity in carriers:
        canonical = 1 if l % 2 == 0 else -1
        edge_blocks[(l, parity)] = (
            torch.randn(4, channels, 2 * l + 1, dtype=torch.float64)
            if parity == canonical
            else torch.zeros(4, channels, 2 * l + 1, dtype=torch.float64)
        )
    edge_state = _merge_carrier_flat(edge_blocks, carriers, channels)
    edge_src = torch.tensor([0, 1, 2, 0], dtype=torch.long)
    edge_dst = torch.tensor([1, 2, 0, 2], dtype=torch.long)
    vectors = torch.tensor(
        [[0.4, -0.2, 0.7], [-0.3, 0.8, 0.1], [0.6, 0.5, -0.4], [0.2, 0.3, 0.9]],
        dtype=torch.float64,
    )
    edge_attrs = {
        l: harmonic_values(l, vectors, normalize=True).unsqueeze(1)
        for l in range(lmax + 1)
    }
    edge_feats = torch.randn(4, 4, dtype=torch.float64)

    state_1 = layers[0](
        node_state_flat=node_state,
        edge_state_flat=edge_state,
        edge_src=edge_src,
        edge_dst=edge_dst,
        edge_attrs=edge_attrs,
        edge_feats=edge_feats,
    )
    state_1_blocks = _split_carrier_flat(state_1, carriers, channels)
    node_carriers_1 = {}
    for l, parity in carriers:
        canonical = 1 if l % 2 == 0 else -1
        base = (
            node_blocks[l]
            if parity == canonical
            else torch.zeros(3, channels, 2 * l + 1, dtype=torch.float64)
        )
        aggregated = torch.zeros_like(base).index_add(
            0, edge_dst, state_1_blocks[(l, parity)],
        )
        node_carriers_1[(l, parity)] = base + aggregated / (4.0 / 3.0)
    node_state_1 = _merge_carrier_flat(node_carriers_1, carriers, channels)
    state_2 = layers[1](
        node_state_flat=node_state_1,
        edge_state_flat=state_1,
        edge_src=edge_src,
        edge_dst=edge_dst,
        edge_attrs=edge_attrs,
        edge_feats=edge_feats,
    )

    inverted_node = _merge_flat_irreps(
        {
            l: (1 if l % 2 == 0 else -1) * block
            for l, block in node_blocks.items()
        },
        channels,
        lmax,
    )
    inverted_edge = _merge_carrier_flat(
        {
            carrier: int(carrier[1]) * block
            for carrier, block in edge_blocks.items()
        },
        carriers,
        channels,
    )
    inverted_attrs = {
        l: (1 if l % 2 == 0 else -1) * block
        for l, block in edge_attrs.items()
    }
    inverted_1 = layers[0](
        node_state_flat=inverted_node,
        edge_state_flat=inverted_edge,
        edge_src=edge_src,
        edge_dst=edge_dst,
        edge_attrs=inverted_attrs,
        edge_feats=edge_feats,
    )
    inverted_1_blocks = _split_carrier_flat(inverted_1, carriers, channels)
    inverted_node_carriers_1 = {}
    inverted_node_blocks = _split_flat_irreps(
        inverted_node, channels, lmax,
    )
    for l, parity in carriers:
        canonical = 1 if l % 2 == 0 else -1
        base = (
            inverted_node_blocks[l]
            if parity == canonical
            else torch.zeros(3, channels, 2 * l + 1, dtype=torch.float64)
        )
        aggregated = torch.zeros_like(base).index_add(
            0, edge_dst, inverted_1_blocks[(l, parity)],
        )
        inverted_node_carriers_1[(l, parity)] = (
            base + aggregated / (4.0 / 3.0)
        )
    inverted_node_state_1 = _merge_carrier_flat(
        inverted_node_carriers_1, carriers, channels,
    )
    inverted_2 = layers[1](
        node_state_flat=inverted_node_state_1,
        edge_state_flat=inverted_1,
        edge_src=edge_src,
        edge_dst=edge_dst,
        edge_attrs=inverted_attrs,
        edge_feats=edge_feats,
    )

    blocks_1 = _split_carrier_flat(state_1, carriers, channels)
    blocks_2 = _split_carrier_flat(state_2, carriers, channels)
    inverted_blocks_2 = _split_carrier_flat(inverted_2, carriers, channels)
    assert max(
        float(blocks_1[(l, -(1 if l % 2 == 0 else -1))].abs().max())
        for l in range(1, lmax + 1)
    ) > 1.0e-8
    assert float(blocks_2[(0, -1)].abs().max()) > 1.0e-8
    for carrier, block in blocks_2.items():
        assert torch.allclose(
            inverted_blocks_2[carrier],
            int(carrier[1]) * block,
            atol=2.0e-9,
            rtol=2.0e-9,
        )
