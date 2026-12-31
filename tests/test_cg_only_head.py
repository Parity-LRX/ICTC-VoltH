"""Tests for the DeepH-E3-style ``head_style="cg-only"`` head.

Covers:
  - parameter count (shared per output l, far smaller than banked)
  - end-to-end forward+backward (no NaN, gradients flow to backbone)
  - double-cover O(3) equivariance: rotating the input atoms produces
    a correctly-rotated output H block (matrix_basis already enforces
    spinor CG; we verify the channel-mix Linear preserves SO(3) on the
    multipole index ``q``).
"""
from __future__ import annotations

import copy

import pytest
import torch

from ictc_volth.backends import (
    DoubleCoverO3Irrep,
    double_cover_o3_rotation,
)
from ictc_volth.data.pyscf_no import generate_no_dataset
from ictc_volth.data.schema import (
    compile_block_pair_table,
    select_block_pairs,
)
from ictc_volth.models.hamiltonian_blocks import (
    assemble_hermitian_blocks,
)
from ictc_volth.models.ictd_layers import (
    OrbitalIrrepTensorProduct,
)
from ictc_volth.models.mpnn_hamiltonian import (
    CGOnlyPerLShiftScale,
    CGOnlyEquivProjection,
    DoubleCoverHamiltonianMPNN,
    HamiltonianMPNN,
    ICTDDeepHReferenceBackbone,
    ICTDFullO3FusionBackbone,
    O3OnsiteSelfTpHead,
    _CoeffStatsAccumulator,
    _FullO3RaggedSymmetricProduct,
    _ReferenceDirectFullO3Refiner,
    _deeph_reference_native_decoder_bases,
    _deeph_reference_native_decoder_carriers,
    _ReferenceCarrierGraphNorm,
    _ReferenceCarrierRMSNorm,
    _parse_final_node_carrier_spec,
    _compact_shell_zeta_indices,
    _deeph_reference_coupled_to_openmx,
    _deeph_reference_openmx_state_rotation,
    block_coupled_transform,
)


def test_deeph_reference_ictd_backbone_obeys_ao_inversion_covariance():
    """Accuracy path must retain full double-cover O(3), not only SO(3)."""
    sample = generate_no_dataset(1)[0]
    inverted = copy.deepcopy(sample)
    inverted["pos"] = -sample["pos"]
    model = HamiltonianMPNN(
        hidden_dim=32,
        head_hidden_dim=32,
        num_layers=3,
        radial_basis=128,
        radial_basis_type="gaussian",
        cutoff=7.2,
        block_cutoff=7.2,
        max_l=1,
        max_coupling_l="exact",
        equiv_channels=32,
        pair_mp_layers=0,
        head_mode="direct",
        head_style="cg-only",
        operator_mp_layers=0,
        backbone_type="ictd-fusion",
        ictd_fusion_lmax=5,
        backbone_max_l=4,
        ictd_fusion_channels=32,
        ictd_fusion_num_interaction=3,
        ictd_fusion_contraction_order=2,
        ictd_fusion_node_update_style="deeph-residual",
        ictd_fusion_angular_basis_type="harmonic",
        ictd_fusion_deeph_reference_layout=True,
        ictd_fusion_reference_early_opposite_l1=True,
        ictd_fusion_reference_shared_head_species=True,
        ictd_fusion_final_node_opposite_l1=True,
        ictd_fusion_final_edge_multiplicities=[50, 106, 104, 64, 24, 8],
        ictd_fusion_wide_head_random_init=True,
        post_backbone_edge_mp_layers=0,
        use_opposite_parity=True,
        head_onsite_source="edge_equiv_self_loop",
        species_list=[7, 8],
        max_atomic_number=8,
    ).eval()
    assert isinstance(model.backbone, ICTDDeepHReferenceBackbone)
    assert model.backbone.reference_early_opposite_l1
    assert model.model_config[
        "ictd_fusion_reference_early_opposite_l1"
    ] is True
    assert (1, 1) not in model.backbone.node_updates[0].node_out
    assert (1, 1) in model.backbone.node_updates[1].node_out
    assert (1, 1) in model.backbone.node_updates[2].node_in
    assert (1, 1) not in model.backbone.edge_updates[0].node_in
    assert (1, 1) in model.backbone.edge_updates[1].node_in
    assert (1, 1) in model.backbone.edge_updates[2].node_in
    assert any(
        kind == "physical" and out_carrier == (1, 1)
        for (
            _stream_idx, _in_carrier, _bond_l, kind, out_carrier, _scale,
        ) in model.backbone.node_updates[1].conv.tp.path_specs
    )
    assert any(
        stream_idx in (0, 1)
        and in_carrier == (1, 1)
        and kind == "physical"
        for (
            stream_idx, in_carrier, _bond_l, kind, _out_carrier, _scale,
        ) in model.backbone.edge_updates[1].conv.tp.path_specs
    )
    assert model.backbone.equivariant_norm == "per-l"
    assert all(
        isinstance(update.norm, _ReferenceCarrierRMSNorm)
        for update in list(model.backbone.node_updates)
        + list(model.backbone.edge_updates)
    )
    assert model.backbone.angular_basis_type == "harmonic"
    assert model.backbone.radial.basis_type == "gaussian"
    assert not isinstance(model.backbone.radial.gaussian_offsets, torch.nn.Parameter)
    assert not isinstance(
        model.backbone.distance_expansion.gaussian_offsets,
        torch.nn.Parameter,
    )
    assert model.backbone.node_updates[1].skip is not None
    assert model.backbone.node_updates[2].skip is None
    assert model.backbone.edge_updates[1].skip is None
    assert model.cg_only_onsite_proj is model.cg_only_offsite_proj
    assert model.cg_only_offsite_proj.num_species == 1
    assert model.cg_only_offsite_proj.channels_by_l == {
        0: 50,
        1: 106,
        2: 104,
        3: 64,
    }
    assert any(
        torch.count_nonzero(weight) > 0
        for weight in model.cg_only_offsite_proj.weights.values()
    )
    assert sum(p.numel() for p in model.parameters()) < 3_000_000
    with torch.no_grad():
        prediction = model(sample, target_kind="hcore")
        inverted_prediction = model(inverted, target_kind="hcore")

        # The compiled-table training path must bypass the dead compact
        # shell/pair branch while preserving the exact reference output.
        block_pairs = select_block_pairs(sample, block_cutoff=7.2)
        table = compile_block_pair_table(sample, block_cutoff=7.2)
        block_pair_indices = list(range(len(block_pairs)))
        param = next(model.parameters())
        fast_features = model._backbone_features(
            sample,
            param.device,
            param.dtype,
            block_pair_indices=block_pair_indices,
            compiled_table=table,
        )
        assert "pair_attr" not in fast_features
        assert "pair_lookup" not in fast_features
        assert "pair_equiv_o3" not in fast_features
        assert "pair_equiv_o3_wide" not in fast_features
        assert fast_features.get("reference_direct_edge_o3_wide")
        assert fast_features.get("edge_equiv_o3_wide")
        fast_packed = model.predict_packed_block_values_sample(
            sample,
            target_kind="hcore",
            baseline_kind="none",
            shift_mode="none",
            features=fast_features,
            block_pair_indices=block_pair_indices,
            compiled_table=table,
        )
        fast_blocks = model._packed_prediction_to_block_values(
            fast_packed,
            block_pairs,
        )
        fast_prediction = assemble_hermitian_blocks(
            int(prediction.shape[-1]),
            fast_blocks,
            device=prediction.device,
            dtype=prediction.dtype,
        )

    orbital_l = sample["spin_orbital_l"].to(prediction.device)
    ao_parity = torch.where(
        orbital_l.remainder(2).eq(0),
        torch.ones_like(orbital_l),
        -torch.ones_like(orbital_l),
    ).to(prediction.dtype)
    expected = ao_parity[:, None] * prediction * ao_parity[None, :]
    assert torch.allclose(
        inverted_prediction,
        expected,
        atol=5.0e-5,
        rtol=5.0e-5,
    )
    assert torch.allclose(
        fast_prediction,
        prediction,
        atol=5.0e-5,
        rtol=5.0e-5,
    )


def test_block_coupled_transform_maps_ictd_spin_weights_to_ao_up_down():
    """AO alpha/beta order is the reverse of ICTC's ascending spin weight."""
    sample = generate_no_dataset(1)[0]
    s_block = next(block for block in sample["basis_blocks"] if int(block["l"]) == 0)
    transform = block_coupled_transform(sample, s_block)
    expected = torch.tensor(
        [[0.0, 1.0], [1.0, 0.0]], dtype=torch.complex128,
    )
    assert torch.allclose(transform, expected, atol=1.0e-12, rtol=1.0e-12)


def test_deeph_native_decoder_exposes_explicit_spin_operator_layout():
    """Every fixed SOC basis copy retains its physical (L,S_op,J,p)."""

    seen_two_s = set()
    for row_l in range(3):
        for col_l in range(3):
            bases_by_j = _deeph_reference_native_decoder_bases(row_l, col_l)
            carriers_by_j = _deeph_reference_native_decoder_carriers(
                row_l, col_l,
            )
            assert set(bases_by_j) == set(carriers_by_j)
            expected_parity = 1 if (row_l + col_l) % 2 == 0 else -1
            for total_j in bases_by_j:
                assert len(bases_by_j[total_j]) == len(
                    carriers_by_j[total_j]
                )
                for orbital_l, two_s_op, two_j, parity in carriers_by_j[
                    total_j
                ]:
                    assert two_j == 2 * total_j
                    assert parity == expected_parity
                    assert two_s_op in (0, 2)
                    if two_s_op == 0:
                        assert total_j == orbital_l
                    else:
                        assert abs(orbital_l - 1) <= total_j <= orbital_l + 1
                    seen_two_s.add(two_s_op)
    assert seen_two_s == {0, 2}


def test_reference_direct_operator_coupling_basis_switch_preserves_path_space():
    """LxS_op and spinor-pair heads differ only by fixed multiplicity basis."""

    common = dict(
        hidden_dim=32,
        head_hidden_dim=32,
        num_layers=3,
        radial_basis=128,
        radial_basis_type="gaussian",
        cutoff=7.2,
        block_cutoff=7.2,
        max_l=2,
        max_coupling_l="exact",
        equiv_channels=32,
        pair_mp_layers=0,
        head_mode="direct",
        head_style="cg-only",
        head_shell_index_mode="within-l",
        head_shell_max_multiplicity=3,
        operator_mp_layers=0,
        backbone_type="ictd-fusion",
        ictd_fusion_lmax=5,
        backbone_max_l=4,
        ictd_fusion_channels=32,
        ictd_fusion_num_interaction=3,
        ictd_fusion_contraction_order=2,
        ictd_fusion_node_update_style="deeph-residual",
        ictd_fusion_angular_basis_type="harmonic",
        ictd_fusion_deeph_reference_layout=True,
        ictd_fusion_reference_direct_head=True,
        ictd_fusion_final_node_opposite_l1=True,
        ictd_fusion_final_edge_multiplicities=[50, 106, 104, 64, 24, 8],
        use_opposite_parity=True,
        head_onsite_source="edge_equiv_self_loop",
        species_list=[7, 8],
        max_atomic_number=8,
        matrix_basis_normalization="unit",
    )
    orbital_spin = HamiltonianMPNN(
        **common, operator_coupling_basis="orbital-spin",
    ).eval()
    spinor_pair = HamiltonianMPNN(
        **common, operator_coupling_basis="spinor-pair",
    ).eval()

    assert orbital_spin.operator_coupling_basis == "orbital-spin"
    assert spinor_pair.operator_coupling_basis == "spinor-pair"
    assert orbital_spin.model_config["explicit_spin_operator_layout"]
    assert not spinor_pair.model_config["explicit_spin_operator_layout"]
    assert orbital_spin.spin_operator_path_layout()
    assert spinor_pair.spin_operator_path_layout() == ()
    assert orbital_spin._path_specs == spinor_pair._path_specs
    assert {
        name: tuple(value.shape)
        for name, value in orbital_spin.state_dict().items()
    } == {
        name: tuple(value.shape)
        for name, value in spinor_pair.state_dict().items()
    }

    worst_forward = 0.0
    worst_reverse = 0.0
    worst_forward_label = None
    worst_reverse_label = None
    for row_l in range(3):
        for col_l in range(3):
            paths_by_k = orbital_spin._coupled_path_plan(
                row_l, col_l,
            )["paths_by_k"]
            for total_k, paths in paths_by_k.items():
                orbital_columns = []
                spinor_columns = []
                for path in paths:
                    key = path["key"]
                    orbital_basis = orbital_spin.get_buffer(
                        f"matrix_basis_{key}"
                    )
                    spinor_basis = spinor_pair.get_buffer(
                        f"matrix_basis_{key}"
                    )
                    assert orbital_basis.shape == spinor_basis.shape
                    orbital_columns.append(
                        orbital_basis.reshape(orbital_basis.shape[0], -1).T
                    )
                    spinor_columns.append(
                        spinor_basis.reshape(spinor_basis.shape[0], -1).T
                    )
                orbital_map = torch.cat(orbital_columns, dim=1)
                spinor_map = torch.cat(spinor_columns, dim=1)
                orbital_from_spinor = spinor_map @ (
                    torch.linalg.pinv(spinor_map) @ orbital_map
                )
                spinor_from_orbital = orbital_map @ (
                    torch.linalg.pinv(orbital_map) @ spinor_map
                )
                forward_residual = float(
                    (
                        (orbital_from_spinor - orbital_map).norm()
                        / orbital_map.norm()
                    ).item()
                )
                reverse_residual = float(
                    (
                        (spinor_from_orbital - spinor_map).norm()
                        / spinor_map.norm()
                    ).item()
                )
                if forward_residual > worst_forward:
                    worst_forward = forward_residual
                    worst_forward_label = (
                        row_l, col_l, int(total_k),
                        int(torch.linalg.matrix_rank(orbital_map).item()),
                        int(torch.linalg.matrix_rank(spinor_map).item()),
                        tuple(orbital_map.shape),
                    )
                if reverse_residual > worst_reverse:
                    worst_reverse = reverse_residual
                    worst_reverse_label = (
                        row_l, col_l, int(total_k),
                        int(torch.linalg.matrix_rank(orbital_map).item()),
                        int(torch.linalg.matrix_rank(spinor_map).item()),
                        tuple(spinor_map.shape),
                    )
    assert worst_forward < 2.0e-10, (
        worst_forward,
        worst_forward_label,
    )
    assert worst_reverse < 2.0e-10, (
        worst_reverse,
        worst_reverse_label,
    )


@pytest.mark.parametrize(
    "operator_coupling_basis", ["orbital-spin", "spinor-pair"],
)
def test_reference_direct_operator_coupling_basis_rotation_covariance(
    operator_coupling_basis,
):
    """Both decoder coordinates must yield the same physical SO(3) law."""

    torch.manual_seed(109)
    sample = generate_no_dataset(1)[0]
    axis = torch.tensor([0.2, -0.4, 0.7], dtype=torch.float64)
    angle = 0.31
    vector_rotation = double_cover_o3_rotation(
        DoubleCoverO3Irrep(1, 2, -1, two_s=0), axis, angle,
    ).real
    xyz_to_ictd = torch.tensor(
        [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
        dtype=torch.float64,
    )
    rotation_xyz = xyz_to_ictd.T @ vector_rotation @ xyz_to_ictd
    rotated_sample = copy.deepcopy(sample)
    rotated_sample["pos"] = (
        sample["pos"].to(torch.float64) @ rotation_xyz.T
    )
    model = HamiltonianMPNN(
        hidden_dim=4,
        head_hidden_dim=4,
        num_layers=3,
        radial_basis=128,
        radial_basis_type="gaussian",
        cutoff=7.2,
        block_cutoff=7.2,
        max_l=2,
        max_coupling_l="exact",
        equiv_channels=4,
        pair_mp_layers=0,
        head_mode="direct",
        head_style="cg-only",
        operator_mp_layers=0,
        backbone_type="ictd-fusion",
        ictd_fusion_lmax=5,
        backbone_max_l=4,
        ictd_fusion_channels=4,
        ictd_fusion_channels_by_l=[4, 4, 3, 2, 1],
        ictd_fusion_product_rank=2,
        ictd_fusion_full_o3_trunk=True,
        ictd_fusion_num_interaction=3,
        ictd_fusion_contraction_order=2,
        equivariant_norm="graph",
        ictd_fusion_final_edge_multiplicities=[50, 106, 104, 64, 24, 8],
        ictd_fusion_wide_head_random_init=True,
        ictd_fusion_reference_direct_head=True,
        use_opposite_parity=True,
        head_onsite_source="edge_equiv_self_loop",
        head_shell_index_mode="within-l",
        head_shell_max_multiplicity=3,
        species_list=[7, 8],
        max_atomic_number=8,
        operator_coupling_basis=operator_coupling_basis,
    ).eval()

    with torch.no_grad():
        prediction = model(
            sample,
            target_kind="hcore",
            baseline_kind="none",
            shift_mode="none",
        )
        rotated_prediction = model(
            rotated_sample,
            target_kind="hcore",
            baseline_kind="none",
            shift_mode="none",
        )

    ao_rotation = torch.eye(
        int(prediction.shape[-1]), dtype=torch.complex128,
    )
    for block in sample["basis_blocks"]:
        indices = torch.tensor(
            block["spin_orbital_indices"], dtype=torch.long,
        )
        sample_transform = block_coupled_transform(sample, block)
        reference_transform = _deeph_reference_coupled_to_openmx(
            int(block["l"]),
        )
        openmx_to_sample = (
            sample_transform @ reference_transform.conj().T
        )
        openmx_rotation = _deeph_reference_openmx_state_rotation(
            int(block["l"]), rotation_xyz,
        )
        block_rotation = (
            openmx_to_sample
            @ openmx_rotation
            @ openmx_to_sample.conj().T
        )
        ao_rotation[indices[:, None], indices[None, :]] = block_rotation
    ao_rotation = ao_rotation.to(dtype=prediction.dtype)
    expected = ao_rotation @ prediction @ ao_rotation.conj().T
    error = float((rotated_prediction - expected).abs().max())
    scale = float(expected.abs().max())
    assert error < 2.0e-4 + 2.0e-4 * scale, (
        operator_coupling_basis,
        error,
        scale,
    )


def test_deeph_reference_direct_head_matches_fixed_target_copy_layout():
    """The exact head is one shared edge Linear plus fixed SOC decoding."""
    sample = generate_no_dataset(1)[0]
    inverted = copy.deepcopy(sample)
    inverted["pos"] = -sample["pos"]
    axis = torch.tensor([0.2, -0.4, 0.7], dtype=torch.float64)
    angle = 0.31
    d1 = double_cover_o3_rotation(
        DoubleCoverO3Irrep(1, 2, -1, two_s=0), axis, angle,
    ).real
    xyz_to_ictd = torch.tensor(
        [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
        dtype=torch.float64,
    )
    r_xyz = xyz_to_ictd.T @ d1 @ xyz_to_ictd
    rotated = copy.deepcopy(sample)
    rotated["pos"] = sample["pos"].to(torch.float64) @ r_xyz.T
    model = HamiltonianMPNN(
        hidden_dim=32,
        head_hidden_dim=32,
        num_layers=3,
        radial_basis=128,
        radial_basis_type="gaussian",
        cutoff=7.2,
        block_cutoff=7.2,
        max_l=2,
        max_coupling_l="exact",
        equiv_channels=32,
        pair_mp_layers=0,
        head_mode="direct",
        head_style="cg-only",
        head_shift_scale=True,
        head_shift_scale_per_path=True,
        head_shell_index_mode="within-l",
        head_shell_max_multiplicity=3,
        operator_mp_layers=0,
        backbone_type="ictd-fusion",
        ictd_fusion_lmax=5,
        backbone_max_l=4,
        ictd_fusion_channels=32,
        ictd_fusion_num_interaction=3,
        ictd_fusion_contraction_order=2,
        ictd_fusion_node_update_style="deeph-residual",
        ictd_fusion_angular_basis_type="harmonic",
        ictd_fusion_deeph_reference_layout=True,
        ictd_fusion_reference_direct_head=True,
        ictd_fusion_reference_direct_init_scale=0.125,
        ictd_fusion_final_node_opposite_l1=True,
        ictd_fusion_final_edge_multiplicities=[50, 106, 104, 64, 24, 8],
        ictd_fusion_wide_head_random_init=True,
        post_backbone_edge_mp_layers=0,
        use_opposite_parity=True,
        head_onsite_source="edge_equiv_self_loop",
        species_list=[7, 8],
        max_atomic_number=8,
    ).eval()
    assert isinstance(model.backbone, ICTDDeepHReferenceBackbone)
    spin_layout = model.spin_operator_path_layout()
    assert len(spin_layout) == len(model._path_specs)
    assert {path["spin_rank"] for path in spin_layout} == {0, 1}
    assert all(path["two_j"] == 2 * path["total_j"] for path in spin_layout)
    assert model.model_config["explicit_spin_operator_layout"]
    assert not model.backbone.reference_early_opposite_l1
    first_node_tp = model.backbone.node_updates[0].conv.tp
    assert len(first_node_tp.input_stream_widths) == 3
    scalar_to_scalar_streams = {
        stream_idx
        for (
            stream_idx, in_carrier, bond_l, kind, out_carrier, _scale,
        ) in first_node_tp.path_specs
        if in_carrier == (0, 1)
        and bond_l == 0
        and kind == "physical"
        and out_carrier == (0, 1)
    }
    assert scalar_to_scalar_streams == {0, 1, 2}
    scalar_to_scalar_scales = {
        scale
        for (
            _stream_idx, in_carrier, bond_l, kind, out_carrier, scale,
        ) in first_node_tp.path_specs
        if in_carrier == (0, 1)
        and bond_l == 0
        and kind == "physical"
        and out_carrier == (0, 1)
    }
    assert len(scalar_to_scalar_scales) == 1
    assert next(iter(scalar_to_scalar_scales)) == pytest.approx(
        1.0 / (192.0 ** 0.5)
    )
    second_node_tp = model.backbone.node_updates[1].conv.tp
    for kind in ("physical", "gate"):
        for out_carrier in {
            spec[4] for spec in second_node_tp.path_specs if spec[3] == kind
        }:
            specs = [
                spec for spec in second_node_tp.path_specs
                if spec[3] == kind and spec[4] == out_carrier
            ]
            expected_elements = sum(
                second_node_tp.input_stream_widths[stream_idx][in_carrier]
                for stream_idx, in_carrier, _bond_l, _kind, _out, _scale in specs
            )
            scales = {spec[5] for spec in specs}
            assert len(scales) == 1
            assert next(iter(scales)) == pytest.approx(
                1.0 / (float(expected_elements) ** 0.5)
            )
    assert model.backbone.node_updates[0].node_pre._weight_scales[(0, 1)] == pytest.approx(
        1.0 / (64.0 ** 0.5)
    )
    assert model.backbone.node_updates[0].sc._weight_scales[(0, 1)] == pytest.approx(
        1.0 / ((64.0 * 2.0) ** 0.5)
    )
    assert model.backbone.embedding_scale == pytest.approx(1.0 / (2.0 ** 0.5))
    assert model.backbone.bond_component_scales == pytest.approx(
        (1.0, 3.0 ** 0.5, 15.0 ** 0.5, 105.0 ** 0.5, 945.0 ** 0.5)
    )
    assert model.reference_direct_readout is not None
    direct_weights = torch.cat(
        [
            linear.weight.detach().reshape(-1)
            for linear in model.reference_direct_readout.linears.values()
        ]
    )
    assert direct_weights.std().item() == pytest.approx(0.125, rel=0.05)
    assert model.model_config[
        "ictd_fusion_reference_direct_init_scale"
    ] == pytest.approx(0.125)
    assert model.cg_only_offsite_proj is None
    assert model.cg_only_onsite_proj is None
    assert sum(model._reference_direct_complex_widths.values()) == 322
    assert all(
        ICTDDeepHReferenceBackbone.FINAL_EDGE_WIDTHS[carrier]
        == 2 * complex_width
        for carrier, complex_width in model._reference_direct_complex_widths.items()
    )
    assert sum(p.numel() for p in model.parameters()) < 1_600_000

    assert model.shift_scale is not None
    affine_buckets = []
    for row_l in range(3):
        for col_l in range(3):
            for k in model._coupled_path_plan(row_l, col_l)["paths_by_k"]:
                affine_buckets.extend([
                    (False, row_l, col_l, int(k)),
                    (True, row_l, col_l, int(k)),
                ])
    model.shift_scale.register_buckets(affine_buckets)
    with torch.no_grad():
        for name, buffer in model.shift_scale.named_buffers():
            values = torch.linspace(
                0.0, 1.0, buffer.numel(), dtype=buffer.dtype,
            ).reshape_as(buffer)
            if name.startswith("scale_"):
                buffer.copy_(0.75 + 0.5 * values)
            elif name.startswith("shift_"):
                buffer.copy_(-0.02 + 0.04 * values)

    with torch.no_grad():
        prediction = model(sample, target_kind="hcore")
        model._reference_direct_edge_affine_enabled = False
        block_affine_prediction = model(sample, target_kind="hcore")
        model._reference_direct_edge_affine_enabled = True
        inverted_prediction = model(inverted, target_kind="hcore")
        rotated_prediction = model(rotated, target_kind="hcore")

        # Exercise the intentionally slower single-block reference as well
        # as the vectorized group path before checking the compiled-table
        # atomic-edge gather used by training.
        param = next(model.parameters())
        slow_features = model._backbone_features(
            sample, param.device, param.dtype,
        )
        block_pairs = select_block_pairs(sample, block_cutoff=7.2)
        pair = block_pairs[0]
        slow_coupled = model._coupled_operator_block(
            sample, pair, slow_features, param.dtype,
        )
        grouped_coupled = model._batched_coupled_operator_blocks_for_group(
            sample, [pair], slow_features, param.dtype,
        )[0]

        table = compile_block_pair_table(sample, block_cutoff=7.2)
        block_pair_indices = list(range(len(block_pairs)))
        fast_features = model._backbone_features(
            sample,
            param.device,
            param.dtype,
            block_pair_indices=block_pair_indices,
            compiled_table=table,
        )
        assert "pair_attr" not in fast_features
        assert fast_features.get("reference_direct_edge_o3_wide")
        assert fast_features.get("edge_equiv_o3_direct")
        fast_packed = model.predict_packed_block_values_sample(
            sample,
            target_kind="hcore",
            baseline_kind="none",
            shift_mode="none",
            features=fast_features,
            block_pair_indices=block_pair_indices,
            compiled_table=table,
        )
        fast_blocks = model._packed_prediction_to_block_values(
            fast_packed, block_pairs,
        )
        fast_prediction = assemble_hermitian_blocks(
            int(prediction.shape[-1]),
            fast_blocks,
            device=prediction.device,
            dtype=prediction.dtype,
        )

    orbital_l = sample["spin_orbital_l"].to(prediction.device)
    ao_parity = torch.where(
        orbital_l.remainder(2).eq(0),
        torch.ones_like(orbital_l),
        -torch.ones_like(orbital_l),
    ).to(prediction.dtype)
    expected = ao_parity[:, None] * prediction * ao_parity[None, :]
    ao_rotation = torch.eye(
        int(prediction.shape[-1]), dtype=torch.complex128,
    )
    for block in sample["basis_blocks"]:
        indices = torch.tensor(block["spin_orbital_indices"], dtype=torch.long)
        transform = block_coupled_transform(sample, block).to(torch.complex128)
        reference_transform = _deeph_reference_coupled_to_openmx(
            int(block["l"]),
        )
        openmx_to_sample = transform @ reference_transform.conj().T
        openmx_rotation = _deeph_reference_openmx_state_rotation(
            int(block["l"]), r_xyz,
        )
        block_rotation = (
            openmx_to_sample
            @ openmx_rotation
            @ openmx_to_sample.conj().T
        )
        ao_rotation[indices[:, None], indices[None, :]] = block_rotation
    ao_rotation = ao_rotation.to(
        device=prediction.device, dtype=prediction.dtype,
    )
    rotated_expected = ao_rotation @ prediction @ ao_rotation.conj().T
    assert torch.allclose(slow_coupled, grouped_coupled, atol=5.0e-5, rtol=5.0e-5)
    assert torch.allclose(
        prediction, block_affine_prediction, atol=5.0e-5, rtol=5.0e-5,
    )
    assert torch.allclose(inverted_prediction, expected, atol=5.0e-5, rtol=5.0e-5)
    assert torch.allclose(
        rotated_prediction, rotated_expected, atol=1.0e-4, rtol=1.0e-4,
    )
    assert torch.allclose(fast_prediction, prediction, atol=5.0e-5, rtol=5.0e-5)


def test_reference_f_direct_head_closes_every_exact_o3_target_carrier():
    """The f extension is parity complete through the physical k=7 edge."""
    common = dict(
        hidden_dim=8,
        head_hidden_dim=8,
        num_layers=3,
        radial_basis=128,
        radial_basis_type="gaussian",
        cutoff=7.2,
        block_cutoff=7.2,
        max_l=3,
        max_coupling_l="exact",
        equiv_channels=8,
        pair_mp_layers=0,
        head_mode="direct",
        head_style="cg-only",
        head_shell_index_mode="within-l",
        head_shell_max_multiplicity=2,
        operator_mp_layers=0,
        backbone_type="ictd-fusion",
        ictd_fusion_lmax=7,
        backbone_max_l=4,
        ictd_fusion_channels=8,
        ictd_fusion_num_interaction=3,
        ictd_fusion_contraction_order=2,
        ictd_fusion_node_update_style="deeph-residual",
        ictd_fusion_angular_basis_type="harmonic",
        ictd_fusion_deeph_reference_layout=True,
        ictd_fusion_reference_direct_head=True,
        ictd_fusion_final_edge_multiplicities=[
            50, 106, 104, 64, 24, 8, 4, 2,
        ],
        use_opposite_parity=True,
        head_onsite_source="edge_equiv_self_loop",
        species_list=[52, 83],
        max_atomic_number=83,
    )
    with pytest.raises(ValueError, match="must be explicit"):
        HamiltonianMPNN(**common)

    model = HamiltonianMPNN(
        **common,
        ictd_fusion_reference_shell_multiplicities=[2, 2, 2, 1],
    )
    assert isinstance(model.backbone, ICTDDeepHReferenceBackbone)
    assert model.backbone.reference_f_extension
    required_carriers = {
        (rank, 1) for rank in range(8)
    } | {(rank, -1) for rank in range(7)}
    assert set(model.backbone.final_edge_widths) == required_carriers
    assert set(model._reference_direct_targets_by_carrier) == required_carriers
    assert {
        (2, -1), (3, 1)
    }.issubset(model.backbone.final_node_widths)
    final_node_tp = model.backbone.node_updates[-1].conv.tp
    final_edge_tp = model.backbone.edge_updates[-1].conv.tp
    assert all(
        any(
            kind == "physical" and out_carrier == carrier
            for (
                _stream,
                _input,
                _bond_l,
                kind,
                out_carrier,
                _scale,
            ) in final_node_tp.path_specs
        )
        for carrier in {(2, -1), (3, 1)}
    )
    assert all(
        any(
            kind == "physical" and out_carrier == carrier
            for (
                _stream,
                _input,
                _bond_l,
                kind,
                out_carrier,
                _scale,
            ) in final_edge_tp.path_specs
        )
        for carrier in {(5, -1), (6, -1), (6, 1), (7, 1)}
    )
    assert all(
        model._reference_direct_complex_widths[carrier]
        == len(model._reference_direct_targets_by_carrier[carrier])
        for carrier in required_carriers
    )
    refined = HamiltonianMPNN(
        **common,
        ictd_fusion_reference_shell_multiplicities=[2, 2, 2, 1],
        ictd_fusion_reference_full_o3_refiner=True,
        ictd_fusion_reference_refiner_channels_by_l=[5, 4, 3, 2, 1],
        ictd_fusion_reference_refiner_product_rank=3,
        ictd_fusion_reference_refiner_cubic_rank=2,
    )
    assert refined.reference_direct_full_o3_refiner is not None
    assert refined.reference_direct_full_o3_refiner.input_widths == {
        carrier: refined.backbone.final_edge_widths[carrier]
        for carrier in refined.reference_direct_full_o3_refiner.refined_carriers
    }


def test_fusion_f_direct_head_requires_and_closes_high_rank_sources():
    common = dict(
        hidden_dim=8,
        head_hidden_dim=8,
        num_layers=3,
        radial_basis=128,
        radial_basis_type="gaussian",
        cutoff=7.2,
        block_cutoff=7.2,
        max_l=3,
        max_coupling_l="exact",
        equiv_channels=8,
        pair_mp_layers=0,
        head_mode="direct",
        head_style="cg-only",
        head_shell_index_mode="within-l",
        head_shell_max_multiplicity=2,
        operator_mp_layers=0,
        backbone_type="ictd-fusion",
        ictd_fusion_lmax=7,
        backbone_max_l=4,
        ictd_fusion_channels=8,
        ictd_fusion_channels_by_l=[8, 8, 6, 4, 2],
        ictd_fusion_product_rank=4,
        ictd_fusion_cubic_rank=2,
        ictd_fusion_num_interaction=3,
        ictd_fusion_contraction_order=3,
        ictd_fusion_node_update_style="ictd-product",
        ictd_fusion_angular_basis_type="harmonic",
        ictd_fusion_full_o3_trunk=True,
        ictd_fusion_canonical_o3_trunk=True,
        ictd_fusion_reference_direct_head=True,
        ictd_fusion_reference_shell_multiplicities=[2, 2, 2, 1],
        ictd_fusion_final_edge_multiplicities=[
            50, 106, 104, 64, 24, 8, 4, 2,
        ],
        use_opposite_parity=True,
        head_onsite_source="edge_equiv_self_loop",
        species_list=[52, 83],
        max_atomic_number=83,
    )
    with pytest.raises(ValueError, match="requires final-node carrier sources"):
        HamiltonianMPNN(**common)

    model = HamiltonianMPNN(
        **common,
        ictd_fusion_final_node_carriers="2o:6,3e:4",
    )
    assert isinstance(model.backbone, ICTDFullO3FusionBackbone)
    assert model.backbone.fusion_f_extension
    required_carriers = {
        (rank, 1) for rank in range(8)
    } | {(rank, -1) for rank in range(7)}
    assert set(model.backbone.final_edge_widths) == required_carriers
    assert set(model._reference_direct_targets_by_carrier) == required_carriers
    assert {(2, -1), (3, 1)}.issubset(model.backbone.final_node_widths)
    final_edge_tp = model.backbone.edge_updates[-1].conv.tp
    assert all(
        any(
            kind == "physical" and out_carrier == carrier
            for (
                _stream,
                _input,
                _bond_l,
                kind,
                out_carrier,
                _scale,
            ) in final_edge_tp.path_specs
        )
        for carrier in {(5, -1), (6, -1), (6, 1), (7, 1)}
    )
    assert all(
        model._reference_direct_complex_widths[carrier]
        == len(model._reference_direct_targets_by_carrier[carrier])
        for carrier in required_carriers
    )


def test_reference_shared_head_keeps_species_conditioned_shift_scale():
    """Sharing DeepH readout weights must not collapse target statistics."""
    sample = generate_no_dataset(1)[0]
    common = dict(
        hidden_dim=32,
        head_hidden_dim=32,
        num_layers=3,
        radial_basis=128,
        radial_basis_type="gaussian",
        cutoff=7.2,
        block_cutoff=7.2,
        max_l=1,
        max_coupling_l="exact",
        equiv_channels=32,
        pair_mp_layers=0,
        head_mode="direct",
        head_style="cg-only",
        head_shift_scale=True,
        head_shift_scale_per_path=True,
        operator_mp_layers=0,
        backbone_type="ictd-fusion",
        ictd_fusion_lmax=5,
        backbone_max_l=4,
        ictd_fusion_channels=32,
        ictd_fusion_num_interaction=3,
        ictd_fusion_contraction_order=2,
        ictd_fusion_node_update_style="deeph-residual",
        ictd_fusion_angular_basis_type="harmonic",
        ictd_fusion_deeph_reference_layout=True,
        ictd_fusion_final_node_opposite_l1=True,
        ictd_fusion_final_edge_multiplicities=[50, 106, 104, 64, 24, 8],
        post_backbone_edge_mp_layers=0,
        use_opposite_parity=True,
        head_onsite_source="edge_equiv_self_loop",
        species_list=[7, 8],
        max_atomic_number=8,
    )
    torch.manual_seed(0)
    split = HamiltonianMPNN(
        **common, ictd_fusion_reference_shared_head_species=False,
    ).eval()
    torch.manual_seed(0)
    shared = HamiltonianMPNN(
        **common, ictd_fusion_reference_shared_head_species=True,
    ).eval()
    assert split.cg_only_offsite_proj.num_species == 2
    assert shared.cg_only_offsite_proj.num_species == 1
    assert all(
        torch.count_nonzero(weight) == 0
        for model in (split, shared)
        for weight in model.cg_only_offsite_proj.weights.values()
    )

    buckets = set()
    for row_l in range(2):
        for col_l in range(2):
            for k in split._coupled_path_plan(row_l, col_l)["paths_by_k"]:
                buckets.add((True, row_l, col_l, int(k)))
                buckets.add((False, row_l, col_l, int(k)))
    for model in (split, shared):
        assert model.shift_scale is not None
        model.shift_scale.register_buckets(sorted(buckets))
        with torch.no_grad():
            for name, buffer in model.shift_scale.named_buffers():
                if name.startswith("scale_"):
                    values = torch.arange(
                        buffer.numel(), dtype=buffer.dtype,
                    ).reshape_as(buffer)
                    buffer.copy_(1.0 + 0.01 * values)
                elif name.startswith("shift_re_"):
                    values = torch.arange(
                        buffer.numel(), dtype=buffer.dtype,
                    ).reshape_as(buffer)
                    buffer.copy_(0.1 + 0.001 * values)
                elif name.startswith("shift_im_"):
                    values = torch.arange(
                        buffer.numel(), dtype=buffer.dtype,
                    ).reshape_as(buffer)
                    buffer.copy_(-0.05 - 0.001 * values)

    with torch.no_grad():
        split_prediction = split(sample, target_kind="hcore")
        shared_prediction = shared(sample, target_kind="hcore")
    assert torch.allclose(
        shared_prediction,
        split_prediction,
        atol=2.0e-5,
        rtol=2.0e-5,
    )


def test_full_o3_pair_carrier_residual_preserves_canonical_and_opposite_paths():
    """The zero-parameter bypass must cover the canonical k=1-like path too.

    The s-p Hamiltonian block selects a canonical carrier, so a regression
    that checks only the newly-created opposite slot would miss the main
    accuracy motivation for this switch.
    """

    class _ShellPair:
        pair_equiv_gates = {
            "0": lambda x: x.new_full((x.shape[0], 1), 0.25),
        }

        @staticmethod
        def _build_edge_index_table(_edge_lookup, device):
            table = torch.full((2, 2, 27), -1, device=device, dtype=torch.long)
            table[0, 1, 13] = 0
            return table

    class _PairLift:
        pair_mp_layers = 0
        max_backbone_l = 0
        equiv_channels = 1
        shell_pair_mp = _ShellPair()
        ictd_pair_carrier_residual = False
        pair_carrier_residual_gain = None

    row_atom = torch.tensor([0, 0])
    col_atom = torch.tensor([1, 0])
    cell_shift = torch.zeros(2, 3, dtype=torch.long)
    features = {
        "pair_attr": torch.zeros(2, 1),
        "pair_row_atom": row_atom,
        "pair_col_atom": col_atom,
        "pair_cell_shift": cell_shift,
        "pair_equiv": {0: torch.tensor([[[10.0]], [[20.0]]])},
        "edge_equiv_o3": {
            (0, 1): torch.tensor([[[2.0]]]),
            (0, -1): torch.tensor([[[3.0]]]),
        },
        "node_equiv_from_edge_agg_o3": {
            (0, 1): torch.tensor([[[5.0]], [[0.0]]]),
            (0, -1): torch.tensor([[[7.0]], [[0.0]]]),
        },
        "edge_lookup": {(0, 1, (0, 0, 0)): 0},
    }

    lift = _PairLift()
    baseline = DoubleCoverHamiltonianMPNN._build_pair_equiv_o3(
        lift, {}, features,
    )
    assert torch.equal(baseline[(0, 1)], features["pair_equiv"][0])
    assert torch.equal(
        baseline[(0, -1)], torch.tensor([[[0.75]], [[1.75]]]),
    )

    lift.ictd_pair_carrier_residual = True
    lift.pair_carrier_residual_gain = torch.zeros(1, 2)
    zero_gain = DoubleCoverHamiltonianMPNN._build_pair_equiv_o3(
        lift, {}, features,
    )
    for carrier in baseline:
        assert torch.equal(zero_gain[carrier], baseline[carrier])

    lift.pair_carrier_residual_gain = torch.ones(1, 2)
    residual = DoubleCoverHamiltonianMPNN._build_pair_equiv_o3(
        lift, {}, features,
    )
    assert torch.equal(
        residual[(0, 1)], torch.tensor([[[12.0]], [[25.0]]]),
    )
    assert torch.equal(
        residual[(0, -1)], torch.tensor([[[3.75]], [[8.75]]]),
    )
    # The direct bypass must not mutate the legacy canonical feature tensor.
    assert torch.equal(
        features["pair_equiv"][0], torch.tensor([[[10.0]], [[20.0]]]),
    )


def _small_model(head_style: str, hidden_dim: int = 16):
    """Tiny model factory for tests — keeps build time under a second
    (no Bridge-U, just lightweight backbone)."""
    return HamiltonianMPNN(
        hidden_dim=hidden_dim,
        num_layers=1,
        radial_basis=4,
        cutoff=6.0,
        max_l=2,
        max_coupling_l=2,
        block_cutoff=6.0,
        backbone_type="lightweight",
        head_style=head_style,
        max_atomic_number=8,
    )


def test_cg_only_projection_shape_and_count():
    """``CGOnlyEquivProjection`` carries TWO real ``(num_species,
    num_species, n_paths_in_bucket, channels)`` Parameters per output l —
    one for ``Re(W)`` and one for ``Im(W)``. Combined they give the
    complex path coefficient required to span the full equivariant
    subspace of the (j_R, j_C, k) matrix basis."""
    paths_by_l = {0: [0, 1, 2], 1: [3, 4], 2: [5]}
    path_idx_in_l = {0: 0, 1: 1, 2: 2, 3: 0, 4: 1, 5: 0}
    proj = CGOnlyEquivProjection(paths_by_l, channels=16, path_idx_in_l=path_idx_in_l)
    # 2 * (3+2+1) paths × 16 channels = 192 params (num_species² == 1)
    n_params = sum(p.numel() for p in proj.parameters())
    assert n_params == 2 * (3 + 2 + 1) * 16
    # Real and imaginary parameters share the same shape per l.
    for key, expected in [("0", (1, 1, 3, 16)), ("1", (1, 1, 2, 16)), ("2", (1, 1, 1, 16))]:
        assert proj.weights[key].shape == expected
        assert proj.weights_im[key].shape == expected
    # With num_species=2 the parameter count is 4× the shared case.
    proj_split = CGOnlyEquivProjection(
        paths_by_l, channels=16, path_idx_in_l=path_idx_in_l, num_species=2,
    )
    assert proj_split.weights["0"].shape == (2, 2, 3, 16)
    assert proj_split.weights_im["0"].shape == (2, 2, 3, 16)
    n_params_split = sum(p.numel() for p in proj_split.parameters())
    assert n_params_split == 2 * 4 * (3 + 2 + 1) * 16


def test_cg_only_project_batch_einsum_shape():
    """``project_batch`` returns ``(B, n_paths_with_l, 2l+1)`` complex,
    reflecting the ``(W_re + i * W_im) @ pair_equiv`` parameterisation."""
    paths_by_l = {1: [0, 1, 2]}
    path_idx_in_l = {0: 0, 1: 1, 2: 2}
    proj = CGOnlyEquivProjection(paths_by_l, channels=8, path_idx_in_l=path_idx_in_l)
    equiv = torch.randn(4, 8, 3)  # (B=4, channels=8, 2l+1=3 for l=1)
    out = proj.project_batch(1, equiv)
    assert out.shape == (4, 3, 3)
    assert out.is_complex()


def test_cg_only_shell_specialization_selects_independent_o3_scalar_banks():
    paths_by_l = {1: [0, 1]}
    path_idx_in_l = {0: 0, 1: 1}
    proj = CGOnlyEquivProjection(
        paths_by_l,
        channels=2,
        path_idx_in_l=path_idx_in_l,
        num_species=2,
        shell_specialized=True,
        max_n=3,
    )
    assert proj.weights["1"].shape == (3, 3, 2, 2, 2, 2)
    with torch.no_grad():
        proj.weights["1"].zero_()
        proj.weights_im["1"].zero_()
        proj.weights["1"][0, 1, 0, 1, :, 0] = 2.0
        proj.weights["1"][2, 0, 1, 0, :, 1] = -3.0

    equiv = torch.tensor(
        [
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
            [[7.0, 8.0, 9.0], [1.0, 2.0, 3.0]],
        ]
    )
    out = proj.project_batch(
        1,
        equiv,
        species_row=torch.tensor([0, 1]),
        species_col=torch.tensor([1, 0]),
        shell_row=torch.tensor([0, 2]),
        shell_col=torch.tensor([1, 0]),
    )
    assert torch.allclose(out[0].real, 2.0 * equiv[0, 0].expand(2, -1))
    assert torch.allclose(out[1].real, -3.0 * equiv[1, 1].expand(2, -1))

    # Discrete shell/species lookup only selects channel weights. It must
    # still commute with every action on the l=1 representation axis.
    rotation = torch.linalg.qr(torch.randn(3, 3)).Q
    rotated = proj.project_batch(
        1,
        equiv @ rotation,
        species_row=torch.tensor([0, 1]),
        species_col=torch.tensor([1, 0]),
        shell_row=torch.tensor([0, 2]),
        shell_col=torch.tensor([1, 0]),
    )
    assert torch.allclose(
        rotated,
        out @ rotation.to(out.dtype),
        atol=1.0e-6,
        rtol=1.0e-6,
    )


def test_compact_shell_zeta_indices_preserve_every_radial_copy():
    blocks = [
        {"atom_index": 0, "l": 0, "n": 0},
        {"atom_index": 0, "l": 0, "n": 1},
        {"atom_index": 0, "l": 0, "n": 2},
        {"atom_index": 0, "l": 1, "n": 3},
        {"atom_index": 0, "l": 1, "n": 4},
        {"atom_index": 1, "l": 0, "n": 0},
        {"atom_index": 1, "l": 1, "n": 3},
        {"atom_index": 1, "l": 1, "n": 4},
    ]
    assert _compact_shell_zeta_indices(blocks) == (0, 1, 2, 0, 1, 0, 0, 1)
    # AO order, rather than an assumption that absolute n is contiguous,
    # defines zeta and therefore keeps contracted copies distinct as well.
    repeated_n = [
        {"atom_index": 0, "l": 0, "n": 2},
        {"atom_index": 0, "l": 0, "n": 2},
    ]
    assert _compact_shell_zeta_indices(repeated_n) == (0, 1)


def test_cg_only_per_path_shift_scale_keeps_multiplicities_independent():
    """Exact CG output copies may have very different target amplitudes.

    Their fixed calibration must follow the requested global path order and
    remain scalar on the q axis.  The detach trick must also leave an identity
    gradient, independently of each path's forward scale.
    """
    norm = CGOnlyPerLShiftScale(num_species=2, max_n=3, per_path=True)
    norm.configure_paths(("path0", "path1", "path2"))
    norm.register_buckets([(False, 1, 1, 1)])
    scale = getattr(norm, norm._scale_buf(False, 1, 1, 1))
    scale[0, 1, 0, 1, 0] = 2.0
    scale[0, 1, 0, 1, 2] = 4.0

    coeff = torch.randn(1, 3, 2, dtype=torch.complex64, requires_grad=True)
    path_indices = torch.tensor([2, 0])
    out = norm.apply_coeff(
        coeff,
        l_row=1,
        l_col=1,
        k=1,
        onsite=False,
        n_row=torch.tensor([0]),
        n_col=torch.tensor([1]),
        species_row=torch.tensor([0]),
        species_col=torch.tensor([1]),
        path_indices=path_indices,
    )
    expected = coeff.detach() * torch.tensor([4.0, 2.0]).view(1, 1, 2)
    assert torch.allclose(out, expected)

    # A common action on q commutes with independent scalar multiplicity
    # gains.  This is the property needed for both rotations and inversion.
    q_action = torch.linalg.qr(torch.randn(3, 3)).Q.to(torch.complex64)
    out_then_action = torch.einsum("bqk,qr->brk", out, q_action)
    action_then_out = norm.apply_coeff(
        torch.einsum("bqk,qr->brk", coeff, q_action),
        l_row=1,
        l_col=1,
        k=1,
        onsite=False,
        n_row=torch.tensor([0]),
        n_col=torch.tensor([1]),
        species_row=torch.tensor([0]),
        species_col=torch.tensor([1]),
        path_indices=path_indices,
    )
    assert torch.allclose(out_then_action, action_then_out, atol=1.0e-6)
    out.real.sum().backward()
    assert torch.allclose(coeff.grad.real, torch.ones_like(coeff.grad.real))


def test_cg_only_per_path_scalar_shift_and_stats_are_not_pooled():
    norm = CGOnlyPerLShiftScale(num_species=1, max_n=1, per_path=True)
    norm.configure_paths(("p0", "p1"))
    norm.register_buckets([(True, 0, 0, 0)])
    scale = getattr(norm, norm._scale_buf(True, 0, 0, 0))
    shift_re = getattr(norm, norm._shift_re_buf(True, 0, 0))
    shift_im = getattr(norm, norm._shift_im_buf(True, 0, 0))
    scale[0, 0, 0, 0] = torch.tensor([3.0, 5.0])
    shift_re[0, 0, 0, 0] = torch.tensor([7.0, 11.0])
    shift_im[0, 0, 0, 0] = torch.tensor([13.0, 17.0])
    coeff = torch.ones(1, 1, 2, dtype=torch.complex64)
    out = norm.apply_coeff(
        coeff,
        l_row=0,
        l_col=0,
        k=0,
        onsite=True,
        n_row=torch.tensor([0]),
        n_col=torch.tensor([0]),
        species_row=torch.tensor([0]),
        species_col=torch.tensor([0]),
        path_indices=torch.tensor([1, 0]),
    )
    assert torch.allclose(out, torch.tensor([[[16.0 + 17.0j, 10.0 + 13.0j]]]))

    collector = _CoeffStatsAccumulator(num_species=1, per_path=True)
    collector.record(
        torch.tensor([[[1.0 + 0.0j, 10.0 + 0.0j]], [[3.0 + 0.0j, 14.0 + 0.0j]]]),
        l_row=0,
        l_col=0,
        k=0,
        onsite=True,
        n_row=0,
        n_col=0,
        species_row=None,
        species_col=None,
        path_indices=torch.tensor([0, 1]),
    )
    stats = collector.to_stats()[(True, 0, 0, 0)]
    assert stats[(0, 0, 0, 0, 0)]["mean_re"].item() == pytest.approx(2.0)
    assert stats[(0, 0, 0, 0, 1)]["mean_re"].item() == pytest.approx(12.0)


def test_cg_only_odd_parity_k0_is_scaled_but_never_shifted():
    """A rank-zero odd carrier is a pseudoscalar, not a shiftable scalar."""
    norm = CGOnlyPerLShiftScale(num_species=1, max_n=1, per_path=True)
    norm.configure_paths(("p0",), ((0, 1, 0),))
    bucket = (False, 0, 1, 0)
    norm.register_buckets([bucket])
    assert not hasattr(norm, norm._shift_re_buf(False, 0, 1))
    assert not hasattr(norm, norm._shift_im_buf(False, 0, 1))
    scale = getattr(norm, norm._scale_buf(*bucket))
    scale.fill_(3.0)

    coeff = torch.tensor([[[2.0 + 4.0j]]])
    labels = dict(
        l_row=0,
        l_col=1,
        k=0,
        onsite=False,
        n_row=torch.tensor([0]),
        n_col=torch.tensor([0]),
        species_row=torch.tensor([0]),
        species_col=torch.tensor([0]),
        path_indices=None,
    )
    transformed = norm.apply_coeff(coeff, **labels)
    transformed_inverted = norm.apply_coeff(-coeff, **labels)
    assert torch.allclose(transformed, 3.0 * coeff)
    assert torch.allclose(transformed_inverted, -transformed)


def test_cg_only_per_path_buffers_are_bucket_local_and_keep_global_stats_ids():
    """The production layout must not repeat every global path per bucket."""
    norm = CGOnlyPerLShiftScale(num_species=1, max_n=1, per_path=True)
    norm.configure_paths(
        ("p00", "p11a", "p11b", "p22"),
        ((0, 0, 0), (1, 1, 1), (1, 1, 1), (2, 2, 2)),
    )
    bucket = (False, 1, 1, 1)
    norm.register_buckets([bucket])
    scale = getattr(norm, norm._scale_buf(*bucket))
    assert scale.shape == (1, 1, 1, 1, 2)

    # Cached statistics retain stable global path IDs; initialization maps
    # them to the compact [p11a, p11b] local order.
    norm.init_from_stats({
        bucket: {
            (0, 0, 0, 0, 1): {"scale": torch.tensor(2.0)},
            (0, 0, 0, 0, 2): {"scale": torch.tensor(5.0)},
            # A valid global path from another bucket must not leak in.
            (0, 0, 0, 0, 3): {"scale": torch.tensor(99.0)},
        },
    })
    assert torch.equal(scale[0, 0, 0, 0], torch.tensor([2.0, 5.0]))

    coeff = torch.ones(1, 3, 2, dtype=torch.complex64)
    canonical = norm.apply_coeff(
        coeff,
        l_row=1,
        l_col=1,
        k=1,
        onsite=False,
        n_row=torch.tensor([0]),
        n_col=torch.tensor([0]),
        species_row=torch.tensor([0]),
        species_col=torch.tensor([0]),
        path_indices=None,
    )
    assert torch.allclose(
        canonical,
        torch.tensor([2.0, 5.0], dtype=coeff.dtype).view(1, 1, 2),
    )

    reversed_paths = norm.apply_coeff(
        coeff,
        l_row=1,
        l_col=1,
        k=1,
        onsite=False,
        n_row=torch.tensor([0]),
        n_col=torch.tensor([0]),
        species_row=torch.tensor([0]),
        species_col=torch.tensor([0]),
        path_indices=torch.tensor([2, 1]),
    )
    assert torch.allclose(
        reversed_paths,
        torch.tensor([5.0, 2.0], dtype=coeff.dtype).view(1, 1, 2),
    )


def test_cg_only_project_so3_equivariance():
    """Rotating the equivariant input along its representation index
    must produce a rotation of the output. Specifically, for l=1 input
    of shape (channels, 3), rotation by D^1(R) on the trailing dim
    must commute with the channel-mix projection."""
    torch.manual_seed(0)
    paths_by_l = {1: [0, 1, 2]}
    path_idx_in_l = {0: 0, 1: 1, 2: 2}
    proj = CGOnlyEquivProjection(paths_by_l, channels=4, path_idx_in_l=path_idx_in_l)

    # Random SO(3) rotation on the m=-1,0,+1 components. For real
    # spherical harmonics convention used by ``harmonic_values``, the
    # 3-dim representation acts as the standard 3D rotation matrix on
    # the (y, z, x) ordering used by e3nn.
    # For a clean equivariance test we just use a random orthogonal 3×3
    # matrix as the "rotation"; the test is whether mixing channels
    # commutes with mixing on the q-index. (The actual spherical-
    # harmonic convention isn't tested here — that's tested elsewhere.)
    R = torch.linalg.qr(torch.randn(3, 3)).Q

    equiv = torch.randn(1, 4, 3)  # (B=1, channels=4, qdim=3)
    # ``project_batch`` returns complex (W_re + i*W_im) @ equiv; cast R
    # to the same complex dtype to drive both sides through the same op.
    R_c = R.to(torch.complex64)
    out_then_rot = torch.einsum(
        "bkq,qp->bkp", proj.project_batch(1, equiv), R_c,
    )
    rot_then_out = proj.project_batch(1, torch.einsum("bcq,qp->bcp", equiv, R))
    assert torch.allclose(out_then_rot, rot_then_out, atol=1e-6)


def test_cg_only_param_count_vs_banked():
    """cg-only carries 2 × (W_re + W_im) real Parameters per output l,
    still must come in well under the banked baseline at realistic lmax."""
    m_banked = _small_model("banked", hidden_dim=16)
    m_cg = _small_model("cg-only", hidden_dim=16)
    banked_head_params = sum(
        p.numel() for n, p in m_banked.named_parameters()
        if any(s in n for s in ["path_heads", "onsite_heads", "path_equiv_mix",
                                  "onsite_equiv_mix", "path_log_scales"])
    )
    cg_head_params = sum(
        p.numel() for n, p in m_cg.named_parameters()
        if "cg_only" in n
    )
    # cg-only must still be substantially lighter than banked
    assert banked_head_params > 5 * cg_head_params
    # cg-only path_heads / onsite_heads / log_scales must be None
    assert m_cg.path_heads is None
    assert m_cg.onsite_heads is None
    assert m_cg.path_log_scales is None
    assert m_cg.path_equiv_mix is None
    assert m_cg.onsite_equiv_mix is None
    # cg-only must have the two per-l projections
    assert m_cg.cg_only_offsite_proj is not None
    assert m_cg.cg_only_onsite_proj is not None


def test_cg_only_no_path_heads():
    """When ``head_style='cg-only'`` is set, the scalar-amp head module
    references must be None — guards against any forward path that
    accidentally tries to call them."""
    m = _small_model("cg-only", hidden_dim=8)
    assert m.path_heads is None
    assert m.onsite_heads is None
    assert m.path_log_scales is None


def test_cg_only_shell_specialized_model_forward_backward():
    sample = generate_no_dataset(1)[0]
    model = HamiltonianMPNN(
        hidden_dim=8,
        head_hidden_dim=8,
        num_layers=1,
        radial_basis=4,
        cutoff=6.0,
        max_l=1,
        max_coupling_l=2,
        backbone_type="lightweight",
        head_style="cg-only",
        head_shell_specialization=True,
        head_shell_index_mode="within-l",
        head_shell_max_multiplicity=3,
        max_atomic_number=8,
    )
    assert model.cg_only_offsite_proj.max_n == 3
    assert model.cg_only_offsite_proj.weights["0"].shape[:2] == (3, 3)
    assert model.cg_only_onsite_proj.diagonal_species_only
    assert not model.cg_only_offsite_proj.diagonal_species_only
    assert model.cg_only_onsite_proj.weights["0"].ndim + 1 == (
        model.cg_only_offsite_proj.weights["0"].ndim
    )
    pred = model(sample, target_kind="hcore")
    assert torch.isfinite(pred.real).all()
    assert torch.isfinite(pred.imag).all()
    pred.abs().square().mean().backward()
    shell_grads = [
        p.grad
        for name, p in model.named_parameters()
        if "cg_only" in name and p.grad is not None
    ]
    assert shell_grads
    assert all(torch.isfinite(grad).all() for grad in shell_grads)


def test_onsite_diagonal_species_bank_matches_full_bank_on_diagonal_pairs():
    """Removing unreachable cross-species onsite slots is functionally exact."""

    torch.manual_seed(41)
    paths_by_l = {0: [0, 1], 1: [2]}
    path_idx_in_l = {0: 0, 1: 1, 2: 0}
    compact = CGOnlyEquivProjection(
        paths_by_l,
        channels=5,
        path_idx_in_l=path_idx_in_l,
        num_species=3,
        shell_specialized=True,
        max_n=3,
        diagonal_species_only=True,
    )
    full = CGOnlyEquivProjection(
        paths_by_l,
        channels=5,
        path_idx_in_l=path_idx_in_l,
        num_species=3,
        shell_specialized=True,
        max_n=3,
        diagonal_species_only=False,
    )
    with torch.no_grad():
        for k_key in compact.weights:
            full.weights[k_key].zero_()
            full.weights_im[k_key].zero_()
            for species in range(3):
                full.weights[k_key][:, :, species, species].copy_(
                    compact.weights[k_key][:, :, species]
                )
                full.weights_im[k_key][:, :, species, species].copy_(
                    compact.weights_im[k_key][:, :, species]
                )

    batch = 7
    species = torch.tensor([0, 2, 1, 2, 0, 1, 1])
    shell_row = torch.tensor([0, 1, 2, 0, 2, 1, 0])
    shell_col = torch.tensor([2, 0, 1, 2, 1, 0, 1])
    for k in paths_by_l:
        equiv = torch.randn(batch, 5, 2 * k + 1)
        compact_out = compact.project_batch(
            k,
            equiv,
            species_row=species,
            species_col=species,
            shell_row=shell_row,
            shell_col=shell_col,
        )
        full_out = full.project_batch(
            k,
            equiv,
            species_row=species,
            species_col=species,
            shell_row=shell_row,
            shell_col=shell_col,
        )
        assert torch.equal(compact_out, full_out)

    assert sum(p.numel() for p in compact.parameters()) * 3 == sum(
        p.numel() for p in full.parameters()
    )


def test_compact_shell_head_matches_absolute_after_lossless_bank_remap():
    """Compact zeta indexing must change storage only, not the head function."""

    torch.manual_seed(37)
    sample = generate_no_dataset(1)[0]
    species = sorted({int(z) for z in sample["Z"].tolist()})
    common = dict(
        hidden_dim=8,
        head_hidden_dim=8,
        num_layers=1,
        radial_basis=4,
        cutoff=6.0,
        max_l=1,
        max_coupling_l=2,
        backbone_type="lightweight",
        head_style="cg-only",
        head_shell_specialization=True,
        species_list=species,
        max_atomic_number=max(species),
    )
    compact = HamiltonianMPNN(
        **common,
        head_shell_index_mode="within-l",
        head_shell_max_multiplicity=3,
    ).eval()
    absolute = HamiltonianMPNN(
        **common,
        head_shell_index_mode="absolute",
        head_shell_max_multiplicity=8,
    ).eval()

    with torch.no_grad():
        absolute_params = dict(absolute.named_parameters())
        for name, source in compact.named_parameters():
            target = absolute_params[name]
            if source.shape == target.shape:
                target.copy_(source)

        blocks = sample["basis_blocks"]
        zeta = _compact_shell_zeta_indices(blocks)
        z_to_species = {z: idx for idx, z in enumerate(species)}
        for projection_name in ("cg_only_offsite_proj", "cg_only_onsite_proj"):
            compact_proj = getattr(compact, projection_name)
            absolute_proj = getattr(absolute, projection_name)
            for k_key in compact_proj.weights:
                absolute_proj.weights[k_key].zero_()
                absolute_proj.weights_im[k_key].zero_()
            for global_path_idx, spec in enumerate(compact._path_specs):
                row_l, col_l, _ri, _ci, k, *_rest = spec
                local = compact_proj.path_idx_in_l[global_path_idx]
                k_key = str(int(k))
                for row_block_idx, row_block in enumerate(blocks):
                    if int(row_block.get("l", 0)) != int(row_l):
                        continue
                    row_atom = int(row_block["atom_index"])
                    species_row = z_to_species[int(sample["Z"][row_atom])]
                    n_row = int(row_block.get("n", 0))
                    for col_block_idx, col_block in enumerate(blocks):
                        if int(col_block.get("l", 0)) != int(col_l):
                            continue
                        col_atom = int(col_block["atom_index"])
                        species_col = z_to_species[int(sample["Z"][col_atom])]
                        n_col = int(col_block.get("n", 0))
                        if compact_proj.diagonal_species_only:
                            if row_atom != col_atom:
                                continue
                            absolute_proj.weights[k_key][
                                n_row, n_col, species_row, local
                            ].copy_(
                                compact_proj.weights[k_key][
                                    zeta[row_block_idx], zeta[col_block_idx],
                                    species_row, local,
                                ]
                            )
                            absolute_proj.weights_im[k_key][
                                n_row, n_col, species_row, local
                            ].copy_(
                                compact_proj.weights_im[k_key][
                                    zeta[row_block_idx], zeta[col_block_idx],
                                    species_row, local,
                                ]
                            )
                            continue
                        absolute_proj.weights[k_key][
                            n_row, n_col, species_row, species_col, local
                        ].copy_(
                            compact_proj.weights[k_key][
                                zeta[row_block_idx], zeta[col_block_idx],
                                species_row, species_col, local,
                            ]
                        )
                        absolute_proj.weights_im[k_key][
                            n_row, n_col, species_row, species_col, local
                        ].copy_(
                            compact_proj.weights_im[k_key][
                                zeta[row_block_idx], zeta[col_block_idx],
                                species_row, species_col, local,
                            ]
                        )

    pred_compact = compact(copy.deepcopy(sample), target_kind="hcore")
    pred_absolute = absolute(copy.deepcopy(sample), target_kind="hcore")
    assert torch.allclose(pred_compact, pred_absolute, atol=2.0e-6, rtol=2.0e-6)


def test_full_o3_onsite_self_tp_is_parity_resolved_and_nonzero():
    torch.manual_seed(31)
    head = O3OnsiteSelfTpHead(max_l=2, channels=2).to(dtype=torch.float64)
    carriers = head.carriers
    node_o3 = {
        (l, parity): torch.randn(3, 2, 2 * l + 1, dtype=torch.float64)
        for l, parity in carriers
    }
    # Turning the option on must be an exact step-zero no-op.
    initially_zero = head(node_o3)
    assert initially_zero
    assert all(torch.count_nonzero(value) == 0 for value in initially_zero.values())

    with torch.no_grad():
        for weight in head.channel_mix.weights.values():
            weight.normal_(mean=0.0, std=0.2)
    output = head(node_o3)
    inverted = head({carrier: carrier[1] * value for carrier, value in node_o3.items()})
    assert float(output[(0, -1)].abs().max()) > 1.0e-10
    for carrier, value in output.items():
        assert torch.allclose(
            inverted[carrier], carrier[1] * value,
            atol=2.0e-9, rtol=2.0e-9,
        )

    # The cubic product uses the same ICTC-CG module bilinearly, with a
    # quadratic state as its first input and the original state as its
    # second.  Exercise distinct operands so a silent self-product fallback
    # cannot pass the inversion test.
    second_o3 = {
        carrier: torch.randn_like(value)
        for carrier, value in node_o3.items()
    }
    bilinear = head(node_o3, second_o3)
    bilinear_inverted = head(
        {carrier: carrier[1] * value for carrier, value in node_o3.items()},
        {carrier: carrier[1] * value for carrier, value in second_o3.items()},
    )
    for carrier, value in bilinear.items():
        assert torch.allclose(
            bilinear_inverted[carrier], carrier[1] * value,
            atol=2.0e-9, rtol=2.0e-9,
        )


def test_full_o3_batched_parity_sectors_match_legacy_forward_and_backward():
    torch.manual_seed(33)
    legacy = O3OnsiteSelfTpHead(
        max_l=3,
        channels=3,
        batch_parity_sectors=False,
    ).to(dtype=torch.float64)
    batched = copy.deepcopy(legacy)
    batched.batch_parity_sectors = True
    assert legacy.state_dict().keys() == batched.state_dict().keys()

    first_legacy = {
        carrier: torch.randn(
            4, 3, 2 * carrier[0] + 1,
            dtype=torch.float64,
            requires_grad=True,
        )
        for carrier in legacy.carriers
    }
    second_legacy = {
        carrier: torch.randn_like(value, requires_grad=True)
        for carrier, value in first_legacy.items()
    }
    first_batched = {
        carrier: value.detach().clone().requires_grad_(True)
        for carrier, value in first_legacy.items()
    }
    second_batched = {
        carrier: value.detach().clone().requires_grad_(True)
        for carrier, value in second_legacy.items()
    }

    output_legacy = legacy(first_legacy, second_legacy)
    output_batched = batched(first_batched, second_batched)
    assert output_legacy.keys() == output_batched.keys()
    for carrier in output_legacy:
        assert torch.allclose(
            output_legacy[carrier],
            output_batched[carrier],
            atol=2.0e-12,
            rtol=2.0e-12,
        )

    loss_legacy = sum(
        float(index + 1) * value.square().sum()
        for index, value in enumerate(output_legacy.values())
    )
    loss_batched = sum(
        float(index + 1) * value.square().sum()
        for index, value in enumerate(output_batched.values())
    )
    loss_legacy.backward()
    loss_batched.backward()
    for carrier in legacy.carriers:
        assert torch.allclose(
            first_legacy[carrier].grad,
            first_batched[carrier].grad,
            atol=2.0e-11,
            rtol=2.0e-11,
        )
        assert torch.allclose(
            second_legacy[carrier].grad,
            second_batched[carrier].grad,
            atol=2.0e-11,
            rtol=2.0e-11,
        )
    for (legacy_name, legacy_parameter), (
        batched_name,
        batched_parameter,
    ) in zip(legacy.named_parameters(), batched.named_parameters()):
        assert legacy_name == batched_name
        assert torch.allclose(
            legacy_parameter.grad,
            batched_parameter.grad,
            atol=2.0e-11,
            rtol=2.0e-11,
        )


@pytest.mark.parametrize(
    "output_parity_modes",
    ("canonical", "opposite", "both"),
)
def test_path_preserving_concat_matches_legacy_slice_graph_forward_and_backward(
    output_parity_modes,
):
    torch.manual_seed(34)
    legacy = OrbitalIrrepTensorProduct(
        max_l=3,
        channels=3,
        output_parity_modes=output_parity_modes,
        path_preserving_concat=False,
        group_paths_by_input_pair=False,
    ).to(dtype=torch.float64)
    concatenated = copy.deepcopy(legacy)
    concatenated.path_preserving_concat = True
    assert legacy.state_dict().keys() == concatenated.state_dict().keys()

    first_legacy = {
        l: torch.randn(
            2, 3, 2 * l + 1,
            dtype=torch.float64,
            requires_grad=True,
        )
        for l in range(4)
    }
    second_legacy = {
        l: torch.randn_like(value, requires_grad=True)
        for l, value in first_legacy.items()
    }
    gates_legacy = torch.randn(
        2,
        legacy.num_paths,
        3,
        dtype=torch.float64,
        requires_grad=True,
    )
    first_concatenated = {
        l: value.detach().clone().requires_grad_(True)
        for l, value in first_legacy.items()
    }
    second_concatenated = {
        l: value.detach().clone().requires_grad_(True)
        for l, value in second_legacy.items()
    }
    gates_concatenated = gates_legacy.detach().clone().requires_grad_(True)

    output_legacy = legacy(
        first_legacy,
        second_legacy,
        gates_legacy,
        path_preserving=True,
    )
    output_concatenated = concatenated(
        first_concatenated,
        second_concatenated,
        gates_concatenated,
        path_preserving=True,
    )
    assert output_legacy.keys() == output_concatenated.keys()
    for key in output_legacy:
        assert torch.allclose(
            output_legacy[key],
            output_concatenated[key],
            atol=2.0e-12,
            rtol=2.0e-12,
        )

    loss_legacy = sum(
        float(index + 1) * value.square().sum()
        for index, value in enumerate(output_legacy.values())
    )
    loss_concatenated = sum(
        float(index + 1) * value.square().sum()
        for index, value in enumerate(output_concatenated.values())
    )
    loss_legacy.backward()
    loss_concatenated.backward()
    for l in range(4):
        for legacy_grad, concatenated_grad in (
            (first_legacy[l].grad, first_concatenated[l].grad),
            (second_legacy[l].grad, second_concatenated[l].grad),
        ):
            if legacy_grad is None or concatenated_grad is None:
                assert legacy_grad is None and concatenated_grad is None
            else:
                assert torch.allclose(
                    legacy_grad,
                    concatenated_grad,
                    atol=2.0e-11,
                    rtol=2.0e-11,
                )
    assert torch.allclose(
        gates_legacy.grad,
        gates_concatenated.grad,
        atol=2.0e-11,
        rtol=2.0e-11,
    )
    for (legacy_name, legacy_parameter), (
        concatenated_name,
        concatenated_parameter,
    ) in zip(legacy.named_parameters(), concatenated.named_parameters()):
        assert legacy_name == concatenated_name
        assert torch.allclose(
            legacy_parameter.grad,
            concatenated_parameter.grad,
            atol=2.0e-11,
            rtol=2.0e-11,
        )


@pytest.mark.parametrize(
    "output_parity_modes",
    ("canonical", "opposite", "both"),
)
@pytest.mark.parametrize("path_preserving", (False, True))
def test_grouped_input_pair_tp_matches_pathwise_forward_and_backward(
    output_parity_modes,
    path_preserving,
):
    torch.manual_seed(35)
    pathwise = OrbitalIrrepTensorProduct(
        max_l=3,
        channels=3,
        output_parity_modes=output_parity_modes,
        path_preserving_concat=True,
        group_paths_by_input_pair=False,
    ).to(dtype=torch.float64)
    grouped = copy.deepcopy(pathwise)
    grouped.group_paths_by_input_pair = True
    assert pathwise.state_dict().keys() == grouped.state_dict().keys()

    first_pathwise = {
        l: torch.randn(
            2, 3, 2 * l + 1,
            dtype=torch.float64,
            requires_grad=True,
        )
        for l in range(4)
    }
    second_pathwise = {
        l: torch.randn_like(value, requires_grad=True)
        for l, value in first_pathwise.items()
    }
    gates_pathwise = torch.randn(
        2,
        pathwise.num_paths,
        3,
        dtype=torch.float64,
        requires_grad=True,
    )
    first_grouped = {
        l: value.detach().clone().requires_grad_(True)
        for l, value in first_pathwise.items()
    }
    second_grouped = {
        l: value.detach().clone().requires_grad_(True)
        for l, value in second_pathwise.items()
    }
    gates_grouped = gates_pathwise.detach().clone().requires_grad_(True)

    output_pathwise = pathwise(
        first_pathwise,
        second_pathwise,
        gates_pathwise,
        path_preserving=path_preserving,
    )
    output_grouped = grouped(
        first_grouped,
        second_grouped,
        gates_grouped,
        path_preserving=path_preserving,
    )
    assert output_pathwise.keys() == output_grouped.keys()
    for key in output_pathwise:
        assert torch.allclose(
            output_pathwise[key],
            output_grouped[key],
            atol=2.0e-11,
            rtol=2.0e-11,
        )

    loss_pathwise = sum(
        float(index + 1) * value.square().sum()
        for index, value in enumerate(output_pathwise.values())
    )
    loss_grouped = sum(
        float(index + 1) * value.square().sum()
        for index, value in enumerate(output_grouped.values())
    )
    loss_pathwise.backward()
    loss_grouped.backward()
    for l in range(4):
        for pathwise_grad, grouped_grad in (
            (first_pathwise[l].grad, first_grouped[l].grad),
            (second_pathwise[l].grad, second_grouped[l].grad),
        ):
            if pathwise_grad is None or grouped_grad is None:
                assert pathwise_grad is None and grouped_grad is None
            else:
                assert torch.allclose(
                    pathwise_grad,
                    grouped_grad,
                    atol=2.0e-10,
                    rtol=2.0e-10,
                )
    assert torch.allclose(
        gates_pathwise.grad,
        gates_grouped.grad,
        atol=2.0e-10,
        rtol=2.0e-10,
    )
    for (pathwise_name, pathwise_parameter), (
        grouped_name,
        grouped_parameter,
    ) in zip(pathwise.named_parameters(), grouped.named_parameters()):
        assert pathwise_name == grouped_name
        assert torch.allclose(
            pathwise_parameter.grad,
            grouped_parameter.grad,
            atol=2.0e-10,
            rtol=2.0e-10,
        )


def test_full_o3_ragged_symmetric_product_preserves_widths_and_inversion():
    torch.manual_seed(37)
    widths = {
        (l, parity): channels
        for l, channels in enumerate((3, 2, 1))
        for parity in (-1, 1)
    }
    product = _FullO3RaggedSymmetricProduct(
        widths=widths,
        num_species=2,
        rank=2,
    ).to(dtype=torch.float64)
    assert product.residual_scales.shape == (len(widths),)
    assert torch.equal(
        product.residual_scale_factors.detach(),
        torch.ones_like(product.residual_scale_factors),
    )
    assert torch.equal(
        product.residual_scales.detach(),
        torch.full_like(product.residual_scales, product.residual_scale),
    )
    # Distinct per-irrep scales remain valid O(3) intertwiners.  Exercise
    # unequal values so this test would catch accidental mixing of carrier,
    # multiplicity, or magnetic axes.
    with torch.no_grad():
        desired_scales = torch.linspace(
            0.05,
            0.05 + 0.01 * (len(widths) - 1),
            len(widths),
            dtype=torch.float64,
        )
        product.residual_scale_factors.copy_(
            desired_scales / product.residual_scale
        )
    blocks = {
        carrier: torch.randn(
            4, channels, 2 * carrier[0] + 1, dtype=torch.float64,
        )
        for carrier, channels in widths.items()
    }
    species = torch.tensor([0, 1, 1, 0], dtype=torch.long)
    output = product(blocks, species)
    inverted = product(
        {carrier: carrier[1] * value for carrier, value in blocks.items()},
        species,
    )
    axis = torch.tensor([0.3, -0.2, 0.5], dtype=torch.float64)
    angle = 0.27
    rotations = {
        carrier: double_cover_o3_rotation(
            DoubleCoverO3Irrep(
                carrier[0], 2 * carrier[0], carrier[1], two_s=0,
            ),
            axis,
            angle,
        ).real
        for carrier in widths
    }
    rotated = product(
        {
            carrier: value @ rotations[carrier].T
            for carrier, value in blocks.items()
        },
        species,
    )
    assert isinstance(product.pre_product_rms, _ReferenceCarrierRMSNorm)
    assert isinstance(product.update_rms, _ReferenceCarrierRMSNorm)
    assert set(output) == set(widths)
    for carrier_index, carrier in enumerate(product.residual_scale_carriers):
        channels = widths[carrier]
        assert output[carrier].shape == (4, channels, 2 * carrier[0] + 1)
        residual_rms = (
            (output[carrier] - blocks[carrier]).square().mean().sqrt()
        )
        carrier_scale = float(product.residual_scales[carrier_index].detach())
        assert float(residual_rms) <= carrier_scale * (1.0 + 1.0e-10)
        assert torch.allclose(
            inverted[carrier], carrier[1] * output[carrier],
            atol=3.0e-9, rtol=3.0e-9,
        )
        assert torch.allclose(
            rotated[carrier], output[carrier] @ rotations[carrier].T,
            atol=3.0e-9, rtol=3.0e-9,
        )
    sum(value.square().sum() for value in output.values()).backward()
    assert product.residual_scale_factors.grad is not None
    assert torch.isfinite(product.residual_scale_factors.grad).all()
    assert torch.count_nonzero(product.residual_scale_factors.grad) == len(widths)


def test_full_o3_cubic_product_is_step_zero_exact_and_o3_covariant():
    widths = {
        (l, parity): channels
        for l, channels in enumerate((3, 2, 1))
        for parity in (-1, 1)
    }
    torch.manual_seed(43)
    quadratic = _FullO3RaggedSymmetricProduct(
        widths=widths,
        num_species=2,
        rank=2,
        correlation=2,
    ).to(dtype=torch.float64)
    torch.manual_seed(43)
    cubic = _FullO3RaggedSymmetricProduct(
        widths=widths,
        num_species=2,
        rank=2,
        correlation=3,
        cubic_rank=1,
    ).to(dtype=torch.float64)

    quadratic_state = quadratic.state_dict()
    cubic_state = cubic.state_dict()
    assert all(
        key in cubic_state and torch.equal(value, cubic_state[key])
        for key, value in quadratic_state.items()
    )
    assert cubic.cubic_rank == 1
    assert cubic.cubic_residual_scales is not None
    assert torch.equal(
        cubic.cubic_residual_scale_factors.detach(),
        torch.ones_like(cubic.cubic_residual_scale_factors),
    )

    blocks = {
        carrier: torch.randn(
            4, channels, 2 * carrier[0] + 1, dtype=torch.float64,
        )
        for carrier, channels in widths.items()
    }
    species = torch.tensor([0, 1, 1, 0], dtype=torch.long)
    quadratic_output = quadratic(blocks, species)
    cubic_step_zero = cubic(blocks, species)
    assert all(
        torch.equal(cubic_step_zero[carrier], quadratic_output[carrier])
        for carrier in widths
    )

    with torch.no_grad():
        for weight in cubic.cubic_contractions.channel_mix.weights.values():
            weight.normal_(mean=0.0, std=0.2)
    output = cubic(blocks, species)
    assert any(
        not torch.equal(output[carrier], quadratic_output[carrier])
        for carrier in widths
    )
    inverted = cubic(
        {carrier: carrier[1] * value for carrier, value in blocks.items()},
        species,
    )
    axis = torch.tensor([0.3, -0.2, 0.5], dtype=torch.float64)
    angle = 0.27
    rotations = {
        carrier: double_cover_o3_rotation(
            DoubleCoverO3Irrep(
                carrier[0], 2 * carrier[0], carrier[1], two_s=0,
            ),
            axis,
            angle,
        ).real
        for carrier in widths
    }
    rotated = cubic(
        {
            carrier: value @ rotations[carrier].T
            for carrier, value in blocks.items()
        },
        species,
    )
    for carrier, value in output.items():
        assert torch.allclose(
            inverted[carrier], carrier[1] * value,
            atol=4.0e-9, rtol=4.0e-9,
        )
        assert torch.allclose(
            rotated[carrier], value @ rotations[carrier].T,
            atol=4.0e-9, rtol=4.0e-9,
        )

    sum(value.square().sum() for value in output.values()).backward()
    cubic_mix_gradients = [
        weight.grad
        for weight in cubic.cubic_contractions.channel_mix.weights.values()
    ]
    assert all(
        gradient is not None and torch.isfinite(gradient).all()
        for gradient in cubic_mix_gradients
    )
    assert any(torch.count_nonzero(gradient) for gradient in cubic_mix_gradients)
    assert cubic.cubic_residual_scale_factors.grad is not None
    assert torch.isfinite(cubic.cubic_residual_scale_factors.grad).all()


def test_full_o3_stable_graph_norm_suppresses_only_dead_carriers():
    widths = {(0, -1): 3, (0, 1): 3, (1, -1): 2, (1, 1): 2}
    norm = _ReferenceCarrierGraphNorm(
        widths,
        zero_below_squared=1.0e-12,
    ).to(dtype=torch.float64)
    blocks = {
        carrier: (
            1.0e-8
            * torch.randn(
                5, channels, 2 * carrier[0] + 1, dtype=torch.float64,
            )
        ).requires_grad_()
        for carrier, channels in widths.items()
    }
    # Exercise the exact-zero scalar path that previously produced a finite
    # forward followed by ``0 * d(sqrt)/dx == nan`` in backward.
    blocks[(0, -1)] = torch.zeros(
        5, 3, 1, dtype=torch.float64, requires_grad=True,
    )
    blocks[(0, 1)] = torch.randn(
        5, 3, 1, dtype=torch.float64, requires_grad=True,
    )
    blocks[(1, -1)] = torch.randn(
        5, 2, 3, dtype=torch.float64, requires_grad=True,
    )
    output = norm(blocks)
    assert torch.count_nonzero(output[(0, -1)]) == 0
    assert torch.count_nonzero(output[(1, 1)]) == 0
    assert float(output[(0, 1)].square().mean()) > 0.1
    assert float(output[(1, -1)].square().mean()) > 0.1
    sum(value.square().sum() for value in output.values()).backward()
    assert all(
        block.grad is not None and torch.isfinite(block.grad).all()
        for block in blocks.values()
    )
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in norm.parameters()
    )


@pytest.mark.parametrize("equivariant_norm", ["per-l", "graph"])
def test_full_o3_fusion_uses_ragged_trunk_and_active_symmetric_contractions(
    equivariant_norm,
):
    model = HamiltonianMPNN(
        hidden_dim=6,
        head_hidden_dim=6,
        num_layers=3,
        radial_basis=128,
        radial_basis_type="gaussian",
        cutoff=7.2,
        block_cutoff=7.2,
        max_l=1,
        max_coupling_l="exact",
        equiv_channels=6,
        pair_mp_layers=0,
        head_mode="direct",
        head_style="cg-only",
        operator_mp_layers=0,
        backbone_type="ictd-fusion",
        ictd_fusion_lmax=5,
        backbone_max_l=4,
        ictd_fusion_channels=6,
        ictd_fusion_channels_by_l=[6, 5, 4, 3, 2],
        ictd_fusion_product_rank=3,
        ictd_fusion_full_o3_trunk=True,
        ictd_fusion_num_interaction=3,
        ictd_fusion_contraction_order=2,
        equivariant_norm=equivariant_norm,
        ictd_fusion_final_edge_multiplicities=[50, 106, 104, 64, 24, 8],
        use_opposite_parity=True,
        head_onsite_source="edge_equiv_self_loop",
        species_list=[7, 8],
        max_atomic_number=8,
    )
    backbone = model.backbone
    assert isinstance(backbone, ICTDFullO3FusionBackbone)
    assert backbone.channels_by_l == (6, 5, 4, 3, 2)
    assert backbone.product_rank == 3
    assert backbone.trunk_widths[(0, 1)] == 6
    assert backbone.trunk_widths[(2, -1)] == 4
    assert backbone.trunk_widths[(4, 1)] == 2
    products = list(backbone.node_products) + [backbone.fusion_product]
    assert len(products) == 4
    assert all(
        isinstance(product.pre_product_rms, _ReferenceCarrierRMSNorm)
        and isinstance(product.update_rms, _ReferenceCarrierRMSNorm)
        for product in products
    )
    assert all(
        any(parameter.requires_grad for parameter in product.parameters())
        for product in products
    )
    recurrent_norms = [
        update.norm
        for update in list(backbone.node_updates) + list(backbone.edge_updates)
    ]
    assert len(backbone.node_product_norms) == 0
    assert isinstance(backbone.fusion_norm, torch.nn.Identity)
    if equivariant_norm == "graph":
        assert all(
            isinstance(norm, _ReferenceCarrierGraphNorm)
            and norm.zero_below_squared == pytest.approx(1.0e-12)
            for norm in recurrent_norms
        )
    else:
        assert all(
            isinstance(norm, _ReferenceCarrierRMSNorm)
            and norm.eps == pytest.approx(1.0e-2)
            for norm in recurrent_norms
        )
    product_norms = (
        [product.pre_product_rms for product in products]
        + [product.update_rms for product in products]
    )
    assert all(
        isinstance(norm, _ReferenceCarrierRMSNorm)
        and norm.eps == pytest.approx(1.0e-2)
        for norm in product_norms
    )


def test_canonical_o3_fusion_late_completion_closes_carriers_and_has_gradients():
    common = dict(
        hidden_dim=4,
        head_hidden_dim=4,
        num_layers=3,
        radial_basis=128,
        radial_basis_type="gaussian",
        cutoff=7.2,
        block_cutoff=7.2,
        max_l=2,
        max_coupling_l="exact",
        equiv_channels=4,
        pair_mp_layers=0,
        head_mode="direct",
        head_style="cg-only",
        operator_mp_layers=0,
        backbone_type="ictd-fusion",
        ictd_fusion_lmax=5,
        backbone_max_l=4,
        ictd_fusion_channels=4,
        ictd_fusion_channels_by_l=[4, 4, 3, 2, 1],
        ictd_fusion_product_rank=2,
        ictd_fusion_cubic_rank=1,
        ictd_fusion_full_o3_trunk=True,
        ictd_fusion_num_interaction=3,
        ictd_fusion_contraction_order=3,
        equivariant_norm="graph",
        ictd_fusion_final_edge_multiplicities=[50, 106, 104, 64, 24, 8],
        ictd_fusion_wide_head_random_init=True,
        ictd_fusion_reference_direct_head=True,
        use_opposite_parity=True,
        head_onsite_source="edge_equiv_self_loop",
        head_shell_index_mode="within-l",
        head_shell_max_multiplicity=3,
        species_list=[7, 8],
        max_atomic_number=8,
    )
    canonical_model = HamiltonianMPNN(
        **common,
        ictd_fusion_canonical_o3_trunk=True,
    )
    full_model = HamiltonianMPNN(
        **common,
        ictd_fusion_canonical_o3_trunk=False,
    )
    targeted_model = HamiltonianMPNN(
        **common,
        ictd_fusion_canonical_o3_trunk=True,
        ictd_fusion_final_node_opposite_l1=True,
    )
    automatic_model = HamiltonianMPNN(
        **common,
        ictd_fusion_canonical_o3_trunk=True,
        ictd_fusion_final_node_carriers="auto",
    )
    backbone = canonical_model.backbone
    canonical_carriers = {
        (l, 1 if l % 2 == 0 else -1) for l in range(5)
    }
    full_carriers = {(l, parity) for l in range(5) for parity in (-1, 1)}
    assert backbone.canonical_trunk
    assert set(backbone.trunk_widths) == canonical_carriers
    assert set(backbone.edge_updates[0].edge_out) == canonical_carriers
    assert set(backbone.edge_updates[1].edge_out) == full_carriers
    assert set(backbone.edge_updates[2].edge_in) == full_carriers
    assert set(backbone.edge_updates[2].edge_out) == set(
        ICTDFullO3FusionBackbone.FINAL_EDGE_WIDTHS
    )
    products = list(backbone.node_products) + [backbone.fusion_product]
    assert all(product.carrier_mode == "canonical" for product in products)
    canonical_parameters = sum(
        parameter.numel() for parameter in canonical_model.parameters()
    )
    full_parameters = sum(
        parameter.numel() for parameter in full_model.parameters()
    )
    targeted_parameters = sum(
        parameter.numel() for parameter in targeted_model.parameters()
    )
    automatic_parameters = sum(
        parameter.numel() for parameter in automatic_model.parameters()
    )
    assert (
        canonical_parameters
        < targeted_parameters
        < automatic_parameters
        < full_parameters
    )

    targeted_backbone = targeted_model.backbone
    assert targeted_backbone.final_node_opposite_l1
    assert targeted_backbone.final_node_opposite_update is not None
    assert (1, 1) not in targeted_backbone.trunk_widths
    assert targeted_backbone.final_node_widths[(1, 1)] == 4
    assert targeted_backbone.edge_updates[2].node_in[(1, 1)] == 4

    captured = {}

    def capture_opposite(_module, _inputs, output):
        captured.update(output)

    handle = targeted_backbone.final_node_opposite_update.register_forward_hook(
        capture_opposite
    )
    sample = {
        "Z": torch.tensor([7, 8, 7, 8]),
        "pos": torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [1.1, 0.2, 0.1],
                [0.2, 1.3, 0.3],
                [0.1, 0.4, 1.4],
            ],
            dtype=torch.float64,
        ),
    }
    dtype = next(targeted_model.parameters()).dtype
    features = targeted_backbone(sample, torch.device("cpu"), dtype)
    handle.remove()
    assert set(captured) == {(1, 1)}
    assert torch.isfinite(captured[(1, 1)]).all()
    assert captured[(1, 1)].abs().max() > 1.0e-10
    loss = features["edge_equiv_o3_reference"][(1, 1)].square().sum()
    loss.backward()
    opposite_gradients = [
        parameter.grad
        for parameter in targeted_backbone.final_node_opposite_update.parameters()
        if parameter.grad is not None
    ]
    assert opposite_gradients
    assert all(torch.isfinite(gradient).all() for gradient in opposite_gradients)
    assert any(torch.count_nonzero(gradient) > 0 for gradient in opposite_gradients)

    automatic_backbone = automatic_model.backbone
    expected_completion = full_carriers - canonical_carriers
    assert set(automatic_backbone.final_node_completion_widths) == (
        expected_completion
    )
    assert automatic_backbone.final_node_completion_widths == {
        (0, -1): 4,
        (1, 1): 4,
        (2, -1): 3,
        (3, 1): 2,
        (4, -1): 1,
    }
    assert automatic_backbone.final_node_completion_update is not None
    assert set(automatic_backbone.edge_updates[2].node_in) == full_carriers
    automatic_captured = {}

    def capture_automatic(_module, _inputs, output):
        automatic_captured.update(output)

    handle = (
        automatic_backbone.final_node_completion_update.register_forward_hook(
            capture_automatic
        )
    )
    automatic_dtype = next(automatic_model.parameters()).dtype
    automatic_features = automatic_backbone(
        sample, torch.device("cpu"), automatic_dtype,
    )
    assert set(automatic_captured) == expected_completion
    assert all(
        torch.isfinite(value).all() and value.abs().max() > 1.0e-10
        for value in automatic_captured.values()
    )
    reference_completion = {
        carrier: value.detach().clone()
        for carrier, value in automatic_captured.items()
    }
    automatic_captured.clear()
    inverted_sample = {
        "Z": sample["Z"].clone(),
        "pos": -sample["pos"],
    }
    automatic_backbone(
        inverted_sample, torch.device("cpu"), automatic_dtype,
    )
    handle.remove()
    assert all(
        torch.allclose(
            automatic_captured[carrier],
            carrier[1] * reference_completion[carrier],
            atol=2.0e-5,
            rtol=2.0e-5,
        )
        for carrier in expected_completion
    )
    auto_loss = sum(
        automatic_features["edge_equiv_o3_reference"][carrier].square().sum()
        for carrier in expected_completion
    )
    auto_loss.backward()
    automatic_gradients = [
        parameter.grad
        for parameter in (
            automatic_backbone.final_node_completion_update.parameters()
        )
        if parameter.grad is not None
    ]
    assert automatic_gradients
    assert all(
        torch.isfinite(gradient).all()
        for gradient in automatic_gradients
    )
    assert any(
        torch.count_nonzero(gradient) > 0
        for gradient in automatic_gradients
    )


def test_final_node_carrier_spec_is_ragged_and_strict():
    channels = [32, 24, 16, 8, 4]
    assert _parse_final_node_carrier_spec(
        "1e,2o:7,3e:5", channels_by_l=channels, max_l=4,
    ) == {
        (1, 1): 24,
        (2, -1): 7,
        (3, 1): 5,
    }
    assert _parse_final_node_carrier_spec(
        "none", channels_by_l=channels, max_l=4,
    ) == {}
    assert _parse_final_node_carrier_spec(
        "auto", channels_by_l=channels, max_l=4,
    ) is None
    with pytest.raises(ValueError, match="duplicate"):
        _parse_final_node_carrier_spec(
            "1e,1e:4", channels_by_l=channels, max_l=4,
        )
    with pytest.raises(ValueError, match="outside"):
        _parse_final_node_carrier_spec(
            "5o", channels_by_l=channels, max_l=4,
        )
    with pytest.raises(ValueError, match="positive"):
        _parse_final_node_carrier_spec(
            "2o:0", channels_by_l=channels, max_l=4,
        )


def test_reference_direct_full_o3_refiner_is_zero_start_and_inversion_covariant():
    widths = dict(ICTDDeepHReferenceBackbone.FINAL_EDGE_WIDTHS)
    torch.manual_seed(73)
    refiner = _ReferenceDirectFullO3Refiner(
        input_widths=widths,
        channels_by_l=[5, 4, 3, 2, 1],
        num_species=2,
        product_rank=3,
        cubic_rank=2,
    )
    blocks = {
        carrier: torch.randn(4, channels, 2 * carrier[0] + 1)
        for carrier, channels in widths.items()
    }
    species = torch.tensor([0, 1, 1, 0], dtype=torch.long)

    zero_start = refiner(blocks, species)
    assert zero_start.keys() == blocks.keys()
    assert all(
        torch.equal(zero_start[carrier], value)
        for carrier, value in blocks.items()
    )
    loss = sum(value.square().sum() for value in zero_start.values())
    loss.backward()
    output_grad = torch.cat(
        [
            linear.weight.grad.reshape(-1)
            for linear in refiner.output_correction.linears.values()
            if linear.weight.grad is not None
        ]
    )
    assert torch.isfinite(output_grad).all()
    assert torch.count_nonzero(output_grad) > 0

    # Once the zero output map opens, the learned correction must remain a
    # true O(3) intertwiner.  Inversion is the parity half of full O(3) and
    # catches accidental merging of the two slots at a fixed l.
    with torch.no_grad():
        for linear in refiner.output_correction.linears.values():
            linear.weight.normal_(mean=0.0, std=0.02)
    refined = refiner(blocks, species)
    inverted_blocks = {
        carrier: carrier[1] * value for carrier, value in blocks.items()
    }
    inverted = refiner(inverted_blocks, species)
    assert all(
        torch.allclose(
            inverted[carrier],
            carrier[1] * refined[carrier],
            atol=2.0e-5,
            rtol=2.0e-5,
        )
        for carrier in widths
    )
    assert torch.equal(refined[(5, 1)], blocks[(5, 1)])
    refiner.zero_grad(set_to_none=True)
    train_output = refiner(blocks, species)
    sum(value.square().sum() for value in train_output.values()).backward()
    inner_grads = [
        parameter.grad
        for parameter in refiner.product.parameters()
        if parameter.grad is not None
    ]
    assert inner_grads
    assert all(torch.isfinite(grad).all() for grad in inner_grads)
    assert any(torch.count_nonzero(grad) > 0 for grad in inner_grads)


@pytest.mark.parametrize("equivariant_norm", ["per-l", "graph"])
@pytest.mark.parametrize(
    ("correlation", "cubic_rank"),
    [(2, None), (3, 1)],
)
@pytest.mark.parametrize("canonical_trunk", [False, True])
def test_full_o3_fusion_model_is_inversion_covariant_and_products_receive_gradients(
    equivariant_norm,
    correlation,
    cubic_rank,
    canonical_trunk,
):
    torch.manual_seed(41)
    sample = generate_no_dataset(1)[0]
    inverted_sample = copy.deepcopy(sample)
    inverted_sample["pos"] = -sample["pos"]
    axis = torch.tensor([0.2, -0.4, 0.7], dtype=torch.float64)
    angle = 0.31
    vector_rotation = double_cover_o3_rotation(
        DoubleCoverO3Irrep(1, 2, -1, two_s=0), axis, angle,
    ).real
    xyz_to_ictd = torch.tensor(
        [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
        dtype=torch.float64,
    )
    r_xyz = xyz_to_ictd.T @ vector_rotation @ xyz_to_ictd
    rotated_sample = copy.deepcopy(sample)
    rotated_sample["pos"] = sample["pos"].to(torch.float64) @ r_xyz.T
    model = HamiltonianMPNN(
        hidden_dim=4,
        head_hidden_dim=4,
        num_layers=3,
        radial_basis=128,
        radial_basis_type="gaussian",
        cutoff=7.2,
        block_cutoff=7.2,
        max_l=2,
        max_coupling_l="exact",
        equiv_channels=4,
        pair_mp_layers=0,
        head_mode="direct",
        head_style="cg-only",
        operator_mp_layers=0,
        backbone_type="ictd-fusion",
        ictd_fusion_lmax=5,
        backbone_max_l=4,
        ictd_fusion_channels=4,
        ictd_fusion_channels_by_l=[4, 4, 3, 2, 1],
        ictd_fusion_product_rank=2,
        ictd_fusion_cubic_rank=cubic_rank,
        ictd_fusion_full_o3_trunk=True,
        ictd_fusion_canonical_o3_trunk=canonical_trunk,
        ictd_fusion_num_interaction=3,
        ictd_fusion_contraction_order=correlation,
        equivariant_norm=equivariant_norm,
        ictd_fusion_final_edge_multiplicities=[50, 106, 104, 64, 24, 8],
        ictd_fusion_wide_head_random_init=True,
        ictd_fusion_reference_direct_head=True,
        use_opposite_parity=True,
        head_onsite_source="edge_equiv_self_loop",
        head_shell_index_mode="within-l",
        head_shell_max_multiplicity=3,
        species_list=[7, 8],
        max_atomic_number=8,
    ).eval()

    dtype = next(model.parameters()).dtype
    with torch.no_grad():
        raw_features = model.backbone(sample, torch.device("cpu"), dtype)
        immediate_repeat_features = model.backbone(
            sample, torch.device("cpu"), dtype,
        )
        raw_inverted_features = model.backbone(
            inverted_sample, torch.device("cpu"), dtype,
        )
        raw_rotated_features = model.backbone(
            rotated_sample, torch.device("cpu"), dtype,
        )
    if canonical_trunk:
        # A single canonical×bond TP cannot produce a pseudoscalar.  Its
        # presence here proves that edge block 2 opened opposite l>0 and the
        # final carrier-aware block actually completed the O(3) set.  The NO
        # regression sample above is collinear and therefore cannot carry a
        # physical pseudoscalar; use a generic non-coplanar environment for
        # this structural check instead of mistaking round-off for signal.
        chiral_sample = {
            "Z": torch.tensor([7, 8, 7, 8]),
            "pos": torch.tensor(
                [
                    [0.0, 0.0, 0.0],
                    [1.1, 0.2, 0.1],
                    [0.2, 1.3, 0.3],
                    [0.1, 0.4, 1.4],
                ],
                dtype=torch.float64,
            ),
        }
        with torch.no_grad():
            chiral_features = model.backbone(
                chiral_sample, torch.device("cpu"), dtype,
            )
        pseudoscalar = chiral_features["edge_equiv_o3_reference"][(0, -1)]
        assert torch.isfinite(pseudoscalar).all()
        assert pseudoscalar.abs().max() > 1.0e-10
    immediate_repeat_errors = {
        carrier: float(
            (
                immediate_repeat_features["edge_equiv_o3_reference"][carrier]
                - value
            ).abs().max()
        )
        for carrier, value in raw_features["edge_equiv_o3_reference"].items()
    }
    assert max(immediate_repeat_errors.values()) < 5.0e-5, (
        immediate_repeat_errors
    )
    grad_mode_features = model.backbone(sample, torch.device("cpu"), dtype)
    grad_mode_errors = {
        carrier: float(
            (
                grad_mode_features["edge_equiv_o3_reference"][carrier]
                - value
            ).abs().max()
        )
        for carrier, value in raw_features["edge_equiv_o3_reference"].items()
    }
    assert max(grad_mode_errors.values()) < 2.0e-4, grad_mode_errors
    carrier_errors = {
        carrier: float(
            (
                raw_inverted_features["edge_equiv_o3_reference"][carrier]
                - carrier[1] * value
            ).abs().max()
        )
        for carrier, value in raw_features["edge_equiv_o3_reference"].items()
    }
    assert max(carrier_errors.values()) < 5.0e-5, carrier_errors
    rotation_errors = {}
    for carrier, value in raw_features["edge_equiv_o3_reference"].items():
        l, parity = carrier
        rotation = double_cover_o3_rotation(
            DoubleCoverO3Irrep(l, 2 * l, parity, two_s=0),
            axis,
            angle,
        ).real.to(dtype=value.dtype)
        rotation_errors[carrier] = float(
            (
                raw_rotated_features["edge_equiv_o3_reference"][carrier]
                - value @ rotation.T
            ).abs().max()
        )
    assert max(rotation_errors.values()) < 2.0e-4, rotation_errors
    # Exercise the exact path used by training: full atomic-edge backbone,
    # compiled pair table, direct carrier readout and packed AO blocks.
    block_pairs = select_block_pairs(sample, block_cutoff=7.2)
    inverted_block_pairs = select_block_pairs(inverted_sample, block_cutoff=7.2)
    table = compile_block_pair_table(sample, block_cutoff=7.2)
    inverted_table = compile_block_pair_table(inverted_sample, block_cutoff=7.2)
    block_pair_indices = list(range(len(block_pairs)))
    features = model._backbone_features(
        sample,
        torch.device("cpu"),
        dtype,
        block_pair_indices=block_pair_indices,
        compiled_table=table,
    )
    repeated_forward_errors = {
        carrier: float(
            (
                features["edge_equiv_o3_reference"][carrier] - value
            ).abs().max()
        )
        for carrier, value in raw_features["edge_equiv_o3_reference"].items()
    }
    assert max(repeated_forward_errors.values()) < 2.0e-4, repeated_forward_errors
    assert features.get("reference_direct_edge_o3_wide")
    assert "pair_equiv_o3" not in features
    packed = model.predict_packed_block_values_sample(
        sample,
        target_kind="hcore",
        baseline_kind="none",
        shift_mode="none",
        features=features,
        block_pair_indices=block_pair_indices,
        compiled_table=table,
    )
    inverted_features = model._backbone_features(
        inverted_sample,
        torch.device("cpu"),
        dtype,
        block_pair_indices=block_pair_indices,
        compiled_table=inverted_table,
    )
    repeated_inverted_forward_errors = {
        carrier: float(
            (
                inverted_features["edge_equiv_o3_reference"][carrier]
                - value
            ).abs().max()
        )
        for carrier, value in raw_inverted_features[
            "edge_equiv_o3_reference"
        ].items()
    }
    assert max(repeated_inverted_forward_errors.values()) < 2.0e-4, (
        repeated_inverted_forward_errors
    )
    inverted_packed = model.predict_packed_block_values_sample(
        inverted_sample,
        target_kind="hcore",
        baseline_kind="none",
        shift_mode="none",
        features=inverted_features,
        block_pair_indices=block_pair_indices,
        compiled_table=inverted_table,
    )
    direct_carrier_errors = {
        carrier: float(
            (
                inverted_features["edge_equiv_o3_direct"][carrier]
                - carrier[1] * value
            ).abs().max()
        )
        for carrier, value in features["edge_equiv_o3_direct"].items()
    }
    assert max(direct_carrier_errors.values()) < 5.0e-5, direct_carrier_errors
    packed_blocks = model._packed_prediction_to_block_values(
        packed, block_pairs,
    )
    inverted_packed_blocks = model._packed_prediction_to_block_values(
        inverted_packed, inverted_block_pairs,
    )
    packed_block_errors = []
    for (pair_meta, block), (_inverted_meta, inverted_block) in zip(
        packed_blocks, inverted_packed_blocks,
    ):
        row_block = sample["basis_blocks"][int(pair_meta["row_block"])]
        col_block = sample["basis_blocks"][int(pair_meta["col_block"])]
        block_parity = (
            1
            if (int(row_block["l"]) + int(col_block["l"])) % 2 == 0
            else -1
        )
        packed_block_errors.append(
            (
                float((inverted_block - block_parity * block).abs().max()),
                pair_meta,
            )
        )
    worst_block_error = max(packed_block_errors, key=lambda item: item[0])
    assert worst_block_error[0] < 5.0e-5, worst_block_error
    nspin = int(sample["spin_orbital_l"].numel())
    prediction = assemble_hermitian_blocks(
        nspin, packed_blocks, device=torch.device("cpu"),
        dtype=torch.complex64,
    )
    inverted_prediction = assemble_hermitian_blocks(
        nspin, inverted_packed_blocks, device=torch.device("cpu"),
        dtype=torch.complex64,
    )

    # Do not trust the flat orbital labels blindly: reconstruct inversion
    # parity from the authoritative basis-block orbital indices and require
    # the two descriptions to agree.  This guards the orbital-numbering bug
    # that motivated the direct decoder.
    basis_ao_parity = torch.empty(nspin, dtype=prediction.dtype)
    for basis_block in sample["basis_blocks"]:
        indices = torch.tensor(
            basis_block["spin_orbital_indices"], dtype=torch.long,
        )
        basis_ao_parity.index_fill_(
            0, indices, 1 if int(basis_block["l"]) % 2 == 0 else -1,
        )
    orbital_l = sample["spin_orbital_l"].to(prediction.device)
    ao_parity = torch.where(
        orbital_l.remainder(2).eq(0),
        torch.ones_like(orbital_l),
        -torch.ones_like(orbital_l),
    ).to(prediction.dtype)
    assert torch.equal(ao_parity, basis_ao_parity)
    expected = ao_parity[:, None] * prediction * ao_parity[None, :]
    assert torch.allclose(
        inverted_prediction,
        expected,
        atol=5.0e-5,
        rtol=5.0e-5,
    )

    # The dense convenience path must remain numerically identical to the
    # packed training path; otherwise cache/order bugs can hide behind a
    # covariance-only check.
    with torch.no_grad():
        dense_prediction = model(
            sample,
            target_kind="hcore",
            baseline_kind="none",
            shift_mode="none",
        )
    assert torch.allclose(
        dense_prediction, prediction, atol=5.0e-5, rtol=5.0e-5,
    )

    prediction.abs().square().mean().backward()
    product_grad = sum(
        float(parameter.grad.abs().sum())
        for product in list(model.backbone.node_products)
        + [model.backbone.fusion_product]
        for parameter in product.parameters()
        if parameter.grad is not None
    )
    assert product_grad > 0.0
    if correlation == 3:
        cubic_mix_grad = 0.0
        for product in (
            list(model.backbone.node_products)
            + [model.backbone.fusion_product]
        ):
            channel_mix = product.cubic_contractions.channel_mix
            weights = (
                channel_mix.weights.values()
                if hasattr(channel_mix, "weights")
                else (linear.weight for linear in channel_mix.values())
            )
            cubic_mix_grad += sum(
                float(weight.grad.abs().sum())
                for weight in weights
                if weight.grad is not None
            )
        assert cubic_mix_grad > 0.0


@pytest.mark.parametrize("head_onsite_self_tp", [False, True])
@pytest.mark.parametrize("node_readout_mode", ["fusion-mix", "nde-chain"])
@pytest.mark.parametrize("edge_state_route, post_edge_layers", [("recurrent", 0), ("recurrent", 2), ("post-only", 2)])
def test_full_o3_ictd_model_obeys_ao_inversion_covariance(
    head_onsite_self_tp,
    node_readout_mode,
    edge_state_route,
    post_edge_layers,
):
    """End-to-end guard for the parity routing missed by SO(3)-only tests."""
    sample = generate_no_dataset(1)[0]
    inverted = copy.deepcopy(sample)
    inverted["pos"] = -sample["pos"]
    model = HamiltonianMPNN(
        hidden_dim=4,
        head_hidden_dim=4,
        num_layers=2,
        radial_basis=4,
        cutoff=6.0,
        block_cutoff=6.0,
        max_l=1,
        max_coupling_l=2,
        equiv_channels=4,
        pair_mp_layers=0,
        head_mode="direct",
        head_style="cg-only",
        operator_mp_layers=0,
        backbone_type="ictd-fusion",
        ictd_fusion_lmax=2,
        backbone_max_l=1,
        ictd_fusion_channels=4,
        ictd_fusion_num_interaction=2,
        ictd_fusion_contraction_order=1,
        ictd_fusion_node_readout_mode=node_readout_mode,
        ictd_fusion_edge_state_route=edge_state_route,
        ictd_fusion_node_update_style=(
            "deeph-residual"
            if edge_state_route == "recurrent"
            else "ictd-product"
        ),
        ictd_fusion_exclude_self_loops_from_node_mp=True,
        ictd_fusion_node_interaction_use_edge_state=(
            edge_state_route == "recurrent"
        ),
        ictd_fusion_node_equivariant_gate=(
            edge_state_route == "recurrent"
            and node_readout_mode == "fusion-mix"
        ),
        ictd_fusion_final_node_opposite_l1=True,
        ictd_fusion_final_edge_multiplicities=[3, 4, 5],
        ictd_fusion_edge_equivariant_gate=True,
        ictd_fusion_edge_tp_preserve_streams=True,
        ictd_fusion_angular_basis_type="deeph-sbf",
        post_backbone_edge_mp_layers=post_edge_layers,
        use_opposite_parity=True,
        ictd_pair_carrier_residual=True,
        head_onsite_self_tp=head_onsite_self_tp,
        head_onsite_source="edge_equiv_self_loop",
        species_list=[7, 8],
        max_atomic_number=8,
    ).eval()

    assert model.pair_carrier_residual_gain is not None
    assert tuple(model.pair_carrier_residual_gain.shape) == (3, 2)
    assert torch.count_nonzero(model.pair_carrier_residual_gain) == 0

    backbone = model.backbone
    assert backbone.exclude_self_loops_from_node_mp
    assert backbone.edge_tp_preserve_streams
    assert backbone.node_interaction_use_edge_state == (
        edge_state_route == "recurrent"
    )
    assert backbone.node_equivariant_gate == (
        edge_state_route == "recurrent"
        and node_readout_mode == "fusion-mix"
    )
    assert backbone.node_update_style == (
        "deeph-residual"
        if edge_state_route == "recurrent"
        else "ictd-product"
    )
    assert backbone.final_node_opposite_l1
    assert backbone.final_node_opposite_post is not None
    assert backbone.final_node_opposite_norm is not None
    assert backbone.interactions[-1].opposite_output_carrier == (1, 1)
    assert backbone.final_edge_multiplicities == [3, 4, 5]
    assert backbone.target_multiplicity_edge_readout is not None
    assert backbone.angular_basis_type == "deeph-sbf"
    assert backbone.target_multiplicity_edge_readout.use_equivariant_gate
    assert (
        backbone.target_multiplicity_edge_readout.equivariant_gate_weight
        is not None
    )
    assert len(backbone.post_backbone_edge_mp or []) == post_edge_layers
    assert model.cg_only_offsite_proj.channels_by_l == {0: 3, 1: 4, 2: 5}
    assert model.cg_only_onsite_proj.channels_by_l == {0: 4, 1: 4, 2: 4}
    assert all(
        torch.count_nonzero(weight) == 0
        for weight in model.cg_only_offsite_proj.weights.values()
    )
    assert all(
        torch.count_nonzero(weight) == 0
        for weight in model.cg_only_offsite_proj.weights_im.values()
    )
    edge_indices = backbone._node_mp_edge_indices(
        {},
        torch.tensor([0, 0, 1, 1]),
        torch.tensor([0, 1, 1, 1]),
        torch.tensor([[0, 0, 0], [0, 0, 0], [1, 0, 0], [0, 0, 0]]),
    )
    # Strict zero-shift (i,i) loops are excluded; a periodic image with
    # src==dst and non-zero cell shift is a real neighbor and must remain.
    assert edge_indices is not None
    assert edge_indices.tolist() == [1, 2]
    if edge_state_route == "post-only":
        assert len(backbone.edge_update_blocks) == 0
        assert len(backbone.edge_init_sh_proj) == 0
        assert backbone.post_edge_radial_init is not None
        assert backbone.lmax_expansion_layer is None
        assert all(
            block.preserve_input_streams
            for block in (backbone.post_backbone_edge_mp or [])
        )
    else:
        # The target-multiplicity edge readout replaces the final recurrent
        # compact edge block: one mid block + one wide block for this
        # two-interaction toy model.
        assert len(backbone.edge_update_blocks) == 1
        assert len(backbone.edge_init_sh_proj) == 1
        assert backbone.post_edge_radial_init is None
        assert backbone.lmax_expansion_layer is not None
        assert all(
            block.preserve_input_streams for block in backbone.edge_update_blocks
        )
        assert all(
            interaction.include_edge_state
            and interaction.input_stream_factor == 3
            for interaction in backbone.interactions
        )
        if node_readout_mode == "fusion-mix":
            assert all(
                interaction.use_equivariant_gate
                and interaction.tp_equivariant_gate is not None
                for interaction in backbone.interactions
            )
        assert all(
            interaction.message_linear.in_channels_by_l[l]
            == 3
            * interaction.tp.path_counts_by_l.get(l, 0)
            * interaction.channels
            for interaction in backbone.interactions[:-1]
            for l in range(interaction.lmax + 1)
        )
        final_interaction = backbone.interactions[-1]
        assert final_interaction.message_linear is None
        assert final_interaction.message_linear_carrier is not None
        assert final_interaction.message_linear_carrier.in_channels_by_carrier[
            (1, 1)
        ] == (
            3
            * final_interaction.tp.path_counts_by_l_parity[(1, 1)]
            * final_interaction.channels
        )
        assert len(backbone.deeph_node_post) == 2
        assert all(
            isinstance(product, torch.nn.Identity)
            for product in backbone.pure_u_products
        )
        assert not any(
            parameter.numel() for product in backbone.pure_u_products
            for parameter in product.parameters()
        )
        assert all(
            block.preserve_input_streams
            for block in (backbone.post_backbone_edge_mp or [])
        )

    # The production module is zero-initialised to preserve the baseline at
    # step zero.  Randomise only in this covariance test so the new quadratic
    # path is actually exercised rather than passing vacuously as all zeros.
    if head_onsite_self_tp:
        with torch.no_grad():
            for weight in model.onsite_self_tp.channel_mix.weights.values():
                weight.normal_(mean=0.0, std=0.1)

    # The production wide offsite projector starts at the per-path target
    # mean.  Randomise it only after checking that initialization, otherwise
    # the inversion test would exercise the onsite branch while the new wide
    # edge route remained identically zero.
    with torch.no_grad():
        for weight in model.cg_only_offsite_proj.weights.values():
            weight.normal_(mean=0.0, std=0.1)
        for weight in model.cg_only_offsite_proj.weights_im.values():
            weight.normal_(mean=0.0, std=0.1)

    if node_readout_mode == "nde-chain":
        # backbone_max_l=1 while the output tier reaches l=2.  This used to
        # decode the narrow layer state as a wide tensor and fail before the
        # NDE could condition the parity-aware post-edge chain.
        assert backbone.interactions[0].expansion_seed_linear is not None
        assert all(
            interaction.expansion_seed_linear is None
            for interaction in backbone.interactions[1:]
        )
        assert len(backbone.nde_chain_hidden_pre) == 2
        assert len(backbone.nde_chain_up_pre) == 2
        assert len(backbone.nde_chain_self_connections) == 2
        assert len(backbone.nde_chain_block_norms) == 2
        assert all(
            self_connection.weight.shape[0] == backbone.num_elements
            for self_connection in backbone.nde_chain_self_connections
        )
        with torch.no_grad():
            features = backbone(
                sample,
                torch.device("cpu"),
                next(model.parameters()).dtype,
            )
        assert features["node_equiv"][2].shape == (2, 4, 5)
        assert float(features["node_equiv"][2].abs().max()) > 1.0e-8

    with torch.no_grad():
        prediction = model(sample, target_kind="hcore")
        inverted_prediction = model(inverted, target_kind="hcore")

    orbital_l = sample["spin_orbital_l"].to(prediction.device)
    ao_parity = torch.where(
        orbital_l.remainder(2).eq(0),
        torch.ones_like(orbital_l),
        -torch.ones_like(orbital_l),
    ).to(prediction.dtype)
    expected = ao_parity[:, None] * prediction * ao_parity[None, :]
    assert torch.allclose(
        inverted_prediction,
        expected,
        atol=3.0e-5,
        rtol=3.0e-5,
    )
