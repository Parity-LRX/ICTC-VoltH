from __future__ import annotations

import copy
import pytest
import torch

from ictc_volth.data.pyscf_no import generate_no_dataset
from ictc_volth.data.schema import (
    BlockPairsFlat,
    select_block_pairs,
)
from ictc_volth.models.mpnn_hamiltonian import (
    HamiltonianMPNN,
    ICTDDeepHReferenceBackbone,
    _ReferenceCarrierGraphNorm,
    _bond_harmonic_values,
    _exact_zero_vector_norm,
    _quintic_cutoff_envelope,
    _quintic_transition_envelope,
    target_blocks_from_sample,
)
from ictc_volth.models.precision import (
    cast_module_scientific_precision,
)


def test_quintic_cutoff_envelope_is_c2_at_transition_and_cutoff() -> None:
    cutoff = 7.2
    fraction = 0.8
    start = cutoff * fraction

    distances = torch.tensor(
        [0.0, start - 1.0e-4, start, 0.5 * (start + cutoff), cutoff, cutoff + 1.0e-4],
        dtype=torch.float64,
    )
    values = _quintic_cutoff_envelope(
        distances,
        cutoff,
        transition_fraction=fraction,
    )
    assert torch.equal(values[:3], torch.ones_like(values[:3]))
    assert 0.0 < float(values[3]) < 1.0
    assert torch.equal(values[4:], torch.zeros_like(values[4:]))

    for point, expected in ((start, 1.0), (cutoff, 0.0)):
        radius = torch.tensor(point, dtype=torch.float64, requires_grad=True)
        value = _quintic_cutoff_envelope(
            radius,
            cutoff,
            transition_fraction=fraction,
        )
        first = torch.autograd.grad(value, radius, create_graph=True)[0]
        second = torch.autograd.grad(first, radius)[0]
        assert float(value) == pytest.approx(expected, abs=1.0e-13)
        assert float(first) == pytest.approx(0.0, abs=1.0e-12)
        assert float(second) == pytest.approx(0.0, abs=1.0e-11)


def test_outer_environment_shell_is_c2_at_both_boundaries() -> None:
    start = 7.2
    cutoff = 7.7
    distances = torch.tensor(
        [start - 1.0e-4, start, 7.45, cutoff, cutoff + 1.0e-4],
        dtype=torch.float64,
    )
    values = _quintic_transition_envelope(distances, start, cutoff)
    assert torch.equal(values[:2], torch.ones_like(values[:2]))
    assert float(values[2]) == pytest.approx(0.5, abs=1.0e-13)
    assert torch.equal(values[3:], torch.zeros_like(values[3:]))

    for point, expected in ((start, 1.0), (cutoff, 0.0)):
        radius = torch.tensor(point, dtype=torch.float64, requires_grad=True)
        value = _quintic_transition_envelope(radius, start, cutoff)
        first = torch.autograd.grad(value, radius, create_graph=True)[0]
        second = torch.autograd.grad(first, radius)[0]
        assert float(value) == pytest.approx(expected, abs=1.0e-13)
        assert float(first) == pytest.approx(0.0, abs=1.0e-12)
        assert float(second) == pytest.approx(0.0, abs=1.0e-11)


def test_outer_shell_preserves_fp32_tail_force_and_curvature() -> None:
    # Include every representable radius in the last ~0.002 A of the
    # Bi2Te3 message shell. Force supervision also differentiates the slope.
    start, cutoff = 8.0, 8.5
    gap = torch.arange(2048, dtype=torch.float32) * 2.0**-20
    radius = (cutoff - gap).requires_grad_()
    value = _quintic_transition_envelope(radius, start, cutoff)
    first = torch.autograd.grad(value.sum(), radius, create_graph=True)[0]
    second = torch.autograd.grad(first.sum(), radius)[0]
    assert torch.all(value[1:] > value[:-1])
    assert torch.all(first <= 0)
    u = gap.double() / (cutoff - start)
    exact = u**3 * (10 - 15*u + 6*u**2)
    slope = -30*u**2 * (1-u)**2 / (cutoff - start)
    curvature = 60*u * (1-u) * (1-2*u) / (cutoff - start)**2
    for observed, target in zip((value, first, second), (exact, slope, curvature)):
        torch.testing.assert_close(observed.double(), target, rtol=1e-6, atol=0.0)


def test_quintic_switch_keeps_midpoint_slope_for_energy_forces() -> None:
    r = torch.tensor([8.0, 8.25, 8.5], requires_grad=True, dtype=torch.float32)
    envelope = _quintic_transition_envelope(r, 8.0, 8.5)
    first = torch.autograd.grad(envelope.sum(), r, create_graph=True)[0]
    second = torch.autograd.grad(first.sum(), r)[0]
    torch.testing.assert_close(envelope, r.new_tensor([1.0, 0.5, 0.0]))
    torch.testing.assert_close(first, r.new_tensor([0.0, -3.75, 0.0]))
    torch.testing.assert_close(second, torch.zeros_like(r))


def test_strict_self_loop_harmonics_have_zero_coordinate_jacobian() -> None:
    positions = torch.tensor(
        [[0.2, -0.1, 0.3], [1.1, 0.4, -0.2]],
        dtype=torch.float64,
        requires_grad=True,
    )
    source = torch.tensor([0, 0], dtype=torch.long)
    destination = torch.tensor([0, 1], dtype=torch.long)
    shifts = torch.zeros((2, 3), dtype=torch.float64)
    vectors = positions.index_select(0, destination) - positions.index_select(
        0, source
    )
    values = _bond_harmonic_values(
        1, vectors, source, destination, shifts
    )
    self_gradient = torch.autograd.grad(
        values[0].sum(), positions, retain_graph=True
    )[0]

    assert torch.equal(values[0], torch.zeros_like(values[0]))
    assert torch.equal(self_gradient, torch.zeros_like(self_gradient))
    assert torch.count_nonzero(values[1]) > 0


def test_declared_zero_distance_has_zero_coordinate_hessian() -> None:
    positions = torch.tensor(
        [[0.2, -0.1, 0.3], [1.1, 0.4, -0.2]],
        dtype=torch.float64,
        requires_grad=True,
    )
    source = torch.tensor([0, 0], dtype=torch.long)
    destination = torch.tensor([0, 1], dtype=torch.long)
    vectors = positions.index_select(0, destination) - positions.index_select(
        0, source
    )
    distances = _exact_zero_vector_norm(
        vectors, torch.tensor([True, False])
    )
    first = torch.autograd.grad(
        distances[0], positions, create_graph=True
    )[0]
    second = torch.autograd.grad(first.sum(), positions)[0]

    assert float(distances[0]) == 0.0
    assert torch.equal(first, torch.zeros_like(first))
    assert torch.equal(second, torch.zeros_like(second))
    assert float(distances[1]) > 0.0


def test_weighted_reference_graph_norm_has_zero_weight_removal_limit() -> None:
    torch.manual_seed(19)
    widths = {(0, 1): 3, (1, -1): 2}
    norm = _ReferenceCarrierGraphNorm(widths, eps=1.0e-5)
    blocks = {
        (0, 1): torch.randn(3, 3, 1, dtype=torch.float64),
        (1, -1): torch.randn(3, 2, 3, dtype=torch.float64),
    }
    row_weights = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float64)

    weighted = norm(blocks, row_weights=row_weights)
    removed = norm({carrier: block[:2] for carrier, block in blocks.items()})
    for carrier in widths:
        torch.testing.assert_close(
            weighted[carrier][:2],
            removed[carrier],
            rtol=1.0e-12,
            atol=1.0e-12,
        )


def test_reference_graph_norm_has_finite_exact_zero_limit_without_threshold() -> None:
    norm = _ReferenceCarrierGraphNorm({(0, 1): 2}, eps=1.0e-5).to(
        dtype=torch.float64
    )
    block = torch.zeros(
        (3, 2, 1), dtype=torch.float64, requires_grad=True
    )
    probe = torch.tensor(
        [[[0.2], [-0.7]], [[0.5], [0.1]], [[-0.4], [0.9]]],
        dtype=torch.float64,
    )
    output = norm({(0, 1): block})[(0, 1)]
    first = torch.autograd.grad(
        (output * probe).sum(), block, create_graph=True
    )[0]
    second = torch.autograd.grad(first.square().sum(), block)[0]

    assert torch.equal(output, torch.zeros_like(output))
    assert bool(torch.isfinite(first).all())
    assert bool(torch.isfinite(second).all())
    assert torch.count_nonzero(first) > 0


def test_reference_graph_norm_preserves_positive_reference_formula() -> None:
    torch.manual_seed(20)
    eps = 1.0e-5
    norm = _ReferenceCarrierGraphNorm({(0, 1): 3}, eps=eps).to(
        dtype=torch.float64
    )
    block = torch.randn(4, 3, 1, dtype=torch.float64)
    centered = block - block.mean(dim=(0, 1), keepdim=True)
    expected = centered / (centered.square().mean().sqrt() + eps)
    actual = norm({(0, 1): block})[(0, 1)]
    torch.testing.assert_close(actual, expected, atol=0.0, rtol=0.0)


def _reference_model(
    *,
    smooth_cutoff: bool,
    cutoff_mode: str = "hard",
    finite_prediction_support: bool = False,
    environment_skin_angstrom: float = 0.0,
) -> HamiltonianMPNN:
    return HamiltonianMPNN(
        hidden_dim=32,
        head_hidden_dim=32,
        num_layers=3,
        radial_basis=128,
        radial_basis_type="gaussian",
        cutoff=7.2,
        cutoff_mode=cutoff_mode,
        block_cutoff=(
            7.2
            if cutoff_mode != "full-aij" or finite_prediction_support
            else None
        ),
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
        equivariant_norm="graph",
        ictd_fusion_node_update_style="deeph-residual",
        ictd_fusion_angular_basis_type="harmonic",
        ictd_fusion_deeph_reference_layout=True,
        ictd_fusion_reference_direct_head=True,
        ictd_fusion_smooth_cutoff=smooth_cutoff,
        ictd_fusion_cutoff_transition_fraction=0.8,
        ictd_fusion_environment_skin_angstrom=environment_skin_angstrom,
        ictd_fusion_final_node_opposite_l1=True,
        ictd_fusion_final_edge_multiplicities=[50, 106, 104, 64, 24, 8],
        ictd_fusion_wide_head_random_init=True,
        post_backbone_edge_mp_layers=0,
        use_opposite_parity=True,
        head_onsite_source="edge_equiv_self_loop",
        species_list=[7, 8],
        max_atomic_number=8,
    ).eval()


def _sample_at_distance(template: dict, distance: float) -> dict:
    sample = copy.deepcopy(template)
    sample["pos"] = torch.tensor(
        [[0.0, 0.0, 0.0], [float(distance), 0.0, 0.0]],
        dtype=template["pos"].dtype,
    )
    for key in list(sample):
        if key.startswith("_"):
            del sample[key]
    return sample


def _self_edge_blocks(features: dict) -> dict:
    src = features["edge_src"]
    dst = features["edge_dst"]
    shifts = features["edge_shifts"]
    self_mask = src.eq(dst) & shifts.eq(0).all(dim=-1)
    self_indices = torch.nonzero(self_mask, as_tuple=True)[0]
    self_atoms = src.index_select(0, self_indices)
    order = torch.argsort(self_atoms)
    indices = self_indices.index_select(0, order)
    return {
        carrier: block.index_select(0, indices)
        for carrier, block in features["edge_equiv_o3_direct"].items()
    }


def test_smooth_reference_direct_head_closes_at_hard_7p2_support() -> None:
    template = generate_no_dataset(1)[0]
    at_cutoff = _sample_at_distance(template, 7.2)
    outside = _sample_at_distance(template, 7.2001)
    just_inside = _sample_at_distance(template, 7.15)

    torch.manual_seed(23)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _reference_model(smooth_cutoff=True).to(device)
    assert isinstance(model.backbone, ICTDDeepHReferenceBackbone)
    assert model.model_config["ictd_fusion_smooth_cutoff"] is True
    assert model.backbone.smooth_cutoff

    dtype = next(model.parameters()).dtype
    with torch.no_grad():
        cutoff_features = model._backbone_features(
            at_cutoff, device, dtype,
        )
        outside_features = model._backbone_features(
            outside, device, dtype,
        )
        inside_features = model._backbone_features(
            just_inside, device, dtype,
        )

    cross_mask = cutoff_features["edge_src"].ne(cutoff_features["edge_dst"])
    assert bool(cross_mask.any())
    assert torch.count_nonzero(
        cutoff_features["edge_cutoff_envelope"][cross_mask]
    ) == 0
    for block in cutoff_features["edge_equiv_o3_direct"].values():
        assert torch.count_nonzero(block[cross_mask]) == 0

    cutoff_self = _self_edge_blocks(cutoff_features)
    outside_self = _self_edge_blocks(outside_features)
    for carrier in cutoff_self:
        torch.testing.assert_close(
            cutoff_self[carrier],
            outside_self[carrier],
            rtol=2.0e-5,
            atol=2.0e-5,
        )

    inside_cross_mask = inside_features["edge_src"].ne(
        inside_features["edge_dst"]
    )
    inside_envelope = inside_features["edge_cutoff_envelope"][
        inside_cross_mask
    ]
    assert bool((inside_envelope > 0).all())
    assert float(inside_envelope.max()) < 1.0e-3
    for block in inside_features["edge_equiv_o3_direct"].values():
        assert torch.isfinite(block).all()


def test_default_reference_keeps_original_hard_cutoff_configuration() -> None:
    model = _reference_model(smooth_cutoff=False)
    assert model.model_config["cutoff_mode"] == "hard"
    assert model.model_config["ictd_fusion_smooth_cutoff"] is False
    assert not model.backbone.smooth_cutoff


def test_full_aij_mode_keeps_edges_and_gaussians_beyond_cutoff() -> None:
    template = generate_no_dataset(1)[0]
    sample = _sample_at_distance(template, 7.3)
    sample["periodic"] = True
    sample["pbc"] = torch.ones(3, dtype=torch.bool)
    sample["cell"] = torch.eye(3, dtype=sample["pos"].dtype) * 20.0
    # This shift is deliberately absent from the Aij block table. The exact
    # full-Aij scope must not turn it into an all-atom phantom edge slab.
    sample["cell_shifts"] = [[0, 0, 0], [1, 0, 0]]
    model = _reference_model(
        smooth_cutoff=False,
        cutoff_mode="full-aij",
    )
    assert model.model_config["cutoff_mode"] == "full-aij"
    assert model.model_config["block_cutoff"] is None
    assert model.backbone.cutoff_mode == "full-aij"

    pos = sample["pos"]
    pairs = select_block_pairs(sample, block_cutoff=None)
    edge_scope = model._edge_scope_from_block_pairs(sample, pairs)
    assert edge_scope is not None
    assert all(shift == (0, 0, 0) for _src, _dst, shift in edge_scope)
    src, dst, _vec, dist, _shifts = model.backbone._edges(
        pos, sample, edge_scope=edge_scope,
    )
    cross = src.ne(dst)
    assert bool(cross.any())
    assert bool((dist[cross] > model.cutoff).all())
    assert torch.count_nonzero(model.backbone.radial(dist[cross])) > 0

    # Switching the same backbone to hard mode must use a distinct edge-cache
    # entry and remove the two cross-atom edges.
    model.backbone.cutoff_mode = "hard"
    hard_src, hard_dst, _vec, _dist, _shifts = model.backbone._edges(
        pos, sample, edge_scope=edge_scope,
    )
    assert not bool(hard_src.ne(hard_dst).any())


def test_full_aij_mode_requires_finite_support_for_smooth_prediction() -> None:
    with pytest.raises(ValueError, match="block_cutoff == cutoff"):
        _reference_model(
            smooth_cutoff=True,
            cutoff_mode="full-aij",
        )


def test_full_aij_environment_is_independent_of_finite_c2_prediction_view() -> None:
    template = generate_no_dataset(1)[0]
    sample = _sample_at_distance(template, 7.3)
    # Make the serialized pair distances agree with the moved geometry. The
    # finite prediction view then contains onsite blocks only, while the
    # canonical table still contains the cross-atom Aij edges.
    for pair in sample["block_pairs"]:
        if int(pair["row_atom"]) != int(pair["col_atom"]):
            pair["distance"] = 7.3

    torch.manual_seed(29)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _reference_model(
        smooth_cutoff=True,
        cutoff_mode="full-aij",
        finite_prediction_support=True,
    ).to(device)
    prediction_pairs = select_block_pairs(sample, block_cutoff=7.2)
    assert prediction_pairs
    assert all(
        int(pair["row_atom"]) == int(pair["col_atom"])
        for pair in prediction_pairs
    )

    dtype = next(model.parameters()).dtype
    features = model._backbone_features(
        sample,
        device,
        dtype,
        block_pairs=prediction_pairs,
    )
    cross = features["edge_src"].ne(features["edge_dst"])
    assert bool(cross.any())
    assert bool((features["edge_dist"][cross] > model.cutoff).all())
    assert torch.count_nonzero(
        features["edge_cutoff_envelope"][cross]
    ) == 0
    # The raw environment carrier retains the outside-cutoff Aij edge, but the
    # learned Hamiltonian readout is exactly zero there.
    assert any(
        torch.count_nonzero(block[cross]) > 0
        for block in features["edge_equiv_o3_reference"].values()
    )
    for block in features["edge_equiv_o3_direct"].values():
        assert torch.count_nonzero(block[cross]) == 0


def test_full_aij_outer_shell_retains_environment_but_not_prediction() -> None:
    sample = _sample_at_distance(generate_no_dataset(1)[0], 7.45)
    for pair in sample["block_pairs"]:
        if int(pair["row_atom"]) != int(pair["col_atom"]):
            pair["distance"] = 7.45
    torch.manual_seed(33)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _reference_model(
        smooth_cutoff=True,
        cutoff_mode="full-aij",
        finite_prediction_support=True,
        environment_skin_angstrom=0.5,
    ).to(device)
    features = model._backbone_features(
        sample,
        device,
        next(model.parameters()).dtype,
        block_pairs=select_block_pairs(sample, block_cutoff=7.2),
    )
    cross = features["edge_src"].ne(features["edge_dst"])
    assert bool(cross.any())
    torch.testing.assert_close(
        features["edge_environment_cutoff_envelope"][cross],
        torch.full_like(
            features["edge_environment_cutoff_envelope"][cross], 0.5
        ),
        rtol=2.0e-5,
        atol=2.0e-5,
    )
    assert torch.count_nonzero(features["edge_cutoff_envelope"][cross]) == 0
    for block in features["edge_equiv_o3_direct"].values():
        assert torch.count_nonzero(block[cross]) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA test")
def test_full_aij_outer_environment_edge_has_c2_removal_limit() -> None:
    included = _sample_at_distance(generate_no_dataset(1)[0], 7.7)
    for pair in included["block_pairs"]:
        if int(pair["row_atom"]) != int(pair["col_atom"]):
            pair["distance"] = 7.7
    removed = copy.deepcopy(included)
    removed["block_pairs"] = [
        pair
        for pair in removed["block_pairs"]
        if int(pair["row_atom"]) == int(pair["col_atom"])
    ]
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [7.7, 0.0, 0.0]],
        device="cuda",
        dtype=torch.float64,
        requires_grad=True,
    )
    included["pos"] = positions
    removed["pos"] = positions

    torch.manual_seed(35)
    model = cast_module_scientific_precision(
        _reference_model(
            smooth_cutoff=True,
            cutoff_mode="full-aij",
            finite_prediction_support=True,
            environment_skin_angstrom=0.5,
        ),
        torch.float64,
        device=torch.device("cuda"),
    ).eval()
    included_features = model._backbone_features(
        included,
        torch.device("cuda"),
        torch.float64,
        block_pairs=select_block_pairs(included, block_cutoff=7.2),
    )
    removed_features = model._backbone_features(
        removed,
        torch.device("cuda"),
        torch.float64,
        block_pairs=select_block_pairs(removed, block_cutoff=7.2),
    )
    cross = included_features["edge_src"].ne(
        included_features["edge_dst"]
    )
    assert bool(cross.any())
    assert torch.count_nonzero(
        included_features["edge_environment_cutoff_envelope"][cross]
    ) == 0
    torch.testing.assert_close(
        included_features["node_attr"],
        removed_features["node_attr"],
        rtol=1.0e-11,
        atol=1.0e-11,
    )
    included_self = _self_edge_blocks(included_features)
    removed_self = _self_edge_blocks(removed_features)
    for carrier in included_self:
        torch.testing.assert_close(
            included_self[carrier],
            removed_self[carrier],
            rtol=1.0e-11,
            atol=1.0e-11,
        )

    boundary_difference = (
        included_features["node_attr"].sum()
        - removed_features["node_attr"].sum()
    )
    first = torch.autograd.grad(
        boundary_difference, positions, create_graph=True
    )[0]
    second = torch.autograd.grad(first.sum(), positions)[0]
    assert float(boundary_difference.detach().abs().cpu()) < 1.0e-11
    assert float(first.detach().abs().max().cpu()) < 1.0e-10
    assert float(second.detach().abs().max().cpu()) < 1.0e-9


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA test")
def test_full_aij_direct_readout_is_c2_at_prediction_boundary() -> None:
    sample = _sample_at_distance(generate_no_dataset(1)[0], 7.2)
    for pair in sample["block_pairs"]:
        if int(pair["row_atom"]) != int(pair["col_atom"]):
            pair["distance"] = 7.2
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [7.2, 0.0, 0.0]],
        device="cuda",
        dtype=torch.float64,
        requires_grad=True,
    )
    sample["pos"] = positions

    torch.manual_seed(37)
    model = cast_module_scientific_precision(
        _reference_model(
            smooth_cutoff=True,
            cutoff_mode="full-aij",
            finite_prediction_support=True,
        ),
        torch.float64,
        device=torch.device("cuda"),
    ).eval()
    features = model._backbone_features(
        sample,
        torch.device("cuda"),
        torch.float64,
        block_pairs=select_block_pairs(sample, block_cutoff=7.2),
    )
    cross = features["edge_src"].ne(features["edge_dst"])
    boundary_value = sum(
        block[cross].sum()
        for block in features["edge_equiv_o3_direct"].values()
    )
    first = torch.autograd.grad(
        boundary_value, positions, create_graph=True
    )[0]
    second = torch.autograd.grad(first.sum(), positions)[0]

    assert float(boundary_value.detach().abs().cpu()) == pytest.approx(
        0.0, abs=1.0e-13
    )
    assert float(first.detach().abs().max().cpu()) == pytest.approx(
        0.0, abs=1.0e-11
    )
    assert float(second.detach().abs().max().cpu()) == pytest.approx(
        0.0, abs=1.0e-10
    )


def test_unfiltered_flat_pair_table_installs_identity_target_alignment() -> None:
    pair = {
        "row_block": 0,
        "col_block": 0,
        "row_atom": 0,
        "col_atom": 0,
        "row_indices": [0, 1],
        "col_indices": [0, 1],
        "row_l": 0,
        "col_l": 0,
        "parity": 1,
        "distance": 0.0,
        "is_diagonal": True,
    }
    flat = BlockPairsFlat.from_dict_list([pair], periodic=False)
    target = torch.tensor(
        [[1.0, 2.0], [3.0, 4.0]],
        dtype=torch.float64,
    )
    sample = {
        "block_pairs_flat": flat,
        "target_blocks": {"hamiltonian": [target]},
    }

    selected = select_block_pairs(sample, block_cutoff=None)
    assert selected is flat
    assert selected.source_block_pair_index.tolist() == [0]
    aligned = target_blocks_from_sample(
        sample, "hamiltonian", selected, strict=True,
    )
    assert len(aligned) == 1
    torch.testing.assert_close(aligned[0], target)


def test_reference_graph_scalar_export_can_reuse_final_nonscalar_node_carriers() -> None:
    model = _reference_model(
        smooth_cutoff=True,
        cutoff_mode="full-aij",
        finite_prediction_support=True,
    )
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.5, 0.2, -0.1]], dtype=torch.float32
    )
    atomic_numbers = torch.tensor([7, 8], dtype=torch.long)
    source = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    destination = torch.tensor([0, 1, 1, 0], dtype=torch.long)
    shifts = torch.zeros((4, 3), dtype=torch.float32)
    cell = 20.0 * torch.eye(3, dtype=torch.float32)

    node, carriers = model.geometry_node_invariant_features_graph(
        positions,
        atomic_numbers,
        source,
        destination,
        shifts,
        cell,
        strict_self_loops_already_present=True,
        include_nonscalar_carriers=True,
    )
    layout = model.geometry_node_nonscalar_carrier_layout()
    assert len(carriers) == len(layout) > 0
    assert node.shape == (2, model.head_hidden_dim)
    for block, (l_value, _parity, width) in zip(carriers, layout):
        assert block.shape == (2, width, 2 * l_value + 1)
        assert torch.isfinite(block).all()

    def pooled(variable_positions: torch.Tensor) -> torch.Tensor:
        variable_node, variable_carriers = (
            model.geometry_node_invariant_features_graph(
                variable_positions,
                atomic_numbers,
                source,
                destination,
                shifts,
                cell,
                strict_self_loops_already_present=True,
                include_nonscalar_carriers=True,
            )
        )
        return torch.cat(
            [variable_node.sum(dim=0)]
            + [block.square().sum(dim=(0, 2)) for block in variable_carriers]
        )

    tangent = torch.zeros_like(positions)
    tangent[1, 0] = 1.0
    primal, forward_derivative = torch.func.jvp(
        pooled, (positions,), (tangent,)
    )
    reverse_positions = positions.detach().clone().requires_grad_(True)
    reverse_features = pooled(reverse_positions)
    probe = torch.linspace(-1.0, 1.0, primal.numel())
    probe = probe / torch.linalg.vector_norm(probe)
    reverse_derivative = torch.autograd.grad(
        torch.dot(reverse_features, probe), reverse_positions
    )[0]
    torch.testing.assert_close(
        torch.dot(forward_derivative, probe),
        (reverse_derivative * tangent).sum(),
        atol=2.0e-4,
        rtol=2.0e-4,
    )
