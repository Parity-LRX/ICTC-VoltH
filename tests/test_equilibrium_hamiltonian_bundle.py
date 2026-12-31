from __future__ import annotations

import pytest
import torch

from ictc_volth.data.periodic import PeriodicBlockFourierAssembler
from ictc_volth.data.pyscf_no import generate_no_dataset
from ictc_volth.data.schema import (
    compile_block_pair_table,
    select_block_pairs,
)
from ictc_volth.models.equilibrium_hamiltonian_bundle import (
    InvariantChargeThermodynamicHead,
    InvariantSplineCoefficientHead,
    LowRankEquilibriumHamiltonianBundle,
    NaturalCubicControlBasis,
    SharedReferenceEquilibriumHamiltonian,
)
from ictc_volth.models.hamiltonian_blocks import (
    PackedBlockGroup,
    PackedBlockPrediction,
    PackedBlockPredictionGroup,
    PackedBlockTarget,
    build_full_packed_target_cache,
    embed_packed_prediction_on_complete_support,
)
from ictc_volth.models.mpnn_hamiltonian import HamiltonianMPNN
from ictc_volth.models.periodic_hodge_charge_operator import (
    PackedPeriodicHodgeResponseContext,
    PeriodicGaussianHodgeGreenEvaluation,
)


def test_natural_control_basis_is_cardinal_and_removes_neutral_tangent() -> None:
    knots = torch.tensor(
        [-1.5, -0.5, 0.0, 0.75, 1.5], dtype=torch.float64
    )
    basis = NaturalCubicControlBasis(knots)
    torch.testing.assert_close(
        basis.basis_weights(knots),
        torch.eye(knots.numel(), dtype=knots.dtype),
        atol=2.0e-14,
        rtol=2.0e-14,
    )

    values = torch.tensor(
        [0.4, -0.3, 0.8, 1.1, -0.2], dtype=torch.float64
    )
    neutral = torch.zeros((), dtype=torch.float64, requires_grad=True)
    nonlinear = basis.evaluate(
        values,
        neutral,
        remove_value_and_tangent_at_zero=True,
    )
    derivative = torch.autograd.grad(nonlinear, neutral, create_graph=True)[0]
    torch.testing.assert_close(nonlinear, torch.zeros_like(nonlinear), atol=1.0e-14, rtol=0.0)
    torch.testing.assert_close(derivative, torch.zeros_like(derivative), atol=1.0e-14, rtol=0.0)

    outside = torch.tensor([2.0, 2.5, 3.0], dtype=torch.float64)
    outside_values = basis.evaluate(values, outside)
    torch.testing.assert_close(
        outside_values[2] - outside_values[1],
        outside_values[1] - outside_values[0],
        atol=2.0e-14,
        rtol=2.0e-14,
    )
    assert float(basis.curvature_penalty(values)) > 0.0


def test_invariant_coefficient_head_is_permutation_invariant_and_nonzero_at_init() -> None:
    torch.manual_seed(7)
    knots = torch.tensor([-1.5, -0.5, 0.0, 0.5, 1.5], dtype=torch.float64)
    head = InvariantSplineCoefficientHead(
        6, knots, nonlinear_modes=2, hidden_dim=8
    ).to(dtype=torch.float64)
    node_features = torch.randn(5, 6, dtype=torch.float64)
    first = head(node_features)
    second = head(node_features[torch.tensor([3, 0, 4, 1, 2])])
    torch.testing.assert_close(first, second, atol=1.0e-13, rtol=1.0e-13)
    assert float(first.abs().sum()) > 0.0

    bundle = LowRankEquilibriumHamiltonianBundle(knots, nonlinear_modes=2)
    controls = torch.tensor([0.0], dtype=torch.float64, requires_grad=True)
    coefficients = bundle.nonlinear_coefficients(first, controls)
    derivative = torch.autograd.grad(coefficients.sum(), controls)[0]
    torch.testing.assert_close(coefficients, torch.zeros_like(coefficients), atol=1.0e-13, rtol=0.0)
    torch.testing.assert_close(derivative, torch.zeros_like(derivative), atol=1.0e-13, rtol=0.0)


def test_charge_thermodynamic_head_separates_extensive_and_intensive_scalars() -> None:
    head = InvariantChargeThermodynamicHead(
        4, 5, hidden_dim=6
    ).to(dtype=torch.float64)
    with torch.no_grad():
        head.node_output.bias.copy_(
            torch.tensor([0.4, -0.2, 0.1, 0.2, 0.3, 0.4, 0.5], dtype=torch.float64)
        )
    features = torch.randn(3, 4, dtype=torch.float64)
    energy, chemical_potential, inverse = head(features)
    repeated_energy, repeated_mu, repeated_inverse = head(
        torch.cat((features, features), dim=0)
    )
    torch.testing.assert_close(repeated_energy, 2.0 * energy)
    torch.testing.assert_close(repeated_mu, chemical_potential)
    torch.testing.assert_close(repeated_inverse, inverse)
    permuted = head(features[torch.tensor([2, 0, 1])])
    torch.testing.assert_close(permuted[0], energy)
    torch.testing.assert_close(permuted[1], chemical_potential)
    torch.testing.assert_close(permuted[2], inverse)


def _test_reference_model() -> HamiltonianMPNN:
    return HamiltonianMPNN(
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
    )


def test_shared_thermodynamic_baselines_initialize_mu_curvature_and_energy() -> None:
    minimum = 1.0e-6
    target_inverse = 2.5
    raw_inverse = torch.full(
        (3,),
        torch.log(torch.expm1(torch.tensor(target_inverse - minimum))).item(),
        dtype=torch.float64,
    )
    sample = generate_no_dataset(1)[0]
    model = SharedReferenceEquilibriumHamiltonian(
        _test_reference_model(),
        torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64),
        nonlinear_modes=1,
        coefficient_hidden_dim=4,
        thermodynamic_hidden_dim=4,
        minimum_inverse_compressibility=minimum,
        reference_energy_baseline_ev=-12.0,
        reference_chemical_potential_baseline_ev=-4.0,
        raw_inverse_compressibility_baseline=raw_inverse,
    ).eval()
    block_pairs = list(select_block_pairs(sample, block_cutoff=7.2))

    with torch.no_grad():
        prediction = model.predict_packed_fixed_charge_sample(
            sample,
            torch.tensor([14.0, 15.0, 16.0]),
            reference_electron_number=15.0,
            target_kind="hcore",
            baseline_kind="none",
            shift_mode="none",
            block_pairs=block_pairs,
        )

    thermodynamics = prediction.charge_thermodynamics
    torch.testing.assert_close(
        thermodynamics.inverse_compressibility,
        torch.full_like(thermodynamics.inverse_compressibility, target_inverse),
        atol=2.0e-6,
        rtol=2.0e-6,
    )
    torch.testing.assert_close(
        thermodynamics.chemical_potential,
        torch.tensor([-6.5, -4.0, -1.5], dtype=thermodynamics.chemical_potential.dtype),
        atol=2.0e-6,
        rtol=2.0e-6,
    )
    torch.testing.assert_close(
        thermodynamics.helmholtz_free_energy,
        torch.tensor([-6.75, -12.0, -14.75], dtype=thermodynamics.helmholtz_free_energy.dtype),
        atol=2.0e-6,
        rtol=2.0e-6,
    )
    assert prediction.geometry_forward_calls == 1
    assert prediction.electronic_scf_iterations == 0
    assert prediction.density_hamiltonian_feedback_iterations == 0

    with pytest.raises(ValueError, match="requires thermodynamic Hamiltonian closure"):
        SharedReferenceEquilibriumHamiltonian(
            _test_reference_model(),
            torch.tensor([-1.0, 0.0, 1.0]),
            nonlinear_modes=1,
            reference_operator_overlap_baseline_ev=-0.5,
        )


class _TestReferenceOperatorResidual(torch.nn.Module):
    def __init__(self, out_widths: dict[tuple[int, int], int]) -> None:
        super().__init__()
        self.out_widths = dict(out_widths)
        self.scale = torch.nn.Parameter(torch.zeros(()))

    def prepare_features(self, blocks):
        return blocks

    def forward_prepared(self, blocks):
        result = {}
        for carrier, width in self.out_widths.items():
            source = blocks[carrier]
            if carrier == (0, 1):
                basis = torch.ones_like(source[:, :1, :])
            else:
                basis = source[:, :1, :]
            result[carrier] = self.scale * basis.expand(-1, width, -1)
        return result


class _TestIdentityCarrierEnricher(torch.nn.Module):
    def forward(self, blocks):
        return blocks


def test_inherited_reference_operator_residual_uses_one_forward_and_has_live_gradient() -> None:
    torch.manual_seed(11)
    sample = generate_no_dataset(1)[0]
    geometry = _test_reference_model().eval().requires_grad_(False)
    neutral = geometry.reference_direct_readout
    assert neutral is not None
    residual = _TestReferenceOperatorResidual(neutral.out_widths)
    model = SharedReferenceEquilibriumHamiltonian(
        geometry,
        torch.tensor([-1.0, 0.0, 1.0]),
        nonlinear_modes=1,
        coefficient_hidden_dim=4,
        thermodynamic_hidden_dim=4,
        reference_operator_residual_head=residual,
        reference_operator_feature_enricher=_TestIdentityCarrierEnricher(),
        reference_operator_residual_trainable=True,
    ).eval()
    pairs = list(select_block_pairs(sample, block_cutoff=7.2))
    with torch.no_grad():
        zero = model.predict_packed_control_sweep_sample(
            sample,
            torch.tensor([0.0]),
            target_kind="hcore",
            baseline_kind="none",
            shift_mode="none",
            block_pairs=pairs,
        )
        residual.scale.fill_(0.2)

    calls: list[int] = []
    hook = geometry.backbone.register_forward_hook(
        lambda _module, _inputs, _output: calls.append(1)
    )
    changed = model.predict_packed_control_sweep_sample(
        sample,
        torch.tensor([0.0]),
        target_kind="hcore",
        baseline_kind="none",
        shift_mode="none",
        block_pairs=pairs,
    )
    hook.remove()
    assert calls == [1]
    delta = sum(
        (changed_group.values - zero_group.values).abs().square().sum()
        for changed_group, zero_group in zip(
            changed.predictions[0].groups,
            zero.predictions[0].groups,
            strict=True,
        )
    )
    assert float(delta.detach()) > 0.0
    delta.backward()
    assert residual.scale.grad is not None
    assert bool(torch.isfinite(residual.scale.grad))
    assert float(residual.scale.grad.abs()) > 0.0
    assert all(parameter.grad is None for parameter in geometry.parameters())

    frozen = _TestReferenceOperatorResidual(neutral.out_widths)
    SharedReferenceEquilibriumHamiltonian(
        _test_reference_model(),
        torch.tensor([-1.0, 0.0, 1.0]),
        nonlinear_modes=1,
        reference_operator_residual_head=frozen,
        reference_operator_residual_trainable=False,
    )
    assert all(not parameter.requires_grad for parameter in frozen.parameters())


def _prediction(value: torch.Tensor) -> PackedBlockPrediction:
    return PackedBlockPrediction(
        groups=[
            PackedBlockPredictionGroup(
                shape=(2, 2), indices=(0,), values=value.reshape(1, 2, 2)
            )
        ],
        n_blocks=1,
        n_elements=4,
    )


def _prediction_blocks(prediction: PackedBlockPrediction) -> list[torch.Tensor]:
    blocks: list[torch.Tensor | None] = [None] * prediction.n_blocks
    for group in prediction.groups:
        for local_index, global_index in enumerate(group.indices):
            blocks[int(global_index)] = group.values[local_index]
    if any(block is None for block in blocks):
        raise RuntimeError("packed prediction lost a test block")
    return [block for block in blocks if block is not None]


def test_complete_support_embedding_has_explicit_cutoff_exterior_policy() -> None:
    layout = PackedBlockTarget(
        groups=[
            PackedBlockGroup(
                shape=(1, 1),
                indices=(0, 1, 2, 3),
                target=torch.ones(4, 1, 1, dtype=torch.complex128),
            )
        ],
        n_blocks=4,
        n_elements=4,
    )
    local_values = torch.tensor(
        [[[2.0]], [[4.0]]], dtype=torch.complex128, requires_grad=True
    )
    local = PackedBlockPrediction(
        groups=[
            PackedBlockPredictionGroup(
                shape=(1, 1), indices=(0, 1), values=local_values
            )
        ],
        n_blocks=2,
        n_elements=2,
    )
    baseline = PackedBlockTarget(
        groups=[
            PackedBlockGroup(
                shape=(1, 1),
                indices=(0, 1, 2, 3),
                target=torch.tensor(
                    [[[10.0]], [[20.0]], [[30.0]], [[40.0]]],
                    dtype=torch.complex128,
                ),
            )
        ],
        n_blocks=4,
        n_elements=4,
    )

    zero = embed_packed_prediction_on_complete_support(
        local,
        layout,
        [1, 3],
        outside_local_policy="zero",
    )
    supplied = embed_packed_prediction_on_complete_support(
        local,
        layout,
        [1, 3],
        outside_local_policy="supplied",
        complete_baseline=baseline,
    )
    torch.testing.assert_close(
        zero.groups[0].values.reshape(-1),
        torch.tensor([0.0, 2.0, 0.0, 4.0], dtype=torch.complex128),
    )
    torch.testing.assert_close(
        supplied.groups[0].values.reshape(-1),
        torch.tensor([10.0, 2.0, 30.0, 4.0], dtype=torch.complex128),
    )
    supplied.groups[0].values.real.sum().backward()
    torch.testing.assert_close(local_values.grad, torch.ones_like(local_values))

    with pytest.raises(ValueError, match="requires complete_baseline"):
        embed_packed_prediction_on_complete_support(
            local,
            layout,
            [1, 3],
            outside_local_policy="supplied",
        )
    with pytest.raises(ValueError, match="unique in-range subset"):
        embed_packed_prediction_on_complete_support(
            local,
            layout,
            [1, 1],
            outside_local_policy="zero",
        )


def test_dense_and_packed_low_rank_bundle_match_manual_one_shot_map() -> None:
    dtype = torch.complex128
    knots = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64)
    bundle = LowRankEquilibriumHamiltonianBundle(knots, nonlinear_modes=1)
    core = torch.tensor([[[-1.0, 0.1j], [-0.1j, 0.4]]], dtype=dtype)
    physical = torch.tensor([[[0.3, 0.02], [0.02, -0.2]]], dtype=dtype)
    local = torch.tensor([[[0.05, -0.01j], [0.01j, 0.02]]], dtype=dtype)
    nonlinear = torch.tensor(
        [[[[0.02, 0.003j], [-0.003j, -0.01]]]], dtype=dtype
    )
    raw_knots = torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float64)
    charges = torch.tensor([-1.0, 0.0, 0.4, 1.0], dtype=torch.float64)
    dense = bundle.evaluate_dense(
        core,
        physical,
        local,
        nonlinear,
        raw_knots,
        charges,
    )
    manual = (
        core.unsqueeze(0)
        + charges[:, None, None, None].to(dtype) * (physical + local).unsqueeze(0)
        + torch.einsum(
            "bm,mkij->bkij",
            dense.nonlinear_coefficients.to(dtype),
            nonlinear,
        )
    )
    torch.testing.assert_close(dense.hamiltonians, manual)
    torch.testing.assert_close(dense.hamiltonians[1], core)

    physical_target = PackedBlockTarget(
        groups=[
            PackedBlockGroup(
                shape=(2, 2), indices=(0,), target=physical.reshape(1, 2, 2)
            )
        ],
        n_blocks=1,
        n_elements=4,
    )
    packed = bundle.evaluate_packed(
        _prediction(core[0]),
        physical_target,
        _prediction(local[0]),
        (_prediction(nonlinear[0, 0]),),
        raw_knots,
        charges,
    )
    for index, prediction in enumerate(packed.predictions):
        torch.testing.assert_close(
            prediction.groups[0].values[0], dense.hamiltonians[index, 0]
        )


def test_shared_reference_charge_sweep_calls_geometry_once_and_keeps_neutral_anchor() -> None:
    torch.manual_seed(11)
    sample = generate_no_dataset(1)[0]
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
    ).eval()
    wrapper = SharedReferenceEquilibriumHamiltonian(
        model,
        torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0]),
        nonlinear_modes=2,
        coefficient_hidden_dim=8,
        periodic_hodge_charge_profile=True,
        local_response_cutoff_angstrom=0.2,
        local_response_cutoff_mode="hard",
    ).eval()
    pairs = list(select_block_pairs(sample, block_cutoff=7.2))
    calls: list[int] = []
    hook = model.backbone.register_forward_hook(
        lambda _module, _inputs, _output: calls.append(1)
    )
    with torch.no_grad():
        initial = wrapper.predict_packed_control_sweep_sample(
            sample,
            torch.tensor([-1.0, 0.0, 1.0]),
            target_kind="hcore",
            baseline_kind="none",
            shift_mode="none",
            block_pairs=pairs,
        )
    hook.remove()
    assert calls == [1]
    assert initial.large_operator_response_heads == 3
    assert initial.operator_decode_calls == 3
    assert initial.operator_decode_mode == "per_control"
    for negative_group, neutral_group, positive_group in zip(
        initial.predictions[0].groups,
        initial.predictions[1].groups,
        initial.predictions[2].groups,
    ):
        torch.testing.assert_close(negative_group.values, neutral_group.values)
        torch.testing.assert_close(positive_group.values, neutral_group.values)

    model.requires_grad_(False)
    wrapper.train()
    training = wrapper.predict_packed_control_sweep_sample(
        sample,
        torch.tensor([1.0]),
        target_kind="hcore",
        baseline_kind="none",
        shift_mode="none",
        block_pairs=pairs,
    )
    sum(
        group.values.real.sum() + group.values.imag.sum()
        for group in training.predictions[0].groups
    ).backward()
    response_readouts = (
        wrapper.local_linear_readout,
        *tuple(wrapper.nonlinear_readouts),
    )
    for readout in response_readouts:
        gradients = [
            parameter.grad
            for parameter in readout.parameters()
            if parameter.grad is not None
        ]
        assert gradients
        assert all(torch.isfinite(gradient).all() for gradient in gradients)
        assert any(torch.count_nonzero(gradient) > 0 for gradient in gradients)
    wrapper.zero_grad(set_to_none=True)
    wrapper.eval()

    scalar_linear = wrapper.local_linear_readout.linears["l0_p"]
    assert scalar_linear.bias is not None
    with torch.no_grad():
        scalar_linear.bias.fill_(0.05)
        charged = wrapper.predict_packed_control_sweep_sample(
            sample,
            torch.tensor([-1.0, 0.0, 1.0]),
            target_kind="hcore",
            baseline_kind="none",
            shift_mode="none",
            block_pairs=pairs,
        )
    changed = 0.0
    for initial_group, negative_group, neutral_group, positive_group in zip(
        initial.predictions[1].groups,
        charged.predictions[0].groups,
        charged.predictions[1].groups,
        charged.predictions[2].groups,
    ):
        torch.testing.assert_close(neutral_group.values, initial_group.values)
        torch.testing.assert_close(
            positive_group.values - initial_group.values,
            -(negative_group.values - initial_group.values),
            atol=2.0e-5,
            rtol=2.0e-5,
        )
        changed += float((positive_group.values - negative_group.values).abs().sum())
    assert changed > 0.0
    neutral_blocks = _prediction_blocks(charged.predictions[1])
    negative_blocks = _prediction_blocks(charged.predictions[0])
    positive_blocks = _prediction_blocks(charged.predictions[2])
    for pair, negative_block, neutral_block, positive_block in zip(
        pairs,
        negative_blocks,
        neutral_blocks,
        positive_blocks,
    ):
        if int(pair["row_atom"]) != int(pair["col_atom"]):
            torch.testing.assert_close(negative_block, neutral_block)
            torch.testing.assert_close(positive_block, neutral_block)

    factorized_controls = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0])
    shared_features = wrapper._backbone_features(sample, block_pairs=pairs)
    with torch.no_grad():
        factorized = wrapper._predict_packed_from_features(
            sample,
            shared_features,
            factorized_controls,
            physical_linear_operator=None,
            physical_response_context=None,
            target_kind="hcore",
            baseline_kind="none",
            shift_mode="none",
            block_pairs=pairs,
            block_pair_indices=None,
            compiled_table=None,
        )
        individual = tuple(
            wrapper._predict_packed_from_features(
                sample,
                shared_features,
                control.reshape(1),
                physical_linear_operator=None,
                physical_response_context=None,
                target_kind="hcore",
                baseline_kind="none",
                shift_mode="none",
                block_pairs=pairs,
                block_pair_indices=None,
                compiled_table=None,
            ).predictions[0]
            for control in factorized_controls
        )
    assert factorized.operator_decode_calls == 4
    assert factorized.operator_decode_mode == "linear_basis_reuse"
    for reused, direct in zip(factorized.predictions, individual):
        for reused_group, direct_group in zip(reused.groups, direct.groups):
            assert reused_group.indices == direct_group.indices
            torch.testing.assert_close(
                reused_group.values,
                direct_group.values,
                atol=2.0e-5,
                rtol=2.0e-5,
            )

    fixed_mu_calls: list[int] = []
    fixed_mu_hook = model.backbone.register_forward_hook(
        lambda _module, _inputs, _output: fixed_mu_calls.append(1)
    )
    inference_sample = dict(sample)
    for target_key in (
        "target_blocks",
        "target_blocks_flat",
        "H",
        "hamiltonian",
        "F",
        "fock",
        "hcore",
    ):
        inference_sample.pop(target_key, None)
    with torch.no_grad():
        fixed_mu = wrapper.predict_packed_fixed_mu_sample(
            inference_sample,
            torch.tensor([-0.2, 0.0, 0.2]),
            reference_electron_number=15.0,
            target_kind="hcore",
            baseline_kind="none",
            shift_mode="none",
            block_pairs=pairs,
        )
    fixed_mu_hook.remove()
    assert fixed_mu_calls == [1]
    assert fixed_mu.geometry_forward_calls == 1
    assert fixed_mu.electronic_scf_iterations == 0
    assert fixed_mu.density_hamiltonian_feedback_iterations == 0
    assert fixed_mu.charge_thermodynamics.control_ensemble == "fixed_mu"
    assert len(fixed_mu.hamiltonian_bundle.predictions) == 3
    assert torch.all(
        fixed_mu.charge_thermodynamics.excess_electron_number[1:]
        > fixed_mu.charge_thermodynamics.excess_electron_number[:-1]
    )
    torch.testing.assert_close(
        fixed_mu.charge_thermodynamics.excess_electron_number[1],
        torch.zeros_like(fixed_mu.charge_thermodynamics.excess_electron_number[1]),
    )

    overlap_blocks_by_index: list[torch.Tensor | None] = [None] * len(pairs)
    for group in initial.predictions[0].groups:
        for local_index, global_index in enumerate(group.indices):
            block = group.values[local_index]
            overlap_blocks_by_index[global_index] = torch.eye(
                block.shape[-2],
                block.shape[-1],
                device=block.device,
                dtype=block.dtype,
            )
    assert all(block is not None for block in overlap_blocks_by_index)
    overlap_blocks = [
        block for block in overlap_blocks_by_index if block is not None
    ]
    overlap_cache = build_full_packed_target_cache(pairs, overlap_blocks)
    compiled = compile_block_pair_table(sample, block_cutoff=7.2)
    physical_context = PackedPeriodicHodgeResponseContext(
        green=PeriodicGaussianHodgeGreenEvaluation(
            green_matrix_ev=torch.tensor(
                [[1.0, 0.2], [0.2, 0.8]], dtype=torch.float64
            ),
            reciprocal_mode_count=1,
            reciprocal_cutoff_bohr_inverse=1.0,
            gaussian_width_angstrom=1.0,
            omitted_mode_attenuation_bound=1.0e-8,
        ),
        overlap_cache=overlap_cache,
        row_atoms=compiled.row_atom,
        col_atoms=compiled.col_atom,
        overlap_operator_source="test_geometry_only_overlap",
        row_blocks=compiled.row_block,
        col_blocks=compiled.col_block,
        cell_shifts=compiled.cell_shift,
        row_angular_momenta=compiled.row_l,
        col_angular_momenta=compiled.col_l,
    )
    target_numbers = torch.tensor([14.0, 15.0, 16.0])
    with torch.no_grad():
        local_thermodynamics = wrapper.predict_packed_fixed_charge_sample(
            inference_sample,
            target_numbers,
            reference_electron_number=15.0,
            target_kind="hcore",
            baseline_kind="none",
            shift_mode="none",
            block_pairs=pairs,
        )
        closed_thermodynamics = wrapper.predict_packed_fixed_charge_sample(
            inference_sample,
            target_numbers,
            reference_electron_number=15.0,
            physical_response_context=physical_context,
            target_kind="hcore",
            baseline_kind="none",
            shift_mode="none",
            block_pairs=pairs,
        )
    assert closed_thermodynamics.physical_thermodynamic_closure is True
    assert closed_thermodynamics.physical_inverse_compressibility_ev is not None
    physical_curvature = (
        closed_thermodynamics.physical_inverse_compressibility_ev
    )
    q = target_numbers - 15.0
    selected_physical_curvature = torch.where(
        q < 0.0, physical_curvature[0], physical_curvature[1]
    )
    torch.testing.assert_close(
        closed_thermodynamics.charge_thermodynamics.chemical_potential
        - local_thermodynamics.charge_thermodynamics.chemical_potential,
        selected_physical_curvature * q,
        atol=2.0e-5,
        rtol=2.0e-5,
    )
    torch.testing.assert_close(
        closed_thermodynamics.charge_thermodynamics.helmholtz_free_energy
        - local_thermodynamics.charge_thermodynamics.helmholtz_free_energy,
        0.5 * selected_physical_curvature * q.square(),
        atol=2.0e-5,
        rtol=2.0e-5,
    )
    with torch.no_grad():
        closed_dual = wrapper.predict_packed_fixed_mu_sample(
            inference_sample,
            closed_thermodynamics.charge_thermodynamics.chemical_potential,
            reference_electron_number=15.0,
            physical_response_context=physical_context,
            target_kind="hcore",
            baseline_kind="none",
            shift_mode="none",
            block_pairs=pairs,
        )
    torch.testing.assert_close(
        closed_dual.charge_thermodynamics.electron_number,
        target_numbers,
        atol=2.0e-5,
        rtol=2.0e-5,
    )
    assert closed_dual.geometry_forward_calls == 1
    assert closed_dual.electronic_scf_iterations == 0
    assert closed_dual.density_hamiltonian_feedback_iterations == 0
    physical_calls: list[int] = []
    physical_hook = model.backbone.register_forward_hook(
        lambda _module, _inputs, _output: physical_calls.append(1)
    )
    with torch.no_grad():
        with_physical = wrapper.predict_packed_control_sweep_sample(
            inference_sample,
            torch.tensor([-1.0, 0.0, 1.0]),
            physical_response_context=physical_context,
            target_kind="hcore",
            baseline_kind="none",
            shift_mode="none",
            block_pairs=pairs,
        )
    physical_hook.remove()
    assert physical_calls == [1]
    assert with_physical.physical_response is not None
    assert with_physical.physical_response.electronic_scf_iterations == 0
    assert with_physical.physical_response.negative.operator.n_blocks == len(pairs)
    assert with_physical.physical_response.positive.operator.n_blocks == len(pairs)
    torch.testing.assert_close(
        with_physical.physical_response.atomic_profile.sum(dim=-1),
        torch.ones(
            2, dtype=with_physical.physical_response.atomic_profile.dtype
        ),
    )
    for neutral_group, reference_neutral_group in zip(
        with_physical.predictions[1].groups,
        charged.predictions[1].groups,
    ):
        torch.testing.assert_close(neutral_group.values, reference_neutral_group.values)
    positive_physical_groups = {
        group.indices: group
        for group in with_physical.physical_response.positive.operator.groups
    }
    negative_physical_groups = {
        group.indices: group
        for group in with_physical.physical_response.negative.operator.groups
    }
    for charged_group, reference_charged_group in zip(
        with_physical.predictions[2].groups,
        charged.predictions[2].groups,
    ):
        torch.testing.assert_close(
            charged_group.values - reference_charged_group.values,
            positive_physical_groups[charged_group.indices].target_to(
                device=charged_group.values.device,
                dtype=charged_group.values.dtype,
            ),
        )
    for charged_group, reference_charged_group in zip(
        with_physical.predictions[0].groups,
        charged.predictions[0].groups,
    ):
        torch.testing.assert_close(
            charged_group.values - reference_charged_group.values,
            -negative_physical_groups[charged_group.indices].target_to(
                device=charged_group.values.device,
                dtype=charged_group.values.dtype,
            ),
        )

    local_indices = list(range(0, len(pairs), 2))
    local_pairs = [pairs[index] for index in local_indices]
    complete_calls: list[int] = []
    complete_hook = model.backbone.register_forward_hook(
        lambda _module, _inputs, _output: complete_calls.append(1)
    )
    with torch.no_grad():
        complete_fixed_n = wrapper.predict_complete_packed_fixed_charge_sample(
            inference_sample,
            torch.tensor([15.0]),
            physical_response_context=physical_context,
            local_to_complete_indices=local_indices,
            outside_local_policy="zero",
            reference_electron_number=15.0,
            target_kind="hcore",
            baseline_kind="none",
            shift_mode="none",
            block_pairs=local_pairs,
            block_pair_indices=local_indices,
            compiled_table=compiled,
        )
    complete_hook.remove()
    assert complete_calls == [1]
    complete_bundle = complete_fixed_n.hamiltonian_bundle
    assert complete_fixed_n.geometry_forward_calls == 1
    assert complete_fixed_n.electronic_scf_iterations == 0
    assert complete_fixed_n.density_hamiltonian_feedback_iterations == 0
    assert complete_fixed_n.physical_thermodynamic_closure is True
    assert complete_bundle.complete_block_pair_count == len(pairs)
    assert complete_bundle.learned_local_block_pair_count == len(local_indices)
    assert complete_bundle.outside_local_block_pair_count == (
        len(pairs) - len(local_indices)
    )
    assert complete_bundle.analytic_physical_tail_complete_support is True
    complete_blocks = _prediction_blocks(complete_bundle.predictions[0])
    learned_blocks = _prediction_blocks(
        complete_bundle.learned_local_bundle.predictions[0]
    )
    learned_by_complete = dict(zip(local_indices, learned_blocks))
    for complete_index, block in enumerate(complete_blocks):
        if complete_index in learned_by_complete:
            torch.testing.assert_close(
                block, learned_by_complete[complete_index]
            )
        else:
            torch.testing.assert_close(block, torch.zeros_like(block))
    assembly_plan = PeriodicBlockFourierAssembler(
        int(sample["H"].shape[-1]), pairs
    )
    assembled_hamiltonian = complete_bundle.assemble_k_hamiltonians(
        assembly_plan, torch.zeros(1, 3)
    )
    assembled_overlap = complete_bundle.assemble_k_overlap(
        assembly_plan, torch.zeros(1, 3)
    )
    assert assembled_hamiltonian.shape == (
        1,
        1,
        sample["H"].shape[-1],
        sample["H"].shape[-1],
    )
    assert assembled_overlap.shape == (
        1,
        sample["H"].shape[-1],
        sample["H"].shape[-1],
    )

    complete_mu_calls: list[int] = []
    complete_mu_hook = model.backbone.register_forward_hook(
        lambda _module, _inputs, _output: complete_mu_calls.append(1)
    )
    with torch.no_grad():
        complete_fixed_mu = wrapper.predict_complete_packed_fixed_mu_sample(
            inference_sample,
            complete_fixed_n.charge_thermodynamics.chemical_potential,
            physical_response_context=physical_context,
            local_to_complete_indices=local_indices,
            outside_local_policy="zero",
            reference_electron_number=15.0,
            target_kind="hcore",
            baseline_kind="none",
            shift_mode="none",
            block_pairs=local_pairs,
            block_pair_indices=local_indices,
            compiled_table=compiled,
        )
    complete_mu_hook.remove()
    assert complete_mu_calls == [1]
    torch.testing.assert_close(
        complete_fixed_mu.charge_thermodynamics.electron_number,
        torch.tensor([15.0]),
        atol=2.0e-5,
        rtol=2.0e-5,
    )
