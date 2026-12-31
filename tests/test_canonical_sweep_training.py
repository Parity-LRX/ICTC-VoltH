from __future__ import annotations

import torch

from ictc_volth.data.pyscf_no import generate_no_dataset
from ictc_volth.data.schema import select_block_pairs
from ictc_volth.models.equilibrium_hamiltonian_bundle import (
    SharedReferenceEquilibriumHamiltonian,
    THERMODYNAMIC_HAMILTONIAN_CLOSURE_SEMANTICS,
)
from ictc_volth.models.hamiltonian_blocks import build_full_packed_target_cache
from ictc_volth.models.mpnn_hamiltonian import (
    HamiltonianMPNN,
)


def test_periodic_hodge_readout_prefers_explicit_complete_aij_indices() -> None:
    wrapper = SharedReferenceEquilibriumHamiltonian(
        _reference_model(),
        torch.tensor([-1.0, 0.0, 1.0]),
        nonlinear_modes=1,
        coefficient_hidden_dim=4,
        thermodynamic_hidden_dim=4,
        periodic_hodge_charge_profile=True,
        physical_charge_profile_hidden_dim=4,
    )

    class RecordingContext:
        def __init__(self) -> None:
            self.indices = None
            self.profile_shape = None

        def evaluate_branches(self, profile, *, block_pair_indices=None):
            self.indices = block_pair_indices
            self.profile_shape = tuple(profile.shape)
            return "recorded"

    context = RecordingContext()
    result = wrapper._physical_response_from_features(
        {},
        {"node_attr": torch.zeros(2, 4)},
        context,
        block_pair_indices=[0, 1],
        physical_block_pair_indices=[0, 2],
    )

    assert result == "recorded"
    assert context.indices == [0, 2]
    assert context.profile_shape == (2, 2)


def _reference_model() -> HamiltonianMPNN:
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


def test_fixed_charge_prediction_closes_h_equals_q_plus_mu_s_without_scf() -> None:
    torch.manual_seed(29)
    sample = generate_no_dataset(1)[0]
    geometry_model = _reference_model().eval()
    model = SharedReferenceEquilibriumHamiltonian(
        geometry_model,
        torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0]),
        nonlinear_modes=2,
        coefficient_hidden_dim=8,
        thermodynamic_hidden_dim=8,
        thermodynamic_hamiltonian_closure=True,
        reference_energy_baseline_ev=-12.5,
        reference_operator_overlap_baseline_ev=-0.75,
    ).eval()
    block_pairs = list(select_block_pairs(sample, block_cutoff=7.2))
    overlap = torch.as_tensor(sample["S"])
    overlap_blocks = [
        overlap.index_select(
            0, torch.tensor(pair["row_indices"], dtype=torch.long)
        ).index_select(
            1, torch.tensor(pair["col_indices"], dtype=torch.long)
        )
        for pair in block_pairs
    ]
    overlap_target = build_full_packed_target_cache(
        block_pairs, overlap_blocks
    ).full_packed
    with torch.no_grad():
        unshifted_reference = model.predict_packed_control_sweep_sample(
            sample,
            torch.tensor([0.0]),
            target_kind="hcore",
            baseline_kind="none",
            shift_mode="none",
            block_pairs=block_pairs,
        )
    controls = torch.tensor(
        [14.5, 15.0, 15.5], dtype=torch.float32, requires_grad=True
    )
    prediction = model.predict_packed_fixed_charge_sample(
        sample,
        controls,
        reference_electron_number=15.0,
        thermodynamic_overlap_operator=overlap_target,
        target_kind="hcore",
        baseline_kind="none",
        shift_mode="none",
        block_pairs=block_pairs,
    )
    assert prediction.geometry_forward_calls == 1
    assert prediction.electronic_scf_iterations == 0
    assert prediction.density_hamiltonian_feedback_iterations == 0
    assert prediction.thermodynamic_hamiltonian_closure is True
    assert (
        prediction.thermodynamic_hamiltonian_semantics
        == THERMODYNAMIC_HAMILTONIAN_CLOSURE_SEMANTICS
    )
    assert prediction.operator_reference_bundle is not None
    assert prediction.quotient_hamiltonian_bundle is not None
    torch.testing.assert_close(
        prediction.reference_free_energy,
        torch.tensor(-12.5, dtype=prediction.reference_free_energy.dtype),
    )
    overlap_groups = {
        group.indices: group for group in overlap_target.groups
    }
    operator_reference = prediction.operator_reference_bundle
    assert operator_reference is not None
    unshifted_groups = {
        group.indices: group.values
        for group in unshifted_reference.predictions[0].groups
    }
    for group in operator_reference.predictions[1].groups:
        metric = overlap_groups[group.indices].target_to(
            device=group.values.device, dtype=group.values.dtype
        )
        torch.testing.assert_close(
            group.values,
            unshifted_groups[group.indices] - 0.75 * metric,
            atol=2.0e-6,
            rtol=2.0e-6,
        )
    for control, (closed, quotient) in enumerate(
        zip(
            prediction.hamiltonian_bundle.predictions,
            prediction.quotient_hamiltonian_bundle.predictions,
        )
    ):
        quotient_groups = {
            group.indices: group.values for group in quotient.groups
        }
        for group in closed.groups:
            metric = overlap_groups[group.indices].target_to(
                device=group.values.device, dtype=group.values.dtype
            )
            expected = quotient_groups[group.indices] + (
                prediction.charge_thermodynamics.chemical_potential[control]
                .to(dtype=group.values.real.dtype)
                .to(dtype=group.values.dtype)
                * metric
            )
            torch.testing.assert_close(
                group.values, expected, atol=2.0e-6, rtol=2.0e-6
            )

    derivative = torch.autograd.grad(
        prediction.charge_thermodynamics.helmholtz_free_energy.sum(),
        controls,
    )[0]
    torch.testing.assert_close(
        derivative,
        prediction.charge_thermodynamics.chemical_potential.to(
            dtype=derivative.dtype
        ),
        atol=2.0e-5,
        rtol=2.0e-5,
    )
