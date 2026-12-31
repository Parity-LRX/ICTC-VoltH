from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from ictc_volth.models.hamiltonian_blocks import (
    build_full_packed_target_cache,
)
from ictc_volth.models.periodic_hodge_charge_operator import (
    ATOMIC_CHARGE_COCHAIN_SEMANTICS,
    InvariantAtomicChargeProfileHead,
    PERIODIC_HODGE_RESPONSE_SEMANTICS,
    build_packed_periodic_hodge_response_context,
    periodic_gaussian_hodge_green,
)


def _geometry() -> tuple[torch.Tensor, torch.Tensor]:
    cell = torch.tensor(
        [[6.0, 0.0, 0.0], [1.2, 6.8, 0.0], [0.3, -0.4, 12.0]],
        dtype=torch.float64,
    )
    positions = torch.tensor(
        [[0.4, 0.7, 2.0], [2.1, 3.3, 5.4], [4.8, 1.2, 8.7]],
        dtype=torch.float64,
    )
    return positions, cell


def test_atomic_profile_is_permutation_equivariant_and_starts_uniform() -> None:
    torch.manual_seed(7)
    head = InvariantAtomicChargeProfileHead(5, hidden_dim=8)
    features = torch.randn(4, 5)
    profile = head(features)
    torch.testing.assert_close(profile, torch.full((4,), 0.25))
    permutation = torch.tensor([3, 0, 2, 1])
    torch.testing.assert_close(
        head(features[permutation]),
        profile[permutation],
    )
    prior = torch.tensor([1.0, 2.0, 3.0, 4.0])
    torch.testing.assert_close(head(features, prior_weights=prior), prior / prior.sum())
    with torch.no_grad():
        head.logit_head[-1].weight.normal_()
    learned = head(features)
    torch.testing.assert_close(learned.sum(), torch.ones(()))
    torch.testing.assert_close(
        head(features[permutation]),
        learned[permutation],
    )

    branch_head = InvariantAtomicChargeProfileHead(
        5, hidden_dim=8, num_profiles=2
    )
    branch_profiles = branch_head(features)
    torch.testing.assert_close(
        branch_profiles,
        torch.full((2, 4), 0.25),
    )
    torch.testing.assert_close(
        branch_head(features[permutation]),
        branch_profiles[:, permutation],
    )
    torch.testing.assert_close(
        branch_profiles.sum(dim=-1), torch.ones(2)
    )


def test_hodge_mulliken_projection_keeps_complete_aij_and_backpropagates() -> None:
    positions, cell = _geometry()
    pairs = [{}, {}, {}, {}]
    overlaps = [
        torch.eye(2, dtype=torch.complex128),
        0.2 * torch.eye(2, dtype=torch.complex128),
        torch.tensor([[0.1, 0.02j], [-0.02j, 0.08]], dtype=torch.complex128),
        0.05 * torch.eye(2, dtype=torch.complex128),
    ]
    overlap_cache = build_full_packed_target_cache(pairs, overlaps)
    compiled = SimpleNamespace(
        n_pairs=4,
        row_block=torch.tensor([0, 0, 1, 2]),
        col_block=torch.tensor([0, 1, 2, 0]),
        row_atom=torch.tensor([0, 0, 1, 2]),
        col_atom=torch.tensor([0, 1, 2, 0]),
        cell_shift=torch.zeros(4, 3, dtype=torch.long),
        row_l=torch.tensor([0, 0, 1, 2]),
        col_l=torch.tensor([0, 1, 2, 0]),
    )
    context = build_packed_periodic_hodge_response_context(
        {
            "pos": positions,
            "cell": cell,
            "pbc": torch.tensor([True, True, True]),
        },
        overlap_cache,
        compiled,
        gaussian_width_angstrom=1.0,
        reciprocal_attenuation_tolerance=1.0e-8,
    )
    torch.manual_seed(11)
    head = InvariantAtomicChargeProfileHead(4, hidden_dim=7)
    features = torch.randn(3, 4)
    profile = head(features)
    evaluation = context.evaluate(profile)
    assert evaluation.response_operator_semantics == (
        PERIODIC_HODGE_RESPONSE_SEMANTICS
    )
    assert evaluation.atomic_charge_cochain_semantics == (
        ATOMIC_CHARGE_COCHAIN_SEMANTICS
    )
    assert evaluation.operator.n_blocks == len(pairs)
    assert float(evaluation.electrostatic_energy_ev) > 0.0
    torch.testing.assert_close(
        evaluation.electrostatic_inverse_compressibility_ev,
        2.0 * evaluation.electrostatic_energy_ev,
    )

    potential = evaluation.atomic_potential_ev
    expected_factors = 0.5 * (
        potential.index_select(0, compiled.row_atom)
        + potential.index_select(0, compiled.col_atom)
    )
    actual_by_index: list[torch.Tensor | None] = [None] * len(pairs)
    for group in evaluation.operator.groups:
        for local, index in enumerate(group.indices):
            actual_by_index[index] = group.target[local]
    for index, block in enumerate(actual_by_index):
        assert block is not None
        torch.testing.assert_close(block, expected_factors[index] * overlaps[index])

    subset = context.evaluate(profile, block_pair_indices=[1, 3])
    assert subset.operator.n_blocks == 2
    assert subset.operator.n_elements == 8
    assert sorted(
        index for group in subset.operator.groups for index in group.indices
    ) == [0, 1]

    local_compiled = SimpleNamespace(
        n_pairs=2,
        row_block=compiled.row_block[[1, 3]],
        col_block=compiled.col_block[[1, 3]],
        row_atom=compiled.row_atom[[1, 3]],
        col_atom=compiled.col_atom[[1, 3]],
        cell_shift=compiled.cell_shift[[1, 3]],
        row_l=compiled.row_l[[1, 3]],
        col_l=compiled.col_l[[1, 3]],
    )
    assert context.validate_local_to_complete_mapping(
        local_compiled, [1, 3]
    ) == (1, 3)
    changed_orientation = SimpleNamespace(
        **{
            **vars(local_compiled),
            "cell_shift": torch.tensor([[0, 0, 0], [1, 0, 0]]),
        }
    )
    with pytest.raises(ValueError, match="changes pair orientation"):
        context.validate_local_to_complete_mapping(
            changed_orientation, [1, 3]
        )

    signed_profile = torch.tensor([1.2, -0.1, -0.1])
    signed = context.evaluate(signed_profile)
    torch.testing.assert_close(signed.atomic_profile.sum(), torch.ones(()))

    branch_evaluation = context.evaluate_branches(
        torch.stack((signed_profile, profile), dim=0)
    )
    torch.testing.assert_close(
        branch_evaluation.atomic_profile.sum(dim=-1), torch.ones(2)
    )
    assert branch_evaluation.negative.operator.n_blocks == len(pairs)
    assert branch_evaluation.positive.operator.n_blocks == len(pairs)
    assert branch_evaluation.electrostatic_inverse_compressibility_ev.shape == (2,)

    loss = evaluation.electrostatic_energy_ev + sum(
        group.target.real.sum() for group in evaluation.operator.groups
    )
    loss.backward()
    gradients = [
        parameter.grad for parameter in head.parameters() if parameter.grad is not None
    ]
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
    assert any(torch.count_nonzero(gradient) > 0 for gradient in gradients)


def test_periodic_green_is_psd_permutation_and_lattice_translation_covariant() -> None:
    positions, cell = _geometry()
    result = periodic_gaussian_hodge_green(
        positions,
        cell,
        gaussian_width_angstrom=1.0,
        reciprocal_attenuation_tolerance=1.0e-9,
    )
    green = result.green_matrix_ev
    torch.testing.assert_close(green, green.T, atol=2.0e-12, rtol=2.0e-12)
    assert float(torch.linalg.eigvalsh(green).min()) > -2.0e-10
    assert result.harmonic_zero_modes_removed == 1
    assert result.electronic_scf_iterations == 0

    permutation = torch.tensor([2, 0, 1])
    permuted = periodic_gaussian_hodge_green(
        positions[permutation],
        cell,
        gaussian_width_angstrom=1.0,
        reciprocal_attenuation_tolerance=1.0e-9,
    )
    torch.testing.assert_close(
        permuted.green_matrix_ev,
        green[permutation][:, permutation],
        atol=2.0e-11,
        rtol=2.0e-11,
    )
    translated_positions = positions.clone()
    translated_positions[1] += cell[0] - 2.0 * cell[1] + cell[2]
    translated = periodic_gaussian_hodge_green(
        translated_positions,
        cell,
        gaussian_width_angstrom=1.0,
        reciprocal_attenuation_tolerance=1.0e-9,
    )
    torch.testing.assert_close(
        translated.green_matrix_ev,
        green,
        atol=2.0e-10,
        rtol=2.0e-10,
    )


def test_reciprocal_attenuation_tolerance_converges_green_operator() -> None:
    positions, cell = _geometry()
    coarse = periodic_gaussian_hodge_green(
        positions,
        cell,
        gaussian_width_angstrom=1.1,
        reciprocal_attenuation_tolerance=1.0e-5,
    )
    fine = periodic_gaussian_hodge_green(
        positions,
        cell,
        gaussian_width_angstrom=1.1,
        reciprocal_attenuation_tolerance=1.0e-10,
    )
    relative = torch.linalg.vector_norm(
        coarse.green_matrix_ev - fine.green_matrix_ev
    ) / torch.linalg.vector_norm(fine.green_matrix_ev)
    assert float(relative) < 2.0e-5
    assert fine.reciprocal_mode_count > coarse.reciprocal_mode_count
