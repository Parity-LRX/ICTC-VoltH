"""The decode path of the H0 training (prepared contraction, edges selected before the expansion) against the ordinary one, in
the real decoder: values, gradients of all parameters, reuse of the cache and its renewal when path_norms change."""
import pytest
import torch

from ictc_volth.data.pyscf_no import generate_no_dataset
from ictc_volth.data.schema import attach_block_targets, compile_block_pair_table, select_block_pairs
from ictc_volth.models.mpnn_hamiltonian import HamiltonianMPNN


def small_reference_case():
    torch.manual_seed(20260905)
    sample = generate_no_dataset(1)[0]
    attach_block_targets(sample, target_keys=["hcore"], block_cutoff=7.2)
    model = HamiltonianMPNN(
        hidden_dim=8, head_hidden_dim=8, num_layers=3, radial_basis=128, radial_basis_type="gaussian",
        cutoff=7.2, block_cutoff=7.2, max_l=2, max_coupling_l="exact", equiv_channels=8,
        pair_mp_layers=0, head_mode="direct", head_style="cg-only", head_shell_index_mode="within-l",
        head_shell_max_multiplicity=3, operator_mp_layers=0, backbone_type="ictd-fusion",
        ictd_fusion_lmax=5, backbone_max_l=4, ictd_fusion_channels=8, ictd_fusion_num_interaction=3,
        ictd_fusion_contraction_order=2, ictd_fusion_node_update_style="deeph-residual",
        ictd_fusion_angular_basis_type="harmonic", ictd_fusion_deeph_reference_layout=True,
        ictd_fusion_reference_direct_head=True, ictd_fusion_final_edge_multiplicities=[50, 106, 104, 64, 24, 8],
        use_opposite_parity=True, head_onsite_source="edge_equiv_self_loop", species_list=[7, 8], max_atomic_number=8,
    )
    pairs = select_block_pairs(sample, block_cutoff=7.2)
    table = compile_block_pair_table(sample, block_cutoff=7.2)
    indices = tuple(range(len(pairs)))
    return model, sample, pairs, table, indices


@pytest.mark.parametrize("select_first", [False, True])
def test_prepared_decoder_cold_warm_and_norm_invalidation_preserve_real_AO_gradients(select_first):
    model, sample, pairs, table, indices = small_reference_case()

    def evaluate(enabled):
        model._reference_direct_prepared_contraction = enabled
        model._reference_direct_select_before_expand = enabled and select_first
        model.zero_grad(set_to_none=True)
        p = next(model.parameters())
        features = model._backbone_features(sample, p.device, p.dtype, block_pairs=pairs, block_pair_indices=indices, compiled_table=table)
        assert features["reference_direct_edge_o3_wide"]
        prediction = model.predict_packed_block_values_sample(sample, target_kind="hcore", baseline_kind=None,
            shift_mode="none", features=features, block_pairs=pairs, block_pair_indices=indices, compiled_table=table)
        loss = sum(g.values.abs().square().mean() for g in prediction.groups)
        loss.backward()
        return (loss.detach(), tuple(g.values.detach().clone() for g in prediction.groups),
                {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None})

    def compare(expected, observed):
        torch.testing.assert_close(observed[0], expected[0], atol=2e-6, rtol=2e-6)
        for a, b in zip(observed[1], expected[1]):
            torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)
        assert observed[2].keys() == expected[2].keys()
        for name in expected[2]:
            torch.testing.assert_close(observed[2][name], expected[2][name], atol=3e-5, rtol=3e-5)

    reference, cold = evaluate(False), evaluate(True)
    compare(reference, cold)
    compiled = model._compiled_pair_batch(sample, pairs, block_pair_indices=indices, compiled_table=table)
    cache_size = lambda: sum(len(g.get("prepared_direct_cache", {})) for g in compiled["groups"])
    initial_size = cache_size()
    assert initial_size > 0
    compare(reference, evaluate(True))
    assert cache_size() == initial_size
    with torch.no_grad():
        model.path_norms.mul_(1.031)
    changed_reference = evaluate(False)
    compare(changed_reference, evaluate(True))
    assert cache_size() > initial_size
    compare(changed_reference, evaluate(True))


def test_prepared_decoder_accepts_an_explicitly_absent_target_affine():
    model, sample, pairs, table, indices = small_reference_case()
    model.shift_scale = None

    def evaluate(enabled):
        model._reference_direct_prepared_contraction = enabled
        model.zero_grad(set_to_none=True)
        features = model._backbone_features(
            sample,
            next(model.parameters()).device,
            next(model.parameters()).dtype,
            block_pairs=pairs,
            block_pair_indices=indices,
            compiled_table=table,
        )
        assert not features.get("reference_direct_shift_scale_applied", False)
        prediction = model.predict_packed_block_values_sample(
            sample,
            target_kind="hcore",
            baseline_kind=None,
            shift_mode="none",
            features=features,
            block_pairs=pairs,
            block_pair_indices=indices,
            compiled_table=table,
        )
        loss = sum(group.values.abs().square().mean() for group in prediction.groups)
        loss.backward()
        return (
            loss.detach(),
            tuple(group.values.detach().clone() for group in prediction.groups),
            {
                name: parameter.grad.detach().clone()
                for name, parameter in model.named_parameters()
                if parameter.grad is not None
            },
        )

    reference = evaluate(False)
    observed = evaluate(True)
    torch.testing.assert_close(observed[0], reference[0], atol=2e-6, rtol=2e-6)
    for actual, expected in zip(observed[1], reference[1]):
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    assert observed[2].keys() == reference[2].keys()
    for name in reference[2]:
        torch.testing.assert_close(
            observed[2][name], reference[2][name], atol=3e-5, rtol=3e-5
        )
    compiled = model._compiled_pair_batch(
        sample,
        pairs,
        block_pair_indices=indices,
        compiled_table=table,
    )
    assert all(
        group.get("prepared_direct_cache") for group in compiled["groups"]
    )
