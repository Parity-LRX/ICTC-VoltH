"""Numerical equivalence tests between fast paths and legacy paths.

Every fast path must produce bit-identical (or atol=1e-10) results to
the legacy path it replaces.
"""

import random

import torch

from ictc_volth.data.pyscf_no import generate_no_dataset
from ictc_volth.data.schema import (
    BlockPairsFlat,
    attach_block_targets,
    compile_block_pair_table,
    select_block_pairs,
)
from ictc_volth.data.periodic import (
    PeriodicBlockFourierAssembler,
    pair_key,
)
from ictc_volth.models.hamiltonian_blocks import (
    BatchedOperatorBundle,
    build_full_packed_target_cache,
    pack_block_targets,
    packed_target_to_prediction,
    packed_target_subset,
    packed_prediction_hamiltonian_loss,
    block_hamiltonian_loss,
)
from ictc_volth.models.mpnn_hamiltonian import (
    HamiltonianMPNN,
    _build_edge_lookup_cached,
    target_blocks_from_sample,
)


def _make_model_and_sample(block_cutoff=None, pair_mp_layers=0):
    samples = generate_no_dataset(2)
    for s in samples:
        attach_block_targets(s, target_keys=["hcore"], block_cutoff=block_cutoff)
    model = HamiltonianMPNN(
        hidden_dim=16,
        num_layers=1,
        radial_basis=4,
        block_cutoff=block_cutoff,
        pair_mp_layers=pair_mp_layers,
    )
    return model, samples


def test_edge_lookup_cache_reuses_detached_views_of_same_topology():
    sample = {}
    src = torch.tensor([0, 1, 1], dtype=torch.long)
    dst = torch.tensor([0, 0, 1], dtype=torch.long)
    shifts = torch.tensor(
        [[0, 0, 0], [1, 0, 0], [0, 0, 0]], dtype=torch.long
    )

    first = _build_edge_lookup_cached(sample, src, dst, shifts)
    second = _build_edge_lookup_cached(
        sample, src.detach(), dst.detach(), shifts.detach()
    )

    assert second is first
    assert len(sample["_edge_lookup_cache"]) == 1


# ──────────────────────────────────────────────────────────────────────
# 1. packed_target_subset vs full pack_block_targets on subset
# ──────────────────────────────────────────────────────────────────────


def test_packed_target_subset_matches_fresh_pack():
    """packed_target_subset(cache, indices) must equal
    pack_block_targets(sampled_pairs, sampled_targets), preserve sampled
    indices, keep complex dtype, and never mutate the underlying cache."""
    model, samples = _make_model_and_sample(block_cutoff=0.1)
    sample = samples[0]
    all_pairs = select_block_pairs(sample, block_cutoff=0.1)
    all_targets = target_blocks_from_sample(sample, "hcore", all_pairs, strict=True)
    full_cache = build_full_packed_target_cache(all_pairs, all_targets)

    cache_lookup_size_before = len(full_cache.global_to_group_local)
    full_n_blocks_before = full_cache.full_packed.n_blocks
    full_n_elements_before = full_cache.full_packed.n_elements
    full_groups_before = len(full_cache.full_packed.groups)

    rng = random.Random(42)
    n = max(1, len(all_pairs) // 3)
    sampled_indices = sorted(rng.sample(range(len(all_pairs)), n))

    fast = packed_target_subset(full_cache, sampled_indices)
    legacy = pack_block_targets(
        [all_pairs[i] for i in sampled_indices],
        [all_targets[i] for i in sampled_indices],
    )

    assert fast.n_blocks == legacy.n_blocks
    assert fast.n_elements == legacy.n_elements
    assert len(fast.groups) == len(legacy.groups)

    for fg, lg in zip(fast.groups, legacy.groups):
        assert fg.shape == lg.shape
        assert tuple(fg.indices) == tuple(lg.indices)
        assert fg.target.dtype.is_complex, (
            f"target lost complex dtype: got {fg.target.dtype}"
        )
        assert torch.allclose(fg.target, lg.target, atol=1e-12)
        if fg.baseline is not None:
            assert fg.baseline.dtype.is_complex
            assert torch.allclose(fg.baseline, lg.baseline, atol=1e-12)

    # Repeated random subsetting must not mutate or grow the underlying cache.
    for seed in range(5):
        rng2 = random.Random(seed)
        idx2 = sorted(rng2.sample(range(len(all_pairs)), max(1, len(all_pairs) // 4)))
        _ = packed_target_subset(full_cache, idx2)
    assert len(full_cache.global_to_group_local) == cache_lookup_size_before
    assert full_cache.full_packed.n_blocks == full_n_blocks_before
    assert full_cache.full_packed.n_elements == full_n_elements_before
    assert len(full_cache.full_packed.groups) == full_groups_before


def test_flat_periodic_assembler_plan_matches_legacy_pair_iteration():
    pairs = [
        {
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
            "cell_shift": [0, 0, 0],
        },
        {
            "row_block": 0,
            "col_block": 1,
            "row_atom": 0,
            "col_atom": 1,
            "row_indices": [0, 1],
            "col_indices": [2, 3, 4, 5],
            "row_l": 0,
            "col_l": 1,
            "parity": -1,
            "distance": 2.0,
            "is_diagonal": False,
            "cell_shift": [1, -1, 0],
        },
        {
            "row_block": 1,
            "col_block": 1,
            "row_atom": 1,
            "col_atom": 1,
            "row_indices": [2, 3, 4, 5],
            "col_indices": [2, 3, 4, 5],
            "row_l": 1,
            "col_l": 1,
            "parity": 1,
            "distance": 0.0,
            "is_diagonal": False,
            "cell_shift": [0, 1, 0],
        },
    ]
    blocks = [
        torch.arange(
            len(pair["row_indices"]) * len(pair["col_indices"]),
            dtype=torch.float64,
        ).reshape(len(pair["row_indices"]), len(pair["col_indices"]))
        + 0.25j
        for pair in pairs
    ]
    packed = packed_target_to_prediction(pack_block_targets(pairs, blocks))
    legacy = PeriodicBlockFourierAssembler(6, pairs)
    flat = PeriodicBlockFourierAssembler(
        6,
        BlockPairsFlat.from_dict_list(pairs, periodic=True),
    )
    kpoints = torch.tensor(
        [[0.0, 0.0, 0.0], [0.25, 0.5, 0.0]], dtype=torch.float64
    )
    expected = legacy.assemble_packed(
        packed, kpoints, dtype=torch.complex128, phase_sign=1
    )
    actual = flat.assemble_packed(
        packed, kpoints, dtype=torch.complex128, phase_sign=1
    )
    torch.testing.assert_close(actual, expected, atol=0.0, rtol=0.0)
    assert torch.equal(flat.flat_matrix_indices, legacy.flat_matrix_indices)
    assert torch.equal(flat.entry_cell_shifts, legacy.entry_cell_shifts)
    assert flat.block_numels == legacy.block_numels


# ──────────────────────────────────────────────────────────────────────
# 2. block_pair_indices prediction vs block_pairs prediction
# ──────────────────────────────────────────────────────────────────────


def test_block_pair_indices_prediction_matches_block_pairs():
    """predict_packed with block_pair_indices+compiled_table must match
    predict_packed with explicit block_pairs list."""
    model, samples = _make_model_and_sample(block_cutoff=None)
    sample = samples[0]
    all_pairs = select_block_pairs(sample, block_cutoff=None)
    table = compile_block_pair_table(sample, block_cutoff=None)

    rng = random.Random(7)
    n = max(1, len(all_pairs) // 2)
    sampled_indices = sorted(rng.sample(range(len(all_pairs)), n))
    sampled_pairs = [all_pairs[i] for i in sampled_indices]

    with torch.no_grad():
        pred_by_pairs = model.predict_packed_block_values_sample(
            sample,
            target_kind="hcore",
            baseline_kind="none",
            shift_mode="none",
            block_pairs=sampled_pairs,
        )
        pred_by_indices = model.predict_packed_block_values_sample(
            sample,
            target_kind="hcore",
            baseline_kind="none",
            shift_mode="none",
            block_pair_indices=sampled_indices,
            compiled_table=table,
        )

    assert pred_by_pairs.n_blocks == pred_by_indices.n_blocks

    pairs_by_idx = {}
    for group in pred_by_pairs.groups:
        for local_idx, block_idx in enumerate(group.indices):
            pairs_by_idx[int(block_idx)] = group.values[local_idx]

    indices_by_idx = {}
    for group in pred_by_indices.groups:
        for local_idx, block_idx in enumerate(group.indices):
            indices_by_idx[int(block_idx)] = group.values[local_idx]

    assert set(pairs_by_idx) == set(indices_by_idx)
    for idx in pairs_by_idx:
        assert torch.allclose(pairs_by_idx[idx], indices_by_idx[idx], atol=1e-10), (
            f"Block {idx} mismatch: max diff = {(pairs_by_idx[idx] - indices_by_idx[idx]).abs().max()}"
        )


# ──────────────────────────────────────────────────────────────────────
# 3. _compiled_pair_batch vs legacy _pair_batch_context
# ──────────────────────────────────────────────────────────────────────


def test_compiled_pair_batch_group_shapes_match_legacy():
    """Sampled subset taken via the table fast path must produce identical
    group structure (key, pair_metas, row/col block indices, atom_r/c, shifts)
    to the legacy path that resolves the sampled pair list explicitly."""
    model, samples = _make_model_and_sample(block_cutoff=None)
    sample = samples[0]
    all_pairs = select_block_pairs(sample, block_cutoff=None)
    table = compile_block_pair_table(sample, block_cutoff=None)

    rng = random.Random(13)
    n = max(1, len(all_pairs) // 3)
    sampled_indices = sorted(rng.sample(range(len(all_pairs)), n))
    sampled_pairs = [all_pairs[i] for i in sampled_indices]

    fast = model._compiled_pair_batch(
        sample, sampled_pairs, block_pair_indices=sampled_indices, compiled_table=table,
    )
    legacy = model._compiled_pair_batch(sample, sampled_pairs)

    def _summarize(groups):
        out = {}
        for g in groups:
            key = g["group_key"]
            entries = sorted(
                zip(
                    (pair_key(pm) for pm in g["pair_metas"]),
                    g["row_block_indices"],
                    g["col_block_indices"],
                    g["atom_r"],
                    g["atom_c"],
                    (tuple(s) for s in g["pair_shifts"]),
                ),
                key=lambda item: item[0],
            )
            out[key] = {
                "n_pairs": len(g["pair_metas"]),
                "entries": tuple(entries),
            }
        return out

    assert _summarize(fast["groups"]) == _summarize(legacy["groups"])
    assert set(fast["pair_meta_by_key"].keys()) == set(legacy["pair_meta_by_key"].keys())


# ──────────────────────────────────────────────────────────────────────
# 4. ShellPairLatentMP table path vs legacy forward
# ──────────────────────────────────────────────────────────────────────


def test_shell_pair_mp_table_path_matches_legacy():
    """With pair_mp_layers=1, table-based forward must produce same
    block predictions as dict-based forward."""
    model, samples = _make_model_and_sample(block_cutoff=None, pair_mp_layers=1)
    sample = samples[0]
    all_pairs = select_block_pairs(sample, block_cutoff=None)
    table = compile_block_pair_table(sample, block_cutoff=None)

    with torch.no_grad():
        pred_legacy = model.predict_packed_block_values_sample(
            sample,
            target_kind="hcore",
            baseline_kind="none",
            shift_mode="none",
            block_pairs=all_pairs,
        )
        pred_table = model.predict_packed_block_values_sample(
            sample,
            target_kind="hcore",
            baseline_kind="none",
            shift_mode="none",
            block_pair_indices=list(range(len(all_pairs))),
            compiled_table=table,
        )

    assert pred_legacy.n_blocks == pred_table.n_blocks

    legacy_by_idx = {}
    for group in pred_legacy.groups:
        for local_idx, block_idx in enumerate(group.indices):
            legacy_by_idx[int(block_idx)] = group.values[local_idx]

    table_by_idx = {}
    for group in pred_table.groups:
        for local_idx, block_idx in enumerate(group.indices):
            table_by_idx[int(block_idx)] = group.values[local_idx]

    assert set(legacy_by_idx) == set(table_by_idx)
    for idx in legacy_by_idx:
        assert torch.allclose(legacy_by_idx[idx], table_by_idx[idx], atol=1e-10), (
            f"Block {idx} mismatch: max diff = {(legacy_by_idx[idx] - table_by_idx[idx]).abs().max()}"
        )


def test_batched_operator_bundle_hermitian_sync_matches_legacy():
    """Bundle hermitization must match dict semantics for self, same-group
    reverse pairs, and cross-group rectangular reverse pairs."""
    torch.manual_seed(123)
    keys_g0 = (
        (0, 0, (0, 0, 0)),  # square self pair
        (0, 1, (0, 0, 0)),  # same-group reverse pair A
        (1, 0, (0, 0, 0)),  # same-group reverse pair B
    )
    t0 = torch.randn(3, 2, 2, dtype=torch.complex128, requires_grad=True)
    keys_g1 = ((2, 3, (1, 0, 0)),)  # cross-group rectangular pair A
    t1 = torch.randn(1, 2, 3, dtype=torch.complex128, requires_grad=True)
    keys_g2 = ((3, 2, (-1, 0, 0)),)  # cross-group rectangular pair B
    t2 = torch.randn(1, 3, 2, dtype=torch.complex128, requires_grad=True)

    pair_key_to_pos = {
        **{key: (0, idx) for idx, key in enumerate(keys_g0)},
        keys_g1[0]: (1, 0),
        keys_g2[0]: (2, 0),
    }
    bundle = BatchedOperatorBundle(
        groups=[
            ((0, 0, True), t0, keys_g0),
            ((0, 1, False), t1, keys_g1),
            ((1, 0, False), t2, keys_g2),
        ],
        pair_key_to_pos=pair_key_to_pos,
        pair_meta_by_key={},
    )
    # Pass through a dummy model instance since the method is now an instance
    # method (caches index tensors on the sample dict to avoid host-to-device
    # memcpy inside CUDA Graph capture regions). Equivalence still holds.
    dummy_model = HamiltonianMPNN(
        hidden_dim=4, num_layers=1, radial_basis=2, block_cutoff=None,
    )
    synced_bundle = dummy_model._sync_operator_hermitian_bundle(bundle)

    legacy_ops = {
        key: tensor[idx]
        for _group_key, tensor, keys in bundle.groups
        for idx, key in enumerate(keys)
    }
    synced_legacy = HamiltonianMPNN._sync_operator_hermitian(legacy_ops)

    for key in pair_key_to_pos:
        assert torch.allclose(synced_bundle.get(key), synced_legacy[key], atol=1e-12)

    bundle_loss = sum((synced_bundle.get(key).real.square().sum() for key in pair_key_to_pos))
    legacy_loss = sum((synced_legacy[key].real.square().sum() for key in pair_key_to_pos))
    assert torch.allclose(bundle_loss, legacy_loss, atol=1e-12)
    bundle_loss.backward(retain_graph=True)
    assert t0.grad is not None and t1.grad is not None and t2.grad is not None


def test_reference_direct_flat_cg_contraction_matches_legacy_outputs_and_gradients():
    """The one-GEMM Reference contraction must preserve the generic CG head."""

    torch.manual_seed(20260902)
    sample = generate_no_dataset(1)[0]
    attach_block_targets(sample, target_keys=["hcore"], block_cutoff=7.2)
    model = HamiltonianMPNN(
        hidden_dim=8,
        head_hidden_dim=8,
        num_layers=3,
        radial_basis=128,
        radial_basis_type="gaussian",
        cutoff=7.2,
        block_cutoff=7.2,
        max_l=2,
        max_coupling_l="exact",
        equiv_channels=8,
        pair_mp_layers=0,
        head_mode="direct",
        head_style="cg-only",
        head_shell_index_mode="within-l",
        head_shell_max_multiplicity=3,
        operator_mp_layers=0,
        backbone_type="ictd-fusion",
        ictd_fusion_lmax=5,
        backbone_max_l=4,
        ictd_fusion_channels=8,
        ictd_fusion_num_interaction=3,
        ictd_fusion_contraction_order=2,
        ictd_fusion_node_update_style="deeph-residual",
        ictd_fusion_angular_basis_type="harmonic",
        ictd_fusion_deeph_reference_layout=True,
        ictd_fusion_reference_direct_head=True,
        ictd_fusion_final_edge_multiplicities=[50, 106, 104, 64, 24, 8],
        use_opposite_parity=True,
        head_onsite_source="edge_equiv_self_loop",
        species_list=[7, 8],
        max_atomic_number=8,
    )
    pairs = select_block_pairs(sample, block_cutoff=7.2)
    table = compile_block_pair_table(sample, block_cutoff=7.2)
    indices = tuple(range(len(pairs)))

    def evaluate(enabled):
        model._reference_direct_flat_contraction_enabled = enabled
        model.zero_grad(set_to_none=True)
        prediction = model.predict_packed_block_values_sample(
            sample,
            target_kind="hcore",
            baseline_kind="none",
            shift_mode="none",
            block_pairs=tuple(pairs),
            block_pair_indices=indices,
            compiled_table=table,
        )
        values = {
            int(block_idx): group.values[local_idx].detach().clone()
            for group in prediction.groups
            for local_idx, block_idx in enumerate(group.indices)
        }
        loss = sum(
            group.values.abs().square().mean()
            for group in prediction.groups
        )
        loss.backward()
        gradients = {
            name: parameter.grad.detach().clone()
            for name, parameter in model.named_parameters()
            if parameter.grad is not None
        }
        return loss.detach(), values, gradients

    flat_loss, flat_values, flat_gradients = evaluate(True)
    legacy_loss, legacy_values, legacy_gradients = evaluate(False)

    torch.testing.assert_close(flat_loss, legacy_loss, atol=2.0e-6, rtol=2.0e-6)
    assert flat_values.keys() == legacy_values.keys()
    for key in flat_values:
        torch.testing.assert_close(
            flat_values[key], legacy_values[key], atol=2.0e-5, rtol=2.0e-5
        )
    assert flat_gradients.keys() == legacy_gradients.keys()
    for name in flat_gradients:
        torch.testing.assert_close(
            flat_gradients[name],
            legacy_gradients[name],
            atol=3.0e-5,
            rtol=3.0e-5,
            msg=lambda message, name=name: f"{name}: {message}",
        )

# ──────────────────────────────────────────────────────────────────────
# 5. Loss equivalence: packed prediction loss vs list block loss
# ──────────────────────────────────────────────────────────────────────


def test_packed_prediction_loss_matches_list_block_loss():
    """packed_prediction_hamiltonian_loss must match block_hamiltonian_loss
    for the same predictions and targets."""
    model, samples = _make_model_and_sample(block_cutoff=0.1)
    sample = samples[0]
    all_pairs = select_block_pairs(sample, block_cutoff=0.1)

    blocks = model.predict_block_values_sample(
        sample, target_kind="hcore", baseline_kind="none", shift_mode="none",
    )
    targets = target_blocks_from_sample(sample, "hcore", [p for p, _b in blocks], strict=True)
    list_loss = block_hamiltonian_loss(blocks, targets, normalization="none")

    packed_pred = model.predict_packed_block_values_sample(
        sample, target_kind="hcore", baseline_kind="none", shift_mode="none",
    )
    packed_target = pack_block_targets([p for p, _b in blocks], targets)
    packed_loss = packed_prediction_hamiltonian_loss(
        packed_pred, packed_target, normalization="none", complex_loss="packed",
    )

    assert torch.allclose(list_loss, packed_loss, atol=1e-7), (
        f"Loss mismatch: list={list_loss.item():.10e} packed={packed_loss.item():.10e}"
    )


# ──────────────────────────────────────────────────────────────────────
# 6. Backward grad equivalence
# ──────────────────────────────────────────────────────────────────────


def test_backward_grad_equivalence_packed_vs_list():
    """Gradients from packed loss must match gradients from list loss."""
    model_a, samples = _make_model_and_sample(block_cutoff=0.1)
    sample = samples[0]

    model_b = HamiltonianMPNN(
        hidden_dim=16, num_layers=1, radial_basis=4, block_cutoff=0.1,
        pair_mp_layers=0,
    )
    model_b.load_state_dict(model_a.state_dict())

    blocks_a = model_a.predict_block_values_sample(
        sample, target_kind="hcore", baseline_kind="none", shift_mode="none",
    )
    targets_a = target_blocks_from_sample(sample, "hcore", [p for p, _b in blocks_a], strict=True)
    loss_a = block_hamiltonian_loss(blocks_a, targets_a, normalization="none")
    loss_a.backward()

    packed_pred = model_b.predict_packed_block_values_sample(
        sample, target_kind="hcore", baseline_kind="none", shift_mode="none",
    )
    packed_target = pack_block_targets(
        [p for p, _b in blocks_a], targets_a,
    )
    loss_b = packed_prediction_hamiltonian_loss(
        packed_pred, packed_target, normalization="none", complex_loss="packed",
    )
    loss_b.backward()

    for (name_a, pa), (name_b, pb) in zip(
        model_a.named_parameters(), model_b.named_parameters()
    ):
        assert name_a == name_b
        if pa.grad is None:
            assert pb.grad is None, f"{name_a}: list has no grad but packed does"
            continue
        assert pb.grad is not None, f"{name_a}: list has grad but packed doesn't"
        assert torch.allclose(pa.grad, pb.grad, atol=1e-7), (
            f"{name_a}: grad max diff = {(pa.grad - pb.grad).abs().max()}"
        )


# ──────────────────────────────────────────────────────────────────────
# 7. Backward grad equivalence: legacy block_pairs vs fast block_pair_indices+table
# ──────────────────────────────────────────────────────────────────────


def test_backward_grad_equivalence_legacy_vs_fast_path():
    """Gradients from a sampled subset must match between the legacy
    explicit block_pairs path and the block_pair_indices+compiled_table
    fast path."""
    model_legacy, samples = _make_model_and_sample(block_cutoff=None)
    sample = samples[0]
    all_pairs = select_block_pairs(sample, block_cutoff=None)
    table = compile_block_pair_table(sample, block_cutoff=None)

    rng = random.Random(11)
    n = max(1, len(all_pairs) // 2)
    sampled_indices = sorted(rng.sample(range(len(all_pairs)), n))
    sampled_pairs = [all_pairs[i] for i in sampled_indices]

    model_fast = HamiltonianMPNN(
        hidden_dim=16, num_layers=1, radial_basis=4, block_cutoff=None,
        pair_mp_layers=0,
    )
    model_fast.load_state_dict(model_legacy.state_dict())

    targets = target_blocks_from_sample(sample, "hcore", sampled_pairs, strict=True)
    packed_target = pack_block_targets(sampled_pairs, targets)

    pred_legacy = model_legacy.predict_packed_block_values_sample(
        sample, target_kind="hcore", baseline_kind="none", shift_mode="none",
        block_pairs=sampled_pairs,
    )
    loss_legacy = packed_prediction_hamiltonian_loss(
        pred_legacy, packed_target, normalization="none", complex_loss="packed",
    )
    loss_legacy.backward()

    pred_fast = model_fast.predict_packed_block_values_sample(
        sample, target_kind="hcore", baseline_kind="none", shift_mode="none",
        block_pair_indices=sampled_indices, compiled_table=table,
    )
    loss_fast = packed_prediction_hamiltonian_loss(
        pred_fast, packed_target, normalization="none", complex_loss="packed",
    )
    loss_fast.backward()

    assert torch.allclose(loss_legacy, loss_fast, atol=1e-7), (
        f"Loss mismatch: legacy={loss_legacy.item():.10e} fast={loss_fast.item():.10e}"
    )

    for (name_a, pa), (name_b, pb) in zip(
        model_legacy.named_parameters(), model_fast.named_parameters()
    ):
        assert name_a == name_b
        if pa.grad is None:
            assert pb.grad is None, f"{name_a}: legacy has no grad but fast does"
            continue
        assert pb.grad is not None, f"{name_a}: legacy has grad but fast doesn't"
        assert torch.allclose(pa.grad, pb.grad, atol=1e-7), (
            f"{name_a}: grad max diff = {(pa.grad - pb.grad).abs().max()}"
        )
