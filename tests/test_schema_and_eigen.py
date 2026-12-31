import torch
import pytest

from ictc_volth.data.pyscf_no import generate_no_dataset
from ictc_volth.data.schema import (
    BlockPairsFlat,
    attach_block_targets,
    select_block_pairs,
)
from ictc_volth.models.hamiltonian_blocks import (
    pack_block_targets,
    packed_block_hamiltonian_loss,
)
from ictc_volth.models.mpnn_hamiltonian import (
    HamiltonianMPNN,
    assemble_hermitian_blocks,
    block_hamiltonian_loss,
    cached_block_coupled_transform,
    hamiltonian_loss,
    overlap_blocks_from_sample,
    target_blocks_from_sample,
    target_from_sample,
    warm_coupled_transform_cache,
)


def test_flat_canonical_pairs_align_overlap_without_legacy_dict_list():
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
        "cell_shift": [0, 0, 0],
        "displacement": torch.zeros(3, dtype=torch.float64),
    }
    overlap = torch.tensor(
        [[1.0, 0.1j], [-0.1j, 1.2]], dtype=torch.complex128
    )
    sample = {
        "block_pairs_flat": BlockPairsFlat.from_dict_list(
            [pair], periodic=True
        ),
        "overlap_blocks": [overlap],
    }
    selected = select_block_pairs(sample, block_cutoff=None)
    aligned = overlap_blocks_from_sample(
        sample, selected, strict=True
    )
    assert len(aligned) == 1
    torch.testing.assert_close(aligned[0], overlap)


def test_block_assembly_fills_conjugate_transpose():
    pair = {
        "row_indices": [0, 1],
        "col_indices": [2],
        "is_diagonal": False,
    }
    block = torch.tensor([[1.0 + 2.0j], [3.0 - 1.0j]], dtype=torch.complex128)
    h = assemble_hermitian_blocks(3, [(pair, block)], device=torch.device("cpu"), dtype=torch.complex128)
    assert torch.allclose(h[torch.tensor([0, 1])[:, None], torch.tensor([2])[None, :]], block)
    assert torch.allclose(h, h.conj().T)


def test_residual_rms_hamiltonian_loss_is_finite():
    sample = generate_no_dataset(1)[0]
    target = target_from_sample(sample, "fock").unsqueeze(0)
    baseline = target_from_sample(sample, "hcore").unsqueeze(0)
    pred = baseline.clone().requires_grad_(True)
    loss = hamiltonian_loss(pred, target, normalization="residual-rms", baseline=baseline)
    assert torch.isfinite(loss)
    loss.backward()
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()


def test_residual_rms_requires_an_explicit_baseline():
    pred = torch.zeros(1, 2, 2, dtype=torch.complex64)
    target = torch.ones_like(pred)
    with pytest.raises(ValueError, match="requires a baseline"):
        hamiltonian_loss(pred, target, normalization="residual-rms")

    pair = {"row_indices": [0, 1], "col_indices": [0, 1]}
    block_values = [(pair, pred[0])]
    with pytest.raises(ValueError, match="requires a baseline"):
        block_hamiltonian_loss(
            block_values,
            target[0],
            normalization="residual-rms",
        )
    with pytest.raises(ValueError, match="requires a baseline"):
        packed_block_hamiltonian_loss(
            block_values,
            pack_block_targets([pair], [target[0]]),
            normalization="residual-rms",
        )


def test_hamiltonian_loss_supports_block_mask():
    target = torch.zeros(1, 4, 4, dtype=torch.complex128)
    pred = torch.ones(1, 4, 4, dtype=torch.complex128, requires_grad=True)
    mask = torch.zeros(1, 4, 4, dtype=torch.bool)
    mask[:, :2, :2] = True
    loss = hamiltonian_loss(pred, target, mask=mask)
    assert torch.isclose(loss, torch.tensor(1.0, dtype=loss.dtype))
    loss.backward()
    assert pred.grad is not None
    assert float(pred.grad[:, 2:, 2:].abs().max()) == 0.0


def test_block_hamiltonian_loss_matches_dense_masked_loss():
    sample = generate_no_dataset(1)[0]
    model = HamiltonianMPNN(hidden_dim=16, num_layers=1, radial_basis=4, block_cutoff=0.1)
    dense = model(sample, target_kind="hcore", baseline_kind="none", shift_mode="none")
    blocks = model.predict_block_values_sample(sample, target_kind="hcore", baseline_kind="none", shift_mode="none")
    target = target_from_sample(sample, "hcore")
    block_loss = block_hamiltonian_loss(blocks, target, normalization="none")
    mask = torch.zeros_like(dense, dtype=torch.bool)
    for pair, _block in blocks:
        rows = torch.tensor(pair["row_indices"], dtype=torch.long)
        cols = torch.tensor(pair["col_indices"], dtype=torch.long)
        mask[rows[:, None], cols[None, :]] = True
    dense_loss = hamiltonian_loss(dense, target.to(dtype=dense.dtype), mask=mask)
    assert torch.allclose(block_loss, dense_loss, atol=1e-6)


def test_packed_prediction_matches_block_values():
    sample = generate_no_dataset(1)[0]
    model = HamiltonianMPNN(hidden_dim=16, num_layers=1, radial_basis=4, block_cutoff=0.1)
    packed = model.predict_packed_block_values_sample(sample, target_kind="hcore", baseline_kind="none", shift_mode="none")
    blocks = model.predict_block_values_sample(sample, target_kind="hcore", baseline_kind="none", shift_mode="none")
    assert packed.n_blocks == len(blocks)
    packed_by_idx = {}
    for group in packed.groups:
        assert group.values.shape[0] == len(group.indices)
        for local_idx, block_idx in enumerate(group.indices):
            packed_by_idx[int(block_idx)] = group.values[local_idx]
    assert set(packed_by_idx) == set(range(len(blocks)))
    for block_idx, (_pair, block) in enumerate(blocks):
        assert torch.allclose(packed_by_idx[block_idx], block)


def test_packed_prediction_supports_sampled_block_pairs():
    sample = generate_no_dataset(1)[0]
    all_pairs = select_block_pairs(sample, block_cutoff=None)
    sampled_pairs = all_pairs[: max(1, len(all_pairs) // 3)]
    model = HamiltonianMPNN(hidden_dim=16, num_layers=1, radial_basis=4, block_cutoff=None)
    packed = model.predict_packed_block_values_sample(
        sample,
        target_kind="hcore",
        baseline_kind="none",
        shift_mode="none",
        block_pairs=sampled_pairs,
    )
    blocks = model.predict_block_values_sample(
        sample,
        target_kind="hcore",
        baseline_kind="none",
        shift_mode="none",
        block_pairs=sampled_pairs,
    )
    assert packed.n_blocks == len(sampled_pairs) == len(blocks)
    assert sum(len(group.indices) for group in packed.groups) == len(sampled_pairs)


def test_block_hamiltonian_loss_accepts_sparse_target_and_baseline_lists():
    sample = generate_no_dataset(1)[0]
    attach_block_targets(sample, target_keys=["hcore", "fock"], block_cutoff=0.1, drop_dense=True)
    model = HamiltonianMPNN(hidden_dim=16, num_layers=1, radial_basis=4, block_cutoff=0.1)
    blocks = model.predict_block_values_sample(sample, target_kind="fock", baseline_kind="auto", shift_mode="learned")
    pairs = [pair for pair, _block in blocks]
    target_blocks = target_blocks_from_sample(sample, "fock", pairs)
    baseline_blocks = target_blocks_from_sample(sample, "hcore", pairs)
    loss = block_hamiltonian_loss(
        blocks,
        target_blocks,
        normalization="residual-rms",
        baseline=baseline_blocks,
    )
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert grads
    assert all(torch.isfinite(g).all() for g in grads)


def test_packed_block_hamiltonian_loss_matches_list_loss_for_complex_blocks():
    pairs = [
        {"row_indices": [0, 1], "col_indices": [0, 1]},
        {"row_indices": [2], "col_indices": [2]},
        {"row_indices": [3, 4], "col_indices": [5]},
    ]
    pred_blocks = [
        (
            pairs[0],
            torch.tensor(
                [[1.0 + 0.2j, 0.1 - 0.3j], [0.4 + 0.5j, -0.2 + 0.7j]],
                dtype=torch.complex64,
                requires_grad=True,
            ),
        ),
        (pairs[1], torch.tensor([[0.3 - 0.1j]], dtype=torch.complex64, requires_grad=True)),
        (
            pairs[2],
            torch.tensor([[0.8 + 0.4j], [0.2 - 0.6j]], dtype=torch.complex64, requires_grad=True),
        ),
    ]
    target_blocks = [
        torch.tensor([[0.9 + 0.1j, 0.0 - 0.2j], [0.3 + 0.6j, -0.1 + 0.4j]], dtype=torch.complex128),
        torch.tensor([[0.1 - 0.2j]], dtype=torch.complex128),
        torch.tensor([[0.5 + 0.2j], [0.1 - 0.4j]], dtype=torch.complex128),
    ]
    list_loss = block_hamiltonian_loss(pred_blocks, target_blocks, normalization="target-rms")
    packed_loss = packed_block_hamiltonian_loss(
        pred_blocks,
        pack_block_targets(pairs, target_blocks),
        normalization="target-rms",
        complex_loss="packed",
    )
    assert torch.allclose(packed_loss, list_loss, atol=1.0e-7)
    packed_loss.backward()
    assert pred_blocks[0][1].grad is not None


def test_coupled_transform_cache_reuses_device_dtype_tensor():
    sample = generate_no_dataset(1)[0]
    block = sample["basis_blocks"][0]
    first = cached_block_coupled_transform(sample, block, device="cpu", dtype=torch.complex64)
    second = cached_block_coupled_transform(sample, block, device="cpu", dtype=torch.complex64)
    assert first is second
    assert first.dtype == torch.complex64
    warm_coupled_transform_cache(sample, device="cpu", dtype=torch.complex64)
    assert sample["_coupled_transform_cache"]


def test_target_blocks_align_by_pair_key_and_reverse_conjugate():
    stored_pair = {
        "row_block": 1,
        "col_block": 0,
        "row_indices": [1],
        "col_indices": [0],
        "cell_shift": [-1, 0, 0],
    }
    requested_pair = {
        "row_block": 0,
        "col_block": 1,
        "row_indices": [0],
        "col_indices": [1],
        "cell_shift": [1, 0, 0],
    }
    missing_pair = {
        "row_block": 0,
        "col_block": 0,
        "row_indices": [0, 1],
        "col_indices": [0],
        "cell_shift": [0, 0, 0],
    }
    block = torch.tensor([[1.0 + 2.0j]], dtype=torch.complex128)
    sample = {
        "block_pairs": [stored_pair],
        "target_blocks": {"hamiltonian": [block]},
    }

    aligned = target_blocks_from_sample(sample, "hamiltonian", [requested_pair])
    assert torch.allclose(aligned[0], block.conj().T)

    aligned_with_zero = target_blocks_from_sample(
        sample,
        "hamiltonian",
        [requested_pair, missing_pair],
    )
    assert torch.allclose(aligned_with_zero[0], block.conj().T)
    assert aligned_with_zero[1].shape == (2, 1)
    assert torch.count_nonzero(aligned_with_zero[1]) == 0


def test_block_cutoff_selects_diagonal_and_local_pairs():
    sample = generate_no_dataset(1)[0]
    all_pairs = select_block_pairs(sample)
    diag_pairs = select_block_pairs(sample, block_cutoff=0.1)
    assert 0 < len(diag_pairs) < len(all_pairs)
    assert all(pair["row_atom"] == pair["col_atom"] for pair in diag_pairs)
