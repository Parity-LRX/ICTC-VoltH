import torch
import pytest
from ictc_volth.data.periodic import (
    PeriodicBlockFourierAssembler,
    assemble_k_matrix,
    periodic_displacement,
)
from ictc_volth.data.schema import build_block_pairs
from ictc_volth.models.mpnn_hamiltonian import HamiltonianMPNN
from ictc_volth.models.hamiltonian_blocks import (
    PackedBlockPrediction,
    PackedBlockPredictionGroup,
)


def _s_block(atom=0, idx=0):
    return {
        "atom_index": atom,
        "element": "H",
        "shell": "1s",
        "n": 1,
        "l": 0,
        "parity": 1,
        "ao_order": "abacus_m_0_pos_neg",
        "ao_indices": [idx],
        "spin_orbital_indices": [idx, idx + 2],
    }


def test_periodic_displacement_uses_row_major_cell_shift():
    pos = torch.tensor([[0.0, 0.0, 0.0], [0.2, 0.3, 0.4]], dtype=torch.float64)
    cell = torch.tensor([[2.0, 0.1, 0.0], [0.0, 3.0, 0.2], [0.0, 0.0, 4.0]], dtype=torch.float64)
    vec = periodic_displacement(pos, 0, 1, cell=cell, cell_shift=[1, -1, 0])
    expected = pos[1] - pos[0] + torch.tensor([1.0, -1.0, 0.0], dtype=torch.float64) @ cell
    assert torch.allclose(vec, expected)


def test_periodic_block_cutoff_keeps_distinct_images():
    blocks = [_s_block(atom=0, idx=0), _s_block(atom=1, idx=1)]
    pos = torch.tensor([[0.0, 0.0, 0.0], [2.9, 0.0, 0.0]], dtype=torch.float64)
    cell = torch.eye(3, dtype=torch.float64) * 3.0
    pairs = build_block_pairs(
        blocks,
        pos=pos,
        cell=cell,
        periodic=True,
        cell_shifts=[[0, 0, 0], [-1, 0, 0]],
        block_cutoff=0.2,
    )
    offsite = [p for p in pairs if p["row_block"] != p["col_block"]]
    assert len(offsite) == 1
    assert offsite[0]["cell_shift"] == [-1, 0, 0]
    assert abs(offsite[0]["distance"] - 0.1) < 1e-12


def test_fourier_assembly_from_real_space_blocks():
    pair0 = {"row_indices": [0], "col_indices": [0], "cell_shift": [0, 0, 0]}
    pairp = {"row_indices": [0], "col_indices": [0], "cell_shift": [1, 0, 0]}
    pairm = {"row_indices": [0], "col_indices": [0], "cell_shift": [-1, 0, 0]}
    blocks = [
        (pair0, torch.tensor([[2.0]], dtype=torch.complex128)),
        (pairp, torch.tensor([[1.0]], dtype=torch.complex128)),
        (pairm, torch.tensor([[1.0]], dtype=torch.complex128)),
    ]
    gamma = assemble_k_matrix(1, blocks, [0.0, 0.0, 0.0])
    zone_edge = assemble_k_matrix(1, blocks, [0.5, 0.0, 0.0])
    assert torch.allclose(gamma, torch.tensor([[4.0]], dtype=torch.complex128))
    assert torch.allclose(zone_edge, torch.tensor([[0.0]], dtype=torch.complex128), atol=1e-12)


def test_fourier_assembly_accepts_iterables():
    pair = {"row_indices": [0], "col_indices": [0], "cell_shift": [0, 0, 0]}
    blocks = [(pair, torch.tensor([[2.0]], dtype=torch.complex128))]
    gamma = assemble_k_matrix(1, iter(blocks), [0.0, 0.0, 0.0])
    assert torch.allclose(gamma, torch.tensor([[2.0]], dtype=torch.complex128))


def test_vectorized_fourier_plan_matches_legacy_and_preserves_gradients():
    pairs = [
        {
            "row_indices": [0, 1],
            "col_indices": [0, 2],
            "cell_shift": [0, 0, 0],
        },
        {
            "row_indices": [1],
            "col_indices": [0, 2],
            "cell_shift": [1, -1, 0],
        },
        {
            "row_indices": [0, 2],
            "col_indices": [1],
            "cell_shift": [-1, 1, 0],
        },
    ]
    blocks = [
        torch.tensor(
            [[1.0 + 0.2j, -0.3j], [0.4, 0.7 - 0.1j]],
            dtype=torch.complex128,
            requires_grad=True,
        ),
        torch.tensor(
            [[0.2 + 0.1j, -0.5]],
            dtype=torch.complex128,
            requires_grad=True,
        ),
        torch.tensor(
            [[0.3 - 0.4j], [0.8]],
            dtype=torch.complex128,
            requires_grad=True,
        ),
    ]
    kpoints = torch.tensor(
        [[0.0, 0.0, 0.0], [0.25, 0.5, 0.0], [0.5, 0.0, 0.0]],
        dtype=torch.float64,
    )
    expected = torch.stack(
        [
            assemble_k_matrix(3, list(zip(pairs, blocks)), kpoint)
            for kpoint in kpoints
        ]
    )
    plan = PeriodicBlockFourierAssembler(3, pairs, entry_chunk_size=3)
    actual = plan.assemble(
        blocks, kpoints, dtype=torch.complex128, phase_sign=-1
    )
    assert torch.allclose(actual, expected, atol=2.0e-12, rtol=2.0e-12)
    packed = PackedBlockPrediction(
        groups=[
            PackedBlockPredictionGroup(
                shape=(1, 2), indices=(1,), values=blocks[1].unsqueeze(0)
            ),
            PackedBlockPredictionGroup(
                shape=(2, 1), indices=(2,), values=blocks[2].unsqueeze(0)
            ),
            PackedBlockPredictionGroup(
                shape=(2, 2), indices=(0,), values=blocks[0].unsqueeze(0)
            ),
        ],
        n_blocks=3,
        n_elements=sum(block.numel() for block in blocks),
    )
    packed_actual = plan.assemble_packed(
        packed, kpoints, dtype=torch.complex128, phase_sign=-1
    )
    assert torch.allclose(
        packed_actual, expected, atol=2.0e-12, rtol=2.0e-12
    )
    assert plan.num_entries == sum(block.numel() for block in blocks)
    assert plan.plan_storage_bytes > 0
    actual.abs().square().sum().backward()
    assert all(block.grad is not None for block in blocks)
    assert all(bool(torch.isfinite(block.grad).all()) for block in blocks)


def test_periodic_model_predicts_block_values_with_cell_shift():
    sample = _periodic_two_atom_sample()
    model = HamiltonianMPNN(hidden_dim=16, num_layers=1, radial_basis=4, operator_mp_layers=0, block_cutoff=0.2)
    blocks = model.predict_block_values_sample(sample, target_kind="hamiltonian", baseline_kind="none", shift_mode="none")
    assert blocks
    assert any(pair.get("cell_shift") == [-1, 0, 0] for pair, _ in blocks)
    packed = model.predict_packed_block_values_sample(sample, target_kind="hamiltonian", baseline_kind="none", shift_mode="none")
    assert packed.n_blocks == len(blocks)
    packed_indices = {idx for group in packed.groups for idx in group.indices}
    assert packed_indices == set(range(len(blocks)))


def test_fusion_backbone_is_independent_of_sampled_output_blocks():
    sample = {
        "Z": torch.tensor([1, 1, 1], dtype=torch.long),
        "pos": torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=torch.float64),
        "basis_blocks": [_s_block(atom=0, idx=0), _s_block(atom=1, idx=1), _s_block(atom=2, idx=2)],
        "hamiltonian_shape": (6, 6),
        "charge": 0,
        "multiplicity": 1,
    }
    sample["block_pairs"] = build_block_pairs(sample["basis_blocks"], pos=sample["pos"], block_cutoff=3.0)
    sampled_pairs = [
        pair
        for pair in sample["block_pairs"]
        if int(pair["row_block"]) == 0 and int(pair["col_block"]) == 1
    ]
    assert len(sampled_pairs) == 1
    model = HamiltonianMPNN(
        hidden_dim=8,
        num_layers=1,
        radial_basis=4,
        max_coupling_l=1,
        backbone_type="ictd-fusion",
        ictd_fusion_num_interaction=2,
        ictd_fusion_contraction_order=1,
        pair_mp_layers=0,
        operator_mp_layers=0,
    )
    dtype = next(model.parameters()).dtype
    full = model._backbone_features(sample, torch.device("cpu"), dtype)
    subset = model._backbone_features(
        sample,
        torch.device("cpu"),
        dtype,
        block_pairs=sampled_pairs,
    )
    assert full["edge_attr"].shape[0] == 6
    assert subset["edge_attr"].shape[0] == 6
    assert torch.equal(subset["edge_src"], full["edge_src"])
    assert torch.equal(subset["edge_dst"], full["edge_dst"])
    assert torch.allclose(subset["edge_attr"], full["edge_attr"])
    assert subset["selected_block_pairs"] == sampled_pairs


def _periodic_two_atom_sample():
    sample = {
        "Z": torch.tensor([1, 1], dtype=torch.long),
        "pos": torch.tensor([[0.0, 0.0, 0.0], [2.9, 0.0, 0.0]], dtype=torch.float64),
        "cell": torch.eye(3, dtype=torch.float64) * 3.0,
        "pbc": torch.tensor([True, True, True]),
        "periodic": True,
        "cell_shifts": [[0, 0, 0], [-1, 0, 0]],
        "basis_blocks": [_s_block(atom=0, idx=0), _s_block(atom=1, idx=1)],
        "hamiltonian_shape": (4, 4),
        "charge": 0,
        "multiplicity": 1,
    }
    sample["block_pairs"] = build_block_pairs(
        sample["basis_blocks"],
        pos=sample["pos"],
        cell=sample["cell"],
        periodic=True,
        cell_shifts=sample["cell_shifts"],
        block_cutoff=0.2,
    )
    return sample


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for this smoke test")
def test_periodic_model_predicts_block_values_on_cuda():
    sample = _periodic_two_atom_sample()
    model = HamiltonianMPNN(hidden_dim=16, num_layers=1, radial_basis=4, operator_mp_layers=0, block_cutoff=0.2)
    model = model.cuda()
    blocks = model.predict_block_values_sample(sample, target_kind="hamiltonian", baseline_kind="none", shift_mode="none")
    assert blocks
    assert any(pair.get("cell_shift") == [-1, 0, 0] for pair, _ in blocks)
    assert all(block.is_cuda for _pair, block in blocks)
