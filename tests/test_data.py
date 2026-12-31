import torch
from pyscf import gto

from ictc_volth.data.electronic_state import (
    electronic_state_condition_tensor,
    with_electronic_state_condition,
)
from ictc_volth.data.pyscf_no import (
    _basis_blocks_from_ao_labels,
    generate_no_dataset,
    save_dataset,
    load_dataset,
)
from ictc_volth.data.schema import BlockPairsFlat, attach_block_targets


def test_pyscf_no_hcore_dataset(tmp_path):
    samples = generate_no_dataset(1)
    sample = samples[0]
    assert sample["Z"].tolist() == [7, 8]
    assert sample["multiplicity"] == 2
    assert sample["spin_multiplicity"] == 2
    assert sample["two_s"] == 1
    assert sample["num_electrons"] == 15
    assert sample["nelec_alpha_beta"] == (8, 7)
    assert electronic_state_condition_tensor(sample).tolist() == [0.0, 2.0]
    assert sample["x2c_hcore"].shape == (20, 20)
    assert sample["x2c_fock"].shape == (20, 20)
    assert torch.is_complex(sample["x2c_hcore"])
    assert torch.allclose(sample["x2c_hcore"], sample["x2c_hcore"].conj().T, atol=1e-10)
    out = tmp_path / "no.pt"
    save_dataset(samples, out)
    loaded = load_dataset(out)
    assert len(loaded) == 1
    assert loaded[0]["ao_labels"] == sample["ao_labels"]


def test_electronic_state_condition_override_does_not_mutate_sample() -> None:
    sample = {
        "Z": torch.tensor([1]),
        "charge": 0,
        "multiplicity": 2,
        "num_electrons": 1,
    }
    assert electronic_state_condition_tensor(sample).tolist() == [0.0, 2.0]
    conditioned = with_electronic_state_condition(sample, (0.0, 1.0))
    assert electronic_state_condition_tensor(conditioned).tolist() == [0.0, 1.0]
    assert electronic_state_condition_tensor(sample).tolist() == [0.0, 2.0]
    assert "electronic_state_condition_override" not in sample


def test_pyscf_no_ccpvdz_schema_has_d_shells():
    sample = generate_no_dataset(1, basis="cc-pvdz")[0]
    assert sample["x2c_hcore"].shape == (56, 56)
    assert sample["S"].shape == (56, 56)
    d_blocks = [block for block in sample["basis_blocks"] if int(block["l"]) == 2]
    assert d_blocks
    assert all(len(block["ao_indices"]) == 5 for block in d_blocks)
    covered = sorted(idx for block in sample["basis_blocks"] for idx in block["spin_orbital_indices"])
    assert covered == list(range(sample["x2c_hcore"].shape[0]))


def test_pyscf_no_ccpvtz_metadata_has_f_shells_without_scf():
    mol = gto.M(atom="N 0 0 0; O 0 0 1.15", basis="cc-pvtz", charge=0, spin=1, cart=False, verbose=0)
    blocks = _basis_blocks_from_ao_labels([str(x) for x in mol.ao_labels()])
    f_blocks = [block for block in blocks if int(block["l"]) == 3]
    assert f_blocks
    assert all(len(block["ao_indices"]) == 7 for block in f_blocks)
    assert all(sum(ir["two_j"] + 1 for ir in block["coupled_irreps"]) == 14 for block in f_blocks)


def test_block_pairs_flat_round_trip_periodic():
    pairs = [
        {
            "row_block": 0, "col_block": 1, "row_atom": 0, "col_atom": 1,
            "row_indices": [0, 1], "col_indices": [2, 3, 4, 5, 6, 7],
            "row_l": 0, "col_l": 1, "parity": -1,
            "cell_shift": [0, 0, 0],
            "displacement": torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64),
            "distance": 3.7416573867739413,
            "is_diagonal": False,
        },
        {
            "row_block": 2, "col_block": 2, "row_atom": 1, "col_atom": 1,
            "row_indices": [8, 9, 10, 11, 12], "col_indices": [8, 9, 10, 11, 12],
            "row_l": 2, "col_l": 2, "parity": 1,
            "cell_shift": [-1, 0, 1],
            "displacement": torch.tensor([-1.5, 0.0, 0.5], dtype=torch.float64),
            "distance": 1.5811388300841898,
            "is_diagonal": True,
        },
    ]
    bpf = BlockPairsFlat.from_dict_list(pairs, periodic=True)
    assert bpf.n_pairs == 2
    assert bpf.row_indices_values.tolist() == [0, 1, 8, 9, 10, 11, 12]
    assert bpf.row_indices_offsets.tolist() == [0, 2, 7]
    assert bpf.col_indices_offsets.tolist() == [0, 6, 11]

    rebuilt = bpf.as_dict_list()
    assert len(rebuilt) == 2
    for orig, rec in zip(pairs, rebuilt):
        for key in (
            "row_block", "col_block", "row_atom", "col_atom",
            "row_l", "col_l", "parity", "distance", "is_diagonal",
            "row_indices", "col_indices",
        ):
            assert orig[key] == rec[key], f"{key} mismatch: {orig[key]!r} vs {rec[key]!r}"
        assert list(orig["cell_shift"]) == list(rec["cell_shift"])
        assert torch.allclose(orig["displacement"], rec["displacement"])


def test_attach_block_targets_can_drop_dense_matrices(tmp_path):
    sample = generate_no_dataset(1)[0]
    attach_block_targets(sample, target_keys=["hcore", "fock"], block_cutoff=0.1, drop_dense=True)
    assert "x2c_hcore" not in sample
    assert "x2c_fock" not in sample
    assert "S" not in sample
    assert "overlap" not in sample
    assert sample["hamiltonian_shape"] == (20, 20)
    assert set(sample["target_blocks"]) == {"x2c_hcore", "x2c_fock"}
    assert len(sample["target_blocks"]["x2c_fock"]) == len(sample["block_pairs"])
    assert len(sample["overlap_blocks"]) == len(sample["block_pairs"])
    out = tmp_path / "sparse.pt"
    save_dataset([sample], out)
    loaded = load_dataset(out)[0]
    assert "x2c_fock" not in loaded
    assert loaded["target_blocks"]["x2c_hcore"][0].shape[0] > 0
