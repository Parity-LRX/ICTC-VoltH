from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from .electronic_state import infer_electronic_state
from .schema import attach_hamgnn_style_schema


def _parse_ao_label(label: str) -> Dict[str, Any]:
    parts = label.split()
    atom_idx = int(parts[0])
    element = parts[1]
    orbital = parts[2]
    n = int(orbital[0]) if orbital and orbital[0].isdigit() else 0
    letters = "".join(ch for ch in orbital if ch.isalpha())
    shell = letters[0].lower() if letters else "s"
    l_map = {"s": 0, "p": 1, "d": 2, "f": 3, "g": 4, "h": 5, "i": 6}
    l = l_map.get(shell)
    if l is None:
        raise ValueError(f"Unsupported AO shell label {label!r}")
    return {
        "atom_index": atom_idx,
        "element": element,
        "orbital": orbital,
        "shell": shell,
        "n": n,
        "l": l,
    }


def _electron_coupled_irreps(l: int) -> List[Dict[str, int]]:
    l = int(l)
    parity = 1 if l % 2 == 0 else -1
    return [
        {"parent_l": l, "two_s": 1, "two_j": two_j, "parity": parity}
        for two_j in range(abs(2 * l - 1), 2 * l + 2, 2)
    ]


def _basis_blocks_from_ao_labels(ao_labels: List[str]) -> List[Dict[str, Any]]:
    parsed = [_parse_ao_label(x) for x in ao_labels]
    groups: Dict[tuple, List[int]] = {}
    first_index: Dict[tuple, int] = {}
    for idx, item in enumerate(parsed):
        shell = f"{item['n']}{item['shell']}"
        key = (item["atom_index"], item["element"], shell, item["n"], item["l"])
        groups.setdefault(key, []).append(idx)
        first_index.setdefault(key, idx)
    nao = len(ao_labels)
    blocks: List[Dict[str, Any]] = []
    sorted_items = sorted(groups.items(), key=lambda kv: first_index[kv[0]])
    for shell_id, ((atom_idx, element, shell, n, l), ao_idx) in enumerate(sorted_items):
        spin_idx = ao_idx + [i + nao for i in ao_idx]
        expected = 2 * int(l) + 1
        if len(ao_idx) != expected:
            raise ValueError(
                f"Expected {expected} spherical AO functions for shell {shell}, got {len(ao_idx)}: "
                f"{[ao_labels[i] for i in ao_idx]}"
            )
        blocks.append(
            {
                "atom_index": atom_idx,
                "element": element,
                "shell_id": int(shell_id),
                "name": f"{element}_{atom_idx}_{shell}",
                "n": int(n),
                "l": int(l),
                "parity": 1 if int(l) % 2 == 0 else -1,
                "ao_indices": ao_idx,
                "spin_orbital_indices": spin_idx,
                "coupled_irreps": _electron_coupled_irreps(int(l)),
                "ao_order": "pyscf_spherical",
            }
        )
    return blocks


def _spin_orbital_metadata(ao_labels: List[str]) -> Dict[str, torch.Tensor]:
    parsed = [_parse_ao_label(x) for x in ao_labels]
    nao = len(ao_labels)
    atoms = [p["atom_index"] for p in parsed] + [p["atom_index"] for p in parsed]
    l_vals = [p["l"] for p in parsed] + [p["l"] for p in parsed]
    spins = [0] * nao + [1] * nao
    return {
        "spin_orbital_atoms": torch.tensor(atoms, dtype=torch.long),
        "spin_orbital_l": torch.tensor(l_vals, dtype=torch.long),
        "spin_orbital_spin": torch.tensor(spins, dtype=torch.long),
    }


def _hermitian(x: np.ndarray) -> np.ndarray:
    return 0.5 * (x + x.conj().T)


def generate_no_sample(
    bond_length: float,
    *,
    basis: str = "sto-3g",
    max_cycle: int = 100,
    conv_tol: float = 1.0e-9,
) -> Dict[str, Any]:
    from pyscf import gto, scf

    bond = float(bond_length)
    mol = gto.M(
        atom=f"N 0 0 0; O 0 0 {bond}",
        basis=basis,
        charge=0,
        spin=1,
        cart=False,
        verbose=0,
    )
    ghf_x2c = scf.GHF(mol).x2c1e()
    ghf_x2c.max_cycle = int(max_cycle)
    ghf_x2c.conv_tol = float(conv_tol)
    hcore = _hermitian(np.asarray(ghf_x2c.get_hcore(), dtype=np.complex128))
    overlap = np.asarray(ghf_x2c.get_ovlp(), dtype=np.float64)
    ghf_x2c.run()
    fock = _hermitian(np.asarray(ghf_x2c.get_fock(), dtype=np.complex128))
    ao_labels = [str(x) for x in mol.ao_labels()]
    pos = torch.tensor(mol.atom_coords(unit="Angstrom"), dtype=torch.float64)
    z = torch.tensor([mol.atom_charge(i) for i in range(mol.natm)], dtype=torch.long)
    meta = _spin_orbital_metadata(ao_labels)
    sample: Dict[str, Any] = {
        "Z": z,
        "pos": pos,
        "length_unit": "Angstrom",
        "basis_blocks": _basis_blocks_from_ao_labels(ao_labels),
        "ao_labels": ao_labels,
        "target_kind": "x2c_hcore",
        "hamiltonian": torch.tensor(hcore, dtype=torch.complex128),
        "overlap": torch.tensor(overlap, dtype=torch.float64),
        "x2c_hcore": torch.tensor(hcore, dtype=torch.complex128),
        "x2c_fock": torch.tensor(fock, dtype=torch.complex128),
        "energy": torch.tensor(float(getattr(ghf_x2c, "e_tot", math.nan)), dtype=torch.float64),
        "scf_converged": bool(ghf_x2c.converged),
        "source": "pyscf_ghf_x2c1e",
        "charge": 0,
        "multiplicity": 2,
        "basis": basis,
        "bond_length": bond,
    }
    sample.update(meta)
    sample.update(infer_electronic_state(z, charge=0, multiplicity=2, strict=True))
    return attach_hamgnn_style_schema(sample, target_key="x2c_hcore")


def generate_no_dataset(
    n: int,
    *,
    r_min: float = 0.95,
    r_max: float = 1.45,
    basis: str = "sto-3g",
) -> List[Dict[str, Any]]:
    if int(n) < 1:
        raise ValueError("n must be >= 1")
    if int(n) == 1:
        bonds = [0.5 * (float(r_min) + float(r_max))]
    else:
        bonds = np.linspace(float(r_min), float(r_max), int(n)).tolist()
    return [generate_no_sample(r, basis=basis) for r in bonds]


def save_dataset(samples: List[Dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"samples": samples, "format": "ictc_volth.v1"}, path)


def load_dataset(path: str | Path) -> List[Dict[str, Any]]:
    obj = torch.load(Path(path), map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and "samples" in obj:
        samples = obj["samples"]
    elif isinstance(obj, list):
        samples = obj
    else:
        raise ValueError(f"Unsupported dataset object in {path}")
    return samples
