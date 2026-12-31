"""Bands and Fermi level of a charged film without a new DFT calculation: H(n) = H0 + 1/2 (V_a + V_b) S, with the potential V of n
extra electrons from a trained charge lock. An offline readout of single frames; the dynamics never diagonalizes anything.

A structure of the data, H0 and S from its operators8 file (or from --operators):
    python scripts/charged_bands.py --lock runs/lock/last.pt --root examples/wse2 --id md450K --n 0.15
A frame of a dynamics run, H0 and S from scripts/predict_h0.py:
    python scripts/charged_bands.py --lock runs/lock/last.pt --operators h0.npz --boundary boundary.json --electrons 1150 --n 0.15

Energies are on the zero of H0. Its Fermi level compares with the lock's mu only if that zero is the gate reference
(docs/DATA_FORMAT.md, section 6).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ictc_volth.charge_lock import dft_labels as dd
from ictc_volth.charge_lock.boundary import Boundary
from ictc_volth.charge_lock.h_response import charged_hamiltonian, state_potential
from ictc_volth.charge_lock.lock import load_lock
from ictc_volth.charge_lock.theory import level_index, names_of


def table(h, key):
    """The blocks of h[key] ('H0' or 'S') as {(i, j, R): matrix}, one of each Hermitian pair. A file may hold both partners; they must
    agree. With SOC the blocks of H0 are in spin orbitals (all up, then all down); those of S may be stored without spin."""
    whole = {}
    for k, dim in dict(spin=0, widths=1, start=1, i=1, j=1, shift=2).items():
        a = np.asarray(h[k])
        if a.ndim != dim or a.size == 0 or a.dtype.kind not in "iuf" or np.any(a != np.rint(a)):
            raise ValueError(f"{k} must hold integers, as an array of {dim} dimensions")
        whole[k] = a.astype(int)
    spin, w, start, i, j, R = whole.values()
    v = np.asarray(h[key])
    if spin not in (1, 2) or not len(i) == len(j) == len(R) == len(start) - 1 or R.shape != (len(i), 3) or start[0] != 0:
        raise ValueError("spin, i, j, shift and start do not fit together")
    if min(i.min(), j.min()) < 0 or max(i.max(), j.max()) >= len(w) or w.min() < 1 or np.any(np.diff(start) != w[i] * w[j]):
        raise ValueError("i, j or start do not fit the atoms and widths")
    s = 1 if key == "S" and len(v) == start[-1] else spin
    if v.shape != (start[-1] * s * s,) or not np.isfinite(v).all():
        raise ValueError(f"{key} does not have the size that spin, widths and start give, or is not finite")
    seen, out = set(), {}
    for b, k in enumerate(zip(i.tolist(), j.tolist(), map(tuple, R.tolist()))):
        if k in seen:
            raise ValueError(f"block {k} is stored twice")
        seen.add(k)
        m = v[start[b] * s * s:start[b + 1] * s * s].reshape(s * w[k[0]], s * w[k[1]])
        back = (k[1], k[0], tuple(-r for r in k[2]))
        there = m if back == k else out.get(back)
        if there is not None and np.abs(m - there.conj().T).max() > 1e-5:
            raise ValueError(f"{key}: block {k} is not the Hermitian conjugate of its partner")
        if there is None or back == k:
            out[k] = m
    return out


def blocks(h):
    """{(i, j, R): (H0, S)} in spin orbitals, one of each Hermitian pair."""
    H, S, up_down = table(h, "H0"), table(h, "S"), np.eye(int(h["spin"]))
    bare = len(h["S"]) == h["start"][-1]                                     # S stored without spin
    return {k: (m, np.kron(up_down, S[k]) if bare else S[k]) for k, m in H.items()}


def same_structure(h, key, x, c, Z):
    """Whether the file h belongs to the structure: by its x, c and Z, or by its name if it does not hold them."""
    if len(h["widths"]) != len(Z):
        return False
    if "x" not in h:
        return str(h.get("id", key)) == str(key)
    return all(np.shape(h[k]) == np.shape(v) and np.allclose(h[k], v, atol=1e-6) for k, v in dict(x=x, c=c, Z=Z).items())


def complete(pairs, x, c, cutoff):
    """Raises unless all pairs of atoms within the cutoff (A) are there."""
    from train_h0 import neighbours

    i, j, R, _ = neighbours(torch.as_tensor(x).double().cpu(), torch.as_tensor(c).double().cpu(), cutoff - 1e-6)
    lack = [k for k in zip(i.tolist(), j.tolist(), map(tuple, R.tolist())) if k not in pairs and (k[1], k[0], tuple(-r for r in k[2])) not in pairs]
    if lack:
        raise ValueError(f"{len(lack)} blocks within {cutoff:g} A are missing, e.g. {lack[0]}: another structure, or stored to a shorter cutoff (--cutoff)")


def at_k(pairs, widths, k):
    """H0 and S at k (in units of the reciprocal vectors)."""
    first = np.concatenate(([0], np.cumsum(widths)))
    out = np.zeros((2, first[-1], first[-1]), complex)
    for (i, j, R), pair in pairs.items():
        phase = np.exp(2j * np.pi * float(np.dot(k, R)))
        for A, m in zip(out, pair):
            A[first[i]:first[i + 1], first[j]:first[j + 1]] += m * phase
            if i != j or any(R):
                A[first[j]:first[j + 1], first[i]:first[i + 1]] += (m * phase).conj().T
    return out


def levels(H, S, k):
    """Eigenvalues of H c = S c e."""
    L, failed = torch.linalg.cholesky_ex(S)
    if int(failed):
        raise ValueError(f"S at k = {k} is not positive definite: blocks are missing or misplaced")
    A = torch.linalg.solve_triangular(L, H, upper=False)
    A = torch.linalg.solve_triangular(L, A.mH, upper=False)
    return torch.linalg.eigvalsh(.5 * (A + A.mH))


def fermi(band, weight, electrons, per_level, T):
    """The Fermi level of so many electrons (Fermi-Dirac, T in eV)."""
    return float(band[0, 0] - dd.neutral_levels(band, weight, electrons, per_level, T)[0][0])


def state_of(q, n):
    """The index of the charge state with n extra electrons: the same number, or the only one that rounds to it (1e-6); else None."""
    q = np.asarray(q)
    for near in (q == n, np.abs(q - n) < 1e-6):
        if near.sum() == 1:
            return int(near.argmax())
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lock", required=True)
    p.add_argument("--n", type=float, required=True, help="extra electrons in the cell")
    p.add_argument("--root", help="data directory, with --id: structure, boundary, electrons and smearing from there")
    p.add_argument("--id")
    p.add_argument("--operators", help="file of scripts/predict_h0.py with S (with --root: of the same structure)")
    p.add_argument("--boundary", help="JSON (without --root)")
    p.add_argument("--electrons", type=float, help="valence electrons of the neutral cell (with --root: nelec of the data)")
    p.add_argument("--cutoff", type=float, help="A: all pairs of atoms within it must be in the file (default: as the file says, or 8); all stored pairs are used")
    p.add_argument("--smearing", type=float, help="eV, Fermi-Dirac, of the levels and of a lock that fills bands (default: of the data, or of that lock)")
    p.add_argument("--level", help="level of theory, for a lock trained on several (without --root)")
    p.add_argument("--mesh", type=int, nargs=2, default=(2, 2), help="k points along the two lattice vectors in the plane")
    p.add_argument("--kpoints", help="text file with more k points, one per line in units of the reciprocal vectors, for a band structure")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", help="npz for the result: k, neutral, charged (k, levels), potential (per atom), fermi (neutral, charged), eV; with --kpoints also path, path_neutral, path_charged")
    a = p.parse_args()
    if (a.root is None) != (a.id is None) or (a.root is None and None in (a.operators, a.boundary, a.electrons)):
        p.error("give --root and --id, or --operators, --boundary and --electrons")
    if a.cutoff is not None and not 0 < a.cutoff < np.inf:
        p.error("--cutoff: a length above 0")
    if min(a.mesh) < 1:
        p.error("--mesh: two numbers of at least 1")
    path = None
    if a.kpoints:
        path = np.loadtxt(a.kpoints, ndmin=2)
        if a.out is None or path.shape[1:] != (3,) or not len(path) or not np.isfinite(path).all():
            p.error("--kpoints: three numbers per line, and --out for the result")
    out = None if a.out is None else Path(a.out).with_suffix(".npz")
    if out is not None and out.exists():
        p.error(f"--out: {out} exists")

    lock = load_lock(a.lock, a.device)[0].double()
    with np.load(a.operators or f"{a.root}/operators8/{a.id}.npz") as f:
        h = {k: f[k] for k in f.files}
    if "S" not in h:
        p.error("the file of the blocks has no S: run scripts/predict_h0.py with --orbitals")
    s, T = None, a.smearing
    if a.root:
        s = dd.load_sample(a.root, a.id)
        if int(h["spin"]) != 1 + s["soc"] or any(k in s["theory"] for k in ("+spin", "+nspin")) or "+noncollinear" in s["theory"] and not s["soc"]:
            p.error("the spin of H0 is not that of the data (without spin, or with SOC)")
        x, c, Z, boundary, level = s["x"], s["c"], s["Z"], s["boundary"], level_index(s["theory"], lock.config)
        if not same_structure(h, a.id, x, c, Z):
            p.error(f"{a.operators or 'the operators8 file'} is not of the structure {a.id}")
        N0 = a.electrons
        if N0 is None:
            N0 = float(np.load(f"{a.root}/tables/arrays/{a.id}.npz")["nelec"][dd.neutral(s["q"])])
        if T is None:
            try:
                T = dd.smearing(s)
            except ValueError as err:
                p.error(f"--smearing is needed: {err}")
    else:
        x, c, Z, boundary, N0 = h["x"], h["c"], h["Z"], json.loads(Path(a.boundary).read_text()), a.electrons
        known = names_of(lock.config)
        if a.level is None and len(known) > 1:
            p.error(f"--level: one of {[g[0] if g else 'unnamed' for g in known]}")
        level = level_index(a.level, lock.config) if a.level else 0
        if T is None and lock.filling:
            T = lock.filling["smear"][level]
    if T is None or not 0 < T < np.inf:
        p.error("--smearing (eV, above 0) is needed with this lock")
    spin, pairs = int(h["spin"]), blocks(h)
    widths, per_level = h["widths"].astype(int) * spin, 2 // spin
    complete(pairs, x, c, float(h.get("cutoff", 8.)) if a.cutoff is None else a.cutoff)
    if not all(0 < N < per_level * widths.sum() for N in (N0, N0 + a.n)):
        p.error(f"{N0:g} and {N0 + a.n:g} electrons: the basis holds {per_level * widths.sum()}")

    t = lambda v, kind=torch.float64: torch.as_tensor(np.asarray(v), dtype=kind, device=a.device)  # noqa: E731
    frame = lock.frame(t(x), t(c), t(Z, torch.long), Boundary.from_dict(boundary), tol=1e-10, level=level,
                       smear=T if lock.filling else None)
    state = frame.states(nx=[0., a.n], tol=1e-9)
    V = state_potential(frame, state["Y"], state["Y"][:1])[1].detach()       # eV, one value per atom
    atom = t(np.repeat(np.arange(len(widths)), widths), torch.long)

    def bands(ks):
        both = []
        for k in ks:
            H, S = (t(m, torch.complex128) for m in at_k(pairs, widths, k))
            both.append([levels(m, S, k).cpu().numpy() for m in (H, charged_hamiltonian(H, S, V, 1., atom))])
        return np.array(both).swapaxes(0, 1)

    ks = [(i / a.mesh[0], j / a.mesh[1], 0.) for i in range(a.mesh[0]) for j in range(a.mesh[1])]
    neutral, charged = bands(ks)

    weight = np.full(len(ks), 1 / len(ks))
    e0, en = fermi(neutral, weight, N0, per_level, T), fermi(charged, weight, N0 + a.n, per_level, T)
    same = s is not None and a.electrons is None and a.smearing is None      # (as the DFT, but for the k points)
    dft = [f", DFT's {s['mu'][k]:.4f}" if same and k is not None else "" for k in (state_of(s["q"], n) if same else None for n in (0., a.n))]
    mu = [float(v) for v in state["mu"]]
    print(f"{N0:g} electrons, smearing {T:.4f} eV, {a.mesh[0]} x {a.mesh[1]} k points")
    print(f"neutral: Fermi level of H0 {e0:.4f} eV, the lock's mu {mu[0]:.4f}{dft[0]}")
    print(f"n = {a.n:+g}: Fermi level of H(n) {en:.4f} eV, the lock's mu {mu[1]:.4f}{dft[1]}")
    print(f"gap: neutral {dd.band_gap(neutral, N0, per_level):.3f} eV")
    if abs(en - mu[1]) > .5:
        print(f"note: the Fermi level of H(n) and the lock's mu differ by {abs(en - mu[1]):.2f} eV. Check the zero of H0 (docs/DATA_FORMAT.md, section 6: "
              "a potential that was subtracted must be added back first), the training of the H0 network and of the lock, the k mesh and the smearing")
    if a.out:
        more = {}
        if path is not None:
            more = dict(zip(("path", "path_neutral", "path_charged"), (path, *bands(path.tolist()))))
        np.savez(out, **more, k=np.array(ks), neutral=neutral, charged=charged, potential=V.cpu().numpy(), fermi=np.array([e0, en]))


if __name__ == "__main__":
    main()
