"""The neutral Hamiltonian H0(R) of one structure from a trained H0 network, in the format of the data's operators8 files.

A structure of the data (S is taken over from its file, and the prediction is compared with its label):
    python scripts/predict_h0.py --h0 runs/h0/best.pt --root examples/wse2 --id md450K --out h0.npz
Any other structure, such as the state.npz of a dynamics run (x, c in A, Z), with S from the ABACUS orbital files:
    python scripts/predict_h0.py --h0 runs/h0/best.pt --structure runs/md/state.npz --orbitals W=W.orb Se=Se.orb --out h0.npz

The file holds version, id, spin, widths, qn, i, j, shift, start, cutoff (A), H0 and, if known, S: one of each Hermitian pair of blocks, eV, the zero of the
training's labels; and the structure itself (x, c, Z). scripts/charged_bands.py reads it. A network trained on reduced labels (docs/DATA_FORMAT.md section 6, second choice) predicts
the reduced matrix: what was subtracted has to be added before bands are read (docs/SOP.md 10.4).
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import train_h0 as T
from charged_bands import same_structure
from charged_bands import table as blocks_of

BOHR = .529177210903
EDGE = 1e-6                                      # A: pairs this close to the cutoff, where rounding decides, are left out (as in the training)


def network(path, device, plain=False):
    """The network of a checkpoint and its orbital layout, as trained."""
    st = torch.load(path, map_location="cpu", weights_only=True)
    man, A = st["manifest"], T.api("ictc_volth")
    order = A.m_order
    layout = T.Layout([(int(z), [(l, n, m) for l, k in enumerate(count) for n in range(1, k + 1) for m in order(l)])
                       for z, count in man["shells"].items()], order)
    spec = {k: man[k] for k in ("cutoff_A", "skin_A", "tier", "norm", "layout", "build_threads", "model_config")}
    if man.get("onsite_sums"):
        spec["onsite_sums"] = man["onsite_sums"]
    net = T.build(A, spec, torch.device(device), man["seed"])
    own, ref = T.bases(net), st["basis_reference"]
    if set(own) != set(ref) or not all(torch.allclose(own[k], v, rtol=1e-6, atol=5e-7) for k, v in ref.items()):
        raise RuntimeError(f"{path}: the angular bases built on this machine differ from the training's (another LAPACK): "
                           "predict on a machine like the one it was trained on")
    net.load_state_dict(st["model"], strict=True)
    T.set_mode(A, net, False, not plain and A.hp is not None and str(device).startswith("cuda"))
    return A, net, layout, spec, bool(man["soc"])


@torch.no_grad()
def predict(A, net, layout, spec, soc, x, c, Z):
    """The structure's blocks within the cutoff, one of each Hermitian pair."""
    x, c, Z = torch.as_tensor(x).double().cpu(), torch.as_tensor(c).double().cpu(), [int(z) for z in Z]
    unknown = sorted(set(Z) - set(layout.species))
    if unknown:
        raise ValueError(f"elements {unknown} are not in the network ({layout.species})")
    i, j, R, _ = T.neighbours(x, c, spec["cutoff_A"])
    f = SimpleNamespace(x=x, c=c, Z=Z, i=i, j=j, T=R)
    s, args, table = T.sample(A, layout, f, spec)
    groups = T.predict(net, s, args)
    H = T.dense(groups, T.where(groups, table, layout.n), (len(i), 2 * layout.n, 2 * layout.n)).cpu()

    first = [t > (0, 0, 0) or (t == (0, 0, 0) and a <= b) for a, b, t in zip(i.tolist(), j.tolist(), map(tuple, R.tolist()))]
    inside = (x[j] + R.to(x) @ c - x[i]).norm(dim=1) <= spec["cutoff_A"] - EDGE
    keep = (torch.tensor(first) & inside).nonzero()[:, 0]
    i, j, R, H = i[keep], j[keep], R[keep], H[keep]
    values, n = [], layout.n
    shells = {z: [(l, k, m) for l, count in enumerate(layout.shells[z]) for k in range(1, count + 1) for m in A.m_order(l)] for z in set(Z)}
    for e, (a, b) in enumerate(zip(i.tolist(), j.tolist())):
        if soc:
            values.append(H[e][layout.spinor(Z[a])][:, layout.spinor(Z[b])].flatten())
        else:                                               # up and down are the same block
            h = .5 * (H[e, :n, :n] + H[e, n:, n:]).real
            values.append(h[layout.slots[Z[a]]][:, layout.slots[Z[b]]].flatten())
    widths = np.array([len(layout.slots[z]) for z in Z])
    size = widths[i.numpy()] * widths[j.numpy()]
    return dict(version=T.DATA, spin=1 + soc, widths=widths, qn=np.array([q for z in Z for q in shells[z]]), i=i.numpy(), j=j.numpy(), shift=R.numpy(),
                start=np.concatenate(([0], np.cumsum(size))), cutoff=spec["cutoff_A"],
                H0=torch.cat(values).numpy(), x=x.numpy(), c=c.numpy(), Z=np.array(Z))


def orbital_files(items):
    """{symbol: file} of --orbitals EL=FILE ..."""
    out = {}
    for item in items:
        element, _, path = item.partition("=")
        if element not in SYMBOLS or not path or element in out:
            raise SystemExit(f"--orbitals: {item!r} is not EL=FILE, one per element")
        if not Path(path).is_file():
            raise SystemExit(f"--orbitals: no file {path}")
        out[element] = path
    return out


def overlap_table(files, counts):
    """The two-centre integrals of the ABACUS numerical orbitals. files: per element (symbol) its .orb file; counts: per element (Z)
    the numbers of s, p, d, f shells, which its file must have exactly."""
    from ictc_volth.data.abacus.nao import parse_abacus_numerical_orbitals
    from ictc_volth.models.abacus_two_center_overlap import build_abacus_two_center_overlap_table

    lack = [SYMBOLS[z - 1] for z in sorted(counts) if SYMBOLS[z - 1] not in files]
    if lack:
        raise SystemExit(f"--orbitals: no file for {', '.join(lack)}")
    orbitals = {SYMBOLS[z - 1]: parse_abacus_numerical_orbitals(files[SYMBOLS[z - 1]]) for z in counts}
    for z, count in counts.items():
        e = SYMBOLS[z - 1]
        need = {(l, k) for l, n in enumerate(count) for k in range(n)}
        if set(orbitals[e].radial_functions) != need:
            raise SystemExit(f"--orbitals: {files[e]} has other shells than the basis of {e} ({count} for s, p, d, f)")
    return build_abacus_two_center_overlap_table(orbitals, device="cpu").table


def overlap(h, counts, table):
    """S of the blocks of h (without spin). counts: as for overlap_table."""
    x, c, Z = (torch.as_tensor(h[k]) for k in ("x", "c", "Z"))
    i, j, R = (torch.as_tensor(h[k]).long() for k in ("i", "j", "shift"))
    d = (x[j] + R.double() @ c - x[i]) / BOHR
    shells = {z: [dict(l=l, n=n) for l, k in enumerate(counts[z]) for n in range(1, k + 1)] for z in sorted(set(Z.tolist()))}
    S = np.zeros(h["start"][-1])
    near = d.norm(dim=1) < table.maximum_distance_bohr
    for a in shells:
        for b in shells:
            e = torch.where((Z[i] == a) & (Z[j] == b) & near)[0]
            if len(e):
                v = table.evaluate_atomic_block(SYMBOLS[a - 1], shells[a], SYMBOLS[b - 1], shells[b], d[e]).reshape(len(e), -1).numpy()
                S[h["start"][e.numpy()][:, None] + np.arange(v.shape[1])] = v
    return S


def left_out(h, counts, table):
    """The largest element of S between atoms beyond the network's cutoff, whose blocks are not in h."""
    x, c = torch.as_tensor(h["x"]), torch.as_tensor(h["c"])
    i, j, R, _ = T.neighbours(x, c, table.maximum_distance_bohr * BOHR)
    far = (x[j] + R.double() @ c - x[i]).norm(dim=1) > h["cutoff"] - EDGE
    if not far.any():
        return 0.
    i, j, R = (v[far].numpy() for v in (i, j, R))
    return float(np.abs(overlap(dict(h, i=i, j=j, shift=R, start=np.concatenate(([0], np.cumsum(h["widths"][i] * h["widths"][j])))), counts, table)).max())


def look_up(label, k):
    """The label's block k, from whichever of the two Hermitian partners it stores."""
    back = (k[1], k[0], tuple(-r for r in k[2]))
    if k not in label and back not in label:
        raise ValueError(f"the label has no block {k}, which is within the cutoff")
    return label[k] if k in label else label[back].conj().T


def compare(h, label):
    """The largest and the rms difference (meV) of the label from the prediction h, over the blocks within the network's cutoff. Both
    Hermitian partners count, as in the scores of the training."""
    if int(label["spin"]) != int(h["spin"]) or not np.array_equal(label["widths"], h["widths"]) or not np.array_equal(label["qn"], h["qn"]):
        raise ValueError("the label has another basis than the network")
    there, total, count, worst = blocks_of(label, "H0"), 0., 0, 0.
    for k, m in blocks_of(h, "H0").items():
        d = np.abs(m - look_up(there, k))
        twice = 1 if k[0] == k[1] and not any(k[2]) else 2
        total, count, worst = total + twice * float((d**2).sum()), count + twice * d.size, max(worst, float(d.max()))
    return 1e3 * worst, 1e3 * (total / count)**.5


SYMBOLS = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru "
           "Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po "
           "At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm").split()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--h0", required=True, help="checkpoint of scripts/train_h0.py")
    p.add_argument("--root", type=Path, help="data directory, with --id")
    p.add_argument("--id")
    p.add_argument("--structure", help="npz with x, c (A) and Z")
    p.add_argument("--orbitals", nargs="+", metavar="EL=FILE", help="ABACUS .orb files of the labels, for S")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--plain", action="store_true", help="without the fast kernels")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if (a.structure is None) == (a.root is None) or (a.root is None) != (a.id is None):
        p.error("give --structure, or --root and --id")
    a.out, files = a.out.with_suffix(".npz"), orbital_files(a.orbitals or ())
    if a.out.exists():
        p.error(f"--out: {a.out} exists")
    with np.load(a.structure or a.root / "tables/arrays" / f"{a.id}.npz") as f:
        x, c, Z = f["x"], f["c"], f["Z"]
    A, net, layout, spec, soc = network(a.h0, a.device, a.plain)
    h = dict(id=a.id or Path(a.structure).stem, **predict(A, net, layout, spec, soc, x, c, Z))
    said = dict(id=str(h["id"]), atoms=len(Z), blocks=len(h["i"]), spin=h["spin"])
    label = a.root / "operators8" / f"{a.id}.npz" if a.root else None
    if label is not None and label.is_file():
        with np.load(label) as f:
            label = {k: f[k] for k in f.files}
        if not same_structure(label, a.id, x, c, Z):
            raise SystemExit(f"{a.root}/operators8/{a.id}.npz is not of the structure {a.id}")
        said["largest_error_meV"], said["rms_error_meV"] = compare(h, label)
        if "S" in label and a.orbitals is None:
            h["S"] = reorder(h, label)
    if a.orbitals:
        counts = {z: layout.shells[z] for z in set(h["Z"].tolist())}
        two = overlap_table(files, counts)
        h["S"], said["S_beyond_cutoff"] = overlap(h, counts, two), left_out(h, counts, two)
    said["S"] = "S" in h
    np.savez_compressed(a.out, **h)
    print(json.dumps(said))


def reorder(h, label):
    """The label's S in the order (and with the partners) of h's blocks."""
    there = blocks_of(label, "S")
    return np.concatenate([look_up(there, k).flatten() for k in zip(h["i"].tolist(), h["j"].tolist(), map(tuple, h["shift"].tolist()))])


if __name__ == "__main__":
    main()
