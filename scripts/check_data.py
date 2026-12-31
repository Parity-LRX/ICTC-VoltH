"""Checks a data directory (docs/DATA_FORMAT.md) before any training: shapes, the checks that the programs make on reading, and some of
the physics. Of the H0 labels: basis, pairs within --cutoff, Hermitian. Only what is there is checked, so look at the numbers of
files. Not checked: the levels of H0 and S against the DFT's.

    python scripts/check_data.py --root examples/wse2 --bands examples/wse2/bands --atoms examples/wse2/bands
With the ABACUS orbital files, S is computed again and compared with the stored one, which finds a wrong order or sign of the orbitals:
    python scripts/check_data.py --root DATA --orbitals W=W.orb Se=Se.orb
Structures with a neutral point only (H0 data) cannot be read here. No GPU is needed.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from ictc_volth.charge_lock import dft_labels as dd
from ictc_volth.charge_lock import dispersion, theory


def arrays(s):
    """Shapes and values of a sample's arrays."""
    n, g, m = len(s["Z"]), len(s["k"]), len(s["q"])                          # (m charge states)
    shape = dict(x=(n, 3), c=(3, 3), q=(m,), E=(m,), mu=(m,), F=(m, n, 3), plane=(m, s["plane"].shape[-1]), cube=(m, g), k=(g, 3))
    if s["Z"].ndim != 1 or s["Z"].dtype.kind not in "iu":
        return [f"{s['id']}: Z must be a list of integers"]
    bad = [f"{s['id']}: {k} has the shape {np.shape(s[k])}, needed {v}" for k, v in shape.items() if np.shape(s[k]) != v]
    bad += [f"{s['id']}: {k} is not finite" for k in shape if not np.isfinite(s[k]).all()]
    if not bad and (np.any(s["k"] != np.rint(s["k"])) or len(np.unique(s["k"], axis=0)) != g):
        bad.append(f"{s['id']}: k must hold integers, every reciprocal vector once")
    if not bad and not (s["k"][:, :2] != 0).any():
        bad.append(f"{s['id']}: k has no reciprocal vector with a part in the plane")
    line = [] if bad else np.flatnonzero((s["k"][:, :2] == 0).all(1))        # their coefficients follow from the planar average
    if len(line):
        F = np.fft.fft(s["plane"], axis=-1, norm="forward")[:, s["k"][line, 2].astype(int) % shape["plane"][1]]
        if np.abs(F - s["cube"][:, line]).max() > 1e-4:
            bad.append(f"{s['id']}: cube is not the Fourier transform of the potential in plane: unit, normalization, or sign of k")
    return bad


def physics(s, level=.05, energy=1e-4):
    """mu is dE/dq: it rises with the electrons, and the energy between two states changes at a rate between their mu, within level
    (eV) and an error of the energies themselves (eV), which counts where two states are close."""
    q, E, mu, bad = s["q"], s["E"], s["mu"], []
    if np.diff(mu).min() < -.005:
        bad.append(f"{s['id']}: mu {np.round(mu, 3).tolist()} falls with more electrons: the sign of q, or the neutral Fermi level in a gap")
    for a, b in zip(range(len(q) - 1), range(1, len(q))):
        dq = q[b] - q[a]
        slope, margin = (E[b] - E[a]) / dq, level + energy / dq
        if not min(mu[a], mu[b]) - margin <= slope <= max(mu[a], mu[b]) + margin:
            bad.append(f"{s['id']}: dE/dq from q = {q[a]:g} to {q[b]:g} is {slope:.3f} eV, but mu {mu[a]:.3f} and {mu[b]:.3f}: "
                       "units of plane, q, or the neutral Fermi level in a gap")
    return bad


def weights(path, s):
    """The atoms' weights of the band levels sum to 1."""
    if not path.is_file():
        return []
    with np.load(path) as f:
        w = f["mulliken"]
    ok = w.ndim == 2 and w.shape[1] == len(s["Z"]) and np.isfinite(w).all() and np.abs(w.sum(1) - 1).max() < 1e-3
    return [] if ok else [f"{path}: every row of mulliken must hold one weight per atom, with the sum 1"]


def layouts(root, S):
    """Per material and SOC the basis of the frames that have H0 labels, as the H0 training builds it: {(material, soc): (frames, Layout)}."""
    import train_h0 as T
    from ictc_volth.data.abacus.basis import abacus_m_order

    groups, out, bad = {}, {}, []
    for s in S:
        if (Path(root) / "operators8" / f"{s['id']}.npz").is_file():
            groups.setdefault((s["material"], s["soc"]), []).append(s)
    for key, have in groups.items():
        try:
            out[key] = have, T.Layout([atom for s in have for Z, _, qn in [T.orbitals(root, s["id"], s)] for atom in zip(Z, qn)], abacus_m_order)
        except (KeyError, ValueError) as err:
            bad.append(f"H0 labels: {err}")
    return out, bad


def h0_labels(root, S, cutoff, files):
    """The checks of the H0 training on every frame that has its labels, and of S where it is stored."""
    import train_h0 as T
    from charged_bands import same_structure, table
    from predict_h0 import overlap, overlap_table

    groups, bad = layouts(root, S)
    compared = 0
    for (material, soc), (have, layout) in groups.items():
        with_S = [s["id"] for s in have if "S" in np.load(Path(root) / "operators8" / f"{s['id']}.npz").files]
        lack = [s["id"] for s in S if (s["material"], s["soc"]) == (material, soc) and s not in have]
        cut, stored, differs = 0., 0, []
        two = overlap_table(files, layout.shells) if files and with_S else None
        for s in have:
            try:
                with np.load(Path(root) / "operators8" / f"{s['id']}.npz") as d:
                    h = {k: d[k] for k in d.files}
                if not same_structure(h, s["id"], s["x"], s["c"], s["Z"]):
                    raise ValueError("the operators8 file is of another structure")
                table(h, "H0")
                f = T.read(root, s["id"], s, layout, cutoff)
                cut = max(cut, f.cut["share_of_norm"] if f.cut else 0.)
                if "S" in h:
                    stored += 1
                    table(h, "S")
                    if len(h["S"]) != h["start"][-1]:
                        raise ValueError("S should be stored without spin")
                    if two is not None:
                        differs.append(float(np.abs(h["S"] - overlap(dict(h, x=s["x"], c=s["c"], Z=s["Z"]), layout.shells, two)).max()))
                        if not differs[-1] <= 1e-3:
                            raise ValueError(f"S differs from that of the orbital files by {differs[-1]:.1e}: order, signs or translations")
            except (KeyError, ValueError) as err:
                bad.append(str(err) if s["id"] in str(err) else f"{s['id']}: {err}")
        print(f"H0 labels of {material}{' with SOC' if soc else ''}: {len(have)} of {len(have) + len(lack)} frames; share of H beyond {cutoff:g} A at most "
              f"{cut:.1e}; S in {stored}" + (f", largest difference from the orbital files {max(differs):.1e}" if differs else ""))
        if lack:
            print(f"note: no H0 labels for {', '.join(lack[:5])}{' ...' if len(lack) > 5 else ''}: train_h0.py then needs --train-ids and --holdout")
        compared += len(differs)
    if not groups and not bad:
        print("H0 labels: none")
    if files and not compared:
        bad.append("--orbitals: no frame with a stored S was compared")
    return bad


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--mirror", help="where the INPUT files are, if not at the paths of the metadata: <mirror>/<ID>/INPUT")
    p.add_argument("--bands", help="directory of the band labels")
    p.add_argument("--atoms", help="directory of the bands' weights on the atoms")
    p.add_argument("--vacuum", type=float, default=8.5, help="A: the longest cutoff in use (default 8.5, that of H0 features; give 6 without them)")
    p.add_argument("--cutoff", type=float, default=8., help="A: the cutoff of the H0 network")
    p.add_argument("--orbitals", nargs="+", metavar="EL=FILE", help="ABACUS .orb files, to check S")
    a = p.parse_args()

    if a.orbitals:
        from predict_h0 import orbital_files
        files = orbital_files(a.orbitals)
    else:
        files = {}

    S, bad = dd.load(a.root, mirror=a.mirror), []
    if not S:
        raise SystemExit(f"{a.root}: no training or validation structures")
    for (material, split), count in sorted(Counter((s["material"], s["split"]) for s in S).items()):
        print(f"{material}, {split}: {count} structures")
    names = {k: theory.level_names([s for s in S if s["split"] == k]) for k in ("train", "validation")}
    print("levels of theory:", theory.level_names(S))
    if not names["train"]:
        bad.append("no training structures")
    elif not names["validation"]:
        print("note: no validation structures")
    if names["train"] and set(names["validation"]) - set(names["train"]):
        bad.append(f"levels of theory in the validation split only: {sorted(set(names['validation']) - set(names['train']))}")
    for line in theory.notes(S):
        print("note:", line)
    try:
        print("dispersion:", dict(Counter(dispersion.text(dispersion.of_sample(s)) for s in S)))
    except ValueError as err:
        print("note: no short-range head with these labels:", err)
    heat = {}
    try:
        for s in S:
            heat.setdefault(theory.split(s["theory"])[0], Counter())[dd.smearing(s)] += 1
        print("electronic temperature, eV:", {k: {float(f"{T:.8g}"): n for T, n in v.items()} for k, v in heat.items()})
        several = [f"level {k}: labels at several electronic temperatures, a filling lock needs one" for k, v in heat.items() if len(v) > 1]
    except ValueError as err:
        several = [f"no filling lock with these labels: {err}"]
    if a.bands or a.atoms:
        bad += several
    else:
        for line in several:
            print("note:", line)

    for directory, tail in ((a.bands, "k6"), (a.atoms, "a6")):
        if directory:
            found = Counter(s["split"] for s in S if (Path(directory) / f"{s['id']}_{tail}.npz").is_file())
            print(f"{directory}: *_{tail}.npz of {found['train']} training and {found['validation']} validation frames")
            if not found["train"]:
                bad.append(f"{directory}: no *_{tail}.npz of a training frame")
    for s in S:
        wrong = arrays(s)
        bad += wrong
        if wrong:
            continue
        bad += physics(s)
        vacuum = s["c"][2, 2] - np.ptp(s["x"][:, 2])
        if vacuum <= a.vacuum:
            bad.append(f"{s['id']}: vacuum {vacuum:.2f} A, needed more than {a.vacuum}")
        if (a.bands or a.atoms) and not several:
            try:
                dd.filling_labels(a.root, s, a.bands, a.atoms)
                bad += weights(Path(a.atoms) / f"{s['id']}_a6.npz", s) if a.atoms else []
            except (KeyError, ValueError) as err:
                bad.append(str(err))
    bad += h0_labels(a.root, S, a.cutoff, files)
    for line in bad:
        print("PROBLEM", line)
    print("problems:" if bad else "no problems found", len(bad) or "")
    raise SystemExit(bool(bad))


if __name__ == "__main__":
    main()
