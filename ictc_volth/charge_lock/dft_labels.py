"""DFT-native labels of ABACUS films in several charge states for the charge lock (no model quantities).

Source: <root>/tables/detail/ID.json (split, material, spin setting, SCF paths) and tables/arrays/ID.npz
(docs/DATA_FORMAT.md). Per sample, its charge states q, rising: any number of extra electrons below zero, zero, any number above, at
least one on each side (-0.15, 0, +0.15 is the usual set; samples of one data set may have different ones):
  q, mu = E_F - V_g, E, F (eV / A), plane (n plane averages, 375 here, of the electrostatic potential energy of an
  electron, eV), cube (its Fourier coefficients for 0 < |G| <= 0.6 / bohr, forward normalised) with k (G
  indices). The boundary is read from the neutral state's own INPUT (boundary.from_abacus), never assumed, and so
  is the level of theory: its name ('theory', theory.theory_name) and numerical settings ('numerics'). The number of
  that level in a model ('level') is set by theory.set_levels with the model's config.

Checks at load: mu reproduces from the planes through boundary.gate_reference, atoms clear the boundary's
forbidden zones, the arrays and the detail agree on the sample. The test split is never loaded unless
asked for by name.

The filling mode's labels (filling_labels; training.py --filling) come from the same files, two of them also from the
neutral film's bands on a denser k mesh than the DFT's, filled offline at a lower smearing (its own points would leave
tens of meV there). Their electronic temperature is that of the INPUT (smearing).
"""
from __future__ import annotations

import contextlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import logsigmoid

from . import boundary as bd
from .theory import numerics, theory_name


def input_path(root, detail, mirror=None):
    z = [p for p in detail["points"] if p["state"] == "z"][0]["point"]
    p = Path(z) if Path(z).is_absolute() else Path(root) / z
    if mirror is not None and not p.exists():
        # local mirror of out-of-tree INPUTs: <mirror>/<ID>/INPUT
        p = Path(mirror) / detail["id"] / "INPUT"
    return p / "INPUT" if p.is_dir() else p


# ---- charge states -----------------------------------------------------------------------------------
def neutral(q):
    """The index of the neutral state among a sample's numbers of extra electrons q: any number of states, from few to many
    electrons, one of them neutral, at least one below it and one above. ValueError otherwise."""
    q = np.asarray(q)
    if q.ndim != 1 or q.dtype.kind not in "iuf" or not np.isfinite(q).all():
        raise ValueError(f"charge states {q.tolist()}; needed: a list of finite real numbers")
    q = q.tolist()
    if not all(a < b for a, b in zip(q, q[1:])) or q.count(0.) != 1 or not q[0] < 0. < q[-1]:
        raise ValueError(f"charge states {q}; needed: rising, one of them zero, at least one below it and one above")
    return q.index(0.)


def sides(q):
    """The charged states in pairs from the neutral one outwards, (indices below, indices above): the first below with the first
    above and so on; the shorter side repeats its last. Three states are one pair."""
    z = neutral(q)
    below, above = list(range(z - 1, -1, -1)), list(range(z + 1, len(q)))
    n = max(len(below), len(above))
    return below + below[-1:] * (n - len(below)), above + above[-1:] * (n - len(above))


def _per(dq, v):
    return dq.reshape(-1, *[1] * (v.ndim - 1))


def slopes(v, q, pairs):
    """The response of v (states, ...) per extra electron between the two states of every pair (sides(q)): (pairs, ...)."""
    a, b = pairs
    return (v[b] - v[a]) / _per(q[b] - q[a], v)


def load_sample(root, sid, mirror=None, margin_A=1.0):
    root = Path(root)
    detail = json.loads((root / "tables/detail" / f"{sid}.json").read_text())
    meta = detail["meta"]
    a = np.load(root / "tables/arrays" / f"{sid}.npz")
    assert detail["id"] == sid and len(a["Z"]) == meta["natoms"]
    try:
        neutral(a["q"])
    except ValueError as err:
        raise ValueError(f"{sid}: {err}") from None
    m, n = len(a["q"]), len(a["Z"])
    nz, g = (a[k].shape[i] if a[k].ndim == 2 else "any" for k, i in (("plane", 1), ("k", 0)))
    need = dict(E=(m,), F=(m, n, 3), mu=(m,), fermi=(m,), plane=(m, nz or "any"), k=(g, 3), cube=(m, g))
    bad = [f"{k} has the shape {a[k].shape}, needed {v}" for k, v in need.items() if a[k].shape != v]
    if bad:                                           # (an axis of length 1 would broadcast without an error)
        raise ValueError(f"{sid}: {'; '.join(bad)} ({m} charge states, {n} atoms)")
    c = a["c"]
    cz = float(c[2, 2])
    inp = input_path(root, detail, mirror)
    values = bd.read_values(inp)
    soc = bd._bool((values.get("lspinorb") or ["0"])[0])
    if soc != bool(meta["soc"]):
        raise ValueError(f"{sid}: soc {meta['soc']} in the table, lspinorb {soc} in {inp}")
    b = bd.from_abacus(inp, cz)
    for s in range(len(a["q"])):
        g = bd.gate_reference(a["plane"][s], cz, b)
        assert abs(a["fermi"][s] - g - a["mu"][s]) < 1e-9, (sid, s)
    b.check(a["x"], c, margin_A)
    return dict(id=sid, material=meta["material"], soc=soc, split=meta["split"], family=meta.get("family"),
                theory=theory_name(values, a["Z"]), numerics=numerics(values),
                x=a["x"], c=c, Z=a["Z"], q=a["q"], mu=a["mu"], E=a["E"], F=a["F"], plane=a["plane"],
                cube=a["cube"], k=a["k"], boundary=b.to_dict())


def load(root, splits=("train", "validation"), mirror=None):
    root = Path(root)
    out = []
    for f in sorted((root / "tables/detail").glob("*.json")):
        meta = json.loads(f.read_text())["meta"]
        if meta["split"] in splits:
            out.append(load_sample(root, f.stem, mirror))
    return out


# ---- label transforms shared by training and evaluation --------------------------------------------
def plane_z(c_A, n):
    """Heights (A) of the n DFT planes: plane j at j c / n (the real-space grid starts at the origin)."""
    return np.arange(n) * c_A / n


def smooth_line(v, c_A, width_A):
    """Periodic Gaussian smoothing of plane values (..., n) along c (torch)."""
    n = v.shape[-1]
    G = 2 * math.pi * torch.fft.fftfreq(n, d=c_A / n, dtype=v.dtype, device=v.device)
    return torch.fft.ifft(torch.fft.fft(v) * torch.exp(-.5 * (G * width_A) ** 2)).real


def vacuum_mask(x_A, c_A, b, n, clear_A=3.5, kink_A=.25):
    """Of n planes, those at least clear_A from every atom along c (periodic) and kink_A from every corner
    or step of the barriers. kink_A > 0 is required: on a step the DFT grid takes one side (ABACUS the
    rising branch) while Barrier.value takes the mean, a difference of half the step (0.68 eV for the
    ABACUS block). The barrier itself is known: add barrier_values to the model on the planes kept."""
    if not kink_A > 0:
        raise ValueError("kink_A must be positive: planes on a barrier step are ambiguous")
    z = plane_z(c_A, n)
    per = lambda t: np.abs((t + c_A / 2) % c_A - c_A / 2)
    ok = per(z[:, None] - x_A[None, :, 2]).min(1) >= clear_A
    for bar in b.barriers:
        for zb, _ in bar.points:
            ok &= per(z - zb) >= kink_A
    return ok


def barrier_values(c_A, b, n):
    z = plane_z(c_A, n)
    return sum((bar.value(z, c_A) for bar in b.barriers), np.zeros(n))


# ---- labels of the filling mode (filling.py) ---------------------------------------------------------
def smearing(s):
    """The electronic temperature (eV) of a sample's labels, from its INPUT: ABACUS's smearing_sigma (Ry; 0.015 if not
    written) with smearing_method fd. The lock fills by Fermi-Dirac, so no other method will do (gauss, ABACUS's own if none
    is written, and mp, mv, fixed)."""
    v = s["numerics"]
    method, T = v.get("smearing_method", "gauss"), float(v.get("smearing_sigma", .015)) * bd.RY
    if method != "fd":
        raise ValueError(f"{s['id']}: smearing_method {method}{'' if 'smearing_method' in v else ' (the default)'}: a lock that "
                         f"fills bands needs labels with Fermi-Dirac occupations (fd)")
    if "smearing_sigma_temp" in v or not T > 0:
        raise ValueError(f"{s['id']}: the electronic temperature must be given as smearing_sigma > 0 (Ry)")
    return T


def level_smearings(samples, names):
    """One electronic temperature (eV) per level of a model (names: its levels'), from the samples (their 'level': set_levels)."""
    found = [{} for _ in names]
    for s in samples:
        found[s["level"]].setdefault(smearing(s), []).append(s["id"])
    for name, T in zip(names, found):
        if not T:
            raise ValueError(f"level {name}: no frame here, so no electronic temperature to fill its bands at")
        if len(T) > 1:
            raise ValueError(f"level {name}: labels at several electronic temperatures, a level has one: "
                             + ", ".join(f"{t:.4f} eV ({len(i)} frames, e.g. {i[0]})" for t, i in T.items()))
    return [next(iter(T)) for T in found]


@contextlib.contextmanager
def named(f):
    """Puts the file's name before an error about its contents."""
    try:
        yield
    except (KeyError, ValueError) as err:
        raise ValueError(f"{f}: {err}") from None


def neutral_levels(band, weight, nelec, per_level, T):
    """Levels (eV, from the neutral Fermi level at T) and their weights (electrons), flat, of bands (k, levels) with k weights
    (sum 1); per_level: electrons a level holds."""
    e = torch.as_tensor(band, dtype=torch.float64)
    w = per_level * torch.as_tensor(weight, dtype=torch.float64)[:, None].expand_as(e)
    if abs(float(w[:, 0].sum()) / per_level - 1) > 1e-9 or not float(w.sum()) > nelec:
        raise ValueError("bands: k weights that sum to 1 and more states than electrons needed")
    e, w = e.reshape(-1), w.reshape(-1)
    order = e.argsort()                               # electrons above the filled levels against holes in them: in a gap
    below = torch.zeros_like(e, dtype=torch.bool)     # both are far under the rounding of a sum over all electrons
    below[order] = w[order].cumsum(0) <= nelec * (1 + 1e-9)
    left = w[below].sum() - nelec                     # (a level filled in part)
    left = torch.where(left.abs() <= 1e-9 * nelec, 0., left)
    logs = lambda x, k, more: torch.logaddexp(torch.logsumexp(w[k].log() + logsigmoid(x[k] / T), 0), more.clamp_min(0.).log())
    lo, hi = e.min() - 5 - 50 * T, e.max() + 5 + 50 * T
    for _ in range(80):                               # (logarithms: no gap is too wide for them)
        mid = .5 * (lo + hi)
        lo, hi = (mid, hi) if logs(mid - e, ~below, left) < logs(e - mid, below, -left) else (lo, mid)
    return e - .5 * (lo + hi), w


def band_gap(band, nelec, per_level):
    """The gap (eV) of bands (k, levels) that hold nelec electrons: the lowest empty level over all k less the highest filled
    one; 0 where they overlap, or where the electrons do not fill whole bands."""
    full = nelec / per_level
    v = round(full)
    e = np.sort(np.asarray(band, float), 1)
    if abs(full - v) > 1e-9 * full or not 0 < v < e.shape[1]:             # (neutral_levels' tolerance)
        return 0.
    return max(0., float(e[:, v].min() - e[:, v - 1].max()))


def filled(e, w, n, T, T0):
    """The neutral levels filled rigidly at T: the level c (one per entry of n; eV from the neutral Fermi level at T0) with n
    electrons more than the neutral film at T0, and the electrons (n, levels) that every level then has more."""
    e, w, n = (torch.as_tensor(v, dtype=torch.float64) for v in (e, w, n))
    base = torch.sigmoid(-e / T0)
    more = lambda c: w * (torch.sigmoid((c[:, None] - e) / T) - base)  # noqa: E731
    lo, hi = torch.full_like(n, float(e.min()) + 8 * T), torch.full_like(n, float(e.max()) - 8 * T)
    if not bool(((more(lo).sum(1) < n) & (more(hi).sum(1) > n)).all()):
        raise ValueError("the levels given do not reach the wanted number of electrons")
    for _ in range(60):
        c = .5 * (lo + hi)
        up = more(c).sum(1) < n
        lo, hi = torch.where(up, c, lo), torch.where(up, hi, c)
    c = .5 * (lo + hi)
    return c, more(c)


def halves(v, q, pairs, zero):
    """Half the difference between the responses to adding and to removing electrons, from the neutral state (index zero) to the
    two states of every pair (sides(q)): (pairs, ...)."""
    a, b = pairs
    return .5 * ((v[b] - v[zero]) / _per(q[b] - q[zero], v) - (v[zero] - v[a]) / _per(q[zero] - q[a], v))


def filling_labels(root, s, bands=None, atoms=None, low=.025):
    """What the filling mode is trained on beyond a sample's own arrays (load_sample):
      mean      [E(q) - E(0)] / q of the charged states: mu averaged from 0 to q
      plane_d, cube_d   halves() of the potentials: which atoms take the electrons and which the holes
      low       (with bands/ID_k6.npz: 'band' (k, levels) in eV and 'weight' (k) of the neutral film, dense mesh) the
                level at 'low_n' electrons with the bands filled rigidly at 'low_T' = low eV, from the neutral level at the
                labels' smearing; and their 'gap' (band_gap), where a training from scratch starts
      where     (with atoms/ID_a6.npz: 'e' from that same level, 'w' in electrons, 'mulliken' (levels, atoms), 'Z', 'T0' the
                electronic temperature (eV) of its neutral level, checked where the file has it) the atoms'
                shares (temperatures 'where_T', charged states, atoms) of an added charge in the same rigid filling
    Offline: nothing is diagonalised here or in a prediction."""
    q, T0 = s["q"], smearing(s)
    zero, pairs = neutral(q), sides(q)
    charged = [i for i in range(len(q)) if i != zero]
    out = dict(mean=np.array([(s["E"][i] - s["E"][zero]) / (q[i] - q[zero]) for i in charged]),
               plane_d=halves(s["plane"], q, pairs, zero), cube_d=halves(s["cube"], q, pairs, zero))
    f = Path(bands) / f"{s['id']}_k6.npz" if bands else None
    if f is not None and f.exists():
        if "+spin" in s["theory"]:
            raise ValueError(f"{s['id']}: bands of two spins are not supported")
        one = any(k in s["theory"] for k in ("+soc", "+noncollinear", "+nspin4"))        # (spinors: one electron per level)
        d, count = np.load(f), np.load(Path(root) / "tables/arrays" / f"{s['id']}.npz")["nelec"]
        if count.shape != q.shape or not np.allclose(count - count[zero], q, rtol=0, atol=1e-6):
            raise ValueError(f"{s['id']}: electron numbers {count} do not follow the charge states {q}")
        nelec = float(count[zero])
        n = np.concatenate([q[0] * np.array([1., 2 / 3, 1 / 3]), q[-1] * np.array([1 / 3, 2 / 3, 1.])])
        with named(f):
            e, w = neutral_levels(d["band"], d["weight"], nelec, 1 if one else 2, T0)
            out.update(low_T=low, low_n=n, low=filled(e, w, n, low, T0)[0].numpy(), gap=band_gap(d["band"], nelec, 1 if one else 2))
    f = Path(atoms) / f"{s['id']}_a6.npz" if atoms else None
    if f is not None and f.exists():
        d, n, T = np.load(f), q[charged], [T0, low]
        with named(f):
            if not np.array_equal(d["Z"], s["Z"]):
                raise ValueError("other atoms than the sample's")
            if "T0" in d and not abs(float(d["T0"]) - T0) <= 1e-6:
                raise ValueError(f"levels from the neutral level at {float(d['T0']):.4f} eV, the sample's smearing is {T0:.4f}")
            more = np.stack([filled(d["e"], d["w"], n, t, T0)[1].numpy() for t in T])
            out.update(where_T=T, where=more @ d["mulliken"] / n[:, None])
    return out
