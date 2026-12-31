"""Dispersion as an analytic term beside the short-range head: Grimme's D3 with Becke-Johnson damping, two-body.

  E = -1/2 sum_{i, j, images} S(r) C6_ij [ s6 / (r^6 + f^6) + s8 q_ij / (r^8 + f^8) ],   f = a1 sqrt(q_ij) + a2,
  q_ij = C8 / C6 = 3 t_i t_j (t: the table's r2r4),   C6_ij = sum_ab g_a(i) g_b(j) C6ref_ab(Z_i, Z_j),
  g_a(i) ~ exp(-4 (CN_i - cn_a)^2) over the reference states a of Z_i (sum 1),
  CN_i = sum_{j, images} S_cn(r) / (1 + exp(-16 (R_ij / r - 1)))   (R_ij: 4/3 of the covalent radii's sum)

The head never learns it. A frame whose DFT has it is trained on E - E_D3 and F - F_D3 (short_training), so frames with and
without it are one level of theory, and the MD adds it back in the same force evaluation (md.Potential). It depends on
the nuclei alone: it changes neither the density nor the Hamiltonian, mu, the charge or any difference between charge
states, so a charge lock's labels do not see it.

Two conventions of one function:
  labels   as the DFT (ABACUS 3.8) adds it: images in all three directions, cut off sharply at rc and rc_cn (95 and 40 bohr,
           or what the INPUT says); C6 of the nearest reference states, held fixed, for a pair whose weights sum to at most
           1e-99 (coordination numbers far beyond the table's, as in dense metals)
  MD       a film: images in the plane only, as the rest of the model; both sums brought to zero smoothly (S, S_cn: a quintic
           step over the last SWITCH bohr) and the weights always normalised, so that the energy never jumps
The images across the vacuum of a slab cell are the difference: small, and part of the labels only.

Which methods: what theory.split takes off a level's name, i.e. d3_bj with its four parameters written out and no three-body
term. Unset parameters depend on the ABACUS version and are not guessed. Others (d2, d3_0, d4, density-dependent ones)
stay part of the level's name: a head learns them, as far as it reaches.

Reference data (d3_reference.npz: C6 of the pairs of reference states, their coordination numbers, r2r4, covalent radii;
elements 1-94): S. Grimme, J. Antony, S. Ehrlich, H. Krieg, J. Chem. Phys. 132, 154104 (2010), as tabulated in LAMMPS
(22 Jul 2025, src/EXTRA-PAIR/d3_parameters.h; the original table: newer codes have other data for the actinides); damping: S. Grimme, S. Ehrlich, L. Goerigk, J. Comput. Chem. 32, 1456 (2011).

All in float64, energy and forces in closed form in one pass; no CUDA graphs. The pairs reach much further than the networks' and
have a list of their own (half_pairs), kept until an atom has moved half the skin: each pair once, as in the dispersion edges of
MACE-ICTC, 12 bytes a pair; 10^4 atoms of a film are 2.5e7 pairs.
"""
from __future__ import annotations

import functools
import itertools
import math
from pathlib import Path

import numpy as np
import torch

from .slab_electrostatics import HA
from .theory import split

BOHR = 0.529177210903          # A
K1, K3 = 16., 4.               # of the coordination number and of the weights of the reference states
RC, RC_CN = 95., 40.           # bohr: ABACUS's defaults
SWITCH, SWITCH_CN = 5., 2.     # bohr: the last part of a smooth cutoff
KEYS = ("s6", "s8", "a1", "a2")
KNOWN = ("vdw_cutoff_type", "vdw_cutoff_radius", "vdw_radius_unit", "vdw_cn_thr", "vdw_cn_thr_unit", "vdw_cutoff_period")
CHUNK = 2_000_000              # pairs worked on at a time (memory)
BLOCK = 128                    # atoms of a block (half_pairs)
FEW = math.log(1e-99)          # labels: below this sum of a pair's weights the nearest reference states' C6


@functools.lru_cache(maxsize=None)
def _reference():
    with np.load(Path(__file__).with_name("d3_reference.npz")) as d:
        return {k: torch.as_tensor(d[k], dtype=torch.float64) for k in ("c6", "cn", "r2r4", "rcov")}


def settings(s6, s8, a1, a2, rc=RC, rc_cn=RC_CN):
    """Parameters of the term, checked: floats, s6 ... a2 as published (a2, rc, rc_cn in bohr)."""
    p = dict(method="d3_bj", **{k: float(v) for k, v in dict(s6=s6, s8=s8, a1=a1, a2=a2, rc=rc, rc_cn=rc_cn).items()})
    if not all(math.isfinite(v) for v in list(p.values())[1:]) or not (p["a1"] > 0 or p["a2"] > 0):
        raise ValueError(f"dispersion: finite parameters and a damping radius > 0 needed, got {p}")
    if not (p["rc"] > SWITCH and p["rc_cn"] > SWITCH_CN):
        raise ValueError(f"dispersion: cutoffs above {SWITCH:g} and {SWITCH_CN:g} bohr needed, got {p['rc']:g} and {p['rc_cn']:g}")
    return p


def of_sample(s):
    """The settings of the term in a sample's DFT (its 'theory' and 'numerics', dft_labels.load_sample), None without one that
    can be taken off (theory.split)."""
    p = split(s["theory"])[1]
    if p is None:
        return None
    v, cut = {k: u for k, u in s["numerics"].items() if u != "default"}, {}
    if v.get("vdw_cutoff_type", "radius") != "radius":
        raise ValueError(f"{s['id']}: vdw_cutoff_type {v['vdw_cutoff_type']}: only a dispersion cut off at a radius can be taken "
                         f"off the labels")
    other = [k for k in v if k.startswith("vdw_") and k not in KNOWN]
    if other:
        raise ValueError(f"{s['id']}: {', '.join(other)}: settings of the DFT's dispersion that are not known here, so it cannot be "
                         f"taken off the labels")
    for k, name, unit, default in (("rc", "vdw_cutoff_radius", "vdw_radius_unit", RC), ("rc_cn", "vdw_cn_thr", "vdw_cn_thr_unit", RC_CN)):
        u = v.get(unit, "bohr")
        if u not in ("bohr", "a", "angstrom"):
            raise ValueError(f"{s['id']}: {unit} {u}")
        cut[k] = float(v.get(name, default)) / (1. if u == "bohr" else BOHR)      # (the unit holds for ABACUS's default too)
    return settings(**p, **cut)


def parse(text):
    """Settings from 's6=1,s8=0.7875,a1=0.4289,a2=4.4407[,rc=95,rc_cn=40]' (s6: 1 if not given)."""
    try:
        v = {k.strip().lower(): float(u) for k, u in (p.split("=") for p in text.split(","))}
        if set(v) - {*KEYS, "rc", "rc_cn"} or not {"s8", "a1", "a2"} <= set(v):
            raise ValueError
    except ValueError:
        raise ValueError(f"dispersion: s6=...,s8=...,a1=...,a2=... (D3 with Becke-Johnson damping; a2 in bohr), not "
                         f"{text!r}") from None
    return settings(**dict(dict(s6=1.), **v))


def text(p):
    """Settings in a line, as parse reads them."""
    p = p and settings(**{k: v for k, v in p.items() if k != "method"})
    return "none" if p is None else ",".join(f"{k}={repr(p[k]).removesuffix('.0')}" for k in (*KEYS, "rc", "rc_cn"))


def recorded(record, level):
    """The settings that a head's checkpoint says were taken off its training labels at a level (its 'dispersion': per level
    {settings in a line, or 'none': training frames}), None if nothing was or the checkpoint is from before the record."""
    known = [k for k in (record[level] if record else ()) if k != "none"]
    if len(known) > 1:
        raise ValueError(f"the head's training labels had several dispersions, choose one: {known}")
    return parse(known[0]) if known else None


def _step(r, end, width):
    """1 below end - width, 0 from end on, a quintic step between, and its derivative."""
    t = ((r - end) / width + 1).clamp(0., 1.)
    return 1 - t ** 3 * (10 - 15 * t + 6 * t * t), -30 * (t * (1 - t)) ** 2 / width


def _reduced(cell, periodic):
    """The same lattice of the periodic axes in short vectors: none gets shorter by adding or subtracting others of them."""
    c, axes = cell.cpu().clone(), [a for a in range(3) if periodic[a]]
    again = True
    while again:
        again = False
        for a in axes:
            rest = [b for b in axes if b != a]
            v = [c[a] - torch.round(c[a] @ c[b] / (c[b] @ c[b])) * c[b] for b in rest]
            v += [c[a] + sum(k * c[b] for k, b in zip(n, rest)) for n in itertools.product((-1, 0, 1), repeat=len(rest)) if any(n)]
            v = min(v, key=lambda u: float(u @ u), default=c[a])
            if float(v @ v) < (1 - 1e-9) * float(c[a] @ c[a]):
                c[a], again = v, True
    return c.to(cell)


def half_pairs(x, cell, reach, periodic):
    """Every pair of atoms or images within reach once: P (3, pairs; int32), S, w with x_i - x_j - (w_i - w_j) - S[k] the
    vector of the pair P = (i, j, k); an atom and its own image: one of the two opposite ones. Units of x and cell.
    The atoms are put in blocks of neighbours; a pair of blocks and an image is looked at if their boxes come within reach."""
    if not bool(torch.isfinite(x).all()):
        raise ValueError("dispersion: positions are not finite")
    dev, axes = x.device, [a for a in range(3) if periodic[a]]
    inv = x.new_zeros(3, 3)                           # (of the periodic axes alone: where the cell's other vectors point is no matter)
    if axes:
        inv[:, axes] = torch.linalg.pinv(cell[axes])
    w = torch.floor(x @ inv) @ cell
    y = x - w                                         # in the cell
    height = {a: 1 / float(inv[:, a].norm()) for a in axes}
    n = [math.ceil(reach / height[a]) + 1 if a in axes else 0 for a in range(3)]
    n = torch.cartesian_prod(*[torch.arange(-k, k + 1, device=dev) for k in n])
    S = n.to(x) @ cell
    half = (n[:, 0] > 0) | (n[:, 0] == 0) & ((n[:, 1] > 0) | (n[:, 1] == 0) & (n[:, 2] > 0))
    # blocks: cut from the atoms in the order of bins a third of the reach wide, back and forth along each axis
    f, key = y @ inv, torch.zeros(len(x), dtype=torch.long, device=dev)
    for a in axes:
        m = max(1, int(3 * height[a] / reach))
        c = (f[:, a] * m).long().clamp(0, m - 1)
        key = key * m + torch.where(key % 2 == 0, c, m - 1 - c)
    size, M = min(BLOCK, len(x)), -(-len(x) // BLOCK)
    at = torch.full((M * size,), -1, device=dev)
    at[:len(x)] = torch.argsort(key, stable=True)
    at = at.view(M, size)
    z = torch.where(at[..., None] >= 0, y[at], torch.nan)               # (an empty place: no distance is below the reach)
    lo, hi = z.nan_to_num(nan=torch.inf).amin(1), z.nan_to_num(nan=-torch.inf).amax(1)
    A, B = torch.triu_indices(M, M, device=dev)
    todo, step = [], max(1, CHUNK // len(S))
    for s in range(0, len(A), step):
        a, b = A[s:s + step], B[s:s + step]
        gap = torch.maximum(lo[a][:, None] - hi[b][:, None] - S, lo[b][:, None] + S - hi[a][:, None]).clamp_min(0)
        p, k = (gap.square().sum(-1) < (reach + 1e-9) ** 2).nonzero(as_tuple=True)       # (rounding)
        todo.append(torch.stack([a[p], b[p], k]))
    todo, out, step = torch.cat(todo, 1), [], max(1, CHUNK // size ** 2)
    slot = torch.arange(size, device=dev)
    for s in range(0, todo.shape[1], step):
        a, b, k = todo[:, s:s + step]
        ok = (z[a][:, :, None] - z[b][:, None] - S[k][:, None, None]).square().sum(-1) < reach ** 2
        ok &= (a != b)[:, None, None] | (slot[:, None] < slot) | (slot[:, None] == slot) & half[k][:, None, None]
        p, u, v = ok.nonzero(as_tuple=True)
        out.append(torch.stack([at[a[p], u], at[b[p], v], k[p]]).int())
    return torch.cat(out, 1), S, w


class Dispersion:
    """The term for fixed cell and elements. __call__(x): energy (eV) and forces (eV / A) at positions x (A). term(x): the energy
    as part of an autograd graph, its gradient the closed-form one (first derivatives only).
    periodic: images per cell axis; smooth: the MD's convention, else the labels' (module docstring); skin: of the list, A.
    The work is done where the cell is; energy and forces are float64."""

    def __init__(self, params, cell, Z, periodic=(True, True, False), smooth=True, skin=1.):
        self.p = settings(**{k: params[k] for k in (*KEYS, "rc", "rc_cn") if k in params})
        cell, Z = torch.as_tensor(cell, dtype=torch.float64), torch.as_tensor(Z)
        dev = cell.device
        ref = {k: v.to(dev) for k, v in _reference().items()}
        if not bool(((Z >= 1) & (Z < len(ref["r2r4"])) & (Z == Z.long())).all()):
            raise ValueError(f"dispersion: elements 1 to {len(ref['r2r4']) - 1} only")
        if not 0 <= float(skin) < math.inf:
            raise ValueError(f"dispersion: a skin of 0 A or more needed, got {skin}")
        self.cell = _reduced(cell, periodic)
        els, self.type = torch.unique(Z.long().to(dev), return_inverse=True)
        self.c6 = ref["c6"][els][:, els]              # (elements, elements, states, states)
        self.cn = ref["cn"][els]                      # (elements, states), -1: no such state
        self.root = ref["r2r4"][els]
        self.rcov = ref["rcov"][els]
        if not bool((self.p["a1"] * (3 * self.root[:, None] * self.root).sqrt() + self.p["a2"] > 0).all()):
            raise ValueError(f"dispersion: a damping radius is not positive with {text(self.p)}")
        self.periodic, self.smooth, self.skin = tuple(bool(b) for b in periodic), bool(smooth), float(skin)
        self.at, self.pairs, self.builds = None, None, 0

    def _list(self, x):
        """half_pairs within the longer cutoff and the skin, S in bohr, w in A, and those of them that count for CN."""
        if self.at is None or not 2 * float((x - self.at).norm(dim=1).max()) <= self.skin:
            self.at = self.pairs = None               # (free the old one first)
            P, S, w = half_pairs(x, self.cell, max(self.p["rc"], self.p["rc_cn"]) * BOHR + self.skin, self.periodic)
            y, near = x - w, []
            for s in range(0, P.shape[1], CHUNK):
                part = P[:, s:s + CHUNK]
                i, j, k = part.long()
                near.append(part[:, (y[i] - y[j] - S[k]).norm(dim=1) < self.p["rc_cn"] * BOHR + self.skin])
            near = torch.cat(near, 1) if near else P
            self.at, self.pairs, self.builds = x.clone(), (P, near, S / BOHR, w), self.builds + 1
        return self.pairs

    @torch.no_grad()
    def __call__(self, x):
        x = x.detach().to(self.cell)
        p, (P, near, S, w) = self.p, self._list(x)
        N, ty = len(x), self.type
        x = (x - w) / BOHR
        # coordination numbers, and their terms' derivatives
        CN, terms = x.new_zeros(N), []
        for s in range(0, near.shape[1], CHUNK):
            a, b, k = near[:, s:s + CHUNK].long()
            d = x[a] - x[b] - S[k]
            r = d.norm(dim=1).clamp_min(1e-9)
            R = self.rcov[ty[a]] + self.rcov[ty[b]]
            c = torch.sigmoid(K1 * (R / r - 1))
            dc = -K1 * R / r ** 2 * c * (1 - c)
            if self.smooth:
                q, dq = _step(r, p["rc_cn"], SWITCH_CN)
                c, dc = c * q, dc * q + c * dq
            else:
                c, dc = c * (r < p["rc_cn"]), dc * (r < min(p["rc_cn"], p["rc"]))        # (the DFT's forces: pairs within rc only)
            CN.index_add_(0, a, c).index_add_(0, b, c)
            terms.append((a, b, (dc / r)[:, None] * d))
        # the reference states' weights of every atom and their derivatives in CN
        cn = self.cn[ty]
        u = torch.where(cn >= 0, -K3 * (CN[:, None] - cn) ** 2, -torch.inf)
        g = torch.softmax(u, 1)
        dg = -2 * K3 * (CN[:, None] - cn) * g
        dg = dg - g * dg.sum(1, keepdim=True)
        h = (self.c6[:, ty] @ g[None, :, :, None])[..., 0]            # (partner's element, atom, partner's state)
        few, top = torch.logsumexp(u, 1), u.argmax(1)
        # the pairs: energy, its derivative in every CN (D) and in the positions (G)
        E, D, G = x.new_zeros(()), x.new_zeros(N), torch.zeros_like(x)
        for s in range(0, P.shape[1], CHUNK):
            a, b, k = P[:, s:s + CHUNK].long()
            d = x[a] - x[b] - S[k]
            r2 = d.square().sum(1).clamp_min(1e-18)
            r = r2.sqrt()
            ta, tb = ty[a], ty[b]
            q = 3 * self.root[ta] * self.root[tb]
            f2 = (p["a1"] * q.sqrt() + p["a2"]) ** 2
            u6, u8 = 1 / (r2 ** 3 + f2 ** 3), 1 / (r2 ** 4 + f2 ** 4)
            v = p["s6"] * u6 + p["s8"] * q * u8
            dv = -r2 ** 2 * r * (6 * p["s6"] * u6 ** 2 + 8 * p["s8"] * q * r2 * u8 ** 2)
            c6 = (g[a] * h[ta, b]).sum(1)
            da, db = (dg[a] * h[ta, b]).sum(1), (dg[b] * h[tb, a]).sum(1)
            if self.smooth:
                c, dc = _step(r, p["rc"], SWITCH)
                v, dv = v * c, dv * c + v * dc
            else:
                v, dv = (u * (r < p["rc"]) for u in (v, dv))
                fixed = few[a] + few[b] <= FEW
                c6 = torch.where(fixed, self.c6[ta, tb, top[a], top[b]], c6)
                da, db = (u.masked_fill(fixed, 0.) for u in (da, db))
            E -= (c6 * v).sum()
            D.index_add_(0, a, da * v, alpha=-1).index_add_(0, b, db * v, alpha=-1)
            t = (-c6 * dv / r)[:, None] * d
            G.index_add_(0, a, t).index_add_(0, b, t, alpha=-1)
        for a, b, t in terms:
            t = (D[a] + D[b])[:, None] * t
            G.index_add_(0, a, t).index_add_(0, b, t, alpha=-1)
        return E * HA, -G * HA / BOHR

    def term(self, x):
        return _Term.apply(x, self)


class _Term(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, term):
        E, F = term(x)
        ctx.F, ctx.like = F.to(x.device), x.dtype
        return E.to(x.device)

    @staticmethod
    def backward(ctx, g):
        if torch.is_grad_enabled():                   # (create_graph: what is differentiated next would lack this term)
            raise RuntimeError("dispersion: first derivatives only")
        return (-g * ctx.F).to(ctx.like), None


def of_labels(params, x, cell, Z):
    """Energy (eV) and forces (eV / A) of the term as the DFT added them to its own; on the device of x."""
    x = torch.as_tensor(x, dtype=torch.float64)
    return Dispersion(params, torch.as_tensor(cell, dtype=torch.float64, device=x.device), Z, (True, True, True), False, 0.)(x)
