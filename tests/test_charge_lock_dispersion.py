"""The analytic dispersion term (charge_lock.dispersion): D3 with Becke-Johnson damping, two-body.

  1 energy and closed-form forces against a plain sum over all images with autograd (sharp and smooth cutoffs, triclinic cell,
    seven elements, periodic self-images, film and bulk with images across the vacuum), forces against central differences, and
    a dense metal with an adatom, where the labels take the nearest reference states
  2 permutation, translation, atoms moved by lattice vectors, a doubled cell, a cell of long, nearly parallel vectors; pairs in
    chunks and blocks; no net force
  3 the pair list: the package's own (build_pairs), each pair once; with a skin along a walk the same as a fresh one, built rarely
  4 a pair through both cutoffs: smooth in the MD's convention
  5 two atoms of neon, by hand from the published numbers; two made-up cells against ABACUS 3.8.3
  6 term() in an autograd graph: first derivatives, alone, in a sum and repeated; second ones refused; what else is refused
  7 names of levels: what is split off, what stays; levels of old and new models; settings from an INPUT, refusals; parse, text
  8 the short head's labels: frames with and without dispersion in their DFT give the same targets
  9 training a head, its record of what was taken off, the MD that adds it, and its continuation, from the command line
 10 the MD: energies and forces are those without the term plus the term, at fixed mu, fixed n and in the circuit's parts; its
    default from the head's checkpoint, from the level's name, or as asked
CPU, half a minute: python -m pytest tests/test_charge_lock_dispersion.py
"""
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

pytest.importorskip("vesin_torch", reason="the default neighbour list needs the optional pme dependency")

from ictc_volth.charge_lock import boundary as bd  # noqa: E402
from ictc_volth.charge_lock import dft_labels as dd  # noqa: E402
from ictc_volth.charge_lock import dispersion as D  # noqa: E402
from ictc_volth.charge_lock import md, theory  # noqa: E402
from ictc_volth.charge_lock.lock import ChargeLock  # noqa: E402
from ictc_volth.charge_lock.short_range import ShortRange, load_short  # noqa: E402
from ictc_volth.charge_lock.short_training import frame_tensors, group_of  # noqa: E402
from ictc_volth.charge_lock.slab_electrostatics import HA, build_pairs  # noqa: E402

PBE = dict(s6=1., s8=.7875, a1=.4289, a2=4.4407)
NAME = "+d3_bj[vdw_s6=1;vdw_s8=0.7875;vdw_a1=0.4289;vdw_a2=4.4407]"


def film(seed=0, n=7, Zs=(83, 52, 8, 1, 74, 34, 26), c=24.):
    """n atoms, 2 A apart at least, in a film of an oblique cell."""
    g = np.random.default_rng(seed)
    cell = np.array([[6.1, .4, 0.], [-2.6, 5.7, 0.], [0., 0., c]])
    x = []
    while len(x) < n:
        p = (g.random(3) * [1., 1., .3] + [0., 0., .2]) @ cell
        sh = np.array([[a, b, 0.] for a in (-1, 0, 1) for b in (-1, 0, 1)]) @ cell
        if all(np.linalg.norm(p - q + sh, axis=1).min() > 2. for q in x):
            x.append(p)
    return torch.tensor(np.array(x)), torch.tensor(cell), torch.tensor([Zs[k % len(Zs)] for k in range(n)])


def plain(p, x, cell, Z, periodic, smooth):
    """The energy by the formula of the module docstring, image by image, all pairs, for autograd."""
    ref = {k: v for k, v in D._reference().items()}
    inv = torch.linalg.inv(cell)
    R = max(p["rc"], p["rc_cn"]) * D.BOHR
    m = [math.ceil(R * float(inv[:, a].norm())) + 1 if periodic[a] else 0 for a in range(3)]
    S = torch.cartesian_prod(*[torch.arange(-k, k + 1, dtype=torch.float64) for k in m]) @ cell
    N = len(x)
    d = (x[:, None, None] - x[None, :, None] - S) / D.BOHR
    here = torch.eye(N, dtype=torch.bool)[..., None] & (S.norm(dim=1) == 0)
    r = torch.where(here, 1e9, d.square().sum(-1).clamp_min(1e-30)).sqrt()

    def cut(end, width):
        if not smooth:
            return (r < end).double()
        t = ((r - end + width) / width).clamp(0, 1)
        return 1 - 10 * t ** 3 + 15 * t ** 4 - 6 * t ** 5
    cov = ref["rcov"][Z][:, None] + ref["rcov"][Z][None]
    few = 0
    CN = (cut(p["rc_cn"], D.SWITCH_CN) / (1 + torch.exp(-16 * (cov[..., None] / r - 1)))).sum((1, 2))
    C6 = []
    for a in range(N):
        for b in range(N):
            c, ca, cb = ref["c6"][Z[a], Z[b]], ref["cn"][Z[a]], ref["cn"][Z[b]]
            u = -4 * ((CN[a] - ca)[:, None] ** 2 + (CN[b] - cb)[None] ** 2)
            u = u[(ca[:, None] >= 0) & (cb[None] >= 0)]
            c = c[(ca[:, None] >= 0) & (cb[None] >= 0)]
            if smooth or float(u.exp().sum()) > 1e-99:
                C6.append((torch.softmax(u, 0) * c).sum())
            else:                                     # as the DFT code: the nearest pair of states
                C6.append(c[u.argmax()].detach())
                few += 1
    C6 = torch.stack(C6).view(N, N)
    q = 3 * ref["r2r4"][Z][:, None] * ref["r2r4"][Z][None]
    f = (p["a1"] * q.sqrt() + p["a2"])[..., None]
    q = q[..., None]
    return -.5 * HA * (cut(p["rc"], D.SWITCH) * C6[..., None] * (p["s6"] / (r ** 6 + f ** 6) + p["s8"] * q / (r ** 8 + f ** 8))).sum(), few


@pytest.mark.parametrize("periodic", [(True, True, False), (True, True, True)])
@pytest.mark.parametrize("smooth", [False, True])
def test_against_plain_sum(smooth, periodic):
    p = D.settings(**PBE, rc=22., rc_cn=17.)
    x, cell, Z = film(1, c=12.)
    E, F = D.Dispersion(p, cell, Z, periodic, smooth)(x)
    if periodic[2]:                                   # (images across the vacuum within the cutoff)
        assert abs(float(E - D.Dispersion(p, cell, Z, (True, True, False), smooth)(x)[0])) > 1e-3
    y = x.clone().requires_grad_()
    e, _ = plain(p, y, cell, Z, periodic, smooth)
    g, = torch.autograd.grad(e, y)
    assert abs(float(E - e)) < 1e-12 * abs(float(e)) and float((F + g).abs().max()) < 1e-11
    assert float(F.sum(0).abs().max()) < 1e-12 and float(F.abs().max()) > 1e-3
    if smooth:                                        # (a sharp cutoff jumps under a displacement)
        T = D.Dispersion(p, cell, Z, periodic, True)
        for k, c in ((0, 0), (3, 2), (6, 1)):
            e = []
            for s in (1e-4, -1e-4):
                y = x.clone()
                y[k, c] += s
                e.append(float(T(y)[0]))
            assert abs((e[1] - e[0]) / 2e-4 - float(F[k, c])) < 1e-7


def metal():
    x = torch.tensor([[0., 0., 2.], [1.35, 1.35, 3.95], [0., 0., 5.9], [.1, 0., 8.4]], dtype=torch.float64)
    return x, torch.diag(torch.tensor([2.7, 2.7, 14.], dtype=torch.float64)), torch.tensor([22, 22, 22, 8])


def test_forces_of_the_dft_within_its_cutoff():
    """A coordination cutoff beyond the dispersion's: ABACUS adds forces of pairs within the latter only (its energy has all)."""
    x = torch.tensor([[0., 0., 0.], [4., 0., 0.], [11., 0., 0.]], dtype=torch.float64) * D.BOHR
    p, cell = D.settings(**PBE, rc=6., rc_cn=8.), 100. * torch.eye(3, dtype=torch.float64)
    F = D.Dispersion(p, cell, [6, 6, 55], (False,) * 3, False)(x)[1]
    assert float(F[2].abs().max()) == 0. and float(F[0].abs().max()) > 1e-3


def test_dense_metal():
    """Three layers of titanium (coordination number 12 inside, the table's end at 3.9) and an oxygen atom half way between its
    reference states (0.48 of 0.99): what the nearest ones give differs from the weighted mean."""
    x, cell, Z = metal()
    p, E = D.settings(**PBE, rc=20., rc_cn=16.), {}
    for smooth in (False, True):
        E[smooth], F = D.Dispersion(p, cell, Z, (True, True, True), smooth)(x)
        y = x.clone().requires_grad_()
        e, few = plain(p, y, cell, Z, (True, True, True), smooth)
        g, = torch.autograd.grad(e, y)
        assert abs(float(E[smooth] - e)) < 1e-12 * abs(float(e)) and float((F + g).abs().max()) < 1e-11
        assert (few > 0) != smooth


def test_invariances(monkeypatch):
    x, cell, Z = film(2)
    E, F = D.Dispersion(PBE, cell, Z)(x)
    k = torch.tensor([3, 0, 6, 1, 5, 2, 4])
    moved = x + torch.tensor([.7, -1.3, .4])
    moved[2] += cell[0] - 2 * cell[1]
    E1, F1 = D.Dispersion(PBE, cell, Z[k])(moved[k])
    assert abs(float(E1 - E)) < 1e-11 * abs(float(E)) and float((F1 - F[k]).abs().max()) < 1e-11
    big = cell.clone()
    big[0] *= 2
    E2, F2 = D.Dispersion(PBE, big, torch.cat([Z, Z]))(torch.cat([x, x + cell[0]]))
    assert abs(float(E2 - 2 * E)) < 1e-10 * abs(float(E)) and float((F2 - torch.cat([F, F])).abs().max()) < 1e-10
    long = cell.clone()                               # the same lattice
    long[0] += 100 * cell[1]
    long[1] += 99 * long[0]
    slanted = cell.clone()                            # a film: where its third vector points is no matter
    slanted[2] += 1000 * cell[0] + 300 * cell[1]
    images = len(D.Dispersion(PBE, cell, Z)._list(x)[2])
    for same in (long, slanted):
        T = D.Dispersion(PBE, same, Z)
        E4, F4 = T(x)
        assert len(T._list(x)[2]) == images           # (as many looked at)
        assert abs(float(E4 - E)) < 1e-9 * abs(float(E)) and float((F4 - F).abs().max()) < 1e-9
    thin = torch.tensor([[10., -10., 0.], [0., 10., -10.], [-9.9, .1, 10.1]], dtype=torch.float64)     # (their sum is 0.2 A long)
    assert float(D._reduced(thin, (True,) * 3).norm(dim=1).min()) < .2
    assert torch.equal(D._reduced(cell, (False, False, True)), cell)
    monkeypatch.setattr(D, "CHUNK", 1001)
    monkeypatch.setattr(D, "BLOCK", 3)
    E3, F3 = D.Dispersion(PBE, cell, Z)(x)
    assert abs(float(E3 - E)) < 1e-12 * abs(float(E)) and float((F3 - F).abs().max()) < 1e-12


@pytest.mark.parametrize("block", [4, 128])
@pytest.mark.parametrize("periodic", [(True, True, False), (True, False, True), (True, True, True), (False, False, False)])
def test_list_against_the_package(periodic, block, monkeypatch):
    monkeypatch.setattr(D, "BLOCK", block)
    x, cell, Z = film(7, n=22, c=26.)
    big = cell.clone()
    big[0], big[1] = 2 * cell[0], 3 * cell[1] + cell[0]
    x = torch.cat([x + a * cell[0] + b * cell[1] for a in range(2) for b in range(3)])
    for reach in (5., 21.):
        P, S, w = D.half_pairs(x, big, reach, periodic)
        i, j, k = P.long()
        d = x[i] - x[j] - (w[i] - w[j]) - S[k]
        a, b, sh = build_pairs(x, big, reach, periodic)
        d1 = x[a] - x[b] - sh.to(x) @ big
        assert len(a) == 2 * len(i) > 0 and float(d.norm(dim=1).max()) < reach
        rows = [torch.cat([u[:, None].double(), v[:, None].double(), t.mul(1e6).round()], 1)
                for u, v, t in ((torch.cat([i, j]), torch.cat([j, i]), torch.cat([d, -d])), (a, b, d1))]
        order = [torch.unique(r + 0., dim=0) for r in rows]
        assert len(order[0]) == len(a) and float((order[0] - order[1]).abs().max()) <= 1.


def test_list_with_a_skin():
    x, cell, Z = film(3)
    p, g = dict(PBE, rc=40., rc_cn=25.), torch.Generator().manual_seed(0)
    kept = D.Dispersion(p, cell, Z, skin=.8)
    for step in range(60):
        x = x + .02 * torch.randn(x.shape, generator=g, dtype=torch.float64)
        E, F = kept(x)
        E1, F1 = D.Dispersion(p, cell, Z, skin=0.)(x)
        assert abs(float(E - E1)) < 1e-12 * abs(float(E)) and float((F - F1).abs().max()) < 1e-12
    assert 1 < kept.builds < 20
    x[2, 1] = math.nan
    with pytest.raises(ValueError, match="finite"):
        kept(x)


def test_through_the_cutoffs():
    cell = torch.diag(torch.tensor([90., 90., 60.], dtype=torch.float64))
    p, Z = D.settings(**PBE, rc=20., rc_cn=12.), torch.tensor([74, 34])
    T = D.Dispersion(p, cell, Z, (False, False, False))

    def at(r):
        E, F = T(torch.tensor([[0., 0., 0.], [r * D.BOHR, 0., 0.]], dtype=torch.float64))
        return float(E), float(F[1, 0])
    assert at(20.)[0] == 0. and at(20.5) == (0., 0.) and at(14.9)[0] < 0
    for r in (10., 12., 15., 20.):                    # the ends of both switches: no jump of the energy or of the force
        (e0, f0), (e1, f1) = at(r - 1e-6), at(r + 1e-6)
        scale = abs(at(9.)[1])
        assert abs(e1 - e0) < 3e-6 * scale and abs(f1 - f0) < 1e-4 * scale
    # the coordination number's cutoff alone: a carbon atom that sees another one exactly there, with radii that reach so far
    far = D.Dispersion(p, cell, [6, 6], (False,) * 3)
    far.rcov = far.rcov * 0 + 6.
    at = lambda r: far(torch.tensor([[0., 0., 0.], [r * D.BOHR, 0., 0.]], dtype=torch.float64))  # noqa: E731
    for r in (10., 11., 12.):
        (e0, f0), (e1, f1) = at(r - 1e-6), at(r + 1e-6)
        assert abs(float(e1 - e0) + 2e-6 * D.BOHR * float(f0[1, 0])) < 1e-11 and float((f1 - f0).abs().max()) < 1e-5
    assert float(abs(at(10.)[0] / at(12.)[0] - 1)) > .05


def test_neon_dimer():
    """Free neon atoms (coordination number 0 but for the pair's own tail): C6 = 6.2896 a.u., r2r4 = 2.21522516 of the
    published table; both beyond the reach of a second reference state."""
    r, t, C6 = 6.2, 2.21522516, 6.2896
    q = 3 * t * t
    f = PBE["a1"] * math.sqrt(q) + PBE["a2"]
    want = -C6 * (1 / (r ** 6 + f ** 6) + PBE["s8"] * q / (r ** 8 + f ** 8)) * HA
    cell = 200. * torch.eye(3, dtype=torch.float64)
    E, _ = D.Dispersion(PBE, cell, [10, 10], (False,) * 3)(torch.tensor([[0., 0., 0.], [0., 0., r * D.BOHR]], dtype=torch.float64))
    assert abs(float(E) / want - 1) < 1e-4


def test_against_abacus():
    """E_vdwD3 (Ry) and VDW FORCE (Ry / bohr) of ABACUS 3.8.3, d3_bj with PBE's parameters, its default cutoffs."""
    x, cell, Z = metal()
    mixed = [[-.093, 1.384, 6.246], [3.306, .769, 4.479], [1.101, 3.517, 5.942], [3.486, 1.947, 2.407], [5.162, 2.09, 3.907],
             [3.918, 3.692, 4.662], [-.824, 4.818, 5.557]]
    for x, cell, Z, E, F in (
            (mixed, [[6.1, .4, 0.], [-2.6, 5.7, 0.], [0., 0., 12.]], [74, 34, 22, 8, 1, 83, 52], -.0879785386,
             [[-.0000067667, -.0004769240, -.0012414420], [-.0000776431, -.0007211115, .0020104892],
              [.0007366072, -.0001950532, -.0011140477], [-.0000170270, .0001192138, -.0000353820],
              [.0015943464, -.0014573836, -.0006203039], [-.0020500402, .0021932690, .0018550036],
              [-.0001794767, .0005379895, -.0008543172]]),
            (x, cell, Z, -.1094279969,
             [[0., 0., .0057202265], [.0000001000, 0., .0007805543], [-.0000606394, 0., -.0059892284],
              [.0000605368, 0., -.0005115524]])):
        got = D.of_labels(PBE, x, cell, Z)
        assert abs(float(got[0]) / 13.605698 / E - 1) < 1e-6
        assert float((got[1] * .5291772 / 13.605698 - torch.tensor(F, dtype=torch.float64)).abs().max()) < 1e-8


def test_term_in_a_graph():
    x, cell, Z = film(4)
    T = D.Dispersion(PBE, cell, Z)
    E, F = T(x)
    y = x.clone().requires_grad_()
    U = 2. * T.term(y) + (y ** 2).sum()
    for _ in range(2):
        g, = torch.autograd.grad(U, y, retain_graph=True)
        assert float((g - (2 * x - 2 * F)).abs().max()) < 1e-13
    assert float(T.term(y).detach()) == float(E)
    for e in (lambda: T.term(y), lambda: T.term(y) + (y ** 2).sum()):
        with pytest.raises(RuntimeError, match="first derivatives"):
            torch.autograd.grad(e(), y, create_graph=True)
    z = x.float().requires_grad_()
    g, = torch.autograd.grad(T.term(z), z)
    assert T.term(z).dtype == torch.float64 and g.dtype == torch.float32 and float((g + F).abs().max()) < 1e-5
    for bad, why in ((dict(Z=torch.full((7,), 95)), "elements"), (dict(Z=Z + .5), "elements"), (dict(skin=-1.), "skin"),
                     (dict(params=dict(PBE, a1=-3., a2=5.)), "damping")):
        with pytest.raises(ValueError, match=why):
            D.Dispersion(**dict(dict(params=PBE, cell=cell, Z=Z), **bad))
    D.Dispersion(dict(PBE, a1=-.0952), cell, Z)       # (a published set has a negative a1)


def sample(name, **numerics):
    return dict(id="s0", theory=name, numerics=numerics)


def test_names_and_settings():
    assert theory.split("default" + NAME) == ("default", PBE) and theory.split("pbe" + NAME + "+soc") == ("pbe+soc", PBE)
    assert theory.split("pbe" + NAME.replace("]", ";vdw_abc=0]")) == ("pbe", PBE)
    for stays in ("pbe", "pbe+d3_bj", "pbe+d3_bj[vdw_s8=0.7875]", "pbe" + NAME.replace("d3_bj", "d3_0"), "pbe+d4",
                  "pbe" + NAME.replace("]", ";vdw_abc=1]"), "default+d2[vdw_s6=0.75;vdw_c6_file=c6.txt]",
                  "pbe" + NAME.replace("vdw_s6=1", "vdw_s6=default")):
        assert theory.split(stays) == (stays, None) and D.of_sample(sample(stays)) is None
    S = [sample(n, ecutwfc="100") for n in ("default", "default" + NAME, "default+soc" , "default+d2")]
    assert theory.level_names(S) == ["default", "default+d2", "default+soc"]
    theory.set_levels(S, dict(levels=3, level_names=theory.level_names(S)))
    assert [s["level"] for s in S] == [0, 0, 2, 1]
    theory.set_levels(S[:2], dict(levels=2, level_names=["default", "default" + NAME]))       # a model that has it as a level
    assert [s["level"] for s in S[:2]] == [0, 1] and [s["known_as"] for s in S[:2]] == ["default", "default" + NAME]
    old = theory.set_levels([sample("default" + NAME), sample("pbe" + NAME + "+soc")], dict(levels=2))      # from before the names
    assert [(s["level"], s["known_as"]) for s in old] == [(0, "default"), (1, "pbe+soc")]
    assert theory.numerics(dict(vdw_method=["d3_bj"], vdw_s8=["0.7875"], vdw_cutoff_width2=["0.05"])) == dict(vdw_cutoff_width2="0.05")
    odd = "pbe" + NAME.replace("4.4407", "4.44.07")
    assert theory.split(odd) == (odd, None)
    assert [bool(theory.DISPERSED.search(n)) for n in ("pbe+d3_bj", "pbe+d3_0[vdw_s6=1]", "pbe+d2+soc", "pbe", "pbe+dmft")] == [1, 1, 1, 0, 0]
    two = [sample("pbe"), sample("pbe" + NAME, vdw_cutoff_radius="95")]
    assert theory.notes(two) == []                    # (the frame without dispersion has no cutoff to differ in)
    two[0]["numerics"] = dict(ecutwfc="60")
    assert len(theory.notes(two)) == 1

    assert D.of_sample(sample("pbe" + NAME)) == D.settings(**PBE) == dict(method="d3_bj", **PBE, rc=95., rc_cn=40.)
    got = D.of_sample(sample("pbe" + NAME, vdw_cutoff_radius="30", vdw_radius_unit="a", vdw_cn_thr="25", vdw_cn_thr_unit="bohr"))
    assert abs(got["rc"] - 30 / D.BOHR) < 1e-12 and got["rc_cn"] == 25.
    for k, v in (("vdw_cutoff_type", "period"), ("vdw_cutoff_width2", "0.05")):
        with pytest.raises(ValueError, match=f"{k}.*taken|{k}.*radius"):
            D.of_sample(sample("pbe" + NAME, **{k: v}))
    assert D.parse("s8=0.7875, a1=0.4289,a2=4.4407") == D.settings(**PBE) == D.parse(D.text(D.settings(**PBE)))
    angstrom = D.of_sample(sample("pbe" + NAME, vdw_radius_unit="a", vdw_cn_thr_unit="a", vdw_cn_thr="default"))
    assert abs(angstrom["rc"] - 95 / D.BOHR) < 1e-9 and abs(angstrom["rc_cn"] - 40 / D.BOHR) < 1e-9     # (the unit of the defaults too)
    fine = D.settings(1 / 3, .1 + .2, .4, 4., rc=5.0000000001)
    assert D.parse(D.text(fine)) == fine and D.text(PBE) == D.text(D.settings(**PBE)) and D.text(None) == "none"
    for bad in ("pbe", "s6=1,s8=1,a1=1", "s8=1,a1=1,a2=1,a3=2", "s8=x,a1=1,a2=1", "s8=1,a1=0,a2=0", "s8=1,a1=.4,a2=4,rc=1"):
        with pytest.raises(ValueError, match="dispersion"):
            D.parse(bad)


INPUT = """INPUT_PARAMETERS
gate_flag 1
zgate 0.8
efield_flag 1
dip_cor_flag 1
efield_dir 2
efield_pos_max 0.8
efield_pos_dec 0.08
efield_amp 0
block 1
block_down 0.75
block_up 0.85
block_height 0.2
smearing_method fd
smearing_sigma 0.01
"""


def write(root, sid, x, c, Z, E, F, extra="", split="train"):
    for d in ("tables/detail", "tables/arrays", f"in/{sid}"):
        (root / d).mkdir(parents=True, exist_ok=True)
    (root / f"in/{sid}/INPUT").write_text(INPUT + extra)
    q, nz = np.array([-.15, 0., .15]), 120
    k = np.array([[a, b, l] for a in (-1, 0, 1) for b in (-1, 0, 1) for l in (-1, 0, 1)])
    plane = np.zeros((3, nz))
    b = bd.from_abacus(root / f"in/{sid}/INPUT", float(c[2, 2]))
    mu = np.array([-4.6, -4.5, -4.4])
    np.savez(root / f"tables/arrays/{sid}.npz", x=x, c=c, Z=Z, q=q, mu=mu, E=E, F=F, plane=plane, cube=np.zeros((3, len(k)), complex),
             k=k, fermi=mu + bd.gate_reference(plane[1], float(c[2, 2]), b), nelec=100. + q)
    meta = dict(natoms=len(Z), soc=False, split=split, material="toy")
    detail = dict(id=sid, meta=meta, points=[dict(state="z", point=f"in/{sid}")])
    (root / f"tables/detail/{sid}.json").write_text(json.dumps(detail))


def test_labels(tmp_path):
    x, c, Z = film(5)
    g = np.random.default_rng(1)
    E, F = -100. + g.normal(size=3), g.normal(size=(3, len(Z), 3))
    write(tmp_path, "T000", x, c, Z, E, F)
    Ed, Fd = D.of_labels(D.settings(**PBE), x, c, Z)
    write(tmp_path, "T001", x, c, Z, E + float(Ed), F + Fd.numpy(), "vdw_method d3_bj\nvdw_s6 1.0\nvdw_s8 0.7875\nvdw_a1 0.4289\nvdw_a2 4.4407\n")
    S = dd.load(tmp_path)
    assert [s["theory"] for s in S] == ["default", "default" + NAME]
    torch.manual_seed(0)
    lock = ChargeLock(levels=1, level_names=theory.level_names(S)).double().requires_grad_(False)
    assert lock.config["level_names"] == ["default"]
    theory.set_levels(S, lock.config)
    a, b = (frame_tensors(s, lock, torch.device("cpu"), rc=6.) for s in S)
    assert abs(float(a["E"] - b["E"])) < 1e-10 and float((a["F"] - b["F"]).abs().max()) < 1e-12
    assert a["dispersion"] is None and b["dispersion"] == D.settings(**PBE) and group_of(a) == group_of(b) == "toy/default"
    assert abs(float((b["E_rest"] - a["E_rest"])[0]) - float(Ed)) < 1e-10
    assert float((b["F_rest"] - a["F_rest"] - Fd).abs().max()) < 1e-10


def run(module, *args):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2")
    r = subprocess.run([sys.executable, "-m", f"ictc_volth.charge_lock.{module}", *map(str, args)], env=env, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert r.returncode == 0, r.stdout[-3000:]
    return r.stdout


def test_from_training_to_md(tmp_path):
    pytest.importorskip("ase")
    g, line = np.random.default_rng(2), D.text(D.settings(**PBE))
    with_d3 = "vdw_method d3_bj\nvdw_s6 1.0\nvdw_s8 0.7875\nvdw_a1 0.4289\nvdw_a2 4.4407\n"
    for k in range(5):                                # (T004: validation)
        x, c, Z = film(10 + k, n=5, Zs=(83, 52))
        write(tmp_path / "data", f"T00{k}", x, c, Z, -20. + .01 * g.normal(size=3), .1 * g.normal(size=(3, 5, 3)), with_d3 if k % 2 == 0 else "",
              "validation" if k == 4 else "train")
    torch.manual_seed(0)
    lock = ChargeLock(levels=1, level_names=["default"]).double()
    torch.save(dict(model=lock.state_dict(), config=lock.config, dtype="float64"), tmp_path / "lock.pt")
    out = run("short_training", "--root", tmp_path / "data", "--lock", tmp_path / "lock.pt", "--out", tmp_path / "head", "--epochs", 2,
              "--batch", 2, "--warmup", 1, "--dtype", "float64", "--levels", "default")       # (the lock's name takes in both)
    record = [{line: 2, "none": 2}]
    assert "dispersion taken off" in out and "stays in the labels" not in out
    head, ck = load_short(tmp_path / "head/last.pt")  # (frames.json: of the last epoch)
    assert ck["dispersion"] == record == head.dispersion == json.loads((tmp_path / "head/config.json").read_text())["dispersion"]

    # its error against the DFT of the validation frame, with everything added back
    s = theory.set_levels([dd.load_sample(tmp_path / "data", "T004")], lock.config)[0]
    lock.requires_grad_(False)
    pot = md.Potential(lock, head, s["c"], s["Z"], bd.Boundary.from_dict(s["boundary"]), tol=1e-11)
    assert pot.disp.p == D.settings(**PBE) and md.Potential(lock, head, s["c"], s["Z"], pot.bd, disp=None).disp is None
    E0 = float(D.of_labels(PBE, s["x"], s["c"], s["Z"])[0]) - float(pot.disp(torch.as_tensor(s["x"]))[0])      # (the conventions' difference)
    err = [1e3 * (pot(torch.as_tensor(s["x"]), nx=float(q))["U"] + E0 - e) / 5 for q, e in zip(s["q"], s["E"])]
    log = json.loads((tmp_path / "head/frames.json").read_text())
    log = log["validation"]["T004"]
    assert log["dispersion"] == line and np.abs(np.subtract(err, log["state_E_meV_atom"])).max() < 1e-5

    # the MD: the term by default, none if so asked; a state continued with it and without
    np.savez(tmp_path / "init.npz", x=s["x"], c=s["c"], Z=s["Z"])
    (tmp_path / "b.json").write_text(json.dumps(s["boundary"]))
    common = ("--lock", tmp_path / "lock.pt", "--short", tmp_path / "head/last.pt", "--boundary", tmp_path / "b.json", "--n", 0,
              "--dt", .2, "--steps", 3, "--print-every", 0)
    out = run("md", *common, "--init", tmp_path / "init.npz", "--T0", 100, "--out", tmp_path / "a")
    assert f"dispersion added: {line}" in out and str(np.load(tmp_path / "a/state.npz")["dispersion"]) == line
    trace = lambda d: [json.loads(t) for t in (tmp_path / d / "trace.jsonl").read_text().splitlines()]  # noqa: E731
    out = run("md", *common, "--init", tmp_path / "a/state.npz", "--out", tmp_path / "b")
    assert "anew" not in out and abs(trace("b")[0]["H"] - trace("a")[-1]["H"]) < 1e-5
    out = run("md", *common, "--init", tmp_path / "a/state.npz", "--dispersion", "none", "--out", tmp_path / "c")
    assert "dispersion added: none" in out and "start anew" in out and abs(trace("c")[0]["H"] - trace("a")[-1]["H"]) > .1

    # a state from before the term names none: with the term H starts anew, without it goes on
    old = {k: v for k, v in np.load(tmp_path / "c/state.npz").items() if k != "dispersion"}
    np.savez(tmp_path / "old.npz", **old)
    assert set(md.continue_from(tmp_path / "old.npz", "nx", PBE)[0]["carry"]) <= {"rng"}
    assert md.continue_from(tmp_path / "old.npz", "nx", None, head.smooth_A)[0]["carry"]["H0"] == float(old["H0"])
    assert set(md.continue_from(tmp_path / "old.npz", "nx")[0]["carry"]) <= {"rng"}          # another neutral part of the lock


def test_md(capsys):
    pytest.importorskip("ase")
    x, c, Z = film(6, n=6, Zs=(83, 52))
    b = bd.Boundary(bd.DipoleLayer(19.2, 1.2), (bd.Sheet(19.2),), (bd.Barrier(((18.2, 0.), (19.2, 2.7), (19.2, 1.3), (20.2, 0.))),))
    torch.manual_seed(0)
    lock = ChargeLock(levels=1, level_names=["pbe"]).double().requires_grad_(False)
    head = ShortRange(levels=1, e_ref=[-3.], level_names=["pbe"]).double().requires_grad_(False)
    Ed, Fd = D.Dispersion(PBE, c, Z)(x)
    without, with_ = (md.Potential(lock, head, c, Z, b, tol=1e-11, disp=d) for d in (None, D.settings(**PBE)))
    for kw in (dict(mu=-4.6), dict(nx=.1)):
        s, t = without(x, **kw), with_(x, **kw)
        for k in ("U", "short"):
            assert abs(t[k] - s[k] - float(Ed)) < 1e-9
        assert float((t["F"] - s["F"] - Fd).abs().max()) < 1e-9 and abs(t["n"] - s["n"]) < 1e-9 and abs(t["mu"] - s["mu"]) < 1e-9
    s, t = md.at_charge(without.parts(x), .2), md.at_charge(with_.parts(x), .2)
    assert abs(t["U"] - s["U"] - float(Ed)) < 1e-9 and float((t["F"] - s["F"] - Fd).abs().max()) < 1e-9

    one, none = D.text(D.settings(**PBE)), "none"
    of = lambda asked=None, level=None, saved=None: md.dispersion_of(asked, level, 0, lock, saved)  # noqa: E731
    assert of() is None and of(saved=[{none: 4}]) is None and of(saved=[{none: 4, one: 9}]) == of(one) == D.settings(**PBE)
    assert of("none", saved=[{one: 9}]) is None and of(level="pbe", saved=[{one: 9}]) == D.settings(**PBE)
    assert md.level_of("pbe" + NAME, lock) == 0 and of(level="pbe" + NAME) == D.settings(**PBE) and of(level="0") is None
    near = D.settings(**PBE, rc=60.)                  # the labels' own cutoffs, where the name asked for has their parameters
    assert of(level="pbe" + NAME, saved=[{D.text(near): 9, none: 1}]) == near
    capsys.readouterr()
    assert of(level="pbe" + NAME, saved=[{one.replace("4.4407", "4.5"): 9}]) == D.settings(**PBE) and "note: --level" in capsys.readouterr().out
    two = [{one: 9, one.replace("4.4407", "4.5"): 2}]
    with pytest.raises(SystemExit, match="several"):
        of(saved=two)
    head.dispersion = two
    with pytest.raises(ValueError, match="several"):
        md.Potential(lock, head, c, Z, b)
    named = ChargeLock(levels=2, level_names=["pbe", "pbe" + NAME])       # a lock, and a head, that have it in a level of their own
    assert md.level_of("pbe" + NAME, named) == 1 and md.dispersion_of(None, "pbe" + NAME, 1, named, None) is None
