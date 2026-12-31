"""Checks of the neutral film's long-range energy (lock.LockFrame.long_range) and of the total energy that it is a part of: CPU,
float64, toy films, randomised weights. Every test prints what it measured (pytest -s). Both kinds of lock unless said.

  1 the smooth operator against the full one with Gaussians of that width; two charges far below the width's reach: no self-energy
  2 the energy against that of the columns, also as a sum over the reciprocal lattice; forces against differences; the energy's
    error is of second order in the solver's; no states at the neutral level (a wide gap, cold)
  3 the short-range head's reference (short_training.lock_reference): the neutral state has the long-range energy, the charged
    ones what they had above the neutral; forces against differences; rows without the neutral state
  4 Potential: forces against differences at fixed mu, fixed n, n = 0, another smearing, after a circuit's step; at the labels'
    smearing the reference's energy; mu, n and k those of the lock alone; dU/dn = mu; float32 against float64, a failed
    float32 solve of the long-range part, at the start and later; how many states are solved; a head without the entry: as before
  5 conservation: fixed mu, a ramp of the charge through 0, the circuit; the error falls as dt^2
  6 command lines: training by default and with --smooth none, the checkpoint, the MD's energy against frames.json, a state
    continued with the same head and with one of another width
"""
import json
import math

import numpy as np
import pytest
import torch

from ictc_volth.charge_lock import boundary as bd
from ictc_volth.charge_lock import dft_labels as dd
from ictc_volth.charge_lock import md, theory
from ictc_volth.charge_lock.filling import FillFrame, FillingError
from ictc_volth.charge_lock.lock import LockFrame, PcgError
from ictc_volth.charge_lock.short_range import load_short
from ictc_volth.charge_lock.short_training import lock_reference
from ictc_volth.charge_lock.slab_electrostatics import ANG, HA, Slab
from test_charge_lock_dispersion import film as random_film, run as command, write
from test_charge_lock_filling import FILL, film  # noqa: F401  (film: the fixture)
from test_charge_lock_filling import model as plain_model
from test_charge_lock_filling_md import LABELS, LOW, Toy, col, conserved, drift, say

F64 = torch.float64
W = 2.5                                                # A


@pytest.fixture(autouse=True)
def float64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(F64)
    yield
    torch.set_default_dtype(old)


def model(filling=None, scale=1., gap=.4, polar=20.):
    """A lock with dipoles of the size found in water and oxides, 0.1 to 1 e bohr, and at 0.136 eV charges in the neutral film."""
    m = plain_model(filling, scale=scale, gap=gap)
    with torch.no_grad():
        m.zeta.weight.mul_(polar)
    return m


def differences(energy, x, F, moves=((0, 0), (2, 2), (4, 1), (9, 2)), h=1e-4):
    """Largest error of the forces F (N, 3) against central differences of energy(positions)."""
    worst = 0.
    for a, d in moves:
        e = []
        for s in (h, -h):
            y = x.clone()
            y[a, d] += s
            e.append(float(energy(y)))
        worst = max(worst, abs(float(F[a, d]) + (e[0] - e[1]) / (2 * h)))
    return worst


# ---- 1 operator
def test_operator(film):
    x, cell, _, bnd = film
    s = torch.full((len(x),), W / ANG)
    y = torch.randn(3, 4 * len(x), generator=torch.Generator().manual_seed(0))
    full, smooth = Slab(x, cell, s, bnd, rcut_A=30.), Slab(x, cell, s, bnd, smooth_A=W)
    a, b = full.apply(y), smooth.apply(y)
    say(f"operator, relative: {float((a - b).abs().max() / a.abs().max()):.1e}; meshes {full.K} {smooth.K}")
    assert float((a - b).abs().max() / a.abs().max()) < 1e-9 and len(smooth.pi) == 0
    narrow = Slab(x, cell, s / 5, bnd, smooth_A=W)     # the atoms' own widths: in the dipole correction's moment alone
    assert torch.equal(narrow._mesh(y.view(3, 4, -1)), smooth._mesh(y.view(3, 4, -1)))
    with pytest.raises(ValueError, match="smooth_A"):
        Slab(x, cell, s, bnd, smooth_A=0.)
    with pytest.raises(ValueError, match="too short"):
        Slab(x, cell, s, bnd, rcut_A=3.)


def test_pair():                                      # two charges, a charge and a dipole: erf(r / 2w) / r and no more
    c, w, bnd = torch.tensor([[60., 0, 0], [12., 58., 0], [0, 0, 60.]]), W / ANG, bd.Boundary(bd.DipoleLayer(50., 2.), (bd.Sheet(50.),), ())
    middle = torch.tensor([30., 30., 20.])
    for d in (.02, .5, 4., 9.):
        x = torch.stack([middle, middle + d * torch.tensor([.6, .8, 0.])])
        S, r = Slab(x, c, torch.full((2,), .5), bnd, smooth_A=W), d / ANG
        y = torch.zeros(8)
        y[0], y[1] = 1., -1.
        y[3] = .7                                      # (a dipole along x on the second atom)
        f, df = math.erf(r / (2 * w)) / r, (math.exp(-(r / (2 * w)) ** 2) / (math.sqrt(math.pi) * w) - math.erf(r / (2 * w)) / r) / r
        want = HA * (-f + .7 * .6 * df)
        own = HA / math.sqrt(math.pi) * (1 / w + .49 / (12 * w ** 3))
        got = float(S.energy(y)) - own
        far = 8 * HA / S.V * (r + .7) ** 2             # (the images of the pair's dipole)
        say(f"{d} A: {got:+.6f} eV, erf(r / 2w) / r {want:+.6f}")
        assert abs(got - want) < far + 1e-8


# ---- 2 energy and forces
@pytest.mark.parametrize("filling", [None, FILL, LOW])
def test_energy(film, filling):
    x, cell, Z, bnd = film
    m = model(filling)

    def frame(y, tol=1e-12):
        return m.frame(y, cell, Z, bnd, level=1, tol=tol)
    y = x.clone().requires_grad_()
    fr = frame(y)
    e = fr.long_range(W, tol=1e-11)
    F = -torch.autograd.grad(e, y)[0]
    Y = fr.solve()[:1].double() if filling is None else fr.filling.columns(fr.filling.solve(n=torch.zeros(1), tol=1e-11)).detach()
    q, p, w = Y[0, 0], Y[0, 1:], W / ANG
    S = Slab(x, cell, torch.full((len(x),), w), bnd, rcut_A=30.)
    own = HA / math.sqrt(math.pi) * float(q.square().sum() / (2 * w) + p.square().sum() / (12 * w ** 3))
    narrow = Slab(x, cell, fr.P["sigma"].detach(), bnd, smooth_A=W)._moment(Y)
    saw = .5 * HA * S.alpha * float(narrow ** 2 - S._moment(Y) ** 2)         # (the moment keeps the atoms' own widths)
    want = float(S.energy(Y.reshape(1, -1))) - own + saw
    G = torch.stack(torch.meshgrid(*[torch.arange(-k, k + 1.) for k in (6, 6, 18)], indexing="ij"), -1).reshape(-1, 3)
    G = 2 * math.pi * G[(G != 0).any(1)] @ torch.linalg.inv(cell / ANG).T       # the sum over the reciprocal lattice, written out
    wave = torch.exp(-1j * (G @ (x / ANG).T)) * torch.exp(-.5 * w * w * G.square().sum(1))[:, None]
    rho = (wave * torch.complex(q.expand(len(G), -1), -G @ p)).sum(1)
    direct = .5 * HA * float((4 * math.pi / (S.V * G.square().sum(1)) * rho.abs().square()).sum() + S.alpha * narrow ** 2) - own
    with torch.no_grad():
        plain = float(frame(x).long_range(W, tol=1e-11))
    worst = differences(lambda z: frame(z).long_range(W, tol=1e-11), x, F)
    say(f"{'quadratic' if filling is None else filling}: E_lr {float(e):+.6f} eV (off by {float(e) - want:.1e}, without gradients "
        f"{plain - want:.1e}, the written-out sum {direct - want:.1e}), largest force {float(F.abs().max()):.3f}, against differences {worst:.1e} eV / A; charges up to "
        f"{float(q.abs().max()):.1e} e, dipoles {float(p.abs().max()):.2f} e bohr; net force {float(F.sum(0)[:2].abs().max()):.0e}")
    assert abs(float(e) - want) < 1e-8 and abs(plain - want) < 1e-8 and abs(direct - want) < 1e-7 and worst < 1e-6
    assert float(F.sum(0)[:2].abs().max()) < 1e-8 and float(F.abs().max()) > 1e-3 and .1 < float(p.abs().max()) < 3.
    for loose in ((1e-3, 1e-4) if filling is None else (3e-2, 1e-2)):     # a loosely solved state: what is left is of second order
        fr = frame(x, loose)
        st = None if filling is None else fr.filling.solve(n=torch.zeros(1), tol=loose)
        Y = (fr.solve()[:1] if st is None else fr.filling.columns(st)).detach()
        narrow = Slab(x, cell, fr.P["sigma"], bnd, smooth_A=W)
        own = HA / math.sqrt(math.pi) * float(Y[0, 0].square().sum() / (2 * w) + Y[0, 1:].square().sum() / (12 * w ** 3))
        first = abs(float(narrow.energy(Y.reshape(1, -1))) - own - want)
        fr.tol = 1e-12
        second = abs(float(fr.long_range(W, Y if st is None else (fr.filling, st), tol=1e-11)) - want)
        say(f"  solved to {loose:g}: energy off by {second:.1e} eV, without the correction {first:.1e}")
        with torch.no_grad():
            plain = float(fr.long_range(W, Y if st is None else (fr.filling, st), tol=1e-11))
        assert second < .1 * first + 1e-9 and first > 1e-7 and abs(abs(plain - want) - second) < 1e-10


def test_cold_gap(film):                               # no states at all at the neutral film's level: the dipoles alone answer
    x, cell, Z, bnd = film
    m = model(dict(smear=.0005, reach=6.), gap=3.)
    y = x.clone().requires_grad_()
    fr = m.frame(y, cell, Z, bnd, level=1)
    st = fr.filling.solve(n=torch.zeros(1), tol=1e-11)
    F = -torch.autograd.grad(fr.long_range(W, (fr.filling, st), 1e-11), y)[0]
    worst = differences(lambda z: m.frame(z, cell, Z, bnd, level=1).long_range(W, tol=1e-11), x, F)
    say(f"states at the level: {float(fr.filling.dnu(st.u).sum()):.1e}; forces up to {float(F.abs().max()):.3f}, against differences {worst:.1e}")
    assert float(fr.filling.dnu(st.u).sum()) == 0. and worst < 1e-6 and float(F.abs().max()) > 1e-3
    n, R = torch.tensor([0., .05]), torch.randn(2, 4, len(x), generator=torch.Generator().manual_seed(4))

    def loss(z):                                       # on the charges and dipoles of a row without such states and one with
        f = m.frame(z, cell, Z, bnd, level=1).filling
        s = f.solve(n=n, tol=1e-11)
        return f, s, (R * f.columns(s)).sum()
    f, s, l = loss(y)
    s2 = f.implicit(s, *torch.autograd.grad(l, (s.u, s.p), retain_graph=True), tol=1e-11)
    states = f.dnu(s.u).sum(1)
    worst = differences(lambda z: loss(z)[2], x, -torch.autograd.grad(l + s2, y)[0])
    say(f"two rows, states at the level {states.tolist()}: a loss on charges and dipoles against differences {worst:.1e}")
    assert float(states[0]) == 0. < float(states[1]) and worst < 1e-6
    with pytest.raises(FillingError, match="no density of states"):
        fr.filling.implicit(st, torch.zeros_like(st.u), torch.zeros_like(st.p), torch.ones_like(st.lam))


# ---- 3 the labels' reference
@pytest.mark.parametrize("filling", [None, FILL])
def test_reference(film, filling):
    x, cell, Z, bnd = film
    m, qs = model(filling), [-.15, 0., .15]
    ref = lambda y, q=qs, w=W: lock_reference(m, y, cell, Z, bnd, 1, q, 1e-11, w)  # noqa: E731
    E, F, info = ref(x)
    E0, F0, info0 = ref(x, w=None)
    lr = float(m.frame(x, cell, Z, bnd, level=1, tol=1e-12).long_range(W, tol=1e-11))
    assert not E.requires_grad and not F.requires_grad and abs(float(E[1]) - lr) < 1e-9
    assert float(((E - E[1]) - (E0 - E0[1])).abs().max()) < 1e-9 and float(((F - F[1]) - (F0 - F0[1])).abs().max()) < 1e-8
    assert np.allclose(info.get("mu", info.get("m")), info0.get("mu", info0.get("m")), atol=1e-12)
    for k in range(3):
        worst = differences(lambda y: ref(y)[0][k], x, F[k], ((0, 2), (5, 0)))
        say(f"{filling}, q {qs[k]:+.2f}: E_lock {float(E[k]):+.5f} (whole {float(E0[k]):+.5f}); forces against differences {worst:.1e}")
        assert worst < 2e-6
    one, G, _ = ref(x, [.15])                          # (a trajectory frame: one charge, not 0)
    assert abs(float(one[0] - E[2])) < 1e-9 and float((G[0] - F[2]).abs().max()) < 1e-8


# ---- 4 the MD's energy
def toy(filling, smooth=W):
    t = Toy(filling or LOW)
    t.lock = model(filling, scale=1.25, gap=1.7, polar=3.)       # (the gap: Toy's)
    t.sr.smooth_A = smooth
    return t


@pytest.mark.parametrize("filling,T", [(None, None), (LOW, None), (LABELS, None), (LABELS, .025)])
def test_potential(filling, T):
    t, old = toy(filling), toy(filling, None)
    kw = dict(tol=1e-11, smear=T)
    U, whole = (lambda y, u=u, **k: u.pot(**kw)(y, **k) for u in (t, old))
    mu0 = whole(t.x, nx=0.)["mu"]
    for c in (dict(mu=mu0 + .5), dict(mu=mu0 + .1), dict(nx=.01), dict(nx=0.)):
        s, w = U(t.x, **c), whole(t.x, **c)
        worst = differences(lambda y: U(y, **c)["U"], t.x, s["F"])
        say(f"{c}: n {s['n']:+.5f} mu {s['mu']:.4f}, neutral part {s['lock'] - w['lock']:+.4f} eV more, forces against differences {worst:.1e}")
        assert worst < 1e-6 and abs(s["n"] - w["n"]) < 1e-9 and abs(s["mu"] - w["mu"]) < 1e-8 and s["k"] == w["k"]
        assert s["short"] == w["short"] and s["m"] == w["m"]
    a, b, c = (U(t.x, nx=n) for n in (.0099, .01, .0101))
    assert abs((c["U"] - a["U"]) / 2e-4 - b["mu"]) < 1e-4 * (1 + abs(b["mu"]))
    zero = U(t.x, nx=0.)
    near = U(t.x, nx=1e-9)                             # (n = 0 takes a shortcut)
    assert abs(zero["U"] - near["U"]) < 1e-6 and float((zero["F"] - near["F"]).abs().max()) < 1e-6
    lab = lambda n: lock_reference(t.lock, t.x, t.cell, t.Z, t.bnd, 1, [n], 1e-11, W)  # noqa: E731
    E, F, _ = lab(0.)
    assert abs(zero["lock"] - float(E[0])) < 2e-6      # neutral: the reference, whatever the smearing (es_tol 1e-6 here)
    if T is None:
        E, F, _ = lab(.01)
        alone = md.Potential(t.lock, None, t.cell, t.Z, t.bnd, level=1, tol=1e-11)
        alone.smooth_A = W
        s = alone(t.x, nx=.01)
        assert abs(s["U"] - float(E[0])) < 1e-8 and float((s["F"] - F[0]).abs().max()) < 1e-8
    if filling is None:
        p = t.pot(**kw).parts(t.x)
        q, s = md.at_charge(p, .01), U(t.x, nx=.01)
        assert abs(q["U"] - s["U"]) < 1e-9 and float((q["F"] - s["F"]).abs().max()) < 1e-9
    else:
        s = t.pot(**kw).filled(t.x, step=(0., mu0 + .8, .8, mu0 + .8, 200., .5, 1e-9))
        f = U(t.x, nx=s["n"])
        assert float((s["F"] - f["F"]).abs().max()) < 1e-8 and abs(s["U"] - f["U"]) < 1e-9


def test_solves(monkeypatch):                          # what one evaluation solves: at n = 0 one state is enough
    calls, real = [], FillFrame.solve
    monkeypatch.setattr(FillFrame, "solve", lambda f, *a, **k: calls.append(1) or real(f, *a, **k))
    for filling, T, smooth, at0, else_ in ((LABELS, None, W, 1, 2), (LABELS, .025, W, 2, 3), (LABELS, None, None, 1, 1), (LABELS, .025, None, 3, 3)):
        t = toy(filling, smooth)
        for kw, want in ((dict(nx=0.), at0), (dict(nx=.01), else_), (dict(mu=-4.), else_)):
            calls.clear()
            t.pot(smear=T)(t.x, **kw)
            assert len(calls) == want, (T, smooth, kw)
    t, its, solver = toy(None), {}, LockFrame._solver  # quadratic: both solves start from the last positions
    mu = t.pot()(t.x, nx=0.)["mu"]

    def count(fr, r, key=None, tol=None):
        before = fr.iterations
        z = solver(fr, r, key, tol)
        its.setdefault(key, []).append(fr.iterations - before)
        return z
    monkeypatch.setattr(LockFrame, "_solver", count)
    t.run(.5, 12, mu=mu, pot=t.pot(tol=1e-6))
    say(f"quadratic, iterations: {its}")
    for k in ("forward", "long_range"):
        assert len(its[k]) == 13 and max(its[k][4:]) < .7 * its[k][0]
    pot = t.pot(tol=1e-6)                              # a slot that older positions lack (the term switched on later)
    pot.smooth_A = None
    for k in range(5):
        pot(t.x + .002 * k, mu=mu)
        pot.smooth_A = W if k else None


@pytest.mark.parametrize("filling,later", [(None, False), (LOW, False), (None, True), (LOW, True)])
def test_float32(filling, later, monkeypatch):
    t = toy(filling)
    ref = t.pot(tol=1e-11)
    mu = ref(t.x, nx=0.)["mu"] + .5
    for c in (dict(mu=mu), dict(nx=0.)):
        single = t.pot(tol=1e-6, es_dtype=torch.float32)
        a, b = ref(t.x, **c), single(t.x, **c)
        say(f"{filling} {c}: float32 off by {abs(a['U'] - b['U']):.1e} eV, {float((a['F'] - b['F']).abs().max()):.1e} eV / A")
        assert single.es_dtype == torch.float32 and abs(a["U"] - b["U"]) < 1e-4 and float((a["F"] - b["F"]).abs().max()) < 1e-4
    real, tried = LockFrame.long_range, []

    def fails(fr, *args, **k):
        tried.append(fr.cdt)
        if fr.cdt == torch.float32:
            raise PcgError("as a solve that does not converge")
        return real(fr, *args, **k)
    monkeypatch.setattr(LockFrame, "long_range", fails)
    pot = t.pot(tol=1e-10, es_dtype=torch.float32)
    if later:                                          # with the starts of earlier positions at hand
        monkeypatch.setattr(LockFrame, "long_range", real)
        for k in range(4, 0, -1):
            assert pot(t.x + .002 * k, mu=mu) and pot.es_dtype == torch.float32
        monkeypatch.setattr(LockFrame, "long_range", fails)
    s = pot(t.x, mu=mu)
    a = ref(t.x, mu=mu)
    assert pot.es_dtype == torch.float64 and "float64" in pot.note and tried[0] == torch.float32 and torch.float64 in tried
    assert abs(s["U"] - a["U"]) < 1e-8 and float((s["F"] - a["F"]).abs().max()) < 1e-7


def test_old_head(monkeypatch):
    for filling in (None, LOW):
        t, old = toy(filling), toy(filling, None)
        del old.sr.smooth_A                            # a head made before the entry
        monkeypatch.setattr(LockFrame, "long_range", None)
        E, F, _ = lock_reference(old.lock, t.x, t.cell, t.Z, t.bnd, 1, [.01], 1e-11)
        s = old.pot(tol=1e-11, es_tol=None)(t.x, nx=.01)
        assert old.pot().smooth_A is None and abs(s["lock"] - float(E[0])) < 1e-8
        monkeypatch.undo()
        assert abs(t.pot()(t.x, nx=.01)["lock"] - s["lock"]) > 1e-3


# ---- 5 conservation
@pytest.mark.parametrize("filling", [LOW, LABELS])
def test_conservation_filling(filling):
    t = toy(filling)
    mu0 = t.neutral()
    assert 3.5 < conserved(t, dict(mu=mu0 + .5)) < 4.5
    if filling is LOW:
        conserved(t, dict(n="linear:0=-.0101,30=.0099"))
        conserved(t, dict(source=f"linear:0={mu0 - .8},5={mu0 - .8},5={mu0 + .8}", resistance=15. / t.band_C()))


def test_conservation_smearing():
    t = toy(LABELS)
    mu = t.pot(smear=.025)(t.x, nx=0.)["mu"] + .5
    worst = [drift(t.run(h, int(20 / h), pot=t.pot(smear=.025), mu=mu)).max() for h in (.5, .25)]
    say(f"smearing of its own: {worst[0]:.1e} {worst[1]:.1e} eV")
    assert 3.3 < worst[0] / worst[1] < 4.7


def test_conservation_quadratic():
    t = toy(None)
    s = t.pot()(t.x, nx=0.)
    for kw in (dict(mu=s["mu"] + .5), dict(source=f"linear:0={s['mu']},5={s['mu']},5={s['mu'] + .5}", resistance=5. * s["k"])):
        worst = []
        for h in (.5, .25):
            r = t.run(h, int(20 / h), **kw)
            worst.append(drift(r).max())
        say(f"{list(kw)[0]}: |H - H0| {worst[0]:.1e} {worst[1]:.1e} eV, K changes by {np.ptp(col(r, 'K')):.1e}")
        assert 3.3 < worst[0] / worst[1] < 4.7
    a, b = (t.run(.5, 40, mu=s["mu"] + .5, pot=t.pot(tol=1e-6, es_dtype=d)) for d in (torch.float32, F64))
    say(f"float32 against float64 after 40 steps: {float((a['x'] - b['x']).abs().max()):.1e} A")
    assert float((a["x"] - b["x"]).abs().max()) < 1e-6


# ---- 6 command lines
@pytest.mark.parametrize("filling", [None, FILL])
def test_from_training_to_md(tmp_path, filling):
    pytest.importorskip("ase")
    g = np.random.default_rng(2)
    for k in range(4):                                 # (T003: validation; smearing: that of write's INPUT)
        x, c, Z = random_film(20 + k, n=5, Zs=(83, 52))
        write(tmp_path / "data", f"T00{k}", x, c, Z, -20. + .01 * g.normal(size=3), .1 * g.normal(size=(3, 5, 3)),
              split="validation" if k == 3 else "train")
    lock = model(None if filling is None else dict(filling, smear=dd.smearing(dd.load_sample(tmp_path / "data", "T000"))), .1)
    lock.config["level_names"] = ["default", "other"]
    torch.save(dict(model=lock.state_dict(), config=lock.config, dtype="float64"), tmp_path / "lock.pt")
    common = ("--root", tmp_path / "data", "--lock", tmp_path / "lock.pt", "--epochs", 1, "--batch", 2, "--warmup", 1, "--dtype",
              "float64", "--rc", 5)
    s = theory.set_levels([dd.load_sample(tmp_path / "data", "T003")], lock.config)[0]
    x, labels = torch.as_tensor(s["x"]), {}            # (z: the trajectory frame's)
    (tmp_path / "aimd").mkdir()                        # a trajectory frame with one charge, not 0
    z, c, Z = random_film(30, n=5, Zs=(83, 52))
    one = dict(E=-20.1, F=.1 * g.normal(size=(5, 3)), q=.1, mu=-4.4)
    np.savez(tmp_path / "aimd/A000.npz", x=z, c=c, Z=Z, **one)
    aimd = ("--aimd", tmp_path / "aimd", "--aimd-boundary", "T003")
    for name, extra, width in (("new", aimd, 2.5), ("two", ("--smooth", 2), 2.), ("whole", ("--smooth", "none", *aimd), None)):
        out = command("short_training", *common, "--out", tmp_path / name, *extra)
        head, ck = load_short(tmp_path / name / "last.pt")
        assert ck["smooth_A"] == head.smooth_A == width == json.loads((tmp_path / name / "config.json").read_text())["smooth_A"]
        assert ("whole energy" in out) == (width is None) and (width is None or f"Gaussians of {width:g} A" in out)
        pot = md.Potential(lock, head, s["c"], s["Z"], bd.Boundary.from_dict(s["boundary"]), level=s["level"], tol=1e-11)
        err = [1e3 * (pot(x, nx=float(q))["U"] - e) / 5 for q, e in zip(s["q"], s["E"])]
        log = json.loads((tmp_path / name / "frames.json").read_text())["validation"]["T003"]
        say(f"{name}: the validation frame's energy errors, MD against training {np.abs(np.subtract(err, log['state_E_meV_atom'])).max():.1e} meV / atom")
        assert np.abs(np.subtract(err, log["state_E_meV_atom"])).max() < 1e-5
        labels[name] = pot(x, nx=0.)["lock"]
        if aimd[0] in extra:
            a = md.Potential(lock, head, c, Z, pot.bd, level=s["level"], tol=1e-11)(torch.as_tensor(z), nx=.1)
            log = json.loads((tmp_path / name / "log.jsonl").read_text().splitlines()[-1])["aimd"]
            assert abs(log["E_rmse_meV_atom"] - 1e3 * abs(a["U"] - one["E"]) / 5) < 1e-5
            assert abs(log["F_rmse_meVA"] - 1e3 * float((a["F"] - torch.as_tensor(one["F"])).square().mean().sqrt())) < 1e-4
    assert len({round(v, 6) for v in labels.values()}) == 3
    ck = torch.load(tmp_path / "whole/last.pt", weights_only=False)
    del ck["smooth_A"]                                 # a checkpoint from before the entry
    torch.save(ck, tmp_path / "old.pt")
    assert load_short(tmp_path / "old.pt")[0].smooth_A is None
    np.savez(tmp_path / "init.npz", x=s["x"], c=s["c"], Z=s["Z"])
    (tmp_path / "b.json").write_text(json.dumps(s["boundary"]))
    out = command("md", "--lock", tmp_path / "lock.pt", "--short", tmp_path / "new/last.pt", "--boundary", tmp_path / "b.json", "--n", 0,
                  "--dt", .2, "--steps", 3, "--print-every", 0, "--init", tmp_path / "init.npz", "--T0", 100, "--out", tmp_path / "md")
    first = json.loads((tmp_path / "md/trace.jsonl").read_text().splitlines()[0])
    assert "Gaussians of 2.5 A" in out and json.loads((tmp_path / "md/config.json").read_text())["smooth_A"] == 2.5
    assert abs(first["lock"] - labels["new"]) < 1e-6 < abs(labels["new"] - labels["whole"])
    widths = dict(new=2.5, two=2., whole=None)
    for head, same in (("new", True), ("two", False), ("whole", False)):
        out = command("md", "--lock", tmp_path / "lock.pt", "--short", tmp_path / head / "last.pt", "--boundary", tmp_path / "b.json", "--n", 0,
                      "--dt", .2, "--steps", 2, "--print-every", 0, "--init", tmp_path / "md/state.npz", "--out", tmp_path / f"on_{head}")
        assert ("start anew" in out) != same
        carry = md.continue_from(tmp_path / "md/state.npz", "nx", None, widths[head])[0]["carry"]
        assert ({"H0", "work", "prev"} <= set(carry)) if same else (set(carry) <= {"rng"})
    r = pytest.raises(AssertionError, command, "short_training", *common, "--out", tmp_path / "bad", "--smooth", "-1")
    assert "--smooth" in str(r.value)
