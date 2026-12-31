"""Checks of the dynamics (md.py) with a charge lock that fills bands: CPU, a toy film of ten atoms with a gap of ~1 eV,
randomised weights, float64. Every test prints what it measured (pytest -s).

  1 forces against differences of U: fixed mu at a band edge and in the gap, fixed n; another smearing (three states); a
    circuit's step has the forces of its charge
  2 conservation at 25 meV, time steps dt and dt / 2: fixed mu near an edge (~ dt^2), the charge ramped through 0, the
    source's jump across the gap behind a resistance (R C / dt = 3, 30, 300): the steps across the gap within the bound
  3 circuit at fixed ions against the charge equation integrated on a table n(mu): across the gap, into it, from one band
    to the other's edge; the level goes to the source's from one side
  4 jumps at fixed ions: the work and the Joule heat booked against int n dmu, int mu dn; also where a run continues with
    another mu, n, n0 or source, H going on
  5 no gap and no averaging: the quadratic lock's trajectory in all modes
  6 continuing from state.npz: two halves against one run, all modes, from the gap too
  7 float32 against float64; a failed start, a failed float32 solve, no solution at all
  8 command line (--smearing, --fill-tol, --rc-time, refusals); md_report on both kinds of trace
"""
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from ictc_volth.charge_lock import md
from ictc_volth.charge_lock.filling import FillFrame, FillingError
from test_charge_lock_filling import model
from test_charge_lock_md import command_line, short_model, toy

F32, F64 = torch.float32, torch.float64
LOW, LABELS = dict(smear=.025, reach=6.), dict(smear=.136, reach=6.)


@pytest.fixture(autouse=True)
def float64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(F64)
    yield
    torch.set_default_dtype(old)


class Toy:
    """The film, its short-range energy, a filling lock and runs with it."""

    def __init__(self, filling=LOW, gap=1.7, scale=1.25):       # (the film's gap is less: the atoms' levels spread)
        self.x, self.cell, self.Z, self.bnd = toy(1, n=10, a=8.)
        self.lock = model(filling, scale=scale, gap=gap)
        self.sr = short_model("moments", scale=1.).requires_grad_(False)
        self.masses = md.masses_of(self.Z.numpy())
        self.v = md.maxwell(self.masses, 1000., seed=3)

    def pot(self, lock=None, tol=1e-10, es_tol=1e-6, **kw):
        return md.Potential(lock or self.lock, self.sr, self.cell, self.Z, self.bnd, level=1, tol=tol, es_tol=es_tol, **kw)

    def neutral(self):
        return self.pot()(self.x, nx=0.)["mu"]

    def band_C(self):
        return self.pot().filled(self.x, nx=.01, capacitance=True)["C"]

    def run(self, dt, steps, still=False, pot=None, **kw):
        kw = dict(dict(x=self.x, v=torch.zeros_like(self.x) if still else self.v), **kw)
        r = md.run(pot or self.pot(), masses=np.full(10, 1e15) if still else self.masses, dt=dt, steps=steps, keep=True, **kw)
        assert r["status"] == "finished", r["flags"]
        return r

    def table(self, mu):
        """n at the levels mu (fixed positions), with the frame's electrostatics as a dense matrix."""
        fr = self.lock.frame(self.x, self.cell, self.Z, self.bnd, level=1, es_tol=1e-6)
        C = fr.slab.apply(torch.eye(40))
        fr.slab.apply = lambda y: y @ C
        return fr.filling.nu(fr.filling.solve(mu=torch.as_tensor(mu), tol=1e-9).u).sum(1).detach().numpy()


def col(r, key):
    return np.array([s[key] for s in r["records"]])


def drift(r):
    return np.abs(col(r, "H") - r["records"][0]["H"])


def far(a, b):
    return float((a["x"] - b["x"]).abs().max())


def integral(y, x):
    return float((.5 * (y[1:] + y[:-1]) * np.diff(x)).sum())


def say(*a):
    print("  ", *a, flush=True)


# ---- 1 forces
@pytest.mark.parametrize("T", [None, .025])
def test_forces(T):
    t = Toy(LABELS if T else LOW)
    U = lambda y, **kw: t.pot(tol=1e-11, smear=T)(y, **kw)
    s0 = U(t.x, nx=0.)
    if T:                                              # neutral: the labels' temperature, whatever the smearing
        a, b = t.pot(tol=1e-11)(t.x, nx=0.), t.pot(tol=1e-11, smear=.05)(t.x, nx=0.)
        assert abs(s0["U"] - a["U"]) < 1e-10 and abs(b["U"] - a["U"]) < 1e-10 and float((s0["F"] - a["F"]).abs().max()) < 1e-9
        E = [p["U"] - a["U"] for p in (U(t.x, nx=.02), t.pot(tol=1e-11)(t.x, nx=.02))]
        say(f"at .025 and .136 eV: neutral level {s0['mu']:.4f} {a['mu']:.4f}, E(.02 e) - E(0) {E[0]:.5f} {E[1]:.5f}")
        with pytest.raises(ValueError):
            t.pot(model(), smear=.1)
    for kw in (dict(mu=s0["mu"] + .5), dict(mu=s0["mu"] + .1), dict(nx=.01), dict(nx=-.01)):
        s, worst = U(t.x, **kw), 0.
        for a, d in ((0, 0), (2, 2), (4, 1), (9, 2)):
            e = []
            for h in (1e-4, -1e-4):
                y = t.x.clone()
                y[a, d] += h
                e.append(U(y, **kw)["U"])
            worst = max(worst, abs(float(s["F"][a, d]) + (e[0] - e[1]) / 2e-4))
        say(kw, f"n {s['n']:+.5f} mu {s['mu']:.4f}: forces against differences {worst:.1e} eV / A")
        assert worst < 1e-6
    s = t.pot(smear=T).filled(t.x, step=(0., s0["mu"] + .8, .8, s0["mu"] + .8, 200., .5, 1e-9))
    f = t.pot(smear=T)(t.x, nx=s["n"])
    assert float((s["F"] - f["F"]).abs().max()) < 1e-8 and abs(s["U"] - f["U"]) < 1e-9 and abs(s["mu"] - f["mu"]) < 1e-7


# ---- 2 conservation
def conserved(t, kw, dt=.5, time=30.):
    """Runs with dt and dt / 2. The error of H in two parts: the steps in which the cell's level moves by > 0.1 eV (across
    a gap edge, or charging fast), against the trapezoid rule's bound sum |change of mu| |dn| / 2, and all others (the
    ratio of these for the two time steps is returned)."""
    say({k: v if isinstance(v, str) else float(v) for k, v in kw.items()})
    rest = []
    for h in (dt, dt / 2):
        r = t.run(h, int(round(time / h)), **kw)
        dH, dmu, dn = (np.diff(col(r, k)) for k in ("H", "mu", "n"))
        jump = (np.abs(dmu) > .1) & (np.abs(dn) > 0)
        rest.append(np.abs(np.cumsum(np.where(jump, 0., dH))).max())
        error, bound = abs(dH[jump].sum()), .5 * np.abs(dmu * dn)[jump].sum()
        say(f"  dt {h}: n {r['records'][0]['n']:+.5f} .. {r['last']['n']:+.5f}, |H - H0| at the end {drift(r)[-1]:.1e} eV; "
            f"{jump.sum()} steps across the gap {error:.1e} (bound {bound:.1e}), all others {rest[-1]:.1e}; "
            f"Newton steps {col(r, 'newton').mean():.1f}, products {col(r, 'iterations').mean():.0f}")
        assert error <= bound + 1e-6 and rest[-1] < 1e-5 * (1 + 2 * np.ptp(col(r, "K")))
    say(f"  |work| {abs(r['last']['work']):.1e}, change of K {np.ptp(col(r, 'K')):.1e} eV; "
        f"others, dt / (dt / 2): {rest[0] / rest[1]:.2f}")
    return rest[0] / rest[1]


@pytest.mark.parametrize("gap,scale", [(1.7, 1.25), (1.2, 1.3)])
def test_conservation_mu(gap, scale):
    t = Toy(gap=gap, scale=scale)
    assert 3.5 < conserved(t, dict(mu=t.neutral() + .5)) < 4.5


@pytest.mark.parametrize("start", [-.01, -.0101])
def test_conservation_ramp(start):                     # n = 0 at a step time, and within a step
    conserved(Toy(), dict(n=f"linear:0={start},30={start + .02}"))


@pytest.mark.parametrize("ratio", [3, 30, 300])
def test_conservation_circuit(ratio):
    t = Toy()
    mu0 = t.neutral()
    conserved(t, dict(source=f"linear:0={mu0 - .8},5={mu0 - .8},5={mu0 + .8}", resistance=ratio * .5 / t.band_C()))


# ---- 3 the circuit's step
@pytest.mark.parametrize("ratio,limit", [(.3, .3), (3, .15), (10, .06), (30, .03), (300, .01)])
def test_circuit_fixed_ions(ratio, limit):
    t = Toy()
    mu0, R, errors = t.neutral(), ratio * .5 / t.band_C(), []
    for a, b, dt in ((-.8, .8, .5), (-.8, .8, .25), (.8, 0., .5), (.6, -.5, .5), (-.525, .8, .5), (-.455, .8, .5)):
        mu = mu0 + b + (a - b) * np.concatenate([np.geomspace(1, 1e-7, 3000), np.linspace(1, 1e-7, 3001)[1:-1]])
        mu = np.unique(mu)[::1 if b > a else -1].copy()
        n = t.table(mu)
        time = np.cumsum(np.append(0., R * np.diff(n) / (mu0 + b - .5 * (mu[1:] + mu[:-1]))))             # R dn / (mu_s - mu)
        steps = int(min(max(4 * ratio, 4.), 15.) / dt)
        r = t.run(dt, steps, still=True, source=f"linear:0={mu0 + a},0={mu0 + b}", resistance=R)
        N, up = col(r, "n"), np.sign(b - a)
        errors.append(np.abs(N - np.interp(np.arange(steps + 1) * dt, time, n, right=n[-1])).max() / abs(n[-1] - n[0]))
        side = min((np.diff(N) * up).min(), ((mu0 + b - col(r, "mu")) * up).min())
        exact = (mu0 + b) * (N[-1] - N[0]) - (r["last"]["lock"] - r["records"][0]["lock"])                  # mu_s dn - dE*
        heat = (r["last"]["joule"] - r["records"][0]["joule"]) / exact - 1
        say(f"R C / dt {ratio * .5 / dt:g}, mu0 {a:+.1f} -> {b:+.1f}: n {N[0]:+.5f} -> {N[-1]:+.5f} (in the end {n[-1]:+.5f}); "
            f"error / whole change {errors[-1]:.1e}; smallest step or distance to the source {side:+.1e}; "
            f"H {drift(r).max():.1e} eV; Joule heat {exact:.2e} eV, booked {heat:+.1e} of it off")
        near = -.6 < a < 0                                  # close to the edge: one step leaves the band and crosses the gap
        assert side > -2e-9 and errors[-1] < limit * (2.5 if near else 1) and abs(heat) < 1e-3
    assert ratio < 300 or errors[0] / errors[1] > 3.5                          # resolved in the bands: second order


# ---- 4 jumps
def test_jumps_fixed_ions(tmp_path):
    t = Toy()
    mu0 = t.neutral()
    a, b, c = mu0 - .8, mu0 + .8, mu0 + .5
    mu = np.linspace(a, b, 8001)
    n = t.table(mu)
    N = lambda v: float(np.interp(v, mu, n))
    kw, na, nb = dict(dt=1., steps=4, still=True), float(n[0]), float(n[-1])
    omega, estar = integral(n, mu), integral(mu, n)              # minus the change of the grand potential; that of E*
    heat = b * (nb - na) - estar
    for name, run, work, joule in (
            ("fixed mu", dict(mu=f"linear:0={a},2={a},2={b}"), omega, 0.),
            ("fixed n", dict(n=f"linear:0={na},2={na},2={nb}"), -estar, 0.),
            ("R = 0", dict(source=f"linear:0={a},2={a},2={b}", resistance=0.), -b * (nb - na), heat),
            ("R = 0, at t0", dict(source=f"linear:0={a},0={b}", resistance=0.), -b * (nb - na), heat)):
        r = t.run(**run, **kw)
        say(f"{name}: work {r['last']['work']:+.6f} by the table {work:+.6f}, Joule heat {r['last']['joule']:.6f} {joule:.6f}, "
            f"H {drift(r).max():.0e} eV")
        assert abs(r["last"]["work"] - work) < 1e-6 and abs(r["last"]["joule"] - joule) < 1e-6 and drift(r).max() < 1e-9
    say(f"(the two-point rule at fixed mu: {.5 * (na + nb) * (b - a):+.6f})")
    grid = np.linspace(a, c, 4001)
    omega = integral(np.interp(grid, mu, n), grid)
    charge = omega - c * N(c) + a * na                           # minus the change of E* from a to c
    for name, first, second, mode, work in (
            ("mu", dict(mu=a), dict(mu=c), "mu", omega), ("n", dict(n=na), dict(n=N(c)), "nx", charge),
            ("source, R = 0", dict(source=a, resistance=0.), dict(source=c, resistance=0.), "circuit", -c * (N(c) - na)),
            ("n0", dict(source=a, resistance=1e9), dict(source=a, resistance=1e9, n0=N(c)), "circuit", charge)):
        one = t.run(out=tmp_path / name[:2], **kw, **first)
        cont, _ = md.continue_from(tmp_path / name[:2] / "state.npz", mode)
        start = t.run(**{**kw, **cont, **second})["records"][0]
        got, dH = start["work"] - one["last"]["work"], abs(start["H"] - one["last"]["H"])
        say(f"continuing with another {name}: work of the jump {got:+.6f}, by the table {work:+.6f}; H {dH:.0e} eV")
        assert abs(got - work) < 1e-6 and dH < 1e-9


# ---- 5 the quadratic limit
@pytest.mark.parametrize("mode", ["mu", "n", "R0", "Rinf", "RC.01", "RC.3", "RC3", "RC10", "RC30", "RC.01_fixed_ions",
                                  "RC3_fixed_ions", "RC10_fixed_ions", "RC.1_back_fixed_ions", "RC.01_back_fixed_ions"])
def test_quadratic_limit(mode):                        # (R C in time steps; the source comes back, so that the current turns;
    # back: within one step, the drive keeping its sign)
    t, q = Toy(LABELS), model(scale=1.25)
    with torch.no_grad():
        for h in (t.lock.gap, t.lock.asym):
            h[2].weight.zero_(), h[2].bias.zero_()
        t.lock.mix.zero_()
    p = t.pot(q)(t.x, nx=0.)
    m, k = p["m"], p["k"]
    ramp = f"linear:0={m - .5},2={m - .5},2={m + .3},5={m + .8},5.5={m - .4},9={m - .6},12={m + .2}"
    if "back" in mode:
        ramp = f"linear:0={m - .5},2={m - .5},2={m + .8},2.5={m + .1}"
    kw = dict(mu=dict(mu=ramp), n=dict(n="linear:0=-.01,12=.02"), R0=dict(source=ramp, resistance=0.),
              Rinf=dict(source=ramp, resistance=math.inf, n0=.01)).get(mode)
    if kw is None:
        kw = dict(source=ramp, resistance=.5 * k * float(mode[2:].split("_")[0]), still="fixed" in mode)
    a, b = (t.run(.5, 24, pot=t.pot(lock, tol=1e-11), **kw) for lock in (q, t.lock))
    d = dict(x=far(a, b), **{c: np.abs(col(a, c) - col(b, c)).max() for c in ("n", "H", "work", "joule")})
    say(mode, "against the quadratic lock:", ", ".join(f"{c} {v:.1e}" for c, v in d.items()),
        f"(k {col(a, 'k').min():.2f} .. {col(a, 'k').max():.2f} eV)")
    if mode[:2] != "RC":
        assert max(d.values()) < 1e-8
    else:                                              # (C is solved to 1e-2)
        say(f"  largest |n| {np.abs(col(a, 'n')).max():.1e}, Joule heat {a['last']['joule']:.2e}; the current turned "
            f"{int((np.diff(np.sign(col(b, 'mu_source') - col(b, 'mu'))) != 0).sum())} times")
        assert all(r["w_from"] != "again" for r in b["records"])
        assert d["x"] < 1e-7 and d["n"] < 1e-3 * np.ptp(col(a, "n")) and d["H"] < 1e-8 and d["joule"] < 1e-2 * a["last"]["joule"]


# ---- 6 continuing
@pytest.mark.parametrize("mode", ["mu", "n", "circuit", "gap", "R0"])
def test_continue(mode, tmp_path):
    t = Toy()
    mu0, R = t.neutral(), 10 / t.band_C()
    jump = f"linear:0={mu0 - .6},4={mu0 - .6},4={mu0 + .8}"                     # (at the end of the first half)
    kw = dict(mu=dict(mu=jump), n=dict(n="linear:0=-0.004,8=0.004"), circuit=dict(source=jump, resistance=R),
              gap=dict(source=f"linear:0={mu0},4={mu0},4={mu0 + .8}", resistance=R), R0=dict(source=jump, resistance=0.))[mode]
    kw.update(thermostat="langevin", temperature=300., friction=.05, seed=5, fix_com=True)
    new = lambda: t.pot(tol=1e-11)
    whole = t.run(.5, 16, pot=new(), **kw)
    t.run(.5, 8, pot=new(), out=tmp_path / "a", **kw)
    cont, R_ = md.continue_from(tmp_path / "a/state.npz", dict(mu="mu", n="nx").get(mode, "circuit"))
    if "resistance" in kw:
        kw["resistance"] = R_
    rest = t.run(.5, 8, pot=new(), **{**kw, **cont})
    d = {k: max(abs(a[k] - b[k]) for a, b in zip(whole["records"][8:], rest["records"]))
         for k in ("H", "work", "joule", "heat", "n", "mu", "t_fs")}
    say(f"{mode}: x {far(rest, whole):.1e}, " + ", ".join(f"{k} {v:.1e}" for k, v in d.items()),
        f"(n {whole['records'][8]['n']:+.1e} .. {whole['last']['n']:+.1e})")
    assert far(rest, whole) < 1e-9 and max(d.values()) < 1e-8


@pytest.mark.parametrize("mode", ["mu", "n", "circuit"])
def test_continue_smearing(mode, tmp_path):
    """Another electronic temperature from a state on: its energy at the same positions is booked."""
    t = Toy(LABELS)
    mu0 = t.pot(smear=.025)(t.x, nx=0.)["mu"] + .5
    kw = dict(mu=dict(mu=mu0), n=dict(n=.01), circuit=dict(source=mu0, resistance=600., n0=.01))[mode]
    one = t.run(.5, 6, pot=t.pot(smear=.025), out=tmp_path / "a", **kw)
    cont, _ = md.continue_from(tmp_path / "a/state.npz", dict(mu="mu", n="nx").get(mode, mode))
    same, other = (t.run(.5, 6, pot=t.pot(smear=T), **{**kw, **cont}) for T in (.025, .06))
    first = other["records"][0]
    say(f"{mode}: U {first['U'] - one['last']['U']:+.1e} eV at the change, H {first['H'] - one['last']['H']:+.0e}; "
        f"Newton steps {col(same, 'newton')} {col(other, 'newton')}")
    assert abs(first["U"] - one["last"]["U"]) > 1e-5 and abs(first["H"] - one["last"]["H"]) < 1e-9
    assert same["records"][0]["work"] == one["last"]["work"] and drift(other).max() < 1e-6


# ---- 7 precision and failures
def test_precision():
    t = Toy()
    mu0 = t.neutral()
    source = f"linear:0={mu0 - .5},4={mu0 - .5},4={mu0 + .6}"
    for kw in (dict(mu=mu0 + .4), dict(n="linear:0=-0.002,10=0.002"), dict(source=source, resistance=5 / t.band_C())):
        ref = t.run(.5, 20, pot=t.pot(es_tol=None), **kw)
        for es in (F32, F64):
            p = t.pot(tol=None, es_dtype=es)
            r = t.run(.5, 20, pot=p, **kw)
            dn, dH = (np.abs(col(r, k) - col(ref, k)).max() for k in ("n", "H"))
            say(f"{list(kw)[0]}, {es}, tol {p.tol:.0e}: x {far(r, ref):.1e} A, n {dn:.1e} e, H {dH:.1e} eV; "
                f"residual {col(r, 'residual').max():.1e}; Newton steps {col(r, 'newton').mean():.1f}, "
                f"products {col(r, 'iterations').mean():.0f}")
            assert p.note is None and p.tol == md.FILL_TOL and far(r, ref) < 1e-7 and dn < 1e-6 and dH < 1e-5


def test_failures(monkeypatch):
    t = Toy()
    mu, solve, log = t.neutral() + .4, FillFrame.solve, []

    def broken(which):
        def f(self, *a, start=None, **kw):
            log.append(("f32" if self.fr.cdt == F32 else "f64", "start" if start is not None else "cold"))
            if which(*log[-1], len(log)):
                raise FillingError("probe")
            return solve(self, *a, start=start, **kw)
        log.clear()
        monkeypatch.setattr(FillFrame, "solve", f)
    ref = t.run(.5, 8, mu=mu)
    for name, which, es, want, tried in (
            ("the start fails", lambda c, s, k: k == 5, F32, F32, [("f32", "start"), ("f32", "cold"), ("f32", "start")]),
            ("the start fails in float64", lambda c, s, k: k == 5, F64, F64,
             [("f64", "start"), ("f64", "cold"), ("f64", "start")]),
            ("float32 fails", lambda c, s, k: c == "f32" and k >= 5, F32, F64,
             [("f32", "start"), ("f32", "cold"), ("f64", "cold"), ("f64", "start")])):
        broken(which)
        p = t.pot(tol=1e-6, es_dtype=es)
        r = t.run(.5, 8, pot=p, mu=mu)
        say(f"{name}: x {far(r, ref):.1e}; {p.note}")
        assert log[4:4 + len(tried)] == tried and p.es_dtype == want and (p.note is None) == (es == want) and far(r, ref) < 1e-6
    broken(lambda c, s, k: k >= 5)
    r = md.run(t.pot(es_dtype=F32), t.x, t.v, t.masses, .5, 8, mu=mu)
    say(f"nothing works: {r['status']} at step {r['steps']}, {r['flags']}")
    assert r["status"] == "stopped" and r["steps"] == 4 and "probe" in r["flags"][0]
    assert log[4:] == [("f32", "start"), ("f32", "cold"), ("f64", "cold")]
    monkeypatch.setattr(FillFrame, "solve", solve)
    p = t.pot(es_dtype=F32)                            # a float32 solve that ends above the limit
    p.residual_limit = 0.
    p(t.x, mu=mu)
    assert p.es_dtype == F64 and p.note
    p = t.pot(es_dtype=F32, tol=1e-4)                  # a tolerance asked for above the limit is the limit
    p(t.x, mu=mu)
    assert p.es_dtype == F32 and p.residual_limit == 1e-4


# ---- 8 command line and reports
def test_command_line(tmp_path):
    t, quadratic = Toy(LABELS), model(scale=1.25)
    mu0 = t.pot(smear=.025)(t.x, nx=0.)["mu"]
    for name, m in (("lock", t.lock), ("quadratic", quadratic), ("short", t.sr)):
        torch.save(dict(model=m.state_dict(), config=m.config, dtype="float64"), tmp_path / f"{name}.pt")
    np.savez(tmp_path / "init.npz", x=t.x.numpy(), c=t.cell.numpy(), Z=t.Z.numpy())
    (tmp_path / "b.json").write_text(json.dumps(t.bnd.to_dict()))
    common = ("--short", tmp_path / "short.pt", "--boundary", tmp_path / "b.json", "--level", 1, "--print-every", 0, "--dt", .5)
    fill, flat = ("--lock", tmp_path / "lock.pt", "--smearing", .025), ("--lock", tmp_path / "quadratic.pt")
    init = ("--init", tmp_path / "init.npz", "--T0", 300)
    circuit = ("--source", f"linear:0={mu0 - .7},2={mu0 - .7},2={mu0 + .7}")
    cfg = lambda d: json.loads((tmp_path / d / "config.json").read_text())
    trace = lambda d: [json.loads(line) for line in (tmp_path / d / "trace.jsonl").read_text().splitlines()]
    run = lambda d, *a: command_line(*common, *a, "--out", tmp_path / d)
    assert run("mu", *fill, *init, "--mu", mu0 + .4, "--steps", 6) == 0
    c, r = cfg("mu"), trace("mu")[-1]
    assert (c["smearing_eV"], c["label_smearing_eV"], c["tol"]) == (.025, .136, md.FILL_TOL)
    assert r["a"] is r["m"] is r["k"] is r["C"] is None and r["newton"] > 0
    assert "min_k_eV" not in json.loads((tmp_path / "mu/end.json").read_text())["extremes"]
    # the circuit from the lower band; its continuation
    assert run("rc", *fill, *init, *circuit, "--rc-time", 5, "--steps", 20) == 0
    a = trace("rc")
    assert abs(cfg("rc")["resistance_eV_fs_per_e2"] * a[0]["C"] / 5 - 1) < .03                 # (C is solved to 1e-2)
    assert run("rc2", *fill, "--init", tmp_path / "rc/state.npz", *circuit, "--steps", 6, "--fill-tol", 1e-7) == 0
    b = trace("rc2")
    assert all(b[0][k] == a[-1][k] for k in ("t_fs", "n", "work", "joule")) and abs(b[0]["H"] - a[-1]["H"]) < 1e-5
    assert cfg("rc2")["tol"] == 1e-7 and cfg("rc2")["resistance_eV_fs_per_e2"] == cfg("rc")["resistance_eV_fs_per_e2"]
    # R C = dt: a step through the whole gap, taken again with w = 1; 6 dt: steps with the C of their end
    assert run("fast", *fill, *init, *circuit, "--rc-time", .5, "--steps", 10) == 0
    assert run("slow", *fill, *init, *circuit, "--rc-time", 3, "--steps", 40) == 0
    # refusals: no time constant in a gap; a smearing for a quadratic lock
    for args, word in ((fill + ("--source", mu0, "--rc-time", 5), "gap"), (flat + ("--smearing", .025, "--mu", 0), "quadratic")):
        old, sys.argv = sys.argv, ["md", *map(str, common + args + init), "--steps", "2", "--out", str(tmp_path / "no")]
        try:
            with pytest.raises(SystemExit) as ex:
                md.main()
        finally:
            sys.argv = old
        say("refused:", ex.value)
        assert word in str(ex.value) and not (tmp_path / "no").exists()
    # a quadratic run's records have the keys they always had; the reports read both kinds
    assert run("qrc", *flat, *init, *circuit, "--rc-time", 5, "--steps", 20) == 0
    assert set(a[-1]) - set(trace("qrc")[-1]) == {"C", "newton", "w", "w_from", "C_step"}
    assert set(cfg("rc")) - set(cfg("qrc")) == {"smearing_eV", "label_smearing_eV"}
    script = Path(__file__).resolve().parents[1] / "scripts" / "md_report.py"
    # traces of runs that went wrong: a weight that is not the rule's, a charge that did not follow its equation
    for name, change in (("euler", lambda r: r.update(w=1.)), ("charge", lambda r: r.update(n=r["n"] + 1e-3))):
        shutil.copytree(tmp_path / "rc", tmp_path / name)
        rows = trace(name)
        change(rows[12])
        (tmp_path / name / "trace.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for what, names in (("circuit", ["rc"]), ("circuit", ["fast"]), ("circuit", ["slow"]), ("circuit", ["qrc"]),
                        ("circuit", ["euler"]), ("circuit", ["charge"]), ("runs", ["mu", "rc", "qrc"])):
        o = subprocess.run([sys.executable, str(script), what, *(str(tmp_path / d) for d in names)],
                           capture_output=True, text=True)
        rows = [json.loads(line) for line in o.stdout.strip().splitlines()]
        assert len(rows) == len(names) and not o.stderr, o.stderr
        wrong = names[0] in ("euler", "charge")
        if what == "circuit":
            assert o.returncode == int(wrong)
            if names != ["qrc"]:
                assert rows[0]["weights_as_decided"] == (names != ["euler"])
                assert rows[0]["equation_holds"] == (not wrong)
                assert (rows[0]["steps_taken_again"] > 0) == (names == ["fast"])
            else:
                assert "steps_taken_again" not in rows[0]
        for row in rows:
            say(what, {k: row[k] for k in ("run", "status", "R_fit_over_R", "tau_R_over_k_fs", "joule_of_step_eV",
                                           "half_k_dn2_eV", "cg_mean", "n_mean", "steps_taken_again", "steps_with_the_ends_C",
                                           "equation_holds", "weights_as_decided") if k in row})
        assert what == "runs" or wrong or abs(rows[0]["R_fit_over_R"] - 1) < .03


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-s", *sys.argv[1:]]))
