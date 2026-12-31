"""Checks of the short-range energy and the MD driver (CPU, float64, randomised weights).

  1 short-range symmetry: rotation about the slab normal (cell rotated alike), in-plane translation,
    permutation, an atom moved by a lattice vector (kinds moments and painn)
  2 short-range forces against central finite differences (the same kinds)
  3 continuity at the cutoff: energy and force of a pair just inside rc against the isolated atoms; the
    force vanishes at least quadratically (the envelope is C^2)
  4 caller pairs (3D at the electrostatics cutoff) give the package graph's energy; refusals (element
    outside the training set, level out of range, vacuum shorter than rc)
  5 Potential: forces against finite differences of U at fixed mu and at fixed n; the lock-only forces at
    fixed n equal short_training.lock_reference
  6 NVE at fixed mu: H conserved, fluctuation ~ dt^2
  7 programmed mu (ramp and a jump): H = K + U + int n dmu conserved like 6, the source's work much larger;
    the jump's effect on the positions (x with the jump - x without) converges as dt^2 (the kick split there;
    one-sided ~ dt)
  8 fixed n with a constant current: H = K + U - int mu dn conserved
  9 Langevin BAOAB: same seed same trajectory, another seed differs; H with the heat conserved; fix_com
    holds the centre of mass; stationary temperature and potential energy on harmonic springs (3N and
    3N - 3 degrees of freedom)
 10 schedules; warm start (same trajectory, fewer iterations); output files, a guard, none by default; end.json of a
    failed run; the command line
 11 circuit (finite charging rate): R = 0 is the fixed-mu dynamics and R = inf the fixed-n one; at fixed ions
    n relaxes as n_eq + (n0 - n_eq) exp(-t k / R) with Joule heat k (n0 - n_eq)^2 (1 - exp(-2 t k / R)) / 2,
    follows a source ramp as the exact solution (Joule heat against a quadrature of R int (dn/dt)^2) and a jump
    at a step time exactly; with moving ions and a source step H = K + U - int mu_s dn + Joule heat is
    conserved, fluctuation ~ dt^2; n(t) under a ramp converges as dt^2; tau < dt: every step's Joule heat >= 0
    and H conserved; 20 + 20 steps through state.npz (Langevin, circuit) equal 40 in one run; the command line
    continues from state.npz
 12 vacuum shorter than the electrostatics cutoff (pairs through the vacuum in the 3D list): Potential forces
    against finite differences
 13 md_report (circuit) on a fresh run and on one continued from state.npz, each with a jump of the source at
    t0, R > 0 and R = 0: the Joule heat of the step ~ k dn^2 / 2 (a carried Joule heat would double it)
 14 the command line's electrostatics (es_tol 1e-6, float32) against the lock's own in float64: tiny, narrow,
    oblique and large cells, random elements, Gaussian widths at both bounds, charged and not; es_split; a float32
    solve that misses its residual or does not converge goes on in float64, also in mid-run; a symmetric film

python -m pytest tests/test_charge_lock_md.py  (or run the file to print the report)
"""
import contextlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from ictc_volth.charge_lock import boundary as bd
from ictc_volth.charge_lock import md
from ictc_volth.charge_lock.lock import ChargeLock
from ictc_volth.charge_lock.short_range import ShortRange, energy_forces
from ictc_volth.charge_lock.short_training import lock_reference
from ictc_volth.charge_lock.slab_electrostatics import build_pairs

pytest.importorskip("vesin_torch", reason="the default neighbour list needs the optional pme dependency")
pytest.importorskip("ase", reason="masses come from ase (the 'md' extra)")

RESULTS = {}


def report(name, value, limit, low=None):
    ok = bool(value <= limit) and (low is None or bool(value >= low))
    RESULTS[name] = dict(value=float(value), limit=limit, low=low, ok=ok)
    rng = f"[{low:.1e}, {limit:.1e}]" if low is not None else f"(limit {limit:.0e})"
    print(f"{'ok  ' if ok else 'FAIL'} {name:66s} {value:.3e}  {rng}", flush=True)


def hex_cell(a, c):
    return torch.tensor([[a, 0, 0], [-.5 * a, .5 * math.sqrt(3) * a, 0], [0, 0, c]])


def boundary(c):
    return bd.Boundary(bd.DipoleLayer(.80 * c, .05 * c), (bd.Sheet(.80 * c),),
                       (bd.Barrier(((.76 * c, 0.), (.80 * c, 2.7), (.80 * c, 1.3), (.84 * c, 0.))),))


def toy(seed=0, n=10, a=6.5, c=24., Zs=(83, 52), lo=.15, hi=.35, dmin=2.4):
    g = torch.Generator().manual_seed(seed)
    cell = hex_cell(a, c)
    x = torch.zeros(n, 3)
    k = 0
    for _ in range(200000):                       # random sequential placement; jammed cells are refused
        if k == n:
            break
        t = torch.rand(3, generator=g)
        t[2] = lo + (hi - lo) * t[2]
        p = t @ cell
        if k:
            fr = (x[:k] - p) @ torch.linalg.inv(cell)
            fr[:, :2] -= torch.round(fr[:, :2])
            if float((fr @ cell).norm(dim=1).min()) < dmin:
                continue
        x[k] = p
        k += 1
    if k < n:
        raise RuntimeError(f"toy: {n} atoms at >= {dmin} A do not fit the cell")
    Z = torch.tensor([Zs[i % len(Zs)] for i in range(n)])
    return x, cell, Z, boundary(c)


def short_model(kind, seed=2, scale=.3):
    torch.manual_seed(seed)
    m = ShortRange(kind, levels=2, e_ref=[-3., -2.5]).double()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(scale * torch.randn_like(p) * (p.abs().mean() + .1))
    return m


def lock_model(seed=1, scale=.1):
    torch.manual_seed(seed)
    m = ChargeLock(levels=2).double()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(scale * torch.randn_like(p) * (p.abs().mean() + .1))
    return m.requires_grad_(False)


class Springs:
    """A mock Potential: harmonic springs (1 eV / A^2) to the starting positions; fail_at: raise KeyError at
    that call (an unexpected exception)."""

    def __init__(self, x, cell, Z, bnd, fail_at=None):
        self.x0, self.cell, self.Z, self.bd = x.double().clone(), cell.double(), Z, bnd
        self.tol, self.es_dtype, self.level, self.calls, self.fail_at = 1e-12, torch.float64, 1, 0, fail_at

    def __call__(self, x, mu=None, nx=None):
        self.calls += 1
        if self.fail_at is not None and self.calls > self.fail_at:
            raise KeyError("mock failure")
        d = x - self.x0
        U = .5 * float((d * d).sum())
        return dict(F=-d, U=U, lock=0., short=U, a=0., m=-4.9, k=50., n=0. if nx is None else nx,
                    mu=mu if mu is not None else -4.9, iterations=0, residual=0., min_A=10.)


def rel(a, b):
    return float((a - b).abs().max() / b.abs().max())


def fd_forces(fun, x, idx, h=1e-5):
    out = []
    for a, d in idx:
        xp, xm = x.clone(), x.clone()
        xp[a, d] += h
        xm[a, d] -= h
        out.append(-(fun(xp) - fun(xm)) / (2 * h))
    return torch.tensor(out, dtype=torch.float64)


def command_line(*args):
    """Exit status of md.main() with these arguments (0: finished)."""
    argv = sys.argv
    sys.argv = ["md", *map(str, args)]
    try:
        md.main()
        code = None
    except SystemExit as ex:
        code = ex.code
    finally:
        sys.argv = argv
    return abs(code or 0)


def run_checks():
    x, cell, Z, bnd = toy(0, n=12, a=8.)          # 12 atoms at >= 2.4 A need more than the 6.5 A cell
    for kind in ("moments", "painn"):                 # kinds h0, h0gnn, mace: test_charge_lock_{h0,h0gnn,mace}.py
        sr = short_model(kind)
        E = lambda x_, c_=cell, Z_=Z, lv=1: float(sr.energy(x_, c_, Z_, lv))
        E0 = E(x)
        # 1 symmetry
        th = .7
        R = torch.tensor([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1.]],
                         dtype=torch.float64)
        perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(5))
        xl = x.clone()
        xl[3] += cell[0] - 2 * cell[1]
        dev = max(abs(E(x @ R.T, cell @ R.T) - E0), abs(E(x + torch.tensor([1.3, -.4, 0.])) - E0),
                  abs(E(x[perm], cell, Z[perm]) - E0), abs(E(xl) - E0))
        report(f"1 {kind}: rotation, translation, permutation, lattice shift (/|E|)", dev / abs(E0), 1e-12)
        # 2 forces
        _, F = energy_forces(sr, x, cell, Z, 1)
        idx = [(0, 0), (1, 2), (5, 1), (11, 2), (7, 0)]
        Ffd = fd_forces(lambda y: E(y), x, idx)
        report(f"2 {kind}: forces vs central differences (relative)",
               rel(torch.stack([F[a, d] for a, d in idx]), Ffd), 1e-6)
        # 3 continuity at the cutoff: two atoms in a wide cell
        c2 = hex_cell(30., 30.)
        x2 = lambda r: torch.tensor([[0., 0., 10.], [r, 0., 10.]], dtype=torch.float64)
        Z2 = torch.tensor([83, 52])
        Eiso = float(sr.energy(x2(20.), c2, Z2, 1))
        dE = abs(float(sr.energy(x2(sr.rc - 1e-3), c2, Z2, 1)) - Eiso)
        _, F2 = energy_forces(sr, x2(sr.rc - 1e-3), c2, Z2, 1)
        _, Fin = energy_forces(sr, x2(sr.rc - .5), c2, Z2, 1)
        _, F4 = energy_forces(sr, x2(sr.rc - 2e-3), c2, Z2, 1)
        report(f"3 {kind}: |E(rc - 1e-3) - E(isolated)| / |E(rc - 0.5) - E(isolated)|",
               dE / abs(float(sr.energy(x2(sr.rc - .5), c2, Z2, 1)) - Eiso), 1e-7)
        report(f"3 {kind}: |F(rc - 1e-3)| / |F(rc - 0.5)|", float(F2.abs().max() / Fin.abs().max()), 1e-5)
        report(f"3 {kind}: |F(rc - 2e-3)| / |F(rc - 1e-3)| (>= 4: vanishes at least quadratically)",
               float(F4.abs().max() / F2.abs().max()), 1e3, low=3.8)
        # 4 caller pairs and refusals
        i, j, sh = build_pairs(x, cell.double(), 12., periodic=(True, True, True))
        Ep = float(sr.energy(x, cell, Z, 1, pairs=(i, j, sh, 12.), verify_pairs=True))
        report(f"4 {kind}: caller pairs vs package graph (/|E|)", abs(Ep - E0) / abs(E0), 1e-13)

    sr = short_model("moments")
    refused = 0
    sr.mark_trained([83, 52])
    for fn in (lambda: sr.energy(x, cell, torch.tensor([8] + Z[1:].tolist()), 1),
               lambda: sr.energy(x, cell, Z, 2),
               lambda: sr.energy(x, hex_cell(6.5, 9.), Z, 1)):
        try:
            fn()
        except ValueError:
            refused += 1
    report("4 refusals: unknown element, level, short vacuum (3 expected, missing)", 3 - refused, 0)

    # 5 Potential: lock + short-range
    lock = lock_model(scale=.3)                  # forces up to ~1 eV / A: the conservation checks sit far above rounding
    sr = short_model("moments", scale=1.).requires_grad_(False)
    x, cell, Z, bnd = toy(1, n=10, a=8.)          # 10 atoms at >= 2.4 A jam the 6.5 A cell
    x = x.double()
    for mode, val in (("mu", -4.7), ("nx", .3)):
        pot = md.Potential(lock, sr, cell, Z, bnd, level=1, tol=1e-12)
        s = pot(x, **{mode: val})
        U = lambda y: md.Potential(lock, sr, cell, Z, bnd, level=1, tol=1e-12)(y, **{mode: val})["U"]
        idx = [(0, 0), (2, 2), (4, 1), (9, 2)]
        report(f"5 Potential at fixed {mode}: forces vs central differences of U",
               rel(torch.stack([s["F"][a, d] for a, d in idx]), fd_forces(U, x, idx, 1e-4)), 1e-6)
    El, Fl, _ = lock_reference(lock, x, cell.double(), Z, bnd, 1, [.3], 1e-12)
    s = md.Potential(lock, None, cell, Z, bnd, level=1, tol=1e-12)(x, nx=.3)
    report("5 lock-only Potential at fixed n vs short_training.lock_reference", max(rel(s["F"], Fl[0]),
           abs(s["U"] - float(El[0])) / abs(float(El[0]))), 1e-10)

    # 6-8 conservation
    masses = md.masses_of(Z.numpy())
    v0 = md.maxwell(masses, 1000., seed=3)

    def fluct(recs):
        H = np.array([r["H"] for r in recs])
        return float(np.abs(H - H[0]).max())

    def trace(dt, steps, **kw):
        pot = md.Potential(lock, sr, cell, Z, bnd, level=1, tol=1e-12)
        res = md.run(pot, x, v0, masses, dt, steps, keep=True, **kw)
        assert res["status"] == "finished", res["flags"]
        return res["records"]

    a = trace(.5, 60, mu=-4.7)
    b = trace(.25, 120, mu=-4.7)
    K = np.array([r["K"] for r in a])
    report("6 NVE fixed mu: max |H - H0| / max |K - K0| (dt 0.5 fs)", fluct(a) / float(np.abs(K - K[0]).max()), 1e-3)
    report("6 NVE fixed mu: fluctuation ratio dt / (dt / 2) (~4)", fluct(a) / fluct(b), 6., low=2.5)
    sch = "linear:0=-4.9,15=-3.9,15=-3.4,30=-2.9"         # a ramp, a jump, a ramp (k ~ 50 eV here)
    c = trace(.5, 60, mu=sch)
    d = trace(.25, 120, mu=sch)
    report("7 programmed mu: max |H - H0| / NVE fluctuation", fluct(c) / fluct(a), 3.)
    report("7 programmed mu: fluctuation ratio dt / (dt / 2) (~4)", fluct(c) / fluct(d), 6., low=2.5)
    report("7 programmed mu: max |H - H0| / |source work|", fluct(c) / abs(c[-1]["work"]), 1e-3)
    big = "linear:0=-4.9,5=-4.9,5=-3.9,20=-3.9"          # a jump of 1 V at 5 fs, then 15 fs
    xj = lambda h, sc: md.run(md.Potential(lock, sr, cell, Z, bnd, level=1, tol=1e-12), x, v0, masses, h,
                              int(round(20 / h)), mu=sc)["x"]
    dj = [xj(h, big) - xj(h, -4.9) for h in (.5, .25, .125)]   # the jump's effect, free of the smooth Verlet error
    report("7 programmed mu, a jump: convergence ratio of x(jump) - x(no jump) (~4; ~2 without the split kick)",
           float((dj[0] - dj[1]).norm() / (dj[1] - dj[2]).norm()), 4.6, low=3.4)
    e = trace(.5, 60, n="linear:0=0,30=0.2")
    report("8 constant current: max |H - H0| / |source work|", fluct(e) / abs(e[-1]["work"]), 1e-3)
    report("8 constant current: max |H - H0| / NVE fluctuation", fluct(e) / fluct(a), 3.)

    # 9 Langevin
    kw = dict(mu=-4.7, thermostat="langevin", temperature=600., friction=.05, fix_com=True)
    pots = [md.Potential(lock, sr, cell, Z, bnd, level=1, tol=1e-12) for _ in range(3)]
    r1, r2, r3 = (md.run(p, x, v0, masses, .5, 40, seed=sd, keep=True, **kw) for p, sd in zip(pots, (7, 7, 8)))
    report("9 Langevin: same seed, largest position difference (A)", float((r1["x"] - r2["x"]).abs().max()), 1e-10)
    report("9 Langevin: other seed differs (1 / difference, A^-1)", 1 / float((r1["x"] - r3["x"]).abs().max()), 1e6)
    Hl = fluct(r1["records"])
    report("9 Langevin: max |H - H0| / NVE fluctuation", Hl / fluct(a), 10.)
    report("9 Langevin: max |H - H0| / |heat|", Hl / max(abs(r["heat"]) for r in r1["records"]), 1e-2)
    com = np.array([r["com"] for r in r1["records"]])
    report("9 fix_com: centre-of-mass displacement (A)", float(np.abs(com - com[0]).max()), 1e-11)
    for fix in (False, True):                     # stationary averages on springs, 20000 steps of 2 fs
        hp = Springs(x, cell, Z, bnd)
        # 4 amu on 1 eV / A^2: omega ~ friction (fast decorrelation); BAOAB samples a harmonic configuration
        # distribution exactly at any stable dt, and its kinetic temperature to O((omega dt)^2) ~ 3e-3
        rs = md.run(hp, x, torch.zeros_like(x), np.full(len(x), 4.), 2., 20000, mu=-4.9, thermostat="langevin",
                    temperature=300., friction=.05, seed=11, fix_com=fix, keep=True)["records"][2000:]
        dof = 3 * len(x) - (3 if fix else 0)
        Tm = float(np.mean([r["T"] for r in rs]))
        Um = float(np.mean([r["U"] for r in rs]))
        report(f"9 Langevin on springs (fix_com {fix}): <T> / 300 K - 1", abs(Tm / 300. - 1), .03)
        # springs to fixed points: 3N quadratic coordinates (with fix_com the centre-of-mass mode is frozen)
        report(f"9 Langevin on springs (fix_com {fix}): <U> / (dof kT / 2) - 1",
               abs(Um / (.5 * dof * md.KB * 300.) - 1), .04)

    # 10 schedules, warm start, files, guard, command line
    S = md.Schedule
    tri = S("triangle:-5,-4,100")
    vals = [S("-4.9")(3.), S("const:-4.9")(0.), S("linear:0=1,10=2,10=5,20=5")(5.), S("linear:0=1,10=2,10=5,20=5")(10.),
            S("linear:0=1,10=2")(-1.), S("linear:0=1,10=2")(99.), tri(0.), tri(25.), tri(50.), tri(75.), tri(100.),
            S("sine:-4.8,0.2,40")(10.)]
    want = [-4.9, -4.9, 1.5, 5., 1., 2., -5., -4.5, -4., -4.5, -5., -4.6]
    report("10 schedules (largest deviation)", max(abs(u - w) for u, w in zip(vals, want)), 1e-12)
    pw = md.Potential(lock, sr, cell, Z, bnd, level=1, tol=1e-10)
    pc = md.Potential(lock, sr, cell, Z, bnd, level=1, tol=1e-10, warm=False)
    rw = md.run(pw, x, v0, masses, .5, 30, mu=-4.7, keep=True)
    rc = md.run(pc, x, v0, masses, .5, 30, mu=-4.7, keep=True)
    report("10 warm vs cold start: largest position difference (A)", float((rw["x"] - rc["x"]).abs().max()), 1e-9)
    report("10 warm / cold solver iterations", sum(r["iterations"] for r in rw["records"]) /
           sum(r["iterations"] for r in rc["records"]), .9)
    tmp = Path(os.environ.get("ICTD_CHARGE_LOCK_REPORT_DIR", "/tmp")) / f"md_check_{os.getpid()}"
    res = md.run(md.Potential(lock, sr, cell, Z, bnd, level=1), x, v0, masses, .5, 10, mu=-4.7, out=tmp / "a", every=5)
    lines = (tmp / "a/trace.jsonl").read_text().splitlines()
    nbytes = (tmp / "a/frames.f64").stat().st_size
    end = json.loads((tmp / "a/end.json").read_text())
    ok = (res["status"] == "finished" and len(lines) == 3 and nbytes == 3 * len(x) * 9 * 8 and end["step"] == 10)
    report("10 output files (trace lines, frame bytes, end.json; 1 = wrong)", 0 if ok else 1, 0)
    g = md.run(md.Potential(lock, sr, cell, Z, bnd, level=1), x, v0, masses, .5, 10, mu=-4.7,
               guards=dict(min_distance_A=100.))
    report("10 guard: stops at step 0 on the distance (1 = wrong)",
           0 if (g["status"], g["flags"], g["steps"]) == ("stopped", ["distance"], 0) else 1, 0)
    hot = dict(dt=.05, steps=2, n=1.5)            # ~9000 K, 1.5 e: beyond any customary limit
    g = md.run(md.Potential(lock, sr, cell, Z, bnd, level=1), x, 3 * v0, masses, **hot)
    report("10 no guard by default: a hot, charged run finishes (1 = wrong)",
           0 if g["status"] == "finished" and g["last"]["T"] > 3000 and abs(g["last"]["n"]) > 1 else 1, 0)
    g = md.run(md.Potential(lock, sr, cell, Z, bnd, level=1), x, 3 * v0, masses,
               guards=dict(max_T_K=3000., max_abs_n_e=1.), **hot)
    report("10 the same with guards asked for: stops at step 0 on both (1 = wrong)",
           0 if (g["status"], g["flags"], g["steps"]) == ("stopped", ["temperature", "charge"], 0) else 1, 0)
    report("10 the defaults themselves are all off (1 = not)", 0 if set(md.GUARDS.values()) == {None} else 1, 0)
    ok = g["extremes"]["max_T_K"] == (g["last"]["T"], 0) and set(md.GUARDS) < set(g["extremes"])
    report("10 extremes over the run: every guarded quantity (1 = wrong)", 0 if ok else 1, 0)
    try:
        md.run(md.Potential(lock, sr, cell, Z, bnd, level=1), x, v0, masses, .5, 1, mu=-4.7, guards=dict(max_T=1.))
        ok = False
    except ValueError:
        ok = True
    report("10 an unknown guard is refused (1 = not)", 0 if ok else 1, 0)
    c1 = torch.diag(torch.tensor([40., 40., 40.], dtype=torch.float64))
    for name, x1, Z1 in (("two atoms 18 A apart", [[5., 5., 14.], [23., 5., 14.]], [83, 52]), ("one atom", [[5., 5., 14.]], [83])):
        x1, Z1 = torch.tensor(x1, dtype=torch.float64), torch.tensor(Z1)
        g1 = md.run(md.Potential(lock, sr, c1, Z1, boundary(40.), level=1), x1, torch.zeros_like(x1),
                    md.masses_of(Z1.numpy()), .5, 3, mu=-4.7)
        report(f"10 {name}, no pair in the neighbour list: finishes (1 = not)", 0 if g1["status"] == "finished" else 1, 0)
    fails = Springs(x, cell, Z, bnd, fail_at=3)
    try:
        md.run(fails, x, v0, masses, .5, 10, mu=-4.7, out=tmp / "err")
        raised = False
    except KeyError:
        raised = True
    end = json.loads((tmp / "err/end.json").read_text())
    report("10 an unexpected exception: raised, end.json 'error' (1 = wrong)",
           0 if (raised and end["status"] == "error" and end["step"] == 3) else 1, 0)
    # command line: checkpoints in the training formats
    torch.save(dict(model=lock.state_dict(), config=lock.config, dtype="float64"), tmp / "lock.pt")
    torch.save(dict(model=sr.state_dict(), config=sr.config, dtype="float64"), tmp / "short.pt")
    np.savez(tmp / "init.npz", x=x.numpy(), c=cell.double().numpy(), Z=Z.numpy())
    (tmp / "b.json").write_text(json.dumps(bnd.to_dict()))
    common = ("--lock", tmp / "lock.pt", "--short", tmp / "short.pt", "--boundary", tmp / "b.json", "--level", 1,
              "--print-every", 0)
    code = command_line(*common, "--init", tmp / "init.npz", "--mu", "triangle:-4.9,-4.5,4", "--steps", 8, "--T0", 300,
                        "--thermostat", "langevin", "--temperature", 300, "--fix-com", "--out", tmp / "cli")
    cfg = json.loads((tmp / "cli/config.json").read_text())
    report("10 command line: exit status (0 expected)", code + (0 if cfg.get("lock") else 1), 0)
    circuit = ("--source", "linear:0=-4.9,2=-4.9,2=-4.4", "--rc-time", 5)
    code = command_line(*common, "--init", tmp / "init.npz", *circuit, "--steps", 6, "--T0", 300, "--out", tmp / "cli_rc")
    tr = [json.loads(l) for l in (tmp / "cli_rc/trace.jsonl").read_text().splitlines()]
    ok = code == 0 and len(tr) == 7 and tr[-1]["joule"] > 0 and tr[-1]["current_e_per_fs"] is not None
    report("10 command line, circuit: exit 0, Joule heat > 0 (1 = wrong)", 0 if ok else 1, 0)
    code = command_line(*common, "--init", tmp / "cli_rc/state.npz", *circuit, "--steps", 4, "--out", tmp / "cli_rc2")
    tr2 = [json.loads(l) for l in (tmp / "cli_rc2/trace.jsonl").read_text().splitlines()]
    ok = (code == 0 and tr2[0]["t_fs"] == tr[-1]["t_fs"] and tr2[-1]["t_fs"] == tr[-1]["t_fs"] + 4
          and tr2[0]["joule"] == tr[-1]["joule"] and tr2[0]["work"] == tr[-1]["work"] and tr2[0]["n"] == tr[-1]["n"])
    report("10 command line, continuing from state.npz: time, n, integrals (1 = wrong)", 0 if ok else 1, 0)
    report("10 the same: jump of H, a cold float32 solve against the run's (eV)", abs(tr2[0]["H"] - tr[-1]["H"]), 1e-6)
    cfg = json.loads((tmp / "cli_rc2/config.json").read_text())
    report("10 command line: the electrostatics' defaults, no guards (1 = others)",
           0 if cfg["es_tol"] == 1e-6 and cfg["es_dtype"] == "torch.float32"
           and set(cfg["guards"]) == set(md.GUARDS) and not any(g_ is not None for g_ in cfg["guards"].values())
           else 1, 0)

    # 11 circuit
    def circ(R, dt=.5, steps=30, src="-4.7", n0=None, v=v0, ms=masses, pot=None, **kw):
        pot = pot or md.Potential(lock, sr, cell, Z, bnd, level=1, tol=1e-12)
        res = md.run(pot, x, v, ms, dt, steps, source=src, resistance=R, n0=n0, keep=True, **kw)
        assert res["status"] == "finished", res["flags"]
        return res
    sch = "linear:0=-4.9,5=-4.9,5=-4.4,15=-4.0"
    ref = md.run(md.Potential(lock, sr, cell, Z, bnd, level=1, tol=1e-12), x, v0, masses, .5, 30, mu=sch, keep=True)
    c0 = circ(0., src=sch)
    report("11 circuit R = 0 vs fixed mu: positions (A)", float((c0["x"] - ref["x"]).abs().max()), 1e-10)
    report("11 circuit R = 0 vs fixed mu: n", max(abs(p_["n"] - q_["n"]) for p_, q_ in zip(c0["records"], ref["records"])), 1e-12)
    refn = md.run(md.Potential(lock, sr, cell, Z, bnd, level=1, tol=1e-12), x, v0, masses, .5, 30, n=.05, keep=True)
    ci = circ(math.inf, src=sch, n0=.05)
    report("11 circuit R = inf vs fixed n: positions (A)", float((ci["x"] - refn["x"]).abs().max()), 1e-10)
    # fixed ions (masses 1e15 amu, at rest): exact exponential relaxation and Joule heat
    p0 = md.Potential(lock, sr, cell, Z, bnd, level=1, tol=1e-12).parts(x)
    tau = 5.
    R = tau * p0["k"]
    cf = circ(R, dt=1., steps=20, src="-4.2", n0=0., v=torch.zeros_like(x), ms=np.full(len(x), 1e15))
    neq = (-4.2 - p0["m"]) / p0["k"]
    t_ = np.array([r["t_fs"] for r in cf["records"]])
    n_exact = neq + (0. - neq) * np.exp(-t_ / tau)
    report("11 circuit, fixed ions: n against the exponential", float(np.abs(np.array([r["n"] for r in cf["records"]]) - n_exact).max()), 1e-10)
    q_exact = .5 * p0["k"] * neq ** 2 * (1 - math.exp(-2 * t_[-1] / tau))
    report("11 circuit, fixed ions: Joule heat against k (n0 - n_eq)^2 (1 - exp(-2t/tau)) / 2 (relative)",
           abs(cf["records"][-1]["joule"] / q_exact - 1), 1e-8)
    # moving ions, a source step: energy balance, ~ dt^2
    src = "linear:0=-4.9,5=-4.9,5=-4.3,30=-4.3"
    ca = circ(R, dt=.5, steps=60, src=src)["records"]
    cb = circ(R, dt=.25, steps=120, src=src)["records"]
    report("11 circuit, moving ions: max |H - H0| / |source work|", fluct(ca) / abs(ca[-1]["work"]), 1e-3)
    report("11 circuit, moving ions: fluctuation ratio dt / (dt / 2) (~4)", fluct(ca) / fluct(cb), 4.5, low=3.5)
    report("11 circuit, moving ions: Joule heat / |source work| (> 0)", ca[-1]["joule"] / abs(ca[-1]["work"]), 1., low=1e-3)
    # fixed ions, a source ramp: n(t) = q(t) - s / lam + (n0 - q0 + s / lam) exp(-lam t)
    still = dict(v=torch.zeros_like(x), ms=np.full(len(x), 1e15))
    cr = circ(R, dt=1., steps=20, src="linear:0=-4.9,20=-4.3", n0=0., **still)["records"]
    lam_, s_, q0_ = p0["k"] / R, .6 / 20 / p0["k"], (-4.9 - p0["m"]) / p0["k"]
    n_ramp = lambda t: q0_ + s_ * t - s_ / lam_ + (0. - q0_ + s_ / lam_) * np.exp(-lam_ * t)
    report("11 circuit, fixed ions, a ramp: n against the exact solution",
           max(abs(r["n"] - n_ramp(r["t_fs"])) for r in cr), 1e-10)
    tt = np.linspace(0., 20., 400001)
    nd = s_ * (1 - np.exp(-lam_ * tt)) + lam_ * (q0_ - 0.) * np.exp(-lam_ * tt)
    Jq = R * float(((nd[1:] ** 2 + nd[:-1] ** 2) * .5 * np.diff(tt)).sum())
    report("11 circuit, fixed ions, a ramp: Joule heat against R int (dn/dt)^2 (quadrature, relative)",
           abs(cr[-1]["joule"] / Jq - 1), 1e-6)
    # fixed ions, a jump at a step time: n stays until the jump, then relaxes from there
    cj = circ(R, dt=1., steps=20, src="linear:0=-4.9,5=-4.9,5=-4.3,20=-4.3", **still)["records"]
    q1_ = (-4.3 - p0["m"]) / p0["k"]
    n_jump = lambda t: q0_ if t <= 5 else q1_ + (q0_ - q1_) * math.exp(-(t - 5) / tau)
    report("11 circuit, fixed ions, a jump at a step time: n against the exact response",
           max(abs(r["n"] - n_jump(r["t_fs"])) for r in cj), 1e-10)
    report("11 circuit, fixed ions, a jump: Joule heat against k dq^2 (1 - exp(-2 (t - 5) / tau)) / 2 (relative)",
           abs(cj[-1]["joule"] / (.5 * p0["k"] * (q1_ - q0_) ** 2 * (1 - math.exp(-30 / tau))) - 1), 1e-8)
    # moving ions, a ramp: n(t) converges as dt^2 (a first-order charge update would give ~2)
    nT = [circ(R, dt=h, steps=int(round(15 / h)), src="linear:0=-4.9,15=-4.3")["records"][-1]["n"] for h in (.5, .25, .125)]
    report("11 circuit, moving ions, a ramp: n(15 fs) convergence ratio (~4)", (nT[0] - nT[1]) / (nT[1] - nT[2]), 4.5, low=3.5)
    # tau = 0.2 fs < dt = 0.5 fs (stiff): every step's Joule heat >= 0, H conserved
    cs_ = circ(.2 * p0["k"], dt=.5, steps=40, src="linear:0=-4.9,5=-4.9,5=-4.4,20=-4.0")["records"]
    report("11 circuit, tau < dt: smallest Joule heat of a step (>= 0)",
           float(np.diff([r["joule"] for r in cs_]).min()), 1., low=0.)
    report("11 circuit, tau < dt: max |H - H0| / |source work|", fluct(cs_) / abs(cs_[-1]["work"]), 1e-3)
    # relax_charge against a fine Runge-Kutta integration (constant k: the step's model exact), both branches
    def rk(n0_, m_, k_, mu0_, mu1_, R__, dt_, sub=10000):
        f_ = lambda t, y: (mu0_ + (mu1_ - mu0_) * t / dt_ - m_ - k_ * y) / R__

        def step(t, y, h):
            a1 = f_(t, y); a2 = f_(t + h / 2, y + h / 2 * a1); a3 = f_(t + h / 2, y + h / 2 * a2)
            return y + h / 6 * (a1 + 2 * a2 + 2 * a3 + f_(t + h, y + h * a3))
        h_, n_, J_ = dt_ / sub, n0_, 0.
        for i_ in range(sub):                               # RK4 in half steps; Simpson on (dn/dt)^2 at the
            t_ = i_ * h_                                    # integrated start, middle and end
            nm = step(t_, n_, h_ / 2)
            n1_ = step(t_ + h_ / 2, nm, h_ / 2)
            J_ += R__ * h_ / 6 * (f_(t_, n_) ** 2 + 4 * f_(t_ + h_ / 2, nm) ** 2 + f_(t_ + h_, n1_) ** 2)
            n_ = n1_
        return n_, J_
    worst = 0.
    for x_ in (1e-3, 5e-3, 2e-2, 1., 20.):                 # lam dt: the series branch below 1e-2
        kk, dt_ = 5.5, 1.
        R__ = kk * dt_ / x_
        n_a, J_a = md.relax_charge(.01, -4.8, kk, -4.8, kk, -4.9, -4.5, R__, dt_)
        n_b, J_b = rk(.01, -4.8, kk, -4.9, -4.5, R__, dt_)
        worst = max(worst, abs(n_a - n_b) / 1e-3, abs(J_a / J_b - 1))
    report("11 relax_charge vs Runge-Kutta, lam dt 1e-3..20 (n / 1e-3 e, Joule relative; largest)", worst, 1e-10)
    n_z, J_z = md.relax_charge(.01, -4.8, 5.5, -4.7, 6.5, -4.9, -4.5, 0., 1.)     # R = 0, out of equilibrium
    report("11 relax_charge, R = 0: n = q1 and Joule k0 (q0 - n0)^2 / 2 (largest relative deviation)",
           max(abs(n_z / ((-4.5 + 4.7) / 6.5) - 1), abs(J_z / (.5 * 5.5 * ((-4.9 + 4.8) / 5.5 - .01) ** 2) - 1)), 1e-14)
    # R = 0 at a jump: Joule heat k dq^2 / 2 (fixed ions)
    c00 = circ(0., dt=1., steps=10, src="linear:0=-4.9,5=-4.9,5=-4.3,20=-4.3", **still)["records"]
    report("11 circuit R = 0, a jump: Joule heat against k dq^2 / 2 (relative)",
           abs(c00[-1]["joule"] / (.5 * p0["k"] * (q1_ - q0_) ** 2) - 1), 1e-8)
    # a jump at a step time that rounding puts an ulp off (dt 0.2, jump at 1.2 = 6 x 0.2 + 2e-16), fixed ions
    c12 = circ(R, dt=.2, steps=40, src="linear:0=-4.9,1.2=-4.9,1.2=-4.3,20=-4.3", **still)["records"]
    n12 = lambda t: q0_ if t <= 1.2 + 1e-12 else q1_ + (q0_ - q1_) * math.exp(-(t - 1.2) / tau)
    report("11 circuit, a jump at 1.2 fs with dt 0.2 (rounded step time): n against the exact response",
           max(abs(r["n"] - n12(r["t_fs"])) for r in c12), 1e-10)
    # a fresh run with a jump at t0 = 0: the cell starts in equilibrium with the value before it and charges
    c0j = circ(R, dt=1., steps=10, src="linear:0=-4.9,0=-4.3", **still)["records"]
    report("11 circuit, a jump at t0 of a fresh run: n against the exact response",
           max(abs(r["n"] - (q1_ + (q0_ - q1_) * math.exp(-r["t_fs"] / tau))) for r in c0j), 1e-10)
    # continuing: 20 + 20 steps through state.npz against 40 in one run (Langevin, circuit)
    kw = dict(source=sch, resistance=R, thermostat="langevin", temperature=300., friction=.05, seed=5, fix_com=True)
    newpot = lambda: md.Potential(lock, sr, cell, Z, bnd, level=1, tol=1e-12)
    whole = md.run(newpot(), x, v0, masses, .5, 40, keep=True, **kw)
    md.run(newpot(), x, v0, masses, .5, 20, out=tmp / "seg1", **kw)
    cont, R_ = md.continue_from(tmp / "seg1/state.npz")
    seg2 = md.run(newpot(), masses=masses, dt=.5, steps=20, keep=True, **dict(kw, resistance=R_), **cont)
    report("11 continuing (Langevin, circuit): positions after 20 + 20 vs 40 steps (A)",
           float((seg2["x"] - whole["x"]).abs().max()), 1e-8)
    a_, b_ = whole["records"][-1], seg2["records"][-1]
    report("11 continuing: |H|, |joule|, |work|, |heat|, |t| differences at the end (largest)",
           max(abs(a_[k_] - b_[k_]) for k_ in ("H", "joule", "work", "heat", "t_fs", "n")), 1e-8)

    # a jump at t0 with R = 0: the charge in equilibrium at once (as fixed mu), Joule heat k dq^2 / 2 at t0
    c0r = circ(0., src="linear:0=-4.9,0=-4.3")
    refr = md.run(md.Potential(lock, sr, cell, Z, bnd, level=1, tol=1e-12), x, v0, masses, .5, 30, mu=-4.3, keep=True)
    report("11 circuit R = 0, a jump at t0 of a fresh run vs fixed mu: positions (A)",
           float((c0r["x"] - refr["x"]).abs().max()), 1e-10)
    c0f = circ(0., dt=1., steps=4, src="linear:0=-4.9,0=-4.3", **still)["records"]
    report("11 circuit R = 0, a jump at t0, fixed ions: Joule heat at t0 against k dq^2 / 2 (relative)",
           abs(c0f[0]["joule"] / (.5 * p0["k"] * (q1_ - q0_) ** 2) - 1), 1e-8)
    # continuing on a jump that the first segment ended on, its time rounded an ulp below (3 x 0.3 =
    # 0.8999999999999999): 3 + 12 steps against 15, at fixed mu and in the circuit (R > 0 and R = 0)
    bp = "linear:0=-4.9,0.9=-4.9,0.9=-4.3,30=-4.3"
    worst = 0.
    for name, kw_ in (("mu", dict(mu=bp)), ("rc", dict(source=bp, resistance=R)), ("r0", dict(source=bp, resistance=0.))):
        mode_ = "mu" if "mu" in kw_ else "circuit"
        one = md.run(newpot(), x, v0, masses, .3, 15, keep=True, **kw_)
        md.run(newpot(), x, v0, masses, .3, 3, out=tmp / f"bp_{name}", **kw_)
        cont, _ = md.continue_from(tmp / f"bp_{name}/state.npz", mode_)
        two = md.run(newpot(), masses=masses, dt=.3, steps=12, keep=True, **kw_, **cont)
        worst = max(worst, float((one["x"] - two["x"]).abs().max()),
                    *(abs(one["records"][-1][k_] - two["records"][-1][k_]) for k_ in ("H", "work", "joule", "n", "t_fs")))
    report("11 continuing on a jump an ulp off (mu, R > 0, R = 0): x, H, work, joule, n, t against one run (largest)",
           worst, 1e-8)
    st_t = [float(np.load(tmp / f"bp_{name}/state.npz")["t_fs"]) for name in ("mu", "rc", "r0")]
    report("11 the first segments' state.npz time is the jump's, 0.9 exactly (1 = not)",
           0 if all(t_ == .9 for t_ in st_t) else 1, 0)
    # a fresh run whose t0 is the jump's time an ulp below (t0 = 3 x 0.3): it starts after the jump
    e_ = md.run(newpot(), x, v0, masses, .3, 3, mu=bp, t0=3 * .3, keep=True)["records"]
    report("11 a fresh run, t0 = 3 x 0.3 on a jump at 0.9: mu(t0) = -4.3, t(t0) = 0.9 (deviation)",
           abs(e_[0]["mu"] + 4.3) + abs(e_[0]["t_fs"] - .9), 0.)
    # the trace's time at a jump that rounding puts an ulp off (dt 0.2, jump at 1.2): the jump's
    f_ = md.run(newpot(), x, v0, masses, .2, 8, mu="linear:0=-4.9,1.2=-4.9,1.2=-4.3,9=-4.3", keep=True)["records"]
    report("11 the trace at a jump an ulp off: t = 1.2 exactly and mu after the jump (1 = not)",
           0 if f_[6]["t_fs"] == 1.2 and f_[6]["mu"] == -4.3 else 1, 0)
    # the state's mode and n, mu: integrals only within a mode; a changed schedule at t0 is a booked jump
    keys_mu = set(md.continue_from(tmp / "bp_mu/state.npz", "mu")[0]["carry"])
    keys_nx = set(md.continue_from(tmp / "bp_mu/state.npz", "nx")[0]["carry"])
    report("11 continuing in another mode: integrals dropped, kept in the same mode (1 = wrong)",
           0 if (keys_nx == set() and {"work", "heat", "joule", "H0", "prev"} <= keys_mu) else 1, 0)
    cont, _ = md.continue_from(tmp / "bp_mu/state.npz", "mu")
    seg = md.run(newpot(), masses=masses, dt=.3, steps=4, keep=True, mu=-4.0, **cont)["records"]
    end1 = json.loads((tmp / "bp_mu/end.json").read_text())["last"]
    report("11 continuing with another mu: H continuous (the jump's work booked; eV)", abs(seg[0]["H"] - end1["H"]), 1e-10)
    # another n at fixed n, another n0 in the circuit (R > 0), another source with R = 0: H continuous
    endr = json.loads((tmp / "bp_rc/end.json").read_text())["last"]
    cont, R_ = md.continue_from(tmp / "bp_rc/state.npz", "circuit")
    cont["n0"] = cont["n0"] + .05
    seg_rc = md.run(newpot(), masses=masses, dt=.3, steps=4, keep=True, source=bp, resistance=R_, **cont)["records"]
    end0 = json.loads((tmp / "bp_r0/end.json").read_text())["last"]
    cont, R_ = md.continue_from(tmp / "bp_r0/state.npz", "circuit")
    seg_r0 = md.run(newpot(), masses=masses, dt=.3, steps=4, keep=True, source="-4.0", resistance=0., **cont)["records"]
    md.run(newpot(), x, v0, masses, .3, 3, out=tmp / "nx1", n="0.05")
    endn = json.loads((tmp / "nx1/end.json").read_text())["last"]
    cont, _ = md.continue_from(tmp / "nx1/state.npz", "nx")
    seg_nx = md.run(newpot(), masses=masses, dt=.3, steps=4, keep=True, n="0.12", **cont)["records"]
    report("11 continuing with another n0 (circuit), source (R = 0), n (fixed n): H continuous (largest, eV)",
           max(abs(seg_rc[0]["H"] - endr["H"]), abs(seg_r0[0]["H"] - end0["H"]), abs(seg_nx[0]["H"] - endn["H"])),
           1e-10)
    report("11 continuing with another source at R = 0: the jump's Joule heat booked (1 = none)",
           0 if seg_r0[0]["joule"] > end0["joule"] + 1e-6 else 1, 0)
    S_ = md.Schedule("linear:0=-4.9,1=-4.9,3=0.1")
    J_ = md.Schedule("linear:0=1,10=2,10=5,20=5,20=5,30=6")
    ok = (not S_.jump(3.) and S_.left(3.) == 0.1 and J_.jump(10.) and not J_.jump(20.) and not J_.jump(10. + 1e-9)
          and J_.snap(10000001 * .1, md.snap_tolerance(10000001 * .1, .1)) == 10000001 * .1
          and md.Schedule("linear:0=0,1000000.1=0,1000000.1=1").snap(10000001 * .1, md.snap_tolerance(1e6, .1)) == 1000000.1)
    report("11 schedules: jumps only at repeated times, exact left limit at a kink, snapping at 1e6 fs (1 = wrong)",
           0 if ok else 1, 0)

    # 12 vacuum shorter than the electrostatics cutoff
    xs, cs, Zs, bs = toy(4, n=10, a=8., c=13.)    # vacuum ~10.4 A < 12 A
    xs = xs.double()
    ps = md.Potential(lock, sr, cs, Zs, bs, level=1, tol=1e-12)
    i, j, sh = build_pairs(xs, cs.double(), ps.R, periodic=(True, True, True))
    report("12 pairs through the vacuum in the 3D list (1 = none)", 0 if bool((sh[:, 2] != 0).any()) else 1, 0)
    st = ps(xs, mu=-4.7)
    U = lambda y: md.Potential(lock, sr, cs, Zs, bs, level=1, tol=1e-12)(y, mu=-4.7)["U"]
    idx = [(0, 2), (3, 0), (8, 2)]
    report("12 short vacuum: forces vs central differences of U",
           rel(torch.stack([st["F"][a, d] for a, d in idx]), fd_forces(U, xs, idx, 1e-4)), 1e-6)

    # 13 md_report circuit on a fresh and on a continued run whose t0 is a jump (the continued run carries
    # the first segment's Joule heat in its trace): the Joule heat of the step ~ k dn^2 / 2 for both
    script = Path(__file__).resolve().parents[1] / "scripts" / "md_report.py"
    k0 = float(newpot().parts(x)["k"])
    worst = 0.
    for name, R in (("r5", 5 * k0), ("r0", 0.)):
        md.run(newpot(), x, v0, masses, .5, 40, source="linear:0=-4.9,0=-4.5", resistance=R, out=tmp / f"rep_{name}1")
        cont, R_ = md.continue_from(tmp / f"rep_{name}1/state.npz")
        md.run(newpot(), masses=masses, dt=.5, steps=80, source="linear:20=-4.5,20=-4.9", resistance=R_,
               out=tmp / f"rep_{name}2", **cont)
        for seg in ("1", "2"):
            out = subprocess.run([sys.executable, str(script), "circuit", str(tmp / f"rep_{name}{seg}")],
                                 capture_output=True, text=True)
            rep = json.loads(out.stdout.strip().splitlines()[-1])
            worst = max(worst, abs(rep["joule_of_step_eV"] / rep["half_k_dn2_eV"] - 1) if rep["step_at_t0"] else 9.)
    report("13 md_report, a jump at t0, fresh and continued (R > 0, R = 0): Joule heat of the step / (k dn^2 / 2) - 1"
           " (largest; ~1 if a carried Joule heat is counted)", worst, .2)

    # 14 the electrostatics' accuracy setting on any cell and element: widths at the model's bounds, softest charges
    fast = dict(es_tol=md.ES_TOL, es_dtype=getattr(torch, md.ES_DTYPE))
    worst = dict(F=0., mu=0.)
    cells = [("one atom, 3 x 3 A", torch.tensor([[3., 0, 0], [0, 3., 0], [0, 0, 20.]]), 1),
             ("two atoms, 3 x 25 A", torch.tensor([[3., 0, 0], [0, 25., 0], [0, 0, 24.]]), 2),
             ("oblique, 60 deg", torch.tensor([[7., 0, 0], [3.5, 6.062, 0], [0, 0, 30.]]), 6),
             ("large, 21 x 21 A", hex_cell(21., 40.), 24)]
    for w in (-30., 30., None):                   # sigma at SIGMA_MIN, at sigma_max, mixed
        ml = lock_model(3, scale=.3)
        with torch.no_grad():
            if w is None:
                ml.sig.weight.mul_(40.)
            else:
                ml.sig.weight.zero_()
                ml.sig.bias.fill_(w)
            ml.eta_log_bias.fill_(-6.)
        for name, cc, na in cells:
            cc = cc.double()
            g = torch.Generator().manual_seed(na)
            f = torch.rand(na, 3, generator=g, dtype=torch.float64)
            f[:, 2] = .3 + .15 * torch.arange(na, dtype=torch.float64) / max(1, na - 1)
            Zc, xc, bc = torch.randint(1, 95, (na,), generator=g), f @ cc, boundary(float(cc[2, 2]))
            for q in (0., .5, -.5):
                r = md.Potential(ml, None, cc, Zc, bc, level=1, tol=1e-11)(xc, nx=q)
                o = md.Potential(ml, None, cc, Zc, bc, level=1, **fast)(xc, nx=q)
                worst["F"] = max(worst["F"], float((o["F"] - r["F"]).abs().max() / (1 + r["F"].abs().max())))
                worst["mu"] = max(worst["mu"], abs(o["mu"] - r["mu"]) / (1 + abs(r["mu"])))
    report("14 fast setting, 4 cells x 3 widths x 3 charges, random elements: forces (eV / A, relative above 1)", worst["F"], 1e-4)
    report("14 the same: mu (eV, relative above 1)", worst["mu"], 1e-4)
    ml.sig.weight.zero_()
    ml.sig.bias.fill_(30.)                        # every width at the upper bound: a split at any accuracy holds it
    cc = cells[2][1].double()
    f = torch.rand(6, 3, generator=torch.Generator().manual_seed(6), dtype=torch.float64)
    f[:, 2] = .3 + .03 * torch.arange(6)
    xc, Zc, bc = f @ cc, torch.tensor([1, 6, 26, 47, 79, 92]), boundary(float(cc[2, 2]))
    mus = [md.Potential(ml, None, cc, Zc, bc, level=1, tol=1e-11, es_tol=t)(xc, nx=.3)["mu"] for t in (1e-12, 1e-8, 1e-5)]
    ref = md.Potential(ml, None, cc, Zc, bc, level=1, tol=1e-11)(xc, nx=.3)["mu"]
    report("14 es_tol 1e-12, 1e-8 at the largest width: mu against the lock's own (eV)", max(abs(m_ - ref) for m_ in mus[:2]), 1e-6)
    report("14 es_tol 1e-5 at the largest width: mu (eV)", abs(mus[2] - ref), 1e-3)
    report("14 es_split: 1e-6 keeps the lock's cutoff at tol 1e-6, 1e-12 lengthens it (1 = not)",
           0 if ml.es_split(1e-6) == (ml.rcut_es, 1e-6) and ml.es_split(1e-12)[0] > ml.rcut_es
           and ml.es_split() == (ml.rcut_es, ml.tol_es) else 1, 0)
    pf = md.Potential(ml, None, cc, Zc, bc, level=1, **fast)
    pf.residual_limit = 0.                        # float32 never good enough
    a_ = pf(xc, nx=.3)
    ok = pf.es_dtype == torch.float64 and pf.note is not None
    b_ = md.Potential(ml, None, cc, Zc, bc, level=1, es_tol=md.ES_TOL)(xc, nx=.3)
    report("14 float32 above its residual limit: goes on in float64 (1 = not)", 0 if ok else 1, 0)
    report("14 the same: forces as a float64 run (relative)", rel(a_["F"], b_["F"]), 1e-12)

    class Fails(md.Potential):
        """A float32 solve that does not converge at the sixth configuration."""
        calls = 0

        def _frame(self, *a):
            if self.es_dtype == torch.float32:
                self.calls += 1
                if self.calls == 6:
                    raise md.PcgError("probe")
            return super()._frame(*a)

    for name, kw in (("fixed mu", dict(mu=-4.7)), ("circuit", dict(source="linear:0=-4.7,1=-4.5", resistance=100.))):
        p1, p2 = Fails(lock, sr, cell, Z, bnd, level=1, **fast), md.Potential(lock, sr, cell, Z, bnd, level=1, tol=1e-12)
        r1, r2 = (md.run(q, x, v0, masses, .5, 12, keep=True, **dict(kw)) for q in (p1, p2))
        report(f"14 {name}, a float32 solve fails in mid-run: finishes in float64 (1 = not)",
               0 if r1["status"] == "finished" and p1.note and p1.es_dtype == torch.float64 else 1, 0)
        report(f"14 {name}, the same: positions against float64 throughout (A)", float((r1["x"] - r2["x"]).abs().max()), 1e-5)
    p1 = md.Potential(lock, sr, cell, Z, bnd, level=1, **fast)
    r1 = md.run(p1, x, v0, masses, .5, 12, mu=-4.7)
    report("14 float32, 12 steps: largest solver residual", 9. if p1.note else r1["extremes"]["max_residual"][0], 1e-5)
    p1 = md.Potential(lock, sr, cell, Z, bnd, level=1, **fast)
    r1 = md.run(p1, x, v0, masses, .5, 4, mu=-4.7, guards=dict(max_residual=1.01e-6))
    report("14 a residual guard below float32's reach: goes on in float64 (1 = stops)",
           0 if r1["status"] == "finished" and p1.note else 1, 0)
    report("14 the potential's own residual limit after the run (1 = changed)",
           0 if p1.residual_limit == md.FLOAT32_RESIDUAL else 1, 0)
    # a flat film of one element midway between two equal gates: the uniform charge is the solution, residual 0 / 0
    cg = torch.tensor([[2.46, 0, 0], [1.23, 2.1304, 0], [0, 0, 24.]], dtype=torch.float64)
    bg = bd.Boundary(bd.DipoleLayer(0., .05), (bd.Sheet(6., .5), bd.Sheet(18., .5)), ())
    for na in (1, 2):                             # (one atom: the solution to rounding, both norms ~ 0)
        xg = torch.tensor([[0., 0, .5], [1 / 3, 1 / 3, .5]], dtype=torch.float64)[:na] @ cg
        for name, kw in (("float64", dict()), ("command line's setting", fast)):
            o = md.Potential(ml, None, cg, torch.full((na,), 6), bg, level=1, **kw)(xg, nx=.01)
            report(f"14 symmetric flat film, {na} per cell, {name}: residual", o["residual"], 1e-5 if not kw else 1e-4)


@contextlib.contextmanager
def _float64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


def _write_report(name):
    out = os.environ.get("ICTD_CHARGE_LOCK_REPORT_DIR")
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / f"{name}.json").write_text(json.dumps(RESULTS, indent=1))


def test_charge_lock_md():
    RESULTS.clear()
    with _float64():
        run_checks()
    _write_report("charge_lock_md")
    bad = {k: v for k, v in RESULTS.items() if not v["ok"]}
    assert not bad, "failed checks: " + json.dumps(bad, indent=1)


if __name__ == "__main__":
    with _float64():
        run_checks()
    _write_report("charge_lock_md")
