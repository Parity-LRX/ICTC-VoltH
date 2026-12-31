"""Checks of lock2 (CPU, float64), with randomised network weights so that every channel is active.

  1 symmetry: rotation about the slab normal, in-plane translation, atom permutation
  2 constraint and stationarity of the two columns
  3 E*(n) = a + m n + k n^2 / 2 against a direct solve at n = 0.7, and against dense linear algebra
    (KKT system with the dense operator, no CG); C + H positive definite on sum q = 0
  4 forces at fixed mu and at fixed n against central finite differences (re-solved at each geometry)
  5 implicit differentiation: parameter gradient of a loss on forces, columns' planar potential and a, m, k
    against central finite differences in the parameters; the same without implicit must be wrong
  6 rigid z shift: d k / d s = -4 pi e^2 / A, d m / d s = d a / d s = 0
  7 2x2 in-plane supercell: a x 4, m unchanged, k / 4
  8 other chemistries (three elements, light elements): finite, constrained, converged
  9 WSe2 film (75 atoms, ABACUS boundary): iterations and timing
 10 smooth at symmetric sites: force constant (F(delta) - F(0)) / delta of an atom displaced from an
    in-plane inversion centre is the same for delta = 1e-6 and 1e-4 A (no cusp from a norm of a vanishing vector or tensor)
 11 refusals and frame condition: vacuum along c shorter than the network cutoff, an element outside the
    training set, a level on a single-level model; a second level changes m, k and carries gradients

python -m pytest tests/test_charge_lock_model.py  (or run the file to print the report)
"""
import json
import os
import contextlib
import math
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from ictc_volth.charge_lock import boundary as bd
from ictc_volth.charge_lock.slab_electrostatics import ANG, HA
from ictc_volth.charge_lock.lock import ChargeLock, LockFrame, forces, pcg

pytest.importorskip("vesin_torch", reason="the default neighbour list needs the optional pme dependency")

E2 = HA * ANG
FIX = Path(__file__).resolve().parents[1] / "examples" / "wse2"
RESULTS = {}


def report(name, value, limit):
    ok = bool(value <= limit)
    RESULTS[name] = dict(value=float(value), limit=limit, ok=ok)
    print(f"{'ok  ' if ok else 'FAIL'} {name:62s} {value:.3e}  (limit {limit:.0e})", flush=True)


def rel(a, b):
    return float((a - b).abs().max() / b.abs().max())


def hex_cell(a, c):
    return torch.tensor([[a, 0, 0], [-.5 * a, .5 * math.sqrt(3) * a, 0], [0, 0, c]])


def boundary(c):
    return bd.Boundary(bd.DipoleLayer(.80 * c, .05 * c), (bd.Sheet(.80 * c),),
                       (bd.Barrier(((.76 * c, 0.), (.80 * c, 2.7), (.80 * c, 1.3), (.84 * c, 0.))),))


def toy(seed=0, n=10, a=6.5, c=24., Zs=(83, 52), lo=.15, hi=.35):
    g = torch.Generator().manual_seed(seed)
    cell = hex_cell(a, c)
    x = torch.zeros(n, 3)
    k = 0
    while k < n:
        t = torch.rand(3, generator=g)
        t[2] = lo + (hi - lo) * t[2]
        p = t @ cell
        if k:
            fr = (x[:k] - p) @ torch.linalg.inv(cell)
            fr[:, :2] -= torch.round(fr[:, :2])
            if float((fr @ cell).norm(dim=1).min()) < 2.4:
                continue
        x[k] = p
        k += 1
    Z = torch.tensor([Zs[i % len(Zs)] for i in range(n)])
    return x, cell, Z, boundary(c)


def model(seed=1, scale=.3):
    """Random weights, with the vector and tensor channels and the bonds scaled up so that every term of
    H and b is order one (anisotropy |tau|_F up to its bound, dipole fields zeta, bond hardness)."""
    torch.manual_seed(seed)
    m = ChargeLock().double()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(scale * torch.randn_like(p) * (p.abs().mean() + .1))
        for lin, f in ((m.zeta, 300.), (m.tA, 400.), (m.tB, 400.), (m.t_rbf, 600.), (m.bond_rbf, 10.)):
            lin.weight.mul_(f)
        m.bond_log_bias.fill_(0.)
        for layer in m.layers:
            layer.W.weight.mul_(3.)
    return m


def amk(mdl, x, cell, Z, bnd, implicit=False):
    fr = mdl.frame(x, cell, Z, bnd)
    Y = fr.solve(implicit)
    return fr, Y, fr.amk(Y)


def run_checks():
    mdl = model()
    x, cell, Z, bnd = toy()
    n = len(x)
    bnd.check(x.numpy(), cell.numpy(), 1.)
    fr, Y, (a, m, k) = amk(mdl, x, cell, Z, bnd)
    P = fr.P
    kp = P["K"].diagonal(dim1=1, dim2=2).mean(-1)
    tau = (P["K"] / kp[:, None, None] - torch.eye(3)).flatten(1).norm(dim=1)
    print(f"toy: n {n}, a {float(a):.6f}, m {float(m):.6f}, k {float(k):.6f}, cg iterations {fr.iterations}, "
          f"bonds {len(P['kappa'])}\n   |tau|_F {float(tau.min()):.2f}..{float(tau.max()):.2f}, |zeta| "
          f"{float(P['zeta'].norm(dim=1).min()):.2f}..{float(P['zeta'].norm(dim=1).max()):.2f} eV/(e bohr), chi "
          f"{float(P['chi'].min()):.2f}..{float(P['chi'].max()):.2f}, kappa_ij max {float(P['kappa'].max()):.2f}, "
          f"|p| max {float(Y[:, 1:].norm(dim=1).max()):.3f} e bohr, |q0| max {float(Y[0, 0].abs().max()):.3f} e")

    # 1 symmetry
    th = .7
    Rz = torch.tensor([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1.]])
    shift = torch.tensor([1.3, -.4, 0.])
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(5))
    xr = (x @ Rz.T + shift)[perm]
    fr2, Y2, (a2, m2, k2) = amk(mdl, xr, cell @ Rz.T, Z[perm], bnd)
    report("1 a, m, k under rotation about z + translation + permutation",
           max(abs(float(a2 - a)), abs(float(m2 - m)), abs(float(k2 - k))) / abs(float(k)), 1e-10)
    Yr = Y.clone()
    Yr[:, 1:] = torch.einsum("ab,kbn->kan", Rz, Y[:, 1:])
    report("1 columns rotate and permute", rel(Y2, Yr[:, :, perm]), 1e-9)
    xg = x.clone().requires_grad_()
    F1, _ = forces(mdl.frame(xg, cell, Z, bnd), mu=-4.5)
    xg2 = xr.clone().requires_grad_()
    F2, _ = forces(mdl.frame(xg2, cell @ Rz.T, Z[perm], bnd), mu=-4.5)
    report("1 forces rotate and permute (mesh accuracy, tol_es 1e-10)", rel(F2, (F1 @ Rz.T)[perm]), 3e-9)

    # 2 constraint and stationarity
    report("2 sum q: neutral 0, one-electron column 1", max(abs(float(Y[0, 0].sum())), abs(float(Y[1, 0].sum()) - 1)), 1e-13)
    report("2 stationarity residual |P(My + rhs)| / |P rhs|", fr.residual(Y), 1e-11)

    # 3 quadratic E*(n) and dense check
    nx = .7
    rhs = fr.rhs.reshape(2, 4, n)
    r1 = (rhs[0] + nx * rhs[1])[None]
    Yp = torch.zeros_like(r1)
    Yp[0, 0] = nx / n
    with torch.no_grad():
        z, _ = pcg(fr.M, -(fr.M(Yp) + r1), fr.dinv)
        Yd = Yp + z
        Ed = .5 * (Yd * fr.M(Yd)).sum() + (r1 * Yd).sum() + nx * nx * fr.e_g
    report("3 E*(0.7) direct vs a + m n + k n^2 / 2", abs(float(Ed - LockFrame.canonical(a, m, k, nx))) / abs(float(k)), 1e-11)
    report("3 y(0.7) direct vs y0 + 0.7 y1", rel(Yd[0], Y[0] + nx * Y[1]), 1e-10)
    with torch.no_grad():
        Md = fr.M(torch.eye(4 * n).reshape(4 * n, 4, n)).reshape(4 * n, 4 * n)
    report("3 C + H symmetric", float((Md - Md.T).abs().max() / Md.abs().max()), 1e-12)
    Md = .5 * (Md + Md.T)
    T = torch.eye(4 * n)
    T[:n, :n] -= 1. / n
    U = torch.linalg.svd(T)[0][:, :4 * n - 1]                 # orthonormal basis of sum q = 0
    ev = torch.linalg.eigvalsh(U.T @ Md @ U)
    report("3 C + H positive definite on sum q = 0 (-min / max eig)", max(0., -float(ev.min()) / float(ev.max())), 0.)
    print(f"   eigenvalues on the tangent: min {float(ev.min()):.4f}, max {float(ev.max()):.2f} eV")
    # KKT: [M 1q; 1q^T 0] [y; -lam] = [-rhs; n]
    e1 = torch.zeros(4 * n)
    e1[:n] = 1
    KKT = torch.zeros(4 * n + 1, 4 * n + 1)
    KKT[:4 * n, :4 * n] = Md
    KKT[:4 * n, -1] = e1
    KKT[-1, :4 * n] = e1
    sol = torch.linalg.solve(KKT, torch.stack([torch.cat([-rhs[c].reshape(-1), torch.tensor([float(c)])]) for c in (0, 1)], 1))
    yk = sol[:4 * n].T
    ak = .5 * yk[0] @ Md @ yk[0] + rhs[0].reshape(-1) @ yk[0]
    mk = yk[0] @ Md @ yk[1] + rhs[0].reshape(-1) @ yk[1] + rhs[1].reshape(-1) @ yk[0]
    kk = yk[1] @ Md @ yk[1] + 2 * rhs[1].reshape(-1) @ yk[1] + 2 * fr.e_g
    report("3 a, m, k vs dense KKT solve", max(abs(float(ak - a)), abs(float(mk - m)), abs(float(kk - k))) / abs(float(k)), 1e-10)

    # 4 forces
    for label, kw in (("fixed mu -4.5", dict(mu=-4.5)), ("fixed n 0.4", dict(nx=.4))):
        xg = x.clone().requires_grad_()
        F, _ = forces(mdl.frame(xg, cell, Z, bnd), **kw)
        fd = torch.zeros_like(x)
        h = 1e-4
        for i in range(n):
            for d in range(3):
                vals = []
                for sgn in (1, -1):
                    xp = x.clone()
                    xp[i, d] += sgn * h
                    f_, Yp_, (a_, m_, k_) = amk(mdl, xp, cell, Z, bnd)
                    vals.append(float(LockFrame.grand(a_, m_, k_, kw["mu"])[0]) if "mu" in kw
                                else float(LockFrame.canonical(a_, m_, k_, kw["nx"])))
                fd[i, d] = -(vals[0] - vals[1]) / (2 * h)
        report(f"4 forces ({label}) vs central differences", rel(F, fd), 1e-7)

    # 5 implicit gradients
    params = [p for p in mdl.parameters()]
    gen = torch.Generator().manual_seed(3)
    dirs = [torch.randn(p.shape, generator=gen) for p in params]
    wF = torch.randn(n, 3, generator=gen)
    zq = torch.tensor([2.0, 5.5, 9.0, 12.0])
    wz = torch.randn(len(zq), generator=gen)

    def loss(implicit=True, create=True, tol=1e-12):
        xg = x.clone().requires_grad_()
        frx = mdl.frame(xg, cell, Z, bnd, tol=tol)
        F, info = forces(frx, mu=-4.5, implicit=implicit, create_graph=create)
        Yc = info["Y"]
        phi = frx.slab.planar_potential(Yc[1].reshape(1, -1), zq, extra=torch.ones(1))[0]
        return (wF * F).sum() + (wz * phi).sum() + .1 * (info["a"] + info["m"] + info["k"])
    L = loss()
    grads = torch.autograd.grad(L, params, allow_unused=True)
    dd = sum(float((g * v).sum()) for g, v in zip(grads, dirs) if g is not None)
    def central(h):              # the loss re-solved to tol 1e-14 (noise below 1e-13)
        vals = []
        with torch.no_grad():
            for sgn in (1, -1):
                for p, v in zip(params, dirs):
                    p.add_(sgn * h * v)
                with torch.enable_grad():
                    vals.append(float(loss(implicit=False, create=False, tol=1e-14)))
                for p, v in zip(params, dirs):
                    p.sub_(sgn * h * v)
        return (vals[0] - vals[1]) / (2 * h)
    f1, f2 = central(4e-5), central(2e-5)
    fdd = (4 * f2 - f1) / 3      # Richardson: truncation O(h^4)
    report("5 d loss / d theta (forces, planar potential, a m k) vs FD", abs(dd - fdd) / abs(fdd), 1e-7)
    Ln = loss(implicit=False, create=True)
    gn = torch.autograd.grad(Ln, params, allow_unused=True)
    ddn = sum(float((g * v).sum()) for g, v in zip(gn, dirs) if g is not None)
    print(f"   directional derivative: implicit {dd:.8f}, finite difference {fdd:.8f}, without implicit {ddn:.8f}")
    report("5 without implicit the gradient is wrong (1 / relative error)", abs(fdd) / max(abs(ddn - fdd), 1e-300), 1e2)

    # 6 rigid shift
    A = float(torch.det(cell[:2, :2]).abs())
    plate = 4 * math.pi * E2 / A
    vals = []
    for s in (-1., -.5, 0., .5, 1.):
        _, _, t = amk(mdl, x + torch.tensor([0, 0, s]), cell, Z, bnd)
        vals.append([float(u) for u in t])
    vals = np.array(vals)
    dv = np.diff(vals, axis=0) / .5
    report("6 rigid shift d k / d s + 4 pi e^2 / A (relative)", float(np.abs(dv[:, 2] + plate).max()) / plate, 1e-8)
    report("6 rigid shift d m / d s, d a / d s (/ plate)", float(np.abs(dv[:, :2]).max()) / plate, 1e-8)

    # 7 supercell
    reps = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=x.dtype)
    x4 = torch.cat([x + r @ cell for r in reps])
    c4 = cell * torch.tensor([[2.], [2.], [1.]])
    _, _, (a4, m4, k4) = amk(mdl, x4, c4, Z.repeat(4), bnd)
    report("7 2x2 supercell: a x 4, m, k / 4",
           max(abs(float(a4 - 4 * a)), abs(float(m4 - m)), abs(float(4 * k4 - k))) / abs(float(k)), 1e-9)

    # 8 chemistries
    worst = 0.
    for Zs in ((83, 52, 53), (74, 34), (6, 8, 1, 7), (3, 9)):
        xc, cc, Zc, bc = toy(seed=7, n=12, Zs=Zs)
        f_, Yc, t = amk(mdl, xc, cc, Zc, bc)
        ok = all(math.isfinite(float(u)) for u in t) and float(t[2]) > 0
        worst = max(worst, f_.residual(Yc), abs(float(Yc[1, 0].sum()) - 1), 0. if ok else 1.)
        print(f"   Z {Zs}: a {float(t[0]):+.5f} m {float(t[1]):+.5f} k {float(t[2]):.5f}, cg {f_.iterations}")
    report("8 other chemistries: finite, k > 0, constrained, converged", worst, 1e-11)

    # 9 WSe2 film
    d = np.load(FIX / "tables/arrays/md450K.npz")
    ab = bd.from_abacus(FIX / "inputs/md450K/INPUT", 30.)
    xs, cs, Zs = torch.tensor(d["x"]), torch.tensor(d["c"]), torch.tensor(d["Z"])
    t0 = time.time()
    xg = xs.clone().requires_grad_()
    frs = mdl.frame(xg, cs, Zs, ab)
    t1 = time.time()
    F, info = forces(frs, mu=-4.9)
    t2 = time.time()
    frt = mdl.frame(xs.clone().requires_grad_(), cs, Zs, ab)
    Ft, it = forces(frt, mu=-4.9, implicit=True)
    (Ft.square().sum() + it["a"]).backward()
    t3 = time.time()
    report("9 WSe2 film stationarity residual", frs.residual(info["Y"]), 1e-11)
    print(f"   WSe2 film: a {float(info['a']):.5f} m {float(info['m']):.5f} k {float(info['k']):.5f}; cg {frs.iterations} "
          f"(both columns); frame {t1 - t0:.2f} s, solve + forces {t2 - t1:.2f} s, training step "
          f"(implicit forces, backward) {t3 - t2:.2f} s, cg there {frt.iterations}; CPU")
    # 10 symmetric sites: four atoms on a 2x2 supercell of a hexagonal net, each an inversion centre
    a0, c0 = 4.2, 26.
    cell1 = hex_cell(a0, c0)
    cs2 = cell1 * torch.tensor([[2.], [2.], [1.]])
    x0 = torch.cat([torch.tensor([[0., 0., 6.]]) + torch.tensor([i, j, 0.]) @ cell1 for i in range(2) for j in range(2)])
    Z0 = torch.tensor([52, 52, 52, 52])
    b0 = boundary(c0)
    worst = 0.
    F0, _ = forces(mdl.frame(x0.clone().requires_grad_(), cs2, Z0, b0, tol=1e-13), mu=-4.)
    for d in range(3):              # along z the layer is not a symmetric site (the gate): F(0) != 0
        kc = []
        for dl in (1e-6, 1e-4):
            xd = x0.clone()
            xd[0, d] += dl
            F, _ = forces(mdl.frame(xd.requires_grad_(), cs2, Z0, b0, tol=1e-13), mu=-4.)
            kc.append(float(F[0, d] - F0[0, d]) / dl)
        print(f"   symmetric site, direction {d}: F / delta {kc[0]:+.7e} (1e-6 A), {kc[1]:+.7e} (1e-4 A)")
        worst = max(worst, abs(kc[0] - kc[1]) / abs(kc[1]))
    report("10 force constant at an in-plane inversion centre, delta 1e-6 vs 1e-4 A", worst, 1e-4)

    # 11 refusals and the frame condition
    def refused(fn):
        try:
            fn()
        except ValueError:
            return 0.
        return 1.
    xt, ct, Zt, bt = toy()
    short = ct.clone()
    short[2, 2] = float(xt[:, 2].max() - xt[:, 2].min()) + mdl.rc - .1
    report("11 vacuum along c shorter than the network cutoff refused",
           refused(lambda: mdl.parameters_of(xt, short, Zt)), 0.)
    mt = ChargeLock().double()
    mt.mark_trained(torch.tensor([83, 52]))
    report("11 element outside the training set refused", refused(lambda: mt.parameters_of(xt, ct, torch.tensor([83, 53] * 5))), 0.)
    report("11 level 1 on a single-level model refused", refused(lambda: mt.parameters_of(xt, ct, Zt, level=1)), 0.)
    torch.manual_seed(5)
    ml = ChargeLock(levels=2).double()
    with torch.no_grad():
        ml.level_emb.weight.normal_()
    outs = []
    for lv in (0, 1):
        fl = ml.frame(xt, ct, Zt, bt, level=lv)
        outs.append(fl.amk(fl.solve()))
    dm = max(abs(float(outs[0][1] - outs[1][1])), abs(float(outs[0][2] - outs[1][2])))
    fl = ml.frame(xt, ct, Zt, bt, level=1)
    _, m_, k_ = fl.amk(fl.solve())
    g, = torch.autograd.grad(m_ + k_, ml.level_emb.weight)
    print(f"   levels: |m, k change| {dm:.3e}, |grad level 1| {float(g[1].norm()):.3e}, |grad level 0| {float(g[0].norm()):.1e}")
    report("11 second level changes m, k and only its row gets gradients (1 / change, |grad row 0|)",
           max(1 / max(dm, 1e-300), float(g[0].norm())) if float(g[1].norm()) > 0 else 1., 1e3)

    bad = [k for k, v in RESULTS.items() if not v["ok"]]
    print("ALL OK" if not bad else f"FAILED: {bad}")
    _write_report("charge_lock_model")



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


def _assert_all_ok():
    bad = {k: v for k, v in RESULTS.items() if not v["ok"]}
    assert not bad, "failed checks: " + json.dumps(bad, indent=1)


def test_charge_lock_model():
    RESULTS.clear()
    with _float64():
        run_checks()
    _assert_all_ok()


if __name__ == "__main__":
    with _float64():
        run_checks()
