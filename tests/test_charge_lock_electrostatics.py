"""Checks of slab_electrostatics.Slab and boundary.py (CPU, float64).

  1 brute-force reference: direct reciprocal sum with the exact Gaussian form factors (no Ewald split,
    no mesh, no real space) and the sawtooth moment int(rho saw) by adaptive quadrature, energy and C y,
    neutral and charged columns
  2 C symmetric and positive semidefinite (dense, small cell)
  3 independent of rcut / Gamma, B-spline order and mesh oversampling
  4 forces: autograd against central finite differences
  5 in-plane translation, z translation of neutral columns
  6 2x2 in-plane supercell: energy x 4, potentials repeated, k / 4 for the extra electron
  7 rigid z shift with the gate: d k / d s = -4 pi e^2 / A, d m / d s = 0, autograd agrees (Gaussians
    clear of the ramp; tails inside it change k and m, as the density's do in the DFT code)
  8 gate potential of a delta sheet against its closed form, Gaussian-sheet self energy -> delta
  9 planar potential: field -4 pi e^2 / A between slab and gate, zero beyond the dipole layer
 10 barrier potential against a quadrature of the Gaussian-smoothed profile
 11 ABACUS boundary: values, mu reference = the labels of the example data, barrier = DFT planar potential, check()
 12 WSe2 film (75 atoms, ABACUS boundary): rigid shift slope, timing
 13 atoms and Gaussian plates inside the dipole ramp: energy and planar potential against a literal
    emulation of the ABACUS formulas (saw_function, cal_elec_dipole on a grid, mopopla, etotgatefield,
    cal_ion_dipole, etotefield); per-atom forces of every boundary term against finite differences
 14 refusals and input handling: odd order, cell gradients, oversample, ramp across the cell top,
    autoset with block, ABACUS defaults and booleans, float32 columns
 15 boundary.saw_smooth against adaptive quadrature: value, derivative, second derivative (autograd), widths
    up to 0.15 of the cell, on and opposite the kinks, narrow ramps, a ramp across the cell top

python -m pytest tests/test_charge_lock_electrostatics.py  (or run the file to print the report)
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
from scipy.integrate import quad

from ictc_volth.charge_lock import boundary as bd
from ictc_volth.charge_lock.slab_electrostatics import Slab, ANG, HA

pytest.importorskip("vesin_torch", reason="the default neighbour list needs the optional pme dependency")

E2 = HA * ANG                     # e^2 in eV angstrom
FIX = Path(__file__).resolve().parents[1] / "examples" / "wse2"
RESULTS = {}


def report(name, value, limit):
    ok = value <= limit
    RESULTS[name] = dict(value=float(value), limit=limit, ok=bool(ok))
    print(f"{'ok  ' if ok else 'FAIL'} {name:58s} {value:.3e}  (limit {limit:.0e})", flush=True)
    return ok


def hex_cell(a, c):
    return torch.tensor([[a, 0, 0], [-.5 * a, .5 * math.sqrt(3) * a, 0], [0, 0, c]])


def toy_boundary(c):
    """ABACUS-like proportions on a short cell."""
    return bd.Boundary(bd.DipoleLayer(.80 * c, .05 * c), (bd.Sheet(.80 * c),),
                       (bd.Barrier(((.76 * c, 0.), (.80 * c, 2.7), (.80 * c, 1.3), (.84 * c, 0.))),))


def toy(seed=0, n=10, a=6., c=16.):
    g = torch.Generator().manual_seed(seed)
    cell = hex_cell(a, c)
    frac = torch.rand(n, 3, generator=g)
    frac[:, 2] = .15 + .3 * frac[:, 2]
    x = frac @ cell
    # push apart closer than 1.8 A (rejection on the fly)
    for _ in range(200):
        R = x[:, None] - x[None]
        fr = R @ torch.linalg.inv(cell)
        fr[..., :2] -= torch.round(fr[..., :2])
        d = (fr @ cell).norm(dim=-1) + 1e3 * torch.eye(n)
        i, j = divmod(int(d.argmin()), n)
        if float(d.min()) > 1.8:
            break
        x[i] = torch.rand(3, generator=g) * torch.tensor([1., 1., .3]) @ cell + torch.tensor([0, 0, .15 * c])
    sigma = torch.where(torch.arange(n) % 2 == 0, torch.tensor(1.0), torch.tensor(1.4))
    return x, cell, sigma, toy_boundary(c), g


def columns(n, g, B=3):
    y = torch.randn(B, 4 * n, generator=g)
    y[0, :n] -= y[0, :n].mean()                   # neutral with dipoles
    y[2, :n] = 0                                  # pure dipoles
    y[:, n:] *= .3
    return y


def saw_moments(z_A, sigma_b, c_A, bnd):
    """(int g_i saw, int -g_i' saw) per atom by adaptive quadrature split at the kinks (saw in fractional
    units, the dipole one per bohr), independent of boundary.saw_smooth."""
    dl = bnd.dipole
    z0, w = dl.z_A / c_A, dl.width_A / c_A
    a, b = [], []
    for z, sg in zip(z_A, sigma_b):
        u, s = z / c_A, sg * ANG / c_A
        lo, hi = u - 14 * s, u + 14 * s
        pts = [k + m for k in (z0, z0 + w) for m in (-2, -1, 0, 1, 2) if lo < k + m < hi] or None
        def g(t):
            return math.exp(-.5 * ((t - u) / s) ** 2) / (s * math.sqrt(2 * math.pi))
        def sw(t):
            return float(bd.saw(np.array(t), z0, w))
        kw = dict(points=pts, limit=400, epsabs=1e-14, epsrel=1e-13)
        a.append(quad(lambda t: g(t) * sw(t), lo, hi, **kw)[0])
        # -d/dz g(z - z_i) = (z - z_i) / s^2 g (fractional); / L for dipoles in electron bohr
        b.append(quad(lambda t: (t - u) / s ** 2 * g(t) * sw(t), lo, hi, **kw)[0] / (c_A / ANG))
    return torch.tensor(a), torch.tensor(b)


def reference(x, cell, sigma, bnd, y, gref):
    """Direct reciprocal sum of the exact Gaussian Coulomb energy plus the dipole correction (eV)."""
    xb, cb = x / ANG, cell / ANG
    inv = torch.linalg.inv(cb)
    V = float(torch.det(cb).abs())
    L = float(cb[2, 2])
    reach = [int(math.ceil(gref * float(cb[d].norm()) / (2 * math.pi))) for d in range(3)]
    M = torch.cartesian_prod(*[torch.arange(-r, r + 1) for r in reach]).to(xb)
    G = 2 * math.pi * M @ inv.T
    g2 = G.square().sum(-1)
    k = (g2 > 0) & (g2 < gref ** 2)
    G, g2 = G[k], g2[k]
    n = len(x)
    Y = y.reshape(-1, 4, n)
    ph = torch.exp(-1j * (G @ xb.T)) * torch.exp(-.5 * g2[:, None] * sigma[None] ** 2)   # (NG, n)
    rho = (Y[:, 0] + 0j) @ ph.T - 1j * torch.einsum("bdn,gd,gn->bg", Y[:, 1:] + 0j, G + 0j, ph)
    e = .5 * (4 * math.pi / (V * g2) * rho.abs().square()).sum(-1)
    ma, mb = saw_moments(x[:, 2].tolist(), sigma.tolist(), float(cell[2, 2]), bnd)
    s = Y[:, 0] @ ma + Y[:, 3] @ mb
    return HA * (e + .5 * 4 * math.pi * L * L / V * s * s)


def rel(a, b):
    return float((a - b).abs().max() / b.abs().max())


def run_checks():
    torch.manual_seed(0)
    x, cell, sigma, bnd, g = toy()
    n = len(x)
    y = columns(n, g)
    bnd.check(x.numpy(), cell.numpy(), .5)

    # 1 reference
    S = Slab(x, cell, sigma, bnd)
    print(f"toy: n {n}, Gamma {S.Gamma:.3f} bohr, mesh {S.K}, pairs {len(S.pi)}, line {len(S.Gl)}")
    yr = y.clone().requires_grad_()
    gref = math.sqrt(2 * math.log(1e17)) / float(sigma.min())
    Er = reference(x, cell, sigma, bnd, yr, gref)
    Cr, = torch.autograd.grad(Er.sum(), yr)
    report("1 energy vs direct reciprocal sum", rel(S.energy(y), Er.detach()), 1e-9)
    report("1 C y vs gradient of the direct sum", rel(S.apply(y), Cr), 1e-9)

    # 2 symmetry, PSD
    C = S.apply(torch.eye(4 * n))
    report("2 C symmetric", float((C - C.T).abs().max() / C.abs().max()), 1e-12)
    ev = torch.linalg.eigvalsh(.5 * (C + C.T))
    report("2 C positive semidefinite (-min eig / max eig)", max(0., -float(ev.min()) / float(ev.max())), 1e-12)

    # 3 invariance to the split and the mesh
    E0 = S.energy(y)
    for kw in (dict(rcut_A=7.7), dict(rcut_A=11.), dict(order=6, oversample=2.5), dict(order=10, oversample=1.6)):
        report(f"3 energy with {kw}", rel(Slab(x, cell, sigma, bnd, **kw).energy(y), E0), 1e-8)

    # 4 forces
    xg = x.clone().requires_grad_()
    F, = torch.autograd.grad(Slab(xg, cell, sigma, bnd).energy(y).sum(), xg)
    h = 1e-4
    fd = torch.zeros_like(x)
    for a in range(n):
        for d in range(3):
            xp, xm = x.clone(), x.clone()
            xp[a, d] += h
            xm[a, d] -= h
            fd[a, d] = (Slab(xp, cell, sigma, bnd).energy(y).sum() - Slab(xm, cell, sigma, bnd).energy(y).sum()) / (2 * h)
    report("4 dE/dx autograd vs central differences", rel(F, fd), 1e-7)

    # 5 translations
    t = torch.tensor([.37, -.21, 0.])
    report("5 in-plane translation", rel(Slab(x + t, cell, sigma, bnd).apply(y), S.apply(y)), 1e-9)
    yn = y.clone()
    yn[1, :n] -= yn[1, :n].mean()
    tz = torch.tensor([0, 0, .6])
    report("5 z translation, neutral columns", rel(Slab(x + tz, cell, sigma, bnd).energy(yn), S.energy(yn)), 1e-9)

    # 6 supercell
    reps = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=x.dtype)
    x2 = torch.cat([x + r @ cell for r in reps])
    cell2 = cell * torch.tensor([[2.], [2.], [1.]])
    Y = y.reshape(-1, 4, n)
    y2 = torch.cat([Y] * 4, -1).reshape(len(y), -1)
    S2 = Slab(x2, cell2, sigma.repeat(4), bnd)
    report("6 2x2 supercell energy = 4 x cell", rel(S2.energy(y2), 4 * S.energy(y)), 1e-9)
    report("6 2x2 supercell potentials repeated", rel(S2.apply(y2), torch.cat([S.apply(y).reshape(-1, 4, n)] * 4, -1).reshape(len(y), -1)), 1e-9)
    y1 = torch.zeros(4 * n)
    y1[:n] = 1 / n
    y1[3 * n:] = .05 * torch.randn(n, generator=g)

    def kval(Sx, col):
        return float(Sx.energy(col)) * 2 + 2 * float(col @ Sx.gate_potential()) + 2 * Sx.gate_self()
    k1 = kval(S, y1)
    k2 = kval(S2, torch.cat([y1.reshape(4, n)] * 4, -1).reshape(-1) / 4)
    report("6 2x2 supercell k = k_cell / 4", abs(k2 - k1 / 4) / abs(k1), 1e-9)

    # 7 rigid shift with the gate (Gaussians narrowed so that their tails stay out of the ramp)
    sig7 = .7 * sigma
    A = float(torch.det(cell[:2, :2]).abs())
    plate = 4 * math.pi * E2 / A
    y0 = y[0]
    ks, ms, kg, mg = [], [], [], []
    shifts = (-1., -.5, 0., .5, 1.)
    for s in shifts:
        xs = (x + torch.tensor([0, 0, s])).requires_grad_()
        bnd.check(xs.detach().numpy(), cell.numpy(), .3)
        Sx = Slab(xs, cell, sig7, bnd)
        k = Sx.energy(y1) * 2 + 2 * (y1 @ Sx.gate_potential()) + 2 * Sx.gate_self()
        m = (y0 * Sx.apply(y1)).sum() + y0 @ Sx.gate_potential()
        gk, = torch.autograd.grad(k, xs, retain_graph=True)
        gm, = torch.autograd.grad(m, xs)
        ks.append(float(k)); ms.append(float(m)); kg.append(float(gk[:, 2].sum())); mg.append(float(gm[:, 2].sum()))
    dk = np.diff(ks) / .5
    report("7 rigid shift d k / d s + 4 pi e^2 / A (pieces)", float(np.abs(dk + plate).max() / plate), 1e-8)
    report("7 rigid shift d k / d s + 4 pi e^2 / A (autograd)", float(np.abs(np.array(kg) + plate).max() / plate), 1e-8)
    report("7 rigid shift (m(s) - m(0)) / (plate x 1 A)", float(np.abs(np.array(ms) - ms[2]).max()) / plate, 1e-9)
    report("7 rigid shift d m / d s autograd / plate", float(np.abs(mg).max()) / plate, 1e-8)
    print(f"   plate {-plate:.6f} eV/A, k(s) {np.round(ks, 6)}")

    # 8 gate potential and sheet self energy
    xs1 = torch.tensor([[0., 0., 5.]])
    for sgm in (0.6, 1.2):
        S1 = Slab(xs1, cell, torch.tensor([sgm]), bnd)
        L, V = S1.L, S1.V
        d = ((5. - bnd.sheets[0].z_A) / float(cell[2, 2])) % 1
        closed = -HA * 2 * math.pi * L * L / V * (d * d - d + 1 / 6 + (sgm / L) ** 2) \
            + HA * S1.alpha * S1.s_sheet * float(S1.saw[0])
        report(f"8 gate potential vs closed form (sigma {sgm})", abs(float(S1.gate_potential()[0]) - closed) / abs(closed), 1e-10)
    bw = bd.Boundary(bnd.dipole, (bd.Sheet(bnd.sheets[0].z_A, 1., 1e-4),), bnd.barriers)
    report("8 Gaussian sheet (1e-4 A) self energy -> delta", abs(Slab(x, cell, sigma, bw).gate_self() - S.gate_self()) / S.gate_self(), 1e-3)

    # 9 planar potential
    zt = torch.linspace(0, float(cell[2, 2]), 801)[:-1]
    phi = S.planar_potential(y1[None], zt, extra=torch.ones(1))[0]
    top = float(x[:, 2].max()) + 7 * 1.4 * ANG
    gate = bnd.sheets[0].z_A
    sel = (zt > top) & (zt < gate - .2)
    slope = np.polyfit(zt[sel].numpy(), phi[sel].numpy(), 1)[0]
    report("9 planar field slab-gate vs -4 pi e^2 / A", abs(slope + plate) / plate, 1e-8)
    far = (zt > bnd.dipole.z_A + bnd.dipole.width_A + .2) | (zt < float(x[:, 2].min()) - 7 * 1.4 * ANG)
    slope2 = np.polyfit(torch.where(zt[far] < gate, zt[far] + float(cell[2, 2]), zt[far]).numpy(), phi[far].numpy(), 1)[0]
    report("9 planar field beyond the dipole layer / plate", abs(slope2) / plate, 1e-8)

    # 10 barrier
    zb_ = torch.tensor([[1., 1., .785 * 16.], [2., 3., .81 * 16.], [3., 2., .70 * 16.]])
    sb = torch.tensor([0.3, 0.5, 0.4])
    Sb = Slab(zb_, cell, sb, bnd)
    vb = Sb.barrier_potential()
    from math import erf

    def smooth(z, sA):
        """Gaussian-smoothed piecewise-linear barrier, closed form (no wrap needed here)."""
        tot = 0.
        for z0, z1, v0, v1 in bnd.barriers[0].segments():
            b = (v1 - v0) / (z1 - z0)
            al, be = (z0 - z) / sA, (z1 - z) / sA
            Phi = .5 * (erf(be / math.sqrt(2)) - erf(al / math.sqrt(2)))
            phi = (math.exp(-.5 * al * al) - math.exp(-.5 * be * be)) / math.sqrt(2 * math.pi)
            tot += (v0 + b * (z - z0)) * Phi + b * sA * phi
        return tot
    worst = 0.
    for a in range(3):
        sA, z = float(sb[a]) * ANG, float(zb_[a, 2])
        q_ref = smooth(z, sA)
        dq_ref = (smooth(z + 1e-6, sA) - smooth(z - 1e-6, sA)) / 2e-6 * ANG    # per bohr
        worst = max(worst, abs(float(vb[a]) - q_ref), abs(float(vb[3 * 3 + a]) - dq_ref) / 10)
    report("10 barrier potential vs closed-form smoothing (eV)", worst, 1e-8)

    # 11 ABACUS boundary
    ab = bd.from_abacus(FIX / "inputs/md450K/INPUT", 30.)
    ok = (abs(ab.sheets[0].z_A - 24.6) < 1e-9 and abs(ab.dipole.z_A - 24.6) < 1e-9 and abs(ab.dipole.width_A - 2.4) < 1e-9)
    report("11 ABACUS boundary values", 0. if ok else 1., .5)
    lab = np.load(FIX / "tables/arrays/md450K.npz")
    err = 0.
    for s in range(3):
        gref_ = bd.gate_reference(lab["plane"][s], 30., ab)
        err = max(err, abs(lab["fermi"][s] - gref_ - lab["mu"][s]))
    report("11 gate reference = the data's labels (eV)", err, 1e-9)
    pz = lab["plane"][1]
    u = np.arange(len(pz)) / len(pz)
    fit = (u > .70) & (u < .755)
    res = pz - np.polyval(np.polyfit(u[fit], pz[fit], 1), u)      # vacuum field removed
    ramp = np.clip(u - .82, 0, .08)                               # dipole-correction ramp, slope fitted where
    w = (u > .8805) & (u < .8995)                                 # the barrier is zero
    res = res - np.sum(res[w] * ramp[w]) / np.sum(ramp[w] ** 2) * ramp
    bar = ab.barriers[0].value(u * 30., 30.)
    win = (u > .74) & (u < .90) & (np.abs(u - .84) > 1e-3)
    report("11 ABACUS barrier = DFT neutral planar potential (eV)", float(np.abs(res - bar)[win].max()), 2e-3)
    raised = False
    try:
        ab.check(np.array([[0, 0, 5.], [0, 0, 23.]]), np.diag([10., 10., 30.]))
    except ValueError:
        raised = True
    report("11 check() refuses an atom in the barrier", 0. if raised else 1., .5)
    report("11 JSON round trip", 0. if bd.Boundary.from_dict(json.loads(json.dumps(ab.to_dict()))) == ab else 1., .5)

    # 12 WSe2 film
    d = np.load(FIX / "tables/arrays/md450K.npz")
    xs0, c30 = torch.tensor(d["x"]), torch.tensor(d["c"])
    ab.check(d["x"], d["c"], .5)
    sg = torch.full((len(xs0),), 1.3)
    t0 = time.time()
    S30 = Slab(xs0, c30, sg, ab)
    t1 = time.time()
    nn = len(xs0)
    ye = torch.zeros(4 * nn)
    ye[:nn] = 1 / nn
    t2 = time.time()
    for _ in range(5):
        S30.apply(torch.randn(2, 4 * nn))
    t3 = time.time()
    A30 = float(torch.det(c30[:2, :2]).abs())

    def k_of(sgm):
        out = []
        for s in (-.5, 0., .5):
            Sx = Slab(xs0 + torch.tensor([0, 0, s]), c30, sgm, ab)
            out.append(float(Sx.energy(ye)) * 2 + 2 * float(ye @ Sx.gate_potential()) + 2 * Sx.gate_self())
        return out
    dk30 = np.diff(k_of(torch.full((len(xs0),), .9))) / .5
    report("12 WSe2 film rigid shift d k / d s vs -4 pi e^2 / A (sigma 0.9)", float(np.abs(dk30 + 4 * math.pi * E2 / A30).max()), 1e-8)
    k30 = k_of(sg)
    print(f"   WSe2 film sigma 1.3 bohr: d k / d s {np.round(np.diff(k30) / .5, 8)}")
    print(f"   WSe2 film: A {A30:.3f} A^2, plate {-4 * math.pi * E2 / A30:.6f}, pieces (0.9) {np.round(dk30, 8)}, k(0) {k30[1]:.6f} "
          f"(sheet self {2 * S30.gate_self():.6f}); mesh {S30.K}, pairs {len(S30.pi)}, line {len(S30.Gl)}; "
          f"build {t1 - t0:.2f} s, apply (2 columns) {(t3 - t2) / 5 * 1e3:.0f} ms on CPU")
    ramp_checks()
    refusals()
    smooth_saw()
    bad = [k for k, v in RESULTS.items() if not v["ok"]]
    print("ALL OK" if not bad else f"FAILED: {bad}")
    _write_report("charge_lock_electrostatics")


# ---- 13: inside the ramp --------------------------------------------------------------------------
def saw_function(a, b, x):
    """ABACUS Efield::saw_function (efield.cpp), fractional x in [0, 1]."""
    fac = 1 - b
    if x <= a:
        return x - a + .5 * fac
    if x > a + b:
        return x - a - 1 + .5 * fac
    return .5 * fac - fac * (x - a) / b


def abacus_terms(q, pz, z_A, sig_b, plate_w, cell_A, zgate, pmax, pdec, nz=400000):
    """Gate and dipole-correction energy (eV) of Gaussian electrons (counts q, z dipoles pz; ion charge 0)
    following ABACUS literally: plate potential (Gatefield::add_gatefield, mopopla) on the electron grid,
    etotgatefield with its (nelec - ion) / 12 term, elec dipole = grid sum of rho saw, ion dipole with the
    gate's (nelec - ion) saw(zgate), etotefield. A Gaussian plate (plate_w > 0, not an ABACUS option) is
    treated the same way: its Coulomb terms on the line and its sawtooth moment on the same grid."""
    e2 = 2.
    cb = np.asarray(cell_A) / ANG
    L = cb[2, 2]
    area = abs(np.linalg.det(cb[:2, :2]))
    omega = area * L
    N = float(np.sum(q))
    zf = (np.arange(nz) + .5) / nz
    dz = L / nz
    n = np.zeros(nz)                       # plane-integrated electron density per bohr
    for qi, pi, zi, si in zip(q, pz, np.asarray(z_A) / ANG, sig_b):
        for m in range(-2, 3):
            d = zf * L - zi - m * L
            g1 = np.exp(-.5 * d * d / si ** 2) / (si * math.sqrt(2 * math.pi))
            n += qi * g1 + pi * (d / si ** 2) * g1
    sw = np.array([saw_function(pmax, pdec, t) for t in zf])
    elec_dip = np.sum(n * sw) * dz * L * 4 * math.pi / omega
    out = dict(zf=zf, n=n, dz=dz, L=L, omega=omega)
    if plate_w == 0:
        t = (zf - zgate) - np.round(zf - zgate)
        rho_surface = -N / area * 2 * math.pi
        vg = rho_surface * e2 * L * (-np.abs(t) + 1 / 6) + rho_surface * e2 * L * t * t
        E_pe = np.sum(n * vg) * dz
        etotgate = -e2 * rho_surface * L * N / 12
        ion_dip = N * saw_function(pmax, pdec, zgate) * L * 4 * math.pi / omega
        tot = ion_dip - elec_dip
        out["vg"] = vg * HA / 2
    else:
        ws = plate_w / ANG
        k = np.arange(1, 20001)
        G = 2 * math.pi * k / L
        rho_e = np.fft.fft(n)[1:4001] * np.exp(-1j * math.pi * k[:4000] / nz) * dz
        rho_s = -N * np.exp(-.5 * (G * ws) ** 2)
        W = 4 * math.pi / (omega * G ** 2)
        E_pe = e2 * 2 * np.sum(W[:4000] * np.real(rho_e * np.conj(rho_s[:4000] * np.exp(-1j * G[:4000] * zgate * L))))
        etotgate = e2 * np.sum(W * np.abs(rho_s) ** 2)
        d = ((zf - zgate) + .5) % 1 - .5
        gsh = sum(np.exp(-.5 * ((d + m) * L / ws) ** 2) for m in range(-2, 3)) / (ws * math.sqrt(2 * math.pi))
        sheet_dip = -N * np.sum(gsh * sw) * dz * L * 4 * math.pi / omega
        tot = -elec_dip - sheet_dip
    etotefield = -e2 * (0 - .5 * tot) * tot * omega / (4 * math.pi)
    out["vdip"] = e2 * (0 - tot) * L * sw * HA / 2
    return (E_pe + etotgate + etotefield) * HA / 2, out


def ramp_checks():
    c = 20.
    cell = hex_cell(7., c)
    zgate, pmax, pdec = .82, .82, .08
    g = torch.Generator().manual_seed(11)
    # atoms on both kinks, inside the ramp and in the slab (a check of the convention, not a geometry)
    zs = torch.tensor([3.0, 4.2, 5.1, pmax * c - .3, pmax * c + .6, (pmax + pdec) * c + .2])
    x = torch.rand(len(zs), 3, generator=g) @ cell
    x[:, 2] = zs
    n = len(zs)
    sig = torch.tensor([1.0, 1.3, 0.8, 1.1, 1.4, 0.9])
    q = torch.tensor([0.4, -0.2, 0.7, 0.1, 0.35, 0.25])
    p = 0.2 * torch.randn(3, n, generator=g)
    y = torch.cat([q, p.reshape(-1)])
    N = float(q.sum())
    gref = math.sqrt(2 * math.log(1e17)) / float(sig.min())
    b0 = bd.Boundary(bd.DipoleLayer(pmax * c, pdec * c), (bd.Sheet(zgate * c),), ())
    ma, mb = saw_moments(zs.tolist(), sig.tolist(), c, b0)
    sm = float(q @ ma + p[2] @ mb)
    for name, w in (("delta plate", 0.), ("Gaussian plate 0.5 A at the ramp start", .5)):
        b = bd.Boundary(b0.dipole, (bd.Sheet(zgate * c, 1., w),), ())
        S = Slab(x, cell, sig, b)
        E_mod = float(S.energy(y)) + N * float(y @ S.gate_potential()) + N * N * S.gate_self()
        EH = float(reference(x, cell, sig, b0, y[None], gref)[0]) - HA * .5 * S.alpha * sm * sm   # Hartree only
        Eb, info = abacus_terms(q.numpy(), p[2].numpy(), zs.numpy(), sig.numpy(), w, cell.numpy(), zgate, pmax, pdec)
        report(f"13 ABACUS emulation, atoms in the ramp, {name} (eV)", abs(EH + Eb - E_mod), 1e-8)
        if w == 0:
            # planar potential: v_H (line sum of the same grid density) + v_gate + v_dip
            sel = slice(None, None, 997)
            zf = info["zf"][sel]
            kk = np.arange(1, 4001)
            G = 2 * math.pi * kk / info["L"]
            rho = np.fft.fft(info["n"])[1:4001] * np.exp(-1j * math.pi * kk / len(info["n"])) * info["dz"]
            vH = 2 * HA * np.real(np.exp(1j * np.outer(zf * info["L"], G)) @ (4 * math.pi / (info["omega"] * G ** 2) * rho))
            vab = vH + info["vg"][sel] + info["vdip"][sel]
            vmod = S.planar_potential(y[None], torch.tensor(zf * c), extra=torch.tensor([N]))[0].numpy()
            report("13 planar potential vs ABACUS v_H + v_gate + v_dip (eV)", float(np.abs(vab - vmod).max()), 1e-8)

    # per-atom forces of every boundary term, atoms near the kinks, two plates (one Gaussian), barrier
    bb = bd.Boundary(b0.dipole, (bd.Sheet(zgate * c, .6), bd.Sheet(.5 * c, .4, .3)),
                     (bd.Barrier(((.76 * c, 0.), (.80 * c, 2.7), (.80 * c, 1.3), (.84 * c, 0.))),))
    zq = torch.tensor([1.3, 4.0, 5.0])

    def tot(xx):
        Sx = Slab(xx, cell, sig, bb)
        return (Sx.energy(y) + N * (y @ Sx.gate_potential()) + y @ Sx.barrier_potential()
                + Sx.planar_potential(y[None], zq, extra=torch.tensor([N])).sum() + Sx.dipole_s(y).sum() ** 2)
    xg = x.clone().requires_grad_()
    F, = torch.autograd.grad(tot(xg), xg)
    fd = torch.zeros_like(x)
    h = 1e-5
    for a in range(n):
        for d in range(3):
            xp, xm = x.clone(), x.clone()
            xp[a, d] += h
            xm[a, d] -= h
            fd[a, d] = (tot(xp) - tot(xm)) / (2 * h)
    report("13 boundary-term forces (atoms in the ramp) vs central differences", rel(F, fd), 1e-7)


# ---- 14: refusals and input handling --------------------------------------------------------------
def refusals():
    x, cell, sigma, bnd, g = toy()

    def raises(f, exc):
        try:
            f()
        except exc:
            return 0.
        return 1.
    report("14 odd B-spline order refused", raises(lambda: Slab(x, cell, sigma, bnd, order=7), ValueError), .5)
    report("14 oversample < 1.5 refused", raises(lambda: Slab(x, cell, sigma, bnd, oversample=1.), ValueError), .5)
    report("14 cell with gradients refused",
           raises(lambda: Slab(x, cell.clone().requires_grad_(), sigma, bnd), NotImplementedError), .5)

    def with_(**kw):
        d = bd.read_input(FIX / "inputs/md450K/INPUT")
        d.update({k: str(v) for k, v in kw.items()})
        return {k: v for k, v in d.items() if v != "DROP"}
    ref = bd.from_abacus(FIX / "inputs/md450K/INPUT", 30.)
    report("14 ramp across the cell top refused",
           raises(lambda: bd.from_abacus(with_(efield_pos_max=.95, efield_pos_dec=.08), 30.), NotImplementedError), .5)
    report("14 autoset with block refused",
           raises(lambda: bd.from_abacus(with_(efield_pos_max=-1, efield_pos_dec=-1), 30., frac_z=np.array([.1, .6])),
                  NotImplementedError), .5)
    ok = bd.from_abacus(with_(efield_flag="true", dip_cor_flag=".TRUE.", gate_flag="T", efield_dir="DROP"), 30.) == ref
    report("14 ABACUS booleans and default efield_dir", 0. if ok else 1., .5)
    dflt = bd.from_abacus(with_(zgate="DROP", block_down="DROP", block_up="DROP", block_height="DROP",
                                efield_pos_max=.5, efield_pos_dec=.1), 30.)
    ok = abs(dflt.sheets[0].z_A - 15.) < 1e-12 and np.allclose(dflt.barriers[0].support(), (13.5, 16.5))
    report("14 ABACUS defaults (zgate 0.5, block 0.45 / 0.55)", 0. if ok else 1., .5)
    S = Slab(x, cell, sigma, bnd)
    y = columns(len(x), g)
    report("14 float32 columns", rel(S.apply(y.float()).double(), S.apply(y)), 1e-6)
    S32 = Slab(x, cell, sigma, bnd, dtype=torch.float32)            # float32 operator, float64 geometry
    report("14 float32 operator on float64 geometry: C y", rel(S32.apply(y), S.apply(y)), 1e-5)
    report("14 float32 operator on float64 geometry: energy", rel(S32.energy(y), S.energy(y)), 1e-6)



# ---- 15: saw_smooth ------------------------------------------------------------------------------
def smooth_saw():
    worst_s = worst_d = worst_dd = 0.
    for z0, w in ((.82, .08), (.95, .08), (.3, .002), (.0, .5)):
        for s in (.01, .05, .1, .15):
            us = [z0, z0 + w, z0 + .5, z0 + w + .5, z0 + 1e-9, z0 + w / 2, .123, -2.7, 3.4,
                  float(np.nextafter(z0, -1.)), float(np.nextafter(z0 + w, -1.)), float(np.nextafter(z0 + w, 2.))]
            for u in us:
                kw = dict(limit=800, epsabs=1e-15, epsrel=1e-13)
                lo, hi = u - 14 * s, u + 14 * s
                pts = sorted(k + m for k in (z0, z0 + w) for m in range(-5, 6) if lo < k + m < hi) or None
                g = lambda t: math.exp(-.5 * ((t - u) / s) ** 2) / (s * math.sqrt(2 * math.pi))
                sw = lambda t: float(bd.saw(np.array(t), z0, w))
                S_ref = quad(lambda t: g(t) * sw(t), lo, hi, points=pts, **kw)[0]
                D_ref = quad(lambda t: (t - u) / s ** 2 * g(t) * sw(t), lo, hi, points=pts, **kw)[0]
                # second derivative: sum over kink images of jump * g(kink)
                DD_ref = sum(j * g(k + m) for k, j in ((z0, -1 / w), (z0 + w, 1 / w)) for m in range(-5, 6))
                ut = torch.tensor(u, requires_grad=True)
                S, D = bd.saw_smooth(ut, z0, w, s)
                dD, = torch.autograd.grad(D, ut)
                worst_s = max(worst_s, abs(float(S) - S_ref))
                worst_d = max(worst_d, abs(float(D) - D_ref) * w)
                worst_dd = max(worst_dd, abs(float(dD) - DD_ref) * w * s)
    report("15 saw_smooth value vs quadrature", worst_s, 1e-11)
    report("15 saw_smooth derivative vs quadrature (x w)", worst_d, 1e-11)
    report("15 saw_smooth second derivative (autograd) vs kink sum (x w s)", worst_dd, 1e-11)
    try:
        bd.saw_smooth(torch.tensor(.3), .82, .08, .2)
        refused = 0.
    except ValueError:
        refused = 1.
    report("15 saw_smooth refuses widths above 0.15 (0 = refused)", 1. - refused, 0.)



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


def test_charge_lock_electrostatics():
    RESULTS.clear()
    with _float64():
        run_checks()
    _assert_all_ok()


if __name__ == "__main__":
    with _float64():
        run_checks()
