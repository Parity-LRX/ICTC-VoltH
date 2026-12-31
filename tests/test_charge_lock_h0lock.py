"""The charge lock of kind 'h0gnn' (lock.py): its response parameters read from the H0 trunk's carriers.

An untrained Reference-f decoder of this package (random weights, float64), a 10-atom Bi / Te slab and an
8-atom cluster in a cell far wider than the cutoffs (no periodic image within them, so that any 3D rotation and
the inversion are symmetries): the Cartesian maps of the l = 1, 2 carriers, the parameters under O(3) (zeta a
polar vector, the anisotropy a symmetric traceless tensor, the rest invariant), m and k under in-plane symmetry,
their position derivatives against central differences, the training's cached z and dz/dx against the live
model (values, derivatives and the gradient of a force loss in the parameters), a load_lock round trip, the
fixed-mu MD potential through the trunk, the default kind unchanged, the Gaussian widths read from the trunk too
(sigma_source 'trunk': their spread, O(3), derivatives through them), and the MD potential with a short-range
head sharing the trunk. CPU, a few minutes. Report lines 'ok' / 'FAIL' with the value and its limit;
ICTD_CHARGE_LOCK_REPORT_DIR collects them.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
pytest.importorskip("vesin_torch", reason="the default neighbour list needs the optional pme dependency")

from ictc_volth.charge_lock import lock as L2  # noqa: E402
from ictc_volth.charge_lock import md  # noqa: E402
from ictc_volth.charge_lock.h0_gnn import Harmonics  # noqa: E402
from ictc_volth.charge_lock.lock import ChargeLock, load_lock  # noqa: E402
from ictc_volth.charge_lock.lock import forces as lock_forces  # noqa: E402
from ictc_volth.charge_lock.short_range import energy_forces  # noqa: E402
from ictc_volth.charge_lock.short_training import h0_jacobian, h0gnn_config, h0gnn_map  # noqa: E402
from ictc_volth.charge_lock.training import grads_xz  # noqa: E402
from test_charge_lock_h0 import trunk_random  # noqa: E402
from test_charge_lock_h0gnn import cluster, rotation, wigner  # noqa: E402
from test_charge_lock_h0gnn import head as short_h0  # noqa: E402
from test_charge_lock_md import fd_forces, rel, toy  # noqa: E402

RESULTS = {}
NB = "vesin_torch_cell_list"


def report(name, value, limit, low=None):
    ok = bool(value <= limit) and (low is None or bool(value >= low))
    RESULTS[name] = dict(value=float(value), limit=limit, low=low, ok=ok)
    rng = f"[{low:.1e}, {limit:.1e}]" if low is not None else f"(limit {limit:.0e})"
    print(f"{'ok  ' if ok else 'FAIL'} {name:66s} {value:.3e}  {rng}", flush=True)


def lock_h0(trunk, frames, seed=4, scale=.1, sigma="element", sig_scale=1.):
    bm = h0gnn_map(trunk, NB, frames, 16, 4, 3, "no")
    cfg = dict(trunk.config(), **h0gnn_config(bm, 3))
    torch.manual_seed(seed)
    m = ChargeLock(F=16, nb=6, rc=5., layers=2, levels=2, neighbor_backend=NB, h0=cfg, channels=4,
                   sigma_source=sigma).double()
    m.attach_trunk(trunk)
    m.set_feature_map(bm["mean"], bm["scale"], bm["proj"], bm["cproj"])
    with torch.no_grad():
        for p in m.parameters():
            p.add_(scale * torch.randn_like(p) * (p.abs().mean() + .1))
        m.sig.weight.mul_(sig_scale)          # (sigma from the trunk: a spread that the checks can see)
    return m, bm


def dense_bonds(P, n):
    K = torch.zeros(n, n, dtype=P["kappa"].dtype)
    K[P["bi"], P["bj"]] = P["kappa"].detach()
    return K


def mk(model, x, cell, Z, bnd, z=None, J=None, train=False):
    """m, k and their position derivatives as training.predict forms them (cached z and dz/dx if given)."""
    xx = x.clone().requires_grad_()
    zz = z.clone().requires_grad_() if z is not None else None
    fr = model.frame(xx, cell, Z, bnd, tol=1e-12, level=1, z=zz)
    Y = fr.solve(implicit=train)
    _, m, k = fr.amk(Y)
    gm = grads_xz(fr, m, xx, zz, J, create_graph=train, retain_graph=True)
    gk = grads_xz(fr, k, xx, zz, J, create_graph=train, retain_graph=train)
    return m, k, gm, gk


def run_checks():
    trunk = trunk_random()
    harm = Harmonics(trunk.spec["package"])
    R = rotation(.7, 1.1, -.4)

    # 1 the Cartesian forms of the l = 1, 2 carriers: A D1(R) = R A, G D2(R) = R G R^T
    A, G = harm.cartesian(1), harm.cartesian(2)
    D1, D2 = wigner(harm, 1, R), wigner(harm, 2, R)
    report("1 l = 1 carrier to vector: A D(R) - R A (largest entry)", float((A @ D1 - R @ A).abs().max()), 1e-10)
    lhs = torch.einsum("abk,kl->abl", G, D2)
    rhs = torch.einsum("ac,cdl,bd->abl", R, G, R)
    report("1 l = 2 carrier to tensor: G D(R) - R G R^T (largest entry)", float((lhs - rhs).abs().max()), 1e-10)
    report("1 l = 2 tensors symmetric and traceless (largest entry)",
           max(float((G - G.transpose(0, 1)).abs().max()), float(torch.einsum("aak->k", G).abs().max())), 1e-12)
    report("1 the maps have full rank (smallest singular value, low bound)",
           min(float(torch.linalg.svdvals(A).min()), float(torch.linalg.svdvals(G.reshape(9, 5)).min())), 1e9,
           low=1e-3)

    # 2 the parameters under O(3) (cluster, no periodic image in reach)
    xc, cc, Zc, c0 = cluster()
    mc, _ = lock_h0(trunk, [dict(id="cl", x=xc, c=cc, Z=Zc, level=1, N=len(xc))])
    n = len(xc)
    with torch.no_grad():
        P0 = mc.parameters_of(xc, cc, Zc, 1)
        Pr = mc.parameters_of((xc - c0) @ R.T + c0, cc, Zc, 1)
        Pi = mc.parameters_of(2 * c0 - xc, cc, Zc, 1)
    for tag, P in (("3D rotation", Pr), ("inversion", Pi)):
        report(f"2 {tag}: chi, eta, sigma invariant (relative, worst)",
               max(rel(P[k_], P0[k_]) for k_ in ("chi", "eta", "sigma")), 1e-10)
        report(f"2 {tag}: bond kappa invariant (relative)", rel(dense_bonds(P, n), dense_bonds(P0, n)), 1e-10)
    report("2 3D rotation: zeta -> R zeta (relative)", rel(Pr["zeta"], P0["zeta"] @ R.T), 1e-10)
    report("2 3D rotation: K -> R K R^T (relative)", rel(Pr["K"], R @ P0["K"] @ R.T), 1e-10)
    report("2 inversion: zeta -> -zeta (polar vector; relative)", rel(Pi["zeta"], -P0["zeta"]), 1e-10)
    report("2 inversion: K unchanged (relative)", rel(Pi["K"], P0["K"]), 1e-10)
    report("2 zeta not trivially zero (largest |zeta|, low bound)", float(P0["zeta"].abs().max()), 1e9, low=1e-8)
    with torch.no_grad():
        w = mc.tC.weight.clone()
        mc.tC.weight.zero_()
        Pt = mc.parameters_of(xc, cc, Zc, 1)
        mc.tC.weight.copy_(w)
    report("2 K depends on the (2, +) carrier channel (|dK|, low bound)", float((Pt["K"] - P0["K"]).abs().max()), 1e9,
           low=1e-10)

    # 3 m and k on the slab: in-plane rotation of atoms and cell, translation
    x, cell, Z, bnd = toy(5, n=10, a=6.5, c=26.)
    x, cell = x.double(), cell.double()
    T = dict(id="toy", x=x, c=cell, Z=Z, level=1, N=10)
    m, _ = lock_h0(trunk, [T])
    th = .9
    Rz = torch.tensor([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1]], dtype=x.dtype)

    def mk0(y, c=cell, lock=m):
        fr = lock.frame(y, c, Z, bnd, tol=1e-12, level=1)
        _, a_, b_ = fr.amk(fr.solve())
        return torch.stack([a_.detach(), b_.detach()])

    v0 = mk0(x)
    report("3 slab m, k: in-plane rotation of atoms and cell (relative)", rel(mk0(x @ Rz.T, cell @ Rz.T), v0), 1e-9)
    report("3 slab m, k: in-plane translation (relative)",
           rel(mk0(x + torch.tensor([1.3, -2.2, 0.], dtype=x.dtype)), v0), 1e-9)

    # 4 position derivatives of m, k (live, through the trunk) against central differences
    ml, kl, gml, gkl = mk(m, x, cell, Z, bnd)
    idx = [(0, 2), (3, 0), (7, 1), (9, 2)]
    for j_, (g, tag) in enumerate(((gml, "m"), (gkl, "k"))):
        fd = fd_forces(lambda y: float(mk0(y)[j_]), x, idx, 1e-4)
        report(f"4 d{tag}/dx vs central differences (relative)", rel(-torch.stack([g[a, d] for a, d in idx]), fd),
               1e-5)

    # 5 the training's cache: z, dz/dx against the live model; the force-loss gradient in the parameters
    z, J, relj, _ = h0_jacobian(m, T, 7)
    report("5 Jacobian: pullback (dz/dx)^T v against autograd (relative, float32 storage)", relj, 1e-6)
    mc_, kc_, gmc, gkc = mk(m, x, cell, Z, bnd, z, J)
    report("5 cached vs live: m, k (eV, largest)", max(abs(float(mc_ - ml)), abs(float(kc_ - kl))), 1e-5)
    report("5 cached vs live: dm/dx, dk/dx (relative, worst)", max(rel(gmc, gml), rel(gkc, gkl)), 1e-5)
    try:
        lock_forces(m.frame(x.clone().requires_grad_(), cell, Z, bnd, tol=1e-12, level=1, z=z.double()), mu=-4.6)
        refused = 0
    except ValueError as err:
        refused = int("cached trunk inputs" in str(err))
    report("5 lock.forces on a frame of cached z refused (1 = refused)", 1 - refused, 0)

    def loss_grad(lock, zz, JJ):
        params = [p for p in lock.parameters() if p.requires_grad]
        m_, k_, gm, gk = mk(lock, x, cell, Z, bnd, zz, JJ, train=True)
        L = gm.square().sum() + gk.square().sum() + m_ ** 2 + k_ ** 2
        gs = torch.autograd.grad(L, params, allow_unused=True)
        return torch.cat([(g if g is not None else torch.zeros_like(p)).flatten() for g, p in zip(gs, params)])

    Gc, Gl = loss_grad(m, z, J), loss_grad(m, None, None)
    report("5 cached vs live: gradient of a force loss in the parameters (relative)",
           float((Gc - Gl).norm() / Gl.norm()), 1e-5)
    gg = torch.autograd.grad(mk(m, x, cell, Z, bnd, z, J, train=True)[2].square().sum(), list(m.gnn.parameters()),
                             allow_unused=True)
    report("5 the force loss reaches the carrier interaction (largest |grad| on it, low bound)",
           max(float(g.abs().max()) for g in gg if g is not None), 1e9, low=1e-10)

    # 6 checkpoint round trip (the training's format): trunk rebuilt, harmonics and Cartesian maps rebuilt
    tmp = Path(os.environ.get("ICTD_CHARGE_LOCK_REPORT_DIR", "/tmp")) / f"h0lock_check_{os.getpid()}"
    tmp.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=m.state_dict(), config=m.config, dtype="float64", trunk=m.trunk_state()), tmp / "l.pt")
    sd = m.state_dict()
    report("6 CG tensors and Cartesian maps are not in the state dict (1 = they are)",
           0 if not any(k_.startswith("gnn.cg_") or k_ in ("cart1", "cart2") for k_ in sd) else 1, 0)
    m2, _ = load_lock(tmp / "l.pt")
    report("6 load_lock: kind h0gnn (1 = not)", 0 if m2.kind == "h0gnn" else 1, 0)
    with torch.no_grad():
        P1, P2 = m.parameters_of(x, cell, Z, 1), m2.parameters_of(x, cell, Z, 1)
    report("6 load_lock round trip: parameters (largest relative)",
           max(rel(P2[k_], P1[k_]) for k_ in ("chi", "eta", "K", "zeta", "kappa", "sigma")), 1e-12)

    # 7 the fixed-mu MD potential through the trunk (one pair list at the largest cutoff)
    pot = md.Potential(m2, None, cell, Z, bnd, level=1, tol=1e-12)
    report("7 MD pair list covers the trunk's cutoff (missing A)", max(0., m2.trunk.rc - pot.R), 0)
    out = pot(x, mu=-4.6)
    U = lambda y: md.Potential(m2, None, cell, Z, bnd, level=1, tol=1e-12)(y, mu=-4.6)["U"]
    fd = fd_forces(U, x, idx, 1e-4)
    report("7 MD forces at fixed mu vs central differences of U (relative)",
           rel(torch.stack([out["F"][a, d] for a, d in idx]), fd), 1e-5)

    # 8 the default kind and its checkpoints unchanged; a trunk read without the l = 2 carriers refused
    d = ChargeLock(levels=2)
    new = ("gnn.", "inp", "hidden.", "feat_", "proj", "cproj", "tC.")
    report("8 default kind 'mpnn': no new state (1 = some)",
           0 if d.kind == "mpnn" and not any(k_.startswith(new) for k_ in d.state_dict()) else 1, 0)
    report("8 default kind: config without h0, channels (1 = with)",
           0 if not ({"h0", "channels"} & set(d.config)) else 1, 0)
    report("8 kind h0gnn, sigma per element: no sigma_source in the config, restored as 'element' (1 = not)",
           0 if "sigma_source" not in m.config and m2.sigma_source == "element" else 1, 0)
    cfg1 = dict(m.config["h0"], lmax=1, widths=[w for (l, _, _), w in zip(m.h0_blocks, m.h0_widths) if l <= 1])
    try:
        ChargeLock(F=16, nb=6, rc=5., layers=2, levels=2, h0=cfg1, channels=4)
        refused = 0
    except ValueError as err:
        refused = int("zeta, tau" in str(err))
    report("8 a trunk read to lmax = 1 (no (2, +) carriers) refused (1 = refused)", 1 - refused, 0)
    try:
        ChargeLock(levels=2, sigma_source="trunk")
        refused = 0
    except ValueError:
        refused = 1
    report("8 sigma from the trunk without a trunk (kind mpnn) refused (1 = refused)", 1 - refused, 0)

    # 9 sigma from the trunk: environment-dependent Gaussian widths, derivatives through them
    ms, _ = lock_h0(trunk, [T], sigma="trunk", sig_scale=30.)
    with torch.no_grad():
        Ps = ms.parameters_of(x, cell, Z, 1)
    sd = max(float(Ps["sigma"][Z == z_].std()) for z_ in Z.unique() if int((Z == z_).sum()) > 1)
    report("9 sigma varies within an element (largest spread, bohr, low bound)", sd, 1e9, low=1e-6)
    report("9 sigma within [SIGMA_MIN, sigma_max] (excess, bohr)",
           max(0., L2.SIGMA_MIN - float(Ps["sigma"].min()), float(Ps["sigma"].max()) - ms.sigma_max), 0)
    xs = x.clone().requires_grad_()
    gs, = torch.autograd.grad(ms.parameters_of(xs, cell, Z, 1)["sigma"].square().sum(), xs)
    report("9 sigma depends on positions (largest |d sum sigma^2 / dx|, low bound)", float(gs.abs().max()), 1e9,
           low=1e-8)
    mcs, _ = lock_h0(trunk, [dict(id="cl", x=xc, c=cc, Z=Zc, level=1, N=len(xc))], sigma="trunk", sig_scale=30.)
    with torch.no_grad():
        s0 = mcs.parameters_of(xc, cc, Zc, 1)["sigma"]
        sr = mcs.parameters_of((xc - c0) @ R.T + c0, cc, Zc, 1)["sigma"]
        si = mcs.parameters_of(2 * c0 - xc, cc, Zc, 1)["sigma"]
    report("9 cluster sigma: 3D rotation and inversion invariant (relative, worst)", max(rel(sr, s0), rel(si, s0)),
           1e-10)

    _, _, gms, gks = mk(ms, x, cell, Z, bnd)
    full = ms.parameters_of

    def sigma_detached(*a, **k):
        P_ = dict(full(*a, **k))
        P_["sigma"] = P_["sigma"].detach()
        return P_
    ms.parameters_of = sigma_detached                  # the derivatives without the path through sigma
    _, _, gmd, gkd = mk(ms, x, cell, Z, bnd)
    del ms.parameters_of
    report("9 the path through sigma matters: dm/dx, dk/dx with sigma detached (relative change, low bound)",
           max(rel(gmd, gms), rel(gkd, gks)), 1e9, low=1e-3)
    for j_, (g, tag) in enumerate(((gms, "m"), (gks, "k"))):
        fd = fd_forces(lambda y: float(mk0(y, lock=ms)[j_]), x, idx, 1e-4)
        report(f"9 d{tag}/dx vs central differences, sigma from the trunk (relative)",
               rel(-torch.stack([g[a, d] for a, d in idx]), fd), 1e-5)
    zs, Js, _, _ = h0_jacobian(ms, T, 7)
    _, _, gmcs, gkcs = mk(ms, x, cell, Z, bnd, zs, Js)
    report("9 cached vs live: dm/dx, dk/dx, sigma from the trunk (relative, worst)",
           max(rel(gmcs, gms), rel(gkcs, gks)), 1e-5)
    Gcs, Gls = loss_grad(ms, zs, Js), loss_grad(ms, None, None)
    report("9 cached vs live: force-loss gradient, sigma from the trunk (relative)",
           float((Gcs - Gls).norm() / Gls.norm()), 1e-5)
    torch.save(dict(model=ms.state_dict(), config=ms.config, dtype="float64", trunk=ms.trunk_state()), tmp / "s.pt")
    ms2, _ = load_lock(tmp / "s.pt")
    with torch.no_grad():
        Ps2 = ms2.parameters_of(x, cell, Z, 1)
    report("9 load_lock round trip, sigma from the trunk: sigma (relative; source kept)",
           rel(Ps2["sigma"], Ps["sigma"]) if ms2.sigma_source == "trunk" else 1., 1e-12)
    outs = md.Potential(ms2, None, cell, Z, bnd, level=1, tol=1e-12)(x, mu=-4.6)
    Us = lambda y: md.Potential(ms2, None, cell, Z, bnd, level=1, tol=1e-12)(y, mu=-4.6)["U"]
    fd = fd_forces(Us, x, idx, 1e-4)
    report("9 MD forces at fixed mu vs central differences, sigma from the trunk (relative)",
           rel(torch.stack([outs["F"][a, d] for a, d in idx]), fd), 1e-5)

    # 10 a short-range head on the same trunk: one evaluation of the trunk per configuration in the MD potential
    sh, _ = short_h0(trunk, [T])
    pot2 = md.Potential(m2, sh, cell, Z, bnd, level=1, tol=1e-12, share_trunk=False)
    two, ptwo = pot2(x, mu=-4.6), pot2.parts(x)
    report("10 not shared on request: each its own trunk (1 = shared)",
           0 if pot2.shared is None else 1, 0)
    pot1 = md.Potential(m2, sh, cell, Z, bnd, level=1, tol=1e-12)
    report("10 the same trunk is shared (1 = not)", 0 if pot1.shared is not None else 1, 0)
    one, pone = pot1(x, mu=-4.6), pot1.parts(x)
    report("10 trunk evaluations for two configurations", abs(pot1.shared.evaluations - 2), 0)
    report("10 shared vs separate: energy (relative)", abs(one["U"] - two["U"]) / abs(two["U"]), 1e-12)
    report("10 shared vs separate: forces (relative)", rel(one["F"], two["F"]), 1e-10)
    report("10 shared vs separate: the gradients of a + E_sr, m, k (relative)",
           max(rel(pone[k_], ptwo[k_]) for k_ in ("g0", "gm", "gk")), 1e-10)
    x2 = x.clone()
    x2[0, 2] += .1
    F2 = pot1(x2, mu=-4.6)["F"]
    report("10 shared, moved atoms: forces vs separate trunks (relative; a stale trunk would not follow)",
           rel(F2, md.Potential(m2, sh, cell, Z, bnd, level=1, tol=1e-12, share_trunk=False)(x2, mu=-4.6)["F"]), 1e-10)
    # the networks keep their own trunks: used directly afterwards, or after a step that failed half way
    F0 = energy_forces(sh, x.clone(), cell, Z, 1)[1]

    def fail(*a, **k):
        raise RuntimeError("probe")
    sh.energy, x3 = fail, x2.clone()                  # (the lock's part done, the head's not)
    try:
        pot1(x3, mu=-4.6)
        failed = False
    except RuntimeError as err:
        failed = str(err) == "probe"
    del sh.energy
    report("10 after a failed step: own trunks back, nothing held (1 = not)",
           0 if failed and m2.trunk is not pot1.shared and sh.trunk is trunk and pot1.shared._last is None else 1, 0)
    report("10 after a failed step: forces (relative)", rel(pot1(x2, mu=-4.6)["F"], F2), 1e-10)
    y = x.clone().requires_grad_()
    with torch.no_grad():
        sh.energy(y, cell, Z, 1)
    report("10 the head alone after the MD, the same tensor without and with a graph: forces (relative)",
           rel(energy_forces(sh, y, cell, Z, 1)[1], F0), 1e-10)
    other = trunk_random()
    with torch.no_grad():
        next(p for p in other.decoder.parameters() if p.numel() > 1).mul_(1.001)
    so, _ = short_h0(other, [T])
    report("10 another trunk (one weight tensor scaled by 1.001) is not shared (1 = shared)",
           0 if md.Potential(m2, so, cell, Z, bnd, level=1).shared is None else 1, 0)


def _write_report(name):
    out = os.environ.get("ICTD_CHARGE_LOCK_REPORT_DIR")
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / f"{name}.json").write_text(json.dumps(RESULTS, indent=1))


def test_charge_lock_h0lock():
    RESULTS.clear()
    run_checks()
    _write_report("charge_lock_h0lock")
    bad = {k: v for k, v in RESULTS.items() if not v["ok"]}
    assert not bad, "failed checks: " + json.dumps(bad, indent=1)


if __name__ == "__main__":
    run_checks()
    _write_report("charge_lock_h0lock")
