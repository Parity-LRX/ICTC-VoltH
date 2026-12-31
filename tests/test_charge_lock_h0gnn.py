"""The short-range energy of kind 'h0gnn': the H0 trunk's carriers up to l = 3 and one equivariant interaction
(charge_lock.h0_gnn, short_range, short_training.h0gnn_map).

An untrained Reference-f decoder of this package (random weights, float64), a 10-atom Bi / Te slab and an
8-atom cluster in a cell far wider than the trunk's cutoff (no periodic image within it, so that any 3D
rotation and the inversion are symmetries): the CG tensors against the harmonics' rotation matrices, the
carriers' transformation, the energy's O(3) invariance, forces against central differences, the training's
cached z and dz/dx against the live model, the fixed map's normalization and its cut to the numerical rank, a
checkpoint round trip, the O3-HP switch off where the package has no runtime. CPU, a few
minutes. Report lines 'ok' / 'FAIL' with the value and its limit; ICTD_CHARGE_LOCK_REPORT_DIR collects them.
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

from ictc_volth.charge_lock.h0_gnn import Harmonics, _directions  # noqa: E402
from ictc_volth.charge_lock.short_range import ShortRange, energy_forces, load_short  # noqa: E402
from ictc_volth.charge_lock.short_training import (_worst, h0_jacobian, h0gnn_config,  # noqa: E402
                                                                     h0gnn_map, hp_startup_check, numerical_rank,
                                                                     predict, rounding_floor)
from test_charge_lock_h0 import trunk_random  # noqa: E402
from test_charge_lock_md import fd_forces, hex_cell, rel, toy  # noqa: E402

RESULTS = {}
NB = "vesin_torch_cell_list"


def report(name, value, limit, low=None):
    ok = bool(value <= limit) and (low is None or bool(value >= low))
    RESULTS[name] = dict(value=float(value), limit=limit, low=low, ok=ok)
    rng = f"[{low:.1e}, {limit:.1e}]" if low is not None else f"(limit {limit:.0e})"
    print(f"{'ok  ' if ok else 'FAIL'} {name:66s} {value:.3e}  {rng}", flush=True)


def rotation(a, b, c):
    def rz(t):
        return torch.tensor([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]],
                            dtype=torch.float64)

    ry = torch.tensor([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]], dtype=torch.float64)
    return rz(a) @ ry @ rz(c)


def wigner(harm, l, R):
    """D^l(R) with Y(R u) = D Y(u)."""
    U = _directions(40, .2)
    return torch.linalg.lstsq(harm.values(l, U), harm.values(l, U @ R.T)).solution.T


def cluster(n=8, seed=3, dmin=2.3):
    g = torch.Generator().manual_seed(seed)
    c0 = torch.tensor([10., 15., 20.], dtype=torch.float64)
    x = []
    while len(x) < n:
        p = c0 + 6. * (torch.rand(3, generator=g, dtype=torch.float64) - .5)
        if all(float((p - q).norm()) >= dmin for q in x):
            x.append(p)
    x = torch.stack(x)
    return x, hex_cell(40., 40.).double(), torch.tensor([83, 52] * (n // 2)), x.mean(0)


def head(trunk, frames, whiten="no", seed=4):
    bm = h0gnn_map(trunk, NB, frames, 16, 4, 3, whiten)
    cfg = dict(trunk.config(), **h0gnn_config(bm, 3))
    m = ShortRange("h0gnn", F=16, nb=6, rc=5., channels=4, layers=2, levels=2, e_ref=[0., 0.], h0=cfg).double()
    m.attach_trunk(trunk)
    m.set_feature_map(bm["mean"], bm["scale"], bm["proj"], bm["cproj"])
    torch.manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(.3 * torch.randn_like(p) * (p.abs().mean() + .1))
    return m, bm


def run_checks():
    trunk = trunk_random()
    harm = Harmonics(trunk.spec["package"])
    R = rotation(.7, 1.1, -.4)

    # 1 harmonics and CG tensors
    D = {l: wigner(harm, l, R) for l in range(4)}
    report("1 rotation matrices of the harmonics: orthogonality", max(float((D[l].T @ D[l] - torch.eye(2 * l + 1)).abs().max())
                                                                    for l in D), 1e-10)
    x, cell, Z, _ = toy(5, n=10, a=6.5, c=26.)
    x, cell = x.double(), cell.double()
    T = dict(id="toy", x=x, c=cell, Z=Z, level=1, N=10)
    m, bm = head(trunk, [T])
    worst = 0.
    for l1, _, l2, l3, _ in m.gnn.paths:
        C = harm.coupling(l1, l2, l3)
        worst = max(worst, float((torch.einsum("abc,ai,bj,ck->ijk", C, D[l1], D[l2], D[l3]) - C).abs().max()))
    report("1 CG tensors invariant under D x D x D (largest entry difference)", worst, 1e-10)
    fresh = Harmonics(trunk.spec["package"])
    diff = max(float((fresh.coupling(l1, l2, l3) - harm.coupling(l1, l2, l3)).abs().max()) for l1, _, l2, l3, _ in m.gnn.paths)
    report("1 CG tensors rebuilt: largest difference (rounding; a sign flip would be ~0.1-1)", diff, 1e-12)
    report("1 no pseudoscalar output path (1 = one)", 0 if all(p3 == 1 for _, _, _, l3, p3 in m.gnn.paths if l3 == 0)
           else 1, 0)
    print(f"   {len(m.gnn.paths)} paths, q width {m.gnn.out_dim}", flush=True)

    # 2 the trunk's carriers under a 3D rotation and the inversion (cluster, no periodic image in reach)
    xc, cc, Zc, c0 = cluster()
    with torch.no_grad():
        n0, b0 = trunk.carriers(xc, cc, Zc, NB, lmax=3)
        nr, br = trunk.carriers((xc - c0) @ R.T + c0, cc, Zc, NB, lmax=3)
        _, bi = trunk.carriers(2 * c0 - xc, cc, Zc, NB, lmax=3)
    lay = [b for b in trunk.layout if b[0] <= 3]
    report("2 carriers, 3D rotation: l = 0 features (relative)", rel(nr, n0), 1e-10)
    report("2 carriers, 3D rotation: blocks against b D(R)^T (relative, worst block)",
           max(rel(b2, b1 @ D[l].T) for b1, b2, (l, _, _) in zip(b0, br, lay)), 1e-9)
    report("2 carriers, inversion: blocks against p b (relative, worst block)",
           max(rel(b2, p * b1) for b1, b2, (_, p, _) in zip(b0, bi, lay)), 1e-9)

    # 3 the energy: O(3) on the cluster, in-plane rotation and translation on the slab
    mc, _ = head(trunk, [dict(id="cl", x=xc, c=cc, Z=Zc, level=1, N=len(xc))])
    mc.mark_trained(Zc, 1)
    with torch.no_grad():
        E0 = mc.energy(xc, cc, Zc, level=1)
        Er = mc.energy((xc - c0) @ R.T + c0, cc, Zc, level=1)
        Ei = mc.energy(2 * c0 - xc, cc, Zc, level=1)
        Et = mc.energy(xc + torch.tensor([1.3, -2.2, .7], dtype=torch.float64), cc, Zc, level=1)
    scale = max(1., abs(float(E0)))
    report("3 cluster energy: 3D rotation (|dE| / max(1, |E|))", abs(float(Er - E0)) / scale, 1e-10)
    report("3 cluster energy: inversion", abs(float(Ei - E0)) / scale, 1e-10)
    report("3 cluster energy: translation", abs(float(Et - E0)) / scale, 1e-10)
    report("3 cluster energy: not trivially zero (|E|, low bound)", abs(float(E0)), 1e9, low=1e-6)
    m.mark_trained(Z, 1)
    th = .9
    Rz = torch.tensor([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1]], dtype=x.dtype)
    with torch.no_grad():
        Es = m.energy(x, cell, Z, level=1)
        Esr = m.energy(x @ Rz.T, cell @ Rz.T, Z, level=1)
        Est = m.energy(x + torch.tensor([.31, -.7, .45], dtype=x.dtype), cell, Z, level=1)
    report("3 slab energy: in-plane rotation of atoms and cell", abs(float(Esr - Es)) / max(1., abs(float(Es))), 1e-10)
    report("3 slab energy: translation", abs(float(Est - Es)) / max(1., abs(float(Es))), 1e-10)

    # 4 forces
    _, Fo = energy_forces(m, x, cell, Z, level=1)
    idx = [(0, 2), (3, 0), (7, 1), (9, 2)]
    fd = fd_forces(lambda y: float(m.energy(y, cell, Z, level=1)), x, idx, 1e-4)
    report("4 forces vs central differences of E_sr (h0gnn)", rel(torch.stack([Fo[a, d] for a, d in idx]), fd), 1e-6)
    report("4 net force / mean |F|", float(Fo.sum(0).norm() / Fo.norm(dim=1).mean()), 1e-9)

    # 5 the training's cache: z, dz/dx and the explicit position derivative against the live model
    z, J, relj, _ = h0_jacobian(m, T, 7)
    report("5 Jacobian: pullback (dz/dx)^T v against autograd (relative, float32 storage)", relj, 1e-6)
    Ec, Fc = predict(m, dict(T, h0z=z, h0J=J), False)
    El, Fl = predict(m, T, False)
    report("5 cached vs live: energy (eV / atom)", abs(float(Ec - El)) / 10, 1e-6)
    report("5 cached vs live: forces (relative)", float((Fc - Fl).norm() / Fl.norm()), 1e-5)
    report("5 live predict vs energy_forces (relative)", float((Fl - Fo).norm() / Fo.norm()), 1e-12)
    zl = m.h0_inputs(x, cell, Z).detach()
    zt = zl.clone().requires_grad_()
    E1 = m.energies_from_zx(zt, x, cell, Z, 1).sum()
    gz, = torch.autograd.grad(E1, zt)
    report("5 the energy depends on the carrier blocks (|dE/dz| on them, low bound)",
           float(gz[:, m.proj.shape[1]:].abs().max()), 1e9, low=1e-8)

    # 6 the fixed map: whitened channels of unit mean square on the training atoms
    bw = h0gnn_map(trunk, NB, [T], 16, 4, 3, "yes")
    with torch.no_grad():
        _, blocks = trunk.carriers(x, cell, Z, NB, lmax=3)
    dev = max(float(((torch.einsum("nwm,wv->nvm", b, bw["cproj"][k][:, :bw["widths"][k]]) ** 2).sum((0, 2))
                     / (len(b) * b.shape[2]) - 1).abs().max()) for k, b in enumerate(blocks))
    report("6 map, whitened: mean square of each mapped channel - 1 (largest)", dev, 1e-8)

    # 7 checkpoint round trip (the training's format): CG rebuilt, same energy
    tmp = Path(os.environ.get("ICTD_CHARGE_LOCK_REPORT_DIR", "/tmp")) / f"h0gnn_check_{os.getpid()}"
    tmp.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=m.state_dict(), config=m.config, dtype="float64", trunk=m.trunk_state()), tmp / "g.pt")
    report("7 CG tensors are not in the state dict (1 = they are)",
           0 if not any(k.startswith("gnn.cg_") for k in m.state_dict()) else 1, 0)
    m2, _ = load_short(tmp / "g.pt")
    with torch.no_grad():
        E2 = m2.energy(x, cell, Z, level=1)
    report("7 load_short round trip: energy (eV)", abs(float(E2 - Es)), 1e-9)
    diff = max(float((getattr(m2.gnn, f"cg_{l1}{l2}{l3}") - getattr(m.gnn, f"cg_{l1}{l2}{l3}")).abs().max())
               for l1, _, l2, l3, _ in m.gnn.paths)
    report("7 load_short: CG tensors rebuilt, largest difference", diff, 1e-12)

    # 8 the map cut to the numerical rank: no rounding direction whitened into an input of unit size
    report("8 numerical rank of a spectrum [1, 1e-3, 1e-9, 1e-15, 1e-16] at the float32 floor (3)",
           abs(numerical_rank(torch.tensor([1., 1e-3, 1e-9, 1e-15, 1e-16]), rounding_floor(torch.float32)) - 3), 0)
    xd = torch.tensor([[20., 20., 20.], [22.1, 21.3, 20.6]], dtype=torch.float64)
    Td = dict(id="dimer", x=xd, c=cc, Z=torch.tensor([83, 52]), level=1, N=2)
    wmax = lay[0][2]
    bd = h0gnn_map(trunk, NB, [Td], 16, wmax, 3, "yes")
    with torch.no_grad():
        nd, bkd = trunk.carriers(xd, cc, Td["Z"], NB, lmax=3)
    zd = ((nd - bd["mean"]) / bd["scale"]) @ bd["proj"]
    report("8 dimer: scalar rank = min(requested, numerical rank) (difference)",
           abs(bd["rank"] - max(1, min(16, bd["numerical_rank"]))), 0)
    report("8 dimer: scalar numerical rank <= atoms - 1 (excess)", max(0, bd["numerical_rank"] - 1), 0)
    report("8 dimer: block widths = min(requested, numerical rank) (largest difference)",
           max(abs(w - max(1, min(wmax, r))) for w, r in zip(bd["widths"], bd["block_numerical_ranks"])), 0)
    report("8 dimer: block numerical rank <= 2 (2l + 1) samples (excess)",
           max(max(0, r - 2 * (2 * l + 1)) for r, (l, _, _) in zip(bd["block_numerical_ranks"], lay)), 0)
    ms = [float((zd ** 2).mean(0).max())] + [
        float(((torch.einsum("nwm,wv->nvm", b, bd["cproj"][k]) ** 2).sum((0, 2)) / (len(b) * b.shape[2])).max())
        for k, b in enumerate(bkd)]
    report("8 dimer, whitened: largest mean square of a mapped column (<= 1: no rounding amplified)",
           max(ms) - 1, 1e-8)
    report("8 dimer: map columns past each block's width are zero (largest entry)",
           max(float(bd["cproj"][k][:, w:].abs().max()) if w < bd["cproj"].shape[2] else 0.
               for k, w in enumerate(bd["widths"])), 0)
    old = dict(trunk.config(), rank=bm["rank"], width=4, lmax=3)          # a head of before 'widths': uniform
    mo = ShortRange("h0gnn", F=16, nb=6, rc=5., channels=4, layers=2, levels=2, e_ref=[0., 0.], h0=old).double()
    report("8 a config without 'widths' reads every block at 'width' (1 = not)",
           0 if mo.h0_widths == [4] * len(mo.h0_blocks) else 1, 0)

    # 9 the O3-HP switch on the CPU: off, the startup check still runs
    hc = hp_startup_check(trunk, T, NB)
    report("9 enable_hp on the CPU: inactive (1 = active)", 1 if hc["active"] else 0, 0)
    report("9 startup check, reference against itself: features and pullback (relative)",
           max(hc["features_rel"], hc["pullback_rel"]), 1e-12)
    report("9 a NaN check value fails its check (1 = passes)", 0 if not (_worst(0., math.nan) <= 1.) else 1, 0)


def _write_report(name):
    out = os.environ.get("ICTD_CHARGE_LOCK_REPORT_DIR")
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / f"{name}.json").write_text(json.dumps(RESULTS, indent=1))


def test_charge_lock_h0gnn():
    RESULTS.clear()
    run_checks()
    _write_report("charge_lock_h0gnn")
    bad = {k: v for k, v in RESULTS.items() if not v["ok"]}
    assert not bad, "failed checks: " + json.dumps(bad, indent=1)


if __name__ == "__main__":
    run_checks()
    _write_report("charge_lock_h0gnn")
