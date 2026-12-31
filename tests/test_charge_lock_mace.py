"""The short-range energy of kind 'mace' (charge_lock.mace_range): the ICTC-O3-HP library's MACE, without and with
the H0 trunk's node carriers in its hidden features.

An untrained Reference-f decoder of this package (random weights, float64), a 10-atom Bi / Te slab and an 8-atom
cluster in a cell wider than the trunk's cutoff (tests/test_charge_lock_h0gnn.py): the change between the two
packages' harmonics, O(3) and translation invariance, a supercell, continuity at the cutoff, forces against central
differences, cached against live, batch against single frames with their loss gradient, the start equal to the network
without H0, a checkpoint round trip. In float64 on the library's reference path; on a GPU also its generated float32
kernels against that path. Needs the ICTC-O3-HP package (mace_ictc) on the path. Report lines 'ok' / 'FAIL' with the
value and its limit; ICTD_CHARGE_LOCK_REPORT_DIR collects them.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
pytest.importorskip("vesin_torch", reason="the default neighbour list needs the optional pme dependency")
pytest.importorskip("mace_ictc.hp", reason="kind 'mace' needs the ICTC-O3-HP package")

import test_charge_lock_h0gnn as G  # noqa: E402
from ictc_volth.charge_lock.h0_gnn import Harmonics, _directions  # noqa: E402
from ictc_volth.charge_lock.lock import plane_graph  # noqa: E402
from ictc_volth.charge_lock.mace_range import MaceRange, basis_change, natural_map  # noqa: E402
from ictc_volth.charge_lock.short_range import energy_forces, load_short, make_short  # noqa: E402
from ictc_volth.charge_lock.short_training import (errors, h0_jacobian, h0gnn_config,  # noqa: E402
                                                                     h0gnn_map, loss_of, plan_check, predict,
                                                                     predict_batch)
from test_charge_lock_h0 import trunk_random  # noqa: E402
from test_charge_lock_md import fd_forces, rel, toy  # noqa: E402

report, NB = G.report, G.NB
W = dict(E=1., F=100.)


def config(h0=None, dtype="float64", F=8, lmax=2, edge_lmax=3):
    return dict(kind="mace", F=F, nb=8, rc=5., channels=8, layers=2, avg_neighbors=20., levels=2, e_ref=[0., 0.],
                neighbor_backend=NB, h0=h0,
                mace=dict(atomic_numbers=[52, 83], lmax=lmax, edge_lmax=edge_lmax, correlation=3, dtype=dtype))


def head(trunk, frames, seed=4, h0=True, dtype="float64", dev="cpu", noise=.3, gate=False, **kw):
    """A kind 'mace' head (with the map of `frames` if h0, with weight and bound from them if gate), random weights; the
    trunk stays in its own dtype."""
    cfg = None
    if h0:
        bm = natural_map(h0gnn_map(trunk, NB, frames, 16, 4, 2, "no"), trunk.layout, 2)
        cfg = dict(trunk.config(), **h0gnn_config(bm, 2), **(dict(gate=True) if gate else {}))
    torch.manual_seed(seed)
    m = make_short(config(cfg, dtype, **kw)).to(dev, getattr(torch, dtype))
    if h0:
        m.attach_trunk(trunk)
        m.set_feature_map(*(bm[k].to(dev, getattr(torch, dtype)) for k in ("mean", "scale", "proj", "cproj")))
        if noise:
            g = torch.Generator().manual_seed(seed)
            with torch.no_grad():
                for p in m.zero_weights():
                    p.copy_(noise * torch.randn(p.shape, generator=g, dtype=torch.float64))
        if gate:
            m.fit_gate([((t["h0z"] if "h0z" in t else m.h0_inputs(t["x"], t["c"], t["Z"])).to(dev), t["x"].to(dev),
                         t["c"].to(dev), None) for t in frames])   # (h0z: the trunk may be on another device)
    m.prepare(training=True)
    return m


def frame(name, x, cell, Z, seed=0):
    g = torch.Generator().manual_seed(seed)
    return dict(id=name, x=x, c=cell, Z=Z, level=1, N=len(x), E=torch.tensor(.3 * len(x), dtype=torch.float64),
                F=torch.randn(x.shape, generator=g, dtype=torch.float64))


def loss_gradient(model, pairs):
    p = [q for q in model.parameters() if q.requires_grad]
    g = torch.autograd.grad(sum(loss_of(errors(E, F, T), W) for T, (E, F) in pairs), p, allow_unused=True)
    return torch.cat([(torch.zeros_like(q) if u is None else u).flatten() for q, u in zip(p, g)])


def run_checks():
    trunk = trunk_random()
    harm = Harmonics(trunk.spec["package"])
    R = G.rotation(.7, 1.1, -.4)
    u = _directions(40, .2)
    from mace_ictc.models.ictd_irreps import direction_harmonics_all
    worst = 0.
    for l in range(1, 4):                              # D_lib(R) = A^T D_trunk(R) A
        A, D = basis_change(harm, l), G.wigner(harm, l, R)
        Y, YR = direction_harmonics_all(u, l)[l], direction_harmonics_all(u @ R.T, l)[l]
        worst = max(worst, rel(Y @ (A.T @ D @ A).T, YR))
    report("1 change of basis: the library's harmonics turn with A^T D A (relative)", worst, 1e-9)

    class Turned:                                      # the trunk's harmonics in another basis, Y' = Y Q
        def __init__(self):
            g = torch.Generator().manual_seed(9)
            self.Q = {l: torch.linalg.qr(torch.randn(2 * l + 1, 2 * l + 1, generator=g, dtype=torch.float64))[0]
                      for l in range(4)}

        def values(self, l, d):
            return harm.values(l, d) @ self.Q[l]

    turned = Turned()
    b = {l: torch.randn(5, 2 * l + 1, dtype=torch.float64) for l in range(1, 4)}     # carriers, one per row
    report("1 change of basis: carriers given in another basis arrive the same (relative)",
           max(rel(b[l] @ turned.Q[l] @ basis_change(turned, l), b[l] @ basis_change(harm, l)) for l in b), 1e-9)
    report("1 the same with the transposed change (low bound: it must not)",
           min(rel(b[l] @ turned.Q[l] @ basis_change(turned, l).T, b[l] @ basis_change(harm, l)) for l in b), 1e9, low=1e-2)

    x, cell, Z, _ = toy(5, n=10, a=6.5, c=26.)
    x, cell = x.double(), cell.double()
    T = frame("slab", x, cell, Z)
    xc, cc, Zc, c0 = G.cluster()
    Tc = frame("cluster", xc, cc, Zc, 1)
    for h0, gate in ((True, False), (False, False), (True, True)):
        tag = "with H0, weighted" if gate else "with H0" if h0 else "without"
        # 2 the energy: O(3) on the cluster, translation, in-plane rotation and supercell of the slab
        m = head(trunk, [T, Tc], h0=h0, gate=gate)
        m.mark_trained(Z, 1)
        with torch.no_grad():
            E0, Er, Ei, Et = (float(m.energy(y, cc, Zc, level=1)) for y in (
                xc, (xc - c0) @ R.T + c0, 2 * c0 - xc, xc + torch.tensor([1.3, -2.2, .7], dtype=torch.float64)))
            Rz = G.rotation(.9, 0., 0.)
            Es, Esr = float(m.energy(x, cell, Z, 1)), float(m.energy(x @ Rz.T, cell @ Rz.T, Z, 1))
            S = torch.diag(torch.tensor([2., 1., 1.], dtype=torch.float64))
            e1 = m.atom_energies(x, cell, Z, 1)
            e2 = m.atom_energies(torch.cat([x, x + cell[0]]), S @ cell, torch.cat([Z, Z]), 1)
        report(f"2 cluster energy, 3D rotation, {tag} (relative)", abs(Er - E0) / abs(E0), 1e-9)
        report(f"2 cluster energy, inversion, {tag} (relative)", abs(Ei - E0) / abs(E0), 1e-9)
        report(f"2 cluster energy, translation, {tag} (relative)", abs(Et - E0) / abs(E0), 1e-9)
        report(f"2 cluster energy, {tag}: not trivially zero (|E|, low bound)", abs(E0), 1e9, low=1e-4)
        report(f"2 slab energy, in-plane rotation, {tag} (relative)", abs(Esr - Es) / abs(Es), 1e-9)
        report(f"2 slab, 2 x 1 supercell: per-atom energies, {tag} (relative)", rel(e2, torch.cat([e1, e1])), 1e-8)
        # 3 forces
        _, Fo = energy_forces(m, x, cell, Z, level=1)
        idx = [(0, 2), (3, 0), (7, 1), (9, 2)]
        fd = fd_forces(lambda y: float(m.energy(y, cell, Z, level=1).detach()), x, idx, 1e-4)
        report(f"3 forces vs central differences, {tag} (relative)", rel(torch.stack([Fo[a, d] for a, d in idx]), fd), 1e-6)
        report(f"3 net force / mean |F|, {tag}", float(Fo.sum(0).norm() / Fo.norm(dim=1).mean()), 1e-8)
        # 4 the training's paths: cached z and dz/dx, and several frames in one graph
        if h0:
            for t in (T, Tc):
                t["h0z"], t["h0J"], back, _ = h0_jacobian(m, t, 7)
                report(f"4 Jacobian pullback, {t['id']} (relative)", back, 1e-6)
        plain = [{k: v for k, v in t.items() if not k.startswith("h0")} for t in (T, Tc)]
        fr = [T, Tc] if h0 else plain
        if h0:
            (Ec, Fc), (El, Fl) = predict(m, fr[0], False), predict(m, plain[0], False)
            report("4 cached vs live: energy (eV / atom)", abs(float(Ec - El)) / 10, 1e-6)
            report("4 cached vs live: forces (relative)", rel(Fc, Fl), 1e-5)
        one, both = [predict(m, t, True) for t in fr], predict_batch(m, fr)
        report(f"4 batch vs single, {tag}: energies (eV)", max(abs(float(a[0] - b[0])) for a, b in zip(one, both)), 1e-8)
        report(f"4 batch vs single, {tag}: forces (relative)", max(rel(b[1], a[1]) for a, b in zip(one, both)), 1e-6)
        report(f"4 batch vs single, {tag}: loss gradient (relative)",
               rel(loss_gradient(m, list(zip([T, Tc], both))), loss_gradient(m, list(zip([T, Tc], one)))), 1e-6)
        # 5 checkpoint round trip
        tmp = Path(os.environ.get("ICTD_CHARGE_LOCK_REPORT_DIR", "/tmp")) / f"mace_check_{os.getpid()}_{int(h0)}{int(gate)}.pt"
        torch.save(dict(model=m.state_dict(), config=m.config, dtype="float64", trunk=m.trunk_state() if h0 else None), tmp)
        m2, _ = load_short(tmp)
        tmp.unlink()
        report(f"5 load_short round trip, {tag}: energy (relative)", abs(float(m2.energy(x, cell, Z, 1)) - Es) / abs(Es), 1e-9)
        report(f"5 load_short, {tag}: the class (1 = another)", 0 if isinstance(m2, MaceRange) else 1, 0)
        # 6 continuity where a neighbour crosses the network's cutoff (5 A)
        f = lambda r: float(m.energy(torch.tensor([[20., 20., 20.], [20. + r, 20., 20.]], dtype=torch.float64), cc,  # noqa: E731
                                     torch.tensor([83, 52]), 1).detach())
        report(f"6 a pair crossing the cutoff, {tag}: |E(rc + 1e-4) - E(rc - 1e-4)| (eV)", abs(f(5.0001) - f(4.9999)), 1e-5)

    # 7 the H0 features: the energy depends on every block; zero start = the network without H0
    for gate in (False, True):
        features(trunk, T, Tc, gate)
    lone_atom(trunk, T, Tc)
    kernels(trunk, T, Tc, plain)


def features(trunk, T, Tc, gate):
    x, cell, Z, tag = T["x"], T["c"], T["Z"], ", weighted" if gate else ""
    m = head(trunk, [T, Tc], gate=gate)
    z = m.h0_inputs(x, cell, Z).detach().requires_grad_()
    gz, = torch.autograd.grad(m.energies_from_zx(z, x, cell, Z, 1).sum(), z)
    a, low = m.proj.shape[1], [float(gz[:, :m.proj.shape[1]].abs().max())]
    for (l, _, _), w in zip(m.h0_blocks, m.h0_widths):
        low.append(float(gz[:, a:a + w * (2 * l + 1)].abs().max()))
        a += w * (2 * l + 1)
    report(f"7 |dE/dz| on the scalars and on each carrier block{tag} (smallest, low bound)", min(low), 1e9, low=1e-8)
    m0, mz = head(trunk, None, h0=False), head(trunk, [T, Tc], noise=0., gate=gate)
    report(f"7 zero start{tag}: energy equal to the network without H0 (eV)",
           abs(float(m0.energy(x, cell, Z, 1) - mz.energy(x, cell, Z, 1))), 1e-12)
    (Ez, Fz), = predict_batch(mz, [T])
    g = torch.autograd.grad(loss_of(errors(Ez, Fz, T), W), mz.zero_weights())
    report(f"7 zero start{tag}: the loss's gradient on each zero weight (smallest, low bound)",
           min(float(q.abs().max()) for q in g), 1e30, low=1e-10)


def lone_atom(trunk, T, Tc):
    """An atom above the slab, within the trunk's cutoff and beyond the network's (5 A)."""
    x, cell, Z = T["x"], T["c"], torch.cat([T["Z"], torch.tensor([52])])
    k = int(x[:, 2].argmax())
    up = torch.tensor([0., 0., 1.], dtype=torch.float64)
    at = lambda h: torch.cat([x, (x[k] + h * up)[None]])  # noqa: E731
    own = lambda m, h: float(m.atom_energies(at(h), cell, Z, 1)[-1].detach())  # noqa: E731
    m0, m = head(trunk, [T, Tc]), head(trunk, [T, Tc], gate=True)
    far = (5.0001, 5.2, 5.5)
    report("9 an atom without neighbours within rc, weighted: its energy at three heights (eV, spread)",
           max(own(m, h) for h in far) - min(own(m, h) for h in far), 1e-12)
    report("9 the same without the weight (low bound: it moves)",
           max(own(m0, h) for h in far) - min(own(m0, h) for h in far), 1e9, low=1e-6)
    z = m.h0_inputs(at(5.5), cell, Z).detach()
    big = z.clone()
    big[-1] *= 1e3
    with torch.no_grad():
        e, eb = (m.energies_from_zx(q, at(5.5), cell, Z, 1) for q in (z, big))
    report("9 its features times 1000: change of any energy (eV)", float((e - eb).abs().max()), 1e-12)
    # an atom coming through rc, and close to the slab: forces against differences of E through the live trunk
    for h in (4.9, 5.3):
        _, F = energy_forces(m, at(h), cell, Z, level=1)
        idx = [(len(x), 2), (len(x), 0), (k, 2)]
        fd = fd_forces(lambda y: float(m.energy(y, cell, Z, level=1).detach()), at(h), idx, 1e-4)
        report(f"9 forces vs central differences, atom at {h} A (relative)", rel(torch.stack([F[a, d] for a, d in idx]), fd), 1e-5)
    F = [energy_forces(m, at(5. + u), cell, Z, level=1)[1] for u in (-1e-5, 1e-5)]
    report("9 forces across rc, 2e-5 A apart (relative)", rel(F[0], F[1]), 1e-3)
    # the bound: |x| below b, the training atoms' at most x / sqrt(5 / 4); 1 for a block without content
    q, zt = m.bound2, m.h0_inputs(x, cell, T["Z"]).detach()
    size = torch.stack([b.flatten(1).square().sum(1).max() for b in m.h0_parts(zt)])
    report("9 bound: largest (|x| / b)^2 of a training frame", float((size / q).max()), .25 * (1 + 1e-6))   # (cached z: float32)
    with torch.no_grad():                              # far beyond b only the direction of a block counts
        e = [m.energies_from_zx(f * zt, x, cell, T["Z"], 1) for f in (1., 1e6, 1e7)]
        e0 = [m0.energies_from_zx(f * zt, x, cell, T["Z"], 1) for f in (1e6, 1e7)]
    report("9 features times 1e6 and 1e7: the energies agree (relative)", rel(e[1], e[2]), 1e-6)
    report("9 features times 1e6 against times 1 (relative, low bound)", rel(e[1], e[0]), 1e9, low=1e-4)
    report("9 times 1e6 and 1e7 without the bound (relative, low bound)", rel(*e0), 1e9, low=1e-2)
    c = []
    for t in (T, Tc):
        i, _, d, _ = plane_graph(t["x"], t["c"], m.rc, NB)
        c.append(m.coordination(i, d, len(t["x"])) / m.gate_mean)
    report("9 mean weight of the training atoms (difference from 1)", abs(float(torch.cat(c).mean()) - 1), 1e-12)
    m.fit_gate([(0 * zt, x, cell, None)])
    report("9 bound of blocks without content (difference from 1)", float((m.bound2 - 1).abs().max()), 0)
    report("9 a head without the weight has no new entry in its state (1 = it has)",
           int(any(w in key for key in m0.state_dict() for w in ("gate_mean", "bound2"))), 0)


def kernels(trunk, T, Tc, plain):
    # 8 the generated float32 kernels
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        on = lambda t: {k: v.to(dev) if torch.is_tensor(v) else v for k, v in t.items() if k != "edges"}  # noqa: E731
        for h0, gate in ((True, False), (False, False), (True, True)):
            for L in (2, 3):
                tag = f"{'with H0' if h0 else 'without'}{', weighted' if gate else ''}, lmax {L}"
                fr = [T, Tc] if h0 else plain          # (plain: of the last loop above)
                tg = [on(t) for t in fr]
                mg = head(trunk, [T, Tc], h0=h0, gate=gate, dtype="float32", dev=dev, F=16, lmax=L)
                q = plan_check(mg, tg[0], W)
                report(f"8 generated kernels in use, {tag} (1 = not)", 0 if q["plan"] == "generated" else 1, 0)
                report(f"8 generated vs reference, {tag}: energy (eV / atom)", q["E_eV_atom"], 1e-5)
                report(f"8 generated vs reference, {tag}: forces (relative)", q["F_rel"], 1e-4)
                report(f"8 generated vs reference, {tag}: loss gradient (relative)", q["loss_gradient_rel"], 1e-3)
                md = head(trunk, [T, Tc], h0=h0, gate=gate, F=16, lmax=L)
                md.load_state_dict({k: v.double() if v.is_floating_point() else v for k, v in mg.state_dict().items()})
                Fd = [v[1].detach() for v in predict_batch(md, fr)]
                Fg = [v[1].detach().cpu() for v in predict_batch(mg, tg)]
                report(f"8 float32 on the GPU vs float64, {tag}: forces (relative)", max(map(rel, Fg, Fd)), 1e-3)


def test_charge_lock_mace():
    G.RESULTS.clear()
    run_checks()
    G._write_report("charge_lock_mace")
    bad = {k: v for k, v in G.RESULTS.items() if not v["ok"]}
    assert not bad, "failed checks: " + json.dumps(bad, indent=1)


if __name__ == "__main__":
    run_checks()
    G._write_report("charge_lock_mace")
    sys.exit(1 if any(not v["ok"] for v in G.RESULTS.values()) else 0)
