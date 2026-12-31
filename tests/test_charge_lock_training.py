"""Checks of the training pieces (CPU, float64) on real DFT samples.

  1 label conventions: cube line coefficients = forward FFT of the planes; mu = E_F - V_g from the planes;
    the per-electron planar response has slope -4 pi e^2 / A between slab and gate
  2 esp_coeffs on the planar line = forward FFT of the model's planar potential without its dipole term,
    and covariant under in-plane translation (c_G -> c_G exp(-i G.t))
  3 gradient of the full training loss (all five terms, implicit columns) in the parameters against
    central finite differences, on two samples
  4 a few optimisation steps on the samples lower the loss
  5 the DFT k = d mu / d n of the samples lies inside the range the model
    can reach: above the softest corner (eta, K at their floors, tau_zz at its bound, no bonds, sigma at its
    maximum)
  6 precision on the samples, one model: a float32 network with float64 electrostatics (training) and
    with float32 electrostatics, each against float64 throughout: predictions of every loss term
    (relative to its loss scale) and the gradient of the loss in the parameters; dtypes of the tables,
    columns, right-hand sides, predictions and gradients
  7 solves on the samples: the training tolerance 1e-6 against 1e-12 (predictions per loss scale and
    the loss gradient within 1e-4); the first backward solves of grad m and grad k at 1e-2 against 1e-6
    (within 1e-5, no more work); warm starts after a parameter step against cold starts (the same
    results to 1e-8, no more operator applications at 1e-12 and at 1e-6)

The samples are those of examples/wse2.
"""
import json
import os
import contextlib
import copy
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from ictc_volth.charge_lock import boundary as bd
from ictc_volth.charge_lock import dft_labels as dd
from ictc_volth.charge_lock import theory
from ictc_volth.charge_lock import training as tl
from ictc_volth.charge_lock.slab_electrostatics import ANG, HA
from ictc_volth.charge_lock import lock as L2
from ictc_volth.charge_lock.lock import ChargeLock

pytest.importorskip("vesin_torch", reason="the default neighbour list needs the optional pme dependency")

RESULTS = {}
SIZE = dict(mu=.05, dF=.005, plane=.05, cube=.002, vac=.05)      # about the labels' own (eV, eV / A), for relative checks


def report(name, value, limit):
    ok = bool(value <= limit)
    RESULTS[name] = dict(value=float(value), limit=limit, ok=ok)
    print(f"{'ok  ' if ok else 'FAIL'} {name:66s} {value:.3e}  (limit {limit:.0e})", flush=True)


def model(seed=1, levels=2):
    torch.manual_seed(seed)
    m = ChargeLock(levels=levels).double()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(.3 * torch.randn_like(p) * (p.abs().mean() + .1))
        for lin, f in ((m.zeta, 300.), (m.tA, 400.), (m.tB, 400.), (m.t_rbf, 600.), (m.bond_rbf, 10.)):
            lin.weight.mul_(f)
    return m


def run_checks(root, mirror):
    S = {sid: dd.load_sample(root, sid, mirror) for sid in ("md300K", "md450K", "md600K")}
    theory.set_levels(S.values(), dict(levels=2))
    want = dict.fromkeys(S, "default+d3_bj[vdw_s6=1;vdw_s8=0.7875;vdw_a1=0.4289;vdw_a2=4.4407]")
    report("0 names of the samples' levels of theory (wrong)", sum(S[k]["theory"] != v for k, v in want.items()), 0)
    dev = torch.device("cpu")

    # 1 label conventions
    worst_c = worst_s = 0.
    for s in S.values():
        k = s["k"]
        line = (k[:, 0] == 0) & (k[:, 1] == 0)
        Fp = np.fft.fft(s["plane"], axis=-1) / s["plane"].shape[-1]
        npl = s["plane"].shape[-1]
        worst_c = max(worst_c, float(np.abs(Fp[:, k[line, 2] % npl] - s["cube"][:, line]).max()))
        cz = s["c"][2, 2]
        z = dd.plane_z(cz, npl)
        dV = (s["plane"][2] - s["plane"][0]) / (s["q"][2] - s["q"][0])
        A = abs(np.linalg.det(s["c"][:2, :2]))
        plate = 4 * math.pi * HA * ANG / A
        # between the slab top and the gate sheet (the fixed barrier cancels in the state difference)
        sel = (z > s["x"][:, 2].max() + 3.5) & (z < bd.Boundary.from_dict(s["boundary"]).sheets[0].z_A - .3)
        assert sel.sum() >= 5, (s["id"], sel.sum())
        worst_s = max(worst_s, abs(np.polyfit(z[sel], dV[sel], 1)[0] + plate) / plate)
    report("1 cube line coefficients = forward FFT of the planes (eV)", worst_c, 1e-12)
    report("1 per-electron planar response slope slab-gate vs -4 pi e^2 / A (relative)", worst_s, 2e-4)

    # 2 esp_coeffs conventions
    mdl = model()
    T = tl.tensors(S["md300K"], dev)
    fr = mdl.frame(T["x"], T["c"], T["Z"], T["bnd"], level=T["level"])
    Y = fr.solve()
    sl = fr.slab
    zz = T["z"]
    phi = sl.planar_potential(Y[1].reshape(1, -1), zz)[0]                 # no sheets
    s1 = sl.dipole_s(Y[1].reshape(1, -1))
    dl = T["bnd"].dipole
    phi_h = phi - HA * sl.alpha * s1 * bd.saw(zz / T["cz"], dl.z_A / T["cz"], dl.width_A / T["cz"])
    Fm = torch.fft.fft(phi_h) / len(zz)
    kz = torch.arange(1, 8)
    kidx = torch.stack([torch.zeros_like(kz), torch.zeros_like(kz), kz], 1).double()
    c_line = tl.esp_coeffs(sl, Y[1], kidx)
    report("2 esp_coeffs on the line vs FFT of the planar potential (eV)", float((c_line - Fm[kz]).abs().max()), 1e-9)
    t = torch.tensor([1.7, -.9, 0.])
    fr2 = mdl.frame(T["x"] + t, T["c"], T["Z"], T["bnd"], level=T["level"])
    Y2 = fr2.solve()
    c1 = tl.esp_coeffs(sl, Y[1], T["kidx"])
    c2 = tl.esp_coeffs(fr2.slab, Y2[1], T["kidx"])
    G = 2 * math.pi * T["kidx"] @ sl.inv.T
    report("2 esp_coeffs covariant under in-plane translation (eV)",
           float((c2 - c1 * torch.exp(-1j * (G @ (t / ANG)))).abs().max()), 1e-9)

    # 3 loss gradient vs finite differences
    w = tl.WEIGHTS
    params = list(mdl.parameters())
    gen = torch.Generator().manual_seed(4)
    dirs = [torch.randn(p.shape, generator=gen) for p in params]
    for sid in ("md300K", "md450K"):
        T = tl.tensors(S[sid], dev)

        def L(train, tol=1e-12):
            P = tl.predict(mdl, T, train, 1.0, tol=tol)
            return tl.loss_of(tl.errors(P, T), w)
        Lv = L(True)
        grads = torch.autograd.grad(Lv, params, allow_unused=True)
        dd_ = sum(float((g * v).sum()) for g, v in zip(grads, dirs) if g is not None)
        h = 1e-5
        vals = []
        with torch.no_grad():
            for sgn in (1, -1):
                for p, v in zip(params, dirs):
                    p.add_(sgn * h * v)
                with torch.enable_grad():
                    vals.append(float(L(False, 1e-14)))
                for p, v in zip(params, dirs):
                    p.sub_(sgn * h * v)
        fd = (vals[0] - vals[1]) / (2 * h)
        print(f"   {sid}: loss {float(Lv):.4f}, directional derivative {dd_:.8f}, finite difference {fd:.8f}")
        report(f"3 training-loss gradient vs FD ({sid})", abs(dd_ - fd) / abs(fd), 1e-5)

    # 4 a few steps lower the loss
    mdl = ChargeLock(levels=2).double()
    TT = [tl.tensors(s, dev) for s in S.values()]
    opt = torch.optim.Adam(mdl.parameters(), lr=3e-3)
    hist = []
    for it in range(12):
        opt.zero_grad()
        tot = 0.
        for T in TT:
            Lt = tl.loss_of(tl.errors(tl.predict(mdl, T, True, 1.0), T), w) / len(TT)
            Lt.backward()
            tot += float(Lt)
        opt.step()
        hist.append(tot)
    print("   loss history", [round(v, 2) for v in hist])
    report("4 twelve Adam steps lower the loss (final / initial)", hist[-1] / hist[0], .7)
    # 5 reachable k: the softest corner of the parameter box
    class Soft(ChargeLock):
        def parameters_of(self, x, cell, Z, level=0, pairs=None, verify_pairs=True, z=None):
            P = super().parameters_of(x, cell, Z, level, pairs, verify_pairs, z)
            n = len(x)
            t = .999 * L2.TAU_MAX / math.sqrt(6)
            K = L2.K_MIN * torch.diag(torch.tensor([1 + t, 1 + t, 1 - 2 * t]))
            return dict(P, eta=torch.full((n,), L2.ETA_MIN), K=K.expand(n, 3, 3).clone(),
                        kappa=torch.zeros_like(P["kappa"]), sigma=torch.full((n,), self.sigma_max))
    soft = Soft(levels=2).double()
    worst = -math.inf
    samples = S.values()
    theory.set_levels(samples, soft.config)
    for s in samples:
        T = tl.tensors(s, dev)
        fr = soft.frame(T["x"], T["c"], T["Z"], T["bnd"], level=T["level"])
        _, _, k = fr.amk(fr.solve())
        kd = float((T["mu"][2] - T["mu"][0]) / (T["q"][2] - T["q"][0]))
        if len(samples) <= 8:
            print(f"   {s['id']}: softest k {float(k):.3f} eV, DFT k {kd:.3f} eV (sigma max {soft.sigma_max:.3f} bohr, cg {fr.iterations})")
        worst = max(worst, float(k) / kd)
    report(f"5 softest reachable k / DFT k over {len(samples)} samples (below 1: inside the range)", worst, .97)

    # 6 precision: float32 network with float64 electrostatics (training) and with float32 electrostatics
    #   (large MD cells) against float64 throughout; geometry, right-hand sides, sums in float64 always
    m64 = model(seed=3)
    m32 = copy.deepcopy(m64).float()
    F32, F64 = torch.float32, torch.float64
    cases = (("float64", m64, F64, F64), ("net32 es64", m32, F32, F64), ("net32 es32", m32, F32, F32))
    worst = {name: [0., 0.] for name, *_ in cases[1:]}
    for sid, s in S.items():
        T = tl.tensors(s, dev)
        res = {}
        for name, mdl_, ndt, edt in cases:
            old = torch.get_default_dtype()
            torch.set_default_dtype(ndt)                 # as in training
            try:
                P = tl.predict(mdl_, T, True, 1.0, es_dtype=edt)
                fr = P["frame"]
                assert fr.slab.mesh_w.dtype == edt and fr.Y_det.dtype == edt and fr.P["eta"].dtype == edt
                assert fr.slab.u.dtype == F64 and fr.rhs.dtype == F64
                assert all(P[k].dtype in (F64, torch.complex128) for k in ("mu", "dF", "plane", "cube", "vac"))
                L = tl.loss_of(tl.errors(P, T), w)
                mdl_.zero_grad()
                L.backward()
                assert all(p.grad is None or p.grad.dtype == ndt for p in mdl_.parameters())
                g = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1).double()
                               for p in mdl_.parameters()])
                res[name] = ({k: P[k].detach() for k in ("mu", "dF", "plane", "cube", "vac")}, g, float(L),
                             fr.iterations)
            finally:
                torch.set_default_dtype(old)
        o64, g64, L64, it64 = res["float64"]
        line = f"   {sid}: float64 loss {L64:.6f} cg {it64}"
        for name in worst:
            o, g, L_, it = res[name]
            eo = max(float((o[k] - o64[k]).abs().max()) / SIZE[k] for k in o64)
            eg = float((g - g64).norm() / g64.norm())
            worst[name] = [max(worst[name][0], eo), max(worst[name][1], eg)]
            line += f" | {name}: loss {L_:.6f} cg {it} prediction/size {eo:.1e} gradient {eg:.1e}"
        print(line)
    for name, (eo, eg) in worst.items():
        report(f"6 {name} vs float64: largest prediction difference / label size", eo, 1e-3)
        report(f"6 {name} vs float64: loss gradient in the parameters, relative", eg, 1e-3)

    # 7 solves: the training tolerance (1e-6) against 1e-12, and warm starts (each solve from the last
    #   solution of the same frame) after a parameter step against cold starts
    def run(mdl_, T, tol, warm, stol=1e-2):
        P = tl.predict(mdl_, T, True, 1.0, tol=tol, warm=warm, stationary_tol=stol)
        L = tl.loss_of(tl.errors(P, T), w)
        mdl_.zero_grad()
        L.backward()
        g = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
                       for p in mdl_.parameters()])
        return {k: P[k].detach() for k in ("mu", "dF", "plane", "cube", "vac")}, g, P["frame"].iterations

    def diff(A, B):
        return (max(float((A[0][k] - B[0][k]).abs().max()) / SIZE[k] for k in A[0]),
                float((A[1] - B[1]).norm() / B[1].norm()))
    mt = model(seed=3)
    worst_t = [0., 0.]
    worst_w = [0., 0.]
    ratio = {1e-12: 0., 1e-6: 0.}
    worst_s = [0., 0.]
    ratio_s = 0.
    for sid, s in S.items():
        T = tl.tensors(s, dev)
        ref = run(mt, T, 1e-12, None)
        loose = run(mt, T, 1e-6, None)
        worst_t = [max(a, b) for a, b in zip(worst_t, diff(loose, ref))]
        tight = run(mt, T, 1e-6, None, stol=1e-6)        # the stationary gradients' first solves to tol too
        worst_s = [max(a, b) for a, b in zip(worst_s, diff(loose, tight))]
        ratio_s = max(ratio_s, loose[2] / tight[2])
        line = (f"   {sid}: cg 1e-12 {ref[2]} 1e-6 {loose[2]} (first solves of grad m, grad k to 1e-6: {tight[2]})"
                f" | after a step, cold / warm:")
        for tol in (1e-12, 1e-6):
            mw = copy.deepcopy(mt)
            warm = {}
            run(mw, T, tol, warm)                        # fills the cache
            # slots: forward, adjoint2-4 (the first solves of grad m, grad k, adjoint0-1, are not kept)
            assert {"forward", "adjoint2", "adjoint3", "adjoint4"} <= set(warm) and "adjoint0" not in warm, sorted(warm)
            torch.manual_seed(7)
            with torch.no_grad():                        # about one optimiser step at lr 1e-3
                for p in mw.parameters():
                    p.add_(1e-3 * torch.randn_like(p))
            cold = run(mw, T, tol, None)
            hot = run(mw, T, tol, warm)
            if tol == 1e-12:
                worst_w = [max(a, b) for a, b in zip(worst_w, diff(hot, cold))]
            ratio[tol] = max(ratio[tol], hot[2] / cold[2])
            line += f" tol {tol:g} {cold[2]} / {hot[2]}"
        print(line)
    report("7 cg tol 1e-6 vs 1e-12: largest prediction difference / label size", worst_t[0], 1e-4)
    report("7 cg tol 1e-6 vs 1e-12: loss gradient in the parameters, relative", worst_t[1], 1e-4)
    report("7 stationary first solves 1e-2 vs 1e-6 (tol 1e-6): prediction / label size", worst_s[0], 1e-5)
    report("7 stationary first solves 1e-2 vs 1e-6 (tol 1e-6): loss gradient, relative", worst_s[1], 1e-5)
    report("7 stationary first solves 1e-2 / 1e-6: operator applications", ratio_s, 1.)
    report("7 warm vs cold start (tol 1e-12): prediction difference / label size", worst_w[0], 1e-8)
    report("7 warm vs cold start (tol 1e-12): loss gradient, relative", worst_w[1], 1e-8)
    # the saving depends on how far a step moves the solution; how much it speeds training is measured
    # on a GPU: here only that a warm start never costs more
    report("7 warm / cold operator applications after a step (tol 1e-12)", ratio[1e-12], 1.)
    report("7 warm / cold operator applications after a step (tol 1e-6)", ratio[1e-6], 1.)
    bad = [k for k, v in RESULTS.items() if not v["ok"]]
    print("ALL OK" if not bad else f"FAILED: {bad}")
    _write_report("charge_lock_training")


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


def test_loss_weights():
    """The weights against the label scales the loss had before (training.OLD_LOSS)."""
    e = {k: torch.tensor(v, dtype=torch.float64) for k, v in dict(mu=3e-4, dF=4e-6, plane=2e-3, cube=5e-7, vac=1e-4).items()}
    old = sum(e[k] / SIZE[k] ** 2 for k in e)
    assert abs(float(tl.loss_of(e, tl.WEIGHTS)) * tl.OLD_LOSS / float(old) - 1) < 1e-14
    assert tl.parse_weights("") == tl.WEIGHTS and tl.parse_weights("dF=1000, cube=0") == dict(tl.WEIGHTS, dF=1000., cube=0.)
    for bad in ("force=1", "dF", "dF=-1", "dF=x", "dF=nan"):
        with pytest.raises(SystemExit):
            tl.parse_weights(bad)


@pytest.mark.parametrize("clip", (10., 1e4))                     # active in every step, and never
def test_resume_from_label_scales(clip):
    """A run with the old loss, stopped, converted and continued with today's, against the unbroken old run."""
    A = torch.randn(40, 6, dtype=torch.float64, generator=torch.Generator().manual_seed(0))

    def steps(p, opt, n, weights, clip):
        norms = []
        for _ in range(n):
            opt.zero_grad()
            y = (A @ p).tanh() * 1e-2
            tl.loss_of({k: (y[8 * i:8 * i + 8] - 3e-3 * i).square().mean() for i, k in enumerate(tl.WEIGHTS)}, weights).backward()
            norms.append(float(torch.nn.utils.clip_grad_norm_([p], clip)))
            opt.step()
        return norms
    w_old = {k: 1 / v ** 2 for k, v in SIZE.items()}
    p = torch.nn.Parameter(torch.linspace(-1, 1, 6, dtype=torch.float64))
    opt = torch.optim.Adam([p], lr=1e-2)
    norms = steps(p, opt, 5, w_old, clip)
    assert min(norms) > clip or max(norms) < clip, norms
    ck = copy.deepcopy(dict(scales=SIZE, weights=dict.fromkeys(SIZE, 1.), args=dict(clip=clip), best=2., optimizer=opt.state_dict(),
                            metrics=dict(epoch=5, grad_norm=4., validation=dict(all=dict(n=3, loss=2.), G=dict(loss=8., mu_rmse_meV=7.)))))
    q = torch.nn.Parameter(p.detach().clone())
    steps(p, opt, 20, w_old, clip)                               # the old run goes on
    new = tl.as_weights_only(ck)
    assert new["weights"] == tl.WEIGHTS and new["args"]["clip"] == clip / 400 and new["best"] == .005 and "scales" not in new
    assert new["metrics"] == dict(epoch=5, grad_norm=.01, validation=dict(all=dict(n=3, loss=.005), G=dict(loss=.02, mu_rmse_meV=7.)))
    back = tl.rescale_loss(new, tl.OLD_LOSS)
    assert back["metrics"]["validation"]["all"]["loss"] == pytest.approx(2.) and back["best"] == pytest.approx(2.)
    assert ck["args"]["clip"] == clip and "scales" in ck         # (the checkpoint read is not changed)
    assert tl.as_weights_only(new) is new
    opt2 = torch.optim.Adam([q], lr=1e-2, eps=tl.ADAM_EPS)
    opt2.load_state_dict(new["optimizer"])
    assert opt2.param_groups[0]["eps"] == tl.ADAM_EPS
    steps(q, opt2, 20, new["weights"], new["args"]["clip"])
    # an active clip divides by |g| + 1e-6 (torch), and that 1e-6 does not shrink with the loss: a relative 1e-6 / |g|
    assert float((q - p).detach().abs().max()) < (1e-5 if clip == 10. else 1e-12)


def test_charge_lock_training():
    root = Path(__file__).resolve().parents[1] / "examples" / "wse2"
    RESULTS.clear()
    with _float64():
        run_checks(root, None)
    _assert_all_ok()


def test_second_level_of_theory():
    """A frame of the model's second level of theory gets its index, and the loss reaches the parameters of that level only."""
    s = dd.load_sample(Path(__file__).resolve().parents[1] / "examples" / "wse2", "md450K")
    s["theory"] = s["theory"].replace("default", "pbe", 1)
    theory.set_levels([s], dict(levels=2, level_names=["default", "pbe"]))
    assert s["level"] == 1 and s["known_as"] == "pbe"
    with _float64():
        mdl, T = model(), tl.tensors(s, torch.device("cpu"))
        tl.loss_of(tl.errors(tl.predict(mdl, T, True, 1.0), T), tl.WEIGHTS).backward()
    g = mdl.level_emb.weight.grad
    assert T["level"] == 1 and float(g[1].norm()) > 0 and float(g[0].norm()) == 0


if __name__ == "__main__":
    with _float64():
        run_checks(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
