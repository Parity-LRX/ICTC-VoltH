"""Train the short-range energy (short_range.ShortRange) on DFT energies and forces minus a frozen charge lock and minus the
dispersion that the DFT added.

Targets per sample (dft_labels), its charge states q_s extra electrons (as many as it has), lock at fixed n = q_s:
  E_s - E_lock(x; q_s) - E_D3(x),   F_s + dE_lock(x; q_s)/dx - F_D3(x)
  E_lock(x; n) = E_lr(x) + E_l(x; n) - E_l(x; 0),   E_l the lock's own energy, E*(n) of lock.py: a + m n + k n^2 / 2, or that of
        filled bands at the labels' smearing: the lock gives what the extra electrons change. Its own neutral energy E_l(x; 0)
        is fitted to nothing (its labels are levels, differences between charge states and potentials) and is as rough as
        the short-range energy itself, so the head would learn mostly to undo it.
  E_lr: the electrostatic energy of the lock's neutral charges and dipoles, their Gaussians widened to the standard deviation
        --smooth, less every atom's energy with itself (LockFrame.long_range). Default: half of --rc, two charges then
        interact as erf(r / rc) / r: smooth within the cutoff, 1 / r to 16 % at it and to 0.5 % at twice it, what a head of
        two layers reaches (one that sees --rc alone, kind moments: a quarter leaves it no tail). One set of charges for the
        neutral film and the charged one, no other parameter. --smooth none: E_lock = E_l, as in checkpoints without an entry
        'smooth_A', where the MD (md.py) reads which of the two it is.
  E_D3: the dispersion of the frame's DFT where it can be computed alone (dispersion.py), else 0: frames with and without it
        are one level of theory. The checkpoint's 'dispersion' says per level what was taken off; the MD adds it back, and
        every error against the DFT itself has it included.
The short-range energy does not depend on the charge, so the states give the same target up to the
lock's and the DFT's errors: the label is their mean (--states mean; 'neutral': the q = 0 state alone) and
their spread is reported (the lock's charging-energy and force-difference errors). The DFT energies' slope
in n is mu = E_F - V_g for these films (the lock's reference),
so no reference offset enters the charged states. A head belongs to the lock it was trained against: its
checkpoint holds the lock's sha256, and md refuses another one.
Kinds of head (--kind, short_range): moments (the default), painn, and those that can read an H0 trunk (--h0, below):
h0, h0gnn and mace; mace with --h0 is the one used for MD.
Loss per frame: w_E ((E_pred - E) / N)^2 + w_F mean (F_pred - F)^2 in (eV / atom)^2 and (eV / A)^2, --weights
E=1,F=100 as MACE's energy and forces weights. Checkpoints with an entry 'scales' had w_E / (2 meV / atom)^2
and w_F / (50 meV / A)^2: their weights times 250000 (E) and 400 (F) are today's (their default E=1,F=1 with
clip 10 is E=250000,F=400 --clip 10). Forces -grad E_sr with create_graph. Reference energies per level and
element: a least-squares fit of the labels to the compositions (minimum norm where compositions do not
separate the elements), so that eps and the network learn only the rest. With a single stoichiometry
the minimum norm makes the references proportional to the counts,
a split without chemistry: exact for that stoichiometry and its labels, arbitrary for another (vacancies,
other compounds); training on several stoichiometries fixes it. Validation per (material, level); model
selection (best.pt) among the evaluations of the last tenth of the epochs, where the energies have settled too
(the loss is mostly the force's), on the mean of the group losses, with the DFT trajectory frames (if given)
as one more group (their loss: energies with the trajectory's mean offset removed, and forces).
Optional --aimd <dir> --aimd-boundary <sample id>: frames of a DFT trajectory (npz: x, c, Z, E, F, q, mu at one
electron count each, the boundary and dispersion of that sample) evaluated with the full model: E_sr + E_lock(q) + E_D3 and its
forces against E and F, the lock's mu at q against the DFT's.

Kind h0 (--h0 <H0 checkpoint>, --h0-package <the decoder code it was trained with>): the trunk is frozen, so
its features' map to the head's input is fixed before training. A base map: standardization by the training
atoms' mean and spread, then the --h0-base-rank leading principal directions of the standardized training
features, whitened. The head reads the leading --h0-rank of them, whitened (--h0-whiten yes) or each scaled
by sqrt(its eigenvalue / the first's) (no: the components keep their relative spread, the first of unit
variance); the head's buffers hold that map, and the model at MD time computes the same z from the live
trunk. Each frame's base z and dz/dx (3N x N x base rank, float32) are computed once (batched JVPs,
h0_jacobian) and the head's are their leading columns, scaled; the training's forces are -(dz/dx)^T dE/dz:
no pass through the trunk per step. With --h0-cache, the base map (keyed by the trunk, the base rank and the
training frames) and the frames' base z and dz/dx (keyed by the trunk, the base map and the frame) are
stored there and reused, also by runs with another --h0-rank or --h0-whiten (the trunk: its checkpoint's,
its code's and its bases' sha256 and its spec). Checked before training: the Jacobians' pullback, and
cached against live energies and forces for two frames (the first, and the one of the largest
forces among the others), relative to the larger of the two frames' sizes.

Kind h0gnn (also --h0, --h0-package): the trunk's carriers up to --h0-lmax and one equivariant interaction
(short_range, h0_gnn) within --rc. Its fixed input map (h0gnn_map, from the training atoms): the l = 0
features standardized and projected on their leading --h0-rank principal directions (columns as --h0-whiten),
and per carrier block the leading --h0-width principal channel combinations of the block's channel
covariance (sum over atoms and components of b b^T / (2l + 1): rotation invariant), each output channel
scaled to unit mean square (--h0-whiten yes) or by the block's first (no); both cut to the numerical rank
(directions past it are the trunk's rounding, rounding_floor: noise of unit size if whitened), the head's
rank and per-block widths those of the map. z (the map's output) and dz/dx are
cached per frame as for h0 (keyed by the trunk, the map and the frame); the forces of a step are
-(dz/dx)^T dE/dz - dE/dx at fixed z (the interaction's edges, live).

Kind mace (short_range, mace_range; the ICTC-O3-HP package mace_ictc on the path): without --h0, or with it, the
trunk's node carriers of natural parity up to --h0-lmax through the h0gnn map as above, z and dz/dx cached alike.
The frames of a batch form one graph (predict_batch), on the library's generated kernels; checked against its
reference path on the first frame before training (plan_check).

--levels: the levels of theory used, by the frames' names or the lock's names for them (theory; default all). --holdout: training-side samples left out of
everything that is fitted here (weights, input map, reference energies, model selection) and evaluated with the
validation frames; the last epoch's errors of every held-out and validation frame, on the labels and for each charge state of the full
model, in frames.json. What the frozen lock and the H0 trunk were trained on is their own: the held-out samples among
it are named at the start and in config.json (heldout_seen_by). A held-out geometry that also occurs among the
training frames (the same positions with another spin treatment) is refused.

Precision: geometry, labels, the lock's reference (float64 electrostatics, solved to --lock-tol once per
frame), energies and losses in float64; the network in --dtype (float32 by default); TF32 off; no CUDA graphs.

python -m ictc_volth.charge_lock.short_training --root <data> --lock <lock best.pt> --out <dir>
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import hashlib
import importlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from . import boundary as bd
from . import dft_labels as dd
from .lock import load_lock, plane_graph
from .slab_electrostatics import build_pairs
from . import dispersion
from . import h0_reference
from . import h0_trunk as h0t
from . import theory
from .short_range import ShortRange, make_short


def lock_reference(lock, x, c, Z, b, level, qs, tol=1e-10, smooth_A=None):
    """E_lock(q) and its forces (fixed n) for each q in qs, float64: E_l(q), or with smooth_A E_lr + E_l(q) - E_l(0) (module
    docstring)."""
    x = x.detach().clone().requires_grad_()
    fr = lock.frame(x, c, Z, b, tol=tol, level=level, es_dtype=torch.float64)
    if lock.filling:                                  # (tol: of its solver, in eV^(1/2))
        s = fr.states(nx=qs, tol=tol)
        E, F = s["E"], torch.stack([-torch.autograd.grad(e, x, retain_graph=True)[0] for e in s["energy"]])
        if smooth_A is not None:
            f = fr.filling
            st = f.solve(n=E.new_zeros(1), tol=tol)
            e0 = fr.long_range(smooth_A, (f, st), tol) - f.lagrangian(st.u, st.p, st.lam, st.n)[0]
            E, F = E + e0.detach(), F - torch.autograd.grad(e0, x)[0]
        return E, F, dict(mu=s["mu"].tolist(), residual=s["residual"])
    Y = fr.solve(False)
    a, m, k = fr.amk(Y)
    if smooth_A is not None:
        a = fr.long_range(smooth_A, Y)
    ga, gm, gk = (torch.autograd.grad(t, x, retain_graph=True)[0] for t in (a, m, k))
    E = torch.stack([a + m * q + .5 * k * q * q for q in qs]).detach()
    F = torch.stack([-(ga + q * gm + .5 * q * q * gk) for q in qs]).detach()
    return E, F, dict(a=float(a), m=float(m), k=float(k), residual=fr.residual(Y))


def frame_tensors(s, lock, dev, states="mean", tol=1e-10, rc=None, smooth_A=None):
    """Targets of a sample; rc: the short-range cutoff, for its neighbour list (fixed positions: built once). smooth_A:
    of lock_reference."""
    t = lambda a, dt=torch.float64: torch.as_tensor(np.asarray(a), dtype=dt, device=dev)
    b = bd.Boundary.from_dict(s["boundary"])
    x, c, Z = t(s["x"]), t(s["c"]), t(s["Z"], torch.long)
    qs = [float(q) for q in s["q"]]
    El, Fl, info = lock_reference(lock, x, c, Z, b, s["level"], qs, tol, smooth_A)
    disp = dispersion.of_sample(s)                    # the DFT's dispersion: the MD adds it, the head never sees it
    if disp is not None:
        Ed, Fd = dispersion.of_labels(disp, x, c, Z)
        El, Fl = El + Ed, Fl + Fd                     # (from here on all that is not the head's)
    Et = t(s["E"]) - El                               # (states,)
    Ft = t(s["F"]) - Fl                               # (states, N, 3)
    zero = min(range(len(qs)), key=lambda k: abs(qs[k]))
    assert abs(qs[zero]) < 1e-12
    pick = [zero] if states == "neutral" else list(range(len(qs)))
    N = len(Z)
    pairs = None if rc is None else (*build_pairs(x, c, rc, periodic=(True, True, False), backend=lock.neighbor_backend), rc)
    return dict(id=s["id"], material=s["material"], level=s["level"], theory=s.get("known_as", s["theory"]), x=x, c=c, Z=Z, N=N, pairs=pairs,
                E=Et[pick].mean(), F=Ft[pick].mean(0), E_dft=t(s["E"]), F_dft=t(s["F"]), E_rest=El, F_rest=Fl,
                spread_E=float(Et.std(unbiased=False)) / N, spread_F=float((Ft - Ft.mean(0)).square().mean().sqrt()),
                lock=info, neutral=zero, dispersion=disp)


def group_of(T):
    return f"{T['material']}/{T['theory']}"


def predict(model, T, train):
    if "h0J" in T and model.kind != "h0":             # cached z and dz/dx, edges live: F = -J^T dE/dz - dE/dx
        z = T["h0z"].clone().requires_grad_()
        x = T["x"].clone().requires_grad_()
        E = model.energies_from_zx(z, x, T["c"], T["Z"], T["level"], pairs=T.get("pairs"), verify_pairs=False).sum()
        gz, gx = torch.autograd.grad(E, (z, x), create_graph=train)
        J = T["h0J"].to(gz.device, non_blocking=True)  # (in host memory with --h0-jac-host)
        return E, -gx - (J.flatten(1) @ gz.flatten().to(J.dtype)).view(-1, 3).to(E.dtype)
    if "h0J" in T:                                    # kind h0, cached z and dz/dx: F = -(dz/dx)^T dE/dz
        z = T["h0z"].clone().requires_grad_()
        E = model.energies_from_z(z, T["Z"], T["level"]).sum()
        g, = torch.autograd.grad(E, z, create_graph=train)
        J = T["h0J"].to(g.device, non_blocking=True)
        return E, -(J.flatten(1) @ g.flatten().to(J.dtype)).view(-1, 3).to(E.dtype)
    x = T["x"].clone().requires_grad_()
    E = model.energy(x, T["c"], T["Z"], T["level"], pairs=T.get("pairs"), verify_pairs=False)
    g, = torch.autograd.grad(E, x, create_graph=train)
    return E, -g


def predict_batch(model, Ts):
    """[(E, F)] of several frames of kind 'mace' as one graph, for training (create_graph): the same as predict
    frame by frame. The frames' pairs within rc and their lattice shifts are kept (fixed positions)."""
    for T in Ts:
        if "edges" not in T:
            i, j, _, _, sh = plane_graph(T["x"], T["c"], model.rc, model.neighbor_backend, T.get("pairs"), False, True)
            T["edges"] = i, j, sh.to(T["x"]) @ T["c"]
    n = [T["N"] for T in Ts]
    off = np.cumsum([0] + n)
    x = torch.cat([T["x"] for T in Ts]).requires_grad_()
    i, j = (torch.cat([T["edges"][k] + int(o) for T, o in zip(Ts, off)]) for k in (0, 1))
    d = x[j] + torch.cat([T["edges"][2] for T in Ts]) - x[i]
    cached = model.config.get("h0") is not None
    z = torch.cat([T["h0z"] for T in Ts]).requires_grad_() if cached else None
    level = torch.cat([torch.full_like(T["Z"], T["level"]) for T in Ts])
    e = model.network(z, torch.cat([T["Z"] for T in Ts]), level, i, j, d)
    E = [model._with_ref(u, x.dtype, T["Z"], T["level"]).sum() for u, T in zip(e.split(n), Ts)]
    g = torch.autograd.grad(sum(E), (x, z) if cached else (x,), create_graph=True)
    F = [-u for u in g[0].split(n)]
    if cached:                                        # F = -dE/dx - (dz/dx)^T dE/dz, frame by frame
        F = [f - (T["h0J"].to(u.device, non_blocking=True).flatten(1) @ u.flatten().to(T["h0J"].dtype)).view(-1, 3).to(f)
             for f, u, T in zip(F, g[1].split(n), Ts)]
    return list(zip(E, F))


def plan_check(model, T, weights):
    """Kind 'mace' in training: the library's generated kernels against its reference path on frame T: energy
    (eV / atom), forces and the loss's parameter gradient (relative), with the weights that start at zero drawn at
    random. The generated plan is selected afterwards."""
    p = [q for q in model.parameters() if q.requires_grad]
    gen = torch.Generator(device=T["x"].device).manual_seed(78)
    zero = model.zero_weights() if model.config.get("h0") is not None else []
    saved = [q.detach().clone() for q in zero]
    with torch.no_grad():
        for q in zero:
            q.normal_(0., .3, generator=gen)
    res = {}
    for policy in ("reference", None):
        info = model.prepare(training=True, policy=policy)
        (E, F), = predict_batch(model, [T])
        g = torch.autograd.grad(loss_of(errors(E, F, T), weights), p, allow_unused=True)
        res[policy] = E.detach(), F.detach(), torch.cat([u.flatten().double() for u in g if u is not None])
    with torch.no_grad():
        for q, u in zip(zero, saved):
            q.copy_(u)
    rel = lambda k: float((res[None][k] - res["reference"][k]).norm() / res["reference"][k].norm())  # noqa: E731
    return dict(plan=info["selected"], reasons=info["reasons"], F_rel=rel(1), loss_gradient_rel=rel(2),
                E_eV_atom=abs(float(res[None][0] - res["reference"][0])) / T["N"])


def h0_training_ids(path):
    """The sample ids an H0 checkpoint was trained on (its manifest's structure_ids; numbers: G...), or None."""
    st = torch.load(path, map_location="cpu", weights_only=False)
    ids = (st.get("manifest") or {}).get("structure_ids")
    return None if ids is None else sorted(k if isinstance(k, str) else f"G{int(k):03d}" for k in ids)


def frame_errors(model, frames):
    """Per frame: energy (signed, meV / atom) and force error (rms, meV / A) on the label, and of the full model (E_sr + lock
    at fixed n + the DFT's dispersion) for each charge state against DFT; the shortest distance (A), the neutral DFT forces'
    rms and the dispersion."""
    out = {}
    for T in frames:
        E, F = (u.detach() for u in predict(model, T, False))
        rms = lambda u: 1e3 * float(u.square().mean().sqrt())  # noqa: E731
        r = plane_graph(T["x"], T["c"], model.rc, model.neighbor_backend, T.get("pairs"), False)[3]
        out[T["id"]] = dict(group=group_of(T), dispersion=dispersion.text(T["dispersion"]), N=T["N"], dmin_A=float(r.min()), F_dft_rms_meVA=rms(T["F_dft"][T["neutral"]]),
                            E_meV_atom=1e3 * float(E - T["E"]) / T["N"], F_meVA=rms(F - T["F"]),
                            state_E_meV_atom=[1e3 * float(u) / T["N"] for u in E + T["E_rest"] - T["E_dft"]],
                            state_F_meVA=[rms(F + u - v) for u, v in zip(T["F_rest"], T["F_dft"])])
    return out


def errors(E, F, T):
    return dict(E=((E - T["E"]) / T["N"]).square(), F=(F - T["F"]).square().mean())


def loss_of(err, weights):
    """weights E, F: per (eV / atom)^2 and (eV / A)^2, as in MACE (energy_weight, forces_weight)."""
    return sum(weights[k] * err[k] for k in err)


def evaluate(model, frames, weights):
    """Per (material, level): RMS energy (meV / atom) and force (meV / A) errors on the labels, the errors of
    the full model (E_sr + lock at fixed n + the DFT's dispersion) on the DFT energies and forces of every state, the labels' state
    spread, the mean loss; 'all': the mean of the group losses."""
    groups = {}
    for T in frames:
        E, F = predict(model, T, False)
        e = errors(E.detach(), F.detach(), T)
        Etot = E.detach() + T["E_rest"]
        Ftot = F.detach()[None] + T["F_rest"]
        g = groups.setdefault(group_of(T), dict(n=0, E=0., F=0., Etot=0., Ftot=0., sE=0., sF=0., loss=0.))
        g["n"] += 1
        g["E"] += float(e["E"])
        g["F"] += float(e["F"])
        g["Etot"] += float(((Etot - T["E_dft"]) / T["N"]).square().mean())
        g["Ftot"] += float((Ftot - T["F_dft"]).square().mean())
        g["sE"] += T["spread_E"] ** 2
        g["sF"] += T["spread_F"] ** 2
        g["loss"] += float(loss_of(e, weights))
    res = {}
    for k, g in sorted(groups.items()):
        n = g["n"]
        res[k] = dict(n=n, E_rmse_meV_atom=1e3 * math.sqrt(g["E"] / n), F_rmse_meVA=1e3 * math.sqrt(g["F"] / n),
                      total_E_rmse_meV_atom=1e3 * math.sqrt(g["Etot"] / n),
                      total_F_rmse_meVA=1e3 * math.sqrt(g["Ftot"] / n),
                      state_spread_E_meV_atom=1e3 * math.sqrt(g["sE"] / n),
                      state_spread_F_meVA=1e3 * math.sqrt(g["sF"] / n), loss=g["loss"] / n)
    res["all"] = dict(n=len(frames), loss=float(np.mean([v["loss"] for v in res.values()])))
    return res


def reference_energies(frames, levels):
    """Per level {Z: eV per atom}: least squares of the label energies on the element counts (minimum norm
    where the compositions do not separate the elements, e.g. a single material); {} for an empty level."""
    out = []
    for lv in range(levels):
        rows = [T for T in frames if T["level"] == lv]
        if not rows:
            out.append({})
            continue
        els = sorted({int(z) for T in rows for z in T["Z"].tolist()})
        A = np.array([[int((T["Z"] == z).sum()) for z in els] for T in rows], dtype=float)
        b = np.array([float(T["E"]) for T in rows])
        eps = np.linalg.lstsq(A, b, rcond=None)[0]
        out.append({str(z): float(e) for z, e in zip(els, eps)})
    return out


def same_temperature(s, lock):
    """A lock that fills bands: the sample's electronic temperature must be that of the lock's reference."""
    if lock.filling and abs(dd.smearing(s) - lock.filling["smear"][s["level"]]) > 1e-6:
        raise SystemExit(f"{s['id']}: labels at an electronic temperature of {dd.smearing(s):.4f} eV, the lock's own were at "
                         f"{lock.filling['smear'][s['level']]:.4f}")


def aimd_frames(directory, boundary, level, dev, lock, tol=1e-10, disp=None, smooth_A=None):
    """DFT trajectory frames with the lock's reference (lock_reference) at their electron count and their dispersion (disp: its
    settings), once."""
    out = []
    for f in sorted(glob.glob(str(Path(directory) / "A*.npz"))):
        a = np.load(f)
        t = lambda u, dt=torch.float64: torch.as_tensor(np.asarray(u), dtype=dt, device=dev)
        T = dict(id=Path(f).stem, x=t(a["x"]), c=t(a["c"]), Z=t(a["Z"], torch.long), E=float(a["E"]),
                 F=t(a["F"]), q=float(a["q"]), mu=float(a["mu"]), level=level)
        T["E_rest"], T["F_rest"], T["lock"] = lock_reference(lock, T["x"], T["c"], T["Z"], boundary, level, [T["q"]], tol, smooth_A)
        if disp is not None:
            Ed, Fd = dispersion.of_labels(disp, T["x"], T["c"], T["Z"])
            T["E_rest"], T["F_rest"] = T["E_rest"] + Ed, T["F_rest"] + Fd
        out.append(T)
    return out


def evaluate_aimd(model, frames, weights):
    """Full model on single-state DFT frames: energy (raw and with the mean offset removed, meV / atom),
    forces (meV / A), the lock's mu at the DFT's q against the DFT's mu (meV); loss as for a group."""
    dE, dF, dmu = [], [], []
    for T in frames:
        El, Fl, info = T["E_rest"], T["F_rest"], T["lock"]
        E, F = predict(model, T, False)
        N = len(T["Z"])
        dE.append((float(E) + float(El[0]) - T["E"]) / N)
        dF.append((F.detach() + Fl[0] - T["F"]).square().mean().item())
        dmu.append((info["mu"][0] if "mu" in info else info["m"] + info["k"] * T["q"]) - T["mu"])
    dE = np.array(dE)
    loss = weights["E"] * float(dE.var()) + weights["F"] * float(np.mean(dF))
    return dict(n=len(frames), E_rmse_meV_atom=1e3 * float(np.sqrt((dE ** 2).mean())),
                E_rmse_offset_removed_meV_atom=1e3 * float(dE.std()), F_rmse_meVA=1e3 * float(np.sqrt(np.mean(dF))),
                mu_rmse_meV=1e3 * float(np.sqrt(np.mean(np.square(dmu)))), loss=loss)


def rounding_floor(dtype):
    """The eigenvalue ratio (to the largest) up to which a principal direction of features computed in dtype
    is their rounding: (100 eps)^2, at least 1e-12 (the float64 eigensolver's own rounding, ~dim eps64).
    float32: 1.4e-10; a float32 trunk's rounding directions sit near eps^2, its features' own lie well above."""
    return max((100. * torch.finfo(dtype).eps) ** 2, 1e-12)


def numerical_rank(ev, floor):
    """The number of eigenvalues ev (descending) above floor times the first: the directions that are not
    rounding (rounding_floor)."""
    ev = torch.as_tensor(ev, dtype=torch.float64)
    return 0 if not len(ev) or float(ev[0]) <= 0 else int((ev > floor * ev[0]).sum())


def h0_projection(F, rank, floor=0.):
    """Leading principal directions of standardized features F (atoms, dim; float64), whitened: proj (dim, rank)
    with z = F @ proj of unit variance per column; signs fixed (largest component positive). Columns whose
    eigenvalue is at most floor times the first (rounding: rounding_floor) are zero, not amplified. Returns proj
    and the eigenvalues (all, descending)."""
    C = F.T @ F / len(F)
    ev, V = torch.linalg.eigh(C)
    ev, V = ev.flip(0), V.flip(1)
    V = V[:, :rank]
    V = V * torch.sign(V.gather(0, V.abs().argmax(0, keepdim=True)))
    s = ev[:rank].clamp_min(1e-30).rsqrt()
    if floor > 0:
        s = torch.where(ev[:rank] > floor * ev[0], s, torch.zeros_like(s))
    return V * s, ev


def h0_jacobian(model, T, chunk, base=None):
    """z (N, rank) and dz/dx (3N, N, rank), float32, of a kind h0 head at frame T (or of the map base =
    (mean, scale, proj) on its trunk, in the head's dtype): the coordinate JVPs as derivatives of the pullback
    g = (dz/dx)^T v in v (one double-backward graph, `chunk` directions per batched backward; halved on running
    out of GPU memory). Also the relative error of (dz/dx)^T v against g."""
    x = T["x"].detach().clone().requires_grad_()
    if base is None:
        z = model.h0_inputs(x, T["c"], T["Z"], T.get("pairs"), False)
    else:
        cdt = model.feat_mean.dtype
        mean, scale, proj = (u.to(x.device, cdt) for u in base)
        f = model.trunk.features(x, T["c"], T["Z"], model.neighbor_backend, T.get("pairs"), False)
        z = ((f.to(cdt) - mean) / scale) @ proj
    gen = torch.Generator(device=x.device).manual_seed(10123)
    v = torch.randn(z.shape, generator=gen, device=x.device, dtype=z.dtype).requires_grad_()
    g, = torch.autograd.grad(z, x, v, create_graph=True)
    eye = torch.eye(x.numel(), dtype=g.dtype, device=x.device).view(-1, *x.shape)
    J = torch.empty(x.numel(), *z.shape, dtype=torch.float32, device=x.device)
    a = 0
    while a < len(eye):
        q = eye[a:a + chunk]
        try:
            J[a:a + len(q)] = torch.autograd.grad(g, v, q, retain_graph=True, is_grads_batched=True)[0]
        except torch.cuda.OutOfMemoryError:
            if chunk == 1:
                raise
            chunk = max(1, chunk // 2)
            torch.cuda.empty_cache()
            continue
        a += len(q)
    back = (J.flatten(1).double() @ v.detach().flatten().double()).view_as(x)
    rel = float((back - g.detach()).norm() / g.detach().norm())
    return z.detach().float(), J, rel, chunk


H0_MAP_VERSION = "h0-map-v2"            # the base map's recipe (standardization floor, projection): change it
                                         # when h0_base_map changes


H0_FEATURE_VERSION = "h0-features-v1"   # bump on a change of the features' meaning the sources below miss


def h0_feature_code_sha256():
    """sha256 of the code that maps positions to the cached z and dz/dx: h0_trunk.py (the whole file), the source of
    lock.plane_graph, ShortRange.h0_inputs, h0_jacobian and ChargeLock.h0_inputs, with H0_FEATURE_VERSION: any
    edit there, a comment's too, makes every cache entry be computed anew (kind 'mace' adds
    mace_range.feature_code to its keys). Edits elsewhere leave the caches valid; main's cached-vs-live check
    guards the rest (e.g. the neighbour search behind plane_graph, which yields the same pairs)."""
    import inspect
    from .lock import ChargeLock
    parts = [H0_FEATURE_VERSION.encode(), Path(h0t.__file__).read_bytes(), inspect.getsource(plane_graph).encode(),
             inspect.getsource(ShortRange.h0_inputs).encode(), inspect.getsource(h0_jacobian).encode(),
             inspect.getsource(ChargeLock.h0_inputs).encode()]
    return hashlib.sha256(b"\n".join(parts)).hexdigest()


def h0_trunk_identity(trunk):
    """The trunk's identity for the caches: its checkpoint's (and prefix), decoder code's and bases' sha256, its
    spec, and the sha256 of the feature code (h0_feature_code_sha256)."""
    return json.dumps(dict(sha256=trunk.source.get("sha256"), prefix=trunk.source.get("prefix"),
                           code=trunk.code_sha256, bases=trunk.bases_sha256(), spec=trunk.spec,
                           features=h0_feature_code_sha256()), sort_keys=True)


def h0_columns(ev, rank, whiten):
    """Scales of the head's columns, the base map's leading `rank`: ones (whiten 'yes') or
    sqrt(eigenvalue / the first's) ('no'); applied alike to the head's proj and to the cached z and dz/dx."""
    if whiten not in ("yes", "no"):
        raise ValueError("whiten: 'yes' or 'no'")
    ev = torch.as_tensor(ev, dtype=torch.float64)
    return (torch.ones(rank, dtype=torch.float64, device=ev.device) if whiten == "yes"
            else (ev[:rank] / ev[0]).clamp_min(0.).sqrt())


def _hash(h, *tensors):
    for t in tensors:
        h.update(t.detach().cpu().contiguous().numpy().tobytes())


def h0_cache_key(identity, base, T):
    """Key of a frame's base z and dz/dx: the trunk, the base map (mean, scale, proj), the frame."""
    h = hashlib.sha256(identity.encode())
    _hash(h, *base, T["x"], T["c"], T["Z"])
    return h.hexdigest()


def h0_base_map(trunk, backend, TR, rank):
    """The base map of kind h0 (module docstring), float64: mean, scale, whitened proj (dim, rank; columns whose
    eigenvalue ratio to the first is at most rounding_floor zero: there a whitened column would amplify what
    may be the trunk's rounding; the spectrum need not have a gap there, the floor only bounds the
    amplification) and the standardized features' eigenvalues (all, descending), from the training frames'
    features."""
    with torch.no_grad():                             # standardization: training-set mean and spread per feature
        f = torch.cat([trunk.features(T["x"], T["c"], T["Z"], backend, T.get("pairs"), False).double()
                       for T in TR])
    sd = f.std(0, unbiased=False)
    floor = 1e-3 * float(sd.square().mean().sqrt())  # features without spread: no amplified rounding noise
    mean, scale = f.mean(0), (sd.square() + floor ** 2).sqrt()
    proj, ev = h0_projection((f - mean) / scale, rank, rounding_floor(trunk.dtype))
    return dict(mean=mean.cpu(), scale=scale.cpu(), proj=proj.cpu(), ev=ev.cpu(), atoms=len(f),
                below_floor=int((sd < floor).sum()), numerical_rank=numerical_rank(ev, rounding_floor(trunk.dtype)))


H0GNN_MAP_VERSION = "h0gnn-map-v2"     # h0gnn_map's recipe


def h0gnn_map(trunk, backend, TR, rank, width, lmax, whiten):
    """The fixed input map of kind h0gnn (module docstring), float64: mean, scale (standardization of the
    l = 0 features, h0_base_map's floor), proj (their leading principal directions, columns as h0_columns:
    rank = min(`rank`, their numerical rank)), cproj (blocks, w, max widths): per carrier block of degree <=
    lmax the leading widths[k] = min(`width`, the block's numerical rank) eigenvectors of the channel
    covariance (at least one: a block without spread gets a zero column), signs fixed (largest component
    positive), scaled as `whiten`, zero past widths[k]; the eigenvalues and numerical ranks (rounding_floor of
    the trunk's dtype). Past the numerical rank a direction is the trunk's rounding: whitened, it would be an
    input of unit size and no content. The statistics on the CPU (small matrices; the map independent of the
    trunk's device)."""
    nodes, cov, count = [], None, 0
    with torch.no_grad():
        for T in TR:
            node, blocks = trunk.carriers(T["x"], T["c"], T["Z"], backend, T.get("pairs"), False, lmax)
            nodes.append(node.double().cpu())
            c = [(torch.einsum("nwm,nvm->wv", b.double(), b.double()) / b.shape[2]).cpu() for b in blocks]
            cov = c if cov is None else [u + v for u, v in zip(cov, c)]
            count += len(node)
    f = torch.cat(nodes)
    sd = f.std(0, unbiased=False)
    floor = 1e-3 * float(sd.square().mean().sqrt())
    mean, scale = f.mean(0), (sd.square() + floor ** 2).sqrt()
    rf = rounding_floor(trunk.dtype)
    proj, ev = h0_projection((f - mean) / scale, rank, rf)
    r0 = numerical_rank(ev, rf)
    K = max(1, min(rank, r0))
    proj = proj[:, :K] * h0_columns(ev, K, whiten)
    cols, evb, ranks = [], [], []
    for c in cov:
        e, V = torch.linalg.eigh(c / count)
        e, V = e.flip(0).clamp_min(0.), V.flip(1)
        r = numerical_rank(e, rf)
        w = max(1, min(width, r))
        V = V[:, :w] * torch.sign(V.gather(0, V[:, :w].abs().argmax(0, keepdim=True)))
        s = e[:w].clamp_min(1e-300).rsqrt() if whiten == "yes" else e[0].clamp_min(1e-300).rsqrt().expand(w)
        cols.append(V * torch.where(torch.arange(w) < r, s, torch.zeros_like(s)))
        evb.append(e.cpu())
        ranks.append(r)
    widths = [u.shape[1] for u in cols]
    cproj = torch.zeros(len(cols), cols[0].shape[0], max(widths), dtype=torch.float64)
    for k, u in enumerate(cols):
        cproj[k, :, :u.shape[1]] = u
    return dict(mean=mean.cpu(), scale=scale.cpu(), proj=proj.cpu(), cproj=cproj, ev=ev.cpu(),
                ev_blocks=torch.stack(evb), atoms=len(f), below_floor=int((sd < floor).sum()), rank=K,
                widths=widths, numerical_rank=r0, block_numerical_ranks=ranks)


def floor_margins(bm, floor):
    """Where the rounding floor sits in a map's spectra: per scalar features and carrier block the smallest
    eigenvalue ratio to the first above the floor (at the numerical rank; None if that is 0; the map reads
    max(1, min(rank or width, numerical rank)) of them) and the largest at or below it (None if none), with the
    floor; a floor close to the upper side cuts signal, close to the lower side keeps rounding."""
    def one(e, r):
        e = torch.as_tensor(e, dtype=torch.float64)
        if not len(e) or float(e[0]) <= 0:
            return [None, None]
        return [float(e[r - 1] / e[0]) if r > 0 else None, float(e[r] / e[0]) if r < len(e) else None]
    return dict(floor=floor, scalars=one(bm["ev"], int(bm["numerical_rank"])),
                blocks=[one(e, int(r)) for e, r in zip(bm["ev_blocks"], bm["block_numerical_ranks"])])


def h0gnn_map_cached(trunk, backend, TR, rank, width, lmax, whiten, cache=None, hp=None):
    """The kind h0gnn map (h0gnn_map) of the training frames TR, from or into the cache directory, keyed by
    the recipe, the requested rank, width and whiten, the trunk's identity (with lmax) and the frames; also
    used by the charge lock of kind 'h0gnn' (training.py), so that both share it. Returns (map, key, cache
    hit, identity)."""
    identity = h0_trunk_identity(trunk) + f"|h0gnn lmax {lmax}"
    h = hashlib.sha256(f"{H0GNN_MAP_VERSION} {rank} {width} {whiten} {identity}".encode())
    for T in TR:
        _hash(h, T["x"], T["c"], T["Z"])
    key = h.hexdigest()
    path = Path(cache) / f"gmap_{key[:20]}.pt" if cache else None
    hit = path is not None and path.exists()
    if hit:
        bm = torch.load(path, map_location="cpu", weights_only=True)
        if bm["key"] != key:
            raise SystemExit(f"{path}: another trunk, map or training set under this name")
    else:
        bm = dict(h0gnn_map(trunk, backend, TR, rank, width, lmax, whiten), key=key, hp=hp)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            save_atomic(bm, path)
    return bm, key, hit, identity


def h0_cached_jacobian(model, T, identity, base, cache, chunk, hp=None, jac_base=None):
    """z, dz/dx and the pullback error at frame T (h0_jacobian of model, with the map jac_base or the model's
    own), from or into the cache directory (key h0_cache_key(identity, base, T)); also whether it was a cache
    hit, and the chunk (halved on running out of memory). Shared by the short-range and lock trainings."""
    key = h0_cache_key(identity, base, T)
    path = Path(cache) / f"{T['id']}_{key[:20]}.pt" if cache else None
    if path is not None and path.exists():
        d = torch.load(path, map_location="cpu", weights_only=True)
        if d["key"] != key:
            raise SystemExit(f"{path}: another frame or feature map under this name")
        return d["z"], d["J"], float(d["rel"]), True, chunk
    z, J, rel, chunk = h0_jacobian(model, T, chunk, jac_base)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        save_atomic(dict(key=key, z=z.cpu(), J=J.cpu(), rel=rel, hp=hp), path)
    return z, J, rel, False, chunk


def h0gnn_config(bm, lmax):
    """The head's h0 entries (beside the trunk's config) of a kind h0gnn map bm (h0gnn_map)."""
    return dict(rank=int(bm["rank"]), width=max(int(w) for w in bm["widths"]),
                widths=[int(w) for w in bm["widths"]], lmax=int(lmax))


def _rms(t):
    return t.square().mean().sqrt()


def _worst(a, b):
    """max that keeps NaN (a NaN check value then fails its check, `not value <= limit`)."""
    return math.nan if math.isnan(a) or math.isnan(b) else max(a, b)


def hp_trace(trunk):
    """The trunk package's hp_runtime.eager_hp_trace (counts of the convolution paths taken in its scope), or a
    scope whose counts stay empty (a package without the runtime)."""
    name = f"{trunk.spec['package']}.models.hp_runtime"
    try:
        return importlib.import_module(name).eager_hp_trace()
    except ModuleNotFoundError as err:
        if err.name != name:
            raise
        return contextlib.nullcontext({})


def hp_startup_check(trunk, T, backend):
    """Switch the trunk to the eager O3-HP runtime (H0Trunk.enable_hp) and compare it with the reference path on
    frame T, relative to the largest entry: the features without gradients (the path of the maps) and the
    pullback grad_x (f . w) for a fixed random w (the path of the cached Jacobians, dz/dx by double backward of
    the same forward); with the HP paths taken in each (eager_hp_trace counts). NaN compares as a failure (the
    caller's `not rel <= limit`). HP stays on when active."""
    def run():
        with torch.no_grad():
            f0 = trunk.features(T["x"], T["c"], T["Z"], backend, T.get("pairs"), False)
        x = T["x"].detach().clone().requires_grad_()
        f = trunk.features(x, T["c"], T["Z"], backend, T.get("pairs"), False)
        w = torch.randn(f.shape, generator=torch.Generator(device=f.device).manual_seed(5), dtype=f.dtype,
                        device=f.device)
        g, = torch.autograd.grad((f * w).sum(), x)
        return f0, g.detach()
    rel = lambda a, b: float((a - b).abs().max() / b.abs().max())  # noqa: E731
    f_ref, g_ref = run()
    active = trunk.enable_hp(True)
    with hp_trace(trunk) as paths:
        f_hp, g_hp = run()
    return dict(active=active, features_rel=rel(f_hp, f_ref), pullback_rel=rel(g_hp, g_ref),
                finite=bool(torch.isfinite(f_hp).all() and torch.isfinite(g_hp).all()), paths=dict(paths))


def save_atomic(obj, path):
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")   # several runs may write the same cache entry
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    from .mace_range import feature_code, library_sha256, natural_map
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--mirror", default=None)
    ap.add_argument("--lock", required=True, help="frozen charge lock (charge_lock.training checkpoint)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--materials", default="")
    ap.add_argument("--states", default="mean", choices=("mean", "neutral"))
    ap.add_argument("--kind", default="moments", choices=ShortRange.KINDS + ("mace",))
    ap.add_argument("--h0", default=None, help="the H0 checkpoint whose geometry trunk is read (kinds h0 and h0gnn "
                    "need it, mace takes it; the other --h0-* options go with it)")
    ap.add_argument("--h0-package", default=os.environ.get("ICTD_H0_PACKAGE", h0t.SPEC["package"]),
                    help="the package with the decoder code the H0 checkpoint was trained with")
    ap.add_argument("--h0-rank", type=int, default=256, help="principal directions read by the head (kinds h0gnn and "
                    "mace: of the l = 0 features, at most their numerical rank)")
    ap.add_argument("--h0-base-rank", type=int, default=256, help="kind h0: principal directions of the base map "
                    "(cached z and dz/dx); at least --h0-rank")
    ap.add_argument("--h0-whiten", default="yes", choices=("yes", "no"),
                    help="the head's components whitened, or scaled by sqrt(eigenvalue / the first's)")
    ap.add_argument("--h0-chunk", type=int, default=10, help="coordinate directions per batched JVP")
    ap.add_argument("--h0-jac-host", default=False, action=argparse.BooleanOptionalAction,
                    help="keep the frames' dz/dx in (pinned) host memory, one frame on the GPU at "
                    "a time (a GPU shared with other runs); the same numbers")
    ap.add_argument("--h0-cache", default=None, help="directory for the frames' z and dz/dx (reused "
                    "when the trunk, feature map and frame are the same)")
    ap.add_argument("--h0-hp", default="yes", choices=("yes", "no"), help="the trunk's eager "
                    "O3-HP runtime (CUDA FP32; checked against the reference path on the first frame: features "
                    "and a pullback, hp_startup_check)")
    ap.add_argument("--h0-width", type=int, default=16, help="kinds h0gnn, mace: channels per carrier block (fixed map; "
                    "at most the block's numerical rank)")
    ap.add_argument("--h0-lmax", type=int, default=3, help="kinds h0gnn, mace: highest degree of the carriers read "
                    "(mace: at most --mace-lmax)")
    ap.add_argument("--h0-gate", default="no", choices=("yes", "no"), help="kind mace: the H0 features weighted by the "
                    "atom's smooth coordination within --rc and bounded (mace_range): an atom alone within --rc has a "
                    "constant energy")
    ap.add_argument("--mace-lmax", type=int, default=3, help="kind mace: highest degree of the hidden features")
    ap.add_argument("--mace-edge-lmax", type=int, default=3, help="kind mace: highest degree of the edges' harmonics")
    ap.add_argument("--mace-correlation", type=int, default=3, help="kind mace: order of the products (1 to 3)")
    ap.add_argument("--levels", default="", help="levels of theory used, comma-separated names: the frames' "
                    "(theory.theory_name, e.g. default+soc) or the lock's, which has a dispersion that can be taken off in no "
                    "name of its own; default all, which the lock must know")
    ap.add_argument("--holdout", default="", help="ids of training-side samples left out of all fitting and "
                    "selection, comma-separated")
    ap.add_argument("--F", type=int, default=32)
    ap.add_argument("--nb", type=int, default=8)
    ap.add_argument("--rc", type=float, default=6.)
    ap.add_argument("--smooth", default=None, help="width (A) that the Gaussians of the lock's neutral charges and dipoles are "
                    "widened to in the long-range energy taken off the labels (module docstring; default: half of --rc); 'none': "
                    "the whole of the lock's energy is taken off")
    ap.add_argument("--channels", type=int, default=8, help="kinds moments and h0gnn")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--lr-min", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--clip", type=float, default=2.5, help="largest gradient norm (not rescaled: "
                    "multiply it by the same factor as --weights)")
    ap.add_argument("--wd", type=float, default=0., help="decoupled weight decay of the linear maps' weights "
                    "(AdamW); 0: Adam")
    ap.add_argument("--weights", default="E=1,F=100", help="loss = E (dE / N)^2 + F mean(dF^2), in eV / atom and "
                    "eV / A as MACE's energy and forces weights (the logged errors are in meV)")
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--lock-tol", type=float, default=1e-10)
    ap.add_argument("--dtype", default="float32", choices=("float32", "float64"))
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--aimd", default=None, help="directory of single-state DFT trajectory frames (A*.npz)")
    ap.add_argument("--aimd-boundary", default=None, help="sample id whose boundary, level and dispersion the --aimd frames "
                    "share")
    args = ap.parse_args()
    if args.kind in ("h0gnn", "mace") and not (args.h0_rank > 0 and args.h0_width > 0 and args.h0_lmax >= 1):
        raise SystemExit("--h0-rank and --h0-width must be positive, --h0-lmax at least 1")
    if args.h0_gate == "yes" and not (args.kind == "mace" and args.h0):
        raise SystemExit("--h0-gate goes with --kind mace and --h0")
    if args.kind in ("h0", "h0gnn", "mace") and args.h0_chunk <= 0:
        raise SystemExit("--h0-chunk must be positive")
    try:
        weights = {k.strip(): float(v) for k, v in (p.split("=") for p in args.weights.split(","))}
    except ValueError:
        weights = {}
    if set(weights) != {"E", "F"}:
        raise SystemExit(f"--weights: E=<per (eV / atom)^2>,F=<per (eV / A)^2>, not {args.weights!r}")
    whole = (args.smooth or "").strip().lower() == "none"
    try:
        smooth = None if whole or args.smooth is None else float(args.smooth)
    except ValueError:
        smooth = math.nan
    if smooth is not None and not 0 < smooth < math.inf:
        raise SystemExit(f"--smooth: a width in A or 'none', not {args.smooth!r}")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = getattr(torch, args.dtype)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    t0 = time.time()
    lock, lck = load_lock(args.lock, dev)
    lock_sha = lock.file_sha256
    data = dd.load(args.root, ("train", "validation"), args.mirror)
    if args.materials:
        keep = set(args.materials.split(","))
        data = [s for s in data if s["material"] in keep]
        if {s["material"] for s in data} != keep:
            raise SystemExit(f"materials not found: {sorted(keep - {s['material'] for s in data})}")
    if args.levels:
        lv, names = set(args.levels.split(",")), lambda s: {s["theory"], theory.known_as(s["theory"], lock.config)}  # noqa: E731
        there = set().union(*(names(s) for s in data))
        if lv - there:
            raise SystemExit(f"--levels: {sorted(lv - there)} not among the frames' {sorted(there)}")
        data = [s for s in data if lv & names(s)]
    theory.set_levels(data, lock.config)              # the head's levels are its lock's
    for s in data:
        same_temperature(s, lock)
        dispersion.of_sample(s)                       # (refuses settings it cannot take off, before the long solves)
    if args.aimd:
        dispersion.of_sample(dd.load_sample(args.root, args.aimd_boundary, args.mirror))
    for line in theory.notes(data):
        print(f"note: {line}", flush=True)
    stays = sorted({s["theory"] for s in data if theory.DISPERSED.search(s["theory"]) and dispersion.of_sample(s) is None})
    if stays:
        print(f"note: the dispersion of {stays} stays in the labels: the head learns it as far as it reaches, and the MD adds "
              f"none (taken off: D3 with Becke-Johnson damping and its four parameters written out)", flush=True)
    held = {k for k in args.holdout.split(",") if k}
    if held - {s["id"] for s in data if s["split"] == "train"}:
        raise SystemExit(f"--holdout: not training-side samples in use: "
                         f"{sorted(held - {s['id'] for s in data if s['split'] == 'train'})}")
    geo = lambda s: tuple(np.asarray(s[k]).tobytes() for k in ("x", "c", "Z"))  # noqa: E731
    kept = {geo(s): s["id"] for s in data if s["split"] == "train" and s["id"] not in held}
    twins = {s["id"]: kept[geo(s)] for s in data if s["id"] in held and geo(s) in kept}
    if twins:
        raise SystemExit(f"--holdout: geometries that also occur among the training frames: {twins}")
    pair_rc, trunk = args.rc, None
    on_h0 = args.kind in ShortRange.H0_KINDS or (args.kind == "mace" and args.h0 is not None)
    gnn = on_h0 and args.kind != "h0"                 # the h0gnn map, z with carrier blocks, live edges
    if args.h0 and not on_h0:
        raise SystemExit(f"--h0 with --kind {args.kind}, which reads no H0 trunk")
    if on_h0 and args.kind == "mace" and args.h0_lmax > args.mace_lmax:
        raise SystemExit("--h0-lmax above --mace-lmax: the hidden features have no such degree")
    seen = dict(lock=sorted(held & set(lck["train"])) if lck.get("train") is not None else "unknown", h0=None)
    if on_h0 and args.h0:
        ids = h0_training_ids(args.h0)
        seen["h0"] = "unknown" if ids is None else sorted(held & set(ids))
    if held:
        print(f"held out here, but used to train the frozen parts: {json.dumps(seen)}", flush=True)
    if on_h0:
        if not args.h0:
            raise SystemExit(f"--kind {args.kind} needs --h0 (an H0 checkpoint)")
        trunk = h0t.H0Trunk.from_h0_checkpoint(args.h0, dict(h0t.SPEC, package=args.h0_package), dev)
        if args.kind == "h0":                         # the trunk's environment cutoff
            args.rc = trunk.rc
        top = max((l for l, p, _ in trunk.layout if p == (-1) ** l), default=0)
        if args.kind in ("h0gnn", "mace") and args.h0_lmax > top:
            raise SystemExit(f"--h0-lmax {args.h0_lmax}: the features of this H0 trunk end at l = {top}")
        pair_rc = max(args.rc, trunk.rc)              # h0gnn: one list for the trunk and the interaction
    if smooth is None and not whole:
        smooth = .5 * args.rc
    print("taken off the labels, added back by the MD: " + ("the lock's whole energy" if whole else "what extra electrons change in the "
          f"lock's energy, and the long-range energy of its neutral charges and dipoles, Gaussians of {smooth:g} A"), flush=True)
    TR = [frame_tensors(s, lock, dev, args.states, args.lock_tol, pair_rc, smooth) for s in data
          if s["split"] == "train" and s["id"] not in held]
    HO = [frame_tensors(s, lock, dev, args.states, args.lock_tol, pair_rc, smooth) for s in data if s["id"] in held]
    VA = [frame_tensors(s, lock, dev, args.states, args.lock_tol, pair_rc, smooth) for s in data if s["split"] == "validation"]
    disp = [{} for _ in range(lock.levels)]           # per level the dispersions taken off the labels: {settings: frames}
    for T in TR:
        k_ = dispersion.text(T["dispersion"])
        disp[T["level"]][k_] = disp[T["level"]].get(k_, 0) + 1
    print(f"dispersion taken off the training labels, per level (settings: frames), added back by the MD: {json.dumps(disp)}", flush=True)
    e_ref = reference_energies(TR, lock.levels)
    avg_nb = float(np.mean([len(plane_graph(T["x"], T["c"], args.rc, lock.neighbor_backend)[0]) / T["N"] for T in TR]))
    h0cfg = None
    if on_h0:
        hp_check = None
        if args.h0_hp == "yes":                       # O3-HP against the reference on the first training frame
            hp_check = hp_startup_check(trunk, TR[0], lock.neighbor_backend)
            print(f"H0 O3-HP: {json.dumps(hp_check)}", flush=True)
            if not (hp_check["finite"] and hp_check["features_rel"] <= 1e-4 and hp_check["pullback_rel"] <= 1e-4):
                raise SystemExit(f"O3-HP trunk differs from the reference path: {hp_check}")
        h0cfg = dict(trunk.config(), rank=args.h0_rank)
        cache = Path(args.h0_cache) if args.h0_cache else None
        if gnn:                                       # the fixed map first: the head's widths are its ranks
            bm, map_key, map_hit, identity = h0gnn_map_cached(trunk, lock.neighbor_backend, TR, args.h0_rank,
                                                              args.h0_width, args.h0_lmax, args.h0_whiten,
                                                              cache, hp_check)
            if args.kind == "mace":                   # of it, the blocks of natural parity; other z, other keys
                bm = natural_map(bm, trunk.layout, args.h0_lmax)
                identity += "|mace " + hashlib.sha256(feature_code().encode()).hexdigest()
            h0cfg.update(h0gnn_config(bm, args.h0_lmax))
            if args.h0_gate == "yes":
                h0cfg["gate"] = True
            if bm["rank"] < args.h0_rank or min(bm["widths"]) < args.h0_width:
                print(f"note: h0gnn map cut to the features' numerical rank: scalars {bm['rank']} of "
                      f"{args.h0_rank}, block widths {bm['widths']} of {args.h0_width} (numerical ranks: scalars "
                      f"{bm['numerical_rank']}, blocks {bm['block_numerical_ranks']})", flush=True)
    cfg = dict(kind=args.kind, F=args.F, nb=args.nb, rc=args.rc, channels=args.channels, layers=args.layers,
               avg_neighbors=avg_nb, levels=lock.levels, e_ref=e_ref, neighbor_backend=lock.neighbor_backend, h0=h0cfg)
    if lock.config.get("level_names"):
        cfg["level_names"] = lock.config["level_names"]
    if args.kind == "mace":
        cfg["mace"] = dict(atomic_numbers=sorted({int(z) for T in TR for z in T["Z"].tolist()}), lmax=args.mace_lmax,
                           edge_lmax=args.mace_edge_lmax, correlation=args.mace_correlation, dtype=args.dtype)
    torch.manual_seed(args.seed)                      # the same start for the same seed, with or without a trunk
    model = make_short(cfg).to(dev, dtype)
    for T in TR:
        model.mark_trained(T["Z"], T["level"])
    trunk_saved, h0_meta = None, None
    if gnn:
        model.attach_trunk(trunk)
        base = tuple(bm[k_].to(dtype) for k_ in ("mean", "scale", "proj", "cproj"))
        model.set_feature_map(*base)
        trunk_saved = model.trunk_state()
        ev = bm["ev"]
        h0_meta = dict(trunk=trunk.config(), kind=args.kind, hp=hp_check, rank=int(bm["rank"]),
                       widths=list(bm["widths"]), rank_requested=args.h0_rank, width_requested=args.h0_width,
                       lmax=args.h0_lmax, whiten=args.h0_whiten, map_key=map_key, map_cache_hit=map_hit,
                       training_atoms=bm["atoms"], below_scale_floor=bm["below_floor"],
                       numerical_rank=int(bm["numerical_rank"]),
                       block_numerical_ranks=[int(r) for r in bm["block_numerical_ranks"]],
                       floor_margins=floor_margins(bm, rounding_floor(trunk.dtype)),
                       scalar_variance_captured=float(ev[:int(bm["rank"])].sum() / ev.sum()),
                       block_variance_captured=[float(e[:w].sum() / e.sum().clamp_min(1e-300))
                                                for e, w in zip(bm["ev_blocks"], bm["widths"])],
                       z_width=int(model.proj.shape[1] + sum(w * (2 * l + 1) for (l, _, _), w in
                                                             zip(model.h0_blocks, model.h0_widths))))
        print(f"H0 trunk {trunk.source.get('path')}: {json.dumps(h0_meta)}", flush=True)
    elif trunk is not None:
        model.attach_trunk(trunk)
        if not 0 < args.h0_rank <= args.h0_base_rank:
            raise SystemExit("--h0-rank: between 1 and --h0-base-rank")
        identity = h0_trunk_identity(trunk)
        h = hashlib.sha256(f"{H0_MAP_VERSION} {args.h0_base_rank} {identity}".encode())
        for T in TR:
            _hash(h, T["x"], T["c"], T["Z"])
        map_key = h.hexdigest()
        map_path = cache / f"map_{map_key[:20]}.pt" if cache is not None else None
        map_hit = map_path is not None and map_path.exists()
        if map_hit:                                   # the same map as other runs: their cached z and dz/dx apply
            bm = torch.load(map_path, map_location="cpu", weights_only=True)
            if bm["key"] != map_key:
                raise SystemExit(f"{map_path}: another trunk, rank or training set under this name")
        else:
            bm = dict(h0_base_map(trunk, model.neighbor_backend, TR, args.h0_base_rank), key=map_key, hp=hp_check)
            if map_path is not None:
                cache.mkdir(parents=True, exist_ok=True)
                save_atomic(bm, map_path)
        K, ev = args.h0_rank, bm["ev"]
        tk = h0_columns(ev, K, args.h0_whiten)       # the head's columns: the base's leading K, scaled
        base = tuple(u.to(dtype) for u in (bm["mean"], bm["scale"], bm["proj"]))
        model.set_feature_map(bm["mean"].to(dtype), bm["scale"].to(dtype), (bm["proj"][:, :K] * tk).to(dtype))
        trunk_saved = model.trunk_state()
        h0_meta = dict(trunk=trunk.config(), hp=hp_check, rank=K, base_rank=args.h0_base_rank, whiten=args.h0_whiten,
                       map_key=map_key, map_cache_hit=map_hit, training_atoms=bm["atoms"],
                       below_scale_floor=bm["below_floor"], numerical_rank=int(bm["numerical_rank"]),
                       variance_captured=float(ev[:K].sum() / ev.sum()),
                       eigenvalue_ratio_last_first=float(ev[K - 1] / ev[0]))
        print(f"H0 trunk {trunk.source.get('path')}: {json.dumps(h0_meta)}", flush=True)
    mace_meta = None
    if args.kind == "mace":
        model.prepare(training=True)                  # (plan_check below, on a frame with its cached z)
        mace_meta = dict(library_sha256=library_sha256(), parameters=sum(q.numel() for q in model.parameters()
                                                                         if q.requires_grad))
    params = [q for q in model.parameters() if q.requires_grad]
    if args.wd > 0:                                   # decay on the linear maps' weights only (not on biases,
        lin = {id(mod.weight) for mod in model.modules() if isinstance(mod, torch.nn.Linear)}  # embeddings, eps)
        opt = torch.optim.AdamW([dict(params=[q for q in params if id(q) in lin], weight_decay=args.wd),
                                 dict(params=[q for q in params if id(q) not in lin], weight_decay=0.)], lr=args.lr)
    else:
        opt = torch.optim.Adam(params, lr=args.lr)
    spe = math.ceil(len(TR) / args.batch)
    total = args.epochs * spe

    def lr_at(step):
        w = args.warmup * spe
        if step < w:
            return args.lr * (step + 1) / w
        f = (step - w) / max(1, total - w)
        return args.lr_min + .5 * (args.lr - args.lr_min) * (1 + math.cos(math.pi * f))
    aimd = None
    if args.aimd:
        sample = dd.load_sample(args.root, args.aimd_boundary, args.mirror)
        theory.set_levels([sample], lock.config)
        same_temperature(sample, lock)
        aimd = aimd_frames(args.aimd, bd.Boundary.from_dict(sample["boundary"]), sample["level"], dev, lock,
                           args.lock_tol, dispersion.of_sample(sample), smooth)
        if not aimd or any(float((T["c"] - torch.as_tensor(sample["c"], device=dev)).abs().max()) > 1e-6 for T in aimd):
            raise SystemExit("--aimd: no frames, or a cell other than that of --aimd-boundary")
    for T in VA + HO + (aimd or []):                  # every evaluated frame needs a trained (level, element)
        missing = sorted({int(z) for z in T["Z"].tolist()} - {int(z) for z in e_ref[T["level"]]})
        if missing:
            raise SystemExit(f"validation or trajectory frames at level {theory.names_of(lock.config)[T['level']]} "
                             f"have elements {missing} without training frames at that level")
    if trunk is not None:                             # the frames' z and dz/dx (the trunk and its map are fixed)
        th, worst, chunk, hits = time.time(), 0., args.h0_chunk, 0
        tz = None if gnn else tk.to(torch.float32)
        for T in TR + VA + HO + (aimd or []):
            z, J, rel, hit, chunk = h0_cached_jacobian(model, T, identity, base, cache, chunk, hp_check,
                                                       None if gnn else base)
            hits += hit
            if gnn:                                   # the head's own map: z and dz/dx as they are
                T["h0z"], T["h0J"] = z.to(dev).contiguous(), J.cpu().contiguous()
            else:
                T["h0z"] = (z[:, :K].to(dev) * tz.to(dev)).contiguous()   # the head's columns of the base's
                T["h0J"] = (J[..., :K].cpu() * tz).contiguous()         # (elementwise: same on either device)
            del z, J
            worst = _worst(worst, rel)
        if not worst <= 1e-4:
            raise SystemExit(f"H0 Jacobians: pullback check {worst:.2e}")
        if dev.type == "cuda":                        # dz/dx kept off the GPU during the Jacobians' peak; then
            torch.cuda.empty_cache()                  # on it (or pinned in host memory, one frame moved at a time)
            for T in TR + VA + HO + (aimd or []):
                T["h0J"] = T["h0J"].pin_memory() if args.h0_jac_host else T["h0J"].to(dev)
        if h0cfg.get("gate"):
            model.fit_gate([(T["h0z"], T["x"], T["c"], T.get("pairs")) for T in TR])
            h0_meta["gate"] = dict(mean_coordination=float(model.gate_mean), bound=model.bound2.sqrt().tolist())
            print(f"weight and bound of the H0 features: {json.dumps(h0_meta['gate'])}", flush=True)
        # cached against live (autograd through the trunk), with the zero weights drawn at random
        gen = torch.Generator(device=dev).manual_seed(77)
        zero = model.zero_weights()
        saved = [t.detach().clone() for t in zero]
        with torch.no_grad():
            for t in zero:
                t.normal_(0., .3, generator=gen)
        # the first training frame and that of the largest DFT forces among the others. Errors of either against the
        # larger size (the head's) of the two: in an ideal crystal symmetry cancels most of the forces, not their rounding
        off, size = dict(E=[], F=[], X=[]), dict(E=[], F=[], X=[])
        for T in TR[:1] + sorted(TR[1:], key=lambda T: -float(T["F"].square().mean()))[:1]:
            Ec, Fc = predict(model, T, False)
            El_, Fl_ = predict(model, {k_: v_ for k_, v_ in T.items() if k_ not in ("h0z", "h0J")}, False)
            off["F"].append(float(_rms(Fc - Fl_)))
            size["F"].append(float(_rms(Fl_)))
            if gnn:                                   # the explicit term alone (a small part of F): the live
                zq = T["h0z"].clone().requires_grad_()   # force less the cached implicit term, against -dE/dx|z
                xq = T["x"].clone().requires_grad_()
                e = model.energies_from_zx(zq, xq, T["c"], T["Z"], T["level"], pairs=T.get("pairs"),
                                           verify_pairs=False)
                gz, gx = torch.autograd.grad(e.sum(), (zq, xq))
                Jq = T["h0J"].to(gz.device)
                imp = -(Jq.flatten(1) @ gz.flatten().to(Jq.dtype)).view(-1, 3).to(gx.dtype)
                off["X"].append(float(_rms(Fl_ - imp + gx)))
                size["X"].append(float(_rms(gx)))
                del Jq, zq, xq, gz, gx, imp            # (a GPU copy of J with --h0-jac-host)
            else:
                e = model.energies_from_z(T["h0z"], T["Z"], T["level"])
            e = e.detach() - model._with_ref(torch.zeros_like(e), e.dtype, T["Z"], T["level"]).detach()
            off["E"].append(abs(float(Ec - El_)) / T["N"])
            size["E"].append(float(e.abs().mean()))    # the head's own energy per atom, without the references
        with torch.no_grad():
            for t, u in zip(zero, saved):
                t.copy_(u)
        del Ec, Fc, El_, Fl_, e
        dE_ = float(np.max(off["E"]) / max(np.max(size["E"]), 1.))     # (np.max keeps NaN, and max its first argument)
        dF_ = float(np.max(off["F"]) / np.max(size["F"]))
        dX_ = float(np.max(off["X"]) / max(np.max(size["X"]), 1e-300)) if gnn else 0.
        h0_meta.update(jacobian_pullback_rel_max=worst, cached_vs_live_E_rel=dE_, cached_vs_live_F_rel=dF_,
                       cached_vs_live_explicit_rel=dX_ if gnn else None, cached_vs_live=dict(error=off, size=size),
                       jacobian_s=time.time() - th,
                       chunk=chunk, cache_hits=hits, frames=len(TR + VA + HO + (aimd or [])))
        if dev.type == "cuda":                        # the checks' graphs: not held through the training
            torch.cuda.empty_cache()
            h0_meta.update(gpu_reserved_GB=torch.cuda.memory_reserved(dev) / 2 ** 30, jac_host=args.h0_jac_host)
        print(f"H0 Jacobians: {json.dumps({k_: v_ for k_, v_ in h0_meta.items() if k_ != 'trunk'})}", flush=True)
        # dE: of 1 eV / atom, or of the head's own energy per atom where that is larger. dF: float32 rounding stays
        # well below the limit; a wrong J, map or column order errs by about the frame's own force. dX, the same force
        # error of the explicit term: that is small for kind h0gnn, so rounding shows amplified; without
        # the term, or with its sign wrong, dX is 1 or 2
        if not (dE_ <= 1e-5 and dF_ <= 1e-4 and dX_ <= .5):
            raise SystemExit(f"H0: cached and live energies ({dE_:.2e}), forces ({dF_:.2e}) or the "
                             f"explicit position term ({dX_:.2e}) differ")
    if args.kind == "mace":
        mace_meta.update(plan_check(model, TR[0], weights))
        print(f"MACE: {json.dumps(mace_meta)}", flush=True)
        if not (mace_meta["E_eV_atom"] <= 1e-5 and mace_meta["F_rel"] <= 1e-4 and mace_meta["loss_gradient_rel"] <= 1e-3):
            raise SystemExit("the library's generated kernels differ from its reference path")
    meta = dict(args=vars(args), model=model.config, weights=weights, device=str(dev),
                lock=str(Path(args.lock).resolve()), lock_sha256=lock_sha, train=[T["id"] for T in TR],
                validation=[T["id"] for T in VA], heldout=[T["id"] for T in HO], heldout_seen_by=seen, mace=mace_meta,
                load_s=time.time() - t0, torch=torch.__version__,
                lock_residual_max=max(T["lock"]["residual"] for T in TR + VA + HO), h0=h0_meta, dispersion=disp,
                smooth_A=smooth)
    (out / "config.json").write_text(json.dumps(meta, indent=1))
    print(f"train {len(TR)} validation {len(VA)} held out {len(HO)} e_ref {e_ref} avg_neighbors {avg_nb:.2f} "
          f"aimd {len(aimd) if aimd else 0} load {time.time() - t0:.1f} s", flush=True)
    probes = h0_reference.prepare(model, TR) if trunk is not None else None
    log = (out / "log.jsonl").open("a")
    rng = np.random.default_rng(args.seed)
    best, step = math.inf, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        te = time.time()
        sums = np.zeros(3)
        order = rng.permutation(len(TR))
        for b0 in range(0, len(order), args.batch):
            idx = order[b0:b0 + args.batch]
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            opt.zero_grad(set_to_none=False)
            if args.kind == "mace":                   # one graph for the batch
                Ts = [TR[i] for i in idx]
                es = [errors(E, F, T) for T, (E, F) in zip(Ts, predict_batch(model, Ts))]
                (sum(loss_of(e, weights) for e in es) / len(idx)).backward()
                sums += [len(es), sum(float(e["E"]) for e in es), sum(float(e["F"]) for e in es)]
            else:
                for i in idx:
                    T = TR[i]
                    E, F = predict(model, T, True)
                    e = errors(E, F, T)
                    (loss_of(e, weights) / len(idx)).backward()
                    sums += [1, float(e["E"]), float(e["F"])]
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step()
            step += 1
        rec = dict(epoch=epoch, lr=lr_at(step - 1), seconds=time.time() - te, grad_norm=float(gn),
                   train_rmse=dict(E_meV_atom=1e3 * math.sqrt(sums[1] / sums[0]), F_meVA=1e3 * math.sqrt(sums[2] / sums[0])))
        state = None
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            model.eval()
            rec["validation"] = evaluate(model, VA, weights) if VA else None
            rec["train_eval"] = evaluate(model, TR, weights)
            if HO:                                    # reported only
                rec["heldout"] = evaluate(model, HO, weights)
            groups = [v["loss"] for k_, v in (rec["validation"] or rec["train_eval"]).items() if k_ != "all"]
            if aimd:
                rec["aimd"] = evaluate_aimd(model, aimd, weights)
                groups.append(rec["aimd"]["loss"])
            sel = float(np.mean(groups))
            rec["selection_loss"] = sel
            improved = epoch > .9 * args.epochs and sel < best
            best = sel if improved else best
            state = dict(model=model.state_dict(), config=model.config, dtype=args.dtype, epoch=epoch, step=step,
                         best=best, args=vars(args), metrics=rec, weights=weights,
                         lock=str(Path(args.lock).resolve()), lock_sha256=lock_sha,
                         train=[T["id"] for T in TR], validation=[T["id"] for T in VA],
                         heldout=[T["id"] for T in HO], mace=mace_meta, dispersion=disp, smooth_A=smooth,
                         trunk=None if trunk is None else dict(trunk_saved, reference=h0_reference.record(model, probes)))
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)
        if state is not None:
            if improved:
                save_atomic(state, out / "best.pt")
            save_atomic(state, out / "last.pt")
    model.eval()
    (out / "frames.json").write_text(json.dumps(dict(heldout=frame_errors(model, HO), validation=frame_errors(model, VA)),
                                                indent=1))


if __name__ == "__main__":
    main()
