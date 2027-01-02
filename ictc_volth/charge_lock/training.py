"""Train the element-agnostic charge lock (lock.ChargeLock) on DFT-native labels of films in several charge states.

Labels per sample (dft_labels), states q_s extra electrons, rising: the neutral one, at least one below and one above it
(-0.15, 0, +0.15 is the usual set), as many as there are, in every sample its own. The responses per electron are taken
between a state q_- below and a state q_+ above, for every pair of the states from the neutral one outwards (dft_labels.sides:
three states are one pair), and are free of the DFT's quadratic response only for q_- = -q_+. The short-range energy does not
depend on the charge and cancels in every label (a is not trained):
  mu     m + k q_s                                              vs mu_s = E_F - V_g (all states)
  dF     -(q_s grad m + q_s^2 / 2 grad k)                       vs F_s - F_0 (all charged states), eV / A
  plane  per-electron planar potential of y1 (sheets, dipole correction included), Gaussian-smoothed
                                                                vs (plane_+ - plane_-) / (q_+ - q_-), smoothed alike
  cube   per-electron potential of y1 at the in-plane G (0 < |G| <= 0.6 / bohr)
                                                                vs (cube_+ - cube_-) / (q_+ - q_-)
  vac    neutral planar potential in vacuum relative to the gate reference, barrier added
                                                                vs plane_0 - V_g
Loss: the sum of these mean squares (each over its own entries, in eV^2 and (eV / A)^2) times --loss-weights,
relative to the potentials' as the short-range heads' E=1,F=100. The logged errors are in meV and meV / A.
Not fitted: the DFT total energies. Their curvature can differ from the mu slope where a film fills bands between
the states, which a quadratic E*(n) cannot follow; the cubic part of the DFT mu(n) is a
floor of the mu residual. Validation is reported per (material, level); model selection uses the mean
over those groups, so that each counts equally.
Columns carry implicit derivatives (lock.LockFrame.solve(implicit=True)), so losses on y1, y0 and on the
force differences have exact parameter gradients. Precision (lock.py): geometry, labels, energies,
predictions and losses in float64; the network in --dtype (float32 by default); the electrostatics and
the solver's operator in --es-dtype (float64 by default); TF32 off; no CUDA graphs.
Solves: to a relative residual --cg-tol (1e-6 by default, the usual tolerance of charge-equilibration
solvers, e.g. LAMMPS fix qeq),
each started from the last solution of the same frame and solve kept by this process
(--no-warm-start: from zero); the target stays relative to the right-hand side, so the start changes the
work, not the accuracy (in training, where a frame comes back only after many steps, it saves little; in
MD, between neighbouring steps, more). The first backward solves of the force differences, whose
right-hand sides are the columns' own residuals, run to 1e-2 (lock.LockFrame.stationary_grad): fewer
operator applications at unchanged predictions and gradients.

Lock of kind 'h0gnn' (--h0 <H0 checkpoint>, lock.py; without --h0 the kind is 'mpnn', which reads no H0): the
response parameters from the frozen H0 trunk's carriers. Their fixed map (short_training.h0gnn_map,
--h0-rank/--h0-width/--h0-lmax/--h0-whiten) and every frame's z and dz/dx are computed once (into --h0-cache,
shared with a short-range head of kind h0gnn on the same trunk and frames); a step's derivatives in x are those
at fixed z plus (dz/dx)^T times those in z (grads_xz): no pass through the trunk per step. Several processes
share the computation of the cache, then each holds every frame's z and dz/dx (see the size of the cache). Checked before training: the Jacobians' pullback, and cached against live mu and force
differences for two frames (--cg-tol 1e-10 there).

Filling mode (--filling, filling.py): atoms with two bands, for films with a gap. On top of the labels above (their
response is (state_+ - state_-) / (q_+ - q_-) here too), dft_labels.filling_labels: mean, the total energies
[E(q) - E(0)] / q; plane_d and cube_d, half the difference between the potentials' responses to adding and to removing
electrons; with --bands low, the neutral film's bands filled at --low-smear; with --atoms where, the atoms' shares of
that filling (a relative squared error). A frame without its file lacks that term. The bands are labels only. Weights:
FILL_WEIGHTS on top of WEIGHTS. The electronic temperature of a level is that of its labels' INPUT, one per level.
  Start: --start <checkpoint of a quadratic lock> (its config and weights, the frames' levels must be its own; the bands'
heads new, 0: the quadratic lock at step 0, its bond term kept), or from scratch: the gap then starts at the median band gap
of the training frames with --bands (--gap-start; 0 for metals: from a metallic start a film with a gap learns its static
dipoles as electrons moved between its atoms), and there is no bond term kappa (--bond-term). The edges' average over
neighbours (--fill-reach) comes in over the first --fill-ramp updates; best.pt is chosen only among epochs that have it
whole. --start without --filling trains the quadratic lock on, the baseline of the same settings. Either way the elements
accepted afterwards are those of this run's frames.
  Step (predict_filling, backward_filling): the frame's charge states solved together, from the frame's last ones; losses
from their converged levels and dipoles, one linear solve for the implicit part whatever their number, one backward to
the parameters. --cg-tol is then the solver's, in eV^(1/2) (filling.FillFrame.solve; an energy error of about its
square), and the relative one of the implicit part's solve; the log has the largest residual (eV^(1/2)) and level error
(eV) of the states accepted, which the rounding of --es-dtype float32 can leave above it. --stationary-tol has no meaning.

Single process:   python -m ictc_volth.charge_lock.training --root <data> --out <run dir>
Several processes: torchrun --standalone --nproc_per_node=<p> -m -- ictc_volth.charge_lock.training ...  (without the '--'
torchrun takes --start for one of its own options)
                  (the frames of each batch split over the processes, gradients summed: the same batches and
                  the same optimisation as one process, up to summation order. Processes beyond the visible
                  GPUs share them (gloo; NCCL with one GPU each): the small frames leave a GPU mostly idle,
                  so 3-4 processes on one GPU run several frames at once)
Chunks:           ... --stop-after <n epochs>, then the same command with --resume <run dir>/last.pt as often
                  as needed (model, optimiser, step, shuffling state; other data or schedule arguments are
                  refused). Every chunk ends with an evaluation, so best.pt can differ from an unbroken run's.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from . import boundary as bd
from . import dft_labels as dd
from . import h0_reference
from . import h0_trunk as h0t
from . import theory
from .slab_electrostatics import DEFAULT_NEIGHBOR_BACKEND, NEIGHBOR_BACKENDS, HA, build_pairs
from .filling import film_atoms, film_level
from .lock import ChargeLock

# Loss weights, per eV^2 and (eV / A)^2: about the inverse square of each label's own variation over the
# training set, relative to the potentials'. cube's is large because its errors are small numbers, not because
# it matters more.
WEIGHTS = dict(mu=1., dF=100., plane=1., cube=625., vac=1.)
# An earlier form of the loss was 400 times larger (as_weights_only converts its checkpoints); clip and Adam's eps follow.
OLD_LOSS = 400.
ADAM_EPS = 1e-8 / OLD_LOSS
# The filling mode's defaults: the weights that replace or add to
# WEIGHTS (per eV^2; plane_d and cube_d follow plane and cube unless named; where: of a relative squared error), the options
# (gap_start, bond_term: by the kind of run, main).
FILL_WEIGHTS = dict(dF=300., mean=1., plane_d=1., cube_d=625., low=.1, where=1e-3)
FILL_TERMS = ("mean", "plane_d", "cube_d", "low", "where")
FILL_OPTIONS = dict(fill_reach=10., fill_ramp=200, lr_bands=3e-3, low_smear=.025, bands=None, atoms=None, gap_start=None,
                    bond_term=None)


# ---- per-frame tensors and predictions ---------------------------------------------------------------
def tensors(s, dev):
    """Geometry and labels of a sample, float64 (whatever the network's dtype)."""
    t = lambda a, dt=torch.float64: torch.as_tensor(np.asarray(a), dtype=dt, device=dev)
    b = bd.Boundary.from_dict(s["boundary"])
    cz = float(s["c"][2, 2])
    q, zero, pairs = np.asarray(s["q"], float), dd.neutral(s["q"]), dd.sides(s["q"])
    charged = [i for i in range(len(q)) if i != zero]
    g = bd.gate_reference(s["plane"][zero], cz, b)
    npl = np.asarray(s["plane"]).shape[-1]
    vac = dd.vacuum_mask(s["x"], cz, b, npl)
    kidx = np.asarray(s["k"])
    inplane = (kidx[:, 0] != 0) | (kidx[:, 1] != 0)
    if not inplane.any():
        raise ValueError(f"{s['id']}: k has no reciprocal vector with a part in the plane; a small cell needs a larger limit of |G|")
    return dict(
        id=s["id"], material=s["material"], level=s["level"], theory=s.get("known_as", s["theory"]), bnd=b, cz=cz,
        x=t(s["x"]), c=t(s["c"]), Z=t(s["Z"], torch.long), q=t(s["q"]), mu=t(s["mu"]),
        zero=zero, charged=charged, pairs_q=pairs,    # of the states: the neutral one, the others, these in pairs
        dF=t(np.stack([s["F"][i] - s["F"][zero] for i in charged])),
        z=t(dd.plane_z(cz, npl)), plane1=t(dd.slopes(np.asarray(s["plane"]), q, pairs)),
        kidx=t(kidx[inplane]), cube1=t(dd.slopes(np.asarray(s["cube"]), q, pairs)[:, inplane], torch.complex128),
        vac=t(np.flatnonzero(vac), torch.long), vac0=t((s["plane"][zero] - g)[vac]),
        bar=t(dd.barrier_values(cz, b, npl)[vac]), zg=t([b.sheets[0].z_A]))


def filling_tensors(s, d, dev):
    """What a sample's further labels d (dft_labels.filling_labels) add to its tensors."""
    d = dict(d, cube_d=d["cube_d"][:, np.asarray(s["k"])[:, :2].any(1)])       # (in-plane G, as cube1)
    t = lambda k, v: torch.as_tensor(v, dtype=torch.complex128 if k == "cube_d" else torch.float64, device=dev)  # noqa: E731
    return {k: v if k in ("low_T", "where_T") else t(k, v) for k, v in d.items()}


def esp_coeffs(slab, Y1, kidx):
    """Fourier coefficients (eV, V(r) = sum_G c_G exp(iG.r)) of the potential energy of an electron from
    the Gaussian charges and dipoles Y1 (..., 4, N) at integer G indices kidx (nG, 3) with G_xy != 0 (no
    boundary term there): (..., nG); summed over the atoms in the geometry dtype."""
    Y1 = Y1.to(slab.u.dtype)
    G = 2 * math.pi * kidx @ slab.inv.T                                   # bohr^-1
    g2 = G.square().sum(-1)
    ph = torch.exp(-2j * math.pi * (kidx @ slab.u.T)) * torch.exp(-.5 * g2[:, None] * slab.sigma[None] ** 2)
    src = Y1[..., :1, :] - 1j * (G @ Y1[..., 1:, :])                      # (..., nG, N)
    rho = (src * ph).sum(-1)
    return HA * 4 * math.pi / (slab.V * g2) * rho


def grads_xz(fr, out, x, z=None, J=None, **kw):
    """d out / dx of a quantity stationary in the columns (LockFrame.stationary_grad): with cached trunk inputs
    z (kind 'h0gnn'), the derivative at fixed z plus J^T (d out / dz), J = dz/dx (3N, N, D), on z's device."""
    if z is None:
        return fr.stationary_grad(out, x, **kw)[0]
    gx, gz = fr.stationary_grad(out, (x, z), **kw)
    return gx + (J.flatten(1) @ gz.flatten().to(J.dtype)).view(-1, 3).to(gx.dtype)


def predict(model, T, train, plane_width, tol=1e-12, es_dtype=torch.float64, warm=None, stationary_tol=1e-2):
    """warm: a dict kept per frame (and process) for warm starts of the solves; stationary_tol: of the
    first backward solve in the force differences (lock.ChargeLock.frame, LockFrame.stationary_grad). A frame
    with h0z, h0J (kind 'h0gnn', cached trunk inputs and their dz/dx) is predicted from them."""
    x = T["x"].clone().requires_grad_()
    z = T["h0z"].clone().requires_grad_() if "h0J" in T else None
    fr = model.frame(x, T["c"], T["Z"], T["bnd"], level=T["level"], tol=tol, es_dtype=es_dtype, warm=warm,
                     stationary_tol=stationary_tol, z=z)
    Y = fr.solve(implicit=train)
    _, m, k = fr.amk(Y)                               # m, k: stationary in the columns
    J = T["h0J"].to(x.device, non_blocking=True) if z is not None else None   # (in host memory with --h0-jac-host)
    gm = grads_xz(fr, m, x, z, J, create_graph=train, retain_graph=True)
    gk = grads_xz(fr, k, x, z, J, create_graph=train, retain_graph=train)
    return outputs(T, x, fr, Y, m, k, gm, gk, plane_width, train)


def outputs(T, x, fr, Y, m, k, gm, gk, plane_width, train):
    """The predicted labels of frame T from its solved frame fr: the columns Y (the neutral one, then the response per electron:
    one for all pairs of states, or one for each), m and k, and their gradients gm, gk in the positions x (predict; a caller that
    computes them otherwise, e.g. several frames through one trunk call, shares the rest)."""
    q = T["q"]
    out = dict(m=m, k=k, mu=m + k * q, frame=fr)      # fr.iterations grows during backward
    out["dF"] = torch.stack([-(q[s] * gm + .5 * q[s] ** 2 * gk) for s in T["charged"]])
    S = fr.slab
    Y1 = Y[1:]
    phi1 = S.planar_potential(Y1.reshape(len(Y1), -1), T["z"], extra=torch.ones(len(Y1), dtype=x.dtype, device=x.device))
    out["plane"] = dd.smooth_line(phi1, T["cz"], plane_width)
    out["plane_label"] = dd.smooth_line(T["plane1"], T["cz"], plane_width)
    out["cube"] = esp_coeffs(S, Y1.reshape(len(Y1), 4, -1), T["kidx"])
    zv = torch.cat([T["z"][T["vac"]], T["zg"]])
    phi0 = S.planar_potential(Y[0].reshape(1, -1), zv)[0]
    out["vac"] = phi0[:-1] - phi0[-1] + T["bar"]
    if not train:
        out = {k_: (v.detach() if torch.is_tensor(v) else v) for k_, v in out.items()}
    return out


def predict_filling(model, T, train, plane_width, tol=1e-6, es_dtype=torch.float64, warm=None, stationary_tol=None):
    """predict() for a lock that fills bands: the labels' counterparts at the labels' numbers of electrons, functions of the
    leaves of the converged states (out["state"], filling.State): backward_filling carries a loss on them to the parameters.
    m and k: mu(0) and the slope of mu between the outermost states. warm: keeps the frame's last states; stationary_tol: not used."""
    x = T["x"].clone().requires_grad_()
    z = T["h0z"].clone().requires_grad_() if "h0J" in T else None
    fr = model.frame(x, T["c"], T["Z"], T["bnd"], level=T["level"], es_dtype=es_dtype, z=z)
    f, q, zero = fr.filling, T["q"], T["zero"]
    st = f.solve(n=q, start=warm.get("start") if warm is not None else None, tol=tol)
    if warm is not None:
        warm["start"] = st.u.detach(), st.p.detach()
    dE = []                                           # E(q) - E(0), each with a graph of its two states only: the memory of the
    for s in T["charged"]:                            # forces' graphs grows with the number of states, not with its square
        a, b = f.lagrangian(*(v[[s, zero]] for v in (st.u, st.p, st.lam, st.n)))
        dE.append(a - b)
    J = T["h0J"].to(x.device, non_blocking=True) if z is not None else None
    dF = torch.stack([-grads_xz(fr, e, x, z, J, create_graph=train, retain_graph=True) for e in dE])
    Y, none = f.columns(st), torch.zeros_like(x)
    half = dd.halves(Y, q, T["pairs_q"], zero)        # (of no net charge)
    out = outputs(T, x, fr, torch.cat([Y[zero:zero + 1], dd.slopes(Y, q, T["pairs_q"])]), st.lam[zero],
                  (st.lam[-1] - st.lam[0]) / (q[-1] - q[0]), none, none, plane_width, True)
    line = fr.slab.planar_potential(half.reshape(len(half), -1), T["z"], extra=torch.zeros(len(half), dtype=x.dtype, device=x.device))
    out.update(state=st, mu=st.lam, dF=dF, mean=torch.stack(dE) / q[T["charged"]],
               plane_d=dd.smooth_line(line, T["cz"], plane_width),
               plane_d_label=dd.smooth_line(T["plane_d"], T["cz"], plane_width), cube_d=esp_coeffs(fr.slab, half, T["kidx"]))
    if "low" in T:
        out["low"] = film_level(f, st.u[zero], T["low_n"], T["low_T"])
    if "where" in T:
        out["where"] = torch.stack([film_atoms(f, st.u[zero], q[T["charged"]], t) for t in T["where_T"]])
    if not train:
        out = {k_: (v.detach() if torch.is_tensor(v) else v) for k_, v in out.items()}
    return out


def backward_filling(P, L, params, tol=1e-6):
    """Adds to the parameters the gradient of a loss L on the predictions P of predict_filling(train=True)."""
    st = P["state"]
    g = torch.autograd.grad(L, (st.u, st.p, st.lam), retain_graph=True)
    (L + P["frame"].filling.implicit(st, *g, tol=tol)).backward(inputs=params)


def errors(P, T):
    """Per-term mean squares in label units squared."""
    return dict(mu=(P["mu"] - T["mu"]).square().mean(),
                dF=(P["dF"] - T["dF"]).square().mean(),
                plane=(P["plane"] - P["plane_label"]).square().mean(),
                cube=(P["cube"] - T["cube1"]).abs().square().mean(),
                vac=(P["vac"] - T["vac0"]).square().mean() if len(T["vac"]) else P["mu"].new_zeros(()))


def errors_filling(P, T):
    """errors() and the filling mode's own terms, those the frame has labels for."""
    e = dict(errors(P, T), mean=(P["mean"] - T["mean"]).square().mean(),
             plane_d=(P["plane_d"] - P["plane_d_label"]).square().mean(),
             cube_d=(P["cube_d"] - T["cube_d"]).abs().square().mean())
    if "low" in T:
        e["low"] = (P["low"] - T["low"]).square().mean()
    if "where" in T:                                  # of the electrons, relative to the outermost state's on the same side: per
        q = T["q"][T["charged"]]                      # electron, what the lower temperature alone moves would fill small charges
        w = (q / torch.where(q < 0, q.min(), q.max())).square()[:, None]
        e["where"] = ((w * (P["where"] - T["where"]).square()).sum((1, 2)) / (w * T["where"].square()).sum((1, 2))).mean()
    return e


def loss_of(err, weights):
    return sum(weights[k] * err[k] for k in err)


def parse_weights(text, filling=False):
    """--loss-weights: 'dF=1000,cube=0'; the terms not named keep their default (filling: of FILL_WEIGHTS too)."""
    known = dict(WEIGHTS, **FILL_WEIGHTS) if filling else WEIGHTS
    try:
        w = {k.strip(): float(v) for k, v in (p.split("=") for p in text.split(",") if p.strip())}
    except ValueError:
        w = {"": 0.}
    if set(w) - set(known) or not all(0 <= v < math.inf for v in w.values()):
        raise SystemExit(f"--loss-weights: <term>=<weight >= 0>,... of {', '.join(known)}, not {text!r}"
                         + (" (the others with --filling)" if set(w) & set(FILL_TERMS) and not filling else ""))
    if filling:
        w = {**{k + "_d": w[k] for k in ("plane", "cube") if k in w}, **w}
    return dict(known, **w)


def scale_losses(rec, f):
    """A log record (nested dicts) with its losses and gradient norm times f."""
    if not isinstance(rec, dict):
        return rec
    return {k: v * f if k in ("loss", "grad_norm") else scale_losses(v, f) for k, v in rec.items()}


def rescale_loss(ck, f):
    """A training checkpoint with its loss times f: weights, clip, best, the losses it records and Adam's moments
    and eps with it, so that training goes on as it would have."""
    r = lambda v: float(f"{v * f:.12g}")
    new = dict(ck, weights={k: r(v) for k, v in ck["weights"].items()}, args=dict(ck["args"], clip=r(ck["args"]["clip"])))
    if "best" in ck:
        new["best"] = ck["best"] * f
    if "metrics" in ck:
        new["metrics"] = scale_losses(ck["metrics"], f)
    if "optimizer" in ck:
        o = ck["optimizer"]
        new["optimizer"] = dict(
            state={i: dict(s, exp_avg=s["exp_avg"] * f, exp_avg_sq=s["exp_avg_sq"] * f ** 2) for i, s in o["state"].items()},
            param_groups=[dict(g, eps=r(g["eps"])) for g in o["param_groups"]])
    return new


def as_weights_only(ck):
    """A training checkpoint in today's form of the loss, whichever it was written with (OLD_LOSS)."""
    if "scales" not in ck:
        return ck
    ck = dict(ck, weights={k: v / ck["scales"][k] ** 2 for k, v in ck["weights"].items()})
    del ck["scales"]
    return rescale_loss(ck, 1 / OLD_LOSS)


# ---- distributed helpers -----------------------------------------------------------------------------
def setup():
    """Rank, world size, device. Local ranks go round the visible GPUs; NCCL needs one GPU per process,
    so ranks that share a GPU (or have none) use gloo."""
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        local, local_world = int(os.environ["LOCAL_RANK"]), int(os.environ["LOCAL_WORLD_SIZE"])
        ngpu = torch.cuda.device_count()
        backend = "nccl" if 0 < local_world <= ngpu else "gloo"
        dist.init_process_group(backend, timeout=timedelta(hours=3))   # (ranks wait for the H0 cache)
        rank, world = dist.get_rank(), dist.get_world_size()
        if ngpu:
            dev = torch.device("cuda", local % ngpu)
            torch.cuda.set_device(dev)
        else:
            dev = torch.device("cpu")
        return rank, world, dev
    return 0, 1, torch.device("cuda" if torch.cuda.is_available() else "cpu")


def rank0_first(f, rank, world):
    """f() on rank 0, then (its files written) on the other ranks."""
    if world > 1 and rank > 0:
        dist.barrier()
    r = f()
    if world > 1 and rank == 0:
        dist.barrier()
    return r


def same_start(model, world):
    """Rank 0's parameters and buffers on every rank (what ran before may have moved the ranks' generators apart)."""
    if world > 1:
        for t in [*model.parameters(), *model.buffers()]:
            if t.is_floating_point():
                dist.broadcast(t.data, 0)


def allsum(t, world):
    if world > 1:
        dist.all_reduce(t)
    return t


def allsum_grads(params, world):
    """Sum the gradients (every parameter must have one) over the ranks in one flat reduction."""
    if world == 1:
        return
    flat = torch.cat([p.grad.reshape(-1) for p in params])
    dist.all_reduce(flat)
    o = 0
    for p in params:
        p.grad.copy_(flat[o:o + p.numel()].view_as(p.grad))
        o += p.numel()


# ---- evaluation --------------------------------------------------------------------------------------
def save_atomic(obj, path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


# arguments a resumed run must share with the run it continues (the model's come from its checkpoint)
RESUME_KEYS = ("batch", "lr", "lr_min", "warmup", "epochs", "clip", "plane_width", "seed",
               "max_frames", "materials", "F", "layers", "rc", "dtype", "es_dtype", "cg_tol", "stationary_tol")
# and of a run with --h0 (its H0 checkpoint itself: by sha256, lock.ChargeLock.attach_trunk)
H0_RESUME_KEYS = ("h0_package", "h0_rank", "h0_width", "h0_lmax", "h0_whiten", "channels", "sigma")
# and of a run with --filling (the frames that have the labels low and where: by their ids)
FILL_RESUME_KEYS = ("fill_reach", "fill_ramp", "lr_bands", "low_smear", "gap_start", "bond_term")


def _epoch_of(line):
    try:
        return json.loads(line)["epoch"]
    except (ValueError, KeyError, TypeError):           # a line cut short by a stop, or empty
        return None


def group_of(T):
    return f"{T['material']}/{T['theory']}"


def evaluate(model, frames, rank, world, plane_width, weights, es_dtype=torch.float64, tol=1e-12, warm=True):
    """Per (material, level): RMS errors, mean absolute errors of m and k, mean loss, reduced over ranks;
    'all': the mean of the group losses (macro, used for model selection) and the frame mean (micro). Filling mode:
    also its own terms, each over the frames that have it."""
    keys = ["n", "mu", "dF", "plane", "cube", "vac", "m_abs", "k_abs", "loss"]
    own = [(k, len(keys) + 2 * j) for j, k in enumerate(FILL_TERMS)] if model.filling else []      # (columns: number, sum)
    mats = sorted({group_of(T) for T in frames})
    acc = torch.zeros(len(mats), len(keys) + 2 * len(own), dtype=torch.float64, device=frames[0]["x"].device)
    req = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():                     # no graph through the parameters
        p.requires_grad_(False)
    try:
        for T in frames[rank::world]:
            _accumulate(acc[mats.index(group_of(T))], model, T, plane_width, weights, es_dtype, tol,
                        T["warm"] if warm else None)
    finally:
        for p, r_ in zip(model.parameters(), req):
            p.requires_grad_(r_)
    allsum(acc, world)
    res = {}
    for i, mat in enumerate(mats):
        n = float(acc[i, 0])
        r = acc[i] / n
        res[mat] = dict(n=int(n), mu_rmse_meV=1e3 * float(r[1].sqrt()), dF_rmse_meVA=1e3 * float(r[2].sqrt()),
                        plane_rmse_meV=1e3 * float(r[3].sqrt()), cube_rmse_meV=1e3 * float(r[4].sqrt()),
                        vac_rmse_meV=1e3 * float(r[5].sqrt()), m_mae_meV=1e3 * float(r[6]),
                        k_mae_eV=float(r[7]), loss=float(r[8]))
        res[mat].update(rms_filling({k: acc[i, c:c + 2] for k, c in own}))
    tot = acc.sum(0)
    res["all"] = dict(n=int(tot[0]), loss=float(np.mean([v["loss"] for v in res.values()])),
                      loss_per_frame=float(tot[8] / tot[0]))
    return res


def rms_filling(acc):
    """Logged errors of the filling mode's terms from {term: (number of frames, sum of their mean squares)}."""
    return {"where_rel" if k == "where" else f"{k}_rmse_meV": (1. if k == "where" else 1e3) * math.sqrt(float(v) / float(n))
            for k, (n, v) in acc.items() if float(n)}


def _accumulate(row, model, T, plane_width, weights, es_dtype, tol, warm):
    P = (predict_filling if model.filling else predict)(model, T, False, plane_width, tol=tol, es_dtype=es_dtype, warm=warm)
    e = (errors_filling if model.filling else errors)(P, T)
    row[0] += 1
    for j, k_ in enumerate(["mu", "dF", "plane", "cube", "vac"]):
        row[1 + j] += e[k_].detach()
    row[6] += (P["m"] - T["mu"][T["zero"]]).abs()
    row[7] += (P["k"] - (T["mu"][-1] - T["mu"][0]) / (T["q"][-1] - T["q"][0])).abs()
    row[8] += loss_of({k_: v.detach() for k_, v in e.items()}, weights)
    if model.filling:
        for j, k_ in enumerate(FILL_TERMS):
            if k_ in e:
                row[9 + 2 * j] += 1
                row[10 + 2 * j] += e[k_].detach()


def ramp(step, updates):
    """How much of the edges' average is in at an update (from 0): a smooth step from 0 to 1 over the first updates."""
    s = min(1., step / updates) if updates else 1.
    return s * s * (3 - 2 * s)


def load_start(model, start):
    """The weights of a trained quadratic lock (checkpoint start) into a new model of its config, with or without bands; the
    elements the model accepts stay this run's."""
    missing, extra = model.load_state_dict(dict(start["model"], trained=model.trained), strict=False)
    own = {k for k in model.state_dict() if k.split(".")[0] in ("gap", "asym", "edges", "mix")} if model.filling else set()
    if extra or set(missing) != own:
        raise SystemExit(f"--start: not the weights of this lock (missing {sorted(set(missing) - own)}, unknown {sorted(extra)})")


# ---- main --------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--mirror", default=None, help="local mirror of out-of-tree INPUTs (<mirror>/<ID>/INPUT)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-min", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--clip", type=float, default=.025, help="largest gradient norm, for the loss with the default "
                    "weights")
    ap.add_argument("--plane-width", type=float, default=1.0)
    ap.add_argument("--loss-weights", default="", help="<term>=<weight>,... per eV^2 and (eV / A)^2; default "
                    + ",".join(f"{k}={v:g}" for k, v in WEIGHTS.items()) + ", also of the terms not named")
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--max-frames", type=int, default=0, help="debugging subset of the training frames, "
                    "stratified over (material, level); at least one per group")
    ap.add_argument("--materials", default="", help="comma-separated materials to keep (diagnostic runs)")
    ap.add_argument("--resume", default=None, help="checkpoint (last.pt) to continue from")
    ap.add_argument("--stop-after", type=int, default=0, help="run at most this many epochs in this invocation, "
                    "then save and stop (chunks under a time limit); continue with the same arguments and "
                    "--resume <out>/last.pt")
    ap.add_argument("--dtype", default="float32", choices=("float32", "float64"),
                    help="of the network; geometry, energies and losses are float64")
    ap.add_argument("--es-dtype", default="float64", choices=("float32", "float64"),
                    help="of the electrostatics and the solver's operator")
    ap.add_argument("--cg-tol", type=float, default=1e-6, help="relative residual of the column solves; with --filling the "
                    "largest residual of the states in eV^(1/2), and the relative one of the implicit derivative's solve")
    ap.add_argument("--stationary-tol", type=float, default=1e-2, help="of the first backward solves of the "
                    "force differences (lock.LockFrame.stationary_grad); at most --cg-tol makes them as the others")
    ap.add_argument("--warm-start", default=True, action=argparse.BooleanOptionalAction,
                    help="start each solve from this frame's last solution (--no-warm-start: from zero)")
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--F", type=int, default=32)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--rc", type=float, default=6.)
    ap.add_argument("--neighbor-backend", default=DEFAULT_NEIGHBOR_BACKEND, choices=NEIGHBOR_BACKENDS)
    ap.add_argument("--h0", default=None, help="lock of kind 'h0gnn': the H0 checkpoint whose trunk is read")
    ap.add_argument("--h0-package", default=os.environ.get("ICTD_H0_PACKAGE", h0t.SPEC["package"]),
                    help="the package with the decoder code the H0 checkpoint was trained with")
    ap.add_argument("--h0-rank", type=int, default=64, help="l = 0 principal directions (at most their numerical rank)")
    ap.add_argument("--h0-width", type=int, default=16, help="channels per carrier block (at most its numerical rank)")
    ap.add_argument("--h0-lmax", type=int, default=3, help="highest degree of the carriers read (>= 2)")
    ap.add_argument("--h0-whiten", default="no", choices=("yes", "no"))
    ap.add_argument("--h0-chunk", type=int, default=20, help="coordinate directions per batched JVP")
    ap.add_argument("--h0-cache", default=None, help="directory of the map and the frames' z and dz/dx")
    ap.add_argument("--h0-hp", default="yes", choices=("yes", "no"), help="the trunk's eager O3-HP runtime "
                    "(short_training.hp_startup_check)")
    ap.add_argument("--h0-jac-host", default=False, action=argparse.BooleanOptionalAction,
                    help="keep the frames' dz/dx in (pinned) host memory, one frame on the GPU at a time")
    ap.add_argument("--channels", type=int, default=8, help="kind 'h0gnn': channels per block inside")
    ap.add_argument("--sigma", default="element", choices=("element", "trunk"),
                    help="the Gaussian widths: per element, or (with --h0) read from the trunk like the rest")
    ap.add_argument("--start", default=None, help="checkpoint of a trained quadratic lock: a new run from its config and "
                    "weights (--F, --layers, --rc, --channels, --sigma are then its own)")
    ap.add_argument("--filling", action="store_true", help="every atom fills two bands (module docstring)")
    ap.add_argument("--fill-reach", type=float, help="--filling: the bands' edges are averages over the atoms within this "
                    "distance, A (10); 0: each atom has its own")
    ap.add_argument("--fill-ramp", type=int, help="--filling: updates over which that average comes in (200)")
    ap.add_argument("--lr-bands", type=float, help="--filling: learning rate of the bands' own parameters, on --lr's schedule "
                    "(3e-3)")
    ap.add_argument("--bands", help="--filling: directory of the neutral films' bands on a dense k mesh, <ID>_k6.npz")
    ap.add_argument("--atoms", help="--filling: directory of these bands' weights on the atoms, <ID>_a6.npz")
    ap.add_argument("--gap-start", type=float, help="--filling, from scratch: the bands' gap at the start, eV (the median band gap "
                    "of the training frames with --bands; without any: 0)")
    ap.add_argument("--bond-term", choices=("yes", "no"), help="--filling: the term kappa_ij (d_i - d_j)^2 between neighbours "
                    "(from scratch no, with --start yes)")
    ap.add_argument("--low-smear", type=float, help="--filling: the low smearing (eV) at which both are labels (0.025)")
    args = ap.parse_args()
    fill, start = args.filling, args.start
    for k, v in FILL_OPTIONS.items():
        if getattr(args, k) is not None and not fill:
            raise SystemExit(f"--{k.replace('_', '-')} needs --filling")
        if getattr(args, k) is None:
            setattr(args, k, v)
    if not fill:                                       # (the record of a quadratic run stays as it was)
        for k in ("filling", *FILL_OPTIONS, *(() if args.start else ("start",))):
            delattr(args, k)
    elif not (args.fill_reach >= 0 and args.fill_ramp >= 0 and args.lr_bands > 0 and args.lr > 0 and args.low_smear > 0):
        raise SystemExit("--fill-reach and --fill-ramp must be >= 0, --lr, --lr-bands and --low-smear positive")
    elif args.gap_start is not None and not 0 <= args.gap_start < math.inf:
        raise SystemExit("--gap-start must be >= 0")
    elif args.start and not args.resume and (args.gap_start or args.bond_term == "no"):
        raise SystemExit("--start: the bands start at the quadratic lock, with its bond term and no gap")
    if args.stop_after < 0 or not 0 < args.cg_tol < 1 or not 0 < args.stationary_tol < 1:
        raise SystemExit("--stop-after must be >= 0, --cg-tol and --stationary-tol in (0, 1)")
    if args.sigma == "trunk" and not args.h0:
        raise SystemExit("--sigma trunk needs --h0")
    if args.h0 and not (args.h0_rank > 0 and args.h0_width > 0 and args.h0_lmax >= 2 and args.h0_chunk > 0):
        raise SystemExit("--h0-rank, --h0-width and --h0-chunk must be positive, --h0-lmax at least 2 (zeta, tau)")
    weights = parse_weights(args.loss_weights, fill)
    if fill:                                           # only the terms that have labels
        for k, given in (("low", args.bands), ("where", args.atoms)):
            if not given:
                if f"{k}=" in args.loss_weights.replace(" ", ""):
                    raise SystemExit(f"--loss-weights {k}: needs {'--bands' if k == 'low' else '--atoms'}")
                del weights[k]

    rank, world, dev = setup()
    dtype, es_dtype = getattr(torch, args.dtype), getattr(torch, args.es_dtype)
    torch.set_default_dtype(dtype)
    torch.backends.cuda.matmul.allow_tf32 = False         # float32 means float32
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(args.seed)
    out = Path(args.out)
    if args.resume and Path(args.resume).resolve().parent != out.resolve():
        raise SystemExit("--resume must be a checkpoint inside --out (its log and best.pt continue there)")
    if rank == 0:
        out.mkdir(parents=True, exist_ok=bool(args.resume))
    t0 = time.time()
    ckpt = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    start = torch.load(start, map_location="cpu", weights_only=False) if start and ckpt is None else None
    if start is not None and (start["config"].get("filling") or bool(start["config"].get("h0")) != bool(args.h0)):
        raise SystemExit("--start: a quadratic lock is needed, of the kind of this run (one with an H0 trunk: --h0)")
    src = ckpt or start                                # where the model comes from, if not from scratch
    data = dd.load(args.root, ("train", "validation"), args.mirror)
    if args.materials:
        keep = set(args.materials.split(","))
        data = [s for s in data if s["material"] in keep]
        if {s["material"] for s in data} != keep:
            raise SystemExit(f"materials not found: {sorted(keep - {s['material'] for s in data})}")
    train = [s for s in data if s["split"] == "train"]
    val = [s for s in data if s["split"] == "validation"]
    # the levels of theory: those of all training frames, also in a run on a subset; a resumed run's: its checkpoint's;
    # with --start: those of that lock
    lv = {k: src["config"][k] for k in ("levels", "level_names") if k in src["config"]} if src else \
        dict(levels=len(theory.level_names(train)), level_names=theory.level_names(train))
    theory.set_levels(train + val, lv)
    if rank == 0:
        for line in theory.notes(train + val):
            print(f"note: {line}", flush=True)
    if args.max_frames:          # debugging subset, stratified over (material, level) so every element is seen
        rng = np.random.default_rng(args.seed)
        groups = {}
        for i, s in enumerate(train):
            groups.setdefault((s["material"], s["level"]), []).append(i)
        if args.max_frames < len(groups):
            raise SystemExit(f"--max-frames {args.max_frames} is below the {len(groups)} (material, level) groups")
        groups = [rng.permutation(v).tolist() for _, v in sorted(groups.items())]
        pick = []
        while len(pick) < min(args.max_frames, len(train)):
            for g in groups:
                if g and len(pick) < args.max_frames:
                    pick.append(g.pop())
        train = [train[i] for i in sorted(pick)]
    charges = {s["id"]: [float(q) for q in s["q"]] for s in train + val}
    TR = [tensors(s, dev) for s in train]
    VA = [tensors(s, dev) for s in val]
    if fill:
        smear = dd.level_smearings(train + val, [" = ".join(g) or "unnamed" for g in theory.names_of(lv)])
        for s, T in zip(train + val, TR + VA):
            T.update(filling_tensors(s, dd.filling_labels(args.root, s, args.bands, args.atoms, args.low_smear), dev))
        labelled = {k: [T["id"] for T in TR + VA if k in T] for k in ("low", "where")}
        if ckpt is None:                                # (a resumed run: its checkpoint's, below)
            gaps = [] if start is not None else [float(T["gap"]) for T in TR if "gap" in T]
            args.gap_start = args.gap_start if args.gap_start is not None else float(np.median(gaps)) if gaps else 0.
            args.bond_term = args.bond_term or ("no" if start is None else "yes")
        for k, name, given in (("low", "bands", args.bands), ("where", "atoms", args.atoms)):
            if given and not any(k in T for T in TR):
                raise SystemExit(f"--{name} {given}: no file of a training frame there")
        if rank == 0:
            print(f"filling: smearing {smear} eV; labels of {len(TR + VA)} frames: low (--bands) {len(labelled['low'])}, "
                  f"where (--atoms) {len(labelled['where'])}", flush=True)
            if ckpt is None:
                print(f"filling: the gap starts at {args.gap_start:.3f} eV" + (
                    f" (band gaps of {len(gaps)} training frames: {min(gaps):.3f} to {max(gaps):.3f})" if gaps else "") +
                    f", bond term: {args.bond_term}", flush=True)
    for T in TR + VA:
        T["warm"] = {}                                  # this process's last solutions of the frame
    # data-set statistics, not material constants: initial electronegativity offset = mean neutral mu,
    # message normalisation = mean neighbour count within the cutoff (training frames only)
    mu0 = float(np.mean([s["mu"][dd.neutral(s["q"])] for s in train]))
    avg_nb = float(np.mean([len(build_pairs(torch.as_tensor(s["x"]), torch.as_tensor(s["c"]), args.rc,
                                            periodic=(True, True, False), backend=args.neighbor_backend)[0])
                            / len(s["Z"]) for s in train]))
    cfg = dict(F=args.F, layers=args.layers, rc=args.rc, mu0=mu0, avg_neighbors=avg_nb,
               neighbor_backend=args.neighbor_backend, **lv)
    trunk, gmap, hp_check, h0_meta = None, None, None, None
    if args.h0:                                       # kind 'h0gnn': the trunk and the fixed map first
        from .short_training import (_worst, floor_margins, h0_cached_jacobian, h0gnn_config, h0gnn_map_cached,
                                     hp_startup_check, rounding_floor)
        if world > 1 and not args.h0_cache:
            raise SystemExit("--h0 with several processes needs --h0-cache (they share the frames' z and dz/dx there)")
        trunk = h0t.H0Trunk.from_h0_checkpoint(args.h0, dict(h0t.SPEC, package=args.h0_package), dev)
        if args.h0_lmax < 2 or not {(1, -1), (2, 1)} <= {(l, p) for l, p, _ in trunk.layout}:
            raise SystemExit(f"--h0-lmax {args.h0_lmax}: the lock reads the H0 trunk's vectors and tensors of rank 2, so both "
                             f"--h0-lmax and the trunk's largest degree must be 2 or more")
        if args.h0_hp == "yes":
            hp_check = hp_startup_check(trunk, TR[0], args.neighbor_backend)
            if rank == 0:
                print(f"H0 O3-HP: {json.dumps(hp_check)}", flush=True)
            if not (hp_check["finite"] and hp_check["features_rel"] <= 1e-4 and hp_check["pullback_rel"] <= 1e-4):
                raise SystemExit(f"O3-HP trunk differs from the reference path: {hp_check}")
        gmap = rank0_first(lambda: h0gnn_map_cached(trunk, args.neighbor_backend, TR, args.h0_rank, args.h0_width,
                                                    args.h0_lmax, args.h0_whiten, args.h0_cache, hp_check), rank, world)
        cfg.update(h0=dict(trunk.config(), **h0gnn_config(gmap[0], args.h0_lmax)), channels=args.channels,
                   sigma_source=args.sigma)
    if start is not None:
        cfg = dict(start["config"], neighbor_backend=args.neighbor_backend)
    if fill:
        cfg.update(filling=dict(smear=smear, reach=args.fill_reach, bonds=args.bond_term != "no"))
    # (load_state_dict moves model and optimizer state to the parameters' device: no copy held on the GPU)
    if ckpt is not None:
        if "args" not in ckpt:
            raise SystemExit("--resume: a checkpoint of an earlier format (no run arguments)")
        ckpt = as_weights_only(ckpt)
        old = dict(ckpt["args"])                       # arguments added later: the behaviour of then
        old.setdefault("es_dtype", old.get("dtype"))   # the operator in the network's dtype
        old.setdefault("cg_tol", 1e-12)
        old.setdefault("stationary_tol", old["cg_tol"])  # every backward solve to cg_tol
        old.setdefault("h0", None)                       # before kind 'h0gnn': no trunk
        old.setdefault("sigma", "element")              # before sigma from the trunk
        if fill:                                         # before --gap-start and --bond-term
            old.setdefault("gap_start", 0.)
            old.setdefault("bond_term", "yes")
            for k in ("gap_start", "bond_term"):
                if getattr(args, k) is None:
                    setattr(args, k, old[k])
        if bool(old["h0"]) != bool(args.h0):
            raise SystemExit("--resume: a lock with an H0 trunk continues with --h0, one without without it")
        if bool(old.get("filling")) != fill or (fill and ckpt["labelled"] != labelled):
            raise SystemExit("--resume: a lock that fills bands continues with --filling and the frames' files of --bands and "
                             "--atoms, a quadratic one without")
        keys = RESUME_KEYS + (H0_RESUME_KEYS if args.h0 else ()) + (FILL_RESUME_KEYS if fill else ())
        bad = [k for k in keys if old.get(k) != vars(args)[k]]
        if bad or ckpt["train"] != [s["id"] for s in train] or ckpt["validation"] != [s["id"] for s in val]:
            raise SystemExit(f"--resume: arguments {bad} or the train / validation frames differ from the "
                             f"checkpoint's run; start a new run instead")
        if ckpt.get("charges", {k: q for k, q in charges.items() if len(q) == 3}) != charges:       # (before: always three)
            raise SystemExit("--resume: the frames' charge states differ from the checkpoint's run; start a new run instead")
        if ckpt["weights"] != weights:
            raise SystemExit(f"--resume: the checkpoint's loss weights are {ckpt['weights']}, this run's {weights}")
        if fill and ckpt["config"]["filling"]["smear"] != smear:
            raise SystemExit(f"--resume: the labels' smearing is {smear} eV, the checkpoint's "
                             f"{ckpt['config']['filling']['smear']}")
        if getattr(args, "start", None) not in (None, old.get("start")):
            raise SystemExit(f"--resume: the run began from {old.get('start') or 'scratch'}, not from --start {args.start}")
        if "start" in old:
            args.start = old["start"]                  # (for the record: the run began there)
        cfg = dict(ckpt["config"], neighbor_backend=args.neighbor_backend)   # topology only: this run's choice
    model = ChargeLock(**cfg).to(dev, dtype)
    cfg = model.config
    model.mark_trained(torch.as_tensor(np.concatenate([s["Z"] for s in train])))
    if trunk is not None:
        bm, map_key, map_hit, identity = gmap
        model.attach_trunk(trunk)
        if src is None:                               # (else that checkpoint's map, from load_state_dict)
            model.set_feature_map(*(bm[k_].to(dtype) for k_ in ("mean", "scale", "proj", "cproj")))
    params, rates = model.parameters(), [1.]
    if fill:                                          # the bands' own parameters: a group with its own rate
        own = {id(p) for p in model.filling_parameters()}
        params = [dict(params=[p for p in model.parameters() if (id(p) in own) == k]) for k in (False, True)]
        rates = [1., args.lr_bands / args.lr]
    opt = torch.optim.Adam(params, lr=args.lr, eps=ADAM_EPS)
    if start is not None:
        load_start(model, start)
    elif fill and ckpt is None:
        with torch.no_grad():
            model.gap[2].bias.fill_(args.gap_start)
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
    same_start(model, world)
    if trunk is not None:                             # the frames' z and dz/dx, checked against live
        # for the cache keys: the map the model holds (a resumed run: its checkpoint's)
        base = tuple(getattr(model, k_).detach() for k_ in ("feat_mean", "feat_scale", "proj", "cproj"))
        th, worst, hits, chunk = time.time(), 0., 0, args.h0_chunk
        if world > 1:                                 # each rank computes its share into the cache, then all read
            for T in (TR + VA)[rank::world]:
                hit, chunk = h0_cached_jacobian(model, T, identity, base, args.h0_cache, chunk, hp_check)[3:]
                hits += hit
            if dev.type == "cuda":                    # (before the wait: ranks still computing share the GPU)
                torch.cuda.empty_cache()
            hits = int(allsum(torch.tensor([hits], device=dev), world)) - len(TR + VA)     # (all hits below)
        for T in TR + VA:
            z, J, rel, hit, chunk = h0_cached_jacobian(model, T, identity, base, args.h0_cache, chunk, hp_check)
            T["h0z"] = z.to(dev).contiguous()
            T["h0J"] = J.cpu().contiguous()           # off the GPU during the Jacobians' peak
            del z, J
            worst, hits = _worst(worst, rel), hits + hit
        if not worst <= 1e-4:
            raise SystemExit(f"H0 Jacobians: pullback check {worst:.2e}")
        if dev.type == "cuda":                        # then on it, or pinned in host memory (--h0-jac-host)
            torch.cuda.empty_cache()
            for T in TR + VA:
                T["h0J"] = T["h0J"].pin_memory() if args.h0_jac_host else T["h0J"].to(dev)
        dmu, off, size = 0., [], []                   # the first frame and that of the largest DFT dF of the others,
        both = predict_filling if fill else predict   # against the lock's larger dF (most of an ideal crystal's cancels)
        for T in TR[:1] + sorted(TR[1:], key=lambda T: -float(T["dF"].square().mean()))[:1]:
            Pc = both(model, T, False, args.plane_width, tol=1e-10, es_dtype=es_dtype)
            Pl = both(model, {k_: v for k_, v in T.items() if k_ not in ("h0z", "h0J")}, False,
                         args.plane_width, tol=1e-10, es_dtype=es_dtype)
            dmu = _worst(dmu, float((Pc["mu"] - Pl["mu"]).abs().max()))
            off.append(float((Pc["dF"] - Pl["dF"]).square().mean().sqrt()))
            size.append(float(Pl["dF"].square().mean().sqrt()))
            del Pc, Pl                                # (their frames: solver state on the GPU)
        ddF = float(np.max(off) / max(np.max(size), 1e-300))       # (np.max keeps NaN)
        h0_meta = dict(trunk=trunk.config(), hp=hp_check, rank=int(model.proj.shape[1]),   # the model's map (a
                       widths=list(model.h0_widths),                                         # resumed run: the ckpt's)
                       rank_requested=args.h0_rank, width_requested=args.h0_width, lmax=args.h0_lmax,
                       whiten=args.h0_whiten, numerical_rank=int(bm["numerical_rank"]),
                       block_numerical_ranks=[int(r_) for r_ in bm["block_numerical_ranks"]], map_key=map_key,
                       floor_margins=floor_margins(bm, rounding_floor(trunk.dtype)),
                       map_cache_hit=map_hit, jacobian_pullback_rel_max=worst, cache_hits=hits, chunk=chunk,
                       jacobian_s=time.time() - th, cached_vs_live_mu_eV=dmu, cached_vs_live_dF_rel=ddF)
        if dev.type == "cuda":                        # the checks' graphs: not held through the training
            torch.cuda.empty_cache()
            h0_meta.update(gpu_reserved_GB=torch.cuda.memory_reserved(dev) / 2 ** 30, jac_host=args.h0_jac_host)
        if src is not None and src.get("h0"):         # the map's own record: the checkpoint's (the map recomputed
            for k_ in ("numerical_rank", "block_numerical_ranks", "floor_margins", "map_key"):   # here may differ)
                if k_ in src["h0"]:
                    h0_meta[k_] = src["h0"][k_]
        if rank == 0:
            print(f"H0 lock: {json.dumps({k_: v for k_, v in h0_meta.items() if k_ != 'trunk'})}", flush=True)
        if not (dmu <= 1e-4 and ddF <= 1e-3):
            raise SystemExit(f"H0 lock: cached and live mu ({dmu:.2e} eV) or dF ({ddF:.2e}) differ")
    steps_per_epoch = math.ceil(len(TR) / args.batch)
    total = args.epochs * steps_per_epoch

    def lr_at(step):
        w = args.warmup * steps_per_epoch
        if step < w:
            return args.lr * (step + 1) / w
        f = (step - w) / max(1, total - w)
        return args.lr_min + .5 * (args.lr - args.lr_min) * (1 + math.cos(math.pi * f))
    averaged = fill and model.edges is not None
    if averaged and rank == 0 and total <= args.fill_ramp:
        print(f"note: {total} updates in all, the edges' average is whole after {args.fill_ramp}: no best.pt", flush=True)
    if rank == 0:
        meta = dict(args=vars(args), model=cfg, h0=h0_meta, weights=weights, world=world, device=str(dev),
                    train=[s["id"] for s in train], validation=[s["id"] for s in val],
                    boundaries=sorted({json.dumps(s["boundary"], sort_keys=True) for s in data}),
                    torch=torch.__version__, load_s=time.time() - t0)
        name = f"config_resume_{ckpt['epoch']}.json" if ckpt is not None else "config.json"
        (out / name).write_text(json.dumps(meta, indent=1))
        print(f"train {len(TR)} validation {len(VA)} levels {theory.names_of(cfg)} world {world} device {dev} "
              f"backend {dist.get_backend() if world > 1 else '-'}", flush=True)
    if rank == 0 and ckpt is not None and (out / "log.jsonl").exists():   # drop epochs after the checkpoint
        kept = [l for l in (out / "log.jsonl").read_text().splitlines()
                if (e_ := _epoch_of(l)) is not None and e_ <= ckpt["epoch"]]
        (out / "log.jsonl.tmp").write_text("".join(l + "\n" for l in kept))
        os.replace(out / "log.jsonl.tmp", out / "log.jsonl")
    probes = h0_reference.prepare(model, TR) if trunk is not None and rank == 0 else None
    if trunk is not None and world > 1:
        dist.barrier()                                # (the ranks may share a GPU)
    log = (out / "log.jsonl").open("a") if rank == 0 else None
    best, step, first = math.inf, 0, 1
    rng = np.random.default_rng(args.seed)
    if ckpt is not None:
        best, step, first = ckpt["best"], ckpt["step"], ckpt["epoch"] + 1
        if (out / "best.pt").exists():        # saved after last.pt if the run stopped in between
            best = min(best, as_weights_only(torch.load(out / "best.pt", map_location="cpu", weights_only=False))["best"])
        rng.bit_generator.state = ckpt["shuffle_rng"]
    last = min(args.epochs, first + args.stop_after - 1) if args.stop_after else args.epochs
    for epoch in range(first, last + 1):
        model.train()
        order = rng.permutation(len(TR))
        te = time.time()
        sums = torch.zeros(7, dtype=torch.float64, device=dev)      # frames, 5 mean squares, iterations
        more = torch.zeros(len(FILL_TERMS), 2, dtype=torch.float64, device=dev) if fill else None    # frames, mean squares
        left = torch.zeros(2, dtype=torch.float64, device=dev)      # filling: largest residual and level error accepted
        for b0 in range(0, len(order), args.batch):
            batch = order[b0:b0 + args.batch]
            for g, rate in zip(opt.param_groups, rates):
                g["lr"] = lr_at(step) * rate
            if averaged:
                model.mix.fill_(ramp(step, args.fill_ramp))
            opt.zero_grad(set_to_none=False)
            for i in batch[rank::world]:
                T = TR[i]
                if fill:
                    P = predict_filling(model, T, True, args.plane_width, tol=args.cg_tol, es_dtype=es_dtype,
                                        warm=T["warm"] if args.warm_start else None)
                    e = errors_filling(P, T)
                    backward_filling(P, loss_of(e, weights) / len(batch), list(model.parameters()), args.cg_tol)
                    sums[0] += 1
                    sums[1:6] += torch.stack([e[k].detach() for k in ("mu", "dF", "plane", "cube", "vac")])
                    sums[6] += P["frame"].filling.calls
                    left = torch.maximum(left, left.new_tensor([P["state"].residual, P["state"].level]))
                    for j, k in enumerate(FILL_TERMS):
                        if k in e:
                            more[j] += torch.stack([torch.ones_like(e[k]), e[k].detach()])
                    continue
                P = predict(model, T, True, args.plane_width, tol=args.cg_tol, es_dtype=es_dtype,
                            warm=T["warm"] if args.warm_start else None, stationary_tol=args.stationary_tol)
                e = errors(P, T)
                L = loss_of(e, weights) / len(batch)
                L.backward()
                sums[0] += 1
                sums[1:6] += torch.stack([e[k].detach() for k in ("mu", "dF", "plane", "cube", "vac")])
                sums[6] += P["frame"].iterations      # forward and backward solves
            for p in model.parameters():
                if p.grad is None:                    # a rank without frames in this batch
                    p.grad = torch.zeros_like(p)
            allsum_grads(list(model.parameters()), world)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step()
            step += 1
        allsum(sums, world)
        r = (sums[1:6] / sums[0]).sqrt() * 1e3
        rec = dict(epoch=epoch, lr=lr_at(step - 1), seconds=time.time() - te, grad_norm=float(gn),
                   train_rmse_meV=dict(zip(("mu", "dF", "plane", "cube", "vac"), [round(float(v), 3) for v in r])),
                   cg_iterations_per_frame=float(sums[6] / sums[0]))
        whole = not averaged or float(model.mix) == 1.
        if fill:
            rec["train_filling"] = {k: round(v, 3) for k, v in
                                    rms_filling(dict(zip(FILL_TERMS, allsum(more, world).tolist()))).items()}
            if world > 1:
                dist.all_reduce(left, op=dist.ReduceOp.MAX)
            rec["train_filling"].update(zip(("residual_max", "level_max_eV"), [float(f"{v:.2e}") for v in left.tolist()]))
        if averaged:
            rec["edge_average"] = float(model.mix)
        state = None
        if epoch % args.eval_every == 0 or epoch in (args.epochs, last):
            model.eval()
            ev = dict(es_dtype=es_dtype, tol=args.cg_tol, warm=args.warm_start)
            rec["validation"] = evaluate(model, VA, rank, world, args.plane_width, weights, **ev)
            rec["train_eval"] = evaluate(model, TR, rank, world, args.plane_width, weights, **ev)
            if rank == 0:
                improved = whole and rec["validation"]["all"]["loss"] < best
                best = min(best, rec["validation"]["all"]["loss"]) if whole else best
                if not whole:
                    rec["best"] = "not chosen here: the edges' average is not whole yet"
                state = dict(model=model.state_dict(), config=cfg, dtype=args.dtype, es_dtype=args.es_dtype,
                             sigma_max=model.sigma_max,
                             epoch=epoch, step=step, optimizer=opt.state_dict(),
                             shuffle_rng=rng.bit_generator.state, best=best, args=vars(args), metrics=rec,
                             weights=weights, train=[s["id"] for s in train],
                             validation=[s["id"] for s in val], charges=charges)
                if fill:
                    state["labelled"] = labelled
                if trunk is not None:                 # load_lock rebuilds and checks the trunk from this
                    state.update(trunk=dict(model.trunk_state(), reference=h0_reference.record(model, probes)), h0=h0_meta)
            if trunk is not None and world > 1:
                dist.barrier()                        # (as after prepare)
        if rank == 0:                                 # log first: a resume drops log lines past its checkpoint
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
            if state is not None:
                if improved:                          # best first; resume takes the lower best of the two files
                    save_atomic(state, out / "best.pt")
                save_atomic(state, out / "last.pt")
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
