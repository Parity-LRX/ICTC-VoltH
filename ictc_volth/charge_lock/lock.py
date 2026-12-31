"""Element-agnostic charge lock: a local, learned electronic response on exact electrostatics.

Variables of a frame, y = [q (N), p_x (N), p_y (N), p_z (N)] (the layout of slab_electrostatics): electron
counts on the atoms (relative to the neutral atoms) and atomic dipoles in electron bohr, each a
Gaussian of the atom's width sigma_i. With n extra electrons (sum q = n; the boundary's sheets carry -n)

  E(y; n) = 1/2 y . (C + H) y + (b + n g) . y + n^2 e_g

  C   exact electrostatics with the DFT code's boundary (slab_electrostatics.Slab, no smoothing or cutoff)
  g   potential of the compensating sheets per extra electron, e_g their own energy (Slab.gate_*)
  b   [chi_i, zeta_i] + the boundary's barrier potential (Slab.barrier_potential)
  H   local and positive definite:
        charges  1/2 sum_i eta_i q_i^2 + 1/2 sum_{bonds ij} kappa_ij (q_i - q_j)^2
        dipoles  1/2 sum_i p_i . K_i p_i,  K_i = k_i (1 + tau_i), tau_i symmetric traceless, |tau_i|_F < 0.9

E*(n) = min_y E(y; n) = a + m n + 1/2 k n^2 holds exactly: y(n) = y0 + n y1, with y0 the neutral and
y1 the one-electron column (C + H positive definite on sum q = const, so both are unique). At a fixed
electronic chemical potential mu (relative to the boundary's gate reference, boundary.gate_reference)
the grand potential is Omega = a - (mu - m)^2 / (2k) at n = (mu - m) / k.

a, m and k are stationary in y0 and y1 (their y-gradients lie along sum q, which the constraint fixes),
so forces and every parameter gradient of a, m, k, E or Omega are partial derivatives at fixed columns:
one backward pass, no Hessian or diagonalisation. Losses on the columns themselves (planar density,
potentials) and on forces (a second derivative) need dy/dtheta: LockFrame.solve(implicit=True) returns
columns that equal the solution and carry the exact first derivative, y* - M^-1 P (M(psi) y* + rhs(psi))
with M^-1 a detached constrained solve whose backward is the same solve (first derivatives of the
columns are all that second derivatives of stationary quantities need). The forward value of that
correction is the solve's residual (<= tol) and is not computed. In gradients of a, m, k, E or Omega
taken through such columns (LockFrame.stationary_grad) the first backward solve has the columns' own residual
as its tangent right-hand side and only corrects them by that much: it runs to stationary_tol (1e-2);
the solves of their derivatives keep tol. Limitation: second derivatives of
quantities that are not stationary in the columns (e.g. a loss on d y1 / dx, Born charges, dq/dx) are
not exact; only first derivatives of the columns and up to second derivatives of a, m, k, E, Omega are.

The parameters (chi, eta, k, tau, zeta, kappa_ij, sigma) come from an equivariant message-passing network
over learnable element embeddings, indexed by atomic number (no element, sign or position is special),
with Bessel radial functions and a smooth polynomial cutoff; only relative positions enter. Two kinds:
  mpnn   (h0 None, the default) PaiNN-style layers on the embeddings; reads no H0.
  h0gnn  (h0 given: the frozen H0 trunk's config with the map's rank, width, widths, lmax, as short_range
         kind 'h0gnn') the trunk's node carriers through the same fixed map (z, h0_trunk.carrier_map; a
         training can cache z and dz/dx, one cache with a short-range head of kind 'h0gnn' on the same trunk
         and frames) and one equivariant interaction on them (h0_gnn.CarrierInteraction within rc, `channels`
         per block). The scalars give chi, eta, k, kappa; the interaction's polar-vector block (1, -) zeta and
         its (2, +) block the anisotropy tau, in Cartesian form (h0_gnn.Harmonics.cartesian). The trunk is
         not a submodule (attach_trunk; checkpoints keep its state, load_lock rebuilds it); its caveats are
         h0_trunk's (e.g. its species).
sigma is per element (sigma_source 'element', the default) or, with kind 'h0gnn', per atom from the same
scalars ('trunk': the Gaussian widths depend on the environment; the electrostatics differentiate through
them, forces included); it lies in [SIGMA_MIN, sigma_max] bohr, sigma_max set by the electrostatics'
real-space cutoff (Slab needs Gamma >= 2 sigma). An optional frame condition (levels > 1: the level of theory
of the labels, e.g. with or without spin-orbit coupling) is added to the initial atom scalars. The network
graph is periodic in the slab plane only: the vacuum along c must exceed the network cutoff. Elements the
model was not trained on are refused once it has been trained (ChargeLock.trained). The boundary enters only
through C, g, e_g and the barrier. config['level_names'] (level_names) names the levels, theory.level_index finds one.

Two modes. The quadratic lock above is the default (filling None). With filling = dict(smear, reach) every atom has two
bands instead of one hardness (filling.py: E*(n) is then no parabola, mu(n) bends and jumps at a gap): the same network
with two more numbers per atom, the gap and the asymmetry a, read from the same scalars; band centre chi, densities of
states e^(+a) / eta above the gap and e^(-a) / eta below it; the edges averaged over the neighbours within 'reach' A
(filling.EdgeMean; 0: not averaged) by the fraction 'mix' (1; a training fades it in from 0). Both heads are 0 in a new
lock, where with mix 0 and the bond term this is the quadratic lock; a training from scratch then sets the gap's start.
With 'bonds' False there is no kappa (its modules neither): neighbours share a band through its averaged edges, and nothing
holds an added electron from staying on one kind of atom; without the key the term is there. smear: the electronic
temperature (eV, Fermi-Dirac) of the labels, one per level or one for all; frame(smear=...) fills the same bands at another.
LockFrame.filling holds the solver; solve() and amk() are the quadratic mode's and refuse. LockFrame.states() gives the
state at mu or n in either mode, forces() the forces.

Precision, three dtypes: the graph (positions, neighbour lists, edge vectors and distances, radial
features) and every sum over all atoms (projection on sum q, solver inner products, a, m, k, energies,
potentials, losses) in the dtype of the positions, float64; the network in the dtype of its parameters
(float32 in training); the electrostatics and the operator of every solver iteration in es_dtype
(ChargeLock.frame; float64 by default and in training, float32 the default of the MD command line, md.py.
In float32 the solves stop at its rounding, ~3e-5 relative (~3e-6 at md.py's eps: pcg)).
A larger tol_es and float32 make an iteration cheaper, in large cells above all.

Units: angstrom (positions), electron, electron bohr, eV.
"""
from __future__ import annotations

import hashlib
import io
import math
from pathlib import Path

import torch
from torch import nn

from .filling import EdgeMean, FillFrame
from .slab_electrostatics import DEFAULT_NEIGHBOR_BACKEND, Slab, build_pairs, check_pairs, verify_pairs, ANG, HA
from .theory import check_names

SIGMA_MIN = 0.6                      # bohr; the upper bound follows from rcut_es and tol_es (ChargeLock.sigma_max)
ETA_MIN, K_MIN = 0.05, 0.05          # eV / e^2, eV / (e bohr)^2: floors that keep H positive definite
TAU_MAX = 0.9
LOG_CAP = 12.                        # soft cap of the log-parameterised hardnesses: exp(12) = 1.6e5


def _log_positive(h, floor=0.):
    """floor + exp(h), the exponent smoothly capped at LOG_CAP. Hardnesses span orders of magnitude (an
    atom of a metal ~0.1 eV / e^2, of a semiconductor at its band edge ~1e2-1e4: the inverse of a small
    local density of states), so they are learned on a log scale, where an optimiser step is a relative
    change and the whole range is reachable."""
    return floor + torch.exp(LOG_CAP - nn.functional.softplus(LOG_CAP - h))


# ---- network -------------------------------------------------------------------------------------
def envelope(x, p=6):
    """Polynomial cutoff (DimeNet / MACE), 1 at 0; at x = 1 it and its first two derivatives vanish (the third
    does not: the cutoff is C^2, forces through it are continuous with a continuous first derivative)."""
    x = x.clamp(max=1.)
    return 1 - (p + 1) * (p + 2) / 2 * x ** p + p * (p + 2) * x ** (p + 1) - p * (p + 1) / 2 * x ** (p + 2)


def bessel(r, rc, nb):
    n = torch.arange(1, nb + 1, dtype=r.dtype, device=r.device)
    return math.sqrt(2 / rc) * torch.sin(n * math.pi * r[:, None] / rc) / r[:, None]


def mlp(i, h, o, last_scale=1.):
    net = nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))
    with torch.no_grad():
        net[-1].weight.mul_(last_scale)
        net[-1].bias.zero_()
    return net


def _vlin(lin, v):
    """Channel-mixing linear map on vectors (N, F, 3), no bias (equivariant)."""
    return lin(v.transpose(1, 2)).transpose(1, 2)


def plane_graph(x, cell, rc, backend=DEFAULT_NEIGHBOR_BACKEND, pairs=None, verify=True, shifts=False):
    """Pairs within rc, periodic in the slab plane only: the atoms' extent along c plus rc must fit in
    the cell, so that no pair reaches through the vacuum (positions continuous along c). pairs: a
    caller's directed list (i, j, shift), d_ij = x_j + shift @ cell - x_i, containing every in-plane pair
    within rc (e.g. the MD code's list at the electrostatics cutoff), with its cutoff: (i, j, shift, rcut_A),
    see slab_electrostatics.check_pairs; longer pairs and pairs through the vacuum (shift along c) are
    dropped. Returns i, j, d (i -> j) and r in the dtype of x, and with shifts=True also the integer
    shifts (int64)."""
    cell = torch.as_tensor(cell, dtype=x.dtype, device=x.device)
    cz = float(cell[2, 2])
    ext = float(x[:, 2].max() - x[:, 2].min())
    if ext + rc >= cz:
        raise ValueError(f"vacuum {cz - ext:.2f} A along c is not longer than the network cutoff {rc} A "
                         f"(or the slab is split across the cell boundary)")
    if pairs is None:
        i, j, sh = build_pairs(x, cell, rc, periodic=(True, True, False), backend=backend)
    else:
        i, j, sh = check_pairs(pairs, len(x), rc, x.device)
        plane = sh[:, 2] == 0
        i, j, sh = i[plane], j[plane], sh[plane]
        if verify:
            verify_pairs(i, j, sh, x, cell, rc, (True, True, False), backend)
    d = x[j] + sh.to(x) @ cell - x[i]           # i -> j
    r = d.norm(dim=1)
    if pairs is not None:
        keep = r.detach() < rc
        i, j, d, r, sh = i[keep], j[keep], d[keep], r[keep], sh[keep]
    return (i, j, d, r, sh.long()) if shifts else (i, j, d, r)


class Interaction(nn.Module):
    """PaiNN-style equivariant message and update with scalar (N, F) and vector (N, F, 3) features."""

    def __init__(self, F, nb, inv_nn):
        super().__init__()
        self.F = F
        self.inv_nn = inv_nn
        self.phi = mlp(F, F, 3 * F)
        self.W = nn.Linear(nb, 3 * F)
        self.U = nn.Linear(F, F, bias=False)
        self.V = nn.Linear(F, F, bias=False)
        self.upd = mlp(2 * F, F, 3 * F)

    def forward(self, s, v, i, j, rbf, env, rhat):
        x = self.phi(s)[j] * self.W(rbf) * env[:, None] * self.inv_nn
        a, b, c = x.split(self.F, -1)
        s = s + torch.zeros_like(s).index_add(0, i, a)
        v = v + torch.zeros_like(v).index_add(0, i, b[..., None] * rhat[:, None, :] + c[..., None] * v[j])
        Uv, Vv = _vlin(self.U, v), _vlin(self.V, v)
        nv = torch.sqrt(Vv.square().sum(-1) + 1) - 1          # smooth at Vv = 0 (symmetric sites)
        avv, asv, ass = self.upd(torch.cat([s, nv], -1)).split(self.F, -1)
        v = v + avv[..., None] * Uv
        s = s + asv * (Uv * Vv).sum(-1) + ass
        return s, v


class ChargeLock(nn.Module):
    """Response parameters from an equivariant network; LockFrame does the electrostatics."""

    def __init__(self, F=32, nb=8, rc=6., layers=2, zmax=100, avg_neighbors=24., mu0=-4.9,
                 rcut_es=12., tol_es=1e-10, levels=1, neighbor_backend=DEFAULT_NEIGHBOR_BACKEND, h0=None,
                 channels=8, sigma_source="element", level_names=None, filling=None):
        super().__init__()
        # every constructor argument, for checkpoints (derived constants such as sigma_max follow from it);
        # h0 and channels only for kind 'h0gnn' (configs of earlier models stay as they were)
        self.config = dict(F=F, nb=nb, rc=rc, layers=layers, zmax=zmax, avg_neighbors=avg_neighbors, mu0=mu0,
                           rcut_es=rcut_es, tol_es=tol_es, levels=levels, neighbor_backend=neighbor_backend)
        self.kind = "mpnn" if h0 is None else "h0gnn"
        if h0 is not None:
            self.config.update(h0=h0, channels=channels)
        if sigma_source not in ("element", "trunk") or (sigma_source == "trunk" and h0 is None):
            raise ValueError("sigma_source: 'element', or 'trunk' (kind 'h0gnn' only)")
        self.sigma_source = sigma_source
        if sigma_source != "element":                # (configs of per-element widths stay as they were)
            self.config.update(sigma_source=sigma_source)
        if level_names is not None:                  # (absent: a model from before the names, theory.LEGACY)
            self.config.update(level_names=check_names(levels, level_names))
        self.F, self.nb, self.rc = F, nb, rc
        self.rcut_es, self.tol_es = rcut_es, tol_es
        self.neighbor_backend = neighbor_backend     # topology only; not a parameter of the model
        lt = math.log(1 / tol_es)
        self.sigma_max = .98 * .5 * (rcut_es / ANG) / math.sqrt(lt + math.log(lt))   # Gamma / 2, with margin
        assert self.sigma_max > SIGMA_MIN
        self.emb = nn.Embedding(zmax + 1, F)
        self.register_buffer("trained", torch.zeros(zmax + 1, dtype=torch.bool))
        # LockFrame condition: the level of theory of the labels (e.g. with or without spin-orbit coupling),
        # added to every atom's initial scalars. One level: no condition.
        self.levels = levels
        self.level_emb = nn.Embedding(levels, F) if levels > 1 else None
        if self.level_emb is not None:
            with torch.no_grad():
                self.level_emb.weight.mul_(.1)
        if self.kind == "mpnn":
            self.layers = nn.ModuleList(Interaction(F, nb, 1 / avg_neighbors) for _ in range(layers))
        else:
            self._init_h0(h0, F, nb, rc, layers, channels, avg_neighbors)
        self.chi = mlp(F, F, 1, .1)
        self.chi_bias = nn.Parameter(torch.tensor(float(mu0)))
        self.eta = mlp(F, F, 1, .1)
        # log-scale biases (named apart from the softplus ones of earlier versions, so that their
        # checkpoints are refused instead of loaded with other values)
        self.eta_log_bias = nn.Parameter(torch.tensor(math.log(1.31)))        # eta = 1.36 at the start
        self.kp = mlp(F, F, 1, .1)
        self.kp_log_bias = nn.Parameter(torch.tensor(math.log(1.31)))
        if self.kind == "mpnn":
            self.zeta = nn.Linear(F, 1, bias=False)
            self.tA = nn.Linear(F, 1, bias=False)
            self.tB = nn.Linear(F, 1, bias=False)
            aniso = [self.zeta, self.tA, self.tB]
        else:                                        # channel maps of the interaction's (1, -) and (2, +) blocks
            self.zeta = nn.Linear(channels, 1, bias=False)
            self.tC = nn.Linear(channels, 1, bias=False)
            aniso = [self.zeta, self.tC]
        self.t_edge = mlp(F, F, 1, .1)
        self.t_rbf = nn.Linear(nb, 1, bias=False)
        self.bond = mlp(2 * F, F, 1, .1)
        self.bond_rbf = nn.Linear(nb, 1, bias=False)
        self.bond_log_bias = nn.Parameter(torch.tensor(-2.))
        self.sig = nn.Linear(F, 1)
        with torch.no_grad():
            for lin in aniso + [self.t_rbf, self.bond_rbf]:
                lin.weight.mul_(.1)
        self.filling, self.bonds = None, True        # the quadratic lock (its config, modules and state as ever)
        if filling is not None:
            self._init_filling(filling, F, zmax, levels)

    def _init_filling(self, filling, F, zmax, levels):
        smear, reach, bonds = filling.get("smear", ()), float(filling.get("reach", 0.)), filling.get("bonds", True)
        smear = [float(v) for v in (smear if isinstance(smear, (list, tuple)) else [smear] * levels)]
        if (set(filling) - {"smear", "reach", "bonds"} or len(smear) != levels or not all(v > 0 for v in smear) or reach < 0
                or not isinstance(bonds, bool)):
            raise ValueError("filling: dict(smear=<eV > 0, one or one per level>, reach=<A, 0: edges not averaged>, "
                             "bonds=<True: with the bond term kappa>)")
        self.filling = self.config["filling"] = dict(smear=smear, reach=reach)
        if not bonds:                                # (configs with the term stay as they were)
            self.filling["bonds"] = self.bonds = False
            del self.bond, self.bond_rbf, self.bond_log_bias
        head = lambda: nn.Sequential(nn.Linear(F, F), nn.SiLU(), nn.Linear(F, 1))
        self.gap, self.asym = head(), head()
        with torch.no_grad():
            for h in (self.gap, self.asym):
                h[2].weight.zero_(), h[2].bias.zero_()
        self.edges = EdgeMean(reach, zmax) if reach else None
        self.register_buffer("mix", torch.ones(()))

    @property
    def reach(self):
        """The longest distance (A) of the atoms' pairs that the parameters read: the network's cutoff, or the edges'."""
        return max(self.rc, self.filling["reach"] if self.filling else 0.)

    def filling_parameters(self):
        """The parameters that only the filling mode has."""
        return [p for m in (self.gap, self.asym, self.edges) if m is not None for p in m.parameters()] if self.filling else []

    def bands(self, P, x, cell, Z, pairs=None, verify_pairs=True):
        """mid, gap (eV), Dm, Dp (1 / eV) of the atoms (float64) from a frame's response parameters P (parameters_of)."""
        chi, eta, gap, a = (P[k].double() for k in ("chi", "eta", "gap", "asym"))
        Dm, Dp = torch.exp(-a) / eta, torch.exp(a) / eta
        mix = float(self.mix)
        if self.edges is not None and mix:
            Z = torch.as_tensor(Z, device=x.device).long()
            i, j, d, _ = plane_graph(x, cell, self.edges.reach, self.neighbor_backend, pairs, verify_pairs)
            e = torch.stack([chi + .5 * gap, chi - .5 * gap])
            up, lo = e + mix * (self.edges(i, j, d, Z, e, torch.stack([Dp, Dm])) - e)
            chi, gap = .5 * (up + lo), up - lo
        return chi, gap, Dm, Dp

    def _init_h0(self, h0, F, nb, rc, layers, channels, avg_neighbors):
        from .h0_gnn import CarrierInteraction             # (imports lock: not at module level)
        lay = [tuple(int(u) for u in b) for b in h0["layout"] if int(b[0]) <= int(h0["lmax"])]
        hd = int(h0["dim"]) - sum(w * (w + 1) // 2 for _, _, w in (tuple(b) for b in h0["layout"]))
        K, W = int(h0["rank"]), int(h0["width"])
        widths = [int(w) for w in h0.get("widths", [W] * len(lay))]
        if (not lay or len({w for _, _, w in lay}) != 1 or not 0 < K <= hd or not 0 < W <= lay[0][2]
                or layers < 1 or len(widths) != len(lay) or any(not 0 < w <= W for w in widths)):
            raise ValueError(f"kind 'h0gnn': rank in 1..{hd}, width in 1..carrier channels, widths (one per "
                             f"block of degree <= lmax) in 1..width, layers >= 1")
        if not {(1, -1), (2, 1)} <= {(l, p) for l, p, _ in lay}:
            raise ValueError("kind 'h0gnn' needs the trunk's (1, -) and (2, +) carriers (lmax >= 2): zeta, tau")
        self.h0_blocks, self.h0_widths = lay, widths
        self._trunk = None
        self.register_buffer("feat_mean", torch.zeros(hd))
        self.register_buffer("feat_scale", torch.ones(hd))
        self.register_buffer("proj", torch.zeros(hd, K))
        self.register_buffer("cproj", torch.zeros(len(lay), lay[0][2], W))
        self.inp_s = nn.Linear(K, F)
        self.gnn = CarrierInteraction([(l, p) for l, p, _ in lay], widths, channels, F, nb, rc, int(h0["lmax"]),
                                      1 / avg_neighbors)
        self.inp = nn.Linear(self.gnn.out_dim, F)
        self.hidden = nn.ModuleList(nn.Linear(F, F) for _ in range(layers - 1))

    # ---- the H0 trunk (kind 'h0gnn') -------------------------------------------------------------------
    def attach_trunk(self, trunk, *, _other_code=False):
        """The frozen H0 trunk of a kind 'h0gnn' lock (h0_trunk.H0Trunk, with the config it was built with),
        and the harmonics of its package (CG tensors, Cartesian maps: non-persistent buffers).
        _other_code: h0_reference's, as in short_range.ShortRange.attach_trunk."""
        from .h0_gnn import Harmonics
        from .h0_trunk import check_trunk
        if self.kind != "h0gnn":
            raise ValueError("only a kind 'h0gnn' lock reads an H0 trunk")
        check_trunk(self.config["h0"], trunk, "lock", _other_code)
        self._trunk = trunk
        harm = Harmonics(trunk.spec["package"])
        self.gnn.set_harmonics(harm)
        ref = self.inp.weight
        self.register_buffer("cart1", harm.cartesian(1).to(ref.device, ref.dtype), persistent=False)
        self.register_buffer("cart2", harm.cartesian(2).to(ref.device, ref.dtype), persistent=False)
        return self

    @property
    def trunk(self):
        if self.kind != "h0gnn" or self._trunk is None:
            raise RuntimeError("no H0 trunk attached (attach_trunk)")
        return self._trunk

    def trunk_state(self):
        """What load_lock needs to rebuild the trunk (as short_range.ShortRange.trunk_state)."""
        return dict(spec=self.trunk.spec, source=self.trunk.source, state=self.trunk.state(),
                    bases=self.trunk.bases)

    def set_feature_map(self, mean, scale, proj, cproj):
        """The fixed map of the trunk's carriers to z (as short_range.ShortRange.set_feature_map, kind
        'h0gnn')."""
        mean, scale, proj, cproj = (torch.as_tensor(u) for u in (mean, scale, proj, cproj))
        if (mean.shape != self.feat_mean.shape or scale.shape != self.feat_scale.shape
                or proj.shape != self.proj.shape or cproj.shape != self.cproj.shape or not bool((scale > 0).all())):
            raise ValueError("feature map: mean, scale (> 0) per l = 0 feature, proj (dim, rank), cproj "
                             "(blocks, w, width)")
        with torch.no_grad():
            self.feat_mean.copy_(mean)
            self.feat_scale.copy_(scale)
            self.proj.copy_(proj)
            self.cproj.copy_(cproj)

    def h0_inputs(self, x, cell, Z, pairs=None, verify_pairs=True):
        """z (N, rank + sum_k widths[k] (2 l_k + 1)) in the network's dtype, differentiable in x: the code of
        short_range.ShortRange.h0_inputs (kind 'h0gnn'), so that their caches are one."""
        from .h0_trunk import carrier_map
        cdt = self.inp.weight.dtype
        node, blocks = self.trunk.carriers(x, cell, Z, self.neighbor_backend, pairs, verify_pairs,
                                           self.config["h0"]["lmax"])
        return carrier_map(node, blocks, self.feat_mean, self.feat_scale, self.proj.to(cdt), self.cproj,
                           self.h0_widths)

    def mark_trained(self, Z):
        """Record the elements of the training set; other elements are refused afterwards."""
        self.trained[torch.as_tensor(Z).long().unique()] = True

    def graph(self, x, cell, pairs=None, verify=True):
        """plane_graph at this model's cutoff and neighbour backend."""
        return plane_graph(x, cell, self.rc, self.neighbor_backend, pairs, verify)

    def parameters_of(self, x, cell, Z, level=0, pairs=None, verify_pairs=True, z=None):
        """Per-atom and per-bond response parameters of one frame (positions, cell in angstrom). z: kind
        'h0gnn', the trunk's mapped carriers (h0_inputs) if given (a training's cache), else computed."""
        Z = torch.as_tensor(Z, device=x.device).long()
        if bool(self.trained.any()) and not bool(self.trained[Z].all()):
            raise ValueError(f"elements {sorted(set(Z[~self.trained[Z]].tolist()))} were not in the training set")
        n = len(x)
        i, j, d, r = self.graph(x, cell, pairs, verify_pairs)            # geometry dtype (float64)
        cdt = self.emb.weight.dtype                                      # network dtype
        rhat = (d / r[:, None]).to(cdt)
        rbf = bessel(r, self.rc, self.nb).to(cdt)
        env = envelope(r / self.rc).to(cdt)
        e = self.emb(Z)
        if self.level_emb is None and int(level) != 0:
            raise ValueError("this model has a single level")
        lev = self.level_emb.weight[int(level)] if self.level_emb is not None else 0.
        eye = torch.eye(3, dtype=cdt, device=x.device)
        if self.kind == "mpnn":
            s, v = e + lev, e.new_zeros(n, self.F, 3)
            for layer in self.layers:
                s, v = layer(s, v, i, j, rbf, env, rhat)
            zeta = _vlin(self.zeta, v)[:, 0]                                     # (N, 3)
            A, B = _vlin(self.tA, v)[:, 0], _vlin(self.tB, v)[:, 0]
            T = .5 * (A[:, :, None] * B[:, None, :] + B[:, :, None] * A[:, None, :])
            T = T - (A * B).sum(-1)[:, None, None] / 3 * eye
        else:
            z = (self.h0_inputs(x, cell, Z, pairs, verify_pairs) if z is None else z).to(cdt)
            K = self.proj.shape[1]
            h = nn.functional.silu(self.inp_s(z[:, :K]) + e + lev)
            V, a_ = {}, K
            for (l, p, _), w in zip(self.h0_blocks, self.h0_widths):
                V[(l, p)] = z[:, a_:a_ + w * (2 * l + 1)].view(-1, w, 2 * l + 1)
                a_ += w * (2 * l + 1)
            if a_ != z.shape[1]:
                raise ValueError(f"z of width {z.shape[1]}, expected {a_}")
            q, U = self.gnn(h, V, i, j, d, r, equivariant=True)
            s = nn.functional.silu(self.inp(q))
            for lin in self.hidden:
                s = nn.functional.silu(lin(s))
            zeta = self.zeta(U[(1, -1)].transpose(1, 2))[..., 0] @ self.cart1.T   # polar vector, Cartesian
            T = torch.einsum("abk,nk->nab", self.cart2, self.tC(U[(2, 1)].transpose(1, 2))[..., 0])
        chi = self.chi(s)[:, 0] + self.chi_bias
        eta = _log_positive(self.eta(s)[:, 0] + self.eta_log_bias, ETA_MIN)
        kp = _log_positive(self.kp(s)[:, 0] + self.kp_log_bias, K_MIN)
        f = (self.t_edge(s[i] + s[j])[:, 0] * self.t_rbf(rbf)[:, 0] * env)[:, None, None]
        T = T + torch.zeros_like(T).index_add(0, i, f * (rhat[:, :, None] * rhat[:, None, :] - eye / 3))
        tau = TAU_MAX * T / torch.sqrt(1 + T.square().sum((1, 2)))[:, None, None]       # smooth, |tau| < max
        K = kp[:, None, None] * (eye + tau)
        if self.bonds:
            kappa = _log_positive(self.bond(torch.cat([s[i] + s[j], s[i] * s[j]], -1))[:, 0]
                                  + self.bond_rbf(rbf)[:, 0] + self.bond_log_bias) * env          # symmetric in i, j
        else:
            i, j, kappa = i[:0], j[:0], env[:0]
        sigma = SIGMA_MIN + (self.sigma_max - SIGMA_MIN) * torch.sigmoid(
            self.sig(s if self.sigma_source == "trunk" else e)[:, 0])   # bohr, within the Ewald split's bounds
        P = dict(chi=chi, eta=eta, K=K, zeta=zeta, kappa=kappa, bi=i, bj=j, sigma=sigma)
        if self.filling:
            P.update(gap=self.gap(s)[:, 0], asym=self.asym(s)[:, 0])
        return P

    def es_split(self, tol=None):
        """(rcut_A, tol) of the Ewald split at another accuracy tol of the electrostatics than the model's (None:
        the model's own): the model's cutoff, longer only where a tighter tol needs it, so that every width the
        model can give (sigma <= sigma_max, any element) stays within the split's bound at any tol. Numerics
        only: the electrostatics is complete at every tol, to about tol (not below ~1e-10: the mesh's order)."""
        if tol is None or tol == self.tol_es:
            return self.rcut_es, self.tol_es
        if not 0 < tol <= 1e-3:
            raise ValueError("accuracy of the electrostatics: 0 < tol <= 1e-3")
        f = lambda t: math.sqrt(math.log(1 / t) + math.log(math.log(1 / t)))
        return self.rcut_es * max(1., f(tol) / f(self.tol_es)), float(tol)

    def frame(self, x, cell, Z, boundary, tol=1e-12, level=0, pairs=None, verify_pairs=True,
              es_dtype=torch.float64, warm=None, stationary_tol=1e-2, z=None, es_tol=None, eps=256, smear=None):
        """pairs: optional caller neighbour list (i, j, shift, rcut_A): 3D periodic, full (both orders), with
        the periodic self-images, complete within rcut_A >= max(reach, es_split(es_tol)[0]), on the device of x
        (checked: slab_electrostatics.check_pairs; with verify_pairs also compared with the package's list,
        one neighbour build: turn it off once the caller's list is known to be right). Without pairs the
        package cell list is used. tol: of the column solves; float32 stops at its rounding (pcg).
        es_dtype: of the electrostatics and the solver's operator (None: the network's). warm: a dict
        kept by the caller for this geometry (training: per frame; MD: per trajectory); the solves start
        from the solutions stored there and store theirs (same accuracy, fewer iterations).
        stationary_tol: see LockFrame.stationary_grad. z: kind 'h0gnn', cached trunk inputs
        (parameters_of): derivatives in x then miss the path through z, which the caller adds (dz/dx).
        es_tol: accuracy of the electrostatics if not the model's (es_split). eps: how close to the operator's
        rounding the solves may stop (pcg). smear: filling mode, the electronic temperature (eV) if not the
        level's own; tol, warm, stationary_tol and eps are the quadratic mode's (LockFrame.states has its own)."""
        return LockFrame(self, x, cell, Z, boundary, tol, level, pairs, verify_pairs, es_dtype, warm,
                         stationary_tol, z, es_tol, eps, smear)


# ---- constrained solve -------------------------------------------------------------------------------
def _proj(Y):
    """Tangent of sum q = const: remove the mean of the charges of every column (B, 4, N) (the mean
    accumulated in float64)."""
    q = Y[:, :1] - Y[:, :1].double().mean(-1, keepdim=True).to(Y.dtype)
    return torch.cat([q, Y[:, 1:]], 1)


def _dot(a, b):
    """Per-column inner products of (B, 4, N) arrays, accumulated in float64."""
    return (a.double() * b.double()).sum((1, 2))


class PcgError(RuntimeError):
    """A column solve that did not converge."""


def pcg(op, rhs, dinv, tol=1e-12, maxit=500, floor=None, x0=None, eps=256):
    """Solve P op P z = P rhs for z tangent (columns of rhs (B, 4, N) independent), Jacobi preconditioned.
    Converged when |P r| <= max(tol |P rhs|, eps epsilon |rhs|) per column (epsilon: the dtype's): relative
    to the tangent part, down to the rounding of the projection (the part of a gradient along sum q, which the
    constraint removes, can exceed its tangent part by many orders, and the tangent part is then known only to
    that rounding;
    LockFrame projects in float64 before a float32 solve and passes the float64 projection's own
    rounding as floor (B,), 256 eps64 |rhs before projection|). Iterates in the dtype of rhs; inner
    products and norms in float64. x0: a starting point (e.g. the last solution of a similar system);
    the target stays relative to |P rhs|, so a warm start changes the work, not the accuracy. eps: 256 is met
    by any solve; in float32 the true residual goes on falling to ~3e-6 of |rhs|, reached at eps = 16 (md.py). Returns the solution and the number of operator applications."""
    r = _proj(rhs)
    nrm = lambda v: _dot(v, v).sqrt()
    target = torch.maximum(tol * nrm(r), eps * torch.finfo(r.dtype).eps * nrm(rhs))
    if floor is not None:
        target = torch.maximum(target, floor)
    x, used = torch.zeros_like(r), 0
    if bool((nrm(r) <= target).all()):
        return x, 0                                  # zero already meets the target: no start needed
    if x0 is not None and bool(x0.abs().max() > 0):
        x0 = _proj(x0.to(r.dtype))
        r0 = r - _proj(op(x0))
        used = 1
        keep = (nrm(r0) < nrm(r))[:, None, None]     # per column: the start only where it beats zero
        x, r = torch.where(keep, x0, x), torch.where(keep, r0, r)
    if bool((nrm(r) <= target).all()):
        return x, used
    z = _proj(dinv * r)
    p = z
    rz = _dot(r, z)

    def safe(a, b):
        return torch.where(b != 0, a / torch.where(b != 0, b, torch.ones_like(b)), torch.zeros_like(a))
    for it in range(1, maxit + 1):
        Ap = _proj(op(p))
        alpha = safe(rz, _dot(p, Ap)).to(r.dtype)
        x = x + alpha[:, None, None] * p
        r = r - alpha[:, None, None] * Ap
        if bool((nrm(r) <= target).all()):
            return x, it + used
        z = _proj(dinv * r)
        rz, rz0 = _dot(r, z), rz
        p = z + safe(rz, rz0).to(r.dtype)[:, None, None] * p
    raise PcgError(f"pcg did not converge in {maxit} iterations "
                   f"(residual / target {float((nrm(r) / target).max()):.2e})")


class _Inverse(torch.autograd.Function):
    """z = M^-1 P r with a detached operator; its backward is the same (symmetric) solve, so it can be
    differentiated again. first: the solver of this forward value, if not solver (the backward's)."""

    @staticmethod
    def forward(ctx, r, solver, first=None):
        ctx.solver = solver
        return (first or solver)(r)

    @staticmethod
    def backward(ctx, g):
        return _Inverse.apply(g, ctx.solver), None, None


class _ImplicitStep(torch.autograd.Function):
    """Forward 0 (the solve's residual, below tol), backward the constrained solve: y* - this(residual)
    carries the implicit derivative without spending a forward solve on a correction of order tol.
    first solves that backward, solver the derivatives of its result."""

    @staticmethod
    def forward(ctx, r, solver, first):
        ctx.solver, ctx.first = solver, first
        return torch.zeros_like(r)

    @staticmethod
    def backward(ctx, g):
        return _Inverse.apply(g, ctx.solver, ctx.first), None, None


class LockFrame:
    """One geometry: parameters, exact electrostatics, the two columns, a, m, k, energies and forces."""

    def __init__(self, model, x, cell, Z, boundary, tol=1e-12, level=0, pairs=None, verify_pairs=True,
                 es_dtype=torch.float64, warm=None, stationary_tol=1e-2, z=None, es_tol=None, eps=256, smear=None):
        self.eps = eps
        self.model, self.x, self.bd, self.tol = model, x, boundary, tol
        self.cached_z = z is not None                 # parameters from cached trunk inputs: d/dx misses dz/dx
        self.warm, self._adjoints = warm, 0
        self.stationary_tol, self._stationary = stationary_tol, False
        self.cell = cell = torch.as_tensor(cell, dtype=x.dtype, device=x.device)
        boundary.check(x.detach().cpu().numpy(), cell.detach().cpu().numpy())
        P = model.parameters_of(x, cell, Z, level, pairs, verify_pairs, z)    # network dtype
        self.cdt = cdt = es_dtype or P["chi"].dtype      # the operator's dtype; geometry and sums: x.dtype
        self.P = P = {k: (v.to(cdt) if v.is_floating_point() else v) for k, v in P.items()}
        rcut_es, tol_es = model.es_split(es_tol)
        self.slab = S = Slab(x, cell, P["sigma"], boundary, rcut_A=rcut_es, tol=tol_es, pairs=pairs,
                             neighbor_backend=model.neighbor_backend, verify=verify_pairs, dtype=cdt)
        self.n = len(x)
        bvec = torch.cat([P["chi"], P["zeta"].T.reshape(-1)]).to(x.dtype) + S.barrier_potential()
        self.rhs = torch.stack([bvec, S.gate_potential()])                  # neutral, one electron; x.dtype
        self.e_g = S.gate_self()
        sig = P["sigma"]
        deg = torch.zeros_like(P["eta"]).index_add(0, P["bi"], P["kappa"] * (P["bi"] != P["bj"]))   # no self-image bonds
        dq = P["eta"] + deg + HA / (sig * math.sqrt(math.pi))
        dp = torch.diagonal(P["K"], dim1=1, dim2=2).T + HA / (6 * math.sqrt(math.pi) * sig ** 3)
        self.dinv = (1 / torch.cat([dq[None], dp], 0)).detach()[None]       # (1, 4, N)
        self.iterations = 0
        self.filling = None
        if model.filling:                                # the filling mode's bands and solver
            T = model.filling["smear"][int(level)] if smear is None else float(smear)
            if not T > 0:
                raise ValueError("smear: an electronic temperature > 0 (eV)")
            self.filling = FillFrame(self, *model.bands(P, x, cell, Z, pairs, verify_pairs), T)
        elif smear is not None:
            raise ValueError("smear: of a lock that fills bands")

    # ---- operator -----------------------------------------------------------------------------------
    def H(self, Y):
        P = self.P
        q, p = Y[:, 0], Y[:, 1:]
        i, j = P["bi"], P["bj"]
        hq = P["eta"] * q + torch.zeros_like(q).index_add(1, i, P["kappa"] * (q[:, i] - q[:, j]))
        hp = torch.einsum("nab,kbn->kan", P["K"], p)
        return torch.cat([hq[:, None], hp], 1)

    def M(self, Y):
        """(C + H) on columns (B, 4, N)."""
        return self.slab.apply(Y.reshape(len(Y), -1)).reshape(Y.shape) + self.H(Y)

    def _solver(self, r, key=None, tol=None):
        """M^-1 P r: projected in float64, solved in the operator's dtype (no further than the rounding of
        that projection), returned in that of r. key: the slot of self.warm to start from and store to.
        tol: if not self.tol."""
        with torch.no_grad():
            r64 = r.detach().double()
            floor = 256 * torch.finfo(torch.float64).eps * _dot(r64, r64).sqrt()
            x0 = None
            if self.warm is not None and key is not None:
                x0 = self.warm.get(key)
                if x0 is not None and (x0.shape != r.shape or x0.device != r.device):
                    x0 = None
            z, it = pcg(self.M, _proj(r64).to(self.cdt), self.dinv, self.tol if tol is None else tol,
                        floor=floor, x0=x0, eps=self.eps)
            if self.warm is not None and key is not None:
                self.warm[key] = z.detach().clone()
        self.iterations += it
        return z.to(r.dtype)

    def _adjoint(self, r):
        """The solves of backward passes, numbered in the order they run (the same at every training step
        of a frame), each warm-started from its own last solution."""
        key = f"adjoint{self._adjoints}"
        self._adjoints += 1
        return self._solver(r, key)

    def _first(self, r):
        """The implicit step's backward solve: in stationary_grad to stationary_tol and from zero (its
        right-hand side is new noise at every step), else as _adjoint."""
        if self._stationary:
            self._adjoints += 1                      # the other solves keep their slots
            return self._solver(r, None, max(self.tol, self.stationary_tol))
        return self._adjoint(r)

    def stationary_grad(self, outputs, inputs, **kw):
        """torch.autograd.grad(outputs, inputs, **kw) for outputs that are stationary in the columns (a, m,
        k, E, Omega of this frame), e.g. grad(m, x, create_graph=True) for a loss on forces through
        implicit columns. The backward of the implicit step then solves
        M z = P g with g = d(quantity) / dY, whose tangent part is the columns' own residual (by
        stationarity): z is of the order of that residual, and a relative error stationary_tol in it
        changes the gradient by stationary_tol times the residual. The solves of the derivatives of this
        gradient (its double backward, run later), whose right-hand sides are not small, keep tol. Only for
        outputs stationary in the columns (not for losses on the columns themselves, nor for derivatives
        of gradients); the loose solve applies to this one call."""
        old, self._stationary = self._stationary, True
        try:
            return torch.autograd.grad(outputs, inputs, **kw)
        finally:
            self._stationary = old

    def _residual(self, Y):
        """P (M Y + rhs), summed and projected in the geometry dtype, in the operator's dtype."""
        return _proj(self.M(Y).to(self.rhs.dtype) + self.rhs.reshape(2, 4, self.n)).to(self.cdt)

    def _quadratic_only(self):
        if self.filling is not None:
            raise ValueError("this lock fills bands: its E*(n) has no columns and no a, m, k (LockFrame.states)")

    # ---- either mode ---------------------------------------------------------------------------------
    def states(self, mu=None, nx=None, start=None, tol=1e-8, series=None):
        """The states at given mu or given extra electrons nx (a number or a sequence: rows), in either mode: dict of
        energy (rows; the grand potential at given mu, E* at given nx; with a graph in x whose first derivatives are
        exact), E (E*, no graph), n, mu, Y (rows, 4, N: extra electrons and dipoles), residual, start (for a next call
        at a similar geometry) and state (filling mode: filling.State). tol, start, series: of the filling mode's solver
        (filling.FillFrame.solve; behind a resistance the energy is E* at the n found); the quadratic mode solves to
        the frame's tol from its warm starts."""
        if (mu is None) == (nx is None):
            raise ValueError("give mu or nx")
        want = torch.atleast_1d(torch.as_tensor(mu if nx is None else nx, dtype=self.rhs.dtype, device=self.rhs.device))
        if self.filling is None:
            if series is not None:
                raise ValueError("series: of the filling mode")
            Y = self.solve()
            a, m, k = self.amk(Y)
            if nx is None:
                e, n = self.grand(a, m, k, want)
            else:
                e, n = self.canonical(a, m, k, want), want
            a, m, k, n = (v.detach() for v in (a, m, k, n))
            res, Y = self.residual(Y), Y.detach().to(self.rhs.dtype)
            return dict(energy=e, E=self.canonical(a, m, k, n), n=n, mu=m + k * n, Y=Y[0] + n[:, None, None] * Y[1],
                        residual=res, start=None, state=None)
        f = self.filling
        st = f.solve(**{"mu" if nx is None else "n": want}, series=series, start=start, tol=tol)
        e = f.lagrangian(st.u, st.p, st.lam, st.n)
        Y = f.columns(st).detach()
        n = Y[:, 0].sum(1) if st.n is None else st.n
        lam = st.lam.detach()
        return dict(energy=e, E=e.detach() + (lam * n if st.n is None else 0.), n=n, mu=lam, Y=Y, residual=st.residual,
                    start=(st.u.detach(), st.p.detach()), state=st)

    def long_range(self, smooth_A, neutral=None, tol=1e-8):
        """The long-range part of the neutral film's electrostatic energy (eV), in either mode: the energy of the lock's own
        charges and dipoles at n = 0, y0, each atom's Gaussian widened to the standard deviation smooth_A (A), less every
        atom's energy with itself. Two charges interact as erf(r / (2 smooth_A)) / r under the frame's boundary (Slab,
        smooth_A); across a vacuum thinner than about 5 smooth_A the tails also reach the next image of the film, by an amount
        that belongs to this height of the cell. A scalar whose first derivatives in x are exact: y0 is not stationary for it,
        so what x does through y0 comes from one linear solve with the lock's operator; the same solve takes the first order of
        y0's residual off the energy. neutral, if at hand: the columns of solve(), or in the filling mode the FillFrame (its temperature is that of
        y0) and its state at n = 0, one row. tol: of the solves made here in the filling mode, the state's (as
        filling.FillFrame.solve) and the linear one's (relative); the quadratic mode's are the frame's."""
        f = self.filling
        if f is None:
            Y = (self.solve() if neutral is None else neutral)[:1].detach().to(self.rhs.dtype)
        else:
            f, st = (f, f.solve(n=self.rhs.new_zeros(1), tol=tol)) if neutral is None else neutral
            Y = f.columns(st)                            # (at fixed levels st.u: the bands still follow x)
        S = Slab(self.x, self.cell, self.P["sigma"], self.bd, dtype=self.rhs.dtype, smooth_A=smooth_A)
        w = smooth_A / ANG
        own = HA / (math.sqrt(math.pi) * w) * Y.new_tensor([1.] + 3 * [1 / (6 * w * w)])[:, None]
        e = S.energy(Y.reshape(1, -1))[0] - .5 * (own * Y[0].square()).sum()
        with torch.no_grad():                            # de / dY
            g = S.apply(Y.reshape(1, -1)).reshape(Y.shape) - own * Y
        if f is None:                                    # dY = -M^-1 dr along sum q = 0, r the residual, M symmetric
            r = _proj(self.M(Y.to(self.cdt)).to(self.rhs.dtype) + self.rhs.reshape(2, 4, self.n)[:1])
            return e - (self._solver(g, "long_range") * r).sum()
        with torch.enable_grad():
            s = f.implicit(st, f.dnu(st.u.detach()).detach() * g[:, 0], g[:, 1:], tol=tol)
        return e + (s if torch.is_grad_enabled() else s.detach())

    # ---- columns and the quadratic E*(n) -------------------------------------------------------------
    def solve(self, implicit=False):
        """Columns Y (2, 4, N): neutral (sum q = 0) and one extra electron (sum q = 1). With implicit,
        they carry the exact derivative in x and the parameters (for losses on columns or forces)."""
        self._quadratic_only()
        n = self.n
        Yp = torch.zeros(2, 4, n, dtype=self.cdt, device=self.rhs.device)
        Yp[1, 0] = 1 / n
        with torch.no_grad():
            Y = Yp - self._solver(self._residual(Yp), "forward")
        self.Y_det = Y
        if implicit:
            Y = Y - _ImplicitStep.apply(self._residual(Y), self._adjoint, self._first)
        return Y

    def amk(self, Y):
        """a, m, k from the columns (stationary in them: exact gradients at fixed columns), accumulated in
        the geometry dtype."""
        self._quadratic_only()
        rhs = self.rhs.reshape(2, 4, self.n)
        MY = self.M(Y).to(rhs.dtype)
        Y = Y.to(rhs.dtype)
        a = .5 * (Y[0] * MY[0]).sum() + (rhs[0] * Y[0]).sum()
        m = (Y[0] * MY[1]).sum() + (rhs[0] * Y[1]).sum() + (rhs[1] * Y[0]).sum()
        k = (Y[1] * MY[1]).sum() + 2 * (rhs[1] * Y[1]).sum() + 2 * self.e_g
        return a, m, k

    def residual(self, Y):
        """Largest stationarity residual over the columns, |P (M y + rhs)| / |P (M y_p + rhs)| (y_p: the
        uniform particular solution the solve starts from); 0 where the numerator is within the rounding of the
        projection, 256 eps64 |M y_p + rhs| (e.g. a symmetric film of one element, whose uniform charge is the
        solution: both are rounding; a float32 operator's own rounding is larger and is not covered)."""
        Yp = torch.zeros(2, 4, self.n, dtype=self.cdt, device=self.rhs.device)
        Yp[1, 0] = 1 / self.n
        nrm = lambda R: _dot(R, R).sqrt()
        r = nrm(self._residual(Y.to(self.cdt)))
        g = self.M(Yp).to(self.rhs.dtype) + self.rhs.reshape(2, 4, self.n)
        ref, floor = nrm(_proj(g)), 256 * torch.finfo(torch.float64).eps * nrm(g)
        return float(torch.where(r <= floor, torch.zeros_like(r),
                                 torch.where(ref > 0, r / ref.clamp_min(1e-300), r)).max())

    @staticmethod
    def grand(a, m, k, mu):
        nx = (mu - m) / k
        return a - (mu - m) ** 2 / (2 * k), nx

    @staticmethod
    def canonical(a, m, k, nx):
        return a + m * nx + .5 * k * nx * nx


def forces(frame, mu=None, nx=None, implicit=False, create_graph=None):
    """Forces (eV / A) at fixed mu (grand potential) or fixed extra electrons nx; one backward pass.
    implicit keeps the graph for losses on the forces (training); create_graph defaults to implicit
    (without implicit, a graph through the forces misses dy/dtheta and is wrong for training). A lock that
    fills bands: without implicit (its training: filling.FillFrame.implicit); the info then holds energy and
    states()'s other entries."""
    create_graph = implicit if create_graph is None else create_graph
    if frame.cached_z:
        raise ValueError("forces of a frame on cached trunk inputs (z) would miss the path through the trunk: "
                         "build the frame without z, or add (dz/dx)^T d/dz (training.grads_xz)")
    if frame.filling is not None:
        if create_graph:
            raise ValueError("a lock that fills bands: losses on forces go through filling.FillFrame.implicit")
        s = frame.states(mu=mu, nx=nx)
        if len(s["energy"]) != 1:
            raise ValueError("forces: of one state (several: LockFrame.states, one gradient per entry of its energy)")
        F, = torch.autograd.grad(s["energy"].sum(), frame.x)
        return -F, dict(s, energy=s["energy"].detach()[0])
    Y = frame.solve(implicit=implicit)
    a, m, k = frame.amk(Y if implicit else Y.detach())
    if mu is not None:
        e, _ = LockFrame.grand(a, m, k, mu)
    else:
        e = LockFrame.canonical(a, m, k, nx)
    F, = frame.stationary_grad(e, frame.x, create_graph=create_graph)   # e is stationary in the columns
    return -F, dict(energy=e, a=a, m=m, k=k, Y=Y)


def read_checkpoint(path, device=None):
    """A checkpoint and the sha256 of the very bytes it was read from (a training may replace the file at any time)."""
    raw = Path(path).read_bytes()
    return torch.load(io.BytesIO(raw), map_location=device or "cpu", weights_only=False), hashlib.sha256(raw).hexdigest()


@torch.inference_mode(False)                          # the comparison with a reference needs gradients
def load_lock(path, device=None, h0_package=None):
    """A trained ChargeLock from a training checkpoint (charge_lock.training), in the network dtype it was
    trained in, frozen (no parameter gradients), in eval mode. Returns (model, checkpoint). model.file_sha256: of the file
    as read. h0_package, model.h0_check: of a kind 'h0gnn' lock, as short_range.load_short."""
    ck, sha = read_checkpoint(path, device)
    model = ChargeLock(**ck["config"]).to(device or "cpu", getattr(torch, ck.get("dtype", "float64")))
    model.load_state_dict(ck["model"])
    if model.kind == "h0gnn":                        # the rebuilt trunk's bases checked (h0_trunk docstring)
        from .h0_reference import h0_check, load_trunk
        trunk, same = load_trunk(path, ck["trunk"], model.config["h0"], device, h0_package)
        model.attach_trunk(trunk, _other_code=same is False)
    model.requires_grad_(False).eval()
    model.file_sha256 = sha
    if model.kind == "h0gnn":
        model.h0_check = h0_check(model, ck["trunk"], same, path)
    return model, ck
