"""Element-agnostic short-range energy: the charge-independent part of the DFT energy next to the charge lock.

  E_sr(x) = sum_i [ e_ref[level][Z_i] + eps[level, Z_i] + e_i(neighbours of i within rc) ]

A frame's energy is E_sr(x) plus the charge lock's part and the dispersion, those that were taken off its training labels
(short_training.py; at fixed n or fixed mu: md.py). Forces are -grad E_sr by autograd: conservative, one backward pass, and continuous: the polynomial
cutoff (lock.envelope) and its first two derivatives vanish at rc, and the Bessel functions vanish there too,
so a neighbour crossing rc changes the energy by O(delta^3) or less and the force by O(delta^2) (no norm of a
vector that can vanish).

Readouts of the local environment (kind):
  moments (default)  moment invariants up to third order (MTP-like, correlation order 3). Radial channels
                     c of every neighbour j, R_c(r_ij; Z_i, Z_j) = env(r) sum_n B_n(r) W_nc(Z_i, Z_j), with W
                     from an MLP of the two element embeddings (no table of element pairs); moments
                     M_p[c] = sum_j R_c u_ij^(x)p, the symmetric tensor powers p = 0..3 of the unit vector
                     (scaled so that <M_p[c], M_p[c']> = sum_jk R_c R_c' (u_ij . u_ik)^p); per atom
                       e_i = u(h_i) . M_0 + v(h_i) . G + M_0 . A(h_i) G,   G = (<M_p[c], M_p[c']>)_{c <= c', p}
                     two-body, three-body (radial and angular) and cubic terms, u, v, A linear in h_i, the
                     centre's element embedding plus the level's.
  painn              the charge lock's equivariant message passing (lock.Interaction) and an MLP per atom.
  h0                 read out of a trained H0 decoder's geometry trunk (h0_trunk.H0Trunk, frozen): its O(3)
                     invariants f_i, standardized and projected on a fixed basis (h0['rank'] columns, e.g.
                     the leading principal components of the training atoms' features, whitened or not;
                     buffers set by set_feature_map), z_i = ((f_i - mean) / scale) @ proj, then an MLP per
                     atom (F wide,
                     `layers` linear maps before the output) on z_i plus the centre's element and level
                     embeddings; rc is the trunk's environment cutoff. With the projection fixed, the energy
                     is a function of z alone (energies_from_z): a training can cache z and dz/dx per frame.
                     The trunk is not a submodule (its precision is its own): attach_trunk, saved apart by
                     the training (checkpoint 'trunk', with the bases it was trained with) and rebuilt by
                     load_short, which checks the rebuilt bases. Its caveats (a graph-wide normalization if its
                     norm is 'graph', fixed species, machine-dependent bases) are h0_trunk's.
  h0gnn              the same trunk's equivariant node carriers up to h0['lmax'] (h0_trunk.carriers) and one
                     equivariant interaction on them (h0_gnn.CarrierInteraction, cutoff rc, `channels` per
                     block inside, then an MLP per atom on its invariants). Fixed input map (buffers,
                     set_feature_map): the l = 0 features standardized and projected (h0['rank'] columns) and
                     each block's channels mixed (h0['widths'][k] of them, at most h0['width']: the training
                     keeps no more than the block's numerical rank; all h0['width'] if 'widths' is absent;
                     cproj, no shift: equivariant); z_i is their concatenation (h0_trunk.carrier_map). The
                     energy is a function of z and of the positions (the interaction's edges:
                     energies_from_zx), so a training caches z and dz/dx and adds the explicit position
                     derivative. Receptive field: the trunk's plus rc.
  mace               MACE from the ICTC-O3-HP library, optionally with the same trunk's node carriers added to its
                     hidden features (mace_range.MaceRange, a subclass; make_short builds either class). With
                     them it is the head used for MD, next to a lock that reads no H0 (lock kind 'mpnn').
Element embeddings are indexed by atomic number; no element, pair, sign or position is special. Elements
not in the training set at the requested level are refused once the model is trained (mark_trained, per
level and element: eps and e_ref are per level). No reference potential (no
ZBL): repulsion at short distances is what the training data cover. The graph is periodic in the slab
plane only (lock.plane_graph): the vacuum along c must exceed rc.

Precision: geometry, the per-atom energies' sum and e_ref in the positions' dtype (float64); the network
in its parameter dtype. e_ref, per level either one value for every element or {Z: value} (eV per atom; a
data-set statistic set at training, e.g. a least-squares fit to the compositions), is a float64 constant of
the config, so that the network's parameters stay of order one.

Units: angstrom, eV.
"""
from __future__ import annotations

import math
from functools import lru_cache
from itertools import combinations_with_replacement

import torch
from torch import nn

from .h0_gnn import CarrierInteraction, Harmonics
from .h0_trunk import carrier_map, check_trunk, env_cutoff
from .lock import Interaction, bessel, envelope, mlp, plane_graph, read_checkpoint
from .slab_electrostatics import DEFAULT_NEIGHBOR_BACKEND
from .theory import check_names

DIMS = (1, 3, 6, 10)                 # components of the symmetric tensor powers p = 0, 1, 2, 3


@lru_cache(maxsize=8)
def _sym_powers(device):
    """Index triples into [1, u_x, u_y, u_z] and scales sqrt(multiplicity) of the symmetric power
    components, orders 0..3 (one product of three factors each, padded with the constant 1)."""
    axes, scale = [], []
    for p in range(len(DIMS)):
        for t in combinations_with_replacement((1, 2, 3), p):
            axes.append(t + (0,) * (len(DIMS) - 1 - p))
            scale.append(math.sqrt(math.factorial(p) / math.prod(math.factorial(t.count(a)) for a in (1, 2, 3))))
    return (torch.tensor(axes, dtype=torch.long, device=device).T.contiguous(),
            torch.tensor(scale, dtype=torch.float64, device=device))


class ShortRange(nn.Module):
    KINDS = ("moments", "painn", "h0", "h0gnn")
    H0_KINDS = ("h0", "h0gnn")

    def __init__(self, kind="moments", F=32, nb=8, rc=6., channels=8, layers=2, zmax=100, avg_neighbors=24.,
                 levels=1, e_ref=None, neighbor_backend=DEFAULT_NEIGHBOR_BACKEND, h0=None, level_names=None):
        super().__init__()
        if kind not in self.KINDS:
            raise ValueError(f"kind must be one of {self.KINDS}")
        e_ref = [0.] * levels if e_ref is None else [({str(int(z)): float(u) for z, u in v.items()}
                                                        if isinstance(v, dict) else float(v)) for v in e_ref]
        if len(e_ref) != levels:
            raise ValueError("e_ref needs one entry per level")
        if (kind in self.H0_KINDS) != (h0 is not None) and kind != "mace":        # kind 'mace': with or without
            raise ValueError("h0 (the trunk's config, H0Trunk.config()) goes with the kinds 'h0', 'h0gnn' and "
                             "'mace' and only with them")
        if kind == "h0":
            rc = env_cutoff(h0["spec"])
            if layers < 1:
                raise ValueError("kind 'h0' needs layers >= 1")
        # every constructor argument, for checkpoints
        self.config = dict(kind=kind, F=F, nb=nb, rc=rc, channels=channels, layers=layers, zmax=zmax,
                           avg_neighbors=avg_neighbors, levels=levels, e_ref=e_ref, neighbor_backend=neighbor_backend)
        if h0 is not None:
            self.config["h0"] = h0
        if level_names is not None:                  # (absent: a model from before the names, theory.LEGACY)
            self.config["level_names"] = check_names(levels, level_names)
        self.kind, self.F, self.nb, self.rc, self.C = kind, F, nb, rc, channels
        self.levels, self.e_ref = levels, e_ref
        self.inv_nn = 1 / avg_neighbors
        self.neighbor_backend = neighbor_backend
        self.emb = nn.Embedding(zmax + 1, F)
        self.register_buffer("trained", torch.zeros(levels, zmax + 1, dtype=torch.bool))
        nan = float("nan")
        self._ref = [[v.get(str(z), nan) for z in range(zmax + 1)] if isinstance(v, dict) else [v] * (zmax + 1)
                     for v in e_ref]
        self.level_emb = nn.Embedding(levels, F) if levels > 1 else None
        if self.level_emb is not None:
            with torch.no_grad():
                self.level_emb.weight.mul_(.1)
        self.eps = nn.Parameter(torch.zeros(levels, zmax + 1))       # per element and level, eV per atom
        if kind == "moments":
            C = channels
            P = len(DIMS) * C * (C + 1) // 2
            self.pair = mlp(2 * F, F, nb * C)
            self.u = nn.Linear(F, C)
            self.v = nn.Linear(F, P)
            self.A = nn.Linear(F, C * P)
            with torch.no_grad():
                for lin in (self.u, self.v, self.A):
                    lin.weight.mul_(.1)
                    lin.bias.zero_()
        elif kind == "h0gnn":
            lay = [tuple(int(u) for u in b) for b in h0["layout"] if int(b[0]) <= int(h0["lmax"])]
            hd = int(h0["dim"]) - sum(w * (w + 1) // 2 for _, _, w in (tuple(b) for b in h0["layout"]))
            K, W = int(h0["rank"]), int(h0["width"])
            widths = [int(w) for w in h0.get("widths", [W] * len(lay))]
            if (not lay or len({w for _, _, w in lay}) != 1 or not 0 < K <= hd or not 0 < W <= lay[0][2]
                    or layers < 1 or len(widths) != len(lay) or any(not 0 < w <= W for w in widths)):
                raise ValueError(f"kind 'h0gnn': rank in 1..{hd}, width in 1..carrier channels, widths (one per "
                                 f"block of degree <= lmax) in 1..width, lmax >= 1, layers >= 1")
            self.h0_blocks = lay
            self.h0_widths = widths
            self._trunk = None
            self.register_buffer("feat_mean", torch.zeros(hd))
            self.register_buffer("feat_scale", torch.ones(hd))
            self.register_buffer("proj", torch.zeros(hd, K))
            self.register_buffer("cproj", torch.zeros(len(lay), lay[0][2], W))
            self.inp_s = nn.Linear(K, F)
            self.gnn = CarrierInteraction([(l, p) for l, p, _ in lay], widths, channels, F, nb, rc, int(h0["lmax"]),
                                          self.inv_nn)
            self.inp = nn.Linear(self.gnn.out_dim, F)
            self.hidden = nn.ModuleList(nn.Linear(F, F) for _ in range(layers - 1))
            self.out = nn.Linear(F, 1)
            with torch.no_grad():
                self.out.weight.zero_()
                self.out.bias.zero_()
        elif kind == "h0":
            D, K = int(h0["dim"]), int(h0["rank"])
            self._trunk = None
            self.register_buffer("feat_mean", torch.zeros(D))
            self.register_buffer("feat_scale", torch.ones(D))
            self.register_buffer("proj", torch.zeros(D, K))
            self.inp = nn.Linear(K, F)
            self.hidden = nn.ModuleList(nn.Linear(F, F) for _ in range(layers - 1))
            self.out = nn.Linear(F, 1)
            with torch.no_grad():
                self.out.weight.zero_()
                self.out.bias.zero_()
        elif kind == "painn":
            self.blocks = nn.ModuleList(Interaction(F, nb, self.inv_nn) for _ in range(layers))
            self.out = mlp(F, F, 1, .1)

    def attach_trunk(self, trunk, *, _other_code=False):
        """The frozen H0 trunk of a head that reads one (kinds 'h0', 'h0gnn', 'mace' with h0): an
        h0_trunk.H0Trunk with the config the head was built with. _other_code: its decoder code may be another; only
        for h0_reference, which compares the results."""
        if self.config.get("h0") is None:
            raise ValueError("only a head built with an H0 config reads an H0 trunk")
        check_trunk(self.config["h0"], trunk, "head", _other_code)
        self._trunk = trunk
        if self.kind == "h0gnn":                     # harmonics and CG tensors in the trunk's basis
            self.gnn.set_harmonics(Harmonics(trunk.spec["package"]))
        return self

    def zero_weights(self):
        """The output weights of the kinds 'h0', 'h0gnn', zero at the start (the training's cached-vs-live check
        sets them at random)."""
        return [self.out.weight, self.out.bias]

    @property
    def trunk(self):
        if self.config.get("h0") is None or self._trunk is None:
            raise RuntimeError("no H0 trunk attached (attach_trunk)")
        return self._trunk

    def set_feature_map(self, mean, scale, proj, cproj=None):
        """The fixed map of the trunk's features to the head's input: standardization (training-set mean and
        spread, scale > 0) and the projection (dim, rank); kind 'h0gnn': of the l = 0 features, and cproj
        (blocks, w, width), each carrier block's channel map (its first h0['widths'][k] columns are read)."""
        mean, scale, proj = (torch.as_tensor(u) for u in (mean, scale, proj))
        if (mean.shape != self.feat_mean.shape or scale.shape != self.feat_scale.shape
                or proj.shape != self.proj.shape or not bool((scale > 0).all())):
            raise ValueError("feature mean and scale: one positive scale per feature; projection (dim, rank)")
        if (self.kind != "h0") != (cproj is not None) or (
                cproj is not None and torch.as_tensor(cproj).shape != self.cproj.shape):
            raise ValueError("cproj (blocks, w, width) goes with kinds 'h0gnn' and 'mace' and only with them")
        with torch.no_grad():
            self.feat_mean.copy_(mean)
            self.feat_scale.copy_(scale)
            self.proj.copy_(proj)
            if cproj is not None:
                self.cproj.copy_(torch.as_tensor(cproj))

    def h0_inputs(self, x, cell, Z, pairs=None, verify_pairs=True):
        """z in the network's dtype, differentiable in x: (N, rank) for kind 'h0'; for 'h0gnn' (N, rank +
        sum_k widths[k] (2 l_k + 1)), h0_trunk.carrier_map."""
        cdt = self.inp.weight.dtype
        if self.kind == "h0gnn":
            node, blocks = self.trunk.carriers(x, cell, Z, self.neighbor_backend, pairs, verify_pairs,
                                               self.config["h0"]["lmax"])
            return carrier_map(node, blocks, self.feat_mean, self.feat_scale, self.proj.to(cdt), self.cproj,
                               self.h0_widths)
        f = self.trunk.features(x, cell, Z, self.neighbor_backend, pairs, verify_pairs)
        return ((f.to(cdt) - self.feat_mean) / self.feat_scale) @ self.proj

    def energies_from_zx(self, z, x, cell, Z, level=0, pairs=None, verify_pairs=True):
        """Per-atom energies (eV, dtype of x) of a kind 'h0gnn' head from its input z (h0_inputs) and the
        positions (the interaction's edges within rc), e_ref and eps included."""
        Z = torch.as_tensor(Z, device=x.device).long()
        self._check(Z, level)
        cdt = self.inp.weight.dtype
        z = z.to(cdt)
        K = self.proj.shape[1]
        h = self.inp_s(z[:, :K]) + self.emb(Z)
        if self.level_emb is not None:
            h = h + self.level_emb.weight[int(level)]
        h = torch.nn.functional.silu(h)
        V, a = {}, K
        for (l, p, _), W in zip(self.h0_blocks, self.h0_widths):
            V[(l, p)] = z[:, a:a + W * (2 * l + 1)].view(-1, W, 2 * l + 1)
            a += W * (2 * l + 1)
        if a != z.shape[1]:
            raise ValueError(f"z of width {z.shape[1]}, expected {a}")
        cell = torch.as_tensor(cell, dtype=x.dtype, device=x.device)
        i, j, d, r = plane_graph(x, cell, self.rc, self.neighbor_backend, pairs, verify_pairs)
        y = torch.nn.functional.silu(self.inp(self.gnn(h, V, i, j, d, r)))
        for lin in self.hidden:
            y = torch.nn.functional.silu(lin(y))
        return self._with_ref(self.out(y)[:, 0], x.dtype, Z, level)

    def energies_from_z(self, z, Z, level=0, dtype=torch.float64):
        """Per-atom energies (eV, dtype) from the head's input z (kind 'h0'), e_ref and eps included."""
        Z = torch.as_tensor(Z, device=z.device).long()
        self._check(Z, level)
        h = self.emb(Z)
        if self.level_emb is not None:
            h = h + self.level_emb.weight[int(level)]
        y = torch.nn.functional.silu(self.inp(z.to(self.inp.weight.dtype)) + h)
        for lin in self.hidden:
            y = torch.nn.functional.silu(lin(y))
        return self._with_ref(self.out(y)[:, 0], dtype, Z, level)

    def trunk_state(self):
        """What load_short needs to rebuild the trunk: spec, provenance, the decoder's state and the bases the
        head was trained with (the rebuilt trunk's are checked against them)."""
        return dict(spec=self.trunk.spec, source=self.trunk.source, state=self.trunk.state(),
                    bases=self.trunk.bases)

    def mark_trained(self, Z, level=None):
        """Record elements of the training set at a level (None: every level); once any is recorded, other
        (level, element) pairs are refused."""
        z = torch.as_tensor(Z).long().unique().to(self.trained.device)
        if level is None:
            self.trained[:, z] = True
        else:
            self.trained[int(level), z] = True

    def _check(self, Z, level):
        if not 0 <= int(level) < self.levels:
            raise ValueError(f"level {level} of a model with {self.levels} level(s)")
        t = self.trained[int(level)]
        if bool(self.trained.any()) and not bool(t[Z].all()):
            raise ValueError(f"elements {sorted(set(Z[~t[Z]].tolist()))} were not in the training set at level {level}")

    def atom_energies(self, x, cell, Z, level=0, pairs=None, verify_pairs=True):
        """Per-atom energies (eV, dtype of x), e_ref and eps included. pairs: as for ChargeLock.frame."""
        Z = torch.as_tensor(Z, device=x.device).long()
        self._check(Z, level)
        n = len(x)
        if self.kind == "h0":
            return self.energies_from_z(self.h0_inputs(x, cell, Z, pairs, verify_pairs), Z, level, x.dtype)
        if self.kind == "h0gnn":
            return self.energies_from_zx(self.h0_inputs(x, cell, Z, pairs, verify_pairs), x, cell, Z, level,
                                         pairs, verify_pairs)
        i, j, d, r = plane_graph(x, cell, self.rc, self.neighbor_backend, pairs, verify_pairs)   # dtype of x
        cdt = self.emb.weight.dtype                                                             # network dtype
        rhat = (d / r[:, None]).to(cdt)
        rbf = bessel(r, self.rc, self.nb).to(cdt)
        env = envelope(r / self.rc).to(cdt)
        h = self.emb(Z)
        if self.level_emb is not None:
            h = h + self.level_emb.weight[int(level)]
        if self.kind == "moments":
            C, F = self.C, self.F
            Zu, inv = torch.unique(Z, return_inverse=True)
            hu = self.emb(Zu)
            nu = len(Zu)
            pf = torch.cat([hu[:, None].expand(nu, nu, F), hu[None].expand(nu, nu, F)], -1)   # (centre, neighbour)
            W = self.pair(pf).reshape(nu, nu, self.nb, C)[inv[i], inv[j]]                   # (E, nb, C)
            R = torch.einsum("en,enc->ec", rbf, W) * env[:, None]
            axes, scale = _sym_powers(x.device)
            u4 = torch.cat([torch.ones_like(rhat[:, :1]), rhat], 1)
            Yd = u4[:, axes[0]] * u4[:, axes[1]] * u4[:, axes[2]] * scale.to(cdt)              # (E, 20)
            M = torch.zeros(n, C, Yd.shape[1], dtype=cdt, device=x.device)
            M = M.index_add(0, i, R[:, :, None] * Yd[:, None, :]) * self.inv_nn
            tr, tc = torch.triu_indices(C, C, device=x.device)
            G = torch.cat([(Mp @ Mp.transpose(1, 2))[:, tr, tc] for Mp in M.split(DIMS, 2)], 1)   # (N, P)
            M0 = M[:, :, 0]
            A = self.A(h).reshape(n, C, G.shape[1])
            e = (self.u(h) * M0).sum(-1) + (self.v(h) * G).sum(-1) + torch.einsum("nc,ncp,np->n", M0, A, G)
        else:
            s, v = h, h.new_zeros(n, self.F, 3)
            for blk in self.blocks:
                s, v = blk(s, v, i, j, rbf, env, rhat)
            e = self.out(s)[:, 0]
        return self._with_ref(e, x.dtype, Z, level)

    def _with_ref(self, e, dtype, Z, level):
        ref = torch.tensor(self._ref[int(level)], dtype=dtype, device=e.device)[Z]
        if not bool(torch.isfinite(ref).all()):
            raise ValueError(f"no reference energy at level {level} for elements {sorted(set(Z[~torch.isfinite(ref)].tolist()))}")
        return e.to(dtype) + self.eps[int(level), Z].to(dtype) + ref

    def energy(self, x, cell, Z, level=0, pairs=None, verify_pairs=True):
        return self.atom_energies(x, cell, Z, level, pairs, verify_pairs).sum()


def energy_forces(model, x, cell, Z, level=0, pairs=None, verify_pairs=True, create_graph=False):
    """E_sr and its forces -grad E_sr (eV, eV / A). create_graph for a loss on the forces."""
    if not x.requires_grad:
        x = x.detach().requires_grad_()
    E = model.energy(x, cell, Z, level, pairs, verify_pairs)
    g, = torch.autograd.grad(E, x, create_graph=create_graph)
    return E, -g


def make_short(config):
    """A ShortRange (or its kind 'mace', mace_range.MaceRange) from its constructor arguments."""
    if config.get("kind") == "mace":
        from .mace_range import MaceRange
        return MaceRange(**config)
    return ShortRange(**config)


@torch.inference_mode(False)                          # the comparison with a reference needs gradients
def load_short(path, device=None, h0_package=None):
    """A trained ShortRange from its checkpoint (charge_lock.short_training), in its training dtype, frozen,
    in eval mode. Returns (model, checkpoint). h0_package: of a head on an H0 trunk, the package whose decoder code to
    use (None: the checkpoint's); code other than the training's must reproduce the checkpoint's reference results
    (h0_reference). model.h0_check: what was found. model.file_sha256: of the file as read. model.dispersion: what was taken
    off the training labels, per level (dispersion.recorded), None in a checkpoint from before that. model.smooth_A: the lock's
    neutral energy that was taken off them is its long-range part of this width (short_training, --smooth); None, also in a
    checkpoint without the entry: the whole of it."""
    ck, sha = read_checkpoint(path, device)
    model = make_short(ck["config"]).to(device or "cpu", getattr(torch, ck.get("dtype", "float64")))
    model.load_state_dict(ck["model"])
    on_h0 = model.config.get("h0") is not None
    if on_h0:                                        # the rebuilt trunk's bases checked (h0_trunk docstring)
        from .h0_reference import h0_check, load_trunk
        trunk, same = load_trunk(path, ck["trunk"], model.config["h0"], device, h0_package)
        model.attach_trunk(trunk, _other_code=same is False)
    model.requires_grad_(False).eval()
    model.file_sha256 = sha
    model.dispersion = ck.get("dispersion")          # what its training labels were freed of (dispersion.recorded)
    model.smooth_A = ck.get("smooth_A")
    if model.kind == "mace":                         # after the weights: the plan holds what depends on them
        from .mace_range import library_sha256
        want = (ck.get("mace") or {}).get("library_sha256")
        if want != library_sha256():
            print(f"note: {path} was trained with another version of the ICTC-O3-HP library ({want})", flush=True)
        model.prepare(training=False)
    if on_h0:
        model.h0_check = h0_check(model, ck["trunk"], same, path)
    return model, ck
