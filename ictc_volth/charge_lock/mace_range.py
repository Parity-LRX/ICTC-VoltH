"""Short-range energy with the MACE architecture (short_range kind 'mace'), optionally on the H0 trunk's irreps.

The network is the MACE of the ICTC-O3-HP library (package mace_ictc, hp.create_model: equivariant messages with
harmonics up to edge_lmax, symmetric contraction of order `correlation`, F channels per degree 0..lmax, `layers`
interactions, Bessel radial functions times the polynomial cutoff), called through its ordinary forward: nothing of
it is re-implemented here. Its hidden features have natural parity (l, (-1)^l) only.

With h0 (an H0 trunk's config, as kind 'h0gnn'), the trunk's node carriers enter the hidden features after the
first interaction, degree by degree:
    h_i^(1)[c, l] += sum_w W_l[c, w] V_i^l[w] A_l   (l = 1..lmax),     h_i^(1)[c, 0] += MLP(z_i^0)[c]
z^0 the trunk's l = 0 features and V^l its (l, (-1)^l) blocks, both through the fixed map of kind 'h0gnn'
(h0_trunk.carrier_map); A_l the orthogonal change from the trunk's harmonics to the library's, from both on
fixed directions. So the H0 features take part in the following messages, in the products of order `correlation`
and in both readouts. W and the MLP's last map start at zero: at the start the network is the same MACE without
H0 (same seed). With H0 the head also sees farther (the trunk's own environment). The trunk's blocks of the other
parity (l, -(-1)^l) have no counterpart in the hidden features and are not read.

With h0['gate'] these two terms carry the weight c_i / <c>: c_i = sum over the pairs i -> j within rc of the
polynomial cutoff f(r_ij / rc), <c> its mean over the training atoms. The trunk sees
farther than rc and its norm forgets how many neighbours spoke, so without the weight an atom alone within rc has an
energy that follows features no training frame fixes; with it that energy is a constant. The inputs are bounded as well,
z^0 and each V^l by itself: x -> x / sqrt(1 + |x|^2 / b^2), b twice the largest |x| of the training atoms. The weight
does nothing for two pieces with neighbours of their own (molecules, layers) between rc and the trunk's range.

Energy: E_sr = sum_i e_i with e_i(z, x) at fixed z (z and dz/dx can be cached, short_training), so forces are
-dE/dx - (dz/dx)^T dE/dz: conservative. O(3) invariant. A level embedding (as in the other kinds) is added to the
l = 0 hidden features after the first interaction. Species: the library has weights per element, so the elements
are fixed at construction (mace['atomic_numbers']); others are refused. No reference potential.

prepare(training) selects the library's execution plan: its generated O3-HP kernels (eager, CUDA, float32, no
CUDA graphs) where they apply, else the reference path (CPU, float64); same numbers up to rounding. Call it
after the module has its device, its weights and, for inference, requires_grad_(False).

Units: angstrom, eV.
"""
from __future__ import annotations

import hashlib
import inspect
from pathlib import Path

import torch
from torch import nn

from .h0_gnn import Harmonics, _directions
from .h0_trunk import carrier_map
from .lock import envelope, mlp, plane_graph
from .short_range import ShortRange
from .slab_electrostatics import DEFAULT_NEIGHBOR_BACKEND

NB = 8                                 # the library's number of radial functions (its ModelConfig)


def library():
    """The ICTC-O3-HP package (mace_ictc with its hp entry points)."""
    try:
        import mace_ictc.hp as hp
    except ImportError as err:
        raise ImportError("short-range kind 'mace' needs the ICTC-O3-HP package (mace_ictc.hp)") from err
    return hp


def library_sha256():
    """sha256 over the library's Python and kernel sources (provenance of a checkpoint)."""
    root = Path(library().__file__).resolve().parents[1]
    h = hashlib.sha256()
    for f in sorted(p for p in root.rglob("*") if p.suffix in (".py", ".cu", ".cpp")):
        h.update(str(f.relative_to(root)).encode() + b"\0" + f.read_bytes())
    return h.hexdigest()


def basis_change(harm, l):
    """Orthogonal A (2l + 1, 2l + 1) with b_lib = b_trunk A for a carrier b of degree l (rows: channels): from
    Y_lib(u) ~ Y_trunk(u) A on fixed directions, which holds for one A at every u (same irrep); checked."""
    from mace_ictc.models.ictd_irreps import direction_harmonics_all
    u = _directions(64, .29)
    with torch.no_grad():
        Yt, Yl = harm.values(l, u).double(), direction_harmonics_all(u, l)[l].double()
    A = torch.linalg.lstsq(Yt, Yl).solution
    if float((Yt @ A - Yl).abs().max()) > 1e-9 * float(Yl.abs().max()):
        raise RuntimeError(f"degree {l}: the library's harmonics are not those of the trunk in another basis")
    A = A / (A.square().sum() / (2 * l + 1)).sqrt()
    if float((A.T @ A - torch.eye(2 * l + 1, dtype=A.dtype)).abs().max()) > 1e-9:
        raise RuntimeError(f"degree {l}: the change of basis is not orthogonal")
    return A


def natural_blocks(layout, lmax):
    """Indices of the carrier blocks (l, (-1)^l), 1 <= l <= lmax, in the trunk's layout [(l, p, w)]."""
    return [k for k, (l, p, _) in enumerate(layout) if 1 <= int(l) <= lmax and int(p) == (-1) ** int(l)]


class MaceRange(ShortRange):
    """Kind 'mace' of short_range.ShortRange (same interface). F: channels per degree; layers: interactions;
    mace: dict(atomic_numbers, lmax, edge_lmax, correlation, dtype); h0: None or the trunk's config with the
    map's rank, width, widths, lmax (<= mace['lmax']) and gate (True: weight and bound of the module docstring)."""
    KINDS = ("mace",)

    def __init__(self, kind="mace", F=64, nb=NB, rc=6., channels=8, layers=2, zmax=100, avg_neighbors=24., levels=1,
                 e_ref=None, neighbor_backend=DEFAULT_NEIGHBOR_BACKEND, h0=None, mace=None,
                 level_names=None):
        super().__init__(kind, F, nb, rc, channels, layers, zmax, avg_neighbors, levels, e_ref, neighbor_backend, h0,
                         level_names)
        mace = dict(dict(lmax=3, edge_lmax=3, correlation=3, dtype="float32"), **(mace or {}))
        if not mace.get("atomic_numbers"):
            raise ValueError("kind 'mace' needs mace['atomic_numbers'], the elements it is built for")
        mace["atomic_numbers"] = sorted(int(z) for z in mace["atomic_numbers"])
        if nb != NB:
            raise ValueError(f"kind 'mace' has {NB} radial functions (the library's), got nb = {nb}")
        if layers < 2 and h0 is not None:
            raise ValueError("H0 features enter after the first interaction: layers >= 2")
        self.config["mace"] = mace
        self.lmax = int(mace["lmax"])
        hp = library()
        self.core = hp.create_model(channels=F, lmax=self.lmax, edge_lmax=int(mace["edge_lmax"]),
                                    num_interactions=layers, correlation=int(mace["correlation"]),
                                    atomic_numbers=tuple(mace["atomic_numbers"]), cutoff=float(rc),
                                    avg_num_neighbors=float(avg_neighbors), device="cpu",
                                    dtype=getattr(torch, mace["dtype"]))
        self.core.assume_edges_within_radius = True   # the graph below holds the pairs with r < rc only
        del self.emb                                  # the library embeds the elements
        self.plan = None
        self.gated = h0 is not None and bool(h0.get("gate", False))
        if h0 is None:
            return
        lay = [tuple(int(u) for u in b) for b in h0["layout"]]
        L, K, W = int(h0["lmax"]), int(h0["rank"]), int(h0["width"])
        self.h0_select = natural_blocks(lay, L)
        self.h0_blocks = [lay[k] for k in self.h0_select]
        self.h0_widths = [int(w) for w in h0["widths"]]
        hd = int(h0["dim"]) - sum(w * (w + 1) // 2 for _, _, w in lay)
        if (not 1 <= L <= self.lmax or [l for l, _, _ in self.h0_blocks] != list(range(1, L + 1))
                or len(self.h0_widths) != L or any(not 0 < w <= W for w in self.h0_widths) or not 0 < K <= hd):
            raise ValueError(f"kind 'mace' on H0: lmax in 1..{self.lmax} with one natural-parity block per degree, "
                             f"one width per block in 1..width, rank in 1..{hd}")
        self._trunk = None
        self.register_buffer("feat_mean", torch.zeros(hd))
        self.register_buffer("feat_scale", torch.ones(hd))
        self.register_buffer("proj", torch.zeros(hd, K))
        self.register_buffer("cproj", torch.zeros(L, self.h0_blocks[0][2], W))
        if self.gated:                                 # set by fit_gate; nan until then
            self.register_buffer("gate_mean", torch.full((), float("nan")))
            self.register_buffer("bound2", torch.full((L + 1,), float("nan")))
        rng = torch.get_rng_state()                    # the rest is built alike with and without H0
        self.inp_s = mlp(K, F, F)
        self.inp_v = nn.ModuleList(nn.Linear(w, F, bias=False) for w in self.h0_widths)
        torch.set_rng_state(rng)
        with torch.no_grad():
            for p in self.zero_weights():
                p.zero_()

    def zero_weights(self):
        """The weights that start at zero: with them the network does not see the H0 features."""
        return [self.inp_s[-1].weight, self.inp_s[-1].bias] + [m.weight for m in self.inp_v]

    # ---- the H0 trunk ----
    def attach_trunk(self, trunk, *, _other_code=False):
        super().attach_trunk(trunk, _other_code=_other_code)
        harm = Harmonics(trunk.spec["package"])
        for l, _, _ in self.h0_blocks:
            self.register_buffer(f"basis_{l}", basis_change(harm, l).to(self.proj.device, self.proj.dtype),
                                 persistent=False)
        return self

    def h0_inputs(self, x, cell, Z, pairs=None, verify_pairs=True):
        """z (N, rank + sum_l widths[l] (2l + 1)), h0_trunk.carrier_map of the natural-parity blocks."""
        node, blocks = self.trunk.carriers(x, cell, Z, self.neighbor_backend, pairs, verify_pairs)
        return carrier_map(node, [blocks[k] for k in self.h0_select], self.feat_mean, self.feat_scale, self.proj,
                           self.cproj, self.h0_widths)

    # ---- weight and bound of the H0 features ----
    def coordination(self, i, d, n):
        """c (n,): sum over the pairs i -> j of the polynomial cutoff of |d| / rc, in d's dtype."""
        return d.new_zeros(n).index_add(0, i, envelope(d.norm(dim=1) / self.rc))

    def h0_parts(self, z):
        """z cut into its blocks: the scalars (N, rank), then (N, widths[l], 2l + 1) for l = 1..lmax."""
        a = self.proj.shape[1]
        parts = [z[:, :a]]
        for (l, _, _), W in zip(self.h0_blocks, self.h0_widths):
            parts.append(z[:, a:a + W * (2 * l + 1)].reshape(-1, W, 2 * l + 1))
            a += W * (2 * l + 1)
        if a != z.shape[1]:
            raise ValueError(f"z of width {z.shape[1]}, expected {a}")
        return parts

    @torch.no_grad()
    def fit_gate(self, frames):
        """gate_mean and bound2 from the training frames [(z, x, cell, pairs)]."""
        c, top = [], 0.
        for z, x, cell, pairs in frames:
            i, _, d, _ = plane_graph(x, torch.as_tensor(cell, dtype=x.dtype, device=x.device), self.rc,
                                     self.neighbor_backend, pairs, False)
            c.append(self.coordination(i, d.double(), len(x)))
            top = torch.maximum(torch.stack([b.double().flatten(1).square().sum(1).max() for b in self.h0_parts(z)]),
                                torch.as_tensor(top, dtype=torch.float64, device=z.device))
        mean = torch.cat(c).mean()
        if not (float(mean) > 0 and bool(torch.isfinite(top).all())):
            raise ValueError(f"no pairs within {self.rc} A in the training frames, or features not finite")
        self.gate_mean.copy_(mean)
        self.bound2.copy_(torch.where(top > 0, 4 * top, torch.ones_like(top)))   # (a block that is zero throughout)

    # ---- the network ----
    def prepare(self, training=False, policy=None):
        """The library's execution plan (module docstring; policy None: 'generated' on CUDA in float32, else
        'reference'); returns its report."""
        p = next(self.core.parameters())
        policy = policy or ("generated" if p.is_cuda and p.dtype == torch.float32 else "reference")
        info = library().configure_model(self.core, training=training, policy=policy)
        self.plan = dict(selected=info["selected"], training=bool(training), reasons=list(info["reasons"]))
        return self.plan

    def _inject(self, z, level, weight=None):
        """What is added to the hidden features after the first interaction, (N, F (lmax + 1)^2) or None; weight (N,):
        that of the H0 features, not of the level embedding."""
        F, parts = self.F, None
        if z is not None:
            blocks = self.h0_parts(z)
            if self.gated:
                blocks = [b / (1 + b.square().sum(tuple(range(1, b.dim())), keepdim=True) / q).sqrt()
                          for b, q in zip(blocks, self.bound2.to(z.dtype))]
            parts = [self.inp_s(blocks[0])]
            for (l, _, _), V, lin in zip(self.h0_blocks, blocks[1:], self.inp_v):
                parts.append(torch.einsum("cw,nwm,mk->nck", lin.weight, V, getattr(self, f"basis_{l}")).flatten(1))
            if weight is not None:
                parts = [weight[:, None] * q for q in parts]
        if self.level_emb is not None:
            s = self.level_emb.weight[level]
            parts = [s] if parts is None else [parts[0] + s] + parts[1:]
        if parts is None:
            return None
        y = torch.cat(parts, 1)
        return torch.nn.functional.pad(y, (0, F * (self.lmax + 1) ** 2 - y.shape[1]))

    def network(self, z, Z, level, i, j, d):
        """Per-atom energies (N,) in the network's dtype, without references: z (N, K') or None, Z (N,), level (N,)
        integers, pairs i -> j with d = x_j (+ shift) - x_i. Frames may be concatenated (disjoint pairs)."""
        if self.plan is None:
            raise RuntimeError("prepare(training) selects the execution plan: call it before use")
        if (z is None) != (self.config.get("h0") is None):
            raise ValueError("z goes with a head that reads H0, and only with it")
        dt, n = next(self.core.parameters()).dtype, len(Z)
        weight = (self.coordination(i, d, n) / self.gate_mean).to(dt) if self.gated else None
        add = self._inject(None if z is None else z.to(dt), level, weight)
        if add is not None and len(self.core.interactions) == 1:
            add = add[:, :self.F]                      # a single interaction ends in scalars
        state = lambda layer, h: h + add if layer == 0 and add is not None else h
        e = self.core(d.new_zeros((n, 3), dtype=dt), Z, Z.new_zeros(n), j, i, d.new_zeros((len(i), 3), dtype=dt),
                      torch.eye(3, dtype=dt, device=d.device)[None], precomputed_edge_vec=-d.to(dt),
                      layer_state_callback=state)      # messages run j -> i: the library's vector is x_i - x_j
        return e.reshape(n)

    def energies_from_zx(self, z, x, cell, Z, level=0, pairs=None, verify_pairs=True):
        """Per-atom energies (eV, dtype of x) from z (None without H0) and the positions, references included."""
        Z = torch.as_tensor(Z, device=x.device).long()
        self._check(Z, level)
        i, j, d, _ = plane_graph(x, torch.as_tensor(cell, dtype=x.dtype, device=x.device), self.rc,
                                 self.neighbor_backend, pairs, verify_pairs)
        return self._with_ref(self.network(z, Z, torch.full_like(Z, int(level)), i, j, d), x.dtype, Z, level)

    def atom_energies(self, x, cell, Z, level=0, pairs=None, verify_pairs=True):
        z = self.h0_inputs(x, cell, Z, pairs, verify_pairs) if self.config.get("h0") is not None else None
        return self.energies_from_zx(z, x, cell, Z, level, pairs, verify_pairs)


def feature_code():
    """Source of the map from the trunk's carriers to z here, for the caches' keys (short_training)."""
    return inspect.getsource(MaceRange.h0_inputs) + inspect.getsource(natural_blocks)


def natural_map(bm, layout, lmax):
    """The part of a kind h0gnn map (short_training.h0gnn_map: blocks of degree <= lmax, both parities) that kind
    'mace' reads: the l = 0 features' and the natural-parity blocks'."""
    k = natural_blocks([b for b in layout if int(b[0]) <= lmax], lmax)
    widths = [int(bm["widths"][q]) for q in k]
    return dict(bm, cproj=bm["cproj"][k][:, :, :max(widths)], widths=widths, ev_blocks=bm["ev_blocks"][k],
                block_numerical_ranks=[int(bm["block_numerical_ranks"][q]) for q in k])
