"""One equivariant interaction on the H0 trunk's O(3) node carriers (kind 'h0gnn' of short_range and of lock),
and the trunk's harmonics (Harmonics; mace_range uses them too).

Inputs per atom i: h_i (F scalars: the trunk's l = 0 features through the network's input layer, plus the element
and level embeddings) and the trunk's carrier blocks V_i^(l,p) (W channels, a number per block, after the fixed
channel map; l = 1..lmax, parity p). Per block a channel linear map to C channels (X_i^(0,+) = A h_i), then over
the edges i -> j within rc (the GNN cutoff, plane graph):

  m_i^(l3,p3) = (1 / avg_neighbors) sum_j sum_paths R_path(r_ij)[c] * CG^(l1 l2 l3)(X_j^(l1,p1)[c], Y^l2(u_ij))

paths (l1, p1) x l2 -> l3 with |l1 - l2| <= l3 <= min(l1 + l2, lmax) and p3 = p1 (-1)^l2 among the blocks
((0, -) dropped: no pseudoscalar output), R_path = MLP(Bessel(r)) * envelope(r / rc) per channel; then
U_i^(l,p) = S X_i^(l,p) + m_i^(l,p) and the invariants q_i = [h_i, U_i^(0,+), (U U^T)^(l,p) / (2l + 1) upper
triangles]: Gram matrices of one block, true scalars for either parity. Two-centre couplings of i's and j's
carriers and the bond direction (also across l, through the CG); receptive field: the trunk's plus rc. The
short-range head reads q alone, the lock also the blocks U^(1,-) and U^(2,+), in Cartesian form.

Basis: the harmonics Y^l and the CG tensors are those of the trunk's package (backends.ictd_orbital: its
carriers' basis, the same process cache, so the same choice of basis within each l). The CG tensor of a path
is the invariant trilinear form, the projection of a fixed seed sum_k Y^l1(u_k) x Y^l2(v_k) x Y^l3(w_k) onto
the joint null space of the rotation generators (unique up to scale for SO(3)), normalized: covariant under
a change of basis within each l, no sign left to LAPACK; the results do not depend on the basis
choice, given carriers and harmonics in the same one. Generators: from the harmonics themselves (the
derivative of Y(R_a(t) u) at t = 0, least squares on fixed directions). q is invariant under O(3) (the
pseudoscalars of odd paths only enter Gram matrices of pseudo blocks); forces by autograd: conservative.
"""
from __future__ import annotations

import importlib
import math

import torch
from torch import nn

from .lock import bessel, envelope, mlp


def _directions(n, phase):
    """Fixed generic unit vectors (deterministic, no random generator)."""
    k = torch.arange(n, dtype=torch.float64)
    u = torch.stack([torch.sin(1.37 * k + phase), torch.cos(2.11 * k + .7 * phase + .4),
                     torch.sin(3.71 * k - phase + 1.13)], 1)
    return u / u.norm(dim=1, keepdim=True)


class Harmonics:
    """The real harmonics of a package (its backends.ictd_orbital.harmonic_values), their rotation generators
    and CG tensors, float64 on the CPU."""

    def __init__(self, package):
        self.mod = importlib.import_module(f"{package}.backends.ictd_orbital")
        self._gen, self._cg = {}, {}

    def values(self, l, d):
        """Y^l of the directions of d (E, 3), nonzero rows: (E, 2l + 1)."""
        return self.mod.harmonic_values(int(l), d, normalize=True)

    def generators(self, l):
        """L_a (a = x, y, z), (2l + 1, 2l + 1): d/dt Y(R_a(t) u) at t = 0 = L_a Y(u), R_a(t) the rotation by t
        about axis a."""
        if l not in self._gen:
            U = _directions(96, .3).requires_grad_()
            Y = self.values(l, U)
            gens = []
            for a in range(3):
                e = torch.zeros(3, dtype=torch.float64)
                e[a] = 1.
                t = torch.linalg.cross(e.expand_as(U), U.detach(), dim=1)
                dY = torch.stack([torch.autograd.grad(Y[:, m].sum(), U, retain_graph=True)[0].mul(t).sum(1)
                                  for m in range(2 * l + 1)], 1)
                LT = torch.linalg.lstsq(Y.detach(), dY).solution          # Y L^T = dY
                if float((Y.detach() @ LT - dY).abs().max()) > 1e-9:
                    raise RuntimeError(f"harmonics of degree {l}: derivative outside their span")
                gens.append(LT.T.contiguous())
            self._gen[l] = gens
        return self._gen[l]

    def coupling(self, l1, l2, l3):
        """CG (2l1 + 1, 2l2 + 1, 2l3 + 1), Frobenius norm 1: sum_ab CG_abc f_a g_b transforms as Y^l3 when f,
        g transform as Y^l1, Y^l2 (module docstring)."""
        key = (l1, l2, l3)
        if key not in self._cg:
            G = [[g.T.contiguous() for g in self.generators(l)] for l in key]      # L^T (invariance condition)
            n = [2 * l + 1 for l in key]
            eye = [torch.eye(k, dtype=torch.float64) for k in n]
            M = torch.zeros(math.prod(n), math.prod(n), dtype=torch.float64)
            for a in range(3):
                K = (torch.kron(torch.kron(G[0][a], eye[1]), eye[2]) + torch.kron(torch.kron(eye[0], G[1][a]), eye[2])
                     + torch.kron(torch.kron(eye[0], eye[1]), G[2][a]))
                M += K.T @ K
            ev, V = torch.linalg.eigh(M)
            null = V[:, ev < 1e-9 * max(1., float(ev.max()))]
            if null.shape[1] != 1:
                raise RuntimeError(f"coupling {key}: invariant space of dimension {null.shape[1]}, expected 1")
            with torch.no_grad():
                Ys = [self.values(l, _directions(7, ph)) for l, ph in zip(key, (.11, .53, .97))]
                seed = torch.einsum("ka,kb,kc->abc", *Ys).flatten()
            c = null @ (null.T @ seed)
            if float(c.norm()) < 1e-6 * float(seed.norm()):
                raise RuntimeError(f"coupling {key}: the seed has no invariant part")
            self._cg[key] = (c / c.norm()).view(*n)
        return self._cg[key]

    def cartesian(self, l):
        """The map from a carrier of degree 1 or 2 in this basis to Cartesian form: l = 1, A (3, 3) with
        v = A c a vector (R v for D^1(R) c); l = 2, G (3, 3, 5) with T = G c a symmetric traceless matrix
        (R T R^T for D^2(R) c). From the harmonics on fixed directions: Y^1(u) ~ u, Y^2(u) ~ u u^T - I / 3
        (least squares, exact for harmonics of these degrees; checked)."""
        U = _directions(64, .41)
        with torch.no_grad():
            Y = self.values(l, U)
        if l == 1:
            T = U
        elif l == 2:
            T = (U[:, :, None] * U[:, None, :] - torch.eye(3, dtype=U.dtype) / 3).reshape(len(U), 9)
        else:
            raise ValueError("Cartesian forms of degrees 1 and 2 only")
        G = torch.linalg.lstsq(Y, T).solution                    # Y G = T
        if float((Y @ G - T).abs().max()) > 1e-9 * max(1., float(T.abs().max())):
            raise RuntimeError(f"harmonics of degree {l}: not the Cartesian form of that degree")
        return G.T.contiguous() if l == 1 else G.T.reshape(3, 3, 5).contiguous()


def _key(l, p):
    return f"{l}{'p' if p > 0 else 'n'}"


class CarrierInteraction(nn.Module):
    """The interaction of the module docstring. blocks: the carrier blocks [(l, p)] (1 <= l <= lmax), W the input
    channels of each; C channels inside; F the scalars' width. set_harmonics before use (attach_trunk)."""

    def __init__(self, blocks, W, C, F, nb, rc, lmax, inv_nn):
        super().__init__()
        self.blocks = [(0, 1)] + [(int(l), int(p)) for l, p in blocks]
        if any(not 1 <= l <= lmax for l, _ in self.blocks[1:]) or len(set(self.blocks)) != len(self.blocks):
            raise ValueError(f"carrier blocks {blocks}: distinct, 1 <= l <= lmax = {lmax}")
        Ws = [int(w) for w in W]
        if len(Ws) != len(blocks) or min(Ws, default=1) < 1:
            raise ValueError(f"input channels {W}: one positive number per carrier block")
        self.C, self.nb, self.rc, self.lmax, self.inv_nn = C, nb, float(rc), int(lmax), inv_nn
        have = set(self.blocks)
        self.paths = [(l1, p1, l2, l3, p1 * (-1) ** l2) for l1, p1 in self.blocks for l2 in range(lmax + 1)
                      for l3 in range(abs(l1 - l2), min(l1 + l2, lmax) + 1) if (l3, p1 * (-1) ** l2) in have]
        self.lin_in = nn.ModuleDict({_key(l, p): nn.Linear(w, C, bias=False)
                                     for (l, p), w in zip(self.blocks, [F] + Ws)})
        self.lin_self = nn.ModuleDict({_key(l, p): nn.Linear(C, C, bias=False) for l, p in self.blocks})
        self.radial = mlp(nb, F, len(self.paths) * C, .1)
        self.out_dim = F + C + sum(C * (C + 1) // 2 for l, _ in self.blocks if l > 0)
        self.harm = None

    def set_harmonics(self, harm):
        """The trunk's harmonics (Harmonics of its package) and the paths' CG tensors, as non-persistent buffers
        (rebuilt at every attach, in the head's device and dtype)."""
        self.harm = harm
        ref = self.radial[0].weight
        for l1, _, l2, l3, _ in self.paths:
            self.register_buffer(f"cg_{l1}{l2}{l3}", harm.coupling(l1, l2, l3).to(ref.device, ref.dtype),
                                 persistent=False)

    def forward(self, h, V, i, j, d, r, equivariant=False):
        """q (N, out_dim). h (N, F); V {(l, p): (N, W_k, 2l + 1)}; edges i -> j, d = x_j (+ shift) - x_i, r = |d|
        (geometry dtype). equivariant: also U {(l, p): (N, C, 2l + 1)} (module docstring)."""
        if self.harm is None:
            raise RuntimeError("no harmonics (attach the H0 trunk)")
        if bool((r.detach() < 1e-3).any()):
            raise ValueError("an edge of zero length (self pair) in the GNN graph")
        cdt, n, C = h.dtype, len(h), self.C
        Y = [self.harm.values(l, d).to(cdt) for l in range(self.lmax + 1)]
        R = (self.radial(bessel(r, self.rc, self.nb).to(cdt)) * envelope(r / self.rc).to(cdt)[:, None])
        R = R.view(-1, len(self.paths), C)
        X = {(0, 1): self.lin_in[_key(0, 1)](h)[:, :, None]}
        for l, p in self.blocks[1:]:
            X[(l, p)] = torch.einsum("nwm,cw->ncm", V[(l, p)].to(cdt), self.lin_in[_key(l, p)].weight)
        Xj = {k: v[j] for k, v in X.items()}
        M = {(l, p): h.new_zeros(n, C, 2 * l + 1) for l, p in self.blocks}
        for q, (l1, p1, l2, l3, p3) in enumerate(self.paths):
            msg = torch.einsum("eca,eb,abk->eck", Xj[(l1, p1)], Y[l2], getattr(self, f"cg_{l1}{l2}{l3}"))
            M[(l3, p3)] = M[(l3, p3)].index_add(0, i, msg * R[:, q, :, None])
        out, Us = [h], {}
        tr, tc = torch.triu_indices(C, C, device=h.device)
        for l, p in self.blocks:
            U = torch.einsum("ncm,dc->ndm", X[(l, p)], self.lin_self[_key(l, p)].weight) + M[(l, p)] * self.inv_nn
            out.append(U[:, :, 0] if l == 0 else (U @ U.transpose(1, 2))[:, tr, tc] / (2 * l + 1))
            Us[(l, p)] = U
        return (torch.cat(out, 1), Us) if equivariant else torch.cat(out, 1)
