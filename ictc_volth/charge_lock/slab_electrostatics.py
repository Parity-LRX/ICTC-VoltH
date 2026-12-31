"""Exact electrostatics of Gaussian charges and dipoles in a gated slab, element agnostic.

Operator cost O(N log N) (mesh) + O(N) (real-space pairs). Pairs come from the package's O(N) cell list
(build_pairs, vesin) or from the caller's neighbour list (pairs=, e.g. the MD code's, which must contain
every pair within rcut; longer ones are dropped).

The cell is 3D periodic with the DFT code's boundary terms (boundary.Boundary): sawtooth dipole
correction, compensating sheets for the extra electrons, barriers. Positions in angstrom, the c axis
normal to the slab.

Variables y (..., 4N): electron counts q (N), then dipoles (3, N) component-major
[p_x.., p_y.., p_z..] in electron-bohr (the layout of the charge lock's Joint). Atom i carries a
normalised Gaussian of standard deviation sigma_i (bohr): density q_i g_i(r - r_i) - p_i . grad g_i.

Energy of a column, E = 1/2 y . C y (C = apply, in eV):
  E = HA [ 1/2 sum_{G != 0} 4 pi / (V G^2) |rho(G)|^2 + 1/2 alpha s^2 ]
  rho(G) = sum_i (q_i - i G . p_i) exp(-G^2 sigma_i^2 / 2) exp(-i G . r_i)
  s = int rho(r) saw(z / L) d^3r = sum_i q_i <saw>_i + sum_i p_zi <saw'>_i / L,  alpha = 4 pi L^2 / V
(<.>_i: average over atom i's Gaussian; boundary.saw_smooth), i.e. the sawtooth moment of the density
that the DFT code takes (ABACUS Efield::cal_elec_dipole), not of the Gaussian centres. This is the full
Coulomb energy of the Gaussian density under the periodic boundary with dipole correction, with no
smoothing or truncation as a model parameter. Ewald split at width Gamma:
  erf(r / g_ij) / r, g_ij^2 = 2 (sigma_i^2 + sigma_j^2)
    = erf(r / Gamma) / r                       reciprocal space, smooth PME mesh (B-spline order p)
    + [erf(r / g_ij) - erf(r / Gamma)] / r      real space within rcut, self terms included
    - its G = 0 term                           -pi / (2V) sum_ij q_i q_j (Gamma^2 - g_ij^2)
Gamma follows from rcut and tol, the mesh from Gamma, tol and oversample; they set the accuracy,
not the result. With smooth_A, Gamma = 2 smooth_A is given instead and the reciprocal part is all there is: every
Gaussian has the width smooth_A, no pairs (lock.LockFrame.long_range; for apply and energy). s, the moment that sets the
dipole correction's field, keeps the widths sigma_i: a tail of the widening across the correction's own layer is no charge there.

Precision: the geometry (positions, pair vectors and distances, fractional coordinates, spline weights,
kernels, phases) is built once per frame in the dtype of x (float64 in training and MD); apply, the
operator of every solver iteration, runs in the compute dtype (dtype=, e.g. float32) on those tables;
the sums over all atoms (dipole-correction moment, the G = 0 term, energies, planar and boundary
potentials) accumulate in the geometry dtype.

Sheets carry -share per extra electron. Their potential on the variables, their own energy and the
dipole-correction cross terms are direct sums on the planar line (G_xy = 0) over every harmonic the
atoms' Gaussians resolve (the sheets' own energy is analytic for delta sheets), so the gate terms
are exact. Barriers act on the variables as an external potential energy of the electrons, through
the analytic Fourier coefficients of their piecewise-linear profile.
"""
from __future__ import annotations

import importlib.util
import math

import numpy as np
import torch

from .boundary import saw as _saw, saw_smooth as _saw_smooth

ANG = 0.529177210903          # angstrom per bohr
HA = 27.211386245988          # eV per hartree
SQPI = math.sqrt(math.pi)


def _nice(n):
    """Smallest even 2,3,5-smooth integer >= n."""
    n = max(int(n), 8)
    while True:
        m = n
        for f in (2, 3, 5):
            while m % f == 0:
                m //= f
        if m == 1 and n % 2 == 0:
            return n
        n += 1


def bspline_weights(f, p):
    """W[..., k] = M_p(f + k), k = 0 .. p - 1, cardinal B-spline of order p, f in [0, 1)."""
    W = torch.stack([f, 1 - f], -1)
    for n in range(3, p + 1):
        k = torch.arange(n, dtype=f.dtype, device=f.device)
        z = W.new_zeros(*W.shape[:-1], 1)
        t = f[..., None] + k
        W = (t * torch.cat([W, z], -1) + (n - t) * torch.cat([z, W], -1)) / (n - 1)
    return W


NEIGHBOR_BACKENDS = ("vesin_torch_cell_list", "dense_all_pairs")
DEFAULT_NEIGHBOR_BACKEND = "vesin_torch_cell_list"


def build_pairs(x, cell, rcut, periodic=(True, True, True), backend=DEFAULT_NEIGHBOR_BACKEND):
    """Directed pairs (i, j, shift) with |x_i - x_j - shift @ cell| < rcut (units of x and cell), both
    orders, i == j only at a nonzero shift, from the package's periodic radius graph
    (data.spinor_graph.periodic_radius_graph): the vesin cell list, O(N), by default; 'dense_all_pairs' is
    its O(N^2 x images) reference scan. periodic: per cell axis. Topology only (no gradients)."""
    if backend not in NEIGHBOR_BACKENDS:
        raise ValueError(f"neighbour backend must be one of {NEIGHBOR_BACKENDS}")
    from ..data.spinor_graph import periodic_radius_graph
    if backend == "vesin_torch_cell_list" and importlib.util.find_spec("vesin_torch") is None:
        raise ImportError("the default cell list needs vesin-torch 0.6 (the package's optional 'pme' "
                          "dependency); or pass neighbor_backend='dense_all_pairs' (O(N^2), small systems)")
    x = x.detach()
    cell = torch.as_tensor(cell).detach().to(x)
    pbc = torch.tensor(periodic, dtype=torch.bool, device=x.device)
    g = periodic_radius_graph(x, cell, float(rcut), pbc=pbc, backend=backend, max_cell_images=None)
    src, dst = g.edge_index
    # graph convention: displacement x[src] + shift @ cell - x[dst]; here x_i - x_j - shift @ cell = -that
    return dst, src, g.cell_shift


def check_pairs(pairs, n, need_A, device):
    """A caller's neighbour list, pairs = (i, j, shift, rcut_A), in the convention of build_pairs. It must be
    complete within rcut_A (angstrom; at least need_A, the cutoff of the consumer), a full list (both
    (i, j, s) and (j, i, -s)), with the periodic self-images (i, i, s != 0), without (i, i, 0) and without
    duplicates; tensors on the device of the positions. Symmetry, duplicates, self pairs, indices, integer
    shifts and the declared cutoff are checked here (O(E log E)); verify_pairs compares the list with the
    package's (sign convention, self-images, completeness). Returns (i, j, shift) as int64."""
    if not isinstance(pairs, (tuple, list)) or len(pairs) != 4:
        raise ValueError("pairs must be (i, j, shift, rcut_A), rcut_A the cutoff (angstrom) within which the "
                         "list is complete")
    i, j, sh, rcut = pairs
    if not float(rcut) >= need_A:
        raise ValueError(f"the caller's list is complete within {float(rcut)} A, below the {need_A} A needed")
    device = torch.device(device)
    same = lambda d: d.type == device.type and (d.index or 0) == (device.index or 0)
    if not all(torch.is_tensor(t) and same(t.device) for t in (i, j, sh)):
        raise ValueError(f"pairs must be tensors on {device}, the device of the positions")
    if sh.is_floating_point():
        if len(sh) and float((sh - torch.round(sh)).abs().max()) > 1e-6:
            raise ValueError("shifts must be integer cell translations (not Cartesian vectors)")
        sh = torch.round(sh)
    sh = sh.long()
    i, j = i.long(), j.long()
    if i.ndim != 1 or j.shape != i.shape or sh.shape != (len(i), 3):
        raise ValueError("pairs: i, j of shape (E,), shift of shape (E, 3)")
    if len(i) == 0:
        return i, j, sh
    if int(torch.minimum(i, j).min()) < 0 or int(torch.maximum(i, j).max()) >= n:
        raise ValueError(f"pair indices outside 0..{n - 1}")
    if bool(((i == j) & (sh == 0).all(1)).any()):
        raise ValueError("pairs contain an atom with itself at zero shift")
    key = torch.unique(torch.cat([i[:, None], j[:, None], sh], 1), dim=0)
    if len(key) != len(i):
        raise ValueError("pairs contain duplicates")
    if not torch.equal(key, torch.unique(torch.cat([j[:, None], i[:, None], -sh], 1), dim=0)):
        raise ValueError("pairs are not a full list: (j, i, -shift) is missing for some (i, j, shift) "
                         "(a half list?)")
    return i, j, sh


def verify_pairs(i, j, sh, x, cell, rcut, periodic, backend=DEFAULT_NEIGHBOR_BACKEND):
    """The caller's pairs (checked by check_pairs, filtered to the consumer's periodicity) within rcut equal
    the package's as sets: catches a reversed shift convention, missing self-images and a list shorter
    than declared, at the cost of one package neighbour build (milliseconds; skip it once a caller's list
    is known to be right). Pairs within a relative 1e-6 of rcut are left out of the comparison, which runs
    in float64 whatever the dtype of x (topology only)."""
    x = x.detach().double()
    cell = torch.as_tensor(cell).detach().to(x)

    def inside(i, j, sh):
        sh = torch.round(sh).long() if sh.is_floating_point() else sh.long()
        keep = (x[i] - x[j] - sh.to(x) @ cell).norm(dim=1) < rcut * (1 - 1e-6)
        return torch.unique(torch.cat([i[keep, None].long(), j[keep, None].long(), sh[keep]], 1), dim=0)
    mine, ref = inside(i, j, sh), inside(*build_pairs(x, cell, rcut, periodic, backend))
    if not torch.equal(mine, ref):
        raise ValueError(f"the caller's pairs within the cutoff differ from the package's ({len(mine)} vs "
                         f"{len(ref)}): check the convention R_ij = x_i - x_j - shift @ cell, the periodic "
                         f"self-images and the declared cutoff")


def _b_erfc(r, beta):
    """B_0..B_2 of erfc(beta r) / r: B_0 = f, B_n = -(1/r) dB_{n-1}/dr (Smith's recursion)."""
    e = torch.exp(-(beta * r) ** 2) / (beta * SQPI)
    b0 = torch.erfc(beta * r) / r
    b1 = (b0 + 2 * beta ** 2 * e) / r ** 2
    b2 = (3 * b1 + (2 * beta ** 2) ** 2 * e) / r ** 2
    return b0, b1, b2


def _b_erf0(beta, n):
    """B_n(0) of erf(beta r) / r."""
    return 2 * beta / SQPI * (2 * beta ** 2) ** n / (2 * n + 1)


def _piecewise_coeffs(segments, G, L):
    """Fourier coefficients c(G) = (1/L) int v(z) exp(-i G z) dz of a piecewise-linear profile."""
    c = torch.zeros(G.shape, dtype=torch.complex128 if G.dtype == torch.float64 else torch.complex64, device=G.device)
    nz = G != 0
    Gs = torch.where(nz, G, torch.ones_like(G))
    for z0, z1, v0, v1 in segments:
        h = z1 - z0
        b = (v1 - v0) / h
        E = torch.exp(-1j * Gs * h)
        part = v0 * (1 - E) / (1j * Gs) + b * (-h * E / (1j * Gs) - (1 - E) / Gs ** 2)
        c = c + torch.where(nz, torch.exp(-1j * Gs * z0) * part / L, torch.full_like(c, .5 * (v0 + v1) * h / L))
    return c


class Slab:
    """Exact electrostatics of one geometry. Build per frame; apply is linear in y, differentiable in x."""

    def __init__(self, x, cell, sigma, boundary, rcut_A=8., tol=1e-10, order=8, oversample=2., pairs=None,
                 neighbor_backend=DEFAULT_NEIGHBOR_BACKEND, verify=True, dtype=None, smooth_A=None):
        # dtype: of apply (default: that of x). float64 throughout: exact to tol; a float32 operator on
        # float64 geometry: to float32 rounding of the operator (relative ~1e-7 per term). smooth_A: module docstring
        if x.dtype not in (torch.float32, torch.float64):
            raise ValueError("positions must be float32 or float64")
        self.cdt = cdt = dtype or x.dtype
        ccdt = torch.complex128 if cdt == torch.float64 else torch.complex64
        # tol sets Gamma and the cutoffs, order and oversample the mesh error: keep order >= 8 unless a larger
        # error is acceptable.
        if order % 2 or order < 6:
            raise ValueError("order must be even and >= 6 (odd orders vanish at the mesh Nyquist frequency)")
        if oversample < 1.5:
            raise ValueError("oversample < 1.5 leaves a mesh error well above tol")
        if torch.is_tensor(cell) and cell.requires_grad:
            raise NotImplementedError("cell derivatives (stress) are not implemented: pass a detached cell")
        dev, dt = x.device, x.dtype
        cell = torch.as_tensor(cell).detach().to(x)
        cz = float(cell[2, 2])
        if max(abs(float(cell[2, 0])), abs(float(cell[2, 1])), abs(float(cell[0, 2])), abs(float(cell[1, 2]))) > 1e-8 * cz:
            raise ValueError("the c axis must be normal to the slab plane")
        self.n = n = len(x)
        self.bd = boundary
        self.cz_A = cz
        xb, cb = x / ANG, cell / ANG
        self.cb = cb
        self.inv = inv = torch.linalg.inv(cb)
        self.V = V = float(torch.det(cb).abs())
        self.L = L = float(cb[2, 2])
        self.A = V / L
        self.alpha = 4 * math.pi * L * L / V
        sig = (sigma.to(device=dev, dtype=dt) if torch.is_tensor(sigma)
               else torch.as_tensor(sigma, dtype=dt, device=dev)).expand(n).clone()
        assert float(sig.min()) > 0
        self.sigma = sig
        lt = math.log(1 / tol)
        rc = rcut_A / ANG
        gam = rc / math.sqrt(lt + math.log(lt))           # erfc(rc / Gamma) ~ tol
        self.smooth = smooth_A is not None
        if self.smooth:
            if not smooth_A > 0:
                raise ValueError("smooth_A must be positive")
            gam = 2 * smooth_A / ANG
        elif gam < 2 * float(sig.max()):
            raise ValueError(f"rcut {rcut_A} A too short for sigma up to {float(sig.max()):.3f} bohr at tol {tol}")
        self.Gamma = gam
        self.gmax = gmax = 2 * math.sqrt(lt) / gam
        self.order = p = order
        u = xb @ inv
        self.u = u

        # ---- reciprocal space: smooth PME --------------------------------------------------
        K = tuple(_nice(2 * math.ceil(oversample * gmax * float(cb[d].norm()) / (2 * math.pi)) + p) for d in range(3))
        self.K = K
        w = u * torch.tensor(K, dtype=dt, device=dev)
        base = torch.floor(w)
        f = w - base
        Wd = [bspline_weights(f[:, d], p) for d in range(3)]
        ar = torch.arange(p, device=dev)
        idx = [(base[:, d].long()[:, None] - ar) % K[d] for d in range(3)]
        self.mesh_idx = ((idx[0][:, :, None, None] * K[1] + idx[1][:, None, :, None]) * K[2]
                         + idx[2][:, None, None, :]).reshape(n, -1)
        self.mesh_w = (Wd[0][:, :, None, None] * Wd[1][:, None, :, None] * Wd[2][:, None, None, :]).reshape(n, -1).to(cdt)
        z0 = torch.zeros(1, dtype=dt, device=dev)
        deconv = 1.
        for d in range(3):
            a = torch.zeros(K[d], dtype=dt, device=dev)
            a[(-ar) % K[d]] = bspline_weights(z0, p)[0]
            shp = [1, 1, 1]
            shp[d] = K[d]
            deconv = deconv * (1 / torch.fft.fft(a)).view(shp)
        m = [torch.fft.fftfreq(K[d], 1 / K[d], dtype=dt, device=dev) for d in range(3)]
        M = torch.stack(torch.meshgrid(*m, indexing="ij"), -1)
        G = 2 * math.pi * M @ inv.T
        g2 = G.square().sum(-1)
        keep = (g2 > 0) & (g2 <= gmax * gmax)
        for d in range(3):
            keep &= M[..., d].abs() < K[d] / 2
        g2s = torch.where(keep, g2, torch.ones_like(g2))
        ker = torch.where(keep, HA * 4 * math.pi / (V * g2s) * torch.exp(-g2s * gam * gam / 4), torch.zeros_like(g2))
        mult = torch.stack([torch.ones_like(G[..., 0]) + 0j, -1j * G[..., 0], -1j * G[..., 1], -1j * G[..., 2]]) * deconv
        h = K[2] // 2 + 1                     # real transforms: half spectrum along the last axis (P is Hermitian)
        self.ker, self.mult = ker[..., :h].to(cdt).contiguous(), mult[..., :h].to(ccdt).contiguous()

        # ---- real space -------------------------------------------------------------------
        if self.smooth:
            i = j = torch.zeros(0, dtype=torch.long, device=dev)
            sh, pairs = torch.zeros((0, 3), dtype=torch.long, device=dev), None
        elif pairs is None:
            i, j, sh = build_pairs(xb, cb, rc, backend=neighbor_backend)
        else:
            i, j, sh = check_pairs(pairs, len(xb), rcut_A, xb.device)
            if verify:                        # a caller's list against the package's (verify_pairs)
                verify_pairs(i, j, sh, xb, cb, rc, (True, True, True), neighbor_backend)
        R = xb[i] - xb[j] - sh.to(dt) @ cb
        r = R.norm(dim=1)
        if pairs is not None:                 # a caller's list may be longer (skin, larger cutoff)
            keep = r.detach() < rc
            i, j, sh, R, r = i[keep], j[keep], sh[keep], R[keep], r[keep]
        if len(r) and float(r.min()) < .3:
            raise ValueError(f"two Gaussians closer than 0.3 bohr ({float(r.min()):.3g})")
        gij = torch.sqrt(2 * (sig[i] ** 2 + sig[j] ** 2))
        bG = _b_erfc(r, 1 / gam)
        bg = _b_erfc(r, 1 / gij)
        self.pi, self.pj, self.R = i, j, R.to(cdt)
        self.B = [(HA * (a - b)).to(cdt) for a, b in zip(bG, bg)]     # the differences in the geometry dtype
        gii = 2 * sig
        self.self0 = (HA * (_b_erf0(1 / gii, 0) - _b_erf0(1 / gam, 0))).to(cdt)
        self.self1 = (HA * (_b_erf0(1 / gii, 1) - _b_erf0(1 / gam, 1))).to(cdt)

        # ---- dipole correction ------------------------------------------------------------
        dl = boundary.dipole
        boundary.validate(cz)
        # Charge and z-dipole coefficients of each atom in s (Gaussian averages of saw and saw' / L).
        self.saw, D = _saw_smooth(u[:, 2], dl.z_A / cz, dl.width_A / cz, sig / L)
        self.dsaw = D / L

        # ---- planar line: sheets and barriers ----------------------------------------------
        nl = int(math.ceil(math.sqrt(2 * lt) / float(sig.min()) * L / (2 * math.pi))) + 1
        self.Gl = Gl = 2 * math.pi * torch.arange(1, nl + 1, dtype=dt, device=dev) / L
        self.Kl = 4 * math.pi / (V * Gl ** 2)
        zb = u[:, 2] * L
        self.line_phase = torch.exp(-1j * Gl[None] * zb[:, None]) * torch.exp(-.5 * Gl[None] ** 2 * sig[:, None] ** 2)
        rs = torch.zeros(nl, dtype=self.line_phase.dtype, device=dev)
        for s in boundary.sheets:
            rs = rs - s.share * torch.exp(-.5 * (Gl * s.width_A / ANG) ** 2) * torch.exp(-1j * Gl * (s.z_A / ANG))
        self.rho_sheet = rs                               # line density of the sheets per extra electron
        self.s_sheet = 0.
        for s in boundary.sheets:
            if s.width_A == 0:
                m = float(_saw(np.array(s.z_A / cz), dl.z_A / cz, dl.width_A / cz))
            else:
                m = float(_saw_smooth(torch.tensor(s.z_A / cz, dtype=dt), dl.z_A / cz, dl.width_A / cz,
                                      s.width_A / cz)[0])
            self.s_sheet -= s.share * m
        self._zb = zb

    # ---- operator ---------------------------------------------------------------------------
    def _split(self, y, dtype=None):
        Y = y.to(dtype or self.u.dtype).reshape(-1, 4, self.n)
        return Y, Y.shape[0]

    def _moment(self, Y):
        """Sawtooth moment s of columns Y (B, 4, N), accumulated in the geometry dtype."""
        g = self.u.dtype
        return Y[:, 0].to(g) @ self.saw + Y[:, 3].to(g) @ self.dsaw

    def _mesh(self, Y):
        B = Y.shape[0]
        K = self.K
        Q = Y.new_zeros(B * 4, math.prod(K))
        src = (Y.reshape(B * 4, self.n)[:, :, None] * self.mesh_w).reshape(B * 4, -1)
        Q.index_add_(1, self.mesh_idx.reshape(-1), src)
        F = torch.fft.rfftn(Q.view(B, 4, *K), dim=(2, 3, 4))
        S = (F * self.mult).sum(1)
        P = (self.ker * S)[:, None] * self.mult.conj()
        phi = torch.fft.irfftn(P, s=K, dim=(2, 3, 4), norm="forward").reshape(B, 4, -1)
        return (phi[:, :, self.mesh_idx] * self.mesh_w).sum(-1)

    def _real(self, Y):
        q = Y[:, 0]
        pv = Y[:, 1:].transpose(1, 2)
        i, j, R = self.pi, self.pj, self.R
        b0, b1, b2 = self.B
        qj, pj = q[:, j], pv[:, j]
        Rp = (pj * R).sum(-1)
        oq = (b0 * qj + b1 * Rp)
        op = -R * (b1 * qj)[..., None] - R * (b2 * Rp)[..., None] + pj * b1[:, None]
        out_q = torch.zeros_like(q).index_add(1, i, oq) + self.self0 * q
        out_p = torch.zeros_like(pv).index_add(1, i, op) + self.self1[:, None] * pv
        q64 = q.to(self.u.dtype)                       # G = 0 term: sums over all atoms
        Q = q64.sum(-1, keepdim=True)
        S2 = (q64 * self.sigma ** 2).sum(-1, keepdim=True)
        out_q = out_q - (HA * math.pi / self.V * (self.Gamma ** 2 * Q - 2 * S2 - 2 * Q * self.sigma ** 2)).to(q.dtype)
        return torch.cat([out_q[:, None], out_p.transpose(1, 2)], 1)

    def dipole_s(self, y):
        Y, _ = self._split(y)
        return self._moment(Y)

    def apply(self, y):
        """C y in eV per unit variable: the potential (energy derivative) on every variable, computed in
        the compute dtype (the moment s in the geometry dtype), returned in the dtype of y."""
        shape = y.shape
        Y, _ = self._split(y, self.cdt)
        out = self._mesh(Y) if self.smooth else self._mesh(Y) + self._real(Y)
        s = HA * self.alpha * self._moment(Y)[:, None]
        out[:, 0] = out[:, 0] + (s * self.saw).to(self.cdt)
        out[:, 3] = out[:, 3] + (s * self.dsaw).to(self.cdt)
        return out.reshape(shape).to(y.dtype)

    def energy(self, y):
        """1/2 y . C y (eV) per column, accumulated in the geometry dtype; differentiable in x through the
        precomputed geometry."""
        g = self.u.dtype
        return .5 * (y.to(g) * self.apply(y).to(g)).sum(-1)

    # ---- boundary terms ----------------------------------------------------------------------
    def gate_potential(self):
        """Potential (eV) on the variables from the sheets carrying one compensating electron
        (-share each), dipole-correction cross term included: the extra-electron column's external term."""
        lp = self.line_phase
        t = 2 * HA * (self.Kl * lp * self.rho_sheet.conj()[None])
        q = t.real.sum(-1) + HA * self.alpha * self.s_sheet * self.saw
        pz = (t * (-1j * self.Gl)).real.sum(-1) + HA * self.alpha * self.s_sheet * self.dsaw
        z = torch.zeros_like(q)
        return torch.cat([q, z, z, pz])

    def gate_self(self):
        """Energy (eV) of the sheets' own compensating charge (one electron's worth), dipole term included."""
        e = 0.
        L, V = self.L, self.V
        for a in self.bd.sheets:
            for b in self.bd.sheets:
                d = ((a.z_A - b.z_A) / self.cz_A) % 1
                w2 = (a.width_A ** 2 + b.width_A ** 2) / ANG ** 2
                if w2 == 0:
                    pair = 2 * math.pi * L * L / V * (d * d - d + 1 / 6)
                else:
                    nmax = int(math.ceil(math.sqrt(2 * math.log(1e14) / w2) * L / (2 * math.pi))) + 1
                    k = np.arange(1, nmax + 1)
                    g = 2 * math.pi * k / L
                    pair = float(np.sum(2 * 4 * math.pi / (V * g * g) * np.exp(-.5 * g * g * w2) * np.cos(2 * math.pi * k * d)))
                e += .5 * a.share * b.share * pair
        return HA * (e + .5 * self.alpha * self.s_sheet ** 2)

    def barrier_potential(self):
        """External potential energy (eV) of the barriers on the variables (electron counts, dipoles)."""
        n = self.n
        out = torch.zeros(4 * n, dtype=self.u.dtype, device=self.u.device)
        if not self.bd.barriers:
            return out
        Gl = torch.cat([torch.zeros(1, dtype=self.Gl.dtype, device=self.Gl.device), self.Gl])
        lp = torch.cat([torch.ones_like(self.line_phase[:, :1]), self.line_phase], 1).conj()   # F exp(+iGz)
        for b in self.bd.barriers:
            segs = [(z0 / ANG, z1 / ANG, v0, v1) for z0, z1, v0, v1 in b.segments()]
            c = _piecewise_coeffs(segs, Gl, self.L)
            wgt = torch.cat([torch.ones(1, device=Gl.device), 2 * torch.ones(len(Gl) - 1, device=Gl.device)]).to(Gl)
            out[:n] += ((c * lp).real * wgt).sum(-1)
            out[3 * n:] += ((c * 1j * Gl * lp).real * wgt).sum(-1)
        return out

    def _sheet_unit(self, z, sh):
        """Plane potential (hartree, no dipole correction) at heights z (bohr) of a unit sheet."""
        L, V = self.L, self.V
        d = (z * ANG - sh.z_A) / self.cz_A % 1
        if sh.width_A == 0:
            return 2 * math.pi * L * L / V * (d * d - d + 1 / 6)
        w = sh.width_A / ANG
        nmax = int(math.ceil(math.sqrt(2 * math.log(1e14)) / w * L / (2 * math.pi))) + 1
        g = 2 * math.pi * torch.arange(1, nmax + 1, dtype=z.dtype, device=z.device) / L
        return (2 * 4 * math.pi / (V * g[:, None] ** 2) * torch.exp(-.5 * (g[:, None] * w) ** 2)
                * torch.cos(2 * math.pi * torch.arange(1, nmax + 1, dtype=z.dtype, device=z.device)[:, None] * d[None])).sum(0)

    def planar_potential(self, y, z_A, extra=None):
        """Plane-averaged electrostatic potential energy (eV) of a point electron count at heights z_A from
        the columns y (B, 4N), plus their sheets when extra (B,) gives each column's extra electrons."""
        Y, B = self._split(y)
        z = torch.as_tensor(z_A, dtype=self.u.dtype, device=self.u.device) / ANG
        rho = (Y[:, 0, :, None] * self.line_phase).sum(1) + (Y[:, 3, :, None] * (-1j * self.Gl) * self.line_phase).sum(1)
        e = torch.exp(1j * self.Gl[:, None] * z[None])
        phi = 2 * HA * ((self.Kl * rho) @ e).real
        s = self._moment(Y)
        dl = self.bd.dipole
        sz = _saw(z * ANG / self.cz_A, dl.z_A / self.cz_A, dl.width_A / self.cz_A)
        if extra is not None:
            extra = torch.as_tensor(extra, dtype=z.dtype, device=z.device).reshape(-1)
            for sh in self.bd.sheets:
                phi = phi - HA * sh.share * extra[:, None] * self._sheet_unit(z, sh)[None]
            s = s + extra * self.s_sheet
        return phi + HA * self.alpha * s[:, None] * sz[None]
