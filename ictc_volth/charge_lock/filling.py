"""Band filling: the charge lock's second mode (lock.ChargeLock(filling=...)), for films with a gap. Solver, energy, derivatives.

Atom i takes d_i extra electrons at the local level u_i = mu - phi_i (phi_i = dE_es / dd_i):
  d = nu(u) = Dp T ln(1 + e^((u - ec) / T)) - Dm T ln(1 + e^((ev - u) / T)),   ec, ev = mid +- gap / 2,
with the densities of states Dp, Dm > 0 (electrons / eV) of the band above and below, filled by Fermi-Dirac at T. gap = 0 and
Dp = Dm = 1 / eta is the quadratic lock with chi = mid, exactly and at any T. The energy of the filling is the Legendre
transform A(d) = u d - G(u) with G' = nu and G = 0 at the atom's neutral level nu(u0) = 0: convex, so that one geometry has
one state, and A(0) = 0 at any T: an uncharged atom carries no energy of this form. E is a free energy (Mermin), as the DFT's.
The band edges are averages over neighbours (EdgeMean): the states at an edge are spread over many atoms, which share its level.

Energy of the extra charges y = (d, p) (dipoles p), n = sum d; everything but the filling as in lock.LockFrame:
  E(y) = 1/2 y B y + b y + sum_i A_i(d_i),   B = C + kappa Laplacian + K + g 1^T + 1 g^T + 2 e_g 1 1^T
(kappa: only of a lock with the bond term, filling['bonds']).
B carries the sheets' answer to the number of electrons, so that dE/dd_i is the level itself at fixed mu and at fixed n.
Stationary: u = lam - (B y + b)_d, (B y + b)_p = 0, with lam = dE/dn, which is
  mu given                    fixed mu
  that of sum nu(u) = n       fixed n
  mu - r (n - n0)             in series with a resistance: E - mu n + r (n - n0)^2 / 2 is least (a step of md's circuit).

Solver: Newton in (u, p). With h = sqrt(nu') and du = -(level residual) - B_d (h z, dp), the steps (z, dp) solve
  (1 + S B S) (z, dp) = right-hand side,   S = diag(h, 1) (no 1 in the dipole block),
symmetric positive definite and never divided by nu' (an atom inside its gap just follows its level); the resistance adds
r h h^T, taken out by one more right-hand side. The step is a descent direction of the function that is least; it is halved
until that falls enough. There is no other limit on it. Several charge states of a geometry are solved together (rows).
Converged: the residual is small in the metric of the energy AND no level is off by more than a small energy. The first
alone would accept an atom deep in its gap (nu' ~ 0) whose level is a volt off, and miss the electrons it should take.
Where rounding keeps them above that, a state is taken once steps no longer bring them down (solve).

Derivatives: lagrangian() is stationary in d, p, lam, so its gradient at fixed (u, p, lam) gives exact forces. For
losses on states and forces: compute the loss from the leaves state.u, .p, .lam; implicit() then gives the scalar whose
gradient in the parameters is the leaves' part, for one linear solve whatever the number of losses.

Units: angstrom (positions), electron, electron bohr, eV.
"""
from __future__ import annotations

import copy
import math

import torch
from torch import nn
from torch.nn.functional import logsigmoid
from torch.nn.functional import softplus as _softplus

_BERNOULLI = [b / math.factorial(2 * k + 1) for k, b in reversed(list(enumerate(
    (1 / 6, -1 / 30, 1 / 42, -1 / 30, 5 / 66, -691 / 2730, 7 / 6, -3617 / 510), 1)))]


def softplus(x):
    """ln(1 + e^x) to rounding (torch's default takes x itself from 20 on: 2e-9 off, a jump)."""
    return _softplus(x, threshold=40.)


class FillingError(RuntimeError):
    """A state that was not found (no convergence, or no level with the wanted charge)."""


class _Li(torch.autograd.Function):
    """f(x) = -Li2(-e^x), the integral of ln(1 + e^x)."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        y = softplus(-x.abs())                         # <= ln 2; f(x) = pi^2 / 6 + x^2 / 2 - f(-x)
        s = torch.zeros_like(y)
        for c in _BERNOULLI:                           # f(-|x|) = y + y^2 / 4 + sum B_2k y^(2k + 1) / (2k + 1)!
            s = s * y * y + c
        f = y * (1 + y * (.25 + y * s))
        return torch.where(x > 0, math.pi ** 2 / 6 + .5 * x * x - f, f)

    @staticmethod
    def backward(ctx, g):
        return g * softplus(ctx.saved_tensors[0])


def _log_softplus(x):
    """log ln(1 + e^x), where ln(1 + e^x) underflows too."""
    return torch.where(x < -36, x, softplus(x.clamp_min(-36.)).log())


class EdgeMean(nn.Module):
    """The band edge of atom i becomes sum_j K_ij edge_j, K_ij = D_j g(r_ij) exp(b(Z_i, Z_j, r_ij)) / (the sum over j), j = i and
    the periodic images in the plane included. D: the band's density on the atom, g: a Gaussian of 4 A times a smooth cutoff
    at 'reach' (A), b: a small network of the two elements and the distance (as the radial weights of MACE-MH-1, arXiv
    2510.25380 eq. 7), one output per band, 0 at the start. Of the geometry only: energy, solver and charges stay as they are."""
    WIDTH = 4.

    def __init__(self, reach, zmax, n=8):
        super().__init__()
        self.reach = float(reach)
        self.center, self.neighbor = nn.Embedding(zmax + 1, n), nn.Embedding(zmax + 1, n)
        self.b = nn.Sequential(nn.Linear(3 * n, 2 * n), nn.SiLU(), nn.Linear(2 * n, 2, bias=False))      # (a bias would cancel)
        self.register_buffer("scale", self.reach * torch.linspace(.1, .8, n, dtype=torch.float32), persistent=False)   # (not
        # in the state: the same numbers whatever the process's default dtype and the network's)
        with torch.no_grad():
            self.b[2].weight.zero_()

    def forward(self, i, j, d, Z, edges, dens):
        """i, j, d: the pairs within reach (lock.plane_graph; d = x_j - x_i). edges, dens: (2, atoms), upper and lower band."""
        n = edges.shape[1]
        own = torch.arange(n, device=d.device)
        i, j, r2 = torch.cat([i, own]), torch.cat([j, own]), torch.cat([d.square().sum(1), d.new_zeros(n)])      # (r^2: smooth at 0)
        g = torch.exp(-.5 * r2 / self.WIDTH ** 2) * (1 - r2 / self.reach ** 2).clamp(min=0.) ** 3
        b = self.b(torch.cat([self.center(Z[i]), self.neighbor(Z[j]),
                              torch.exp(-.5 * r2[:, None] / self.scale.to(r2) ** 2).to(self.center.weight)], 1)).to(d)
        w = dens[:, j] * g * torch.exp(b.T)
        over = lambda v: torch.zeros_like(edges).index_add(1, i, v)
        return over(w * edges[:, j]) / over(w)


class State:
    """Converged states (rows: charge states): leaves u, p (3 per atom), lam, for losses; n: the electrons they were solved at
    (fixed n, in series: those found) or None (fixed mu). newton, calls, halvings: of the solve; residual: the largest left, in
    eV^(1/2) (an energy of about its square); level: the largest error of a level (eV); series: behind a resistance."""

    def __init__(self, u, p, lam, n, newton, calls, halvings, residual, level, series=False):
        self.u, self.p, self.lam = (v.detach().clone().requires_grad_() for v in (u, p, lam))
        self.n, self.newton, self.calls, self.halvings, self.residual, self.level = n, newton, calls, halvings, residual, level
        self.series = series


class FillFrame:
    def __init__(self, frame, mid, gap, Dm, Dp, T):
        """frame: a lock.LockFrame (electrostatics, kappa, K, zeta, sigma, barrier and gate of the geometry; its chi and
        eta are not used). mid, gap (eV), Dm, Dp (1 / eV): per atom, float64, differentiable. T: eV."""
        self.fr, self.n, self.T = frame, frame.n, float(T)
        self.mid, self.gap, self.Dm, self.Dp = mid, gap, Dm, Dp
        P, rhs = frame.P, frame.rhs
        self.g = rhs[1].reshape(4, self.n)
        b = rhs[0].reshape(4, self.n)
        self.b = torch.cat([(b[0] - P["chi"].to(b))[None], b[1:]])
        self.diag = (1 / frame.dinv[0, 0].double() - P["eta"].double() + 2 * (self.g[0] + frame.e_g)).detach().clamp_min(0.)
        self.pdiag = frame.dinv[0, 1:].detach().double()
        self.calls, self._u0, self._g0 = 0, None, None

    def at(self, T):
        """The same bands and electrostatics, filled at another T."""
        f = copy.copy(self)
        f.T, f.calls, f._u0, f._g0 = float(T), 0, None, None
        return f

    # ---- filling ------------------------------------------------------------------------------------
    def _arms(self, u):
        """(u - ec) / T and (ev - u) / T."""
        h = .5 * self.gap
        return (u - self.mid - h) / self.T, (self.mid - h - u) / self.T

    def nu(self, u):
        a, b = self._arms(u)
        return self.T * (self.Dp * softplus(a) - self.Dm * softplus(b))

    def dnu(self, u):
        a, b = self._arms(u)
        return self.Dp * torch.sigmoid(a) + self.Dm * torch.sigmoid(b)

    def _share(self, u):
        """nu' of the atoms as fractions of their sum, also where all of them underflow."""
        a, b = self._arms(u)
        return torch.softmax(torch.logaddexp(self.Dp.log() + logsigmoid(a), self.Dm.log() + logsigmoid(b)), -1)

    def neutral(self):
        """The level u0 of every atom at which it is neutral, nu(u0) = 0. Its gradient is right to first order, enough for
        first and second derivatives of G, whose own slope at u0 is 0."""
        T, h = self.T, .5 * self.gap

        def ratio(u):
            a, b = self._arms(u)
            return (self.Dp / self.Dm).log() + _log_softplus(a) - _log_softplus(b)

        def slope(u):                                  # of that logarithm of electrons over holes, > 0 also deep in a gap
            f = lambda x: (logsigmoid(x) - _log_softplus(x)).exp()
            a, b = self._arms(u)
            return (f(a) + f(b)) / T
        with torch.no_grad():
            if self._u0 is None:
                c = (self.Dp / self.Dm).log()
                reach = 1.4 * T * c.abs() + (torch.zeros_like(c) - h).clamp_min(0.)      # (each atom's root is within)
                lo, hi = self.mid - torch.where(c > 0, reach, 0.), self.mid + torch.where(c < 0, reach, 0.)
                u = self.mid - .5 * T * c                                               # the root in a wide gap
                for _ in range(100):
                    r = ratio(u)
                    step = r / slope(u)
                    lo, hi = torch.where(r > 0, lo, u), torch.where(r > 0, u, hi)
                    t = u - step
                    u = torch.where((t < lo) | (t > hi), .5 * (lo + hi), t)
                    if bool((step.abs() <= 1e-12 * (T + (u - self.mid).abs()) + 1e-14 * (1 + u.abs())).all()):
                        break
                self._u0 = u
            rate = 1 / slope(self._u0)
        return self._u0 - ratio(self._u0) * rate

    def G(self, u):
        def g(v):
            a, b = self._arms(v)
            return self.T ** 2 * (self.Dp * _Li.apply(a) + self.Dm * _Li.apply(b))
        if torch.is_grad_enabled():
            return g(u) - g(self.neutral())
        if self._g0 is None:
            self._g0 = g(self.neutral())
        return g(u) - self._g0

    # ---- electrostatics -----------------------------------------------------------------------------
    def electrostatic(self, Y):
        """What the electrostatics alone adds to the levels and dipole fields of columns Y (rows, 4, N) of extra charge:
        (C + g 1^T + 1 g^T + 2 e_g 1 1^T) Y, float64 in and out (the slab operator in the frame's own dtype)."""
        fr = self.fr
        self.calls += 1
        o = fr.slab.apply(Y.to(fr.cdt).reshape(len(Y), -1)).reshape(Y.shape).to(Y)
        n = Y[:, 0].sum(1)
        level = (Y * self.g).sum((1, 2)) + 2 * fr.e_g * n
        return o + torch.cat([level[:, None, None].expand(-1, 1, self.n), torch.zeros_like(Y[:, 1:])], 1) + n[:, None, None] * self.g

    def B(self, Y):
        """B on columns (rows, 4, N)."""
        P = self.fr.P
        q, p, i, j = Y[:, 0], Y[:, 1:], P["bi"], P["bj"]
        hq = torch.zeros_like(q).index_add(1, i, P["kappa"].to(Y) * (q[:, i] - q[:, j]))
        hp = torch.einsum("nab,kbn->kan", P["K"].to(Y), p)
        return self.electrostatic(Y) + torch.cat([hq[:, None], hp], 1)

    def _y(self, d, p):
        return torch.cat([d[:, None], p], 1)

    def columns(self, st):
        """Extra electrons and dipoles (rows, 4, N) of the states."""
        return self._y(self.nu(st.u), st.p)

    def _energy(self, u, Y, BY):
        """E of the rows, with the rounding of the terms it is summed from (B Y at the slab operator's precision)."""
        a, b, G = .5 * Y * BY, Y * self.b, self.G(u)
        size = b.abs().sum((1, 2)) + (u * Y[:, 0]).abs().sum(1) + G.abs().sum(1)
        if self._g0 is not None:                             # (G is a difference from that of the neutral atoms)
            size = size + 2 * self._g0.abs().sum()
        return (a.sum((1, 2)) + b.sum((1, 2)) + (u * Y[:, 0] - G).sum(1),
                torch.finfo(self.fr.cdt).eps * a.abs().sum((1, 2)) + torch.finfo(size.dtype).eps * size)

    def lagrangian(self, u, p, lam, n=None):
        """E - lam (sum d - n): at a stationary state E (n given) or E - mu n (n None), gradient exact at fixed u, p, lam."""
        d = self.nu(u)
        Y = self._y(d, p)
        return self._energy(u, Y, self.B(Y))[0] - lam * (d.sum(1) - (0. if n is None else n))

    # ---- solver -------------------------------------------------------------------------------------
    def _bracketed(self, F, u):
        """u + s with F(s) = 0 for F (value, slope) rising in s (one number per row): bracketed Newton steps, until F changes
        sign within 1e-14 of the levels."""
        s = u.new_zeros(len(u))
        width = 1. + self.T
        lo, hi = s - width, s + width
        for _ in range(60):
            a, b = F(lo)[0] > 0, F(hi)[0] < 0
            if not bool((a | b).any()):
                break
            width *= 2
            lo, hi = torch.where(a, s - width, lo), torch.where(b, s + width, hi)
        else:
            raise FillingError("no level with the wanted number of electrons")
        old, top = hi - lo, 1 + u.abs().amax(1)
        for _ in range(200):
            r, slope = F(s)
            step, small = r / slope.clamp_min(1e-300), 1e-14 * (top + s.abs())
            done = hi - lo <= small
            near = ~done & (step.abs() <= small)
            if bool(near.any()):                             # a small step alone may be that of a curved F, far from its zero
                near &= (F(s - small)[0] <= 0) & (F(s + small)[0] >= 0)
            done = done | near
            if bool(done.all()):                             # (with the last small step, unless it is the last digits' only)
                last = near & (step.abs() > 4 * torch.finfo(u.dtype).eps * (top + s.abs()))
                return u + torch.where(last, s - step, s)[:, None]
            lo, hi = torch.where(r > 0, lo, s), torch.where(r > 0, s, hi)
            t = s - step
            bad = (t < lo) | (t > hi) | (2 * step.abs() > old) | (step.abs() <= small)     # out of the bracket, or slower
            t = torch.where(done, s, torch.where(bad, .5 * (lo + hi), t))                  # than halving it
            old, s = torch.where(done, old, (t - s).abs()), t
        raise FillingError("no level with the wanted number of electrons")

    def _to_count(self, u, n):
        """u + s with sum nu(u + s) = n, written as log(electrons + [-n]) = log(holes + [n]): a unique level also where a gap
        leaves next to no states, for n = 0 and next to it."""
        return self._bracketed(lambda s: self._balance(u + s[:, None], n), u)

    def _balance(self, u, n):
        """log(electrons + [-n]) - log(holes + [n]) of the rows and its slope in a common shift of the levels."""
        pos, neg = n.clamp_min(0.).log(), (-n).clamp_min(0.).log()       # (log 0 = -inf: absent)
        a, b = self._arms(u)
        la, lb = self.Dp.log() + _log_softplus(a) + math.log(self.T), self.Dm.log() + _log_softplus(b) + math.log(self.T)
        le, lh = torch.logaddexp(la.logsumexp(1), neg), torch.logaddexp(lb.logsumexp(1), pos)
        up = (self.Dp.log() + logsigmoid(a)).logsumexp(1) - le
        dn = (self.Dm.log() + logsigmoid(b)).logsumexp(1) - lh
        return le - lh, up.exp() + dn.exp()

    def _to_line(self, u, lam, mu, r, n0):
        """u + s, lam + s with lam + s = mu - r (sum nu(u + s) - n0): the common part of the levels on the resistance's
        line. lam is carried from here on: read back from the number of electrons it would lose r times their rounding."""
        def F(s):
            v = u + s[:, None]
            return self.nu(v).sum(1) - n0 + (lam + s - mu) / r, self.dnu(v).sum(1) + 1 / r
        v = self._bracketed(F, u)
        return v, lam + (v - u).mean(1)

    def _linear(self, D, rz, rp, tol, fixed, count=None, shift=None, maxit=500):
        """(z, dp, B Y) with (1 + S B S) (z, dp) = (rz, rp) - S B shift and Y = S (z, dp) + shift, by preconditioned conjugate
        gradients. fixed: sum h z is held exactly at count (rows; None: 0), the equation then along sum h z = const.
        tol: relative to the right-hand side along the constraint, no further than the rounding of the whole one."""
        h, soft = D.sqrt(), 1 / (1 + D * self.diag)
        S = lambda v: torch.cat([(h * v[:, 0])[:, None], v[:, 1:]], 1)
        pre = torch.cat([soft[:, None], self.pdiag.expand(len(D), 3, self.n)], 1)
        w = soft * h
        a = (w * h).sum(1)
        over = lambda v: torch.where(a > 0, v / torch.where(a > 0, a, 1.), 0.)       # (0: no states at all at the levels)

        def along(r):                                    # without the constraint's multiple of h: kept, its rounding would
            if not fixed:                                # let the iterates drift off the constraint
                return r
            return torch.cat([(r[:, 0] - h * over((w * r[:, 0]).sum(1))[:, None])[:, None], r[:, 1:]], 1)
        dot = lambda s, t: (s * t).sum((1, 2))
        ratio = lambda a, b, on: torch.where(on & (b > 0), a / torch.where(b > 0, b, 1.), 0.)      # (however small b is)
        r = torch.cat([rz[:, None], rp], 1)
        x, whole, BY = torch.zeros_like(r), dot(r, pre * r), torch.zeros_like(r)
        if count is not None or shift is not None:
            if count is not None:
                x[:, 0] = w * over(count)[:, None]
            BY = self.B(S(x) if shift is None else S(x) + shift)
            Ax = S(BY)
            if count is not None:                        # x itself is h count / a less this: that multiple of h, of size
                Ax[:, 0] -= h * D * self.diag * soft * over(count)[:, None]        # 1 / sqrt(sum nu'), must not enter whole
            r, whole = r - Ax, whole + dot(Ax, pre * Ax)
        r = along(r)
        z = pre * r
        k, gam = z, dot(r, z)
        target = torch.maximum(tol ** 2 * gam, (16 * torch.finfo(self.fr.cdt).eps) ** 2 * whole)
        for _ in range(maxit):
            go = gam > target
            if not bool(go.any()):
                return x[:, 0], x[:, 1:], BY
            Bk = self.B(S(k))
            Ak = S(Bk)
            Ak[:, 0] += k[:, 0]
            al = ratio(gam, dot(k, Ak), go)[:, None, None]
            x, BY, r = x + al * k, BY + al * Bk, along(r - al * Ak)
            z = pre * r
            new = dot(r, z)
            k = z + ratio(new, gam, go)[:, None, None] * k
            gam = torch.where(go, new, gam)
        raise FillingError(f"linear solve: no convergence in {maxit} iterations")

    @torch.no_grad()
    def solve(self, mu=None, n=None, series=None, start=None, tol=1e-8, level_tol=None, maxit=200):
        """The stationary states at given mu or given n (tensor of rows), or, with series = (r, n0) (tensors of rows, r > 0 in
        eV / e), at given mu behind a resistance (module docstring). start: (u, p) of similar states; at least one step is
        taken from them. tol, in eV^(1/2): largest residual over the atoms in the metric of the energy (an energy error of
        about tol^2); level_tol (eV, default 10 tol): largest error of a level. Both end where rounding, above all a float32
        slab operator's, no longer lets them fall: neither to half its least so far (state.residual, state.level say where)."""
        if (mu is None) == (n is None) or (series is not None and mu is None):
            raise ValueError("give mu or n; series with mu")
        level_tol = 10 * tol if level_tol is None else level_tol
        want = (mu if n is None else n).to(self.b)
        rows, calls0 = len(want), self.calls
        R = None if series is None else tuple(torch.as_tensor(v, dtype=self.b.dtype, device=self.b.device).expand(rows) for v in series)
        if start is None:
            u, p = self.mid.expand(rows, self.n).clone(), self.b.new_zeros(rows, 3, self.n)
        else:
            u, p = (v.detach().clone().to(self.b) for v in start)
            if u.shape != (rows, self.n) or p.shape != (rows, 3, self.n):
                raise ValueError("start: one row per state")
        if n is not None:
            u = self._to_count(u, want)
        lam = want
        if R is not None:
            u, lam = self._to_line(u, want, want, *R)
        halvings, eps = 0, torch.finfo(self.fr.cdt).eps
        Y = self._y(self.nu(u), p)
        BY = self.B(Y)

        def objective(u, Y, BY, lam):
            """What is least, E, E - mu n or E - mu n + r (n - n0)^2 / 2, and its rounding. The number of electrons is on its
            line but for rounding, whose energy may exceed what a step gains (atoms without states at the level): counted
            with the level it has here, it drops out."""
            E, noise = self._energy(u, Y, BY)
            N, level = Y[:, 0].sum(1), lambda: ((u + BY[:, 0] + self.b[0]) * self._share(u)).sum(1)
            if n is not None:
                more = [-level() * (N - want)]
            elif R is None:
                more = [-want * N]
            else:
                x, c = (want - lam) / R[0], R[0] * self.dnu(u).sum(1)
                more = [-want * N, .5 * R[0] * x ** 2, (want - (c * level() + lam) / (c + 1)) * (N - R[1] - x)]
            for t in more:
                E, noise = E + t, noise + torch.finfo(t.dtype).eps * t.abs()
            return E, noise
        E, noise = objective(u, Y, BY, lam)
        best = want.new_full((2, rows), math.inf)                            # the least residual and level error so far
        still, held, full = torch.zeros_like(want), torch.zeros_like(want) > 0, torch.zeros_like(want) == 0
        for it in range(maxit + 1):
            D = self.dnu(u)
            phi = BY + self.b
            if n is not None:
                lam = ((u + phi[:, 0]) * self._share(u)).sum(1)
            ru, rp = lam[:, None] - phi[:, 0] - u, -phi[:, 1:]               # minus the residuals
            metric = (D / (1 + D * self.diag)).sqrt()
            norm = lambda l, q: torch.maximum((metric * l.abs()).amax(1), (q.abs() * self.pdiag.sqrt()).amax((1, 2)))
            res, off = norm(ru, rp), ru.abs().amax(1)
            # what rounding leaves: of the operator (a, b for the residual and the levels), right once a step brought nothing
            # down; and of the levels' last digit through their own electrons (c, d), the largest atom's, which may hide
            # another's error: after two such steps
            last = 16 * torch.finfo(u.dtype).eps * u.abs() * D * self.diag
            a, b = 16 * eps * norm(BY[:, 0], BY[:, 1:]), 16 * eps * BY[:, 0].abs().amax(1)
            c, d = a + (metric * last).amax(1), b + last.amax(1)
            now = torch.stack([res, off])
            still = torch.where((now < .5 * best).any(0) | ~full, 0., still + 1)
            best = torch.minimum(best, now)
            small = lambda v, limit, x, y: (v <= limit) | (v <= x) & (still >= 1) | (v <= y) & (still >= 2)  # noqa: E731
            # (rows need not stand still together: one that passed holds while it stays within rounding)
            held = small(res, tol, a, c) & small(off, level_tol, b, d) | held & (res <= c) & (off <= d)
            if bool(held.all()) and (it or start is None):
                N = None if n is None and R is None else want.clone() if n is not None else Y[:, 0].sum(1)
                return State(u, p, lam, N, it, self.calls - calls0, halvings, float(res.max()), float(off.max()), R is not None)
            if it == maxit:
                raise FillingError(f"Newton: residual {float(res.max()):.1e}, levels off by {float(off.max()):.1e} eV after {maxit} steps")
            forcing = float(res.max().sqrt().clamp(1e-6, .1))                # inexact far from the solution
            while True:
                h, soft = D.sqrt(), 1 / (1 + D * self.diag)
                if R is None:
                    z, dp, Bz = self._linear(D, h * ru, rp, forcing, n is not None)
                else:                                                        # (A + r h h^T) v = b from A v1 = b, A v2 = h
                    z, dp, Bz = self._linear(D.repeat(2, 1), torch.cat([h * ru, h]), torch.cat([rp, torch.zeros_like(rp)]), forcing, False)
                    line = R[0] * (h * z[:rows]).sum(1) / (1 + R[0] * (h * z[rows:]).sum(1))
                    z, dp, Bz = (v[:rows] - line.view(-1, *[1] * (v.dim() - 1)) * v[rows:] for v in (z, dp, Bz))
                du = ru - Bz[:, 0]                                           # z / h for the exact z, without the division
                if R is not None:                                            # the shift that belongs to the electrons this du
                    line = R[0] * (h * z + soft * h * (h * du - z)).sum(1) / (1 + R[0] * (soft * D).sum(1))     # adds: the
                    du = du - line[:, None]                                  # same for the exact z; else r times its error
                if n is not None:
                    c = (soft * D).sum(1)
                    du = du - torch.where(c > 0, (soft * h * (h * du - z)).sum(1) / torch.where(c > 0, c, 1.), 0.)[:, None]
                du = du - h * self.diag * soft * (h * du - z)                # an inexact z: its residual, preconditioned
                slope = -(D * ru * du).sum(1) - (rp * dp).sum((1, 2))
                if forcing <= 1e-6 or bool((slope <= 0).all()):              # (certain only for the exact step)
                    break
                forcing = max(1e-6, .01 * forcing)
            t = torch.ones_like(E)
            while True:
                u1, p1, lam1 = u + t[:, None] * du, p + t[:, None, None] * dp, lam
                if n is not None:
                    u1 = self._to_count(u1, want)
                elif R is not None:
                    u1, lam1 = self._to_line(u1, lam - t * line, want, *R)
                Y1 = self._y(self.nu(u1), p1)
                BY1 = self.B(Y1)
                E1, noise1 = objective(u1, Y1, BY1, lam1)
                high = E1 > E + 1e-4 * t * slope.clamp(max=0.) + 1e3 * noise
                if not bool(high.any()):
                    break
                t = torch.where(high, .5 * t, t)
                halvings += 1
                if float(t.min()) < 1e-20:
                    raise FillingError("line search: the energy does not fall along the Newton step")
            full = (t >= 1) | ((u1 == u).all(1) & (p1 == p).flatten(1).all(1))         # (a shortened step may gain slowly)
            u, p, lam, Y, BY, E, noise = u1, p1, lam1, Y1, BY1, E1, noise1

    @torch.no_grad()
    def capacitance(self, st, tol=1e-2):
        """dn/dmu (e / eV, rows) of the states at fixed geometry, for one linear solve; inside a gap ~0 (its inverse, the
        quadratic lock's k, has no bound there)."""
        D = self.dnu(st.u)
        h = D.sqrt()
        return (h * self._linear(D, h, torch.zeros_like(st.p), tol, False)[0]).sum(1)

    # ---- derivatives of the solution ----------------------------------------------------------------
    def implicit(self, st, gu, gp, glam=None, tol=1e-8):
        """The scalar s whose gradient in everything the frame depends on is that of a loss through the states, given the
        loss's gradients gu, gp, glam in the leaves st.u, st.p, st.lam (glam: fixed n only). ds = -w . dF, J^T w = g.
        tol: of the linear solve, relative to its right-hand side."""
        if not torch.is_grad_enabled():
            raise RuntimeError("implicit() returns a scalar to differentiate: call it with gradients enabled")
        if st.series:
            raise ValueError("implicit: of states at given mu or n, not behind a resistance (their n answers to everything)")
        fixed_n = st.n is not None
        u, p, lam = st.u.detach(), st.p.detach(), st.lam.detach()
        with torch.no_grad():
            D = self.dnu(u)
            h, total = D.sqrt(), D.sum(1)
            count = -((glam if glam is not None else 0.) + gu.sum(1)) if fixed_n else None
            if fixed_n and bool(((total == 0) & (count != 0)).any()):        # (a loss on the charges alone needs no level)
                raise FillingError("implicit: no density of states at the level at this T")
            z, wp, q = self._linear(D, torch.zeros_like(gu), gp, tol, fixed_n, count, self._y(gu, torch.zeros_like(p)))
            wu = gu + h * z
            if fixed_n:
                wn = -((h * z).sum(1) + (D * q[:, 0]).sum(1)) / torch.where(total > 0, total, 1.)
        d = self.nu(u)
        phi = self.B(self._y(d, p)) + self.b
        s = -(wu * (u + phi[:, 0] - lam[:, None])).sum() - (wp * phi[:, 1:]).sum()
        return s - (wn * (d.sum(1) - st.n)).sum() if fixed_n else s


# ---- the film's own filling, all potentials held (offline labels, checks) -------------------------------
def film_level(f, u0, n, T):
    """The shift c of the level, from the neutral state's levels u0 (N,) with all potentials held, that adds n (rows)
    electrons when the bands are filled at T: sum nu(u0 + c; T) = n. The counterpart of filling neutral DFT bands
    rigidly. One Newton step, of the logarithms (however few states there are at the level), carries the gradient."""
    g = f.at(T)
    with torch.no_grad():
        c = (g._to_count(u0.expand(len(n), -1), n) - u0).mean(1)
    r, slope = g._balance(u0 + c[:, None], n)
    return c - r / slope.detach()


def film_atoms(f, u0, n, T):
    """The electrons each atom takes in film_level's filling, per electron of the film: (rows, atoms), each row sums to 1."""
    return (f.at(T).nu(u0 + film_level(f, u0, n, T)[:, None]) - f.nu(u0)) / n[:, None]
