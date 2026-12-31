"""Checks of the charge lock's filling mode (filling.py, lock.ChargeLock(filling=...)): CPU, float64, randomised weights.

  1 the quadratic lock is untouched: no key in its config, no module, no state; refusals of either mode's calls
  2 heads at 0 and mix 0: energy, mu, forces, charges and dipoles of the quadratic lock at any n and T
  3 states against a dense Newton solution without conjugate gradients
  4 fixed n against fixed mu; dE/dn = mu; dn/dmu against the solver's capacitance
  5 forces against energy differences at fixed mu and fixed n, edges averaged, a pair crossing the averaging's reach
  6 a level that jumps across the gap: the start from the neutral state finds the electrons, whatever the tolerance; the state
    with no charge in a wide gap at low T has the unique level, from any start; no states at all at the level
  7 behind a resistance: the circuit's equation holds; r -> 0 is fixed mu, r -> inf fixed n; across the gap; forces
  8 symmetry: rotation, translation, permutation, a doubled cell
  9 implicit derivatives of a loss on states, forces and levels against differences, the edge average's weights included
 10 float32 operator against float64; load_lock round trip; another smearing
"""
import math
from types import SimpleNamespace

import pytest
import torch

from ictc_volth.charge_lock.filling import FillFrame, FillingError, film_atoms, film_level
from ictc_volth.charge_lock.lock import ChargeLock, forces, load_lock
from test_charge_lock_md import hex_cell, toy

pytest.importorskip("vesin_torch", reason="the default neighbour list needs the optional pme dependency")
F64 = torch.float64
N3 = torch.tensor([-.15, 0., .15], dtype=F64)


def model(filling=None, seed=1, scale=.1, gap=1.5, asym=.5):
    """A randomised lock; with filling: bands with this gap and asymmetry, both with some spread over the atoms."""
    torch.manual_seed(seed)
    m = ChargeLock(levels=2, filling=filling).double()
    g = torch.Generator().manual_seed(seed + 50)
    with torch.no_grad():
        for k, p in m.named_parameters():
            if not k.startswith(("gap.", "asym.", "edges.")):
                p.add_(scale * torch.randn(p.shape, generator=g, dtype=F64) * (p.abs().mean() + .1))
        if filling is not None:
            for h, v in ((m.gap, gap), (m.asym, asym)):
                h[2].weight.add_(.1 * torch.randn(h[2].weight.shape, generator=g, dtype=F64))
                h[2].bias.fill_(v)
            if m.edges is not None:
                m.edges.b[2].weight.add_(.3 * torch.randn(m.edges.b[2].weight.shape, generator=g, dtype=F64))
    return m.requires_grad_(False)


@pytest.fixture(scope="module")
def film():
    x, cell, Z, bnd = toy(1, n=10, a=8.)
    return x.double(), cell.double(), Z, bnd


FILL = dict(smear=.136, reach=6.)


def test_quadratic_untouched(film):
    x, cell, Z, bnd = film
    q, f = model(), model(FILL)
    assert "filling" not in q.config and not any(k.startswith(("gap", "asym", "edges", "mix")) for k in q.state_dict())
    assert q.filling is None and q.filling_parameters() == [] and q.reach == q.rc
    assert f.config["filling"] == dict(smear=[.136, .136], reach=6.) and f.reach == 6.
    assert {id(v) for k, v in f.named_parameters() if k not in q.state_dict()} == {id(v) for v in f.filling_parameters()}
    assert all(torch.equal(v, f.state_dict()[k]) for k, v in q.state_dict().items())       # the same initial network
    fr = f.frame(x, cell, Z, bnd, level=1)
    for call in (fr.solve, lambda: fr.amk(None), lambda: q.frame(x, cell, Z, bnd, smear=.1), lambda: fr.states(),
                 lambda: q.frame(x, cell, Z, bnd).states(mu=[-4.], series=(1., 0.)), lambda: ChargeLock(filling=dict(smear=0.)),
                 lambda: ChargeLock(filling=dict(smear=[.1, .1])), lambda: ChargeLock(filling=dict(smear=.1, width=3.)),
                 lambda: ChargeLock(filling={}), lambda: f.frame(x, cell, Z, bnd, smear=0.),
                 lambda: forces(f.frame(x.clone().requires_grad_(), cell, Z, bnd), nx=[.1, .1])):
        with pytest.raises(ValueError):
            call()


def test_no_bond_term(film, tmp_path):
    """'bonds' False: the lock whose kappa is 0, without the term's modules; without the key the term is there."""
    x, cell, Z, bnd = film
    f, g = model(FILL), ChargeLock(levels=2, filling=FILL | dict(bonds=False)).double().requires_grad_(False)
    own = {k: v for k, v in f.state_dict().items() if not k.startswith("bond")}
    assert len(own) < len(f.state_dict()) and set(g.state_dict()) == set(own) and f.bonds and not g.bonds
    assert f.config["filling"] == ChargeLock(levels=2, filling=FILL | dict(bonds=True)).config["filling"] and "bonds" not in f.filling
    g.load_state_dict(own)
    torch.save(dict(model=g.state_dict(), config=g.config), tmp_path / "g.pt")
    h = load_lock(tmp_path / "g.pt")[0].double()
    assert h.config == g.config and h.filling["bonds"] is False
    n, xg, out = torch.tensor([-.8, -.15, 0., .15, .8], dtype=F64), x.clone().requires_grad_(), []
    with_term = f.frame(xg, cell, Z, bnd, level=1).states(nx=n, tol=1e-11)
    full = f.parameters_of

    def zero(*a, **k):
        P = full(*a, **k)
        return dict(P, kappa=0 * P["kappa"])
    f.parameters_of = zero
    for m in (f, g, h):
        s = m.frame(xg, cell, Z, bnd, level=1).states(nx=n, tol=1e-11)
        out.append([s[k].detach() for k in ("energy", "mu", "Y")] + [torch.autograd.grad(e, xg, retain_graph=True)[0] for e in s["energy"]])
    assert float((with_term["Y"].detach() - out[0][2]).abs().max()) > 1e-4                 # (the term does something here)
    for other in out[1:]:
        assert max(float((a - b).abs().max()) for a, b in zip(out[0], other)) < 1e-8
    for v in (0, 1, "no", None):
        with pytest.raises(ValueError, match="bonds="):
            ChargeLock(filling=FILL | dict(bonds=v))


@pytest.mark.parametrize("T", [.136, .025])
def test_quadratic_limit(film, T):
    x, cell, Z, bnd = film
    q, f = model(), model(FILL)
    with torch.no_grad():
        for h in (f.gap, f.asym):
            h[2].weight.zero_(), h[2].bias.zero_()
        f.mix.zero_()
    n = torch.tensor([-1.2, -.15, 0., .15, .8], dtype=F64)
    xg = x.clone().requires_grad_()
    a = q.frame(xg, cell, Z, bnd, level=1, tol=1e-13)
    b = f.frame(xg, cell, Z, bnd, level=1, smear=T)
    sa = a.states(nx=n)
    for kw in (dict(nx=n), dict(mu=sa["mu"])):
        sa, sb = a.states(**kw), b.states(**kw, tol=1e-11)
        for k in ("energy", "E", "n", "mu", "Y"):
            assert float((sa[k] - sb[k]).abs().max()) < 1e-8, k
        for r in range(len(n)):
            Fa, Fb = (torch.autograd.grad(s["energy"][r], xg, retain_graph=True)[0] for s in (sa, sb))
            assert float((Fa - Fb).abs().max()) < 1e-8


@pytest.mark.parametrize("gap,T", [(1.5, .136), (1.5, .025), (-.5, .05)])
def test_dense(film, gap, T):
    x, cell, Z, bnd = film
    f = model(FILL, gap=gap).frame(x, cell, Z, bnd, level=1, smear=T).filling
    n, N = len(x), 4 * len(x)
    eye = torch.eye(N, dtype=F64).reshape(N, 4, n)
    M = f.B(eye).reshape(N, N)
    assert float((M - M.T).abs().max() / M.abs().max()) < 1e-12
    want = torch.tensor([-.4, .3], dtype=F64)
    st = f.solve(n=want, tol=1e-10)
    for r in range(2):                                 # Newton on (u, p, lam) in the full matrix, the charge in twelve parts
        s0 = f.solve(n=torch.zeros(1, dtype=F64), tol=1e-10)
        v = torch.cat([s0.u[0], s0.p[0].reshape(-1), s0.lam]).detach()
        for part in range(12):
            for _ in range(60):
                u, p, lam = v[:n], v[n:N], v[N]
                y = torch.cat([f.nu(u), p])
                phi = M @ y + f.b.reshape(-1)
                R = torch.cat([u + phi[:n] - lam, phi[n:], (y[:n].sum() - want[r] * (part + 1) / 12)[None]])
                if float(R.abs().max()) < 1e-12:
                    break
                J = torch.zeros(N + 1, N + 1, dtype=F64)
                J[:N, :N] = M * torch.cat([f.dnu(u), torch.ones(N - n, dtype=F64)])
                J[:n, :n] += torch.eye(n, dtype=F64)
                J[:n, N], J[N, :n] = -1, f.dnu(u)
                step = torch.linalg.solve(J, R)
                v = v - step * min(1., 4 * T / float(step[:n].abs().max().clamp_min(1e-12)))
        assert float((f.nu(v[:n]) - f.nu(st.u[r])).abs().max()) < 1e-8
        assert float((v[n:N] - st.p[r].reshape(-1)).abs().max()) < 1e-8
        assert abs(float(v[N] - st.lam[r])) < 1e-8


@pytest.mark.parametrize("gap,T", [(1.5, .136), (1.5, .025), (0., .136)])
def test_ensembles(film, gap, T):
    x, cell, Z, bnd = film
    f = model(FILL, gap=gap).frame(x, cell, Z, bnd, level=1, smear=T).filling
    n = torch.tensor([-.4, -.15, .15, .4], dtype=F64)
    A = f.solve(n=n, tol=1e-11)
    B = f.solve(mu=A.lam.detach(), tol=1e-11)
    assert float((f.nu(B.u).sum(1) - n).abs().max()) < 1e-8
    E = lambda m: (lambda s: f.lagrangian(s.u, s.p, s.lam, s.n).detach())(f.solve(n=m, tol=1e-11))
    assert float(((E(n + 1e-4) - E(n - 1e-4)) / 2e-4 - A.lam.detach()).abs().max()) < 1e-6
    N = lambda mu: f.nu(f.solve(mu=mu, tol=1e-11).u).sum(1)
    C = f.capacitance(A, tol=1e-8)
    fd = (N(A.lam.detach() + 1e-5) - N(A.lam.detach() - 1e-5)) / 2e-5
    assert float((C / fd - 1).abs().max()) < 1e-5


def test_forces(film):
    x, cell, Z, bnd = film
    for T in (.136, .025):
        m = model(FILL)
        at = lambda y, **kw: m.frame(y, cell, Z, bnd, level=1, smear=T).states(**kw, tol=1e-11)
        s0 = at(x, nx=0.)
        edge = float(s0["mu"]) + .7                        # near the conduction edge at the low T
        for kw in (dict(mu=float(s0["mu"])), dict(mu=edge), dict(nx=.2), dict(nx=-.2)):
            y = x.clone().requires_grad_()
            F = -torch.autograd.grad(at(y, **kw)["energy"].sum(), y)[0]
            for a, d in ((0, 0), (3, 2), (7, 1)):
                e = []
                for h in (1e-4, -1e-4):
                    z = x.clone()
                    z[a, d] += h
                    e.append(float(at(z, **kw)["energy"]))
                assert abs(float(F[a, d]) + (e[0] - e[1]) / 2e-4) < 2e-6, (T, kw, a, d)
    # two atoms across the reach of the edges' average (and outside the network's cutoff)
    c = hex_cell(30., 40.).double()
    from test_charge_lock_md import boundary
    m = model(dict(smear=.05, reach=8.))
    U = lambda r: m.frame(torch.tensor([[0., 0., 12.], [r, 0., 12.]], dtype=F64), c, torch.tensor([83, 52]), boundary(40.), level=1).states(nx=.1, tol=1e-12)
    e = [float(U(8 + h)["energy"]) for h in (-2e-3, -1e-3, 0., 1e-3, 2e-3)]
    assert abs(e[1] + e[3] - 2 * e[2]) < 1e-9 and abs((e[3] - e[2]) - (e[2] - e[1])) < 1e-9


def test_gap_jump(film):
    x, cell, Z, bnd = film
    for gap, T in ((1.5, .025), (3., .025), (3., .01)):
        m = model(FILL, gap=gap)
        for es in (F64, torch.float32):
            f = m.frame(x, cell, Z, bnd, level=1, smear=T, es_dtype=es).filling
            zero = f.solve(n=torch.zeros(1, dtype=F64), tol=1e-7)
            assert abs(float(f.nu(zero.u).sum())) < 1e-14
            for sign in (1, -1):
                mu = zero.lam.detach() + sign * (.5 * gap + .5)
                right = f.solve(mu=mu, tol=1e-7, start=(zero.u + sign * (.5 * gap + .5), zero.p))
                N = float(f.nu(right.u).sum())
                assert sign * N > .01
                for tol in (1e-5, 1e-7):
                    st = f.solve(mu=mu, tol=tol, start=(zero.u, zero.p))
                    assert abs(float(f.nu(st.u).sum()) - N) < (1e-4 if es == F64 else 1e-3), (gap, T, es, tol)
            # no charge: one level, wherever the start; at 1 meV there are no states left at it
            far = [f.solve(n=torch.zeros(1, dtype=F64), tol=1e-7, start=(zero.u + s, zero.p)).lam for s in (-1., 1.)]
            assert abs(float(far[0] - far[1])) < 1e-5
            g = f.at(1e-3)
            st = g.solve(n=torch.zeros(1, dtype=F64), tol=1e-7)
            assert gap < 3 or float(g.dnu(st.u).sum()) == 0.
            assert math.isfinite(float(st.lam)) and abs(float(st.lam - zero.lam)) < .2


@pytest.mark.parametrize("gap,T", [(1.5, .136), (1.5, .025), (0., .05)])
def test_series(film, gap, T):
    x, cell, Z, bnd = film
    m = model(FILL, gap=gap)
    fr = m.frame(x, cell, Z, bnd, level=1, smear=T)
    f = fr.filling
    n0 = torch.tensor([-.1, 0., .1, .1], dtype=F64)
    mid, start = f.solve(n=torch.zeros(1, dtype=F64), tol=1e-10).lam.detach(), f.solve(n=n0, tol=1e-10).lam.detach()
    mu = mid + torch.tensor([1.2, 1.2, -1.2, 0.], dtype=F64)             # through the gap, out of it, into it
    for r in (1e-6, .3, 30., 3e4, 1e9):
        st = f.solve(mu=mu, series=(r, n0), tol=1e-10)
        n = f.nu(st.u).sum(1)
        assert float((st.lam + r * (n - n0) - mu).abs().max()) < 1e-7 * max(1., r * 1e-3), (gap, T, r)
        assert st.newton < 25, (gap, T, r, st.newton)                    # (an inexact step leaves no error times r)
        same = f.solve(n=n.detach(), tol=1e-10)                          # the physical state at that charge
        assert float((f.nu(same.u) - f.nu(st.u)).abs().max()) < 1e-7
        assert bool(((n - n0) * (mu - start) >= -1e-12).all())      # it charges the right way
    fixed = f.nu(f.solve(mu=mu, tol=1e-10).u).sum(1)
    assert float((f.nu(f.solve(mu=mu, series=(1e-6, n0), tol=1e-10).u).sum(1) - fixed).abs().max()) < 1e-5
    assert float((f.nu(f.solve(mu=mu, series=(1e9, n0), tol=1e-10).u).sum(1) - n0).abs().max()) < 1e-8
    y = x.clone().requires_grad_()
    s = m.frame(y, cell, Z, bnd, level=1, smear=T).states(mu=mu, series=(3., n0), tol=1e-11)
    F = torch.autograd.grad(s["energy"][0], y, retain_graph=True)[0]
    G = torch.autograd.grad(m.frame(y, cell, Z, bnd, level=1, smear=T).states(nx=s["n"], tol=1e-11)["energy"][0], y)[0]
    assert float((F - G).abs().max()) < 1e-8 and float((s["energy"] - s["E"]).abs().max()) < 1e-12
    with pytest.raises(ValueError):                                      # its n is no given number
        f.implicit(st, torch.zeros_like(st.u), torch.zeros_like(st.p), torch.zeros_like(st.lam))


def test_series_steps(film):
    """Large resistances with an inexact, float32 solver: a few steps from the state before, whatever r."""
    x, cell, Z, bnd = film
    f = model(FILL).frame(x, cell, Z, bnd, level=1, smear=.136, es_dtype=torch.float32, es_tol=1e-6).filling
    n0 = torch.tensor([.1], dtype=F64)
    a = f.solve(n=n0, tol=1e-6)
    for r in (1e2, 1e4, 1e6, 1e8, 1e12):
        cold = f.solve(mu=a.lam + .3, series=(r, n0), tol=1e-6)
        warm = f.solve(mu=a.lam + .32, series=(r, n0), start=(cold.u, cold.p), tol=1e-6)
        assert cold.newton <= 10 and warm.newton <= 4, (r, cold.newton, warm.newton)
    # next to no states at the level: a capacitance and a level still come out
    g = model(FILL, gap=3.).frame(x, cell, Z, bnd, level=1, smear=1e-3).filling
    st = g.solve(n=torch.zeros(1, dtype=F64), tol=1e-7)
    for s in torch.linspace(-.9, .9, 31).tolist():
        st.u.data.copy_(g.mid + s)
        assert 0 <= float(g.capacitance(st)) < 1.
    # at 1 meV nothing is left at the level: it moves against the atoms' levels all the same
    u0 = g.mid.detach().clone().requires_grad_()
    c = film_level(g, u0, torch.zeros(1, dtype=F64), 1e-3)
    assert math.isfinite(float(c)) and abs(float(torch.autograd.grad(c.sum(), u0)[0].sum()) + 1) < 1e-9


class Dense(FillFrame):
    """Atoms without dipole fields and a given operator between their charges."""

    def __init__(self, B, mid, gap, Dm, Dp, T, dtype=F64):
        v = lambda a: torch.tensor(a, dtype=F64)
        self.fr, self.n, self.T, self.O = SimpleNamespace(cdt=dtype), len(mid), T, v(B)
        self.mid, self.gap, self.Dm, self.Dp, self.b = v(mid), v(gap), v(Dm), v(Dp), torch.zeros(4, len(mid), dtype=F64)
        self.diag, self.pdiag = self.O.diagonal(), torch.ones(3, len(mid), dtype=F64)
        self.calls, self._u0, self._g0 = 0, None, None

    def B(self, Y):
        self.calls += 1
        return torch.cat([(Y[:, 0] @ self.O)[:, None], Y[:, 1:]], 1).to(self.fr.cdt).to(Y)


def test_stiff_atoms():
    """Two atoms held at one charge by 1e5 eV / e^2. The rounding of one with 1e8 states per eV must not hide that the other
    is 0.1 eV from its level (at this T of 7e-14 eV an error is right as well); opposite atoms of next to no gap at a T of
    1e-6 eV and below."""
    B = [[1 + 1e5, -1e5], [-1e5, 1 + 1e5]]
    f = Dense(B, [-5., -3.1], [0., .1], [5e-9, 1.], [2e8, 1.], 1e-5 / (2e8 * math.log(2)))
    try:
        st = f.solve(mu=torch.tensor([-3.99999], dtype=F64))
        assert f.nu(st.u)[0, 1] > 4e-6 and st.level < .1
    except FillingError as err:
        print(err)
    for T in (1e-3, 1e-6, 2. ** -40):
        f = Dense(B, [-1., 1.], [2. ** -32] * 2, [1e-5, 1e5], [1e5, 1e-5], T)
        st = f.solve(n=torch.zeros(1, dtype=F64))
        d = f.nu(st.u)[0]
        print(f"T {T:.0e}: steps {st.newton}, halvings {st.halvings}, electrons {d.tolist()}, levels off by {st.level:.1e} eV")
        assert abs(float(d[0]) - 5e-6) < 2e-7 and float((d @ f.O + st.u[0] - st.lam).abs().max()) < 1e-5


    # a state just below its band's edge at small T: a full step gains less than half while the stiff one's rounding is larger
    f = Dense([[1e3, 0.], [0., 8.]], [-2.9999, -4.], [0., 2.], [1e8, .1], [1e8, .1], 1e-6)
    st = f.solve(mu=torch.tensor([-2.9999], dtype=F64), start=(torch.tensor([[-2.9999, -3.00001]], dtype=F64), torch.zeros(1, 3, 2, dtype=F64)))
    print("beside a stiff atom: electrons", float(f.nu(st.u)[0, 1]))
    assert abs(float(f.nu(st.u)[0, 1]) / 5.5575e-6 - 1) < 1e-3


@pytest.mark.parametrize("T", [.136, .025, .01, 1e-3])
def test_unlike_gaps(T):
    """Atoms without a gap beside ones with a wide one (a film on an oxide), neutral: the rounding of the number of electrons
    has more energy than what the insulating atoms' levels gain. The levels of those (no states there) follow the potential."""
    B4 = [[30., 12., 10., 8.], [12., 30., 8., 10.], [10., 8., 30., 12.], [8., 10., 12., 30.]]
    zero = torch.zeros(1, dtype=F64)
    for B, gap, b in (([[30., 15.], [15., 30.]], [0., 3.], [0., .4]), (B4, [1.5, 1.5, 4., 4.], [0., 0., .3, .5]), (B4, [.2, .2, 3., 3.], [0., 0., .3, .5])):
        f = Dense(B, [-4.5] * len(b), gap, [.5] * len(b), [.5] * len(b), T)
        f.b[0] = torch.tensor(b, dtype=F64)
        for kw in (dict(n=zero), dict(n=zero - 1e-4), dict(mu=zero - 4., series=(1e9, zero)), dict(mu=zero - 4., series=(1e-6, zero))):
            st = f.solve(tol=1e-8, **kw)
            d = f.nu(st.u)[0]
            off = float((st.lam - d @ f.O - f.b[0] - st.u[0]).abs().max())
            print(f"T {T}, gaps {gap}, {list(kw)}: steps {st.newton}, halvings {st.halvings}, levels off by {off:.1e} eV")
            assert off < 1e-7 and st.newton < 10 and (st.n is None or abs(float(d.sum() - st.n)) < 1e-12)


def test_number_of_electrons():
    """The level of a given number of electrons: where the first Newton step of the logarithms is below the rounding of the
    levels though far from the zero, and where the level moves by hundreds of eV; ln(1 + e^x) beyond torch's threshold."""
    one = torch.ones(1, dtype=F64)
    f = Dense([[1.]], [0.], [0.], [1.], [1.], 1e-16)
    assert abs(float(f.nu(f.solve(n=.1 * one).u).sum()) - .1) < 1e-12
    f = Dense([[20., 5.], [5., 20.]], [-4.5, -4.4], [1., 1.], [1e-4] * 2, [1e-4] * 2, .025)
    st = f.solve(n=.15 * one)
    assert abs(float(f.nu(st.u).sum()) - .15) < 1e-12 and abs(float(st.lam) - 748) < 5
    a = torch.tensor([19.999, 20.001, 25., 36., 41.], dtype=F64)
    want = torch.tensor([v + math.log1p(math.exp(-v)) for v in a.tolist()], dtype=F64)
    f = Dense([[1.]], [0.], [0.], [1e-300], [1.], .025)
    assert float((f.nu(.025 * a[:, None])[:, 0] / (.025 * want) - 1).abs().max()) < 1e-15


def test_rows_at_rounding():
    """Three states of one atom in float32, whose residuals go round among a few values of rounding: every row passes in its
    own steps, not all in one."""
    e = 2. ** -23
    f = Dense([[.5]], [0.], [0.], [1.], [1.], 2. ** -10, dtype=torch.float32)
    start = 2 + 2 * e * torch.tensor([[3.], [6.], [7.]], dtype=F64) / 13
    st = f.solve(mu=torch.full((3,), 3 + 15 * e / 13, dtype=F64), start=(start, torch.zeros(3, 3, 1, dtype=F64)), tol=1e-12)
    print("rows at rounding: steps", st.newton, "levels off by", st.level)
    assert st.newton < 20 and st.level < 1e-6
    # a neutral atom, its level exact, beside a large dipole whose equation stays at the operator's rounding
    f = Dense([[1.]], [0.], [0.], [1.], [1.], .025, dtype=torch.float32)
    f.b[1, 0] = -(32 + 2. ** -19)
    st = f.solve(mu=torch.zeros(1, dtype=F64), tol=1e-7)
    assert st.newton < 5 and st.residual < 1e-5 and st.level == 0


def test_symmetry(film):
    x, cell, Z, bnd = film
    m = model(FILL)
    U = lambda x_, c_, Z_, n: float(m.frame(x_, c_, Z_, bnd, level=1, smear=.05).states(nx=n, tol=1e-11)["energy"])
    E = U(x, cell, Z, .15)
    t = .7
    R = torch.tensor([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1.]], dtype=F64)
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(5))
    assert abs(U(x @ R.T, cell @ R.T, Z, .15) - E) < 1e-8
    assert abs(U(x + torch.tensor([1.3, -.4, 0.], dtype=F64), cell, Z, .15) - E) < 1e-8
    assert abs(U(x[perm], cell, Z[perm], .15) - E) < 1e-8
    big = cell * torch.tensor([[2.], [1.], [1.]], dtype=F64)
    assert abs(U(torch.cat([x, x + cell[0]]), big, Z.repeat(2), .30) - 2 * E) < 1e-7


def test_implicit(film):
    x, cell, Z, bnd = film
    m = model(FILL)
    g = torch.Generator().manual_seed(9)
    names = [k for k, _ in m.named_parameters()]
    pick = ["chi.0.weight", "eta.0.weight", "kp.0.weight", "bond.0.weight", "sig.weight", "zeta.weight", "gap.2.weight", "asym.2.weight",
            "edges.b.2.weight", "edges.center.weight"]
    assert set(pick) <= set(names)
    par = dict(m.named_parameters())
    dirs = {k: torch.randn(par[k].shape, generator=g, dtype=F64) * par[k].abs().mean().clamp_min(.05) for k in pick}
    W = torch.randn(3, len(x), 3, generator=g, dtype=F64)

    def loss(T, grad):
        y = x.clone().requires_grad_()
        f = m.frame(y, cell, Z, bnd, level=1, smear=T).filling
        st = f.solve(n=N3, tol=1e-12)
        E = f.lagrangian(st.u, st.p, st.lam, st.n)
        F = torch.stack([-torch.autograd.grad(e, y, create_graph=True)[0] for e in E])
        n = torch.tensor([-.1, .1], dtype=F64)
        L = (F * W).sum() + 5 * F.square().sum() + (st.lam * torch.tensor([1., -.5, 2.], dtype=F64)).sum() + (f.columns(st)[2, 1:] ** 2).sum() \
            + film_level(f, st.u[1], n, .025).square().sum() + film_atoms(f, st.u[1], n, .05).square().sum()
        if not grad:
            return float(L)
        gu, gp, gl = torch.autograd.grad(L, [st.u, st.p, st.lam], retain_graph=True)
        gr = torch.autograd.grad(L + f.implicit(st, gu, gp, gl, tol=1e-12), [par[k] for k in pick])
        return {k: float((v * dirs[k]).sum()) for k, v in zip(pick, gr)}
    for T in (.136, .05):
        for k in pick:
            par[k].requires_grad_(True)
        an = loss(T, True)
        for k in pick:
            par[k].requires_grad_(False)
        for k in pick:
            v, old = [], par[k].detach().clone()
            for s in (1, -1, 2, -2):
                with torch.no_grad():
                    par[k].copy_(old + s * 1e-4 * dirs[k])
                v.append(loss(T, False))
            with torch.no_grad():
                par[k].copy_(old)
            fd = (8 * (v[0] - v[1]) - (v[2] - v[3])) / 12e-4
            assert abs(an[k] - fd) < 1e-5 * max(abs(fd), 1e-2), (T, k, an[k], fd)


def test_precision_and_files(film, tmp_path):
    x, cell, Z, bnd = film
    m = model(dict(smear=[.1, .136], reach=6.))
    for T in (None, .025):
        for kw in (dict(nx=.1), dict(mu=-4.2)):
            a, b = (m.frame(x.clone().requires_grad_(), cell, Z, bnd, level=1, es_dtype=d, es_tol=t, smear=T)
                    for d, t in ((F64, None), (torch.float32, 1e-6)))
            assert a.filling.T == (.136 if T is None else T)
            Fa, ia = forces(a, **kw)
            Fb, ib = forces(b, **kw)
            assert float((Fa - Fb).abs().max()) < 1e-4 and abs(float(ia["mu"] - ib["mu"])) < 1e-4 and ib["residual"] < 1e-4
    torch.save(dict(model=m.state_dict(), config=m.config, dtype="float64"), tmp_path / "l.pt")
    m2, _ = load_lock(tmp_path / "l.pt")
    assert m2.filling == m.filling and float(m2.mix) == 1.
    one = lambda k: float(k.frame(x, cell, Z, bnd, level=1).states(nx=.1)["energy"])
    assert one(m) == one(m2)
