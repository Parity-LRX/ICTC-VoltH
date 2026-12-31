"""What reads the states of the charge lock in both modes: H(n) from the potential (h_response.state_potential) and the reference of the
short-range head (short_training.lock_reference). CPU, float64, randomised weights."""
import pytest
import torch

from ictc_volth.charge_lock.h_response import charged_hamiltonian, electron_potential, state_potential
from ictc_volth.charge_lock.short_training import lock_reference
from test_charge_lock_filling import FILL, film, model  # noqa: F401  (film: the fixture)

F64 = torch.float64


def test_potential(film):
    x, cell, Z, bnd = film
    n = torch.tensor([-.3, -.1, 0., .1, .3], dtype=F64)
    q = model()
    fr = q.frame(x, cell, Z, bnd, level=1, tol=1e-13)
    v = electron_potential(fr, fr.solve())
    Y = fr.states(nx=n)["Y"]
    assert float((state_potential(fr, Y, Y[2]) - n[:, None] * v).abs().max()) < 1e-9        # n v, the constant included
    flat = model(FILL)
    with torch.no_grad():
        for h in (flat.gap, flat.asym):
            h[2].weight.zero_(), h[2].bias.zero_()
        flat.mix.zero_()
    g = flat.frame(x, cell, Z, bnd, level=1)
    Y = g.states(nx=n, tol=1e-11)["Y"]
    assert float((state_potential(g, Y, Y[2]) - n[:, None] * v).abs().max()) < 1e-8         # no gap: the same
    for T in (.136, .025):
        fr = model(FILL).frame(x, cell, Z, bnd, level=1, smear=T)
        f, s = fr.filling, fr.states(nx=n, tol=1e-11)
        V = state_potential(fr, s["Y"], s["Y"][2])
        assert float(V[2].abs().max()) == 0. and float(V[3].abs().max()) > 1e-3
        # the levels u = lam - (electrostatics) - (bonds): what V must be, from the states alone
        i, j, k = fr.P["bi"], fr.P["bj"], fr.P["kappa"]
        d = s["Y"][:, 0]
        bonds = torch.zeros_like(d).index_add(1, i, k * (d[:, i] - d[:, j]))
        phi = s["mu"][:, None] - s["state"].u.detach() - bonds
        assert float((V - (phi - phi[2])).abs().max()) < 1e-8
        assert float((V[4] / .3 - V[3] / .1).abs().max()) > 1e-3                             # not n times a column


def test_hamiltonian():
    g = torch.Generator().manual_seed(2)
    M, atom = 9, torch.tensor([0, 0, 0, 1, 1, 2, 2, 2, 2])
    A, B = (torch.randn(M, M, 2, generator=g, dtype=F64) for _ in range(2))
    A, B = torch.view_as_complex(A), torch.view_as_complex(B)
    H0, S, V = A + A.mH, B @ B.mH + torch.eye(M), torch.randn(3, generator=g, dtype=F64)
    H = charged_hamiltonian(H0, S, V, 1., atom)
    assert float((H - H.mH).abs().max()) < 1e-14 and torch.equal(charged_hamiltonian(H0, S, 0 * V, 1., atom), H0)
    e = lambda h: torch.linalg.eigvals(torch.linalg.solve(S, h)).real.sort()[0]
    assert float((e(charged_hamiltonian(H0, S, 0 * V + .7, 1., atom)) - e(H0) - .7).abs().max()) < 1e-10     # one shift for all: of the levels


@pytest.mark.parametrize("filling", [None, FILL])
def test_short_range_reference(film, filling):
    x, cell, Z, bnd = film
    m, qs = model(filling), [-.15, 0., .15]
    E, F, info = lock_reference(m, x, cell, Z, bnd, 1, qs, 1e-11)
    assert E.shape == (3,) and F.shape == (3, len(x), 3) and not E.requires_grad and info["residual"] < 1e-9
    s = m.frame(x, cell, Z, bnd, level=1, tol=1e-12).states(nx=qs, tol=1e-11)
    assert float((E - s["energy"].detach()).abs().max()) < 1e-9
    mu = info["mu"] if filling else [info["m"] + info["k"] * q for q in qs]
    assert float((torch.tensor(mu, dtype=F64) - s["mu"]).abs().max()) < 1e-9
    for a, d in ((0, 2), (5, 0)):
        e = []
        for h in (1e-4, -1e-4):
            y = x.clone()
            y[a, d] += h
            e.append(lock_reference(m, y, cell, Z, bnd, 1, qs, 1e-11)[0])
        assert float((F[:, a, d] + (e[0] - e[1]) / 2e-4).abs().max()) < 2e-6
