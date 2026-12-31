"""Checks of h_response (CPU, float64; toy slab and randomised lock of test_charge_lock_model).

  1 v = d/dq_a + d/dn of the electrostatic energy E(q, n) (an electron moved from the gate reference to atom a),
    with n extra electrons minus without, by automatic differentiation; and v = k - [H y1] on the charges
  2 2x2 in-plane supercell with 4 n electrons: the same n v on every copy (H(n) at a fixed charge per area)
  3 slab moved along z by s: v changes by the same -4 pi e^2 s / A on every atom (only the uniform part of H)
  4 bond blocks summed with Bloch phases = the matrix form; Hermitian; a uniform v moves every level by n v

python -m pytest tests/test_charge_lock_h_response.py
"""
import math

import pytest
import torch

pytest.importorskip("vesin_torch", reason="the default neighbour list needs the optional pme dependency")

import test_charge_lock_model as M
from ictc_volth.charge_lock import charged_hamiltonian, electron_potential, response_blocks


@pytest.fixture(autouse=True)
def float64():
    with M._float64():
        yield


@pytest.fixture
def base():
    mdl = M.model()
    x, cell, Z, bnd = M.toy()
    fr = mdl.frame(x, cell, Z, bnd)
    Y = fr.solve()
    return mdl, x, cell, Z, bnd, fr, Y, electron_potential(fr, Y)


def test_derivative_of_the_electrostatic_energy(base):
    *_, fr, Y, v = base
    n = .37

    def grad(y, nx):
        y, nx = y.detach().clone().requires_grad_(), torch.tensor(nx, requires_grad=True)
        e = fr.slab.energy(y[None])[0] + nx * (fr.slab.gate_potential().detach() * y).sum() + nx ** 2 * fr.slab.gate_self()
        gy, gn = torch.autograd.grad(e, (y, nx))
        return gy[:fr.n] + gn

    y0, y1 = Y[0].reshape(-1), Y[1].reshape(-1)
    assert M.rel((grad(y0 + n * y1, n) - grad(y0, 0.)) / n, v) < 1e-9
    assert M.rel(fr.amk(Y)[2] - fr.H(Y)[1, 0], v) < 1e-9


def test_supercell_at_fixed_charge_per_area(base):
    mdl, x, cell, Z, bnd, *_, v = base
    x4 = torch.cat([x + torch.tensor(r) @ cell for r in ([0., 0, 0], [1., 0, 0], [0., 1, 0], [1., 1, 0])])
    fr = mdl.frame(x4, cell * torch.tensor([[2.], [2.], [1.]]), Z.repeat(4), bnd)
    assert M.rel(4 * electron_potential(fr, fr.solve()), v.repeat(4)) < 1e-8


def test_rigid_shift_is_uniform(base):
    mdl, x, cell, Z, bnd, *_, v = base
    s = .5
    fr = mdl.frame(x + torch.tensor([0., 0., s]), cell, Z, bnd)
    area = float(torch.linalg.cross(cell[0], cell[1]).norm())
    dv = electron_potential(fr, fr.solve()) - v
    assert float((dv + 4 * math.pi * M.E2 * s / area).abs().max()) < 1e-7 * float(v.abs().max())


def test_blocks_and_matrices(base):
    *_, v = base
    g = torch.Generator().manual_seed(3)
    N, w, k, n = 4, 3, torch.tensor([.21, .37]), -.6
    pairs = [(a, b, r) for a in range(N) for b in range(N) for r in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))]
    half = {p: .02 * torch.randn(w, w, generator=g) for p in pairs}
    S = torch.stack([half[a, b, r] + half[b, a, (-r[0], -r[1])].T + (torch.eye(w) if a == b and r == (0, 0) else 0)
                     for a, b, r in pairs])
    i, j = (torch.tensor([p[c] for p in pairs]) for c in (0, 1))
    ph = torch.exp(2j * math.pi * (torch.tensor([p[2] for p in pairs]).double() @ k))

    def bloch(b):
        out = torch.zeros(N, w, N, w, dtype=torch.complex128)
        for q in range(len(pairs)):
            out[i[q], :, j[q]] += ph[q] * b[q]
        return out.reshape(N * w, N * w)

    H0 = torch.randn(N * w, N * w, 2, generator=g)
    H0 = torch.view_as_complex(H0)
    H0, Sk, atom = H0 + H0.mH, bloch(S), torch.arange(N).repeat_interleave(w)
    H = charged_hamiltonian(H0, Sk, v[:N], n, atom)
    assert float((H - H0 - n * bloch(response_blocks(v[:N], S, i, j))).abs().max()) < 1e-12 * float(H.abs().max())
    assert float((H - H.mH).abs().max()) < 1e-12 * float(H.abs().max())
    X = torch.linalg.inv(torch.linalg.cholesky(Sk))
    e = lambda h: torch.linalg.eigvalsh(X @ h @ X.mH)
    u = torch.full((N,), 1.7)
    assert float((e(charged_hamiltonian(H0, Sk, u, n, atom, .2)) - e(H0) - (n * 1.7 + .2)).abs().max()) < 1e-10
