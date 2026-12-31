"""Hamiltonian of the charged slab from the lock's electrostatics, without a density matrix or training:

  H(n) = H0 + n dH + c(n) S,    dH_ab = 1/2 (v_A(a) + v_A(b)) S_ab,    v = [C y1 + g] on the charges + g . y1 + 2 e_g

y1 is the lock's column of one extra electron, C, g and e_g its exact electrostatics with the boundary (lock,
slab_electrostatics), so v_A is the change, per extra electron, of the potential energy (eV) of an electron
spread over atom A's Gaussian. The constant g . y1 + 2 e_g refers it to the reservoir of the compensating
charge, as the lock's mu(n) = dE/dn = m + k n (one sheet: the boundary's gate reference). Because y1 is
stationary, v = k - [H y1] on the charges: k moves all levels together, the local response to y1's charges
shapes them. v scales as 1 / area: at a fixed charge per area n v and H(n) do not depend on the in-plane cell.

c(n) = 0 by default. It can align the Fermi level of H(n) with N0 + n electrons to the lock's mu(n), to remove
an error of H0's own Fermi level (needs that Fermi level, a diagonalisation at readout). Not for a slab with a
gap: there mu jumps across the gap between n < 0 and n > 0, which the filling gives and m + k n does not.

Linear in n, like the lock. Not included: exchange-correlation
and what a potential per atom cannot carry (the field on an atom, higher multipoles, orbital dependence).

A lock that fills bands (filling.py) has no column per electron: its charges y(n) bend. There
  H(n) = H0 + dH(n),    dH(n)_ab = 1/2 (V_A(a) + V_A(b)) S_ab,    V = [C dy + g dn] on the charges + g . dy + 2 e_g dn,
dy = y(n) - y(0) at the same geometry and electronic temperature, dn = sum dq (state_potential; for the quadratic lock V =
n v). The bands stay where the electrostatics puts them and the electrons fill them: with E_F[H(n)] of N0 + n electrons,
E_F - mu(n) is a check of the lock against H0 (not a shift to be applied by itself), also across a gap.

What to read from H(n): Fermi level and bands, not atomic charges. The Mulliken charges of an electrostatic shift alone miss
what differs between an atom's orbitals. The charges are the lock's own y(n).
"""
from __future__ import annotations


def electron_potential(frame, Y):
    """v (N,), eV per extra electron, of a LockFrame and its solved columns Y."""
    g = frame.rhs[1]                                   # slab.gate_potential()
    y1 = Y[1].reshape(-1).to(g.dtype)
    return (frame.slab.apply(y1[None])[0] + g)[:frame.n] + (g * y1).sum() + 2 * frame.e_g


def state_potential(frame, Y, Y0):
    """V (..., N), eV: the change of electron_potential's kind from the state with columns Y0 to that with Y ((..., 4, N):
    extra electrons and dipoles, lock.LockFrame.states(...)['Y']), in either mode. The whole change: with n = 1 in
    charged_hamiltonian."""
    g = frame.rhs[1]
    d = (Y - Y0).to(g.dtype)
    d = d.reshape(*d.shape[:-2], -1)
    n = d[..., :frame.n].sum(-1, keepdim=True)
    o = frame.slab.apply(d.reshape(-1, d.shape[-1])).reshape(d.shape)
    return (o + n * g)[..., :frame.n] + (d * g).sum(-1, keepdim=True) + 2 * frame.e_g * n


def response_blocks(v, S, i, j):
    """dH on bond blocks S (B, a, b) between the atoms i and j (B,), eV per extra electron."""
    return .5 * (v[i] + v[j]).to(S.real.dtype)[:, None, None] * S


def charged_hamiltonian(H0, S, v, n, atom, shift=0.):
    """H0 + n dH + shift S for matrices (..., M, M) at any k; atom (M,): the atom of every (spin) orbital. With
    v = state_potential (the whole change at some number of electrons): n = 1."""
    u = n * v[atom].to(S.real.dtype)
    return H0 + (.5 * (u[:, None] + u[None, :]) + shift) * S
