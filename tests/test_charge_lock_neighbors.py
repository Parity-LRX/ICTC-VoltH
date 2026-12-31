"""Neighbour lists of the charge lock.

The package's periodic radius graph (vesin cell list and the dense reference scan) against an
independent brute-force enumeration, on a triclinic cell with the cutoff longer than the lattice
vectors and atoms outside the reference cell. The network graph is periodic in the slab plane only.
A caller's longer, 3D-periodic list (pairs through the vacuum included) gives the same frame, to
rounding, as the package list.
"""
from __future__ import annotations

import importlib.util
import itertools
import math

import numpy as np
import pytest
import torch

from ictc_volth.charge_lock import boundary as bd
from ictc_volth.charge_lock.lock import ChargeLock, forces
from ictc_volth.charge_lock.slab_electrostatics import NEIGHBOR_BACKENDS, build_pairs

HAS_VESIN = importlib.util.find_spec("vesin_torch") is not None
BACKENDS = [pytest.param(b, marks=pytest.mark.skipif(b.startswith("vesin") and not HAS_VESIN,
                                                      reason="vesin-torch (optional 'pme' dependency) not installed"))
            for b in NEIGHBOR_BACKENDS]
F64 = torch.float64


def brute(x, cell, rc, periodic):
    """{(i, j, s0, s1, s2)}: |x_i - x_j - s @ cell| < rc, no i == j at s = 0 (numpy, explicit images)."""
    x, cell = np.asarray(x), np.asarray(cell)
    inv = np.linalg.inv(cell)
    u = x @ inv
    reach = [int(math.ceil(rc * np.linalg.norm(inv[:, d]) + np.ptp(u[:, d]))) + 1 if periodic[d] else 0
             for d in range(3)]
    out = set()
    for s in itertools.product(*(range(-r, r + 1) for r in reach)):
        R = x[:, None, :] - x[None, :, :] - np.asarray(s, float) @ cell
        d = np.linalg.norm(R, axis=-1)
        for i, j in zip(*np.nonzero(d < rc)):
            if i == j and not any(s):
                continue
            out.add((int(i), int(j), *s))
    return out


def as_set(i, j, sh):
    return {(int(a), int(b), *map(int, s)) for a, b, s in zip(i.tolist(), j.tolist(), sh.tolist())}


def triclinic(seed=0, n=12):
    g = torch.Generator().manual_seed(seed)
    cell = torch.tensor([[4.1, 0.3, 0.0], [-1.7, 3.9, 0.4], [0.6, -0.5, 4.6]], dtype=F64)
    x = (torch.rand(n, 3, generator=g, dtype=F64) * 1.6 - .3) @ cell      # some atoms outside the cell
    return x, cell


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("periodic", [(True, True, True), (True, True, False)])
def test_pairs_match_brute_force(backend, periodic):
    x, cell = triclinic()
    rc = 6.0                                                              # longer than every lattice vector
    i, j, sh = build_pairs(x, cell, rc, periodic=periodic, backend=backend)
    got = as_set(i, j, sh)
    assert len(got) == len(i), "duplicate pairs"
    assert got == brute(x.numpy(), cell.numpy(), rc, periodic)
    R = x[i] - x[j] - sh.to(F64) @ cell
    assert bool((R.norm(dim=1) < rc).all())
    if not periodic[2]:
        assert bool((sh[:, 2] == 0).all())


def slab(seed=3, n=14, a=8.5, c=14.0):
    """A film 2.8 A thick whose vacuum (about 11 A) lies between the network cutoff (6 A) and the
    electrostatics cutoff (12 A): a 3D list at the electrostatics cutoff holds pairs through the vacuum."""
    g = torch.Generator().manual_seed(seed)
    cell = torch.tensor([[a, 0, 0], [-.5 * a, .5 * math.sqrt(3) * a, 0], [0, 0, c]], dtype=F64)
    x = torch.zeros(n, 3, dtype=F64)
    k = tries = 0
    while k < n:
        tries += 1
        assert tries < 100_000, "cannot place the atoms"
        t = torch.rand(3, generator=g, dtype=F64)
        t[2] = .25 + .2 * t[2]
        p = t @ cell
        if k:
            fr = (x[:k] - p) @ torch.linalg.inv(cell)
            fr[:, :2] -= torch.round(fr[:, :2])
            if float((fr @ cell).norm(dim=1).min()) < 2.3:
                continue
        x[k] = p
        k += 1
    Z = torch.tensor([83, 52] * (n // 2))
    bnd = bd.Boundary(bd.DipoleLayer(.80 * c, .05 * c), (bd.Sheet(.80 * c),),
                      (bd.Barrier(((.76 * c, 0.), (.80 * c, 2.7), (.80 * c, 1.3), (.84 * c, 0.))),))
    return x, cell, Z, bnd


@pytest.mark.parametrize("backend", BACKENDS)
def test_caller_list_gives_the_same_frame(backend):
    x, cell, Z, bnd = slab()
    torch.manual_seed(7)
    model = ChargeLock(neighbor_backend=backend).double()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(.3 * torch.randn_like(p) * (p.abs().mean() + .1))
    # the caller's list: 3D periodic, electrostatics cutoff plus a 1 A skin
    rc = model.rcut_es + 1.0
    pairs = (*build_pairs(x, cell, rc, periodic=(True, True, True), backend="dense_all_pairs"), rc)
    assert bool((pairs[2][:, 2] != 0).any()), "the test needs pairs through the vacuum"
    out = []
    for p in (None, pairs):
        xg = x.clone().requires_grad_()
        fr = model.frame(xg, cell, Z, bnd, pairs=p)
        F, info = forces(fr, mu=-4.5)
        out.append((torch.stack([info["a"], info["m"], info["k"]]).detach(), F.detach(), len(fr.P["bi"])))
    (amk0, F0, nb0), (amk1, F1, nb1) = out
    assert nb0 == nb1, "network graphs differ"
    assert float((amk1 - amk0).abs().max()) <= 1e-10 * float(amk0.abs().max())
    assert float((F1 - F0).abs().max()) <= 1e-9 * float(F0.abs().max())


def test_caller_list_is_checked():
    """Half lists, duplicates, self pairs, non-integer shifts, a short or undeclared cutoff are refused by
    check_pairs; a reversed shift convention, missing self-images and a list shorter than declared by the
    comparison with the package list (verify_pairs)."""
    x, cell, Z, bnd = slab()
    model = ChargeLock(neighbor_backend="dense_all_pairs").double()
    rc = model.rcut_es + 1.0
    i, j, sh = build_pairs(x, cell, rc, periodic=(True, True, True), backend="dense_all_pairs")
    half = i < j
    dup = torch.cat([torch.arange(len(i)), torch.arange(20)])
    me = (torch.cat([i, i[:1]]), torch.cat([i, i[:1]]), torch.cat([sh, torch.zeros_like(sh[:1])]))
    short = build_pairs(x, cell, 6.5, periodic=(True, True, True), backend="dense_all_pairs")
    noself = i != j
    assert bool((~noself).any()), "the test needs periodic self-images"
    cases = [((i, j, sh), "must be"),
             ((i, j, sh, 6.5), "complete within"),
             ((i[half], j[half], sh[half], rc), "not a full list"),
             ((i[dup], j[dup], sh[dup], rc), "duplicates"),
             ((*me, rc), "itself"),
             ((i, j, sh.double() + .3, rc), "integer"),
             ((i, j, -sh, rc), "differ from the package"),
             ((*short, rc), "differ from the package"),
             ((i[noself], j[noself], sh[noself], rc), "differ from the package")]
    for pairs, msg in cases:
        with pytest.raises(ValueError, match=msg):
            model.frame(x, cell, Z, bnd, pairs=pairs)
    model.frame(x, cell, Z, bnd, pairs=(i, j, sh, rc))
