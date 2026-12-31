"""Electrostatic boundary of a gated slab, in physical units and independent of the DFT code.

Lengths in angstrom along the cell's c axis, which must be normal to the slab: a and b in the xy
plane, c = (0, 0, c_z). z positions are absolute and taken modulo c_z. Energies in eV.

Boundary(dipole, sheets, barriers)
  dipole    DipoleLayer(z_A, width_A): sawtooth dipole correction. Its ramp occupies
            [z_A, z_A + width_A] (mod c); elsewhere the correction potential is linear in z.
  sheets    Sheet(z_A, share, width_A): compensating charge of the extra electrons. A state with q
            extra electrons carries -q * share on each sheet (shares sum to 1). width_A = 0 is a
            delta sheet, > 0 a Gaussian sheet with that standard deviation.
  barriers  Barrier(points): external potential energy of an electron, piecewise linear in z
            through points ((z_A, V_eV), ...) and zero outside them; a repeated z is a step.
The first sheet is the gate. mu = E_F - V(z_gate), with V the plane-averaged electrostatic
potential energy of an electron without the barriers (gate_reference).

The boundary is a run input, never a fitted weight: it enters only the exact electrostatics.

from_abacus(INPUT, c_A) reproduces ABACUS 3.8.3 (source/module_elecstate/potentials/gatefield.cpp
and efield.cpp; physics identical in develop 86430f7, source/source_estate/module_pot/,
where only include paths, timers, const and a leak fix changed) for efield_dir = 2, efield_amp = 0 and gate_flag = dip_cor_flag = 1: a delta plate
at zgate (the code's plate potential is the analytic periodic potential of a delta sheet, sampled
on the grid; its energy uses the analytic ion-plate terms), the dipole ramp on
[efield_pos_max, efield_pos_max + efield_pos_dec], and the block with the code's ramps: with dipole
correction the block rises over efield_pos_dec from block_down and falls over efield_pos_dec to
block_up, the rising branch winning where the two overlap (for 0.76 / 0.88 / 0.08 that leaves a
step from block_height to block_height / 2 at 0.84; checked against the planar potential of a
DFT film, tests/test_charge_lock_electrostatics.py). efield_pos_max = efield_pos_dec = -1 (ABACUS autoset from the atoms'
widest vacuum gap) needs the atoms' fractional z (frac_z) of the first frame: ABACUS keeps the
autoset values for every later step of a run (they are static members of Efield). Refused, as not
equivalent: efield_pos_max + efield_pos_dec > 1 (Efield::saw_function does not wrap), autoset together
with block (the fixed gate potential is built before the autoset), efield_amp != 0.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

RY = 13.605693122994          # eV per rydberg


@dataclass(frozen=True)
class DipoleLayer:
    z_A: float
    width_A: float


@dataclass(frozen=True)
class Sheet:
    z_A: float
    share: float = 1.
    width_A: float = 0.


@dataclass(frozen=True)
class Barrier:
    points: tuple             # ((z_A, V_eV), ...), z nondecreasing, span < c

    def segments(self):
        """((z0, z1, v0, v1), ...) with z1 > z0; steps are the joins between segments."""
        p = self.points
        return tuple((a[0], b[0], a[1], b[1]) for a, b in zip(p[:-1], p[1:]) if b[0] > a[0])

    def support(self):
        return self.points[0][0], self.points[-1][0]

    def value(self, z, c_A):
        """Potential energy (eV) at z (array, angstrom, any period); the mean of both sides at a step (a grid
        point exactly on a step is ambiguous: ABACUS takes the rising branch there; compare DFT planes
        away from steps, as dft_labels.vacuum_mask does)."""
        z = np.asarray(z, float)
        lo, hi = self.support()
        t = lo + np.mod(z - lo, c_A)
        out = np.zeros_like(t)
        hits = np.zeros_like(t)
        for z0, z1, v0, v1 in self.segments():
            inside = (t >= z0) & (t <= z1)
            out += np.where(inside, v0 + (v1 - v0) * (t - z0) / (z1 - z0), 0.)
            hits += inside
        return np.where(hits > 0, out / np.maximum(hits, 1), 0.)


@dataclass(frozen=True)
class Boundary:
    dipole: DipoleLayer
    sheets: tuple = ()
    barriers: tuple = ()
    mu_ref: str = "gate"

    def __post_init__(self):
        assert self.dipole.width_A > 0
        assert self.sheets, "the extra electrons need a compensating sheet"
        assert abs(sum(s.share for s in self.sheets) - 1) < 1e-12, "sheet shares must sum to 1"
        assert all(s.width_A >= 0 for s in self.sheets)
        for b in self.barriers:
            z = [p[0] for p in b.points]
            assert len(z) >= 2 and all(u <= v for u, v in zip(z[:-1], z[1:]))
        assert self.mu_ref == "gate"

    # ---- serialisation -------------------------------------------------------------------
    def to_dict(self):
        return dict(units="angstrom, eV", dipole=asdict(self.dipole), sheets=[asdict(s) for s in self.sheets],
                    barriers=[[list(p) for p in b.points] for b in self.barriers], mu_ref=self.mu_ref)

    @classmethod
    def from_dict(cls, d):
        assert d.get("units", "angstrom, eV") == "angstrom, eV"
        return cls(DipoleLayer(**d["dipole"]), tuple(Sheet(**s) for s in d["sheets"]),
                   tuple(Barrier(tuple(tuple(map(float, p)) for p in b)) for b in d.get("barriers", ())),
                   d.get("mu_ref", "gate"))

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=1))

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))

    # ---- geometry ------------------------------------------------------------------------
    def validate(self, c_A):
        """Raise if the boundary does not fit a cell of length c_A."""
        if not 0 < self.dipole.width_A < c_A:
            raise ValueError("the dipole ramp must be shorter than the cell")
        for b in self.barriers:
            lo, hi = b.support()
            if not hi - lo < c_A:
                raise ValueError("a barrier must span less than the cell")
        lo, w = self.dipole.z_A, self.dipole.width_A
        for s in self.sheets:
            if s.width_A > 0:
                # a Gaussian sheet whose tail reaches the ramp takes part of the sawtooth moment there
                # (int rho saw, as the DFT code): the field beyond the dipole layer is then not zero
                t = (s.z_A - lo) % c_A
                d = 0. if t <= w else min(t - w, c_A - t)
                if d < 6.5 * s.width_A:
                    import warnings
                    warnings.warn(f"Gaussian sheet at {s.z_A} A (width {s.width_A}) is {d:.2f} A from the dipole "
                                  f"ramp: its tail there leaves a field beyond the dipole layer", stacklevel=2)

    def forbidden(self, c_A):
        """Intervals (lo, hi) in angstrom (hi may exceed c) that atoms must stay out of."""
        out = [(self.dipole.z_A, self.dipole.z_A + self.dipole.width_A)]
        out += [(s.z_A - 3 * s.width_A, s.z_A + 3 * s.width_A) for s in self.sheets]
        out += [b.support() for b in self.barriers]
        return out

    def clearance(self, z, c_A):
        """Distance (angstrom) from each z to the nearest forbidden interval, 0 inside one."""
        z = np.asarray(z, float)
        best = np.full(z.shape, np.inf)
        for lo, hi in self.forbidden(c_A):
            t = lo + np.mod(z - lo, c_A)                 # t in [lo, lo + c)
            d = np.where(t <= hi, 0., np.minimum(t - hi, lo + c_A - t))
            best = np.minimum(best, d)
        return best

    def check(self, x_A, cell_A, margin_A=0.):
        """Raise if c is not normal to the slab or an atom sits within margin_A of a forbidden zone."""
        cell = np.asarray(cell_A, float)
        cz = cell[2, 2]
        assert cz > 0
        self.validate(cz)
        if max(abs(cell[2, 0]), abs(cell[2, 1]), abs(cell[0, 2]), abs(cell[1, 2])) > 1e-8 * cz:
            raise ValueError("the c axis must be normal to the slab plane (c = (0, 0, c_z), a, b in xy)")
        d = self.clearance(np.asarray(x_A, float)[:, 2], cz)
        bad = np.flatnonzero(d <= margin_A)
        if len(bad):
            raise ValueError(f"atoms {bad.tolist()[:10]} are within {margin_A} A of the dipole layer, a sheet or "
                             f"a barrier (min clearance {d.min():.3f} A)")
        return d


def saw(u, z0, w):
    """Sawtooth of the dipole correction in fractional units: ramp on [z0, z0 + w], slope 1 elsewhere,
    zero mean. Works on numpy arrays and torch tensors."""
    t = (u - z0) % 1
    t = t - (t >= 1) * 1.                            # % can round a value just below a kink up to 1
    lin = t - (1 + w) / 2
    ramp = (1 - w) * (.5 - t / w)
    if hasattr(t, "where"):
        return ramp.where(t < w, lin)
    return np.where(t < w, ramp, lin)


def saw_smooth(u, z0, w, s):
    """Gaussian average of saw over a normalised Gaussian of fractional width s > 0 centred at u, and
    its derivative in u (torch tensors; s broadcasts). saw is continuous and piecewise linear with
    kinks at z0 (slope change -1/w) and z0 + w (+1/w), so the average is saw(u) plus, per kink,
    s * slope change * (a Phi(a) + phi(a) - max(a, 0)) at a = (u - kink) / s (nearest image), and the
    derivative is the local slope plus slope change * (Phi(a) - H(a)). This is the sawtooth moment
    ABACUS takes of the electron density (Efield::cal_elec_dipole) for a Gaussian charge. Kink images
    within one period either side are included: exact for s up to ~0.15."""
    import torch
    if float(torch.as_tensor(s).max()) > .15 + 1e-12:
        raise ValueError("saw_smooth: Gaussian width above 0.15 of the cell (kink images beyond one period)")
    t = (u - z0) % 1
    t = torch.where(t >= 1, t - 1, t)                # % can round a value just below a kink up to 1
    S = saw(u, z0, w)
    D = torch.where(t < w, torch.full_like(t, -(1 - w) / w), torch.ones_like(t))
    # Kink offsets from the same t that picks the local slope, so that a point exactly on a kink is
    # counted on the same side by both (nearest image, then its neighbours: exact to s ~ 0.15).
    for off, jump in ((0., -1 / w), (w, 1 / w)):
        v = t - off
        v = v - torch.floor(v + .5)
        for m in (-1., 0., 1.):
            a = (v + m) / s
            Phi = .5 * (1 + torch.erf(a / math.sqrt(2)))
            phi = torch.exp(-.5 * a * a) / math.sqrt(2 * math.pi)
            S = S + s * jump * (a * Phi + phi - a.clamp_min(0))
            D = D + jump * (Phi - (a >= 0).to(a.dtype))
    return S, D


# ---- ABACUS ---------------------------------------------------------------------------------
ABACUS_DEFAULTS = dict(efield_flag="0", dip_cor_flag="0", efield_dir="2", efield_amp="0", efield_pos_max="-1",
                       efield_pos_dec="-1", gate_flag="0", zgate="0.5", block="0", block_down="0.45",
                       block_up="0.55", block_height="0.1")


def _bool(v):
    t = str(v).strip().lower().strip(".")
    if t in ("1", "t", "true", "y", "yes", "on"):
        return True
    if t in ("0", "f", "false", "n", "no", "off"):
        return False
    raise ValueError(f"not a boolean: {v!r}")


def read_values(path):
    """An ABACUS INPUT as {key in lower case: list of its values}; comments start at # or at a word with !."""
    out = {}
    for line in Path(path).read_text().splitlines():
        line = line.split("#")[0].strip()
        if not line or line.startswith("INPUT_PARAMETERS"):
            continue
        words = line.split()
        k, *v = words[:next((n for n, w in enumerate(words) if w.startswith("!")), None)] or [""]
        if k:
            out[k.lower()] = v
    return out


def read_input(path):
    """The same with the first value alone."""
    return {k: v[0] if v else "" for k, v in read_values(path).items()}


def _abacus_block(down, up, height, dec):
    """ABACUS 3.8.3 block with dipole correction (fractional z): points of the piecewise-linear profile."""
    def branch(u):
        return 0 if u <= down + dec else (1 if u >= up - dec else 2)

    def f(u, b):
        return ((u - down) / dec * height, (up - u) / dec * height, height)[b]
    cuts = sorted({down, up} | {t for t in (down + dec, up - dec) if down < t < up})
    pts = [(down, 0.)]
    for a, b in zip(cuts[:-1], cuts[1:]):
        k = branch(.5 * (a + b))
        pts += [(a, f(a, k)), (b, f(b, k))]
    pts.append((up, 0.))
    out = [pts[0]]
    for p in pts[1:]:                         # drop exact duplicates, keep steps
        if p != out[-1]:
            out.append(p)
    return out


def _abacus_autoset(frac_z):
    """Efield::autoset: dipole layer in the widest vacuum gap of the atoms (fractional units)."""
    pos = sorted(float(t) % 1 for t in frac_z)
    vac, center = 0., 0.
    for a, b in zip(pos[:-1], pos[1:]):
        if b - a > vac:
            vac, center = b - a, .5 * (a + b)
    if pos[0] + 1 - pos[-1] > vac:
        vac, center = pos[0] + 1 - pos[-1], .5 * (pos[0] + pos[-1] + 1)
    return (center - vac / 20) % 1, vac / 10


def from_abacus(inp, c_A, frac_z=None):
    """Boundary of an ABACUS run from its INPUT (path or dict) and the cell length c (angstrom)."""
    d = dict(ABACUS_DEFAULTS, **{k.lower(): str(v) for k, v in (read_input(inp) if not isinstance(inp, dict) else inp).items()})
    for k in ("efield_flag", "dip_cor_flag", "gate_flag"):
        if not _bool(d[k]):
            raise NotImplementedError(f"ABACUS {k} = {d[k]} (supported: true)")
    if int(d["efield_dir"]) != 2:
        raise NotImplementedError("efield_dir must be 2 (c normal to the slab)")
    if float(d.get("efield_amp", 0)) != 0:
        raise NotImplementedError("efield_amp != 0 (an applied field) is not supported")
    if _bool(d.get("imp_sol", "0")):
        raise NotImplementedError("imp_sol (an implicit solvent): the electrostatics here has no dielectric")
    zg = float(d["zgate"])
    if not 0 <= zg <= 1:
        raise ValueError(f"zgate {zg} outside [0, 1] (ABACUS asserts it)")
    pmax, pdec = float(d["efield_pos_max"]), float(d["efield_pos_dec"])
    block = _bool(d["block"])
    if pmax == -1 or pdec == -1:
        if block:
            # PotGate is a fixed potential, built at the start of every ionic step before Efield::add_efield
            # autosets the ramp, so the block would have no ramps in the first step and the previous
            # step's ramps afterwards (potential_new.cpp, gatefield.h).
            raise NotImplementedError("autoset efield_pos_max / efield_pos_dec together with block")
        if frac_z is None:
            raise ValueError("ABACUS autosets efield_pos_max / efield_pos_dec from the atoms: pass frac_z")
        pmax, pdec = _abacus_autoset(frac_z)
    if pmax + pdec > 1:
        # Efield::saw_function does not wrap: the ramp would be cut at the cell top.
        raise NotImplementedError("efield_pos_max + efield_pos_dec > 1 (ramp across the cell top)")
    barriers = ()
    if block:
        down, up, h = float(d["block_down"]), float(d["block_up"]), float(d["block_height"]) * RY
        assert 0 <= down < up <= 1
        pts = _abacus_block(down, up, h, pdec)
        barriers = (Barrier(tuple((u * c_A, v) for u, v in pts)),)
    return Boundary(DipoleLayer(pmax * c_A, pdec * c_A), (Sheet(zg * c_A, 1., 0.),), barriers)


def gate_reference(plane_eV, c_A, boundary):
    """V(z_gate) from a plane-averaged potential energy on nz planes z_p = p c / nz (eV), extrapolated
    linearly to the gate from the two planes on each side (the gate kink) and averaged, minus the
    barriers there."""
    p = np.asarray(plane_eV, float)
    nz = len(p)
    zg = boundary.sheets[0].z_A
    g = (zg / c_A % 1) * nz
    i0 = math.ceil(g) - 1
    i1 = math.floor(g) + 1
    left = p[i0 % nz] + (g - i0) * (p[i0 % nz] - p[(i0 - 1) % nz])
    right = p[i1 % nz] - (i1 - g) * (p[(i1 + 1) % nz] - p[i1 % nz])
    bar = sum(float(b.value(zg, c_A)) for b in boundary.barriers)
    return .5 * (left + right) - bar
