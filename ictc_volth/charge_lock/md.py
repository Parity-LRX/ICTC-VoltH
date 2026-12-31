"""Ionic dynamics with the charge lock and the short-range energy, at a fixed or programmed electrode potential.

Potential energy of the ions (Potential):
  fixed mu (potentiostatic)   U(x; mu) = E_sr(x) + Omega(x; mu),  Omega = a - (mu - m)^2 / (2k),  n = (mu - m) / k
  fixed n  (galvanostatic)    U(x; n)  = E_sr(x) + E*(x; n),      E* = a + m n + k n^2 / 2,        mu = m + k n
a: the neutral film's part, that which was taken off the short-range head's training labels (short_training, --smooth; recorded
in the head's checkpoint). It is the electrostatic energy of the lock's neutral charges and dipoles, each a Gaussian of
standard deviation smooth_A, less every atom's energy with itself (LockFrame.long_range); or, for a head without that
entry and without a head, the lock's own neutral energy. It does not depend on n: mu, n, k and the work of the source
are the lock's either way.
E_sr: the short-range head, and with it the dispersion that its training labels were freed of (dispersion.py; --dispersion):
an analytic term, its forces in closed form, on a pair list of its own.
mu is the electronic chemical potential relative to the boundary's gate reference (eV; the labels'
E_F - V_g), n the extra electrons in the cell. The electrons follow the ions adiabatically (Born-Oppenheimer:
n and the charge distribution are the stationary solution at every step). Forces are -grad U in one
backward pass through U (the lock's columns are stationary, only the long-range a takes a linear solve of its own; E_sr by
autograd), so they are conservative up to the solves' tolerance.

Networks: any charge lock (lock.load_lock) and a short-range head trained against it (short_range.load_short), both
given by path. The standard pair is a lock that reads no H0 (kind 'mpnn') and a head of kind 'mace' on the features
of an H0 trunk; a lock that reads H0 (kind 'h0gnn') is an option, and shares one evaluation of the trunk with a head
on the same trunk (SharedTrunk).

Programmed potential mu(t) or charge n(t) (Schedule): a changing voltage, a cyclic sweep, a constant current.
Energy balance: d(K + U)/dt = -n dmu/dt at fixed mu and +mu dn/dt at fixed n (the work of the source), so
  H = K + U + int n dmu   (fixed mu)      H = K + U - int mu dn   (fixed n)
is conserved up to the integrator and the solver; the integrals use the trapezoid rule, exact at a jump of
mu (Omega is quadratic in mu at fixed x). A jump (a repeated time of a linear schedule) at a step time splits
the kick there: the step before it ends on the value before the jump (Schedule.left), then the state after
the jump is evaluated at the same positions and velocities (one more solve; its work at fixed x booked) and
the next step starts from it, so the impulse across the jump stays second order. A jump between step times
acts as a ramp over that step. Step times, t0 included, within max(1e-9 dt, 16 ulp(t)) of a breakpoint are put
on it (t0 + i dt is rounded: 6 x 0.2 = 1.2000000000000002, 3 x 0.3 = 0.8999999999999999). A run starts after
a jump at t0 (at the value from t0 on). With the Langevin thermostat H also counts the heat given to the
bath (the kinetic energy removed by the friction-and-noise steps), and the same check applies.

Finite charging rate (circuit): the cell is connected through a resistance R to a source at mu_s(t) (Schedule);
n is a dynamical variable,
  dn/dt = (mu_s(t) - mu_c) / R,   mu_c = m + k n  (the cell's chemical potential at its present charge)
an RC circuit with the cell's capacitance 1 / k: at fixed ions n relaxes to (mu_s - m) / k with tau = R / k.
The ions move on U = E_sr + E*(x; n). Per step, after the ions' drift, n is advanced with the exact solution
of that linear equation for n_eq = (mu_s - m) / k linear in time over the step and the rate at its mean
(exponential integrator: stable for any tau / dt; R = 0 is the fixed-mu dynamics, R = inf the fixed-n one),
then the forces at the new n close the step. Energy balance d(K + U)/dt = mu_c dn/dt = mu_s dn/dt - R (dn/dt)^2:
  H = K + U - int mu_s dn + int R (dn/dt)^2 dt        (the source's work and the Joule heat)
conserved up to the integrator. Per step the Joule heat is the exact R int (dn/dt)^2 of that solution (>= 0
step by step, whatever tau / dt) and the work is -(mu_c0 + mu_c1) dn / 2 minus it (U is quadratic in n at
fixed x, so this keeps H exact in n; for constant m, k it is the exact -int mu_s dn). A jump of mu_s at a step
time is split as above; n is continuous through it for R > 0 and jumps to the new equilibrium for R = 0
(Joule heat k dn^2 / 2, work -mu_s dn), also at t0: a run with R = 0 starts with the charge in equilibrium
with mu_s(t0). Accuracy at a jump with R > 0: second order in dt for dt << tau; for tau <~ dt the forces
follow the charge's fast relaxation only at the step ends (first order in dt over the steps after the jump).
R is per cell, in eV fs / e^2 (OHM per ohm): for an electrode of area-specific resistance r (ohm m^2) a cell
of area A has R = r / A, and tau = r c with c the areal capacitance. Each step takes three gradients (of
E_sr + a, m and k) instead of one, so that the forces follow n. The circuit has no Johnson-Nyquist noise, by
design: the periodic cell is a patch of a macroscopic electrode, whose total charge's thermal fluctuation per
cell vanishes as 1 / sqrt(cells); as in the fixed-mu dynamics the charge follows the ions without thermal noise of its
own, and with a thermostat on the ions the resistor drains the charge's ion-driven fluctuations (a small
steady Joule rate besides that of the source's changes).

Filling (a lock that fills bands, lock.ChargeLock(filling=...); all above but this is the quadratic lock's): E*(n) is no
parabola, E*(x; n) = a(x) + E_l(x; n) - E_l(x; 0) with E_l the lock's own energy, and mu_c = dE*/dn jumps at a gap. Every
step solves the state itself (filling.FillFrame.solve) at the given mu or n and takes the forces from one backward pass through E_sr + E* (- mu n at fixed mu).
  Electronic temperature: the labels', or --smearing T. The short-range head is the DFT minus the lock at the labels'
T0, so U = E_sr + a(T0) + [E_l(n; T) - E_l(0; T)] (- mu n), a(T0) of the neutral state at T0: T acts on the extra charge only.
  States solved per evaluation: that at n; with the long-range a the neutral one at T (at fixed n = 0 it is the first), and
if T != T0 that at T0. With the lock's own a = E_l(0; T0) the neutral ones only if T != T0.
  Circuit, 0 < R < inf: with f = mu_s - mu_c at the step's start (0) and end (1)
    n1 = n0 + dt [(1 - w) f0 + w f1] / R,   w = 1 / (1 - e^-z) - 1 / z,   z = dt / (R C),
one solve of the cell behind a resistance R / (w dt) (mu_c1 is that of the new positions at n1). C = dn/dmu of the
step's start, or the end's where that gives a clearly larger w (solved once more). For a constant C the step is the exact
exponential one, as the quadratic lock's; in a gap C ~ 0 and w = 1, backward Euler. A step through a whole gap has a large
C at both ends and can end past the source: it is taken
again with w = 1, which ends on the start's side. The current may also change sign rightly, where the source turns or the
ions move the level: only then f1 is within what the drive lost by itself. With F1 = mu_s1 - mu_c(n0) at the new positions
(one more solve, only where f changed sign), the step is past the source if F1 has the sign of f0 and
|f1| > max(0, |f0| - |F1|), which no exact solution reaches while the drive at fixed charge, mu_s(t) - mu_c(n0; x(t)), is
monotone over the step. A relaxation with R C <~ dt is not resolved.
  Energy balance: as above, but a jump at fixed x (of mu, of n, of mu_s with R = 0; also where a run continues)
books the exact energies: work -= Omega or E* after - before; R = 0: Joule heat mu_s dn - dE*, work -mu_s dn. So does a
change of --smearing where a run continues. The Joule heat of a step is that of its exponential, R dn^2 / dt +
dt V(z) (f1 - f0)^2 / R (end_spread; exact for a constant C); of a step taken again, or whose level moved by more than T,
so that C is no constant, that of the drive less the energy the cell took, E*(n1) - E*(n0) at the new positions (step_heat;
exact for a drive that stands still, else to the drive's change times the error of the step's mean charge, which counts
where the source changes by about the gap within one step; at most one more solve). H does not depend on it, the work holds
its opposite. Within a moving step mu dn and n dmu keep the trapezoid rule: a step across a gap edge misses at most about
gap |dn| / 2 of H and of the work, once per crossing (the drift otherwise falls as dt^2).
  Trace: a, m, k are null; newton (steps of the solver) and, for a circuit with 0 < R < inf, C and the step's w, C_step (the
C of that w) and w_from ("start", "end": whose C it is; "again": past the source, w = 1) are added, iterations counts the
solver's operator applications. --rc-time sets R = rc_time / C at the start and is refused in a gap.
  Solver tolerance --fill-tol, 1e-6 eV^(1/2): largest residual in the metric of the energy, levels to 10 times as many eV.
One step of the solver from the extrapolated start is usually enough. The long-range a adds a linear solve, to --fill-tol
relative to its right-hand side and from zero. A float32 solve that
fails, or ends above 1e-5 eV^(1/2) or a level error of 1e-4 eV (FILL_RESIDUAL, FILL_LEVEL), is repeated without its start, then
in float64, and the run goes on in float64.

Continuing a run: state.npz, written when a run ends (finished, stopped or failed), holds the last completed step: x,
v, the cell, Z, t, n, mu, the mode, smooth_A, the energy integrals and H0 (the first segment's H at the start, which the drift
is measured from), of a lock that fills bands the smearing, for a circuit R, with the Langevin thermostat its
generator's state. The command line continues from it with --init state.npz: positions, velocities, time, integrals,
H0 and noise are the state's, in a circuit also the charge and R (at fixed mu or n the schedule sets the charge). All
else is given again: checkpoints, boundary, level, --dispersion, --smearing, schedule (in the same absolute time), dt, thermostat,
fix_com, accuracy. Steps count from 0 again, in a new output directory whose first record repeats the state's step;
the first solves start cold, in --es-dtype also after a segment that went on in float64. A schedule (or for the
circuit an n0) that differs at the continuation time from the state's mu or n is a jump at fixed x there, its work
booked, so H stays continuous; another mode, dispersion or smooth_A (of another head) starts the integrals and H anew.

Integrators: velocity Verlet (NVE) and Langevin BAOAB (friction gamma in 1/fs). fix_com removes the
mass-weighted mean force and, after each thermostat step, the centre-of-mass velocity: a constraint that does
no work. Without it a charged slab is pulled by the gate's countercharge (net force on the cell n^2 e^2 /
(2 eps0 A), in the lock as in the DFT): a drift that grows as t^2.

Accuracy of the electrostatics: by default the command line runs it to 1e-6 (--es-tol) with the solver's operator in
float32 (--es-dtype) and goes on in float64 by itself where float32 fails (below); Potential's own defaults are the
lock's 1e-10 and float64. A numerical setting, not a cutoff of the interaction: the Ewald split's cutoff only divides
the sum between real and reciprocal space, and is the lock's (lock.ChargeLock.es_split), so every element's width fits.
Geometry, energies and the sums over all atoms stay in float64. A float32 column solve goes down to its
rounding, ~3e-6 of the right-hand side (FLOAT32_EPS): the forces hold the columns fixed, so a residual along
their motion, which a solve started from the extrapolated last ones leaves, adds up to a drift of the energy.
A solve in float32 that fails or ends above FLOAT32_RESIDUAL is
repeated in float64, and the run goes on in float64 (Potential.note).

Neighbour list: one per step within max(the split's cutoff, rc of both networks and of their H0 trunks), 3D periodic,
given to the lock and to the short-range model (compared with the package's lists at the first step). Warm starts,
on by default: each solve (but the filling mode's linear one for a) starts from the solutions of the last three positions
extrapolated (same accuracy, fewer iterations). Its tolerance (--cg-tol), relative to the right-hand side: 1e-6.
"""
from __future__ import annotations

import argparse
import bisect
import contextlib
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from . import boundary as bd
from . import dispersion
from . import h0_reference
from .dispersion import Dispersion
from .filling import FillingError
from .lock import LockFrame, PcgError, load_lock
from .short_range import load_short
from .slab_electrostatics import build_pairs
from .theory import level_index, names_of, split

CONV = 0.0096485332156653            # (eV / A) / amu in A / fs^2
KB = 8.617333262145e-5               # eV / K
OHM = 1.602176634e-4                 # eV fs / e^2 per ohm (e^2 x 1 ohm = 1.602e-19 V C s, per eV and fs)
GUARDS = dict(max_T_K=None, max_F_eVA=None, max_abs_n_e=None, max_residual=None, min_distance_A=None)   # None: off
ES_TOL, ES_DTYPE = 1e-6, "float32"   # the command line's electrostatics (module docstring, Accuracy)
FLOAT32_EPS = 16                                      # a float32 solve stops at this many eps (lock.pcg)
FLOAT32_RESIDUAL = 1e-4                               # accepted of a float32 solve (true residual, usually ~3e-6)
FILL_TOL = 1e-6                                       # filling mode: the solver's tolerance, eV^(1/2)
FILL_RESIDUAL, FILL_LEVEL = 1e-5, 1e-4                # ... accepted of a float32 solve: residual, error of a level (eV)
GAP_OPEN = 1e-4                                       # ... --rc-time: a gap where less of the bands' states is at the level


def snap_tolerance(t, dt):
    """How far (fs) a step time t0 + i dt may be from a schedule's breakpoint and be put on it: rounding of
    t0 + i dt (a few ulp of t; 1e7 x 0.1 + 0.1 is 1000000.1000000001) or a 1e-9 dt, the larger."""
    return max(1e-9 * dt, 16 * math.ulp(abs(t)))


def masses_of(Z):
    """Standard atomic weights (amu) of the atomic numbers Z (ase, the 'md' extra)."""
    from ase.data import atomic_masses
    return np.asarray(atomic_masses)[np.asarray(Z, dtype=int)]


class Schedule:
    """A value in time (fs): 'V' or 'const:V'; 'linear:t0=V0,t1=V1,...' piecewise linear, constant outside the
    points, a repeated time a jump (the later value from that time on); 'triangle:V0,V1,period' V0 -> V1 -> V0
    repeated (a cyclic sweep); 'sine:mid,amplitude,period'."""

    def __init__(self, spec):
        self.spec = spec = str(spec).strip()
        kind, _, rest = spec.partition(":")
        if not rest:
            kind, rest = "const", spec
        self.kind = kind
        if kind == "const":
            self.v = float(rest)
        elif kind == "linear":
            pts = [tuple(float(u) for u in p.split("=")) for p in rest.split(",")]
            if not pts or any(len(p) != 2 for p in pts):
                raise ValueError(f"linear schedule: t=V pairs, got {spec!r}")
            if any(b[0] < a[0] for a, b in zip(pts, pts[1:])):
                raise ValueError(f"linear schedule: times must not decrease, got {spec!r}")
            self.t, self.v = [p[0] for p in pts], [p[1] for p in pts]
        elif kind in ("triangle", "sine"):
            self.a, self.b, self.period = (float(u) for u in rest.split(","))
            if not self.period > 0:
                raise ValueError("period must be positive")
        else:
            raise ValueError(f"unknown schedule {spec!r}")

    def __call__(self, t):
        if self.kind == "const":
            return self.v
        if self.kind == "linear":
            k = bisect.bisect_right(self.t, t) - 1
            if k < 0:
                return self.v[0]
            if k == len(self.t) - 1:
                return self.v[-1]
            f = (t - self.t[k]) / (self.t[k + 1] - self.t[k])      # t[k] <= t < t[k + 1], so t[k + 1] > t[k]
            return self.v[k] + f * (self.v[k + 1] - self.v[k])
        if self.kind == "triangle":
            f = (t / self.period) % 1.
            return self.a + (self.b - self.a) * (2 * f if f < .5 else 2 - 2 * f)
        return self.a + self.b * math.sin(2 * math.pi * t / self.period)

    def jump(self, t):
        """Whether a linear schedule jumps at t (a repeated time with different values)."""
        if self.kind != "linear":
            return False
        lo, hi = bisect.bisect_left(self.t, t), bisect.bisect_right(self.t, t)
        return hi - lo >= 2 and self.v[lo] != self.v[hi - 1]

    def snap(self, t, tol):
        """t moved onto a breakpoint of a linear schedule within tol (a step time t0 + i dt that rounding put
        an ulp off a jump), else t."""
        if self.kind == "linear":
            k = bisect.bisect_left(self.t, t)
            for j in (k - 1, k):
                if 0 <= j < len(self.t) and abs(self.t[j] - t) <= tol:
                    return self.t[j]
        return t

    def left(self, t):
        """The limit from below at t: at a jump of a linear schedule the value before it (else the value at t)."""
        if self.kind != "linear":
            return self(t)
        k = bisect.bisect_left(self.t, t) - 1          # the last point before t
        if k < 0:
            return self.v[0]
        if k == len(self.t) - 1:
            return self.v[-1]
        if t == self.t[k + 1]:
            return self.v[k + 1]                                # exactly, also at a kink
        f = (t - self.t[k]) / (self.t[k + 1] - self.t[k])      # t[k] < t < t[k + 1]
        return self.v[k] + f * (self.v[k + 1] - self.v[k])


class SharedTrunk:
    """One H0 trunk (h0_trunk.H0Trunk) for two networks that read it, in the scope `with shared.under(nets)`: a
    second evaluation at the same position tensor (the object itself), cell and elements returns the first one's
    carriers, with their graph, so that one backward pass goes through the trunk once. Outside the scope the
    networks hold their own trunks. Everything else: the trunk's."""

    def __init__(self, trunk):
        self.trunk, self.evaluations, self._last = trunk, 0, None

    def __getattr__(self, name):
        if name == "trunk":                           # (not set yet: no recursion)
            raise AttributeError(name)
        return getattr(self.trunk, name)

    @contextlib.contextmanager
    def under(self, *nets):
        own = [net._trunk for net in nets]
        for net in nets:
            net._trunk = self
        try:
            yield self
        finally:
            for net, trunk in zip(nets, own):
                net._trunk = trunk
            self._last = None

    @staticmethod
    def same(a, b):
        """The same function: spec, decoder code, state and non-persistent bases (exactly), device."""
        if a.spec != b.spec or a.code_sha256 != b.code_sha256 or a.device != b.device:
            return False
        A, B = (dict(t.decoder.named_buffers(remove_duplicate=False), **t.decoder.state_dict()) for t in (a, b))
        return A.keys() == B.keys() and all(torch.equal(v, B[k]) for k, v in A.items())

    def carriers(self, x, cell, Z, backend, pairs=None, verify_pairs=True, lmax=None):
        last = self._last
        if last is None or last[0] is not x or not torch.equal(last[1], cell) or not torch.equal(last[2], Z):
            node, blocks = self.trunk.carriers(x, cell, Z, backend, pairs, verify_pairs)
            self.evaluations += 1
            self._last = last = (x, cell, Z, node, blocks)
        return last[3], [b for b, (l, _, _) in zip(last[4], self.layout) if lmax is None or l <= lmax]

    def features(self, *args, **kw):
        return type(self.trunk).features(self, *args, **kw)       # (of these carriers)


def reads_h0(net):
    return net is not None and getattr(net, "config", {}).get("h0") is not None


class Potential:
    """U(x) and its forces for fixed cell, elements, boundary and level; short=None: the lock alone. Switches
    the H0 trunks of the two networks to their O3-HP runtime for first derivatives (CUDA FP32; the same numbers
    to rounding); H0Trunk.enable_hp sets another mode. Two networks on the same trunk share one evaluation per
    configuration (SharedTrunk; share_trunk=False: each its own). tol: of the column solves (default 1e-6), or of the
    filling mode's solver (FILL_TOL); es_tol, es_dtype: of the electrostatics (module docstring, Accuracy; default:
    the lock's, float64); warm: warm starts. smear: filling mode, the electronic temperature (eV) if not the labels'.
    disp: settings of a dispersion term (dispersion.settings), added to E_sr and so in 'short' of every result; None: no such
    term; by default what the head's labels were freed of at this level (load_short, dispersion.recorded). smooth_A: the head's
    (an attribute, from load_short), the width of the lock's neutral long-range energy; None: the lock's own neutral energy (module docstring, a)."""

    def __init__(self, lock, short, cell, Z, boundary, level=0, tol=None, es_dtype=torch.float64, warm=True,
                 share_trunk=True, es_tol=None, smear=None, disp="recorded"):
        self.lock, self.short, self.bd, self.level = lock, short, boundary, int(level)
        dev = lock.emb.weight.device
        self.cell = torch.as_tensor(cell, dtype=torch.float64, device=dev)
        self.Z = torch.as_tensor(Z, device=dev).long()
        if disp == "recorded":
            disp = dispersion.recorded(getattr(short, "dispersion", None), self.level)
        self.disp = None if disp is None else Dispersion(disp, self.cell, self.Z)
        self.smooth_A = getattr(short, "smooth_A", None)
        self.fills = lock.filling is not None         # filling mode: E*(n) is no parabola
        if smear is not None and not self.fills:
            raise ValueError("a smearing of its own (--smearing): of a lock that fills bands")
        self.label_smear = lock.filling["smear"][self.level] if self.fills else None
        self.smear = self.label_smear if smear is None else float(smear)
        tol = (FILL_TOL if self.fills else 1e-6) if tol is None else tol
        self.tol, self.es_dtype, self.es_tol = tol, es_dtype, es_tol
        self.residual_limit = FLOAT32_RESIDUAL        # of a float32 solve; run: not above its guard, if any
        if self.fills:
            self.residual_limit, self.level_limit = max(FILL_RESIDUAL, tol), max(FILL_LEVEL, 10 * tol)
        self.note = None                              # why the solver went from float32 to float64, if it did
        self.warm = {} if warm else None
        nets = {name: net for name, net in (("lock", lock), ("short", short)) if reads_h0(net)}
        self.R = max(lock.reach, lock.es_split(es_tol)[0], short.rc if short is not None else 0.,    # one list for all
                     *(net.trunk.rc for net in nets.values()))
        self.verified = False
        self.past = []                                # positions and the lock's solutions at the last three
        # the common trunk, where both networks read the same one
        self.shared = (SharedTrunk(lock.trunk) if share_trunk and len(nets) == 2
                       and SharedTrunk.same(lock.trunk, short.trunk) else None)
        # H0 trunks: is the O3-HP runtime on? (recorded in config.json, with h0_shared)
        self.trunks = {name: lock.trunk if self.shared is not None else net.trunk for name, net in nets.items()}
        self.other_code = any((getattr(net, "h0_check", None) or {}).get("same_code") is False for net in nets.values())
        self.h0_hp = {name: t.enable_hp(not self.other_code, first_order=True) for name, t in self.trunks.items()}

    def compare_fast(self, x):
        """H0 code that is not the training's: switch its fast kernels on if they give the plain path's results at x, of
        the run's own size (h0_reference.fast_kernels). run calls it once, at the start; before, they are off."""
        x = torch.as_tensor(x, dtype=torch.float64, device=self.cell.device)
        on = {id(t): h0_reference.fast_kernels(t, x, self.cell, self.Z, self.lock.neighbor_backend)
              for t in {id(t): t for t in self.trunks.values()}.values()}
        self.h0_hp = {name: on[id(t)] for name, t in self.trunks.items()}

    def _columns(self, x, pairs, verify):
        """The lock's a, m, k at x (a: module docstring), the residual of its columns and the solver's iterations; from float32
        to float64 for good where a float32 solve does not converge or the residual is above residual_limit."""
        def amk(fr, Y, res):
            a, m, k = fr.amk(Y)
            return a if self.smooth_A is None else fr.long_range(self.smooth_A, Y), m, k, res, fr.iterations
        if self.es_dtype == torch.float32:
            start = None if self.warm is None else dict(self.warm)
            try:
                fr = self._frame(x, pairs, verify)
                Y = fr.solve(False)
                res = fr.residual(Y)
                if res <= self.residual_limit:
                    return amk(fr, Y, res)
                why = f"residual {res:.1e}"
            except PcgError as err:
                why = str(err)
            self.es_dtype, self.note = torch.float64, f"solver from float32 to float64: {why}"
            print(self.note, flush=True)
            if start is not None:
                self.warm.clear()
                self.warm.update(start)
        fr = self._frame(x, pairs, verify)
        Y = fr.solve(False)
        return amk(fr, Y, fr.residual(Y))

    def _frame(self, x, pairs, verify):
        eps = dict(eps=FLOAT32_EPS) if self.es_dtype == torch.float32 else {}      # (float64: the lock's default)
        if self.fills:
            eps = dict(smear=self.smear)              # (its solver takes tol and the starts at the solve)
        return self.lock.frame(x, self.cell, self.Z, self.bd, tol=self.tol, level=self.level, pairs=pairs,
                               verify_pairs=verify, es_dtype=self.es_dtype, warm=self.warm, es_tol=self.es_tol, **eps)

    def _short(self, x, pairs, verify):
        """E_sr, with the dispersion."""
        e = (self.short.energy(x, self.cell, self.Z, self.level, pairs=pairs, verify_pairs=verify)
             if self.short is not None else x.new_zeros(()))
        return e if self.disp is None else e + self.disp.term(x)

    def _solve(self, x):
        """The frame at x: positions (float64, requiring grad), a, m, k, E_sr (with graphs) and diagnostics."""
        x = x.detach().to(device=self.cell.device, dtype=torch.float64).requires_grad_()
        i, j, sh = build_pairs(x.detach(), self.cell, self.R, periodic=(True, True, True),
                               backend=self.lock.neighbor_backend)
        pairs = (i, j, sh, self.R)
        verify = not self.verified
        if self.past and torch.equal(self.past[-1][0], x.detach()):
            self.past.pop()                           # the same positions again (a jump of mu or n): one entry
        elif len(self.past) == 3:                     # quadratic in the step from the last three solutions
            y0, y1, y2 = (y for _, y in self.past)
            self.warm.update({k: 3 * (y2[k] - y1[k]) + y0[k] for k in y2 if k in y1 and k in y0})
        with self.shared.under(self.lock, self.short) if self.shared is not None else contextlib.nullcontext():
            a, m, k, res, iterations = self._columns(x, pairs, verify)
            if self.warm is not None and "forward" in self.warm:
                self.past = self.past[-2:] + [(x.detach().clone(), {k: self.warm[k] for k in ("forward", "long_range") if k in self.warm})]
            esr = self._short(x, pairs, verify)
        self.verified = True
        with torch.no_grad():
            d = (x[j] + sh.to(x) @ self.cell - x[i]).norm(dim=1)
        diag = dict(iterations=iterations, residual=res, min_A=float(d.min()) if len(d) else math.inf)
        return x, a, m, k, esr, diag

    def _filled(self, x, pairs, verify, solve):
        """solve(frame, starts) -> states {name: (FillFrame, State)}, C, started from the states of the last three positions
        extrapolated. Where that fails, or ends above the limits of a float32 solve: from no start, then in float64 for good."""
        same = bool(self.past) and torch.equal(self.past[-1][0], x.detach())      # a jump at fixed positions: the last
        old = [y for _, y in self.past]                                          # state alone starts the next solves
        starts = {}
        if old:
            starts = old[-1] if len(old) < 3 or same else {k: tuple(3 * (c - b) + a for a, b, c in zip(*(y[k] for y in old)))
                                                           for k in old[-1]}
        while True:
            fr = self._frame(x, pairs, verify)
            for start in (starts, {}) if starts else ({},):
                try:
                    states, C = solve(fr, start)
                    res, off = (max(getattr(st, k) for _, st in states.values()) for k in ("residual", "level"))
                    if self.es_dtype != torch.float32 or (res <= self.residual_limit and off <= self.level_limit):
                        if self.warm is not None:
                            self.past = ([] if same else self.past[-2:]) + [(x.detach().clone(), {
                                k: (st.u.detach(), st.p.detach()) for k, (_, st) in states.items()})]
                        return states, C, res, off
                    error = FillingError(f"residual {res:.1e} eV^(1/2), a level off by {off:.1e} eV")
                except (FillingError, PcgError) as err:
                    error = err
            if self.es_dtype != torch.float32:
                raise error
            self.es_dtype, self.note = torch.float64, f"solver from float32 to float64: {error}"
            print(self.note, flush=True)
            starts = {}

    def filled(self, x, mu=None, nx=None, step=None, capacitance=False):
        """Filling mode: forces and energies at fixed mu or nx, as __call__ gives them, or after a step of the circuit:
        step = (n0, mu_s0, mu_s0 - mu_c0, mu_s1, R, dt, C0) from the charge n0 (module docstring; U = E_sr + E*). capacitance:
        also C = dn/dmu at fixed positions and open, the part of the two bands' states that is at the level. Of a step also w,
        w_from, C_step (module docstring, Trace) and joule, its heat (eV)."""
        x = x.detach().to(device=self.cell.device, dtype=torch.float64).requires_grad_()
        i, j, sh = build_pairs(x.detach(), self.cell, self.R, periodic=(True, True, True),
                               backend=self.lock.neighbor_backend)
        pairs, verify = (i, j, sh, self.R), not self.verified
        row = lambda v: torch.full((1,), float(v), dtype=torch.float64, device=x.device)
        newton, far, taken = [], [], dict(w=None, w_from=None, C_step=None, joule=None)

        def solve(fr, starts):
            def at(f, name, start=None, **want):
                st = f.solve(start=start or starts.get(name), tol=self.tol, **want)
                newton.append(st.newton)
                return st
            f, C = fr.filling, None
            if step is None:
                st = at(f, "n", **(dict(mu=row(mu)) if mu is not None else dict(n=row(nx))))
                if capacitance:
                    C = float(f.capacitance(st))
            else:
                n0, mu0, f0, mu1, R, dt, C0 = step

                def end(w, start=None):
                    return at(f, "n", start, mu=row(mu1), series=(row(R / (w * dt)), row(n0 + dt * (1 - w) * f0 / R)))
                w, how, Cw, start, F1 = end_weight(steps_of(dt, R, C0)), "start", C0, None, None

                def frozen(st):                       # the start's charge at the end's positions, and its drive there
                    held = at(f, "frozen", (st.u, st.p), n=row(n0))
                    return held, mu1 - float(held.lam)
                for last in (False, True, True):
                    st = end(w, start)
                    C = float(f.capacitance(st))
                    f1, off = mu1 - float(st.lam), 10 * self.tol          # (off: of a level, the solver's)
                    if w < 1. and f0 * f1 < 0 and abs(f1) > off:          # the current turned: rightly, or past the source?
                        if F1 is None:
                            held, F1 = frozen(st)
                        if F1 * f0 > 0 and abs(f1) > max(0., abs(f0) - abs(F1)) + off:
                            w, how, Cw, start = 1., "again", None, (st.u, st.p)
                            continue
                    w1 = end_weight(steps_of(dt, R, C))                   # a stiffer end (in a gap): its own weight
                    if last or w1 <= w + .01:
                        break
                    w, how, Cw, start = w1, "end", C, (st.u, st.p)
                dn = float(st.n) - n0
                if how == "again" or abs(f1 - f0 + mu0 - mu1) > self.smear:          # (the level's own change)
                    if F1 is None:
                        held, F1 = frozen(st)
                    E1, E0 = (float(f.lagrangian(s.u, s.p, s.lam, s.n).detach()) for s in (st, held))
                    heat = step_heat(f0, F1, f1, dn, E1 - E0 - (mu1 - F1) * dn, R, dt, C0 if Cw is None else Cw)
                else:
                    heat = R * dn ** 2 / dt + dt * end_spread(steps_of(dt, R, Cw)) * (f1 - f0) ** 2 / R
                taken.update(w=w, w_from=how, C_step=Cw, joule=heat)
            states = {"n": (f, st)}
            if self.smooth_A is not None and nx == 0.:
                states["neutral"] = states["n"]
            elif self.smooth_A is not None or self.smear != self.label_smear:
                states["neutral"] = f, at(f, "neutral", n=row(0.))
            if self.smear != self.label_smear:
                g = f.at(self.label_smear)
                states["label"] = g, at(g, "label", n=row(0.))
            if self.smooth_A is not None:              # (here, so that a float32 solve that fails is repeated in float64)
                far[:] = [fr.long_range(self.smooth_A, states.get("label", states["neutral"]), self.tol)]
            return states, C
        with self.shared.under(self.lock, self.short) if self.shared is not None else contextlib.nullcontext():
            states, C, res, off = self._filled(x, pairs, verify, solve)
            products = sum(g.calls for g in {id(g): g for g, _ in states.values()}.values())
            L = {id(st): g.lagrangian(st.u, st.p, st.lam, st.n)[0] for g, st in (v for k, v in states.items() if not (far and k == "label"))}
            L = {k: L[id(st)] for k, (_, st) in states.items() if id(st) in L}
            e = L["n"] + (far[0] - L["neutral"] if far else L["label"] - L["neutral"] if "label" in L else 0.)
            esr = self._short(x, pairs, verify)
        self.verified = True
        U = e + esr
        g, = torch.autograd.grad(U, x)
        with torch.no_grad():
            d = (x[j] + sh.to(x) @ self.cell - x[i]).norm(dim=1)
            f, st = states["n"]
            n = f.nu(st.u).sum() if st.n is None else st.n
            open_ = float(f.dnu(st.u).sum() / (f.Dp + f.Dm).sum()) if capacitance else None
        v = lambda t: float(t.detach())
        return dict(F=-g.detach(), U=v(U), lock=v(e), short=v(esr), a=None, m=None, k=None, n=v(n), mu=v(st.lam), C=C,
                    open=open_, newton=sum(newton), iterations=products, residual=res, level=off, **taken,
                    min_A=float(d.min()) if len(d) else math.inf)

    def parts(self, x):
        """a, m, k, E_sr and the gradients of E_sr + a, m and k (eV / A): the forces at any n are
        -(g0 + n gm + n^2 / 2 gk) (three backward passes; for a charge that moves within a step)."""
        x, a, m, k, esr, diag = self._solve(x)
        g0, = torch.autograd.grad(a + esr, x, retain_graph=True)
        gm, = torch.autograd.grad(m, x, retain_graph=True)
        gk, = torch.autograd.grad(k, x)
        f = lambda t: float(t.detach())
        return dict(a=f(a), m=f(m), k=f(k), short=f(esr), g0=g0.detach(), gm=gm.detach(), gk=gk.detach(), **diag)

    def __call__(self, x, mu=None, nx=None):
        """Forces and energies at fixed mu or fixed nx (exactly one of them)."""
        if (mu is None) == (nx is None):
            raise ValueError("give mu or nx")
        if self.fills:
            return self.filled(x, mu, nx)
        x, a, m, k, esr, diag = self._solve(x)
        if mu is not None:
            e, n = LockFrame.grand(a, m, k, float(mu))
            mui = torch.as_tensor(float(mu), dtype=torch.float64)
        else:
            e, n = LockFrame.canonical(a, m, k, float(nx)), torch.as_tensor(float(nx), dtype=torch.float64)
            mui = m + k * float(nx)
        U = e + esr
        g, = torch.autograd.grad(U, x)
        f = lambda t: float(t.detach())
        return dict(F=-g.detach(), U=f(U), lock=f(e), short=f(esr), a=f(a), m=f(m), k=f(k), n=f(n), mu=f(mui), **diag)


def at_charge(p, n):
    """Forces and energies of Potential.parts p at extra electrons n (the circuit's charge)."""
    e = p["a"] + p["m"] * n + .5 * p["k"] * n * n
    return dict(F=-(p["g0"] + n * p["gm"] + .5 * n * n * p["gk"]), U=e + p["short"], lock=e, short=p["short"],
                a=p["a"], m=p["m"], k=p["k"], n=n, mu=p["m"] + p["k"] * n, iterations=p["iterations"],
                residual=p["residual"], min_A=p["min_A"])


def relax_charge(n0, m0, k0, m1, k1, mu0, mu1, R, dt):
    """(n, joule) after dt of dn/dt = (mu_s - m - k n) / R from n0, with n_eq = (mu_s - m) / k linear in time
    between its end values and the rate lam = k / R at its mean: the exact solution of that linear equation,
    n(t) = q(t) - s / lam + (n0 - q0 + s / lam) exp(-lam t), and its Joule heat R int (dn/dt)^2 dt (>= 0).
    R = 0: n jumps to q1 (Joule heat k0 (n0 - q0)^2 / 2 of the relaxation at the start, zero once in
    equilibrium); R = inf: n stays."""
    q0, q1 = (mu0 - m0) / k0, (mu1 - m1) / k1
    kb, D = .5 * (k0 + k1), q0 - n0
    if R == 0:
        return q1, .5 * k0 * D * D
    lam = kb / R
    if lam == 0:
        return n0, 0.
    s, x = (q1 - q0) / dt, lam * dt
    em = math.expm1(-x)
    phi = -em / lam                                         # int_0^dt e,       e = exp(-lam t)
    psi = -math.expm1(-2 * x) / (2 * lam)                   # int e^2
    pmp = em * em / (2 * lam)                               # int (e - e^2) = phi - psi, without cancellation
    I1 = (dt * x * x * (1 / 3 + x * (-1 / 4 + x * (7 / 60 + x * (-1 / 24 + x * 31 / 2520))))   # int (1 - e)^2:
          if abs(x) < 1e-2 else dt - 2 * phi + psi)          # series (next term -dt x^7 / 320) or closed form
    n1 = q1 + (n0 - q0) * math.exp(-x) - s * phi
    J = R * (s * s * I1 + 2 * s * lam * D * pmp + lam * lam * D * D * psi)   # dn/dt = s (1 - e) + lam D e
    return n1, max(J, 0.)


def end_weight(z):
    """w(z) = 1 / (1 - e^-z) - 1 / z, z = dt / (R C): the weight of a step's end in the circuit's equation (module
    docstring, Filling) with which the step is the exact one for a constant capacitance C; 1/2 at z = 0, 1 at inf."""
    if z < .1:
        return .5 + z / 12 * (1 - z * z / 60 * (1 - z * z / 42 * (1 - z * z / 40)))
    return -1 / math.expm1(-z) - 1 / z


def end_spread(z):
    """V(z) = coth(z / 2) / (2 z) - 1 / z^2: the variance over a step of (1 - e^-zs) / (1 - e^-z), s = 0..1, whose mean is
    end_weight(z). The mean square of the driving force f of that step is then ((1 - w) f0 + w f1)^2 + V (f1 - f0)^2."""
    if z < .1:
        return 1 / 12 - z * z / 720 * (1 - z * z / 42 * (1 - z * z / 40))
    return .5 / (z * math.tanh(.5 * z)) - 1 / (z * z)


def step_heat(f0, F1, f1, dn, stored, R, dt, C):
    """Joule heat of a step of dn electrons whose driving force went from f0 to f1, at fixed charge to F1; stored: what E*
    took beyond the level at the start's charge, E*(n1) - E*(n0) - mu_c(n0) dn. The heat is the drive's work less stored. That
    work: for the exponential step of a constant C, its heat and dn^2 / (2 C); what dn has beyond that step counts with the
    mean drive; where neither drive nor current turned it is between f0 dn and F1 dn. The heat is at least that of a constant
    current, where the drive can give so much (a step from a band into the gap moves more charge than the current would)."""
    z = steps_of(dt, R, C)
    drive, m = 0., 0.
    if z < math.inf:
        w = end_weight(z)
        m = dt * ((1 - w) * f0 + w * F1) / (R * (1 + w * z))
        drive = R * m * m / dt + dt * end_spread(z) * (F1 - m / C - f0) ** 2 / R + .5 * m * m / C
    work, (low, high) = drive + .5 * (f0 + F1) * (dn - m), sorted((f0 * dn, F1 * dn))
    if f0 * F1 > 0 and f0 * f1 > 0:
        work = min(max(work, low), high)
    return max(work - stored, min(R * dn * dn / dt, high - stored), 0.)


def steps_of(dt, R, C):
    """z = dt / (R C), inf without a capacitance (in a gap)."""
    return dt / (R * C) if R * C > 0 else math.inf


def maxwell(masses, T, seed, device=None):
    """Velocities (A / fs) from the Maxwell-Boltzmann distribution at T, zero total momentum, rescaled to T
    exactly over 3N - 3 degrees of freedom."""
    g = torch.Generator().manual_seed(int(seed))
    m = torch.as_tensor(masses, dtype=torch.float64)[:, None]
    v = torch.randn(len(m), 3, generator=g, dtype=torch.float64) * torch.sqrt(KB * T * CONV / m)
    v -= (m * v).sum(0) / m.sum()
    K = .5 * float((m * v * v).sum()) / CONV
    v *= math.sqrt(T / (2 * K / ((3 * len(m) - 3) * KB)))
    return v.to(device)


def run(pot, x, v, masses, dt, steps, mu=None, n=None, source=None, resistance=None, n0=None, thermostat=None,
        temperature=None, friction=None, seed=0, fix_com=False, out=None, every=1, guards=None, print_every=0,
        keep=False, t0=0., carry=None, meta=None):
    """Integrate for steps of dt (fs) from positions x and velocities v (A, A / fs). Exactly one of: mu (fixed or
    programmed mu), n (fixed or programmed n), source (the circuit: the source's mu_s, with resistance R in
    eV fs / e^2, 0 <= R <= inf, and the initial charge n0, by default in equilibrium with mu_s just before t0,
    so that a jump at t0 charges the cell); each a Schedule or a number. (A lock that fills bands: module docstring,
    Filling.) thermostat None (velocity Verlet) or 'langevin' (BAOAB at temperature, friction 1/fs, noise from seed).
    out: directory for config.json, trace.jsonl
    (every `every` steps), frames.f64 (per recorded step, <f8 [N, 9]: x, v, F), end.json and state.npz (the last
    completed step, to continue from: module docstring). t0: the time (fs) of the first step, for the schedules (put
    on a breakpoint within the step-time tolerance); carry: dict(work, heat, joule, H0, rng, prev) to continue a run
    (continue_from; prev: the state's n and mu, against which a changed schedule or n0 at t0 is booked as a jump at
    fixed x). The Langevin noise comes from seed, or from carry's generator state, or (t0 != 0 without one) from seed
    and t0 mixed, so that a continuation never replays the first segment's noise. guards: limits that stop the run,
    by the keys of GUARDS (default: none). meta: further entries of config.json (provenance). status: finished,
    stopped (a guard, non-finite values, or a step failed: RuntimeError, ValueError, FloatingPointError) or error (any
    other exception, re-raised after end.json is written). Returns dict(status, flags, steps, records (keep), last, x,
    v, extremes: {quantity: (value, step)} over all steps, also in end.json)."""
    if sum(u is not None for u in (mu, n, source)) != 1:
        raise ValueError("give exactly one of mu, n, source")
    if thermostat not in (None, "langevin"):
        raise ValueError("thermostat: None or 'langevin'")
    sched = mu if mu is not None else n if n is not None else source
    sched = sched if isinstance(sched, Schedule) else Schedule(sched)
    mode = "mu" if mu is not None else "nx" if n is not None else "circuit"
    snap_tol = lambda t: snap_tolerance(t, dt)
    t0 = sched.snap(float(t0), snap_tol(float(t0)))    # e.g. a continuation from 3 x 0.3, on a jump at 0.9
    if mode == "circuit" and not (resistance is not None and float(resistance) >= 0):
        raise ValueError("the circuit needs a resistance >= 0 (eV fs / e^2; math.inf: no current)")
    if set(guards or {}) - set(GUARDS):
        raise ValueError(f"unknown guards {sorted(set(guards) - set(GUARDS))}, known: {sorted(GUARDS)}")
    guards = dict(GUARDS, **(guards or {}))
    if guards["max_residual"] is not None and not pot.tol < guards["max_residual"]:
        raise ValueError("the solver tolerance must be below the residual guard")
    dev = pot.cell.device
    x = torch.as_tensor(x, dtype=torch.float64, device=dev).clone()
    v = torch.as_tensor(v, dtype=torch.float64, device=dev).clone()
    m = torch.as_tensor(masses, dtype=torch.float64, device=dev)[:, None]
    M, N = m.sum(), len(m)
    dof = max(3 * N - 3, 1) if (fix_com or thermostat is None) else 3 * N    # (one atom: no division by 0)
    if fix_com:
        v -= (m * v).sum(0) / M
    if thermostat == "langevin":
        c1 = math.exp(-friction * dt)
        c2 = math.sqrt(1 - c1 * c1)
        sig = torch.sqrt(KB * temperature * CONV / m)
        gen = torch.Generator(device=dev)
        restored = False
        if carry and carry.get("rng") is not None:
            try:
                gen.set_state(torch.as_tensor(np.asarray(carry["rng"]), dtype=torch.uint8))
                restored = True
            except RuntimeError:                      # a state from another device type: a fresh stream
                print("the saved noise state belongs to another device: seed and t0 mixed instead", flush=True)
        if not restored:
            gen.manual_seed(int(seed) if not t0 else (int(seed) * 1000003 + int(round(t0 * 1000))) % 2 ** 63)
    kin = lambda v_: .5 * float((m * v_ * v_).sum()) / CONV
    fills = getattr(pot, "fills", False)               # filling mode: the branches below (module docstring, Filling)
    finite = mode == "circuit" and 0 < float(resistance) < math.inf

    def force(x_, t, nc=None, p=None, left=False, last=None):
        """State and (projected) forces at x_, t (left: with the schedule's value just before t); circuit: at
        charge nc (None: in equilibrium with mu_s), from the parts p of x_ (computed if not given); filling mode:
        no parts, but with 0 < R < inf the step's start 'last'."""
        val = sched.left(t) if left else sched(t)
        if mode == "circuit" and fills:
            if last is not None:
                s = pot.filled(x_, step=(last["n"], last["mu_source"], last["mu_source"] - last["mu"], val, float(resistance), dt,
                                         last["C"]))
            elif nc is not None:
                s = pot.filled(x_, nx=float(nc), capacitance=finite)
            else:                                     # (U: with E*, not the grand potential)
                s = pot.filled(x_, mu=val, capacitance=finite)
                s.update(U=s["U"] + val * s["n"], lock=s["lock"] + val * s["n"])
            s["mu_source"] = val
        elif mode == "circuit":
            p = pot.parts(x_) if p is None else p
            s = at_charge(p, (val - p["m"]) / p["k"] if nc is None else float(nc))
            s["parts"], s["mu_source"] = p, val
        else:
            s = pot(x_, **{mode: val})
        F = s["F"]
        s["netF"] = float(F.sum(0).norm())
        if fix_com:
            F = F - m * (F.sum(0) / M)
        return s, F

    if getattr(pot, "other_code", False):
        pot.compare_fast(x)
    limit = accept = getattr(pot, "residual_limit", None)      # float32 only where it can meet the guard
    if limit is not None and guards["max_residual"] is not None:
        accept = min(limit, guards["max_residual"])
    out = Path(out) if out is not None else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=False)
        (out / "config.json").write_text(json.dumps(dict(
            N=N, dt_fs=dt, steps=steps, t0_fs=t0, mode=mode, schedule=sched.spec, thermostat=thermostat,
            temperature_K=temperature, friction_per_fs=friction, seed=seed, fix_com=fix_com, every=every,
            guards=guards, tol=pot.tol, h0_hp=getattr(pot, "h0_hp", {}),
            h0_shared=getattr(pot, "shared", None) is not None, es_dtype=str(pot.es_dtype),
            es_tol=getattr(pot, "es_tol", None), level=pot.level, dof=dof,
            resistance_eV_fs_per_e2=float(resistance) if mode == "circuit" else None, n0=n0,
            masses_amu=m[:, 0].tolist(), cell=pot.cell.tolist(), Z=pot.Z.tolist(), boundary=pot.bd.to_dict(),
            float32_residual=accept, smooth_A=getattr(pot, "smooth_A", None),
            units="A, fs, amu, eV, e, K", frames="frames.f64 <f8 [recorded steps, N, 9]: x, v, F",
            **(dict(smearing_eV=pot.smear, label_smearing_eV=pot.label_smear) if fills else {}), **(meta or {})),
            indent=1))
        frames = (out / "frames.f64").open("xb")
        trace = (out / "trace.jsonl").open("x")
    records, wall = [], time.perf_counter()
    status, flags, i, last, s, done = "error", [], 0, None, None, None
    extremes = {}                                     # {quantity: (value, step)}
    carry = carry or {}
    work, heat, joule = (float(carry.get(k_, 0.)) for k_ in ("work", "heat", "joule"))
    H0 = None if carry.get("H0") is None else float(carry["H0"])
    try:
        if limit is not None:
            pot.residual_limit = accept
        tic = time.perf_counter()
        if mode == "circuit" and n0 is None and fills:
            s, F = force(x, t0, left=True)
            s["mu_source"] = sched(t0)
        elif mode == "circuit" and n0 is None:         # in equilibrium with the source just before t0 (a jump
            p_ = pot.parts(x)                            # at t0 then charges the cell)
            n0 = (sched.left(t0) - p_["m"]) / p_["k"]
            s, F = force(x, t0, n0, p_)
        else:
            s, F = force(x, t0, n0)
        prev = carry.get("prev")
        if prev is not None and fills:                # (as below, with the exact energies; also of another smearing)
            key, name = ("mu", "mu") if mode == "mu" else ("n", "nx")
            if "smear" not in prev:
                print("the state does not say at which electronic temperature: taken as this run's", flush=True)
            before = copy.copy(pot)                   # (its solves are not the starts of this run's)
            before.smear = float(prev.get("smear", pot.smear))
            if s[key] != float(prev[key]) or before.smear != pot.smear:
                work -= s["U"] - before(x, **{name: float(prev[key])})["U"]
        elif prev is not None:                        # the state's last step and this start, same x and v: a
            if mode == "mu":                          # changed schedule (or n0) is a jump at fixed x, booked
                work += .5 * (float(prev["n"]) + s["n"]) * (s["mu"] - float(prev["mu"]))
            else:
                work -= .5 * (float(prev["mu"]) + s["mu"]) * (s["n"] - float(prev["n"]))
        if mode == "circuit" and float(resistance) == 0:    # R = 0: in equilibrium with mu_s(t0) from the start
            s1, F1 = force(x, t0, None, s.get("parts"))
            dn = s1["n"] - s["n"]
            if fills:
                dU = s1["U"] - s["U"]
                joule += s1["mu_source"] * dn - dU
                work -= s1["mu_source"] * dn
                s, F = s1, F1
            elif dn != 0:
                dJ = .5 * s1["k"] * dn * dn
                joule += dJ
                work -= .5 * (s["mu"] + s1["mu"]) * dn + dJ
                s, F = s1, F1
        t_now = t0
        for i in range(steps + 1):
            if i:
                t1 = t_now = sched.snap(t0 + i * dt, snap_tol(t0 + i * dt))
                if thermostat is None:
                    v += (.5 * dt * CONV) * F / m
                    x += dt * v
                else:
                    v += (.5 * dt * CONV) * F / m
                    x += (.5 * dt) * v
                    kb_ = kin(v)
                    v = c1 * v + c2 * sig * torch.randn(v.shape, generator=gen, device=dev, dtype=v.dtype)
                    if fix_com:
                        v -= (m * v).sum(0) / M
                    heat += kb_ - kin(v)
                    x += (.5 * dt) * v
                tic = time.perf_counter()
                if mode == "circuit" and fills:
                    R_ = float(resistance)
                    s1, F = force(x, t1, None if R_ == 0 else s["n"], left=True, last=s if finite else None)
                    dJ = s1["joule"] if finite else 0.
                elif mode == "circuit":
                    p1 = pot.parts(x)
                    p0 = s["parts"]
                    n1, dJ = relax_charge(s["n"], p0["m"], p0["k"], p1["m"], p1["k"], s["mu_source"], sched.left(t1),
                                          float(resistance), dt)
                    s1, F = force(x, t1, n1, p1, left=True)
                else:
                    s1, F = force(x, t1, left=True)
                v += (.5 * dt * CONV) * F / m
                if mode == "mu":
                    work += .5 * (s["n"] + s1["n"]) * (s1["mu"] - s["mu"])
                elif mode == "nx":
                    work -= .5 * (s["mu"] + s1["mu"]) * (s1["n"] - s["n"])
                else:                                 # the Joule heat (exact in the step's model), the source's work
                    joule += dJ
                    work -= .5 * (s["mu"] + s1["mu"]) * (s1["n"] - s["n"]) + dJ
                s = s1
                if sched.jump(t1) and fills:          # (as below, with the exact energies)
                    if mode == "circuit" and float(resistance) > 0:
                        s = dict(s, mu_source=sched(t1))          # the charge, and with it the state, stays
                    else:
                        s1, F = force(x, t1)
                        dU = s1["U"] - s["U"]
                        dJ = s1["mu_source"] * (s1["n"] - s["n"]) - dU if mode == "circuit" else 0.
                        joule += dJ
                        work -= dU + dJ
                        s = s1
                elif sched.jump(t1):                  # a jump at t1: the state after it, at fixed x and v
                    if mode == "circuit":
                        R_ = float(resistance)
                        s1, F = force(x, t1, None if R_ == 0 else s["n"], s["parts"])
                        dn = s1["n"] - s["n"]
                        dJ = .5 * s1["k"] * dn * dn if R_ == 0 else 0.
                        joule += dJ
                        work -= .5 * (s["mu"] + s1["mu"]) * dn + dJ
                    else:
                        s1, F = force(x, t1)
                        if mode == "mu":
                            work += .5 * (s["n"] + s1["n"]) * (s1["mu"] - s["mu"])
                        else:
                            work -= .5 * (s["mu"] + s1["mu"]) * (s1["n"] - s["n"])
                    s = s1
            ms = 1e3 * (time.perf_counter() - tic)
            K = kin(v)
            H = K + s["U"] + work + heat + joule
            if H0 is None:
                H0 = H
            r = dict(i=i, t_fs=t_now, mu=s["mu"], n=s["n"], m=s["m"], k=s["k"], a=s["a"], U=s["U"], lock=s["lock"],
                     short=s["short"], K=K, T=2 * K / (dof * KB), work=work, heat=heat, joule=joule, H=H,
                     mu_source=s.get("mu_source"), current_e_per_fs=((s["mu_source"] - s["mu"]) / float(resistance)
                     if mode == "circuit" and 0 < float(resistance) < math.inf else None),
                     drift_meV_atom=1e3 * (H - H0) / N, iterations=s["iterations"], residual=s["residual"],
                     maxF=float(F.norm(dim=1).max()), netF=s["netF"], min_A=s["min_A"],
                     com=((m * x).sum(0) / M).tolist(), ms=ms)
            if fills:
                r.update({k_: s.get(k_) for k_ in ("C", "newton", "w", "w_from", "C_step")})
            last, done = r, (x.clone(), v.clone(), work, heat, joule,
                             gen.get_state().cpu().numpy() if thermostat == "langevin" else None)
            for key, name, up in (("T", "max_T_K", 1), ("maxF", "max_F_eVA", 1), ("n", "max_abs_n_e", 1),
                                  ("residual", "max_residual", 1), ("min_A", "min_distance_A", 0), ("k", "min_k_eV", 0)):
                if r[key] is None:                    # (k: not of the filling mode)
                    continue
                u = abs(r[key]) if key == "n" else r[key]
                if name not in extremes or (u > extremes[name][0] if up else u < extremes[name][0]):
                    extremes[name] = (u, i)
            vals = [u for key, u in r.items() if isinstance(u, float) and not (key == "min_A" and u == math.inf)]
            vals += r["com"]                           # (min_A inf: no pair within the neighbour list)
            on = lambda key, test: guards[key] is None or test(guards[key])
            bad = [k_ for ok, k_ in ((on("max_T_K", lambda g: r["T"] <= g), "temperature"),
                                     (on("max_F_eVA", lambda g: r["maxF"] <= g), "force"),
                                     (on("max_abs_n_e", lambda g: abs(r["n"]) <= g), "charge"),
                                     (on("max_residual", lambda g: r["residual"] <= g), "residual"),
                                     (on("min_distance_A", lambda g: r["min_A"] >= g), "distance"),
                                     (all(math.isfinite(u) for u in vals) and bool(torch.isfinite(x).all())
                                      and bool(torch.isfinite(v).all()), "finite")) if not ok]
            if keep:
                records.append(r)
            if out is not None and (i % every == 0 or bad or i == steps):
                frames.write(torch.cat([x, v, F], 1).cpu().numpy().astype("<f8").tobytes())
                trace.write(json.dumps(r) + "\n")
                trace.flush()
            if print_every and (i % print_every == 0 or bad or i == steps):
                print(f"step {i} t {t_now:.0f} fs T {r['T']:.1f} n {r['n']:+.5f} mu {r['mu']:+.4f} "
                      f"drift {r['drift_meV_atom']:+.4f} meV/atom min {r['min_A']:.3f} cg {r['iterations']} "
                      f"{ms:.1f} ms {bad or ''}", flush=True)
            if bad:
                status, flags = "stopped", bad
                break
        else:
            status = "finished"
    except (RuntimeError, ValueError, FloatingPointError) as ex:   # a step failed (boundary zone, solver, ...)
        status, flags = "stopped", ["exception: " + repr(ex)]
    except BaseException as ex:                                      # anything else: recorded, then raised
        status, flags = "error", ["exception: " + repr(ex)]
        raise
    finally:
        if limit is not None:
            pot.residual_limit = limit
        if out is not None:
            frames.close()
            trace.close()
            (out / "end.json").write_text(json.dumps(dict(status=status, flags=flags, step=i, last=last,
                                                          extremes={k_: dict(value=u, step=j)
                                                                    for k_, (u, j) in extremes.items()},
                                                          es_dtype=str(pot.es_dtype), note=getattr(pot, "note", None),
                                                          elapsed_s=time.perf_counter() - wall), indent=1))
            if done is not None:                     # the last completed step (not a half-done one)
                xd, vd, wd, hd, jd, rd = done
                extra = dict(R=float(resistance)) if mode == "circuit" else {}
                if fills:
                    extra["smear"] = pot.smear
                term = getattr(pot, "disp", None)
                extra["dispersion"] = dispersion.text(term and term.p)
                if getattr(pot, "smooth_A", None) is not None:
                    extra["smooth_A"] = pot.smooth_A
                if rd is not None:
                    extra["rng"] = rd
                np.savez(out / "state.npz", x=xd.cpu().numpy(), v=vd.cpu().numpy(), c=pot.cell.cpu().numpy(),
                         Z=pot.Z.cpu().numpy(), t_fs=last["t_fs"], n=last["n"], mu=last["mu"], work=wd, heat=hd, joule=jd,
                         H0=H0, step=last["i"], mode=mode, **extra)
    return dict(status=status, flags=flags, steps=i, records=records, last=last, x=x, v=v, extremes=extremes)


def continue_from(path, mode=None, disp=None, smooth_A=None):
    """run() arguments to continue from a state.npz: dict(x, v, t0, n0, carry) and R (None if not a circuit).
    mode ('mu', 'nx' or 'circuit'): if it is not the state's, the energy integrals and H0 are not carried
    (their definitions differ between modes; H starts anew), only the noise state. carry['prev']: the state's
    n and mu (absent if the state, an older one, has no mu), of a lock that fills bands its smearing. disp: the settings of the
    dispersion term of the run to come (those of its Potential: pot.disp and pot.disp.p), None: without one; with another
    than the state's (an older state, which names none, had none), too, H starts anew. smooth_A: that of the run to come
    (its Potential's), likewise (a state without it: None)."""
    d = np.load(path)
    carry = {k: (d[k] if k == "rng" else float(d[k])) for k in ("work", "heat", "joule", "H0", "rng") if k in d.files}
    if "mu" in d.files:
        carry["prev"] = {k: float(d[k]) for k in ("n", "mu", "smear") if k in d.files}
    saved = str(d["mode"]) if "mode" in d.files else None
    had = str(d["dispersion"]) if "dispersion" in d.files else "none"
    if mode is not None and saved is not None and saved != mode:
        print(f"the state comes from a {saved} run, continuing as {mode}: energy integrals and H0 start anew",
              flush=True)
        carry = {k: v for k, v in carry.items() if k == "rng"}
    elif had != dispersion.text(disp):
        print(f"the state comes from a run with the dispersion {had}, continuing with {dispersion.text(disp)}: another "
              f"energy; its integrals and H0 start anew", flush=True)
        carry = {k: v for k, v in carry.items() if k == "rng"}
    elif (float(d["smooth_A"]) if "smooth_A" in d.files else None) != smooth_A:
        print(f"the state comes from a run with another neutral part of the lock (smooth_A {d['smooth_A'] if 'smooth_A' in d.files else None}, "
              f"now {smooth_A}): another energy; its integrals and H0 start anew", flush=True)
        carry = {k: v for k, v in carry.items() if k == "rng"}
    elif mode is not None and saved is None:
        print(f"the state records no mode (an older run): its energy integrals are carried as those of a {mode} "
              f"run; if it was another mode, H is not continuous", flush=True)
    return (dict(x=d["x"], v=d["v"], t0=float(d["t_fs"]), n0=float(d["n"]), carry=carry),
            float(d["R"]) if "R" in d.files else None)


def level_of(asked, lock, short=None):
    """The number of a level of theory given by name or number, or None: the only one the short-range head (without
    one: the lock) has been trained at."""
    names = names_of(lock.config)
    if asked is None:
        known = list(range(len(names))) if short is None else short.trained.any(1).nonzero()[:, 0].tolist()
        if len(known) != 1:
            raise SystemExit(f"--level: one of {[' = '.join(names[k]) or k for k in known]}")
        return known[0]
    if not str(asked).isdigit():
        return level_index(asked, lock.config)
    if int(asked) >= len(names):
        raise SystemExit(f"--level {asked}: the lock has the levels 0 to {len(names) - 1}")
    return int(asked)


def dispersion_of(asked, level_asked, level, lock, saved):
    """Settings of the dispersion term, or None. asked (--dispersion): 'none', or the settings. Not asked: that in the name of the
    level asked for, where the models' own level is the one without it (with the cutoffs of the head's training labels, if
    their dispersion was that one); else what was taken off the head's training labels at that level (saved: its
    checkpoint's 'dispersion', per level {settings: frames})."""
    if asked is not None:
        return None if asked.strip().lower() == "none" else dispersion.parse(asked)
    if level_asked is not None and not str(level_asked).isdigit() and level_asked not in names_of(lock.config)[level]:
        p, known = split(level_asked)[1], [k for k in (saved[level] if saved else ()) if k != "none"]
        same = [k for k in known if all(dispersion.parse(k)[q] == v for q, v in p.items())]
        if known and len(same) != 1:
            print(f"note: --level {level_asked}: its dispersion with ABACUS's cutoffs; the head's training labels had {known}", flush=True)
        return dispersion.parse(same[0]) if len(same) == 1 else dispersion.settings(**p)
    try:
        return dispersion.recorded(saved, level)
    except ValueError as err:
        raise SystemExit(f"--dispersion: {err}") from None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lock", required=True, help="charge lock checkpoint (charge_lock.training)")
    ap.add_argument("--short", default=None, help="short-range checkpoint (charge_lock.short_training); "
                    "without it the lock alone (a diagnostic, not a potential for the ions)")
    ap.add_argument("--h0-package", default=None, help="networks on an H0 trunk: the package whose H0 code to use, e.g. "
                    "ictc_volth (default: the one named in the checkpoint); code other than the training's must "
                    "give the checkpoint's reference results (h0_reference)")
    ap.add_argument("--init", required=True, help="npz with x, c, Z (A) and optionally v (A / fs), or the "
                    "state.npz of a run to continue (time, energy integrals, noise, and a circuit's charge and R)")
    ap.add_argument("--boundary", required=True, help="JSON of the boundary (boundary.Boundary.to_dict)")
    ap.add_argument("--level", default=None, help="level of theory: a name the lock knows (theory.theory_name, e.g. "
                    "default+soc) or its number; default: the only one the models were trained at. A name with a dispersion "
                    "that the lock knows without it: that dispersion is added")
    ap.add_argument("--dispersion", default=None, help="'none', or s6=1,s8=0.7875,a1=0.4289,a2=4.4407 (here PBE's; optionally rc, "
                    "rc_cn in bohr): D3 with Becke-Johnson damping, added to the short-range energy (dispersion.py). Only for a "
                    "head whose labels had none in them. Default: that of --level's name, if the lock's own level lacks it; else "
                    "what was taken off the head's training labels, if anything")
    ap.add_argument("--mu", default=None, help="mu schedule (eV, relative to the gate reference)")
    ap.add_argument("--n", default=None, help="extra-electron schedule (e)")
    ap.add_argument("--source", default=None, help="circuit: the source's mu schedule (eV); with --rc-time or "
                    "--resistance-ohm")
    ap.add_argument("--rc-time", type=float, default=None, help="circuit: R = rc_time * k at the start (fs; filling "
                    "mode: rc_time / C, refused in a gap)")
    ap.add_argument("--resistance-ohm", type=float, default=None, help="circuit: R per cell (ohm)")
    ap.add_argument("--n0", type=float, default=None, help="circuit: initial extra electrons (default: the "
                    "state's, or in equilibrium with the source just before t0)")
    ap.add_argument("--dt", type=float, default=1.)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--T0", type=float, default=None, help="draw velocities at this temperature (else from --init)")
    ap.add_argument("--thermostat", default="none", choices=("none", "langevin"))
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--friction", type=float, default=.01, help="Langevin friction (1 / fs)")
    ap.add_argument("--seed", type=int, default=0, help="initial velocities (--T0); the Langevin noise uses "
                    "seed + 1, or goes on from the state.npz")
    ap.add_argument("--fix-com", action="store_true")
    ap.add_argument("--cg-tol", type=float, default=1e-6, help="relative residual of the column solves (default: "
                    "%(default)s; a float32 solve stops at its rounding, ~3e-6)")
    ap.add_argument("--fill-tol", type=float, default=FILL_TOL, help="filling mode, in place of --cg-tol: largest residual "
                    "of the solver, eV^(1/2) (default: %(default)s)")
    ap.add_argument("--smearing", type=float, default=None, help="filling mode: electronic temperature (eV) of the extra "
                    "charge if not the labels' (module docstring, Filling)")
    ap.add_argument("--es-tol", type=float, default=ES_TOL, help="accuracy of the electrostatics (default: "
                    "%(default)s; 0: the lock's)")
    ap.add_argument("--es-dtype", default=ES_DTYPE, choices=("float32", "float64"), help="of the solver's operator "
                    "(default: %(default)s, going on in float64 where a float32 solve fails)")
    ap.add_argument("--no-warm-start", action="store_true", help="start every solve from zero (default: from the "
                    "last solutions, extrapolated)")
    ap.add_argument("--t0", type=float, default=None, help="time of the first step (fs), for the schedules "
                    "(default 0, or the state's time when --init is a state.npz)")
    ap.add_argument("--max-T", type=float, default=None, help="stop above this temperature (K; default: off)")
    ap.add_argument("--max-force", type=float, default=None, help="stop above this force (eV / A; default: off)")
    ap.add_argument("--max-abs-n", type=float, default=None, help="stop above this |n| (e; default: off)")
    ap.add_argument("--max-residual", type=float, default=None, help="stop above this solver residual (default: off)")
    ap.add_argument("--min-distance", type=float, default=None, help="stop below this distance (A; default: off)")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--print-every", type=int, default=250)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if sum(u is not None for u in (args.mu, args.n, args.source)) != 1:
        raise SystemExit("give one of --mu, --n, --source")
    if args.source is None and (args.rc_time is not None or args.resistance_ohm is not None or args.n0 is not None):
        raise SystemExit("--rc-time, --resistance-ohm and --n0 need --source")
    if args.rc_time is not None and args.resistance_ohm is not None:
        raise SystemExit("give one of --rc-time, --resistance-ohm")
    if args.thermostat == "langevin" and args.temperature is None:
        raise SystemExit("--thermostat langevin needs --temperature")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lock, lck = load_lock(args.lock, dev, args.h0_package)
    short, sck = load_short(args.short, dev, args.h0_package) if args.short else (None, None)
    if args.h0_package and not any(reads_h0(net) for net in (lock, short) if net is not None):
        raise SystemExit("--h0-package: neither network reads an H0 trunk")
    sha = dict(lock_sha256=lock.file_sha256, short_sha256=short.file_sha256 if short is not None else None)
    if short is not None and sck.get("lock_sha256") is not None and sck["lock_sha256"] not in (sha["lock_sha256"], h0_reference.original_sha256(lck)):
        raise SystemExit("the short-range model was trained against another charge lock")
    d = np.load(args.init)
    x, c, Z = d["x"], d["c"], d["Z"]
    b = bd.Boundary.from_dict(json.loads(Path(args.boundary).read_text()))
    masses = masses_of(Z)
    if args.T0 is not None:
        v = maxwell(masses, args.T0, args.seed)
    elif "v" in d:
        v = d["v"]
    else:
        raise SystemExit("--init has no velocities: give --T0")
    level = level_of(args.level, lock, short)
    level_name = " = ".join(names_of(lock.config)[level]) or "unnamed"
    print(f"level of theory {level}: {level_name}")
    disp = dispersion_of(args.dispersion, args.level, level, lock, (sck or {}).get("dispersion"))
    print(f"dispersion added: {dispersion.text(disp)}", flush=True)
    if short is not None:
        print("the neutral film's part of the lock: " + ("its whole energy" if short.smooth_A is None else
              f"the long-range energy of its charges and dipoles, Gaussians of {short.smooth_A:g} A"), flush=True)
    if args.smearing is not None and not lock.filling:
        raise SystemExit("--smearing: this lock is quadratic, it has no electronic temperature")
    pot = Potential(lock, short, c, Z, b, level, args.fill_tol if lock.filling else args.cg_tol, getattr(torch, args.es_dtype),
                    warm=not args.no_warm_start, es_tol=args.es_tol or None, smear=args.smearing, disp=disp)
    mode = "mu" if args.mu is not None else "nx" if args.n is not None else "circuit"
    cont, R_saved = continue_from(args.init, mode, disp, pot.smooth_A) if "t_fs" in d.files else (dict(carry=None), None)
    if cont["carry"] is not None:                                     # continuing (state.npz)
        print(f"continuing from t = {cont['t0']} fs (energy integrals, H0, charge and noise from {args.init})")
        if args.T0 is not None:
            raise SystemExit("--T0 with a state.npz: the velocities come from the state")
    t0 = args.t0 if args.t0 is not None else cont.get("t0", 0.)
    n0 = args.n0 if args.n0 is not None else (cont.get("n0") if args.source is not None else None)
    R = None
    if args.source is not None:
        if args.resistance_ohm is not None:
            R = args.resistance_ohm * OHM
        elif R_saved is not None:
            R = R_saved
            print(f"the circuit's R from the state: {R} eV fs / e^2" + (" (--rc-time ignored: it set R at the "
                  "first segment's start)" if args.rc_time is not None else ""))
        elif args.rc_time is not None and pot.fills:
            S = Schedule(args.source)                                 # the start as run() takes it
            mu0 = S.left(S.snap(t0, snap_tolerance(t0, args.dt)))
            s = pot.filled(torch.as_tensor(x), **(dict(mu=mu0) if n0 is None else dict(nx=n0)), capacitance=True)
            if s["open"] < GAP_OPEN:
                raise SystemExit(f"--rc-time: at the start (n {s['n']:+.2e} e, mu {s['mu']:+.3f} eV) the level lies in a gap, "
                                 f"dn/dmu = {s['C']:.1e} e / eV gives no time constant: give --resistance-ohm")
            R = args.rc_time / s["C"]
        elif args.rc_time is not None:
            R = args.rc_time * pot.parts(torch.as_tensor(x))["k"]
        else:
            raise SystemExit("--source needs --rc-time or --resistance-ohm")
    res = run(pot, x, v, masses, args.dt, args.steps, mu=args.mu, n=args.n, source=args.source, resistance=R,
              n0=n0, carry=cont["carry"],
              thermostat=None if args.thermostat == "none" else "langevin", temperature=args.temperature,
              friction=args.friction, seed=args.seed + 1, fix_com=args.fix_com, out=args.out, every=args.every,
              print_every=args.print_every, t0=t0,
              guards=dict(max_T_K=args.max_T, max_F_eVA=args.max_force, max_abs_n_e=args.max_abs_n,
                          max_residual=args.max_residual, min_distance_A=args.min_distance),
              meta=dict(lock=str(Path(args.lock).resolve()), short=str(Path(args.short).resolve()) if args.short else None,
                        **sha, init=str(Path(args.init).resolve()), args=vars(args), device=str(dev),
                        level_name=level_name, dispersion=dispersion.text(disp), torch=torch.__version__,
                        h0_code={k: net.h0_check for k, net in (("lock", lock), ("short", short)) if hasattr(net, "h0_check")}))
    print(res["status"], res["flags"], res["steps"], flush=True)
    raise SystemExit(0 if res["status"] == "finished" else 3)


if __name__ == "__main__":
    main()
