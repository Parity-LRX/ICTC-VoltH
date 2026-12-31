"""General charge lock and the ionic dynamics on it: element-agnostic linear response of Gaussian charges and
dipoles under the exact electrostatics of a gated slab with the DFT code's boundary terms, fitted to DFT-native
labels; a charge-independent short-range energy beside it; molecular dynamics at fixed electrode potential.

  boundary             ABACUS gate / dipole-correction / barrier boundary (from_abacus, gate_reference)
  slab_electrostatics  exact Ewald / smooth-PME electrostatics with that boundary (Slab, build_pairs, check_pairs, verify_pairs)
  lock                 response parameters from an equivariant network (kind 'mpnn') or from the H0 trunk's
                       carriers (kind 'h0gnn'), the two constrained columns, E*(n) = a + m n + k n^2 / 2,
                       grand potential, forces, implicit derivatives; optionally filling bands
  filling              the lock's second mode, for films with a gap: every atom fills two bands (Newton solver, exact
                       forces, implicit derivatives), band edges averaged over neighbours
  dft_labels           DFT labels in several charge states (mu, forces, planar and 3D potentials)
  theory               names of the levels of theory, read from the DFT INPUTs and kept in the models
  training             losses and the training loop (python -m ictc_volth.charge_lock.training)
  h_response           Hamiltonian of the charged slab from the lock's electrostatics (electron_potential,
                       charged_hamiltonian)
  h0_trunk             the frozen geometry trunk of a trained H0 decoder, whose features the H0 kinds read
  h0_reference         a network on the H0 trunk with another copy of the decoder's code: used if it gives the
                       reference results kept in the checkpoint (h0_package of load_lock, load_short)
  h0_gnn               one equivariant interaction on the trunk's carriers (kinds 'h0gnn'), harmonics, CG tensors
  short_range          short-range energy: moment invariants, message passing, or read from the H0 trunk
  mace_range           short-range energy of kind 'mace' (ICTC-O3-HP library), with or without the H0 trunk
  short_training       training of the short-range energy on DFT energies and forces minus a frozen lock
                       (python -m ictc_volth.charge_lock.short_training)
  dispersion           D3 dispersion as an analytic term: off the short-range head's labels, added back by the MD
  md                   ionic dynamics at fixed or programmed mu(t) or n(t): velocity Verlet, Langevin BAOAB
                       (python -m ictc_volth.charge_lock.md)

The combination used for MD: a lock of kind 'mpnn', which reads no H0, and a short-range head of kind 'mace' on
the H0 trunk's features. The lock of kind 'h0gnn' is an option.

Neighbour lists come from data.spinor_graph.periodic_radius_graph (vesin cell list, optional 'pme'
dependency) or from the caller (pairs=).
"""
from .boundary import Barrier, Boundary, DipoleLayer, Sheet, from_abacus, gate_reference
from .filling import FillFrame, FillingError
from .h_response import charged_hamiltonian, electron_potential, response_blocks, state_potential
from .lock import ChargeLock, LockFrame, forces, load_lock, plane_graph
from .short_range import ShortRange, energy_forces, load_short
from .slab_electrostatics import DEFAULT_NEIGHBOR_BACKEND, NEIGHBOR_BACKENDS, Slab, build_pairs, check_pairs, verify_pairs

__all__ = ["Barrier", "Boundary", "ChargeLock", "DEFAULT_NEIGHBOR_BACKEND", "DipoleLayer", "FillFrame", "FillingError", "LockFrame",
           "NEIGHBOR_BACKENDS", "Sheet", "ShortRange", "Slab", "build_pairs", "charged_hamiltonian", "check_pairs",
           "electron_potential", "energy_forces", "forces", "from_abacus", "gate_reference", "load_lock",
           "load_short", "plane_graph", "response_blocks", "state_potential", "verify_pairs"]
