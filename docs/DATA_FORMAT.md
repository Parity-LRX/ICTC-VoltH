# Data requirements and file format

English | [中文](DATA_FORMAT.zh-CN.md)

This document says which DFT data the training of ICTC-VoltH needs, where the files go, the shape and unit of every array, and what the
programs check when they read them. The procedure itself is in [SOP.md](SOP.md). Three frames of real data in this format are in
[examples/wse2](../examples/wse2/README.md).

Only a few places in the code read data, and this document follows them:

| Code | Reads |
|---|---|
| `ictc_volth/charge_lock/dft_labels.py` | the labels of the charge lock and the short-range head |
| `ictc_volth/charge_lock/boundary.py` | the electrostatic boundary, from the INPUT |
| `ictc_volth/charge_lock/theory.py` | the level of theory, from the INPUT, and its name |
| `ictc_volth/charge_lock/dispersion.py` | the dispersion parameters, from the INPUT |
| `scripts/train_h0.py` | the labels of the neutral Hamiltonian H0 |

Contents:

1. [Which step needs which data](#1-which-step-needs-which-data)
2. [The DFT calculations](#2-the-dft-calculations)
3. [Directory layout](#3-directory-layout)
4. [`tables/detail/<ID>.json`](#4-tablesdetailidjson)
5. [`tables/arrays/<ID>.npz`](#5-tablesarraysidnpz)
6. [`operators8/<ID>.npz` (H0 only)](#6-operators8idnpz-h0-only)
7. [Band labels (filling lock only, optional)](#7-band-labels-filling-lock-only-optional)
8. [Frames of a DFT trajectory (optional)](#8-frames-of-a-dft-trajectory-optional)
9. [Input files of the dynamics](#9-input-files-of-the-dynamics)
10. [Amount, coverage and split of the data](#10-amount-coverage-and-split-of-the-data)
11. [Checks before training](#11-checks-before-training)
12. [The most common mistakes](#12-the-most-common-mistakes)

---

## 1. Which step needs which data

| Data | H0 network | Charge lock | Short-range head | MD |
|---|:-:|:-:|:-:|:-:|
| Structure `x, c, Z` | required | required | required | initial structure |
| H(R) of the neutral state, atom pairs out to about 8 Å | required | | | |
| `q, mu, F, plane, cube` of at least three charge states | | required | required | |
| Total energy `E` of the same charge states | | required (the quadratic lock reads it without using it) | required | |
| INPUT file of the neutral state | | required | required | to make the boundary file |
| Bands of the neutral film on a dense k mesh, their weights on the atoms | | optional, filling lock | | |
| Frames of a DFT trajectory with one charge state each | | | optional, to evaluate and to choose the checkpoint | |

- H0 needs neutral single points only. The charge lock and the short-range head need at least three charge states of every structure: one with
  fewer electrons, the neutral one, and one with more.
- **Structures with a neutral point only belong in another data directory.** The lock and the short-range head read every training and
  validation structure of the directory when they start, and stop if a charge state is missing. `--materials` does not help, because
  it selects after reading.
- If all three trainings share a directory, every training and validation structure of the materials chosen for H0 needs its
  `operators8` file. Otherwise name the structures to use with `--train-ids` and `--holdout`.

## 2. The DFT calculations

The programs read ABACUS INPUT files (LCAO basis) directly. The boundary conditions follow the formulas of ABACUS 3.8.3. Another DFT code works as well, but you then have to write arrays of the same format, and an
equivalent INPUT from which the programs read the boundary and the level of theory.

### 2.1 Structure

- It must be a slab with its normal along c. Lattice vectors are rows, `a` and `b` lie in the xy plane, and `c = (0, 0, c_z)`. Anything
  else is refused.
- The atoms must be contiguous along c: the whole slab within one period, not half at the top and half at the bottom of the cell. In the
  plane the coordinates need not be folded into the cell.
- The vacuum must be thick enough: `c_z − slab thickness` must exceed the network's cutoff. That is 6 Å by default for the charge lock and
  the short-range head. A head that reads H0 features also needs more than H0's `cutoff + skin`, 8.5 Å by default. With room for the
  boundary elements, 15 Å or more is usual.
- Every atom must be more than 1 Å away from the ramp of the dipole correction, the compensating sheet and the barrier.
- All charge states of a structure must have exactly the same coordinates and cell.

### 2.2 Charge states

- `q` is the number of **extra electrons**: `q < 0` means electrons removed, `q > 0` electrons added. The net charge of the slab is `−q` (in e).
- Every structure has at least three points: the neutral one, one below it and one above. There may be any number of them, for example 11 for a
  wide range of the chemical potential. `q` rises strictly and holds an exact 0. The spacing may be uneven, the two sides may have different numbers
  of points, and the structures of one data set may have different sets. Set the number of electrons with `nelec = N0 + q`.
- Three points, `(q₋, 0, q₊)`, are the usual choice. More points resolve the curvature of `mu(q)` over the range, which the filling lock can follow. The
  quadratic lock cannot, because its `mu` is a straight line in `q`. For the same computing time one can, for example, give most structures three points and
  a few of them 7 or 11. The cost of a training step grows with the number of points.
- The responses of the potentials are taken between a point below and a point above the neutral one, paired from the inside outwards. If one side has
  fewer points, its outermost one is used again. For the quadratic lock, points at `±q` are advised. Otherwise the symmetric difference contains some of
  the second-order response.
- Choose the size by area. About 0.06 to 0.2 e per 100 Å² is a good range; the example frames have ±0.15 e in cells of 233 to 245 Å². With too little charge
  the force differences drown in the SCF error. The energies and potentials per electron are divided by the charge, and their error with them: an error
  of 1e-5 eV in the energy difference `E(q) − E(0)` is 1 meV at 0.01 e, but 0.07 meV at 0.15 e. Do not put the innermost points of a dense set closer to 0 than this allows.
  With too much charge, electrons may move into the vacuum or to the compensating sheet. Look at the planar average of the outermost points before they enter
  the data.
- The loss takes the plain mean of the squared errors over the points. The force differences grow with the charge, and if their errors do too, the
  outermost points of a wide range dominate it. If the errors near neutral matter more to you, add structures with a narrow range.
- If the range is much wider on one side, consider `--states neutral` for the short-range head. By default its label is the mean over the charge
  states, and an error of the lock that grows with the charge then shifts it.
- The charges that the dynamics will reach should lie within the trained range. Beyond it the model extrapolates.

### 2.3 Boundary parameters in the INPUT

`boundary.from_abacus` checks the following and refuses anything else:

| Parameter | Requirement |
|---|---|
| `efield_flag`, `dip_cor_flag`, `gate_flag` | all true |
| `efield_dir` | 2 |
| `efield_amp` | 0 (no external field) |
| `efield_pos_max`, `efield_pos_dec` | explicit numbers, not the −1 that lets ABACUS place them; `efield_pos_dec` above 0; their sum at most 1 |
| `zgate` | 0 to 1 |
| `block` with `block_down`, `block_up`, `block_height` | may be off. If on, write all of them (missing ones take ABACUS's defaults without a warning), `0 ≤ block_down < block_up ≤ 1` |
| `imp_sol` | must be off. The model's electrostatics has no implicit solvent |

Write one parameter per line, as ABACUS wants it. `block_height` is in Ry.

All charge states of a structure must have the same boundary parameters. The programs read only the neutral INPUT and cannot see a difference in
the charged ones. Different structures may have different boundaries: the boundary is read for every frame.

Placement: put the compensating sheet (`zgate`) in the vacuum on one side of the slab, the ramp of the dipole correction at the same
place, and let the barrier cover the sheet so that no electrons flow there. A set of values that worked (30 Å cell):

```text
efield_flag     1
dip_cor_flag    1
efield_dir      2
efield_amp      0
efield_pos_max  0.82
efield_pos_dec  0.08
gate_flag       1
zgate           0.82
block           1
block_down      0.76
block_up        0.88
block_height    0.2
imp_sol         0
```

### 2.4 Functional, dispersion, +U, spin

- The programs read the settings from the INPUT and build a name from them, such as `default+soc`, `pbe+d3_bj[…]` or
  `default+U[Z22:d=4.2][onsite_radius=3]`. Frames with the same name have the same level of theory. There is no fixed list: every combination
  gets its own name.
- One model can learn several levels at once, each with its own reference energies. Mix them only if you need to. One level for the whole
  data set is best.
- What the INPUT does not show is not checked, and you must keep it the same yourself: **pseudopotential files, orbital files, KPT files, the
  ABACUS version**. Without `dft_functional` the name is `default`, the functional of the pseudopotentials. Either write it in every INPUT of
  a data set or in none: `default` and `pbe` count as two levels even if the pseudopotentials are PBE.
- The H0 training does not read the INPUT. Frames with different functionals or different +U are mixed without a warning.
- If numerical settings such as the energy cutoff, the smearing or the k spacing differ within a data set, the programs print a `note:` and
  go on. Read these notes.
- Use D3(BJ) for the dispersion, and write all four parameters:

  ```text
  vdw_method d3_bj
  vdw_s6 1.0
  vdw_s8 0.7875
  vdw_a1 0.4289
  vdw_a2 4.4407
  ```

  The training of the short-range head then subtracts the dispersion with the analytic formula and the dynamics adds it back, so the network
  need not learn the long tail. If parameters are missing, or with D2, D3(0) or D4, or with the three-body term `vdw_abc`, the dispersion stays
  in the labels and the network learns only the part within its cutoff. The values above are those of PBE. Another functional needs others.
- With these parameters `vdw_cutoff_type` must be `radius` (ABACUS's default). The training of the short-range head refuses anything else.
- D3(BJ) with all parameters written is not part of the model's level of theory: frames with and without it can be trained together.
- `lspinorb` must agree with `soc` in the metadata.
- Energies and forces of collinear spin (`nspin 2`) can be used, but the filling lock does not take band labels with two spin channels, and
  the H0 network cannot be trained on them.

### 2.5 Smearing

- The filling lock fills its bands with the Fermi-Dirac distribution, so its labels need `smearing_method fd` and a `smearing_sigma` above
  0, in Ry (0.015 is assumed if it is not written). Do not use `smearing_sigma_temp`.
- One level of theory has one electronic temperature. Two values of `smearing_sigma` within a level are refused by the filling lock.
- The quadratic lock does not check the smearing method.
- For systems with a gap, use a small smearing such as 0.0015 Ry (20 meV). With 0.01 Ry (136 meV) the band edges are washed out.

### 2.6 What ABACUS has to write

| For | INPUT |
|---|---|
| forces | `cal_force 1` |
| the electrostatic potential on the real-space grid, `ElecStaticPot.cube` | `out_pot 2` |
| H(R) and S(R) (H0 training, bands on a dense mesh) | `out_mat_hs2 1` |
| the density matrix (for Mulliken populations, optional) | `out_dm1 1` |
| enough digits | `out_ndigits 12` |

- The charge lock learns the **differences** between charge states, only a few meV/Å, so the SCF must be tight. Good starting points are
  `scf_thr 1e-9` for small systems and `1e-7` for large ones. Check that the force differences no longer change with it.
- Use exactly the same energy cutoff, k points, basis and smearing for all charge states.
- Use only points whose SCF really converged. Leave the others out of the data set.

## 3. Directory layout

```text
<root>/
├── tables/
│   ├── detail/<ID>.json        one per structure: identity, split, where the INPUT is
│   └── arrays/<ID>.npz         one per structure: coordinates and labels of its charge states
├── operators8/<ID>.npz         H0 training only: blocks of the neutral Hamiltonian
├── bands/                      filling lock only, optional; any name, given on the command line
│   ├── <ID>_k6.npz             bands of the neutral film on a dense k mesh
│   └── <ID>_a6.npz             the weights of these levels on the atoms
└── inputs/<ID>/INPUT           the INPUT of the neutral state; keeping it here is advised
```

- `<ID>` is the stem of the file names: any string, unique within a data directory, the same for all files of a structure.
- The programs find the structures through `tables/detail/*.json`. All three trainings skip structures whose split is neither `train` nor
  `validation`. Naming such a structure in `--train-ids` or `--holdout` of the H0 training is an error.
- The training of the lock needs at least one `validation` structure.
- Extra keys in the npz files are ignored.

## 4. `tables/detail/<ID>.json`

```json
{
  "id": "W001",
  "meta": {"material": "WSe2", "split": "train", "soc": false, "natoms": 75},
  "points": [
    {"state": "m", "point": "raw/W001/m"},
    {"state": "z", "point": "inputs/W001/INPUT"},
    {"state": "p", "point": "raw/W001/p"}
  ]
}
```

| Field | Requirement |
|---|---|
| `id` | the same as the file name |
| `meta.material` | a name of your choice. `--materials` selects by it, and errors are grouped by it |
| `meta.split` | `train`, `validation` or `test` |
| `meta.soc` | boolean, in agreement with `lspinorb` in the INPUT |
| `meta.natoms` | number of atoms, in agreement with the arrays |
| `meta.family` | optional, the name of a family of structures, recorded only |
| `points` | at least the entry with `"state": "z"` (neutral). `point` is the INPUT file or its folder, absolute or relative to `<root>` |

**The INPUT of the neutral state must be readable**: the boundary and the level of theory come from it. If the original path does not exist on
another machine, give `--mirror <directory>`, and the programs read `<directory>/<ID>/INPUT`. The H0 training does not read the INPUT, so
`points` may be left out if you train H0 only.

## 5. `tables/arrays/<ID>.npz`

`n` is the number of atoms and `m` the number of charge states, at least 3, in the order of rising `q`. Store floating-point arrays as `float64` and
`cube` as `complex128`: `mu` is checked to 1e-9 eV on reading. All keys of the table are needed, except `nelec` where the table says so.

| Key | Shape | Unit | Meaning |
|---|---|---|---|
| `x` | (n, 3) | Å | Cartesian coordinates, contiguous along c |
| `c` | (3, 3) | Å | cell, vectors as rows, `c = (0, 0, c_z)` |
| `Z` | (n,) | | atomic numbers, integers, in the order of the STRU |
| `q` | (m,) | e | extra electrons, rising, one of them exactly 0 |
| `nelec` | (m,) | e | total number of valence electrons. Needed for a frame with a `_k6.npz` file, where `nelec` less its value at `q = 0` must equal `q` to 1e-6, and by `scripts/charged_bands.py` |
| `E` | (m,) | eV | total energy of the cell, ABACUS's `FINAL_ETOT_IS`, without any correction |
| `F` | (m, n, 3) | eV/Å | forces, ABACUS's `TOTAL-FORCE`, without subtracting the mean |
| `fermi` | (m,) | eV | Fermi level, on ABACUS's own zero |
| `plane` | (m, n_z) | eV | planar average of the electrostatic potential energy, see 5.1 |
| `mu` | (m,) | eV | Fermi level from the gate reference, see 5.2 |
| `cube` | (m, n_G) complex | eV | low Fourier coefficients of the electrostatic potential energy, see 5.3 |
| `k` | (n_G, 3) | | integer reciprocal-lattice indices of the entries of `cube` |

The H0 training reads only `x`, `c` and `Z` from this file.

### 5.1 `plane`: planar average of the potential energy

Average the grid of `ElecStaticPot.cube` over the xy plane. It is the **potential energy of an electron**, negative at the ions. The cube is in
Ry: multiply by 13.605693122994 for eV. Plane `j` is at the height `j · c_z / n_z`, the grid starts at the origin. Keep the barrier, do not
subtract it.

### 5.2 `mu`: the Fermi level from the gate reference

```text
mu = E_F − V_gate
```

`V_gate` is the mean electrostatic potential energy of an electron at the compensating sheet: the potential is extrapolated linearly from the two
planes on each side of the sheet, the two results are averaged, and the barrier at that place is subtracted. **Use the function of the package
rather than your own**, since the value is recomputed on reading and compared to 1e-9 eV:

```python
from ictc_volth.charge_lock import boundary as bd

c_z = float(c[2, 2])                                    # length of the cell along c, Å
b = bd.from_abacus("inputs/W001/INPUT", c_z)
v_gate = [bd.gate_reference(p, c_z, b) for p in plane]
mu = fermi - v_gate
```

The Fermi level has a trap. With a gap and a small smearing, a whole range of positions in the gap gives the right number of electrons for the
neutral state within rounding. ABACUS prints the place where its bisection stopped, which can be off by hundreds of meV. In that case compute it
again from the levels, and store the new `fermi` together with the new `mu`:

```python
from ictc_volth.charge_lock.dft_labels import neutral, neutral_levels

# band (k points, levels): eV, on the zero of fermi and plane; wk: weights of the k points
# n_electrons: valence electrons of the neutral cell; T: smearing, eV (Fermi-Dirac)
per_level = 1 if spinor else 2                          # spinor: with SOC or noncollinear spin
wk = wk / wk.sum()
fermi[neutral(q)] = band[0, 0] - float(neutral_levels(band, wk, n_electrons, per_level, T)[0][0])
mu = fermi - v_gate
```

In the charged states the Fermi level normally lies in a band and the printed value is usable. Check it the same way, with the levels and the number
of electrons of that state.

### 5.3 `cube` and `k`: the smooth part of the potential

Take the forward-normalised Fourier transform of the grid in eV and keep the small nonzero wave vectors:

```python
import numpy as np

# V[ix, iy, iz]: the grid of one charge state, eV; c: the cell, Å, vectors as rows
V_G = np.fft.fftn(V, norm="forward")                                                   # V(r) = Σ V_G exp(iG·r)
index = np.stack(np.meshgrid(*(np.fft.fftfreq(n, 1 / n) for n in V.shape), indexing="ij"), -1).round().astype(int)
G = 2 * np.pi * index @ np.linalg.inv(c).T * 0.529177210903                             # 1/bohr
keep = (np.linalg.norm(G, axis=-1) > 0) & (np.linalg.norm(G, axis=-1) <= 0.6)
k, cube_state = index[keep], V_G[keep]
```

This keeps all integer indices with `0 < |G| ≤ 0.6 bohr⁻¹`, both `+G` and `−G`. Do this for every charge state
on the same grid: `cube` is the stack of the `cube_state` in the order of `q`, and `k` is stored once. `k` holds signed
integers (−1, not N − 1). At least one entry must have a nonzero in-plane part, or the training of the lock stops; for a very small cell raise the limit. `check_data.py` compares
the entries `(0, 0, l)` with `plane`; the others are not checked. The charge lock uses only the entries whose in-plane part
is not zero. The others do no harm.

## 6. `operators8/<ID>.npz` (H0 only)

The neutral H, stored as blocks of atom pairs. The 8 in the name is historical: `--cutoff` of the training decides the reach.

`M` is the total number of spatial orbitals, `B` the number of stored pairs, `s` the spin factor, 1 without and 2 with SOC, and `w_i` the number
of spatial orbitals of atom i.

| Key | Shape | Meaning |
|---|---|---|
| `version` | scalar | must be `"abacus-local-8-v1"` |
| `id` | scalar | the same as the file name |
| `spin` | scalar | 1 or 2, must equal `1 + soc` |
| `widths` | (n,) | the number of spatial orbitals `w_i` of every atom |
| `qn` | (M, 3) | `(l, zeta, m)` of every orbital, `zeta` from 1 |
| `i`, `j` | (B,) | the atom pair, counted from 0 in the order of `arrays` |
| `shift` | (B, 3) | integer translation R. The displacement is `x_j + R·c − x_i`, with the `x` of `arrays` |
| `start` | (B + 1,) | where each block starts, `start[0] = 0`, `start[b+1] − start[b] = w_i · w_j` |
| `H0` | (start[−1] · s²,) | all blocks, each flattened by rows, one after another, eV. Block b starts at `start[b] · s²` |

Rules:

- **Order of the orbitals**: within an atom by `l`, then by `zeta`, then by `m = 0, 1, −1, 2, −2, …`, up to f (`l = 3`). This is ABACUS's
  order and sign convention. Do not multiply the matrix elements by any sign.
- **One basis set per element**, also across materials that are trained together. Different numbers of shells are refused. Two orbital sets with
  equal numbers of shells but different radii cannot be detected, so compare the orbital files yourself.
- **With SOC**, a block holds all spin-up orbitals first and then all spin-down orbitals, is `2w_i × 2w_j` large and complex. ABACUS's own files
  interleave the spins, and the conversion has to reorder them.
- **One of each Hermitian pair is enough**. The program makes the other one. If both are stored they must satisfy
  `H(j,i,−R)† = H(i,j,R)` to 1e-5 eV. Diagonal blocks (`i = j, R = 0`) must be Hermitian themselves.
- **The pairs must be complete**: every pair within `--cutoff` (8 Å by default), all periodic images and every atom with itself included, even
  pairs whose elements are all zero. Pairs beyond the cutoff may stay. The program cuts them and writes in `labels_cut` how much was lost.
- ABACUS folds atoms that lie outside the cell back into it, so its translations may not match `x`. If atom i of ABACUS's cell
  sits at `x_i − t_i·c`, with integers `t_i`, then `shift = R_ABACUS + t_i − t_j`.

**The zero of energy.** The zero of H is arbitrary: `H + a·S` has the same levels shifted by `a`. All data need the same convention, otherwise there is nothing
definite to learn. `V_gate` is that of the neutral state, see 5.2. Two choices have been used:

| Choice | Formula | For |
|---|---|---|
| aligned to the gate | `H0 = 13.605693122994 · H_raw[Ry] − V_gate · S` | one material, vacuum levels of the two sides close to each other |
| smooth electrostatic potential subtracted as well | `H0 = H − B − ½(φ_i + φ_j)·S` | strongly polar films whose dipoles differ a lot, such as water/oxide interfaces |

In the second, `B` is the matrix of the barrier in the orbitals, and `φ_i` is the DFT electrostatic potential energy at nucleus i after
smoothing with a Gaussian of 1 Å, without the barrier and the dipole ramp. When water molecules turn, the levels of the whole film can move
by several eV, which no local environment shows. That is why this part is subtracted. With the second choice it has to be added back
before bands are read out (SOP, section 10.4).

A useful key that the training does not read is `S`, the overlap matrix in the same blocks and the same order as `H0`, without spin. The offline bands need it. `H0`
and `S` may be stored in single precision, which halves the files.

## 7. Band labels (filling lock only, optional)

Strongly advised for systems with a gap. These two files are labels of the training only; the dynamics diagonalizes nothing. To make them,
diagonalize H(R) and S(R) of the neutral state on a denser k mesh, with `H(k) = Σ_R exp(2πi k·R) H(R)` and the same for S. No new DFT calculation is
needed. The two files are independent: either option can be given alone.

`<bands>/<ID>_k6.npz` (`--bands <bands>` on the command line):

| Key | Shape | Meaning |
|---|---|---|
| `band` | (n_k, levels) | levels, eV. Any zero, but the same for all k points. More levels than are occupied |
| `weight` | (n_k,) | weights of the k points, sum 1 to 1e-9. Normalise weights copied with four decimals from an output file |

They serve two purposes. They give the DFT gap: a filling lock trained from scratch starts at the median gap of the training frames. And they
give the change of the chemical potential with charge at a low temperature.

`<atoms>/<ID>_a6.npz` (`--atoms <atoms>` on the command line):

| Key | Shape | Meaning |
|---|---|---|
| `e` | (L,) | levels, eV, from the neutral Fermi level |
| `w` | (L,) | how many electrons the level holds: the k weight times 2 (times 1 with SOC or noncollinear spin) |
| `mulliken` | (L, n) | Mulliken weights of the level on the atoms: the sum of `Re(C_a* (S C)_a)` over the orbitals a of the atom, both spins included, with `C† S C = 1`. Every row sums to 1 |
| `Z` | (n,) | atomic numbers, as in `arrays` |
| `T0` | scalar | optional. The smearing with which the neutral Fermi level was computed, eV, within 1e-6 of the INPUT's |

Only levels near the Fermi level and the band edges are needed, but the window must be wide enough: on both sides it has to go at least 8
smearing widths beyond the Fermi levels with the smallest and the largest `q`. At a smearing of 0.01 Ry this margin is 1.1 eV, and 2.5 eV on each side of
the Fermi level is usually enough. Both options may name the same directory. A frame without a file only lacks that label. It is an error only if the
option is given and no training frame has a file. The `k6` and `a6` in the names are fixed, whatever the mesh.

How dense the mesh has to be: a spacing of about 0.07 Å⁻¹ in the plane is enough. As a test, let the mesh contain the k points of the original
calculation, and compare the levels there with ABACUS's output.

## 8. Frames of a DFT trajectory (optional)

The training of the short-range head can evaluate the whole model on a piece of a DFT trajectory (`--aimd <directory> --aimd-boundary <ID>`).
The files are named `A*.npz`, each with one charge state:

| Key | Shape | Unit |
|---|---|---|
| `x`, `c`, `Z` | as in section 5 | Å |
| `E` | scalar | eV |
| `F` | (n, 3) | eV/Å |
| `q` | scalar | e, extra electrons |
| `mu` | scalar | eV, from the gate reference |

The boundary, the level of theory and the dispersion are those of the structure named by `--aimd-boundary`, and the cell must be the same. These
frames take part in the choice of `best.pt`.

## 9. Input files of the dynamics

**Initial structure** `init.npz`: `x` (n, 3) in Å, `c` (3, 3) in Å, `Z` (n,), optionally `v` (n, 3) in Å/fs. Without `v`, give `--T0` on the
command line. If both are given, `--T0` is used. To continue a run, use its `state.npz` as the initial file, without `--T0`.

**Boundary** `boundary.json`: lengths in Å, energies in eV.

```json
{
  "units": "angstrom, eV",
  "dipole": {"z_A": 24.6, "width_A": 2.4},
  "sheets": [{"z_A": 24.6, "share": 1.0, "width_A": 0.0}],
  "barriers": [[[22.8, 0.0], [24.0, 1.3606], [25.2, 2.7211], [25.2, 1.3606], [26.4, 0.0]]],
  "mu_ref": "gate"
}
```

These are the parameters of section 2.3 in a 30 Å cell, rounded. `barriers` are polylines; the same height written twice is a step. Do not write the
file by hand, let the package make it:

```python
from ictc_volth.charge_lock import boundary as bd
bd.from_abacus("inputs/W001/INPUT", c_z).save("boundary.json")
```

The boundary must be placed as in the training data, so that `mu` has the same zero.

## 10. Amount, coverage and split of the data

- For films of one material, start with about 100 structures. Interfaces with varying composition, adsorbates or water layers need several
  hundred at least.
- Every element and every level of theory to be used must occur in the training set. Elements never seen are refused.
- The structures must cover what the dynamics will reach: frames from MD at raised temperatures, random displacements, stretched and compressed
  layer distances, in-plane strain, different bonding, defects. The model has no separate short-range repulsion, so the forces between atoms
  that come very close have to be learned from data. Include some clearly compressed configurations.
- Frames with small displacements around equilibrium are easy to fit. With these alone, the dynamics is unreliable as soon as it leaves
  equilibrium.
- Without dispersion in the DFT, layered materials have almost no attraction between the layers and fall apart in the dynamics. Use dispersion for
  layered systems and interfaces.

Split:

- `validation` serves to choose checkpoints and, for H0, to lower the learning rate. `test` is sealed: the training code never opens its arrays.
- Put frames of one trajectory, one parent structure or one scan into the same split, otherwise the validation error is too low.
- For interfaces, hold out whole surfaces or whole kinds of water layers. Only then does the validation error measure extrapolation.

## 11. Checks before training

Run this once the data are written. It reads all training and validation frames with the checks of the programs, adds some physical checks,
and needs no GPU:

```bash
python scripts/check_data.py --root /path/to/data --bands /path/to/data/bands --atoms /path/to/data/bands \
    --orbitals W=W.orb Se=Se.orb
```

- Leave out what you do not have. `--bands` and `--atoms` are for the filling lock only. With the ABACUS orbital files in `--orbitals`, S is computed again and compared with
  the stored one element by element.
- Frames with an `operators8` file get the checks of the H0 training: basis, complete pairs, Hermitian blocks. Give `--cutoff` if it is not 8 Å.
- Add `--mirror` if the INPUT files are elsewhere. For a short-range head without H0 features `--vacuum 6` is enough.
- `no problems found` covers what was there to check. In the output, look at the numbers of frames with H0, S and band labels, the names of the levels of theory, the lines with `note:`, the dispersion parameters, the
  electronic temperature, and the last line.
- Data with a neutral point only (H0 alone) cannot be checked with it.

On reading, the programs check the order of the charge states, that `mu` follows from `plane` and the boundary, the SOC flag, the distance of the
atoms from the boundary elements, the cell and the number of atoms. The script also checks the shapes of the arrays, the thickness of the vacuum, the
band labels, `cube` against `plane`, that `mu` does not fall with more electrons, and that the slope of the energy between two states lies between their `mu`,
with a margin of 0.05 eV and an error of 1e-4 eV in the energies.

The H0 training checks its own labels. Try it with one or two updates first:

```bash
python scripts/train_h0.py --root /path/to/data --materials WSe2 --stop-after 2 --out /tmp/h0_try
```

It checks for every frame that H is Hermitian, that the pairs are complete and that the basis is the same, and for a few frames that the
prediction follows rotations and inversion. In the output, look at `label_partners_eV` (should be close to 0; if only one of each Hermitian pair is
stored it tests the diagonal blocks only) and `labels_cut` (the share lost beyond the cutoff).

Four physical checks. The script above makes the second and the third, the first and the fourth are up to you:

1. **Levels**: diagonalize the stored H0 and S at the original k points. The levels should agree with ABACUS's output to 1 meV, once ABACUS's
   levels are put on the zero of H0 (minus `V_gate` of the neutral state for labels aligned to the gate). With the second choice of section 6, do this
   before `B` and `φ` are subtracted. This finds wrong
   units and zeros, missing blocks, a wrong spin order, and H0 and S that were treated differently.
2. **Order and signs of the orbitals**: the first check cannot see them, because the levels do not change if H0 and S are wrong in the same way.
   Recompute S from the orbital files and the coordinates and compare it with the stored S element by element (`--orbitals` of the script).
3. **Energy and chemical potential**: the slope `ΔE / Δq` between neighbouring charge states should lie between their `mu`. This finds a wrong sign
   of `q` and a wrong unit of `plane`.
4. **Field**: in the vacuum on the side of the compensating sheet, the slope of the planar potential should change with charge by the field of
   the compensating charge.

## 12. The most common mistakes

| Mistake | Consequence | How to find it |
|---|---|---|
| `q` taken as the net charge, with the opposite sign | no error on reading, all learned responses have the wrong sign | `mu` should rise with `q`; with band labels: `do not follow the charge states` |
| cube left in Ry | the potentials and `mu` are wrong, no error on reading | `check_data.py`: the slope of the energy, and `cube` against `plane` |
| ABACUS's printed neutral Fermi level used for a system with a gap | random errors of hundreds of meV in `mu` | recompute it as in 5.2 and compare |
| different smearing, k points or energy cutoff in the charge states of a structure | numerical errors in the force differences | compare the INPUT files |
| atoms across the cell's boundary along c | the training stops at its start because the vacuum is too thin | the vacuum check of `check_data.py`; shift the slab so that it is contiguous |
| `shift` not recomputed from `x` | the H0 training stops with `the labels' pairs are not the pairs within` | compute the translations again from `x` |
| with SOC, the interleaved spins not reordered | a large error that does not fall | check 1 of section 11 |
| wrong order or signs of the orbitals | the error does not fall, or the predicted H does not fit the right S | check 2 of section 11 |
| two orbital files for one element | `has two basis sets` if the numbers of shells differ, otherwise no warning | compare the orbital files |
| some frames have a neutral point only | the lock and the short-range head stop with `KeyError` or `needed: rising, one of them zero, at least one below it and one above` | put them into another data directory |
| frames with and without dispersion mixed | no problem with all D3(BJ) parameters written, otherwise two levels of theory | look at the levels that the check prints |
| neighbouring frames of a training trajectory in the validation set | the validation error is too low | split by trajectory or parent structure |
