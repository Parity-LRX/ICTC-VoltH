# ICTC-VoltH: operating procedure

English | [中文](SOP.zh-CN.md)

From DFT data to constant-potential molecular dynamics and on to the electronic structure of charged systems, step by step.
How the data have to be prepared is described in [DATA_FORMAT.md](DATA_FORMAT.md).
To see the whole procedure first, run [examples/wse2](../examples/wse2/README.md) with the three frames that come with the repository. It takes
about ten minutes on one GPU.

Contents:

0. [Overview](#0-overview)
1. [Conventions: symbols, units, terms](#1-conventions-symbols-units-terms)
2. [Installation](#2-installation)
3. [Before you start](#3-before-you-start)
4. [Step 1: prepare and check the data](#4-step-1-prepare-and-check-the-data)
5. [Step 2: train H0](#5-step-2-train-h0)
6. [Step 3: train the charge lock](#6-step-3-train-the-charge-lock)
7. [Step 4: train the short-range head](#7-step-4-train-the-short-range-head)
8. [Step 5: molecular dynamics](#8-step-5-molecular-dynamics)
9. [Step 6: check and analyse the trajectories](#9-step-6-check-and-analyse-the-trajectories)
10. [Step 7: read out the electronic structure offline](#10-step-7-read-out-the-electronic-structure-offline)
11. [Acceptance checklist](#11-acceptance-checklist)
12. [Error messages](#12-error-messages)
13. [Scope](#13-scope)
14. [Appendix: all command-line options](#14-appendix-all-command-line-options)

---

## 0. Overview

The framework consists of three models that are trained separately:

| Model | Input | Output | Training |
|---|---|---|---|
| **H0 network** | structure | the Hamiltonian matrix of the neutral state; its internal features feed the short-range head | `scripts/train_h0.py` |
| **Charge lock** | structure + number of extra electrons | what the extra electrons change: energy, forces, chemical potential, charge distribution and electrostatic potential | `python -m ictc_volth.charge_lock.training` |
| **Short-range head** | structure + H0 features | short-range energy and forces that do not depend on the charge | `python -m ictc_volth.charge_lock.short_training` |

What depends on what:

```text
DFT (three or more charge states of every structure)
   │
   ├─ neutral H(R) ──────────────→ ① H0 network ──features──┐
   │                                   │                     │
   ├─ E, F, mu, potentials ─────→ ② charge lock ────────→ ③ short-range head ──→ ④ constant-potential MD ──→ ⑤ analysis
   │  of all charge states             │                                             │
   └─ neutral INPUT ─→ boundary        └────── potential + H0 ──→ ⑥ H(n): bands, Fermi level (offline)
```

- ① and ② do not depend on each other and can be trained at the same time. ③ needs both.
- The energy of the dynamics is

  ```text
  E(x, n) = E_sr(x) + [L(x, n) − L(x, 0)] + E_lr(x) + D3(x)
  ```

  `E_sr` is the short-range head. `L` is the charge lock, of which only the change with the extra electrons is used. `E_lr` is the smooth
  long-range electrostatics of the lock's neutral charges and dipoles. `D3` is the analytic dispersion: the term that the training of the
  short-range head took off the labels is added back automatically. `--dispersion` sets another one.
- The dynamics uses only the features of the H0 network and **never diagonalizes a Hamiltonian**. Bands are computed afterwards, offline, for
  selected frames.

## 1. Conventions: symbols, units, terms

Units: length Å, time fs, energy eV, force eV/Å, charge e, temperature K.

| Symbol | Meaning |
|---|---|
| `n` (`q` in the data) | the number of **extra electrons** in the cell. `n > 0`: electrons added, `n < 0`: electrons removed. The net charge is `−n` |
| `mu` | the chemical potential of the electrons from the gate reference, `mu = E_F − V_gate`. Usually a few eV below zero |
| electrode potential | goes the other way: a lower `mu` is a higher electrode potential and means fewer electrons |

- `mu` is not a potential against the standard hydrogen electrode. The two differ by a constant, which has to be calibrated with a reference
  system in the same boundary setup.
- The `mu` of two calculations can be compared directly only if the boundary is placed in the same way (compensating sheet, dipole
  correction, barrier).

| Term | Meaning |
|---|---|
| charge lock | the model that decides how the extra electrons distribute and how the energy and the chemical potential change. There are two modes |
| quadratic lock | the default mode. The energy is quadratic in `n`, `mu` is linear in `n`. Suited to metallic films |
| filling lock | with `--filling`. Every atom has two bands to fill, and `mu` rises steeply across a gap. Also called band-filling equilibration (BFE) |
| short-range head | the short-range energy model. `--kind mace` is recommended |
| level of theory | the combination of functional, +U and spin, recognised from the INPUT, see section 2.4 of DATA_FORMAT |
| boundary | the positions of the compensating sheet, the dipole correction and the barrier. An input, not a fitted parameter |

**Which lock to use:**

| System | Lock |
|---|---|
| a metal, or charges for which the Fermi level never meets a gap | either. The quadratic lock is faster |
| semiconductor, insulator, oxide/water interface, or if in doubt | filling lock |
| charging plateaus are wanted | filling lock |

## 2. Installation

### 2.1 Hardware

- Training and dynamics need an NVIDIA GPU and Linux. A CPU can run tests and small examples but is too slow for production.
- The fast kernels of the H0 training need compute capability 8 or higher (A100, RTX 4090, H100 and so on).

### 2.2 Steps

```bash
git clone https://github.com/Parity-LRX/ICTC-VoltH.git
```

```bash
cd ICTC-VoltH
```

Install the PyTorch that fits your CUDA first, then this package:

```bash
pip install -e '.[h0,md,pme,test]'
```

Keep the clone: the programs in `scripts/` are run from it and are not installed by pip.

The MACE short-range head needs the library ICTC-O3-HP (Python package `mace_ictc`). The tested commit is `3f00c6b`:

```bash
git clone https://github.com/Parity-LRX/ICTC-O3-HP.git ../ICTC-O3-HP
```

```bash
git -C ../ICTC-O3-HP checkout 3f00c6b
```

```bash
pip install -e '../ICTC-O3-HP[hp,train]'
```

| Component | Needed for |
|---|---|
| `ase` (`[md]`) | MD |
| `vesin[torch]`, 0.6.1 or later, below 0.7 (`[pme]`) | the default neighbour list, used almost everywhere |
| `pyscf`, `pytest`, `scipy` (`[test]`) | the tests |
| `scipy`, `triton`, `ninja` (`[h0]`) | H0 training; fast kernels |
| CUDA toolkit, C++ compiler | the fast kernels, compiled at their first use |

The package needs Python 3.10 and torch 2.4 or later, the MACE short-range head (also in the example) torch 2.7 or later and e3nn below 0.6. A set of versions that was tested: Python 3.11, torch 2.7.1+cu128, numpy 2.4.4, e3nn 0.5.6, opt-einsum-fx 0.1.4, ase 3.28.0, triton 3.3.1,
scipy 1.17.1, vesin 0.6.3, CUDA toolkit 12.4.

### 2.3 Environment variables

Best set in the job script:

```bash
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export CUDA_HOME=/path/to/cuda-12.4 PATH=/path/to/cuda-12.4/bin:$PATH
export TORCH_CUDA_ARCH_LIST=8.0
export NVIDIA_TF32_OVERRIDE=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MACE_USE_CUEQ_CG=0
export CACHE=/path/to/kernel_cache
export XDG_CACHE_HOME=$CACHE TORCH_EXTENSIONS_DIR=$CACHE/extensions TRITON_CACHE_DIR=$CACHE/triton
export FSCETP_ICTD_CACHE_DIR=$CACHE/ictd ICTD_DOUBLE_COVER_CACHE_DIR=$CACHE/ictd2 CUDA_CACHE_PATH=$CACHE/cuda
```

- `TORCH_CUDA_ARCH_LIST`: 8.0 for an A100, 8.9 for an RTX 4090, 9.0 for an H100.
- The cache directories keep the compiled kernels and tables (`FSCETP_ICTD_CACHE_DIR` those of `mace_ictc`). The first start takes some minutes, later
  ones reuse them.
- Do not enable TF32. The networks are checked against the ordinary rounding of single precision, and TF32 makes the errors orders of magnitude
  larger.

### 2.4 Check the installation

```bash
python -c "import ictc_volth, mace_ictc.hp, vesin_torch, triton, scipy, torch; print(torch.__version__, torch.cuda.is_available())"
```

```bash
python -m pytest tests -q
```

Run the tests on a node with a GPU and with the `[test]` packages installed. Some tests are skipped where their hardware or optional library is missing.

## 3. Before you start

A few habits avoid most repeated work:

1. **Run from a snapshot of the code, not from a repository you are editing.** The checkpoints record a fingerprint of the code that trained
   them, and after a change their results have to be compared again on loading.

   ```bash
   mkdir -p /work/code_v1 && git archive HEAD | tar -x -C /work/code_v1
   ```

   Then set `PYTHONPATH=/work/code_v1` and note `git rev-parse HEAD`. Leave the repository before you run anything (`cd /work/runs`, for
   example): `python -m` and `torchrun -m` prefer the code in the current directory, so inside the repository they would not use the snapshot.
2. **Write down three things before submitting a training**: the commit of the code, whether it starts from scratch or continues, and which data
   with how many frames.
3. **Use a new output directory for every run.** Do not create `--out` beforehand and do not write the job's log into it: the lock, the
   short-range head and the dynamics refuse a directory that exists.
4. **Small first.** Make sure that a run starts, fits into memory and passes its checks before you submit a long job. H0 and the lock have
   `--stop-after`. For the short-range head use `--epochs 1 --eval-every 1` with another `--out`; `--h0-cache` can be shared. For the dynamics
   use a small `--steps`.
5. **A lock and a short-range head belong together.** The head remembers the sha256 of its lock, so another lock needs a newly trained
   head. Do not overwrite a lock file with another one.

The examples below use these paths:

```bash
export DATA=/work/data RUNS=/work/runs CODE=/work/code_v1 PYTHONPATH=/work/code_v1
```

`/work`, `W001`, `WSe2`, `TiO2_water` and the orbital files `W.orb` and `Se.orb` stand for your own paths, structures, materials and files. Create `$RUNS`
beforehand. In a job script, set the variables of section 2.3 and these paths, change to `$RUNS`, and start the command.

## 4. Step 1: prepare and check the data

1. Do the DFT calculations as in section 2 of [DATA_FORMAT.md](DATA_FORMAT.md), at least three charge states per structure.
2. Convert them into the files of sections 3 to 7. The conversion depends on your DFT directories, and the repository has no script for it.
3. Run the check, explained in section 11 of DATA_FORMAT:

   ```bash
   python $CODE/scripts/check_data.py --root $DATA --bands $DATA/bands --atoms $DATA/bands --orbitals W=W.orb Se=Se.orb
   ```

Leave out `--bands`, `--atoms` or `--orbitals` if you do not have these files.

**Passed if**: the last line is `no problems found`; the levels of theory are the expected ones; every frame that should have H0, S and band labels was
counted. The script does not diagonalize anything: check once yourself that the levels of H0 and S agree with ABACUS to 1 meV (section 11 of
DATA_FORMAT).

## 5. Step 2: train H0

### 5.1 A short trial

```bash
python -u $CODE/scripts/train_h0.py --root $DATA --materials WSe2 \
    --stop-after 2 --out $RUNS/h0_try
```

Look at three things:

- whether all `checks` at the start pass. Nothing is written before they do, so after a failure there is only the screen output.
- `labels_cut`, present if labels reach beyond the cutoff: the share that is lost.
- `peak_GB` in `update`: whether the GPU memory is enough. `gpu_GB` in `frames` is only the memory taken before the training starts.

### 5.2 The training

```bash
python -u $CODE/scripts/train_h0.py --root $DATA --materials WSe2 \
    --epochs 1500 --out $RUNS/h0
```

For large data sets, hundreds of frames with hundreds of atoms, keep the labels in main memory and shorten the learning-rate schedule
accordingly:

```bash
python -u $CODE/scripts/train_h0.py --root $DATA --materials TiO2_water \
    --epochs 500 --plateau-updates 10000 4000 1000 --warmup-epochs 2.5 --score-every 5 \
    --labels-in memory --out $RUNS/h0
```

- One update uses one frame, so an epoch has as many updates as there are training frames. A total of 100,000 to 200,000 updates is a good
  target; choose `--epochs` from that.
- The H0 training runs in one process on one GPU.
- `--materials` takes several names **separated by spaces** (the option of the same name of the lock and the short-range head wants commas), if
  every element has only one basis set. Frames with and without SOC cannot be mixed: choose with `--soc yes` or `--soc no`.

### 5.3 Important options

| Option | Default | Meaning |
|---|---|---|
| `--cutoff` | 8 Å | the reach of H0, about the sum of the two largest orbital radii: 8 Å for orbitals of 8 bohr, 10.6 Å for 10 bohr. The labels must reach that far. Matrix elements beyond it are left out |
| `--epochs` | 1000 | see above |
| `--peak-lr` | 2e-3 2e-3 | peak learning rates of the backbone and the readout head |
| `--schedule` | plateau | halves the rates when the smoothed validation error stops falling |
| `--patience` / `--cooldown` / `--ema` | 100 / 40 / 0.1 | the waiting time, the pause after a drop and the smoothing of the plateau rule, in epochs |
| `--plateau-updates` | off | the same three in updates (`10000 4000 1000`), in place of the options above. Use it if there are many frames: an epoch is then many updates |
| `--factor` | 0.5 | the factor of each drop. 0.7 is gentler |
| `--blocks` | 8192 | so many shell blocks per update, or a share of each frame's blocks (`0.04` is 4 %, at least 8192). The draw is weighted so that its mean is the loss over the full matrix |
| `--labels-in` | gpu | `memory` if the labels do not fit on the GPU. The result is the same |
| `--holdout` | the validation split | the frames that are held out and scored |

Leave the other options at their defaults. `--norm shared`, `--node-fade 0.8` and `--whole-grids` make the features change smoothly when atoms
approach or leave. The dynamics needs that to be stable, so do not turn them off.

With f orbitals in the basis, the blocks on the atoms need angular ranks that the network's self loops cannot carry (5 and 6, with the trunk's default largest degree of 4). `--onsite-sums`, on by
default, takes them from sums over the neighbours. With that trunk nothing is added without f orbitals. Checkpoints trained without it keep working, and a resumed run
keeps its checkpoint's setting.

Memory: the label of a directed atom pair takes `4w²` bytes (without SOC) or `32w²` bytes (with SOC). `w` is the same for all atoms: for each l from
0 to 3 take the largest number of shells among the elements, at least 1, times 2l+1, and add up. With `w = 27` that is about 3 kB and 23 kB.

### 5.4 Output

| File | Content |
|---|---|
| `last.pt` | the complete state at the last scoring, to resume from |
| `best.pt` | the model with the lowest validation error (training error if nothing is held out). **Use this one for the short-range head** |
| `final.pt` | the model at the end. Not written by a run that `--stop-after` ended |
| `manifest.json` | the full record of data, network and code |
| `log.jsonl` | one event per line: `checks`, `frames`, `score`, `epoch`, `update` and others |

To follow the progress:

```bash
grep '"score"' $RUNS/h0/log.jsonl | tail -3
```

### 5.5 Resuming

The same command with the same options, plus `--resume`:

```bash
python -u $CODE/scripts/train_h0.py --root $DATA --materials WSe2 \
    --epochs 1500 --resume $RUNS/h0/last.pt --out $RUNS/h0
```

With the default plateau schedule, `--epochs` may be larger than before, to train further. `--labels-in`, `--stop-after` and `--check-frames`
may change as well. All other options, the code snapshot and the versions of torch and numpy must be the same, otherwise the run is refused.
After a crash, `log.jsonl` can hold some events twice.

### 5.6 Is it good?

- An rms error of the matrix elements of a few meV on the validation set is normal.
- Small errors of the matrix elements do not guarantee good bands. If you want the electronic structure, take a few validation structures,
  diagonalize the predicted H0 with the DFT's S, and compare the bands with the DFT's. `scripts/predict_h0.py` predicts one frame and reports
  its difference from the label, see section 10.

## 6. Step 3: train the charge lock

The lock does not depend on H0. It uses only the labels of the charge states.

### 6.1 Filling lock

```bash
torchrun --standalone --nproc_per_node=4 -m -- ictc_volth.charge_lock.training \
    --root $DATA --out $RUNS/lock \
    --filling --bands $DATA/bands --atoms $DATA/bands \
    --batch 4 --lr 2e-3 --epochs 300 --eval-every 10
```

- Keep the `--` in `-m --`. Without it, torchrun takes options such as `--start` for its own. If there is no `torchrun`, use
  `python -m torch.distributed.run`.
- Several processes can share a GPU; try 3 to 4 per GPU first. `--nproc_per_node` is the total number of processes. It should not exceed
  `--batch`, since further processes have nothing to do. The result is the same as with one process, up to rounding.
- With one process: `python -m ictc_volth.charge_lock.training …`.
- Train from scratch. A quadratic lock is not needed first.
- Without band labels, leave out `--bands` and `--atoms`. For a system with a gap, then give a starting value with `--gap-start <gap in eV>`. If
  the gap starts at zero, the network can mistake the static dipoles of the neutral film for a transfer of electrons between atoms.

### 6.2 Quadratic lock

```bash
python -m ictc_volth.charge_lock.training --root $DATA --out $RUNS/lock_q --epochs 300
```

### 6.3 Important options

| Option | Default | Meaning |
|---|---|---|
| `--materials` | all | use only these, separated by commas |
| `--mirror` | none | if the INPUT files are not at their original paths: read `<directory>/<ID>/INPUT` |
| `--batch`, `--lr`, `--epochs` | 8, 1e-3, 300 | for the filling lock, 4, 2e-3, 300 are advised and have to be given |
| `--rc` | 6 Å | the network's cutoff. The vacuum must be thicker |
| `--loss-weights` | see the appendix | only the terms to change, such as `dF=300` |
| `--lr-bands` | 3e-3 | learning rate of the filling lock's band parameters |
| `--low-smear` | 0.025 eV | electronic temperature of the low-temperature band labels |
| `--start <quadratic lock>` | none | start from a trained quadratic lock. Not needed as a rule |

### 6.4 Output

| File | Content |
|---|---|
| `last.pt` | the last epoch that was evaluated. **After the training that is the final one: use it** |
| `best.pt` | the evaluated epoch with the lowest validation loss. For a filling lock only epochs after the first `--fill-ramp` updates count |
| `config.json` | options, network settings, boundaries, training and validation frames |
| `log.jsonl` | one line per epoch; evaluated epochs have the validation errors of every material |

The learning rate is very low at the end, so `last.pt` and `best.pt` usually differ little.

### 6.5 Resuming

The same options plus `--resume`, and the same `--out`:

```bash
torchrun --standalone --nproc_per_node=4 -m -- ictc_volth.charge_lock.training \
    --root $DATA --out $RUNS/lock \
    --filling --bands $DATA/bands --atoms $DATA/bands \
    --batch 4 --lr 2e-3 --epochs 300 --eval-every 10 --resume $RUNS/lock/last.pt
```

The number of processes may change. `--epochs` cannot be increased this way, so choose it at the beginning.

In queues with a time limit, `--stop-after 50` saves and exits after 50 epochs.

### 6.6 What to look at

The validation errors are in `log.jsonl`, in the lines of evaluated epochs under `validation`, grouped by "material/level of theory".
`all` holds only the number of frames and the mean losses:

| Key | Meaning |
|---|---|
| `mu_rmse_meV` | error of the chemical potential |
| `dF_rmse_meVA` | error of the change of the forces with charge |
| `plane_rmse_meV`, `cube_rmse_meV` | errors of the response of the electrostatic potential, per added electron |

`train_eval` has the same for the training frames. `train_rmse_meV` is collected while the network
changes during the epoch, so compare `validation` with `train_eval`. For the curves:

```python
import json
rows = [json.loads(line) for line in open("/work/runs/lock/log.jsonl")]
rows = [r for r in rows if r.get("validation")]
group = next(g for g in rows[0]["validation"] if g != "all" and g in rows[0]["train_eval"])      # such as "WSe2/default"
epoch = [r["epoch"] for r in rows]
mu_validation = [r["validation"][group]["mu_rmse_meV"] for r in rows]
mu_training = [r["train_eval"][group]["mu_rmse_meV"] for r in rows]
```

For polar interfaces, most of the error of `mu` can come from shifts of whole films against each other, that is, from the different dipoles of
their water layers, while the change of the potential with charge within one film is much more accurate.
Judge a lock only when its training is finished. Early in the training a filling lock can show a spurious charge transfer in neutral films.

## 7. Step 4: train the short-range head

Recommended is the MACE head that reads H0 features:

```bash
python -m ictc_volth.charge_lock.short_training --root $DATA --lock $RUNS/lock/last.pt \
    --h0 $RUNS/h0/best.pt --h0-package ictc_volth \
    --kind mace --h0-rank 16 --h0-width 4 --h0-lmax 3 --h0-whiten no --h0-gate yes \
    --h0-cache $RUNS/h0_cache \
    --F 64 --layers 2 --rc 6 --mace-lmax 3 --mace-edge-lmax 3 --mace-correlation 3 \
    --epochs 1000 --batch 4 --lr 2e-3 --weights E=10,F=100 --eval-every 50 --seed 1 \
    --out $RUNS/short
```

**It cannot be resumed, and it runs in one process on one GPU.** Allow enough time for the whole training.

The program first prepares: it computes the lock's reference energy of every frame, the H0 features and their derivatives with respect to the
coordinates, and makes consistency checks. Then the training starts. The H0 features are kept in `--h0-cache` and are reused with the same H0
and the same data. It can take many GB.

### 7.1 Important options

| Option | Default | Meaning |
|---|---|---|
| `--kind` | `moments` | `mace` is recommended. The others are in the appendix |
| `--h0` | none | the H0 checkpoint. Without it `--kind mace` is a plain MACE that reads no H0 |
| `--h0-package` | `ictc_volth` | the package with the H0 network's code |
| `--h0-rank`, `--h0-width` | 256, 16 | the defaults are for other heads. Use 16 and 4 for MACE: more makes the cache large and can overfit |
| `--h0-whiten` | yes | `no` for the MACE head |
| `--h0-gate` | no | **use `yes`**: the energy returns smoothly to a constant when an atom leaves, so the forces do not jump |
| `--F` | 32 | channels per angular momentum, use 64 |
| `--smooth` | `rc/2` | smoothing width of the long-range electrostatics that is subtracted from the labels. Keep the default |
| `--weights` | E=1,F=100 | weights of energy and force in the loss. E=10 for data with very different configurations |
| `--clip` | 2.5 | gradient clipping. Scale it with the weights if you scale all of them |
| `--states` | mean | the labels are the DFT's energies and forces less those of the lock and the dispersion; the mean of a structure's charge states is taken. `neutral` uses the neutral state only |
| `--h0-jac-host` | off | keep the H0 derivatives in main memory if the GPU memory is short |

### 7.2 Output

| File | Content |
|---|---|
| `best.pt` | the lowest validation loss among the evaluated epochs of the last tenth (training loss if there is no validation split). **Use this one for the dynamics** |
| `last.pt` | the last epoch |
| `config.json`, `log.jsonl` | options and reference energies; the record of the training |
| `frames.json` | the errors of every validation and `--holdout` frame at the last epoch |

In the log, `total_*` is the error of the **whole model** (lock, short-range head and dispersion) against DFT: look at this one. `E_rmse_meV_atom`
and `F_rmse_meVA` are the errors of the head against its own labels.

## 8. Step 5: molecular dynamics

### 8.1 Initial structure and boundary

`init.npz` needs `x`, `c` and `Z`, see section 9 of DATA_FORMAT. The easiest way is to take a frame of the data set:

```python
import json
import numpy as np
from ictc_volth.charge_lock import dft_labels as dd

s = dd.load_sample("/work/data", "W001")
np.savez("init.npz", x=s["x"], c=s["c"], Z=s["Z"])
json.dump(s["boundary"], open("boundary.json", "w"))
```

- A structure of your own must have the same cell length along c, the same height of the slab and the same position of the boundary elements as
  the training data. In the plane the cell can be repeated, see below.
- The number of electrons, the range of charges and the resistance are all **per cell**. For an area k times larger, the same state has k times
  the `--n`, and `--resistance-ohm` is divided by k.
- **Do not start from a perfect crystal.** Its symmetry makes some of the H0 features exactly zero, and the normalisation then amplifies rounding
  errors. Displace every atom at random by about 0.01 Å or more, or take a frame of a dynamics run.
- For layered materials, start with a layer distance close to equilibrium. Layers that are pressed together spring apart.

A 2 × 2 supercell with random displacements:

```python
a, b = s["c"][0], s["c"][1]
x = np.concatenate([s["x"] + i * a + j * b for i in range(2) for j in range(2)])
x = x + np.random.default_rng(0).normal(0, 0.02, x.shape)
c = s["c"] * np.array([[2.0], [2.0], [1.0]])
np.savez("init_2x2.npz", x=x, c=c, Z=np.tile(s["Z"], 4))        # the boundary file stays the same
```

The charges of this frame per area. Look at all training frames for the range that the data cover:

```python
area = np.linalg.norm(np.cross(s["c"][0], s["c"][1]))           # Å²
print(s["q"] / area * 100)                                      # electrons per 100 Å²; compare with 100 n / area of the dynamics
```

### 8.2 Equilibration

Neutral or at fixed potential, 1 to 2 ps with a Langevin thermostat:

```bash
python -m ictc_volth.charge_lock.md --lock $RUNS/lock/last.pt --short $RUNS/short/best.pt \
    --init init.npz --boundary boundary.json --n 0 \
    --dt 0.5 --steps 4000 --T0 300 \
    --thermostat langevin --temperature 300 --friction 0.01 \
    --every 10 --out $RUNS/md_eq
```

Give one of `--mu`, `--n` and `--source`: fixed potential, fixed charge, or a source behind a resistance.

Use `--dt 0.5` with hydrogen. Systems of heavy elements can use 1.

### 8.3 Fixed potential

```bash
python -m ictc_volth.charge_lock.md --lock $RUNS/lock/last.pt --short $RUNS/short/best.pt \
    --init $RUNS/md_eq/state.npz --boundary boundary.json --mu=-4.5 \
    --dt 0.5 --steps 20000 --fix-com --every 10 --out $RUNS/md_mu
```

- Write negative numbers with an equals sign, `--mu=-4.5`. After a space, forms like `-4.` or `-1e-3` are taken for another option.
- Without a thermostat the run is NVE, which suits a check of the energy conservation. For long sampling add
  `--thermostat langevin --temperature 300 --friction 0.002`.
- A charged slab is attracted by the compensating sheet with the net force `n²e²/(2ε₀A)` and drifts towards it in time. `--fix-com` holds the
  centre of mass. Use it for every long run with charge.
- Which potential to choose: run a short piece with `--n 0` and read `mu` in `trace.jsonl`. This is the chemical potential of zero charge. Take
  values on both sides of it, and check in a short run that `n` per area stays within the range of the training data. With a gap, the charge hardly
  changes while `mu` moves between the valence and the conduction band edge. The potentials in the examples below belong to one system:
  replace them with your own.

### 8.4 Potential or charge that changes in time

`--mu`, `--n` and `--source` all accept the forms below. Times are in fs and absolute; `--t0` only sets the time of the first step:

| Form | Meaning |
|---|---|
| `-4.5` or `const:-4.5` | constant |
| `linear:0=-4.75,5000=-2.2,15000=-7.3` | polyline, constant beyond its ends |
| `linear:0=-2.2,10000=-2.2,10000=-4.75` | the same time written twice is a jump. Put it on a step of the run |
| `triangle:-4.75,-2.2,20000` | back and forth between two values with a period of 20 ps |
| `sine:-4.5,0.2,1000` | centre, amplitude, period |

A sweep as in cyclic voltammetry:

```bash
python -m ictc_volth.charge_lock.md --lock $RUNS/lock/last.pt --short $RUNS/short/best.pt \
    --init $RUNS/md_eq/state.npz --boundary boundary.json \
    --mu "linear:0=-4.75,5000=-2.2,15000=-7.3,20000=-4.75" --t0 0 \
    --dt 0.5 --steps 40000 --fix-com --every 5 --out $RUNS/md_sweep
```

A run that starts from a `state.npz` goes on with the time of that state. Add `--t0 0` if a new programme should start at 0.

### 8.5 Charging and discharging through a resistance

An electrode is not charged instantly. `--source` gives the chemical potential of the source, and the resistance decides the current:
`dn/dt = (mu_source − mu) / R`, with R in eV·fs/e² (1 Ω = 1.602 · 10⁻⁴ eV·fs/e²; the option takes ohms).

```bash
python -m ictc_volth.charge_lock.md --lock $RUNS/lock/last.pt --short $RUNS/short/best.pt \
    --init $RUNS/md_eq/state.npz --boundary boundary.json \
    --source "linear:0=-2.2,10000=-2.2,10000=-4.75" --t0 0 --n0 0 --resistance-ohm 7e7 \
    --dt 0.5 --steps 40000 --fix-com --every 1 --out $RUNS/md_rc
```

- `--every 1` allows the circuit equation to be checked afterwards (section 9.1). With a larger interval that is not possible.
- `--resistance-ohm` is the resistance **per cell**. For an electrode with an area resistance r in Ω·m² and a cell of area A in
  Å², R = r / (A · 10⁻²⁰) Ω.
- `--rc-time <fs>` gives the time constant instead. The program converts it with the capacitance at the start. If the start lies in a gap, the
  capacitance is almost zero and this is refused; use `--resistance-ohm` then.
- The time constant must be much longer than `--dt`. Whether it should also be longer than the ionic motion depends on what you want to study.
- Charging with a constant current: `--n "linear:0=0,10000=0.2"` adds 0.2 electrons evenly over 10 ps and then holds the charge.

### 8.6 Continuing a run

Use the `state.npz` of the last piece as `--init` with a new `--out`, repeat the other options, but **leave out `--T0`, `--t0` and `--n0`** (`--n0` belongs to `--source` runs):

```bash
python -m ictc_volth.charge_lock.md --lock $RUNS/lock/last.pt --short $RUNS/short/best.pt \
    --init $RUNS/md_mu/state.npz --boundary boundary.json --mu=-4.5 \
    --dt 0.5 --steps 20000 --fix-com --every 10 --out $RUNS/md_mu_2
```

Time, energy balance, the thermostat's random numbers and the charge and resistance of a circuit all go on. `--steps` counts the steps of this
piece. Another mode (`--mu`, `--n`, `--source`) or another dispersion starts the energy balance anew. If `--t0 0 --n0 0` is repeated by mistake, the programme starts again and the charge is put back to 0, without an error message.

### 8.7 Automatic stops

By default a run stops only when it cannot go on: non-finite values, atoms that enter a boundary element, too little vacuum, a solver that
fails. To stop earlier, by temperature, force and so on, add for example:

```text
--max-T 2000  --max-force 50  --max-abs-n 1.0  --min-distance 0.6  --max-residual 1e-3
```

Choose the values for your system. In water the O–H bond is about 0.97 Å long, so `--min-distance` must be smaller.

### 8.8 Output

| File | Content |
|---|---|
| `config.json` | all options, number of atoms, elements |
| `trace.jsonl` | one line every `--every` steps, see below |
| `frames.f64` | one frame every `--every` steps: coordinates, velocities, forces |
| `state.npz` | the final state, to continue from |
| `end.json` | whether the run finished, why it stopped, extreme values |

The main fields of `trace.jsonl`:

| Field | Meaning |
|---|---|
| `t_fs`, `T` | time, temperature |
| `mu`, `n` | chemical potential, extra electrons |
| `U`, `K`, `H` | potential energy (at fixed potential the grand potential `E − mu·n`), kinetic energy, conserved quantity (with the work of the source and the heat of thermostat and resistance taken into account) |
| `drift_meV_atom` | change of the conserved quantity from the start, meV/atom |
| `C` | capacitance dn/dμ, e/eV. Only with a filling lock in a circuit run, `null` in its other runs |
| `a`, `m`, `k` | coefficients of the quadratic lock; its capacitance is `1/k` |
| `mu_source`, `current_e_per_fs`, `joule` | chemical potential of the source, current, Joule heat (circuit runs) |
| `maxF`, `min_A` | largest force, shortest distance between atoms |
| `com` | centre of mass |
| `ms` | time per step, milliseconds |

Reading a trajectory:

```python
import json
import numpy as np

run = "/work/runs/md_mu"
cfg = json.load(open(f"{run}/config.json"))
frames = np.fromfile(f"{run}/frames.f64", dtype="<f8").reshape(-1, cfg["N"], 9)
x, v, F = frames[..., :3], frames[..., 3:6], frames[..., 6:]
trace = [json.loads(line) for line in open(f"{run}/trace.jsonl")]
```

Converting it for ASE:

```python
from ase import Atoms
from ase.io import write

d = np.load(f"{run}/state.npz")
write("traj.xyz", [Atoms(numbers=d["Z"], positions=p, cell=d["c"], pbc=(True, True, False)) for p in x])
```

The file for ASE has positions, elements and cell. Take velocities and forces from `v` and `F`.

The first record is the state at the start. A run that finishes also records its last step, even if it is not a multiple of `--every`.

Exit codes: 0 finished; 3 stopped on the way, the reason is in `flags` of `end.json`; 1 refused at the start; 2 wrong command line.

## 9. Step 6: check and analyse the trajectories

### 9.1 Automatic report

```bash
python $CODE/scripts/md_report.py runs $RUNS/md_mu
```

Criteria: the run finished; the conserved quantity drifts by at most 1 meV/atom, with a trend of at most 0.05 meV/atom/ps; the mean temperature is
between 1/3 and 2 times the initial one; the shortest distance is at least 0.75 times that of the start. For layered materials the gap
between the layers can be checked as well: the largest gap of the first frame must keep at least 0.8 times its width. `--layer-atoms` is the number of atoms in an **atomic layer**,
the same in all layers:

```bash
python $CODE/scripts/md_report.py runs --layer-atoms 25 $RUNS/md_mu
```

The criteria are made for NVE. For runs with a thermostat, look at the temperature, the shortest distance and whether the structure makes sense.

A run through a resistance with a jump of the voltage:

```bash
python $CODE/scripts/md_report.py circuit $RUNS/md_rc
```

It checks that the charge relaxes by the circuit equation, for runs with a single jump that were recorded with `--every 1`. Do not rely on the
exit code. With a filling lock, `equation_holds` and `weights_as_decided` must both be `true`. With a quadratic lock, `R_fit_over_R` should be close
to 1.

### 9.2 Common analyses

- **Capacitance**: from the slope of the mean charge `n(mu)`. The fluctuations of `n` at fixed potential come from the motion of the ions only, so
  they do not give the whole capacitance. Circuit runs with a filling lock have it as
  `C` in `trace.jsonl`; for a quadratic lock it is `1/k`.
- **Charging plateau**: plot `n` against `mu` for a run with a changing potential. In the gap `n` hardly changes. This is the plateau. Its
  width follows the gap, reduced by the smearing.
- **Where the charge is**: the lock gives the change of every atom's charge. In the code of section 10.3,
  `state["Y"][1, 0] - state["Y"][0, 0]` is the number of extra electrons on every atom. The sum is `n`, and positive values mean electrons gained.

### 9.3 Checking frames with DFT

Before you publish or draw conclusions, take 10 to 20 frames of the trajectory and do DFT single points with the same settings. Compare the forces
and `mu`, and see whether the error grows with time. An error clearly above that of the validation set means that the trajectory has reached a
region that the training data do not cover. Add such frames to the data and train again.

## 10. Step 7: read out the electronic structure offline

The Hamiltonian of the charged system is the neutral Hamiltonian plus the electrostatic potential of the lock:

```text
H(n)_ab = H0_ab + ½ (V_A + V_B) S_ab
```

`V_A` is the change of an electron's potential energy at atom A caused by the extra electrons, averaged over the Gaussian that the lock gives the atom,
with the gate as reference. It needs no training of its own.

### 10.1 Structures of the data set

With the DFT's H0 and S (`operators8/<ID>.npz` must hold `S`). Boundary, number of electrons (`nelec`) and
smearing come from the data, so the structure must be a complete sample with its INPUT. If the data were not made with Fermi-Dirac smearing, add
`--smearing`. `--electrons` and `--smearing` replace the values of the data, and the DFT's `mu` is then not printed for comparison. For a structure of
a data set that serves H0 only, use the form of section 10.2:

```bash
python $CODE/scripts/charged_bands.py --lock $RUNS/lock/last.pt --root $DATA --id W001 --n 0.15 --out $RUNS/bands.npz
```

With the H0 predicted by the network:

```bash
python $CODE/scripts/predict_h0.py --h0 $RUNS/h0/best.pt --root $DATA --id W001 --out $RUNS/h0_W001.npz
```

```bash
python $CODE/scripts/charged_bands.py --lock $RUNS/lock/last.pt --root $DATA --id W001 \
    --operators $RUNS/h0_W001.npz --n 0.15
```

`predict_h0.py` prints the largest and the rms difference between the prediction and the label, and whether the file has S. If the label has
no S, add `--orbitals` as below; `S_beyond_cutoff` is then the largest element of S that the network's cutoff leaves out.

### 10.2 Frames of a trajectory

There is no DFT for these. S is computed from the ABACUS orbital files, the same files as for the training data:

```bash
python $CODE/scripts/predict_h0.py --h0 $RUNS/h0/best.pt --structure $RUNS/md_mu/state.npz \
    --orbitals W=W.orb Se=Se.orb --out $RUNS/h0_md.npz
```

```bash
N=$(python -c "import numpy as np; print(float(np.load('$RUNS/md_mu/state.npz')['n']))")
python $CODE/scripts/charged_bands.py --lock $RUNS/lock/last.pt --operators $RUNS/h0_md.npz \
    --boundary boundary.json --electrons 1150 --n=$N --out $RUNS/bands_md.npz
```

- `--structure` is an npz with `x`, `c` and `Z`. For a frame in the middle of a trajectory, read its coordinates as in section 8.8 and store them
  in this form.
- `--electrons` is the number of valence electrons of the neutral cell, `--n` the number of extra electrons of this frame: `n` in `state.npz` or in
  the record of `trace.jsonl` that belongs to the frame. 1150 is an example.
- `--level` is needed if the lock knows several levels of theory, `--smearing` (eV) with a quadratic lock. For a run with another `--smearing`, give
  the same value here.
- `--cutoff` (Å) only sets up to which distance the file must hold all pairs of atoms: by default what the file says, or 8. All stored pairs enter the
  calculation.
- `--mesh 6 6` makes the k mesh denser. The resulting npz holds `k`, `neutral` and `charged` (k points × levels, eV, on the zero of H0), the
  `potential` of every atom, and `fermi` (neutral, charged).
- `--kpoints FILE` adds the levels at further k points for a band structure: one point per line, in units of the reciprocal vectors. They are stored
  as `path`, `path_neutral` and `path_charged`, so `--out` is needed.

### 10.3 In your own scripts

```python
import sys

import numpy as np
import torch
from ictc_volth.charge_lock.boundary import Boundary
from ictc_volth.charge_lock.h_response import charged_hamiltonian, state_potential
from ictc_volth.charge_lock.lock import load_lock

sys.path.insert(0, "/work/code_v1/scripts")
from charged_bands import at_k, blocks, levels

h = dict(np.load("/work/runs/h0_md.npz"))                 # written by predict_h0.py
n = 0.1                                                   # extra electrons
lock, _ = load_lock("/work/runs/lock/last.pt", "cuda")
f64 = lambda v: torch.as_tensor(v, dtype=torch.float64, device="cuda")
frame = lock.double().frame(f64(h["x"]), f64(h["c"]), torch.as_tensor(h["Z"], device="cuda"), Boundary.load("boundary.json"), tol=1e-10)
state = frame.states(nx=[0., n], tol=1e-9)
V = state_potential(frame, state["Y"], state["Y"][:1])[1].detach()       # one value per atom, eV

widths = h["widths"] * int(h["spin"])                     # spin orbitals of every atom
atom = torch.as_tensor(np.repeat(np.arange(len(widths)), widths), device="cuda")
k = (0., 0., 0.)
H0k, Sk = (torch.as_tensor(m, device="cuda") for m in at_k(blocks(h), widths, k))
bands = levels(charged_hamiltonian(H0k, Sk, V, 1., atom), Sk, k)         # eV
```

- `V` is the whole change of the potential for `n` electrons, so the factor of `charged_hamiltonian` is 1.
- If the lock knows several levels of theory, `frame` also needs `level=` (`theory.level_index`). For another electronic temperature than that of the labels,
  a filling lock takes `smear=` (eV).
- For the Fermi level, fill `N0 + n` electrons over all k points with their weights and the smearing: 2 per level, or 1 with SOC.

### 10.4 Remarks

- **Zero of energy.** With the first choice of section 6 of DATA_FORMAT (aligned to the gate), also for a network trained on such labels, the Fermi
  level compares directly with `mu(n)`. With ABACUS's raw H, subtract `V_gate · S` first.
- If the barrier and the smooth electrostatic potential were subtracted from the H0 labels (the second choice), add `B + ½(φ_i + φ_j)·S` back before
  reading bands. `B` and `φ_i` come from the DFT potential that was used to make the labels, and the repository has no code for this step. For
  such systems, the frames that can be read out directly are therefore those with a DFT single point.
- A test: the Fermi level of `H(n)` that `charged_bands.py` prints should be close to the lock's `mu(n)`. It is an independent check, so do not
  force agreement with a shift.
- Take bands and Fermi levels from H(n). Take atomic charges from the lock, not from Mulliken populations of H(n).
- With a predicted H0, the pairs of atoms beyond the network's cutoff are left out of H0 and S alike. Their elements are tiny if the cutoff was chosen as
  in section 5.3. From a file of the data, all stored pairs are used.
- The bases built on different machines can differ because of their linear-algebra libraries. The program then refuses and says so. Use a machine
  like the one on which H0 was trained.

## 11. Acceptance checklist

| Step | Passed if |
|---|---|
| Data | the check finds no problems; the levels of theory are as expected; the levels of H0 and S agree with ABACUS to 1 meV |
| H0 | all checks at the start pass; the validation error has levelled off |
| Lock | trained for all epochs; the error of `mu` is acceptable; training and validation errors have not separated clearly |
| Short-range head | all checks at the start pass; the validation errors `total_*` are acceptable |
| MD, NVE | drift of at most 1 meV/atom; no atoms collide or fly away |
| MD, fixed potential | `mu` equals the set value; `n` per area is within the trained range |
| MD, circuit | filling lock: `equation_holds` and `weights_as_decided` of `md_report.py circuit` are `true`; quadratic lock: `R_fit_over_R` close to 1 |
| Frames checked with DFT | the errors are like those of the validation set |

## 12. Error messages

### Data

| In the message | Cause | Remedy |
|---|---|---|
| `needed: rising, one of them zero, at least one below it and one above` | a charge state is missing, or the order is wrong | complete them, in the order of rising `q` |
| `E has the shape ..., needed ...` (or another array) | the array does not hold one entry for every charge state, atom or reciprocal vector | shapes as in section 5 of DATA_FORMAT |
| `k has no reciprocal vector with a part in the plane` | the cell is so small that none lies below the limit of `\|G\|` | raise the limit when making `cube` and `k` |
| `AssertionError` with an ID and a number, the index of the charge state from 0 | `mu` does not follow from `plane` and the boundary | recompute it with `boundary.gate_reference`; check the unit of the cube |
| `AssertionError` with nothing else | `id` is not the file name, or `natoms` not the length of `Z` | correct the json in `tables/detail` |
| `in the table, lspinorb` | metadata and INPUT disagree | correct the metadata |
| `of the dipole layer, a sheet or a barrier` | the slab is too close to a boundary element | move one of them and repeat the DFT |
| `the c axis must be normal to the slab plane` | the cell does not have `c = (0, 0, c_z)` | transform the cell |
| `is not longer than the network cutoff` | too little vacuum, or the slab crosses the cell's boundary | shift the slab so that it is contiguous; if the vacuum is short, reduce the cutoff or repeat the DFT |
| `needs labels with Fermi-Dirac occupations` | the filling lock wants Fermi-Dirac smearing | repeat the DFT with `fd`, or use the quadratic lock |
| `labels at several electronic temperatures` | different smearing within a level of theory | use one smearing |
| `bands: k weights that sum to 1` | wrong weights or number of levels in the band file | check `_k6.npz` |
| `other atoms than the sample's` | the band file belongs to another structure | check `Z` in `_a6.npz` |
| `do not follow the charge states` | `nelec` and `q` disagree | `nelec = N0 + q` |

### H0 training

| In the message | Cause | Remedy |
|---|---|---|
| `the labels' pairs are not the pairs within` | the atoms do not match, or `shift` was not computed from `x` | make `operators8` again |
| `H(j, i, -R)^H differs from H(i, j, R)` | a wrong sign of the translation, transpose or conjugate | check the conversion |
| `has two basis sets` | two orbital sets for one element | use one orbital file, or train separately |
| `orbitals not in the order` | the orbitals are not sorted by l, zeta, m | use ABACUS's order |
| `is a 'test' frame: sealed` | a frame of the test split was named | choose another frame |
| `frames with and without SOC` | both kinds are mixed | add `--soc yes` or `--soc no` |
| `the prediction does not transform as the labels do` | a problem of the network's code or kernels, or a cell of one or two atoms with full symmetry | try `--plain`; use frames with small displacements |
| no message, but the error does not fall | wrong order, signs or spin arrangement of the labels' orbitals. The checks at the start cannot see this | checks 1 and 2 in section 11 of DATA_FORMAT |
| `passes only with its atoms moved` | the frame has full symmetry, which amplifies rounding errors | set `--check-frames` to the number of all frames, then such frames are left out automatically; or use displaced structures |
| `is of another run` | the options changed on resuming | use the original options, or start a new run |
| out of GPU memory | the labels are too large | `--labels-in memory`, with more main memory for the job |

### Lock and short-range head

| In the message | Cause | Remedy |
|---|---|---|
| `the default cell list needs vesin-torch 0.6` | vesin is not installed | `pip install 'vesin[torch]>=0.6.1,<0.7'` |
| `short-range kind 'mace' needs the ICTC-O3-HP package` | `mace_ictc` is not installed | see section 2.2 |
| `--resume must be a checkpoint inside --out` | wrong directory | give the original `--out` |
| `--resume: arguments` | the options changed on resuming | use the original options |
| `--resume: the frames' charge states differ` | charge states were added or changed in the data. A checkpoint from before this check holds no charges and continues only if every frame has three states | start a new training |
| `is none of the model's` | the lock has not seen this level | for the short-range head select frames with `--levels`, or train the lock again |
| `labels at an electronic temperature of` | not the lock's electronic temperature | use consistent data |
| `rebuilt H0 bases differ from the reference`, `the angular bases built on this machine differ` | another linear-algebra library | use a machine like the one on which H0 was trained |
| `the sign convention of its ABACUS orbitals` | an old H0 with another sign convention | train H0 again |
| `and it has no reference results to compare` | the H0 code is another version than that of the training | use the code snapshot of the training, or add reference results with the old code: `python -m ictc_volth.charge_lock.h0_reference --help` |
| `the head's training labels had several dispersions` | the training data have more than one set of dispersion parameters | choose with `--dispersion` |
| `is not positive definite` (`charged_bands.py`) | blocks of S are missing or misplaced | make the file again; for predicted H0, use the orbital files of the training data |
| `PcgError`, `FillingError` | a solver does not converge | usually the structure is abnormal, so look at it first; for the training `--cg-tol` can be raised |

### MD

| In the message | Cause | Remedy |
|---|---|---|
| `the short-range model was trained against another charge lock` | lock and head do not belong together | use the lock file with which the head was trained |
| `were not in the training set` | an element that was never trained | add data and train again |
| `--init has no velocities: give --T0` | no velocities in the initial file | add `--T0` |
| `--T0 with a state.npz` | `--T0` was given for a continued run | leave it out |
| `the level lies in a gap` | almost no capacitance at the start | use `--resistance-ohm` |
| `--level: one of` | the model knows several levels of theory | choose with `--level` |
| `FileExistsError` | the output directory exists | use a new one |
| `argument --mu: expected one argument` | a negative number such as `-4.` or `-1e-3` was taken for an option | write `--mu=-4.5` |
| a solver error in `flags` of `end.json` | single precision failed, the program changed to double precision and still did not converge | look at the structure first; then raise `--cg-tol` (quadratic lock) or `--fill-tol` (filling lock) |

### If a trajectory misbehaves, check in this order

1. The initial structure: are the shortest distance and the layer distances reasonable? Is it a perfect crystal?
2. The time step: 0.5 fs with hydrogen.
3. Run NVE with `--n 0` first. If the neutral system is already unstable, look at the structure, the time step
   and the short-range head. If only the charged one is, look at the
   range of charges and at the lock.
4. Look at `maxF` and `min_A` a few tens of steps before the trouble, find the atoms, and see whether the training data have similar environments.
5. Do DFT for frames from before the trouble and add them to the training set.

## 13. Scope

- **Systems**: slabs with the normal along c, periodic in the plane. There is no constant-potential mode for bulk or isolated molecules.
- **Elements**: up to Z = 100, with orbitals up to f. A model knows only the elements of its training set. The D3(BJ) reference data cover the elements 1 to 94.
- **Electrolyte**: neutral solvents such as water. Free ions with a fixed net charge have no special treatment at present.
- **Solvent**: no implicit solvent.
- **Cell**: fixed during the dynamics, no constant pressure.
- **Spin**: SOC is supported. Noncollinear spin without SOC cannot be used to train H0. Collinear spin (`nspin 2`) cannot be used to train H0, and so not with a short-range head that reads H0 features. The
  filling lock does not take band labels with two spin channels either.
- **Range of charges**: reliable per area between the smallest and the largest `q` of the training data. Beyond that the model extrapolates.
- **Chemical reactions**: the training data must contain configurations of the process. Compare the charges on the atoms with DFT before drawing
  conclusions.
- **LAMMPS**: these models have no export. Use the dynamics program of the package.

## 14. Appendix: all command-line options

The output of `--help` always has the last word.

### 14.1 `scripts/train_h0.py`

| Option | Default | Meaning |
|---|---|---|
| `--root` | required | data directory |
| `--materials` | required | one or more names, separated by spaces |
| `--out` | required | a new directory, or that of the run to resume |
| `--soc` | automatic | `yes` or `no`, required if there are frames of both kinds |
| `--train-ids` | training split | the training frames |
| `--holdout` | validation split | the frames held out |
| `--keep-symmetric` | off | train on and score frames with full symmetry too |
| `--epochs` | 1000 | |
| `--seed` | 17 | |
| `--cutoff` | 8 | Å |
| `--skin` | 0.5 | Å, the messages reach `cutoff + skin` |
| `--node-fade` | 0.8 | the messages to the atoms fade smoothly from `0.8 × cutoff` on; `off` turns this off |
| `--whole-grids` / `--no-whole-grids` | on | the radial basis reaches `cutoff + skin` |
| `--trunk-lmax` | 4 | largest angular momentum l of the trunk, from 1 to 11: of the bond harmonics and of the features that its updates hand on. What the last edge update gives to the head follows from the orbitals instead; below 4 that update takes as many more harmonics as it needs. Time and memory grow with it. From 6 on `--onsite-sums` has nothing left to add. The lock and the short-range head read its features: they cannot take a higher l from it than this, and the lock needs at least 2 |
| `--widths` | the network's own | other channel numbers, as JSON: `mid_widths`, `final_node_widths`, `final_edge_widths`, each `{"l,parity": channels}`; a table names all of its carriers: those of the first two follow from `--trunk-lmax`, those of `final_edge_widths` from the orbitals |
| `--onsite-sums` / `--no-onsite-sums` | on | sums over the neighbours for the on-site ranks the self loops cannot carry |
| `--onsite-spacing` | 0.5 | Å, the spacing of their Gaussians |
| `--onsite-rest` | 1 | meV, stop if the on-site labels hold more than this that the network cannot represent |
| `--score-every` | 25 | epochs between scores and checkpoints |
| `--loss` | `sampled` | or `full` |
| `--blocks` | 8192 | shell blocks drawn per update: a number, or a share below 1 |
| `--norm` | `shared` | the normalisation |
| `--peak-lr` | 2e-3 2e-3 | backbone, readout head |
| `--schedule` | `plateau` | or `cosine` |
| `--patience`, `--cooldown` | 100, 40 | plateau, in epochs |
| `--plateau-updates` | off | plateau: patience, cooldown and memory of the average in updates |
| `--threshold`, `--ema`, `--factor` | 0.05, 0.1, 0.5 | plateau: what counts as better, weight of the moving average, factor of the rates |
| `--warmup-epochs` | 10 | a tenth of the total with cosine |
| `--check-frames` | 5 | frames checked at the start by rotation and inversion |
| `--stop-after` | none | save and stop after this many updates in all |
| `--resume` | none | the `last.pt` to go on from |
| `--package` | `ictc_volth` | the package with the network's code |
| `--plain` | off | without the fast kernels |
| `--labels-in` | `gpu` | or `memory` |

### 14.2 `ictc_volth.charge_lock.training`

| Option | Default | Meaning |
|---|---|---|
| `--root`, `--out` | required | data directory, output directory |
| `--mirror` | none | another place of the INPUT files |
| `--materials` | all | separated by commas |
| `--epochs`, `--batch` | 300, 8 | |
| `--lr`, `--lr-min`, `--warmup` | 1e-3, 2e-5, 5 | the warm-up is in epochs |
| `--clip` | 0.025 | gradient clipping |
| `--plane-width` | 1.0 | Å, smoothing of the planar potential before it is compared |
| `--loss-weights` | `mu=1,dF=100,plane=1,cube=625,vac=1` | the filling lock has `dF=300,mean=1,plane_d=1,cube_d=625,low=0.1,where=1e-3` |
| `--eval-every` | 5 | |
| `--max-frames` | 0 | for tests, only so many training frames |
| `--resume` | none | must be a checkpoint in `--out` |
| `--stop-after` | 0 | at most so many epochs in this run |
| `--dtype`, `--es-dtype` | float32, float64 | precision of the network and of the electrostatics |
| `--cg-tol` | 1e-6 | tolerance of the solver |
| `--stationary-tol` | 1e-2 | tolerance of the first solve in the backward pass of the force differences |
| `--warm-start` / `--no-warm-start` | on | |
| `--seed` | 20261221 | |
| `--F`, `--layers`, `--rc` | 32, 2, 6 | channels, layers, cutoff in Å |
| `--neighbor-backend` | `vesin_torch_cell_list` | the neighbour list |
| `--start` | none | start from a trained quadratic lock |
| `--filling` | off | filling lock. The options below need it |
| `--fill-reach`, `--fill-ramp` | 10, 200 | range over which the band edges are averaged (Å); updates over which this is introduced |
| `--lr-bands` | 3e-3 | learning rate of the band parameters |
| `--bands`, `--atoms` | none | directories of the band labels and of the weights on the atoms |
| `--gap-start` | the median gap of the training frames | eV. 0 without `--bands` |
| `--bond-term` | `no` from scratch | a coupling between neighbours. With `--start` it must be `yes`, and `--gap-start` cannot be given |
| `--low-smear` | 0.025 | eV |
| `--h0` with `--h0-*`, `--channels`, `--sigma` | none | a variant in which the lock reads H0 features too; not part of the recommended procedure |

### 14.3 `ictc_volth.charge_lock.short_training`

| Option | Default | Meaning |
|---|---|---|
| `--root`, `--lock`, `--out` | required | |
| `--mirror`, `--materials`, `--levels` | none | another place of the INPUT files; materials; names of levels of theory |
| `--holdout` | none | frames taken out of the training |
| `--states` | `mean` | or `neutral` |
| `--kind` | `moments` | `moments`, `painn`, `h0`, `h0gnn`, `mace` |
| `--F`, `--nb`, `--layers`, `--rc` | 32, 8, 2, 6 | channels, radial functions, layers, cutoff in Å. With `mace`, `--nb` must be 8; with H0 features, `--layers` at least 2 |
| `--channels` | 8 | for `moments` and `h0gnn` only |
| `--smooth` | `rc/2` | Å; `none` is an older form that subtracts the lock's whole neutral energy |
| `--mace-lmax`, `--mace-edge-lmax`, `--mace-correlation` | 3, 3, 3 | highest angular momentum of the features, of the edges; order of the products |
| `--h0`, `--h0-package` | none, `ictc_volth` | |
| `--h0-rank`, `--h0-width`, `--h0-lmax` | 256, 16, 3 | directions of the scalars, channels per angular-momentum block, highest angular momentum |
| `--h0-base-rank` | 256 | for `h0` only |
| `--h0-whiten`, `--h0-gate` | yes, no | |
| `--h0-chunk`, `--h0-cache`, `--h0-jac-host`, `--h0-hp` | 10, none, off, yes | derivatives at a time, cache directory, derivatives in main memory, fast kernels |
| `--epochs`, `--batch` | 1000, 4 | |
| `--lr`, `--lr-min`, `--warmup` | 2e-3, 1e-5, 20 | |
| `--clip`, `--wd` | 2.5, 0 | gradient clipping, weight decay |
| `--weights` | `E=1,F=100` | |
| `--eval-every` | 10 | |
| `--lock-tol` | 1e-10 | tolerance for the lock's reference energies |
| `--dtype`, `--seed` | float32, 20261221 | |
| `--aimd`, `--aimd-boundary` | none | frames of a DFT trajectory and the structure with their boundary |

### 14.4 `ictc_volth.charge_lock.md`

| Option | Default | Meaning |
|---|---|---|
| `--lock`, `--init`, `--boundary`, `--steps`, `--out` | required | |
| `--short` | none | the short-range head. Without it only the charge lock is left, which is no complete potential |
| `--mu` / `--n` / `--source` | one of them | fixed potential / fixed charge / source behind a resistance |
| `--rc-time` / `--resistance-ohm` | none | one of them for circuit runs; a continued run takes it from the state |
| `--n0` | automatic | initial charge of a circuit run |
| `--level` | automatic | name of the level of theory |
| `--dispersion` | automatic | as recorded by the short-range head; `none` for no dispersion; or the parameters |
| `--h0-package` | that of the checkpoint | |
| `--dt`, `--t0` | 1.0, automatic | fs |
| `--T0` | none | random initial velocities at this temperature |
| `--thermostat`, `--temperature`, `--friction` | none, none, 0.01 | friction in 1/fs |
| `--seed` | 0 | |
| `--fix-com` | off | hold the centre of mass |
| `--cg-tol` | 1e-6 | solver tolerance of the quadratic lock |
| `--fill-tol` | 1e-6 | solver tolerance of the filling lock |
| `--smearing` | that of the labels | filling lock: electronic temperature of the extra electrons, eV |
| `--es-tol`, `--es-dtype` | 1e-6, float32 | accuracy of the electrostatics; if single precision fails, the program changes to double precision by itself |
| `--no-warm-start` | off | |
| `--max-T`, `--max-force`, `--max-abs-n`, `--max-residual`, `--min-distance` | off | automatic stops |
| `--every`, `--print-every` | 1, 250 | steps between records and between lines on the screen |

### 14.5 The other programs in `scripts/`

| Program | Options |
|---|---|
| `check_data.py` | `--root`, `--mirror`, `--bands`, `--atoms`; `--vacuum` 8.5 Å, the longest cutoff in use; `--cutoff` 8 Å, that of the H0 network; `--orbitals EL=FILE …` |
| `predict_h0.py` | `--h0`, `--out`; `--root` with `--id`, or `--structure`; `--orbitals EL=FILE …`; `--device`; `--plain`, without the fast kernels |
| `charged_bands.py` | `--lock`, `--n`; `--root` with `--id`, or `--operators`, `--boundary` and `--electrons`; `--smearing`; `--level`; `--cutoff`; `--mesh` 2 2; `--kpoints FILE`; `--device`; `--out` |
| `md_report.py` | `runs [--layer-atoms M] RUN …`; `circuit RUN` |
