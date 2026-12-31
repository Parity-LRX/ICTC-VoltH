# Example data: a WSe2 monolayer

Three frames of a 75-atom WSe2 monolayer (25 W, 50 Se) from molecular dynamics at 300, 450 and 600 K, each with DFT single points
at three numbers of electrons. The data show the file format and let every command run once. Three frames are far too few for an
accurate model: use the results to see that the installation works, nothing else.

| Frame | Split | Temperature | Extra electrons |
|---|---|---|---|
| `md300K` | train | 300 K | -0.15, 0, +0.15 |
| `md600K` | train | 600 K | -0.15, 0, +0.15 |
| `md450K` | validation | 450 K | -0.15, 0, +0.15 |

| Path | Content |
|---|---|
| `tables/detail/<ID>.json` | identity, split, where the INPUT is |
| `tables/arrays/<ID>.npz` | positions, cell; energies, forces, chemical potentials and electrostatic potentials of the three charge states |
| `operators8/<ID>.npz` | blocks of the neutral Hamiltonian out to 8 A; `md450K` has the overlap `S` as well |
| `bands/<ID>_k6.npz`, `bands/<ID>_a6.npz` | neutral bands on a 6 x 6 k mesh (20 points with weights), and their weights on the atoms |
| `inputs/<ID>/` | INPUT, STRU and KPT of the neutral calculation |

Every array is described in [docs/DATA_FORMAT.md](../../docs/DATA_FORMAT.md). `H0`, `S` and the atoms' weights are stored in single
precision here to keep the files small.

DFT: ABACUS 3.8.3, LCAO, PBE pseudopotentials with their own functional, D3(BJ), 100 Ry, orbitals of 8 bohr, 2 x 2 x 1 k points,
Fermi-Dirac smearing of 0.01 Ry, SCF threshold 1e-9, a 30 A cell with a compensating plane, a dipole correction and a barrier. The
pseudopotential and orbital files are not included.

## The whole procedure

On one GPU this takes about ten minutes. Run it from the root of the repository, after the installation of section 2 of [docs/SOP.md](../../docs/SOP.md). That document also
explains every command and the values that a real training needs.

```bash
export PYTHONPATH="$PWD" DATA="$PWD/examples/wse2" RUNS="$PWD/runs"
mkdir -p "$RUNS"
```

0. Check the data

```bash
python scripts/check_data.py --root "$DATA" --bands "$DATA/bands" --atoms "$DATA/bands"
```

1. The H0 network

```bash
python scripts/train_h0.py --root "$DATA" --materials WSe2 --epochs 200 --warmup-epochs 5 --score-every 50 --out "$RUNS/h0"
```

2. The charge lock

```bash
python -m ictc_volth.charge_lock.training --root "$DATA" --out "$RUNS/lock" --filling --bands "$DATA/bands" --atoms "$DATA/bands" --batch 2 --lr 2e-3 --epochs 100 --eval-every 10
```

3. The short-range head

```bash
python -m ictc_volth.charge_lock.short_training --root "$DATA" --lock "$RUNS/lock/last.pt" --h0 "$RUNS/h0/best.pt" --h0-package ictc_volth --kind mace --h0-rank 16 --h0-width 4 --h0-whiten no --h0-gate yes --h0-cache "$RUNS/h0_cache" --F 64 --batch 2 --epochs 200 --warmup 5 --eval-every 20 --out "$RUNS/short"
```

4. An initial structure and its boundary

```bash
python - <<'PY'
import json, os
import numpy as np
from ictc_volth.charge_lock import dft_labels as dd
s = dd.load_sample(os.environ["DATA"], "md450K")
np.savez(os.environ["RUNS"] + "/init.npz", x=s["x"], c=s["c"], Z=s["Z"])
json.dump(s["boundary"], open(os.environ["RUNS"] + "/boundary.json", "w"))
PY
```

5. Dynamics: neutral, then at a fixed potential, then through a resistance

```bash
python -m ictc_volth.charge_lock.md --lock "$RUNS/lock/last.pt" --short "$RUNS/short/best.pt" --init "$RUNS/init.npz" --boundary "$RUNS/boundary.json" --n 0 --dt 0.5 --steps 200 --T0 300 --thermostat langevin --temperature 300 --friction 0.01 --out "$RUNS/md_neutral"
```

```bash
python -m ictc_volth.charge_lock.md --lock "$RUNS/lock/last.pt" --short "$RUNS/short/best.pt" --init "$RUNS/md_neutral/state.npz" --boundary "$RUNS/boundary.json" --mu=-3.0 --dt 0.5 --steps 200 --fix-com --out "$RUNS/md_mu"
```

```bash
python -m ictc_volth.charge_lock.md --lock "$RUNS/lock/last.pt" --short "$RUNS/short/best.pt" --init "$RUNS/md_neutral/state.npz" --boundary "$RUNS/boundary.json" --source "linear:0=-4.5,20=-4.5,20=-3.0" --t0 0 --n0 0 --resistance-ohm 1e6 --dt 0.5 --steps 200 --fix-com --out "$RUNS/md_circuit"
```

```bash
python scripts/md_report.py runs "$RUNS/md_mu"
```

6. Bands without a new DFT calculation: of the charged film, first with the DFT Hamiltonian of the neutral film, then with the
   network's

```bash
python scripts/charged_bands.py --lock "$RUNS/lock/last.pt" --root "$DATA" --id md450K --n 0.15 --out "$RUNS/bands.npz"
```

```bash
python scripts/predict_h0.py --h0 "$RUNS/h0/best.pt" --root "$DATA" --id md450K --out "$RUNS/h0_md450K.npz"
```

```bash
python scripts/charged_bands.py --lock "$RUNS/lock/last.pt" --root "$DATA" --id md450K --operators "$RUNS/h0_md450K.npz" --n 0.15
```

7. Optional: a frame of the dynamics. Its overlap S is computed from the ABACUS orbital files `W_gga_8au_100Ry_4s2p2d1f.orb` and
   `Se_gga_8au_100Ry_2s2p2d1f.orb`, which are not part of this repository. Use the files that the DFT was done with:

```text
python scripts/predict_h0.py --h0 "$RUNS/h0/best.pt" --structure "$RUNS/md_mu/state.npz" --orbitals W=W_gga_8au_100Ry_4s2p2d1f.orb Se=Se_gga_8au_100Ry_2s2p2d1f.orb --out "$RUNS/h0_md.npz"
N=$(python -c "import numpy as np; print(float(np.load('$RUNS/md_mu/state.npz')['n']))")
python scripts/charged_bands.py --lock "$RUNS/lock/last.pt" --operators "$RUNS/h0_md.npz" --boundary "$RUNS/boundary.json" --electrons 1150 --n="$N"
```

## What to expect

- Making kernels and caches takes a good part of the time.
- The H0 network is still far from trained after 400 updates. Bands from its Hamiltonian have no meaning yet.
- The charge lock should reach errors of some meV for the chemical potential on the validation frame.
- In the dynamics the conserved quantity should change by much less than 1 meV/atom.
- `charged_bands.py` with the DFT's H0 prints three values for +0.15 electrons: the Fermi level of H(n), the lock's `mu` and the DFT's. They should
  be close to each other. This is the best single check that everything works.

The levels of H0 count from the potential at the compensating plane, as `mu` does (section 6 of the data format).
