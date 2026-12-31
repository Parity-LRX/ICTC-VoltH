# ICTC-VoltH

Constant-potential molecular dynamics with a learned Hamiltonian, a learned charge response and learned forces.

- **Paper:** R. Lin, B. Xiao, G.-J. Xia, *ICTC-VoltH: a unified Hamiltonian network for constant-potential molecular dynamics and electronic structure*,
  [arXiv:2612.48838](https://arxiv.org/abs/2612.48838) ([PDF](https://arxiv.org/pdf/2612.48838))
- **Data, trained models and trajectories:** [zenodo.org/records/25801941](https://zenodo.org/records/25801941),
  DOI [10.5281/zenodo.25801941](https://doi.org/10.5281/zenodo.25801941) (3.9 GB, CC BY 4.0, [list of files](#data-and-trained-models))

ICTC-VoltH simulates the ions of a gated slab at a fixed or changing electrode potential, or behind a resistance, with models trained on DFT.
The same models give the Hamiltonian of the charged system, and with it bands and Fermi levels, without another DFT calculation. The H0 network
and the MACE short-range head are built on intrinsic irreducible Cartesian tensor carriers (ICTC): rank-l tensors kept in their 2l + 1
independent components, in the H0 network with spin in 2j + 1.

| Model | What it gives | Code |
|---|---|---|
| **H0 network** | the Hamiltonian of the neutral system in the DFT's orbital basis (for TiO2/water the reduced matrix X, see [Data and trained models](#data-and-trained-models)), with or without spin-orbit coupling, for elements with s to f shells | `ictc_volth/models`, `scripts/train_h0.py` |
| **Charge lock** | what extra electrons change: energy, forces, chemical potential, charge distribution and electrostatic potential | `ictc_volth/charge_lock/lock.py`, `filling.py` |
| **Short-range head** | the short-range energy and forces that do not depend on the charge; a MACE network that reads the H0 network's features | `ictc_volth/charge_lock/mace_range.py` |

- **Metals and gapped systems alike.** In the charge lock's filling mode, band-filling equilibration (BFE), every atom has bands to fill. The
  chemical potential rises steeply across a gap, and charging curves show the plateau of the gap.
- **Potential, charge or circuit.** Potential and charge can be constant or follow a programme: sweeps, jumps, charging and discharging through a
  resistance.
- **No diagonalization in the dynamics.** The dynamics uses only the features of the H0 network. The electronic structure of charged frames,
  H(n) = H0 + ½ (V_a + V_b) S with the change V of the electrostatic potential at the atoms, is an offline readout.
- **Slab electrostatics as in the DFT**: compensating sheet, dipole correction and barrier, with rectangular or oblique cells in the plane.

## Quick start

```bash
git clone https://github.com/Parity-LRX/ICTC-VoltH.git
```

```bash
cd ICTC-VoltH
```

Install the PyTorch that fits your CUDA (2.7 or later for the MACE short-range head and the example), then:

```bash
pip install -e '.[h0,md,pme,test]'
```

The MACE short-range head also needs [ICTC-O3-HP](https://github.com/Parity-LRX/ICTC-O3-HP); see section 2 of the manual.

Then run the whole procedure on three frames of a WSe2 monolayer, from the H0 network to dynamics at a fixed potential and the bands of the
charged film. It takes about ten minutes on one GPU: [examples/wse2](examples/wse2/README.md).

## Data and trained models

Files of the [Zenodo record](https://zenodo.org/records/25801941):

| File | Size | Content |
|---|---|---|
| [models.tar](https://zenodo.org/records/25801941/files/models.tar?download=1) | 177 MB | the trained networks of TiO2/water, WSe2 and Bi2Te3 |
| [tio2_water_labels.tar](https://zenodo.org/records/25801941/files/tio2_water_labels.tar?download=1) | 71 MB | DFT labels of 352 films of TiO2 with and without water |
| `tio2_water_bands_1.tar` to `tio2_water_bands_6.tar` ([1](https://zenodo.org/records/25801941/files/tio2_water_bands_1.tar?download=1), [2](https://zenodo.org/records/25801941/files/tio2_water_bands_2.tar?download=1), [3](https://zenodo.org/records/25801941/files/tio2_water_bands_3.tar?download=1), [4](https://zenodo.org/records/25801941/files/tio2_water_bands_4.tar?download=1), [5](https://zenodo.org/records/25801941/files/tio2_water_bands_5.tar?download=1), [6](https://zenodo.org/records/25801941/files/tio2_water_bands_6.tar?download=1)) | 320 to 340 MB each | bands of these films |
| [wse2_labels.tar](https://zenodo.org/records/25801941/files/wse2_labels.tar?download=1) | 156 MB | DFT labels of 91 films of WSe2 |
| [bi2te3_soc_labels.tar](https://zenodo.org/records/25801941/files/bi2te3_soc_labels.tar?download=1) | 454 MB | DFT labels of 99 films of Bi2Te3 with spin-orbit coupling |
| [trajectories.tar](https://zenodo.org/records/25801941/files/trajectories.tar?download=1) | 1.1 GB | seven molecular-dynamics runs of a TiO2/water film |
| [README.md](https://zenodo.org/records/25801941/files/README.md?download=1), [SHA256SUMS](https://zenodo.org/records/25801941/files/SHA256SUMS?download=1) | | description of every file and array, checksums |

For WSe2 and Bi2Te3 the H0 network gives the Hamiltonian itself, and `scripts/charged_bands.py` reads it directly. For TiO2/water it gives the matrix X of
the paper, from which the barrier and the smooth electrostatic potential have been subtracted. Add them back before reading bands
([docs/SOP.md](docs/SOP.md), section 10.4). The dynamics does not need this step.

The record contains neither the program for this step nor the Hamiltonian blocks that the H0 networks were trained on.

## Documentation

| | English | 中文 |
|---|---|---|
| Procedure: installation, training, dynamics, analysis, error messages, all options | [docs/SOP.md](docs/SOP.md) | [docs/SOP.zh-CN.md](docs/SOP.zh-CN.md) |
| Data: the DFT calculations and the file format | [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md) | [docs/DATA_FORMAT.zh-CN.md](docs/DATA_FORMAT.zh-CN.md) |

## Commands

The programs in `scripts/` are run from the clone. The others are part of the package.

```bash
python scripts/check_data.py --help                         # check a data set
python scripts/train_h0.py --help                           # H0 network
python -m ictc_volth.charge_lock.training --help            # charge lock (--filling: filling mode)
python -m ictc_volth.charge_lock.short_training --help      # short-range head
python -m ictc_volth.charge_lock.md --help                  # dynamics
python scripts/md_report.py --help                          # report on trajectories
python scripts/predict_h0.py --help                         # H0 of one structure
python scripts/charged_bands.py --help                      # bands of a charged structure
```

## Layout

| Path | Content |
|---|---|
| `ictc_volth/charge_lock/` | charge lock, short-range heads, their training, dynamics, H(n) |
| `ictc_volth/models/`, `ictc_volth/backends/` | the H0 network, its O(3) and double-cover algebra, fast kernels |
| `ictc_volth/data/` | periodic pairs, neighbour lists, ABACUS orbitals |
| `scripts/` | H0 training, data check, trajectory report, offline electronic structure |
| `examples/wse2/` | example data and a walk through all steps |
| `tests/` | `python -m pytest tests` |

## Built on

- The layout of the H0 network follows [DeepH-E3](https://github.com/Xiaoxun-Gong/DeepH-E3) (X. Gong et al., Nat. Commun. 14, 2848 (2023)), rebuilt
  on ICTC carriers and extended to f shells.
- The short-range head is a [MACE](https://github.com/ACEsuit/mace) architecture (I. Batatia et al., NeurIPS 2022) in the ICTC implementation of ICTC-O3-HP. The H0 network
  has an option for the symmetric contraction of MACE, adapted from its code.
- The form of the Hamiltonian data schema and of one backbone follow [HamGNN](https://github.com/QuantumLab-ZY/HamGNN).
- D3(BJ) dispersion: S. Grimme et al., J. Chem. Phys. 132, 154104 (2010) and J. Comput. Chem. 32, 1456 (2011).
- [e3nn](https://github.com/e3nn/e3nn), [vesin](https://github.com/Luthaf/vesin), [ASE](https://wiki.fysik.dtu.dk/ase/),
  [ABACUS](https://github.com/deepmodeling/abacus-develop).

Sources and licences are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Citation

```bibtex
@misc{lin2026ictcvolth,
  title         = {{ICTC-VoltH}: a unified {Hamiltonian} network for constant-potential molecular dynamics and electronic structure},
  author        = {Lin, Ruixiang and Xiao, Bojun and Xia, Guang-Jie},
  year          = {2026},
  eprint        = {2612.48838},
  archivePrefix = {arXiv},
  primaryClass  = {cond-mat.mtrl-sci}
}
```

## License

[PolyForm Noncommercial 1.0.0](LICENSE): free for noncommercial purposes, and for universities, public research institutions and
the other organizations that the license names. Other uses need a separate permission of the copyright holder. The parts named in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) keep their own terms.
