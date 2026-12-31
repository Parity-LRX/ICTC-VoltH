# Third-party notices

## DeepH-E3

The layout of the H0 network, its order of coupling orbitals and spin, and the OpenMX orbital permutations in
`ictc_volth/backends/ictd_orbital.py` follow [DeepH-E3](https://github.com/Xiaoxun-Gong/DeepH-E3). The network itself is written anew on ICTC
carriers. DeepH-E3 is distributed under the MIT licence:

> Copyright (c) 2023 Xiaoxun-Gong
>
> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the
> "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish,
> distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the
> following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
> MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
> CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
> SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## MACE and e3nn

Three parts of `ictc_volth/models/ictd_layers.py` are adapted from [MACE](https://github.com/ACEsuit/mace) (Ilyes Batatia and others, MIT licence,
[LICENSES/MACE-MIT.txt](LICENSES/MACE-MIT.txt)): `_mace_wigner_nj` and `_mace_u_matrix_real` from `mace/tools/cg.py`, and
`StandaloneICTDPureUContraction` from `mace/modules/symmetric_contraction.py`. The first two go back to [e3nn](https://github.com/e3nn/e3nn)
(Mario Geiger and others, MIT licence, [LICENSES/e3nn-MIT.txt](LICENSES/e3nn-MIT.txt)).

## ICTC-O3-HP

The MACE short-range head calls [ICTC-O3-HP](https://github.com/Parity-LRX/ICTC-O3-HP), which is installed separately under its own licence
(PolyForm Noncommercial 1.0.0 and MIT, see its `LICENSE_SCOPE.md`). The angular, bond-frame and radial code in
`ictc_volth/models/hp_runtime.py` is adapted from the high-performance version of the authors' own ICTC Hamiltonian networks.

## MACE-ICTC

The rotation generators in `ictc_volth/backends/ictd_orbital.py` and the coupled basis and contraction in `ictc_volth/models/ictd_layers.py` share code
with the author's MACE-ICTC (`mace_ictc/models/ictd_irreps.py`, `mace_ictc/models/pure_cartesian_ictd_fix.py`), which is under the MIT licence:
[LICENSES/MACE-ICTC-MIT.txt](LICENSES/MACE-ICTC-MIT.txt).

## D3 reference data

`ictc_volth/charge_lock/d3_reference.npz` holds numerical parameters published with S. Grimme, J. Antony, S. Ehrlich and H. Krieg, J. Chem. Phys.
132, 154104 (2010): the arrays `c6`, `cn`, `r2r4` and `rcov` for the elements 1 to 94. The numbers were read from the table in LAMMPS (22 Jul 2025,
`src/EXTRA-PAIR/d3_parameters.h`; LAMMPS is distributed under the GNU GPL version 2). No program code of LAMMPS is included. The dispersion code was
written for this package.

The damping function is that of S. Grimme, S. Ehrlich and L. Goerigk, J. Comput. Chem. 32, 1456 (2011).

## PySCF

The table of real spherical coefficients in `ictc_volth/backends/ictd_orbital.py` holds the values of the function `cart2sph` of
[PySCF](https://github.com/pyscf/pyscf), which is distributed under the Apache License 2.0. The optional tests call PySCF itself.
For l >= 2 PySCF takes these values from [libcint](https://github.com/sunqm/libcint) (Apache License 2.0).

## Methods

Written anew for this package after published methods: the quadratic onsite readout of [MACE-H](https://github.com/maurergroup/MACE-H),
the equivariant message passing of PaiNN (charge lock), and the polynomial cutoff and spherical Bessel functions of DimeNet.

## Dependencies

PyTorch, NumPy, e3nn, opt-einsum-fx, vesin and ASE are installed separately under their own licences, as are the optional SciPy, Triton and Ninja.

## HamGNN

The form of the Hamiltonian data schema (`ictc_volth/data/schema.py`) and of one backbone follow
[HamGNN](https://github.com/QuantumLab-ZY/HamGNN).

## ABACUS

The boundary conditions of `ictc_volth/charge_lock/boundary.py` implement the formulas of the dipole correction, compensating charge and barrier of
[ABACUS](https://github.com/deepmodeling/abacus-develop) (LGPL-3.0), and the electrostatics tests repeat its sawtooth and gate formulas in Python as a
reference. The example data and the reference values of the dispersion tests were computed with ABACUS.
