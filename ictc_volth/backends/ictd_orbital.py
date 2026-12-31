from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Tuple

import torch


def canonical_irrep_parity_sign(l: int) -> int:
    return 1 if (int(l) % 2 == 0) else -1


def _counts_list(L: int) -> List[Tuple[int, int, int]]:
    out: List[Tuple[int, int, int]] = []
    for a in range(int(L) + 1):
        for b in range(int(L) - a + 1):
            c = int(L) - a - b
            out.append((a, b, c))
    return out


def _double_factorial(n: int) -> int:
    if n <= 0:
        return 1
    out = 1
    for k in range(n, 0, -2):
        out *= k
    return out


def _gaussian_moment(n: int) -> float:
    if int(n) % 2:
        return 0.0
    return float(_double_factorial(int(n) - 1))


@lru_cache(maxsize=None)
def _gram_gaussian(L: int) -> torch.Tensor:
    counts = _counts_list(int(L))
    out = torch.zeros(len(counts), len(counts), dtype=torch.float64)
    for i, (a, b, c) in enumerate(counts):
        for j, (aa, bb, cc) in enumerate(counts):
            out[i, j] = (
                _gaussian_moment(a + aa)
                * _gaussian_moment(b + bb)
                * _gaussian_moment(c + cc)
            )
    return out


def _build_laplacian_matrix(L: int, dtype=torch.float64) -> torch.Tensor:
    if int(L) < 2:
        raise ValueError("Laplacian requires L >= 2")
    src = _counts_list(int(L))
    dst = _counts_list(int(L) - 2)
    j_of: Dict[Tuple[int, int, int], int] = {t: i for i, t in enumerate(dst)}
    out = torch.zeros(len(dst), len(src), dtype=dtype)
    for col, (a, b, c) in enumerate(src):
        if a >= 2:
            out[j_of[(a - 2, b, c)], col] += float(a * (a - 1))
        if b >= 2:
            out[j_of[(a, b - 2, c)], col] += float(b * (b - 1))
        if c >= 2:
            out[j_of[(a, b, c - 2)], col] += float(c * (c - 1))
    return out


@lru_cache(maxsize=None)
@torch.inference_mode(False)
def _harmonic_basis_cpu_f64(L: int) -> torch.Tensor:
    L = int(L)
    if L == 0:
        return torch.ones(1, 1, dtype=torch.float64)
    if L == 1:
        return torch.eye(3, dtype=torch.float64)
    delta = _build_laplacian_matrix(L, dtype=torch.float64)
    _, s, vh = torch.linalg.svd(delta, full_matrices=True)
    rank = int((s > 1e-12).sum().item())
    basis = vh[rank:].T.contiguous()
    gram = _gram_gaussian(L)
    metric = basis.T @ gram @ basis
    evals, evecs = torch.linalg.eigh(metric)
    evals = torch.clamp(evals, min=1e-14)
    whiten = evecs @ torch.diag(evals.rsqrt()) @ evecs.T
    return (basis @ whiten).contiguous()


_HARMONIC_BASIS_T_CACHE: dict = {}


def _harmonic_basis_t(L: int, device=None, dtype=None) -> torch.Tensor:
    # Cache the (device, dtype)-resolved tensor — without this, every call
    # runs ``cpu_f64.to(device='cuda', dtype=...)`` which is a host-to-device
    # memcpy, and that aborts CUDA Graph capture the moment ``harmonic_values``
    # is invoked inside the captured region.
    key = (int(L), str(device), str(dtype))
    cached = _HARMONIC_BASIS_T_CACHE.get(key)
    if cached is not None:
        return cached
    # A first inference-only call can precede force evaluation. Both the
    # original CPU basis and any device copy must be saveable by autograd.
    with torch.inference_mode(False):
        out = _harmonic_basis_cpu_f64(int(L)).to(device=device, dtype=dtype)
    _HARMONIC_BASIS_T_CACHE[key] = out
    return out


def _symmetric_matrix_invsqrt(matrix: torch.Tensor, eps: float = 1.0e-14) -> torch.Tensor:
    evals, evecs = torch.linalg.eigh(0.5 * (matrix + matrix.T))
    evals = torch.clamp(evals, min=float(eps))
    return evecs @ torch.diag(evals.rsqrt()) @ evecs.T


def _pyscf_cartesian_counts(l: int) -> List[Tuple[int, int, int]]:
    """Cartesian Gaussian order used by PySCF's `cart2sph(l)` rows."""
    out: List[Tuple[int, int, int]] = []
    l = int(l)
    for nx in range(l, -1, -1):
        rest = l - nx
        for ny in range(rest, -1, -1):
            nz = rest - ny
            out.append((nx, ny, nz))
    return out


# PySCF's real-spherical ``cart2sph`` coefficients, tabulated in its
# Cartesian row order for the angular momenta supported by this repository's
# AO-order adapters (ABACUS: l<=4, OpenMX: l<=3).  Keeping the small,
# deterministic convention table here makes construction and strict loading
# of s/p/d/f Hamiltonian models independent of an optional PySCF installation.
# The coefficients are mathematical convention data; they are subsequently
# orthonormalized in our Gaussian metric, exactly as in the former runtime
# ``gto.cart2sph`` path.
_PYSCF_CART2SPH_SPARSE: dict[int, tuple[tuple[int, int, float], ...]] = {
    0: ((0, 0, 0.28209479177387814),),
    1: (
        (0, 0, 0.4886025119029199),
        (1, 1, 0.4886025119029199),
        (2, 2, 0.4886025119029199),
    ),
    2: (
        (0, 2, -0.31539156525252),
        (0, 4, 0.5462742152960396),
        (1, 0, 1.0925484305920792),
        (2, 3, 1.0925484305920792),
        (3, 2, -0.31539156525252),
        (3, 4, -0.5462742152960396),
        (4, 1, 1.0925484305920792),
        (5, 2, 0.63078313050504),
    ),
    3: (
        (0, 4, -0.4570457994644657),
        (0, 6, 0.5900435899266435),
        (1, 0, 1.7701307697799304),
        (1, 2, -0.4570457994644657),
        (2, 3, -1.1195289977703462),
        (2, 5, 1.4453057213202771),
        (3, 4, -0.4570457994644657),
        (3, 6, -1.7701307697799304),
        (4, 1, 2.8906114426405543),
        (5, 4, 1.8281831978578629),
        (6, 0, -0.5900435899266435),
        (6, 2, -0.4570457994644657),
        (7, 3, -1.1195289977703462),
        (7, 5, -1.4453057213202771),
        (8, 2, 1.8281831978578629),
        (9, 3, 0.7463526651802308),
    ),
    4: (
        (0, 4, 0.31735664074561293),
        (0, 6, -0.47308734787878),
        (0, 8, 0.6258357354491761),
        (1, 0, 2.5033429417967046),
        (1, 2, -0.94617469575756),
        (2, 5, -2.0071396306718676),
        (2, 7, 1.7701307697799304),
        (3, 4, 0.6347132814912259),
        (3, 8, -3.755014412695057),
        (4, 1, 5.310392309339791),
        (4, 3, -2.0071396306718676),
        (5, 4, -2.5388531259649034),
        (5, 6, 2.8385240872726802),
        (6, 0, -2.5033429417967046),
        (6, 2, -0.94617469575756),
        (7, 5, -2.0071396306718676),
        (7, 7, -5.310392309339791),
        (8, 2, 5.6770481745453605),
        (9, 5, 2.676186174229157),
        (10, 4, 0.31735664074561293),
        (10, 6, 0.47308734787878),
        (10, 8, 0.6258357354491761),
        (11, 1, -1.7701307697799304),
        (11, 3, -2.0071396306718676),
        (12, 4, -2.5388531259649034),
        (12, 6, -2.8385240872726802),
        (13, 3, 2.676186174229157),
        (14, 4, 0.8462843753216345),
    ),
}


@lru_cache(maxsize=None)
def _pyscf_cart2sph_builtin_cpu_f64(l: int) -> torch.Tensor:
    l = int(l)
    entries = _PYSCF_CART2SPH_SPARSE.get(l)
    if entries is None:
        raise ValueError(
            f"Built-in PySCF cart2sph convention covers l=0..4, got l={l}. "
            "Extend _PYSCF_CART2SPH_SPARSE before adding a higher-l AO adapter."
        )
    ncart = (l + 1) * (l + 2) // 2
    out = torch.zeros(ncart, 2 * l + 1, dtype=torch.float64)
    for row, col, value in entries:
        out[int(row), int(col)] = float(value)
    return out


@lru_cache(maxsize=None)
def _pyscf_spherical_to_ictd_cpu_f64(l: int) -> torch.Tensor:
    """Return orthogonal transform from ICTC harmonic coords to PySCF spherical AO coords.

    PySCF's `cart2sph(l)` columns define real spherical functions in PySCF AO
    ordering.  ICTC harmonics use the Gaussian-orthonormal Cartesian harmonic
    basis built in this file.  Both spans are orthonormalized with the same
    Gaussian metric before comparing coordinates, so global normalization
    constants in PySCF's real spherical harmonics do not leak into the model.
    """
    l = int(l)
    cart2sph = _pyscf_cart2sph_builtin_cpu_f64(l)
    ictd_counts = _counts_list(l)
    row_by_count = {key: idx for idx, key in enumerate(ictd_counts)}
    coeff = torch.zeros(len(ictd_counts), 2 * l + 1, dtype=torch.float64)
    for cart_row, key in enumerate(_pyscf_cartesian_counts(l)):
        coeff[row_by_count[key], :] = cart2sph[cart_row, :]

    gram = _gram_gaussian(l)
    metric = coeff.T @ gram @ coeff
    pyscf_orth = coeff @ _symmetric_matrix_invsqrt(metric)
    ictd = _harmonic_basis_cpu_f64(l)
    return (pyscf_orth.T @ gram @ ictd).contiguous()


def pyscf_spherical_to_ictd_transform(
    l: int,
    *,
    device=None,
    dtype=None,
) -> torch.Tensor:
    """Rows are PySCF spherical AO components; columns are ICTC harmonic components."""
    return _pyscf_spherical_to_ictd_cpu_f64(int(l)).to(device=device, dtype=dtype)


# DeepH's Us_openmx2wiki maps OpenMX rows into real m=-l..l order.
# The historic name of this table is retained for decoder callers. The
# PySCF cart2sph(1) columns, exceptionally, are x,y,z rather than y,z,x.
_OPENMX_TO_PYSCF_PERM: dict[int, list[int]] = {
    0: [0],
    1: [1, 2, 0],
    2: [2, 4, 0, 3, 1],
    3: [6, 4, 2, 0, 1, 3, 5],
}


# PySCF row for each ABACUS AO in order 0,+1,-1,+2,-2,... .
# In particular the p shell starts with z. Apply phases after gathering.
ABACUS_AO_CONVENTION = "abacus-signed-real-v2"
_ABACUS_TO_PYSCF_PERM: dict[int, list[int]] = {
    0: [0],
    1: [2, 0, 1],
    2: [2, 3, 1, 4, 0],
    3: [3, 4, 2, 5, 1, 6, 0],
    4: [4, 5, 3, 6, 2, 7, 1, 8, 0],
}


def _invert_perm(perm: list[int]) -> list[int]:
    """Return ``inv`` such that ``inv[perm[i]] = i`` for all i."""
    inv = [0] * len(perm)
    for i, p in enumerate(perm):
        inv[int(p)] = i
    return inv


def openmx_to_pyscf_perm(l: int) -> list[int]:
    """Return the DeepH OpenMX-to-wiki permutation, in m=-l..l order.

    For p this gives y,z,x. PySCF itself returns x,y,z for this shell.
    """
    l = int(l)
    perm = _OPENMX_TO_PYSCF_PERM.get(l)
    if perm is None:
        raise ValueError(
            f"OpenMX→PySCF permutation not tabulated for l={l}. "
            "Add the entry to _OPENMX_TO_PYSCF_PERM in ictd_orbital.py."
        )
    return list(perm)


@lru_cache(maxsize=None)
def _openmx_spherical_to_ictd_cpu_f64(l: int) -> torch.Tensor:
    """Gather the DeepH wiki rows into the physical OpenMX AO order."""
    perm = _OPENMX_TO_PYSCF_PERM.get(int(l))
    if perm is None:
        raise ValueError(
            f"OpenMX→PySCF permutation not tabulated for l={l}."
        )
    pyscf_to_ictd = _pyscf_spherical_to_ictd_cpu_f64(int(l))
    # The reference decoder uses wiki coordinates before its OpenMX
    # permutation. Its p shell and the raw PySCF p shell differ by a cycle.
    wiki = pyscf_to_ictd[[1, 2, 0]] if l == 1 else pyscf_to_ictd
    return wiki[_invert_perm(perm)].contiguous()


def openmx_spherical_to_ictd_transform(
    l: int,
    *,
    device=None,
    dtype=None,
) -> torch.Tensor:
    """Rows are OpenMX real-spherical AO components (DeepH-E3 / Bi2Te3
    convention); columns are ICTC harmonic components.

    Use this in place of :func:`pyscf_spherical_to_ictd_transform` whenever
    the underlying H matrix elements were produced by OpenMX (e.g. via
    DeepH-E3 datasets). The transform itself is identical to the PySCF
    variant; only the input row ordering differs by a pure permutation
    (see :data:`_OPENMX_TO_PYSCF_PERM`).
    """
    return _openmx_spherical_to_ictd_cpu_f64(int(l)).to(device=device, dtype=dtype)


@lru_cache(maxsize=None)
def _abacus_spherical_to_ictd_cpu_f64(l: int) -> torch.Tensor:
    """ABACUS-ordered real-spherical → ICTC harmonic transform.

    ABACUS uses the ordering ``[0, +1, -1, +2, -2, ...]`` (see
    :func:`ictc_volth.data.abacus.basis.abacus_m_order`).
    Relative to PySCF, the two real components at each |m| acquire
    (-1)**|m|. Thus p = (z, -x, -y), and xz and yz change sign for d.
    """
    perm = _ABACUS_TO_PYSCF_PERM.get(int(l))
    if perm is None:
        raise ValueError(
            f"ABACUS→PySCF permutation not tabulated for l={l}."
        )
    pyscf_to_ictd = _pyscf_spherical_to_ictd_cpu_f64(int(l))
    phase = pyscf_to_ictd.new_tensor([(-1)**((i + 1) // 2) for i in range(len(perm))])
    return (pyscf_to_ictd[perm] * phase[:, None]).contiguous()


def abacus_spherical_to_ictd_transform(
    l: int,
    *,
    device=None,
    dtype=None,
) -> torch.Tensor:
    """Rows are ABACUS real-spherical AO components (m-ordering
    ``[0, +1, -1, +2, -2, ...]``); columns are ICTC harmonic components.
    """
    return _abacus_spherical_to_ictd_cpu_f64(int(l)).to(device=device, dtype=dtype)


def harmonic_values(
    l: int,
    vectors: torch.Tensor,
    *,
    normalize: bool = True,
) -> torch.Tensor:
    """Evaluate ICTC Cartesian harmonic basis functions on 3D vectors.

    The returned tensor has shape ``(..., 2*l+1)``.  If ``normalize=True`` the
    input vectors are first projected to the unit sphere, so the values transform
    as angular features and do not carry radial magnitude.
    """
    l = int(l)
    if l < 0:
        raise ValueError(f"l must be non-negative, got {l}")
    if vectors.shape[-1] != 3:
        raise ValueError(f"vectors must have trailing dimension 3, got {tuple(vectors.shape)}")
    v = vectors
    if normalize:
        v = v / v.norm(dim=-1, keepdim=True).clamp_min(torch.finfo(v.real.dtype).eps)
    counts = _counts_list(l)
    parts = [(v[..., 0] ** a) * (v[..., 1] ** b) * (v[..., 2] ** c) for a, b, c in counts]
    monomials = torch.stack(parts, dim=-1)
    basis = _harmonic_basis_t(l, device=v.device, dtype=v.dtype)
    return monomials @ basis


@lru_cache(maxsize=None)
def _monomial_rotation_generator_cpu_f64(L: int, axis: str) -> torch.Tensor:
    counts = _counts_list(int(L))
    idx = {t: i for i, t in enumerate(counts)}
    out = torch.zeros(len(counts), len(counts), dtype=torch.float64)
    for j, (a, b, c) in enumerate(counts):
        terms: List[Tuple[float, Tuple[int, int, int]]] = []
        if axis == "x":
            if c:
                terms.append((float(c), (a, b + 1, c - 1)))
            if b:
                terms.append((float(-b), (a, b - 1, c + 1)))
        elif axis == "y":
            if a:
                terms.append((float(a), (a - 1, b, c + 1)))
            if c:
                terms.append((float(-c), (a + 1, b, c - 1)))
        elif axis == "z":
            if b:
                terms.append((float(b), (a + 1, b - 1, c)))
            if a:
                terms.append((float(-a), (a - 1, b + 1, c)))
        else:
            raise ValueError(f"axis must be x/y/z, got {axis!r}")
        for coef, key in terms:
            out[idx[key], j] += coef
    return out


@lru_cache(maxsize=None)
def _harmonic_rotation_generator_cpu_f64(l: int, axis: str) -> torch.Tensor:
    B = _harmonic_basis_t(int(l), dtype=torch.float64)
    G = _gram_gaussian(int(l))
    return (B.T @ G @ _monomial_rotation_generator_cpu_f64(int(l), str(axis)) @ B).contiguous()
