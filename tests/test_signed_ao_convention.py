"""Physical ABACUS AO coordinates and cache boundaries for the SOC decoder."""

from functools import lru_cache
from types import SimpleNamespace

import pytest
import torch
from torch.nn.functional import normalize

from ictc_volth.backends import ictd_double_cover_o3 as o3
from ictc_volth.backends import ictd_orbital
from ictc_volth.backends.ictd_orbital import (
    ABACUS_AO_CONVENTION,
    abacus_spherical_to_ictd_transform,
    harmonic_values,
    openmx_spherical_to_ictd_transform,
    pyscf_spherical_to_ictd_transform,
)
from ictc_volth.data.abacus.nao import abacus_real_solid_harmonics
from ictc_volth.models import mpnn_hamiltonian as mp


def _directions():
    rng = torch.Generator().manual_seed(328)
    return normalize(torch.randn(64, 3, generator=rng, dtype=torch.double))


def _shell(l):
    n = 2 * l + 1
    block = dict(
        l=l,
        ao_order="abacus_m_0_pos_neg",
        ao_indices=list(range(n)),
        spin_orbital_indices=list(range(2 * n)),
    )
    return dict(ao_labels=list(range(n)), basis_blocks=[block]), block


@pytest.mark.parametrize("name", [None, "abacus_m_order", ""])
def test_an_unnamed_or_unknown_orbital_order_is_refused(name):
    sample, block = _shell(1)
    layout = {k: torch.tensor([0]) for k in ("group_index", "local_index", "row_block", "col_block")}
    bundle = SimpleNamespace(table_forward_layout=dict(layout, is_diagonal=torch.tensor([True])))
    calls = (lambda: mp.block_coupled_transform(sample, block), lambda: mp.cached_block_coupled_transform(sample, block),
             lambda: mp.HamiltonianMPNN._ao_indexers_for_bundle(None, sample, bundle, [], device=torch.device("cpu"), cdtype=torch.cdouble))
    assert calls[0]().shape == (6, 6)
    for call in calls:                                        # (the last two fill their caches)
        call()
    if name is None:
        del block["ao_order"]
    else:
        block["ao_order"] = name
    for call in calls:
        with pytest.raises(ValueError, match="ao_order"):
            call()


@pytest.mark.parametrize("l", range(5))
def test_abacus_matches_native_ao_density_basis(l):
    # The AO density projection evaluates solid harmonics by an independent
    # Cartesian recurrence, without the decoder's permutation or CG tables.
    v = _directions()
    u = abacus_spherical_to_ictd_transform(l)
    actual = harmonic_values(l, v) @ u.T
    reference = abacus_real_solid_harmonics(l, v)
    torch.testing.assert_close(normalize(actual), normalize(reference), rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(u @ u.T, torch.eye(2*l+1, dtype=u.dtype), rtol=1e-11, atol=1e-11)


def test_p_axes_in_both_ao_adapters():
    axes = torch.eye(3, dtype=torch.double)
    p = harmonic_values(1, axes)
    torch.testing.assert_close(p @ pyscf_spherical_to_ictd_transform(1).T, axes)
    torch.testing.assert_close(p @ openmx_spherical_to_ictd_transform(1).T, axes)
    expected = axes[:, [2, 0, 1]] * axes.new_tensor([1, -1, -1])
    torch.testing.assert_close(p @ abacus_spherical_to_ictd_transform(1).T, expected)


@pytest.mark.parametrize("device,dtype", [
    ("cpu", torch.double),
    ("cpu", torch.float32),
    pytest.param("cuda", torch.float32, marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="requires CUDA",
    )),
])
def test_harmonic_cache_inference_then_force(monkeypatch, device, dtype):
    # Isolate both caches so the result is independent of test order.
    factory = ictd_orbital._harmonic_basis_cpu_f64.__wrapped__
    monkeypatch.setattr(ictd_orbital, "_harmonic_basis_cpu_f64", lru_cache(None)(factory))
    monkeypatch.setattr(ictd_orbital, "_HARMONIC_BASIS_T_CACHE", {})
    x = _directions().to(device=device, dtype=dtype)
    with torch.inference_mode():
        # An AO adapter may have independently initialized the CPU table.
        ictd_orbital._harmonic_basis_cpu_f64(2)
        initial = harmonic_values(2, x, normalize=False)
        cached = ictd_orbital._harmonic_basis_t(2, device=x.device, dtype=dtype)

    x.requires_grad_()
    y = harmonic_values(2, x, normalize=False)
    torch.testing.assert_close(y, initial)
    assert ictd_orbital._harmonic_basis_t(2, device=x.device, dtype=dtype) is cached
    assert not cached.is_inference()
    # The norm squared of unnormalized quadratic harmonics has degree 4.
    energy = y.square().sum(dim=-1)
    grad, = torch.autograd.grad(energy.sum(), x)
    torch.testing.assert_close((grad * x).sum(dim=-1), 4 * energy)


def _motion(name):
    if name == "inversion":
        return -torch.eye(3, dtype=torch.double), torch.eye(2, dtype=torch.cdouble)
    # Two rotations moving the slab normal. Rotations about z alone miss
    # an incorrect odd-|m| phase on every affected shell.
    x, y, z = (.5, .3, .7) if name == "oblique" else (2 * torch.pi / (3 ** 1.5),) * 3
    r = torch.tensor([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=torch.double)
    spin = torch.tensor([[z, x-1j*y], [x+1j*y, -z]], dtype=torch.cdouble)
    return torch.matrix_exp(r), torch.matrix_exp(-.5j * spin)


@lru_cache(None)
def _state_rotation(name, l):
    rotation, spin = _motion(name)
    v = _directions()
    a = abacus_real_solid_harmonics(l, v)
    b = abacus_real_solid_harmonics(l, v @ rotation.T)
    orbital = torch.linalg.lstsq(a, b).solution.T.contiguous()
    torch.testing.assert_close(a @ orbital.T, b, rtol=1e-11, atol=1e-11)
    return torch.kron(spin.contiguous(), orbital.to(torch.cdouble))


@lru_cache(None)
def _coefficient_rotation_transpose(name, k):
    rotation, _ = _motion(name)
    v = _directions()
    a = harmonic_values(k, v)
    b = harmonic_values(k, v @ rotation.T)
    return torch.linalg.lstsq(a, b).solution.to(torch.cdouble)


@pytest.mark.parametrize("row_l", range(4))
@pytest.mark.parametrize("col_l", range(4))
def test_full_reference_decoder_in_native_ao_coordinates(row_l, col_l):
    pytest.importorskip("e3nn.o3")
    # Test every independent tensor component, including spin-flip terms.
    # This exercises the composed OpenMX -> coupled -> ABACUS path.
    u = mp.block_coupled_transform(*_shell(row_l))
    w = mp.block_coupled_transform(*_shell(col_l))
    bases = mp._deeph_reference_native_decoder_bases(row_l, col_l)
    count = 0
    for k, copies in bases.items():
        ao = u @ torch.stack(copies) @ w.mH
        count += len(copies) * (2*k+1)
        for name in ("oblique", "cycle", "inversion"):
            actual = _state_rotation(name, row_l) @ ao @ _state_rotation(name, col_l).mH
            if name == "inversion":
                expected = (-1) ** (row_l + col_l) * ao
            else:
                d_t = _coefficient_rotation_transpose(name, k)
                expected = torch.einsum("qp,apij->aqij", d_t, ao)
            torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-9)
    assert count == (4*row_l+2) * (4*col_l+2)


def test_serialized_transform_and_indexer_caches_cannot_bypass_new_basis():
    sample, block = _shell(1)
    expected = mp.block_coupled_transform(sample, block)
    dtype, device = torch.cdouble, torch.device("cpu")
    key = (3, 1, (0, 1, 2), tuple(range(6)), block["ao_order"], str(device), str(dtype))
    sample["_coupled_transform_cache"] = {key: torch.zeros_like(expected)}
    layout = {k: torch.tensor([0]) for k in ("group_index", "local_index", "row_block", "col_block")}
    layout["is_diagonal"] = torch.tensor([True])
    bundle = SimpleNamespace(table_forward_layout=layout)
    legacy = ("ao_indexers_table", id(layout), str(device), str(dtype))
    sample["_predict_ao_indexers_cache"] = {legacy: []}

    def indexers():
        return mp.HamiltonianMPNN._ao_indexers_for_bundle(
            None, sample, bundle, [], device=device, cdtype=dtype,
        )

    fresh = indexers()
    assert indexers() is fresh
    item, = fresh
    torch.testing.assert_close(item.u_row_stacked[0], expected)
    torch.testing.assert_close(item.u_col_stacked[0], expected)
    assert sample["_coupled_transform_cache"][key].count_nonzero() == 0


@pytest.mark.parametrize("table", ("cg", "matrix_basis"))
def test_disk_intertwiners_reject_stale_generators(monkeypatch, table):
    # Equal labels can refer to a different choice of eigenvectors.
    ir = o3.DoubleCoverO3Irrep(0, 1)
    scalar = o3.DoubleCoverO3Irrep(0, 0, two_s=0)
    args = ir, ir, scalar, "component"
    current = o3._intertwiner_cache_key(*args)
    generators = o3._carrier_generators_cpu

    def changed(rep):
        if rep != ir:
            return generators(rep)
        phase = torch.diag(torch.tensor([1, -1], dtype=torch.cdouble))
        return tuple(phase @ g @ phase for g in generators(rep))

    with monkeypatch.context() as patch:
        patch.setattr(o3, "_carrier_generators_cpu", changed)
        patch.setattr(o3, "_generator_coordinates", o3._generator_coordinates.__wrapped__)
        stale = o3._intertwiner_cache_key(*args)
    assert stale != current

    cache = getattr(o3, f"_{table}_disk_cache")
    build = getattr(o3, f"_build_double_cover_o3_{table}_cpu").__wrapped__
    sentinel = torch.zeros(1, dtype=torch.cdouble)
    data = {args: sentinel, stale: sentinel}
    monkeypatch.setattr(cache, "_data", data)
    monkeypatch.setattr(cache, "_dirty", False)
    result = build(*args)
    assert result.abs().max() > 0
    assert build(*args) is result is data[current]


def test_shift_scale_statistics_are_recomputed_once_for_untagged_targets(tmp_path):
    # Only the expensive projection is stubbed. Exercise the actual shift
    # accumulator, bucket registration, serialization, and reload logic.
    calls = []

    def record(sample, *, collector, **kwargs):
        calls.append(sample)
        collector.record(
            torch.tensor([[[1]], [[3]]], dtype=torch.cdouble),
            l_row=1, l_col=1, k=0, onsite=True, n_row=0, n_col=0,
            species_row=None, species_col=None,
        )

    model = torch.nn.Module()
    model.anchor = torch.nn.Parameter(torch.zeros(()))
    model.model_config = {}
    model.shift_scale = mp.CGOnlyPerLShiftScale(num_species=1)
    model._head_shift_scale_use_shift = True
    model._accumulate_target_coeff_stats = record
    path = tmp_path / "shift_scale.pt"

    def initialize():
        return mp.HamiltonianMPNN.register_and_init_shift_scale(
            model, [_shell(1)[0]], target_kind="hamiltonian",
            block_cutoff=8., cache_path=str(path),
        )

    expected = initialize()
    data = torch.load(path, map_location="cpu", weights_only=False)
    assert data.pop("ao_convention") == ABACUS_AO_CONVENTION
    torch.save(data, path)
    assert initialize() == expected
    assert initialize() == expected
    assert len(calls) == 2
