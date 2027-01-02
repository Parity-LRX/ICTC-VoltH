"""Checks of the fast kernels on the H0 network with f shells, and of its force path."""

import math
from types import SimpleNamespace

import pytest
import torch

from ictc_volth.models.hp_runtime import (
    audit_eager_hp_basis,
    configure_eager_hp,
    eager_hp_trace,
)
from ictc_volth.models.mpnn_hamiltonian import (
    ICTDDeepHReferenceBackbone,
    _ReferenceEquiConv,
    _ReferenceSeparateWeightTP,
    _bond_harmonic_values,
    _exact_zero_vector_norm,
    _quintic_transition_envelope,
)


def _backbone():
    return ICTDDeepHReferenceBackbone(
        hidden_dim=32, num_layers=3, radial_basis=128, cutoff=8.,
        max_atomic_number=83, max_geometric_l=7, species_list=[52, 83],
        smooth_cutoff=True, cutoff_mode="full-aij", environment_skin_angstrom=.5,
    )


def test_cp_hp_cpu_preserves_state_and_default():
    net = _backbone()
    keys = tuple(net.state_dict())
    ids = tuple(map(id, net.parameters()))
    tps = [layer.conv.tp for layer in (*net.node_updates, *net.edge_updates)]
    assert not any(getattr(tp, "indexed_graph_fast_path", False) for tp in tps)
    assert not configure_eager_hp(SimpleNamespace(geometry_model=SimpleNamespace(backbone=net)))
    assert not any(tp.indexed_graph_fast_path for tp in tps)
    assert net._hp_bond_frame_lmax is None
    assert net._hp_training_frame_lmax is None
    assert [tp._hp_frame_eligible for tp in tps] == [True] * 5 + [False]
    assert not configure_eager_hp(net, frame_max_rank=7)
    assert all(tp._hp_frame_eligible for tp in tps)
    assert not configure_eager_hp(net, enabled=False)
    assert tuple(net.state_dict()) == keys
    assert tuple(map(id, net.parameters())) == ids


def test_cp_hp_three_axes_catch_cg_error_invisible_to_axis_probe():
    # The rank-one ICTC polynomials are z,y,x. Flipping both transverse
    # components commutes with z rotations and leaves a polar bond unchanged.
    tp = _ReferenceSeparateWeightTP([{(0, 1): 2}], {(1, -1): 2})
    tp.cg_0 = tp.cg_0.clone()
    old = tp.cg_0.clone()
    assert not audit_eager_hp_basis(tp)["fallback"]
    tp.cg_0[:, 1:].neg_()
    torch.testing.assert_close(tp.cg_0[:, 0], old[:, 0])
    report = audit_eager_hp_basis(tp)
    assert "three-axis" in report["fallback"][""]
    assert report["maximum_generator_residual"] > .1
    tp.cg_0.copy_(old)
    assert not audit_eager_hp_basis(tp)["fallback"]


def test_cp_hp_detects_inconsistent_equal_rank_maps_after_buffer_replacement():
    tp = _ReferenceSeparateWeightTP([{(0, 1): 2}] * 3, {(1, -1): 2})
    assert not audit_eager_hp_basis(tp)["fallback"]
    tp.cg_1 = -tp.cg_1
    # Either sign is independently covariant. Sharing a single map in this
    # state would alter the relative sign of just one input stream.
    report = audit_eager_hp_basis(tp)
    assert "inconsistent repeated" in report["fallback"][""]
    tp.cg_1 = tp.cg_0.clone()
    assert not audit_eager_hp_basis(tp)["fallback"]


def _graph(device, dtype, edges, *, geometry=True, frame_rank=3, directional=False, trunk=4):
    rng = torch.Generator(device=device).manual_seed(212)
    node_widths = {(0, 1): 4, (1, -1): 2, (1, 1): 3, (2, 1): 3}
    edge_widths = {(0, 1): 4, (1, -1): 3, (2, 1): 4}
    output_widths = {(0, 1): 4, (0, -1): 2, (1, 1): 3, (2, 1): 5, (3, -1): 4}
    if frame_rank == 7:
        node_widths[(4, 1)] = 2
        output_widths.update({(6, 1): 2, (6, -1): 3, (7, 1): 2})
    if trunk > 4:                                            # the layers of a trunk of larger degree
        node_widths.update({(5, -1): 2, (5, 1): 1, (6, 1): 2})
        edge_widths.update({(5, -1): 1, (6, 1): 2})
        output_widths.update({(4, -1): 1, (5, -1): 2, (5, 1): 2})
    conv = _ReferenceEquiConv(
        [node_widths, node_widths, edge_widths], output_widths, radial_basis=8, bond_lmax=trunk,
    ).to(device=device, dtype=dtype)

    def random(*sizes):
        return torch.randn(*sizes, dtype=dtype, device=device, generator=rng)

    def carriers(n, widths):
        return {
            key: random(n, 2 * key[0] + 1, c).transpose(1, 2).requires_grad_()
            for key, c in widths.items()
        }

    node, edge = carriers(19, node_widths), carriers(edges, edge_widths)
    x = random(19, 3)
    if directional:
        # Include both poles and an off-axis direction. No Cartesian axis
        # needs a special derivative in the rotation-generator formula.
        x[:4] = x.new_tensor([[0., 0., 0.], [0., 0., 1.1], [0., 0., -1.3], [.4, .9, .3]])
    x.requires_grad_(geometry)
    row = torch.arange(edges, device=device)
    src, dst = row % 19, (row // 3) % 19
    shift = torch.zeros(edges, 3, dtype=dtype, device=device)
    shift[::9, 0] = 1
    dst[::4] = src[::4]
    if directional:
        src[1:4] = 0
        dst[1:4] = row[1:4]
        later = (row >= edges // 4) & (src == dst)  # self edges in the first tiles only
        dst[later] = (dst[later] + 1) % 19
    radial_scale = torch.arange(1, 9, dtype=dtype, device=device)
    scales = tuple(math.sqrt(math.prod(range(1, 2 * l + 2, 2))) for l in range(trunk + 1))
    probe = random(*x.shape)
    dual = {
        key: random(edges, width, 2 * key[0] + 1)
        for key, width in output_widths.items()
    } if directional else None

    def run(path, *, with_second=True, partial=False):
        vec = x[dst] - x[src] + 7.75 * shift
        self_loop = (src == dst) & (shift == 0).all(-1)
        dist = _exact_zero_vector_norm(vec, self_loop)
        envelope = _quintic_transition_envelope(dist, 8., 8.5)
        radial = torch.exp(-(dist[:, None] - radial_scale).square())
        bond = {
            l: (scale * _bond_harmonic_values(l, vec, src, dst, shift)).unsqueeze(-2)
            for l, scale in enumerate(scales)
        }
        if path == "indexed":
            out = conv([node, node, edge], bond, radial, envelope, node_indices=(src, dst))
        else:
            conv.tp.indexed_graph_fast_path = path != "base"
            conv.tp.banked_angular_fast_path = path != "base"
            conv.tp._hp_frame_eligible = True
            conv.tp._hp_banked_geometry = path in ("banked_geometry", "frame_geometry")
            conv.tp._hp_frame_geometry = path == "frame_geometry"
            if path in ("frame", "frame_geometry"):
                from ictc_volth.models._bond_frame_tp import with_bond_frames
                spec = SimpleNamespace(
                    _hp_training_frame_lmax=frame_rank, _hp_bond_frame_lmax=frame_rank,
                    _hp_geometry_frame_lmax=frame_rank if path == "frame_geometry" else None,
                    training=conv.training, bond_component_scales=scales,
                )
                bond = with_bond_frames(spec, vec, bond, topology=(src, dst, shift))
            out = conv.forward_graph(node, edge, bond, radial, src, dst, envelope)
        if not torch.is_grad_enabled():
            return out
        selected = tuple(out)[-1:] if partial else tuple(out)
        loss = sum(out[k].square().mean() for k in selected)
        if dual is not None:
            # An invariant norm alone misses the orientation of a pure harmonic.
            loss = loss + sum((out[k] * dual[k]).sum() / math.sqrt(out[k].numel()) for k in selected)
        args = (*node.values(), *edge.values(), *(p for p in conv.parameters() if p.requires_grad))
        if geometry:
            args = (x, *args)
        grads = torch.autograd.grad(loss, args, create_graph=with_second, allow_unused=True)
        if not with_second:
            return out, grads
        if geometry:
            # Mixed force/parameter gradients and a Hessian-vector product.
            direction = (grads[0] * probe).sum()
            assert grads[0].isfinite().all()
            partner = conv.tp.left_weights[0] if conv.tp.left_weights[0].requires_grad else conv.radial_mlp[0].weight
            second = torch.autograd.grad(direction, (x, partner))
        else:
            second = torch.autograd.grad(grads[0].sum(), (args[0], conv.tp.left_weights[0]))
        return out, grads, second

    return conv, run


def test_cp_hp_indexed_preserves_coordinate_and_mixed_derivatives():
    torch.manual_seed(553)
    _, run = _graph("cpu", torch.float64, 101)
    torch.testing.assert_close(run("indexed"), run("base"), atol=2.e-11, rtol=2.e-10)


@pytest.fixture
def hp_cuda():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires a CUDA device with compute capability >= 8")
    pytest.importorskip("triton")
    initial = torch.get_float32_matmul_precision()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.manual_seed(553)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(False)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        torch.set_float32_matmul_precision(initial)


@pytest.mark.parametrize("path", ["frame", "banked", "geometry", "banked_geometry"])
def test_cp_hp_paths_keep_live_weights_and_gradients(hp_cuda, path):
    geometry = path in ("geometry", "banked_geometry")
    conv, run = _graph("cuda", torch.float32, 2063, geometry=geometry)
    trace_key = {"frame": "bond_frame_training", "banked": "banked_training",
                 "geometry": "indexed_geometry", "banked_geometry": "banked_geometry"}[path]
    expected = run("base")
    with eager_hp_trace() as traces:
        actual = run(path)
    assert traces[trace_key] == 1
    if path == "frame":
        assert traces["radial_fused"] == 1
    torch.testing.assert_close(actual, expected, atol=3.e-5, rtol=3.e-5)
    with torch.no_grad():
        conv.tp.left_weights[0].mul_(1.5)
        conv.tp.right_weights[-1].add_(.125)
    torch.testing.assert_close(
        run(path, with_second=False), run("base", with_second=False),
        atol=3.e-5, rtol=3.e-5,
    )
    conv.eval()
    with torch.no_grad():
        torch.testing.assert_close(run(path), run("base"), atol=3.e-5, rtol=3.e-5)


@pytest.mark.parametrize("path", ["banked", "geometry", "banked_geometry"])
def test_cp_hp_paths_of_a_larger_trunk(hp_cuda, path):
    _, run = _graph("cuda", torch.float32, 2063, geometry=path != "banked", frame_rank=7, trunk=6)
    torch.testing.assert_close(run(path), run("base"), atol=3.e-5, rtol=3.e-5)


@pytest.mark.parametrize("degree, last, frames", [(2, 6, True), (3, 5, True), (5, 5, True), (6, 6, True), (8, 8, False)])
def test_cp_hp_trunk_degrees(degree, last, frames):
    net = ICTDDeepHReferenceBackbone(
        hidden_dim=32, num_layers=3, radial_basis=128, cutoff=8., max_atomic_number=83, max_geometric_l=7,
        species_list=[52, 83], smooth_cutoff=True, cutoff_mode="full-aij", environment_skin_angstrom=.5,
        layout_contract="scalable", backbone_max_l=degree,
    )
    tps = [layer.conv.tp for layer in (*net.node_updates, *net.edge_updates)]
    assert [tp.bond_lmax for tp in tps] == [degree] * 5 + [last]
    assert not configure_eager_hp(net, frame_max_rank=7)     # no GPU: nothing is on, but what could be is known
    assert [tp._hp_frame_eligible for tp in tps] == [frames] * 6


@pytest.mark.parametrize("trunk", [4, 6])
def test_cp_hp_rank_seven_output(hp_cuda, trunk):
    conv, run = _graph("cuda", torch.float32, 2063, geometry=False, frame_rank=7, trunk=trunk)
    with eager_hp_trace() as trace:
        actual = run("frame", with_second=False)
    assert trace["bond_frame_training"] == 1
    assert actual[0][7, 1].abs().max() > 0
    torch.testing.assert_close(
        actual, run("base", with_second=False), atol=3.e-5, rtol=3.e-5,
    )
    conv.eval()
    with torch.no_grad():
        torch.testing.assert_close(run("frame"), run("base"), atol=3.e-5, rtol=3.e-5)


def test_cp_hp_incompatible_live_cg_preserves_original_eager_path(hp_cuda):
    conv, run = _graph("cuda", torch.float32, 2063, geometry=False)
    assert not audit_eager_hp_basis(conv)["fallback"]
    conv.tp.cg_0 = -conv.tp.cg_0
    assert audit_eager_hp_basis(conv)["fallback"]
    with eager_hp_trace() as trace:
        actual = run("frame", with_second=False)
    assert trace == {"incompatible_cg": 1}
    torch.testing.assert_close(actual, run("base", with_second=False), atol=3.e-5, rtol=3.e-5)


@pytest.mark.parametrize("refreeze", [False, True])
def test_cp_hp_fused_adamw_eval_sees_live_parameters(hp_cuda, refreeze):
    """Fused AdamW need not increment tensor version counters."""
    conv, run = _graph("cuda", torch.float32, 2063, geometry=False)
    opt = torch.optim.AdamW(conv.tp.parameters(), lr=.03, weight_decay=0., fused=True)
    conv.eval()
    conv.tp.requires_grad_(not refreeze)
    with torch.inference_mode():
        before = run("frame")
        torch.testing.assert_close(before, run("base"), atol=3.e-5, rtol=3.e-5)
    assert hasattr(conv.tp, "_bond_frame_plan") == refreeze
    conv.tp.requires_grad_(True)
    conv.train()
    run("frame", with_second=False)
    assert not hasattr(conv.tp, "_bond_frame_plan")
    layout = conv.tp._training_frame_plan[2]
    for p in conv.tp.parameters():
        p.grad = torch.full_like(p, .125)
    opt.step()
    conv.eval()
    conv.tp.requires_grad_(not refreeze)
    with torch.no_grad():
        after = run("frame")
        assert any((before[k] - y).abs().max() > 1.e-4 for k, y in after.items())
        torch.testing.assert_close(after, run("base"), atol=3.e-5, rtol=3.e-5)
    assert conv.tp._training_frame_plan[2] is layout


@pytest.mark.parametrize("rank, trunk", [(3, 4), (7, 4), (7, 6)])
def test_cp_hp_frozen_frame_coordinate_adjoint(hp_cuda, monkeypatch, rank, trunk):
    from ictc_volth.models import _bond_frame_geometry

    # Force multiple tiles with differing numbers of zero bonds.
    monkeypatch.setattr(_bond_frame_geometry, "_WORKSPACE_BYTES", 192 * 2**10)
    tiles, zeros = _bond_frame_geometry._tiles, set()

    def spy(*args):
        for tile in tiles(*args):
            zeros.add(tile[-1] > 0)
            yield tile

    monkeypatch.setattr(_bond_frame_geometry, "_tiles", spy)
    conv, run = _graph("cuda", torch.float32, 2063, frame_rank=rank, directional=True, trunk=trunk)
    conv.eval().tp.requires_grad_(False)
    for second, partial in ((False, False), (False, True), (True, False)):
        expected = run("base", with_second=second, partial=partial)
        with eager_hp_trace() as trace:
            actual = run("frame_geometry", with_second=second, partial=partial)
        assert trace == {"bond_frame_geometry": 1, "radial_fused": 1}
        torch.testing.assert_close(actual, expected, atol=3.e-5, rtol=4.e-5)
        dx, reference = actual[1][0], expected[1][0]
        assert (dx - reference).norm() / reference.norm() < 1.e-5
    assert zeros == {False, True}
    # An unfrozen optimizer path must never use the frozen-weight adjoint.
    conv.tp.requires_grad_(True)
    with eager_hp_trace() as trace:
        actual = run("frame_geometry", with_second=False)
    assert trace.get("banked_geometry") == 1
    torch.testing.assert_close(actual, run("base", with_second=False), atol=3.e-5, rtol=4.e-5)


def test_cp_hp_frame_pure_angular_force_and_zero_bonds(hp_cuda):
    from ictc_volth.models._bond_frame_tp import with_bond_frames

    # Isolate the angular term. No derivative can hide in the radial MLP.
    conv = _ReferenceEquiConv([{(0, 1): 3}] * 3, {(0, 1): 2, (1, -1): 4}, 8)
    conv.cuda().eval().requires_grad_(False)
    conv.tp._hp_frame_eligible = conv.tp._hp_frame_geometry = True
    conv.tp.banked_angular_fast_path = conv.tp._hp_banked_geometry = True
    n = 2063
    row = torch.arange(n, device="cuda")
    src, dst = row % 13, (row + 1) % 13
    dst[::31] = src[::31]
    shifts = torch.zeros(n, 3, device="cuda")
    shifts[::62, 2] = 1
    zero = (src == dst) & shifts.eq(0).all(-1)
    vectors = torch.randn(n, 3, device="cuda")
    vectors[::62] = vectors.new_tensor([0., 0., 2.])
    vectors[zero] = 0
    vectors.requires_grad_()
    node = {(0, 1): torch.randn(13, 3, 1, device="cuda")}
    edge = {(0, 1): torch.randn(n, 3, 1, device="cuda")}
    probe = torch.randn(n, 4, 3, device="cuda")
    radial = torch.randn(n, 8, device="cuda")
    scales = tuple(math.sqrt(math.prod(range(1, 2 * l + 2, 2))) for l in range(5))
    spec = SimpleNamespace(_hp_geometry_frame_lmax=1, training=False, bond_component_scales=scales)

    def run(fast, conv=conv, change=None, backward=False, **more):
        conv.tp.indexed_graph_fast_path = fast
        bond = {
            l: (c * _bond_harmonic_values(l, vectors, src, dst, shifts)).unsqueeze(-2)
            for l, c in enumerate(scales)
        }
        if fast:
            bond = with_bond_frames(spec, vectors, bond, topology=(src, dst, shifts))
        out = conv.forward_graph(node, edge, bond, radial, src, dst, None)
        if change is not None:
            change()
        if backward:                                         # into the weights too
            vectors.grad = None
            (out[1, -1] * probe).sum().backward()
            return vectors.grad
        return torch.autograd.grad((out[1, -1] * probe).sum(), vectors, **more)[0]

    expected = run(False)
    with eager_hp_trace() as trace:
        gradient = run(True)
    assert trace["bond_frame_geometry"] == 1
    assert gradient[zero].count_nonzero() == 0
    assert gradient[::62].norm() > 0
    assert (gradient - expected).norm() / expected.norm() < 5.e-6
    assert (gradient * vectors).sum(-1).norm() / (gradient * vectors.norm(dim=-1, keepdim=True)).norm() < 2.e-6
    close = lambda a, b: (a - b).norm() / b.norm() < 5.e-6  # noqa: E731
    # A replica's weights are no parameters of its own. Trainable ones still keep it off this path and get their gradients.
    replica = lambda: torch.nn.parallel.replicate(conv, [0])[0]  # noqa: E731
    with eager_hp_trace() as trace:
        assert close(run(True, replica()), expected)
    assert trace.get("bond_frame_geometry") == 1
    path = next(k for k, (_, _, _, kind, out, _) in enumerate(conv.tp.path_specs) if kind != "gate" and out == (1, -1))
    left, right, table = conv.tp.left_weights, conv.tp.right_weights, getattr(conv.tp, f"cg_{path}")
    conv.tp.requires_grad_(True)
    slopes = []
    for fast in (False, True):
        conv.tp.zero_grad()
        with eager_hp_trace() as trace:
            assert close(run(fast, replica(), backward=True), expected)
        assert "bond_frame_geometry" not in trace and ("banked_geometry" in trace) == fast
        slopes.append((left[path].grad.clone(), right[path].grad.clone()))
    for plain, other in zip(*slopes):
        assert close(other, plain) and plain.norm() > 0
    conv.tp.requires_grad_(False)
    # Higher derivatives are those of the forward pass: of the weights and tables it used, also if others are put in later.
    assert close(run(True, create_graph=True), expected)
    with torch.autograd.graph.save_on_cpu():
        assert close(run(True, create_graph=True), expected)

    def others():
        left[path] = torch.nn.Parameter(-2 * left[path], requires_grad=False)
        setattr(conv.tp, f"cg_{path}", 3 * table)

    was, sign = left[path], right[path].clone()
    assert close(run(True, change=others, create_graph=True), expected)
    assert not close(run(True), expected)
    left[path] = was
    setattr(conv.tp, f"cg_{path}", table)
    assert close(run(True), expected)
    # A change in place cannot be undone: an error, for a replica's weights too.
    for module in (conv, replica()):
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            run(True, module, change=lambda m=module: m.tp.right_weights[path].neg_(), create_graph=True)
        module.tp.right_weights[path].neg_()
    assert torch.equal(right[path], sign) and close(run(True), expected)
    # An accidental zero on an unrelated pair is not a strict self edge.
    with torch.no_grad():
        vectors[1].zero_()
    assert not hasattr(with_bond_frames(spec, vectors, {}, topology=(src, dst, shifts)), "rotations")


def test_cp_hp_dispatch_rejects_unrelated_models():
    with pytest.raises(TypeError, match="backbone"):
        configure_eager_hp(torch.nn.Linear(2, 3))
