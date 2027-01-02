"""The trunk's largest degree (backbone_max_l of the H0 network, --trunk-lmax of train_h0.py): the default is the network
that it was, other degrees have the carriers they should, none of them dead, stay covariant, and go through training, checkpoint and
the lock's reader."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import test_train_h0 as B
from test_cp_o3hp import hp_cuda  # noqa: F401  a fixture
from test_train_h0 import A, CPU, CUT, PKG, SKIN, T, events, load, run, write

B.SHELLS.update({9: (2, 1, 1, 1), 10: (1, 1, 1)})
K = T.importlib.import_module(f"{PKG}.models.mpnn_hamiltonian")
TRUNK = K.ICTDDeepHReferenceBackbone


def layout_of(*elements):
    return T.Layout([(z, [(l, n, m) for l, k in enumerate(B.SHELLS[z]) for n in range(1, k + 1) for m in A.m_order(l)])
                     for z in elements], A.m_order)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("lmax")
    for n, (key, split) in enumerate((("F001", "train"), ("F002", "train"), ("F003", "validation"))):
        write(root, key, split, seed=n, Z=[9, 1, 9, 1], material="f")
    write(root, "G001", "train", seed=7, Z=[9, 1, 9, 1], material="fsoc", soc=True)
    return root


@pytest.fixture(scope="module")
def frames(data):
    layout = layout_of(1, 9)
    return layout, {k: T.read(data, k, m, layout, CUT) for k, m in T.metadata(data, ["f", "fsoc"]).items()}


def test_tables():
    """At the registered degree the registered tables in their order; above it the same pattern goes on."""
    for f, node, edge in ((True, TRUNK.F_EXTENSION_FINAL_NODE_WIDTHS, TRUNK.F_EXTENSION_FINAL_EDGE_WIDTHS),
                          (False, TRUNK.FINAL_NODE_WIDTHS, TRUNK.FINAL_EDGE_WIDTHS)):
        got = TRUNK.carrier_tables(4, f_shells=f)
        assert [list(t.items()) for t in got] == [list(t.items()) for t in (TRUNK.MID_WIDTHS, node, edge)]
        for L in (1, 2, 3, 5, 6, 8):
            mid, last, final = TRUNK.carrier_tables(L, f_shells=f)
            assert set(mid) == {(l, (-1)**l) for l in range(L + 1)} and final == edge
            assert set(last) - set(mid) == {(l, -(-1)**l) for l in range(1, max(L, 2) if f else 2)}
            assert all(mid[c] == w for c, w in TRUNK.MID_WIDTHS.items() if c in mid)
            assert all(last[c] == w for c, w in node.items() if c in last) and all(w == last[l, (-1)**l] for (l, _), w in last.items())
    assert [TRUNK.carrier_tables(9)[0][l, (-1)**l] for l in range(10)] == [64, 32, 16, 8, 8, 4, 4, 2, 2, 1]


def test_default_is_what_it_was():
    """Without the option and with it at 4: one spec, one network; the contract of the registered layout has no other degree."""
    layout = layout_of(1, 9)
    spec = T.network_spec(layout, CUT, SKIN)
    assert T.network_spec(layout, CUT, SKIN, trunk_lmax=4) == spec and "backbone_max_l" not in spec["model_config"]
    other = T.network_spec(layout, CUT, SKIN, trunk_lmax=6)
    assert other["layout"] == "scalable" and other["model_config"]["backbone_max_l"] == 6
    a, b = (T.build(A, dict(spec, layout="scalable", model_config=dict(spec["model_config"], **more)), CPU, 3)
            for more in ({}, dict(backbone_max_l=4)))
    assert list(a.state_dict()) == list(b.state_dict())
    assert all(torch.equal(u, v) for u, v in zip(a.state_dict().values(), b.state_dict().values()))
    with pytest.raises(ValueError, match="authoritative-parity layout contract has backbone_max_l=4"):
        T.build(A, dict(spec, layout="authoritative-parity", model_config=dict(other["model_config"], radial_basis=128,
                                                                               ictd_fusion_distance_basis=64)), CPU, 3)
    for bad in (0, 5.5, True, 12):
        with pytest.raises(ValueError, match="whole number"):
            T.network_spec(layout, CUT, SKIN, trunk_lmax=bad)
        with pytest.raises(ValueError, match="backbone_max_l must be a whole number"):                 # nor does the package cut it down
            T.build(A, dict(other, model_config=dict(other["model_config"], backbone_max_l=bad)), CPU, 3)
    was = TRUNK.__init__                                    # a package that does not know the option is found out
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(TRUNK, "__init__", lambda self, **kw: was(self, **dict(kw, backbone_max_l=None)))
        with pytest.raises(RuntimeError, match="largest l 4, not 6"):
            T.build(A, other, CPU, 3)


@pytest.mark.parametrize("L, last", [(1, 6), (2, 6), (3, 5), (5, 5), (6, 6), (7, 7)])
def test_other_degrees(frames, L, last):
    """What the self loops hold, and that every carrier of the last edge update is filled somewhere; the sums over the neighbours
    are made for what is still missing only; H turns with the frame. last: what the last edge update needs of the bond harmonics."""
    layout, fs = frames
    spec = T.network_spec(layout, CUT, SKIN, trunk_lmax=L)
    net = T.build(A, spec, CPU, 3)
    trunk, sums = net.geometry_model.backbone, net.reference_operator_onsite_sums
    assert trunk.backbone_max_l == L and len(trunk.bond_component_scales) == last + 1
    assert [u.conv.tp.bond_lmax for u in (*trunk.node_updates, *trunk.edge_updates)] == [L] * 5 + [last]
    natural, other = A.onsite.missing_onsite_carriers(net.geometry_model, layout.shells)
    assert set(natural) == {(l, (-1)**l) for l in range(L + 1, 7)} and (sums is None) == (L >= 6)
    assert {l for l, _ in other} == {0, *range(max(L, 2), 8)}
    s, args, _ = T.sample(A, layout, fs["F001"], spec)
    with torch.no_grad():
        feat = net._backbone_features(s, **args)
    rows, held = feat["self_loop_edge_idx"], A.onsite.self_loop_carriers(trunk)
    for c, x in feat["edge_equiv_o3_reference"].items():
        assert float(x.abs().max()) > 1.e-6, c
        assert (float(x[rows].abs().max()) > 1.e-6) == (c in held), c
    for c, x in feat["node_equiv_o3_reference"].items():
        assert float(x.abs().max()) > 1.e-6, c
    if sums is not None:                                    # their maps filled at random, their scales one
        g = torch.Generator().manual_seed(5)
        with torch.no_grad():
            for c in sums.carriers:
                sums.scale(c).fill_(1.)
                w = sums.weights[sums._name(c)]
                w.copy_(.3 * torch.randn(w.shape, generator=g))
    for key in ("F001", "G001"):
        off = T.symmetry(A, net, layout, fs[key], spec)
        assert all(v < T.TOL for v in off.values()), (key, off)


def test_training(data, tmp_path):
    """--trunk-lmax in training, in the checkpoint, for the lock's reader and its features; a run goes on with its own degree only."""
    args = ("--materials", "f", "--trunk-lmax", "6")
    run(data, tmp_path / "a", *args, "--stop-after", "2")
    assert all(u["passed"] for u in events(tmp_path / "a", "checks"))
    st = load(tmp_path / "a/last.pt")
    assert st["manifest"]["model_config"]["backbone_max_l"] == 6 and st["manifest"]["layout"] == "scalable"
    assert not any("onsite_sums" in k for k in st["model"])                     # nothing is missing
    with pytest.raises(ValueError, match="of another run"):
        run(data, tmp_path / "b", "--materials", "f", "--resume", str(tmp_path / "a/last.pt"))
    run(data, tmp_path / "b", *args, "--resume", str(tmp_path / "a/last.pt"), "--stop-after", "3")
    wide = {f"{l},{p}": 2 * w for (l, p), w in TRUNK.carrier_tables(6)[0].items()}                  # --widths with the new carriers
    net = T.build(A, T.network_spec(layout_of(1, 9), CUT, SKIN, trunk_lmax=6, widths={"mid_widths": wide}), CPU, 3)
    assert net.geometry_model.backbone.mid_widths_effective[6, 1] == wide["6,1"] == 8
    with pytest.raises(ValueError, match="exactly the authoritative carrier set"):
        T.build(A, T.network_spec(layout_of(1, 9), CUT, SKIN, widths={"mid_widths": wide}), CPU, 3)
    h0t = pytest.importorskip("ictc_volth.charge_lock.h0_trunk")
    t = h0t.H0Trunk.from_h0_checkpoint(tmp_path / "a/last.pt", dict(h0t.SPEC, package=PKG))
    assert t.decoder.backbone.backbone_max_l == 6 and (6, 1) in {(l, p) for l, p, _ in t.layout}
    pytest.importorskip("vesin_torch")
    layout, rel = layout_of(1, 9), lambda a, b: float((a - b).norm() / b.norm())
    f = T.read(data, "F003", T.metadata(data, ["f"])["F003"], layout, CUT)
    Z, R = torch.tensor(f.Z), T.orbital_rotation(layout, (0., 0., .7))[0]        # the cell of a film stays one
    u, v = (t.features(f.x @ q.T, f.c @ q.T, Z, "vesin_torch_cell_list") for q in (torch.eye(3, dtype=torch.float64), R))
    assert u.shape == (4, t.dim) and torch.isfinite(u).all() and rel(v, u) < 1.e-4


def crowd(layout, n=(3, 3, 4)):
    """A frame with edges enough for the fast kernels (2048): a loose stack of n atoms of two elements."""
    g = np.random.default_rng(4)
    x = np.stack(np.meshgrid(*(2.6 * np.arange(k) for k in n), indexing="ij"), -1).reshape(-1, 3) + g.normal(size=(np.prod(n), 3)) * .2
    c = torch.tensor(np.diag([2.6 * n[0], 2.6 * n[1], 30.]))
    i, j, t, _ = T.neighbours(torch.tensor(x), c, CUT)
    return SimpleNamespace(x=torch.tensor(x), c=c, Z=[9, 1] * (len(x) // 2), i=i, j=j, T=t)


@pytest.mark.parametrize("L, training, frozen", [(1, "bond_frame_training", "bond_frame_geometry"), (2, "bond_frame_training", "bond_frame_geometry"),
                                                 (3, "bond_frame_training", "bond_frame_geometry"), (6, "bond_frame_training", "bond_frame_geometry"),
                                                 (7, "bond_frame_training", "bond_frame_geometry"), (8, "banked_training", "banked_geometry")])
def test_fast_kernels(hp_cuda, L, training, frozen):  # noqa: F811
    """The whole trunk on the GPU, fast against plain: the last edges and their gradients in all weights by name, and with frozen
    weights the atoms' features and the last edges with their forces; all six products (five without the last edges) take the
    path they should."""
    if L > 7 and torch.cuda.get_device_properties(0).total_memory < 30e9:
        pytest.skip("takes 23 GB of GPU memory")
    hp, dev = T.importlib.import_module(f"{PKG}.models.hp_runtime"), torch.device("cuda")
    layout = layout_of(1, 9)
    mid, node, _ = TRUNK.carrier_tables(L)                 # fewer channels: with all of them degree 8 fills a card of 40 GB
    part = 4 if L < 7 else 16
    narrow = {name: {f"{l},{p}": max(1, w // part) for (l, p), w in table.items()} for name, table in (("mid_widths", mid), ("final_node_widths", node))}
    spec = T.network_spec(layout, CUT, SKIN, trunk_lmax=L, onsite_sums=None, widths=narrow)
    f, trunk = crowd(layout), T.build(A, spec, dev, 3).geometry_model.backbone
    s, _, _ = T.sample(A, layout, f, spec, whole=False)
    names = [k for k, _ in trunk.named_parameters()]
    g = torch.Generator().manual_seed(1)
    probe = {}

    def loss(out):
        for c, v in out.items():
            probe.setdefault(c, torch.randn(v.shape, generator=g).to(v))
        return sum((v * probe[c]).sum() for c, v in out.items())

    def both(call, want, count, **more):
        res = []
        for fast in (False, True):
            hp.configure_eager_hp(trunk, enabled=fast, frame_max_rank=7, **(more if fast else {}))
            with hp.eager_hp_trace() as trace:
                res.append(call())
            assert not fast or trace.get(want) == count, trace
        (a, da), (b, db) = res
        assert [k for k, u in zip(names, da) if u is None] == [k for k, u in zip(names, db) if u is None]
        assert abs(float(b - a)) < 1.e-4 * sum(float(v.norm()) for v in probe.values())
        da, db = (torch.cat([u.flatten() for u in d if u is not None]) for d in (da, db))
        assert float((db - da).norm() / da.norm()) < 3.e-5

    def train():
        v = loss(trunk(s, dev, torch.float32)["edge_equiv_o3_reference"])
        return v.detach(), torch.autograd.grad(v, list(trunk.parameters()), allow_unused=True)

    def force(nodes):
        x = f.x.to(dev, torch.float32).requires_grad_()
        v = loss(trunk(dict(s, pos=x), dev, torch.float32, node_invariants_only=nodes)[f"{'node' if nodes else 'edge'}_equiv_o3_reference"])
        return v.detach(), torch.autograd.grad(v, [x])

    trunk.train().requires_grad_(True)
    both(train, training, 6)
    trunk.eval().requires_grad_(False)
    for nodes, count in ((True, 5), (False, 6)):
        names, probe = ["x"], {}
        both(lambda: force(nodes), frozen, count, banked_geometry=True, bond_frame_geometry=True)
