"""models/onsite_neighbour_sums.py and its use by scripts/train_h0.py: the parts of the blocks on the atoms that
the trunk's self loops cannot hold. Made-up materials as in test_train_h0.py, one element with an f shell."""
import json

import numpy as np
import pytest
import torch

import test_train_h0 as B
from test_train_h0 import A, CPU, CUT, SKIN, T, events, load, run, write

if A.onsite is None:
    pytest.skip("a package without on-site neighbour sums", allow_module_level=True)
B.SHELLS.update({9: (2, 1, 1, 1), 10: (1, 1, 1), 11: (1, 0, 0, 1), 12: (1, 1, 2, 2)})
MOVES = dict(rotation=((.5, .3, .7), False), other=((-1.1, .4, .2), False), inversion=((0., 0., 0.), True), both=((.2, -.8, .6), True))


def layout_of(*elements):
    return T.Layout([(z, [(l, n, m) for l, k in enumerate(B.SHELLS[z]) for n in range(1, k + 1) for m in A.m_order(l)])
                     for z in elements], A.m_order)


def network(layout, seed=3, sums=.5, size=.3, **more):
    """The network; with sums: their maps filled at random, their scales one. size: of the maps."""
    net = T.build(A, T.network_spec(layout, CUT, SKIN, onsite_sums=sums, **more), CPU, seed)
    s = net.reference_operator_onsite_sums
    if s is not None:
        g = torch.Generator().manual_seed(5)
        with torch.no_grad():
            for c in s.carriers:
                s.scale(c).fill_(1.)
                w = s.weights[s._name(c)]
                w.copy_(size * torch.randn(w.shape, generator=g))
    return net


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("onsite")
    for n, (key, split) in enumerate((("F001", "train"), ("F002", "train"), ("F003", "validation"))):
        write(root, key, split, seed=n, Z=[9, 1, 9, 1], material="f")
    write(root, "G001", "train", seed=7, Z=[9, 1, 9, 1], material="fsoc", soc=True)
    write(root, "D001", "train", seed=8, Z=[10, 1, 10, 1], material="d")
    return root


@pytest.fixture(scope="module")
def frames(data):
    layout = layout_of(1, 9)
    return layout, {k: T.read(data, k, m, layout, CUT) for k, m in T.metadata(data, ["f", "fsoc"]).items()}


def dense(net, layout, f, **own):
    s, args, table = T.sample(A, layout, f, T.network_spec(layout, CUT, SKIN))
    g = T.predict(net, s, args)
    return T.dense(g, T.where(g, table, layout.n), f.Y.shape)


@pytest.mark.parametrize("elements, wants", [
    ((1, 9), {(5, -1), (6, 1)}),                            # s p d f
    ((1, 10), set()),                                       # s p d: the trunk holds all; the head's f shell is padding
    ((1, 8), set()),
    ((10, 11), {(6, 1)}),                                   # d on one element, f on the other: no d-f block on an atom
    ((9, 12), {(5, -1), (6, 1)})])
def test_what_is_missing(elements, wants):
    """The list follows from the shells of the elements and from the trunk, with the spin copies; nothing is built for none."""
    layout = layout_of(*elements)
    net = network(layout)
    sums, model = net.reference_operator_onsite_sums, net.geometry_model
    natural, other = A.onsite.missing_onsite_carriers(model, layout.shells)
    assert set(natural) == wants and all(p == -(-1)**l for l, p in other)
    assert (sums is None) == (not wants)
    if wants:
        assert set(sums.carriers) == wants and sums.unserved == other
        assert all(w == 2 * model._reference_direct_complex_widths[c] for c, w in sums.carriers.items())
        assert sums.reach == pytest.approx(CUT + SKIN) and sums.fade_from == pytest.approx(.8 * CUT)
    held = A.onsite.self_loop_carriers(model.backbone)
    assert max(l for l, _ in held) == 4 and (4, 1) in held
    s = [(l, n) for l, k in enumerate(B.SHELLS[elements[-1]]) for n in range(k)]
    need = {(j, (-1)**(a + b)) for a, _ in s for b, _ in s for k in range(abs(a - b), a + b + 1) for j in range(abs(k - 1), k + 2)}
    assert need <= set(A.onsite.needed_onsite_carriers(model, {1: B.SHELLS[elements[-1]]}))


def test_self_loops_hold_what_is_said(frames):
    """Measured: on the strict self loops the last edge update gives nothing for the carriers said to be missing, and something
    for the others that the blocks on the atoms need."""
    layout, f = frames[0], frames[1]["F001"]
    net = network(layout, sums=None)
    s, args, _ = T.sample(A, layout, f, T.network_spec(layout, CUT, SKIN))
    with torch.no_grad():
        feat = net._backbone_features(s, **args)
    rows, held = feat["self_loop_edge_idx"], A.onsite.self_loop_carriers(net.geometry_model.backbone)
    for c, x in feat["edge_equiv_o3_reference"].items():
        assert (float(x[rows].abs().max()) > 1.e-6) == (c in held), c


def test_nothing_missing_changes_nothing():
    layout = layout_of(1, 10)
    plain, same = network(layout, sums=None), network(layout)
    assert list(plain.state_dict()) == list(same.state_dict())
    assert all(torch.equal(u, v) for u, v in zip(plain.state_dict().values(), same.state_dict().values()))
    assert "onsite_sums" not in T.network_spec(layout, CUT, SKIN, onsite_sums=None)


@pytest.mark.parametrize("key", ["F001", "G001"])
def test_only_the_blocks_on_atoms_change(frames, key):
    """Only H(i, i, 0) changes, by ranks the trunk does not hold; it transforms rightly. With zero maps nothing is left there of
    these ranks, also not of the residual head's."""
    layout, f = frames[0], frames[1][key]
    plain, net = network(layout, sums=None), network(layout, size=10.)     # so large that an error of rank 6 alone would show
    sums = net.reference_operator_onsite_sums
    with torch.no_grad():
        for q in (plain, net):                              # a new residual head gives nothing: one that does, the same in both
            g = torch.Generator().manual_seed(6)
            for p in q.reference_operator_residual_head.parameters():
                p.add_(torch.randn(p.shape, generator=g))
        H, H0 = dense(net, layout, f), dense(plain, layout, f)
        own = (f.i == f.j) & (f.T == 0).all(1)
        assert torch.equal(H[~own], H0[~own])
        change = H[own] - H0[own]
        assert float(change.abs().max()) > 1.e-3
        has = torch.tensor(f.Z)[f.i[own]] == 9              # the other element has no f shell: nothing to add
        assert torch.equal(H[own][~has], H0[own][~has])
        assert all(v < T.TOL for v in T.symmetry(A, net, layout, f, T.network_spec(layout, CUT, SKIN), MOVES).values())
        d = SimpleFrame(f, torch.where(own[:, None, None], H - H0, torch.zeros_like(H)))
        held = A.onsite.self_loop_carriers(net.geometry_model.backbone)
        block_map = T.BlockMap(layout)
        assert block_map.learn(net, f, T.Frame(A, net, layout, f, T.network_spec(layout, CUT, SKIN)))
        rest, none = (block_map.onsite_rest(d, c) for c in (held, held | set(sums.carriers)))
        assert rest["left_rms_eV"] > .99 * rest["label_rms_eV"] > 0 and none["left_rms_eV"] < 1.e-4 * none["label_rms_eV"]
        for p in sums.weights.values():
            p.zero_()
        empty = dense(net, layout, f)
        assert torch.equal(empty[~own], H0[~own]) and not torch.equal(empty[own], H0[own])
        rest, head = (block_map.onsite_rest(SimpleFrame(f, q), held) for q in (empty, H0))
        print("of the missing ranks: with zero maps", rest, "from the residual head", head)
        # rounding in single precision only; in so small a network the head itself gives little of them
        assert rest["left_rms_eV"] < 1.e-6 * rest["label_rms_eV"] and rest["left_rms_eV"] < .1 * head["left_rms_eV"]
        d = SimpleFrame(f, torch.where(own[:, None, None], empty - H0, torch.zeros_like(H)))
        rest = block_map.onsite_rest(d, held)                            # and what the trunk holds is as it was
        assert rest["left_rms_eV"] > .99 * rest["label_rms_eV"] > 0


@pytest.mark.parametrize("key", ["F001", "G001"])
def test_the_sums_take_the_place_of_what_is_there(frames, key):
    """Bit for bit: whatever comes in, the self loops' rows of the missing carriers are the sums alone, the rest is passed on."""
    layout, f = frames[0], frames[1][key]
    net, seen = network(layout), []
    sums = net.reference_operator_onsite_sums
    handle = sums.register_forward_pre_hook(lambda m, x: seen.append(x))
    with torch.no_grad():
        dense(net, layout, f)
        handle.remove()
        (edge, features), g = seen[0], torch.Generator().manual_seed(8)
        loops = torch.zeros(len(features["edge_src"]), dtype=torch.bool)
        loops[features["self_loop_edge_idx"]] = True
        assert int(loops.sum()) == len(f.Z) < len(loops)
        mine, yours = ({c: torch.randn(x.shape, generator=g, dtype=x.dtype) for c, x in edge.items()} for _ in range(2))
        a, b = sums(mine, features), sums(yours, features)
        for c in edge:
            own = loops if c in sums.carriers else torch.zeros_like(loops)
            assert torch.equal(a[c][own], b[c][own]) and torch.equal(a[c][~own], mine[c][~own]) and torch.equal(b[c][~own], yours[c][~own])
            assert c not in sums.carriers or float(a[c][own].abs().max()) > 0
        for p in sums.weights.values():
            p.zero_()
        a = sums(mine, features)
        assert all(not bool(a[c][loops].any()) for c in sums.carriers)


class SimpleFrame:
    """A frame with another label."""

    def __init__(self, f, Y):
        self.__dict__.update(vars(f), Y=Y)


def edges(x, c, reach):
    i, j, t, _ = T.neighbours(x.detach(), c, reach + .6)
    return i, j, x[j] + t.to(x) @ c - x[i], t


def test_sums_themselves():
    """Periodic images count, the atom itself does not; smooth at the reach; the right derivative; no dependence on the order or on
    the cell chosen for the same crystal."""
    c = torch.diag(torch.tensor([5.1, 5.6, 19.], dtype=torch.float64))
    x = torch.tensor([[0., 0, 8], [1.9, .3, 8.9], [2.2, 2.4, 7.1]], dtype=torch.float64)
    z, S = torch.tensor([0, 1, 1]), A.onsite.OnsiteNeighbourSums({(3, -1): 4, (6, 1): 2}, 2, 7., 5.).double()
    assert S.count == 15
    s = S.sums(z, *edges(x, c, 7.))
    i, j, v, t = edges(x, c, 7.)
    y = A.onsite.harmonic_values(6, v[(i != j) | (t != 0).any(1)])
    assert len(y) == len(v) - 3 and s[6, 1].shape == (3, 30, 13)
    twice = torch.cat((x, x + c[0])), torch.diag(torch.tensor([10.2, 5.6, 19.], dtype=torch.float64))
    for k, u in S.sums(torch.cat((z, z)), *edges(*twice, 7.)).items():
        torch.testing.assert_close(u[:3], s[k])
        torch.testing.assert_close(u[3:], s[k])
    order = torch.randperm(len(i), generator=torch.Generator().manual_seed(1))
    for k, u in S.sums(z, *(q[order] for q in (i, j, v, t))).items():
        torch.testing.assert_close(u, s[k])
    w = torch.randn(3, 30, 13, dtype=torch.float64, generator=torch.Generator().manual_seed(2))
    far = torch.tensor([[1.e-5], [1.e-3], [.05]], dtype=torch.float64)                     # below the reach: C2, so ~ distance^3
    e = [float(S.sums(z[:2], torch.tensor([0]), torch.tensor([1]), torch.tensor([[0., .6, .8]], dtype=torch.float64) * (7. - d),
                      torch.zeros(1, 3).long())[6, 1].abs().max()) for d in far]
    assert e[0] < 1.e-14 and e[1] < 1.e-8 and e[2] < 1.e-3

    def value(x):
        i, j, t, _ = T.neighbours(x.detach(), c, 7.6)
        return (S.sums(z, i, j, x[j] + t.to(x) @ c - x[i], t)[6, 1] * w).sum()
    assert torch.autograd.gradcheck(value, (x.clone().requires_grad_(True),), eps=1e-5, atol=1e-6)


def test_scales():
    """Fitted on frames, one number per element and Gaussian, over the atoms that have a neighbour of the element, never below a share
    of what the neighbours would give without cancelling; without them it refuses to run."""
    c = torch.diag(torch.tensor([5.1, 5.6, 19.], dtype=torch.float64))
    S = A.onsite.OnsiteNeighbourSums({(5, -1): 4}, 2, 7., 5.)
    g, z, frames = np.random.default_rng(0), torch.tensor([0, 1, 1]), []
    for _ in range(3):
        frames.append((z, *edges(torch.tensor(g.uniform(0, 5, (3, 3))), c, 7.)))
    with pytest.raises(RuntimeError, match="not been fitted"):
        S({}, {})
    S.fit_scales(frames)
    s, loose = (torch.cat([S.sums(*f, squares=q)[5, -1] for f in frames]).unflatten(1, (2, S.count)) for q in (False, True))
    want = s.square().mean((0, 3)).sqrt()
    want = torch.maximum(want, A.onsite.FLOOR * loose.mean((0, 3)).sqrt().amax(1, keepdim=True))
    torch.testing.assert_close(S.scale((5, -1)).double(), want.flatten(), rtol=1e-5, atol=0)
    far = [(torch.tensor([0, 0]), *edges(torch.tensor([[0., 0, 0], [1.9, .3, .9]], dtype=torch.float64), torch.eye(3).double() * 30, 7.))] * 50
    rare = A.onsite.OnsiteNeighbourSums({(5, -1): 4}, 2, 7., 5.)        # many atoms without a neighbour of the second element
    rare.fit_scales(frames + far)
    torch.testing.assert_close(rare.scale((5, -1))[S.count:], S.scale((5, -1))[S.count:])
    rare.fit_scales(far)                                                # an element that is nobody's neighbour
    assert bool((rare.scale((5, -1)) > 0).all())
    with pytest.raises(ValueError, match="no frames"):
        S.fit_scales([])
    one = torch.zeros(1, 3, dtype=torch.float64)
    with pytest.raises(ValueError, match="no atom of these"):                              # only the atom itself
        S.fit_scales([(z[:1], *torch.zeros(2, 1).long(), one, one.long())])
    for bad in (dict(carriers={(5, 1): 2}), dict(carriers={}), dict(reach=4.), dict(spacing=0.), dict(elements=0)):
        with pytest.raises(ValueError):
            A.onsite.OnsiteNeighbourSums(**dict(dict(carriers={(5, -1): 2}, elements=1, reach=7., fade_from=5.), **bad))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_neighbours_that_cancel(dtype):
    """Two neighbours on opposite sides: rank 5 cancels, rank 6 does not. The scales are positive and noise is not blown up, also
    for a crystal whose images cancel only up to rounding."""
    S = A.onsite.OnsiteNeighbourSums({(5, -1): 2, (6, 1): 2}, 1, 7., 5.)
    v = torch.tensor([[1.3, .7, 2.1], [-1.3, -.7, -2.1]], dtype=dtype)
    pair = torch.tensor([0]), torch.tensor([0, 0]), torch.tensor([0, 0]), v, torch.tensor([[1, 0, 0], [-1, 0, 0]])
    c = torch.tensor([[0., 2.05, 2.05], [2.05, 0., 2.05], [2.05, 2.05, 0.]], dtype=torch.float64) @ torch.tensor(
        np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))[0])                         # fcc, turned
    i, j, u, t = edges(torch.zeros(1, 3, dtype=torch.float64), c, 7.)
    for frame in (pair, (torch.tensor([0]), i, j, u.to(dtype), t)):
        S.fit_scales([frame])
        s, loose = S.sums(*frame), S.sums(*frame, squares=True)
        assert all(bool((S.scale(k) > 0).all()) for k in S.carriers)
        assert float((s[5, -1][0] / S.scale((5, -1))[:, None]).abs().max()) < 1.e-3
        assert float((s[6, 1][0] / S.scale((6, 1))[:, None]).abs().max()) > .5
        assert float(S.scale((5, -1)).min()) == pytest.approx(A.onsite.FLOOR * float(loose[5, -1].mean((0, 2)).sqrt().max()), rel=1e-4)


def test_what_the_atoms_blocks_hold(frames):
    """onsite_rest against a plain least-squares fit, block by block; a part that is not Hermitian is not taken for one that fits."""
    layout, f = frames[0], frames[1]["G001"]
    net = network(layout)
    block_map = T.BlockMap(layout)
    assert block_map.learn(net, f, T.Frame(A, net, layout, f, T.network_spec(layout, CUT, SKIN)))
    everything, own = set(block_map.keys), (f.i == f.j) & (f.T == 0).all(1)
    fits = block_map.onsite_rest(f, everything)
    assert fits["left_rms_eV"] < 1.e-5 * fits["label_rms_eV"]                                 # Hermitian labels: all of it
    Y = torch.where(own[:, None, None], f.Y, torch.zeros_like(f.Y))
    rest = block_map.onsite_rest(SimpleFrame(f, Y + 1j * 1.e-3 * torch.eye(Y.shape[1])[None] * own[:, None, None]), everything)
    assert rest["left_largest_eV"] == pytest.approx(1.e-3, rel=1e-2)                          # i times one is anti-Hermitian
    none = block_map.onsite_rest(f, set())
    assert none["left_rms_eV"] == pytest.approx(none["label_rms_eV"])


@pytest.mark.parametrize("kind", ["sampled", "full"])
def test_going_on(data, tmp_path, kind, monkeypatch):
    """With the sums, a run that stops and goes on is, bit for bit, the run that does not stop, in a new directory too; its scales are
    the first run's; with both losses the labels are looked at."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    own = lambda d, *more: run(data, tmp_path / d, *B.RUNS[kind], "--onsite-sums", *more, material="f")  # noqa: E731
    own("whole")
    own("part", "--stop-after", "3")
    own("rest", "--resume", str(tmp_path / "part/last.pt"))
    a, b = load(tmp_path / "whole/final.pt"), load(tmp_path / "rest/final.pt")
    assert a["receipt"]["step"] == b["receipt"]["step"] == 6
    assert a["model"].keys() == b["model"].keys() and all(torch.equal(v, b["model"][k]) for k, v in a["model"].items())
    sa, sb = a["optimizer"]["state"], b["optimizer"]["state"]
    assert sa.keys() == sb.keys() and all(torch.equal(torch.as_tensor(v), torch.as_tensor(sb[k][n])) for k, s in sa.items() for n, v in s.items())
    name = "reference_operator_onsite_sums."
    assert all(float(v.abs().max()) > 0 for k, v in a["model"].items() if k.startswith(name))
    assert {u["frame"] for u in events(tmp_path / "whole", "onsite")} == {"F001", "F002", "F003"}


def test_scales_of_the_frames_trained_on(tmp_path):
    """A frame with exact symmetries is left out of the training and of the scales."""
    for n, (key, split, flat) in enumerate((("S001", "train", True), ("F001", "train", False), ("F002", "train", False),
                                            ("F003", "validation", False))):
        write(tmp_path, key, split, seed=n, flat=flat, Z=None if flat else [9, 1, 8, 1], material="f")
    run(tmp_path, tmp_path / "a", *B.OPTIONS, "--onsite-sums", "--stop-after", "1", material="f")
    st = load(tmp_path / "a/last.pt")
    assert st["manifest"]["symmetric_ids"] == ["S001"] and st["manifest"]["structure_ids"] == ["F001", "F002"]
    layout, metas = layout_of(1, 8, 9), T.metadata(tmp_path, ["f"])
    for ids, same in ((["F001", "F002"], True), (["S001", "F001", "F002"], False)):
        s = A.onsite.OnsiteNeighbourSums({(5, -1): 2, (6, 1): 2}, 3, CUT + SKIN, .8 * CUT)
        s.fit_scales(T.geometry(tmp_path, k, metas[k], layout, CUT + SKIN) for k in ids)
        far = max(float((s.scale(c) / st["model"][f"reference_operator_onsite_sums.scale_l{c[0]}"] - 1).abs().max()) for c in s.carriers)
        assert (far < 1e-5) == same, far


def test_training(data, tmp_path):
    """On by default: in the manifest, the log and the checkpoint; the maps learn; the lock's reader takes the checkpoint; labels that
    nothing can hold are refused."""
    run(data, tmp_path / "a", "--stop-after", "4", material="f")
    st = load(tmp_path / "a/last.pt")
    own = {k: v for k, v in st["model"].items() if k.startswith("reference_operator_onsite_sums.")}
    assert len(own) == 4 and all(float(v.abs().max()) > 0 for v in own.values())
    assert st["manifest"]["onsite_sums"] == dict(spacing_A=.5, shells={"1": [1, 1, 0, 0], "9": [2, 1, 1, 1]})
    net = events(tmp_path / "a", "network")[0]["onsite"]
    assert net["missing"] == net["from_sums"] == ["5-", "6+"] and set(net["other_parity"]) == {"0-", "4-", "5+", "6-", "7+"}
    assert all(u["passed"] for u in events(tmp_path / "a", "checks")) and events(tmp_path / "a", "onsite")
    h0t = pytest.importorskip("ictc_volth.charge_lock.h0_trunk")
    assert h0t.H0Trunk.from_h0_checkpoint(tmp_path / "a/last.pt", dict(h0t.SPEC, package=B.PKG)).species == [1, 9]
    for n, more in enumerate(((), ("--loss", "full"))):
        with pytest.raises(RuntimeError, match="neither the trunk's"):
            run(data, tmp_path / f"c{n}", "--onsite-rest", "1", *more, material="f")
    with pytest.raises(SystemExit):                                     # an option that would do nothing
        run(data, tmp_path / "e", "--no-onsite-sums", "--onsite-spacing", ".4", material="f")
    json.dumps(st["manifest"])


def test_a_run_goes_on_as_it_began(data, tmp_path):
    """Without the option a run that goes on has its checkpoint's network: one of before the sums gets none, another spacing stays; asked
    for something else it is refused."""
    run(data, tmp_path / "old", "--no-onsite-sums", "--stop-after", "1", material="f")
    st = load(tmp_path / "old/last.pt")
    assert events(tmp_path / "old", "network")[0]["onsite"]["from_sums"] == [] and not events(tmp_path / "old", "onsite")
    assert "onsite_sums" not in st["manifest"] and not any("onsite" in k for k in st["model"])
    run(data, tmp_path / "on", "--resume", str(tmp_path / "old/last.pt"), "--stop-after", "2", material="f")
    went = load(tmp_path / "on/last.pt")
    assert went["manifest"] == st["manifest"] and went["model"].keys() == st["model"].keys() and went["receipt"]["step"] == 2
    run(data, tmp_path / "wide", "--onsite-spacing", ".8", "--stop-after", "1", material="f")
    run(data, tmp_path / "wider", "--resume", str(tmp_path / "wide/last.pt"), "--stop-after", "2", material="f")
    assert load(tmp_path / "wider/last.pt")["manifest"]["onsite_sums"]["spacing_A"] == .8
    for start, more in (("old", "--onsite-sums"), ("wide", "--no-onsite-sums")):
        with pytest.raises(ValueError, match="of another run"):
            run(data, tmp_path / "no", "--resume", str(tmp_path / start / "last.pt"), more, material="f")
    assert not (tmp_path / "no").exists()


def test_training_finds_the_sums(frames):
    """Labels whose on-site parts are such sums: a network that has everything else right learns the maps, from zero."""
    layout, f = frames[0], frames[1]["F001"]
    teacher, pupil = network(layout), network(layout)
    spec = T.network_spec(layout, CUT, SKIN)
    with torch.no_grad():
        Y = dense(teacher, layout, f)
        for p in pupil.reference_operator_onsite_sums.weights.values():
            p.zero_()
    g = SimpleFrame(f, Y.cpu())
    frame, maps = T.Frame(A, pupil, layout, g, spec), list(pupil.reference_operator_onsite_sums.weights.values())
    T.set_mode(A, pupil, True)
    opt, first = torch.optim.LBFGS(maps, lr=1., max_iter=60, history_size=30, line_search_fn="strong_wolfe"), float(frame.loss(pupil))

    def closure():
        opt.zero_grad()
        L = frame.loss(pupil)
        L.backward()
        return L
    opt.step(closure)
    assert float(frame.loss(pupil)) < 1.e-4 * first
