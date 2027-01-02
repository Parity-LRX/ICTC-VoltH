"""scripts/train_h0.py on a made-up material: four atoms of two elements with different shells, random
Hermitian labels, a cell shorter than the cutoff (an atom sees its own images). The training runs use the GPU if there is
one, but for the comparison of a resumed run with a whole one.

The network's code is this repository's, or the package named by H0_PACKAGE."""
import json
import os
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch

for d in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1] / "scripts"):
    if (d / "train_h0.py").is_file():
        sys.path.insert(0, str(d))
import train_h0 as T  # noqa: E402

PKG = os.environ.get("H0_PACKAGE") or "ictc_volth"
A = T.api(PKG)

SHELLS = {8: (2, 1, 1), 1: (1, 1)}                          # per l: O-like 2s1p1d, H-like 1s1p
CUT, SKIN = 7.2, .4                                         # A, not the defaults
BEFORE = dict(norm="hybrid", node_fade=None, whole_grids=False, onsite_sums=None)        # not the defaults
OPTIONS = ("--norm", "hybrid", "--node-fade", "off", "--no-whole-grids", "--no-onsite-sums")   # the same on the command line
CPU = torch.device("cpu")


def write(root, key, split, soc=False, seed=0, one_image=False, flat=False, material=None, Z=None, wide=False, rc=CUT, apart=0.):
    """A frame as the data set stores it, its labels out to rc. one_image: of the pairs of an atom with its own images only one of T, -T. flat:
    four atoms of a square net in one plane, with all its symmetries exact. Z: other elements; a single one: one atom in a
    cubic cell; two: two square nets of one atom each, beyond each other's cutoff. wide: a cell in which no atom sees its own images."""
    g = np.random.default_rng(seed)
    root = Path(root)
    for d in ("tables/detail", "tables/arrays", "operators8"):
        (root / d).mkdir(parents=True, exist_ok=True)
    meta = dict(id=key, material=material or ("toysoc" if soc else "toy"), split=split, soc=soc, nspin=4 if soc else 1)
    (root / "tables/detail" / f"{key}.json").write_text(json.dumps(dict(id=key, meta=meta)))
    if split == "test":                                     # sealed: unreadable on purpose
        for d in ("tables/arrays", "operators8"):
            (root / d / f"{key}.npz").write_bytes(b"sealed")
        return meta
    Z, given = np.array([8, 1, 8, 1]), Z
    x = np.array([[0., 0, 8], [1.9, .3, 8.9], [2.2, 2.4, 7.1], [.4, 2.1, 9.8]]) + g.normal(size=(4, 3)) * .15
    c = np.array([[6.7, .3, 0], [-.9, 7.1, 0], [0, 0, 24.]])
    if wide:
        c = np.diag([16., 17., 24.])
    if flat:
        Z, c = np.array([8, 8, 1, 1]), np.diag([6.9, 6.9, 24.])
        x = np.array([[0., 0, 8], [3.45, 3.45, 8], [3.45, 0, 8], [0, 3.45, 8]])
    x[1::2, 2] += apart                                     # A: every other atom, up
    if given is not None:
        Z = np.array(given)
        x = x[:len(Z)]
        if len(Z) < 3:
            x, c = np.array([[0., 0, 0], [0, 0, 11]])[:len(Z)], np.diag([4., 4, 24 if len(Z) > 1 else 4])
    qn = [[(l, n, m) for l, k in enumerate(SHELLS[z]) for n in range(1, k + 1) for m in A.m_order(l)] for z in Z]
    w, s = np.array([len(q) for q in qn]), 1 + soc
    i, j, t, _ = T.neighbours(torch.tensor(x), torch.tensor(c), rc)
    keep, H = [], {}
    for a, b, r in T.pair_keys(i, j, t):
        if a > b:
            continue
        M = g.normal(size=(s * w[a], s * w[b])) + (1j * g.normal(size=(s * w[a], s * w[b])) if soc else 0)
        if a == b and (b, a, tuple(-u for u in r)) in H:
            if one_image and any(r):
                continue
            M = H[b, a, tuple(-u for u in r)].conj().T
        elif a == b and not any(r):
            M = (M + M.conj().T) / 2
        H[a, b, r] = M
        keep.append((a, b, *r))
    k = np.array(keep)
    np.savez(root / "tables/arrays" / f"{key}.npz", x=x, c=c, Z=Z)
    np.savez(root / "operators8" / f"{key}.npz", id=np.array(key), version=np.array(T.DATA), spin=np.array(s), widths=w,
             qn=np.concatenate([np.array(q) for q in qn]), i=k[:, 0], j=k[:, 1], shift=k[:, 2:],
             start=np.r_[0, np.cumsum(w[k[:, 0]] * w[k[:, 1]])],
             H0=np.concatenate([M.ravel() for M in H.values()]))
    return meta


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    for n, (key, split) in enumerate((("T001", "train"), ("T002", "train"), ("T003", "validation"), ("T004", "test"))):
        write(root, key, split, seed=n, one_image=n == 1)
    write(root, "U001", "train", soc=True, seed=9)
    return root


@pytest.fixture(scope="module")
def toy(data):
    metas = T.metadata(data, ["toy", "toysoc"])
    seen = [T.orbitals(data, k, metas[k]) for k in ("T001", "T002", "U001")]
    layout = T.Layout([u for Z, _, qn in seen for u in zip(Z, qn)], A.m_order)
    spec = T.network_spec(layout, CUT, SKIN)
    return metas, layout, spec, T.build(A, spec, CPU, 3)


def test_layout(toy):
    _, layout, spec, _ = toy
    assert layout.shells == {8: [2, 1, 1, 0], 1: [1, 1, 0, 0]} and layout.mult == [2, 1, 1, 1] and layout.n == 17
    assert layout.slots[1].tolist() == [0, 2, 3, 4] and layout.slots[8].tolist() == list(range(10))
    assert spec["model_config"]["species_list"] == [1, 8]
    with pytest.raises(ValueError, match="two basis sets"):
        T.Layout([(1, [(0, 1, 0)]), (1, [(0, 1, 0), (0, 2, 0)])], A.m_order)
    with pytest.raises(ValueError, match="not in the order"):
        T.Layout([(1, [(0, 1, 0), (1, 1, 1), (1, 1, 0), (1, 1, -1)])], A.m_order)


@pytest.mark.parametrize("key", ["T001", "T002", "U001"])
def test_labels_to_groups_and_back(data, toy, key, monkeypatch):
    metas, layout, spec, net = toy
    f = T.read(data, key, metas[key], layout, CUT)
    assert ((f.i == f.j) & (f.T != 0).any(1)).any()         # images of the same atom take part
    assert torch.equal(f.Y[f.rev].mH, f.Y) and torch.equal(f.i[f.rev], f.j) and torch.equal(f.T[f.rev], -f.T)
    with np.load(data / "operators8" / f"{key}.npz") as h:  # one block against the file, spin by spin
        b = int(np.flatnonzero((h["i"] == 0) & (h["j"] == 1))[0])
        s, M = int(h["spin"]), h["H0"][h["start"][b] * int(h["spin"])**2:h["start"][b + 1] * int(h["spin"])**2]
        M = torch.tensor(M.reshape(10 * s, 4 * s)).to(torch.complex64)
    r, q = layout.spinor(8), layout.spinor(1)
    assert torch.equal(f.Y[b][r][:, q], M if s == 2 else torch.block_diag(M, M))
    F = T.Frame(A, net, layout, f, spec)
    full = T.predict(net, F.s, F.args)
    fake = [type(g)(shape=g.shape, indices=g.indices, values=t.clone()) for g, t in zip(full, F.targets)]
    assert torch.equal(T.dense(fake, F.places, F.shape), f.Y)
    n = [len(layout.slots[z]) for z in f.Z]
    assert F.elements == sum((4 if F.soc else 2) * n[a] * n[b] for a, b in zip(f.i.tolist(), f.j.tolist()))
    # the scores of a prediction that is off by .01 eV in every element the label has (and .02 between the spins)
    for g in fake:
        a, b = (k // 2 for k in g.shape)
        g.values += .01
        if not F.soc:
            g.values[:, :a, b:] = g.values[:, a:, :b] = .02
    monkeypatch.setattr(T, "predict", lambda *_: fake)
    got = T.evaluate(net, [F])
    assert abs(got["rmse_meV"] - 10) < 1e-3 and abs(got["mae_meV"] - 10) < 1e-3 and abs(got["max_eV"] - .01) < 1e-6
    assert set(got["pairs"]) == {"1-1", "1-8", "8-8"} and abs(got["on_site"]["rmse_meV"] - 10) < 1e-3
    want = 1. if F.soc else 1. + 4.                         # uu, dd: .01; ud, du: .02, counted on the n^2 of uu and dd
    assert abs(float(F.loss(net)) * T.SCALE**2 / 1e-4 - want) < 1e-3
    if not F.soc:
        assert abs(got["spin_rest_meV"] - 1e3 * (2 * .02**2 / 4)**.5) < 1e-3


def test_hermitian_partner_that_disagrees_is_refused(data, toy, tmp_path):
    metas, layout, _, _ = toy
    write(tmp_path, "T001", "train", seed=0)
    p = tmp_path / "operators8" / "T001.npz"
    with np.load(p) as h:
        d = {k: h[k] for k in h.files}
    b = int(np.flatnonzero((d["i"] == 0) & (d["j"] == 0) & (d["shift"] == 0).all(1))[0])
    d["H0"][d["start"][b] + 1] += 1.                        # an on-site block that is no longer symmetric
    np.savez(p, **d)
    with pytest.raises(ValueError, match="differs from H"):
        T.read(tmp_path, "T001", metas["T001"], layout, CUT)
    d["H0"][d["start"][b] + 1] -= 1.
    n = int(np.flatnonzero(d["i"] != d["j"])[0])            # a pair of two atoms left out (one of T, -T of an atom with
    lo, hi = d["start"][n:n + 2]                            # its image may be: the reader makes the other)
    d.update(H0=np.delete(d["H0"], np.arange(lo, hi)), start=np.r_[d["start"][:n + 1], d["start"][n + 2:] - (hi - lo)],
             **{k: np.delete(d[k], n, 0) for k in ("i", "j", "shift")})
    np.savez(p, **d)
    with pytest.raises(ValueError, match="not the pairs within"):
        T.read(tmp_path, "T001", metas["T001"], layout, CUT)


def test_rotation(data, toy, monkeypatch):
    metas, layout, spec, net = toy
    f = T.read(data, "T001", metas["T001"], layout, CUT)
    e = T.symmetry(A, net, layout, f, spec)
    print({k: f"{v:.1e}" for k, v in e.items()})
    assert max(e.values()) < 1e-4
    right = T.harmonics                                     # the check sees a wrong sign of px, py
    monkeypatch.setattr(T, "harmonics", lambda l, v: right(l, v) * (torch.tensor([1., -1., 1.]) if l == 1 else 1.))
    assert T.symmetry(A, net, layout, f, spec)["rotation"] > 1e-2


def run(data, out, *more, material="toy"):
    """--onsite-rest: the made-up labels are random, with parts on the atoms that no material without magnetism has."""
    return T.main(["--root", str(data), "--materials", material, "--package", PKG, "--cutoff", str(CUT), "--skin", str(SKIN),
                   "--epochs", "3", "--score-every", "1", "--onsite-rest", "1e6", "--out", str(out), *more])


def run_on_cpu(*args):
    """run() without the GPU: only there are two runs the same bit for bit."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: False)
        return run(*args)


# drawn blocks (the toy's frames have more than 64) and a plateau that acts within three epochs; the network, the loss and
# the schedule of before the defaults
RUNS = dict(sampled=("--blocks", "64", "--warmup-epochs", "1", "--patience", "0", "--cooldown", "0", "--threshold", ".9"),
            full=("--loss", "full", "--schedule", "cosine", *OPTIONS))


@pytest.fixture(scope="module")
def finished(data, tmp_path_factory):
    out = tmp_path_factory.mktemp("runs") / "whole"
    run_on_cpu(data, out, *RUNS["sampled"])
    return out


@pytest.fixture(scope="module")
def finished_full(data, tmp_path_factory):
    out = tmp_path_factory.mktemp("runs") / "whole"
    run_on_cpu(data, out, *RUNS["full"])
    return out


def load(p):
    return torch.load(p, map_location="cpu", weights_only=True)


@pytest.mark.parametrize("kind", ["sampled", "full"])
def test_resume_equals_uninterrupted(data, kind, request):
    finished = request.getfixturevalue("finished" if kind == "sampled" else "finished_full")
    part, out = (finished.parent / d for d in ("part", "rest"))
    own = lambda *more: run_on_cpu(data, *more, *RUNS[kind])  # noqa: E731
    own(part, "--stop-after", "3")                          # in the middle of an epoch
    assert load(part / "last.pt")["receipt"]["step"] == 3 and not (part / "final.pt").exists()
    own(out, "--resume", str(part / "last.pt"))             # in a new directory, as a new job does
    assert load(out / "best.pt")["receipt"]["step"] == load(finished / "best.pt")["receipt"]["step"]
    a, b = load(finished / "final.pt"), load(out / "final.pt")
    assert a["receipt"] == b["receipt"] and a["receipt"]["step"] == 6 and a["receipt"]["final"]
    assert all(torch.equal(v, b["model"][k]) for k, v in a["model"].items())
    sa, sb = a["optimizer"]["state"], b["optimizer"]["state"]
    assert sa.keys() == sb.keys() and len(sa) > 100
    assert all(torch.equal(torch.as_tensor(v), torch.as_tensor(sb[k][n])) for k, s in sa.items() for n, v in s.items())
    log = [json.loads(u) for u in (finished / "log.jsonl").read_text().splitlines()]
    first, last = ([u["rmse_meV"] for u in log if u["event"] == "score"][k] for k in (0, -1))
    print("validation RMSE", first, last)
    assert a["manifest"]["structure_ids"] == ["T001", "T002"] and a["manifest"]["holdout_ids"] == ["T003"]
    r = a["receipt"]
    assert r["validation_rmse_meV"] > 0 and r["training_rmse_meV"] is None
    assert r["best"]["of"] == "held out" and r["best"]["step"] > 0
    # a refused command changes nothing: neither the run's directory nor a new one
    before = {f.name: f.read_bytes() for f in out.iterdir()}
    other = ("--blocks", "65") if kind == "sampled" else ("--epochs", "4")
    for d, *more in ((out, "--seed", "5"), (out.parent / "no", *other)):
        with pytest.raises(ValueError, match="another run"):
            run(data, d, *RUNS[kind], *more, "--resume", str(out / "last.pt"))
    with pytest.raises(FileExistsError):
        run(data, out)
    assert before == {f.name: f.read_bytes() for f in out.iterdir()} and not (out.parent / "no").exists()
    if kind == "full":
        man = a["manifest"]
        was = T.network_spec(request.getfixturevalue("toy")[1], CUT, SKIN, **BEFORE)
        assert a["plateau"] is None and man["schedule"] == dict(name="cosine") and {k: man[k] for k in was} == was
        with pytest.raises(ValueError, match="another run.*--norm hybrid --node-fade off --no-whole-grids"):
            run(data, out.parent / "no", *RUNS[kind][:4], "--resume", str(out / "last.pt"))
        assert not (out.parent / "no").exists()
        return
    # the plateau: warm-up of an epoch, then a rate that falls after every epoch without 90 % less; it does not know the
    # end, so a run may go on for longer
    s = a["plateau"]
    print({k: v for k, v in s.items()}, [u["next_lr"] for u in events(finished, "epoch")])
    assert s == b["plateau"] and s["scale"] == .25 and len(events(finished, "epoch")) == 3 and s["count"] == 0
    assert events(finished, "epoch")[-1]["next_lr"] == [.25 * v for v in a["manifest"]["peak_lr"].values()]
    own(out.parent / "longer", "--resume", str(finished / "last.pt"), "--epochs", "4")
    assert load(out.parent / "longer/final.pt")["receipt"]["step"] == 8


def test_plateau_is_torchs():
    """The rule of torch's ReduceLROnPlateau on a moving average; the losses of the warm-up do not count."""
    for seed, (pat, cool, thr) in enumerate([(100, 40, .05), (5, 2, .01), (0, 0, 0.), (3, 0, .1)] * 3):
        g, o = np.random.default_rng(seed), torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=2e-3)
        theirs = torch.optim.lr_scheduler.ReduceLROnPlateau(o, factor=.5, patience=pat, cooldown=cool, threshold=thr, min_lr=1e-6)
        mine, mean = T.Plateau(patience=pat, cooldown=cool, threshold=thr), None
        mine.add(1e9)
        mine.epoch(counted=False)
        for e in range(1200):
            v = 5 * np.exp(-e / 200) + .3 + .1 * g.random()
            mean = v if mean is None else .1 * v + .9 * mean
            theirs.step(mean)
            mine.add(v - .1)
            mine.add(v + .1)
            mine.epoch()
            want, got = o.param_groups[0]["lr"], T.lr_of(99, 2e-3, 100, 10, mine.state["scale"])
            assert abs(want - got) < 1.1e-8, (seed, e, want, got)     # torch leaves out steps below 1e-8


def test_plateau_in_updates(tmp_path):
    """--plateau-updates: the same rule for a set of any size. The run uses what its record says, and goes on by it."""
    a, b = T.in_epochs((10000, 4000, 1000), 100), T.in_epochs((10000, 4000, 1000), 501)
    assert (a["patience"], a["cooldown"], b["patience"], b["cooldown"]) == (99, 40, 19, 8)
    for n in (100, 500):                                     # a flat loss: the first drop after 5000 updates, the next ones 7000 apart
        p, falls = T.Plateau(.7, threshold=.05, **T.in_epochs((5000, 2000, 1000), n)), []
        p.epoch(1.)
        for e in range(1, 20000 // n + 1):
            was = p.state["scale"]
            p.epoch(1.)
            falls += [e * n] * (p.state["scale"] < was)
        assert falls == [5000, 12000, 19000], (n, falls)
    assert abs(a["ema"] - .0952) < 1e-4 and abs((1 - b["ema"]) - (1 - a["ema"]) ** 5.01) < 1e-9
    assert T.in_epochs((0, 0, 1), 10**6) == dict(patience=0, cooldown=0, ema=1.)
    for bad in (["3", "0", "1", "--patience", "2"], ["3", "0", "1", "--ema", ".1"], ["3", "0", "1", "--cooldown", "0"], ["-1", "0", "1"],
                ["3", "-1", "1"], ["3", "0", "0"], ["3", "0", "1", "--schedule", "cosine"]):
        with pytest.raises(SystemExit):
            run(tmp_path, tmp_path / "x", "--plateau-updates", *bad)
    for k, seed in ((1, 0), (2, 5), (3, 7)):
        write(tmp_path, f"T00{k}", "train", seed=seed)
    write(tmp_path, "V001", "validation", seed=9)
    own = ("--blocks", "64", "--warmup-epochs", "0", "--threshold", ".99", "--factor", ".7", "--plateau-updates", "3", "3", "2")
    run_on_cpu(tmp_path, tmp_path / "a", "--epochs", "4", *own)
    man = load(tmp_path / "a/last.pt")["manifest"]["schedule"]
    assert man == dict(name="plateau", factor=.7, threshold=.99, **T.in_epochs((3, 3, 2), 3)) and (man["patience"], man["cooldown"]) == (0, 1)
    # the first loss is the best, no other is better by the threshold: a drop, an epoch that does not count, a drop
    assert [round(e["next_lr"][0] / 2e-3, 6) for e in events(tmp_path / "a", "epoch")] == [1, .7, .7, .49]
    run_on_cpu(tmp_path, tmp_path / "b", "--epochs", "4", *own, "--stop-after", "7")    # within an epoch, after the first drop
    half = load(tmp_path / "b/last.pt")
    assert half["receipt"]["step"] == 7 and (half["plateau"]["scale"], half["plateau"]["rest"]) == (.7, 1)
    run_on_cpu(tmp_path, tmp_path / "b", "--epochs", "4", *own, "--resume", str(tmp_path / "b/last.pt"))      # in the same directory
    a, b = (load(tmp_path / k / "last.pt") for k in "ab")
    assert a["plateau"] == b["plateau"] and all(torch.equal(v, b["model"][k]) for k, v in a["model"].items())


def test_warm_up():
    assert [T.lr_of(k, 1., 100, 10, .5) for k in (1, 10, 11)] == [T.FLOOR, 1., .5] and T.lr_of(1, 1., 100, 0, 1.) == 1.
    assert T.lr_of(100, 1., 100, 10) == T.FLOOR and T.lr_of(10, 1., 100, 10) == 1.


# of the version ab47ff1b, on the frames of data(): the draws 0 and 3 (crc32 of their codes), 64 blocks, seed 7; the loss of draw 3
DRAWS = dict(T001=((2154542069, 1826284070), 197599.09375), T002=((3025058479, 2901375403), 172026.09375),
             U001=((2638530454, 4052744327), 328321.03125))


@pytest.mark.parametrize("key", ["T001", "T002", "U001"])
def test_draws_of_before(data, toy, key):
    """The same blocks with the same weights as ever: a run's course is that of the published version."""
    metas, layout, spec, _ = toy
    net, f, m = T.build(A, spec, CPU, 3), T.read(data, key, metas[key], layout, CUT), T.BlockMap(layout)
    assert m.learn(net, f, T.Frame(A, net, layout, f, spec))
    S, (crc, loss) = T.Drawn(A, net, layout, f, spec, 64, 7, m), DRAWS[key]
    assert tuple(zlib.crc32(S.draw(n).numpy().astype("<i8").tobytes()) for n in (0, 3)) == crc
    T.set_mode(A, net, True, False)
    assert float(S.loss(net, 3)) == pytest.approx(loss, rel=1e-5)


def test_spin_rest():
    """What is not the identity in spin, exact beside elements of tens of eV."""
    a, b = 3, 5
    h, w = 50 * torch.randn(7, a, b), 1e-3 * torch.randn(7, 2, a, 2, b, 2)
    v = w.clone()
    v[:, 0, :, 0, :, 0] += h
    v[:, 1, :, 1, :, 0] += h
    seen = v.double()                                       # as float32 holds it
    mean = .5 * (seen[:, 0, :, 0, :, 0] + seen[:, 1, :, 1, :, 0])
    seen[:, 0, :, 0, :, 0] -= mean
    seen[:, 1, :, 1, :, 0] -= mean
    assert torch.allclose(T.spin_rest(v), seen.square().sum((1, 2, 3, 4, 5)), rtol=1e-6) and not T.spin_rest(v - w).gt(1e-9).any()


def test_spin_rest_does_not_see_the_label(data, toy):
    metas, layout, spec, _ = toy
    net, f, m = T.build(A, spec, CPU, 3), T.read(data, "T001", metas["T001"], layout, CUT), T.BlockMap(layout)
    assert m.learn(net, f, T.Frame(A, net, layout, f, spec))
    S = T.Drawn(A, net, layout, f, spec, None, 7, m)
    a = S.score(net)
    S.Y += 64.
    b = S.score(net)
    assert all(torch.equal(a[k][4], b[k][4]) and b[k][3] > 50 for k in a) and sum(a[k][4] for k in a) > 0


@pytest.mark.parametrize("key", ["T001", "T002", "U001"])
def test_sampled_loss(data, toy, key):
    """All blocks drawn: the full loss and its gradient. A few: the same number of different blocks every time, some of every
    stratum, a mean equal to the full loss. The scores do not change."""
    metas, layout, spec, _ = toy
    net = T.build(A, spec, CPU, 3)
    with torch.no_grad():                                   # the residual head starts with zeros
        for q in net.reference_operator_residual_head.parameters():
            q += .02 * torch.randn(q.shape, generator=torch.Generator().manual_seed(q.numel()))
    f = T.read(data, key, metas[key], layout, CUT)
    fresh, params = (lambda n, seed, m: T.Drawn(A, net, layout, f, spec, n, seed, m)), list(net.parameters())
    F = T.Frame(A, net, layout, f, spec)
    before = T.evaluate(net, [F])
    T.set_mode(A, net, True, False)

    def grads(L):
        used = [q for q in params if q.requires_grad]       # None: carriers that no block takes in
        g = torch.autograd.grad(L, used, allow_unused=True)
        return torch.cat([torch.zeros(q.numel()) if u is None else u.flatten() for q, u in zip(used, g)])
    want = F.loss(net)
    gw, m = grads(want), T.BlockMap(layout)
    with pytest.raises(ValueError, match="has not read"):
        fresh(64, 7, m)
    assert not m.covers(f) and m.learn(net, f, F) and m.covers(f)
    G = fresh(10**9, 7, m)
    apart = max(G.against(net, F))
    got = G.loss(net, 0)
    off = float((grads(got) - gw).norm() / gw.norm())
    print(key, G.count, apart, float(got / want) - 1, off)
    assert apart < 1e-5 and abs(float(got / want) - 1) < 1e-5 and off < 1e-4 and len(gw) > 1e5
    after = T.evaluate(net, [G])
    assert after.keys() == before.keys() and list(after["pairs"]) == list(before["pairs"])
    for a, b in ((before, after), *((before["pairs"][k], after["pairs"][k]) for k in before["pairs"]), (before["on_site"], after["on_site"])):
        assert all(b[q] == pytest.approx(a[q], rel=1e-5) for q in ("rmse_meV", "mae_meV", "max_eV"))
        assert ("spin_rest_meV" in a) == ("spin_rest_meV" in b) and b.get("spin_rest_meV", 0) == pytest.approx(a.get("spin_rest_meV", 0), rel=1e-4)
    known, S = set(m.known), fresh(64, 7, m)
    assert m.known == known
    assert abs(float(sum(w.sum() for w in S.weights)) - S.count) < 1e-3 * S.count and S.count == G.count
    draws = [S.draw(k) for k in range(400)]
    parts = [d.split(S.sizes) for d in draws]
    for (l, r_, pools, always), codes in zip(S.plan, zip(*parts)):
        for c in codes[:20]:
            assert len(set(c.tolist())) == len(c) and set(always.tolist()) <= set(c.tolist())
            assert all(q >= 1 and len(set(p.tolist()) & set(c.tolist())) == q for p, q in pools)
    assert all(len(d) == 64 for d in draws) and torch.equal(S.draw(3), draws[3]) and not torch.equal(draws[3], draws[4])
    with torch.no_grad():
        u = m.flat(T.operator(net, net._backbone_features(S.s, **S.args)))
        L = torch.stack([sum((S.difference(u, l, r, c, S.label(l, r, c)).square().sum((1, 2, 3)) * w).sum()
                             for (l, r, _, _), c, w in zip(S.plan, codes, S.weights) if len(c)) for codes in parts])
    L = L.double() / (S.elements * T.SCALE**2)
    off = float(L.mean() / want.detach() - 1), float(L.std() / want.detach() / 20)
    print("mean of 400 draws against the full loss", *off)
    assert abs(off[0]) < 4 * off[1] and off[1] < .1
    assert abs(float(S.loss(net, 3)) / float(L[3]) - 1) < 1e-5
    assert not torch.equal(fresh(64, 8, m).draw(3), draws[3])
    with pytest.raises(ValueError, match="too few"):
        fresh(5, 7, m)
    N = fresh(None, 7, m)                                   # held out: never drawn, all the same scored
    assert N.blocks == 0 and N.count == S.count and T.evaluate(net, [N])["rmse_meV"] == after["rmse_meV"]
    # the comparison sees a wrong map and a wrong place of a pair
    M, G.row = m.D[1, 0], G.row.roll(1)
    assert G.against(net, F)[0] > 1e-2
    G.row = G.row.roll(-1)
    m.D[1, 0] = M[0], M[1] * 1.001
    assert G.against(net, F)[0] > 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("sampled", [True, False])
@pytest.mark.parametrize("key", ["T001", "U001"])
def test_labels_in_memory(data, key, sampled):
    """The label in main memory: nothing of it is on the GPU, and loss, gradient and scores are those of the label on the GPU."""
    metas = T.metadata(data, ["toy", "toysoc"])
    layout = T.Layout([u for k in ("T001", "T002") for u in zip(*T.orbitals(data, k, metas[k])[::2])], A.m_order)
    spec = T.network_spec(layout, CUT, SKIN)
    net = T.build(A, spec, torch.device("cuda"), 5)
    with torch.no_grad():                                   # the residual head starts with zeros
        for q in net.reference_operator_residual_head.parameters():
            q += .02 * torch.randn(q.shape, generator=torch.Generator().manual_seed(q.numel())).to(q)
    raw, m, seen = T.read(data, key, metas[key], layout, CUT), T.BlockMap(layout), []
    for home in (None, "cpu"):
        f = F = T.Frame(A, net, layout, raw, spec, home)
        if sampled:
            assert m.learn(net, raw, F)
            f = T.Drawn(A, net, layout, raw, spec, 60, 7, m, home)
            assert max(f.against(net, F)) < 1e-5
        assert {t.device.type for t in ([f.Y] if sampled else f.targets)} == {home or "cuda"} and f.dev.type == "cuda"
        T.set_mode(A, net, True)
        L = f.loss(net, 3)
        g = torch.autograd.grad(L, [p for p in net.parameters() if p.requires_grad], allow_unused=True)
        T.set_mode(A, net, False)
        seen.append((float(L), torch.cat([u.flatten() for u in g if u is not None]), T.evaluate(net, [f])))
    (a, ga, ea), (b, gb, eb) = seen
    assert abs(a / b - 1) < 1e-6 and float((ga - gb).norm() / ga.norm()) < 1e-5     # a GPU adds up in any order
    for a, b in ((ea, eb), *((ea["pairs"][k], v) for k, v in eb["pairs"].items()), *((ea[k], eb[k]) for k in ("on_site", "off_site"))):
        assert all(a[q] == pytest.approx(v, rel=1e-6) for q, v in b.items() if isinstance(v, float))


@pytest.mark.parametrize("kind", ["sampled", "full"])
def test_run_with_labels_in_memory(data, tmp_path, kind, request):
    """The run is the same, and one may go on as the other."""
    finished = request.getfixturevalue("finished" if kind == "sampled" else "finished_full")
    run_on_cpu(data, tmp_path / "a", *RUNS[kind], "--labels-in", "memory", "--stop-after", "3")
    run_on_cpu(data, tmp_path / "b", *RUNS[kind], "--resume", str(tmp_path / "a/last.pt"))
    a, b = load(finished / "final.pt"), load(tmp_path / "b/final.pt")
    assert a["manifest"] == b["manifest"] and all(torch.equal(v, b["model"][k]) for k, v in a["model"].items())
    if torch.cuda.is_available():
        run(data, tmp_path / "c", *RUNS[kind], "--labels-in", "memory")
        c = load(tmp_path / "c/final.pt")["receipt"]["validation_rmse_meV"]
        assert c == pytest.approx(a["receipt"]["validation_rmse_meV"], rel=1e-3)


def test_share_of_blocks(tmp_path, monkeypatch):
    """--blocks below 1: that share of each frame's blocks, never fewer than BLOCKS nor more than there are. A run keeps it."""
    assert [T.how_many(*q) for q in ((64, 1000), (64, 50), (.04, 10**6), (.04, 10**5), (.04, 1000), (.5, 20001), (.14, 10**5),
                                     (.04, 18000, 9001), (64, 18000, 9001))] == \
        [64, 50, 40000, T.BLOCKS, 1000, 10001, 14000, 9001, 64]
    assert [T.number_or_share(q) for q in ("8192", "1", ".04", "1e4")] == [8192, 1, .04, 10000]
    for bad in ("0", "-1", "1.5", "nan", "inf", "-.1"):
        with pytest.raises(T.argparse.ArgumentTypeError):
            T.number_or_share(bad)
    monkeypatch.setattr(T, "BLOCKS", 40)
    write(tmp_path, "T001", "train")
    write(tmp_path, "T002", "train", seed=5)
    write(tmp_path, "V001", "validation", seed=9)
    run(tmp_path, tmp_path / "a", "--epochs", "1", "--blocks", ".5")
    u = {u["frame"]: u for u in events(tmp_path / "a", "sampled")}
    assert u["V001"]["blocks"] == 0 and load(tmp_path / "a/last.pt")["manifest"]["blocks"] == .5
    assert all(u[k]["blocks"] == max(40, T.math.ceil(.5 * u[k]["of"])) < u[k]["of"] for k in ("T001", "T002"))
    with pytest.raises(ValueError, match="another run"):
        run(tmp_path, tmp_path / "b", "--epochs", "2", "--blocks", ".4", "--resume", str(tmp_path / "a/last.pt"))
    run(tmp_path, tmp_path / "b", "--epochs", "2", "--blocks", ".5", "--resume", str(tmp_path / "a/last.pt"))
    assert load(tmp_path / "b/last.pt")["receipt"]["step"] == 4
    assert {k: q["blocks"] for k, q in u.items()} == {q["frame"]: q["blocks"] for q in events(tmp_path / "b", "sampled")}


def test_blocks_of_a_larger_held_out_frame(tmp_path):
    """Too few blocks per update for a held-out frame do not matter: it is never drawn from."""
    write(tmp_path, "T001", "train", seed=1, Z=[8, 1, 1, 1])
    write(tmp_path, "V001", "validation", seed=2, Z=[8, 8, 8, 8])
    run(tmp_path, tmp_path / "a", "--epochs", "1", "--blocks", "28")
    u = {u["frame"]: u for u in events(tmp_path / "a", "sampled")}
    assert (u["T001"]["blocks"], u["V001"]["blocks"]) == (28, 0) and set(events(tmp_path / "a", "score")[-1]["frames"]) == {"V001"}
    with pytest.raises(ValueError, match="V001.*too few"):
        run(tmp_path, tmp_path / "b", "--epochs", "1", "--blocks", "28", "--train-ids", "T001", "V001", "--holdout")


def test_map_from_several_frames(tmp_path):
    """The first frame has no O; the only O of the second sees no other one, and nothing shows how its own block is decoded:
    this frame keeps the full loss; the third completes the map."""
    write(tmp_path, "A001", "train", seed=1, Z=[1, 1, 1, 1])
    write(tmp_path, "B001", "train", seed=2, Z=[8, 1, 1, 1], wide=True)
    write(tmp_path, "C001", "train", seed=3)
    write(tmp_path, "D001", "train", seed=4, Z=[8, 1, 1, 1], wide=True)
    run(tmp_path, tmp_path / "a", "--epochs", "1", "--blocks", "64")
    u = {u["frame"]: u for u in events(tmp_path / "a", "sampled")}
    print(u)
    assert [u[k]["blocks"] for k in ("A001", "B001", "C001", "D001")] == [min(64, u["A001"]["of"]), None, 64, min(64, u["D001"]["of"])]
    assert "full loss" in u["B001"]["note"]
    # a held-out frame completes it: too late for the training frame before it, in a run that goes on as well
    ids = ("--epochs", "2", "--blocks", "64", "--train-ids", "A001", "B001", "--holdout", "C001", "D001")
    run_on_cpu(tmp_path, tmp_path / "b", *ids)
    run_on_cpu(tmp_path, tmp_path / "c", *ids, "--stop-after", "3")
    run_on_cpu(tmp_path, tmp_path / "d", *ids, "--resume", str(tmp_path / "c/last.pt"))
    for k in "bd":
        u = {u["frame"]: u["blocks"] for u in events(tmp_path / k, "sampled")}
        assert u == dict(A001=u["A001"], B001=None, C001=0, D001=0) and u["A001"]
    x, y = (load(tmp_path / k / "final.pt")["model"] for k in "bd")
    assert all(torch.equal(v, y[k]) for k, v in x.items())


def test_shared_norm(data, toy, tmp_path):
    """One RMS per row: a frame with exact symmetries passes the check and is trained on; the file says which norm it is."""
    write(tmp_path, "S001", "train", flat=True)
    write(tmp_path, "T001", "train", seed=1)
    run(tmp_path, tmp_path / "a", "--stop-after", "1")
    seen = {u["frame"]: u for u in events(tmp_path / "a", "checks")}
    print({k: max(u["relative"].values()) for k, u in seen.items()})
    st = load(tmp_path / "a/last.pt")
    assert all(u["passed"] for u in seen.values()) and st["manifest"]["structure_ids"] == ["S001", "T001"]
    layout = toy[1]
    with pytest.raises(ValueError, match="norm 'shared'"):  # the same parameters, another network
        T.restore("x", st, T.build(A, T.network_spec(layout, CUT, SKIN, norm="hybrid"), CPU, 3), None)
    h0t = pytest.importorskip("ictc_volth.charge_lock.h0_trunk")
    t = h0t.H0Trunk.from_h0_checkpoint(tmp_path / "a/last.pt", dict(h0t.SPEC, package=PKG))
    assert t.spec["norm"] == "shared"
    names = {type(q).__name__ for q in t.decoder.modules()}
    assert {q for q in names if "Carrier" in q and "Norm" in q} == {"_ReferenceCarrierSharedNorm"}
    with pytest.raises(ValueError, match="spec norm 'shared', but its model has 'hybrid'"):
        h0t.build_decoder(dict(t.spec, model=dict(t.spec["model"], equivariant_norm="hybrid")))
    spec = T.network_spec(layout, CUT, SKIN)
    spec["model_config"] = dict(spec["model_config"], ictd_fusion_reference_full_o3_refiner=True)
    with pytest.raises(ValueError, match="not implemented for reference_direct_full_o3_refiner"):
        T.build(A, spec, CPU, 3)


def test_messages_near_the_cutoff(data, toy, tmp_path):
    """The fade: the envelope of the messages to the atoms alone; the grids: the Gaussians reach cutoff + skin."""
    from ictc_volth.models.mpnn_hamiltonian import _quintic_transition_envelope as fade
    metas, layout, spec, both = toy
    f, end = T.read(data, "T003", metas["T003"], layout, CUT), CUT + SKIN
    f.x, f.c = f.x * 1.03, f.c * 1.03                       # (as it is no pair lies between the cutoff and cutoff + skin)
    smp, args, _ = T.sample(A, layout, f, spec)

    def look(net):
        """Features, and the envelope and distances that every convolution was given."""
        bb, seen, undo = net.geometry_model.backbone, {}, []
        for kind in ("node", "edge"):
            for k, u in enumerate(getattr(bb, f"{kind}_updates")):
                old = u.conv._weights
                u.conv._weights = lambda r, e, old=old, key=(kind, k): seen.__setitem__(key, e.clone()) or old(r, e)
                undo.append(u.conv)
        edges = bb._edges
        bb._edges = lambda *a, **k: seen.setdefault("d", edges(*a, **k))
        with torch.no_grad():
            out = net._backbone_features(smp, **args)
        for m in undo:
            del m._weights
        del bb._edges
        return out["node_equiv_o3_reference"], seen

    plain, one = (T.build(A, T.network_spec(layout, CUT, SKIN, node_fade=q, whole_grids=False), CPU, 3) for q in (None, 1.))
    a, seen = look(plain)
    assert all(torch.equal(v, look(one)[0][k]) for k, v in a.items())        # F = 1: the network without the option
    assert "ictd_fusion_node_message_transition_fraction" not in plain.geometry_model.model_config
    _, now = look(both)
    d = now["d"][3].float()
    assert ((d > .8 * CUT) & (d < CUT)).any() and (d > CUT).any()            # the frame has such pairs
    for (kind, k), e in ((q, v) for q, v in now.items() if q != "d"):
        want = fade(d, .8 * CUT if kind == "node" else CUT, end)
        assert torch.allclose(e, want, atol=1e-6), (kind, k)
        assert torch.allclose(seen[kind, k], fade(d, CUT, end), atol=1e-6)
    assert {k for k in now if k != "d"} == {(q, k) for q in ("node", "edge") for k in range(3)}
    old, new = plain.geometry_model.backbone, both.geometry_model.backbone
    assert [float(m.gaussian_offsets[-1]) for m in (old.radial, old.distance_expansion)] == pytest.approx([CUT, 6.])
    assert T.gaussians(8.5) == (128, 64) and T.gaussians(end) == (115, 57)
    for m, n in ((new.radial, 115), (new.distance_expansion, 57)):
        assert len(m.gaussian_offsets) == n and float(m.gaussian_offsets[-1]) == pytest.approx(end)
        assert torch.allclose(m.gaussian_widths, torch.tensor(end / (n - 1)))
    assert both.geometry_model.radial is new.radial                          # the block head reads the same grid

    # through a training step, the checkpoint and the lock's reader; a network without the options is refused
    run(data, tmp_path / "a", "--stop-after", "1")
    st = load(tmp_path / "a/last.pt")
    said = {k: v for k, v in st["manifest"]["model_config"].items() if k not in T.network_spec(layout, **BEFORE)["model_config"]}
    assert said == dict(ictd_fusion_node_message_transition_fraction=.8, ictd_fusion_radial_grids_to_environment=True,
                        radial_basis=115, ictd_fusion_distance_basis=57)
    with pytest.raises(ValueError, match="other messages"):
        T.restore("x", st, plain, None)
    h0t = pytest.importorskip("ictc_volth.charge_lock.h0_trunk")
    pytest.importorskip("vesin_torch")
    t = h0t.H0Trunk.from_h0_checkpoint(tmp_path / "a/last.pt", dict(h0t.SPEC, package=PKG))
    bb = t.decoder.backbone
    assert bb.node_message_transition_fraction == .8 and float(bb.radial.gaussian_offsets[-1]) == pytest.approx(end)
    both = T.build(A, spec, CPU, 3)
    both.load_state_dict(st["model"])
    node, blocks = t.carriers(f.x, f.c, torch.tensor(f.Z), "vesin_torch_cell_list")
    want = look(both)[0]
    rel = lambda a, b: float((a - b).norm() / b.norm())  # noqa: E731
    assert all(rel(q, want[l, p]) < 1e-4 for q, (l, p, _) in zip(blocks, t.layout))
    for bad in (dict(node_fade=1.2), dict(node_fade=-.1)):
        with pytest.raises(ValueError, match="must lie in"):
            T.build(A, T.network_spec(layout, CUT, SKIN, **bad), CPU, 3)
    with pytest.raises(ValueError, match="positive"):                        # nothing to fade into
        type(new)(hidden_dim=32, num_layers=3, radial_basis=128, cutoff=8., max_atomic_number=8, max_geometric_l=5,
                  species_list=[1, 8], node_message_transition_fraction=.8)


def test_defaults(toy):
    """At 8 A + 0.5 A the network of the defaults, and that of the other choices."""
    layout, base = toy[1], dict(cutoff_A=8., skin_A=.5, tier="full", layout="authoritative-parity", build_threads=4)
    shells = dict(species_list=[1, 8], head_shell_max_multiplicity=2, ictd_fusion_reference_shell_multiplicities=[2, 1, 1, 1])
    sums = dict(spacing_A=.5, shells={"1": [1, 1, 0, 0], "8": [2, 1, 1, 0]})
    assert T.network_spec(layout) == dict(base, norm="shared", onsite_sums=sums, model_config=dict(
        shells, ictd_fusion_node_message_transition_fraction=.8, ictd_fusion_radial_grids_to_environment=True))
    assert T.network_spec(layout, **BEFORE) == dict(base, norm="hybrid", model_config=shells)
    spacing = [[end / (n - 1) for n in T.gaussians(end)] for end in (4.5, 5.5, 8.5, 11.08, 12.5)]
    assert all(q == pytest.approx(spacing[2], rel=.02) for q in spacing)


@pytest.mark.parametrize("rc", [5., 8., 12.])
def test_other_cutoffs(rc, tmp_path):
    """Training, checkpoint and the lock's reader at another cutoff; what lies beyond cutoff + skin is not seen."""
    write(tmp_path, "T001", "train", seed=1, rc=rc)
    write(tmp_path, "T002", "validation", seed=2, rc=rc)
    run(tmp_path, tmp_path / "a", "--cutoff", str(rc), "--skin", ".5", "--stop-after", "2")
    assert all(u["passed"] and u["cut"] is None for u in events(tmp_path / "a", "checks"))   # partners, rotation, inversion
    st = load(tmp_path / "a/last.pt")
    h0t = pytest.importorskip("ictc_volth.charge_lock.h0_trunk")
    pytest.importorskip("vesin_torch")
    t = h0t.H0Trunk.from_h0_checkpoint(tmp_path / "a/last.pt", dict(h0t.SPEC, package=PKG))
    bb, count = t.decoder.backbone, T.gaussians(rc + .5)
    assert t.rc == rc + .5 and t.spec["layout"] == st["manifest"]["layout"] == ("authoritative-parity" if rc == 8. else "scalable")
    assert (count == (128, 64)) == (rc == 8.)
    for m, n in zip((bb.radial, bb.distance_expansion), count):
        assert len(m.gaussian_offsets) == n and float(m.gaussian_offsets[-1]) == pytest.approx(rc + .5)
        assert torch.allclose(m.gaussian_widths, torch.tensor((rc + .5) / (n - 1)))
    c, Z = torch.diag(torch.tensor([40., 40., 60.], dtype=torch.float64)), torch.tensor([8, 1, 8])
    x = torch.tensor([[5., 5., 5.], [6., 5.3, 5.2], [5.2, 5.1, 5.]], dtype=torch.float64)

    def seen(h):
        """Features of the lower two atoms with the third h above the first."""
        y = x.clone()
        y[2, 2] += h
        return t.features(y, c, Z, "vesin_torch_cell_list")[:2]
    far, scale = seen(rc + 3.), seen(rc + 3.).abs().max()
    assert torch.equal(seen(rc + .8), far) and float((seen(.8 * rc) - far).abs().max()) > 1e-4 * scale
    assert float((seen(rc + .45) - far).abs().max()) < float((seen(rc) - far).abs().max())


WIDTHS = {"mid_widths": {"0,1": 72, "1,-1": 40, "2,1": 24, "3,-1": 12, "4,1": 10},
          "final_node_widths": {"0,1": 72, "1,-1": 40, "1,1": 36, "2,-1": 20, "2,1": 24, "3,-1": 12, "3,1": 9, "4,1": 10},
          "final_edge_widths": {"0,-1": 40, "0,1": 60, "1,-1": 96, "1,1": 106, "2,-1": 88, "2,1": 104, "3,-1": 48, "3,1": 64, "4,-1": 30,
                                "4,1": 24, "5,1": 8, "5,-1": 8, "6,-1": 4, "6,1": 6, "7,1": 2}}


def test_other_widths(data, toy, tmp_path):
    """--widths: the channels are those asked for, in training, in the checkpoint and for the lock's reader; the rest is as registered;
    the network still transforms rightly; a run does not go on with other channels."""
    layout, plain = toy[1], toy[2]
    spec = T.network_spec(layout, CUT, SKIN, widths=WIDTHS)
    more = {k: v for k, v in spec["model_config"].items() if plain["model_config"].get(k) != v}
    assert spec["layout"] == "scalable" and set(more) == {"reference_layout_width_overrides", "ictd_fusion_final_edge_multiplicities"}
    assert more["ictd_fusion_final_edge_multiplicities"] == [60, 106, 104, 64, 30, 8, 6, 2]
    assert {k: v for k, v in spec.items() if k not in ("layout", "model_config")} == {
        k: v for k, v in plain.items() if k not in ("layout", "model_config")}
    assert T.network_spec(layout, CUT, SKIN) == plain                            # without --widths nothing changes
    args = ("--widths", json.dumps(WIDTHS))
    run(data, tmp_path / "a", *args, "--stop-after", "2")
    assert all(u["passed"] for u in events(tmp_path / "a", "checks"))           # partners, rotation, inversion
    st, asked = load(tmp_path / "a/last.pt"), {n: {tuple(map(int, k.split(","))): w for k, w in q.items()} for n, q in WIDTHS.items()}
    h0t = pytest.importorskip("ictc_volth.charge_lock.h0_trunk")
    b = h0t.H0Trunk.from_h0_checkpoint(tmp_path / "a/last.pt", dict(h0t.SPEC, package=PKG)).decoder.backbone
    assert b.mid_widths_effective == asked["mid_widths"] and b.final_edge_widths == asked["final_edge_widths"]
    assert b.final_node_widths == asked["final_node_widths"]
    some = T.build(A, T.network_spec(layout, CUT, SKIN, widths={"mid_widths": WIDTHS["mid_widths"]}), CPU, 3).geometry_model.backbone
    usual = T.build(A, plain, CPU, 3).geometry_model.backbone                   # a table left out keeps the registered numbers
    assert some.mid_widths_effective == asked["mid_widths"] and usual.final_node_widths == some.final_node_widths
    assert usual.final_edge_widths == some.final_edge_widths
    assert st["manifest"]["model_config"]["reference_layout_width_overrides"] == T.channel_tables(WIDTHS)
    with pytest.raises(ValueError, match="of another run"):
        run(data, tmp_path / "b", "--resume", str(tmp_path / "a/last.pt"))
    run(data, tmp_path / "b", *args, "--resume", str(tmp_path / "a/last.pt"), "--stop-after", "3")
    for bad, why in (({}, "some of"), ({"mid": {"0,1": 8}}, "some of"), ({"mid_widths": {"0,1": 0}}, "whole numbers"),
                     ({"mid_widths": {"0,1": 8.5}}, "whole numbers"), ({"mid_widths": {"0,2": 8}}, "carriers are"),
                     ({"final_edge_widths": {"0,1": 8, "2,1": 8}}, "every l")):
        with pytest.raises(ValueError, match=why):
            T.network_spec(layout, CUT, SKIN, widths=bad)
    with pytest.raises(ValueError, match="exactly the authoritative carrier set"):                  # one carrier is missing
        T.build(A, T.network_spec(layout, CUT, SKIN, widths={"mid_widths": {"0,1": 72, "1,-1": 40}}), CPU, 3)


def test_labels_beyond_the_cutoff(data, toy, tmp_path):
    """They are cut, and what they hold is said; labels that do not reach the cutoff are refused."""
    metas, layout, _, _ = toy
    f, g = (T.read(data, "T002", metas["T002"], layout, r) for r in (CUT, 6.9))
    near = T.pair_keys(*T.neighbours(f.x, f.c, 6.9)[:3])
    whole = {k: f.Y[n] for n, k in enumerate(T.pair_keys(f.i, f.j, f.T))}
    keys = T.pair_keys(g.i, g.j, g.T)
    assert f.cut is None and sorted(keys) == sorted(near) and 0 < len(keys) < len(whole)
    own = [{k for k in q if k[0] == k[1] and any(k[2])} for q in (keys, whole)]
    assert own[0] and own[0] < own[1]                       # of the pairs of an atom with its images some stay (one of each two is made)
    assert all(torch.equal(g.Y[n], whole[k]) for n, k in enumerate(keys))
    assert torch.equal(g.Y[g.rev].mH, g.Y) and torch.equal(g.T[g.rev], -g.T) and torch.equal(g.i[g.rev], g.j)
    lost = torch.stack([whole[k] for k in set(whole) - set(keys)])
    away = torch.stack([v for k, v in whole.items() if k[0] != k[1] or any(k[2])])
    assert (g.cut["pairs"], g.cut["of"]) == (len(lost), len(whole)) and g.cut["largest_eV"] == pytest.approx(float(lost.abs().max()))
    assert g.cut["share_of_norm"] == pytest.approx(float(lost.norm() / f.Y.norm()), rel=1e-5)
    assert g.cut["share_of_offsite_norm"] == pytest.approx(float(lost.norm() / away.norm()), rel=1e-5)
    with pytest.raises(ValueError, match="not the pairs within"):
        T.read(data, "T002", metas["T002"], layout, 8.)
    run(data, tmp_path / "a", "--cutoff", "6.9", "--stop-after", "1")
    said = {u["frame"]: u["cut"] for u in events(tmp_path / "a", "checks")}
    assert said["T002"] == g.cut and events(tmp_path / "a", "labels_cut")[0]["worst"]["largest_eV"] == max(
        v["largest_eV"] for v in said.values())


def test_weights_of_another_cutoff(toy, tmp_path, data):
    """The shapes may be the same; the envelopes are not in the weights."""
    _, layout, _, net = toy
    run(data, tmp_path / "a", "--stop-after", "1")
    st = load(tmp_path / "a/last.pt")
    with pytest.raises(ValueError, match="other messages.*cutoff"):
        T.restore("x", st, T.build(A, T.network_spec(layout, CUT + .01, SKIN), CPU, 3), None)
    h0t = pytest.importorskip("ictc_volth.charge_lock.h0_trunk")
    spec = T.network_spec(layout, CUT + .01, SKIN)
    state = {k[len("geometry_model."):]: v for k, v in st["model"].items() if k.startswith("geometry_model.")}
    with pytest.raises(ValueError, match="another cutoff"):
        h0t.H0Trunk(dict(h0t.SPEC, package=PKG, cutoff_A=CUT + .01, skin_A=SKIN, norm="shared", layout=spec["layout"],
                         model=spec["model_config"]), state)


def test_shared_rms():
    """A carrier that vanishes stays as small as it is; one divisor for a row; rows do not see each other."""
    rms = T.importlib.import_module(f"{PKG}.models.shared_norm").shared_rms
    g = torch.Generator().manual_seed(1)
    b = {(0, 1): torch.randn(3, 8, 1, generator=g), (1, -1): 1e-7 * torch.randn(3, 4, 3, generator=g),
         (2, 1): torch.randn(3, 4, 5, generator=g)}
    s = rms(b)
    q = {c: v.square().mean((1, 2)) for c, v in b.items()}
    assert s.shape == (3, 1, 1) and torch.allclose(s.flatten()**2, .5 * q[0, 1] + .25 * (q[1, -1] + q[2, 1]) + 1e-4)
    assert float((b[1, -1] / s).abs().max()) < 1e-6
    assert torch.equal(rms({c: v[1:2] for c, v in b.items()}), s[1:2])
    assert torch.allclose(rms({(1, -1): b[2, 1][:, :, :3]}).flatten()**2, b[2, 1][:, :, :3].square().mean((1, 2)) + 1e-4)


def events(out, name):
    return [u for u in map(json.loads, (out / "log.jsonl").read_text().splitlines()) if u["event"] == name]


def test_symmetric_frames(tmp_path):
    """A frame with exact symmetries is found, left out by default, and named; every frame is looked at."""
    for n, (key, split, flat) in enumerate((("S001", "train", True), ("T001", "train", False), ("S002", "validation", True),
                                            ("T002", "train", False), ("T003", "validation", False))):
        write(tmp_path, key, split, seed=n, flat=flat)
    run(tmp_path, tmp_path / "a", *OPTIONS, "--stop-after", "1")               # (norm 'shared' takes them all: test_shared_norm)
    seen = {u["frame"]: u for u in events(tmp_path / "a", "checks")}
    print({k: (max(u["relative"].values()), u["atoms_moved"] and max(u["atoms_moved"].values())) for k, u in seen.items()})
    assert {k: u["passed"] for k, u in seen.items()} == dict(S001=False, T001=True, T002=True, S002=False, T003=True)
    man = load(tmp_path / "a/last.pt")["manifest"]
    assert (man["structure_ids"], man["holdout_ids"], man["symmetric_ids"], man["updates"]) == (
        ["T001", "T002"], ["T003"], ["S001", "S002"], 6)
    assert set(events(tmp_path / "a", "score")[-1]["frames"]) == {"T003"}
    run(tmp_path, tmp_path / "b", *OPTIONS, "--resume", str(tmp_path / "a/last.pt"), "--stop-after", "2")      # found again from the file
    assert load(tmp_path / "b/last.pt")["manifest"] == man and len(events(tmp_path / "b", "checks")) == 1
    run(tmp_path, tmp_path / "c", *OPTIONS, "--keep-symmetric", "--stop-after", "1")
    man = load(tmp_path / "c/last.pt")["manifest"]
    assert (man["structure_ids"], man["holdout_ids"]) == (["S001", "T001", "T002"], ["S002", "T003"]) and man["keep_symmetric"]
    with pytest.raises(ValueError, match="exact symmetries"):
        run(tmp_path, tmp_path / "d", *OPTIONS, "--train-ids", "S001")
    assert not (tmp_path / "d").exists()
    run(tmp_path, tmp_path / "e", *OPTIONS, "--train-ids", "T001", "--holdout", "S002", "--stop-after", "1")
    assert load(tmp_path / "e/last.pt")["manifest"]["holdout_ids"] == []
    assert "no held-out" in events(tmp_path / "e", "symmetric")[0]["note"]


def test_frames_that_are_rotated(tmp_path, monkeypatch):
    """--check-frames of them, evenly spread, and the first with a new pair of elements; the labels of all are checked."""
    keys = [f"T00{n}" for n in range(1, 7)]
    for n, key in enumerate(keys):
        write(tmp_path, key, "validation" if n == 5 else "train", seed=n, Z=None if n == 1 else [1, 1, 1, 1], wide=n != 1)
    names = lambda out, event: [u["frame"] for u in events(tmp_path / out, event)]  # noqa: E731
    run(tmp_path, tmp_path / "a", "--check-frames", "2", "--stop-after", "1")
    assert names("a", "checks") == ["T001", "T002", "T004"] and names("a", "labels") == ["T003", "T005", "T006"]
    assert names("a", "sampled") == keys and [u["frame"] for u in events(tmp_path / "a", "sampled") if u["against_decoder"] is not None] == [
        "T001", "T002", "T004"]
    man = load(tmp_path / "a/last.pt")["manifest"]
    assert (man["structure_ids"], man["holdout_ids"], man["symmetric_ids"]) == (keys[:5], keys[5:], [])
    run(tmp_path, tmp_path / "b", "--resume", str(tmp_path / "a/last.pt"), "--stop-after", "2")       # the number is not the run's
    assert names("b", "checks") == ["T001"] and names("b", "sampled") == keys
    run(tmp_path, tmp_path / "c", *OPTIONS, "--check-frames", "2", "--stop-after", "1")
    assert names("c", "checks") == keys and not names("c", "labels")
    own = T.symmetry
    monkeypatch.setattr(T, "symmetry", lambda A_, net, layout, f, *r: {
        k: v + .5 * (f.key == "T004") for k, v in own(A_, net, layout, f, *r).items()})
    with pytest.raises(RuntimeError, match="does not transform.*T004"):
        run(tmp_path, tmp_path / "d", "--check-frames", "2")
    p = tmp_path / "operators8/T003.npz"                    # not rotated, but its labels are looked at
    d = dict(np.load(p))
    d["i"], d["j"], d["shift"] = d["i"][:-1], d["j"][:-1], d["shift"][:-1]
    d["H0"], d["start"] = d["H0"][:d["start"][-2]], d["start"][:-1]
    np.savez(p, **d)
    with pytest.raises(ValueError, match="T003"):
        run(tmp_path, tmp_path / "e", "--check-frames", "2")
    assert not (tmp_path / "d").exists() and not (tmp_path / "e").exists()


@pytest.mark.parametrize("Z", [[8, 1, 8, 1], [8, 8, 1, 1]], ids=["two elements", "one element"])
def test_elements_that_do_not_meet(tmp_path, Z):
    """Two elements in one frame but beyond the cutoff of each other, or no two atoms of the same element within it: the first
    frame in which they meet is checked."""
    write(tmp_path, "T001", "train", seed=1, Z=Z, wide=True, apart=11.)
    write(tmp_path, "T002", "train", seed=2, wide=True)
    write(tmp_path, "T003", "train", seed=3, wide=True)
    run(tmp_path, tmp_path / "a", "--check-frames", "1", "--stop-after", "1", "--blocks", "64")
    assert [[u["frame"] for u in events(tmp_path / "a", e)] for e in ("checks", "labels")] == [["T001", "T002"], ["T003"]]


def test_two_nets_apart(tmp_path):
    """Two atoms that see only their own images fail in both forms; frames with only the one or only the other element do not
    excuse that, one with both does. (The norm 'hybrid'.)"""
    write(tmp_path, "A001", "train", Z=[8, 1])
    for n, (k, Z) in enumerate((("B001", [8] * 4), ("C001", [1] * 4), ("T001", [8, 1, 8, 1]))):
        write(tmp_path, k, "train", seed=n, Z=Z)
    with pytest.raises(RuntimeError, match="another frame of the same elements.*A001"):
        run(tmp_path, tmp_path / "a", *OPTIONS, "--train-ids", "A001", "B001", "C001")
    run(tmp_path, tmp_path / "b", *OPTIONS, "--stop-after", "1")
    assert load(tmp_path / "b/last.pt")["manifest"]["symmetric_ids"] == ["A001"]


def test_one_atom_per_cell(tmp_path):
    """Moving the only atom leaves every symmetry: such a frame is judged by the others with its elements. (The norm 'hybrid'.)"""
    write(tmp_path, "A001", "train", Z=[8])
    write(tmp_path, "T001", "train", seed=1)
    run(tmp_path, tmp_path / "a", *OPTIONS, "--stop-after", "1")
    u = events(tmp_path / "a", "checks")[0]
    print(u["frame"], max(u["relative"].values()), max(u["atoms_moved"].values()))
    man = load(tmp_path / "a/last.pt")["manifest"]
    assert not u["passed"] and max(u["atoms_moved"].values()) > T.TOL
    assert (man["structure_ids"], man["symmetric_ids"]) == (["T001"], ["A001"])
    with pytest.raises(RuntimeError, match="another frame of the same elements"):
        run(tmp_path, tmp_path / "b", *OPTIONS, "--train-ids", "A001")
    assert not (tmp_path / "b").exists()


def test_one_atom_per_cell_with_the_default_norm(tmp_path, monkeypatch):
    """It passes as it is and is trained on. If a frame did not, those that nobody rotated could not be trusted either."""
    write(tmp_path, "A001", "train", Z=[8])
    write(tmp_path, "T001", "train", seed=1)
    write(tmp_path, "T002", "train", seed=2)
    run(tmp_path, tmp_path / "a", "--check-frames", "1000000000", "--stop-after", "1")
    u = events(tmp_path / "a", "checks")
    print(u[0]["frame"], max(u[0]["relative"].values()))
    assert [(k["frame"], k["passed"]) for k in u] == [("A001", True), ("T001", True), ("T002", True)]
    assert load(tmp_path / "a/last.pt")["manifest"]["structure_ids"] == ["A001", "T001", "T002"]
    own = T.check
    monkeypatch.setattr(T, "check", lambda *k: (own(*k)[0], own(*k)[0], k[3]))
    with pytest.raises(RuntimeError, match="--check-frames 3 looks for all"):
        run(tmp_path, tmp_path / "b", "--check-frames", "1")
    assert not (tmp_path / "b").exists()


def test_wrong_code_is_refused(tmp_path, monkeypatch):
    """Harmonics of the wrong sign; one frame of four atoms that fails in both forms though others pass."""
    write(tmp_path, "S001", "train", flat=True)
    write(tmp_path, "T001", "train", seed=1)
    write(tmp_path, "T002", "train", seed=2)
    own = T.symmetry
    with monkeypatch.context() as m:
        m.setattr(T, "symmetry", lambda A_, net, layout, f, *r: {
            k: v + .5 * (f.key == "T002") for k, v in own(A_, net, layout, f, *r).items()})
        with pytest.raises(RuntimeError, match="does not transform.*T002"):
            run(tmp_path, tmp_path / "a")
    right = T.harmonics
    monkeypatch.setattr(T, "harmonics", lambda l, v: right(l, v) * (torch.tensor([1., -1., 1.]) if l == 1 else 1.))
    with pytest.raises(RuntimeError, match="does not transform"):
        run(tmp_path, tmp_path / "a")
    assert not (tmp_path / "a").exists()


def test_element_lost_with_the_symmetric_frames(tmp_path):
    """An element that only a left-out training frame has: nothing would train it."""
    write(tmp_path, "S001", "train", flat=True)
    write(tmp_path, "T001", "train", seed=1, Z=[1, 1, 1, 1])
    write(tmp_path, "V001", "validation", seed=2)
    with pytest.raises(ValueError, match=r"\[8\] are in no training frame.*S001"):
        run(tmp_path, tmp_path / "a", *OPTIONS)
    assert not (tmp_path / "a").exists()


@pytest.mark.parametrize("options", [(), OPTIONS], ids=["default", "before"])
def test_soc_and_nothing_held_out(data, tmp_path, options):
    out = tmp_path / "soc"
    run(data, out, "--epochs", "2", *options, material="toysoc")
    st = load(out / "final.pt")
    assert st["manifest"]["soc"] and st["manifest"]["holdout_ids"] == [] and st["receipt"]["step"] == 2
    assert st["receipt"]["validation_rmse_meV"] is None and st["receipt"]["training_rmse_meV"] > 0
    assert st["receipt"]["best"]["of"] == "training" and events(out, "done")[0]["held_out"] is None


def test_bad_commands_and_data(data, tmp_path, monkeypatch):
    for more in (["--epochs", "0"], ["--score-every", "0"], ["--stop-after", "0"], ["--blocks", "0"], ["--ema", "0"],
                 ["--factor", "2"], ["--patience", "-1"], ["--warmup-epochs", "-1"], ["--peak-lr", "0", "1e-3"],
                 ["--check-frames", "0"]):
        with pytest.raises(SystemExit):
            run(data, tmp_path / "x", *more)
    write(tmp_path, "T001", "train")
    p = tmp_path / "operators8/T001.npz"
    with np.load(p) as h:
        d = {k: h[k] for k in h.files}
    np.savez(p, **dict(d, version=np.array("other")))
    with pytest.raises(ValueError, match="version"):
        run(tmp_path, tmp_path / "x")
    np.savez(p, **d)
    write(tmp_path, "V001", "validation")
    with np.load(tmp_path / "tables/arrays/V001.npz") as h:
        a = {k: h[k] for k in h.files}
    np.savez(tmp_path / "tables/arrays/V001.npz", **dict(a, Z=np.array([8, 3, 8, 3])))      # an element no training frame has
    with pytest.raises(ValueError, match="in no training frame"):
        run(tmp_path, tmp_path / "x")
    q = tmp_path / "tables/detail/V001.json"
    m = json.loads(q.read_text())
    for name in ("split", "material"):
        del m["meta"][name]
        q.write_text(json.dumps(m))
        with pytest.raises(ValueError, match=f"no '{name}'"):
            run(tmp_path, tmp_path / "x")
    assert not (tmp_path / "x").exists()

    def broken(name, real=T.importlib.import_module):       # a dependency that is missing is not "no fast kernels"
        if name.endswith("hp_runtime"):
            raise ModuleNotFoundError("No module named 'numba'", name="numba")
        return real(name)
    monkeypatch.setattr(T.importlib, "import_module", broken)
    with pytest.raises(ModuleNotFoundError, match="numba"):
        T.api(PKG)


def test_sealed_frames_are_refused(data, toy, tmp_path):
    metas, layout, _, _ = toy
    assert metas["T004"]["split"] == "test"
    train, held = T.choose(data, {k: m for k, m in metas.items() if k[0] == "T"})
    assert (train, held) == (["T001", "T002"], ["T003"])    # never by default
    for ask in (dict(train=["T001", "T004"]), dict(holdout=["T004"])):
        with pytest.raises(PermissionError, match="sealed"):
            T.choose(data, metas, soc=False, **ask)
    for f in (lambda: T.read(data, "T004", metas["T004"], layout, CUT), lambda: T.orbitals(data, "T004", metas["T004"])):
        with pytest.raises(PermissionError, match="sealed"):   # before the (unreadable) arrays are touched
            f()
    with pytest.raises(PermissionError, match="sealed"):
        run(data, tmp_path / "x", "--train-ids", "T001", "T004")
    with pytest.raises(ValueError, match="with and without SOC"):
        T.choose(data, metas)


@pytest.mark.parametrize("kind", ["sampled", "full"])
def test_checkpoint_to_trunk(data, toy, kind, request):
    """The checkpoint as the lock's code reads it: species and shells from its manifest. The default network, and the one of before."""
    metas, layout, spec, _ = toy
    finished = request.getfixturevalue("finished" if kind == "sampled" else "finished_full")
    spec = spec if kind == "sampled" else T.network_spec(layout, CUT, SKIN, **BEFORE)
    pytest.importorskip("vesin_torch")
    h0t = pytest.importorskip("ictc_volth.charge_lock.h0_trunk")
    t = h0t.H0Trunk.from_h0_checkpoint(finished / "final.pt", dict(h0t.SPEC, package=PKG))
    from ictc_volth.charge_lock.short_training import h0_training_ids
    assert h0_training_ids(finished / "final.pt") == ["T001", "T002"]
    with pytest.raises(ValueError, match="spec model"):     # not silently another network than the file's
        h0t.H0Trunk.from_h0_checkpoint(finished / "final.pt", dict(h0t.SPEC, package=PKG, model=dict(species_list=[1, 6])))
    assert t.species == [1, 8] and (t.spec["norm"], t.spec["cutoff_A"], t.spec["skin_A"]) == (spec["norm"], CUT, SKIN)
    f = T.read(data, "T003", metas["T003"], layout, CUT)
    Z = torch.tensor(f.Z)
    feat = t.features(f.x, f.c, Z, "vesin_torch_cell_list")
    assert feat.shape == (4, t.dim) and torch.isfinite(feat).all()
    c, s = np.cos(.7), np.sin(.7)
    R = torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1.]], dtype=torch.float64)
    rel = lambda a, b: float((a - b).norm() / b.norm())  # noqa: E731
    again = h0t.H0Trunk(json.loads(json.dumps(t.config()["spec"])), t.state(), bases=t.bases)      # from a head's checkpoint
    assert again.species == t.species and torch.equal(again.features(f.x, f.c, Z, "vesin_torch_cell_list"), feat)
    assert rel(t.features(f.x @ R.T, f.c @ R.T, Z, "vesin_torch_cell_list"), feat) < 1e-4
    # the same carriers as in the training's forward pass: weights, graph out to cutoff + skin, edge direction
    net = T.build(A, spec, CPU, 11)
    net.load_state_dict(load(finished / "final.pt")["model"])
    smp, args, _ = T.sample(A, layout, f, spec)
    with torch.no_grad():
        own = net._backbone_features(smp, **args)
        node, blocks = t.carriers(f.x, f.c, Z, "vesin_torch_cell_list")
    assert rel(node, own["node_attr"]) < 1e-5
    assert all(rel(b, own["node_equiv_o3_reference"][l, p]) < 1e-4 for b, (l, p, _) in zip(blocks, t.layout))

