"""Checks of the filling mode's training (training.py --filling, dft_labels.filling_labels): CPU, float64, made-up films.

  1 labels with a known answer: a quadratic film (total energies, potentials of the two signs), a film of two flat bands
    (its level and the atoms' shares at two smearings); the levels' electronic temperatures; refusals; any number of charge states
  2 the gradient of the whole loss in the parameters against differences, for the kinds mpnn and h0gnn (cached z, dz/dx);
    h0gnn: cached against live predictions
  3 a stopped and resumed run is the unbroken one; no best.pt before the edges' average is whole
  4 two processes give the weights of one
  5 --start: at step 0 the quadratic lock's predictions and weights; --start without --filling; what the command line refuses

python -m pytest tests/test_charge_lock_filling_training.py
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from ictc_volth.charge_lock import boundary as bd
from ictc_volth.charge_lock import dft_labels as dd
from ictc_volth.charge_lock import training as tl
from ictc_volth.charge_lock.lock import load_lock
from test_charge_lock_filling import model
from test_charge_lock_md import toy

pytest.importorskip("vesin_torch", reason="the default neighbour list needs the optional pme dependency")
F64 = torch.float64
T0, LOW, Q = .01 * bd.RY, .025, np.array([-.15, 0., .15])
INPUT = """INPUT_PARAMETERS
nspin 1
smearing_method {method}
smearing_sigma {sigma}
efield_flag 1
dip_cor_flag 1
efield_dir 2
efield_pos_max 0.80
efield_pos_dec 0.05
gate_flag 1
zgate 0.80
block 1
block_down 0.76
block_up 0.84
block_height 0.1
"""
FILM = dict(Dp=10., Dm=6., ec=.4, ev=-.8)                  # electrons / eV, eV


def films_level(n, T, Dp, Dm, ec, ev):
    """The Fermi level and the electrons above and holes below, of n electrons in two flat bands."""
    up, dn = (lambda E: Dp * T * np.logaddexp(0, (E - ec) / T)), (lambda E: Dm * T * np.logaddexp(0, (ev - E) / T))
    lo, hi = -5., 5.
    for _ in range(100):
        E = .5 * (lo + hi)
        lo, hi = (E, hi) if up(E) - dn(E) < n else (lo, E)
    return E, up(E), dn(E)


def film_files(root, sid, Z, seed):
    """That film's levels on k points of unequal weight, evenly spread over the two bands, and their weights on the atoms."""
    g = np.random.default_rng(seed)
    w = g.uniform(.5, 1.5, 300)
    w /= w.sum()
    o = np.cumsum(w) - .5 * w                                  # midpoints of cells as wide as the weights
    hp, hm = 2 / FILM["Dp"], 2 / FILM["Dm"]                    # (two electrons per level)
    up, dn = FILM["ec"] + hp * (o[:, None] + np.arange(30)), FILM["ev"] - hm * (o[:, None] + np.arange(18))
    for d in ("bands", "atoms"):
        (root / d).mkdir(exist_ok=True)
    np.savez(root / "bands" / f"{sid}_k6.npz", band=np.concatenate([dn[:, ::-1], up], 1), weight=w)
    share = g.uniform(.2, 1., (2, len(Z)))
    share /= share.sum(1, keepdims=True)
    e = np.concatenate([up.ravel(), dn.ravel()]) - films_level(0., T0, **FILM)[0]
    np.savez(root / "atoms" / f"{sid}_a6.npz", e=e, w=2 * np.concatenate([np.repeat(w, 30), np.repeat(w, 18)]), Z=Z, T0=T0,
             mulliken=np.concatenate([np.tile(share[0], (up.size, 1)), np.tile(share[1], (dn.size, 1))]))
    return share


def write_frame(root, sid, seed, split="train", n=8, files=True, method="fd", sigma=.01, Q=Q):
    """A film whose energy, forces and potentials are quadratic in the extra electrons; returns their coefficients."""
    x, cell, Z, _ = toy(seed, n=n, a=8.)
    x, c, Z = x.double().numpy(), cell.double().numpy(), Z.numpy()
    g = np.random.default_rng(seed)
    z = np.arange(60) / 60
    waves = lambda a: sum(a * g.normal() / k * np.cos(2 * np.pi * (k * z + g.random())) for k in range(1, 4))  # noqa: E731
    k = np.array([[a, b, l] for a in (-1, 0, 1) for b in (-1, 0, 1) for l in range(-2, 3) if a or b or l])
    A = dict(plane=[waves(a) for a in (.3, 1., .5)], F=[a * g.normal(size=(n, 3)) for a in (.1, .3, .5)],
             cube=[a * (g.normal(size=len(k)) + 1j * g.normal(size=len(k))) for a in (.1, .02, .05)],
             E=[-100., -4.6 + .1 * g.normal(), 9.])
    at = lambda v, q: v[0] + q * v[1] + q * q * v[2]  # noqa: E731
    mu = A["E"][1] + A["E"][2] * Q
    for d in ("tables/detail", "tables/arrays", f"in/{sid}"):
        (root / d).mkdir(parents=True, exist_ok=True)
    (root / f"in/{sid}/INPUT").write_text(INPUT.format(method=method, sigma=sigma))
    plane = np.stack([at(A["plane"], q) for q in Q])
    b = bd.from_abacus(root / f"in/{sid}/INPUT", c[2, 2])
    np.savez(root / f"tables/arrays/{sid}.npz", x=x, c=c, Z=Z, q=Q, mu=mu, E=A["E"][0] + A["E"][1] * Q + .5 * A["E"][2] * Q ** 2,
             F=np.stack([at(A["F"], q) for q in Q]), plane=plane, cube=np.stack([at(A["cube"], q) for q in Q]), k=k,
             fermi=mu + [bd.gate_reference(p, c[2, 2], b) for p in plane], nelec=36. + Q)
    meta = dict(natoms=n, soc=False, material="toy", split=split, family="toy")
    detail = dict(id=sid, meta=meta, points=[dict(state="z", point=f"in/{sid}")])
    (root / f"tables/detail/{sid}.json").write_text(json.dumps(detail))
    if files:
        A["share"] = film_files(root, sid, Z, seed)
    return A


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    """Three training frames, one of them without the bands' files, and one validation frame."""
    r = tmp_path_factory.mktemp("films")
    for i in range(4):
        write_frame(r, f"T{i}", 10 + i, "validation" if i == 3 else "train", files=i != 1)
    return r


def run(root, out, *opt, procs=1, warm=False):
    """The training's command line; its last checkpoint and log."""
    argv = ["--root", root, "--out", out, "--dtype", "float64", "--cg-tol", "1e-10", "--F", "8", "--layers", "1", "--rc", "5",
            "--batch", "2", "--eval-every", "1", *([] if warm else ["--no-warm-start"]), *opt]
    argv = [str(v) for v in argv]
    if procs > 1:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
        subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={procs}", "-m",
                        tl.__name__, *argv], check=True, env=env, timeout=90)
    else:
        old, sys.argv, dtype, threads = sys.argv, ["training", *argv], torch.get_default_dtype(), torch.get_num_threads()
        torch.set_num_threads(1)                               # (several: MKL's rounding differs from run to run)
        try:
            tl.main()
        finally:
            sys.argv = old
            torch.set_default_dtype(dtype)
            torch.set_num_threads(threads)
    log = [json.loads(v) for v in (Path(out) / "log.jsonl").read_text().splitlines()]
    return torch.load(Path(out) / "last.pt", map_location="cpu", weights_only=False), log


def fill(root, *opt):
    return ("--filling", "--bands", root / "bands", "--atoms", root / "atoms", "--fill-reach", "6", *opt)


def test_labels(root, tmp_path):
    A = write_frame(tmp_path, "K0", 3)
    s = dd.load_sample(tmp_path, "K0")
    d = dd.filling_labels(tmp_path, s, tmp_path / "bands", tmp_path / "atoms", LOW)
    assert np.abs(d["mean"] - (A["E"][1] + .5 * A["E"][2] * Q[[0, 2]])).max() < 1e-11
    for k in ("plane", "cube"):                                # v0 + q v1 + q^2 v2: the two responses differ by 0.3 v2
        assert np.abs(d[f"{k}_d"] - .15 * A[k][2]).max() < 1e-12
    E0, up0, dn0 = films_level(0., T0, **FILM)
    n = [-.15, -.1, -.05, .05, .1, .15]
    assert np.allclose(d["low_n"], n, atol=1e-15) and d["where_T"] == [T0, LOW]
    err = np.abs(d["low"] - [films_level(v, LOW, **FILM)[0] - E0 for v in n]).max()
    print(f"level of the two-band film at {LOW} eV: {err:.1e} eV")
    assert err < 1e-5
    for T, got in zip((T0, LOW), d["where"]):
        for v, row in zip(Q[[0, 2]], got):
            _, up, dn = films_level(v, T, **FILM)
            want = ((up - up0) * A["share"][0] - (dn - dn0) * A["share"][1]) / v
            print(f"shares at {T:.3f} eV, {v:+.2f} e: {np.abs(row - want).max():.1e}, sum {row.sum():.12f}")
            assert np.abs(row - want).max() < 1e-4 and abs(row.sum() - 1) < 1e-10
    w = np.load(tmp_path / "bands/K0_k6.npz")["weight"]
    assert abs(d["gap"] - (FILM["ec"] - FILM["ev"] + .5 * w[0] * (2 / FILM["Dp"] + 2 / FILM["Dm"]))) < 1e-12
    only = dd.filling_labels(root, dd.load_sample(root, "T1"), root / "bands", root / "atoms", LOW)
    assert set(only) == {"mean", "plane_d", "cube_d"}                                   # (its files are not there)
    # what is refused: another smearing, one level at two temperatures or without a frame, levels out of reach, another film
    fake = lambda level, **v: dict(id="X", level=level, numerics=v)  # noqa: E731
    assert dd.level_smearings([s | dict(level=1), fake(0, smearing_method="fd")], "ab") == [.015 * bd.RY, T0]
    for bad in ([fake(0)], [fake(0, smearing_method="mp", smearing_sigma="0.01")],
                [fake(0, smearing_method="fd", smearing_sigma="0")], [fake(0, smearing_method="fd", smearing_sigma_temp="300")],
                [fake(0, smearing_method="fd", smearing_sigma=v) for v in ("0.01", "0.002")], []):
        with pytest.raises(ValueError) as e:
            dd.level_smearings(bad, "a")
        print(e.value)
    with pytest.raises(ValueError, match="do not reach"):
        dd.filled([-.5, .5], [1., 1.], [3.], LOW, T0)
    arrays = tmp_path / "tables/arrays/K0.npz"
    a = dict(np.load(arrays))
    np.savez(arrays, **dict(a, nelec=a["nelec"][[0, 2, 1]]))
    with pytest.raises(ValueError, match="K0: electron numbers"):
        dd.filling_labels(tmp_path, s, tmp_path / "bands", None, LOW)
    np.savez(arrays, **a)
    good, labels = dict(np.load(tmp_path / "atoms/K0_a6.npz")), lambda: dd.filling_labels(tmp_path, s, None, tmp_path / "atoms", LOW)
    old = {k: v for k, v in good.items() if k != "T0"}                                 # (files without it are taken as they are)
    np.savez(tmp_path / "atoms/K0_a6.npz", **good)
    right = labels()["where"]
    np.savez(tmp_path / "atoms/K0_a6.npz", **old)
    assert np.array_equal(labels()["where"], right)
    for change, text in (({**good, "Z": s["Z"][::-1]}, "other atoms"), ({**good, "T0": 2 * T0}, "smearing is"),
                         ({**good, "T0": np.nan}, "smearing is"), ({k: v for k, v in good.items() if k != "w"}, "w is not a file")):
        np.savez(tmp_path / "atoms/K0_a6.npz", **change)
        with pytest.raises(ValueError, match=f"K0_a6.npz.*{text}"):
            labels()


MANY = np.array([-.4, -.1, 0., .02, .15, .3, .7])              # uneven, two below and four above


def test_charge_states(tmp_path):
    """Any number of charge states: which go together, the labels of a quadratic film, what is refused."""
    assert dd.sides([-.15, 0., .15]) == ([0], [2]) and dd.neutral([-.15, 0., .15]) == 1
    assert dd.sides(MANY) == ([1, 0, 0, 0], [3, 4, 5, 6]) and dd.sides(-MANY[::-1]) == ([3, 2, 1, 0], [5, 6, 6, 6])
    A = write_frame(tmp_path, "M0", 3, Q=MANY)
    s = dd.load_sample(tmp_path, "M0")
    s["level"] = 0
    d = dd.filling_labels(tmp_path, s, tmp_path / "bands", tmp_path / "atoms", LOW)
    T = tl.tensors(s, torch.device("cpu"))
    T.update(tl.filling_tensors(s, d, torch.device("cpu")))
    a, b = np.array([-.1, -.4, -.4, -.4]), np.array([.02, .15, .3, .7])
    flat = (s["k"][:, :2] != 0).any(1)
    for got, half, (_, v1, v2) in ((T["plane1"], T["plane_d"], A["plane"]), (T["cube1"], T["cube_d"], [v[flat] for v in A["cube"]])):
        assert np.abs(got.numpy() - (v1 + (a + b)[:, None] * v2)).max() < 1e-11
        assert np.abs(half.numpy() - .5 * (b - a)[:, None] * v2).max() < 1e-11
    q = MANY[MANY != 0]
    assert np.abs(T["mean"].numpy() - (A["E"][1] + .5 * A["E"][2] * q)).max() < 1e-11
    assert np.abs(T["dF"].numpy() - (q[:, None, None] * A["F"][1] + q[:, None, None] ** 2 * A["F"][2])).max() < 1e-12
    assert np.allclose(d["low_n"], [-.4, -.8 / 3, -.4 / 3, .7 / 3, 1.4 / 3, .7]) and d["where"].shape == (2, 6, 8)
    assert T["zero"] == 2 and T["charged"] == [0, 1, 3, 4, 5, 6]
    f = tmp_path / "tables/arrays/M0.npz"
    good = dict(np.load(f))
    for change, text in ((dict(q=np.array([-np.inf, *MANY[1:]])), "finite"), (dict(q=MANY[:, None]), "finite"),
                         (dict(q=MANY + np.where(MANY == 0, 1j, 0)), "real"), (dict(plane=np.float64(0.)), "M0: plane has the"),
                         (dict(plane=good["plane"][:, :0]), "M0: plane has the"), (dict(k=np.float64(0.)), "M0: k has the"),
                         (dict(E=good["E"][:, None]), "M0: E has the"),
                         (dict(plane=good["plane"][:1]), "M0: plane has the"), (dict(q=MANY[::-1]), "rising"), (dict(q=np.abs(MANY)), "rising"), (dict(q=MANY + .001), "one of them zero"),
                         (dict(q=np.array([0., .1, .2, .3, .4, .5, .6])), "one below"), (dict(E=good["E"][:3]), "M0: E has the")):
        np.savez(f, **dict(good, **change))
        with pytest.raises(ValueError, match=text):
            dd.load_sample(tmp_path, "M0")
    np.savez(f, **dict(good, nelec=good["nelec"][:, None]))
    with pytest.raises(ValueError, match="M0: electron numbers"):
        dd.filling_labels(tmp_path, s, tmp_path / "bands", None, LOW)
    with pytest.raises(ValueError, match="M0: k has no reciprocal vector"):
        tl.tensors(dict(s, k=s["k"] * [0, 0, 1]), torch.device("cpu"))


@pytest.mark.parametrize("Q7", (MANY, -MANY[::-1]))
def test_many_states_are_their_triples(tmp_path, Q7):
    """Every prediction, label and loss of a film in seven charge states against those of the film in three of them, for both
    modes of the lock: the three states of each pair, and the mean of the losses over the pairs or the states."""
    write_frame(tmp_path / "all", "T0", 10, Q=Q7)
    T, (below, above) = frame(tmp_path / "all"), dd.sides(Q7)
    q, three = Q7[Q7 != 0], []
    for a, b in zip(below, above):                             # (here: the structure's random numbers follow the default dtype)
        write_frame(tmp_path / f"{a}{b}", "T0", 10, Q=Q7[[a, dd.neutral(Q7), b]])
        three.append(frame(tmp_path / f"{a}{b}"))
        assert torch.equal(three[-1]["x"], T["x"])
    old = torch.get_default_dtype()
    torch.set_default_dtype(F64)
    try:
        for filling in (True, False):
            m = model(dict(smear=T0, reach=6., bonds=False), gap=1.) if filling else model(None)
            predict, errors = (tl.predict_filling, tl.errors_filling) if filling else (tl.predict, tl.errors)
            run_ = lambda t: (lambda P: (P, errors(P, t)))(predict(m, t, False, 1., tol=1e-12))  # noqa: E731
            P, e = run_(T)
            sums = dict.fromkeys(("plane", "cube", "plane_d", "cube_d") if filling else ("plane", "cube"), 0.)
            one = {}
            for i, (a, b) in enumerate(zip(below, above)):
                t = three[i]
                p, d = run_(t)
                for k in sums:
                    sums[k] += float(d[k]) / len(below)
                    row = P[k][i if len(P[k]) > 1 else 0]
                    assert p[k].shape == row[None].shape, (filling, k)
                    assert float((p[k][0] - row).abs().max()) < 1e-7 * float(row.abs().max()), (filling, k, i)
                for k in ("plane1", "cube1", "plane_d", "cube_d"):
                    assert float((t[k][0] - T[k][i]).abs().max()) < 1e-11, k
                close = lambda x, y, k: float((x - y).abs().max()) < 1e-6 * float(P[k].abs().max())  # noqa: E731
                assert close(p["vac"], P["vac"], "vac") and close(p["mu"][1], P["mu"][T["zero"]], "mu"), (filling, i)
                if filling and i == len(below) - 1:            # (the outermost states)
                    assert close(p["low"], P["low"], "low") and float((t["low"] - T["low"]).abs().max()) < 1e-12
                for side, s in enumerate((a, b)):
                    j = T["charged"].index(s)
                    assert close(p["mu"][2 * side], P["mu"][s], "mu")
                    if filling:
                        assert close(p["mean"][side], P["mean"][j], "mean") and close(p["where"][:, side], P["where"][:, j], "where")
                    one[j] = dict(mu=float(p["mu"][2 * side] - t["mu"][2 * side]) ** 2, dF=float((p["dF"] - t["dF"])[side].square().mean()))
                    assert float((p["dF"][side] - P["dF"][j]).abs().max()) < 1e-6 * float(P["dF"].abs().max())
                    if filling:
                        one[j]["mean"] = float(p["mean"][side] - t["mean"][side]) ** 2
                        one[j]["where"] = [[float(v.square().sum()) for v in ((p["where"] - t["where"])[n, side], t["where"][n, side])] for n in (0, 1)]
            assert sorted(one) == list(range(len(q)))
            assert float(e["vac"]) == pytest.approx(float(d["vac"]), rel=1e-6)
            assert not filling or float(e["low"]) == pytest.approx(float(d["low"]), rel=1e-6)       # (d: of the outermost states)
            for k, v in sums.items():
                assert float(e[k]) == pytest.approx(v, rel=1e-6), (filling, k)
            zero = float(P["mu"][T["zero"]] - T["mu"][T["zero"]]) ** 2
            assert float(e["mu"]) == pytest.approx((zero + sum(v["mu"] for v in one.values())) / len(Q7), rel=1e-6)
            for k in ("dF", "mean") if filling else ("dF",):
                assert float(e[k]) == pytest.approx(np.mean([v[k] for v in one.values()]), rel=1e-6), (filling, k)
            if filling:                                        # (of the electrons: each state times its charge)
                w = [(v / (Q7[0] if v < 0 else Q7[-1])) ** 2 for v in q]
                up, dn = (np.array([[one[j]["where"][n][c] * w[j] for j in range(len(q))] for n in (0, 1)]).sum(1) for c in (0, 1))
                assert float(e["where"]) == pytest.approx(np.mean(up / dn), rel=1e-6)
            print(f"filling {filling}: {({k: round(float(v), 6) for k, v in e.items()})}")
    finally:
        torch.set_default_dtype(old)


@pytest.mark.parametrize("filling", (True, False))
def test_training_with_many_states(tmp_path, filling):
    """Frames with 3, 7 and 5 charge states in one training, unbroken and resumed; what a resumed run refuses."""
    for i, q in enumerate((Q, MANY, np.array([-.3, -.1, 0., .1, .3]), MANY)):
        write_frame(tmp_path, f"T{i}", 10 + i, "validation" if i == 3 else "train", Q=q)
    opt = (*(fill(tmp_path, "--fill-ramp", "1") if filling else ()), "--epochs", "3", "--lr", "1e-3")
    whole, log = run(tmp_path, tmp_path / "out", *opt)
    v = [r["validation"]["toy/default"] for r in log if r.get("validation")]
    print([round(r["loss"], 4) for r in v])
    assert len(v) == 3 and all(math.isfinite(x) for r in v for x in r.values()) and v[-1]["loss"] < v[0]["loss"]
    run(tmp_path, tmp_path / "b", *opt, "--stop-after", "2")
    last = tmp_path / "b/last.pt"
    parts, log2 = run(tmp_path, tmp_path / "b", *opt, "--resume", last)
    same(whole["model"], parts["model"], NOISE)
    assert alike(log, log2) and parts["charges"]["T1"] == MANY.tolist()
    ck = torch.load(last, weights_only=False)                  # a checkpoint of before had three states in every frame
    del ck["charges"]
    torch.save(ck, tmp_path / "b/before.pt")
    write_frame(tmp_path, "T1", 11, Q=MANY * 1.1)              # the same frame, other charges
    for ckpt in (last, tmp_path / "b/before.pt"):
        with pytest.raises(SystemExit, match="charge states differ"):
            run(tmp_path, tmp_path / "b", *opt, "--resume", ckpt)


def frame(root, sid="T0", level=1):
    s = dd.load_sample(root, sid)
    s["level"] = level
    T = tl.tensors(s, torch.device("cpu"))
    T.update(tl.filling_tensors(s, dd.filling_labels(root, s, root / "bands", root / "atoms", LOW), torch.device("cpu")))
    return T


def h0gnn_model(T):
    from ictc_volth.charge_lock.lock import ChargeLock
    from ictc_volth.charge_lock.short_training import h0_jacobian, h0gnn_config, h0gnn_map
    from test_charge_lock_h0 import trunk_random
    trunk, nb = trunk_random(), "vesin_torch_cell_list"
    bm = h0gnn_map(trunk, nb, [T], 16, 4, 3, "no")
    torch.manual_seed(4)
    m = ChargeLock(F=16, nb=6, rc=5., layers=2, levels=2, h0=dict(trunk.config(), **h0gnn_config(bm, 3)), channels=4,
                   filling=dict(smear=T0, reach=6.)).double()
    m.attach_trunk(trunk)
    m.set_feature_map(bm["mean"], bm["scale"], bm["proj"], bm["cproj"])
    with torch.no_grad():
        for k, p in m.named_parameters():
            p.add_(.1 * torch.randn_like(p) * (p.abs().mean() + .1))
        m.gap[2].bias.fill_(1.), m.asym[2].bias.fill_(.3)
    z, J, rel, _ = h0_jacobian(m, T, 8)
    assert rel < 1e-5
    return m, dict(T, h0z=z.double(), h0J=J.double())         # (float32 as in a training: too noisy for differences)


@pytest.mark.parametrize("kind", ("mpnn", "no bonds", "h0gnn", "many states"))
def test_gradients(root, kind, tmp_path):
    if kind == "many states":
        write_frame(tmp_path, "T0", 10, Q=MANY)
    T = frame(tmp_path if kind == "many states" else root)
    old = torch.get_default_dtype()
    torch.set_default_dtype(F64)
    try:
        if kind != "h0gnn":
            m = model(dict(smear=T0, reach=6., bonds=kind == "mpnn"), gap=1.).requires_grad_(True)
        else:
            m, T = h0gnn_model(T)
            a, b = (tl.predict_filling(m, t, False, 1., tol=1e-11) for t in (T, {k: v for k, v in T.items() if k[:2] != "h0"}))
            for k, lim in (("mu", 1e-5), ("dF", 1e-4), ("mean", 1e-5), ("plane_d", 1e-4), ("low", 1e-5), ("where", 1e-4)):
                err = float((a[k] - b[k]).abs().max() / b[k].abs().max())
                print(f"cached against live {k}: {err:.1e}")
                assert err < lim, k
        with torch.no_grad():
            m.mix.fill_(.7)

        def terms(train=False):
            P = tl.predict_filling(m, T, train, 1., tol=1e-12)
            return P, tl.errors_filling(P, T)
        w = {k: 1 / float(v) for k, v in terms()[1].items()}              # every term counts the same
        assert set(w) == {*tl.WEIGHTS, *tl.FILL_TERMS}
        P, e = terms(True)
        m.zero_grad()
        tl.backward_filling(P, tl.loss_of(e, w), list(m.parameters()), 1e-12)
        g = torch.Generator().manual_seed(5)
        named = dict(m.named_parameters())
        parts = {k: [p for n, p in named.items() if n.split(".")[0] == k] for k in ("gap", "asym", "edges")}
        parts["network"] = [p for n, p in named.items() if n.split(".")[0] not in parts]
        for name, ps in parts.items():
            v = [torch.randn(p.shape, generator=g) * p.detach().abs().mean().clamp_min(.05) for p in ps]
            an, val = sum(float((a * p.grad).sum()) for a, p in zip(v, ps) if p.grad is not None), []
            for h in (1, -1, 2, -2):
                with torch.no_grad():
                    for a, p in zip(v, ps):
                        p.add_(1e-4 * h * a)
                val.append(float(tl.loss_of(terms()[1], w)))
                with torch.no_grad():
                    for a, p in zip(v, ps):
                        p.sub_(1e-4 * h * a)
            fd = (8 * (val[0] - val[1]) - (val[2] - val[3])) / 12e-4
            print(f"{kind} loss gradient along {name}: {an:.8e}, differences {fd:.8e}, relative {abs(an / fd - 1):.1e}")
            assert abs(an - fd) < 1e-5 * max(abs(fd), 1e-3), name
    finally:
        torch.set_default_dtype(old)


def same(a, b, tol=0.):
    """Largest difference of two state dicts, relative to each entry's largest value."""
    assert a.keys() == b.keys()
    d = max(float((a[k].double() - b[k].double()).abs().max() / b[k].double().abs().max().clamp_min(1e-300)) for k in a)
    assert d <= tol, d
    return d


# Two runs that do the same are equal to the bit on the CPU. On the GPU the sums have no fixed order:
# rounding differences are allowed.
NOISE = 1e-8 if torch.cuda.is_available() else 0.


def alike(a, b, rel=1e-5):
    """The logs of two runs that do the same (NOISE)."""
    if isinstance(a, dict):
        noise = {"seconds"} | ({"residual_max", "level_max_eV"} if NOISE else set())          # (of the size of the rounding)
        return a.keys() == b.keys() and all(alike(a[k], b[k], .02 if k == "cg_iterations_per_frame" else 1e-5) for k in a if k not in noise)
    if isinstance(a, list):
        return len(a) == len(b) and all(map(alike, a, b))
    return a == b or bool(NOISE) and isinstance(a, float) and abs(a - b) <= rel * max(abs(a), 1e-3)


def test_resume(root, tmp_path):
    opt = fill(root, "--epochs", "4", "--fill-ramp", "5")                              # (two updates per epoch)
    whole, log = run(root, tmp_path / "a", *opt)
    first, _ = run(root, tmp_path / "b", *opt, "--stop-after", "2")
    assert not (tmp_path / "b/best.pt").exists() and first["best"] == math.inf and float(first["model"]["mix"]) < 1
    parts, log2 = run(root, tmp_path / "b", *opt, "--resume", tmp_path / "b/last.pt")
    same(whole["model"], parts["model"], NOISE)
    assert alike(log, log2) and alike(whole["best"], parts["best"]) and whole["best"] < math.inf
    assert [round(r["edge_average"], 3) for r in log] == [.104, .648, 1., 1.]          # smooth step at updates 1, 3, 5, 7 of 5
    assert ["best" in r for r in log] == [True, True, False, False]
    best = torch.load(tmp_path / "a/best.pt", weights_only=False)
    assert best["epoch"] >= 3 and best["best"] == min(r["validation"]["all"]["loss"] for r in log[2:])
    m, ck = load_lock(tmp_path / "a/best.pt")
    assert m.filling == dict(smear=[T0], reach=6., bonds=False) and ck["labelled"] == dict(low=["T0", "T2", "T3"], where=["T0", "T2", "T3"])
    v = log[-1]["validation"]["toy/default"]
    assert {f"{k}_rmse_meV" for k in ("mean", "plane_d", "cube_d", "low", "mu")} | {"where_rel", "m_mae_meV"} <= set(v)
    print([(r["train_eval"]["all"]["loss"], r["train_filling"]) for r in log])
    for o in (("--fill-ramp", "6"), ("--lr-bands", "1e-3")):
        with pytest.raises(SystemExit, match="arguments"):
            run(root, tmp_path / "b", *opt, *o, "--resume", tmp_path / "b/last.pt")
    for o in ((), ("--filling", "--fill-reach", "6", "--fill-ramp", "5")):             # without the mode; without the labels
        with pytest.raises(SystemExit, match="--resume: a lock that fills bands"):
            run(root, tmp_path / "b", "--epochs", "4", *o, "--resume", tmp_path / "b/last.pt")


def test_from_scratch(root, tmp_path):
    """The bands' gap starts at the median band gap of the training frames; no bond term. A run of before is continued as it was."""
    gaps = [dd.filling_labels(root, dd.load_sample(root, f"T{i}"), root / "bands")["gap"] for i in (0, 2)]     # (T1: no file)
    still = ("--epochs", "1", "--lr", "1e-30", "--lr-min", "0", "--lr-bands", "1e-30")
    a, _ = run(root, tmp_path / "a", *still, *fill(root))
    assert a["args"]["gap_start"] == np.median(gaps) and a["args"]["bond_term"] == "no"
    assert float(a["model"]["gap.2.bias"]) == np.median(gaps) and float(a["model"]["gap.2.weight"].abs().max()) < 1e-20
    assert a["config"]["filling"] == dict(smear=[T0], reach=6., bonds=False) and not any(k.startswith("bond") for k in a["model"])
    b, _ = run(root, tmp_path / "b", *still, "--filling")                               # no bands: from a metal
    assert b["args"]["gap_start"] == 0. and abs(float(b["model"]["gap.2.bias"])) < 1e-20 and not b["config"]["filling"]["bonds"]
    c, _ = run(root, tmp_path / "c", *still, *fill(root, "--gap-start", ".3", "--bond-term", "yes"))
    assert float(c["model"]["gap.2.bias"]) == .3 and c["config"]["filling"] == dict(smear=[T0], reach=6.)
    for k in set(a["model"]) - {"gap.2.bias"}:                                          # the same initial network but for these
        assert float((c["model"][k].double() - a["model"][k].double()).abs().max()) < 1e-20, k
    # resumed without naming either: the run's own; a checkpoint from before the two options: gap 0 and the bond term
    opt = fill(root, "--epochs", "2")
    for name, o in (("new", ()), ("old", ("--gap-start", "0", "--bond-term", "yes"))):
        whole, log = run(root, tmp_path / f"{name}1", *opt, *o)
        run(root, tmp_path / name, *opt, *o, "--stop-after", "1")
        last = tmp_path / name / "last.pt"
        if name == "old":                                      # (nor the frames' charges, then always three)
            ck = torch.load(last, weights_only=False)
            del ck["args"]["gap_start"], ck["args"]["bond_term"], ck["charges"]
            torch.save(ck, last)
        for bad in (("--gap-start", ".2"), ("--bond-term", "yes" if name == "new" else "no")):
            with pytest.raises(SystemExit, match="arguments"):
                run(root, tmp_path / name, *opt, *bad, "--resume", last)
        parts, log2 = run(root, tmp_path / name, *opt, "--resume", last)
        same(whole["model"], parts["model"], NOISE)
        assert alike(log, log2) and parts["args"]["bond_term"] == ("no" if name == "new" else "yes")


def test_warm_start(root, tmp_path):
    """The default: every frame's solve starts from its last states, over the ramp; the same training as from nothing."""
    opt = fill(root, "--epochs", "3", "--fill-ramp", "4")
    (a, la), (b, lb) = (run(root, tmp_path / str(w), *opt, warm=w) for w in (False, True))
    print(f"warm starts against none: weights {same(a['model'], b['model'], 1e-7):.1e}")
    work = [sum(r["cg_iterations_per_frame"] for r in log) for log in (la, lb)]
    print("operator applications per frame", work)
    assert work[1] < .9 * work[0]
    for r in la + lb:                                                    # what was accepted is in the log
        assert 0 < r["train_filling"]["residual_max"] <= 1e-10 and 0 <= r["train_filling"]["level_max_eV"] <= 1e-9


def test_processes(root, tmp_path):
    opt = fill(root, "--epochs", "2", "--fill-ramp", "2")
    one, log = run(root, tmp_path / "a", *opt)
    two, log2 = run(root, tmp_path / "b", *opt, procs=2)
    print(f"two processes against one: weights {same(two['model'], one['model'], 1e-8):.1e}")
    a, b = (r[-1]["validation"]["toy/default"] for r in (log, log2))
    assert all(abs(a[k] - b[k]) <= 1e-6 * abs(a[k]) for k in a)


def test_start(root, tmp_path):
    q, _ = run(root, tmp_path / "q", "--epochs", "1")
    assert not {"filling", "start", *tl.FILL_OPTIONS} & set(q["args"]) and "filling" not in q["config"] and "labelled" not in q
    still = ("--epochs", "1", "--batch", "3", "--lr", "1e-30", "--lr-min", "0", "--start", tmp_path / "q/last.pt")
    a, la = run(root, tmp_path / "a", *still)
    b, lb = run(root, tmp_path / "b", *still, *fill(root, "--lr-bands", "1e-30"))
    same(a["model"], q["model"])
    same({k: b["model"][k] for k in q["model"]}, q["model"])
    assert float(b["model"]["mix"]) == 0. and "filling" not in a["config"] and a["args"]["start"] == str(tmp_path / "q/last.pt")
    for split in ("validation", "train_eval"):
        r, s = (v[-1][split]["toy/default"] for v in (la, lb))
        worst = max(abs(r[k] - s[k]) / abs(r[k]) for k in r if k != "loss")
        print(f"--filling at step 0 against the quadratic lock, {split}: {worst:.1e} relative in {sorted(set(r) - {'loss'})}")
        assert worst < 1e-6
    # two runs from the same start and seed are one run; another seed: other heads
    c, _ = run(root, tmp_path / "c", *still, *fill(root, "--lr-bands", "1e-30"))
    same(b["model"], c["model"], NOISE)
    d, _ = run(root, tmp_path / "d", *still, *fill(root, "--lr-bands", "1e-30", "--seed", "5"))
    assert not torch.equal(d["model"]["gap.0.weight"], c["model"]["gap.0.weight"])
    # a quadratic run from a start, stopped and resumed (without naming the start again), is the unbroken one
    far = ("--epochs", "2", "--start", tmp_path / "q/last.pt")
    e, le = run(root, tmp_path / "e", *far)
    run(root, tmp_path / "f", *far, "--stop-after", "1")
    f, lf = run(root, tmp_path / "f", *far[:2], "--resume", tmp_path / "f/last.pt")
    same(e["model"], f["model"], NOISE)
    assert alike(le, lf) and f["args"]["start"] == e["args"]["start"]
    assert not torch.equal(e["model"]["chi_bias"], q["model"]["chi_bias"])
    with pytest.raises(SystemExit, match="the run began from"):
        run(root, tmp_path / "f", *far[:2], "--start", tmp_path / "e/last.pt", "--resume", tmp_path / "f/last.pt")
    # what is refused
    names = dict(q, config=dict(q["config"], level_names=["pbe+soc"]))
    torch.save(names, tmp_path / "other.pt")
    torch.save(dict(q, model={k: v for k, v in q["model"].items() if k != "chi_bias"}), tmp_path / "part.pt")
    for i, (o, text) in enumerate((
            (("--bands", root / "bands"), "--bands needs --filling"), (("--fill-ramp", "3"), "--fill-ramp needs --filling"),
            (("--loss-weights", "mean=1"), "with --filling"), (("--filling", "--loss-weights", "low=1"), "needs --bands"),
            (("--filling", "--lr-bands", "0"), "positive"), (("--gap-start", "1"), "--gap-start needs --filling"),
            (("--bond-term", "no"), "--bond-term needs --filling"), (("--filling", "--gap-start", "-1"), "must be >= 0"),
            (("--filling", "--gap-start", "1", "--start", tmp_path / "q/last.pt"), "with its bond term"),
            (("--filling", "--bond-term", "no", "--start", tmp_path / "q/last.pt"), "with its bond term"),
            (("--filling", "--start", tmp_path / "b/last.pt"), "quadratic lock is needed"),
            (("--filling", "--bands", tmp_path), "no file of a training frame"),
            (("--filling", "--atoms", tmp_path / "none"), "no file of a training frame"),
            (("--start", tmp_path / "other.pt"), "none of the model's"),
            (("--filling", "--start", tmp_path / "part.pt"), "chi_bias"))):
        with pytest.raises((SystemExit, ValueError), match=text):
            run(root, tmp_path / f"r{i}", *o)
    write_frame(tmp_path / "gauss", "G0", 1, files=False, method="gauss")
    write_frame(tmp_path / "gauss", "G1", 2, "validation", files=False, method="gauss")
    with pytest.raises(ValueError, match="Fermi-Dirac"):
        run(tmp_path / "gauss", tmp_path / "g", "--filling")


def test_weights():
    w = tl.parse_weights("", True)
    assert w == dict(tl.WEIGHTS, dF=300., mean=1., plane_d=1., cube_d=625., low=.1, where=1e-3)
    w = tl.parse_weights("plane=2,cube=100,cube_d=7,dF=100", True)
    assert (w["plane"], w["plane_d"], w["cube"], w["cube_d"], w["dF"]) == (2., 2., 100., 7., 100.)
    with pytest.raises(SystemExit):
        tl.parse_weights("where=1")
    assert [tl.ramp(s, 200) for s in (0, 100, 200, 900)] == [0., .5, 1., 1.] and tl.ramp(0, 0) == 1.


def test_neutral_level_in_a_gap():
    """The neutral level of symmetric bands is their middle, however few electrons the smearing lifts; a metal's as before."""
    for T in (.3, .1, .01, .004, .0005):                       # (half the gap up to 2000 T)
        e, w = dd.neutral_levels([[-4., -1., 1., 4.]] * 2, [.25, .75], 4., 2, T)
        assert torch.allclose(e, torch.tensor([-4., -1., 1., 4.] * 2, dtype=torch.float64), atol=1e-12) and float(w.sum()) == 8.
    band = np.sort(np.random.default_rng(0).uniform(-3, 3, (5, 40)), 1)
    for nelec in (39.4, 40., 41.7):
        e, w = dd.neutral_levels(band, np.full(5, .2), nelec, 2, .05)
        assert abs(float((w * torch.sigmoid(-e / .05)).sum()) - nelec) < 1e-10


def test_band_gap():
    g = np.random.default_rng(1)
    band = np.concatenate([g.uniform(-3, -1, (7, 4)), g.uniform(.5, 2, (7, 5))], 1)
    want = band[:, 4:].min() - band[:, :4].max()
    assert dd.band_gap(g.permuted(band, axis=1), 8., 2) == want and dd.band_gap(band, 4., 1) == want
    assert dd.band_gap(band, 7., 2) == dd.band_gap(band, 8.000001, 2) == dd.band_gap(band, 18., 2) == 0.     # no whole bands; none empty
    assert dd.band_gap(band + 3 * g.normal(size=(7, 1)) * np.arange(1, 8)[:, None], 8., 2) == 0.         # bands that overlap
