"""Networks on an H0 trunk with another copy of the decoder's code (charge_lock.h0_reference): a copy whose sources differ in a
comment is used, one that computes something else is refused, for short-range heads (also one that does not use the trunk yet)
and for both modes of the lock; without reference results, with incomplete ones, with a NaN in them or without the package:
refused. Fast kernels that compute something else are not used, also where two networks share the trunk. A training survives a
reference that cannot be computed, and does not change with one. The structures that are kept. The tool that adds a reference to an older checkpoint. CPU (and the GPU, where there is one), random
weights, a 10-atom Bi / Te slab."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
pytest.importorskip("vesin_torch", reason="the default neighbour list needs the optional pme dependency")

import ictc_volth as package  # noqa: E402
import test_charge_lock_h0gnn as G  # noqa: E402
import test_charge_lock_h0lock as K  # noqa: E402
from ictc_volth.charge_lock import h0_reference as ref  # noqa: E402
from ictc_volth.charge_lock import md  # noqa: E402
from ictc_volth.charge_lock.h0_trunk import check_trunk  # noqa: E402
from ictc_volth.charge_lock.lock import ChargeLock, load_lock  # noqa: E402
from ictc_volth.charge_lock.short_range import load_short  # noqa: E402
from ictc_volth.charge_lock.short_training import h0gnn_config, h0gnn_map  # noqa: E402
from test_charge_lock_h0 import SPEC, trunk_random  # noqa: E402
from test_charge_lock_md import toy  # noqa: E402

NAME = "ictc_volth"
SAME = "\n# a comment: other sources, the same numbers\n"
OTHER = '''
_features = HamiltonianMPNN.geometry_node_invariant_features_graph
def _changed(self, *args, **kwargs):
    node, blocks = _features(self, *args, **kwargs)
    return node, [1.01 * b for b in blocks]
HamiltonianMPNN.geometry_node_invariant_features_graph = _changed
'''


@pytest.fixture(scope="module")
def copies(tmp_path_factory):
    """Two copies of the network's code under names of their own: h0_same_numbers, h0_other_numbers."""
    root = tmp_path_factory.mktemp("code")
    for name, more in (("h0_same_numbers", SAME), ("h0_other_numbers", OTHER)):
        shutil.copytree(Path(package.__file__).parent, root / name, ignore=shutil.ignore_patterns("charge_lock", "__pycache__"))
        for f in (root / name).rglob("*.py"):
            f.write_text(re.sub(rf"\b{NAME}\b", name, f.read_text()))
        with (root / name / "models/mpnn_hamiltonian.py").open("a") as f:
            f.write(more)
    sys.path.insert(0, str(root))
    yield root
    sys.path.remove(str(root))


@pytest.fixture(scope="module")
def frame():
    x, cell, Z, bnd = toy(5, n=10, a=6.5, c=26.)
    return dict(id="toy", x=x.double(), c=cell.double(), Z=Z, level=1, N=10, bnd=bnd, q=torch.tensor([-.1, 0., .1]))


def network(kind, T):
    trunk = trunk_random()
    if kind in ("short", "unused"):
        m, _ = G.head(trunk, [T])
        m.mark_trained(T["Z"], 1)
        if kind == "unused":                                  # as at the start of a training: the output weights are zero
            with torch.no_grad():
                for w in m.zero_weights():
                    w.zero_()
        return m, load_short, ref.prepare(m, [{k: v for k, v in T.items() if k not in ("bnd", "q")}])
    if kind == "lock":
        m, _ = K.lock_h0(trunk, [T])
    else:
        bm = h0gnn_map(trunk, G.NB, [T], 16, 4, 3, "no")
        torch.manual_seed(4)
        m = ChargeLock(F=16, nb=6, rc=5., layers=2, levels=2, h0=dict(trunk.config(), **h0gnn_config(bm, 3)), channels=4,
                       filling=dict(smear=.1, reach=6.)).double()
        m.attach_trunk(trunk)
        m.set_feature_map(bm["mean"], bm["scale"], bm["proj"], bm["cproj"])
        with torch.no_grad():
            for p in m.parameters():
                p.add_(.1 * torch.randn_like(p) * (p.abs().mean() + .1))
            m.gap[2].bias.fill_(1.), m.asym[2].bias.fill_(.3)
    m.mark_trained(T["Z"])
    return m, load_lock, ref.prepare(m, [T])


def save(m, reference, path, **more):
    torch.save(dict(model=m.state_dict(), config=m.config, dtype="float64", trunk=dict(m.trunk_state(), reference=reference), **more), path)
    return path


@pytest.mark.parametrize("kind", ("short", "unused", "lock", "filling"))
def test_other_code(kind, copies, frame, tmp_path, capsys):
    m, load, prepared = network(kind, frame)
    lock = kind in ("lock", "filling")
    r = ref.record(m, prepared, strict=True)
    f = r["frames"][0]
    assert {"trunk", "F", "E"} | ({"mu"} if lock else set()) <= set(f)
    assert f["F"].shape == ((4, 10, 3) if lock else (1, 10, 3)) and (f["F"].abs().max() > 1e-3) == (kind != "unused")
    if lock:                                                  # both levels, though the frame was labelled at one
        assert m.levels == 2 and (f["F"][:2] - f["F"][2:]).abs().max() > 1e-8
    p = save(m, r, tmp_path / "net.pt")
    own, _ = load(p)
    assert own.h0_check["same_code"] and own.h0_check["differences"] is None
    capsys.readouterr()
    with torch.inference_mode():                              # the comparison needs gradients, whatever the caller has set
        new, _ = load(p, h0_package="h0_same_numbers")
    d = new.h0_check["differences"]
    assert not new.h0_check["same_code"] and new.trunk.spec["package"] == "h0_same_numbers"
    assert type(new.trunk.decoder).__module__ == "h0_same_numbers.models.mpnn_hamiltonian"
    assert set(d) == {"carriers", "gradient", "F", "E"} | ({"mu"} if lock else set()) and all(v <= 1e-8 for v in d.values())
    assert "not the training's; largest differences" in capsys.readouterr().out
    with pytest.raises(ValueError, match="results differ from those of the training"):
        load(p, h0_package="h0_other_numbers")
    if torch.cuda.is_available():                             # (the loader then puts the reference on the GPU too)
        assert all(v <= 1e-8 for v in load(p, "cuda", "h0_same_numbers")[0].h0_check["differences"].values())
        with pytest.raises(ValueError, match="results differ"):
            load(p, "cuda", "h0_other_numbers")


def test_references_that_do_not_count(copies, frame, tmp_path):
    m, load, prepared = network("short", frame)
    f = ref.record(m, prepared, strict=True)["frames"][0]
    other = lambda reference: load(save(m, reference, tmp_path / "x.pt"), h0_package="h0_same_numbers")  # noqa: E731
    assert load(save(m, None, tmp_path / "bare.pt"))[0].h0_check["same_code"]
    with pytest.raises(ValueError, match="no reference"):
        other(None)
    F = f["F"].clone()
    F[0, 0, 0] = float("nan")
    c, g = f["trunk"]["carriers"], f["trunk"]["gradient"]
    trunk = lambda **k: dict(f, trunk=dict(f["trunk"], **k))  # noqa: E731
    for bad in (dict(f, F=F), dict(f, F=f["F"] + 2e-4), dict(f, E=f["E"] + 2e-4), trunk(gradient=g * 1.0002), trunk(carriers=[*c[:-1], c[-1] * 1.0002])):
        with pytest.raises(ValueError, match="results differ"):
            other(dict(frames=[bad]))
    other(dict(frames=[dict(f, F=f["F"] + 5e-5)]))
    without = lambda key: [{k: v for k, v in f.items() if k != key}]  # noqa: E731
    for bad in ([], [dict(f, level=0)], [dict(f, Z=torch.full((10,), 52))], [dict(f, F=f["F"][:, :1])],
                without("trunk"), without("F"), without("E"), prepared):
        with pytest.raises(ValueError, match="incomplete"):
            other(dict(frames=bad))
    for bad in (g[None], g[None][:0]):                        # (either would broadcast)
        with pytest.raises(ValueError, match="another shape"):
            other(dict(frames=[trunk(gradient=bad)]))
    unknown = torch.load(save(m, dict(frames=[f]), tmp_path / "x.pt"), map_location="cpu", weights_only=False)
    unknown["config"]["h0"]["code_sha256"] = None             # an old one: nobody knows which code gave its reference
    torch.save(unknown, tmp_path / "x.pt")
    with pytest.raises(ValueError, match="only used with the package it names"):
        load(tmp_path / "x.pt", h0_package="h0_same_numbers")
    with pytest.raises(ModuleNotFoundError, match="h0_package"):
        load(save(m, dict(frames=[f]), tmp_path / "x.pt"), h0_package="h0_not_there")


def test_same_sources_under_another_name(frame):
    """The same sha256 is the same code, whatever the package is called; the public attach_trunk takes nothing else."""
    m, _, _ = network("short", frame)
    t = m.trunk
    t.spec = dict(t.spec, package="another_name")
    check_trunk(m.config["h0"], t, "head")
    t.code_sha256 = "0" * 64
    with pytest.raises(ValueError, match="spec, layout"):
        check_trunk(m.config["h0"], t, "head")
    t.spec = dict(t.spec, package=NAME)
    with pytest.raises(ValueError, match="code_sha256"):
        check_trunk(m.config["h0"], t, "head")
    with pytest.raises(ValueError, match="code_sha256"):
        m.attach_trunk(t)
    with pytest.raises(TypeError):                            # (the exception is by name only)
        m.attach_trunk(t, True)
    check_trunk(m.config["h0"], t, "head", other_code=True)


@pytest.mark.parametrize("two", (False, True), ids=("lock", "lock and head"))
def test_fast_kernels_of_other_code(two, copies, frame, tmp_path, monkeypatch, capsys):
    """In the MD: off until they are compared at the run's structure, then on if they give the same numbers. The training's own
    code: on at once."""
    load = lambda k, **more: k[1](save(k[0], ref.record(k[0], k[2], strict=True), tmp_path / f"{k[1].__name__}.pt"), **more)[0]  # noqa: E731
    nets = [network(k, frame) for k in (("lock", "short") if two else ("lock",))]
    on, factor, plain = {}, [1.], ref.H0Trunk.carriers
    monkeypatch.setattr(ref.H0Trunk, "enable_hp", lambda self, enabled=True, first_order=False: on.update({id(self): enabled}) or enabled)

    def carriers(self, *a, **k):
        node, blocks = plain(self, *a, **k)
        return (node * (factor[0] if on.get(id(self)) else 1.), blocks)
    monkeypatch.setattr(ref.H0Trunk, "carriers", carriers)

    def potential(**more):
        got = [load(k, **more) for k in nets]
        return md.Potential(got[0], got[1] if two else None, frame["c"], frame["Z"], frame["bnd"], level=1)
    want = dict.fromkeys(("lock", "short") if two else ("lock",), True)
    assert potential().h0_hp == want
    pot = potential(h0_package="h0_same_numbers")
    assert (pot.shared is not None) == two
    assert pot.other_code and not any(pot.h0_hp.values()) and not any(on[id(t)] for t in pot.trunks.values())
    x, v = frame["x"].numpy(), np.zeros((10, 3))

    def run(name):
        end = md.run(pot, x, v, np.full(10, 100.), .1, 1, n="0.05", out=tmp_path / name)
        assert (end["status"], end["steps"]) == ("finished", 1), end["flags"]
    run("same")
    assert pot.h0_hp == want and all(on[id(t)] for t in pot.trunks.values()) and "against its plain path" in capsys.readouterr().out
    assert json.loads((tmp_path / "same/config.json").read_text())["h0_hp"] == want
    factor[0] = 1.01
    run("other")
    assert not any(pot.h0_hp.values()) and not any(on[id(t)] for t in pot.trunks.values()) and "are not used" in capsys.readouterr().out


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8, reason="the fast kernels need a newer GPU")
def test_fast_kernels_on_a_larger_film(frame):
    """The MD's fast kernels on a film with enough bonds for them: with gradients in the positions those of the bonds' own frames
    run, without gradients the ones for energies; carriers and gradient are the plain path's. A training gets neither."""
    pytest.importorskip("triton")
    from ictc_volth.models.hp_runtime import eager_hp_trace
    torch.manual_seed(0)
    t = ref.H0Trunk(dict(SPEC, dtype="float32"), source=dict(path="random", sha256="0" * 64))
    with torch.no_grad():
        for p in t.decoder.parameters():
            if p.is_floating_point():
                p.add_(.05 * torch.randn_like(p))
    t.to("cuda")
    shifts = torch.tensor([[i, j, 0.] for i in range(4) for j in range(4)], dtype=torch.double) @ frame["c"]
    x = torch.cat([frame["x"] + s for s in shifts])
    x += .05 * torch.randn(x.shape, generator=torch.Generator().manual_seed(1), dtype=x.dtype)
    x, c, Z = x.cuda(), (torch.diag(torch.tensor([4., 4., 1.], dtype=torch.double)) @ frame["c"]).cuda(), frame["Z"].repeat(16).cuda()
    assert ref.fast_kernels(t, x, c, Z, G.NB)
    with eager_hp_trace() as paths:
        ref.trunk_results(t, dict(x=x, c=c, Z=Z), G.NB)
    assert paths.get("bond_frame_geometry", 0) > 0 and "fallback" not in paths and "banked_geometry" not in paths, paths
    with torch.no_grad(), eager_hp_trace() as paths:
        t.carriers(x, c, Z, G.NB)
    assert paths.get("bond_frame", 0) > 0 and "bond_frame_geometry" not in paths, paths
    assert t.enable_hp(True)                                  # for a training: derivatives of forces
    with eager_hp_trace() as paths:
        ref.trunk_results(t, dict(x=x, c=c, Z=Z), G.NB)
    assert paths.get("indexed_geometry", 0) > 0 and not {"bond_frame_geometry", "banked_geometry"} & set(paths), paths


def test_vanishing_carriers(frame):
    """One atom on a square lattice: most blocks and the gradient vanish by symmetry, and their rounding decides nothing."""
    m, _, _ = network("short", frame)
    t = m.trunk
    r = ref.structures([dict(x=torch.zeros(1, 3), c=torch.diag(torch.tensor([4., 4., 30.])), Z=torch.tensor([52]), level=0)])[0]
    a, b = (ref.trunk_results(t, dict(r, x=r["x"] + d), m.neighbor_backend) for d in (0., 1e-13))
    assert min(float(v.norm()) for v in a["carriers"]) < 1e-6 * max(float(v.norm()) for v in a["carriers"])
    assert max(v for k in ref._trunk_differences(b, a).values() for v in k) < 1e-6


def test_a_training_goes_on(frame, monkeypatch, capsys):
    """The recording leaves the state of the training as it is; where it fails, it does so without a reference."""
    m, _, prepared = network("lock", frame)
    m.train()
    before = torch.get_rng_state(), [p.grad for p in m.parameters()], {k: v.clone() for k, v in m.state_dict().items()}
    with torch.no_grad():
        assert ref.prepare(m, [frame]) is not None and ref.record(m, prepared) is not None and not torch.is_grad_enabled()
    assert torch.equal(torch.get_rng_state(), before[0]) and all(p.grad is g for p, g in zip(m.parameters(), before[1]))
    assert m.training and all(torch.equal(v, before[2][k]) for k, v in m.state_dict().items())

    def fails(*a, **k):
        raise RuntimeError("the solver gave up")
    monkeypatch.setattr(ref, "results", fails)
    assert ref.record(m, prepared) is None and m.training and "this checkpoint has no H0 reference" in capsys.readouterr().out
    with pytest.raises(RuntimeError, match="gave up"):
        ref.record(m, prepared, strict=True)
    monkeypatch.setattr(ref, "trunk_results", fails)
    assert ref.prepare(m, [frame]) is None and ref.record(m, None) is None and "no H0 reference" in capsys.readouterr().out


def test_structures(frame):
    small = {k: v for k, v in dict(frame, x=frame["x"][:4], Z=torch.tensor([52] * 4)).items() if k not in ("bnd", "q")}
    other = dict(small, level=0)
    out = ref.structures([frame, dict(frame), small, other])
    assert [(len(r["Z"]), r["level"]) for r in out] == [(4, 1), (4, 0), (10, 1)]
    assert "n" not in out[0] and out[2]["n"] == pytest.approx([-.1, .1])
    for r, T in zip(out, (small, other, frame)):
        move = (r["x"] - T["x"]).abs()
        assert 0. < float(move.max()) <= ref.SHAKE
        assert r["x"][:, 2].min() >= T["x"][:, 2].min() and r["x"][:, 2].max() <= T["x"][:, 2].max()
    assert all(torch.equal(a["x"], b["x"]) for a, b in zip(out, ref.structures([frame, small, other])))


@pytest.mark.parametrize("kind", ("short", "lock"))
def test_tool(kind, copies, frame, tmp_path, monkeypatch):
    m, load, _ = network(kind, frame)
    old, new = save(m, None, tmp_path / "old.pt"), tmp_path / "new.pt"
    before = old.read_bytes()
    np.savez(tmp_path / "f.npz", x=frame["x"].numpy(), c=frame["c"].numpy(), Z=frame["Z"].numpy())
    (tmp_path / "b.json").write_text(json.dumps(frame["bnd"].to_dict()))
    more = ["--boundary", str(tmp_path / "b.json"), "--n", "-0.1", "0.1"] if kind == "lock" else []

    def run(a, b, *args, init="f.npz"):
        monkeypatch.setattr(sys, "argv", ["h0_reference", str(a), str(b), "--init", str(tmp_path / init), *args])
        ref.main()
    run(old, new, *more)
    assert old.read_bytes() == before
    a, b = (torch.load(f, map_location="cpu", weights_only=False) for f in (old, new))
    assert a["config"] == b["config"] and all(torch.equal(v, b["model"][k]) for k, v in a["model"].items())
    assert ref.original_sha256(b) == hashlib.sha256(before).hexdigest() and ref.original_sha256(a) is None   # (what a head trained
    name = next(k for k, v in b["model"].items() if v.is_floating_point())                                  # on the old lock names)
    assert ref.original_sha256(dict(b, model=dict(b["model"], **{name: b["model"][name] + 1e-6}))) is None
    assert ref.original_sha256(dict(b, dtype="float32")) is None
    k, v = next((k, v) for k, v in b["trunk"]["bases"].items() if v.is_floating_point())
    assert ref.original_sha256(dict(b, trunk=dict(b["trunk"], bases=dict(b["trunk"]["bases"], **{k: v + 1e-6})))) is None
    assert load(new)[0].file_sha256 == hashlib.sha256(new.read_bytes()).hexdigest()
    assert not load(new, h0_package="h0_same_numbers")[0].h0_check["same_code"]
    with pytest.raises(ValueError, match="results differ"):
        load(new, h0_package="h0_other_numbers")
    after = new.read_bytes()
    with pytest.raises(SystemExit, match="exists"):
        run(old, new, *more)
    with pytest.raises(SystemExit, match="already"):          # no second reference over the first
        run(new, tmp_path / "x.pt", *more)
    with pytest.raises(FileExistsError):                      # a name taken in the meantime
        with ref.publish(dict(a=1), new):
            pass
    assert new.read_bytes() == after
    with monkeypatch.context() as mp:                         # a training that writes the old file while it is read
        mp.setattr(sys.modules[load.__module__], load.__name__, lambda *a: (load(*a), old.write_bytes(before + b" "))[0])
        with pytest.raises(SystemExit, match="changed while"):
            run(old, tmp_path / "x.pt", *more)
    old.write_bytes(before)
    unknown = torch.load(old, map_location="cpu", weights_only=False)
    unknown["config"]["h0"]["code_sha256"] = None
    torch.save(unknown, tmp_path / "unknown.pt")
    with pytest.raises(SystemExit, match="not recorded"):
        run(tmp_path / "unknown.pt", tmp_path / "x.pt", *more)
    if kind == "lock":
        for n in ("0", "nan"):
            with pytest.raises(SystemExit, match="not zero"):
                run(old, tmp_path / "x.pt", *more[:2], "--n", n)
    np.savez(tmp_path / "te.npz", x=frame["x"][:2].numpy(), c=frame["c"].numpy(), Z=np.array([52, 52]))
    with pytest.raises(SystemExit, match="no structure with the trained"):
        run(old, tmp_path / "x.pt", *more, init="te.npz")
    assert sorted(f.name for f in tmp_path.glob("*.pt*")) == ["new.pt", "old.pt", "unknown.pt"]


@pytest.mark.parametrize("name", [NAME])
def test_tool_with_an_older_version_of_the_package(copies, frame, tmp_path, name):
    """The file run by its path, the package on PYTHONPATH being the one the network was trained with."""
    m, _, _ = network("short", frame)
    np.savez(tmp_path / "f.npz", x=frame["x"].numpy(), c=frame["c"].numpy(), Z=frame["Z"].numpy())
    old, new = save(m, None, tmp_path / "old.pt"), tmp_path / "new.pt"
    older = tmp_path / "older" / name
    shutil.copytree(Path(package.__file__).parent, older, ignore=shutil.ignore_patterns("__pycache__"))
    for f in older.rglob("*.py"):
        f.write_text(re.sub(rf"\b{NAME}\b", name, f.read_text()))
    (older / "charge_lock/h0_reference.py").unlink()
    for f in (older / "charge_lock/short_range.py", older / "charge_lock/lock.py"):
        s = f.read_text()                                     # (an older version does not import this module)
        f.write_text(s.replace("from .h0_reference import h0_check, load_trunk", "from .h0_older import h0_check, load_trunk"))
    (older / "charge_lock/h0_older.py").write_text(
        "from .h0_trunk import H0Trunk\n"
        "def load_trunk(name, saved, config, device=None, package=None):\n"
        "    return H0Trunk(saved['spec'], saved['state'], saved['source'], device or 'cpu', bases=saved['bases']), True\n"
        "def h0_check(*a):\n    return None\n")
    ck = torch.load(old, map_location="cpu", weights_only=False)
    code = subprocess.run([sys.executable, "-c", f"from {name}.charge_lock.h0_trunk import _code_sha256; print(_code_sha256({name!r}))"],
                          env=dict(os.environ, PYTHONPATH=os.pathsep.join([str(tmp_path / "older"), *sys.path])), text=True, capture_output=True, check=True,
                          cwd=tmp_path)
    ck["config"]["h0"]["code_sha256"] = code.stdout.split()[-1]
    ck["config"]["h0"]["spec"]["package"] = ck["trunk"]["spec"]["package"] = name
    torch.save(ck, old)
    others = [p for p in sys.path if not Path(p or ".", NAME).is_dir()]      # without this version of the package
    run = subprocess.run([sys.executable, ref.__file__, str(old), str(new), "--init", str(tmp_path / "f.npz")], text=True, capture_output=True, cwd=tmp_path,
                         env=dict(os.environ, PYTHONPATH=os.pathsep.join([str(tmp_path / "older"), *others]), PYTHONPROFILEIMPORTTIME="1"))
    assert run.returncode == 0, run.stderr[-2000:]
    loaded = {line.split("|")[-1].strip() for line in run.stderr.splitlines() if line.startswith("import time:")}
    assert f"{name}.charge_lock.h0_trunk" in loaded and (name == NAME or f"{NAME}.charge_lock" not in loaded)
    h = load_short(new)[0].h0_check                          # this version's code: other sources, the same numbers
    assert h["same_code"] is False and h["differences"]["carriers"] < 1e-8
