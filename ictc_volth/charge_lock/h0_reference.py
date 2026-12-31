"""Does another copy of the H0 network's code still give the numbers a trained network was made with?

A short-range head or a lock that reads an H0 trunk records the sha256 of the decoder code it was trained with. It covers
every source file of that package, so a comment or an unrelated file changes it. The same sha256 is taken as the same
code. Otherwise the results decide: the training keeps results of a few structures in the checkpoint ('trunk' ->
'reference'), and the loader computes them again with the code it finds. Below LIMITS the network is used, and the
differences are printed; otherwise, or without a reference, it is refused.

Structures: training frames, the smallest first, until every trained (level, element) pair occurs, their atoms displaced at
random by up to SHAKE, so that no symmetry hides a difference. Results:
- of the trunk: its carriers, and the gradient in the positions of a fixed random combination of them. The trunk is frozen,
  so one evaluation serves the whole training, and a head that does not use it yet cannot hide a difference;
- of the network: energy and forces, of a head at the frame's level of theory; of a lock, which adds mu, at every level it has
  and at the extra electrons of the frame's charged labels.
A training goes on if these cannot be computed (a note says so): its checkpoints then have no reference.

The code is that of the package named in the checkpoint; load_short(..., h0_package=) and load_lock(..., h0_package=), --h0-package of
charge_lock.md, name another one, e.g. ictc_volth for this repository's own. This compares the plain path. Which
fast kernels (H0Trunk.enable_hp) run depends on the size of the system, so with other code the MD compares them with the plain
path on its own first structure (fast_kernels) and uses them if they pass. (A training that is resumed or started from a lock
keeps to its own code: no reference is consulted there. A checkpoint that records no sha256, an old one, is only used with
the package it names, and that package is taken at its word: a note says so.)

A checkpoint from before this module gets its reference from the code it was trained with; the old file stays as it is:
    python -m ictc_volth.charge_lock.h0_reference OLD.pt NEW.pt --init frame.npz [--boundary b.json --n 0.1]
frame.npz as for charge_lock.md (x, c, Z), several if one does not hold all trained elements; a lock needs a boundary
(boundary.Boundary.to_dict as JSON) and extra electrons, not zero. If that code is an older version of this same package, run this file by its path with the older version on
PYTHONPATH. Heads trained on a lock know it by its sha256: the new file keeps that of the old one, and charge_lock.md accepts it
as long as the weights are the old ones (original_sha256)."""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path

if not __package__:                                          # run by its path: the package is the first on PYTHONPATH
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
    __package__ = next((f"{name}.charge_lock" for p in sys.path for name in ("ictc_volth",)
                        if Path(p or ".", name, "charge_lock").is_dir()), "ictc_volth.charge_lock")

import numpy as np
import torch

from .boundary import Boundary
from .h0_trunk import H0Trunk
from .lock import ChargeLock, forces

SHAKE = .05                                                  # A, each coordinate
# Largest differences: carriers, gradient relative (norms); F eV / A; E eV per atom; mu eV. They are
# well above the float32 rounding between the fast kernels, the CPU and a copy of the code.
LIMITS = dict(carriers=1e-4, gradient=1e-4, F=1e-4, E=1e-5, mu=1e-4)
UNITS = dict(carriers="", gradient="", F=" eV/A", E=" eV/atom", mu=" eV")


def structures(frames):
    """The structures (module docstring) among frames: dicts of x, c, Z, level and, for a lock, bnd and q."""
    seen, out = set(), []
    for T in sorted(frames, key=lambda T: len(T["Z"])):
        pairs = {(int(T["level"]), int(z)) for z in T["Z"].tolist()}
        if pairs <= seen:
            continue
        seen |= pairs
        x = T["x"].detach().cpu().double()
        u = torch.rand(x.shape, generator=torch.Generator().manual_seed(len(out)), dtype=x.dtype)
        y = x + SHAKE * (2 * u - 1)
        y[:, 2] = y[:, 2].clamp(x[:, 2].min(), x[:, 2].max())    # the slab gets no thicker: its vacuum still suffices
        r = dict(x=y, c=T["c"].detach().cpu().double(), Z=T["Z"].detach().cpu().long(), level=int(T["level"]))
        if "bnd" in T:
            r.update(boundary=T["bnd"].to_dict(), n=[float(T["q"][0]), float(T["q"][-1])])          # (the outermost charge states)
        out.append(r)
    return out


def _inputs(r, dev):
    return r["x"].to(dev).clone().requires_grad_(), r["c"].to(dev), r["Z"].to(dev)


def _scales(parts):
    """The norm of each part; one that vanishes, by symmetry say, counts as a thousandth of the largest."""
    n = torch.stack([v.detach().norm() for v in parts])
    return n.clamp_min(1e-3 * n.max().clamp_min(1e-30))


def trunk_results(trunk, r, backend):
    """Of the trunk on one structure: its carriers (l = 0, then the blocks) and the gradient in the positions of their sum with
    fixed random weights, each part over its scale; in the trunk's dtype, on the CPU."""
    with torch.enable_grad():
        x, c, Z = _inputs(r, trunk.device)
        node, blocks = trunk.carriers(x, c, Z, backend)
        parts, s = [node, *blocks], 0.
        for k, (v, scale) in enumerate(zip(parts, _scales(parts))):
            w = torch.randn(v.shape, generator=torch.Generator().manual_seed(k), dtype=torch.float64).to(v)
            s = s + (w * v).sum() / scale
        g, = torch.autograd.grad(s, x)
    return dict(carriers=[v.detach().cpu() for v in parts], gradient=g.detach().cpu().to(node.dtype))


def results(model, r):
    """Of a network on one structure: F (states, N, 3), E (states,) and, of a lock, mu (states,); float64, on the CPU. The states:
    of a head the structure's level, of a lock every level and extra charge."""
    dev = next(model.parameters()).device
    with torch.enable_grad():
        if isinstance(model, ChargeLock):
            if not r["n"] or not all(math.isfinite(n) and n for n in r["n"]):
                raise ValueError(f"a lock's reference needs extra electrons, finite and not zero: {r['n']}")
            out, keys = [], ("F", "E", "mu")
            for lv, n in ((lv, n) for lv in range(model.levels) for n in r["n"]):
                x, c, Z = _inputs(r, dev)
                F, s = forces(model.frame(x, c, Z, Boundary.from_dict(r["boundary"]), tol=1e-10, level=lv), nx=n)
                out.append((F, s["energy"], s["mu"] if "mu" in s else s["m"] + s["k"] * n))
        else:
            from .short_range import energy_forces
            out, keys = [energy_forces(model, *_inputs(r, dev), r["level"])[::-1]], ("F", "E")
    cpu = lambda v: v.detach().double().cpu()  # noqa: E731
    return {k: torch.stack([cpu(o[j]) if k == "F" else cpu(o[j]).reshape(()) for o in out]) for j, k in enumerate(keys)}


def _finite(d):
    if not all(bool(torch.isfinite(v).all()) for u in d.values() for v in (u if isinstance(u, list) else [u])):
        raise ValueError("a result is not finite")
    return d


def _free():
    gc.collect()                                             # (a lock's frame refers to itself)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()                             # (other processes may share the GPU)


def prepare(model, frames):
    """At the start of a training: the structures among its frames, with the trunk's results. None, with a note, if that fails."""
    try:
        return [dict(r, trunk=_finite(trunk_results(model.trunk, r, model.neighbor_backend))) for r in structures(frames)]
    except Exception as err:  # noqa: BLE001  the training matters more
        print(f"note: no H0 reference, so the checkpoints will need the very code of this training: {type(err).__name__}: {err}", flush=True)
        return None
    finally:
        _free()


def record(model, prepared, strict=False):
    """The checkpoint's reference: prepare's structures with this network's results too. If these fail: None, with a note; strict:
    the error."""
    if prepared is None:
        return None
    was = model.training
    model.eval()
    try:
        return dict(frames=[dict(r, **_finite(results(model, r))) for r in prepared])
    except Exception as err:  # noqa: BLE001
        if strict:
            raise
        print(f"note: this checkpoint has no H0 reference: {type(err).__name__}: {err}", flush=True)
        return None
    finally:
        model.train(was)
        _free()


def trained_pairs(model):
    """The (level, element) pairs a network was trained on; of a lock, which records elements only, each at level None."""
    t = model.trained.cpu()
    return {(lv if t.ndim == 2 else None, z) for lv, row in enumerate(torch.atleast_2d(t).tolist()) for z, on in enumerate(row) if on}


def _trunk_differences(new, old):
    a, b = ([v.cpu().double() for v in t["carriers"]] for t in (new, old))
    if [v.shape for v in a] != [v.shape for v in b]:
        raise ValueError("the trunk's carriers have other shapes")
    g, h = (t["gradient"].cpu().double() for t in (new, old))
    if g.shape != h.shape:
        raise ValueError("the trunk's gradient has another shape")
    return dict(carriers=[float((u - v).norm() / s) for u, v, s in zip(a, b, _scales(b))],
                gradient=[float((g - h).norm() / h.norm().clamp_min(.1))])      # (1 / A; of parts of norm 1)


def _judge(d, what):
    """The largest of each kind of difference; ValueError if one is not below its limit (a NaN is not)."""
    if not all(v < LIMITS[k] for k in d for v in d[k]):
        raise ValueError(f"{what}: { {k: max(v, key=lambda u: math.inf if u != u else u) for k, v in d.items()} }, limits {LIMITS} "
                         f"(carriers, gradient: relative; F eV / A, E eV per atom, mu eV)")
    return {k: max(v) for k, v in d.items()}


def _say(d):
    return ", ".join(f"{k} {v:.1e}{UNITS[k]}" for k, v in d.items())


def check(model, reference, name):
    """The largest differences from the reference (keys of LIMITS); ValueError if one is not below its limit, or if the reference
    lacks a trained (level, element) pair or a result."""
    frames = reference["frames"]
    here = {(lv, z) for r in frames for z in r["Z"].tolist() for lv in (r["level"], None)}
    left = trained_pairs(model) - here
    keys = {"trunk", "F", "E"} | ({"mu"} if isinstance(model, ChargeLock) else set())
    if not frames or left or not all(keys <= set(r) for r in frames):
        raise ValueError(f"{name}: its H0 reference is incomplete (trained (level, element) pairs it lacks: {sorted(left, key=str)}; "
                         f"results it needs: {sorted(keys)})")
    d = {}
    for r in frames:
        new = _trunk_differences(trunk_results(model.trunk, r, model.neighbor_backend), r["trunk"])
        for k, v in results(model, r).items():
            if v.shape != r[k].shape:
                raise ValueError(f"{name}: its H0 reference is incomplete ({k}: {tuple(r[k].shape)}, not {tuple(v.shape)})")
            new[k] = [float((v - r[k].cpu()).abs().max()) / (len(r["Z"]) if k == "E" else 1)]
        for k, v in new.items():
            d.setdefault(k, []).extend(v)
    return _judge(d, f"{name}: with the H0 code found here the results differ from those of the training's code")


def h0_check(model, saved, same, name):
    """After load_trunk and attach_trunk: what decided on the trunk's code. Compares the results if it is not the training's."""
    out = dict(package=model.trunk.spec["package"], code_sha256=model.trunk.code_sha256, same_code=same, differences=None)
    if same is False:
        out["differences"] = d = check(model, saved["reference"], name)
        print(f"{name}: H0 code of {out['package']!r}, not the training's; largest differences from the training's results: {_say(d)}", flush=True)
    return out


@torch.inference_mode(False)
def fast_kernels(trunk, x, c, Z, backend):
    """Switches the trunk's fast kernels (H0Trunk.enable_hp, first_order) on if on this structure they give the carriers and the
    gradient of its plain path. Returns whether they are on. For code that is not the training's."""
    r, on, name = dict(x=x.detach().clone(), c=c, Z=Z), False, trunk.spec["package"]
    trunk.enable_hp(False)
    try:
        plain = trunk_results(trunk, r, backend)
        if trunk.enable_hp(True, first_order=True):
            d = _judge(_trunk_differences(trunk_results(trunk, r, backend), plain), "their results differ from the plain path's")
            on = True
            print(f"H0 code of {name!r}: its fast kernels against its plain path, {len(Z)} atoms: {_say(d)}", flush=True)
    except Exception as err:  # noqa: BLE001
        print(f"note: the fast kernels of {name!r} are not used: {type(err).__name__}: {err}", flush=True)
    finally:
        if not on:
            trunk.enable_hp(False)
    return on


def _content_sha256(ck):
    """Of what a checkpoint's network computes with: its config, dtype, weights and H0 trunk with its bases."""
    trunk = ck["trunk"]
    h = hashlib.sha256(json.dumps([ck["config"], ck.get("dtype", "float64"), trunk["spec"], trunk["source"]], sort_keys=True, default=str).encode())
    for name, part in (("model", ck["model"]), ("trunk", trunk["state"]), ("bases", trunk.get("bases") or {})):
        for k, v in sorted(part.items()):
            if torch.is_tensor(v):
                h.update(f"{name} {k} {v.dtype} {tuple(v.shape)}".encode())
                h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def original_sha256(ck):
    """The sha256 of the file a checkpoint was converted from (main); None if it was not, or if its network is no longer that one."""
    o = ck.get("original")
    return o["sha256"] if o and o["content_sha256"] == _content_sha256(ck) else None


def load_trunk(name, saved, config, device=None, package=None):
    """The trunk of a checkpoint (its 'trunk', the network's config['h0']), its rebuilt bases checked (h0_trunk docstring), with
    the code of package (None: the checkpoint's). Returns it and whether that is the code of the training: True, None (an older
    checkpoint does not say; its own package), or False: the caller compares the results (h0_check)."""
    bases = saved.get("bases") or H0Trunk.bases_from_source(saved["source"])
    if not bases:
        raise RuntimeError(f"{name}: no reference bases for the H0 trunk (none saved, and its H0 checkpoint {saved['source'].get('path')} "
                           f"is gone or has changed): the rebuilt trunk cannot be checked")
    own = saved["spec"]["package"]
    package = package or own
    try:
        trunk = H0Trunk(dict(saved["spec"], package=package), saved["state"], saved["source"], device or "cpu", bases=bases)
    except ModuleNotFoundError as err:
        if err.name != package:
            raise
        raise ModuleNotFoundError(f"{name} was trained with the H0 code of the package {own!r}; {package!r} is not on the Python path "
                                  f"(another copy: h0_package, --h0-package)", name=err.name) from err
    want = config.get("code_sha256")
    if not want:
        if package != own:
            raise ValueError(f"{name} records no code_sha256 (an older one): it is only used with the package it names, {own!r}")
        print(f"note: {name} records no code_sha256 (an older one): the H0 trunk's code is not compared", flush=True)
        return trunk, None
    if trunk.code_sha256 == want:
        return trunk, True
    if not saved.get("reference"):
        raise ValueError(f"{name}: the H0 code of {package!r} is not the code it was trained with (code_sha256), and it has no reference "
                         f"results to compare; add them with that code: python -m {__package__}.h0_reference")
    return trunk, False


@contextlib.contextmanager
def publish(obj, path):
    """torch.save under a new name, complete or not at all, never over a file that is there. The with block gets the file under a
    temporary name, to read it back; an error there leaves nothing behind."""
    path = Path(path)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            torch.save(obj, f)
        yield tmp
        os.link(tmp, path)                                   # (fails if the name is taken by now)
    finally:
        os.unlink(tmp)


def main():
    ap = argparse.ArgumentParser(description="Add reference results to a checkpoint that reads an H0 trunk (a new file).")
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--init", nargs="+", required=True, help="npz with x, c, Z (A)")
    ap.add_argument("--boundary", default=None, help="of a lock: JSON of the boundary (boundary.Boundary.to_dict)")
    ap.add_argument("--n", type=float, nargs="+", default=None, help="of a lock: extra electrons, finite and not zero")
    args = ap.parse_args()
    from .lock import load_lock
    from .short_range import load_short
    if Path(args.new).exists():
        raise SystemExit(f"{args.new} exists")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    file_sha256 = lambda: hashlib.sha256(Path(args.old).read_bytes()).hexdigest()  # noqa: E731
    sha = file_sha256()
    ck = torch.load(args.old, map_location="cpu", weights_only=False)
    if not ck.get("trunk"):
        raise SystemExit(f"{args.old} reads no H0 trunk")
    if ck["trunk"].get("reference"):
        raise SystemExit(f"{args.old} has reference results already")
    is_lock = "e_ref" not in ck["config"]
    if is_lock and not (args.boundary and args.n and all(math.isfinite(n) and n for n in args.n)):
        raise SystemExit("a lock needs --boundary and --n (extra electrons, finite and not zero)")
    load = load_lock if is_lock else load_short
    model = load(args.old, dev)[0]
    if file_sha256() != sha:
        raise SystemExit(f"{args.old} changed while it was read (is its training still running?)")
    want = ck["config"]["h0"].get("code_sha256")
    if not want or model.trunk.code_sha256 != want:          # (the results of other code are no reference)
        raise SystemExit(f"{args.old}: its H0 code {'is not recorded' if not want else 'is not the code found here'}: only the code "
                         f"it was trained with gives reference results")
    trained = {(0 if lv is None else lv, z) for lv, z in trained_pairs(model)}
    frames = []
    for lv in range(1 if is_lock else model.levels):         # (a lock is evaluated at every level: results)
        for f in args.init:
            d = np.load(f)
            Z = torch.as_tensor(d["Z"])
            if not {(0 if is_lock else lv, z) for z in Z.tolist()} <= trained:
                continue                                     # not a structure for this level
            T = dict(x=torch.as_tensor(d["x"]), c=torch.as_tensor(d["c"]), Z=Z, level=lv)
            if is_lock:
                T.update(bnd=Boundary.from_dict(json.loads(Path(args.boundary).read_text())), q=args.n)
            frames.append(T)
    left = trained - {(0 if is_lock else T["level"], z) for T in frames for z in T["Z"].tolist()}
    if left:
        raise SystemExit(f"--init: no structure with the trained (level, element) {sorted(left)}")
    prepared = prepare(model, frames)
    if prepared is None:
        raise SystemExit("not written")
    ck["trunk"] = dict(ck["trunk"], reference=record(model, prepared, strict=True))
    ck["original"] = dict(sha256=sha, content_sha256=_content_sha256(ck))
    del model
    with publish(ck, args.new) as tmp:
        d = check(load(tmp, dev)[0], ck["trunk"]["reference"], args.new)
    print(f"{args.new}: reference of {len(prepared)} structure(s), {[len(r['Z']) for r in prepared]} atoms, levels "
          f"{[r['level'] for r in prepared]}; read back and computed again: {d}")


if __name__ == "__main__":
    main()
