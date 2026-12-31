"""The short-range energy read out of an H0 geometry trunk (charge_lock.h0_trunk, short_range kind 'h0').

An untrained Reference-f decoder of this package (random weights, float64 and complex128 bases), a 10-atom
Bi / Te slab: invariance of the trunk's features, refusal of other elements, forces against central
differences, the training's cached z and dz/dx against the live model, the whitened projection, a checkpoint
round trip through load_short, and refusal of a mismatched trunk. CPU, a few minutes (the decoder's bases).
Report lines 'ok' / 'FAIL' with the value and its limit; ICTD_CHARGE_LOCK_REPORT_DIR collects them as JSON.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
pytest.importorskip("vesin_torch", reason="the default neighbour list needs the optional pme dependency")

from ictc_volth.charge_lock import h0_trunk as h0t  # noqa: E402
from ictc_volth.charge_lock.short_range import ShortRange, energy_forces, load_short  # noqa: E402
from ictc_volth.charge_lock.short_training import (h0_base_map, h0_cache_key,  # noqa: E402
                                                                     h0_columns, h0_jacobian, h0_projection,
                                                                     h0_trunk_identity, predict)
from test_charge_lock_md import fd_forces, rel, toy  # noqa: E402

RESULTS = {}


def report(name, value, limit, low=None):
    ok = bool(value <= limit) and (low is None or bool(value >= low))
    RESULTS[name] = dict(value=float(value), limit=limit, low=low, ok=ok)
    rng = f"[{low:.1e}, {limit:.1e}]" if low is not None else f"(limit {limit:.0e})"
    print(f"{'ok  ' if ok else 'FAIL'} {name:66s} {value:.3e}  {rng}", flush=True)


SPEC = dict(h0t.SPEC, package="ictc_volth", dtype="float64")
SIGNS = dict(ao_convention="abacus-signed-real-v2")          # as the H0 trainings write it


def trunk_random(seed=0):
    torch.manual_seed(seed)
    t = h0t.H0Trunk(SPEC, source=dict(path="random", sha256="0" * 64))
    with torch.no_grad():
        for p in t.decoder.parameters():
            if p.is_floating_point():
                p.add_(.05 * torch.randn_like(p))
    return t


def run_checks():
    x, cell, Z, _ = toy(5, n=10, a=6.5, c=26.)
    x, cell = x.double(), cell.double()
    trunk = trunk_random()
    report("1 trunk species: Te, Bi (1 = other)", 0 if trunk.species == [52, 83] else 1, 0)
    f = trunk.features(x, cell, Z, "vesin_torch_cell_list")
    report("1 feature count (1 = differs from 128 + 7 Gram triangles)", 0 if f.shape == (10, trunk.dim) else 1, 0)
    th = .9
    Rz = torch.tensor([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1]], dtype=x.dtype)
    fr = trunk.features(x @ Rz.T, cell @ Rz.T, Z, "vesin_torch_cell_list")
    ft = trunk.features(x + torch.tensor([.31, -.7, .45], dtype=x.dtype), cell, Z, "vesin_torch_cell_list")
    report("2 features under an in-plane rotation of atoms and cell (relative)", rel(fr, f), 1e-10)
    report("2 features under a translation (relative)", rel(ft, f), 1e-10)
    try:
        trunk.features(x, cell, torch.where(Z == 52, 53, Z), "vesin_torch_cell_list")
        refused = False
    except ValueError:
        refused = True
    report("3 an element outside the trunk's species refused (1 = accepted)", 0 if refused else 1, 0)

    # the head on a whitened projection (as the training sets it, from these atoms' features)
    with torch.no_grad():
        F_ = trunk.features(x, cell, Z, "vesin_torch_cell_list")
    mean, scale = F_.mean(0), F_.std(0, unbiased=False) + 1e-3
    S = (F_ - mean) / scale
    proj, _ = h0_projection(S, 8)
    zc = S @ proj
    report("4 whitened projection: covariance of z against the identity", float((zc.T @ zc / len(zc) - torch.eye(8)).abs().max()), 1e-8)
    m = ShortRange("h0", F=16, layers=2, levels=2, e_ref=[-3., -2.5], h0=dict(trunk.config(), rank=8)).double()
    m.attach_trunk(trunk)
    torch.manual_seed(4)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(.3 * torch.randn_like(p) * (p.abs().mean() + .1))
    m.set_feature_map(mean, scale, proj)
    m.mark_trained(Z, 1)
    E, Fo = energy_forces(m, x, cell, Z, level=1)
    idx = [(0, 2), (3, 0), (7, 1), (9, 2)]
    fd = fd_forces(lambda y: float(m.energy(y, cell, Z, level=1)), x, idx, 1e-4)
    report("5 forces vs central differences of E_sr (h0)", rel(torch.stack([Fo[a, d] for a, d in idx]), fd), 1e-6)
    report("5 net force / mean |F|", float(Fo.sum(0).norm() / Fo.norm(dim=1).mean()), 1e-9)
    try:
        m.energy(x, cell, Z, level=0)
        refused = False
    except ValueError:
        refused = True
    report("5 a level without training frames refused (1 = accepted)", 0 if refused else 1, 0)

    # the training's cache: z and dz/dx, forces -(dz/dx)^T dE/dz against the live model
    T = dict(id="toy", x=x, c=cell, Z=Z, level=1, N=10)
    z, J, relj, _ = h0_jacobian(m, T, 7)
    report("6 Jacobian: pullback (dz/dx)^T v against autograd (relative, float32 storage)", relj, 1e-6)
    Ec, Fc = predict(m, dict(T, h0z=z, h0J=J), False)
    El, Fl = predict(m, T, False)
    report("6 cached vs live: energy (eV / atom)", abs(float(Ec - El)) / 10, 1e-6)
    report("6 cached vs live: forces (relative)", float((Fc - Fl).norm() / Fl.norm()), 1e-5)
    report("6 live predict vs energy_forces (relative)", float((Fl - Fo).norm() / Fo.norm()), 1e-12)

    # checkpoint round trip (the training's format) and a mismatched trunk
    tmp = Path(os.environ.get("ICTD_CHARGE_LOCK_REPORT_DIR", "/tmp")) / f"h0_check_{os.getpid()}"
    tmp.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=m.state_dict(), config=m.config, dtype="float64", trunk=m.trunk_state()), tmp / "h0.pt")
    m2, _ = load_short(tmp / "h0.pt")
    E2 = m2.energy(x, cell, Z, level=1)
    report("7 load_short round trip: energy (eV)", abs(float(E2 - E)), 1e-9)
    report("7 load_short: no parameter trainable, trunk frozen (1 = wrong)",
           0 if not any(p.requires_grad for p in m2.parameters()) and not any(
               p.requires_grad for p in m2.trunk.decoder.parameters()) else 1, 0)
    other = h0t.H0Trunk(dict(SPEC, cutoff_A=7.2), source=dict(path="random", sha256="0" * 64))
    try:
        ShortRange("h0", F=16, layers=2, levels=2, h0=dict(trunk.config(), rank=8)).double().attach_trunk(other)
        refused = False
    except ValueError:
        refused = True
    report("8 a trunk of another spec refused (1 = accepted)", 0 if refused else 1, 0)
    t2 = h0t.H0Trunk(SPEC, source=dict(path="random", sha256="1" * 64))
    try:
        ShortRange("h0", F=16, layers=2, levels=2, h0=dict(trunk.config(), rank=8)).double().attach_trunk(t2)
        refused = False
    except ValueError:
        refused = True
    report("8 a trunk from another checkpoint refused (1 = accepted)", 0 if refused else 1, 0)
    try:
        ShortRange("h0", F=16, layers=2, levels=2,
                   h0=dict(trunk.config(), rank=8, code_sha256="0" * 64)).double().attach_trunk(trunk)
        refused = False
    except ValueError:
        refused = True
    report("8 a trunk whose decoder code differs from the head's (code_sha256) refused (1 = accepted)",
           0 if refused else 1, 0)

    # 9 the edge convention: the runtime graph (lock.plane_graph -> geometry_node_invariant_features_graph)
    # against the decoder's own scope path (the H0 training's topology: every (i, j, shift) within the
    # environment cutoff, both directions, the self loops (i, i, 0) included)
    dec = trunk.decoder
    shifts = torch.tensor([(a, b, 0) for a in range(-2, 3) for b in range(-2, 3)], dtype=torch.long)
    D = x[None, None] + (shifts.double() @ cell)[:, None, None] - x[None, :, None]   # x_j + s - x_i
    k, ii, jj = torch.where(D.norm(dim=-1) <= trunk.rc)
    scope = set()
    for a_, b_, s_ in zip(ii.tolist(), jj.tolist(), shifts[k].tolist()):
        scope.add((a_, b_, tuple(s_)))
        scope.add((b_, a_, tuple(-u for u in s_)))
    sample = dict(pos=x, Z=Z, cell=cell, periodic=True, pbc=True, cell_shifts=[tuple(u) for u in shifts.tolist()])
    with torch.no_grad():
        feat = dec.backbone(sample, torch.device("cpu"), torch.float64, edge_scope=scope, node_invariants_only=True)
        out = [dec.backbone_node_adapter(feat["node_attr"])]
        for l, p_, w in trunk.layout:
            b = feat["node_equiv_o3_reference"][(l, p_)]
            tr, tc = torch.triu_indices(w, w)
            out.append((torch.bmm(b, b.transpose(1, 2)) / (2 * l + 1))[:, tr, tc])
        fs = torch.cat(out, 1)
        f0 = trunk.features(x, cell, Z, "vesin_torch_cell_list")
    report("9 features: runtime graph against the decoder's scope path (relative)", rel(f0, fs), 1e-10)

    # 10 bases: an H0 checkpoint (float32, with its serialized bases) read into a float64 trunk; refusals
    t32 = h0t.H0Trunk(dict(SPEC, dtype="float32"), source=dict(path="random", sha256="0" * 64))
    with torch.no_grad():
        for p32, p64 in zip(t32.decoder.parameters(), trunk.decoder.parameters()):
            p32.copy_(p64.to(p32.dtype))
    pre = "geometry_model."
    ck = dict(model={pre + k_: v_ for k_, v_ in t32.decoder.state_dict().items()},
              basis_reference={pre + k_: v_ for k_, v_ in t32.bases.items()}, receipt=SIGNS)
    torch.save(ck, tmp / "h0ck.pt")
    t64 = h0t.H0Trunk.from_h0_checkpoint(tmp / "h0ck.pt", SPEC)
    with torch.no_grad():
        f32 = t32.features(x, cell, Z, "vesin_torch_cell_list").double()
        f64 = t64.features(x, cell, Z, "vesin_torch_cell_list")
    ok = (t64.source["bases_checked"] == len(t32.bases) > 0 and f64.dtype == torch.float64
          and next(t64.decoder.parameters()).dtype == torch.float64)
    report("10 float64 trunk of a float32 checkpoint: bases checked, float64 (1 = wrong)", 0 if ok else 1, 0)
    report("10 float64 trunk of a float32 checkpoint: features against the float32 trunk (relative)",
           rel(f64, f32), 1e-4)
    name = sorted(t32.bases)[len(t32.bases) // 2]
    torch.save(dict(ck, basis_reference=dict(ck["basis_reference"], **{pre + name: -t32.bases[name]})),
               tmp / "h0bad.pt")
    torch.save(dict(model=ck["model"], receipt=SIGNS), tmp / "h0nobases.pt")
    refusals = 0
    for path_, err in ((tmp / "h0bad.pt", RuntimeError), (tmp / "h0nobases.pt", ValueError)):
        try:
            h0t.H0Trunk.from_h0_checkpoint(path_, SPEC)
        except err as e:
            refusals += "bas" in str(e) and "sign convention" not in str(e)
    for signs in ({}, dict(ao_convention="another")):  # an H0 from before the orbital signs were corrected names none
        torch.save(dict(ck, receipt=signs), tmp / "h0signs.pt")
        try:
            h0t.H0Trunk.from_h0_checkpoint(tmp / "h0signs.pt", SPEC)
            refused = 0
        except ValueError as err:
            refused = int("sign convention" in str(err))
        report(f"10 an H0 checkpoint with the orbital signs {signs or 'not named'} refused (1 = accepted)", 1 - refused, 0)
    st = m.trunk_state()                              # float64 bases (named as the float64 decoder's buffers)
    name = sorted(st["bases"])[len(st["bases"]) // 2]
    bad = dict(st, bases=dict(st["bases"], **{name: -st["bases"][name]}))
    ptrs = {k_: v_.data_ptr() for k_, v_ in m.trunk.decoder.named_buffers(remove_duplicate=False)}
    count = {}
    for k_ in st["bases"]:
        count[ptrs[k_]] = count.get(ptrs[k_], 0) + 1
    lone = sorted(k_ for k_ in st["bases"] if count[ptrs[k_]] == 1)       # a basis with no alias
    short = dict(st, bases={k_: v_ for k_, v_ in st["bases"].items() if k_ != lone[len(lone) // 2]})
    for i_, tst in enumerate((bad, dict(st, bases=None), short)):  # flipped; none saved, source gone; one missing
        torch.save(dict(model=m.state_dict(), config=m.config, dtype="float64", trunk=tst), tmp / f"h0r{i_}.pt")
        try:
            load_short(tmp / f"h0r{i_}.pt")
        except RuntimeError:
            refusals += 1
    report("10 refused: a flipped basis, a checkpoint without bases; load_short: a flipped basis, no bases, "
           "one basis missing (refusals of 5)", 5 - refusals, 0)
    seen, dedup = set(), {}
    for k_ in sorted(st["bases"]):                    # one name per shared tensor, as named_buffers() lists them
        if ptrs[k_] not in seen:
            seen.add(ptrs[k_])
            dedup[k_] = st["bases"][k_]
    report("10 the float64 trunk shares tensors between modules (names - tensors > 0, else the next check is void)",
           0 if len(dedup) < len(st["bases"]) else 1, 0)
    torch.save(dict(model=m.state_dict(), config=m.config, dtype="float64", trunk=dict(st, bases=dedup)),
               tmp / "h0dedup.pt")
    try:
        md_, _ = load_short(tmp / "h0dedup.pt")
        ok = md_.trunk.source["bases_checked"] == len(dedup)
    except RuntimeError:
        ok = False
    report("10 a reference with one name per shared tensor accepted, aliases covered (1 = refused)", 0 if ok else 1, 0)

    # 11 the base map: the head's z and dz/dx are leading columns of the base's, scaled (not whitened)
    T1 = dict(T)
    bm = h0_base_map(trunk, "vesin_torch_cell_list", [T1], 8)
    K = 5
    base = (bm["mean"], bm["scale"], bm["proj"])
    m5 = ShortRange("h0", F=16, layers=2, levels=2, e_ref=[-3., -2.5], h0=dict(trunk.config(), rank=K)).double()
    m5.attach_trunk(trunk)
    zb, Jb, _, _ = h0_jacobian(m5, T1, 7, base)
    worst = 0.
    for wh in ("yes", "no"):
        tk = h0_columns(bm["ev"], K, wh)
        m5.set_feature_map(bm["mean"], bm["scale"], bm["proj"][:, :K] * tk)
        z5, J5, _, _ = h0_jacobian(m5, T1, 7)
        tz = tk.float()
        worst = max(worst, rel(z5.double(), (zb[:, :K] * tz).double()), rel(J5.double(), (Jb[..., :K] * tz).double()))
    report("11 base map: the head's z and dz/dx against the base's leading columns, scaled (whitened or not; "
           "relative)", worst, 1e-6)
    ev_ = torch.tensor([4., 1., .25])
    ok = (torch.equal(h0_columns(ev_, 2, "yes"), torch.ones(2, dtype=torch.float64))
          and torch.allclose(h0_columns(ev_, 3, "no"), torch.tensor([1., .5, .25], dtype=torch.float64)))
    report("11 column scales: ones whitened, sqrt(ev / ev0) not (1 = wrong)", 0 if ok else 1, 0)
    ident = h0_trunk_identity(trunk)
    k0 = h0_cache_key(ident, base, T1)
    k1 = h0_cache_key(h0_trunk_identity(t2), base, T1)
    k2 = h0_cache_key(ident, (bm["mean"], bm["scale"] * 2, bm["proj"]), T1)
    report("11 cache keys differ for another trunk or map (1 = equal)", 0 if len({k0, k1, k2}) == 3 else 1, 0)

    # 12 the norm of the H0 (spec['norm']): an RMS-norm ('hybrid') checkpoint read with the default spec (its
    # manifest decides), one without a manifest norm read as 'graph' (and refused: other parameters), locality
    torch.manual_seed(5)
    th = h0t.H0Trunk(dict(SPEC, norm="hybrid", dtype="float32"), source=dict(path="random", sha256="0" * 64))
    with torch.no_grad():
        for p in th.decoder.parameters():
            if p.is_floating_point():
                p.add_(.05 * torch.randn_like(p))
    kinds = [type(mod).__name__ for mod in th.decoder.modules()]
    affine = [mod.channel_affine for mod in th.decoder.modules() if type(mod).__name__ == "_ReferenceCarrierRMSNorm"]
    report("12 'hybrid' trunk: 6 RMS norms with per-channel scales, no graph norm (1 = wrong)",
           0 if len(affine) == 6 and all(affine) and "_ReferenceCarrierGraphNorm" not in kinds else 1, 0)
    ckh = dict(model={pre + k_: v_ for k_, v_ in th.decoder.state_dict().items()},
               basis_reference={pre + k_: v_ for k_, v_ in th.bases.items()}, manifest=dict(SIGNS, norm="hybrid"))
    torch.save(ckh, tmp / "h0hyb.pt")
    tl = h0t.H0Trunk.from_h0_checkpoint(tmp / "h0hyb.pt", SPEC)          # SPEC's norm None: the checkpoint's
    with torch.no_grad():
        fh32 = th.features(x, cell, Z, "vesin_torch_cell_list").double()
        fh64 = tl.features(x, cell, Z, "vesin_torch_cell_list")
    report("12 an RMS-norm checkpoint read with the default spec: norm 'hybrid', float64 (1 = wrong)",
           0 if tl.spec["norm"] == "hybrid" and fh64.dtype == torch.float64 else 1, 0)
    report("12 the same: features against the float32 trunk (relative)", rel(fh64, fh32), 1e-4)
    torch.save(dict(ckh, manifest=SIGNS), tmp / "h0hyb_nonorm.pt")
    try:
        h0t.H0Trunk.from_h0_checkpoint(tmp / "h0hyb_nonorm.pt", SPEC)
        refused = False
    except RuntimeError:
        refused = True
    report("12 an RMS-norm state without a manifest norm (read as 'graph') refused (1 = accepted)",
           0 if refused else 1, 0)
    try:
        h0t.H0Trunk.from_h0_checkpoint(tmp / "h0hyb.pt", dict(SPEC, norm="graph"))
        refused = False
    except ValueError:
        refused = True
    report("12 an explicit spec norm other than the checkpoint's refused (1 = accepted)", 0 if refused else 1, 0)
    try:
        te = h0t.H0Trunk.from_h0_checkpoint(tmp / "h0hyb.pt", dict(SPEC, norm="hybrid"))
        with torch.no_grad():
            ok = torch.equal(te.features(x, cell, Z, "vesin_torch_cell_list"), fh64)
    except (ValueError, RuntimeError):
        ok = False
    report("12 an explicit spec norm equal to the checkpoint's accepted, same features (1 = wrong)", 0 if ok else 1, 0)
    try:
        ShortRange("h0", F=16, layers=2, levels=2,
                   h0=dict(tl.config(), spec=dict(tl.spec, norm="graph"), rank=8)).double().attach_trunk(tl)
        refused = False
    except ValueError:
        refused = True
    report("12 a head recorded on a 'graph' trunk, otherwise this 'hybrid' one, refused (1 = accepted)",
           0 if refused else 1, 0)
    legacy = dict(trunk.config(), spec={k_: v_ for k_, v_ in trunk.spec.items() if k_ != "norm"})
    try:
        ShortRange("h0", F=16, layers=2, levels=2, h0=dict(legacy, rank=8)).double().attach_trunk(trunk)
        ok = True
    except ValueError:
        ok = False
    report("12 a head whose spec has no 'norm' (older) taken as 'graph' (1 = refused)", 0 if ok else 1, 0)
    try:
        ShortRange("h0", F=16, layers=2, levels=2,
                   h0=dict(tl.config(), spec={k_: v_ for k_, v_ in tl.spec.items() if k_ != "norm"},
                           rank=8)).double().attach_trunk(tl)
        refused = False
    except ValueError:
        refused = True
    report("12 the same older head on a 'hybrid' trunk refused (1 = accepted)", 0 if refused else 1, 0)
    # the cutoff is the checkpoint's as well: an H0 of 7.2 + 0.5 A read with the default spec (8 + 0.5 A)
    t7 = h0t.H0Trunk(dict(SPEC, norm="hybrid", cutoff_A=7.2), source=dict(path="random", sha256="0" * 64))
    ck7 = dict(model={pre + k_: v_ for k_, v_ in t7.decoder.state_dict().items()},
               basis_reference={pre + k_: v_ for k_, v_ in t7.bases.items()},
               manifest=dict(SIGNS, norm="hybrid", cutoff_A=7.2, skin_A=.5))
    torch.save(ck7, tmp / "h0c7.pt")
    r7 = h0t.H0Trunk.from_h0_checkpoint(tmp / "h0c7.pt", SPEC)
    with torch.no_grad():
        f7, g7 = (t_.features(x, cell, Z, "vesin_torch_cell_list") for t_ in (t7, r7))
    report("12 an H0 of 7.2 + 0.5 A read with the default spec: cutoff (A) off by", abs(r7.rc - 7.7), 1e-12)
    report("12 the same: features against the trunk saved (relative)", rel(g7, f7), 1e-12)
    refused = 0
    for bad in (dict(cutoff_A=6.), dict(skin_A=.6)):
        try:
            h0t.H0Trunk.from_h0_checkpoint(tmp / "h0c7.pt", dict(SPEC, **bad))
        except ValueError as err:
            refused += "was trained with" in str(err)
    report("12 an explicit cutoff or skin other than the checkpoint's refused (accepted)", 2 - refused, 0)
    # locality: an atom added beyond the environment cutoff (above the slab) leaves the others' features alone
    # with the RMS norms; the graph norm's whole-graph statistics move them
    far = torch.cat([x, torch.tensor([[1., 2., float(x[:, 2].max()) + tl.rc + .3]], dtype=x.dtype)])
    Zf = torch.cat([Z, Z[:1]])
    moved = {}
    for nm, tk_ in (("hybrid", tl), ("graph", trunk)):
        with torch.no_grad():
            moved[nm] = rel(tk_.features(far, cell, Zf, "vesin_torch_cell_list")[:len(x)],
                            tk_.features(x, cell, Z, "vesin_torch_cell_list"))
    report("12 locality, 'hybrid': features of the slab with an atom added beyond the cutoff (relative)",
           moved["hybrid"], 1e-12)
    report("12 locality, 'graph' (control: whole-graph statistics move them; relative)", moved["graph"], 1., low=1e-8)


def _write_report(name):
    out = os.environ.get("ICTD_CHARGE_LOCK_REPORT_DIR")
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / f"{name}.json").write_text(json.dumps(RESULTS, indent=1))


def test_charge_lock_h0():
    RESULTS.clear()
    run_checks()
    _write_report("charge_lock_h0")
    bad = {k: v for k, v in RESULTS.items() if not v["ok"]}
    assert not bad, "failed checks: " + json.dumps(bad, indent=1)


if __name__ == "__main__":
    run_checks()
    _write_report("charge_lock_h0")
