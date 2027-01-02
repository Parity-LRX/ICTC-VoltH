"""The neutral DFT Hamiltonian H0(R) of any material: training of the H0 network on the frames of the materials named on
the command line.

The network: Reference backbone + direct head + residual operator head. By default its norm is 'shared' (one RMS per row), the
messages to the atoms fade from 0.8 x cutoff to cutoff + skin, and both Gaussian grids of the distance reach cutoff + skin with one
spacing at every cutoff (gaussians(); 128 and 64 of them at 8 A + 0.5 A). AdamW, clip 10 per family, linear warm-up, one frame per update, every frame once per epoch in a seeded order.
Nothing about a material is written here: elements, shells per l, orbitals per atom, SOC, atoms, cells and atom pairs come from the
data. --cutoff is any distance the labels reach: labels that go further are cut there, and the log says how much of H that leaves
out ('cut' of the 'checks', 'labels' and 'labels_cut' events).

Loss: by default --blocks shell blocks per update (a number, or a share of each frame's), drawn anew each time and weighted so
that their mean is the loss over all matrix elements within the cutoff (Drawn); --loss full takes them all. The scores always take them all.
Learning rate: after the warm-up it is halved whenever the smoothed held-out MSE stops falling (Plateau: in epochs, or
with --plateau-updates in updates, for sets of many frames; --factor for smaller steps than one half); --schedule cosine
goes down to the floor by the end instead.

Data (--root, docs/DATA_FORMAT.md): tables/detail/<id>.json 'meta' (material, split, soc), tables/arrays/<id>.npz (x, c,
Z), operators8/<id>.npz (H0 in gate-aligned eV, one of each Hermitian pair of blocks; qn = l, zeta, m of every orbital).
The split is read from the metadata before any array is opened; frames that are neither 'train' nor 'validation' are
refused in read(), whoever asks.

The network predicts spinor blocks (local order: all orbitals up, then all down). Labels without SOC enter the loss as H
times the identity in spin; the scores then compare the spin-independent part (uu + dd) / 2 with H, and give the
rest, which a reader drops, as 'spin_rest'.

The blocks on the atoms are decoded from edges without a direction, which hold no carrier above the trunk's largest l
(--trunk-lmax); shells may need some (with f and the default, 4: ranks 5 and 6). Sums over the neighbours give those (--onsite-sums, on by default;
ictc_volth/models/onsite_neighbour_sums.py); which ones follows from the shells, and where none is missing nothing is added.
The labels' blocks on the atoms are looked at for parts that neither has, as magnetism would give (--onsite-rest).

Checks at the start. On every frame: H(j, i, -R)^H = H(i, j, R) of the label, and that its pairs are those within the
cutoff. On --check-frames of them, evenly spread, and on every frame with a pair of elements that none before it had (see
symmetry() and check()): the map of the sampled loss against the decoder, all blocks; the same of the prediction; H
of a rotated and inverted frame against the rotated H, with the orbital rotations made from scipy's harmonics (ABACUS order
and signs), not from the decoder; on the first frame that passes also the fast kernels (eager O3-HP) against the plain
path, loss and gradient.
With another norm than 'shared' every frame is rotated: a frame with exact symmetries fails, and passes with its atoms moved
by .1 A; one of so few atoms that this leaves symmetries (one or two per cell) needs a frame with the same elements that
passes. Such frames are left out of the loss and of the scores (--keep-symmetric: not), and named in the log and in the
manifest ('symmetric_ids').

Memory: with the sampled loss a frame holds its label, 4 n^2 bytes per directed pair without SOC and 32 n^2 with (n = Layout.n:
for every l up to 3 the most shells any element has, at least one, times 2l + 1, summed; n = 27: 3 and 23 kB), and some 1 to
2 kB per pair besides; at the start one frame at a time takes several times that, as every frame does with --loss full.
--labels-in memory keeps the labels in main memory, for sets that do not fit on the GPU.

Files in --out, written once all checks have passed: log.jsonl, manifest.json, last.pt and best.pt (validation RMSE,
that of the training frames if nothing is held out: the receipt says which) every --score-every epochs, final.pt at
the end. A run that goes on from last.pt is the uninterrupted one bit for bit on the CPU, to rounding on a GPU. They
are read by charge_lock.h0_trunk.H0Trunk.from_h0_checkpoint ('model' with the decoder under 'geometry_model.',
'basis_reference', 'manifest') and by short_training.h0_training_ids ('structure_ids'); the manifest's 'model_config'
holds what differs from the default configuration."""
import argparse
import dataclasses
import hashlib
import importlib
import json
import math
import os
import random
import shutil
import time
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

SCALE = .0025                                               # eV: the loss is (RMSE / SCALE)^2
PEAK, FLOOR = dict(geometry=2.e-3, operator=2.e-3), 1.e-6   # learning rates: backbone and direct head; residual head
NORM, NODE_FADE, WHOLE_GRIDS = "shared", .8, True           # the network's defaults
ONSITE = .5                                                 # A, and the spacing of the Gaussians of the on-site neighbour sums
GRIDS = (128, 64), 8.5                                      # its Gaussians (radial filters, first pair row) up to this distance, A
BLOCKS = 8192                                               # shell blocks per update of the sampled loss; the least that a share draws
WARMUP, CLIP = .1, 10.
AO = "abacus-signed-real-v2"                                # sign convention of the ABACUS orbitals in the labels
SPLITS = ("train", "validation")
LMAX = 3                                                    # the network's shells: s, p, d, f
TABLES = ("mid_widths", "final_node_widths", "final_edge_widths")                     # what --widths may set
TRUNK_LMAX = 4                                              # the registered trunk's largest l (--trunk-lmax)
DATA = "abacus-local-8-v1"                                  # version of the operators8 files
TOL, SHAKE = 1.e-4, .1                                      # relative error of a frame that transforms rightly; A
MOVES = dict(rotation=((.5, .3, .7), False), inversion=((0., 0., 0.), True))          # axis times angle, inverted or not


def api(package):
    """The code of the network. Its decoder must know the signs of the ABACUS orbitals (older copies do not)."""
    m = lambda name: importlib.import_module(f"{package}.{name}")  # noqa: E731
    if getattr(m("backends.ictd_orbital"), "ABACUS_AO_CONVENTION", None) != AO:
        raise ImportError(f"{package} decodes orbitals in another sign convention than the labels ({AO})")
    try:
        hp = m("models.hp_runtime")
    except ModuleNotFoundError as err:                      # an older copy without them, not a dependency that is missing
        if err.name != f"{package}.models.hp_runtime":
            raise
        hp = None
    try:
        onsite = m("models.onsite_neighbour_sums")
    except ModuleNotFoundError as err:                      # an older copy
        if err.name != f"{package}.models.onsite_neighbour_sums":
            raise
        onsite = None
    root = Path(m("models").__file__).resolve().parents[1]
    sha = hashlib.sha256()
    for f in sorted(root.rglob("*.py")):
        sha.update(str(f.relative_to(root)).encode() + f.read_bytes())
    return SimpleNamespace(name=package, sha256=sha.hexdigest(), hp=hp, onsite=onsite, schema=m("data.schema"),
                           m_order=m("data.abacus.basis").abacus_m_order,
                           config=m("models.bi2te3_reference_f_model_config").bi2te3_reference_f_model_config,
                           decoder=m("models.mpnn_hamiltonian").HamiltonianMPNN,
                           cast=m("models.precision").cast_module_scientific_precision,
                           readouts=m("models.general_operator_readout").GeneralHamiltonianOperatorReadouts,
                           bundle=m("models.equilibrium_hamiltonian_bundle").SharedReferenceEquilibriumHamiltonian)


# data ---------------------------------------------------------------------------------------------------------------
def metadata(root, materials):
    """id -> meta of the frames of these materials (no array is opened)."""
    out = {}
    for p in sorted((Path(root) / "tables" / "detail").glob("*.json")):
        m = json.loads(p.read_text()).get("meta") or {}
        if m.get("material") is None:
            raise ValueError(f"{p}: no 'material' in its metadata")
        if m["material"] in materials:
            if m.get("split") is None or m.get("soc") is None:
                raise ValueError(f"{p}: no 'split' or 'soc' in its metadata")
            out[p.stem] = m
    missing = set(materials) - {m["material"] for m in out.values()}
    if missing:
        raise ValueError(f"no frames of {sorted(missing)} in {root}")
    return out


def choose(root, metas, train=None, holdout=None, soc=None):
    """The training and held-out ids: the metadata's splits, or the ids asked for (never of another split)."""
    if soc is not None:
        metas = {k: m for k, m in metas.items() if bool(m["soc"]) == soc}
    ids = {s: [k for k, m in metas.items() if m["split"] == s] for s in SPLITS}
    held = list(ids["validation"] if holdout is None else holdout)
    train = [k for k in ids["train"] if k not in held] if train is None else list(train)
    for k in train + held:
        if k not in metas:
            raise ValueError(f"{k} is not a frame of the chosen materials")
        refuse(k, metas[k])
    if not train or len(set(train + held)) != len(train + held):
        raise ValueError("no training frames, or a frame named twice")
    if len({bool(metas[k]["soc"]) for k in train + held}) != 1:
        raise ValueError("frames with and without SOC: one network has one H0 per geometry; choose with --soc")
    lost = [k for k in train + held if not (Path(root) / "operators8" / f"{k}.npz").is_file()]
    if lost:
        raise FileNotFoundError(f"no operators8 file of {lost}: name the frames to use with --train-ids / --holdout")
    return train, held


def refuse(key, meta):
    if meta["split"] not in SPLITS:
        raise PermissionError(f"{key} is a '{meta['split']}' frame: sealed")


def orbitals(root, key, meta):
    """Z, soc and the orbitals (l, zeta, m) of every atom."""
    refuse(key, meta)
    with np.load(Path(root) / "tables" / "arrays" / f"{key}.npz") as a, np.load(Path(root) / "operators8" / f"{key}.npz") as h:
        spin, w, qn = int(h["spin"]), h["widths"], h["qn"]
        if "version" not in h.files or str(h["version"]) != DATA:
            raise ValueError(f"{key}: operators8 is not of version {DATA}")
        if str(h["id"]) != key or spin != 1 + bool(meta["soc"]) or len(w) != len(a["Z"]) or len(qn) != w.sum():
            raise ValueError(f"{key}: operators8 does not belong to its metadata")
        return a["Z"].tolist(), spin == 2, [list(map(tuple, q.tolist())) for q in np.split(qn, np.cumsum(w)[:-1])]


class Layout:
    """Shells per element, and one frame of orbital slots (l, zeta, m) that holds every element: the network's."""

    def __init__(self, atoms, m_order):
        """atoms: (Z, [(l, zeta, m), ...]) of every atom of every frame."""
        self.shells = {}
        for z, qn in atoms:
            count = [max([n for l, n, _ in qn if l == k], default=0) for k in range(LMAX + 1)]
            if qn != [(l, n, m) for l in range(LMAX + 1) for n in range(1, count[l] + 1) for m in m_order(l)]:
                raise ValueError(f"element {z}: orbitals not in the order l <= {LMAX}, zeta, m = 0, 1, -1, ...")
            if self.shells.setdefault(int(z), count) != count:
                raise ValueError(f"element {z} has two basis sets: {self.shells[int(z)]} and {count}: not one head")
        self.species, self.m_order = sorted(self.shells), m_order
        self.mult = [max(1, *(s[l] for s in self.shells.values())) for l in range(LMAX + 1)]   # the head wants >= 1
        slot = {}
        for l in range(LMAX + 1):
            for n in range(1, self.mult[l] + 1):
                for m in m_order(l):
                    slot[l, n, m] = len(slot)
        self.n = len(slot)                                  # orbitals of one spin
        self.start = {(l, n): slot[l, n, 0] for l, n, m in slot if m == 0}
        self.slots = {z: torch.tensor([slot[l, n, m] for l in range(LMAX + 1) for n in range(1, s[l] + 1) for m in m_order(l)])
                      for z, s in self.shells.items()}

    def spinor(self, z):
        return torch.cat((self.slots[z], self.slots[z] + self.n))

    def spin_block(self, shell):
        """The slots of a shell (l, zeta), up and then down."""
        a = self.start[shell] + torch.arange(2 * shell[0] + 1)
        return torch.cat((a, a + self.n))


def neighbours(x, c, rc):
    """Every (i, j, T) with |x_j + T c - x_i| <= rc, self (T = 0) included; any cell, x need not lie in it."""
    f = x @ torch.linalg.inv(c)
    span, height = f.max(0).values - f.min(0).values, 1. / torch.linalg.inv(c).norm(dim=0)
    n = torch.floor(rc / height + span).long().tolist()
    T = torch.cartesian_prod(*(torch.arange(-k, k + 1) for k in n)).reshape(-1, 3)
    d = x[None, None] + (T.to(x) @ c)[:, None, None] - x[None, :, None]
    k, i, j = torch.where(d.norm(dim=-1) <= rc)
    return i, j, T[k], [tuple(t) for t in T.tolist()]


def read(root, key, meta, layout, rc):
    """A frame: geometry, all directed pairs (i, j, T) within rc and the labels (pairs, 2n, 2n) in the layout's spinor slots. cut:
    what the labels hold beyond rc, or None."""
    refuse(key, meta)
    with np.load(Path(root) / "tables" / "arrays" / f"{key}.npz") as a:
        x, c, Z = torch.tensor(a["x"]).double(), torch.tensor(a["c"]).double(), a["Z"].tolist()
    with np.load(Path(root) / "operators8" / f"{key}.npz") as h:
        spin, H, w, start = int(h["spin"]), h["H0"], h["widths"], h["start"]
        i, j, T = (torch.tensor(h[k]).long() for k in ("i", "j", "shift"))
    if not np.array_equal(np.diff(start), w[i] * w[j]) or len(H) != start[-1] * spin**2 or not np.isfinite(H).all():
        raise ValueError(f"{key}: bad blocks")
    Y = torch.zeros(len(i), 2 * layout.n, 2 * layout.n, dtype=torch.complex64)
    zi, zj = (torch.tensor(Z)[u] for u in (i, j))
    for a in layout.species:
        for b in layout.species:
            e = torch.where((zi == a) & (zj == b))[0]
            if not len(e):
                continue
            na, nb = len(layout.slots[a]) * spin, len(layout.slots[b]) * spin
            B = torch.tensor(H[start[e.numpy()][:, None] * spin**2 + np.arange(na * nb)]).reshape(-1, na, nb).to(Y.dtype)
            for s in range(3 - spin):                       # without SOC: the same block for up and for down
                r, q = (layout.spinor(z) if spin == 2 else layout.slots[z] + s * layout.n for z in (a, b))
                Y[e[:, None, None], r[None, :, None], q[None, None, :]] = B
    # the partner (j, i, -T) of every pair: stored as well (then it must agree) or made here
    have = {k: n for n, k in enumerate(pair_keys(i, j, T))}
    back = pair_keys(j, i, -T)
    add = torch.tensor([n for n, k in enumerate(back) if k not in have], dtype=torch.long)
    i, j, T = torch.cat((i, j[add])), torch.cat((j, i[add])), torch.cat((T, -T[add]))
    Y = torch.cat((Y, Y[add].mH))
    keys = pair_keys(i, j, T)
    index = {k: n for n, k in enumerate(keys)}
    rev = torch.tensor([index[k] for k in pair_keys(j, i, -T)])
    lack = float((Y - Y[rev].mH).abs().max())
    near = set(pair_keys(*neighbours(x, c, rc - 1.e-6)[:3]))
    if len(index) != len(keys) or not near <= set(index):
        raise ValueError(f"{key}: the labels' pairs are not the pairs within {rc} A ({len(near)} pairs, {len(index)} labels)")
    if lack > 1.e-5:
        raise ValueError(f"{key}: H(j, i, -R)^H differs from H(i, j, R) by {lack:.1e} eV")
    d = (x[j] + T.to(x) @ c - x[i]).norm(dim=-1)
    far, cut = torch.maximum(d, d[rev]) > rc + 1.e-6, None  # a pair and its partner go together
    if far.any():
        power, off = Y.abs().square().sum((1, 2)).double(), d > 1.e-6
        cut = dict(pairs=int(far.sum()), of=len(far), largest_eV=float(Y[far].abs().max()),
                   share_of_norm=float((power[far].sum() / power.sum()).sqrt()),
                   share_of_offsite_norm=float((power[far].sum() / power[off].sum()).sqrt()))
        new = (~far).cumsum(0) - 1
        i, j, T, Y, rev = i[~far], j[~far], T[~far], Y[~far], new[rev[~far]]
    return SimpleNamespace(key=key, soc=spin == 2, x=x, c=c, Z=Z, i=i, j=j, T=T, rev=rev, Y=Y, lack=lack, cut=cut)


def pair_keys(i, j, T):
    return list(zip(i.tolist(), j.tolist(), map(tuple, T.tolist())))


# network ------------------------------------------------------------------------------------------------------------
def gaussians(reach):
    """The numbers of Gaussians of the two grids that end at `reach` (A), spaced as those of the 8 A + 0.5 A network."""
    count, end = GRIDS
    return tuple(max(2, 1 + round((k - 1) * reach / end)) for k in count)


def channel_tables(widths):
    """--widths as the package takes it: table -> carrier "l,parity" -> channels. A table names all of its carriers (the package
    refuses others: the set of carriers is no matter of size); tables left out keep the registered numbers."""
    if not isinstance(widths, dict) or not widths or set(widths) - set(TABLES):
        raise ValueError(f"widths: some of {TABLES}, not {sorted(widths) if isinstance(widths, dict) else widths!r}")
    out = {}
    for name, table in widths.items():
        if not isinstance(table, dict) or not table or any(type(w) is not int or w < 1 for w in table.values()):
            raise ValueError(f"widths, {name}: whole numbers of channels from 1, by carrier")
        keys = [tuple(int(u) for u in k.split(",")) for k in table]
        if any(len(k) != 2 or k[0] < 0 or k[1] not in (-1, 1) for k in keys) or len(set(keys)) != len(keys):
            raise ValueError(f"widths, {name}: carriers are 'l,1' or 'l,-1', each once, not {sorted(table)}")
        out[name] = {f"{l},{p}": w for (l, p), w in sorted(zip(keys, table.values()))}
    return out


def network_spec(layout, cutoff=8., skin=.5, tier="full", norm=NORM, threads=4, node_fade=NODE_FADE, whole_grids=WHOLE_GRIDS, widths=None,
                 onsite_sums=ONSITE, trunk_lmax=TRUNK_LMAX):
    """What the network is built from. model_config: the entries in which it differs from the registered configuration (so none of
    the options that are off: the networks of before them have none). onsite_sums: spacing of the Gaussians (A) of the sums over the
    neighbours that give the blocks on the atoms what the trunk's self loops cannot hold; None: none. trunk_lmax: the largest l of
    the trunk's bond harmonics and features."""
    more, contract = {}, "authoritative-parity"
    if node_fade is not None:
        more["ictd_fusion_node_message_transition_fraction"] = float(node_fade)
    if whole_grids:
        more["ictd_fusion_radial_grids_to_environment"] = True
        count = gaussians(float(cutoff) + float(skin))
        if count != GRIDS[0]:                               # the layout that takes other numbers
            contract = "scalable"
            more.update(radial_basis=count[0], ictd_fusion_distance_basis=count[1])
    if isinstance(trunk_lmax, bool) or int(trunk_lmax) != trunk_lmax or not 1 <= trunk_lmax <= 11:
        raise ValueError(f"trunk_lmax: a whole number from 1 to 11, not {trunk_lmax!r}")
    if trunk_lmax != TRUNK_LMAX:
        contract = "scalable"
        more["backbone_max_l"] = int(trunk_lmax)
    if widths is not None:                                  # channels other than the registered ones
        contract, tables = "scalable", channel_tables(widths)
        more["reference_layout_width_overrides"] = tables
        if "final_edge_widths" in tables:                   # the head's interface: the widest carrier of every l
            edge = {}
            for k, w in tables["final_edge_widths"].items():
                l = int(k.split(",")[0])
                edge[l] = max(w, edge.get(l, 0))
            if sorted(edge) != list(range(len(edge))):
                raise ValueError(f"widths, final_edge_widths: every l from 0, not {sorted(edge)}")
            more["ictd_fusion_final_edge_multiplicities"] = [edge[l] for l in sorted(edge)]
    if isinstance(onsite_sums, bool):
        raise ValueError("onsite_sums: the spacing of the Gaussians in A, or None")
    sums = {} if onsite_sums is None else dict(onsite_sums=dict(
        spacing_A=float(onsite_sums), shells={str(z): list(s) for z, s in sorted(layout.shells.items())}))
    return dict(cutoff_A=float(cutoff), skin_A=float(skin), tier=tier, norm=norm, layout=contract, **sums,
                build_threads=threads,                      # the bases' signs depend on LAPACK's threads (h0_trunk)
                model_config=dict(species_list=layout.species, head_shell_max_multiplicity=max(layout.mult),
                                  ictd_fusion_reference_shell_multiplicities=list(layout.mult), **more))


def build(A, spec, device, seed):
    """The network for any elements and shells."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    threads = torch.get_num_threads()
    torch.set_num_threads(spec["build_threads"])
    try:
        cfg = A.config("reference", cutoff_angstrom=spec["cutoff_A"], environment_skin_angstrom=spec["skin_A"],
                       capacity_tier=spec["tier"], layout_contract=spec["layout"])
        cfg.update(spec["model_config"], equivariant_norm=spec["norm"])
        decoder = A.decoder(**cfg)
        asked, has = cfg.get("backbone_max_l") or TRUNK_LMAX, getattr(decoder.backbone, "backbone_max_l", TRUNK_LMAX)
        if has != asked:
            raise RuntimeError(f"{A.name} made a trunk of largest l {has}, not {asked}: code from before it could be chosen")
        A.cast(decoder, torch.float32, device=device)
        heads = A.readouts(decoder, rank=4, hidden=64, train_anchor_decoder=True, feature_source="private",
                           standalone_response=True, baseline_rank=0, new_mode_seed=.1, fuse_anchor_decode=True,
                           tensor_product_channels=4, tensor_product_paths=4, gram_channels=0)
        decoder = heads.anchor_decoder
        decoder._reference_direct_select_before_expand = decoder._reference_direct_prepared_contraction = True
        more, sums = {}, spec.get("onsite_sums")
        if sums:
            if A.onsite is None:
                raise RuntimeError(f"{A.name} has no on-site neighbour sums")
            more["reference_operator_onsite_sums"] = A.onsite.OnsiteNeighbourSums.for_model(
                decoder, {int(z): s for z, s in sums["shells"].items()}, sums["spacing_A"])        # None: nothing is missing
        net = A.bundle(decoder, torch.tensor([-.15, 0., .15], dtype=torch.float64), nonlinear_modes=1,
                       periodic_hodge_charge_profile=True, local_response_cutoff_angstrom=spec["cutoff_A"],
                       local_response_cutoff_mode="hard", thermodynamic_hamiltonian_closure=True,
                       reference_operator_residual_head=heads.anchor,
                       reference_operator_feature_enricher=heads.feature_enricher, **more).to(device)
    finally:
        torch.set_num_threads(threads)
    net.hp = False
    return set_mode(A, net, False)


def families(net):
    """The trainable parts: the rest of the bundle (charge response) takes no part in H0 and stays as built."""
    sums = getattr(net, "reference_operator_onsite_sums", None)
    return dict(geometry=[net.geometry_model], operator=[
        net.reference_operator_residual_head, net.reference_operator_feature_enricher] + [sums] * (sums is not None))


def onsite_carriers(A, net, layout):
    """For the log: what the blocks on the atoms need, as l and parity, beyond what the trunk's self loops hold."""
    natural, other = A.onsite.missing_onsite_carriers(net.geometry_model, layout.shells)
    name, sums = lambda c: f"{c[0]}{'+' if c[1] > 0 else '-'}", getattr(net, "reference_operator_onsite_sums", None)  # noqa: E731
    return dict(missing=[name(c) for c in natural], other_parity=[name(c) for c in other],
                from_sums=[] if sums is None else [name(c) for c in sums.carriers])


def set_mode(A, net, train, hp=None):
    """Training or evaluation. The fast kernels keep plans made from the weights, and a fused optimizer changes weights
    without a new version number: every change of mode makes them anew."""
    net.hp = net.hp if hp is None else bool(hp)
    net.eval().requires_grad_(False)
    if A.hp is not None:
        ok = A.hp.configure_eager_hp(net.geometry_model, enabled=net.hp, frame_max_rank=7)
        if net.hp and not ok:
            raise RuntimeError("the fast kernels do not take this network")
    elif net.hp:
        raise RuntimeError(f"{A.name} has no fast kernels")
    if train:
        for parts in families(net).values():
            for m in parts:
                m.train().requires_grad_(True)
    return net


def sample(A, layout, f, spec, rotation=None, whole=True):
    """The network's input for the frame's pairs, with the messages' graph out to cutoff + skin: all shell blocks, as the decoder
    needs them, or only the first of every pair, enough for the carriers (whole=False)."""
    x, c = (f.x, f.c) if rotation is None else (f.x @ rotation.T, f.c @ rotation.T)
    blocks, labels, first, slot0, nao = [], [], [0], [], sum(len(layout.slots[z]) for z in f.Z)
    for a, z in enumerate(f.Z):
        for l, count in enumerate(layout.shells[z]):
            for n in range(1, count + 1):
                ix, mm = list(range(len(labels), len(labels) + 2 * l + 1)), layout.m_order(l)
                labels += [f"{a} {z} z{n} l{l} m{m}" for m in mm]
                slot0.append(layout.start[l, n])
                blocks.append(dict(atom_index=a, element=str(z), shell=f"z{n}l{l}", n=n, l=l, parity=(-1)**l, ao_indices=ix,
                                   spin_orbital_indices=ix + [k + nao for k in ix], ao_order="abacus_m_0_pos_neg",
                                   spin_layout="block_up_then_down", m_values=mm))
        first.append(len(blocks))
    first, slot0 = torch.tensor(first), torch.tensor(slot0)
    ei, ej, eT, shifts = neighbours(x, c, spec["cutoff_A"] + spec["skin_A"])
    s = dict(Z=torch.tensor(f.Z), pos=x, cell=c, length_unit="angstrom", pbc=True, periodic=True, basis_blocks=blocks,
             ao_labels=labels, cell_shifts=shifts, hamiltonian_shape=[2 * nao] * 2, spin_layout="block_up_then_down",
             target_kind="hamiltonian", target_energy_unit="eV", abacus_nspin=4, abacus_lspinorb=True, abacus_noncolin=True,
             real_space_operator_fourier_phase_sign=1)
    # shell blocks: pair by pair, rows before columns
    na, nb = ((first[1:] - first[:-1])[q] if whole else torch.ones_like(q) for q in (f.i, f.j))
    pair = torch.repeat_interleave(torch.arange(len(f.i)), na * nb)
    k = torch.arange(len(pair)) - torch.nn.functional.pad((na * nb).cumsum(0), (1, 0))[pair]
    row, col = first[f.i][pair] + k // nb[pair], first[f.j][pair] + k % nb[pair]
    l = torch.tensor([b["l"] for b in blocks])
    size, wide = 4 * l + 2, torch.arange(4 * LMAX + 2)
    ids = torch.stack([torch.nn.functional.pad(torch.tensor(b["spin_orbital_indices"]), (0, 4 * (LMAX - b["l"])))
                       for b in blocks])
    flat = lambda t: (ids[t][wide < size[t, None]], torch.nn.functional.pad(size[t].cumsum(0), (1, 0)))  # noqa: E731
    d = x[f.j] + f.T.to(x) @ c - x[f.i]
    p = A.schema.BlockPairsFlat(row, col, f.i[pair], f.j[pair], l[row], l[col], (1 - 2 * ((l[row] + l[col]) % 2)).to(torch.int8),
                                (row == col) & (f.T[pair] == 0).all(1), d.norm(dim=-1)[pair], f.T[pair], d[pair], *flat(row),
                                *flat(col), True, torch.arange(len(pair)), torch.ones(len(pair), dtype=torch.int8))
    s["block_pairs_flat"] = p
    args = dict(block_pairs=p, block_pair_indices=tuple(range(len(p))), compiled_table=A.schema.compile_block_pair_table(s))
    s["block_pairs_flat"] = dataclasses.replace(p, row_atom=ei, col_atom=ej, cell_shift=eT)
    return s, args, SimpleNamespace(pair=pair, row=slot0[row], col=slot0[col])


def geometry(root, key, meta, layout, rc):
    """What the on-site neighbour sums of a frame are made of: the elements' places, and every edge within rc (atom, neighbour, vector,
    cell shift)."""
    refuse(key, meta)
    with np.load(Path(root) / "tables" / "arrays" / f"{key}.npz") as a:
        x, c, Z = torch.tensor(a["x"]).double(), torch.tensor(a["c"]).double(), a["Z"].tolist()
    i, j, shift, _ = neighbours(x, c, rc)
    return torch.tensor([layout.species.index(z) for z in Z]), i, j, x[j] + shift.to(x) @ c - x[i], shift


def predict(net, s, args):
    """H0 as groups of equal shell-block shape: .indices (shell blocks of the table), .values (blocks, 2a, 2b)."""
    feat = net._backbone_features(s, **args)
    return decode(net, s, args, feat, operator(net, feat))


def operator(net, feat):
    """The operator carriers of every directed edge, (l, parity) -> (edges, channels, 2 l + 1)."""
    return net._add_reference_operator_residual(feat["edge_equiv_o3_reference_refined"], feat["edge_equiv_o3_direct"], feat)


def decode(net, s, args, feat, op):
    return net._decode_direct_edge_basis(s, feat, op, target_kind="hamiltonian", baseline_kind="none", shift_mode="none",
                                         **args).groups


def where(groups, table, n):
    """Per group, the place of its values in (pairs, 2n, 2n): pair (B, 1, 1), row (B, 2a, 1), column (B, 1, 2b)."""
    out = []
    for g in groups:
        e, (a, b) = torch.tensor(g.indices), (k // 2 for k in g.shape)
        r, q = (u[e, None] + torch.cat((torch.arange(k), torch.arange(k) + n)) for u, k in ((table.row, a), (table.col, b)))
        out.append((table.pair[e][:, None, None], r[:, :, None], q[:, None, :]))
    return out


def dense(groups, places, shape):
    H = torch.zeros(shape, dtype=torch.complex64, device=groups[0].values.device)
    for g, p in zip(groups, places, strict=True):
        H[tuple(u.to(H.device) for u in p)] = g.values.to(H.dtype)
    return H


class BlockMap:
    """The decoder as small matrices. Its blocks are linear in the operator carriers u of the two directed edges of a
    pair: H(i, j) = D u(i, j) + (D u(j, i))^H, with the same fixed D for every pair. D is read off the decoder with unit
    carriers and kept per (row l, column l): the places in u that a shell block takes in, for every choice (n, m) of
    radial functions, and one matrix for all of them. So a loss on some blocks needs only those blocks. The frames checked
    at the start are compared with the decoder itself (Drawn.against)."""

    def __init__(self, layout):
        self.layout, self.known, self.D = layout, set(), {}  # D: (l, r) -> places (n m, k) and matrix (k, elements)
        self.spaces = {}                                    # onsite_space's

    def wants(self, f):
        """The shells of the frame's elements, and the pairs of shells in its blocks that no frame before had."""
        shells = [(l, k) for l in range(LMAX + 1) for k in range(1, self.layout.mult[l] + 1)]
        has, Z = {z: {(l, k) for l, k in shells if k <= self.layout.shells[z][l]} for z in set(f.Z)}, torch.tensor(f.Z)
        return has, {(u, v) for a, b in set(zip(Z[f.i].tolist(), Z[f.j].tolist())) for u in has[a] for v in has[b]} - self.known

    def covers(self, f):
        return not self.wants(f)[1]

    @torch.no_grad()
    def learn(self, net, f, frame):
        """Reads what this frame needs and no frame before had, from its Frame. False if its pairs do not show it (say a single
        atom of an element: its block on the atom mixes both directions)."""
        layout, dev, Z = self.layout, frame.dev, torch.tensor(f.Z)
        has, want = self.wants(f)
        if not want:
            return True
        s, args, table = frame.input
        feat = net._backbone_features(s, **args)
        unit = operator(net, feat)
        self.keys = sorted(unit)
        shapes = [tuple(unit[k].shape[1:]) for k in self.keys]
        sizes, edges = [q * w for q, w in shapes], len(unit[self.keys[0]])
        self.sizes = sizes
        self.width, row, kinds = sum(sizes), self.rows(feat, f).to(dev), {}
        away = ~((f.i == f.j) & (f.T == 0).all(1))
        for a in has:                                       # pairs of one kind, never both directions of one
            for b in has:
                p = torch.where(away & (Z[f.i] == a) & (Z[f.j] == b) & ((f.rev > torch.arange(len(f.i))) | (a != b)))[0]
                if len(p):
                    kinds[a, b] = p.to(dev)
        for (a, b), p in sorted(kinds.items(), key=lambda q: (-len(has[q[0][0]]) * len(has[q[0][1]]), -len(q[1]), q[0])):
            new = [(u, v) for u, v in sorted(want) if u in has[a] and v in has[b]]
            if not new:
                continue
            got = {q: [] for q in new}
            for c in range(0, self.width, len(p)):
                m = min(len(p), self.width - c)
                x = torch.zeros(edges, self.width, device=dev)
                x[row[p[:m]], torch.arange(c, c + m, device=dev)] = 1.
                x = {k: v.reshape(edges, *q) for k, v, q in zip(self.keys, x.split(sizes, 1), shapes)}
                g = decode(net, s, args, feat, x)
                H = dense(g, where(g, table, layout.n), frame.shape)[p[:m]]
                for u, v in new:
                    i, j = (layout.spin_block(q).to(dev) for q in (u, v))
                    got[u, v].append(torch.view_as_real(H[:, i[:, None], j[None, :]]).flatten(1))
            for q, v in got.items():
                self.add(*q, torch.cat(v))
            want -= set(new)
        return not want

    def add(self, u, v, d):
        """The matrix d (all carriers, elements) of the shells u = (l, n), v = (r, m)."""
        (l, n), (r, m), mult = u, v, self.layout.mult
        at = torch.where(d.abs().amax(1) > 1.e-6 * d.abs().max())[0]
        if (l, r) not in self.D:
            self.D[l, r] = torch.full((mult[l] * mult[r], len(at)), -1, device=d.device), d[at]
        take, M = self.D[l, r]
        if d[at].shape != M.shape or float((d[at] - M).abs().max()) > 1.e-5 * float(M.abs().max()):
            raise RuntimeError(f"the decoder treats the radial functions of l = {l}, {r} differently")
        take[(n - 1) * mult[r] + m - 1] = at
        self.known.add((u, v))

    @torch.no_grad()
    def onsite_space(self, u, v, held):
        """What the carriers `held` of a self loop can put into the block of the shells u = (l, n), v = (r, m) on an atom, as
        orthonormal rows. There both directions are one edge, H = D u + (D u)^H: a place that both parts use counts once, with
        their sum."""
        key = u, v, frozenset(held)
        if key not in self.spaces:
            (l, n), (r, m), mult = u, v, self.layout.mult
            keep = torch.cat([torch.full((size,), k in held) for k, size in zip(self.keys, self.sizes)])
            (at, D), (to, E), a, b = self.D[l, r], self.D[r, l], 2 * (2 * l + 1), 2 * (2 * r + 1)
            at, to = at[(n - 1) * mult[r] + m - 1].cpu(), to[(m - 1) * mult[l] + n - 1].cpu()
            E = (E.cpu().view(-1, b, a, 2).transpose(1, 2) * torch.tensor([1., -1.])).flatten(1)
            G = torch.zeros(len(keep), D.shape[1], dtype=torch.float64).index_add_(0, at, D.cpu().double()).index_add_(0, to, E.double())
            places = [p for p in sorted({*at.tolist(), *to.tolist()}) if keep[p]]
            _, s, V = torch.linalg.svd(G[places], full_matrices=False)
            self.spaces[key] = V[s > 1.e-5 * s.max()] if len(s) else V
        return self.spaces[key]

    @torch.no_grad()
    def onsite_rest(self, f, held):
        """The label's blocks on the atoms, and what is left of them when the carriers `held` of the atoms' self loops fit them as well as
        they can: RMS of both over the elements the loss counts, and the largest element left (eV)."""
        layout, Z = self.layout, torch.tensor(f.Z)
        own = ((f.i == f.j) & (f.T == 0).all(1)).nonzero()[:, 0]
        whole = left = count = most = 0.
        for z in set(f.Z):
            Y, shells = f.Y[own[Z[f.i[own]] == z]], [(l, n) for l, c in enumerate(layout.shells[z]) for n in range(1, c + 1)]
            for l, n in shells:
                for r, m in shells:
                    V, (i, j) = self.onsite_space((l, n), (r, m), held), (layout.spin_block(q) for q in ((l, n), (r, m)))
                    h = torch.view_as_real(Y[:, i[:, None], j[None, :]]).flatten(1).double()
                    d = h - h @ V.T @ V
                    whole, left, most = whole + float(h.square().sum()), left + float(d.square().sum()), max(most, float(d.abs().max()))
                    count += len(h) * 4 * (2 * l + 1) * (2 * r + 1) / (1 if f.soc else 2)
        return dict(label_rms_eV=math.sqrt(whole / count), left_rms_eV=math.sqrt(left / count), left_largest_eV=most)

    @staticmethod
    def rows(feat, f):
        """The row in the network's edge list of every pair of the label."""
        return torch.tensor([feat["edge_lookup"][i, j, tuple(t)] for i, j, t in zip(f.i.tolist(), f.j.tolist(), f.T.tolist())])

    def flat(self, op):
        return torch.cat([op[k].flatten(1) for k in self.keys], 1).flatten()


def kinds_of(f):
    """The classes of a frame's atom pairs, (elements, on one atom or not), and the class of every pair."""
    zz = [f"{min(a, b)}-{max(a, b)}" for a, b in ((f.Z[i], f.Z[j]) for i, j in zip(f.i.tolist(), f.j.tolist()))]
    each = list(zip(zz, ((f.i == f.j) & (f.T == 0).all(1)).tolist()))
    classes = sorted(set(each))
    at = {k: n for n, k in enumerate(classes)}
    return classes, torch.tensor([at[k] for k in each])


def elements_of(layout, f):
    """Label elements: a b per shell block, 4 a b with SOC; the loss counts uu and dd, so that its root is an RMSE as well."""
    w = torch.tensor([len(layout.slots[z]) for z in f.Z])
    return (4 if f.soc else 2) * int((w[f.i] * w[f.j]).sum())


def tally(S, c, e, rest):
    """Adds blocks of classes c, moduli of their errors e (blocks, elements), to a frame's sums S (classes, 5)."""
    e = e.double()
    S[:, 0].index_add_(0, c, torch.full_like(e[:, 0], e.shape[1]))
    S[:, 1].index_add_(0, c, e.square().sum(1))
    S[:, 2].index_add_(0, c, e.sum(1))
    S[:, 3].scatter_reduce_(0, c, e.amax(1), "amax")
    if rest is not None:
        S[:, 4].index_add_(0, c, rest)


def spin_rest(v):
    """Per block, the squares of the part of v (blocks, 2, a, 2, b, 2), real, that is not real and the identity in spin. Not as a
    difference of two sums: rounding would leave meV of it at elements of tens of eV."""
    uu, dd, ud, du = v[:, 0, :, 0], v[:, 1, :, 1], v[:, 0, :, 1], v[:, 1, :, 0]
    parts = .5 * (uu[..., 0].double() - dd[..., 0].double()).square(), uu[..., 1].double().square(), dd[..., 1].double().square()
    return sum(q.sum((1, 2)) for q in parts) + sum(q.double().square().sum((1, 2, 3)) for q in (ud, du))


class Frame:
    """A frame as the decoder gives it: its input with all shell blocks, the targets of every group and the class of every
    shell block. labels: where the targets are kept ("cpu": main memory); default the network's device."""

    @torch.no_grad()
    def __init__(self, A, net, layout, f, spec, labels=None):
        self.key, self.soc, self.shape = f.key, f.soc, f.Y.shape
        self.input = self.s, self.args, table = sample(A, layout, f, spec)
        groups = predict(net, self.s, self.args)
        self.places = where(groups, table, layout.n)
        self.indices = [g.indices for g in groups]
        self.dev = groups[0].values.device
        self.targets = [f.Y[p].contiguous().to(labels or self.dev) for p in self.places]
        self.classes, c = kinds_of(f)
        self.cls = [c[p[0].flatten()].to(self.dev) for p in self.places]
        self.elements = elements_of(layout, f)
        if sum(t.numel() for t in self.targets) != self.elements * (1 if self.soc else 2):
            raise RuntimeError(f"{f.key}: the network's blocks are not those of the label")

    def groups(self, net):
        g = predict(net, self.s, self.args)
        if [len(u.indices) for u in g] != [len(u) for u in self.indices]:
            raise RuntimeError(f"{self.key}: the decoder changed the order of its blocks")
        return g

    def loss(self, net, number=0):
        parts = zip(self.groups(net), self.targets, strict=True)
        return sum(torch.view_as_real(g.values - t.to(self.dev)).square().sum() for g, t in parts) / (self.elements * SCALE**2)

    @torch.no_grad()
    def score(self, net):
        """Sums over the label's elements per class (pair of elements, on-site or not): n, squares, moduli, largest; and
        the squares of what the network adds in spin to a label without SOC."""
        S = torch.zeros(len(self.classes), 5, dtype=torch.float64, device=self.dev)
        for g, t, c in zip(self.groups(net), self.targets, self.cls, strict=True):
            v, t = g.values, t.to(self.dev)
            if self.soc:
                e, rest = (v - t).abs(), None
            else:
                a, b = (k // 2 for k in v.shape[1:])
                h = .5 * (v[:, :a, :b] + v[:, a:, b:]).real
                e = (h - t[:, :a, :b].real).abs()
                rest = spin_rest(torch.view_as_real(v.contiguous()).view(len(v), 2, a, 2, b, 2))
            tally(S, c, e.flatten(1), rest)
        return dict(zip(self.classes, S.cpu(), strict=True))


def number_or_share(text):
    """--blocks: a whole number from 1, or a share of a frame's blocks between 0 and 1 (1 is the number)."""
    v = float(text)
    if 0 < v < 1:
        return v
    if v >= 1 and v.is_integer():
        return int(v)
    raise argparse.ArgumentTypeError(f"{text}: a whole number from 1, or a share between 0 and 1")


def how_many(blocks, count, least=0):
    """How many of a frame's `count` shell blocks an update draws: `blocks`, or as a share (below 1) at least BLOCKS and what the
    frame needs (`least`); never more than there are."""
    return min(max(BLOCKS, least, math.ceil(blocks * count - 1e-6)) if blocks < 1 else int(blocks), count)


class Drawn:
    """A frame by the map (BlockMap) that has read all its kinds of blocks. score() takes all blocks, as Frame's does; loss()
    takes how_many() shell blocks (None: a frame that is never trained on), drawn anew for every number: strata (row l,
    column l, same atom or not) with places in proportion to their sizes and at least one each; the blocks of one shell with
    itself on an atom always. Every block counts by (size of its stratum) / (places), so the mean over the draws is the
    full loss.
    It has none of the decoder's tables, which are most of what a Frame holds. labels: where the label is kept ("cpu": main
    memory; an update takes only its blocks to the GPU); default the network's device."""

    @torch.no_grad()
    def __init__(self, A, net, layout, f, spec, blocks, seed, block_map, labels=None):
        self.key, self.soc, self.shape, self.n, self.mult = f.key, f.soc, f.Y.shape, layout.n, layout.mult
        self.map, self.seed = block_map, [int(seed), zlib.crc32(self.key.encode())]
        if not block_map.covers(f):
            raise ValueError(f"{self.key}: the map has not read all its blocks")
        self.s, self.args, _ = sample(A, layout, f, spec, whole=False)
        row = block_map.rows(net._backbone_features(self.s, **self.args), f)
        self.dev = dev = next(net.parameters()).device
        self.row, self.back = (row * block_map.width).to(dev), (row[f.rev] * block_map.width).to(dev)
        self.Y = (f.Y if self.soc else f.Y[:, :self.n, :self.n].real.contiguous()).to(labels or dev)
        first = [torch.tensor([layout.start[l, k + 1] for k in range(c)]) for l, c in enumerate(layout.mult)]
        self.first = {d: [q.to(d) for q in first] for d in {self.Y.device, dev}}
        self.classes, self.cls = kinds_of(f)
        self.elements = elements_of(layout, f)
        shells = torch.tensor([layout.shells.get(z, [0] * (LMAX + 1)) for z in range(max(layout.species) + 1)])
        Z = torch.tensor(f.Z)
        zi, zj, same = Z[f.i], Z[f.j], (f.i == f.j) & (f.T == 0).all(1)
        pools, always = {}, {}
        for l in range(LMAX + 1):
            for r in range(LMAX + 1):
                a, b = (torch.arange(layout.mult[q]) for q in (l, r))
                p, a, b = torch.where((a[None, :, None] < shells[zi, l][:, None, None])
                                      & (b[None, None] < shells[zj, r][:, None, None]))
                code, on = p * layout.mult[l] * layout.mult[r] + a * layout.mult[r] + b, same[p]
                own = on & (a == b) if l == r else torch.zeros_like(on)
                always[l, r] = code[own].numpy()
                for o in (False, True):
                    if len(c := code[(on == o) & ~own]):
                        pools[l, r, o] = c.numpy()
        size = lambda l, r, *_: (2 * l + 1) * (2 * r + 1)  # noqa: E731
        if sum(size(*k) * len(c) for q in (pools, always) for k, c in q.items()) * (4 if self.soc else 2) != self.elements:
            raise RuntimeError(f"{self.key}: the shell blocks are not all elements of the label")
        total, fixed = sum(map(len, pools.values())), sum(map(len, always.values()))
        self.count, quota = total + fixed, dict.fromkeys(pools, 0)
        self.blocks = 0 if blocks is None else how_many(blocks, self.count, fixed + len(pools))
        if blocks is not None:
            room = self.blocks - fixed
            if room < len(pools):
                raise ValueError(f"{self.key}: --blocks {blocks} is too few ({fixed} always, {len(pools)} strata)")
            goal = {k: room * len(c) / total for k, c in pools.items()}
            quota = {k: min(len(pools[k]), max(1, math.floor(g + 1.e-9))) for k, g in goal.items()}
            while sum(quota.values()) != room:
                up = sum(quota.values()) < room
                k = max((k for k in pools if (quota[k] < len(pools[k]) if up else quota[k] > 1)),
                        key=lambda k: ((goal[k] - quota[k]) * (1 if up else -1), k))
                quota[k] += 1 if up else -1
        self.plan, self.weights = [], []
        for l in range(LMAX + 1):
            for r in range(LMAX + 1):
                k = [(l, r, o) for o in (False, True) if (l, r, o) in pools]
                self.plan.append((l, r, [(pools[q], quota[q]) for q in k], always[l, r]))
                if self.blocks:
                    w = [torch.full((quota[q],), len(pools[q]) / quota[q]) for q in k] + [torch.ones(len(always[l, r]))]
                    self.weights.append(torch.cat(w).to(dev))
        self.sizes = [len(w) for w in self.weights]

    def draw(self, number):
        """The blocks of a draw, in main memory, in the order of the weights: pair * (radial functions of the row * column)
        + theirs."""
        rng = np.random.default_rng(self.seed + [int(number)])
        out = []
        for _, _, pools, always in self.plan:
            out += [c if q == len(c) else c[rng.choice(len(c), q, replace=False, shuffle=False)] for c, q in pools] + [always]
        return torch.from_numpy(np.concatenate(out))

    def split_code(self, l, r, code):
        """Of blocks (row l, column l): pair and the radial functions n and m."""
        p, k = code // (self.mult[l] * self.mult[r]), code % (self.mult[l] * self.mult[r])
        return p, k // self.mult[r], k % self.mult[r]

    def places_of(self, l, r, code):
        """Of blocks (row l, column l): pair, the slots of rows and columns (one spin), on the device of code."""
        p, n, m = self.split_code(l, r, code)
        i, j = (self.first[code.device][q][u][:, None] + torch.arange(2 * q + 1, device=code.device) for q, u in ((l, n), (r, m)))
        return p, i, j

    def label(self, l, r, code, Y=None):
        """The label (Y: a copy of it elsewhere) of blocks (row l, column l); code is where the label is."""
        Y = self.Y if Y is None else Y
        p, i, j = self.places_of(l, r, code)
        if self.soc:
            i, j = torch.cat((i, i + self.n), 1), torch.cat((j, j + self.n), 1)
        return Y[p[:, None, None], i[:, :, None], j[:, None, :]]

    def predicted(self, u, l, r, code):
        """Prediction (of the flat carriers u) for blocks (row l, column l): (blocks, 2a, 2b, 2), real."""
        a, b, (at, D), (to, E) = 2 * l + 1, 2 * r + 1, self.map.D[l, r], self.map.D[r, l]
        p, n, m = self.split_code(l, r, code)
        x = u[self.row[p][:, None] + at[n * self.mult[r] + m]] @ D                          # the pair's own edge
        y = u[self.back[p][:, None] + to[m * self.mult[l] + n]] @ E                         # and the reverse one
        return x.view(-1, 2 * a, 2 * b, 2) + y.view(-1, 2 * b, 2 * a, 2).transpose(1, 2) * y.new_tensor([1., -1.])

    def difference(self, u, l, r, code, h):
        """predicted() minus the label h."""
        d, a, b = self.predicted(u, l, r, code), 2 * l + 1, 2 * r + 1
        if self.soc:
            return d - torch.view_as_real(h)
        v = d.view(-1, 2, a, 2, b, 2)                       # H times the identity in spin
        v[:, 0, :, 0, :, 0] -= h
        v[:, 1, :, 1, :, 0] -= h
        return d

    def all_blocks(self, chunk=1 << 15):
        """Every block once, a part at a time: l, r, code and label."""
        Y = self.Y.to(self.dev)
        for l, r, pools, always in self.plan:
            for code in torch.from_numpy(np.concatenate([c for c, _ in pools] + [always])).to(self.dev).split(chunk):
                if len(code):
                    yield l, r, code, self.label(l, r, code, Y)

    @torch.no_grad()
    def against(self, net, frame, repeats=True):
        """All blocks by the map and by the decoder of `frame`, the same as a Frame, from the same random carriers, and the
        network's own carriers from both inputs: of each the largest difference over the largest element. repeats False:
        a frame with exact symmetries, whose own carriers do not repeat (symmetry()): 0 for them."""
        feat = net._backbone_features(frame.s, **frame.args)
        g, own, apart = torch.Generator(device=self.dev).manual_seed(0), operator(net, feat), 0.
        if repeats:
            mine, largest = operator(net, net._backbone_features(self.s, **self.args)), max(float(v.abs().max()) for v in own.values())
            apart = max(float((mine[k] - v).abs().max()) for k, v in own.items()) / largest
        op = {k: torch.randn(v.shape, generator=g, device=v.device, dtype=v.dtype) for k, v in own.items()}
        H = dense(decode(net, frame.s, frame.args, feat, op), frame.places, self.shape)
        Y = self.Y.to(H) if self.soc else torch.zeros_like(H)
        if not self.soc:
            Y[:, :self.n, :self.n] = Y[:, self.n:, self.n:] = self.Y.to(H)
        worst, u = 0., self.map.flat(op)
        for l, r, code, h in self.all_blocks():
            d, (p, i, j) = self.difference(u, l, r, code, h), self.places_of(l, r, code)
            i, j = torch.cat((i, i + self.n), 1)[:, :, None], torch.cat((j, j + self.n), 1)[:, None, :]
            p = p[:, None, None]
            worst = max(worst, float((torch.view_as_complex(d.contiguous()) - (H[p, i, j] - Y[p, i, j])).abs().max()))
        return worst / float(H.abs().max()), apart

    def loss(self, net, number=0):
        drawn = self.draw(number)
        codes = drawn.to(self.dev, non_blocking=True).split(self.sizes)
        at = codes if self.Y.device == self.dev else drawn.to(self.Y.device).split(self.sizes)      # where the label is
        labels = [self.label(l, r, c).to(self.dev, non_blocking=True) if len(c) else None   # before the GPU has work to do
                  for (l, r, _, _), c in zip(self.plan, at, strict=True)]
        u = self.map.flat(operator(net, net._backbone_features(self.s, **self.args)))
        parts = [(self.difference(u, l, r, c, h), w) for (l, r, _, _), c, h, w in zip(
            self.plan, codes, labels, self.weights, strict=True) if len(c)]
        return sum((d.square().sum((1, 2, 3)) * w).sum() for d, w in parts) / (self.elements * SCALE**2)

    @torch.no_grad()
    def score(self, net):
        """Frame.score() from the map."""
        S, cls = torch.zeros(len(self.classes), 5, dtype=torch.float64, device=self.dev), self.cls.to(self.dev)
        u = self.map.flat(operator(net, net._backbone_features(self.s, **self.args)))
        for l, r, code, h in self.all_blocks():
            if self.soc:
                e, rest = torch.view_as_complex(self.difference(u, l, r, code, h).contiguous()).abs(), None
            else:
                v = self.predicted(u, l, r, code).view(len(code), 2, 2 * l + 1, 2, 2 * r + 1, 2)
                e, rest = (.5 * (v[:, 0, :, 0, :, 0] + v[:, 1, :, 1, :, 0]) - h).abs(), spin_rest(v)
            tally(S, cls[code // (self.mult[l] * self.mult[r])], e.flatten(1), rest)
        return dict(zip(self.classes, S.cpu(), strict=True))


def summary(rows, soc):
    """rows: class -> sums (Frame.score). Element RMSE, MAE (meV) and largest error (eV)."""
    def one(rs):
        rs = torch.stack(rs)
        n = float(rs[:, 0].sum())
        out = dict(rmse_meV=1e3 * math.sqrt(float(rs[:, 1].sum()) / n), mae_meV=1e3 * float(rs[:, 2].sum()) / n,
                   max_eV=float(rs[:, 3].max()))
        return out if soc else dict(out, spin_rest_meV=1e3 * math.sqrt(float(rs[:, 4].sum()) / (4 * n)))
    pick = lambda q: [r for k, r in rows if q(k)]  # noqa: E731
    out = one([r for _, r in rows])
    for name, on in (("on_site", True), ("off_site", False)):
        if pick(lambda k: k[1] == on):
            out[name] = one(pick(lambda k: k[1] == on))
    out["pairs"] = {p: one(pick(lambda k: k[0] == p and not k[1])) for p in sorted({k[0] for k, _ in rows if not k[1]})}
    return out


def evaluate(net, frames):
    """Scores over all frames and per frame."""
    rows = {f.key: f.score(net) for f in frames}
    soc = frames[0].soc
    per = {k: {q: v for q, v in summary(list(r.items()), soc).items() if q != "pairs"} for k, r in rows.items()}
    return dict(summary([u for r in rows.values() for u in r.items()], soc), frames=per)


# checks -------------------------------------------------------------------------------------------------------------
def harmonics(l, v):
    """Real harmonics in the order and with the signs of ABACUS (m = 0, 1, -1, ...; Condon-Shortley phase), from scipy."""
    from scipy import special
    v = v / v.norm(dim=-1, keepdim=True)
    az, polar = torch.atan2(v[:, 1], v[:, 0]).numpy(), torch.acos(v[:, 2].clamp(-1, 1)).numpy()
    out = []
    for m in range(l + 1):
        y = special.sph_harm_y(l, m, polar, az) if hasattr(special, "sph_harm_y") else special.sph_harm(m, l, az, polar)
        y = torch.as_tensor(y)
        out += [y.real * 2**.5, y.imag * 2**.5] if m else [y.real]
    return torch.stack(out, 1)


def orbital_rotation(layout, axis, invert=False):
    """The rotation by |axis| about axis (times the inversion): R (3, 3) and its action (2n, 2n) on the spinor slots."""
    x, y, z = axis
    R = torch.matrix_exp(torch.tensor([[0., -z, y], [z, 0., -x], [-y, x, 0.]], dtype=torch.float64))
    U = torch.matrix_exp(-.5j * torch.tensor([[z, x - 1j * y], [x + 1j * y, -z]], dtype=torch.complex128))
    R = -R if invert else R
    v = torch.randn(101, 3, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    D = [torch.linalg.lstsq(harmonics(l, v), harmonics(l, v @ R.T)).solution.T for l in range(LMAX + 1)]
    D = torch.block_diag(*(D[l] for l in range(LMAX + 1) for _ in range(layout.mult[l])))
    return R, torch.kron(U.contiguous(), D.to(U).contiguous())


@torch.no_grad()
def symmetry(A, net, layout, f, spec, moves=MOVES, own=None):
    """Relative errors of the prediction: H(j, i, -R)^H = H(i, j, R), the same frame twice, H of the moved frame = the
    moved H. own: the frame's sample(), if there is one. In a frame with exact symmetries the carriers that vanish by
    symmetry hold rounding noise only, and the per-row norm multiplies it by up to 316 (its floor of the mean square is
    1e-5) in every layer: there the prediction does not even repeat itself. Moving the atoms by some .01 A ends this, but for cells of one or two atoms. That is a property of the frame; a
    wrong network fails on every frame."""
    def H(own):
        s, args, table = own
        g = predict(net, s, args)
        return dense(g, where(g, table, layout.n), f.Y.shape)
    own = own or sample(A, layout, f, spec)
    H0 = H(own)
    rel = lambda a, b: float((a - b).norm() / b.norm())  # noqa: E731
    out = dict(hermitian=rel(H0[f.rev.to(H0.device)].mH, H0), repeated=rel(H(own), H0))
    for name, (axis, inv) in moves.items():
        R, D = orbital_rotation(layout, axis, inv)
        D = D.to(H0)
        out[name] = rel(H(sample(A, layout, f, spec, R)), D @ H0 @ D.mH)
    return out


def check(A, net, layout, f, spec, moves=MOVES, own=None):
    """symmetry() of a frame; if it fails, that of the same frame with its atoms moved (else None); and the one of the
    two that passed (None: neither did)."""
    passed = lambda e: all(v < TOL for v in e.values())  # noqa: E731
    first = symmetry(A, net, layout, f, spec, moves, own)
    if passed(first):
        return first, None, f
    dx = SHAKE * torch.randn(f.x.shape, generator=torch.Generator().manual_seed(0), dtype=f.x.dtype)
    g = SimpleNamespace(**dict(vars(f), x=f.x + dx))
    moved = symmetry(A, net, layout, g, spec, moves)
    return first, moved, g if passed(moved) else None


def fast_against_plain(A, net, frame):
    """The fast kernels against the plain path (relative): loss and gradient in training, loss in evaluation."""
    res = []
    for hp in (False, True):
        set_mode(A, net, True, hp)
        L = frame.loss(net)
        g = torch.autograd.grad(L, [p for p in net.parameters() if p.requires_grad], allow_unused=True)
        res.append((float(L), torch.cat([u.flatten() for u in g if u is not None])))
    (a, ga), (b, gb) = res
    with torch.no_grad():
        e = float(frame.loss(set_mode(A, net, False)))
    return dict(loss=abs(b - a) / a, gradient=float((gb - ga).norm() / ga.norm()), evaluation=abs(e - a) / a)


# training -----------------------------------------------------------------------------------------------------------
def order_of(keys, seed, epoch):
    order = list(keys)
    random.Random(f"{seed}-{epoch}").shuffle(order)
    return order


class Plateau:
    """The learning rates' common factor: times `factor` whenever the smoothed loss has not become better, by a part
    `threshold` of its best, for more than `patience` epochs; then `cooldown` epochs are not counted. The rule of
    torch's ReduceLROnPlateau on an exponential moving average, fed once per epoch after the warm-up."""

    def __init__(self, factor=.5, patience=100, cooldown=40, threshold=.05, ema=.1):
        self.rule = dict(factor=factor, patience=patience, cooldown=cooldown, threshold=threshold, ema=ema)
        self.state = dict(scale=1., mean=None, best=math.inf, bad=0, rest=0, sum=0., count=0)

    def add(self, loss):
        """A training loss of the current epoch (used if nothing is held out)."""
        self.state["sum"] += loss
        self.state["count"] += 1

    def epoch(self, loss=None, counted=True):
        """The epoch's end, with the held-out loss if there is one. counted False: still warming up."""
        s, r = self.state, self.rule
        loss = s["sum"] / s["count"] if loss is None else loss
        s["sum"], s["count"] = 0., 0
        if not counted:
            return
        s["mean"] = loss if s["mean"] is None else r["ema"] * loss + (1. - r["ema"]) * s["mean"]
        if s["mean"] < s["best"] * (1. - r["threshold"]):
            s["best"], s["bad"] = s["mean"], 0
        else:
            s["bad"] += 1
        if s["rest"] > 0:
            s["rest"], s["bad"] = s["rest"] - 1, 0
        if s["bad"] > r["patience"]:
            s["scale"], s["rest"], s["bad"] = s["scale"] * r["factor"], r["cooldown"], 0


def in_epochs(updates, n):
    """The rule's patience, cooldown and ema for epochs of n updates: --plateau-updates, the first two and the memory (1 / e) of the
    moving average in updates. A set of any size is then treated alike, but that the rule is asked at the end of an epoch. The rates
    fall once `patience` updates have brought nothing better (Plateau: after more than its number of epochs)."""
    patience, cooldown, memory = updates
    return dict(patience=max(0, math.ceil(patience / n) - 1), cooldown=math.ceil(cooldown / n), ema=-math.expm1(-n / memory))


def lr_of(step, peak, total, warm, scale=None):
    """Update `step` of 1..total: linear from the floor to the peak at `warm`, then peak * scale (plateau), not below the
    floor, or a cosine back to the floor (scale None)."""
    if step <= warm:
        return FLOOR + (peak - FLOOR) * (step - 1) / max(1, warm - 1)
    if scale is not None:
        return max(FLOOR, peak * scale)
    return FLOOR + (peak - FLOOR) * .5 * (1. + math.cos(math.pi * (step - warm) / max(1, total - warm)))


def update(net, opt, frame, step, total, warm, peak=None, number=0, scale=None):
    opt.zero_grad(set_to_none=True)
    for g in opt.param_groups:
        g["lr"] = lr_of(step, (peak or PEAK)[g["family"]], total, warm, scale)
    L = frame.loss(net, number)
    L.backward()
    norms = [torch.nn.utils.clip_grad_norm_(g["params"], CLIP) for g in opt.param_groups]
    v = torch.stack((L.detach(), *norms)).cpu()             # one transfer
    if not bool(v.isfinite().all()):
        raise FloatingPointError(f"update {step}, {frame.key}: loss and gradient norms {v.tolist()}")
    opt.step()
    return v.tolist()


def bases(net):
    """The buffers rebuilt at construction (not in the state dict): a reader checks its own against them."""
    kept = set(net.state_dict())
    return {k: v.detach().cpu() for k, v in net.named_buffers() if k not in kept}


def save(path, net, opt, manifest, step, best, final=False, score=None, plateau=None):
    cuda, held = torch.cuda.is_available(), bool(manifest["holdout_ids"])
    receipt = dict(version="h0-any-v1", stage="H0", recipe="h0_train_any", ao_convention=AO, step=step, final=final,
                   closed=True, file=path.name, validation_rmse_meV=score if held else None,
                   training_rmse_meV=None if held else score, best=best)
    torch.save(dict(receipt=receipt, model=net.state_dict(), basis_reference=bases(net), optimizer=opt.state_dict(),
                    manifest=manifest, plateau=None if plateau is None else dict(plateau.state), torch_rng=torch.get_rng_state(),
                    gpu_rng=torch.cuda.get_rng_state() if cuda else None, rng=random.getstate()),
               path.with_suffix(".part"))
    os.replace(path.with_suffix(".part"), path)


def same_run(path, old, manifest):
    """Refuses a checkpoint of another run. The plateau schedule does not know the end: there --epochs may be another."""
    old = dict(old, schedule=old.get("schedule", dict(name="cosine")))
    free = ("epochs", "updates") if manifest.get("schedule", {}).get("name") == "plateau" else ()
    differ = {k: (old.get(k), manifest.get(k)) for k in sorted((set(old) | set(manifest)) - set(free))
              if old.get(k) != manifest.get(k)}
    if differ:
        was = ["--loss full --schedule cosine"] * ("loss" not in old) + ["--norm hybrid"] * (old.get("norm") == "hybrid" != manifest["norm"])
        if "ictd_fusion_node_message_transition_fraction" not in (old.get("model_config") or {}):
            was += ["--node-fade off --no-whole-grids"]
        if (old.get("peak_lr") or {}).get("geometry") == 1e-4 != manifest["peak_lr"]["geometry"]:
            was += ["--peak-lr 1e-4 1e-3"]
        raise ValueError(f"{path} is of another run (its value, this command's): {differ}"
                         + (f" (defaults of before: {' '.join(was)})" if was else ""))


def restore(path, st, net, opt, plateau=None):
    norms = {m.equivariant_norm for m in net.modules() if hasattr(m, "equivariant_norm")}
    if norms != {st["manifest"]["norm"]}:                    # its parameters would fit another norm as well
        raise ValueError(f"{path} was trained with norm {st['manifest']['norm']!r}, this network has {sorted(norms)}")
    man, has = st["manifest"], net.geometry_model.model_config
    said = dict(man.get("model_config") or {}, cutoff=man["cutoff_A"], ictd_fusion_environment_skin_angstrom=man["skin_A"])
    differ = {k: (said.get(k), has.get(k)) for k in (
        "cutoff", "ictd_fusion_environment_skin_angstrom", "ictd_fusion_node_message_transition_fraction",
        "ictd_fusion_radial_grids_to_environment") if said.get(k) != has.get(k)}
    if differ:                                               # not in the weights either
        raise ValueError(f"{path} was trained with other messages (its value, this network's): {differ}")
    own, ref = bases(net), st["basis_reference"]
    if set(own) != set(ref) or not all(torch.allclose(own[k], v, rtol=1e-6, atol=5e-7) for k, v in ref.items()):
        raise RuntimeError(f"{path}: the bases built here differ (other LAPACK or thread count)")
    net.load_state_dict(st["model"], strict=True)
    opt.load_state_dict(st["optimizer"])
    if plateau is not None:
        plateau.state = dict(st["plateau"])
    random.setstate(st["rng"])
    torch.set_rng_state(st["torch_rng"])
    if st["gpu_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(st["gpu_rng"])
    return st["receipt"]["step"], st["receipt"]["best"]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--root", required=True, help="data directory (operators8, tables)")
    p.add_argument("--materials", nargs="+", required=True, help="as in the metadata; several if every element has one basis set")
    p.add_argument("--soc", choices=("yes", "no"), help="needed if the materials have frames of both kinds")
    p.add_argument("--train-ids", nargs="+", help="default: the metadata's training split without --holdout")
    p.add_argument("--holdout", nargs="*", help="scored, not trained on (default: the validation split)")
    p.add_argument("--keep-symmetric", action="store_true",
                   help="train on and score frames with exact symmetries too (amplified rounding noise in the prediction)")
    p.add_argument("--epochs", type=int, default=1000)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--cutoff", type=float, default=8., help="A: the reach of H0, about the sum of two orbital radii. The labels must "
                   "reach as far; those beyond it are cut, and the log says how much of H they hold")
    p.add_argument("--skin", type=float, default=.5, help="A; the messages reach cutoff + skin")
    p.add_argument("--node-fade", type=lambda v: None if v == "off" else float(v), default=NODE_FADE, metavar="F",
                   help="the messages to the atoms fade smoothly from F x cutoff to cutoff + skin (default %(default)s); off: from "
                        "the cutoff on, as those to the pairs")
    p.add_argument("--whole-grids", action=argparse.BooleanOptionalAction, default=WHOLE_GRIDS,
                   help="the Gaussians of the distance reach cutoff + skin, with one spacing at every cutoff; without: 128 to the "
                        "cutoff and 64 to 6 A")
    p.add_argument("--trunk-lmax", type=int, default=TRUNK_LMAX, metavar="L",
                   help="largest l of the trunk, from 1 to 11 (as far as the coupling tables go): of the bond harmonics and of the features that "
                        "its updates hand on (default %(default)s). What the last edge update gives to the head follows from the orbitals "
                        "instead; below 4 that update takes as many more harmonics as it needs. Time and memory grow with it. In the blocks on "
                        "the atoms the sums over the neighbours (--onsite-sums) give the ranks above it, of natural parity; with f shells none "
                        "is left from 6 on. A run that goes on needs the same one again")
    p.add_argument("--widths", type=json.loads, metavar="JSON",
                   help='channels of the trunk other than the registered ones, by table and carrier (l,parity): {"mid_widths": {"0,1": 96, '
                        '"1,-1": 48, ...}, "final_node_widths": {...}, "final_edge_widths": {...}}; a table names all its carriers: '
                        'those of the first two follow from --trunk-lmax, those of the last from the orbitals')
    p.add_argument("--onsite-sums", action=argparse.BooleanOptionalAction, default=None,
                   help="sums over the neighbours for the parts of the blocks on the atoms that the trunk's self loops cannot hold "
                        "(ranks above its largest l: with f shells 5 and 6); nothing is added where nothing is missing. Default: on; with "
                        "--resume as in the checkpoint")
    p.add_argument("--onsite-spacing", type=float, help=f"A, of their Gaussians (default {ONSITE}; with --resume the checkpoint's)")
    p.add_argument("--onsite-rest", type=float, default=1., help="meV: with --onsite-sums, stop if the labels' blocks on the atoms hold "
                   "more (RMS) that neither the trunk nor the sums can give, as with magnetism")
    p.add_argument("--score-every", type=int, default=25, help="epochs between scores and checkpoints")
    p.add_argument("--loss", choices=("sampled", "full"), default="sampled",
                   help="sampled: --blocks shell blocks per update, drawn in strata, weighted so that their mean is the full one")
    p.add_argument("--blocks", type=number_or_share, default=BLOCKS, metavar="N|SHARE",
                   help=f"shell blocks per update of the sampled loss: a number, or a share of each frame's blocks (.04: 4 %%), but at "
                        f"least {BLOCKS}, and all if there are fewer")
    p.add_argument("--norm", default=NORM, help="the network's norm: shared (one RMS per row; the default), hybrid, per-l or graph")
    p.add_argument("--peak-lr", type=float, nargs=2, default=list(PEAK.values()), metavar=("BACKBONE", "HEAD"),
                   help="learning rates after the warm-up: backbone with its direct head, residual head")
    p.add_argument("--schedule", choices=("plateau", "cosine"), default="plateau",
                   help="after the warm-up: lower the rates (--factor) when the smoothed held-out MSE stops falling, or a cosine to the floor")
    p.add_argument("--patience", type=int, help="plateau: epochs without a better smoothed loss before the rates fall (default 100)")
    p.add_argument("--cooldown", type=int, help="plateau: epochs not counted after that (default 40)")
    p.add_argument("--threshold", type=float, default=.05, help="plateau: part of the best loss that counts as better")
    p.add_argument("--ema", type=float, help="plateau: weight of the newest epoch in the moving average (default .1)")
    p.add_argument("--plateau-updates", type=int, nargs=3, metavar=("PATIENCE", "COOLDOWN", "MEMORY"),
                   help="plateau: in place of --patience, --cooldown and --ema the same in updates, whatever the number of training "
                        "frames (the rule is asked at the end of an epoch); MEMORY: in which the moving average forgets all but 1 / e. "
                        "10000 4000 1000 is about the default with 100 frames")
    p.add_argument("--factor", type=float, default=.5, help="plateau: the rates' factor")
    p.add_argument("--warmup-epochs", type=float, help="default: 10 (plateau), a tenth of --epochs (cosine)")
    p.add_argument("--check-frames", type=int, default=5, help="frames whose prediction is checked at the start, by the decoder and by rotating them, "
                   "besides those with a pair of elements not seen before; with another norm than 'shared' all are")
    p.add_argument("--stop-after", type=int,
                   help="stop, with a checkpoint, once this many updates are done in all; the schedule stays that of --epochs")
    p.add_argument("--resume", type=Path, help="a checkpoint of the same run (last.pt)")
    p.add_argument("--out", type=Path, required=True, help="a new directory, or that of the run to go on with")
    p.add_argument("--package", default="ictc_volth", help="the code of the network")
    p.add_argument("--plain", action="store_true", help="without the fast kernels")
    p.add_argument("--labels-in", choices=("gpu", "memory"), default="gpu", help="where the labels are kept, most of what a frame "
                   "takes. memory: for sets that do not fit on the GPU; an update takes its drawn blocks there, a score (and "
                   "--loss full) the whole label of one frame at a time; the run is the same")
    a = p.parse_args(argv)
    if min(a.epochs, a.score_every, 1 if a.stop_after is None else a.stop_after) < 1:
        p.error("--epochs, --score-every and --stop-after are at least 1")
    if a.check_frames < 1 or min(a.peak_lr) <= 0 or not (a.onsite_spacing is None or a.onsite_spacing > 0):
        p.error("--check-frames is at least 1, --peak-lr and --onsite-spacing above 0")
    if a.onsite_sums is False and a.onsite_spacing is not None:
        p.error("--onsite-spacing does nothing with --no-onsite-sums")
    if a.plateau_updates is not None:
        if a.schedule != "plateau" or any(v is not None for v in (a.patience, a.cooldown, a.ema)):
            p.error("--plateau-updates is for --schedule plateau, in place of --patience, --cooldown and --ema")
        if a.plateau_updates[0] < 0 or a.plateau_updates[1] < 0 or a.plateau_updates[2] < 1:
            p.error("--plateau-updates: PATIENCE and COOLDOWN from 0, MEMORY from 1")
    a.patience, a.cooldown, a.ema = (d if v is None else v for v, d in ((a.patience, 100), (a.cooldown, 40), (a.ema, .1)))
    if (not (0. < a.ema <= 1. and 0. < a.factor < 1. and 0. <= a.threshold < 1.)
            or min(a.patience, a.cooldown, a.warmup_epochs or 0.) < 0):
        p.error("0 < --ema <= 1, 0 < --factor < 1, 0 <= --threshold < 1; --patience, --cooldown, --warmup-epochs from 0")
    if a.resume is None and a.out.exists() and (not a.out.is_dir() or any(a.out.iterdir())):
        raise FileExistsError(f"{a.out} exists and is not empty")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    t0 = time.monotonic()
    log, early = None, []                                   # nothing is written before all checks have passed

    def emit(event, **data):
        line = json.dumps(dict(event=event, **data), allow_nan=False)
        early.append(line) if log is None else log.write(line + "\n")
        print(line, flush=True)

    A = api(a.package)
    metas = metadata(a.root, a.materials)
    train, held = choose(a.root, metas, a.train_ids, a.holdout, None if a.soc is None else a.soc == "yes")
    seen = {k: orbitals(a.root, k, metas[k]) for k in train + held}
    if len({s for _, s, _ in seen.values()}) != 1:
        raise ValueError("labels with and without SOC")
    layout = Layout([u for Z, _, qn in seen.values() for u in zip(Z, qn)], A.m_order)

    def trained(ids, left_out=()):
        unseen = set(layout.species) - {z for k in ids for z in seen[k][0]}
        if unseen:
            raise ValueError(f"elements {sorted(unseen)} are in no training frame: nothing would train them"
                             + (f" (left out for their exact symmetries: {left_out})" if left_out else ""))
        return ids
    trained(train)
    st = None if a.resume is None else torch.load(a.resume, map_location="cpu", weights_only=True)
    sums = None if st is None else st["manifest"].get("onsite_sums")
    if a.onsite_sums is None:                               # a run that goes on keeps its network, one of before the sums too
        a.onsite_sums = A.onsite is not None if st is None else sums is not None
    if a.onsite_spacing is None:
        a.onsite_spacing = sums["spacing_A"] if sums else ONSITE
    spec, peak = network_spec(layout, a.cutoff, a.skin, norm=a.norm, node_fade=a.node_fade, whole_grids=a.whole_grids, widths=a.widths,
                              onsite_sums=a.onsite_spacing if a.onsite_sums else None, trunk_lmax=a.trunk_lmax), dict(zip(PEAK, a.peak_lr))
    plateau = Plateau(a.factor, a.patience, a.cooldown, a.threshold, a.ema) if a.schedule == "plateau" else None
    fast = dev.type == "cuda" and A.hp is not None and not a.plain
    why = None if fast else "--plain" if a.plain else "no GPU" if dev.type != "cuda" else f"{A.name} has none"

    def manifest(symmetric):
        """The run's record; symmetric: the frames with exact symmetries."""
        out = [] if a.keep_symmetric else symmetric
        ids = [k for k in train if k not in out]
        if not ids:
            raise ValueError(f"every training frame has exact symmetries: {[k for k in train if k in out]} "
                             "(--keep-symmetric trains on them)")
        trained(ids, out)
        total = a.epochs * len(ids)
        warm = (a.warmup_epochs * len(ids) if a.warmup_epochs is not None else 10. * len(ids) if plateau else WARMUP * total)
        return dict(spec, version="h0-any-v1", stage="H0", recipe="h0_train_any", ao_convention=AO, materials=sorted(a.materials),
                    structure_ids=ids, holdout_ids=[k for k in held if k not in out], symmetric_ids=symmetric,
                    keep_symmetric=a.keep_symmetric, species=layout.species,
                    shells={str(z): s for z, s in layout.shells.items()}, soc=next(iter(seen.values()))[1], training_charge=0.,
                    seed=a.seed, epochs=a.epochs, updates=total, warmup_updates=0 if a.warmup_epochs == 0 else max(2, round(warm)),
                    schedule=dict(dict(name=a.schedule, **(plateau.rule if plateau else {})),
                                  **(in_epochs(a.plateau_updates, len(ids)) if a.plateau_updates else {})),
                    optimizer="AdamW", weight_decay=0., fused=dev.type == "cuda", clip=CLIP, peak_lr=peak, floor_lr=FLOOR,
                    loss=a.loss, loss_scale_eV=SCALE, score_every=a.score_every, fast_kernels=fast, package=A.name,
                    **(dict(blocks=a.blocks, sampler="strata-1", numpy=np.__version__) if a.loss == "sampled" else {}),
                    package_sha256=A.sha256, torch=str(torch.__version__))
    man = None
    if st is not None:                                      # which frames are symmetric was found when the run began
        man = manifest([k for k in train + held if k in st["manifest"].get("symmetric_ids", ())])
        same_run(a.resume, st["manifest"], man)
        there = a.out / "manifest.json"
        if there.is_file():
            same_run(there, json.loads(there.read_text()), json.loads(json.dumps(man)))
    net = build(A, spec, dev, a.seed)
    sums = getattr(net, "reference_operator_onsite_sums", None)
    if sums is not None:                                    # any maps and scales for the checks below, so that they see the sums;
        some = torch.Generator().manual_seed(a.seed)        # the real ones follow when the training frames are known, or from
        with torch.no_grad():                               # the checkpoint
            for c in sums.carriers:
                w = sums.weights[sums._name(c)]
                w.copy_(torch.randn(w.shape, generator=some))
                sums.scale(c).fill_(1.)
    opt = torch.optim.AdamW([dict(params=[q for m in parts for q in m.parameters()], family=name)
                             for name, parts in families(net).items()], lr=FLOOR, weight_decay=0., fused=dev.type == "cuda")
    emit("network", species=layout.species, shells=layout.shells, head=layout.mult, soc=next(iter(seen.values()))[1],
         device=str(dev), fast_kernels=fast, plain_because=why,
         build_s=round(time.monotonic() - t0, 1), parameters=sum(q.numel() for g in opt.param_groups for q in g["params"]),
         **({} if A.onsite is None else dict(onsite=onsite_carriers(A, net, layout))))

    set_mode(A, net, False, fast)
    frames, symmetric, failed, good = {}, [], {}, False     # good: a training frame has passed as it is
    cuts = {}
    block_map, home = BlockMap(layout), "cpu" if a.labels_in == "memory" else None

    def drawn(k, raw, frame=None, symmetric=False):
        """The frame with its loss on drawn blocks and without the decoder's tables; compared with the decoder if its Frame is
        there. None: its pairs do not show how all its blocks are decoded."""
        if frame is not None and not block_map.learn(net, raw, frame):
            emit("sampled", frame=k, blocks=None, note="its pairs do not show how all its blocks are decoded: "
                 + ("full loss" if k in train else "scored by the decoder"))
            return None
        f = Drawn(A, net, layout, raw, spec, a.blocks if k in train else None, a.seed, block_map, home)
        off = [None] * 2 if frame is None else f.against(net, frame, not symmetric)
        emit("sampled", frame=k, blocks=f.blocks, of=f.count, against_decoder=off[0], carriers_against_decoder=off[1])
        if frame is not None and not (off[0] < 1.e-5 and (off[1] < TOL or a.norm != "shared")):             # float32; the
            # other norms multiply rounding noise in nearly symmetric frames (symmetry()): there the second is for the log
            raise RuntimeError(f"{k}: by the map the blocks differ from the decoder's by {off[0]:.1e} of the largest, the network's "
                               f"carriers without the decoder's tables from those with them by {off[1]:.1e}")
        return f

    later = []                                              # frames whose blocks on the atoms wait for another frame's map

    def onsite(k, raw, frame=None):
        """With --onsite-sums: is there more in the label's blocks on the atoms than the self loops and the sums hold? The products
        of the residual head do not count: from finished networks they are known to give next to nothing of it."""
        if not a.onsite_sums:
            return
        if not block_map.covers(raw) and (frame is None or not block_map.learn(net, raw, frame)):
            later.append(k)
            return
        rest = block_map.onsite_rest(raw, A.onsite.self_loop_carriers(net.geometry_model.backbone) | set(() if sums is None else sums.carriers))
        emit("onsite", frame=k, **{q[:-2] + "meV": 1e3 * v for q, v in rest.items()})
        if 1e3 * rest["left_rms_eV"] > a.onsite_rest:
            raise RuntimeError(f"{k}: the blocks on the atoms hold {1e3 * rest['left_rms_eV']:.2g} meV (RMS) in parts that neither the trunk's "
                               "self loops nor sums over the neighbours have (magnetism? --onsite-rest sets the limit)")
    pairs, met, together = lambda k: {(z, y) for z in seen[k][0] for y in seen[k][0]}, set(), set()        # noqa: E731
    ids = train + held if man is None else man["structure_ids"] + man["holdout_ids"]
    count = min(a.check_frames, len(ids)) if a.norm == "shared" else len(ids)
    look = {ids[i * len(ids) // count] for i in range(count)}
    for k in ids:
        whole = raw = right = None                          # the last one's label and tables
        raw = read(a.root, k, metas[k], layout, a.cutoff)
        same = (raw.i == raw.j) & (raw.T == 0).all(1)       # the pairs of elements within the cutoff, an atom with itself apart
        near = {(raw.Z[i], raw.Z[j], o) for i, j, o in {*zip(raw.i.tolist(), raw.j.tolist(), same.tolist())}}
        if raw.cut:
            cuts[k] = raw.cut
        done = man is not None and good                     # a run that goes on: the first good frame is enough
        if done or k not in look and near <= met:
            if not done:
                emit("labels", frame=k, label_partners_eV=raw.lack, cut=raw.cut)
            whole = None if a.loss == "sampled" and block_map.covers(raw) else Frame(A, net, layout, raw, spec, home)
            frames[k] = a.loss == "sampled" and drawn(k, raw, whole, done and k in man["symmetric_ids"]) or whole
            onsite(k, raw, whole)
            continue
        whole = Frame(A, net, layout, raw, spec, home)
        own, moved, right = check(A, net, layout, raw, spec, dict(both=((.5, .3, .7), True)) if met else MOVES, whole.input)
        par = None
        if fast and right is not None and not met:
            par = fast_against_plain(A, net, whole if right is raw else Frame(A, net, layout, right, spec))
            set_mode(A, net, False, fast)
        worst = max(own.values()) / TOL
        emit("checks", frame=k, passed=moved is None, label_partners_eV=raw.lack, cut=raw.cut, relative=own, atoms_moved=moved,
             of_tolerance=worst, borderline=1 / 3 < worst < 3, fast_against_plain=par)
        if par and not all(v <= 1.e-3 for v in par.values()):
            raise RuntimeError("the fast kernels differ from the plain path (--plain leaves them out)")
        if right is None:
            failed[k] = own, moved
        else:
            met |= near
            together |= pairs(k)
        good = good or moved is None and k in train
        if man is None and moved is not None:
            if right is not None and count < len(ids):
                raise RuntimeError(f"{k} passes only with its atoms moved: --check-frames {len(ids)} looks for all such frames")
            symmetric.append(k)
            if not a.keep_symmetric:
                continue
        frames[k] = a.loss == "sampled" and drawn(k, raw, whole, moved is not None) or whole
        onsite(k, raw, whole)
    whole = raw = right = None
    again, later = later, []
    for k in again:
        onsite(k, read(a.root, k, metas[k], layout, a.cutoff))
    if later:
        emit("onsite", frames=later, note="no frame shows how their blocks on the atoms are decoded: their labels were not looked at")
    if cuts:
        emit("labels_cut", cutoff_A=a.cutoff, frames=len(cuts), worst={q: max(v[q] for v in cuts.values()) for q in (
             "largest_eV", "share_of_norm", "share_of_offsite_norm")}, note="the labels reach further than --cutoff: H beyond it is left out")
    wrong = {k: v for k, v in failed.items() if len(seen[k][0]) > 2 or not pairs(k) <= together}
    if wrong:
        raise RuntimeError(f"the prediction does not transform as the labels do, neither as it is nor with the atoms moved by "
                           f"{SHAKE} A; that is right only for one or two atoms, with another frame of the same elements that "
                           f"passes: {wrong}")
    if man is None:
        man = manifest(symmetric)
    if man["symmetric_ids"]:
        emit("symmetric", frames=man["symmetric_ids"], kept=a.keep_symmetric,
             note="no held-out frame is left: the best checkpoint is that of the training frames' score"
             if held and not man["holdout_ids"] else None)
    train, held, total, warm = (man[k] for k in ("structure_ids", "holdout_ids", "updates", "warmup_updates"))
    n, limit = len(train), total if a.stop_after is None else min(a.stop_after, total)
    if plateau:
        plateau.rule = {k: v for k, v in man["schedule"].items() if k != "name"}
    if sums is not None and st is None:                     # of the frames trained on, those with exact symmetries left out
        with torch.no_grad():
            for w in sums.weights.values():
                w.zero_()
        sums.fit_scales([u.to(dev) for u in geometry(a.root, k, metas[k], layout, sums.reach)] for k in train)
    step, best = (0, None) if st is None else restore(a.resume, st, net, opt, plateau)
    if step > limit:
        raise ValueError(f"{a.resume} is at update {step}, past {limit}")
    del st
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "manifest.json").write_text(json.dumps(man, indent=2) + "\n")
    log = (a.out / "log.jsonl").open("a", buffering=1)
    log.write("".join(line + "\n" for line in early))
    emit("frames", root=str(a.root), train=train, held=held, atoms=sorted({len(Z) for Z, _, _ in seen.values()}),
         pairs=[int(min(f.shape[0] for f in frames.values())), int(max(f.shape[0] for f in frames.values()))],
         label_elements=sum(f.elements for f in frames.values()), ready_s=round(time.monotonic() - t0, 1),
         gpu_GB=round(torch.cuda.memory_allocated() * 1e-9, 2) if dev.type == "cuda" else None)

    old = a.resume and a.resume.with_name("best.pt")
    if old and old.is_file() and not (a.out / "best.pt").exists():
        shutil.copyfile(old, a.out / "best.pt")             # going on in a new directory

    def score(step, r=None):
        """Validation scores (training frames if nothing is held out); keeps the last checkpoint and, at the regular
        steps (a stop in between must not change the run), the best one. The untrained network is scored, not kept."""
        nonlocal best
        set_mode(A, net, False)
        r = r or evaluate(net, [frames[k] for k in held or train])
        emit("score", step=step, epoch=step / n, of="held out" if held else "training", **r)
        new = step and (step % (n * a.score_every) == 0 or step == total) and (best is None or r["rmse_meV"] < best["rmse_meV"])
        best = dict(step=step, rmse_meV=r["rmse_meV"], of="held out" if held else "training") if new else best
        if step:
            save(a.out / "last.pt", net, opt, man, step, best, score=r["rmse_meV"], plateau=plateau)
            if new:
                save(a.out / "best.pt", net, opt, man, step, best, score=r["rmse_meV"], plateau=plateau)
        set_mode(A, net, True)
        return r

    result = score(0) if step == 0 else None
    set_mode(A, net, True)
    emit("start" if a.resume is None else "resume", step=step, limit=limit, updates=total, warmup=warm)
    recent, tick, at = [], time.monotonic(), step
    while step < limit:
        k = order_of(train, a.seed, step // n)[step % n]
        L, ng, no = update(net, opt, frames[k], step + 1, total, warm, peak, step // n, plateau and plateau.state["scale"])
        step += 1
        recent.append(L)
        now_scored = None
        if plateau:
            plateau.add(L)
            if step % n == 0 and step < warm:
                plateau.epoch(counted=False)
            elif step % n == 0:
                if held:
                    set_mode(A, net, False)
                    now_scored = evaluate(net, [frames[k] for k in held])
                    set_mode(A, net, True)
                plateau.epoch((now_scored["rmse_meV"] / (1e3 * SCALE))**2 if held else None)
                s = plateau.state
                emit("epoch", epoch=step // n, step=step, of="held out" if held else "training",
                     rmse_meV=now_scored["rmse_meV"] if held else None, smoothed_rmse_meV=1e3 * SCALE * math.sqrt(s["mean"]),
                     best_smoothed_rmse_meV=1e3 * SCALE * math.sqrt(s["best"]), without_better=s["bad"], cooldown=s["rest"],
                     next_lr=[max(FLOOR, v * s["scale"]) for v in peak.values()])
        if step % 25 == 0 or step in (1, limit):
            now = time.monotonic()
            emit("update", step=step, epoch=(step - 1) // n + 1, frame=k, rmse_meV=1e3 * SCALE * math.sqrt(L),
                 recent_rmse_meV=1e3 * SCALE * math.sqrt(np.mean(recent)), lr=[g["lr"] for g in opt.param_groups],
                 gradient_norms=[ng, no], s_per_update=round((now - tick) / (step - at), 4),
                 peak_GB=round(torch.cuda.max_memory_allocated() * 1e-9, 2) if dev.type == "cuda" else None)
            recent, tick, at = [], now, step
        if step % (n * a.score_every) == 0 or step == limit:
            result = score(step, now_scored)
            tick = time.monotonic()
    if step == total:
        set_mode(A, net, False)
        if result is None:
            result = evaluate(net, [frames[k] for k in held or train])
        save(a.out / "final.pt", net, opt, man, step, best, final=True, score=result["rmse_meV"], plateau=plateau)
        train_rmse = {q: v for q, v in evaluate(net, [frames[k] for k in train]).items() if q != "frames"}
        emit("done", step=step, held_out=result if held else None, training=train_rmse, best=best,
             seconds=round(time.monotonic() - t0))
    else:
        emit("stopped", step=step, of=total, best=best, seconds=round(time.monotonic() - t0))
    log.close()
    return result


if __name__ == "__main__":
    main()
