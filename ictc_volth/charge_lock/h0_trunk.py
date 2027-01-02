"""The geometry trunk of a trained H0 decoder, frozen, as the representation that physical quantities are read
out of: here the short-range energy (short_range.ShortRange, kind 'h0').

Per-atom features, O(3) invariants of the trunk's final node carriers (no column depends on
the position or the orientation of the slab, which would give net forces):
  the l = 0 node features (head_hidden_dim of them, after the decoder's node adapter) and, per non-scalar
  carrier block (l, parity, w) of shape (N, w, 2l + 1), the upper triangle of its Gram matrix B B^T / (2l + 1).
The default network at 8 A: 128 + 7 blocks of 32 -> 3824 features.

The trunk sees positions, atomic numbers, the cell and a directed in-plane periodic neighbour list within its
environment cutoff (cutoff + skin, where its messages vanish C2); no charge, electron count, mu or field, so
an energy read out of it is a function of the positions alone and the lock's analytic structure (E* quadratic
in n, Omega, the circuit's exact charge update) is untouched. Forces: autograd through the trunk.

Caveats of the trained trunk:
  - spec['norm'], the norm of the backbone's node / edge updates the H0 was trained with ('graph', 'hybrid' or
    'per-l'; None: the checkpoint's): from_h0_checkpoint reads it from the checkpoint's manifest (no 'norm'
    there: 'graph') and refuses an explicit spec['norm'] that differs. 'graph' averages over the
    whole graph, so an atom's features depend weakly on every atom of the frame, also beyond the cutoff (not a
    sum of local energies; one frame per call); the per-row RMS norms ('hybrid', 'per-l',
    'shared': the default of scripts/train_h0.py) are strictly local;
  - spec['cutoff_A'], spec['skin_A'], spec['layout']: the checkpoint's too, where its manifest has them (radial
    grid, envelope and graph go with the weights); a spec value that is neither the default nor the checkpoint's
    is refused, and so are weights whose radial grids are not those of the cutoff and skin;
  - its species table is fixed at training; other elements are refused here (the trunk
    itself would map them silently to its first species);
  - spec['model'], entries of the decoder's configuration that are not the default's (species, shells): the
    'model_config' of the checkpoint's manifest (scripts/train_h0.py).

Code: the decoder classes come from the package named by spec['package'] (default this package). An H0
checkpoint must be loaded with the code it was trained with: e.g. a snapshot of the Hamiltonian repository
vendored under another top-level name (its absolute imports renamed), spec['package'] = that name.

Bases: the decoder builds its CG and matrix bases at construction from null vectors of degenerate eigenspaces
(complex SVD) and fixes each CG tensor's sign by its largest component, which is a tie of opposite signs for
the couplings l1 + l2 + l3 odd, so that rounding decides: the bases depend on LAPACK, its thread count and the
machine, and with other bases the energies and forces read out change noticeably. The
package caches them per process (lru_cache), so the first construction in a process decides for all later
ones. The decoder is built with torch's thread count set to spec['build_threads'] (that of the H0 training
process, 4), and every trunk is checked: from_h0_checkpoint compares the rebuilt bases with the checkpoint's
serialized ones (a checkpoint without them is refused), and a trunk rebuilt from a head's checkpoint
(short_range.load_short) with the bases it was trained with, kept in the trunk's state (H0Trunk.bases). The
comparison is made in the reference's precision (float32 for an H0 checkpoint), before the cast to the
spec's dtype.

Precision: the trunk keeps its own precision (float32 and complex64 bases by default), cast with the
package's models.precision.cast_module_scientific_precision, never Module.to(dtype), which would drop the
imaginary parts of the double-cover bases. It is therefore not a submodule of the head: the head's .to()
does not touch it. Positions enter in the trunk's dtype; gradients flow back to the caller's positions.

Units: angstrom.
"""
from __future__ import annotations

import hashlib
import importlib
import inspect
import json
from pathlib import Path

import torch

from .lock import plane_graph

SPEC = dict(package="ictc_volth", environment="reference", cutoff_A=8.0, skin_A=0.5,
            tier="full", layout="authoritative-parity", dtype="float32", build_threads=4, norm=None)
NORMS = ("graph", "hybrid", "per-l", "shared")


def full_spec(spec):
    """The spec a trunk is built with: norm None or absent (every spec written before the key) is 'graph'."""
    spec = dict(SPEC if spec is None else spec)
    if spec.get("norm") is None:
        spec["norm"] = "graph"
    if spec["norm"] not in NORMS:
        raise ValueError(f"unknown H0 norm {spec['norm']!r} (one of {NORMS})")
    return spec


def env_cutoff(spec):
    """The trunk's environment cutoff (A): its messages vanish there."""
    return float(spec["cutoff_A"]) + float(spec["skin_A"])


def _cast(module, dtype, device, package):
    try:
        cast = importlib.import_module(f"{package}.models.precision").cast_module_scientific_precision
    except (ImportError, AttributeError) as err:
        raise ImportError(f"{package}.models.precision.cast_module_scientific_precision is needed to move the "
                          f"H0 decoder (complex bases)") from err
    return cast(module, dtype, device=device)


def build_decoder(spec, device=None, dtype=None):
    """A Hamiltonian decoder of the spec's layout (untrained), frozen, in eval mode, in `dtype` (default the
    spec's)."""
    spec = full_spec(spec)
    pkg = spec["package"]
    config = importlib.import_module(f"{pkg}.models.bi2te3_reference_f_model_config").bi2te3_reference_f_model_config
    cls = importlib.import_module(f"{pkg}.models.mpnn_hamiltonian").HamiltonianMPNN
    threads = torch.get_num_threads()
    if spec.get("build_threads"):
        torch.set_num_threads(int(spec["build_threads"]))   # the bases' signs (module docstring)
    try:
        cfg = config(spec["environment"], cutoff_angstrom=float(spec["cutoff_A"]),
                     environment_skin_angstrom=float(spec["skin_A"]), capacity_tier=spec["tier"],
                     layout_contract=spec["layout"])
        model = spec.get("model") or {}              # other species and shells than the default's
        if model.get("equivariant_norm", spec["norm"]) != spec["norm"]:
            raise ValueError(f"spec norm {spec['norm']!r}, but its model has {model['equivariant_norm']!r}")
        cfg.update(model)
        cfg["equivariant_norm"] = spec["norm"]       # the backbone's node / edge update norms
        dec = cls(**cfg)
        asked, has = cfg.get("backbone_max_l") or 4, getattr(dec.backbone, "backbone_max_l", 4)
        if has != asked:
            raise ValueError(f"{pkg} made a trunk of largest degree {has}, not {asked}: code from before it could be chosen")
    finally:
        torch.set_num_threads(threads)
    _cast(dec, dtype or getattr(torch, spec["dtype"]), device, pkg)
    if abs(float(dec.ictd_fusion_environment_cutoff_angstrom) - env_cutoff(spec)) > 1e-12:
        raise ValueError("the decoder's environment cutoff differs from the spec's cutoff + skin")
    return dec.eval().requires_grad_(False)


def _load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:                                 # numpy RNG states etc.: the H0 project's own checkpoint
        return torch.load(path, map_location="cpu", weights_only=False)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _code_sha256(package):
    """sha256 of the package's Python sources (relative paths and bytes, sorted): the decoder code's identity."""
    root = Path(importlib.import_module(package).__file__).resolve().parent
    h = hashlib.sha256()
    for f in sorted(root.rglob("*.py")):
        h.update(str(f.relative_to(root)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def _dtype_name(tensors):
    """'float64' if any reference basis is double (float64 or complex128), else 'float32'."""
    return "float64" if any(t.dtype in (torch.float64, torch.complex128) for t in tensors.values()) else "float32"


def check_trunk(want, trunk, who, other_code=False):
    """Is this the trunk that a network (who) with the config['h0'] want was built on? Its spec, layout and H0 checkpoint, and
    its decoder code: the same sha256 (under any package name), or, where none was recorded, the same package. other_code:
    any code (h0_reference compares the results)."""
    got, spec, sha = trunk.config(), full_spec(want["spec"]), want.get("code_sha256")
    same = bool(sha) and got["code_sha256"] == sha
    package = got["spec"]["package"] if other_code or same else spec["package"]
    if (got["dim"] != want["dim"] or got["spec"] != dict(spec, package=package)
            or got["layout"] != tuple(map(tuple, want["layout"]))):
        raise ValueError(f"this trunk's spec, layout or feature count differs from the {who}'s")
    if want["source"].get("sha256") and got["source"].get("sha256") != want["source"]["sha256"]:
        raise ValueError(f"this trunk comes from another H0 checkpoint than the {who}'s")
    if sha and not (same or other_code):
        raise ValueError(f"this trunk's decoder code differs from the code the {who} was trained with (code_sha256)")


class H0Trunk:
    """A frozen H0 geometry trunk. state: the decoder's state dict (strict); source: provenance (a dict);
    bases: reference values of the decoder's non-persistent buffers (its CG and matrix bases), checked after
    the rebuild (module docstring), or None: the trunk then records its own (self.bases), for its heads. Every
    reference name must exist and agree; a rebuilt name missing from the reference is refused unless it is an
    alias (the same tensor) of a reference name: a float64 build shares tensors between modules, and a
    reference listed by the default named_buffers() keeps one name per shared tensor."""

    def __init__(self, spec=None, state=None, source=None, device=None, bases=None):
        self.spec = full_spec(spec)
        self.dtype = getattr(torch, self.spec["dtype"])
        ref = {k: v.detach().cpu() for k, v in bases.items()} if bases else None
        check_dtype = getattr(torch, _dtype_name(ref)) if ref else self.dtype
        self.decoder = build_decoder(self.spec, None, check_dtype)
        if state is not None:
            grids = {k: v.cpu().double() for k, v in self.decoder.named_buffers() if ".gaussian_" in k}
            bad = [k for k, v in grids.items() if k in state and v.shape == state[k].shape    # (the envelopes are not in the weights)
                   and not torch.allclose(v, state[k].cpu().double(), rtol=1e-5, atol=1e-5)]
            if bad:
                raise ValueError(f"these weights are of a network with another cutoff + skin or other radial grids than the "
                                 f"spec's ({self.spec['cutoff_A']} A + {self.spec['skin_A']} A): {bad}")
            self.decoder.load_state_dict(state, strict=True)
        self.decoder.requires_grad_(False)
        self.source = dict(source or {})
        own = self._basis_buffers()
        if ref is not None:
            live = {k: v.detach().cpu() for k, v in self.decoder.named_buffers(remove_duplicate=False)}
            bad = [(k, "missing") for k in ref if k not in live]
            for k, v in ref.items():
                if k in live and (live[k].shape != v.shape
                                  or not torch.allclose(live[k].to(v.dtype), v, rtol=1e-6, atol=5e-7)):
                    bad.append((k, "differs"))
            # a name absent from the reference is accepted only as an alias of a checked tensor (a reference
            # saved with the default, de-duplicating named_buffers() lists one name per shared tensor)
            bufs = dict(self.decoder.named_buffers(remove_duplicate=False))
            checked = [bufs[k] for k in ref if k in bufs]
            bad += [(k, "not in the reference") for k in sorted(set(own) - set(ref))
                    if not any(bufs[k].is_set_to(t) for t in checked)]   # same storage, offset, size, stride
            if bad:
                raise RuntimeError(f"rebuilt H0 bases differ from the reference ({len(bad)} of {len(ref)}): "
                                   f"{bad[:6]}")
            self.source["bases_checked"] = len(ref)
        self.bases = ref if ref is not None else own
        if check_dtype != self.dtype or device is not None:
            _cast(self.decoder, self.dtype, device, self.spec["package"])
        self.code_sha256 = _code_sha256(self.spec["package"])
        self.rc = env_cutoff(self.spec)
        sm = self._species_map().detach().cpu()
        self.species = sorted(int(z) for z in torch.nonzero(sm >= 0).flatten().tolist())
        self.layout = tuple((int(l), int(p), int(w)) for l, p, w in self.decoder.geometry_node_nonscalar_carrier_layout())
        self.dim = int(self.decoder.head_hidden_dim) + sum(w * (w + 1) // 2 for _, _, w in self.layout)

    def _species_map(self):
        """The backbone's Z -> species index table (-1: not a species of the trunk)."""
        return self.decoder.backbone.species_map

    def _basis_buffers(self):
        """The decoder's non-persistent buffers (bases built at construction), on the CPU, every name (a
        tensor shared by several modules under each of them)."""
        persistent = set(self.decoder.state_dict())
        return {k: v.detach().cpu().clone() for k, v in self.decoder.named_buffers(remove_duplicate=False)
                if k not in persistent}

    @staticmethod
    def bases_from_source(source):
        """The reference bases of the H0 checkpoint a trunk was read from (source['path'], with its sha256
        and prefix), or None if that file is gone or has changed."""
        path, sha = (source or {}).get("path"), (source or {}).get("sha256")
        if not path or not sha or not Path(path).is_file() or _sha256(path) != sha:
            return None
        st = _load(path)
        prefix = source.get("prefix", "geometry_model.")
        ref = {k[len(prefix):]: v for k, v in (st.get("basis_reference") or {}).items() if k.startswith(prefix)}
        return ref or None

    @classmethod
    def from_h0_checkpoint(cls, path, spec=None, device=None, prefix="geometry_model."):
        """The trunk of an H0 project checkpoint (torch file with 'model', the full model's state dict, whose
        decoder is under `prefix`, and 'basis_reference', its non-persistent bases): the decoder's state loaded
        strictly, the rebuilt bases compared with the serialized ones (a basis built differently, e.g. another
        LAPACK choice in a degenerate eigenspace, would silently change the trunk). The norm is the checkpoint's
        (its manifest's 'norm', else 'graph'); a spec['norm'] other than None must equal it. cutoff_A and skin_A
        are its manifest's as well, where it has them (else the spec's), and so are the species and shells
        ('model_config'). Its receipt or manifest must name the package's sign convention of the ABACUS orbitals
        ('ao_convention'): the bases do not show it, and a checkpoint from before the signs were corrected names none."""
        st = _load(path)
        state = {k[len(prefix):]: v for k, v in st["model"].items() if k.startswith(prefix)}
        if not state:
            raise ValueError(f"no '{prefix}' entries in {path}")
        ref = {k[len(prefix):]: v for k, v in (st.get("basis_reference") or {}).items() if k.startswith(prefix)}
        if not ref:
            raise ValueError(f"{path} has no '{prefix}' bases in 'basis_reference': the rebuilt trunk could "
                             f"not be checked (module docstring)")
        receipt = st.get("receipt")
        manifest = st.get("manifest") if isinstance(st.get("manifest"), dict) else {}
        code = importlib.import_module(f"{full_spec(spec)['package']}.backends.ictd_orbital").ABACUS_AO_CONVENTION
        said = {d["ao_convention"] for d in (receipt, manifest) if isinstance(d, dict) and d.get("ao_convention")}
        if said != {code}:
            raise ValueError(f"{path}: the sign convention of its ABACUS orbitals is {sorted(said) or 'not recorded'}, this code's is "
                             f"{code!r}: an H0 trained before the signs were corrected cannot be used")
        norm = manifest.get("norm", "graph")         # the norm the H0 was trained with
        why = "its manifest's 'norm'" if "norm" in manifest else "no 'norm' in its manifest: read as 'graph'"
        asked = (SPEC if spec is None else spec).get("norm")
        if asked is not None and asked != norm:
            raise ValueError(f"spec norm {asked!r}, but {path} has norm {norm!r} ({why}); pass norm None to take "
                             f"the checkpoint's")
        built = dict(full_spec(spec), norm=norm)
        for key, kind in (("cutoff_A", float), ("skin_A", float), ("layout", str)):
            if key in manifest:
                if kind(built[key]) not in (SPEC[key], kind(manifest[key])):
                    raise ValueError(f"spec {key} {built[key]!r}, but {path} was trained with {manifest[key]!r}")
                built[key] = kind(manifest[key])
        model = manifest.get("model_config") or None
        plain = lambda m: json.dumps({k: v for k, v in (m or {}).items() if k != "backbone_max_l" or v not in (None, 4)},  # noqa: E731
                                     sort_keys=True, default=lambda v: v.tolist())    # (numpy, tensors; 4 is the default)
        if built.get("model") and plain(built["model"]) != plain(model):
            raise ValueError(f"spec model {built['model']!r}, but {path} was trained with {model or 'none in its manifest'!r}")
        built.pop("model", None)
        if model:
            built["model"] = dict(model)
        try:
            return cls(built, state,
                       dict(path=str(Path(path).resolve()), sha256=_sha256(path), prefix=prefix,
                            receipt=receipt if isinstance(receipt, dict) else None), device, bases=ref)
        except torch.cuda.OutOfMemoryError:
            raise
        except RuntimeError as err:
            raise RuntimeError(f"{path}, built with norm {norm!r} ({why}): {err}") from err

    def to(self, device):
        _cast(self.decoder, self.dtype, device, self.spec["package"])
        return self

    def enable_hp(self, enabled=True, first_order=False):
        """The package's eager O3-HP runtime on the decoder (models.hp_runtime.configure_eager_hp, default
        options): indexed tensor products on CUDA FP32 (no CUDA graphs, no compile); with coordinates that
        require grad, its indexed PyTorch path, second derivatives included. first_order: with such coordinates
        kernels that differentiate in each bond's own frame instead (bond_frame_geometry), where they do not apply
        the angular kernels with their harmonic adjoint (banked_geometry): faster, the more so in large cells; for forces in dynamics, not for derivatives of forces. Elsewhere (CPU, float64) the
        reference path stays. Rounding-level differences only (float32 reduction order). Returns whether a
        fast path is active (False also for a package without the runtime); enabled=False restores the
        reference path. Call after moving the trunk."""
        name = f"{self.spec['package']}.models.hp_runtime"
        try:
            hp = importlib.import_module(name)
        except ImportError as err:
            if enabled and err.name != name:
                raise
            return False
        takes = inspect.signature(hp.configure_eager_hp).parameters if hasattr(hp, "configure_eager_hp") else ()
        if "enabled" not in takes:                    # no runtime, or one that could not be switched off again
            return False
        fast = {k: True for k in ("banked_geometry", "bond_frame_geometry") if first_order and k in takes}    # (an older one lacks them)
        if "frame_max_rank" in takes and getattr(self.decoder.backbone, "backbone_max_l", 4) > 5:
            fast["frame_max_rank"] = 7                # the default, 5, leaves out the layers of a trunk of larger degree
        return bool(hp.configure_eager_hp(self.decoder, enabled=enabled, **fast))

    @property
    def device(self):
        return self._species_map().device

    def config(self):
        """What a head records: the spec, the provenance, the feature count, the decoder code's sha256."""
        return dict(spec=self.spec, source=self.source, dim=self.dim, species=self.species, layout=self.layout,
                    code_sha256=self.code_sha256)

    def bases_sha256(self):
        """sha256 of the reference bases (names, shapes, bytes): with the code's and the state's, the trunk."""
        h = hashlib.sha256()
        for k in sorted(self.bases):
            v = self.bases[k].contiguous()
            h.update(f"{k}{tuple(v.shape)}{v.dtype}".encode())
            h.update((torch.view_as_real(v) if v.is_complex() else v).numpy().tobytes())
        return h.hexdigest()

    def state(self):
        return {k: v.detach().cpu() for k, v in self.decoder.state_dict().items()}

    def check_species(self, Z):
        sm = self._species_map()
        Z = torch.as_tensor(Z).long()
        bad = (Z < 0) | (Z >= len(sm))
        if not bool(bad.any()):
            bad = sm.to(Z.device)[Z] < 0
        if bool(bad.any()):
            raise ValueError(f"elements {sorted(set(Z[bad].tolist()))} are not in the H0 trunk's species "
                             f"{self.species}")

    def carriers(self, x, cell, Z, backend, pairs=None, verify_pairs=True, lmax=None):
        """The trunk's final node carriers in its dtype, differentiable in x: the l = 0 node features
        (N, head_hidden_dim) and the non-scalar blocks (N, w, 2l + 1) of self.layout with l <= lmax (None:
        all), in layout order. A block (l, p) transforms under a rotation R as the package's harmonics of
        degree l (backends.ictd_orbital.harmonic_values: Y(R u) = D(R) Y(u), b -> b D(R)^T), and under the
        inversion as p. pairs: as plane_graph's."""
        Z = torch.as_tensor(Z, device=x.device).long()
        self.check_species(Z)
        cell = torch.as_tensor(cell, device=x.device).to(x.dtype)
        i, j, _, _, sh = plane_graph(x, cell, self.rc, backend, pairs, verify_pairs, shifts=True)
        dt = self.dtype
        node, blocks = self.decoder.geometry_node_invariant_features_graph(
            x.to(dt), Z, i, j, sh.to(dt), cell.to(dt), strict_self_loops_already_present=False,
            include_nonscalar_carriers=True, edge_model_parallel=False)
        if len(blocks) != len(self.layout):
            raise RuntimeError(f"{len(blocks)} carrier blocks, layout {self.layout}")
        for b, (l, _, w) in zip(blocks, self.layout):
            if b.shape[1:] != (w, 2 * l + 1):
                raise RuntimeError(f"carrier block of shape {tuple(b.shape)}, layout {(l, w)}")
        return node, [b for b, (l, _, _) in zip(blocks, self.layout) if lmax is None or l <= lmax]

    def features(self, x, cell, Z, backend, pairs=None, verify_pairs=True):
        """(N, dim) invariants in the trunk's dtype, differentiable in x. pairs: as plane_graph's."""
        node, blocks = self.carriers(x, cell, Z, backend, pairs, verify_pairs)
        out = [node]
        for b, (l, _, w) in zip(blocks, self.layout):
            tr, tc = torch.triu_indices(w, w, device=b.device)
            out.append((torch.bmm(b, b.transpose(1, 2)) / (2 * l + 1))[:, tr, tc])
        f = torch.cat(out, 1)
        if f.shape[1] != self.dim:
            raise RuntimeError(f"{f.shape[1]} features, expected {self.dim}")
        return f


def carrier_map(node, blocks, mean, scale, proj, cproj, widths=None):
    """The input z (N, rank + sum_k W_k (2 l_k + 1)) of a kind 'h0gnn' head (short_range), in proj's dtype: the
    standardized l = 0 features projected, ((node - mean) / scale) @ proj, then each carrier block's channels
    mixed by its fixed map, b_k -> cproj[k][:, :W_k]^T b_k ((w, W_k): equivariant, no shift; W_k = widths[k],
    all of cproj's columns if widths is None), flattened (channel-major)."""
    cdt = proj.dtype
    parts = [((node.to(cdt) - mean) / scale) @ proj]
    parts += [torch.einsum("nwm,wv->nvm", b.to(cdt), cproj[k] if widths is None else cproj[k][:, :int(widths[k])])
              .flatten(1) for k, b in enumerate(blocks)]
    return torch.cat(parts, 1)
