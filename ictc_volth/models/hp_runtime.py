"""Opt-in eager ICTC-O3-HP for the constant-potential Reference backbone.

The angular, bond-frame and radial code is adapted from the high-performance
version of the authors' ICTC Hamiltonian networks. This model retains its existing coordinate-safe bond
harmonics, cutoff envelopes, directed graph and AO transforms. No weight,
persistent buffer or additional Hamiltonian is constructed by this adapter.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from importlib.util import find_spec

import torch

from ..backends.ictd_orbital import _harmonic_rotation_generator_cpu_f64


_TRACE = ContextVar("ictc_hp_trace", default=None)


@contextmanager
def eager_hp_trace():
    """Count actual convolution paths for a scoped measurement."""
    counts = {}
    token = _TRACE.set(counts)
    try:
        yield counts
    finally:
        _TRACE.reset(token)


def _record(name):
    counts = _TRACE.get()
    if counts is not None:
        counts[name] = counts.get(name, 0) + 1


def eager_cuda_fp32(tensor):
    if (
        not tensor.is_cuda or tensor.dtype != torch.float32
        or torch.is_autocast_enabled() or torch.backends.cuda.matmul.allow_tf32
        or torch.are_deterministic_algorithms_enabled()
        or torch.version.cuda is None
    ):
        return False
    from torch.fx.experimental.proxy_tensor import get_proxy_mode
    from torch._subclasses.fake_tensor import is_fake

    if get_proxy_mode() is not None or is_fake(tensor) or torch._C._are_functorch_transforms_active():
        return False
    with torch.cuda.device(tensor.device):
        return not torch.cuda.is_current_stream_capturing()


def eager_launch_device(tensor):
    return torch.cuda.device(tensor.device)


@lru_cache(maxsize=8)
def _generators(rank):
    return torch.stack([_harmonic_rotation_generator_cpu_f64(rank, axis) for axis in "xyz"])


def _generator_residual(cg, ranks):
    """Maximum relative error of the three infinitesimal SO(3) identities."""
    c = cg.double()
    residual = c.new_zeros((3, *c.shape))
    for slot, l in enumerate(ranks):
        block = c.movedim(slot, 0)
        transformed = _generators(l) @ block.flatten(1)
        residual.add_(transformed.reshape(3, *block.shape).movedim(1, 1 + slot))
    return float(residual.abs().max() / c.abs().max().clamp_min(1.e-30))


@torch.inference_mode(False)
@torch.no_grad()
def _check_cgs(module, cgs):
    # The frame decomposition needs a true intertwiner, not only agreement
    # on the polar axis. Indexed and banked CG maps also share equal ranks.
    if not cgs or any(c.requires_grad or not c.is_floating_point() for c in cgs):
        return False, "expected fixed real CG tensors", 0.
    flat = torch.cat([c.flatten() for c in cgs]).cpu()
    views = flat.split([c.numel() for c in cgs])
    if not torch.isfinite(flat).all():
        return False, "non-finite CG tensors", 0.
    seen = {}
    maximum = 0.
    for spec, buf, values in zip(module.path_specs, cgs, views, strict=True):
        _, source, rank, _, target, _ = spec
        ranks = (source[0], rank, target[0])
        if tuple(buf.shape) != tuple(2 * l + 1 for l in ranks):
            return False, f"wrong CG shape for {ranks}", maximum
        if ranks in seen:
            if not torch.equal(values, seen[ranks]):
                return False, f"inconsistent repeated CG for {ranks}", maximum
            continue
        seen[ranks] = values
        maximum = max(maximum, _generator_residual(values.view(buf.shape), ranks))
        if maximum > 5.e-6:
            return False, f"CG fails the three-axis identity for {ranks}", maximum
    return True, "", maximum


def _cg_status(module):
    """Validate live structural tensors once, including after buffer restores."""
    cgs = tuple(module._buffers[f"cg_{p}"] for p in range(len(module.path_specs)))
    if any(c.is_inference() for c in cgs):
        return False, "unversioned CG tensors", 0.
    versions = tuple((c._version, c.data_ptr(), c.requires_grad) for c in cgs)
    cached = getattr(module, "_hp_cg_status", None)
    if (cached is None or versions != cached[0]
            or any(old is not new for old, new in zip(cached[1], cgs, strict=True))):
        cached = versions, cgs, _check_cgs(module, cgs)
        module._hp_cg_status = cached
    return cached[2]


def audit_eager_hp_basis(model):
    """Return TP basis diagnostics. This does not validate the AO readout."""
    from .mpnn_hamiltonian import _ReferenceSeparateWeightTP

    modules = [(key, m) for key, m in model.named_modules() if isinstance(m, _ReferenceSeparateWeightTP)]
    if not modules:
        raise TypeError("Expected a model containing at least one Reference TP")
    status = {key: _cg_status(module) for key, module in modules}
    return {
        "modules": len(modules),
        "paths": sum(len(m.path_specs) for _, m in modules),
        "maximum_generator_residual": max(item[2] for item in status.values()),
        "fallback": {key: why for key, (ok, why, _) in status.items() if not ok},
    }


def configure_eager_hp(
    model, *, enabled=True, graph_tp=True, banked_angular=True,
    bond_frame=True, bond_frame_training=True, banked_geometry=False, frame_max_rank=5,
    bond_frame_geometry=False,
):
    """Enable HP explicitly on a CUDA FP32 backbone, decoder or CP bundle.

    Call after moving the module to its target device. Set enabled=False
    to restore the original eager implementation. This changes only Python
    runtime attributes. With no Triton, indexed PyTorch contractions remain
    available. CPU, FP64, deterministic and traced calls use the old path.
    Differentiable geometry uses the indexed PyTorch TP by default. Select
    banked_geometry for the Triton harmonic adjoint. With frozen TP weights,
    bond_frame_geometry selects a rotation-generator derivative in each
    bond's local frame. Unsupported geometries or trainable TP weights use
    the angular adjoint. All keep the full derivative with respect to the
    original coordinates.

    Frozen weights are kept in composed form. Call this again after changing
    them in a way that leaves no version number: through ``.data`` (e.g. a
    hand-written EMA), or by fused optimizer steps before freezing them.

    By default only tensor products up to rank 5 use bond frames. Set
    frame_max_rank=7 to include the final edge layer of Reference-f, and the
    layers of a trunk of largest degree 6 or 7 (backbone_max_l); beyond that
    the conventional CG banks serve all ranks.
    """
    from .mpnn_hamiltonian import (
        ICTDDeepHReferenceBackbone, ICTDFullO3FusionBackbone, _ReferenceSeparateWeightTP,
    )

    decoder = getattr(model, "geometry_model", model)
    backbone = getattr(decoder, "backbone", decoder)
    if not isinstance(backbone, (ICTDDeepHReferenceBackbone, ICTDFullO3FusionBackbone)):
        raise TypeError("Eager HP requires a Reference or Fusion Hamiltonian backbone")
    if frame_max_rank not in (5, 7):
        raise ValueError("frame_max_rank must be 5 or 7")
    weight = backbone.embedding.weight
    # Keep the original reduction order in late-completion Fusion models.
    preserve = (
        isinstance(backbone, ICTDFullO3FusionBackbone)
        and backbone.canonical_trunk and backbone.equivariant_norm == "graph"
        and bool(backbone.final_node_completion_widths)
    )
    active = bool(
        enabled and graph_tp and not preserve and weight.is_cuda
        and weight.dtype == torch.float32 and torch.version.cuda is not None
        and torch.cuda.get_device_capability(weight.device)[0] >= 8
    )
    use_banked = active and banked_angular and find_spec("triton") is not None
    modules = [m for m in backbone.modules() if isinstance(m, _ReferenceSeparateWeightTP)]
    # The CP f-shell extension has rank 6/7 in the final edge update.
    # Ranks outside the selected frame range use conventional CG banks,
    # keeping the node and inner-edge updates eligible for frame kernels.
    ranks = {
        m: max((c[0] for w in (*m.input_stream_widths, m.output_widths) for c in w), default=0)
        for m in modules
    }
    frame_lmax = None
    if use_banked and (bond_frame or bond_frame_training or bond_frame_geometry):
        if backbone.backbone_max_l <= frame_max_rank:
            frame_lmax = max((rank for rank in ranks.values() if rank <= frame_max_rank), default=None)
    backbone._hp_bond_frame_lmax = frame_lmax if bond_frame else None
    backbone._hp_training_frame_lmax = frame_lmax if bond_frame_training else None
    backbone._hp_geometry_frame_lmax = frame_lmax if bond_frame_geometry else None
    ready = False
    for m in modules:
        if active:
            ok, _, _ = _cg_status(m)
            ready |= ok
        else:
            m.__dict__.pop("_hp_cg_status", None)
        m.indexed_graph_fast_path = active
        m.banked_angular_fast_path = use_banked
        m._hp_banked_geometry = bool((banked_geometry or bond_frame_geometry) and use_banked)
        m._hp_frame_geometry = bool(bond_frame_geometry and use_banked)
        m._hp_frame_eligible = ranks[m] <= frame_max_rank
        m._hp_canonical_frame_tiles = (
            frame_lmax is not None and isinstance(backbone, ICTDFullO3FusionBackbone)
            and backbone.canonical_trunk
        )
        # Release transient layouts on reconfiguration. Training and inference
        # also version their own cached plans when parameters or CGs change.
        for attr in ("_training_frame_plan", "_bond_frame_plan", "_banked_angular_plan", "_hp_torque_plan"):
            m.__dict__.pop(attr, None)
    return ready


def try_graph_tp(conv, node, edge, bond, radial, src, dst, cutoff_envelope):
    """Dispatch with live node streams; return None for full eager fallback."""
    sample = next(iter(node.values()))
    edges = src.numel()
    if not edges or not eager_cuda_fp32(sample):
        _record("fallback")
        return None
    tp = conv.tp
    if not _cg_status(tp)[0]:
        _record("incompatible_cg")
        return None
    indices = (src, dst)
    streams = [node, node, edge]
    coordinates = any(value.requires_grad for value in bond.values())
    # The frame backwards assume fixed directions, except the geometric one
    # (_bond_frame_geometry), which gets the live vectors. Never detach bond
    # tensors to enter the others: the angular adjoint is complete.
    if (tp.banked_angular_fast_path and edges >= 2048
            and (not coordinates or getattr(tp, "_hp_banked_geometry", False))):
        geometry = getattr(tp, "_hp_frame_geometry", False) and hasattr(bond, "vectors")
        if ((coordinates and not geometry) or not tp._hp_frame_eligible) and hasattr(bond, "rotations"):
            bond = dict(bond)
        return conv(
            streams, bond, radial, cutoff_envelope, node_indices=indices,
            banked_angular=True,
        )
    if edges >= 4 * sample.shape[0]:
        _record("indexed_geometry" if coordinates else "indexed")
        return conv(streams, bond, radial, cutoff_envelope, node_indices=indices)
    _record("fallback")
    return None
