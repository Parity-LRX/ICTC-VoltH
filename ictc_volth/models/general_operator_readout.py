"""Geometry-shared readout expansion and integrable operator corrections.

No material, shell-pair, or angular-momentum subset is hardcoded here.
Readout carriers and output multiplicities come from the admitted decoder.
The invariant-gated features enrich an existing carrier, but do not create
irreps absent from the backbone. Real-spin-scalar projection is an explicit
data capability, not a claim that nspin=4 DMR is a full complex density.
"""
from __future__ import annotations

from collections.abc import Mapping
import copy
import itertools
import math

import torch
from torch import nn

from .shared_norm import shared_rms

Carrier = tuple[int, int]


def _key(carrier: Carrier) -> str:
    return f"l{carrier[0]}_{'even' if carrier[1] == 1 else 'odd'}"


class GeneralChannelGramFeatures(nn.Module):
    """Signed same-irrep correlations, with no material or target labels.

    Mix only multiplicity channels, never magnetic components. The dot
    product of two copies of the same (l, parity) is an even O(3) scalar.
    Use all channels when they fit, otherwise a fixed private-seed Gaussian
    projection. Strict upper triangles add cross-channel information; they
    do not manufacture new equivariant directions or imply a complete basis.
    """

    def __init__(self, widths: Mapping[Carrier, int], *, channels: int,
                 seed: int = 73183, dtype=None):
        super().__init__()
        if channels < 2:
            raise ValueError("at least two Gram channels required")
        self.in_widths = dict(sorted(widths.items()))
        self.plan = []
        self.out_width = 0
        dtype = torch.get_default_dtype() if dtype is None else dtype
        generator = torch.Generator(device="cpu").manual_seed(seed)
        for carrier, width in self.in_widths.items():
            l, parity = carrier
            if l < 0 or parity not in (-1, 1) or width < 1:
                raise ValueError("invalid input O(3) carrier")
            k = min(channels, width)
            if k < 2:
                continue
            if k == width:
                mixing = torch.eye(width, dtype=dtype)
            else:
                mixing = torch.randn(k, width, generator=generator, dtype=dtype)
                mixing = mixing/mixing.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            key = _key(carrier)
            self.register_buffer(f"mix_{key}", mixing)
            self.register_buffer(f"pairs_{key}", torch.triu_indices(k, k, offset=1))
            self.plan.append(carrier)
            self.out_width += k*(k-1)//2
        if not self.out_width:
            raise ValueError("Gram features need at least one carrier with two multiplicity channels")

    def forward(self, normalized):
        if set(normalized) != set(self.in_widths):
            raise ValueError("Gram carrier metadata changed")
        features = []
        for carrier in self.plan:
            x = normalized[carrier]
            if x.ndim != 3 or x.shape[1:] != (self.in_widths[carrier], 2*carrier[0]+1) or x.is_complex():
                raise ValueError("real edge/carrier/magnetic tensor required")
            key = _key(carrier)
            y = torch.einsum("kc,ecm->ekm", getattr(self, f"mix_{key}"), x)
            gram = (y@y.transpose(-1, -2))/x.shape[-1]
            rows, cols = getattr(self, f"pairs_{key}")
            features.append(gram[:, rows, cols])
        return torch.cat(features, dim=-1)


class GeneralEquivariantReadout(nn.Module):
    """Zero-start, nonlinear channel readout for an arbitrary O(3) boundary.

    Only invariant scalars drive gates; magnetic components are never given
    independent weights. A row is an atomic edge, not a geometry identifier.
    With ``nonlinear=False`` this provides the fixed-feature linear control.
    The output is in physical carrier units, with ordinary exact autograd;
    no neutral affine shifts or straight-through scales are imported.
    """

    def __init__(self, in_widths: Mapping[Carrier, int],
                 out_widths: Mapping[Carrier, int], *, hidden: int = 64,
                 nonlinear: bool = True, output_scale: float = 0.1,
                 gram_channels: int = 0, shared_norm: bool = False) -> None:
        super().__init__()
        self.shared_norm = bool(shared_norm)
        self.in_widths = dict(sorted(in_widths.items()))
        self.out_widths = dict(sorted(out_widths.items()))
        if not self.in_widths or hidden < 1 or not math.isfinite(output_scale) or output_scale <= 0:
            raise ValueError("positive widths, hidden size and scale required")
        for (l, parity), width in self.in_widths.items():
            if l < 0 or parity not in (-1, 1) or width < 1:
                raise ValueError("invalid input O(3) carrier")
        if any(c not in self.in_widths or w < 0 for c, w in self.out_widths.items()):
            raise ValueError("readout cannot manufacture a missing input carrier")
        self.nonlinear = bool(nonlinear)
        self.output_scale = float(output_scale)
        if gram_channels < 0 or gram_channels == 1 or (gram_channels and not nonlinear):
            raise ValueError("Gram channels must be zero or >=2 and require nonlinear readout")
        self.gram_channels = int(gram_channels)
        invariant_width = sum(self.in_widths.values()) + self.in_widths.get((0, 1), 0)
        self.context = (nn.Sequential(nn.Linear(invariant_width, hidden), nn.SiLU(),
                                      nn.Linear(hidden, hidden), nn.SiLU())
                        if nonlinear else None)
        self.gates = nn.ModuleDict()
        self.outputs = nn.ModuleDict()
        for carrier, width in self.out_widths.items():
            if not width:
                continue
            channels = self.in_widths[carrier]
            if nonlinear:
                self.gates[_key(carrier)] = nn.Linear(hidden, channels)
            self.outputs[_key(carrier)] = nn.Linear(
                channels * (2 if nonlinear else 1), width, bias=carrier == (0, 1))
        for linear in self.outputs.values():
            nn.init.zeros_(linear.weight)
            if linear.bias is not None:
                nn.init.zeros_(linear.bias)
        self.gram_features = (GeneralChannelGramFeatures(self.in_widths, channels=gram_channels)
                              if gram_channels else None)
        self.gram_input = (nn.Linear(self.gram_features.out_width, hidden, bias=False)
                           if self.gram_features is not None else None)
        if self.gram_input is not None:
            nn.init.zeros_(self.gram_input.weight)

    def prepare_features(self, blocks: Mapping[Carrier, torch.Tensor], *, use_gram: bool = True):
        """Shared, parameter-free normalization for identical head layouts."""
        if set(blocks) != set(self.in_widths):
            raise ValueError("carrier layout differs from the admitted readout layout")
        normalized, invariants = {}, []
        rows = next(iter(blocks.values())).shape[0]
        shared = shared_rms(blocks).squeeze(-1) if self.shared_norm else None
        for carrier, channels in self.in_widths.items():
            block = blocks[carrier]
            if block.shape != (rows, channels, 2 * carrier[0] + 1) or block.is_complex():
                raise ValueError("expected real [edges,multiplicity,magnetic] features")
            power = block.square().mean(-1)
            rms = (power.mean(-1, keepdim=True) + 1e-4).sqrt() if shared is None else shared
            normalized[carrier] = block / rms.unsqueeze(-1)
            invariants.append(torch.log1p(power))
        if (0, 1) in normalized:
            invariants.append(normalized[(0, 1)].squeeze(-1))
        prepared = normalized, torch.cat(invariants, dim=-1)
        if self.gram_features is not None and use_gram:
            return (*prepared, self.gram_features(normalized))
        return prepared

    def forward_prepared(self, prepared, *, use_gram: bool = True) -> dict[Carrier, torch.Tensor]:
        normalized, invariants = prepared[:2]
        if self.gram_input is not None and use_gram:
            if len(prepared) != 3:
                raise ValueError("enabled Gram readout requires its shared Gram features")
            context = self.context[0](invariants) + self.gram_input(prepared[2])
            for layer in self.context[1:]:
                context = layer(context)
        else:
            context = self.context(invariants) if self.context is not None else None
        result = {}
        for carrier, width in self.out_widths.items():
            x = normalized[carrier]
            if not width:
                result[carrier] = x.new_zeros((x.shape[0], 0, x.shape[-1]))
                continue
            if context is not None:
                gate = torch.tanh(self.gates[_key(carrier)](context)).unsqueeze(-1)
                x = torch.cat((x, x * gate), dim=1)
            result[carrier] = self.outputs[_key(carrier)](x.transpose(-2, -1)).transpose(-2, -1) * self.output_scale
        return result

    def forward(self, blocks: Mapping[Carrier, torch.Tensor]) -> dict[Carrier, torch.Tensor]:
        return self.forward_prepared(self.prepare_features(blocks))


class GeneralTensorProductFeatures(nn.Module):
    """Metadata-selected CG directions for multiplicity-deficient carriers.

    A scalar gate cannot enlarge an edge's magnetic span. Products of two
    independently mixed input carriers can. All paths obey the triangle and
    parity rules; the plan uses no material, shell-pair, geometry, or target
    labels. Fixed channel mixes define a reproducible feature bank. Ordinary
    autograd still differentiates every product with respect to its inputs.
    No claim of full rank is made for symmetric/degenerate environments.
    """

    def __init__(self, widths: Mapping[Carrier, int], *, channels: int = 4,
                 max_paths: int = 4, seed: int = 73019, dtype=None, shared_norm: bool = False):
        super().__init__()
        self.shared_norm = bool(shared_norm)
        if channels < 1 or max_paths < 1:
            raise ValueError("positive tensor-product channels and path budget required")
        from .ictd_layers import _integer_orbital_cg_cpu_f64
        self.in_widths = dict(sorted(widths.items()))
        self.out_widths = dict(self.in_widths)
        self.plan = []
        dtype = torch.get_default_dtype() if dtype is None else dtype
        generator = torch.Generator(device="cpu").manual_seed(seed)
        for out, width in self.in_widths.items():
            l, parity = out
            if width >= 2*l+1:
                continue
            candidates = []
            sources = [c for c in self.in_widths if 0 < c[0] <= l]
            for left, right in itertools.combinations_with_replacement(sources, 2):
                if left[1]*right[1] != parity or not abs(left[0]-right[0]) <= l <= left[0]+right[0]:
                    continue
                # One identical vector cannot populate an antisymmetric TP.
                if left == right and self.in_widths[left] == 1 and (left[0]+right[0]-l) % 2:
                    continue
                deficient_inputs = sum(self.in_widths[c] < 2*c[0]+1 for c in (left, right))
                candidates.append(((max(left[0], right[0]) >= l, deficient_inputs,
                    (2*left[0]+1)*(2*right[0]+1), abs(left[0]-right[0]), left, right), left, right))
            for _, left, right in sorted(candidates)[:max_paths]:
                index = len(self.plan)
                cg = _integer_orbital_cg_cpu_f64(left[0], right[0], l, "component").to(dtype=dtype)
                self.register_buffer(f"cg_{index}", cg)
                for side, carrier in (("left", left), ("right", right)):
                    mixing = torch.randn(channels, self.in_widths[carrier], generator=generator, dtype=dtype)
                    mixing = mixing/mixing.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                    self.register_buffer(f"{side}_{index}", mixing)
                self.plan.append((out, left, right))
                self.out_widths[out] += channels

    def forward(self, raw):
        if set(raw) != set(self.in_widths):
            raise ValueError("tensor-product carrier metadata changed")
        normalized, scales = {}, {}
        shared = shared_rms(raw) if self.shared_norm else None
        for c, x in raw.items():
            if x.ndim != 3 or x.shape[1:] != (self.in_widths[c], 2*c[0]+1) or x.is_complex():
                raise ValueError("real edge/carrier/magnetic tensor required")
            scale = (x.square().mean((-1, -2), keepdim=True)+1e-4).sqrt() if shared is None else shared
            scales[c], normalized[c] = scale, x/scale
        chunks = {c: [x] for c, x in raw.items()}
        for index, (out, left, right) in enumerate(self.plan):
            x = torch.einsum("kc,ecm->ekm", getattr(self, f"left_{index}"), normalized[left])
            y = torch.einsum("kc,ecm->ekm", getattr(self, f"right_{index}"), normalized[right])
            product = torch.einsum("eki,ekj,ijo->eko", x, y, getattr(self, f"cg_{index}"))
            chunks[out].append(product*scales[out])
        return {c: values[0] if len(values) == 1 else torch.cat(values, dim=1) for c, values in chunks.items()}


class GeneralHamiltonianOperatorReadouts(nn.Module):
    """Independent Anchor and energy-mode heads on one geometry carrier set.

    A mode is divided by sqrt(atom count), so independent repeated copies
    with the same local environments give an extensive quadratic energy.
    This does not assert separability of interacting/disconnected fragments:
    a fixed-rank global functional still has that original architectural limit.
    The original decoder is not registered again or silently unfrozen. The
    optional trainable Anchor decoder is an explicitly owned private copy.
    """

    def __init__(self, decoder, *, rank: int = 2, hidden: int = 64,
                 nonlinear: bool = True, train_anchor_decoder: bool = False,
                 feature_source: str = "frozen", baseline_rank: int | None = None,
                 new_mode_seed: float = 1e-5, fuse_anchor_decode: bool = False,
                 response_decode_mode: str = "loop", tensor_product_channels: int = 0,
                 tensor_product_paths: int = 4, checkpoint_response_decode: bool = False,
                 response_decode_chunk_size: int = 0, freeze_anchor_decoder: bool = False,
                 local_response_rank: int = 0, local_mode_seed: float = 1e-3,
                 gram_channels: int = 0, standalone_response: bool = False) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError("positive operator rank required")
        if feature_source not in {"frozen", "private"} or (feature_source == "private" and not train_anchor_decoder):
            raise ValueError("private readout features require an owned trainable decoder")
        neutral = decoder.reference_direct_readout
        self.rank = int(rank)
        if local_response_rank < 0 or not math.isfinite(local_mode_seed) or local_mode_seed <= 0:
            raise ValueError("nonnegative local rank and finite positive local seed required")
        self.local_response_rank = int(local_response_rank)
        self.standalone_response = bool(standalone_response)
        self.baseline_rank = (0 if self.standalone_response else self.rank) if baseline_rank is None else int(baseline_rank)
        valid_baseline = self.baseline_rank == 0 if self.standalone_response else 1 <= self.baseline_rank <= self.rank
        if not valid_baseline or not math.isfinite(new_mode_seed) or new_mode_seed <= 0:
            raise ValueError("standalone response requires zero baseline rank; replacement requires 1..rank; positive seed required")
        self.feature_source = feature_source
        if freeze_anchor_decoder and not train_anchor_decoder:
            raise ValueError("freezing the private decoder requires explicit decoder ownership")
        self.freeze_anchor_decoder = bool(freeze_anchor_decoder)
        if fuse_anchor_decode and not train_anchor_decoder:
            raise ValueError("fused Anchor decoding requires an owned Anchor decoder")
        self.fuse_anchor_decode = bool(fuse_anchor_decode)
        if response_decode_mode not in {"loop", "vmap"}:
            raise ValueError("response decode mode must be loop or vmap")
        self.response_decode_mode = response_decode_mode
        self.checkpoint_response_decode = bool(checkpoint_response_decode)
        if response_decode_chunk_size < 0:
            raise ValueError("nonnegative response decode chunk size required")
        self.response_decode_chunk_size = int(response_decode_chunk_size)
        if tensor_product_channels < 0 or tensor_product_paths < 1:
            raise ValueError("nonnegative tensor-product channels and positive path budget required")
        self.tensor_product_channels = int(tensor_product_channels)
        self.tensor_product_paths = int(tensor_product_paths)
        self.gram_channels = int(gram_channels)
        # The norm of the backbone's updates decides that of the head: with
        # 'shared' no carrier is divided by an RMS of its own anywhere.
        shared = getattr(getattr(decoder, "backbone", None), "equivariant_norm", None) == "shared"
        self.feature_enricher = (GeneralTensorProductFeatures(neutral.in_widths, shared_norm=shared,
            channels=tensor_product_channels, max_paths=tensor_product_paths) if tensor_product_channels else None)
        in_widths = neutral.in_widths if self.feature_enricher is None else self.feature_enricher.out_widths
        self.anchor = GeneralEquivariantReadout(in_widths, neutral.out_widths,
                                               hidden=hidden, nonlinear=nonlinear, output_scale=0.1, gram_channels=gram_channels,
                shared_norm=shared)
        self.response = nn.ModuleList([
            GeneralEquivariantReadout(in_widths, neutral.out_widths,
                                      hidden=hidden, nonlinear=nonlinear, output_scale=0.1, gram_channels=gram_channels,
                shared_norm=shared)
            for _ in range(rank)])
        # A new PSD square with an exactly zero operator has zero gradients
        # in all its factors. Use a declared tiny covariant seed only for
        # added modes; measure its actual warm perturbation at admission.
        # No surrogate backward or negative curvature is introduced.
        for head in self.response[self.baseline_rank:]:
            for layer in head.outputs.values():
                nn.init.normal_(layer.weight, std=float(new_mode_seed)/math.sqrt(layer.in_features))
        self.local_response = nn.ModuleList([
            GeneralEquivariantReadout(in_widths, neutral.out_widths,
                hidden=hidden, nonlinear=nonlinear, output_scale=0.1, gram_channels=gram_channels,
                shared_norm=shared)
            for _ in range(self.local_response_rank)])
        for head in self.local_response:
            for layer in head.outputs.values():
                nn.init.normal_(layer.weight, std=float(local_mode_seed)/math.sqrt(layer.in_features))
        self.anchor_decoder = copy.deepcopy(decoder) if train_anchor_decoder else None
        if self.anchor_decoder is not None:
            self.anchor_decoder.requires_grad_(not self.freeze_anchor_decoder)

    def response_carriers(self, raw, *, atom_count: int):
        if atom_count < 1:
            raise ValueError("positive atom count required for energy mode normalization")
        scale = 1.0 / math.sqrt(atom_count)
        prepared = self.anchor.prepare_features(raw if self.feature_enricher is None else self.feature_enricher(raw))
        return tuple({c: x*scale for c, x in head.forward_prepared(prepared).items()} for head in self.response)

    def all_carriers(self, raw, *, atom_count: int, include_response: bool = True, use_gram: bool = True):
        """Anchor plus global-then-local fields on one shared feature graph.

        Global fields keep sqrt(N) normalization. Atom-star fields are not
        globally normalized: their energy is already a sum of local terms.
        """
        if atom_count < 1:
            raise ValueError("positive atom count required for energy mode normalization")
        prepared = self.anchor.prepare_features(raw if self.feature_enricher is None else self.feature_enricher(raw), use_gram=use_gram)
        anchor = self.anchor.forward_prepared(prepared, use_gram=use_gram)
        response = None
        if include_response:
            scale = 1.0/math.sqrt(atom_count)
            response = tuple({c: x*scale for c, x in head.forward_prepared(prepared, use_gram=use_gram).items()} for head in self.response)
            response += tuple(head.forward_prepared(prepared, use_gram=use_gram) for head in self.local_response)
        return anchor, response

    def freeze_to_anchor_linear_readout(self):
        """Fixed-feature convex Anchor subproblem, not a grad=None filter."""
        if not self.freeze_anchor_decoder:
            raise ValueError("linear refit requires a fixed owned private geometry decoder")
        self.requires_grad_(False)
        self.anchor.outputs.requires_grad_(True)
        return [name for name, p in self.named_parameters() if p.requires_grad]
