"""On-site parts of H that the trunk cannot hold, from sums over the neighbours.

The block H(i, i, 0) is decoded from the strict self loop (i, i, 0) of the edge list. That edge has no direction: its bond
harmonics vanish for every l > 0, so it only holds the carriers (l, parity) of the atoms' own features. Orbital shells may
need more: l' x l'' goes up to l' + l'' (d-f to 5, f-f to 6), while the atoms' features end at the trunk's largest l. The
trunk gives nothing for those parts of H(i, i, 0), whatever its weights are.

They are given here. For a local potential, and for operators centred on the neighbours (the spin-orbit projectors
included), what is on one atom is a sum over its neighbours of terms with one direction each, so the total rank J has the
parity (-1)^J. So for every missing carrier of that natural parity

    S[i, (z, n), m] = sum over neighbours j of element z of g_n(r_ij) fade(r_ij) T_Jm(r_ij / |r_ij|)
    u[i, c, m]      = sum over (z, n) of W[element of i, c, (z, n)] S[i, (z, n), m] / scale[z, n]

with T_J the ICTC basis of rank J (traceless polynomials in x, y, z of the direction: the decoder's own basis, nothing is
converted), Gaussians g_n of one spacing out to the reach of the messages, and one fixed scale per (z, n), the root mean
square over the atoms of the training frames that have a neighbour of element z, so that a rare element counts like a
common one. Neighbours on opposite sides cancel in S, on ideal sites down to rounding noise: no scale is below a share of
what the same neighbours would give without cancelling, so noise stays small. The maps W act on the channels only
(equivariant), start at zero, and are fitted with the rest of the network. Nothing here is written for a rank, an element, a
basis or a cutoff: the carriers follow from the decoder's own table, the shells that exist, and what the self loop can
reach. If nothing is missing there is no module.

They take the place of what a residual head puts there (products such as 1- x 4+, by weights that serve all edges). The
sums alone come several times closer to the labels than the head, and a share of the head's output on top hardly helps.

Missing carriers of the other parity are not made up: `unserved` names them. They are zero without magnetism for the
functionals above; labels that hold them need another source.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Mapping, Sequence, Tuple

import torch
from torch import nn

from ..backends.ictd_orbital import harmonic_values

Carrier = Tuple[int, int]
SPACING = 0.5                                                # A, of the Gaussians
WIDTH = 1.2                                                  # of a Gaussian exp(-((r - r_n) / width)^2), in spacings
FLOOR = 1.0e-2                                               # smallest scale, of the element's largest sum without cancelling


def self_loop_carriers(backbone: nn.Module) -> set[Carrier]:
    """The carriers a strict self loop can hold after the last edge update. Its only bond harmonic is l = 0, so an update
    passes on what the edge held and what the two atoms (one and the same) hold, rank by rank."""
    updates = list(backbone.edge_updates)
    held = {(int(l), int(p)) for l, p in updates[0].edge_in}
    for update in updates:
        held |= {(int(l), int(p)) for l, p in update.node_in}
        held &= {(int(l), int(p)) for l, p in update.edge_out}
    return held


def needed_onsite_carriers(model: nn.Module, shells: Mapping[int, Sequence[int]] | None = None) -> Dict[Carrier, int]:
    """Carrier -> channels (two per complex copy, as the decoder takes them) of the decoder's table that blocks on one atom
    use. shells: element -> number of shells for every l; a shell the table only has as padding, or that no element has
    together with the other one, does not count. None: every entry of the table counts."""
    out = {}
    for (l, p), targets in model._reference_direct_targets_by_carrier.items():
        def used(target):
            index, n, m = target
            row, column = (int(v) for v in model._path_specs[index][:2])
            return shells is None or any(n < _count(s, row) and m < _count(s, column) for s in shells.values())
        if any(used(t) for t in targets):
            out[int(l), int(p)] = 2 * len(targets)
    return out


def _count(shells: Sequence[int], l: int) -> int:
    return int(shells[l]) if l < len(shells) else 0


def missing_onsite_carriers(model: nn.Module, shells: Mapping[int, Sequence[int]] | None = None):
    """(carriers the sums can make -> channels, carriers they cannot) of those the on-site blocks need and the self loop of
    the trunk does not hold."""
    held = self_loop_carriers(model.backbone)
    missing = {c: w for c, w in sorted(needed_onsite_carriers(model, shells).items()) if c not in held}
    natural = {c: w for c, w in missing.items() if c[1] == (-1) ** c[0]}
    return natural, tuple(c for c in missing if c not in natural)


class OnsiteNeighbourSums(nn.Module):
    """carriers: (J, (-1)^J) -> channels to add to; elements: how many (their order is the trunk's); reach: distance at which
    the messages end, A; fade_from: where they begin to fade, A."""

    def __init__(self, carriers: Mapping[Carrier, int], elements: int, reach: float, fade_from: float,
                 spacing: float = SPACING, unserved: Iterable[Carrier] = ()) -> None:
        super().__init__()
        self.carriers = {(int(l), int(p)): int(w) for (l, p), w in sorted(carriers.items())}
        if not self.carriers or any(p != (-1) ** l or l < 1 or w < 1 for (l, p), w in self.carriers.items()):
            raise ValueError(f"carriers (l, (-1)^l), l > 0, with their channels, not {dict(carriers)}")
        self.elements, self.reach, self.fade_from = int(elements), float(reach), float(fade_from)
        self.spacing, self.unserved = float(spacing), tuple(sorted(tuple(c) for c in unserved))
        if self.elements < 1 or not 0.0 <= self.fade_from < self.reach < math.inf or not 0.0 < self.spacing <= self.reach:
            raise ValueError(f"elements {elements}, fade {fade_from} .. {reach} A, spacing {spacing} A")
        self.count = 1 + round(self.reach / self.spacing)
        self.weights = nn.ParameterDict({
            self._name(c): nn.Parameter(torch.zeros(self.elements, width, self.elements * self.count))
            for c, width in self.carriers.items()})
        for c in self.carriers:                              # zero: not fitted yet
            self.register_buffer(f"scale_{self._name(c)}", torch.zeros(self.elements * self.count))
        self._fitted = False                                 # seen to be fitted: asked once, not in every pass

    def _load_from_state_dict(self, *args, **kwargs):
        self._fitted = False
        super()._load_from_state_dict(*args, **kwargs)

    @classmethod
    def for_model(cls, model: nn.Module, shells: Mapping[int, Sequence[int]] | None = None, spacing: float = SPACING):
        """The module a network needs, on the network's device, or None if its self loops hold every carrier the sums could
        make."""
        natural, other = missing_onsite_carriers(model, shells)
        if not natural:
            return None
        trunk = model.backbone
        reach = float(getattr(trunk, "environment_cutoff_angstrom", trunk.cutoff))
        part = getattr(trunk, "node_message_transition_fraction", None)
        weight = trunk.embedding.weight
        return cls(natural, trunk.num_elements, reach, (0.8 if part is None else float(part)) * float(trunk.cutoff),
                   spacing, other).to(device=weight.device, dtype=weight.dtype)

    @staticmethod
    def _name(carrier: Carrier) -> str:
        return f"l{carrier[0]}"                              # the parity is (-1)^l

    def scale(self, carrier: Carrier) -> torch.Tensor:
        return getattr(self, f"scale_{self._name(carrier)}")

    def sums(self, species: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, vec: torch.Tensor,
             shifts: torch.Tensor, squares: bool = False) -> Dict[Carrier, torch.Tensor]:
        """S without the scale: carrier -> (atoms, elements x Gaussians, 2 l + 1). species: the elements' places; an edge goes
        from its atom src to the neighbour dst (+ shift) along vec. The edges must be the whole surroundings of the atoms, as
        the trunk's messages need them too. Strict self loops are left out, periodic images are not. squares: the sums of the
        terms' squares instead, averaged over m, (.., 1). In 64 bits: the terms cancel."""
        away = ~(src.eq(dst) & shifts.eq(0).all(dim=-1))
        src, dst, vec = src[away], dst[away], vec[away].double()
        r = vec.norm(dim=-1)
        t = ((self.reach - r) / (self.reach - self.fade_from)).clamp(0.0, 1.0)
        n = torch.arange(self.count, device=vec.device, dtype=vec.dtype)
        g = torch.exp(-((r[:, None] / self.spacing - n) / WIDTH).square())
        g = g * (t.pow(3) * (10.0 + t * (6.0 * t - 15.0)))[:, None]                          # C2, zero at the reach
        row, atoms = src * self.elements + species[dst], len(species)
        out = {}
        for l, p in self.carriers:
            y, h = harmonic_values(l, vec, normalize=True), g
            if squares:
                y, h = y.square().mean(dim=-1, keepdim=True), g.square()
            s = vec.new_zeros(atoms * self.elements, self.count, y.shape[1]).index_add(0, row, h[:, :, None] * y[:, None, :])
            out[l, p] = s.reshape(atoms, self.elements * self.count, y.shape[1])
        return out

    @torch.no_grad()
    def fit_scales(self, frames: Iterable[Tuple[torch.Tensor, ...]]) -> None:
        """Takes the scales from frames (species, src, dst, vec, shifts), the training set's."""
        power, loose = {c: 0.0 for c in self.carriers}, {c: 0.0 for c in self.carriers}
        atoms, near = 0, 0.0                                 # near: atoms with a neighbour of each element
        for frame in frames:
            atoms += len(frame[0])
            for c, s in self.sums(*frame).items():
                power[c] = power[c] + s.square().mean(dim=-1).sum(dim=0)
            for c, s in self.sums(*frame, squares=True).items():
                loose[c] = loose[c] + s.sum(dim=(0, 2))
            near = near + (s.reshape(len(s), self.elements, self.count).sum(dim=-1) > 0).sum(dim=0)
        if not atoms:
            raise ValueError("no frames to take the scales from")
        for c, v in power.items():
            if not bool(near.any()):
                raise ValueError("no atom of these frames has a neighbour within reach")
            rms, whole = ((q.view(self.elements, self.count) / near.clamp_min(1)[:, None]).sqrt() for q in (v, loose[c]))
            least = FLOOR * whole.amax(dim=1, keepdim=True)
            least = torch.where(near[:, None] > 0, least, whole.max())                       # never a neighbour here: any scale
            self.scale(c).copy_(torch.maximum(rms, least).flatten())

    def forward(self, edge: Mapping[Carrier, torch.Tensor], features: Mapping[str, Any]) -> Dict[Carrier, torch.Tensor]:
        """edge: the operator carriers of every edge, (edges, channels, 2 l + 1). In the carriers this module has, the strict self
        loops' rows become the sums; all other rows and carriers are passed on as they are."""
        if not self._fitted:
            if any(not bool((self.scale(c) > 0).all()) for c in self.carriers):
                raise RuntimeError("the scales of the on-site neighbour sums have not been fitted (fit_scales)")
            self._fitted = True
        species, out = features["compact_species"], dict(edge)
        sums = self.sums(species, features["edge_src"], features["edge_dst"], features["edge_vec"], features["edge_shifts"])
        has = features["self_loop_present"].to(torch.bool)
        rows = features["self_loop_edge_idx"][has]
        for c, width in self.carriers.items():
            base = edge.get(c)
            if base is None or base.shape[1:] != (width, 2 * c[0] + 1):
                raise ValueError(f"carrier {c}: {width} channels expected, {None if base is None else tuple(base.shape)}")
            w = self.weights[self._name(c)]
            s = (sums[c] / self.scale(c)[:, None]).to(w.dtype)
            own = torch.einsum("aon,anm->aom", w[species], s)[has]
            out[c] = base.index_copy(0, rows, own.to(base.dtype))
        return out

    def extra_repr(self) -> str:
        return (f"carriers={self.carriers}, elements={self.elements}, {self.count} Gaussians to {self.reach} A, "
                f"fade from {self.fade_from} A" + (f", unserved={self.unserved}" if self.unserved else ""))
