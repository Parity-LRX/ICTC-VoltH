"""One RMS per row for all O(3) carriers together (norm 'shared')."""
from __future__ import annotations

import torch

EPS = 1.0e-4


def shared_rms(blocks, eps: float = EPS) -> torch.Tensor:
    """(rows, 1, 1): sqrt(1/2 mean square of the even scalars + 1/2 mean over the other carriers of theirs + eps).

    blocks: (l, parity) -> (rows, channels, 2 l + 1). A carrier that vanishes by the symmetry of the environment stays
    as small as it is: the even scalars do not vanish with it. Divided by an RMS of its own (norms 'per-l', 'hybrid')
    its rounding noise would be enlarged to the size of a feature. No statistics over atoms or pairs: local.
    """
    power = {c: x.square().mean(dim=(-2, -1), keepdim=True) for c, x in blocks.items() if x.shape[1]}
    rest = [v for c, v in power.items() if tuple(c) != (0, 1)]
    if len(rest) == len(power) or not rest:
        return (sum(power.values()) / len(power) + eps).sqrt()
    return (.5 * power[0, 1] + .5 * sum(rest) / len(rest) + eps).sqrt()
