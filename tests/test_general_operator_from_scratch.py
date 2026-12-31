from types import SimpleNamespace

import pytest
import torch

from ictc_volth.models.general_operator_readout import GeneralHamiltonianOperatorReadouts


def test_standalone_modes_all_seeded_with_live_gradients_and_no_inherited_rank():
    torch.manual_seed(571)
    widths = {(0, 1): 5, (1, -1): 3}
    decoder = SimpleNamespace(reference_direct_readout=SimpleNamespace(in_widths=widths, out_widths=widths))
    with pytest.raises(ValueError, match="baseline rank"):
        GeneralHamiltonianOperatorReadouts(decoder, baseline_rank=0)
    with pytest.raises(ValueError, match="baseline rank"):
        GeneralHamiltonianOperatorReadouts(decoder, standalone_response=True, baseline_rank=1)
    model = GeneralHamiltonianOperatorReadouts(decoder, rank=4, hidden=8, standalone_response=True, new_mode_seed=0.1).double()
    assert model.baseline_rank == 0 and model.standalone_response
    raw = {c: torch.randn(4, w, 2*c[0]+1, dtype=torch.float64) for c, w in widths.items()}
    modes = model.response_carriers(raw, atom_count=4)
    assert len(modes) == 4 and all(sum(value.square().sum() for value in mode.values()) > 0 for mode in modes)
    # Arbitrary real density coordinates: a sum of squares stays PSD and
    # all response factors have ordinary, finite nonzero-start gradients.
    fields = torch.stack([torch.cat([v.flatten() for v in mode.values()]) for mode in modes])
    density = torch.randn(fields.shape[1], dtype=torch.float64, requires_grad=True)
    coordinates = fields@density
    energy = 0.5*coordinates.square().sum()
    derivative, = torch.autograd.grad(energy, density, create_graph=True)
    torch.testing.assert_close(derivative, coordinates@fields)
    direction = torch.randn_like(density)
    curvature, = torch.autograd.grad((derivative*direction).sum(), density, retain_graph=True)
    assert (curvature*direction).sum() >= -1e-12
    energy.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.response.parameters())
