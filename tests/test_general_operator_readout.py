from types import SimpleNamespace
import copy
import pytest
import torch

from ictc_volth.models.general_operator_readout import (
    GeneralEquivariantReadout,
    GeneralHamiltonianOperatorReadouts,
    GeneralTensorProductFeatures,
    GeneralChannelGramFeatures,
)


@pytest.mark.parametrize("gram_channels", [0, 2])
def test_anchor_linear_refit_is_affine_and_preserves_every_frozen_parameter(gram_channels):
    widths = {(0, 1): 3, (1, -1): 2}
    decoder = torch.nn.Module()
    decoder.reference_direct_readout = SimpleNamespace(in_widths=widths, out_widths=widths)
    model = GeneralHamiltonianOperatorReadouts(decoder, rank=4, baseline_rank=2, hidden=8,
        local_response_rank=2, train_anchor_decoder=True, freeze_anchor_decoder=True, gram_channels=gram_channels).double()
    active = model.freeze_to_anchor_linear_readout()
    assert active and all(name.startswith("anchor.outputs.") for name in active)
    raw = {c: torch.randn(5, n, 2*c[0]+1, dtype=torch.float64) for c, n in widths.items()}
    frozen = {name: p.detach().clone() for name, p in model.named_parameters() if not p.requires_grad}
    with torch.no_grad():
        a0, r0 = model.all_carriers(raw, atom_count=3)
        increments = {name: torch.randn_like(p)*0.1 for name, p in model.named_parameters() if p.requires_grad}
        for name, p in model.named_parameters():
            if name in increments:
                p.add_(increments[name])
        a1, _ = model.all_carriers(raw, atom_count=3)
        for name, p in model.named_parameters():
            if name in increments:
                p.sub_(0.5*increments[name])
        half, _ = model.all_carriers(raw, atom_count=3)
        for c in widths:
            torch.testing.assert_close(half[c], 0.5*(a0[c]+a1[c]))
    optimizer = torch.optim.LBFGS([p for p in model.parameters() if p.requires_grad], lr=1.,
        max_iter=10, line_search_fn="strong_wolfe", tolerance_grad=1e-12, tolerance_change=1e-14)
    def closure():
        optimizer.zero_grad(set_to_none=True)
        a, _ = model.all_carriers(raw, atom_count=3)
        loss = sum((a[c]-a1[c]).square().sum() for c in widths)
        loss.backward()
        return loss
    before = float(closure().detach())
    optimizer.step(closure)
    assert float(closure().detach()) < before*0.01
    _, r1 = model.all_carriers(raw, atom_count=3)
    for b, a in zip(r0, r1):
        for c in widths:
            torch.testing.assert_close(b[c], a[c], rtol=0, atol=0)
    params = dict(model.named_parameters())
    for name, value in frozen.items():
        torch.testing.assert_close(params[name], value, rtol=0, atol=0)
        assert params[name].grad is None


@pytest.mark.parametrize("nonlinear,gram_channels", [(False, 0), (True, 0), (True, 3)])
def test_all_metadata_carriers_zero_start_equivariance_and_permutation(nonlinear, gram_channels):
    torch.manual_seed(7)
    widths = {(0, 1): 5, (0, -1): 2, (1, -1): 3, (2, 1): 4, (3, -1): 3, (7, 1): 2}
    output = {c: w + 1 for c, w in widths.items()}
    model = GeneralEquivariantReadout(widths, output, hidden=12, nonlinear=nonlinear, gram_channels=gram_channels).double()
    blocks = {c: torch.randn(6, w, 2 * c[0] + 1, dtype=torch.float64) for c, w in widths.items()}
    assert all(torch.count_nonzero(x) == 0 for x in model(blocks).values())
    for layer in model.outputs.values():
        torch.nn.init.normal_(layer.weight, std=0.2)
    if model.gram_input is not None:
        torch.nn.init.normal_(model.gram_input.weight, std=0.2)
    rotations = {c: torch.linalg.qr(torch.randn(2*c[0]+1, 2*c[0]+1, dtype=torch.float64)).Q for c in widths}
    rotations[(0, 1)] = torch.ones(1, 1, dtype=torch.float64)
    # The gated operation commutes with ANY orthogonal magnetic transform;
    # this includes each actual O(3) irrep rotation and inversion.
    rotated = {c: x @ rotations[c] * c[1] for c, x in blocks.items()}
    prediction, transformed = model(blocks), model(rotated)
    permutation = torch.tensor([3, 0, 5, 2, 1, 4])
    permuted = model({c: x[permutation] for c, x in blocks.items()})
    for c in widths:
        torch.testing.assert_close(transformed[c], prediction[c] @ rotations[c] * c[1], rtol=1e-11, atol=1e-11)
        torch.testing.assert_close(permuted[c], prediction[c][permutation])


def test_gram_distinguishes_signed_channel_angles_at_identical_powers_and_has_true_gradients():
    model = GeneralEquivariantReadout({(1, -1): 2}, {(1, -1): 1}, gram_channels=2).double()
    x = torch.tensor([[[1., 0., 0.], [1., 0., 0.]],
                      [[1., 0., 0.], [0., 1., 0.]],
                      [[1., 0., 0.], [-1., 0., 0.]]], dtype=torch.float64, requires_grad=True)
    normalized, old_invariants, gram = model.prepare_features({(1, -1): x})
    torch.testing.assert_close(old_invariants[0], old_invariants[1], rtol=0, atol=0)
    torch.testing.assert_close(old_invariants[0], old_invariants[2], rtol=0, atol=0)
    assert gram[0, 0] > 0 and gram[1, 0] == 0 and gram[2, 0] < 0
    torch.testing.assert_close(gram[0], -gram[2], rtol=0, atol=0)
    assert torch.autograd.gradcheck(lambda value: model.prepare_features({(1, -1): value})[2], (x,))
    assert not list(model.gram_features.parameters())


def test_gram_bank_reproducible_without_global_rng_mutation_and_metadata_fail_closed():
    widths = {(0, 1): 5, (1, -1): 4, (2, 1): 1}
    state = torch.get_rng_state().clone()
    first = GeneralChannelGramFeatures(widths, channels=3)
    assert torch.equal(state, torch.get_rng_state())
    second = GeneralChannelGramFeatures(dict(reversed(list(widths.items()))), channels=3)
    assert first.out_width == 6 and first.plan == [(0, 1), (1, -1)]
    for name, value in first.state_dict().items():
        torch.testing.assert_close(value, second.state_dict()[name], rtol=0, atol=0)
    with pytest.raises(ValueError, match="metadata"):
        first({(0, 1): torch.randn(3, 5, 1)})
    with pytest.raises(ValueError, match="at least one carrier"):
        GeneralChannelGramFeatures({(1, -1): 1}, channels=2)
    for count in (-1, 1):
        with pytest.raises(ValueError, match="Gram channels"):
            GeneralEquivariantReadout(widths, widths, gram_channels=count)
    with pytest.raises(ValueError, match="nonlinear"):
        GeneralEquivariantReadout(widths, widths, nonlinear=False, gram_channels=2)


def test_missing_carrier_fails_closed():
    with pytest.raises(ValueError, match="missing input carrier"):
        GeneralEquivariantReadout({(0, 1): 4}, {(3, 1): 2})


def test_metadata_carrier_with_zero_output_width_retains_layout():
    model = GeneralEquivariantReadout({(0, 1): 3, (3, -1): 2}, {(0, 1): 2, (3, -1): 0})
    output = model({(0, 1): torch.randn(4, 3, 1), (3, -1): torch.randn(4, 2, 7)})
    assert output[(3, -1)].shape == (4, 0, 7)


def test_tensor_products_expand_magnetic_span_with_o3_and_permutation_covariance():
    from ictc_volth.backends.ictd_orbital import _harmonic_rotation_generator_cpu_f64
    torch.manual_seed(120)
    widths = {(2, -1): 5, (2, 1): 5, (4, 1): 1}
    bank = GeneralTensorProductFeatures(widths, channels=4, max_paths=2, dtype=torch.float64)
    assert not list(bank.parameters())
    assert bank.out_widths[(4, 1)] == 9
    raw = {c: torch.randn(6, w, 2*c[0]+1, dtype=torch.float64) for c, w in widths.items()}
    result = bank(raw)
    assert torch.linalg.matrix_rank(raw[(4, 1)]).max() == 1
    assert torch.linalg.matrix_rank(result[(4, 1)]).min() == 9
    rotations = {l: torch.matrix_exp(sum(a*_harmonic_rotation_generator_cpu_f64(l, axis)
        for a, axis in ((0.31, "x"), (-0.17, "y"), (0.29, "z")))) for l, _ in widths}
    transformed = bank({c: c[1]*(x @ rotations[c[0]].T) for c, x in raw.items()})
    for c, x in result.items():
        torch.testing.assert_close(transformed[c], c[1]*(x @ rotations[c[0]].T), atol=2e-10, rtol=2e-10)
    order = torch.tensor([3, 1, 4, 0, 5, 2])
    permuted = bank({c: x[order] for c, x in raw.items()})
    for c in raw:
        torch.testing.assert_close(permuted[c], result[c][order], rtol=0, atol=0)


def test_antisymmetric_tensor_products_use_independent_channel_mixes_and_true_gradients():
    torch.manual_seed(510)
    bank = GeneralTensorProductFeatures({(1, 1): 2}, channels=2, max_paths=1, dtype=torch.float64)
    x = torch.randn(2, 2, 3, dtype=torch.float64, requires_grad=True)
    assert torch.linalg.matrix_rank(bank({(1, 1): x})[(1, 1)]).min() == 3
    assert torch.autograd.gradcheck(lambda value: bank({(1, 1): value})[(1, 1)], (x,), atol=1e-5, rtol=1e-4)


def test_enriched_readout_zero_start_does_not_change_decoder_output_layout():
    widths = {(1, 1): 2}
    decoder = SimpleNamespace(reference_direct_readout=SimpleNamespace(in_widths=widths, out_widths=widths))
    model = GeneralHamiltonianOperatorReadouts(decoder, tensor_product_channels=2, tensor_product_paths=1)
    anchor, response = model.all_carriers({(1, 1): torch.randn(3, 2, 3)}, atom_count=3)
    for values in (anchor, *response):
        assert values[(1, 1)].shape == (3, 2, 3)
        assert torch.count_nonzero(values[(1, 1)]) == 0


def test_private_features_require_trainable_decoder_ownership():
    with pytest.raises(ValueError, match="owned trainable decoder"):
        GeneralHamiltonianOperatorReadouts(None, feature_source="private")


def test_extra_psd_mode_has_small_seed_and_nonzero_true_gradient():
    torch.manual_seed(99)
    decoder = SimpleNamespace(reference_direct_readout=SimpleNamespace(in_widths={(0, 1): 3}, out_widths={(0, 1): 2}))
    model = GeneralHamiltonianOperatorReadouts(decoder, rank=3, baseline_rank=2, hidden=8).double()
    raw = {(0, 1): torch.randn(4, 3, 1, dtype=torch.float64)}
    modes = model.response_carriers(raw, atom_count=4)
    assert all(torch.count_nonzero(m[(0, 1)]) == 0 for m in modes[:2])
    x = modes[2][(0, 1)]
    assert 0 < float(x.abs().max()) < 1e-5
    energy = 0.5*x.sum().square()
    energy.backward()
    assert any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in model.response[2].parameters())


@pytest.mark.parametrize("gram_channels", [0, 3])
def test_shared_normalization_preserves_all_heads_and_true_gradients(gram_channels):
    torch.manual_seed(63)
    widths = {(0, 1): 4, (1, -1): 3, (3, 1): 2}
    decoder = SimpleNamespace(reference_direct_readout=SimpleNamespace(in_widths=widths, out_widths=widths))
    first = GeneralHamiltonianOperatorReadouts(decoder, hidden=8, gram_channels=gram_channels).double()
    for head in (first.anchor, *first.response):
        if head.gram_input is not None:
            torch.nn.init.normal_(head.gram_input.weight, std=0.3)
        for layer in head.outputs.values():
            torch.nn.init.normal_(layer.weight, std=0.3)
    second = copy.deepcopy(first)
    x = {c: torch.randn(5, w, 2*c[0]+1, dtype=torch.float64, requires_grad=True) for c, w in widths.items()}
    y = {c: v.detach().clone().requires_grad_() for c, v in x.items()}
    explicit = [first.anchor(x), *({c: v/2 for c, v in head(x).items()} for head in first.response)]
    a, response = second.all_carriers(y, atom_count=4)
    shared = [a, *response]
    for left, right in zip(explicit, shared):
        for c in widths:
            torch.testing.assert_close(left[c], right[c], rtol=0, atol=0)
    sum(value.square().sum() for out in explicit for value in out.values()).backward()
    sum(value.square().sum() for out in shared for value in out.values()).backward()
    for c in widths:
        torch.testing.assert_close(x[c].grad, y[c].grad, rtol=1e-11, atol=1e-12)
    for p, q in zip(first.parameters(), second.parameters()):
        torch.testing.assert_close(p.grad, q.grad, rtol=1e-11, atol=1e-12)


def test_global_mode_normalization_repeated_copy_energy_scaling():
    decoder = SimpleNamespace(reference_direct_readout=SimpleNamespace(in_widths={(0, 1): 3}, out_widths={(0, 1): 2}))
    model = GeneralHamiltonianOperatorReadouts(decoder, rank=2).double()
    for head in model.response:
        for layer in head.outputs.values():
            torch.nn.init.normal_(layer.weight)
    features = {(0, 1): torch.randn(2, 3, 1, dtype=torch.float64)}
    first = model.response_carriers(features, atom_count=2)
    doubled = model.response_carriers({c: torch.cat((x, x)) for c, x in features.items()}, atom_count=4)
    for original, repeated in zip(first, doubled):
        x, y = original[(0, 1)], repeated[(0, 1)]
        torch.testing.assert_close(y[:2], x / 2**0.5)
        torch.testing.assert_close(y.sum().square(), 2*x.sum().square())


def test_anchor_decoder_copy_does_not_share_or_unfreeze_original_parameters():
    decoder = torch.nn.Module()
    decoder.reference_direct_readout = torch.nn.Linear(3, 2)
    decoder.reference_direct_readout.in_widths = {(0, 1): 3}
    decoder.reference_direct_readout.out_widths = {(0, 1): 2}
    decoder.requires_grad_(False)
    model = GeneralHamiltonianOperatorReadouts(decoder, train_anchor_decoder=True)
    for original, cloned in zip(decoder.parameters(), model.anchor_decoder.parameters()):
        assert not original.requires_grad and cloned.requires_grad
        assert original.data_ptr() != cloned.data_ptr()
        torch.testing.assert_close(original, cloned)


def test_explicit_private_decoder_freeze_leaves_both_new_heads_trainable():
    decoder = torch.nn.Module()
    decoder.reference_direct_readout = torch.nn.Linear(3, 2)
    decoder.reference_direct_readout.in_widths = {(0, 1): 3}
    decoder.reference_direct_readout.out_widths = {(0, 1): 2}
    model = GeneralHamiltonianOperatorReadouts(decoder, train_anchor_decoder=True,
        feature_source="private", freeze_anchor_decoder=True)
    assert all(not p.requires_grad for p in model.anchor_decoder.parameters())
    assert all(p.requires_grad for module in (model.anchor, model.response) for p in module.parameters())
    assert all(p.requires_grad for p in decoder.parameters())
    with pytest.raises(ValueError, match="explicit decoder ownership"):
        GeneralHamiltonianOperatorReadouts(decoder, freeze_anchor_decoder=True)


def test_frozen_response_is_exactly_retained_during_anchor_refinement():
    torch.manual_seed(29)
    decoder = SimpleNamespace(reference_direct_readout=SimpleNamespace(
        in_widths={(0, 1): 3, (2, -1): 2}, out_widths={(0, 1): 2, (2, -1): 3}))
    model = GeneralHamiltonianOperatorReadouts(decoder, rank=2, hidden=8).double()
    raw = {(0, 1): torch.randn(5, 3, 1, dtype=torch.float64),
           (2, -1): torch.randn(5, 2, 5, dtype=torch.float64)}
    for head in model.response:
        for layer in head.outputs.values():
            torch.nn.init.normal_(layer.weight, std=0.2)
    model.response.requires_grad_(False)
    response_before = model.response_carriers(raw, atom_count=3)
    parameters_before = {name: value.detach().clone() for name, value in model.response.state_dict().items()}
    optimizer = torch.optim.Adam(model.anchor.parameters(), lr=1e-2)
    target = {carrier: torch.randn_like(value) for carrier, value in model.anchor(raw).items()}
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        sum((value-target[carrier]).square().sum() for carrier, value in model.anchor(raw).items()).backward()
        optimizer.step()
    assert all(parameter.grad is None for parameter in model.response.parameters())
    assert all(torch.equal(value, model.response.state_dict()[name]) for name, value in parameters_before.items())
    for before, after in zip(response_before, model.response_carriers(raw, atom_count=3)):
        for carrier in before:
            torch.testing.assert_close(before[carrier], after[carrier], rtol=0, atol=0)
    assert any(torch.count_nonzero(value) > 0 for value in model.anchor(raw).values())


def test_nonlinear_parameters_receive_gradients_after_zero_start():
    torch.manual_seed(4)
    model = GeneralEquivariantReadout({(0, 1): 4, (2, -1): 3}, {(0, 1): 2, (2, -1): 2}).double()
    x = {(0, 1): torch.randn(8, 4, 1, dtype=torch.float64), (2, -1): torch.randn(8, 3, 5, dtype=torch.float64)}
    targets = {c: torch.randn_like(y) for c, y in model(x).items()}
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        sum((y-targets[c]).square().sum() for c, y in model(x).items()).backward()
        optimizer.step()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in model.context.parameters())
    assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters())
