import pytest
import torch

from ictc_volth.models.reference_direct_gather import (
    PreparedDirectGroupContraction, select_reference_direct_channels,
)


@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("qdim", [1, 3, 7, 13])
def test_select_before_expansion_preserves_values_and_duplicate_index_gradients(strided, qdim):
    torch.manual_seed(943)
    raw = torch.randn(5, qdim, 32, dtype=torch.float64) if strided else torch.randn(5, 32, qdim, dtype=torch.float64)
    bank = (raw.transpose(1, 2) if strided else raw).requires_grad_()
    rows = torch.tensor([0, 3, 0, 4, 3, 1, 3])
    channels = torch.randint(0, 16, (7, 4))
    channels[2] = channels[0]
    selected = bank.index_select(0, rows)
    indices = channels[..., None].expand(-1, -1, qdim)
    reference = torch.complex(torch.gather(selected, 1, indices), torch.gather(selected, 1, indices+16))
    observed = select_reference_direct_channels(bank, rows, channels, complex_width=16)
    torch.testing.assert_close(observed, reference, atol=0, rtol=0)
    weight = torch.randn_like(reference)
    expected_grad, = torch.autograd.grad((reference*weight.conj()).real.sum(), bank, retain_graph=True)
    actual_grad, = torch.autograd.grad((observed*weight.conj()).real.sum(), bank)
    torch.testing.assert_close(actual_grad, expected_grad, atol=1e-12, rtol=1e-12)


def test_selected_channels_empty_rows_and_vmap_modes():
    torch.manual_seed(418)
    bank = torch.randn(4, 5, 20, 3, dtype=torch.float64, requires_grad=True)
    rows = torch.tensor([2, 0, 2, 1])
    channels = torch.tensor([[3, 2], [1, 4], [3, 2], [4, 1]])
    function = lambda x: select_reference_direct_channels(x, rows, channels, complex_width=10)
    observed = torch.vmap(function)(bank)
    reference = torch.stack([function(b) for b in bank])
    torch.testing.assert_close(observed, reference)
    observed.abs().square().sum().backward()
    assert bank.grad is not None and torch.isfinite(bank.grad).all()
    empty = select_reference_direct_channels(bank[0], rows[:0], channels[:0], complex_width=10)
    assert empty.shape == (0, 2, 3)


def test_selected_channel_layout_mismatch_rejected():
    with pytest.raises(ValueError, match="layout"):
        select_reference_direct_channels(torch.ones(2, 4, 3), torch.tensor([0]), torch.tensor([[0]]), complex_width=3)


@pytest.mark.parametrize("row,channel", [(-1, 0), (2, 0), (0, -1), (0, 2)])
def test_invalid_indices_do_not_silently_wrap_or_select_imaginary_channels(row, channel):
    with pytest.raises(IndexError):
        select_reference_direct_channels(torch.ones(2, 4, 3), torch.tensor([row]), torch.tensor([[channel]]), complex_width=2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("all_rows", [True, False])
@pytest.mark.parametrize("matrix_shape", [(2, 2), (6, 10), (14, 14)])
def test_prepared_direct_plan_preserves_full_complex_contraction_and_gradients(dtype, all_rows, matrix_shape):
    torch.manual_seed(9438)
    specifications, banks, references = [], {}, []
    for k in (0, 1, 3, 6):
        carrier = (k, -1 if k % 2 else 1)
        # Non-contiguous carriers, arbitrary shells and repeated atomic rows.
        bank = torch.randn(5, 2*k+1, 24, dtype=dtype).transpose(1, 2).requires_grad_()
        rows = torch.tensor([0, 3, 0, 4, 3, 1, 3])
        outputs = torch.arange(7) if all_rows else torch.tensor([0, 2, 4, 5])
        rows = rows[:outputs.numel()]
        channels = torch.randint(0, 12, (rows.numel(), 3))
        norms = torch.rand(3, dtype=dtype)+0.3
        selected = bank.index_select(0, rows)
        indices = channels[..., None].expand(-1, -1, 2*k+1)
        complex_values = torch.complex(torch.gather(selected, 1, indices), torch.gather(selected, 1, indices+12))
        coefficients = complex_values.new_zeros((7, 2*k+1, 3))
        coefficients.index_copy_(0, outputs, complex_values.permute(0, 2, 1))
        normalized = coefficients*norms.reshape(1, 1, -1)
        references.append(normalized.permute(2, 0, 1).contiguous().permute(1, 0, 2).reshape(7, -1))
        specifications.append((carrier, bank.shape, rows, channels, 12, outputs, norms))
        banks[carrier] = bank
    matrix = torch.cat(references, 1)
    basis = torch.randn(matrix.shape[1], matrix_shape[0]*matrix_shape[1], dtype=matrix.dtype)
    plan = PreparedDirectGroupContraction(specifications, basis, batch_size=7, matrix_shape=matrix_shape)
    expected = (matrix@basis).reshape(7, *matrix_shape)
    actual = plan(banks)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    weight = torch.randn_like(expected)
    expected_grad = torch.autograd.grad((expected*weight.conj()).real.sum(), tuple(banks.values()), retain_graph=True)
    actual_grad = torch.autograd.grad((actual*weight.conj()).real.sum(), tuple(banks.values()))
    for a, b in zip(actual_grad, expected_grad):
        torch.testing.assert_close(a, b)
    # Reusable with a fresh graph and a geometry-dependent support envelope:
    # neither carriers nor their first/higher geometry derivatives are cached.
    coordinate = torch.tensor(0.4, dtype=dtype, requires_grad=True)
    envelope = torch.exp(-coordinate.square())
    enveloped = plan({key: value.detach()*envelope for key, value in banks.items()})
    first, = torch.autograd.grad(enveloped.real.sum(), coordinate, create_graph=True)
    second, = torch.autograd.grad(first, coordinate)
    total = actual.detach().real.sum()
    torch.testing.assert_close(first, -2*coordinate*envelope*total)
    torch.testing.assert_close(second, (4*coordinate.square()-2)*envelope*total)


@pytest.mark.parametrize("invalid", ["negative_edge", "invalid_channel", "duplicate_output", "gradient_norm", "nonfinite_norm"])
def test_prepared_plan_fails_closed_on_invalid_fixed_metadata(invalid):
    rows, channels, outputs, norms = torch.tensor([0, 1]), torch.tensor([[0], [1]]), torch.tensor([0, 1]), torch.ones(1)
    if invalid == "negative_edge":
        rows[0] = -1
    elif invalid == "invalid_channel":
        channels[0] = 2
    elif invalid == "duplicate_output":
        outputs[1] = 0
    elif invalid == "gradient_norm":
        norms.requires_grad_()
    else:
        norms[0] = float("nan")
    with pytest.raises(ValueError):
        PreparedDirectGroupContraction([((0, 1), (2, 4, 1), rows, channels, 2, outputs, norms)],
            torch.ones(1, 4, dtype=torch.complex64), batch_size=2, matrix_shape=(2, 2))


def test_prepared_plan_copies_indices_and_rejects_changed_bank_layout():
    rows, channels, outputs, norms = torch.tensor([0, 1]), torch.tensor([[0], [1]]), torch.tensor([0, 1]), torch.ones(1)
    plan = PreparedDirectGroupContraction([((0, 1), (2, 4, 1), rows, channels, 2, outputs, norms)],
        torch.ones(1, 4, dtype=torch.complex64), batch_size=2, matrix_shape=(2, 2))
    banks = {(0, 1): torch.arange(8, dtype=torch.float32).reshape(2, 4, 1)}
    expected = plan(banks)
    rows.zero_()
    channels.zero_()
    norms.zero_()
    torch.testing.assert_close(plan(banks), expected, atol=0, rtol=0)
    with pytest.raises(ValueError, match="changed"):
        plan({(0, 1): banks[(0, 1)].double()})
    with pytest.raises(ValueError, match="changed"):
        plan({(0, 1): banks[(0, 1)][:1]})
