"""Tests for ``SharedScalarHead`` — the path-conditioned shared MLP
that replaces ``BankedScalarHead`` when ``--head-style=shared``."""
from __future__ import annotations

import torch

from ictc_volth.models.mpnn_hamiltonian import (
    BankedScalarHead,
    SharedScalarHead,
)


def test_shared_zero_init_output_is_zero():
    """Last layer is zero-initialised → initial scalar output is zero
    regardless of input or path index (parity with BankedScalarHead)."""
    torch.manual_seed(0)
    head = SharedScalarHead(n_keys=10, in_dim=8, hidden_dim=16, path_emb_dim=4)
    x = torch.randn(1, 8)
    for k in range(10):
        out = head.forward_single(k, x[0])
        assert torch.equal(out, torch.zeros(1)), f"non-zero init at path {k}: {out}"


def test_shared_forward_single_vs_batched_consistency():
    """``forward_single(k, x)`` and ``batched_forward([k], x)[:,0]`` must
    produce identical scalars — both implementations must use the same
    underlying parameters."""
    torch.manual_seed(0)
    head = SharedScalarHead(n_keys=5, in_dim=8, hidden_dim=16, path_emb_dim=4)
    # Move last-layer weights away from zero so we actually test the math.
    with torch.no_grad():
        head.layer1.weight.normal_(std=0.1)
        head.layer1.bias.normal_(std=0.1)
    x = torch.randn(3, 8)
    for k in range(5):
        s = torch.stack([head.forward_single(k, x[b]).squeeze(-1) for b in range(3)])
        b = head.batched_forward(torch.tensor([k]), x).squeeze(-1)
        assert torch.allclose(s, b, atol=1e-6), f"path {k} disagrees: {s} vs {b}"


def test_shared_batched_matches_per_key():
    """All paths at once: ``batched_forward(all_keys, x)`` equals stacking
    per-key ``forward_single`` calls along the K dim."""
    torch.manual_seed(0)
    n_keys, in_dim, hidden_dim = 7, 16, 32
    head = SharedScalarHead(n_keys=n_keys, in_dim=in_dim, hidden_dim=hidden_dim)
    with torch.no_grad():
        head.layer1.weight.normal_(std=0.1)
        head.layer1.bias.normal_(std=0.1)
    x = torch.randn(4, in_dim)
    keys = torch.arange(n_keys)
    batched = head.batched_forward(keys, x)  # (B, K)
    per_key = torch.stack(
        [head.forward_single(k, x).squeeze(-1) for k in range(n_keys)],
        dim=1,
    )  # (B, K)
    assert batched.shape == per_key.shape == (4, n_keys)
    assert torch.allclose(batched, per_key, atol=1e-6)


def test_banked_batched_forward_matches_per_key():
    """Same consistency test for ``BankedScalarHead`` — its new
    ``batched_forward`` must agree with per-key forward."""
    torch.manual_seed(0)
    n_keys, in_dim, hidden_dim = 6, 12, 24
    head = BankedScalarHead(n_keys=n_keys, in_dim=in_dim, hidden_dim=hidden_dim)
    # Non-zero last layer to exercise the math.
    with torch.no_grad():
        head.layer1.weight.normal_(std=0.1)
        head.layer1.bias.normal_(std=0.1)
    x = torch.randn(5, in_dim)
    keys = torch.arange(n_keys)
    batched = head.batched_forward(keys, x)
    per_key = torch.stack(
        [head.forward_single(k, x).squeeze(-1) for k in range(n_keys)],
        dim=1,
    )
    assert torch.allclose(batched, per_key, atol=1e-6)


def test_shared_param_count_drops_dramatically():
    """Order-of-magnitude check: SharedScalarHead with 245 paths must be
    way smaller than BankedScalarHead with the same shape."""
    n_keys, in_dim, hidden_dim = 245, 393, 128
    banked = BankedScalarHead(n_keys=n_keys, in_dim=in_dim, hidden_dim=hidden_dim)
    shared = SharedScalarHead(n_keys=n_keys, in_dim=in_dim, hidden_dim=hidden_dim)
    n_banked = sum(p.numel() for p in banked.parameters())
    n_shared = sum(p.numel() for p in shared.parameters())
    # Banked should be > 100x larger.
    assert n_banked > 100 * n_shared, (
        f"shared head insufficiently lighter: banked={n_banked}, shared={n_shared}"
    )
    # Sanity bounds (architecture-dependent — loose).
    assert n_shared < 200_000, f"shared head too heavy: {n_shared}"
    assert n_banked > 10_000_000, f"banked head too light: {n_banked}"


def test_shared_path_independence_in_output():
    """Different path indices must produce different outputs when the
    last layer is non-zero (sanity: path_emb is being consumed)."""
    torch.manual_seed(0)
    head = SharedScalarHead(n_keys=4, in_dim=8, hidden_dim=16, path_emb_dim=4)
    with torch.no_grad():
        # Force non-zero output from layer1 so path embedding has visible
        # effect. The zero-init wins otherwise.
        head.layer1.weight.normal_(std=0.5)
        head.layer1.bias.zero_()
    x = torch.randn(8)
    outs = torch.stack([head.forward_single(k, x).squeeze(-1) for k in range(4)])
    # With non-zero layer1 weight and different path embeddings, outputs
    # should vary across paths (with very high probability).
    assert outs.unique().numel() == 4, f"outputs collapsed across paths: {outs}"
