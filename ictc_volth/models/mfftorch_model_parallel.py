from __future__ import annotations

import torch


@torch.library.custom_op(
    "mfftorch_model_parallel::allreduce_sum",
    mutates_args=(),
)
def allreduce_sum(value: torch.Tensor) -> torch.Tensor:
    """Differentiable sum over the active MFFTorch model-parallel ranks.

    The Python implementation uses torch.distributed.  A LAMMPS plugin (not
    part of this repository) can register the same dispatcher operator in C++
    on the LAMMPS communicator.  Keeping
    the collective opaque in the exported graph is intentional: AOTInductor
    compiles the surrounding neural kernels while the runtime retains control
    of MPI rank membership.

    A process without an initialized torch.distributed group is the exact
    world-size-one case.  Returning a clone (rather than the input alias)
    preserves the functional custom-op contract in both modes.
    """

    result = value.clone()
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(result, op=torch.distributed.ReduceOp.SUM)
    return result


@allreduce_sum.register_fake
def _allreduce_sum_fake(value: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(value)


def _allreduce_sum_backward(
    _context: object,
    gradient: torch.Tensor,
) -> torch.Tensor:
    # y_r = sum_s x_s is replicated on every rank.  Reverse mode therefore
    # sums the output adjoints over ranks as well.  The LAMMPS backend averages
    # the final full-position force once, after all layerwise adjoints have
    # crossed the same collectives.
    return allreduce_sum(gradient)


allreduce_sum.register_autograd(_allreduce_sum_backward)


@torch.library.custom_op(
    "mfftorch_model_parallel::world_rank",
    mutates_args=(),
)
def world_rank(reference: torch.Tensor) -> torch.Tensor:
    """Return the active model-parallel rank on ``reference``'s device.

    The tensor-valued rank keeps runtime selection inside an exported AOTI
    graph.  It is used only for equal-shape sharded constant banks, so the
    selected rank never changes an output shape.  Export without an active
    process group traces rank zero; the deployed LAMMPS runtime supplies the
    actual MPI rank through the matching C++ dispatcher implementation.
    """

    rank = 0
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        rank = int(torch.distributed.get_rank())
    return torch.full(
        (), rank, device=reference.device, dtype=torch.long
    )


@world_rank.register_fake
def _world_rank_fake(reference: torch.Tensor) -> torch.Tensor:
    return torch.empty((), device=reference.device, dtype=torch.long)


__all__ = ["allreduce_sum", "world_rank"]
