from __future__ import annotations

import torch

from ictc_volth.data.electronic_state import (
    electronic_state_from_sample,
)


def test_explicit_pseudopotential_electron_count_overrides_sum_of_nuclear_z() -> None:
    sample = {
        "Z": torch.tensor([31, 33]),
        "charge": 0,
        "multiplicity": 1,
        "num_electrons": 18,
    }
    state = electronic_state_from_sample(sample, strict=True)
    assert state["num_electrons"] == 18
    assert state["nelec_alpha_beta"] == (9, 9)
