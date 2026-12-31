from __future__ import annotations

from typing import Any, Dict, Iterable

import torch

ELECTRONIC_STATE_CONDITION_DIM = 2


def _as_int(value: Any, *, name: str) -> int:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"{name} must be scalar, got tensor shape {tuple(value.shape)}")
        return int(value.detach().cpu().item())
    return int(value)


def _z_sum(z: torch.Tensor | Iterable[int]) -> int:
    if isinstance(z, torch.Tensor):
        return int(z.detach().cpu().long().sum().item())
    return int(sum(int(v) for v in z))


def default_multiplicity_for_electrons(num_electrons: int) -> int:
    """Smallest spin multiplicity compatible with the electron-count parity."""
    return 1 if int(num_electrons) % 2 == 0 else 2


def electronic_state_from_num_electrons(
    num_electrons: int | torch.Tensor,
    *,
    charge: int | torch.Tensor = 0,
    multiplicity: int | torch.Tensor | None = None,
    strict: bool = True,
) -> Dict[str, Any]:
    """Build legacy integer-occupation metadata from an authoritative count.

    Pseudopotential Hamiltonians represent valence electrons, so their count
    must not be inferred from the sum of nuclear atomic numbers.
    """
    count = _as_int(num_electrons, name="num_electrons")
    q = _as_int(charge, name="charge")
    if count < 0:
        raise ValueError(f"num_electrons must be nonnegative, got {count}")
    if multiplicity is None:
        mult = default_multiplicity_for_electrons(count)
    else:
        mult = _as_int(multiplicity, name="multiplicity")
    if mult < 1:
        raise ValueError(f"multiplicity must be >= 1, got {mult}")
    two_s = mult - 1
    valid = two_s <= count and (count + two_s) % 2 == 0
    if not valid:
        if strict:
            raise ValueError(
                "Inconsistent electron state: "
                f"num_electrons={count}, multiplicity={mult}, two_s={two_s}"
            )
        two_s = default_multiplicity_for_electrons(count) - 1
        mult = two_s + 1
    n_alpha = (count + two_s) // 2
    n_beta = (count - two_s) // 2
    return {
        "charge": q,
        "multiplicity": mult,
        "spin_multiplicity": mult,
        "two_s": two_s,
        "num_electrons": count,
        "nelec_alpha_beta": (int(n_alpha), int(n_beta)),
    }


def infer_electronic_state(
    z: torch.Tensor | Iterable[int],
    *,
    charge: int | torch.Tensor = 0,
    multiplicity: int | torch.Tensor | None = None,
    strict: bool = True,
) -> Dict[str, Any]:
    """Infer compact electronic-state metadata from nuclear charges.

    PySCF uses ``spin = N_alpha - N_beta`` while chemistry convention usually
    reports multiplicity ``2S + 1``.  For collinear reference data these are
    related by ``two_s = multiplicity - 1 = N_alpha - N_beta``.
    """
    q = _as_int(charge, name="charge")
    num_electrons = _z_sum(z) - q
    if num_electrons < 0:
        raise ValueError(f"Invalid electron count {num_electrons}: sum(Z) - charge is negative")
    return electronic_state_from_num_electrons(
        num_electrons,
        charge=q,
        multiplicity=multiplicity,
        strict=strict,
    )


def electronic_state_from_sample(sample: Dict[str, Any], *, strict: bool = False) -> Dict[str, Any]:
    charge = sample.get("charge", 0)
    multiplicity = sample.get("multiplicity", sample.get("spin_multiplicity", None))
    if "num_electrons" in sample:
        inferred = electronic_state_from_num_electrons(
            sample["num_electrons"],
            charge=charge,
            multiplicity=multiplicity,
            strict=strict,
        )
    else:
        inferred = infer_electronic_state(
            sample["Z"],
            charge=charge,
            multiplicity=multiplicity,
            strict=strict,
        )
    out = dict(inferred)
    if "two_s" in sample:
        out["two_s"] = _as_int(sample["two_s"], name="two_s")
        out["multiplicity"] = out["two_s"] + 1
        out["spin_multiplicity"] = out["multiplicity"]
    if "nelec_alpha_beta" in sample:
        nelec = tuple(int(v) for v in sample["nelec_alpha_beta"])
        if len(nelec) != 2:
            raise ValueError(f"nelec_alpha_beta must have length 2, got {nelec}")
        out["nelec_alpha_beta"] = nelec
    return out


def electronic_state_condition_tensor(
    sample: Dict[str, Any],
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Per-forward condition vector ``[charge, multiplicity]``.

    Cached on the sample dict because the underlying ``_z_sum`` does a
    ``.detach().cpu().long().sum().item()`` (host-device sync) and the
    final ``torch.tensor([...], device=device)`` triggers host-to-device
    memcpy from pageable memory. Both are forbidden inside a CUDA Graph
    capture region.
    """
    override = sample.get("electronic_state_condition_override")
    if override is None:
        state = electronic_state_from_sample(sample, strict=False)
        values = (
            float(state["charge"]),
            float(state["multiplicity"]),
        )
    else:
        override_tensor = torch.as_tensor(override, dtype=torch.float64).reshape(-1)
        if override_tensor.shape != (ELECTRONIC_STATE_CONDITION_DIM,) or not bool(
            torch.isfinite(override_tensor).all().detach().cpu()
        ):
            raise ValueError(
                "electronic_state_condition_override must contain two finite values"
            )
        values = tuple(float(value) for value in override_tensor.tolist())
    cache = sample.setdefault("_electronic_state_condition_cache", {})
    cache_key = (str(device), str(dtype), values)
    cached = cache.get(cache_key)
    if cached is not None:
        return cached
    tensor = torch.tensor(values, device=device, dtype=dtype)
    cache[cache_key] = tensor
    return tensor


def with_electronic_state_condition(
    sample: Dict[str, Any],
    condition: torch.Tensor | Iterable[float],
) -> Dict[str, Any]:
    """Return a shallow sample copy with an explicit backbone condition.

    This is used by grand-canonical variational models to keep geometry
    encoders independent of the self-consistent electron number.  The copy
    receives a fresh condition cache; the caller's sample is not mutated.
    """
    values = torch.as_tensor(condition, dtype=torch.float64).reshape(-1)
    if values.shape != (ELECTRONIC_STATE_CONDITION_DIM,) or not bool(
        torch.isfinite(values).all().detach().cpu()
    ):
        raise ValueError("condition must contain two finite values")
    output = dict(sample)
    output["electronic_state_condition_override"] = tuple(
        float(value) for value in values.tolist()
    )
    output["_electronic_state_condition_cache"] = {}
    return output
