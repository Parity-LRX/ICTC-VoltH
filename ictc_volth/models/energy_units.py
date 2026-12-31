from __future__ import annotations

HARTREE_TO_EV = 27.211386245988


def canonical_energy_unit(value: str) -> str:
    normalized = str(value).strip().lower()
    if normalized in {"ev", "electronvolt", "electronvolts"}:
        return "eV"
    if normalized in {"ha", "hartree", "hartrees", "atomic_unit"}:
        return "Hartree"
    raise ValueError(f"unsupported energy unit {value!r}; expected eV or Hartree")

__all__ = [
    "HARTREE_TO_EV",
    "canonical_energy_unit",
]
