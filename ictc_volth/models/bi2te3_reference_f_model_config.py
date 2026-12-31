"""Model configurations shared by the training of the H0 network and the loading of its checkpoints.

A dependency leaf, so that both can use the same constructor without an import cycle through the models package.
"""

from __future__ import annotations

import math
from typing import Any, Mapping


def bi2te3_reference_f_model_config(
    environment: str,
    *,
    cutoff_angstrom: float = 8.0,
    environment_skin_angstrom: float = 0.5,
    capacity_tier: str = "full",
    layout_contract: str = "authoritative-parity",
    scalable_width_overrides: Mapping[str, Mapping[Any, int]] | None = None,
) -> dict[str, Any]:
    """Return the matched fresh Reference-f or Fusion-f geometry config."""

    resolved = str(environment).strip().lower()
    if resolved not in {"reference", "fusion"}:
        raise ValueError("environment must be 'reference' or 'fusion'")
    contract = str(layout_contract).strip().lower()
    if contract not in {"authoritative-parity", "scalable"}:
        raise ValueError(
            "layout_contract must be 'authoritative-parity' or 'scalable'"
        )
    overrides: dict[str, dict[Any, int]] = {}
    if scalable_width_overrides is not None:
        if contract != "scalable":
            raise ValueError(
                "scalable_width_overrides require layout_contract='scalable'"
            )
        allowed = {"mid_widths", "final_node_widths", "final_edge_widths"}
        raw = dict(scalable_width_overrides)
        unknown = set(map(str, raw)) - allowed
        if unknown:
            raise ValueError(
                f"scalable_width_overrides support only {sorted(allowed)}; "
                f"got {sorted(unknown)}"
            )
        def _encode(table: Any) -> dict[str, int]:
            encoded: dict[str, int] = {}
            for carrier, width in dict(table).items():
                parts = [int(x) for x in str(carrier).split(",")]
                if len(parts) != 2:
                    raise ValueError(
                        "carrier keys must be 'l,parity' strings or "
                        "(l, parity) tuples"
                    )
                encoded[f"{parts[0]},{parts[1]}"] = int(width)
            return encoded

        overrides = {str(key): _encode(table) for key, table in raw.items()}
    tier = str(capacity_tier).strip().lower()
    if tier not in {"full", "s1"}:
        raise ValueError("capacity_tier must be 'full' or 's1'")
    cutoff = float(cutoff_angstrom)
    if not 0.0 < cutoff < math.inf:
        raise ValueError("cutoff_angstrom must be finite and positive")
    environment_skin = float(environment_skin_angstrom)
    if not 0.0 < environment_skin < math.inf:
        raise ValueError("environment_skin_angstrom must be finite and positive")
    common: dict[str, Any] = {
        "hidden_dim": 32,
        "head_hidden_dim": 128,
        "num_layers": 3,
        "radial_basis": 128,
        "radial_basis_type": "gaussian",
        "cutoff": cutoff,
        # All canonical Aij edges condition the environment, while the direct
        # double-cover head below has finite C2 prediction support. This is the
        # moving-geometry contract; a hard environment graph would otherwise
        # make the learned energy derivative jump when an edge crosses cutoff.
        "cutoff_mode": "full-aij",
        "block_cutoff": cutoff,
        "max_l": 3,
        "max_coupling_l": "exact",
        "equiv_channels": 32,
        "pair_mp_layers": 0,
        "head_mode": "direct",
        "head_style": "cg-only",
        "head_backend": "banked",
        "head_shell_specialization": True,
        "head_shell_index_mode": "within-l",
        "head_shell_max_multiplicity": 2,
        "operator_mp_layers": 0,
        "backbone_type": "ictd-fusion",
        "ictd_fusion_lmax": 7,
        "backbone_max_l": 4,
        "ictd_fusion_channels": 32,
        "ictd_fusion_num_interaction": 3,
        "ictd_fusion_node_readout_mode": "fusion-mix",
        "ictd_fusion_angular_basis_type": "harmonic",
        "ictd_fusion_final_edge_multiplicities": [
            50,
            106,
            104,
            64,
            24,
            8,
            4,
            2,
        ],
        "ictd_fusion_wide_head_random_init": True,
        "ictd_fusion_reference_direct_head": True,
        "ictd_fusion_smooth_cutoff": True,
        # Messages remain active through a distinct outer shell and become
        # exactly C2-zero before a Verlet neighbor list may change topology.
        "ictd_fusion_environment_skin_angstrom": environment_skin,
        "ictd_fusion_reference_direct_init_scale": 1.0,
        "ictd_fusion_reference_shell_multiplicities": [2, 2, 2, 1],
        "post_backbone_edge_mp_layers": 0,
        "head_onsite_source": "edge_equiv_self_loop",
        "use_opposite_parity": True,
        "path_normalization": "none",
        "matrix_basis_normalization": "unit",
        "operator_coupling_basis": "auto",
        "shift_mode": "none",
        "species_list": [52, 83],
        "max_atomic_number": 83,
    }
    if tier == "s1":
        # Reduced capacity for GPUs with less memory.  Every
        # physics- or layout-bearing entry is untouched: max_l stays 3
        # for the f shells, ictd_fusion_lmax stays 7 (direct Reference
        # head requirement), ictd_fusion_num_interaction and num_layers
        # stay 3 and radial_basis stays Gaussian-128, as the DeepH-E3 layout
        # has them. Only channel and head widths shrink.
        common.update(
            {
                "hidden_dim": 24,
                "head_hidden_dim": 96,
                "equiv_channels": 24,
                "ictd_fusion_channels": 24,
            }
        )
    if resolved == "reference":
        common.update(
            {
                "ictd_fusion_contraction_order": 2,
                "equivariant_norm": "graph",
                "pre_product_equivariant_norm": "graph",
                "edge_update_mode": "no-multi",
                "ictd_fusion_edge_state_route": "recurrent",
                "ictd_fusion_node_update_style": "deeph-residual",
                "ictd_fusion_deeph_reference_layout": True,
            }
        )
    else:
        common.update(
            {
                "ictd_fusion_channels_by_l": [32, 32, 24, 16, 8],
                "ictd_fusion_product_rank": 24,
                "ictd_fusion_cubic_rank": 12,
                "ictd_fusion_contraction_order": 3,
                "equivariant_norm": "graph",
                "pre_product_equivariant_norm": "per-l",
                "edge_update_mode": "no-multi",
                "ictd_fusion_edge_state_route": "recurrent",
                "ictd_fusion_node_update_style": "ictd-product",
                "ictd_fusion_full_o3_trunk": True,
                "ictd_fusion_canonical_o3_trunk": True,
                "ictd_fusion_final_node_carriers": "2o:24,3e:16",
            }
        )
    common["reference_layout_contract"] = contract
    if overrides:
        common["reference_layout_width_overrides"] = overrides
    return common
