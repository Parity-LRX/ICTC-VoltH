"""The H0 network's configuration (bi2te3_reference_f_model_config): widths, tiers, layouts, cutoffs, refusals."""
from __future__ import annotations
from ictc_volth.models.bi2te3_reference_f_model_config import bi2te3_reference_f_model_config
import pytest


@pytest.mark.parametrize("environment", ["reference", "fusion"])
def test_reference_f_initializers_are_matched_and_parity_complete(
    environment: str,
) -> None:
    config = bi2te3_reference_f_model_config(environment)
    assert config["max_l"] == 3
    assert config["max_coupling_l"] == "exact"
    assert config["ictd_fusion_lmax"] == 7
    assert config["ictd_fusion_final_edge_multiplicities"] == [
        50,
        106,
        104,
        64,
        24,
        8,
        4,
        2,
    ]
    assert config["ictd_fusion_reference_shell_multiplicities"] == [
        2,
        2,
        2,
        1,
    ]
    assert config["operator_coupling_basis"] == "auto"
    assert config["use_opposite_parity"] is True
    assert config["cutoff_mode"] == "full-aij"
    assert config["ictd_fusion_smooth_cutoff"] is True
    assert config["ictd_fusion_environment_skin_angstrom"] == 0.5
    assert config["block_cutoff"] == config["cutoff"]
    if environment == "reference":
        assert config["ictd_fusion_deeph_reference_layout"] is True
        assert "ictd_fusion_full_o3_trunk" not in config
    else:
        assert config["ictd_fusion_full_o3_trunk"] is True
        assert config["ictd_fusion_canonical_o3_trunk"] is True
        assert config["ictd_fusion_final_node_carriers"] == "2o:24,3e:16"


def test_reference_f_initializer_rejects_unknown_environment() -> None:
    with pytest.raises(ValueError, match="reference.*fusion"):
        bi2te3_reference_f_model_config("legacy")


def test_reference_f_config_accepts_production_cutoff() -> None:
    config = bi2te3_reference_f_model_config(
        "reference",
        cutoff_angstrom=8.0,
    )
    assert config["cutoff"] == 8.0
    assert config["block_cutoff"] == 8.0
    default = bi2te3_reference_f_model_config("reference")
    assert default["cutoff"] == 8.0
    assert default["block_cutoff"] == 8.0


@pytest.mark.parametrize("value", [0.0, -8.0, float("inf"), float("nan")])
def test_reference_f_config_rejects_unusable_distances(value: float) -> None:
    for environment in ("reference", "fusion"):
        with pytest.raises(ValueError, match="cutoff_angstrom"):
            bi2te3_reference_f_model_config(environment, cutoff_angstrom=value)
        with pytest.raises(ValueError, match="environment_skin_angstrom"):
            bi2te3_reference_f_model_config(environment, environment_skin_angstrom=value)


@pytest.mark.parametrize("environment", ["reference", "fusion"])
def test_reference_f_layout_constructs_at_production_cutoff(environment: str) -> None:
    import torch

    from ictc_volth.models.mpnn_hamiltonian import HamiltonianMPNN

    config = bi2te3_reference_f_model_config(
        environment,
        cutoff_angstrom=8.0,
    )
    torch.manual_seed(0)
    model = HamiltonianMPNN(**config).eval()
    assert float(model.block_cutoff) == 8.0
    assert model.cutoff_mode == "full-aij"
    assert model.ictd_fusion_smooth_cutoff
    assert model.ictd_fusion_environment_skin_angstrom == 0.5
    assert model.ictd_fusion_environment_cutoff_angstrom == 8.5
    assert int(model.max_l) == 3
    assert 2 * int(model.max_l) + 1 == 7


def test_reference_layout_takes_any_cutoff_and_fusion_does_not() -> None:
    from ictc_volth.models.mpnn_hamiltonian import HamiltonianMPNN

    model = HamiltonianMPNN(**bi2te3_reference_f_model_config("reference", cutoff_angstrom=9.0))
    assert model.cutoff == model.block_cutoff == 9.0
    assert [len(m.gaussian_offsets) for m in (model.backbone.radial, model.backbone.distance_expansion)] == [128, 64]
    for bad in ({"radial_basis": 142}, {"ictd_fusion_distance_basis": 70}):
        with pytest.raises(ValueError, match="DeepH reference layout"):
            HamiltonianMPNN(**{**bi2te3_reference_f_model_config("reference"), **bad})
    with pytest.raises(ValueError, match="validated only for cutoffs"):
        HamiltonianMPNN(**bi2te3_reference_f_model_config("fusion", cutoff_angstrom=9.0))


def test_full_o3_fusion_applies_live_c2_readout_on_full_aij_environment() -> None:
    import copy

    import torch

    from ictc_volth.data.pyscf_no import generate_no_dataset
    from ictc_volth.data.schema import select_block_pairs
    from ictc_volth.models.mpnn_hamiltonian import HamiltonianMPNN

    config = bi2te3_reference_f_model_config("fusion")
    config["species_list"] = [7, 8]
    config["max_atomic_number"] = 8
    torch.manual_seed(31)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HamiltonianMPNN(**config).to(device).eval()

    sample = copy.deepcopy(generate_no_dataset(1)[0])
    sample["pos"] = torch.tensor(
        [[0.0, 0.0, 0.0], [8.3, 0.0, 0.0]],
        dtype=sample["pos"].dtype,
    )
    for key in list(sample):
        if key.startswith("_"):
            del sample[key]
    for pair in sample["block_pairs"]:
        if int(pair["row_atom"]) != int(pair["col_atom"]):
            pair["distance"] = 8.3
    prediction_pairs = select_block_pairs(
        sample, block_cutoff=float(model.block_cutoff)
    )

    features = model._backbone_features(
        sample,
        device,
        next(model.parameters()).dtype,
        block_pairs=prediction_pairs,
    )
    cross = features["edge_src"].ne(features["edge_dst"])
    assert bool(cross.any())
    assert bool((features["edge_dist"][cross] > model.cutoff).all())
    assert bool(
        (
            features["edge_environment_cutoff_envelope"][cross] > 0.0
        ).all()
    )
    assert bool(
        (
            features["edge_environment_cutoff_envelope"][cross] < 1.0
        ).all()
    )
    assert "edge_cutoff_envelope" in features
    assert torch.count_nonzero(
        features["edge_cutoff_envelope"][cross]
    ) == 0
    assert any(
        torch.count_nonzero(block[cross]) > 0
        for block in features["edge_equiv_o3_reference"].values()
    )
    for block in features["edge_equiv_o3_direct"].values():
        assert torch.count_nonzero(block[cross]) == 0


def test_reference_f_capacity_tier_s1_shrinks_only_capacity():
    full = bi2te3_reference_f_model_config("reference", cutoff_angstrom=8.0)
    small = bi2te3_reference_f_model_config(
        "reference", cutoff_angstrom=8.0, capacity_tier="s1"
    )

    assert small["hidden_dim"] == 24
    assert small["head_hidden_dim"] == 96
    assert small["num_layers"] == 3
    assert small["radial_basis"] == 128
    assert small["equiv_channels"] == 24
    assert small["ictd_fusion_lmax"] == 7
    assert small["ictd_fusion_num_interaction"] == 3
    assert small["ictd_fusion_channels"] == 24
    assert small["ictd_fusion_final_edge_multiplicities"] == [
        50, 106, 104, 64, 24, 8, 4, 2,
    ]
    physics_keys = (
        "max_l",
        "cutoff",
        "block_cutoff",
        "cutoff_mode",
        "head_mode",
        "head_style",
        "head_backend",
        "head_shell_specialization",
        "head_shell_index_mode",
        "head_shell_max_multiplicity",
        "ictd_fusion_smooth_cutoff",
        "ictd_fusion_environment_skin_angstrom",
        "ictd_fusion_reference_direct_head",
        "ictd_fusion_reference_shell_multiplicities",
        "ictd_fusion_reference_direct_init_scale",
        "species_list",
        "max_atomic_number",
        "use_opposite_parity",
        "max_coupling_l",
    )
    for key in physics_keys:
        assert small[key] == full[key], key
    assert len(small["ictd_fusion_final_edge_multiplicities"]) == len(
        full["ictd_fusion_final_edge_multiplicities"]
    )


def test_reference_f_capacity_tier_rejects_unknown():
    with pytest.raises(ValueError, match="capacity_tier"):
        bi2te3_reference_f_model_config(
            "reference", cutoff_angstrom=8.0, capacity_tier="s2"
        )


def test_reference_f_scalable_contract_unlocks_width_overrides() -> None:
    full = bi2te3_reference_f_model_config("reference", cutoff_angstrom=8.0)
    # Halve every authoritative f-extension edge carrier width.
    authoritative_edge = {
        "0,-1": 40, "0,1": 50, "1,-1": 96, "1,1": 106,
        "2,-1": 88, "2,1": 104, "3,-1": 48, "3,1": 64,
        "4,-1": 16, "4,1": 24, "5,1": 8, "5,-1": 8,
        "6,-1": 4, "6,1": 4, "7,1": 2,
    }
    halved = {key: max(1, value // 2) for key, value in authoritative_edge.items()}
    scalable = bi2te3_reference_f_model_config(
        "reference",
        cutoff_angstrom=8.0,
        layout_contract="scalable",
        scalable_width_overrides={"final_edge_widths": halved},
    )

    assert scalable["reference_layout_contract"] == "scalable"
    assert scalable["reference_layout_width_overrides"]["final_edge_widths"] == halved
    assert full["reference_layout_contract"] == "authoritative-parity"
    assert "reference_layout_width_overrides" not in full


def test_reference_f_parity_contract_rejects_width_overrides() -> None:
    with pytest.raises(ValueError, match="require layout_contract='scalable'"):
        bi2te3_reference_f_model_config(
            "reference",
            cutoff_angstrom=8.0,
            scalable_width_overrides={"final_edge_widths": {"0,1": 8}},
        )


def test_reference_f_scalable_contract_rejects_unknown_table() -> None:
    with pytest.raises(ValueError, match="support only"):
        bi2te3_reference_f_model_config(
            "reference",
            cutoff_angstrom=8.0,
            layout_contract="scalable",
            scalable_width_overrides={"mid_widthz": {"0,1": 8}},
        )


def test_reference_f_rejects_unknown_layout_contract() -> None:
    with pytest.raises(ValueError, match="layout_contract"):
        bi2te3_reference_f_model_config(
            "reference", cutoff_angstrom=8.0, layout_contract="open"
        )
