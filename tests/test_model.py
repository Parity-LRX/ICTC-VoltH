import torch

from ictc_volth.backends import DoubleCoverO3Irrep, double_cover_o3_rotation
from ictc_volth.data.electronic_state import electronic_state_condition_tensor
from ictc_volth.data.pyscf_no import generate_no_dataset
from ictc_volth.data.schema import attach_block_targets, select_block_pairs
from ictc_volth.models.mpnn_hamiltonian import (
    HamiltonianMPNN,
    RadialBasis,
    _shell_carriers,
    assemble_hermitian_blocks,
    baseline_from_sample,
    block_coupled_transform,
    hamiltonian_loss,
    hermitian_error,
    infer_max_l_from_samples,
    resolve_shift_mode,
    target_from_sample,
)
from ictc_volth.data.periodic import ZERO_SHIFT, pair_key


def test_gaussian_radial_basis_matches_mace_h_parameterization():
    basis = RadialBasis(
        num_basis=4,
        cutoff=6.0,
        basis_type="gaussian",
        gaussian_trainable=True,
    ).double()
    assert isinstance(basis.gaussian_offsets, torch.nn.Parameter)
    assert isinstance(basis.gaussian_widths, torch.nn.Parameter)
    assert torch.equal(
        basis.gaussian_offsets.detach(),
        torch.tensor([0.0, 2.0, 4.0, 6.0], dtype=torch.float64),
    )
    assert torch.equal(
        basis.gaussian_widths.detach(),
        torch.full((4,), 2.0, dtype=torch.float64),
    )

    distances = torch.tensor([0.0, 2.0, 6.0], dtype=torch.float64)
    out = basis(distances)
    reference = torch.exp(
        -0.5
        * (
            (distances[:, None] - basis.gaussian_offsets[None, :])
            / basis.gaussian_widths[None, :]
        ).square()
    )
    assert torch.equal(out, reference)
    assert out[0, 0] == 1.0
    assert out[1, 1] == 1.0
    assert out[2, 3] == 1.0


def test_gaussian_radial_basis_is_wired_through_model_config():
    model = HamiltonianMPNN(
        hidden_dim=8,
        num_layers=1,
        radial_basis=6,
        radial_basis_type="gaussian",
        cutoff=5.0,
        max_l=1,
        max_coupling_l=1,
        backbone_type="lightweight",
    )
    assert model.model_config["radial_basis_type"] == "gaussian"
    assert model.backbone.radial.basis_type == "gaussian"
    assert model.radial is model.backbone.radial
    assert model.backbone.radial.gaussian_offsets.requires_grad
    assert model.backbone.radial.gaussian_widths.requires_grad


def test_model_forward_and_backward():
    samples = generate_no_dataset(2)
    model = HamiltonianMPNN(hidden_dim=32, num_layers=1, radial_basis=8)
    pred = model(samples, target_kind="hcore")
    assert pred.shape == (2, 20, 20)
    assert torch.is_complex(pred)
    assert float(hermitian_error(pred)) < 1e-6
    target = torch.stack([target_from_sample(s, "hcore") for s in samples], dim=0).to(pred.dtype)
    loss = hamiltonian_loss(pred, target)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert grads
    assert all(torch.isfinite(g).all() for g in grads)


def test_tiny_training_decreases_hcore_loss():
    samples = generate_no_dataset(4)
    model = HamiltonianMPNN(hidden_dim=32, num_layers=1, radial_basis=8)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
    target = torch.stack([target_from_sample(s, "hcore") for s in samples], dim=0)
    losses = []
    for _ in range(12):
        pred = model(samples, target_kind="hcore", baseline_kind="none", shift_mode="none")
        loss = hamiltonian_loss(pred, target.to(pred.dtype))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0]


def test_p_shell_coupled_transform_is_unitary_and_complete():
    sample = generate_no_dataset(1)[0]
    p_blocks = [block for block in sample["basis_blocks"] if int(block["l"]) == 1]
    assert p_blocks
    for block in p_blocks:
        u = block_coupled_transform(sample, block)
        assert u.shape == (6, 6)
        eye = torch.eye(6, dtype=u.dtype)
        assert float((u.conj().T @ u - eye).abs().max()) < 1.0e-10


def test_d_shell_coupled_transform_is_unitary_and_complete():
    sample = generate_no_dataset(1, basis="cc-pvdz")[0]
    d_blocks = [block for block in sample["basis_blocks"] if int(block["l"]) == 2]
    assert d_blocks
    for block in d_blocks:
        u = block_coupled_transform(sample, block)
        assert u.shape == (10, 10)
        eye = torch.eye(10, dtype=u.dtype)
        assert float((u.conj().T @ u - eye).abs().max()) < 1.0e-10


def test_fock_filter_has_converged_no_samples():
    samples = generate_no_dataset(4)
    assert any(bool(sample.get("scf_converged", False)) for sample in samples)


def test_fock_auto_baseline_adds_hcore_residual():
    sample = generate_no_dataset(1)[0]
    model = HamiltonianMPNN(hidden_dim=16, num_layers=1, radial_basis=4)
    pred_none = model(sample, target_kind="fock", baseline_kind="none")
    pred_auto = model(sample, target_kind="fock", baseline_kind="auto")
    hcore = baseline_from_sample(sample, "fock", "auto").to(dtype=pred_auto.dtype)
    assert hcore is not None
    assert float(pred_none.abs().max()) < 1e-6
    assert torch.allclose(pred_auto - pred_none, hcore, atol=1e-6)


def test_doublecover_head_has_explicit_path_weights():
    model = HamiltonianMPNN(hidden_dim=16, num_layers=1, radial_basis=4)
    assert model.path_log_scales.numel() > 0
    assert model.path_log_scales.requires_grad
    assert torch.allclose(model.path_log_scales.detach().exp(), torch.ones_like(model.path_log_scales))
    norms = model.path_norms.tolist()
    assert all(0.0 < value <= 1.0 for value in norms)


def test_doublecover_path_normalization_can_be_disabled():
    model = HamiltonianMPNN(hidden_dim=16, num_layers=1, radial_basis=4, path_normalization="none")
    norms = model.path_norms.tolist()
    assert norms
    assert all(value == 1.0 for value in norms)


def test_doublecover_backbone_exposes_node_edge_equivariant_features():
    sample = generate_no_dataset(1)[0]
    model = HamiltonianMPNN(hidden_dim=16, num_layers=1, radial_basis=4, equiv_channels=5)
    features = model._backbone_features(sample, torch.device("cpu"), next(model.parameters()).dtype)
    assert features["node_attr"].shape == (2, 16)
    assert features["state_attr"].shape == (16,)
    assert torch.allclose(features["state_condition"], electronic_state_condition_tensor(sample, dtype=features["state_condition"].dtype))
    assert features["edge_attr"].shape[0] == 2
    assert features["edge_attr"].shape[1] == 16
    assert features["edge_equiv"][1].shape == (2, 5, 3)
    assert features["node_equiv"][1].shape == (2, 5, 3)
    assert features["edge_lookup"][(0, 1)] in {0, 1}
    assert features["shell_attr"].shape == (len(sample["basis_blocks"]), 16)
    assert features["pair_attr"].shape[1] == 16
    assert features["shell_irreps"][1].shape == (len(sample["basis_blocks"]), 5, 3)
    assert features["pair_irreps"][1].shape == features["pair_equiv"][1].shape
    assert torch.allclose(features["pair_irreps"][2], features["pair_equiv"][2])
    assert features["pair_equiv"][1].shape[1:] == (5, 3)
    assert features["pair_equiv"][2].shape[1:] == (5, 5)
    assert features["pair_equiv_norms"].shape == (features["pair_attr"].shape[0], model.max_backbone_l + 1)
    assert model.model_config["equiv_channels"] == 5
    assert model.model_config["pair_mp_layers"] == 2


def test_ictd_fusion_backbone_exposes_fused_equivariant_features_without_readout():
    sample = generate_no_dataset(1)[0]
    model = HamiltonianMPNN(
        hidden_dim=8,
        num_layers=1,
        radial_basis=4,
        equiv_channels=3,
        max_coupling_l=1,
        backbone_type="ictd-fusion",
    )
    assert model.model_config["backbone_type"] == "ictd-fusion"
    assert not any(type(module).__name__ == "FusionProduct5ReadoutSO3" for module in model.modules())
    assert not any(type(module).__name__ == "EquivariantScalarReadoutSO3" for module in model.modules())

    features = model._backbone_features(sample, torch.device("cpu"), next(model.parameters()).dtype)
    assert features["node_attr"].shape == (2, 8)
    assert features["node_scalar"].shape[0] == 2
    assert len(features["ictd_layer_states"]) == model.ictd_fusion_num_interaction
    assert features["ictd_fusion_state"].shape[0] == 2
    for k in range(model.max_backbone_l + 1):
        assert features["node_equiv"][k].shape == (2, 3, 2 * k + 1)
    assert features["shell_attr"].shape == (len(sample["basis_blocks"]), 8)
    assert features["pair_equiv"][1].shape[1:] == (3, 3)


def test_ictd_fusion_backbone_uses_direct_edge_interactions():
    sample = generate_no_dataset(1)[0]
    kwargs = dict(
        hidden_dim=8,
        num_layers=1,
        radial_basis=4,
        equiv_channels=3,
        max_coupling_l=1,
        backbone_type="ictd-fusion",
        ictd_fusion_num_interaction=2,
        ictd_fusion_contraction_order=1,
        pair_mp_layers=0,
        operator_mp_layers=0,
    )
    torch.manual_seed(7)
    no_edge_model = HamiltonianMPNN(cutoff=0.1, **kwargs)
    torch.manual_seed(7)
    edge_model = HamiltonianMPNN(cutoff=6.0, **kwargs)

    no_edge_features = no_edge_model._backbone_features(
        sample,
        torch.device("cpu"),
        next(no_edge_model.parameters()).dtype,
    )
    edge_features = edge_model._backbone_features(
        sample,
        torch.device("cpu"),
        next(edge_model.parameters()).dtype,
    )

    assert no_edge_features["edge_attr"].shape[0] == 0
    assert edge_features["edge_attr"].shape[0] > 0
    assert edge_features["edge_equiv"][1].shape[0] == edge_features["edge_attr"].shape[0]
    assert not torch.allclose(no_edge_features["node_attr"], edge_features["node_attr"])


def test_ictd_fusion_backbone_hamiltonian_heads_run():
    sample = generate_no_dataset(1)[0]
    for head_mode in ("direct", "operator-mp"):
        model = HamiltonianMPNN(
            hidden_dim=8,
            num_layers=1,
            radial_basis=4,
            equiv_channels=3,
            max_coupling_l=1,
            backbone_type="ictd-fusion",
            head_mode=head_mode,
            operator_mp_layers=1,
        )
        pred = model(sample, target_kind="hcore", baseline_kind="none", shift_mode="none")
        assert pred.shape == (20, 20)
        assert float(hermitian_error(pred)) < 1.0e-6


def test_ictd_fusion_backbone_end_to_end_equivariance_nonzero():
    sample = generate_no_dataset(1)[0]
    axis = torch.tensor([0.2, -0.4, 0.7], dtype=torch.float64)
    angle = 0.31
    d1 = double_cover_o3_rotation(DoubleCoverO3Irrep(1, 2, -1, two_s=0), axis, angle).real
    # Existing tests use this bridge between ICTC vector coordinates and xyz.
    perm = torch.tensor(
        [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
        dtype=torch.float64,
    )
    r_xyz = perm.T @ d1 @ perm
    rotated = dict(sample)
    rotated["pos"] = sample["pos"].to(torch.float64) @ r_xyz.T

    def global_ao_rotation() -> torch.Tensor:
        n = int(sample["x2c_hcore"].shape[0])
        out = torch.eye(n, dtype=torch.complex128)
        for block in sample["basis_blocks"]:
            indices = torch.tensor(block["spin_orbital_indices"], dtype=torch.long)
            transform = block_coupled_transform(sample, block).to(dtype=torch.complex128)
            coupled_rot = torch.block_diag(
                *[
                    double_cover_o3_rotation(ir, axis, angle, dtype=torch.complex128)
                    for ir in _shell_carriers(int(block["l"]))
                ]
            )
            ao_rot = transform @ coupled_rot @ transform.conj().T
            out[indices[:, None], indices[None, :]] = ao_rot
        return out

    def make_nonzero(model: HamiltonianMPNN) -> None:
        with torch.no_grad():
            model.path_heads.layer1.bias.fill_(0.17)
            model.onsite_heads.layer1.bias.fill_(0.17)
            model.path_equiv_mix.weight.fill_(0.031)
            model.onsite_equiv_mix.weight.fill_(0.027)
            for gate in model.operator_mp_gates:
                gate[-1].bias.fill_(0.2)

    ao_rot = global_ao_rotation()
    for head_mode in ("direct", "operator-mp"):
        torch.manual_seed(123)
        model = HamiltonianMPNN(
            hidden_dim=8,
            num_layers=1,
            radial_basis=4,
            equiv_channels=3,
            max_coupling_l=1,
            backbone_type="ictd-fusion",
            head_mode=head_mode,
            operator_mp_layers=1,
        ).double()
        make_nonzero(model)
        model.eval()
        with torch.no_grad():
            h = model(sample, target_kind="hcore", baseline_kind="none", shift_mode="none")
            h_rot = model(rotated, target_kind="hcore", baseline_kind="none", shift_mode="none")
        assert float(h.abs().max()) > 1.0e-3
        expected = ao_rot @ h @ ao_rot.conj().T
        rel = (h_rot - expected).norm() / h_rot.norm().clamp_min(torch.finfo(h_rot.real.dtype).eps)
        assert float(rel) < 1.0e-8


def test_doublecover_default_uses_operator_mp_head():
    model = HamiltonianMPNN(hidden_dim=16, num_layers=1, radial_basis=4)
    assert model.head_mode == "operator-mp"
    assert model.model_config["head_mode"] == "operator-mp"
    assert model.model_config["operator_mp_layers"] == 2
    assert model.model_config["operator_mp_residual_scale"] == 0.1
    assert model.model_config["equiv_channels"] == 16


def test_direct_head_mode_fallback_runs():
    sample = generate_no_dataset(1)[0]
    model = HamiltonianMPNN(hidden_dim=16, num_layers=1, radial_basis=4, head_mode="direct")
    assert model.model_config["head_mode"] == "direct"
    pred = model(sample, target_kind="hcore", baseline_kind="none", shift_mode="none")
    assert pred.shape == (20, 20)
    assert float(hermitian_error(pred)) < 1.0e-6


def test_direct_head_uses_batched_initial_without_operator_mp():
    sample = generate_no_dataset(1)[0]
    model = HamiltonianMPNN(
        hidden_dim=16,
        num_layers=1,
        radial_basis=4,
        head_mode="direct",
        equiv_channels=4,
    )
    with torch.no_grad():
        model.path_equiv_mix.weight.fill_(0.05)
        model.onsite_equiv_mix.weight.fill_(0.05)
    dtype = next(model.parameters()).dtype
    features = model._backbone_features(sample, torch.device("cpu"), dtype)
    block_pairs = select_block_pairs(sample, block_cutoff=model.block_cutoff)
    operators, _meta = model._initial_coupled_operator_blocks(sample, features, block_pairs, dtype)
    expected_blocks = model._coupled_operator_blocks_to_ao(
        sample,
        operators,
        block_pairs,
        torch.device("cpu"),
        torch.complex128 if dtype == torch.float64 else torch.complex64,
    )
    actual_blocks = model.predict_block_values_sample(
        sample,
        target_kind="hcore",
        baseline_kind="none",
        shift_mode="none",
        features=features,
    )
    for (_pair_expected, expected), (_pair_actual, actual) in zip(expected_blocks, actual_blocks):
        assert torch.allclose(actual, expected, atol=1.0e-7)


def test_operator_mp_layers_zero_runs():
    sample = generate_no_dataset(1)[0]
    model = HamiltonianMPNN(
        hidden_dim=16,
        num_layers=1,
        radial_basis=4,
        head_mode="operator-mp",
        operator_mp_layers=0,
    )
    pred = model(sample, target_kind="hcore", baseline_kind="none", shift_mode="none")
    assert pred.shape == (20, 20)
    assert float(hermitian_error(pred)) < 1.0e-6


def test_operator_mp_can_change_initial_operator_when_gate_enabled():
    sample = generate_no_dataset(1)[0]
    model = HamiltonianMPNN(
        hidden_dim=16,
        num_layers=1,
        radial_basis=4,
        head_mode="operator-mp",
        operator_mp_layers=2,
        equiv_channels=4,
    )
    with torch.no_grad():
        model.path_equiv_mix.weight.fill_(0.05)
        model.onsite_equiv_mix.weight.fill_(0.05)
    dtype = next(model.parameters()).dtype
    features = model._backbone_features(sample, torch.device("cpu"), dtype)
    block_pairs = select_block_pairs(sample, block_cutoff=model.block_cutoff)
    operators, _meta = model._initial_coupled_operator_blocks(sample, features, block_pairs, dtype)
    initial_blocks = model._coupled_operator_blocks_to_ao(
        sample,
        operators,
        block_pairs,
        torch.device("cpu"),
        torch.complex128 if dtype == torch.float64 else torch.complex64,
    )
    with torch.no_grad():
        for gate in model.operator_mp_gates:
            gate[-1].bias.fill_(1.0)
    propagated = model._operator_mp_blocks(operators, features)
    propagated_blocks = model._coupled_operator_blocks_to_ao(
        sample,
        propagated,
        block_pairs,
        torch.device("cpu"),
        torch.complex128 if dtype == torch.float64 else torch.complex64,
    )
    nspin = sample["x2c_hcore"].shape[0]
    initial_dense = assemble_hermitian_blocks(
        nspin,
        initial_blocks,
        device=torch.device("cpu"),
        dtype=initial_blocks[0][1].dtype,
    )
    propagated_dense = assemble_hermitian_blocks(
        nspin,
        propagated_blocks,
        device=torch.device("cpu"),
        dtype=propagated_blocks[0][1].dtype,
    )
    assert float((propagated_dense - initial_dense).abs().max()) > 0.0
    assert float(hermitian_error(propagated_dense)) < 1.0e-6


def test_operator_mp_batched_messages_match_slow_reference():
    sample = generate_no_dataset(1)[0]
    model = HamiltonianMPNN(
        hidden_dim=16,
        num_layers=1,
        radial_basis=4,
        head_mode="operator-mp",
        operator_mp_layers=2,
        equiv_channels=4,
    )
    with torch.no_grad():
        model.path_equiv_mix.weight.fill_(0.05)
        model.onsite_equiv_mix.weight.fill_(0.05)
    dtype = next(model.parameters()).dtype
    features = model._backbone_features(sample, torch.device("cpu"), dtype)
    block_pairs = select_block_pairs(sample, block_cutoff=model.block_cutoff)
    bundle, _meta = model._initial_coupled_operator_blocks(sample, features, block_pairs, dtype)
    operators = model._operators_from_bundle(bundle)
    plan = model._operator_mp_plan(operators)
    current = model._sync_operator_hermitian_list([operators[key] for key in plan["keys"]], plan)
    fast = model._batched_operator_mp_messages(current, plan)

    key_to_index = plan["key_to_index"]
    shell_ids = sorted({idx for row, col, _shift in plan["keys"] for idx in (row, col)})
    for out_idx, (row, col, shift) in enumerate(plan["keys"]):
        slow = torch.zeros_like(current[out_idx])
        if shift != ZERO_SHIFT:
            assert torch.allclose(fast[out_idx], slow, atol=1.0e-7)
            continue
        for mid in shell_ids:
            left_idx = key_to_index.get((row, mid, ZERO_SHIFT))
            right_idx = key_to_index.get((mid, col, ZERO_SHIFT))
            if left_idx is None or right_idx is None:
                continue
            slow = slow + current[left_idx] @ current[right_idx]
        assert torch.allclose(fast[out_idx], slow, atol=1.0e-7)


def test_batched_initial_operator_blocks_match_single_block_reference():
    sample = generate_no_dataset(1)[0]
    model = HamiltonianMPNN(
        hidden_dim=16,
        num_layers=1,
        radial_basis=4,
        head_mode="operator-mp",
        equiv_channels=4,
    )
    with torch.no_grad():
        model.path_equiv_mix.weight.fill_(0.05)
        model.onsite_equiv_mix.weight.fill_(0.05)
    dtype = next(model.parameters()).dtype
    features = model._backbone_features(sample, torch.device("cpu"), dtype)
    block_pairs = select_block_pairs(sample, block_cutoff=model.block_cutoff)
    batched_bundle, _meta = model._initial_coupled_operator_blocks(sample, features, block_pairs, dtype)
    batched = model._operators_from_bundle(batched_bundle)
    single_ops = {}
    for pair in model._directed_block_pairs(block_pairs):
        single_ops[pair_key(pair)] = model._coupled_operator_block(sample, pair, features, dtype)
    single_ops = model._sync_operator_hermitian(single_ops)
    for key, single in single_ops.items():
        assert torch.allclose(batched[key], single, atol=1.0e-7)


def test_equivariant_pair_latents_rotate_as_integer_irreps():
    sample = generate_no_dataset(1)[0]
    model = HamiltonianMPNN(hidden_dim=16, num_layers=1, radial_basis=4, equiv_channels=3).double()
    dtype = next(model.parameters()).dtype
    features = model._backbone_features(sample, torch.device("cpu"), dtype)

    axis = torch.tensor([0.2, -0.4, 0.7], dtype=torch.float64)
    angle = 0.31
    d1 = double_cover_o3_rotation(DoubleCoverO3Irrep(1, 2, -1, two_s=0), axis, angle).real
    perm = torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float64)
    r_xyz = perm.T @ d1 @ perm
    rotated = dict(sample)
    rotated["pos"] = sample["pos"].to(torch.float64) @ r_xyz.T
    rotated_features = model._backbone_features(rotated, torch.device("cpu"), dtype)

    block_atoms = [int(block["atom_index"]) for block in sample["basis_blocks"]]
    offsite_indices = [
        idx
        for idx, (row, col) in enumerate(zip(features["pair_row"].tolist(), features["pair_col"].tolist()))
        if block_atoms[int(row)] != block_atoms[int(col)]
    ]
    assert offsite_indices
    for k in range(min(3, model.max_backbone_l + 1)):
        d_k = double_cover_o3_rotation(
            DoubleCoverO3Irrep(k, 2 * k, 1 if k % 2 == 0 else -1, two_s=0),
            axis,
            angle,
        ).real
        lhs = rotated_features["pair_equiv"][k][offsite_indices]
        rhs = features["pair_equiv"][k][offsite_indices] @ d_k.T
        # High-l harmonic basis conversion and the randomly initialized
        # double-precision network can accumulate ~1e-8 roundoff.  Keep this
        # tight enough to catch representation-axis mistakes without making
        # the test seed/platform-flaky.
        assert float((lhs - rhs).abs().max()) < 3.0e-8
        shell_lhs = rotated_features["shell_irreps"][k]
        shell_rhs = features["shell_irreps"][k] @ d_k.T
        assert float((shell_lhs - shell_rhs).abs().max()) < 1.0e-8


def test_shell_pair_latents_are_directed_but_outputs_are_upper_triangular():
    sample = generate_no_dataset(1)[0]
    model = HamiltonianMPNN(hidden_dim=16, num_layers=1, radial_basis=4, block_cutoff=0.1)
    features = model._backbone_features(sample, torch.device("cpu"), next(model.parameters()).dtype)
    upper_pairs = select_block_pairs(sample, block_cutoff=0.1)
    expected_directed = len(upper_pairs) + sum(
        int(pair["row_block"]) != int(pair["col_block"]) for pair in upper_pairs
    )
    assert features["pair_attr"].shape[0] == expected_directed
    for pair in upper_pairs:
        rb = int(pair["row_block"])
        cb = int(pair["col_block"])
        assert (rb, cb) in features["pair_lookup"]
        if rb != cb:
            assert (cb, rb) in features["pair_lookup"]
    blocks = model.predict_block_values_sample(sample, target_kind="hcore", baseline_kind="none", shift_mode="none")
    assert len(blocks) == len(upper_pairs)


def test_pair_mp_layers_zero_is_valid():
    sample = generate_no_dataset(1)[0]
    model = HamiltonianMPNN(hidden_dim=16, num_layers=1, radial_basis=4, pair_mp_layers=0)
    features = model._backbone_features(sample, torch.device("cpu"), next(model.parameters()).dtype)
    assert features["shell_attr"].shape[0] == len(sample["basis_blocks"])
    assert features["pair_attr"].shape[0] > 0
    assert features["shell_irreps"][0].shape[0] == len(sample["basis_blocks"])
    assert features["pair_irreps"][0].shape[0] == features["pair_attr"].shape[0]
    pred = model(sample, target_kind="hcore", baseline_kind="none", shift_mode="none")
    assert pred.shape == (20, 20)
    assert float(hermitian_error(pred)) < 1.0e-6


def test_electronic_spin_multiplicity_conditions_backbones():
    sample = generate_no_dataset(1)[0]
    quartet = dict(sample)
    quartet.update(
        {
            "multiplicity": 4,
            "spin_multiplicity": 4,
            "two_s": 3,
            "nelec_alpha_beta": (9, 6),
        }
    )

    doublecover = HamiltonianMPNN(hidden_dim=16, num_layers=1, radial_basis=4)
    dtype = next(doublecover.parameters()).dtype
    ref = doublecover._backbone_features(sample, torch.device("cpu"), dtype)["node_attr"]
    alt = doublecover._backbone_features(quartet, torch.device("cpu"), dtype)["node_attr"]
    assert not torch.allclose(ref, alt)


def test_doublecover_path_can_use_backbone_edge_carriers():
    sample = generate_no_dataset(1)[0]
    model = HamiltonianMPNN(hidden_dim=16, num_layers=1, radial_basis=4, equiv_channels=4)
    with torch.no_grad():
        model.path_equiv_mix.weight.fill_(0.05)
    pred = model(sample, target_kind="hcore", baseline_kind="none", shift_mode="none")
    assert float(pred.abs().max()) > 0.0
    assert float(hermitian_error(pred)) < 1.0e-6


def test_onsite_head_can_consume_equivariant_pair_carriers():
    sample = generate_no_dataset(1)[0]
    model = HamiltonianMPNN(hidden_dim=16, num_layers=1, radial_basis=4, equiv_channels=4, block_cutoff=0.1)
    with torch.no_grad():
        model.onsite_equiv_mix.weight.fill_(0.05)
    pred = model(sample, target_kind="hcore", baseline_kind="none", shift_mode="none")
    assert float(pred.abs().max()) > 0.0
    assert float(hermitian_error(pred)) < 1.0e-6


def test_ccpvdz_doublecover_forward_and_blind_prediction():
    sample = generate_no_dataset(1, basis="cc-pvdz")[0]
    max_l = infer_max_l_from_samples(sample)
    assert max_l == 2
    model = HamiltonianMPNN.from_samples(
        sample,
        hidden_dim=16,
        num_layers=1,
        radial_basis=4,
        max_l="auto",
        max_coupling_l=2,
    )
    pred = model(sample, target_kind="hcore")
    assert pred.shape == (56, 56)
    assert float(hermitian_error(pred)) < 1.0e-6

    blind = {
        key: value
        for key, value in sample.items()
        if key not in {"x2c_fock", "x2c_hcore", "H", "hamiltonian"}
    }
    blind_pred = model.predict_sample(blind, target_kind="fock", baseline_kind="auto")
    assert blind_pred.shape == (56, 56)
    assert float(hermitian_error(blind_pred)) < 1.0e-6


def test_doublecover_forward_from_block_only_sample():
    sample = generate_no_dataset(1)[0]
    attach_block_targets(sample, target_keys=["hcore", "fock"], block_cutoff=0.1, drop_dense=True)
    model = HamiltonianMPNN(hidden_dim=16, num_layers=1, radial_basis=4, block_cutoff=0.1)
    pred = model(sample, target_kind="fock", baseline_kind="auto", shift_mode="learned")
    assert pred.shape == (20, 20)
    assert float(hermitian_error(pred)) < 1.0e-6


def test_block_cutoff_model_zeros_unkept_blocks_without_baseline():
    sample = generate_no_dataset(1)[0]
    model = HamiltonianMPNN(hidden_dim=16, num_layers=1, radial_basis=4, block_cutoff=0.1)
    pred = model(sample, target_kind="hcore", baseline_kind="none", shift_mode="none")
    kept = torch.zeros_like(pred, dtype=torch.bool)
    for row in sample["basis_blocks"]:
        for col in sample["basis_blocks"]:
            if int(row["atom_index"]) != int(col["atom_index"]):
                continue
            rows = torch.tensor(row["spin_orbital_indices"], dtype=torch.long)
            cols = torch.tensor(col["spin_orbital_indices"], dtype=torch.long)
            kept[rows[:, None], cols[None, :]] = True
    assert float(pred.masked_select(~kept).abs().max()) == 0.0


def test_block_sparse_prediction_matches_dense_on_kept_blocks():
    sample = generate_no_dataset(1)[0]
    model = HamiltonianMPNN(hidden_dim=16, num_layers=1, radial_basis=4, block_cutoff=0.1)
    dense = model(sample, target_kind="hcore", baseline_kind="none", shift_mode="none")
    blocks = model.predict_block_values_sample(sample, target_kind="hcore", baseline_kind="none", shift_mode="none")
    assert blocks
    for pair, block in blocks:
        rows = torch.tensor(pair["row_indices"], dtype=torch.long)
        cols = torch.tensor(pair["col_indices"], dtype=torch.long)
        assert torch.allclose(dense[rows[:, None], cols[None, :]], block)


def test_max_coupling_l_prunes_paths():
    # max_l=1 is already sufficient to expose k>1 paths.  Using max_l=2
    # here also builds the unrelated exact l=5 geometry backbone and turns a
    # path-count unit test into a many-minute, multi-GB construction.
    full = HamiltonianMPNN(
        hidden_dim=8,
        num_layers=1,
        radial_basis=4,
        max_l=1,
        max_coupling_l="exact",
    )
    pruned = HamiltonianMPNN(
        hidden_dim=8,
        num_layers=1,
        radial_basis=4,
        max_l=1,
        max_coupling_l=1,
    )
    assert len(pruned.path_log_scales) < len(full.path_log_scales)


def test_fock_auto_shift_mode_resolves_to_learned_only_for_fock():
    assert resolve_shift_mode("fock", "auto") == "learned"
    assert resolve_shift_mode("x2c_fock", "auto") == "learned"
    assert resolve_shift_mode("hcore", "auto") == "none"
    assert resolve_shift_mode("fock", "none") == "none"


def test_learned_shift_adds_scalar_overlap_term():
    sample = generate_no_dataset(1)[0]
    model = HamiltonianMPNN(hidden_dim=16, num_layers=1, radial_basis=4, shift_mode="auto")
    with torch.no_grad():
        model.shift_head[-1].bias.fill_(0.25)
    assert torch.allclose(model.scalar_shift_sample(sample, target_kind="fock"), torch.tensor([0.25]).squeeze())
    pred_no_shift = model(sample, target_kind="fock", baseline_kind="auto", shift_mode="none")
    pred_shift = model(sample, target_kind="fock", baseline_kind="auto", shift_mode="learned")
    expected = 0.25 * sample["S"].to(dtype=pred_shift.dtype)
    assert torch.allclose(pred_shift - pred_no_shift, expected, atol=1e-6)
