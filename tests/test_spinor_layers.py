from ictc_volth.backends import DoubleCoverO3Irrep


def test_invalid_backend_integer_spin_counterexample_is_distinguished():
    irrep = DoubleCoverO3Irrep(parent_l=1, two_j=2, parity=1, two_s=2)
    assert irrep.has_spin_parent
    assert irrep.is_spinor
    assert not irrep.is_half_integer
