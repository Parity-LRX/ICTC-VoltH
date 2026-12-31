__all__ = [
    "DoubleCoverO3Irrep",
    "DoubleCoverO3TensorProduct",
    "apply_double_cover_o3_tp",
    "build_double_cover_o3_cg",
    "build_double_cover_o3_matrix_basis",
    "check_double_cover_o3_equivariance",
    "double_cover_o3_generators",
    "double_cover_o3_inversion",
    "double_cover_o3_rotation",
    "flush_matrix_basis_disk_cache",
    "orbital_spinor_basis",
]


def __getattr__(name: str):
    if name in __all__:
        from . import ictd_double_cover_o3 as _backend

        return getattr(_backend, name)
    raise AttributeError(name)
