"""Names of the levels of theory (charge_lock.theory): read from INPUTs, kept in the models, found again by the MD.

  1 names of INPUTs: functional, hybrid parameters, dispersion, +U per element, solvers, spin; spellings of one value
  2 +U by element: the order of the atom types does not matter, their U do; several types of one element
  3 levels of a data set and of a model; a model from before the names; unknown levels refused; notes
  4 the names in the configs of lock and heads, through a checkpoint; the same weights with and without names
  5 the MD's --level: name, number, or the only level trained
  6 an implicit solvent refused
CPU, seconds: python -m pytest tests/test_charge_lock_theory.py
"""
import pytest
import torch

from ictc_volth.charge_lock import boundary as bd
from ictc_volth.charge_lock import md, theory
from ictc_volth.charge_lock.lock import ChargeLock, load_lock
from ictc_volth.charge_lock.short_range import ShortRange, load_short


def name(tmp_path, text, Z=(83, 52, 52)):
    p = tmp_path / "INPUT"
    p.write_text("INPUT_PARAMETERS\n" + text)
    return theory.theory_name(p, Z)


@pytest.mark.parametrize("text, expected", [
    ("ecutwfc 100\n", "default"),
    ("nspin 4\nlspinorb 1\nnoncolin 0\n", "default+soc"),
    ("LSPINORB true  # comment\nnspin 4\n", "default+soc"),
    ("nspin 4\nlspinorb 1\nnoncolin 1\n", "default+noncollinear+soc"),
    ("nspin 4\n", "default+nspin4"),
    ("nspin 4\nnoncolin 1\n", "default+noncollinear"),
    ("nspin 2\nlspinorb on ! ABACUS sets nspin 4\n", "default+soc"),
    ("lspinorb 1\nsoc_lambda 0.5\n", "default+soc[soc_lambda=0.5]"),
    ("nspin 2\nnupdown 2.0\n", "default+spin[nupdown=2]"),
    ("! a comment line\ndft_functional hse ! 25 %\nexx_hybrid_alpha 0.25 ! mix\n", "hse[exx_hybrid_alpha=0.25]"),
    ("dfthalf_type 1\nrdmft 0\n", "default+dfthalf_type=1"),
    ("nspin 2\ndft_functional PBE\n", "pbe+spin"),
    ("dft_functional XC_GGA_X_PBE+XC_GGA_C_PBE\n", "xc_gga_x_pbe+xc_gga_c_pbe"),
    ("dft_functional hse\nexx_hybrid_alpha 0.30\nexx_pca_threshold 1e-4\n", "hse[exx_hybrid_alpha=0.3]"),
    ("dft_functional pbe\nvdw_method none\n", "pbe"),
    ("dft_functional pbe\nvdw_method d3_bj\nnspin 4\nlspinorb 1\n", "pbe+d3_bj+soc"),
    ("vdw_method d2\nvdw_s6 0.750\nvdw_C6_file /some/where/C6.txt\n", "default+d2[vdw_s6=0.75;vdw_c6_file=c6.txt]"),
    ("dft_plus_u 0\nhubbard_u 4.0 0.0\norbital_corr 2 -1\n", "default"),
    ("dft_plus_u 1\nhubbard_u 0.0 0.0\norbital_corr 2 1\n", "default"),
    ("esolver_type ofdft\n", "default+ofdft"),
    ("esolver_type ofdft\nof_kinetic wt\n", "default+ofdft[of_kinetic=wt]"),
    ("deepks_scf 1\ndeepks_model /a/model.ptg\n", "default+deepks[deepks_model=model.ptg]"),
])
def test_names(tmp_path, text, expected):
    got = name(tmp_path, text)
    assert got == expected and "," not in got and " " not in got


def test_hubbard(tmp_path):
    fe_o = name(tmp_path, "dft_plus_u 1\nhubbard_u 4.0 0.0\norbital_corr 2 -1\n", (26, 26, 8))
    o_fe = name(tmp_path, "dft_plus_u true\nhubbard_u 0 4\norbital_corr -1 2\n", (8, 26, 26))
    assert fe_o == o_fe == "default+U[Z26:d=4]"
    assert name(tmp_path, "dft_plus_u 1\nhubbard_u 4.0 0.0\norbital_corr 2 -1\n", (8, 26, 26)) == "default+U[Z8:d=4]"
    assert name(tmp_path, "dft_plus_u 1\nhubbard_u 3 4\norbital_corr 2 2\n", (27, 26)) == "default+U[Z26:d=4;Z27:d=3]"
    assert name(tmp_path, "dft_plus_u 2\nhubbard_u 4 0\norbital_corr 2 -1\n", (26, 8)) == "default+U2[Z26:d=4]"
    two = name(tmp_path, "dft_plus_u 1\nhubbard_u 4 5 0\norbital_corr 2 2 -1\n", (26, 26, 8))      # Fe1, Fe2, O
    assert two == "default+U[types26/8:u=4/5/0:l=2/2/-1]"
    u = "dft_plus_u 1\nhubbard_u 4 5 3 ! eV\norbital_corr 2 2 2\n"
    assert name(tmp_path, u, (26, 26, 27)) != name(tmp_path, u, (26, 27, 26)) == "default+U[Z26:d=3;Z26:d=4;Z27:d=5]"
    afm = name(tmp_path, "dft_plus_u 1\nhubbard_u 4 0 4\norbital_corr 2 -1 2\n", (28, 28, 8, 8, 28, 28))    # Ni1, O, Ni2
    assert afm == "default+U[Z28:d=4]"
    assert "omc=2" in name(tmp_path, "dft_plus_u 1\nhubbard_u 4 0\norbital_corr 2 -1\nomc 2\n", (28, 8))
    yukawa = name(tmp_path, "dft_plus_u 1\norbital_corr 2 -1\nyukawa_potential 1\nyukawa_lambda 1.5\n", (26, 8))
    assert yukawa == "default+U[Z26:d][yukawa_potential=1;yukawa_lambda=1.5]"


def samples(*names):
    return [dict(id=f"s{k}", theory=n, numerics=dict(ecutwfc="100")) for k, n in enumerate(names)]


def test_levels():
    S = samples("pbe+soc", "pbe", "pbe+d3_bj", "pbe")
    names = theory.level_names(S)
    assert names == ["pbe", "pbe+d3_bj", "pbe+soc"]
    theory.set_levels(S, dict(levels=3, level_names=names))
    assert [s["level"] for s in S] == [2, 0, 1, 0]
    old = theory.set_levels(samples("default", "pbe", "default+soc", "pbe+soc"), dict(levels=2))   # before the names
    assert [s["level"] for s in old] == [0, 0, 1, 1]
    for bad, config in (("pbe+d3_bj", dict(levels=2)), ("default", dict(levels=1)), ("default", dict(levels=3)),
                        ("pbe", dict(levels=2, level_names=["default", "default+soc"]))):
        with pytest.raises(ValueError, match="s0: level of theory"):
            theory.set_levels(samples(bad), config)
    S = samples("default", "default", "pbe")
    assert len(theory.notes(S)) == 1 and theory.notes(S)[0].startswith("2 of 3 frames name no dft_functional")
    assert "another level" in theory.notes(S)[0] and "another level" not in theory.notes(S[:2])[0]
    S[1]["numerics"] = dict(ecutwfc="60")
    assert theory.notes(S)[1] == "level default: ecutwfc differs between frames: 100 (1), 60 (1)"
    assert theory.notes(samples("pbe", "pbe+soc")) == []


NAMES = ["pbe", "pbe+U[Z26:d=4]", "pbe+soc"]


def saved(tmp_path, model, file):
    torch.save(dict(model=model.state_dict(), config=model.config), tmp_path / file)
    return tmp_path / file


def test_models(tmp_path):
    for make, load in ((lambda **kw: ChargeLock(levels=3, **kw), load_lock),
                       (lambda **kw: ShortRange(levels=3, e_ref=[0.] * 3, **kw), load_short)):
        torch.manual_seed(0)
        plain = make()
        torch.manual_seed(0)
        named = make(level_names=NAMES)
        assert "level_names" not in plain.config and named.config["level_names"] == NAMES
        assert {k: v for k, v in named.config.items() if k != "level_names"} == plain.config
        assert all(torch.equal(a, b) for a, b in zip(plain.state_dict().values(), named.state_dict().values()))
        back = load(saved(tmp_path, named, "m.pt"))[0]
        assert theory.level_index("pbe+soc", back.config) == 2
        for bad in (NAMES[:2], ["pbe", "pbe", "pbe+soc"]):
            with pytest.raises(ValueError, match="one name per level"):
                make(level_names=bad)


def test_md_level():
    lock, old = ChargeLock(levels=3, level_names=NAMES), ChargeLock(levels=2)
    head = ShortRange(levels=3, e_ref=[0.] * 3, level_names=NAMES)
    head.mark_trained(torch.tensor([26, 8]), 1)
    assert md.level_of("pbe+soc", lock) == 2 and md.level_of("2", lock) == 2 and md.level_of(1, lock) == 1
    assert md.level_of(None, lock, head) == 1 and md.level_of(None, ChargeLock(levels=1, level_names=["pbe"])) == 0
    assert md.level_of("default+soc", old) == md.level_of("pbe+soc", old) == md.level_of("1", old) == 1
    for bad in (lambda: md.level_of(None, lock), lambda: md.level_of("3", lock)):
        with pytest.raises(SystemExit, match="--level"):
            bad()
    with pytest.raises(ValueError, match="none of the model's"):
        md.level_of("pbe+d3_bj", lock, head)
    head.mark_trained(torch.tensor([26, 8]), 2)
    with pytest.raises(SystemExit, match="--level"):
        md.level_of(None, lock, head)


def test_solvent():
    d = dict(efield_flag=1, dip_cor_flag=1, gate_flag=1, efield_dir=2, zgate=.82, efield_pos_max=.82, efield_pos_dec=.08)
    bd.from_abacus(dict(d, imp_sol=0), 40.)
    with pytest.raises(NotImplementedError, match="imp_sol"):
        bd.from_abacus(dict(d, imp_sol=1), 40.)
