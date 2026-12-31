"""Level of theory of a DFT frame: a name made from the settings of its ABACUS INPUT that define the energy.

  functional   dft_functional; 'default' where the INPUT names none: ABACUS then takes the pseudopotentials' own,
               which the INPUT does not tell (not guessed here)
  parameters   of a hybrid or external functional, where written out:  hse[exx_hybrid_alpha=0.3]
  dispersion   vdw_method and its parameters where written out:        pbe+d3_bj
  +U           per element with U, in the order of atomic numbers:     pbe+U[Z26:d=4]
  others       other solvers, DFT-1/2, RDMFT, DMFT, DeePKS:            default+ofdft
  spin         +spin (nspin 2), +nspin4 (moments along z only), +noncollinear, +soc, constraints on the moment

Frames of one name share a level: the frame condition of the charge lock and the short-range head, with its own
reference energies. In doubt two names: a parameter written out differs from one left out, also at its default
value, and +U on several atom types of one element is named as written. Too many levels only share less; two theories
under one level would contradict each other. Names hold no comma and no blank.

What the INPUT does not tell is not compared: the pseudopotential and orbital files, the k points of a KPT file, the
targets of constrained moments, and the ABACUS version, on which the meaning of some settings depends (the projector
of dft_plus_u 1 changed in 3.6, the functional of unset D3 parameters after 3.0). Numerical settings (NUMERICS:
cutoff, smearing, basis, k spacing) should be converged, not learned: they make no level. notes() names those that
differ within one level, and files of one name in different folders.

Dispersion that is a function of the nuclei alone, named with all its parameters (split: D3 with Becke-Johnson damping), makes
no level: it is added to the energy after everything else, so a charge lock does not see it and a short-range head is trained
without it (dispersion). A frame keeps its full name; its level is the model's of that name if there is one, else the one
without that part.

A model keeps its levels' names in its config ('level_names'). Models from before the names have two levels, without
and with spin-orbit coupling, for a PBE functional named or left to the pseudopotentials (LEGACY).
"""
from __future__ import annotations

import re
from collections import Counter
from itertools import groupby

from .boundary import _bool, read_values

LEGACY = (("default", "pbe"), ("default+soc", "pbe+soc"))
FUNCTIONAL = ("exx_hybrid_alpha", "exx_hse_omega", "exx_fock_alpha", "exx_fock_lambda", "exx_erfc_alpha", "exx_erfc_omega",
              "xc_exch_ext", "xc_corr_ext", "xc_temperature")
DISPERSION = ("vdw_s6", "vdw_s8", "vdw_a1", "vdw_a2", "vdw_d", "vdw_abc", "vdw_c6_file", "vdw_c6_unit", "vdw_r0_file",
              "vdw_r0_unit")
HUBBARD = ("yukawa_potential", "yukawa_lambda", "onsite_radius", "hund_j", "omc")
ORBITAL_FREE = ("of_kinetic", "of_tf_weight", "of_vw_weight", "of_wt_alpha", "of_wt_beta", "of_wt_rho0", "of_lkt_a")
OTHERS = ("dfthalf_type", "rdmft", "rdmft_power_alpha", "ml_exx", "sc_mag_switch")
MOMENT = ("nupdown", "tot_magnetization")
FILES = ("deepks_model", "vdw_c6_file", "vdw_r0_file")
NUMERICS = ("basis_type", "ecutwfc", "smearing_method", "smearing_sigma", "smearing_sigma_temp", "kspacing",
            "vdw_cutoff_type", "vdw_cutoff_radius", "vdw_radius_unit", "vdw_cutoff_period", "vdw_cn_thr", "vdw_cn_thr_unit")
DISPERSED = re.compile(r"\+(?:d2|d3_0|d3_bj|d4)(?![\w])")       # a name with a dispersion in it
ORBITAL = {0: "s", 1: "p", 2: "d", 3: "f"}
SEPARABLE = re.compile(r"\+d3_bj\[vdw_s6=([-+.\de]+);vdw_s8=([-+.\de]+);vdw_a1=([-+.\de]+);vdw_a2=([-+.\de]+)"
                       r"(?:;vdw_abc=(?:0|f|false|\.false\.))?\]")


def _norm(v):
    """A value as it enters a name: numbers in one spelling, files without their directory, lower case."""
    try:
        return f"{float(v):.10g}"
    except ValueError:
        return v.rsplit("/", 1)[-1].lower().replace(",", ";")


def _written(v, keys):
    """The parameters written out among keys: '[a=1;b=2/3]', or ''."""
    p = [f"{k}={'/'.join(map(_norm, v[k]))}" for k in keys if v.get(k)]
    return f"[{';'.join(p)}]" if p else ""


def _hubbard(v, Z):
    """'+U[...]' of a DFT+U run, '' if no element has a U. hubbard_u and orbital_corr go by atom type, and the atoms
    are listed type by type: each run of one element in Z is a type, unless types of one element follow each other."""
    mode = (v.get("dft_plus_u") or ["0"])[0]
    mode = "2" if mode == "2" else str(int(_bool(mode)))
    if mode == "0":
        return ""
    U, l = [float(u) for u in v.get("hubbard_u", ())], [int(u) for u in v.get("orbital_corr", ())]
    types = [z for z, _ in groupby(int(z) for z in Z)]
    more = _written(v, HUBBARD)
    yukawa = _bool((v.get("yukawa_potential") or ["0"])[0])      # the U then follow from the screening
    if len(l) != len(types) or (len(U) != len(types) and not yukawa):    # several types of an element: as written
        body = f"types{'/'.join(map(str, types))}:u={'/'.join(map(_norm, v.get('hubbard_u', ())))}" \
               f":l={'/'.join(map(str, l))}"
    else:
        body = ";".join(f"Z{z}:{ORBITAL.get(k, k)}" + ("" if yukawa else f"={u:.10g}")
                        for z, k, u in sorted(set(zip(types, l, [1.] * len(types) if yukawa else U)))
                        if k >= 0 and u != 0.)
    return f"+U{'' if mode == '1' else mode}[{body}]{more}" if body else ""


def theory_name(inp, Z):
    """The name (module docstring) of the level of theory of an INPUT (path, or dict of value lists) for the atomic
    numbers Z in the order of the run's atoms."""
    v = inp if isinstance(inp, dict) else read_values(inp)
    one = lambda k, d: (v.get(k) or [d])[0].lower()  # noqa: E731
    on = lambda k: _bool(one(k, "0"))  # noqa: E731
    name = one("dft_functional", "default").replace(",", ";") + _written(v, FUNCTIONAL)
    if one("vdw_method", "none") not in ("none", "0"):
        name += "+" + one("vdw_method", "none") + _written(v, DISPERSION)
    name += _hubbard(v, Z)
    if one("esolver_type", "ksdft") != "ksdft":
        name += "+" + one("esolver_type", "ksdft") + _written(v, ORBITAL_FREE)
    for k in OTHERS:
        if one(k, "0") not in ("0", "false", "f", "off", "none"):
            name += f"+{k}={_norm(v[k][0])}"
    if on("dft_plus_dmft"):
        name += "+dmft"
    if on("deepks_scf"):
        name += "+deepks" + _written(v, ("deepks_model",))
    soc, noncol, nspin = on("lspinorb"), on("noncolin"), int(one("nspin", "1"))
    if noncol:
        name += "+noncollinear"
    elif not soc and nspin != 1:                      # (with soc or noncolin ABACUS sets nspin to 4)
        name += "+spin" if nspin == 2 else f"+nspin{nspin}"
    return name + ("+soc" + _written(v, ("soc_lambda",)) if soc else "") + _written(v, MOMENT)


def numerics(inp):
    """What notes() compares within a level: the numerical settings, those of a dispersion that this module does not know (vdw_...)
    among them, and the files of the name with their folders."""
    v = inp if isinstance(inp, dict) else read_values(inp)
    more = tuple(k for k in v if k.startswith("vdw_") and k not in ("vdw_method", *DISPERSION, *NUMERICS))
    return {k: v[k][0] if k in FILES else "/".join(map(_norm, v[k])) for k in NUMERICS + FILES + more if v.get(k)}


def split(name):
    """A level's name without its dispersion, and that dispersion's parameters (dict(s6, s8, a1, a2), a2 in bohr), if it is one
    that can be taken off the labels (module docstring); else the name as it is, and None."""
    m = SEPARABLE.search(name)
    try:
        return (name, None) if m is None else (name[:m.start()] + name[m.end():], dict(zip(("s6", "s8", "a1", "a2"), map(float, m.groups()))))
    except ValueError:                                # (not numbers after all)
        return name, None


def level_names(samples):
    """The names of the samples' levels of theory, sorted: the levels of a model trained on them (without a dispersion that
    can be taken off: split)."""
    return sorted({split(s["theory"])[0] for s in samples})


def check_names(levels, names):
    names = [str(n) for n in names]
    if len(names) != levels or len(set(names)) != levels:
        raise ValueError(f"level_names needs one name per level ({levels}), got {names}")
    return names


def names_of(config):
    """Per level of a model (its config) the names it answers to; () for a level without a recorded name."""
    names, levels = config.get("level_names"), config.get("levels", 1)
    if names:
        return [(n,) for n in names]
    return list(LEGACY) if levels == len(LEGACY) else [()] * levels


def known_as(name, config):
    """This name if a model (its config) has a level of it, else the name less a dispersion that can be taken off."""
    return name if any(name in group for group in names_of(config)) else split(name)[0]


def level_index(name, config):
    """The level of a model (its config) that this name is known as."""
    known = names_of(config)
    for k, group in enumerate(known):
        if known_as(name, config) in group:
            return k
    raise ValueError(f"level of theory {name!r} is none of the model's: {[' = '.join(g) or 'unnamed' for g in known]}")


def set_levels(samples, config):
    """Adds to every sample its 'level' in a model (its config) and the name it has there ('known_as'); a level of theory the
    model has not is refused."""
    for s in samples:
        try:
            s["level"], s["known_as"] = level_index(s["theory"], config), known_as(s["theory"], config)
        except ValueError as err:
            raise ValueError(f"{s['id']}: {err}") from None
    return samples


def notes(samples):
    """What a reader should check in a data set: functionals left to the pseudopotentials, numerical settings that
    differ within one level."""
    out = []
    unnamed = sum(s["theory"].split("+")[0].split("[")[0] == "default" for s in samples)
    if unnamed:
        out.append(f"{unnamed} of {len(samples)} frames name no dft_functional: 'default' is the functional of their "
                   f"pseudopotentials, which must be the same in all of them"
                   + (" (frames that name it count as another level)" if unnamed < len(samples) else ""))
    for name in level_names(samples):
        group = [s for s in samples if split(s["theory"])[0] == name]
        with_d = [s for s in group if s["theory"] != name] or group          # (its settings: only of frames that have one)
        for k in (*NUMERICS, *FILES, *sorted({k for s in group for k in s["numerics"]} - {*NUMERICS, *FILES})):
            c = Counter(s["numerics"].get(k, "not written") for s in (with_d if k.startswith("vdw") else group))
            if len(c) > 1:
                out.append(f"level {name}: {k} differs between frames: "
                           + ", ".join(f"{v} ({n})" for v, n in sorted(c.items())))
    return out
