"""Reports on dynamics runs (reads their output directories).

python md_report.py runs [--layer-atoms M] <run dir> [...]   per run: status, steps, energy drift, temperature,
    n, shortest distance (over all steps), solver iterations, time per step, and the acceptance verdict (ACCEPT
    below; every criterion). With --layer-atoms (atoms per atomic layer) also the van der
    Waals gap: layers by height at t = 0, the widest spacing between neighbouring ones; else "not checked"
python md_report.py circuit <run dir>                     a voltage step through a resistance: n(t) after the
    step against n_end + (n_jump - n_end) exp(-(t - t_step) / tau) (tau fitted on the first stretch well above
    the fluctuations, against R / k), Joule heat of the step (the steady rate of the late stretch after it, from
    the resistor draining the ion-driven charge fluctuations, subtracted) against k (dn)^2 / 2 with dn between
    the means of the last tenth before the step and of the run. One jump only: a ramp or sweep is refused. A lock
    that fills bands (its trace has no a, m, k): R / k becomes R C of the last tenth, k (dn)^2 / 2 is not reported

Exit status: 0 if every run passes (runs) or the run finished (circuit; of a lock that fills bands also: each step had
the weight its rule gives and fulfils its equation), 1 otherwise.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

# acceptance of an NVE run
ACCEPT = dict(status="finished",
              drift_abs_max_meV_atom=1.0,            # |H - H0| / N over the run
              drift_slope_abs_meV_atom_per_ps=0.05,  # linear trend of (H - H0) / N
              T_mean_over_initial=(1 / 3, 2.),       # no heating or freezing (NVE; a start at rest is not judged)
              min_distance_over_initial=.75,         # no bond collapses (against the first frame's shortest)
              gap_min_over_initial=0.8)              # the van der Waals gap does not close


def load(run):
    run = Path(run)
    cfg = json.loads((run / "config.json").read_text())
    N = cfg["N"]
    fr = np.fromfile(run / "frames.f64", dtype="<f8").reshape(-1, N, 9)
    tr = [json.loads(l) for l in (run / "trace.jsonl").read_text().splitlines()]
    end = json.loads((run / "end.json").read_text())
    if not len(fr) or not tr:
        raise ValueError(f"no frames (status {end.get('status')}, flags {end.get('flags')})")
    return cfg, fr, tr, end


def runs(dirs, layer_atoms=None):
    ok = True
    for run in dirs:
        try:
            cfg, fr, tr, end = load(run)
        except (OSError, ValueError) as ex:
            print(json.dumps(dict(run=Path(run).name, unreadable=repr(ex), verdict=dict(accept=False))))
            ok = False
            continue
        z0, gap = fr[0, :, 2], None
        if layer_atoms:
            if len(z0) % layer_atoms or len(z0) < 2 * layer_atoms:
                raise SystemExit(f"--layer-atoms {layer_atoms}: {len(z0)} atoms are not two or more such layers")
            h = fr[:, :, 2][:, np.argsort(z0).reshape(-1, layer_atoms)].mean(2)      # layer heights
            w = np.diff(h, axis=1)
            w = w[:, int(w[0].argmax())]
            gap = (float(w.mean()), float(w.min()), float(w.max()))
        closest = float(end.get("extremes", {}).get("min_distance_A", {}).get("value", min(r["min_A"] for r in tr)))
        d = np.array([r["drift_meV_atom"] for r in tr])
        t = np.array([r["t_fs"] for r in tr])
        slope = float(np.polyfit(t, d, 1)[0] * 1e3) if len(t) > 2 else None
        out = dict(run=Path(run).name, status=end["status"], flags=end["flags"], steps=end["step"],
                   drift_final_meV_atom=float(d[-1]), drift_max_meV_atom=float(np.abs(d).max()),
                   drift_slope_meV_atom_per_ps=slope, T_mean=float(np.mean([r["T"] for r in tr[1:]] or [tr[0]["T"]])),
                   n_mean=float(np.mean([r["n"] for r in tr])), n_std=float(np.std([r["n"] for r in tr])),
                   min_A=closest, gap_mean_min_max_A=gap,
                   cg_mean=float(np.mean([r["iterations"] for r in tr[1:]] or [0])),
                   ms_per_step=float(np.mean([r["ms"] for r in tr[1:]] or [0])))
        A, T0 = ACCEPT, tr[0]["T"]
        v = dict(status=out["status"] == A["status"],
                 drift_abs_max=out["drift_max_meV_atom"] <= A["drift_abs_max_meV_atom"],
                 drift_slope=slope is not None and abs(slope) <= A["drift_slope_abs_meV_atom_per_ps"],
                 temperature=(A["T_mean_over_initial"][0] <= out["T_mean"] / T0 <= A["T_mean_over_initial"][1]
                              if T0 > 1. else "not checked"),
                 min_distance=closest >= A["min_distance_over_initial"] * tr[0]["min_A"],
                 vdw_gap=gap[1] >= A["gap_min_over_initial"] * float(w[0]) if gap else "not checked")
        out["verdict"] = dict(v, accept=all(u is True for u in v.values() if u != "not checked"))
        ok &= out["verdict"]["accept"]
        print(json.dumps(out))
    return ok


def end_weight(z):
    """md.end_weight (this script runs without the package)."""
    if z < .1:
        return .5 + z / 12 * (1 - z * z / 60 * (1 - z * z / 42 * (1 - z * z / 40)))
    return -1 / np.expm1(-z) - 1 / z


def jump_at(cfg, when, near=0.):
    """(before, after) of a linear source schedule that jumps at this time (repeated times there, within near), else None. At
    the run's t0 the trace starts after such a jump, so it is not seen in the recorded mu_s."""
    spec = str(cfg.get("schedule") or "")
    if not spec.startswith("linear:"):
        return None
    pairs = [tuple(float(u) for u in q.split("=")) for q in spec[len("linear:"):].split(",")]
    at = [v for t_, v in pairs if abs(t_ - when) <= near]
    return (at[0], at[-1]) if len(at) >= 2 and at[0] != at[-1] else None


def changes(cfg, t_end):
    """How often a linear source schedule changes in the run's time (jumps and ramps; other schedules: 0)."""
    spec, t0 = str(cfg.get("schedule") or ""), float(cfg.get("t0_fs") or 0.)
    if not spec.startswith("linear:"):
        return 0
    p = [tuple(float(u) for u in q.split("=")) for q in spec[len("linear:"):].split(",")]
    return sum(v != w and t < t_end - 1e-6 and (s > t0 + 1e-6 or s == t and s >= t0 - 1e-6)
               for (t, v), (s, w) in zip(p, p[1:]))


def circuit(run):
    """The response to the source's step (the largest jump of mu_s in the trace, or a jump at t0 from the
    schedule in config.json). tau_fit_fs (a single exponential toward the late mean, for 0 < R < inf) is
    biased by the thermal fluctuation of the equilibrium charge; the check is R_fit_over_R (~1): the resistance
    that best explains each step's dn from the recorded mu_s, m and k (a check that the charge followed its
    equation, from the trace; it needs every step recorded, every = 1, and 0 < R < inf). A jump at t0: n before
    it is n(t0) for R > 0 (the charge is continuous) and the equilibrium with the value before it for R = 0,
    and the Joule heat is counted from the trace's first record (for R = 0 less the jump's k dn^2 / 2, booked
    at t0), so that a run continued from state.npz (its Joule heat carried) is reported alike. A lock that fills
    bands: the step's own equation, dn = dt [(1 - w) f0 + w f1] / R with f = mu_s - mu and the recorded w. R_fit_over_R
    says little there; what counts: equation_holds (every dn, to 1e-9 of the largest and the solver's rounding),
    weights_as_decided (every w is that of the C the trace says it is from, md.end_weight, or 1 for a step taken again) and
    steps_taken_again (first order in dt; a few, at gaps crossed; the trace does not say whether rightly); all over the whole
    run, the step into the jump with the source before it. A trace without any w: the w of the smaller C or 1, whichever
    fits each step better, and no such check. The state before a jump at t0 with R = 0 is not in the trace: n_before and the
    step's Joule heat are None."""
    cfg, fr, tr, end = load(run)
    fills = tr[0]["k"] is None
    t = np.array([r["t_fs"] for r in tr])
    n = np.array([r["n"] for r in tr])
    ms = np.array([r["mu_source"] for r in tr])
    k = None if fills else np.array([r["k"] for r in tr])
    R = cfg["resistance_eV_fs_per_e2"]
    finite = 0 < R < np.inf
    C = np.array([r["C"] for r in tr]) if fills and finite else None
    d = np.abs(np.diff(ms))
    in_trace = bool(len(d)) and float(d.max()) > 0
    at_t0 = None if in_trace else jump_at(cfg, t[0], 1e-9 * max(1., abs(t[0])))
    if not in_trace and at_t0 is None:
        print(json.dumps(dict(run=Path(run).name, status=end["status"], note="no jump of the source in the run")))
        return end["status"] == "finished"
    if changes(cfg, t[-1]) > 1 or in_trace and int((d > 1e-9 * d.max()).sum()) > 1:
        raise SystemExit(f"{Path(run).name}: the source changes more than once (a ramp or several jumps)")
    j = 0 if at_t0 is not None else int(np.argmax(d)) + 1
    ms_before = at_t0[0] if at_t0 is not None else float(ms[j - 1])
    ts, tail = t[j], slice(j, None)                  # the jump acts at t[j] (the kick is split there)
    n_end = float(n[-len(n) // 10:].mean())          # the last tenth: the new equilibrium (with fluctuations)
    y = np.abs(n[tail] - n_end)
    stop = int(np.argmax(y <= .1 * y[0])) if (y <= .1 * y[0]).any() else len(y)
    use = slice(0, stop)                             # the first stretch while it is well above the fluctuations
    tau = (float(-1 / np.polyfit(t[tail][use] - ts, np.log(y[use]), 1)[0])
           if stop > 3 and finite else None)         # R = 0: the charge follows at once; R = inf: never
    every = int(cfg.get("every", 1))
    # the charge equation itself, free of the thermal noise of n_eq = (mu_s - m) / k (which biases a single
    # exponential fit): each step's dn against the exact update for its (start, end) average of mu_s, m and k
    after = slice(j, None)                             # the steps after the jump
    dn = np.diff(n)[after]
    R_fit = pred = note = None
    checks = {}
    if finite and every == 1 and fills:
        mu = np.array([r["mu"] for r in tr])
        f0, f1 = (ms - mu)[:-1], (ms - mu)[1:]
        if j and jump_at(cfg, t[j]):
            f1[j - 1] = ms_before - mu[j]              # the step into the jump ends with the source before it
        step = lambda w: cfg["dt_fs"] * ((1 - w) * f0 + w * f1) / R                    # (not from t: rounded at a late t0)
        weight = lambda c: end_weight(cfg["dt_fs"] / (R * c) if R * c > 0 else np.inf)
        if any(r.get("w") is not None for r in tr[1:]):
            w, how = np.array([r.get("w") or np.nan for r in tr[1:]]), [r.get("w_from") for r in tr[1:]]
            asked = [1. if h == "again" else weight(C[i] if h == "start" else r.get("C_step") or 0.)
                     for i, (h, r) in enumerate(zip(how, tr[1:]))]
            pred, every_dn = step(w), np.diff(n)
            # the solver places the common level to 1e-14 (1 + |u|): so much, times the states there and dt / R, in n
            limit = (1e-9 * np.abs(every_dn).max() + 1e-13 * cfg["N"] + 1e-13 * (1 + np.abs(ms).max()) * cfg["dt_fs"] / R)
            checks = dict(weights_as_decided=bool((np.abs(w - asked) < 1e-9).all()),
                          steps_taken_again=how.count("again"), steps_with_the_ends_C=how.count("end"),
                          equation_holds=bool((np.abs(every_dn - pred) <= limit).all()))
            pred = pred[after]
        else:
            note = "no weights in the trace: for each step the better of two"
            pred, euler = step(np.array([weight(min(a, b)) for a, b in zip(C[1:], C[:-1])])), step(1.)
            pred, euler = pred[after], euler[after]
            pred = np.where(np.abs(euler - dn) < np.abs(pred - dn), euler, pred)
        R_fit = float(R * (pred @ pred) / (pred @ dn)) if (pred @ dn) and np.isfinite(pred).all() else None
    elif finite and every == 1:
        neq = (ms - np.array([r["m"] for r in tr])) / k
        dt_ = np.diff(t)
        kb, qb = .5 * (k[1:] + k[:-1]), .5 * (neq[1:] + neq[:-1])
        pred = ((qb - n[:-1]) * -np.expm1(-kb * dt_ / R))[after]   # n relaxing toward the step's average n_eq
        R_fit = float(R * (pred @ pred) / (pred @ dn)) if (pred @ dn) else None
    J = np.array([r["joule"] for r in tr])
    rate = lambda a, b: (J[b] - J[a]) / (t[b] - t[a]) if t[b] > t[a] else 0.
    tauR = float(R / k[tail].mean()) if not fills else float(R * C[-len(t) // 10:].mean()) if finite else 0.
    late = int(np.searchsorted(t, ts + 5 * tauR)) if finite else j        # relaxed: 5 tau after the step
    late = min(max(late, len(t) - max(len(t[tail]) // 5, 2)), len(t) - 2)  # from 5 tau on, at most the last fifth
    rate_after = rate(late, len(t) - 1)
    if at_t0 is None:
        n_before = float(n[max(j - max(j // 10, 1), 0):j].mean())          # the last tenth before the step
        J_before, rate_before = J[j - 1], 1e3 * rate(0, j - 1)
    else:                                            # the trace's Joule heat carries a continued run's
        n_before = float(n[0]) if R > 0 else None if fills else float((ms_before - tr[0]["m"]) / k[0])
        J_before = (float(J[0]) if R > 0 else None if fills else
                    float(J[0] - .5 * k[0] * (n[0] - n_before) ** 2))             # R = 0: the jump's, booked at t0
        rate_before = None
    out = dict(run=Path(run).name, status=end["status"], step_at_fs=float(ts), step_at_t0=at_t0 is not None,
               mu_source=(float(ms_before), float(ms[j])),
               n_before=n_before, n_end=n_end, tau_fit_fs=tau, fit_points=stop,
               R_fit_over_R=None if R_fit is None else R_fit / R,
               R_fit_note=note if R_fit is not None else ("needs every = 1" if every != 1 else "needs 0 < R < inf" if not finite
                                                           else "no charge moved after the jump, or a weight is missing"),
               **checks,
               step_dn_rms_residual_e=(float(np.sqrt(((dn - pred) ** 2).mean()))
                                       if pred is not None and dn.size and np.isfinite(pred).all() else None),
               step_dn_rms_e=float(np.sqrt((dn ** 2).mean())) if dn.size else None,
               tau_R_over_k_fs=tauR if finite else None, joule_eV=float(J[-1]),
               joule_rate_before_eV_per_ps=rate_before, joule_rate_late_eV_per_ps=1e3 * rate_after,
               joule_of_step_eV=(None if J_before is None else
                                 float(J[-1] - J_before - rate_after * (t[-1] - t[max(j - 1, 0)]))),
               half_k_dn2_eV=None if fills else float(.5 * k[tail].mean() * (n_end - n_before) ** 2),
               source_work_eV=tr[-1]["work"], heat_eV=tr[-1]["heat"],
               T_mean=float(np.mean([r["T"] for r in tr])), min_A=float(min(r["min_A"] for r in tr)))
    print(json.dumps(out))
    return out["status"] == "finished" and out.get("weights_as_decided", True) and out.get("equation_holds", True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    r = sub.add_parser("runs", help="status, energy drift, temperature, shortest distance of every run")
    r.add_argument("--layer-atoms", type=int, metavar="M", help="atoms per atomic layer, to check the van der Waals gap")
    r.add_argument("run", nargs="+")
    c = sub.add_parser("circuit", help="a voltage step through a resistance")
    c.add_argument("run")
    a = p.parse_args()
    good = circuit(a.run) if a.what == "circuit" else (runs(a.run, a.layer_atoms) if a.layer_atoms else runs(a.run))
    sys.exit(0 if good else 1)
