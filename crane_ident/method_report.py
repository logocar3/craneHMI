"""Run-dependent numbers and tables for the two hand-edited identification documents.

The methods are described in ordinary LaTeX documents you edit; ``analyze.py`` never writes them in ``docs/``:

* ``docs/pendulum_identification.tex``  the swing-damping models (``analyze.py lab``/``synthetic``);
* ``docs/system_identification.tex``    the complete crane model, cart + swing (``analyze.py joint``);
* ``docs/shared/*.tex``                 sections both documents ``\\input`` (rig and data, length calibration,
  swing equation and damping laws, output-error principle, optimiser, selection rule, preamble).

They read the numbers of a run through macros and generated tables in ``<data folder>/results/<name>_<time>/report/``;
``analyze.py`` also copies the document and ``shared/`` there with ``\\resultsdir`` set to that folder (and
compiles the copy with ``--pdf``):

* pendulum: ``method_values.tex`` (``\\Method...``), ``method_tab_experiments/length/selection.tex``
  (``write_method_values``);
* system: ``system_values.tex`` (the shared ``\\Method...`` macros and ``\\Sys...``), ``system_tab_*.tex`` and
  ``method_tab_length.tex`` (``write_system_values``, from ``joint_results.json`` alone).

Every value is one ``\\newcommand`` (math-safe, no surrounding ``$``). The shared sections use only ``\\Method...``
macros that both values files define.
"""
from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path
from typing import Sequence

import numpy as np

from .dataset import release_angle
from .model import DEG, Record
from .model_report import _max_iter, _num, _tt
from .report import model_label

VALUES_FILE = "method_values.tex"


def _mm(x, d=4) -> str:
    """Number for use inside math mode (no surrounding dollars)."""
    return _num(x, d).strip("$")


# the first item of the optimiser section (shared/optimiser.tex), by the Jacobian of the fit
JACOBIAN_TEXT = {
    "ad": (r"Jacobian $\mathcal{J}$ of $r$ exact, by forward-mode automatic differentiation through the simulation: "
           r"the parameters are dual numbers carrying their derivatives through the damping law and every "
           r"Runge--Kutta stage, so $\mathcal{J}$ is the derivative of the discrete recursion itself (one simulation "
           r"with $n$ derivative directions)."),
    "fd": (r"Jacobian $\mathcal{J}$ of $r$ by central differences with steps $10^{-4}\max(1,|p_i|)$ ($2n$ "
           r"simulations for $n$ parameters)."),
}


def _lambda_rule(res: dict) -> str:
    """Text after the value of lambda: how it was scaled and swept (empty for a plain absolute lambda)."""
    def sci(x):                         # 1e-4 -> 10^{-4}, 3e-4 -> 3\times10^{-4}
        m, e = f"{float(x):.0e}".split("e")
        return f"10^{{{int(e)}}}" if m == "1" else f"{m}\\times10^{{{int(e)}}}"

    lam = res.get("lambda") or {}
    parts = []
    if lam.get("relative"):
        parts.append(f"$\\lambda=\\lambda_0 J_c$ with $\\lambda_0={sci(lam.get('lam'))}$ and "
                     f"$J_c={float(lam.get('J_const')):.5g}$, the criterion of the constant-damping fit")
    grid = lam.get("grid") or []
    if len(grid) > 1:
        sym = "\\lambda_0" if lam.get("relative") else "\\lambda"
        parts.append(f"${sym}$ chosen per PI--TS and network model from $\\{{{', '.join(sci(g) for g in grid)}\\}}$ "
                     "by the mean validation RMSE")
    return f" ({'; '.join(parts)})" if parts else ""


def nn_training_values(cfg: dict) -> dict[str, str]:
    """MethodNNTraining (sentence after the fitting stages; empty for Levenberg-Marquardt) and MethodNNOptimizer
    (settings table) for the network training of ``IdentConfig.nn_optimizer`` (results without it: LM)."""
    if cfg.get("nn_optimizer", "lm") != "adam":
        return {"MethodNNTraining": "", "MethodNNOptimizer": "Levenberg--Marquardt"}
    batch = int(cfg.get("nn_batch", 32))
    unit = "windows" if cfg.get("horizon_s") else "records"
    pat = int(cfg.get("nn_patience", 0))
    return {
        "MethodNNTraining": (
            " The networks are not fitted by the Levenberg--Marquardt method but trained as in deep learning: the "
            "gradient of $J$ by backpropagation through the RK4 recursion (the discrete adjoint of every step, then "
            "reverse-mode differentiation of the law over all stage speeds), and Adam ($\\beta_1=0.9$, "
            f"$\\beta_2=0.999$) on shuffled mini-batches of {'all' if batch <= 0 else batch} {unit}, "
            f"{int(cfg.get('nn_epochs', 150))} epochs, learning rate {float(cfg.get('nn_lr', 3e-2)):g} with cosine "
            "decay to 1\\,\\% of it; the parameters of the epoch with the lowest validation loss are kept"
            + (f" (stopped after {pat} epochs without improvement)" if pat > 0 else "") + "."),
        "MethodNNOptimizer": (f"Adam, {int(cfg.get('nn_epochs', 150))} epochs, batch "
                              f"{'all' if batch <= 0 else batch}, rate {float(cfg.get('nn_lr', 3e-2)):g}")}


def _rollout_values(res: dict) -> dict[str, str]:
    """MethodRolloutNote (paragraph after the criterion) and MethodRolloutSel (appended to the selection measure);
    both empty for a free-run fit."""
    ro = res.get("rollout")
    if not ro:
        return {"MethodRolloutNote": "", "MethodRolloutSel": ""}
    ov = float(ro.get("overlap", 0.0))
    note = (r"\paragraph{Rollout windows.} The fits of this run do not simulate whole records. Every record is cut "
            f"into windows of {ro['horizon_s']:g}~s starting every {ro['step_s']:g}~s"
            + (f" (they overlap by {100 * ov:.0f}\\,\\%)" if ov > 0 else " (adjacent, no overlap)")
            + r"; each window is simulated from the filtered angle and angular speed at its first sample (the first "
            r"window from the record's initial state), and in~\eqref{eq:J} $e$ runs over the windows, those of one "
            r"record sharing its weight $1/E$. A model error that only builds up over long runs, such as a slow phase "
            r"drift, then weighs less than in a free run. "
            f"There are {ro['id_windows']} identification windows. The validation measure is the RMSE over the "
            r"validation windows; the evaluation reports both the free-run and the windowed RMSE.")
    return {"MethodRolloutNote": note, "MethodRolloutSel": " over the rollout windows"}


def filter_values(filt: dict | None, dt: float) -> dict[str, str]:
    """Macros of the derivative filters (angle and cart position, filters.py): MethodFilter (sentence),
    MethodFilterName (short, both), MethodFilterNameTheta, MethodFilterNameS, MethodFilterSettings (settings
    table). Results without a stored filter used Savitzky-Golay 21/3 for both signals."""
    from .filters import FILTERS, describe_set, normalize_set
    st = normalize_set(filt)

    def name(f):
        if f["kind"] == "none":
            return "no filter (raw samples, central differences)"
        return FILTERS[f["kind"]].title.replace("-", "--") + " filter"

    def settings(f):
        spec = FILTERS[f["kind"]]
        if not spec.params:
            return f"{spec.title}: raw samples, central differences"
        return (spec.title.replace("-", "--") + ": "
                + ", ".join(f"{p.label} {f['params'][p.name]:g}" for p in spec.params).replace("_", r"\_"))

    same = st["theta"] == st["s"]
    return {"MethodFilter": describe_set(st, dt, latex=True),
            "MethodFilterName": name(st["theta"]) if same else f"{name(st['theta'])} for the angle, "
                                                              f"{name(st['s'])} for the cart position",
            "MethodFilterNameTheta": name(st["theta"]),
            "MethodFilterNameS": name(st["s"]),
            "MethodFilterSettings": (settings(st["theta"]) + " (both signals)" if same else
                                     f"angle: {settings(st['theta'])}; cart position: {settings(st['s'])}")}


def _groups(records: Sequence[Record]) -> list[dict]:
    out: dict[str, dict] = {}
    for r in records:
        g = out.setdefault(r.group or r.name, {"group": r.group or r.name, "split": r.split, "kind": r.kind,
                                               "n": 0, "theta0": [], "title": r.meta.get("title", "")})
        g["n"] += 1
        g["theta0"].append(release_angle(r) * DEG)
    order = {"id": 0, "val": 1, "test": 2}
    return sorted(out.values(), key=lambda g: (order.get(g["split"], 3), g["group"]))


def _peak_speed(records: Sequence[Record]) -> float | None:
    from scipy.signal import savgol_filter
    peak = None
    for r in records:
        if r.split != "id" or r.n < 7:
            continue
        w = min(r.n // 2 * 2 - 1, 21)
        om = savgol_filter(r.y, w, 3, deriv=1, delta=r.dt)
        peak = max(peak or 0.0, float(np.max(np.abs(om))))
    return peak


def _esc(s: str) -> str:
    return str(s).replace("\\", "/").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def method_values(res: dict, records: Sequence[Record], *, prep=None, simulated: bool = False) -> dict[str, str]:
    """Macro name (without backslash) -> LaTeX text."""
    cfg = res["config"]
    synthetic = bool(cfg.get("synthetic"))
    calib = res.get("calibration", {})
    dt = records[0].dt if records else 0.01                       # sampling period of the records (model)
    meta0 = records[0].meta if records else {}
    dt_full = float(meta0.get("dt_full", dt))                     # resampling grid (before decimation)
    dec = int(meta0.get("decimate", 1))
    S = int(cfg.get("substeps", 2))
    sig = cfg.get("sigma")
    n_split = {s: sum(r.split == s for r in records) for s in ("id", "val", "test")}
    fits = calib.get("l_eff_fits") or []
    ls = [f["l_eff"] for f in fits]
    logdec = res.get("logdec") or []
    peak = _peak_speed(records)
    tol = cfg.get("selection_tolerance", 1.01)
    powers = cfg.get("powers", [1, 2, 3])
    models = res["models"]
    hits = [n for n, m in models.items() if (m.get("fit") or {}).get("iterations") is not None
            and _max_iter(n, cfg) and m["fit"]["iterations"] >= _max_iter(n, cfg)]
    wall = res.get("seconds")
    src = ("the synthetic benchmark of the manuscript (Section V-A)" if synthetic else
           "the simulated rig (rehearsal data, not laboratory results)" if simulated else
           "recordings of the laboratory gantry crane (PS600 cart-pole, PoKeys57 acquisition)")
    sel = res.get("selection", {})
    nsel = res.get("nn_selection", {})
    v = {
        "MethodDate": f"{datetime.now():%d %B %Y}",
        "MethodSource": src,
        "MethodNrec": str(len(records)),
        "MethodNid": str(n_split["id"]),
        "MethodNval": str(n_split["val"]),
        "MethodNtest": str(n_split["test"]),
        "MethodIdSamples": str(sum(r.n for r in records if r.split == "id")),
        "MethodDt": f"{dt_full:g}",
        "MethodDtRec": f"{dt:g}",
        "MethodDecimateNote": (f" The grid is then decimated by {dec} before the filters: a zero-phase anti-alias "
                               f"low-pass (Butterworth, order 8, forward and backward, $-3$~dB at 80\\,\\% of the new "
                               f"Nyquist frequency) and every {dec}th sample, keeping the release sample, so the "
                               f"filters, the records and the models use $\\Delta t={dt:g}$~s ({1.0 / dt:.3g}~Hz)."
                               if dec > 1 else ""),
        # the filter set holds the decimation; describe_set scales the windows to the decimated grid itself
        **filter_values(cfg.get("filter") or (prep.filter_cfg() if hasattr(prep, "filter_cfg") else None), dt_full),
        "MethodSGwindow": str(getattr(prep, "sg_window", 21)),
        "MethodSGseconds": f"{getattr(prep, 'sg_window', 21) * dt:g}",
        "MethodSGorder": str(getattr(prep, "sg_order", 3)),
        "MethodThetaSamples": str(getattr(prep, "theta0_samples", 5)),
        "MethodMaxSeconds": f"{getattr(prep, 'max_seconds', 60.0):g}",
        "MethodL": _mm(cfg.get("l")),
        "MethodLspread": _mm(float(np.std(ls, ddof=1)) if len(ls) > 1 else 0.0),
        "MethodLnfits": str(len(fits)),
        "MethodLogdecMax": f"{cfg.get('logdec_max_deg', 6):g}",
        "MethodOmega": _mm(res.get("Omega"), 3),
        "MethodOmegaMargin": f"{cfg.get('omega_margin', 1.1):g}",
        "MethodOmegaRule": ("set by hand" if cfg.get("omega_max") else "from the peak identification speed"),
        "MethodPeakSpeed": _mm(peak, 3),
        "MethodDzero": _mm(float(np.median([x["d0"] for x in logdec])) if logdec else None),
        "MethodNlogdec": str(len(logdec)),
        "MethodSubsteps": str(S),
        "MethodStep": f"{dt / S:g}",
        "MethodSigma": _mm(sig),
        "MethodLambda": _mm(res.get("lambda", {}).get("lam_eff", cfg.get("lam"))),
        "MethodLambdaRule": _lambda_rule(res),
        **_rollout_values(res),
        "MethodJexample": f"{math.degrees(sig * math.sqrt(1000)):.2f}" if sig else "--",
        "MethodDmin": _mm(cfg.get("dmin")),
        "MethodDmax": _mm(cfg.get("dmax")),
        "MethodDelta": _mm(cfg.get("delta")),
        "MethodKlist": ", ".join(map(str, cfg.get("K_list", []))),
        "MethodHlist": ", ".join(map(str, cfg.get("nn_hidden", []))),
        "MethodNNlayers": (str(int(cfg.get("nn_layers", 1))) if any(n.startswith("nn_H") for n in res["models"])
                           else "0"),           # 0: no neural model in this run
        "MethodPowers": ",".join(f"{p:g}" for p in powers),
        "MethodNpartitions": str(len(powers)),
        "MethodNNstarts": str(cfg.get("nn_starts", 3)),
        **nn_training_values(cfg),
        # PI-TS memberships: 0 triangular, 1 Gaussian with widths from the input range, 2 Gaussian with fitted widths
        "MethodMembership": str({"triangular": 0, "gaussian": 1, "gaussian-learned": 2}[
            cfg.get("ts_membership", "triangular")]),
        "MethodIterBaseline": str(cfg.get("max_iter_baseline")),
        "MethodIterFixed": str(cfg.get("max_iter_fixed")),
        "MethodIterJoint": str(cfg.get("max_iter_joint")),
        # results without the setting were fitted with central differences
        "MethodJacobian": JACOBIAN_TEXT[cfg.get("jacobian", "fd")],
        "MethodTol": f"{tol:g}",
        "MethodTolPercent": f"{100 * (tol - 1):.0f}",
        "MethodSeed": str(cfg.get("seed", 0)),
        "MethodWallMinutes": f"{wall / 60:.1f}" if wall else "--",
        "MethodLimitHits": (f"{len(hits)} fit(s) stopped at the iteration limit: "
                            + ", ".join(model_label(n) for n in hits) if hits else
                            "no fit stopped at its iteration limit"),
        "MethodSelK": str(sel.get("K", "--")),
        "MethodSelH": str(nsel.get("H", "--")),
    }
    return v


def table_experiments(records: Sequence[Record]) -> str:
    L = [r"\begin{longtable}{llllrr}",
         r"\caption{Experiments and their split}\label{tab:method_experiments}\\ \toprule",
         r"Experiment & Split & Kind & Description & Records & $\theta_0$ [deg] \\ \midrule\endhead\bottomrule\endfoot"]
    for g in _groups(records):
        th = g["theta0"]
        th_s = f"{np.mean(th):.1f}" if np.ptp(th) < 0.5 else f"{min(th):.1f} to {max(th):.1f}"
        L.append(f"{_tt(g['group'])} & {g['split']} & {g['kind'].replace('_', ' ')} & {_esc(g['title'])} & "
                 f"{g['n']} & {th_s} \\\\")
    L.append(r"\end{longtable}")
    return "\n".join(L)


def table_length(res: dict) -> str:
    fits = res.get("calibration", {}).get("l_eff_fits") or []
    if not fits:
        return r"\emph{No small-amplitude free decays: the length was given or is the benchmark value.}"
    L = [r"\begin{table}[!htbp]\centering\caption{Damped-sine fits of the small free decays}\label{tab:method_length}",
         r"\begin{tabular}{lrrrrr}\toprule Record & $\bar A$ [deg] & $\omega_n$ [rad/s] & $d_0=2\varsigma$ [1/s] & "
         r"$l$ [m] & fit RMSE [deg] \\ \midrule"]
    for f in fits:
        L.append(f"{_tt(f['record'])} & {f['mean_amplitude_deg']:.2f} & {f['omega_n']:.4f} & {f['d0']:.4f} & "
                 f"{f['l_eff']:.4f} & {f['rmse_deg']:.3f} \\\\")
    L.append(r"\bottomrule\end{tabular}\end{table}")
    return "\n".join(L)


def table_selection(res: dict) -> str:
    tol = res["config"].get("selection_tolerance", 1.01)
    L = []
    for key, sym, lab in (("selection", "K", "PI--TS, learned knots"), ("nn_selection", "H", "Neural net")):
        s = res.get(key)
        if not s:
            continue
        L += [r"\begin{center}\begin{tabular}{lcc}\toprule " + f"{lab}: ${sym}$" + r" & Validation RMSE [deg] & \\ \midrule"]
        for k in sorted(s.get("validation", {}), key=lambda x: int(x)):
            mark = "selected" if int(k) == s[sym] else ("minimum" if int(k) == s.get(f"argmin_{sym}") else "")
            L.append(f"{k} & {_num(s['validation'][k])} & {mark} \\\\")
        L += [r"\midrule \multicolumn{3}{l}{threshold " + f"{tol:g} $\\times$ {_num(s.get('minimum'))} = "
              f"{_num(tol * s.get('minimum', float('nan')))}" + r"} \\ \bottomrule\end{tabular}\end{center}"]
    return "\n".join(L) or r"\emph{No selection in these results.}"


# ------------------------------------------------------------------------------------------------
# The identified model on actual samples (section "The identified model, sample by sample")
# ------------------------------------------------------------------------------------------------
SAMPLE_FIGURE = "method_samples"


def example_model(res: dict) -> str | None:
    """The model written out in the document: the selected PI-TS model, else the constant-damping model."""
    models = res["models"]
    for name in (f"tsnf_learned_K{res.get('selection', {}).get('K')}", "nonlinear_const"):
        if name in models and models[name].get("p") is not None:
            return name
    return None


def example_record(records: Sequence[Record]) -> Record | None:
    """An identification record in which the trolley moves (multisine, else pulse), else the first one."""
    ids = [r for r in records if r.split == "id"]
    for kind in ("multisine", "pulse"):
        for r in ids:
            if r.kind == kind and r.n > 50:
                return r
    return ids[0] if ids else None


def simulate_example(res: dict, records: Sequence[Record]) -> dict | None:
    """Free-run simulation of the example record with the example model: every sample of the recursion."""
    from .identify import law_from_result
    from .model import Plant, predict
    name, rec = example_model(res), example_record(records)
    if name is None or rec is None:
        return None
    cfg = res["config"]
    entry = res["models"][name]
    law = law_from_result(entry, cfg)
    p = np.asarray(entry["p"], dtype=float)
    S = int(cfg.get("substeps", 2))
    th, om = predict(law, p, [rec], Plant(l=cfg["l"], linear=False), substeps=S, return_omega=True)
    th, om = th[0], om[0]
    rho = law.rho(np.atleast_2d(p), np.abs(om))[0]
    return {"model": name, "record": rec, "law": law, "p": p, "theta": th, "omega": om, "rho": rho,
            "t": np.arange(rec.n) * rec.dt, "S": S}


def motion_onset(rec: Record) -> int:
    """First sample at which the record is no longer at rest (trolley accelerating or the angle changing)."""
    amax = float(np.max(np.abs(rec.a))) if rec.n else 0.0
    moving = (np.abs(rec.a) > 0.02 * amax) if amax > 0 else np.zeros(rec.n, bool)
    moving |= np.abs(rec.y - rec.y[0]) > math.radians(0.05)
    if rec.omega0 != 0.0 or not moving.any():
        return 0
    return int(np.argmax(moving))


def _sample_rows(n: int, dt: float, onset: int = 0) -> list[int]:
    """The first sample, then the samples from the onset of motion one by one, then a few later instants."""
    first = [0] + list(range(onset, min(onset + 8, n)))
    later = [onset + int(round(t / dt)) for t in (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0)]
    return sorted(set(first + [k for k in later if k < n] + [n - 1]))


def table_model(res: dict, ex: dict | None) -> str:
    """The identified damping law of the example model (knots and values) and the other fitted laws."""
    if ex is None:
        return r"\emph{No identified model in these results.}"
    models, L = res["models"], []
    law = models[ex["model"]]["law"]
    if "xi" in law:
        gauss = "sigma" in law
        cap = (r"centres $\xi_j$, widths $\sigma_j$ ("
               + ("fitted" if law.get("learn_width") else "from the input range") + r") and rule values $\eta_j$ of "
               r"the normalised Gaussian memberships" if gauss else
               r"knots $\xi_j$ and damping values $\eta_j=\rho_d(\xi_j)$")
        L += [r"\begin{table}[!htbp]\centering\caption{Identified PI--TS damping law (" + model_label(ex["model"])
              + "): " + cap + r"}\label{tab:method_law}",
              r"\begin{tabular}{c" + "r" * len(law["xi"]) + r"}\toprule",
              "$j$ & " + " & ".join(str(j + 1) for j in range(len(law["xi"]))) + r" \\ \midrule",
              r"$\xi_j$ [rad/s] & " + " & ".join(f"{x:.4f}" for x in law["xi"]) + r" \\",
              *([r"$\sigma_j$ [rad/s] & " + " & ".join(f"{x:.4f}" for x in law["sigma"]) + r" \\"] if gauss else []),
              r"$\eta_j$ [1/s] & " + " & ".join(f"{e:.5f}" for e in law["eta"]) + r" \\",
              r"\bottomrule\end{tabular}\end{table}"]
    # damping coefficient of every fitted law at a few speeds, for comparison
    from .identify import law_from_result
    Omega = float(res.get("Omega") or 2.0)
    zs = [0.05, 0.1 * Omega, 0.25 * Omega, 0.5 * Omega, Omega]
    rows = []
    for name, m in models.items():
        lw = law_from_result(m, res["config"]) if m.get("p") is not None else None
        if lw is None or not (name in ("local_fitted", "nonlinear_const", "parametric") or name == ex["model"]
                              or name == f"nn_H{res.get('nn_selection', {}).get('H')}"):
            continue
        rho = lw.rho(np.atleast_2d(m["p"]), np.asarray(zs))[0]
        rows.append(f"{model_label(name)} & {m.get('n_params', '')} & " + " & ".join(f"{v:.5f}" for v in rho)
                    + r" \\")
    if rows:
        L += [r"\begin{table}[!htbp]\centering\caption{Damping coefficient $\rho_d(|\omega|)$ [1/s] of the fitted laws "
              r"at a few angular speeds}\label{tab:method_rho}",
              r"\begin{tabular}{lr" + "r" * len(zs) + r"}\toprule Model & Param. & "
              + " & ".join(f"{z:.3g}" for z in zs) + r" \\ & & \multicolumn{" + str(len(zs))
              + r"}{c}{$|\omega|$ [rad/s]} \\ \midrule", *rows, r"\bottomrule\end{tabular}\end{table}"]
    return "\n".join(L)


def table_samples(ex: dict | None) -> str:
    if ex is None:
        return r"\emph{No identification record to show.}"
    r = ex["record"]
    th_m, th, om, rho, t = r.y * DEG, ex["theta"] * DEG, ex["omega"], ex["rho"], ex["t"]
    L = [r"\begin{table}[!htbp]\centering\caption{Free-run simulation of record " + _tt(r.name) + " with "
         + model_label(ex["model"]) + r", sample by sample (the first sample, the samples from the onset of motion, "
         r"then a few later ones). "
         r"$a_n$ is the model input, $\theta_n$ the measured angle; $\hat\theta_n$, $\hat\omega_n$ are simulated "
         r"from the initial state alone.}\label{tab:method_samples}",
         r"\begin{tabular}{rrrrrrrr}\toprule $n$ & $t_n$ [s] & $a_n$ [m/s$^2$] & $\theta_n$ [deg] & "
         r"$\hat\theta_n$ [deg] & $\hat\omega_n$ [rad/s] & $\rho_d(|\hat\omega_n|)$ [1/s] & "
         r"$\hat\theta_n-\theta_n$ [deg] \\ \midrule"]
    prev = -1
    for k in _sample_rows(r.n, r.dt, motion_onset(r)):
        if k > prev + 1:
            L.append(r"\multicolumn{8}{c}{$\vdots$} \\")
        L.append(f"{k} & {t[k]:.2f} & {r.a[k]:+.4f} & {th_m[k]:+.3f} & {th[k]:+.3f} & {om[k]:+.4f} & "
                 f"{rho[k]:.5f} & {th[k] - th_m[k]:+.3f} \\\\")
        prev = k
    L.append(r"\bottomrule\end{tabular}\end{table}")
    return "\n".join(L)


def plot_samples(ex: dict, path: Path, seconds: float = 4.0) -> Path:
    """The first seconds of the example record as samples: input a_n, measured and simulated angle."""
    from . import plots
    plt = plots.plt
    r = ex["record"]
    k0 = max(0, motion_onset(r) - int(round(0.2 / r.dt)))
    sl = slice(k0, min(r.n, k0 + int(round(seconds / r.dt)) + 1))
    t = ex["t"][sl]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.0, 4.6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ax1.plot(t, r.y[sl] * DEG, ls="none", marker="o", ms=2.6, color=plots.MEASURED,
             label=r"measured $\theta_n$ (every sample)")
    ax1.plot(t, ex["theta"][sl] * DEG, color=plots.BLUE, lw=1.6, label=r"simulated $\hat\theta_n$, " +
             model_label(ex["model"]).replace("--", "-"))
    ax1.set_ylabel(r"$\theta$ [deg]")
    ax1.legend(frameon=False, fontsize=8, loc="upper right")
    ax2.plot(t, r.a[sl], ls="none", marker="o", ms=2.0, color=plots.INK, label=r"input $a_n$")
    ax2.set_ylabel(r"$a$ [m/s$^2$]")
    ax2.set_xlabel(r"$t$ [s] (sample period %g s)" % r.dt)
    for ax in (ax1, ax2):
        ax.grid(color=plots.GRID, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=150)
    plt.close(fig)
    return path.with_suffix(".pdf")


def example_values(res: dict, ex: dict | None) -> dict[str, str]:
    if ex is None:
        return {"MethodExAvailable": "0"}
    r, cfg = ex["record"], res["config"]
    g, l = 9.81, float(cfg["l"])
    err = (ex["theta"] - r.y) * DEG
    k1 = min(r.n - 1, 1)
    return {
        "MethodExAvailable": "1",
        "MethodExModel": model_label(ex["model"]),
        "MethodExRecord": _tt(r.name),
        "MethodExKind": r.kind.replace("_", " "),
        "MethodExN": str(r.n),
        "MethodExSeconds": f"{r.n * r.dt:.1f}",
        "MethodExThetaZero": f"{r.theta0 * DEG:+.3f}",
        "MethodExOmegaZero": f"{r.omega0:+.4f}",
        "MethodExRMSE": f"{float(np.sqrt(np.mean(err ** 2))):.3f}",
        "MethodExMaxErr": f"{float(np.max(np.abs(err))):.3f}",
        "MethodExAmax": f"{float(np.max(np.abs(r.a))):.3f}",
        "MethodExOnset": f"{motion_onset(r) * r.dt:.2f}",
        "MethodExThetaOne": f"{ex['theta'][k1] * DEG:+.4f}",
        "MethodGl": _mm(g / l, 4),
        "MethodInvL": _mm(1.0 / l, 4),
        "MethodExFigure": f"figures/{SAMPLE_FIGURE}.pdf",
    }


def write_method_values(res: dict, records: Sequence[Record], out: Path, *, prep=None, simulated: bool = False,
                        log=print) -> Path:
    """Write the macros and tables read by ``docs/pendulum_identification.tex``; returns the values file."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    vals = method_values(res, records, prep=prep, simulated=simulated)
    try:
        ex = simulate_example(res, records)
    except Exception as error:      # noqa: BLE001 - the rest of the document does not depend on it
        log(f"  example simulation for the document failed: {error}")
        ex = None
    vals.update(example_values(res, ex))
    (out / "method_tab_model.tex").write_text(table_model(res, ex) + "\n", encoding="utf-8")
    (out / "method_tab_samples.tex").write_text(table_samples(ex) + "\n", encoding="utf-8")
    if ex is not None:
        plot_samples(ex, out / "figures" / SAMPLE_FIGURE)
    lines = ["% Generated by analyze.py from results.json -- do not edit (rewritten on every run).",
             "% Read by docs/pendulum_identification.tex."]
    lines += [f"\\providecommand{{\\{k}}}{{}}\\renewcommand{{\\{k}}}{{{v}}}" for k, v in vals.items()]
    (out / VALUES_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "method_tab_experiments.tex").write_text(table_experiments(records) + "\n", encoding="utf-8")
    (out / "method_tab_length.tex").write_text(table_length(res) + "\n", encoding="utf-8")
    (out / "method_tab_selection.tex").write_text(table_selection(res) + "\n", encoding="utf-8")
    log(f"Method values for docs/pendulum_identification.tex: {out / VALUES_FILE}")
    return out / VALUES_FILE


# ------------------------------------------------------------------------------------------------
# Complete crane model (analyze.py joint) -> docs/system_identification.tex
# ------------------------------------------------------------------------------------------------
SYSTEM_VALUES_FILE = "system_values.tex"
_SPLITS = ("id", "val", "test")


def _source(simulated: bool) -> str:
    return ("the simulated rig (rehearsal data, not laboratory results)" if simulated else
            "recordings of the laboratory gantry crane (PS600 cart-pole, PoKeys57 acquisition)")


def _example_record(res: dict) -> dict | None:
    recs = res.get("records", [])
    return next((r for r in recs if r["split"] == "test"), None) or next((r for r in recs if r["split"] == "val"), None)


def system_values(res: dict, *, prep: dict | None = None, simulated: bool = False) -> dict[str, str]:
    """Macro name -> LaTeX text for docs/system_identification.tex: the shared ``Method...`` macros (read by
    docs/shared/*.tex) and the ``Sys...`` macros of the joint identification. Needs only joint_results.json."""
    cfg, s1 = res["config"], res.get("stage1", {})
    prep = prep or res.get("prep") or {}
    calib = res.get("calibration", {})
    fits = calib.get("l_eff_fits") or []
    ls = [f["l_eff"] for f in fits]
    recs = res.get("records", [])
    dt = float(recs[0].get("dt", 0.01)) if recs else 0.01
    S = int(cfg.get("substeps", 2))
    tol = cfg.get("selection_tolerance", 1.01)
    powers = cfg.get("powers", [1, 2, 3])
    sg_w, sg_o = int(prep.get("sg_window", 21)), int(prep.get("sg_order", 3))
    sel = res.get("selection", {})
    models = res.get("models", {})
    hits = [n for n, m in models.items() if m.get("hit_limit")]
    rep = res.get("servo_replica", {})
    cv = s1.get("cv_lstsq", {})
    n_split = {s: sum(r["split"] == s for r in recs) for s in _SPLITS}
    is_window = ["_w" in r["name"] for r in recs]
    n_win = sum(is_window)
    sessions = res.get("sessions", {})
    flipped = [k for k, v in sessions.items() if v.get("theta_sign_applied", 1.0) < 0]
    reversed_kept = [k for k, v in sessions.items() if v.get("theta_check", {}).get("sign", 1.0) < 0
                     and v.get("theta_sign_applied", 1.0) > 0]
    if flipped:
        sign_text = (f"The angle of {len(flipped)} of {len(sessions)} session(s) was negated: "
                     + ", ".join(_tt(k) for k in flipped) + " (Table~\\ref{tab:sys_sessions}).")
    elif reversed_kept:
        sign_text = ("The check flags " + ", ".join(_tt(k) for k in reversed_kept)
                     + " as reversed, but the sign was kept (\\texttt{--theta-sign keep}).")
    else:
        sign_text = "Every session has the expected sign (Table~\\ref{tab:sys_sessions})."
    ex = _example_record(res)
    every = int(cfg.get("every", 5))
    delay = res.get("delay", s1.get("delay"))
    wall = res.get("seconds")
    v = {
        # shared with the pendulum document (docs/shared/*.tex)
        "MethodDate": f"{datetime.now():%d %B %Y}",
        "MethodSource": _source(simulated),
        "MethodDt": f"{dt:g}",
        **filter_values(prep.get("filter") or {"kind": "savgol", "params": {"window": sg_w, "order": sg_o}}, dt),
        "MethodSGwindow": str(sg_w),
        "MethodSGseconds": f"{sg_w * dt:g}",
        "MethodSGorder": str(sg_o),
        "MethodThetaSamples": str(prep.get("theta0_samples", 5)),
        "MethodMaxSeconds": f"{prep.get('max_seconds', 30.0):g}",
        "MethodL": _mm(cfg.get("l")),
        "MethodLspread": _mm(float(np.std(ls, ddof=1)) if len(ls) > 1 else 0.0),
        "MethodLnfits": str(len(fits)),
        "MethodLogdecMax": f"{calib.get('max_deg', 6.0):g}",
        "MethodOmega": _mm(res.get("Omega"), 3),
        "MethodSubsteps": str(S),
        "MethodStep": f"{dt / S:g}",
        "MethodLambda": _mm(cfg.get("lam")),
        "MethodDmin": _mm(cfg.get("dmin")),
        "MethodDmax": _mm(cfg.get("dmax")),
        "MethodDelta": _mm(cfg.get("delta")),
        "MethodKlist": ", ".join(map(str, cfg.get("K_list", []))),
        "MethodHlist": ", ".join(map(str, cfg.get("H_list", []))),
        "MethodNNlayers": ("1" if any(m.get("family") == "nn" for m in res.get("models", {}).values())
                           else "0"),           # the joint networks have one hidden layer; 0: none in this run
        "MethodPowers": ",".join(f"{p:g}" for p in powers),
        "MethodNpartitions": str(len(powers)),
        "MethodNNstarts": str(cfg.get("nn_starts", 3)),
        **nn_training_values({}),                       # the joint model's networks: Levenberg-Marquardt
        "MethodMembership": "0",                         # the joint model: triangular memberships
        "MethodJacobian": JACOBIAN_TEXT["fd"],         # the joint model is fitted with central differences
        "MethodTol": f"{tol:g}",
        "MethodTolPercent": f"{100 * (tol - 1):.0f}",
        "MethodSeed": str(cfg.get("seed", 0)),
        "MethodSelK": str(sel.get("ts", {}).get("K", "--")),
        "MethodSelH": str(sel.get("nn", {}).get("H", "--")),
        # joint identification
        "SysNrecText": (f"{len(recs)} records from {len(sessions) or res.get('n_sessions', 1)} session(s), "
                        f"{n_split['id']} for identification, {n_split['val']} for validation and "
                        f"{n_split['test']} for testing; {len(recs) - n_win} swing records and {n_win} "
                        f"friction windows"),
        "SysNsessions": str(res.get("n_sessions", len(sessions) or 1)),
        "SysWindow": f"{prep.get('window_s', 20.0):g}",
        "SysMinWindow": f"{prep.get('min_window_s', 4.0):g}",
        "SysValEvery": str(prep.get("val_every", 3)),
        "SysBreakaway": "included" if prep.get("include_breakaway") else "left out (option \\texttt{--include-breakaway})",
        "SysThetaSignText": sign_text,
        "SysV": _mm(res.get("V"), 3),
        "SysRmax": _mm(cfg.get("r_max")),
        "SysHarmonics": str(cfg.get("harmonics", 1)),
        "SysRipplePeriod": _mm(cfg.get("ripple_period")),
        "SysVsMin": _mm(cfg.get("vs_min")),
        "SysVsMax": _mm(cfg.get("vs_max")),
        "SysVsZero": _mm(cfg.get("vs0")),
        "SysFrictionDelta": "0.002",
        "SysGmin": _mm(cfg.get("gmin")),
        "SysGmax": _mm(cfg.get("gmax")),
        "SysReplicaRms": _mm(rep.get("rms_V"), 2),
        "SysReplicaMax": _mm(rep.get("max_V"), 2),
        "SysReplicaN": str(rep.get("samples", "--")),
        "SysEvery": str(every),
        "SysEverySeconds": f"{every * dt:g}",
        "SysSigmaS": f"{1000 * cfg.get('sigma_s', 0.001):g}",
        "SysSigmaTh": _mm(cfg.get("sigma_theta")),
        "SysSigmaU": _mm(cfg.get("sigma_u")),
        "SysVminEq": _mm(cfg.get("v_min_eq")),
        "SysDelay": str(delay),
        "SysDelayMs": f"{1000 * dt * delay:g}" if delay is not None else "--",
        "SysMzero": _mm(s1.get("m0")),
        "SysKappaZero": _mm(s1.get("kappa0")),
        "SysCzeroPos": _mm(cv.get("coulomb_pos")),
        "SysCzeroNeg": _mm(cv.get("coulomb_neg")),
        "SysBzeroPos": _mm(cv.get("viscous_pos")),
        "SysBzeroNeg": _mm(cv.get("viscous_neg")),
        "SysDconst": _mm(s1.get("d_const")),
        "SysStageOneSeconds": f"{s1.get('seconds', 0.0):.0f}",
        "SysIterEq": str(cfg.get("max_iter_eq")),
        "SysIter": str(cfg.get("max_iter")),
        "SysWallMinutes": f"{wall / 60:.1f}" if wall else "--",
        "SysLimitHits": (f"{len(hits)} fit(s) stopped at the iteration limit: " + ", ".join(_tt(n) for n in hits)
                         if hits else "no fit stopped at its iteration limit"),
        "SysExampleFigure": ("fig_joint_" + ex["name"].replace("@", "_") + ".pdf") if ex else "none.pdf",
        "SysExampleCaption": (f"Closed-loop simulation of the {'test' if ex and ex['split'] == 'test' else 'validation'} "
                              f"record {_tt(ex['name'])} from its measured initial state: angle, position and voltage "
                              "of the reference models and the selected sizes." if ex else "No test record."),
    }
    return v


def _jn(x) -> str:
    """Objective values: whole numbers from 100 on."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "--"
    return f"{x:.0f}" if math.isfinite(x) and abs(x) >= 100 else _num(x, 3)


def system_table_experiments(res: dict) -> str:
    groups: dict[str, dict] = {}
    for r in res.get("records", []):
        g = groups.setdefault(r.get("group") or r["name"], {"splits": set(), "kind": r.get("kind", ""), "n": 0,
                                                          "seconds": 0.0, "sessions": set(),
                                                          "title": r.get("title", ""), "window": "_w" in r["name"]})
        g["splits"].add(r["split"])
        g["n"] += 1
        g["seconds"] += r.get("n", 0) * r.get("dt", 0.01)
        g["sessions"].add(r.get("session"))
    order = {"id": 0, "val": 1, "test": 2}
    L = [r"\begin{longtable}{llllrrr}",
         r"\caption{Experiments of the joint identification: records (friction experiments: windows), total length "
         r"and sessions}\label{tab:sys_experiments}\\ \toprule",
         r"Experiment & Split & Kind & Description & Records & Length [s] & Sessions \\ \midrule\endhead\bottomrule\endfoot"]
    for name, g in sorted(groups.items(), key=lambda kv: (kv[1]["window"], min(order.get(s, 3) for s in kv[1]["splits"]), kv[0])):
        splits = "/".join(sorted(g["splits"], key=lambda s: order.get(s, 3)))
        kind = "friction (windows)" if g["window"] else (g["kind"] or "").replace("_", " ")
        L.append(f"{_tt(name)} & {splits} & {_esc(kind)} & {_esc(g['title'])} & {g['n']} & {g['seconds']:.0f} & "
                 f"{len(g['sessions'])} \\\\")
    L.append(r"\end{longtable}")
    return "\n".join(L)


def system_table_sessions(res: dict) -> str:
    sessions = res.get("sessions", {})
    if not sessions:
        return r"\emph{No session information in these results.}"
    offs = {}
    for n in [v["model"] for v in res.get("selection", {}).values()]:
        offs[n] = res["models"].get(n, {}).get("params", {}).get("theta_offsets_deg", [])
    L = [r"\begin{table}[!htbp]\centering\caption{Sessions: angle-sign check ($k\,l\approx-1$ expected), applied sign "
         r"and the fitted angle offsets of the selected models}\label{tab:sys_sessions}",
         r"\begin{tabular}{lrrrr" + "r" * len(offs) + r"}\toprule Session & Recordings & Records & $k\,l$ & Sign"
         + "".join(f" & $o_q$ {_tt(n)} [deg]" for n in offs) + r" \\ \midrule"]
    for name, s in sorted(sessions.items(), key=lambda kv: kv[1].get("index", 0)):
        kl = s.get("theta_check", {}).get("k_l")
        idx = s.get("index", 0)
        row = (f"{_tt(name)} & {s.get('runs', '--')} & {s.get('records', '--')} & "
               f"{'--' if kl is None else f'{kl:+.2f}'} & {'negated' if s.get('theta_sign_applied', 1) < 0 else 'kept'}")
        row += "".join(f" & {o[idx]:+.3f}" if idx < len(o) else " & --" for o in offs.values())
        L.append(row + r" \\")
    L.append(r"\bottomrule\end{tabular}\end{table}")
    return "\n".join(L)


def system_table_stage1(res: dict) -> str:
    s1 = res.get("stage1", {})
    scan = s1.get("delay_scan_rms_V", {})
    fr = s1.get("friction", {})
    labels = {"cv": "Coulomb + viscous", "stribeck": "Stribeck"}
    L = [r"\begin{table}[!htbp]\centering\caption{Stage 1 (equation error): actuator delay scan of the "
         r"least-squares cart equation and the cart-equation residual of every friction law}\label{tab:sys_stage1}",
         r"\begin{tabular}{lr}\toprule"]
    if scan:
        L.append(r"Delay $D$ [samples] & RMS residual [V] \\ \midrule")
        for D in sorted(scan, key=int):
            L.append(f"{D}{' (chosen)' if int(D) == s1.get('delay') else ''} & {scan[D]:.4f} \\\\")
        L.append(r"\midrule")
    L.append(r"Friction law & RMS residual [V] \\ \midrule")
    for k, f in fr.items():
        lab = labels.get(k) or (f"PI--TS, $K={k[2:]}$" if k.startswith("ts") else f"Neural net, $H={k[2:]}$")
        L.append(f"{lab} & {f.get('rms_V', float('nan')):.4f} \\\\")
    L.append(r"\bottomrule\end{tabular}\end{table}")
    return "\n".join(L)


def system_table_selection(res: dict) -> str:
    tol = res["config"].get("selection_tolerance", 1.01)
    L = []
    for fam, sym, lab in (("ts", "K", "PI--TS"), ("nn", "H", "Neural net")):
        s = res.get("selection", {}).get(fam)
        if not s:
            continue
        L += [r"\begin{center}\begin{tabular}{lcc}\toprule " + f"{lab}: ${sym}$" + r" & Validation $J_e$ & \\ \midrule"]
        best = min(s["validation_J"], key=lambda k: s["validation_J"][k])
        for k in sorted(s["validation_J"], key=int):
            mark = "selected" if int(k) == s[sym] else ("minimum" if k == best else "")
            L.append(f"{k} & {_jn(s['validation_J'][k])} & {mark} \\\\")
        L += [r"\midrule \multicolumn{3}{l}{threshold " + f"{tol:g} $\\times$ {_jn(s.get('minimum'))} = "
              f"{_jn(tol * s.get('minimum', float('nan')))}" + r"} \\ \bottomrule\end{tabular}\end{center}"]
    return "\n".join(L) or r"\emph{No selection in these results.}"


def system_table_models(res: dict) -> str:
    L = [r"\begin{table}[!htbp]\centering\small\caption{Joint models: parameters $n$, criterion~\eqref{eq:Jsys} at the "
         r"start and the end of stage 2 (iterations; $^\ast$ = stopped at the limit), mean $J_e$ per split and "
         r"mean test RMS errors}\label{tab:sys_models}",
         r"\begin{tabular}{lrrrrrrrrr}\toprule Model & $n$ & $J$ start & $J$ end & It. & $J_e$ id & $J_e$ val & "
         r"$J_e$ test & $\theta$ [deg] & $s$ [mm] / $u$ [V] \\ \midrule"]
    for n, m in res.get("models", {}).items():
        mt, fit = m.get("metrics", {}), m.get("fit", {})

        def g(split, key):
            return mt.get(split, {}).get(key)
        it = str(fit.get("iterations", "--")) + (r"$^\ast$" if m.get("hit_limit") else "")
        su = f"{_num(g('test', 'rmse_s_mm'), 3)} / {_num(g('test', 'rmse_u_V'), 3)}"
        L.append(f"{_tt(n)} & {m.get('n_params', '--')} & {_jn(fit.get('J_start'))} & {_jn(fit.get('objective'))} & "
                 f"{it} & {_jn(g('id', 'J'))} & {_jn(g('val', 'J'))} & {_jn(g('test', 'J'))} & "
                 f"{_num(g('test', 'rmse_theta_deg'), 3)} & {su} \\\\")
    L.append(r"\bottomrule\end{tabular}\end{table}")
    return "\n".join(L)


def system_table_params(res: dict) -> str:
    """Physical parameters and the identified laws at a few speeds (levels g without the ripple)."""
    from .joint import rebuild_model
    V, Om = float(res.get("V", 1.0)), float(res.get("Omega", 3.0))
    L = [r"\begin{table}[!htbp]\centering\small\caption{Identified parameters: equivalent mass $m$ [V\,s$^2$/m], "
         r"reaction $\kappa$ [V\,s$^2$], smoothing speed $v_s$ [m/s], ripple amplitude $\sqrt{a_1^2+b_1^2}$ [V], friction "
         r"levels $g_\pm$ [V] at $|v|=0$ and $V/2$, damping coefficient $\rho_d$ [1/s] at $\Omega/4$ and $\Omega/2$}"
         r"\label{tab:sys_params}",
         r"\begin{tabular}{lrrrrrrrrrr}\toprule Model & $m$ & $\kappa$ & $v_s$ & ripple & $g_+(0)$ & $g_-(0)$ & "
         r"$g_+(V/2)$ & $g_-(V/2)$ & $\rho_d(\Omega/4)$ & $\rho_d(\Omega/2)$ \\ \midrule"]
    for n, m in res.get("models", {}).items():
        pr = m.get("params", {})
        amp = math.hypot((pr.get("ripple_a") or [0.0])[0], (pr.get("ripple_b") or [0.0])[0]) if pr.get("ripple_a") else 0.0
        laws = ["--"] * 6
        try:
            model, p = rebuild_model(n, res)
            parts = model.parts(p)
            z = np.array([0.0, V / 2])
            gp = model.friction.curve(parts["Pf"][0], z, True)
            gn = model.friction.curve(parts["Pf"][0], z, False)
            rho = model.damping.rho(parts["Pd"][0], np.array([Om / 4, Om / 2]))[0]
            laws = [_num(x, 3) for x in (gp[0], gn[0], gp[1], gn[1], rho[0], rho[1])]
        except Exception:   # noqa: BLE001 - the table must not fail the run
            pass
        L.append(f"{_tt(n)} & {_num(pr.get('m_eq'), 3)} & {_num(pr.get('kappa'), 3)} & {_num(pr.get('v_s'), 4) if (pr.get('v_s') or 0) >= 0.01 else f"{pr.get('v_s', 0):.4f}"} & "
                 f"{_num(amp, 3)} & " + " & ".join(laws) + r" \\")
    L.append(r"\bottomrule\end{tabular}\end{table}")
    return "\n".join(L)


def write_system_values(res: dict, out: Path, *, prep: dict | None = None, simulated: bool = False,
                        log=print) -> Path:
    """Write the macros and tables read by ``docs/system_identification.tex``; returns the values file."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    vals = system_values(res, prep=prep, simulated=simulated)
    lines = ["% Generated by analyze.py joint from joint_results.json -- do not edit (rewritten on every run).",
             "% Read by docs/system_identification.tex and docs/shared/*.tex."]
    lines += [f"\\providecommand{{\\{k}}}{{}}\\renewcommand{{\\{k}}}{{{v}}}" for k, v in vals.items()]
    (out / SYSTEM_VALUES_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")
    tables = {"system_tab_experiments.tex": system_table_experiments(res),
              "system_tab_sessions.tex": system_table_sessions(res),
              "system_tab_stage1.tex": system_table_stage1(res),
              "system_tab_selection.tex": system_table_selection(res),
              "system_tab_models.tex": system_table_models(res),
              "system_tab_params.tex": system_table_params(res),
              "method_tab_length.tex": table_length(res)}
    for name, text in tables.items():
        (out / name).write_text(text + "\n", encoding="utf-8")
    log(f"System values for docs/system_identification.tex: {out / SYSTEM_VALUES_FILE}")
    return out / SYSTEM_VALUES_FILE


__all__ = ["SYSTEM_VALUES_FILE", "VALUES_FILE", "method_values", "system_values", "write_method_values",
           "write_system_values"]
