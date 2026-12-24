"""Standalone LaTeX report: identification and evaluation of every model, plus plots of every experiment.

``write_model_report`` writes ``<out>/model_report.tex`` and its figures in ``<out>/figures``:

1. data and configuration (all records, identification settings);
2. overview of all models (fit and RMSE per split) with the comparison figures;
3. one section per model: structure, identified parameters, the fit (objective, iterations, starts,
   convergence), the damping law, the evaluation per split and per record, and its predictions on the
   test records;
4. friction experiments (results and the analysis figures, when present);
5. appendix: one figure per recorded experiment. Swing experiments show the raw recording (angle,
   trolley position, command voltage) with the release and the analysed window marked, the measured
   input acceleration, and the measured angle against the main models with their errors; friction
   experiments show position, velocity and voltage.

All numbers are read from ``results.json`` / the predictions, so the report can be rebuilt with
``analyze.py lab --reuse``. ``compile_report`` runs latexmk when it is installed.
"""
from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path
import shutil
import subprocess
from typing import Any, Sequence

import numpy as np

from . import plots as P
from .dataset import release_angle
from .model import DEG, OracleLaw, Record
from .report import comparison_order, model_label, table_friction

plt = P.plt


# ----------------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------------
def _tt(s: str) -> str:
    return r"\texttt{" + str(s).replace("\\", "/").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&") + "}"


def _num(x, d=4) -> str:
    if x is None:
        return "--"
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not math.isfinite(x):
        return "--"
    if x != 0 and (abs(x) < 10 ** -(d - 1) or abs(x) >= 1e6):
        m, e = f"{x:.{max(d - 1, 1)}e}".split("e")
        return f"${m}\\times10^{{{int(e)}}}$"
    return f"{x:.{d}f}"


def _summ(s: dict | None, d=3) -> str:
    if not s:
        return "--"
    return f"{s['mean']:.{d}f}" + (f" $\\pm$ {s['std']:.{d}f}" if s.get("n", 1) > 1 else "")


def _key(name: str) -> str:
    return name.replace("_", "-")


def _save_pdf(fig, out: Path, name: str) -> str:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)
    return f"figures/{name}.pdf"


def _family(name: str) -> str:
    from .identify import split_lfit
    name = split_lfit(name)[0]
    for prefix in ("tsnf_learned", "tsnf_fixed", "nn_H"):
        if name.startswith(prefix):
            return prefix
    return name


def _max_iter(name: str, cfg: dict) -> int | None:
    fam = _family(name)
    if fam in ("local_fitted", "nonlinear_const"):
        return cfg.get("max_iter_baseline")
    if fam == "tsnf_fixed":
        return cfg.get("max_iter_fixed")
    if fam in ("parametric", "tsnf_learned", "nn_H"):
        return cfg.get("max_iter_joint")
    return None


def _law(res: dict, name: str):
    """(law, P) of a model, or (None, None) for models without a usable law description."""
    from .identify import law_from_result
    from .model import ConstantLaw
    m = res["models"][name]
    if name == "oracle_exact":
        return OracleLaw(), np.zeros((1, 0))
    law = law_from_result(m, res["config"])
    if law is None and m.get("p") and len(m["p"]) == 1:
        law = ConstantLaw(res["config"]["dmin"], res["config"]["dmax"])
    if law is None:
        return None, None
    return law, np.atleast_2d(m["p"])


def _key_models(res: dict) -> list[str]:
    sel = res.get("selection", {}).get("K")
    nn = P.selected_nn(res)
    names = ["oracle_exact", "nonlinear_const", "parametric", nn, f"tsnf_learned_K{sel}" if sel else None]
    return [n for n in names if n and n in res["models"]]


def _peak_id_omega(records: Sequence[Record]) -> float | None:
    vals = []
    for r in records:
        if r.split == "id" and r.n > 2:
            vals.append(float(np.max(np.abs(np.gradient(r.y, r.dt)))))
    return max(vals) if vals else None


# ----------------------------------------------------------------------------------------------
# Model descriptions
# ----------------------------------------------------------------------------------------------
_NONLIN = (r"\begin{equation*}\ddot\theta=-\frac{g}{l}\sin\theta-d(\omega)-\frac{a}{l}\cos\theta,\qquad "
           r"d(\omega)=\rho_d(|\omega|)\,\omega,\end{equation*}")
_LIN = r"\begin{equation*}\ddot\theta=-\frac{g}{l}\theta-d_0\,\omega-\frac{a}{l},\end{equation*}"


def describe_model(name: str, res: dict) -> str:
    from .identify import split_lfit
    base, lfit = split_lfit(name)
    if lfit:
        info = (res["models"].get(name) or {}).get("l_finetune") or {}
        txt = describe_model(base, res)
        if info:
            txt += (f" Length fine-tune: the pendulum length was fitted together with the damping law, starting from "
                    f"this model and the calibrated $l={_num(info['l0'])}$~m (bounded to a factor "
                    f"${_num(1 + info['span'], 3)}$): $l={_num(info['l'])}$~m "
                    f"(${info['change_pct']:+.2f}$\\,\\%).")
        info = (res["models"].get(name) or {}).get("inertia") or {}
        if info:
            leq = ", ".join(f"$l_{{eq}}={_num(e['l_eq'])}$~m at $L={_num(e['L'])}$~m, $m={_num(e['m'])}$~kg"
                            for e in info.get("l_eq", []))
            txt += (" Inertia function: the swing equation is divided by $J=k\\,mL^2+n$, with the cable length $L$ "
                    "and the load mass $m$ of every record as measured; $k$" + (" and $n$" if info["fit_n"] else "")
                    + " were fitted together with the damping law, starting from this model"
                    + ("" if info["fit_n"] else " (one length and mass only: $n=0$)")
                    + f": $k={_num(info['k'])}$, $n={_num(info['n'])}$~kg\\,m$^2$" + (f" ({leq})." if leq else "."))
        return txt
    fam = _family(name)
    cfg = res["config"]
    Om = res.get("Omega")
    if fam == "oracle_exact":
        return ("Reference model of the synthetic benchmark: the nonlinear pendulum with the true (hidden) damping law"
                + _NONLIN + "No parameters are fitted.")
    if fam == "oracle_local":
        return "Small-angle (linear) pendulum with the true small-amplitude damping $d_0$ of the benchmark:" + _LIN
    if fam == "local_logdec":
        return ("Small-angle (linear) pendulum" + _LIN + "with $d_0$ from the logarithmic decrement of the "
                f"small-amplitude identification free decays ($|\\theta_0|\\le{cfg.get('logdec_max_deg', 6):g}^\\circ$); "
                "no output-error fit.")
    if fam == "local_fitted":
        return "Small-angle (linear) pendulum" + _LIN + "with one constant $d_0$ fitted by output error on all identification records."
    if fam == "nonlinear_const":
        return "Nonlinear pendulum" + _NONLIN + "with a constant damping coefficient $\\rho_d=d$ (one parameter)."
    if fam == "parametric":
        return ("Nonlinear pendulum with a conventional physical friction law (viscous, quadratic and smoothed Coulomb),"
                r"\begin{equation*}d(\omega)=\beta_v\,\omega+\beta_q\,|\omega|\,\omega+\beta_c\tanh(\omega/\varepsilon),"
                r"\end{equation*}"
                "with $\\beta_v,\\beta_q,\\beta_c\\ge0$ (log-parametrised) and $\\varepsilon\\in[0.005,1]$ rad/s (four parameters).")
    if fam in ("tsnf_fixed", "tsnf_learned"):
        K = int(name.split("K")[-1])
        knots = ("knots $\\xi_j$ fixed on a uniform grid over $[0,\\Omega]$, only the $K$ damping values $\\eta_j$ fitted"
                 if fam == "tsnf_fixed" else
                 "interior knots $\\xi_2,\\dots,\\xi_{K-1}$ learned jointly with the damping values $\\eta_j$ "
                 "(best of the three initial partitions)")
        return ("PI--TS model: nonlinear pendulum" + _NONLIN + "with the damping coefficient a Takagi--Sugeno interpolation "
                "of triangular memberships in $|\\omega|$,"
                r"\begin{equation*}\rho_d(|\omega|)=\sum_{j=1}^{K}\mu_j(|\omega|)\,\eta_j,\qquad "
                r"d_{\min}\le\eta_j\le d_{\max},\end{equation*}"
                f"with $K={K}$, $\\Omega={_num(Om, 3)}$ rad/s and {knots}; $\\rho_d$ is constant beyond $\\Omega$.")
    if fam == "nn_H":
        H = int(name.split("H")[-1])
        if int((res["models"].get(name, {}).get("law") or {}).get("layers", 1)) == 2:
            return ("Neural-network damping law in the place of the TS interpolation: nonlinear pendulum" + _NONLIN +
                    "with a tanh network of two hidden layers in the normalised speed "
                    "$u=\\min(|\\omega|,\\Omega)/\\Omega$,"
                    r"\begin{equation*}h_1=\tanh(w_1u+b_1),\quad h_2=\tanh(W_2h_1+b_2),\quad"
                    r"\rho_d=d_{\min}+(d_{\max}-d_{\min})\,\sigma\big(b_3+w_3^{\top}h_2\big),\end{equation*}"
                    f"$H={H}$ units per layer ({H * H + 4 * H + 1} parameters), weight decay on $w_1,W_2,w_3$; "
                    f"best of {cfg.get('nn_starts', 3)} random starts.")
        return ("Neural-network damping law in the place of the TS interpolation: nonlinear pendulum" + _NONLIN +
                "with a one-hidden-layer tanh network in the normalised speed $u=\\min(|\\omega|,\\Omega)/\\Omega$,"
                r"\begin{equation*}\rho_d=d_{\min}+(d_{\max}-d_{\min})\,\sigma\Big(b_2+\sum_{j=1}^{H}w_{2j}"
                r"\tanh(w_{1j}u+b_{1j})\Big),\end{equation*}"
                f"$H={H}$ hidden units ({3 * H + 1} parameters), weight decay on $w_1,w_2$; best of "
                f"{cfg.get('nn_starts', 3)} random starts.")
    return ""


def table_parameters(name: str, m: dict) -> str:
    law = m.get("law", {}) or {}
    if not law:
        return "No identified parameters."
    rows = []
    if "xi" in law:
        rows.append(r"\begin{tabular}{rcc}\toprule $j$ & $\xi_j$ [rad/s] & $\eta_j$ [1/s] \\ \midrule")
        for j, (x, e) in enumerate(zip(law["xi"], law["eta"]), 1):
            rows.append(f"{j} & {_num(x)} & {_num(e)} \\\\")
        rows.append(r"\bottomrule\end{tabular}")
        return "\n".join(rows)
    if "w1" in law and law.get("layers", 1) == 2:
        H = len(law["w1"])
        rows.append(r"\begin{tabular}{r" + "c" * (H + 4) + r"}\toprule $j$ & $w_{1j}$ & $b_{1j}$ & "
                    + " & ".join(f"$W_{{2,j{k + 1}}}$" for k in range(H)) + r" & $b_{2j}$ & $w_{3j}$ \\ \midrule")
        for j in range(H):
            rows.append(f"{j + 1} & {_num(law['w1'][j])} & {_num(law['b1'][j])} & "
                        + " & ".join(_num(x) for x in law["W2"][j])
                        + f" & {_num(law['b2'][j])} & {_num(law['w3'][j])} \\\\")
        rows.append(r"\midrule \multicolumn{" + str(H + 5) + r"}{l}{$b_3=" + _num(law["b3"]).strip("$")
                    + r"$, $\Omega=" + _num(law["Omega"], 3) + r"$ rad/s; row $j$ of $W_2$: the inputs of unit $j$ "
                    r"of layer 2} \\ \bottomrule\end{tabular}")
        return "\n".join(rows)
    if "w1" in law:
        rows.append(r"\begin{tabular}{rccc}\toprule $j$ & $w_{1j}$ & $b_{1j}$ & $w_{2j}$ \\ \midrule")
        for j, (a, b, c) in enumerate(zip(law["w1"], law["b1"], law["w2"]), 1):
            rows.append(f"{j} & {_num(a)} & {_num(b)} & {_num(c)} \\\\")
        rows.append(r"\midrule \multicolumn{4}{l}{$b_2=" + _num(law["b2"]).strip("$") + r"$, $\Omega="
                    + _num(law["Omega"], 3) + r"$ rad/s} \\ \bottomrule\end{tabular}")
        return "\n".join(rows)
    sym = {"beta_v": r"$\beta_v$ [1/s]", "beta_q": r"$\beta_q$ [1]", "beta_c": r"$\beta_c$ [rad/s$^2$]",
           "epsilon": r"$\varepsilon$ [rad/s]", "d": r"$d$ [1/s]", "d0": r"$d_0$ [1/s]"}
    rows.append(r"\begin{tabular}{lc}\toprule Parameter & Value \\ \midrule")
    for k, v in law.items():
        if isinstance(v, (list, dict)):
            continue
        rows.append(f"{sym.get(k, _tt(k))} & {_num(v)} \\\\")
    rows.append(r"\bottomrule\end{tabular}")
    return "\n".join(rows)


def table_fit(name: str, m: dict, cfg: dict) -> str:
    fit = m.get("fit")
    if not fit:
        return "Not fitted by output error."
    lim = _max_iter(name, cfg)
    it = fit.get("iterations")
    hit = lim is not None and it is not None and it >= lim
    rows = [r"\begin{tabular}{lc}\toprule Quantity & Value \\ \midrule",
            f"Objective $J$ (weighted SSE) & {_num(fit.get('objective'), 5)} \\\\",
            f"Iterations & {it}" + (f" / {lim}" if lim else "") + (" (limit reached)" if hit else "") + r" \\",
            f"Model evaluations & {fit.get('evaluations', '--')} \\\\",
            f"Wall time [s] & {_num(fit.get('seconds'), 1)} \\\\",
            f"Fitted parameters & {m.get('n_params', '--')} \\\\",
            r"\bottomrule\end{tabular}"]
    starts = fit.get("starts") or []
    if len(starts) > 1:
        best = min(s["objective"] for s in starts)
        rows += [r"\quad", r"\begin{tabular}{lcc}\toprule Start & $J$ & Iterations \\ \midrule"]
        for s in starts:
            star = r"$^\star$" if s["objective"] == best else ""
            rows.append(f"{_tt(s['label'])}{star} & {_num(s['objective'], 5)} & {s['iterations']} \\\\")
        rows.append(r"\bottomrule\end{tabular}")
    return "\n".join(rows)


def table_splits(m: dict) -> str:
    rows = [r"\begin{tabular}{lcccccc}\toprule Split & $n$ & Mean & Std & Min & Max & 95\,\% CI of mean \\ \midrule"]
    for key, lab in (("id", "Identification"), ("val", "Validation"), ("test", "Test"),
                     ("id_true", "Identification (noise-free)"), ("val_true", "Validation (noise-free)"),
                     ("test_true", "Test (noise-free)"), ("id_win", "Identification, windows"),
                     ("val_win", "Validation, windows"), ("test_win", "Test, windows"),
                     ("test_win_true", "Test, windows (noise-free)")):
        s = m.get("split", {}).get(key)
        if not s:
            continue
        ci = (f"{s['ci95_low']:.3f}--{s['ci95_high']:.3f}" if s.get("ci95_low") is not None
              and math.isfinite(s.get("ci95_low", float("nan"))) else "--")
        rows.append(f"{lab} & {s.get('n', '--')} & {s['mean']:.3f} & {s.get('std', 0):.3f} & {s.get('min', s['mean']):.3f} & "
                    f"{s.get('max', s['mean']):.3f} & {ci} \\\\")
    rows.append(r"\bottomrule\end{tabular}")
    return "\n".join(rows)


def table_per_record(m: dict) -> str:
    per = m.get("per_record", [])
    true = any("rmse_true_deg" in x for x in per)
    head = "Record & Split & RMSE [deg]" + (" & RMSE vs.\\ noise-free [deg]" if true else "")
    cols = "llc" + ("c" if true else "")
    rows = [r"\begin{longtable}{" + cols + r"}\toprule " + head + r" \\ \midrule\endhead\bottomrule\endfoot"]
    for x in per:
        rows.append(f"{_tt(x['name'])} & {x['split']} & {x['rmse_meas_deg']:.3f}"
                    + (f" & {x.get('rmse_true_deg', float('nan')):.4f}" if true else "") + r" \\")
    rows.append(r"\end{longtable}")
    return "\n".join(rows)


# ----------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------
def fig_model_fit(res: dict, name: str, out: Path, id_peak: float | None) -> str | None:
    """Damping coefficient rho_d(|omega|) and friction torque d(omega) of one model, plus the fit history."""
    law, Pm = _law(res, name)
    m = res["models"][name]
    hist = (m.get("fit") or {}).get("history") or []
    if law is None and not hist:
        return None
    P._style()
    st = P.style_for(name, res.get("selection", {}).get("K"))
    Om = float(res.get("Omega") or 2.0)
    z = np.linspace(1e-4, 1.15 * Om, 500)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.1))
    if law is not None:
        rho = law.rho(Pm, z)[0] if (law.n_params or isinstance(law, OracleLaw)) else np.full_like(z, np.nan)
        if res["config"].get("synthetic"):
            ref = OracleLaw().rho_exact(z)
            axes[0].plot(z, ref, color=P.INK, ls=(0, (4, 2)), lw=0.9, label="Hidden reference")
            axes[1].plot(z, ref * z, color=P.INK, ls=(0, (4, 2)), lw=0.9)
        axes[0].plot(z, rho, color=st["color"], lw=1.5, label=st["label"])
        axes[1].plot(z, rho * z, color=st["color"], lw=1.5)
        lawd = m.get("law", {})
        if "xi" in lawd:
            axes[0].plot(lawd["xi"], lawd["eta"], "o", ms=4, color=st["color"], mec="white", mew=0.6, label="Knots")
        for ax in axes[:2]:
            ax.axvline(Om, color=P.MUTED, lw=0.7, ls="--")
            if id_peak:
                ax.axvline(id_peak, color=P.MUTED, lw=0.7, ls=":")
            ax.set_xlabel(r"$|\omega|$ (rad/s)")
        axes[0].set_ylabel(r"$\rho_d$ (1/s)")
        axes[0].set_ylim(bottom=0)
        axes[1].set_ylabel(r"$d(|\omega|)$ (rad/s$^2$)")
        axes[1].set_ylim(bottom=0)
        axes[0].legend(fontsize=6, loc="best")
    else:
        for ax in axes[:2]:
            ax.axis("off")
    if hist:
        axes[2].semilogy(np.arange(len(hist)), hist, color=st["color"], lw=1.2)
        axes[2].set_xlabel("Iteration")
        axes[2].set_ylabel("Objective $J$")
    else:
        axes[2].axis("off")
    fig.tight_layout()
    return _save_pdf(fig, out, f"model_{name}_law")


def fig_model_predictions(res: dict, name: str, records: Sequence[Record], preds: dict, out: Path,
                          split: str = "test") -> str | None:
    idx = [i for i, r in enumerate(records) if r.split == split]
    if not idx or name not in preds:
        return None
    P._style()
    st = P.style_for(name, res.get("selection", {}).get("K"))
    per = {x["name"]: x for x in res["models"][name]["per_record"]}
    cols = 2 if len(idx) > 1 else 1
    rows = math.ceil(len(idx) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(7.0, 1.45 * rows + 0.3), squeeze=False)
    for ax, i in zip(axes.ravel(), idx):
        r = records[i]
        ax.plot(r.t, r.y * DEG, color=P.MEASURED, lw=1.4, label="Measured")
        ax.plot(r.t, preds[name][i] * DEG, color=st["color"], lw=0.9, label=st["label"])
        ax.plot(r.t, (r.y - preds[name][i]) * DEG, color=P.INK, lw=0.5, alpha=0.6, label="Error")
        ax.set_title(f"{r.name}   RMSE {per.get(r.name, {}).get('rmse_meas_deg', float('nan')):.3f}°", loc="left")
        ax.set_ylabel("deg")
    for ax in axes.ravel()[len(idx):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("Time after release (s)")
    h, lab = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.25 / (1.45 * rows + 0.3)))
    return _save_pdf(fig, out, f"model_{name}_{split}")


def fig_experiment(res: dict, rec_i: int, records: Sequence[Record], preds: dict, out: Path,
                   run: dict | None) -> tuple[str, dict]:
    """One swing experiment: raw recording (if available), input acceleration, angle vs. models, errors."""
    P._style()
    r = records[rec_i]
    models = [m for m in _key_models(res) if m in preds]
    sel = res.get("selection", {}).get("K")
    per = {m: {x["name"]: x for x in res["models"][m]["per_record"]} for m in models}
    t_rel = r.meta.get("release_t")
    if run is not None:
        fig, axes = plt.subplots(3, 2, figsize=(7.0, 5.6))
        d = run["data"]
        t = np.asarray(d["t"], float)
        t0 = t[0]
        tt = t - t0
        win = None
        if t_rel is not None:
            win = (t_rel - t0, t_rel - t0 + (r.n - 1) * r.dt)
        a0, a1, a2 = axes[:, 0]
        a0.plot(tt, np.asarray(d["theta"], float) * DEG, color=P.MEASURED, lw=0.8)
        a0.set_ylabel("Angle (deg)")
        a0.set_title("Raw recording", loc="left")
        a1.plot(tt, np.asarray(d["s"], float), color=P.BLUE, lw=0.9, label="measured $s$")
        if "s_ref" in d:
            a1.plot(tt, np.asarray(d["s_ref"], float), color=P.ORANGE, lw=0.8, ls=(0, (3, 1.5)), label="reference")
        a1.set_ylabel("Trolley position (m)")
        a1.legend(fontsize=6, loc="best")
        a1.ticklabel_format(axis="y", useOffset=False, style="plain")
        if "volts" in d:
            a2.plot(tt, np.asarray(d["volts"], float), color=P.VIOLET, lw=0.6)
        a2.set_ylabel("Command (V)")
        a2.set_xlabel("Time (s)")
        for ax in (a0, a1, a2):
            if win:
                ax.axvspan(*win, color=P.BLUE, alpha=0.06, lw=0)
                ax.axvline(win[0], color=P.RED, lw=0.8, ls="--")
        b0, b1, b2 = axes[:, 1]
    else:
        fig, axes = plt.subplots(3, 1, figsize=(7.0, 4.6))
        b0, b1, b2 = axes
    tr = r.t
    b0.plot(tr, r.y * DEG, color=P.MEASURED, lw=1.5, label="Measured")
    if r.y_true is not None:
        b0.plot(tr, r.y_true * DEG, color=P.INK, lw=0.6, ls=":", label="Noise-free")
    rmse = {}
    for m in models:
        st = P.style_for(m, sel)
        b0.plot(tr, preds[m][rec_i] * DEG, color=st["color"], ls=st["ls"], lw=0.9, label=st["label"])
        b1.plot(tr, (r.y - preds[m][rec_i]) * DEG, color=st["color"], ls=st["ls"], lw=0.7)
        rmse[m] = per[m].get(r.name, {}).get("rmse_meas_deg", float("nan"))
    b0.set_ylabel("Angle (deg)")
    b0.set_title("After release: measured vs. models", loc="left")
    b1.set_ylabel("Measured $-$ model (deg)")
    b2.plot(tr, r.a, color=P.BLUE, lw=0.8, label="measured $a$ (model input)")
    if r.a_ref is not None:
        b2.plot(tr, r.a_ref, color=P.ORANGE, lw=0.7, ls=(0, (3, 1.5)), label="reference")
    b2.set_ylabel("Trolley acc. (m/s$^2$)")
    b2.set_xlabel("Time after release (s)")
    lim = max(0.05, 1.1 * float(np.max(np.abs(r.a))))
    b2.set_ylim(-lim, lim)
    b2.legend(fontsize=6, loc="lower right", ncol=2)
    # one legend for the models above the panels; the RMSE values go into the caption
    h, lab = b0.get_legend_handles_labels()
    fig.legend(h, lab, ncol=min(len(lab), 6), loc="upper center", bbox_to_anchor=(0.5, 1.0), fontsize=6.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save_pdf(fig, out, f"exp_{r.name}"), rmse


def fig_friction_run(run: dict, out: Path, name: str) -> str:
    P._style()
    d = run["data"]
    t = np.asarray(d["t"], float)
    t = t - t[0]
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 4.4), sharex=True)
    axes[0].plot(t, np.asarray(d["s"], float), color=P.BLUE, lw=0.8, label="measured $s$")
    if "s_ref" in d:
        axes[0].plot(t, np.asarray(d["s_ref"], float), color=P.ORANGE, lw=0.7, ls=(0, (3, 1.5)), label="reference")
    axes[0].set_ylabel("Position (m)")
    axes[0].legend(fontsize=6, loc="best")
    if "v_est" in d:
        axes[1].plot(t, np.asarray(d["v_est"], float), color=P.BLUE, lw=0.6, label="estimated $v$")
    if "v_ref" in d:
        axes[1].plot(t, np.asarray(d["v_ref"], float), color=P.ORANGE, lw=0.7, ls=(0, (3, 1.5)), label="reference")
    axes[1].set_ylabel("Velocity (m/s)")
    axes[1].legend(fontsize=6, loc="best")
    if "volts" in d:
        axes[2].plot(t, np.asarray(d["volts"], float), color=P.VIOLET, lw=0.5)
    axes[2].set_ylabel("Command (V)")
    axes[2].set_xlabel("Time (s)")
    fig.tight_layout()
    return _save_pdf(fig, out, f"exp_{name}")


# ----------------------------------------------------------------------------------------------
# Document
# ----------------------------------------------------------------------------------------------
def _figure(path: str, caption: str, label: str = "", width=r"\textwidth") -> str:
    return "\n".join([r"\begin{figure}[!htbp]", r"\centering", rf"\includegraphics[width={width}]{{{path}}}",
                      rf"\caption{{{caption}}}" + (rf"\label{{{label}}}" if label else ""), r"\end{figure}"])


def _run_name(run: dict) -> str:
    spec = run["meta"]["spec"]
    return f"{spec['id']}_r{int(run['meta'].get('rep', 1)):02d}"


def write_model_report(res: dict, records: Sequence[Record], preds: dict, out: Path, *,
                       runs: Sequence[Path] | None = None, friction: dict | None = None,
                       figures_dir: Path | None = None, simulated: bool = False,
                       title: str = "Identification and Evaluation of the Swing-Damping Models",
                       log=print) -> Path:
    from .dataset import load_run
    out = Path(out)
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    cfg = res["config"]
    sel = res.get("selection", {}).get("K")
    nn = P.selected_nn(res)
    id_peak = _peak_id_omega(records)
    order = [n for n in comparison_order(res) if n in res["models"]]
    order += [n for n in res["models"] if n not in order]

    loaded = []
    for f in runs or []:
        try:
            loaded.append(load_run(f))
        except Exception as error:   # noqa: BLE001 - a broken file must not stop the report
            log(f"  report: cannot read {Path(f).name}: {error}")
    by_name: dict[str, dict] = {}
    for run in loaded:
        if "spec" in run["meta"]:
            by_name[_run_name(run)] = run

    L: list[str] = [
        r"\documentclass[a4paper,10pt]{article}",
        r"\usepackage[margin=2cm]{geometry}",
        r"\usepackage{amsmath,amssymb,graphicx,booktabs,longtable,float,placeins}",
        r"\usepackage[hidelinks]{hyperref}",
        r"\setlength{\parindent}{0pt}\setlength{\parskip}{4pt}",
        r"\begin{document}",
        rf"\title{{{title}}}",
        r"\author{Generated by \texttt{analyze.py}}",
        rf"\date{{{datetime.now():%d %B %Y}}}",
        r"\maketitle",
        r"\tableofcontents",
        r"\clearpage",
    ]

    # 1. Data and configuration ----------------------------------------------------------------
    calib = res.get("calibration", {})
    src = "synthetic benchmark (Section V of the manuscript)" if cfg.get("synthetic") else (
        "simulated rig (rehearsal)" if simulated else "laboratory rig (PoKeys)")
    n_split = {s: sum(r.split == s for r in records) for s in ("id", "val", "test")}
    L += [r"\section{Data and identification settings}",
          f"Data source: {src}. {len(records)} swing records: {n_split['id']} identification, {n_split['val']} "
          f"validation, {n_split['test']} test." + (f" {len(loaded)} recordings read for the raw plots." if loaded else ""),
          r"\begin{table}[!htbp]\centering\caption{Identification settings}\begin{tabular}{lc}\toprule Setting & Value \\ \midrule",
          f"Equivalent pendulum length $l$ [m] & {_num(cfg.get('l'))} \\\\",
          f"Upper speed $\\Omega$ [rad/s] & {_num(res.get('Omega'), 3)} \\\\",
          f"Peak $|\\omega|$ in identification data [rad/s] & {_num(id_peak, 3)} \\\\",
          f"Noise scale $\\sigma$ [rad] / regularisation $\\lambda$ & {_num(cfg.get('sigma'))} / {_num(cfg.get('lam'))} \\\\",
          f"Damping bounds $d_{{\\min}}$, $d_{{\\max}}$ [1/s] & {_num(cfg.get('dmin'))}, {_num(cfg.get('dmax'))} \\\\",
          f"TS sizes $K$ / network sizes $H$ & {', '.join(map(str, cfg.get('K_list', [])))} / "
          f"{', '.join(map(str, cfg.get('nn_hidden', [])))} \\\\",
          f"Iteration limits (baseline / fixed / joint) & {cfg.get('max_iter_baseline')} / {cfg.get('max_iter_fixed')} / "
          f"{cfg.get('max_iter_joint')} \\\\",
          f"PI-TS rule consequents & {cfg.get('ts_consequent', 'constant')} \\\\",
          "PI-TS stopping rule & " + ("iteration limits" if cfg.get("ts_stop", "objective") == "iterations" else
                                      f"{cfg.get('ts_stop', 'objective')} $<$ {_num(cfg.get('ts_stop_tol', 1e-10))}, "
                                      f"{cfg.get('ts_stop_patience', 2)} times") + " \\\\",
          f"RK4 substeps per sample & {cfg.get('substeps')} \\\\",
          f"Selection tolerance (of validation minimum) & {cfg.get('selection_tolerance')} \\\\"]
    if calib.get("rail_length"):
        L.append(f"Rail length [m] & {_num(calib['rail_length'], 3)} \\\\")
    L += [r"\bottomrule\end{tabular}\end{table}"]
    rec_rows = {x["name"]: x for x in res.get("records", [])}
    L += [r"\begin{longtable}{lllrrrrl}",
          r"\caption{Swing records (angles in degrees, time after release)}\\ \toprule",
          r"Record & Split & Kind & $\theta_0$ & Duration [s] & Peak $|\theta|$ & Peak $|a|$ [m/s$^2$] & Release \\ \midrule\endhead",
          r"\bottomrule\endfoot"]
    for r in records:
        x = rec_rows.get(r.name, {})
        L.append(f"{_tt(r.name)} & {r.split} & {r.kind.replace('_', ' ')} & {release_angle(r) * DEG:.2f} & {r.n * r.dt:.1f} & "
                 f"{float(np.max(np.abs(r.y))) * DEG:.2f} & {float(np.max(np.abs(r.a))):.3f} & "
                 f"{x.get('meta', {}).get('release_source', r.meta.get('release_source', '--'))} \\\\")
    L += [r"\end{longtable}", r"\clearpage"]

    # 2. Overview ------------------------------------------------------------------------------
    L += [r"\section{Overview of all models}"]
    summ = []
    if sel:
        summ.append(f"The PI--TS selection rule picks $K={sel}$ (validation minimum at "
                    f"$K={res['selection'].get('argmin_K')}$).")
    if nn:
        summ.append(f"The same rule picks the network with $H={res['nn_selection']['H']}$ hidden units.")
    tests = {n: res["models"][n]["split"].get("test", {}).get("mean") for n in order}
    tests = {n: v for n, v in tests.items() if v is not None}
    if tests:
        best = min(tests, key=tests.get)
        summ.append(f"Lowest mean test RMSE: {model_label(best)} ({tests[best]:.3f}$^\\circ$).")
    L.append(" ".join(summ))
    L += [r"\begin{longtable}{lrrrrccc}",
          r"\caption{All models: fit and angle RMSE in degrees (mean $\pm$ std over records); $^\star$ selected}\\ \toprule",
          r"Model & Par. & $J$ & It. & Time [s] & Identification & Validation & Test \\ \midrule\endhead",
          r"\bottomrule\endfoot"]
    for n in order:
        m = res["models"][n]
        fit = m.get("fit") or {}
        star = r"$^\star$" if n in (f"tsnf_learned_K{sel}", nn) else ""
        lim = _max_iter(n, cfg)
        it = fit.get("iterations")
        it_s = "--" if it is None else (f"{it}" + ("!" if lim and it >= lim else ""))
        L.append(f"\\hyperref[sec:{_key(n)}]{{{model_label(n)}}}{star} & {m.get('n_params', 0)} & "
                 f"{_num(fit.get('objective'), 1) if fit else '--'} & {it_s} & {_num(fit.get('seconds'), 1) if fit else '--'} & "
                 f"{_summ(m['split'].get('id'))} & {_summ(m['split'].get('val'))} & {_summ(m['split'].get('test'))} \\\\")
    L += [r"\end{longtable}",
          r"{\small ``!'': the fit stopped at its iteration limit. $J$: weighted sum of squared output errors on the "
          r"identification records (plus the regularisation term).}"]
    comp = []
    comp.append(("fig_rmse_vs_K", "Validation and test RMSE of the PI--TS models against $K$."))
    comp.append(("fig_damping_laws", "Identified damping coefficients $\\rho_d(|\\omega|)$ of the main models."))
    comp.append(("fig_record_rmse_test", "Per-record test RMSE of every model (dots) and the mean (tick)."))
    comp.append(("fig_test_predictions", "Test predictions of the main models (one record per experiment)."))
    comp.append(("fig_val_predictions", "Validation predictions of the main models."))
    shared = figures_dir
    for fname, cap in comp:
        if shared and (shared / f"{fname}.pdf").is_file():
            shutil.copy(shared / f"{fname}.pdf", fig_dir / f"{fname}.pdf")
            L.append(_figure(f"figures/{fname}.pdf", cap, width=r"0.8\textwidth" if fname in
                             ("fig_rmse_vs_K", "fig_damping_laws", "fig_record_rmse_test") else r"\textwidth"))
    L.append(r"\clearpage")

    # 3. One section per model -------------------------------------------------------------------
    L.append(r"\section{Models}")
    for k, n in enumerate(order):
        m = res["models"][n]
        log(f"  report: model {k + 1}/{len(order)} {n}")
        star = " (selected)" if n in (f"tsnf_learned_K{sel}", nn) else ""
        L += [rf"\subsection{{{model_label(n)}{star}}}\label{{sec:{_key(n)}}}",
              r"\paragraph{Structure.} " + describe_model(n, res),
              r"\paragraph{Identification.}",
              r"\begin{center}" + table_fit(n, m, cfg) + r"\end{center}",
              r"\paragraph{Identified parameters.}",
              r"\begin{center}" + table_parameters(n, m) + r"\end{center}"]
        if "sensitivity" in m:
            L.append("Sensitivity indicators $\\mathcal{I}_j$ of the damping values: "
                     + ", ".join(f"{v:.3g}" for v in m["sensitivity"]) + ".")
        if "law_rmse" in m:
            L.append(f"RMSE of $\\rho_d$ against the hidden reference law: {m['law_rmse']:.4f} 1/s.")
        f1 = fig_model_fit(res, n, fig_dir, id_peak)
        if f1:
            L.append(_figure(f1, f"{model_label(n)}: damping coefficient $\\rho_d$ (left), friction term "
                                 f"$d=\\rho_d|\\omega|$ (middle; dashed: $\\Omega$, dotted: peak identification speed) "
                                 "and the objective during the fit (right)."))
        L += [r"\paragraph{Evaluation} (angle RMSE in degrees).",
              r"\begin{center}" + table_splits(m) + r"\end{center}"]
        f2 = fig_model_predictions(res, n, records, preds, fig_dir, "test")
        if f2:
            L.append(_figure(f2, f"{model_label(n)}: predictions on all test records (thin black: error)."))
        L += [r"{\small", table_per_record(m), r"}", r"\FloatBarrier\clearpage"]

    # 4. Friction --------------------------------------------------------------------------------
    if friction:
        L += [r"\section{Cart friction experiments}"]
        tab = table_friction(friction)
        if tab:
            L.append(tab.replace(r"\begin{table}[!t]", r"\begin{table}[!htbp]"))
        ff = friction.get("feedforward") or {}
        if ff:
            L.append("Suggested feed-forward settings: " + ", ".join(
                f"{_tt(k)} = {_num(v, 3)}" for k, v in ff.items() if isinstance(v, (int, float))) + ".")
        for fname, cap in (("fig_friction_velocity", "Friction force (equivalent volts) against velocity from the sweeps."),
                           ("fig_friction_profile", "Friction along the rail."),
                           ("fig_breakaway_map", "Breakaway voltage along the rail."),
                           ("fig_reversal_loops", "Reversal loops.")):
            if shared and (shared / f"{fname}.pdf").is_file():
                shutil.copy(shared / f"{fname}.pdf", fig_dir / f"{fname}.pdf")
                L.append(_figure(f"figures/{fname}.pdf", cap, width=r"0.8\textwidth"))
        L.append(r"\FloatBarrier\clearpage")

    # 5. Appendix: every experiment --------------------------------------------------------------
    L += [r"\appendix", r"\section{All experiments}"]
    keys = [m for m in _key_models(res) if m in preds]
    L.append("Swing experiments: left, the raw recording (red dashed line: release; shaded: analysed window); right, "
             "the measured angle against " + ", ".join(model_label(m) for m in keys) + ", their errors with the RMSE, "
             "and the measured trolley acceleration that drives every model."
             if loaded else
             "Measured angle against " + ", ".join(model_label(m) for m in keys) + ", their errors and the trolley "
             "acceleration that drives every model.")
    for s_name, s_lab in (("id", "Identification records"), ("val", "Validation records"), ("test", "Test records")):
        idx = [i for i, r in enumerate(records) if r.split == s_name]
        if not idx:
            continue
        L.append(rf"\subsection{{{s_lab}}}")
        for i in idx:
            r = records[i]
            log(f"  report: experiment {r.name}")
            path, rmse = fig_experiment(res, i, records, preds, fig_dir, by_name.get(r.name))
            title_txt = (r.meta.get("title") or "").replace("_", r"\_").replace("%", r"\%")
            rm = "; ".join(f"{model_label(m)} {v:.3f}$^\\circ$" for m, v in rmse.items())
            L.append(_figure(path, f"{_tt(r.name)} ({s_name}, {r.kind.replace('_', ' ')}"
                                   f"{', ' + title_txt if title_txt else ''}), $\\theta_0={release_angle(r) * DEG:.2f}^\\circ$. "
                                   f"Angle RMSE: {rm}."))
            L.append(r"\clearpage")
    used = {r.name for r in records}
    others = [(nm, run) for nm, run in sorted(by_name.items()) if nm not in used]
    if others:
        L.append(r"\subsection{Friction and other recordings}")
        for nm, run in others:
            spec = run["meta"]["spec"]
            log(f"  report: experiment {nm}")
            path = fig_friction_run(run, fig_dir, nm)
            kind = spec.get("excitation", {}).get("type", spec.get("split", ""))
            title_txt = (spec.get("title") or "").replace("_", r"\_").replace("%", r"\%")
            L.append(_figure(path, f"{_tt(nm)} ({str(kind).replace('_', ' ')}{', ' + title_txt if title_txt else ''}; "
                                   f"split {spec.get('split', '--')}): position, velocity and command voltage."))
            L.append(r"\clearpage")
    L.append(r"\end{document}")
    tex = out / "model_report.tex"
    tex.write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"Model report: {tex}")
    return tex


def compile_report(tex: Path, log=print) -> Path | None:
    latexmk = shutil.which("latexmk")
    if not latexmk:
        log("latexmk not found: skipping the report PDF")
        return None
    tex = Path(tex)
    pdf = tex.with_suffix(".pdf")
    before = pdf.stat().st_mtime if pdf.is_file() else -1.0
    subprocess.run([latexmk, "-pdf", "-interaction=nonstopmode", "-quiet", tex.name], cwd=tex.parent, check=False,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if pdf.is_file() and pdf.stat().st_mtime > before:
        subprocess.run([latexmk, "-c", tex.name], cwd=tex.parent, check=False, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
        log(f"PDF: {pdf}")
        return pdf
    log(f"PDF build failed; see {tex.with_suffix('.log')}")
    return None


__all__ = ["compile_report", "describe_model", "write_model_report"]
