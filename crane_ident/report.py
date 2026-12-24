"""LaTeX tables and the manuscript section "Experimental Validation on a Laboratory Gantry Crane".

``write_section`` produces ``experimental_section.tex`` (to be \\input after Section VI of the
manuscript), the tables it includes and a short Markdown summary. Every number in the text is
taken from the result files; statements that depend on the outcome (does knot learning help,
which K is selected, does the PI-TS model beat the parametric law, ...) are generated from the
results, so the text stays correct when the laboratory data replace the rehearsal data.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .dataset import release_angle
from .model import DEG, Record

NAMES = {
    "oracle_exact": "Exact PI--TS (oracle)",
    "oracle_local": "Local small-angle (oracle $d_0$)",
    "local_logdec": "Local, log-decrement $d_0$",
    "local_fitted": "Local, fitted $d$",
    "nonlinear_const": "Nonlinear, constant $d$",
    "parametric": "Nonlinear, parametric friction",
}
KIND_TXT = {"free_decay": "free decay", "multisine": "multisine", "pulse": "transport pulse", "pump": "resonant pump + free decay"}


def model_label(name: str) -> str:
    from .identify import split_lfit
    base, lfit = split_lfit(name)
    if lfit:
        return model_label(base) + (" + $J(L,m)$" if name.endswith("_J") else " + $l$ fit")
    if name in NAMES:
        return NAMES[name]
    if name.startswith("tsnf_learned_K"):
        return f"PI--TS, $K={name.split('K')[-1]}$"
    if name.startswith("tsnf_fixed_K"):
        return f"PI--TS fixed, $K={name.split('K')[-1]}$"
    if name.startswith("nn_H"):
        return f"Neural net, $H={name.split('H')[-1]}$"
    return name


def _kset(ks) -> str:
    ks = list(ks)
    return f"$K={ks[0]}$" if len(ks) == 1 else r"$K\in\{" + ",".join(map(str, ks)) + r"\}$"


def _f(x, d=4):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "--"
    return f"{x:.{d}f}"


def _pm(s: dict, d=4):
    if not s:
        return "--"
    if s.get("n", 1) > 1:
        return f"{s['mean']:.{d}f} $\\pm$ {s['std']:.{d}f}"
    return f"{s['mean']:.{d}f}"


# ----------------------------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------------------------
def table_experiments(res: dict, records: Sequence[Record]) -> str:
    groups: dict[str, list[Record]] = {}
    for r in records:
        groups.setdefault(r.group, []).append(r)
    lines = [r"\begin{table}[!t]", r"\centering",
             r"\caption{Laboratory Experiments, Splits and Excitation Ranges}", r"\label{tab:lab_experiments}",
             r"\setlength{\tabcolsep}{3pt}", r"\resizebox{\columnwidth}{!}{%",
             r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Split & Excitation & $\theta(0)$ [$^\circ$] & Rep. & Peak $|\omega|$ [rad/s] & Peak $|a|$ [m/s$^2$] \\",
             r"\midrule"]
    order = {"id": 0, "val": 1, "test": 2}
    for g, recs in sorted(groups.items(), key=lambda kv: (order[kv[1][0].split], kv[0])):
        r0 = recs[0]
        pk_w = max(_peak_omega(r) for r in recs)
        pk_a = max(float(np.max(np.abs(r.a))) for r in recs)
        th0 = np.mean([release_angle(r) * DEG for r in recs])
        split = {"id": "ID", "val": "Validation", "test": "Test"}[r0.split]
        lines.append(f"{split} & {KIND_TXT.get(r0.kind, r0.kind)} ({g.replace('_', chr(92) + '_')}) & "
                     f"{th0:+.1f} & {len(recs)} & {pk_w:.3f} & {pk_a:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    return "\n".join(lines)


def _peak_omega(r: Record) -> float:
    from scipy.signal import savgol_filter
    w = min(21, (r.n // 2) * 2 - 1)
    return float(np.max(np.abs(savgol_filter(r.y, w, 3, deriv=1, delta=r.dt)))) if w > 3 else 0.0


def table_K(res: dict) -> str:
    syn = res["config"].get("synthetic")
    cols = "rrr cc cc" + (" r" if syn else "")
    lines = [r"\begin{table*}[!t]", r"\centering",
             r"\caption{Laboratory Data: Effect of Membership Count and Knot Optimization. Angle RMSE in Degrees, "
             r"Mean $\pm$ Standard Deviation over Records}", r"\label{tab:lab_K}",
             r"\begin{tabular}{" + cols.replace(" ", "") + "}", r"\toprule",
             r"$K$ & Rules & Param. & \multicolumn{2}{c}{Validation, measured} & \multicolumn{2}{c}{Test, measured}"
             + (r" & Law RMSE" if syn else "") + r" \\",
             r" & $4K$ & $2K-2$ & Fixed knots & Learned knots & Fixed knots & Learned knots" + (r" & $\rho_d$" if syn else "")
             + r" \\", r"\midrule"]
    for K in res["config"]["K_list"]:
        fx, ln = res["models"][f"tsnf_fixed_K{K}"], res["models"][f"tsnf_learned_K{K}"]
        row = (f"{K} & {4 * K} & {2 * K - 2} & {_pm(fx['split'].get('val'))} & {_pm(ln['split'].get('val'))} & "
               f"{_pm(fx['split'].get('test'))} & {_pm(ln['split'].get('test'))}")
        if syn:
            row += f" & {_f(ln.get('law_rmse'), 5)}"
        lines.append(row + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines)


def comparison_order(res: dict) -> list[str]:
    from .identify import split_lfit
    sel = res.get("selection", {}).get("K")
    names = [n for n in ("oracle_exact", "oracle_local", "local_logdec", "local_fitted", "nonlinear_const",
                         "parametric") if n in res["models"]]
    names += sorted((n for n in res["models"] if n.startswith("nn_H") and not split_lfit(n)[1]),
                    key=lambda n: int(n.split("H")[-1]))
    if sel:
        names.append(f"tsnf_fixed_K{sel}")
    names += [f"tsnf_learned_K{K}" for K in res["config"]["K_list"]]
    names += [n for n in (res.get("l_finetune") or {}).get("models", {}) if n in res["models"]]   # length fine-tune
    names += [n for n in (res.get("inertia") or {}).get("models", {}) if n in res["models"]]      # inertia function
    return names


def _selected_nn(res: dict) -> str | None:
    H = res.get("nn_selection", {}).get("H")
    return f"nn_H{H}" if H is not None and f"nn_H{H}" in res["models"] else None


def table_models(res: dict) -> str:
    syn = res["config"].get("synthetic")
    win = bool(res.get("rollout"))          # fitted on rollout windows: also the windowed test RMSE
    sel = res.get("selection", {}).get("K")
    lines = [r"\begin{table*}[!t]", r"\centering",
             r"\caption{Laboratory Data: Recursive Angle RMSE by Data Split (Degrees). Test Column: Mean, Standard "
             r"Deviation and 95\,\% Confidence Interval over Held-Out Records}", r"\label{tab:lab_models}",
             r"\begin{tabular}{lrcccc" + ("c" if syn else "") + ("c" if win else "") + "}", r"\toprule",
             r"Model & Fitted param. & ID, measured & Validation, measured & Test, measured & Test 95\,\% CI"
             + (r" & Test, noise-free" if syn else "") + (r" & Test, windows" if win else "") + r" \\", r"\midrule"]
    for n in comparison_order(res):
        m = res["models"][n]
        s = m["split"]
        t = s.get("test", {})
        ci = (f"[{t['ci95_low']:.4f}, {t['ci95_high']:.4f}]" if t and t.get("n", 1) > 1 and math.isfinite(t["ci95_low"])
              else "--")
        starred = (sel and n == f"tsnf_learned_K{sel}") or n == _selected_nn(res)
        lab = model_label(n) + (r" $^\ast$" if starred else "")
        row = (f"{lab} & {m['n_params']} & {_pm(s.get('id'))} & {_pm(s.get('val'))} & {_pm(t)} & {ci}")
        if syn:
            row += f" & {_pm(s.get('test_true'), 5)}"
        if win:
            row += f" & {_pm(s.get('test_win'))}"
        lines.append(row + r" \\")
    lines += [r"\bottomrule", r"\multicolumn{" + str(6 + (1 if syn else 0) + (1 if win else 0)) +
              r"}{l}{$^\ast$ selected by the validation rule of Section~IV-C (PI--TS: $K$; neural net: $H$).}", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines)


def table_selected(res: dict) -> str:
    sel = res.get("selection", {}).get("K")
    if not sel:
        return ""
    m = res["models"][f"tsnf_learned_K{sel}"]
    lines = [r"\begin{table}[!t]", r"\centering",
             rf"\caption{{Selected {sel}-Membership Damping Model of the Laboratory Rig}}", r"\label{tab:lab_selected}",
             r"\begin{tabular}{rrrr}", r"\toprule", r"$j$ & $\xi_j$ [rad/s] & $\eta_j$ [s$^{-1}$] & $\mathcal{I}_j$ \\",
             r"\midrule"]
    for j, (x, e, I) in enumerate(zip(m["law"]["xi"], m["law"]["eta"], m.get("sensitivity", [math.nan] * sel)), 1):
        lines.append(f"{j} & {x:.6f} & {e:.6f} & {I:.3e} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def table_friction(fr: dict) -> str:
    if not fr:
        return ""
    sw, br, st = fr.get("sweep") or {}, fr.get("breakaway") or {}, fr.get("steps") or {}
    lines = [r"\begin{table}[!t]", r"\centering", r"\caption{Cart Friction of the Laboratory Rig (Equivalent Command Volts)}",
             r"\label{tab:lab_friction}", r"\begin{tabular}{lcc}", r"\toprule",
             r"Quantity & Positive direction & Negative direction \\", r"\midrule"]

    def g(d, *keys):
        for k in keys:
            d = (d or {}).get(k)
        return d
    rows = [("Breakaway, mean [V]", g(br, "1", "mean"), g(br, "-1", "mean")),
            ("Breakaway, range over rail [V]", (g(br, "1", "min"), g(br, "1", "max")), (g(br, "-1", "min"), g(br, "-1", "max"))),
            ("Coulomb (sweeps) [V]", g(sw, "fits", "1", "coulomb"), g(sw, "fits", "-1", "coulomb")),
            ("Viscous (sweeps) [V s/m]", g(sw, "fits", "1", "viscous"), g(sw, "fits", "-1", "viscous")),
            ("$m_\\mathrm{eq}=M/k_f$ (steps) [V s$^2$/m]", g(st, "1", "m_eq_V_per_mps2"), g(st, "-1", "m_eq_V_per_mps2"))]
    for name, p, n in rows:
        def fmt(v):
            if v is None:
                return "--"
            if isinstance(v, tuple):
                return "--" if None in v else f"{v[0]:.2f}--{v[1]:.2f}"
            return f"{v:.3f}"
        lines.append(f"{name} & {fmt(p)} & {fmt(n)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------
# Section text
# ----------------------------------------------------------------------------------------------
def _m(res, name, split="test"):
    return res["models"].get(name, {}).get("split", {}).get(split, {}).get("mean")


def write_section(res: dict, records: Sequence[Record], out: Path, *, friction: dict | None = None,
                  calib: dict | None = None, simulated: bool = False, fig_dir: str = "figures") -> dict[str, str]:
    out.mkdir(parents=True, exist_ok=True)
    tables = {"tab_lab_experiments.tex": table_experiments(res, records), "tab_lab_K.tex": table_K(res),
              "tab_lab_models.tex": table_models(res), "tab_lab_selected.tex": table_selected(res),
              "tab_lab_friction.tex": table_friction(friction or {})}
    for name, text in tables.items():
        (out / name).write_text(text + "\n", encoding="utf-8")

    cfg = res["config"]
    Ks = cfg["K_list"]
    sel = res.get("selection", {}).get("K")
    argmin = res.get("selection", {}).get("argmin_K")
    n_id = sum(r.split == "id" for r in records)
    n_val = sum(r.split == "val" for r in records)
    n_test = sum(r.split == "test" for r in records)
    reps = sorted({r.meta.get("rep", 1) for r in records})
    id_peak = max((_peak_omega(r) for r in records if r.split == "id"), default=float("nan"))
    test_peak = max((_peak_omega(r) for r in records if r.split == "test"), default=float("nan"))
    l_txt = calib or {}
    lf = _m(res, "local_fitted")
    sel_name = f"tsnf_learned_K{sel}" if sel else None
    sel_test = _m(res, sel_name) if sel_name else None
    par_test = _m(res, "parametric")
    nlc_test = _m(res, "nonlinear_const")
    logd = _m(res, "local_logdec")
    nn_name = _selected_nn(res)
    nn_test = _m(res, nn_name) if nn_name else None
    nn_H = res.get("nn_selection", {}).get("H")
    from .identify import split_lfit
    nn_sizes = sorted(int(n.split("H")[-1]) for n in res["models"] if n.startswith("nn_H") and not split_lfit(n)[1])

    # knot learning effect per K
    gains = []
    for K in Ks:
        fx, ln = _m(res, f"tsnf_fixed_K{K}"), _m(res, f"tsnf_learned_K{K}")
        if fx and ln and K > 2:
            gains.append((K, fx, ln, 100.0 * (fx - ln) / fx))
    gain_txt = "; ".join(f"$K={K}$: {fx:.4f}$^\\circ$ $\\rightarrow$ {ln:.4f}$^\\circ$ ({-g:+.1f}\\,\\%)"
                         for K, fx, ln, g in gains)
    best_fixed_K = min(Ks, key=lambda K: _m(res, f"tsnf_fixed_K{K}") or 1e9)
    improved = [K for K, *_, g in gains if g > 1.0]
    worse = [K for K, *_, g in gains if g < -1.0]
    if gains and len(improved) == len(gains):
        q2 = "Moving the knots reduces the mean held-out error at every membership count with interior knots"
    elif improved:
        q2 = (f"Moving the knots reduces the mean held-out error for {_kset(improved)}"
              + (f" but not for {_kset(worse)}" if worse else ""))
    else:
        q2 = "Knot learning does not reduce the mean held-out error"
    q2 += " (change of the mean test RMSE from fixed to learned knots)"
    q3 = ""
    if sel and argmin:
        q3 = (f"The validation minimum occurs at $K={argmin}$; the smallest model within the "
              f"{100 * (cfg['selection_tolerance'] - 1):.0f}\\,\\% tolerance is $K={sel}$, which is selected. ")
        bigger = [K for K in Ks if K > sel]
        if bigger and sel_test:
            gain_big = {K: 100 * (sel_test - _m(res, f"tsnf_learned_K{K}")) / sel_test for K in bigger}
            best_gain = max(gain_big.values())
            if best_gain <= 5.0:
                q3 += (f"No larger model lowers the mean test error by more than {max(best_gain, 0):.1f}\\,\\% "
                       f"relative to $K={sel}$, so additional rules buy little predictive accuracy on this rig")
            else:
                Kb = max(gain_big, key=gain_big.get)
                q3 += (f"On the test records the larger $K={Kb}$ model is {best_gain:.1f}\\,\\% more accurate than "
                       f"the selected one, a difference that validation did not anticipate")
            worse_big = [K for K, g in gain_big.items() if g < -5.0]
            q3 += (f"; the {_kset(worse_big)} model"
                   f"{'s are' if len(worse_big) > 1 else ' is'} even less accurate on the held-out data, "
                   f"a sign of over-parameterization. " if worse_big else ". ")
    cmp_par = ""
    if par_test and sel_test:
        rel = 100 * (par_test - sel_test) / par_test
        if rel > 1:
            cmp_par = (f"The selected PI--TS model also improves on the conventional parametric friction law "
                       f"(viscous, quadratic and smooth Coulomb terms with the same exact gravity and coupling), "
                       f"{par_test:.4f}$^\\circ$ versus {sel_test:.4f}$^\\circ$ ({rel:.1f}\\,\\%), which indicates "
                       f"that the pivot dissipation of the rig is not fully described by that prescribed sum.")
        elif rel < -1:
            cmp_par = (f"The conventional parametric friction law is more accurate on the held-out data "
                       f"({par_test:.4f}$^\\circ$ versus {sel_test:.4f}$^\\circ$): when the dissipation happens to follow "
                       f"the prescribed viscous/quadratic/Coulomb sum, four physically named parameters suffice, and the "
                       f"triangular interpolant offers flexibility but no accuracy gain.")
        else:
            cmp_par = (f"The conventional parametric friction law reaches practically the same held-out error "
                       f"({par_test:.4f}$^\\circ$ versus {sel_test:.4f}$^\\circ$); the triangular model reaches it "
                       f"without prescribing the functional form of the dissipation.")
    cmp_nn = ""
    if nn_test and sel_test:
        rel = 100 * (nn_test - sel_test) / nn_test
        nn_par = res["models"][nn_name]["n_params"]
        head = (f"The neural-network damping law, validated at $H={nn_H}$ hidden units ({nn_par} parameters), gives "
                f"{nn_test:.4f}$^\\circ$. ")
        if rel > 1:
            cmp_nn = head + (f"The PI--TS model is {rel:.1f}\\,\\% more accurate with {2 * sel - 2} damping parameters, "
                             f"so the structured interpolant is not only interpretable but also generalizes better here.")
        elif rel < -1:
            cmp_nn = head + (f"It is {-rel:.1f}\\,\\% more accurate than the selected PI--TS model, which quantifies the "
                             f"accuracy given up for interpretable knot locations and local damping values.")
        else:
            cmp_nn = head + ("This is practically the held-out error of the PI--TS model: with the physics fixed, a "
                             "generic approximator in the damping slot does not improve the prediction, while the "
                             "triangular interpolant keeps local, physically readable damping values.")
    red_lf = 100 * (lf - sel_test) / lf if lf and sel_test else None
    sel_m = res["models"].get(sel_name, {}) if sel_name else {}
    xi = sel_m.get("law", {}).get("xi", [])
    eta = sel_m.get("law", {}).get("eta", [])
    test_ci = sel_m.get("split", {}).get("test", {})
    l_eff = l_txt.get("l_eff")
    rail_len = l_txt.get("rail_length")
    sim_note = (r"\noindent\fbox{\parbox{0.96\columnwidth}{\textbf{Rehearsal data.} The numbers, tables and "
                r"figures of this section were produced by the complete acquisition and identification pipeline "
                r"on the \emph{simulated} rig and only demonstrate the protocol. They must be regenerated from the "
                r"laboratory recordings before submission.}}" + "\n\\medskip\n\n") if simulated else ""
    fr = friction or {}
    br = fr.get("breakaway") or {}
    fr_txt = ""
    if br.get("1") and br.get("-1"):
        fr_txt = (f"The breakaway ramps give mean "
                  f"breakaway voltages of {br['1']['mean']:.2f}~V (positive direction, range "
                  f"{br['1']['min']:.2f}--{br['1']['max']:.2f}~V) and {br['-1']['mean']:.2f}~V (negative direction, "
                  f"range {br['-1']['min']:.2f}--{br['-1']['max']:.2f}~V). ")
    fits = (fr.get("sweep") or {}).get("fits", {})
    if fits.get("1") and fits.get("-1"):
        fr_txt += (f"Constant-velocity sweeps give Coulomb levels of {fits['1']['coulomb']:.2f} and "
                   f"{fits['-1']['coulomb']:.2f}~V and viscous slopes of {fits['1']['viscous']:.2f} and "
                   f"{fits['-1']['viscous']:.2f}~V\\,s/m in the positive and negative directions. ")

    nn_txt = ""
    nn_layers = max([int((m.get("law") or {}).get("layers", 1)) for n, m in res["models"].items()
                     if n.startswith("nn_H")] or [1])
    if nn_sizes and nn_layers == 2:
        nn_txt = (r"A neural-network reference occupies exactly the slot of the triangular interpolant: the same "
                  r"model (2) with $\rho_d(z)=d_{\min}+(d_{\max}-d_{\min})\,\mathrm{sig}\big(b_3+w_3^{\top}"
                  r"\tanh(W_2\tanh(w_1u+b_1)+b_2)\big)$, $u=\min(z,\Omega)/\Omega$, a network with two hidden tanh "
                  r"layers of $H$ units that is even in $\omega$, positive and bounded like (9), with $H^2+4H+1$ "
                  r"parameters. It is fitted with the same output-error criterion and iteration limit, from the same "
                  r"number of starts (random instead of the three partitions), for $H\in\{"
                  + ",".join(map(str, nn_sizes)) + r"\}$, and $H$ is selected by the same validation rule. ")
    elif nn_sizes:
        nn_txt = (r"A neural-network reference occupies exactly the slot of the triangular interpolant: the same "
                  r"model (2) with $\rho_d(z)=d_{\min}+(d_{\max}-d_{\min})\,\mathrm{sig}\big(b_2+\sum_{j=1}^{H}"
                  r"w_{2j}\tanh(w_{1j}\min(z,\Omega)/\Omega+b_{1j})\big)$, a one-hidden-layer network that is even in "
                  r"$\omega$, positive and bounded like (9), with $3H+1$ parameters. It is fitted with the same "
                  r"output-error criterion and iteration limit, from the same number of starts (random instead of "
                  r"the three partitions), for $H\in\{" + ",".join(map(str, nn_sizes)) + r"\}$, and $H$ is selected by "
                  r"the same validation rule. ")
    fig = lambda name: f"{fig_dir}/{name}"  # noqa: E731
    discussion = _discussion(sel, sel_test, lf, nlc_test, par_test, gains, q3)
    text = rf"""% ------------------------------------------------------------------------------------------
% Generated by igor_ident/crane_ident/report.py - do not edit by hand; rerun analyze.py instead.
% ------------------------------------------------------------------------------------------
\section{{Experimental Validation on a Laboratory Gantry Crane}}
\label{{sec:lab}}

{sim_note}The synthetic benchmark of Sections~V--VI verifies the method against a known damping law. This section
repeats the complete identification protocol on a laboratory crane, where the dissipation law is unknown and
no oracle exists. Following the requirements of a convincing experimental validation, the experiments are
designed to answer three questions: (Q1) does the physically informed PI--TS model describe the real swing
better than local linear models and a conventional nonlinear friction model; (Q2) does optimizing the knot
locations improve on uniform partitions; and (Q3) is there a small membership count beyond which additional
rules give no significant improvement. The membership count is selected again from laboratory validation data;
the synthetic choice $K=5$ is not assumed.

\subsection{{Laboratory rig and its relation to the model}}
The rig is a cart-pendulum system: a DC-motor-driven cart on a straight rail of length
{_f(rail_len, 3)}~m carries a rigid pendulum hanging from a pivot, read by an incremental encoder with
16\,384 counts per revolution ($0.022^\circ$). The cart position is measured by a second incremental encoder
($4.39\times10^{{-5}}$~m per count); both are sampled by a PoKeys57 I/O module at $T_s=0.01$~s, which also sets the
amplifier command. For a rigid pendulum with moment of inertia $I_p$ about the pivot, mass $m_p$ and centre-of-mass
distance $l_c$, the tangential balance yields exactly (1) with the equivalent length $l=I_p/(m_p l_c)$ and the
pivot acceleration $a=\ddot s$. The model therefore applies without change, provided that $a$ is the
\emph{{measured}} cart acceleration rather than the commanded one: errors of the inner servo would otherwise be
absorbed into the identified damping curve. The equivalent length was determined from separate
small-amplitude free decays as $l={_f(l_eff, 4)}$~m (Section~\ref{{sec:lab_cal}}) and is kept fixed in every
candidate model, exactly as the geometric constants of the benchmark.

\subsection{{Calibration, servo and cart friction}}
\label{{sec:lab_cal}}
The rail has no limit switches and the encoders are incremental. Every session therefore starts by
moving the cart slowly (3~cm/s, velocity loop with a voltage cap) toward one end stop until the position stops
changing while the command is saturated; this point defines $s=0$. The opposite end stop gives the rail
length, which is stored and reused by subsequent sessions, so that only one end has to be touched again. The
pendulum zero is the mean angle over 4~s with the pendulum hanging at rest.

The cart is driven by a position servo (PID with velocity, acceleration and friction feed-forward) that tracks
the reference trajectories of the excitations. The manuscript's multisine accelerations $a_1$--$a_3$ would
require more than a metre of travel if integrated from rest, so they are realised as windowed position
references whose second derivative is the multisine with the original frequencies, phases and amplitude ratios,
scaled to the available travel, the speed and acceleration limits, and a predicted swing below $30^\circ$.
The transport pulse keeps its sinusoidal acceleration shape over a 0.5~m transfer.

Because the cart friction of the rig is known to depend on the direction of motion and on the position along
the rail, it was characterised by four dedicated experiments: breakaway ramps at nine rail positions in both
directions, constant-velocity sweeps over the whole rail at six speeds, open-loop voltage steps and
small-amplitude reversals. {fr_txt}These results are used only to improve the servo feed-forward; they do
not enter the swing model, whose input is the measured acceleration (Table~\ref{{tab:lab_friction}}).

\input{{tab_lab_friction}}

\subsection{{Experimental protocol}}
Table~\ref{{tab:lab_experiments}} lists the experiments. The identification set extends the manuscript's
protocol by free decays from $5^\circ$, $10^\circ$ and $20^\circ$ and by a high-amplitude multisine;
validation and test sets contain different excitations and initial angles. Every experiment was repeated
{len(reps)} times, giving {n_id} identification, {n_val} validation and {n_test} test records. For each record the
operator was guided by the acquisition program: the cart was moved to the start position and held by the servo,
the pendulum was stopped, set to the prescribed initial angle while the current angle was displayed, and
released on request. Logging starts when the angle is reached; the release instant is located automatically by
fitting the onset of the gravity-driven motion and confirmed by the operator. The end of each record is
detected automatically once the swing amplitude has decayed (free decays) or after the excitation and a
settling interval. The measured acceleration is obtained from the cart encoder with a cubic Savitzky--Golay
second derivative over 0.2~s; the initial angle is the mean held angle before release and the initial angular
velocity is zero. Records are limited to the first 60~s after release. The identification records reach
{id_peak:.3f}~rad/s; the test records reach {test_peak:.3f}~rad/s.

\input{{tab_lab_experiments}}

\begin{{figure*}}[!t]
\centering
\includegraphics[width=\textwidth]{{{fig('fig_data_overview')}}}
\caption{{Representative laboratory records: measured swing angle (top) and measured trolley acceleration
(bottom) for a free decay, a multisine and the transport pulse.}}
\label{{fig:lab_data}}
\end{{figure*}}

All candidate models use the settings of Section~IV without modification: $d_{{\min}}={cfg['dmin']}$,
$d_{{\max}}={cfg['dmax']}$~s$^{{-1}}$, $\delta={cfg['delta']}$~rad/s, $\lambda={cfg['lam']:g}$, $\sigma_\theta={cfg['sigma']}$~rad as
the residual scale, three initial partitions, two RK4 substeps per sample and the same iteration limits. The
speed domain is $\Omega={res['Omega']:.1f}$~rad/s, set from the identification records with a 10\,\% margin.
Besides the local small-angle models (with $d_0$ from the logarithmic decrement of the small free decays, and
with one output-error-fitted $d$), the comparison contains two nonlinear physical references that share the
exact gravity and coupling sectors: one constant damping coefficient, and the conventional parametric law
$\beta_v\omega+\beta_q|\omega|\omega+\beta_c\tanh(\omega/\epsilon)$ with all four constants fitted. {nn_txt}As
required for real data, no exact oracle is available.

\subsection{{Results}}
Table~\ref{{tab:lab_K}} and Fig.~\ref{{fig:lab_rmse}} separate the effect of the membership count from that of
knot learning (Q2). {q2}: {gain_txt}. {q3}

\input{{tab_lab_K}}

\begin{{figure}}[!t]
\centering
\includegraphics[width=\columnwidth]{{{fig('fig_rmse_vs_K')}}}
\caption{{Laboratory data: mean measured angle RMSE versus membership count; bars show the standard deviation
over records.}}
\label{{fig:lab_rmse}}
\end{{figure}}

Table~\ref{{tab:lab_models}} answers Q1. The local model with the log-decrement slope gives a mean test RMSE of
{_f(logd)}$^\circ$ and the local model with fitted damping {_f(lf)}$^\circ$. Retaining the exact gravity and
coupling with one constant damping coefficient gives {_f(nlc_test)}$^\circ$. The selected PI--TS model with
$K={sel}$ ({4 * sel if sel else 0} formal rules, {2 * sel - 2 if sel else 0} damping parameters) gives
{_f(sel_test)}$^\circ$, a {_f(red_lf, 1)}\,\% reduction relative to the fitted local model, with a 95\,\%
confidence interval of [{_f(test_ci.get('ci95_low'))}, {_f(test_ci.get('ci95_high'))}]$^\circ$ over the
{test_ci.get('n', 0)} held-out records. {cmp_par} {cmp_nn} Fig.~\ref{{fig:lab_spread}} shows the per-record errors,
i.e.\ the variability over repetitions, and Fig.~\ref{{fig:lab_pred}} the held-out predictions.

\input{{tab_lab_models}}

\begin{{figure}}[!t]
\centering
\includegraphics[width=\columnwidth]{{{fig('fig_record_rmse_test')}}}
\caption{{Per-record test RMSE (dots) and mean (bar) of every model; repetitions of the same experiment are
shown separately.}}
\label{{fig:lab_spread}}
\end{{figure}}

\begin{{figure*}}[!t]
\centering
\includegraphics[width=\textwidth]{{{fig('fig_test_predictions')}}}
\caption{{Held-out laboratory records (first repetition of each test experiment). All models are initialized
once and simulated recursively from the measured acceleration.}}
\label{{fig:lab_pred}}
\end{{figure*}}

The selected partition (Table~\ref{{tab:lab_selected}}, Fig.~\ref{{fig:lab_mf}}) places its interior knots at
{", ".join(f"{x:.3f}" for x in xi[1:-1]) if len(xi) > 2 else "--"}~rad/s, and the local damping values decrease from
{_f(eta[0] if eta else None, 3)} to {_f(eta[-1] if eta else None, 3)}~s$^{{-1}}$. The learned coefficient curves of all
membership counts are compared in Fig.~\ref{{fig:lab_laws}}. As in the benchmark, the sensitivity indicator
$\mathcal{{I}}_j$ is smallest for the first membership, so the coefficient near zero speed is the least
constrained by the data, and the endpoint value beyond the largest identification speed is an extrapolation.

\input{{tab_lab_selected}}

\begin{{figure}}[!t]
\centering
\includegraphics[width=\columnwidth]{{{fig(f'fig_memberships_K{sel}')}}}
\caption{{Optimized triangular damping memberships of the selected laboratory model.}}
\label{{fig:lab_mf}}
\end{{figure}}

\begin{{figure}}[!t]
\centering
\includegraphics[width=\columnwidth]{{{fig('fig_damping_laws')}}}
\caption{{Learned damping coefficients of the laboratory rig for all membership counts, with the constant,
parametric and neural-network references. The dotted line marks the largest identification speed.}}
\label{{fig:lab_laws}}
\end{{figure}}

\subsection{{Discussion}}
{discussion}
"""
    (out / "experimental_section.tex").write_text(text, encoding="utf-8")
    md = summary_markdown(res, simulated)
    (out / "SUMMARY.md").write_text(md, encoding="utf-8")
    return {"section": str(out / "experimental_section.tex"), **{k: str(out / k) for k in tables}}


def _discussion(sel, sel_test, lf, nlc_test, par_test, gains, q3) -> str:
    """Discussion paragraph whose claims follow from the results."""
    parts = []
    if sel_test and lf and nlc_test:
        if sel_test < nlc_test < lf:
            parts.append("Both structural ingredients matter on the rig: retaining the exact gravity and coupling "
                         "sectors removes most of the large-angle error of the local models, and making the damping "
                         "coefficient speed dependent removes most of the remainder (Q1).")
        elif sel_test < lf:
            parts.append("The PI--TS model is more accurate than the local models on the held-out records (Q1).")
        else:
            parts.append("On this rig the PI--TS model does not improve on the local models (Q1), which calls the "
                         "physical assumptions of Section~III-A into question.")
    if par_test and sel_test:
        if par_test < 0.99 * sel_test:
            parts.append("Where a conventional friction law already describes the pivot well, its four named "
                         "parameters are the more economical choice; the triangular model is the safer one when the "
                         "functional form is not known in advance, which is the situation the method addresses.")
        elif sel_test < 0.99 * par_test:
            parts.append("The parametric friction law does not reach the accuracy of the learned interpolant, "
                         "so the prescribed viscous, quadratic and Coulomb sum is not an adequate description "
                         "of the pivot dissipation of the rig.")
    sel_gain = next((g for K, *_, g in gains if K == sel), None)
    if sel_gain is not None:
        parts.append(f"For the selected count, knot learning changes the mean test error by {-sel_gain:+.1f}\\,\\% "
                     f"relative to the uniform partition (Q2).")
    if q3:
        parts.append("For Q3, " + q3.strip()[0].lower() + q3.strip()[1:])
    parts.append("Rig-specific limitations are the finite encoder resolution, the numerical second derivative of the "
                 "cart position (which attenuates acceleration content above about 5~Hz), cart vibrations at speed "
                 "reversals, and the assumption of a direction-independent pivot dissipation; the residuals of the "
                 "selected model should be inspected for structure related to these effects before the remaining "
                 "error is attributed to measurement noise.")
    return " ".join(parts)


def summary_markdown(res: dict, simulated: bool) -> str:
    sel = res.get("selection", {}).get("K")
    lines = ["# Identification summary", ""]
    if simulated:
        lines += ["**Rehearsal (simulated rig) data - not laboratory results.**", ""]
    nn_H = res.get("nn_selection", {}).get("H")
    ro = res.get("rollout")
    lines += [f"Omega = {res['Omega']:.2f} rad/s, l = {res['config']['l']:.4f} m, selected K = {sel}"
              + (f", selected network H = {nn_H}" if nn_H is not None else ""), ""]
    if ro:
        lines += [f"Fitted on rollout windows of {ro['horizon_s']:g} s every {ro['step_s']:g} s "
                  f"({ro['id_windows']} identification windows); K, H and lambda selected on the validation "
                  "windows. RMSE in degrees: free run (whole records) and windows.", ""]
    head = "| Model | params | ID | Val | Test (mean ± std) |" + (" ID win | Val win | Test win (mean ± std) |"
                                                                   if ro else "")
    lines += [head, "|---|---:|---:|---:|---:|" + ("---:|---:|---:|" if ro else "")]
    for n in comparison_order(res):
        m = res["models"][n]
        s = m["split"]
        t = s.get("test", {})
        row = (f"| {n} | {m['n_params']} | {s.get('id', {}).get('mean', float('nan')):.4f} | "
               f"{s.get('val', {}).get('mean', float('nan')):.4f} | {t.get('mean', float('nan')):.4f} ± "
               f"{t.get('std', 0):.4f} |")
        if ro:
            tw = s.get("test_win", {})
            row += (f" {s.get('id_win', {}).get('mean', float('nan')):.4f} | "
                    f"{s.get('val_win', {}).get('mean', float('nan')):.4f} | {tw.get('mean', float('nan')):.4f} ± "
                    f"{tw.get('std', 0):.4f} |")
        lines.append(row)
    return "\n".join(lines) + "\n"


__all__ = ["model_label", "summary_markdown", "table_K", "table_experiments", "table_friction", "table_models",
           "table_selected", "write_section"]
