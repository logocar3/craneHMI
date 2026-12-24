"""Figures for the identification results (static, print-ready; PDF + PNG).

Colour follows the model entity (fixed order of the validated categorical palette, never
cycled), line style is a secondary encoding so print and colour-vision-deficient readers can
separate models; measured data are neutral grey. Membership count K is ordinal and uses one
sequential blue ramp (light -> dark).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .model import DEG, OracleLaw, Record, TriangularLaw  # noqa: E402

INK = "#1f1f1f"
MUTED = "#6b6b6b"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
MEASURED = "#7a7a7a"
# validated categorical slots (light mode): blue, orange, aqua, yellow, magenta, green, violet, red
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac",
                                                          "#008a17", "#6a4ce2", "#ec4647")
STYLE = {
    "oracle_exact": dict(color=GREEN, ls=(0, (5, 2)), label="Exact PI-TS (oracle)"),
    "oracle_local": dict(color=MAGENTA, ls=(0, (1, 1.5)), label="Local small-angle (oracle $d_0$)"),
    "local_logdec": dict(color=MAGENTA, ls=(0, (1, 1.5)), label="Local, log-decrement $d_0$"),
    "local_fitted": dict(color=ORANGE, ls=(0, (6, 2, 1, 2)), label="Local, fitted $d$"),
    "nonlinear_const": dict(color=YELLOW, ls=(0, (3, 1.5)), label="Nonlinear, constant $d$"),
    "parametric": dict(color=VIOLET, ls=(0, (6, 2)), label="Nonlinear, parametric friction"),
    "tsnf_fixed": dict(color=AQUA, ls=(0, (2, 1)), label="PI-TS, fixed knots"),
    "tsnf_learned": dict(color=BLUE, ls="-", label="PI-TS, learned knots"),
    "nn": dict(color=RED, ls=(0, (5, 1.5, 1, 1.5)), label="Neural net"),
}
K_RAMP = ["#9cc4f3", "#5f9fea", "#257de0", "#1a5aa8", "#0e3a73", "#08264d"]


def _style():
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": AXIS, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "lines.linewidth": 1.2, "savefig.bbox": "tight", "savefig.dpi": 300,
        "figure.dpi": 110, "pdf.fonttype": 42,
    })


def _save(fig, out: Path, name: str) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        p = out / f"{name}.{ext}"
        fig.savefig(p)
        paths.append(str(p))
    plt.close(fig)
    return paths


def style_for(name: str, selected_K: int | None = None) -> dict:
    from .identify import INERTIA_SUFFIX, split_lfit
    base, lfit = split_lfit(name)
    if lfit:
        st = style_for(base, selected_K)
        inertia = name.endswith(INERTIA_SUFFIX)
        st["label"] = st["label"].replace(" (selected)", "") + (" + J(L, m)" if inertia else " + l fit")
        st["ls"] = "-." if inertia else ":"
        return st
    if name.startswith("tsnf_learned"):
        st = dict(STYLE["tsnf_learned"])
        st["label"] = f"PI-TS, K={name.split('K')[-1]}" + (" (selected)" if selected_K and
                                                           name.endswith(f"K{selected_K}") else "")
        return st
    if name.startswith("tsnf_fixed"):
        st = dict(STYLE["tsnf_fixed"])
        st["label"] = f"PI-TS fixed, K={name.split('K')[-1]}"
        return st
    if name.startswith("nn_H"):
        st = dict(STYLE["nn"])
        st["label"] = f"Neural net, H={name.split('H')[-1]}"
        return st
    return dict(STYLE.get(name, dict(color=MUTED, ls="-", label=name)))


def selected_nn(res: dict) -> str | None:
    """Name of the validated neural-network model (None when no network was fitted)."""
    H = res.get("nn_selection", {}).get("H")
    return f"nn_H{H}" if H is not None and f"nn_H{H}" in res["models"] else None


def fig_rmse_vs_K(res: dict, out: Path) -> list[str]:
    _style()
    Ks = res["config"]["K_list"]
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    for method, color, marker in (("fixed", AQUA, "s"), ("learned", BLUE, "o")):
        for split, ls in (("val", "-"), ("test", "--")):
            m = [res["models"][f"tsnf_{method}_K{K}"]["split"].get(split, {}) for K in Ks]
            if not all(m):
                continue
            mean = np.array([x["mean"] for x in m])
            std = np.array([x["std"] for x in m])
            ax.errorbar(Ks, mean, yerr=std if np.any(std > 0) else None, color=color, ls=ls, marker=marker, ms=4,
                        lw=1.2, capsize=2, elinewidth=0.8,
                        label=f"{'Fixed' if method == 'fixed' else 'Learned'}, {'validation' if split == 'val' else 'test'}")
    sel = res.get("selection", {}).get("K")
    if sel:
        ax.axvline(sel, color=MUTED, lw=0.8, ls=":")
        ax.text(sel, 0.02, f" selected K={sel}", transform=ax.get_xaxis_transform(), fontsize=7, color=MUTED,
                va="bottom")
    ax.set_xticks(Ks)
    ax.set_xlabel("Number of damping memberships, K")
    ax.set_ylabel("Mean measured angle RMSE (deg)")
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    return _save(fig, out, "fig_rmse_vs_K")


def _law(res, name):
    from .identify import law_from_result
    m = res["models"][name]
    return law_from_result(m, res["config"]), np.asarray(m["p"])     # triangular or Gaussian memberships


def fig_memberships(res: dict, K: int, out: Path) -> list[str]:
    _style()
    law, p = _law(res, f"tsnf_learned_K{K}")
    z = np.linspace(0, law.Omega, 801)
    mu = law.memberships(p, z)
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    for j in range(K):
        ax.plot(z, mu[:, j], color=K_RAMP[min(j, len(K_RAMP) - 1)] if K <= 6 else BLUE, lw=1.2,
                label=f"$\\mu_{{{j + 1}}}$")
    ax.set_xlabel("Angular-speed magnitude $|\\omega|$ (rad/s)")
    ax.set_ylabel("Membership grade")
    ax.set_ylim(-0.02, 1.05)
    ax.legend(ncol=min(K, 5), loc="upper center", bbox_to_anchor=(0.5, 1.18))
    return _save(fig, out, f"fig_memberships_K{K}")


def fig_damping_laws(res: dict, out: Path, omega_id_max: float | None = None) -> list[str]:
    _style()
    from .identify import _make_law
    Ks = res["config"]["K_list"]
    Omega = res["Omega"]
    z = np.linspace(1e-4, Omega, 600)
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    if res["config"].get("synthetic"):
        ax.plot(z, OracleLaw().rho_exact(z), color=INK, ls=(0, (4, 2)), lw=1.0, label="Hidden reference")
    for name in ("nonlinear_const", "parametric"):
        if name in res["models"]:
            m = res["models"][name]
            law = _make_law({"kind": "constant" if name == "nonlinear_const" else "parametric",
                             "dmin": res["config"]["dmin"], "dmax": res["config"]["dmax"]})
            st = STYLE[name]
            ax.plot(z, law.rho(np.atleast_2d(m["p"]), z)[0], color=st["color"], ls=st["ls"], lw=1.1, label=st["label"])
    nn = selected_nn(res)
    if nn:
        from .identify import law_from_result
        m = res["models"][nn]
        st = style_for(nn)
        ax.plot(z, law_from_result(m, res["config"]).rho(np.atleast_2d(m["p"]), z)[0], color=st["color"], ls=st["ls"],
                lw=1.3, label=st["label"])
    sel = res.get("selection", {}).get("K")
    for i, K in enumerate(Ks):
        law, p = _law(res, f"tsnf_learned_K{K}")
        ax.plot(z, law.rho(np.atleast_2d(p), z)[0], color=K_RAMP[min(i, len(K_RAMP) - 1)],
                lw=1.8 if K == sel else 1.0, label=f"PI-TS K={K}" + (" (sel.)" if K == sel else ""))
    if omega_id_max:
        ax.axvline(omega_id_max, color=MUTED, lw=0.8, ls=":")
    ax.set_xlabel("Angular-speed magnitude $|\\omega|$ (rad/s)")
    ax.set_ylabel("Damping coefficient $\\rho_d$ (s$^{-1}$)")
    ax.set_ylim(bottom=0)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.25), fontsize=6)
    return _save(fig, out, "fig_damping_laws")


def fig_predictions(res: dict, records: Sequence[Record], preds: dict, out: Path, split="test",
                    models=None, name="fig_test_predictions") -> list[str]:
    _style()
    sel = res.get("selection", {}).get("K")
    models = models or [m for m in ("oracle_exact", "local_fitted", "parametric", selected_nn(res),
                                    f"tsnf_learned_K{sel}") if m in preds]
    groups, chosen = [], []
    for i, r in enumerate(records):
        if r.split == split and r.group not in groups:
            groups.append(r.group)
            chosen.append(i)
    if not chosen:
        return []
    n = len(chosen)
    cols = 2 if n > 1 else 1
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(7.16, 1.9 * rows), squeeze=False)
    for ax, i in zip(axes.ravel(), chosen):
        r = records[i]
        t = r.t
        ax.plot(t, r.y * DEG, color=MEASURED, lw=1.6, label="Measured", alpha=0.9)
        for m in models:
            st = style_for(m, sel)
            ax.plot(t, preds[m][i] * DEG, color=st["color"], ls=st["ls"], lw=1.0, label=st["label"])
        ax.set_title(f"{r.meta.get('title') or r.group}  ({r.name})", loc="left")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Swing angle (deg)")
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    h, lab = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=min(len(lab), 5), loc="upper center", bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, out, name)


def fig_record_rmse(res: dict, out: Path, split="test") -> list[str]:
    """Per-record RMSE (dots) and mean (bar tick) for every model on one split: variability."""
    _style()
    sel = res.get("selection", {}).get("K")
    order = [m for m in ("oracle_exact", "local_logdec", "oracle_local", "local_fitted", "nonlinear_const",
                         "parametric") if m in res["models"]]
    nn = selected_nn(res)
    order += [nn] if nn else []
    order += [f"tsnf_fixed_K{sel}", f"tsnf_learned_K{sel}"] if sel else []
    order += [f"tsnf_learned_K{K}" for K in res["config"]["K_list"] if K != sel]
    order += [m for m in res["models"] if m.startswith("nn_H") and m != nn]
    fig, ax = plt.subplots(figsize=(3.5, 0.28 * len(order) + 0.8))
    for row, m in enumerate(order):
        vals = [x["rmse_meas_deg"] for x in res["models"][m]["per_record"] if x["split"] == split]
        if not vals:
            continue
        st = style_for(m, sel)
        jitter = (np.arange(len(vals)) - (len(vals) - 1) / 2) * 0.05
        ax.scatter(vals, row + jitter, s=12, color=st["color"], edgecolor="white", linewidth=0.5, zorder=3)
        ax.plot([np.mean(vals)] * 2, [row - 0.3, row + 0.3], color=INK, lw=1.2, zorder=4)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([style_for(m, sel)["label"] for m in order])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel(f"Per-record angle RMSE, {split} (deg, log scale)")
    ax.grid(axis="y", visible=False)
    return _save(fig, out, f"fig_record_rmse_{split}")


def fig_residuals(res: dict, records: Sequence[Record], preds: dict, out: Path, model: str) -> list[str]:
    _style()
    idx = [i for i, r in enumerate(records) if r.split == "test"]
    if not idx:
        return []
    fig, (ax, axh) = plt.subplots(1, 2, figsize=(7.16, 2.0), gridspec_kw={"width_ratios": [3, 1]})
    allres = []
    for k, i in enumerate(idx[:6]):
        r = records[i]
        e = (r.y - preds[model][i]) * DEG
        allres.append(e)
        ax.plot(r.t, e, lw=0.6, color=K_RAMP[k % len(K_RAMP)], label=r.name)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Measured - predicted (deg)")
    ax.legend(ncol=3, fontsize=6)
    e = np.concatenate(allres)
    axh.hist(e, bins=60, color=BLUE, alpha=0.85, orientation="horizontal")
    axh.set_xlabel("Count")
    axh.set_title(f"std {np.std(e):.3f}°", loc="left")
    fig.tight_layout()
    return _save(fig, out, "fig_residuals_selected")


def fig_sensitivity(res: dict, K: int, out: Path) -> list[str]:
    _style()
    m = res["models"][f"tsnf_learned_K{K}"]
    I = np.asarray(m["sensitivity"])
    fig, ax = plt.subplots(figsize=(3.5, 1.8))
    ax.bar(np.arange(1, K + 1), I, color=BLUE, width=0.6)
    ax.set_xticks(np.arange(1, K + 1))
    ax.set_xticklabels([f"$\\eta_{{{j}}}$\n{x:.2f}" for j, x in enumerate(m["law"]["xi"], 1)])
    ax.set_ylabel("$\\mathcal{I}_j$ (rad$^2$/s$^2$)")
    ax.set_xlabel("Damping value / knot location (rad/s)")
    ax.grid(axis="x", visible=False)
    return _save(fig, out, f"fig_sensitivity_K{K}")


def fig_data_overview(records: Sequence[Record], out: Path) -> list[str]:
    """One record per experiment group: measured angle (top) and measured acceleration (bottom)."""
    _style()
    seen, chosen = set(), []
    for r in records:
        if r.group not in seen:
            seen.add(r.group)
            chosen.append(r)
    kinds = ["free_decay", "multisine", "pulse", "pump"]
    picks = [next((r for r in chosen if r.kind == k), None) for k in kinds]
    picks = [p for p in picks if p is not None]
    fig, axes = plt.subplots(2, len(picks), figsize=(7.16, 3.0), squeeze=False, sharex="col")
    for c, r in enumerate(picks):
        axes[0, c].plot(r.t, r.y * DEG, color=MEASURED, lw=0.8)
        axes[0, c].set_title(f"{r.meta.get('title') or r.group}", loc="left")
        axes[1, c].plot(r.t, r.a, color=BLUE, lw=0.8)
        lim = max(0.05, 1.1 * float(np.max(np.abs(r.a))))
        axes[1, c].set_ylim(-lim, lim)
        axes[1, c].ticklabel_format(axis="y", useOffset=False, style="plain")
        axes[1, c].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Angle (deg)")
    axes[1, 0].set_ylabel("Trolley acc. (m/s$^2$)")
    fig.tight_layout()
    return _save(fig, out, "fig_data_overview")


__all__ = ["fig_damping_laws", "fig_data_overview", "fig_memberships", "fig_predictions", "fig_record_rmse",
           "fig_residuals", "fig_rmse_vs_K", "fig_sensitivity", "style_for"]
