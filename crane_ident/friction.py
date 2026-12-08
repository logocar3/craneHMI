"""Cart friction analysis: direction- and position-dependent friction from the FR_* experiments.

All friction values are expressed in *equivalent command volts* (what the amplifier must be given
to overcome the friction); multiply by the actuator gain k_f [N/V] for newtons. The gain itself
is only identifiable together with the moving mass (FR_STEP gives m_eq = M_total / k_f).

* FR_SWEEP  constant-velocity segments: u(s) at each speed and direction -> kinetic friction map,
            Coulomb + viscous (+ Stribeck) fit per direction, position profile per direction
* FR_BREAK  slow voltage ramps from rest: breakaway voltage vs. position and direction
* FR_STEP   open-loop voltage steps: a = (u - c_dir - b_dir v) / m_eq per direction. With sweep fits
            the friction c_dir, b_dir is fixed from FR_SWEEP and only m_eq is fitted: a step holds
            one voltage, so a free fit of all three terms from 2-3 steps is ill-conditioned.
* FR_REVERSAL small position sines: pre-sliding hysteresis loops u(s)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .dataset import acceleration, find_runs, load_run

SPEED_RAMP = ["#9cc4f3", "#6fa9ee", "#3f8ee6", "#257de0", "#1a5aa8", "#0e3a73", "#08264d"]


def _segment_ranges(meta: dict, k: np.ndarray) -> list[dict]:
    """Sample ranges of the excitation program's segments from the logged segment_done events."""
    segs = meta.get("segments", [])
    ends = {}
    for ev in meta.get("events", []):
        if ev.get("type") == "segment_done" and ev.get("tag") == "excite":
            ends[int(ev["index"])] = (int(ev["k"]), ev.get("result", {}))
    out = []
    prev_end = None
    for i, seg in enumerate(segs):
        if i not in ends:
            continue
        k_end, result = ends[i]
        k_start = prev_end + 1 if prev_end is not None else int(k[0])
        prev_end = k_end
        mask = (k >= k_start) & (k <= k_end)
        out.append({"index": i, "seg": seg, "mask": mask, "result": result})
    return out


def analyse_sweeps(runs: list[dict]) -> dict[str, Any]:
    rows = []          # (direction, speed, s, u)
    for run in runs:
        d, meta = run["data"], run["meta"]
        for r in _segment_ranges(meta, d["k"]):
            seg = r["seg"]
            if "sweep_speed" not in seg:
                continue
            v_t = seg["direction"] * seg["sweep_speed"]
            m = r["mask"] & np.isfinite(d["v_ref"]) & (np.abs(d["v_ref"] - v_t) < 1e-6) & (np.abs(d["a_ref"]) < 1e-9)
            idx = np.flatnonzero(m)
            if idx.size < 20:
                continue
            idx = idx[int(0.25 / 0.01):]          # skip the servo transient at the start of the plateau
            rows.append((seg["direction"], seg["sweep_speed"], d["s"][idx], d["volts"][idx], d["v_est"][idx]))
    if not rows:
        return {}
    res: dict[str, Any] = {"levels": [], "profile": {}}
    allx = np.concatenate([r[2] for r in rows])
    edges = np.arange(np.floor(allx.min() * 50) / 50, allx.max() + 0.02, 0.02)
    centers = 0.5 * (edges[1:] + edges[:-1])
    for direction in (1, -1):
        prof = []
        for speed in sorted({r[1] for r in rows}):
            sel = [r for r in rows if r[0] == direction and r[1] == speed]
            if not sel:
                continue
            s = np.concatenate([r[2] for r in sel])
            u = np.concatenate([r[3] for r in sel])
            res["levels"].append({"direction": direction, "speed": speed, "u_mean": float(np.mean(u)),
                                  "u_std": float(np.std(u)), "n": int(u.size)})
            binned = np.full(centers.size, np.nan)
            ib = np.digitize(s, edges) - 1
            for b in range(centers.size):
                if np.any(ib == b):
                    binned[b] = float(np.mean(u[ib == b]))
            prof.append({"speed": speed, "u": binned.tolist()})
        res["profile"][str(direction)] = prof
    res["profile_x"] = centers.tolist()
    # Coulomb + viscous (+ Stribeck) per direction on the mean levels (magnitudes)
    fits = {}
    from scipy.optimize import least_squares
    for direction in (1, -1):
        lv = [x for x in res["levels"] if x["direction"] == direction]
        if len(lv) < 2:
            continue
        v = np.array([x["speed"] for x in lv])
        u = np.abs(np.array([x["u_mean"] for x in lv]))
        A = np.vstack([np.ones_like(v), v]).T
        c, b = np.linalg.lstsq(A, u, rcond=None)[0]
        fit = {"coulomb": float(c), "viscous": float(b), "rmse": float(np.sqrt(np.mean((A @ [c, b] - u) ** 2)))}
        if len(lv) >= 4:
            def r_(p):
                cc, ss, vs, bb = p
                return cc + (ss - cc) * np.exp(-(v / max(vs, 1e-4)) ** 2) + bb * v - u
            sol = least_squares(r_, [c, c * 1.2, 0.02, b], bounds=([0, 0, 1e-3, 0], [20, 20, 1.0, 50]))
            fit["stribeck"] = {"coulomb": float(sol.x[0]), "static": float(sol.x[1]), "v_s": float(sol.x[2]),
                               "viscous": float(sol.x[3]), "rmse": float(np.sqrt(np.mean(sol.fun ** 2)))}
        fits[str(direction)] = fit
    res["fits"] = fits
    # position profile of the Coulomb part: mean over speeds of (u(s) - level at that speed)
    for direction in (1, -1):
        prof = res["profile"].get(str(direction), [])
        if not prof:
            continue
        dev = []
        for p, lv in zip(prof, [x for x in res["levels"] if x["direction"] == direction]):
            dev.append(np.abs(np.array(p["u"])) - abs(lv["u_mean"]))
        res.setdefault("position_profile", {})[str(direction)] = np.nanmean(np.array(dev), axis=0).tolist()
    return res


def analyse_breakaway(runs: list[dict]) -> dict[str, Any]:
    pts = []
    for run in runs:
        for ev in run["meta"].get("events", []):
            if ev.get("type") == "breakaway":
                pts.append({"s": float(ev["s"]), "direction": int(ev["direction"]), "u": float(ev["u"])})
    if not pts:
        return {}
    out = {"points": pts}
    for direction in (1, -1):
        u = [abs(p["u"]) for p in pts if p["direction"] == direction]
        if u:
            out[str(direction)] = {"mean": float(np.mean(u)), "std": float(np.std(u)), "min": float(np.min(u)),
                                   "max": float(np.max(u)), "n": len(u)}
    return out


def analyse_steps(runs: list[dict], friction_fits: dict | None = None) -> dict[str, Any]:
    X, Y = {1: [], -1: []}, {1: [], -1: []}
    for run in runs:
        d, meta = run["data"], run["meta"]
        a = acceleration(d["s"], 0.01)
        for r in _segment_ranges(meta, d["k"]):
            seg = r["seg"]
            if seg.get("kind") != "volts":
                continue
            idx = np.flatnonzero(r["mask"] & (np.abs(d["volts"] - seg["value"]) < 1e-6))
            idx = idx[5:-3] if idx.size > 12 else idx[:0]       # skip the actuator delay and the cut-off
            if idx.size < 5:
                continue
            direction = 1 if seg["value"] > 0 else -1
            v = d["v_est"][idx]
            moving = np.abs(v) > 0.005
            idx, v = idx[moving], v[moving]
            for i, vv in zip(idx, v):
                X[direction].append([d["volts"][i], -direction, -vv])
                Y[direction].append(a[i])
    out = {}
    for direction in (1, -1):
        if len(Y[direction]) < 10:
            continue
        A, y = np.array(X[direction]), np.array(Y[direction])
        fit = (friction_fits or {}).get(str(direction))
        if fit:
            # friction from the sweeps: a = (u - c - b v) / m_eq, one unknown
            c, b = float(fit["coulomb"]), float(fit["viscous"])
            net = A[:, 0] + c * A[:, 1] + b * A[:, 2]
            k = float(net @ y / (net @ net))
            if k <= 0:
                continue
            out[str(direction)] = {"m_eq_V_per_mps2": 1.0 / k, "coulomb_V": c, "viscous_V_per_mps": b,
                                   "friction": "sweep", "n": int(y.size),
                                   "rmse": float(np.sqrt(np.mean((k * net - y) ** 2)))}
            continue
        coef = np.linalg.lstsq(A, y, rcond=None)[0]
        if coef[0] <= 0:
            continue
        m_eq = 1.0 / coef[0]
        out[str(direction)] = {"m_eq_V_per_mps2": float(m_eq), "coulomb_V": float(coef[1] * m_eq),
                               "viscous_V_per_mps": float(coef[2] * m_eq), "friction": "free fit",
                               "n": int(y.size), "rmse": float(np.sqrt(np.mean((A @ coef - y) ** 2)))}
    return out


def analyse_reversal(runs: list[dict]) -> list[dict]:
    loops = []
    for run in runs:
        d, meta = run["data"], run["meta"]
        for r in _segment_ranges(meta, d["k"]):
            seg = r["seg"]
            if seg.get("kind") != "traj" or "reversal" not in seg.get("label", ""):
                continue
            m = r["mask"]
            loops.append({"position": seg.get("position"), "s": (d["s"][m] - np.nanmean(d["s"][m])).tolist(),
                          "u": d["volts"][m].tolist()})
    return loops


def analyse(paths, out: Path, log=print) -> dict[str, Any]:
    runs = [load_run(f) for f in find_runs(paths)]
    runs = [r for r in runs if r["meta"]["spec"].get("split") == "friction"]
    by = {}
    for r in runs:
        by.setdefault(r["meta"]["spec"]["excitation"]["type"], []).append(r)
    log(f"Friction analysis: {', '.join(f'{k}: {len(v)}' for k, v in by.items()) or 'no friction records'}")
    res = {"sweep": analyse_sweeps(by.get("velocity_sweep", [])),
           "breakaway": analyse_breakaway(by.get("breakaway", []))}
    res["steps"] = analyse_steps(by.get("voltage_steps", []), res["sweep"].get("fits"))
    res["reversal"] = analyse_reversal(by.get("reversal", []))
    res["feedforward"] = suggest_feedforward(res)
    out.mkdir(parents=True, exist_ok=True)
    res["figures"] = plot(res, out)
    (out / "friction_results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def suggest_feedforward(res: dict) -> dict[str, Any]:
    """Servo feed-forward settings (settings['servo']) from the measured friction."""
    ff: dict[str, Any] = {}
    fits = res.get("sweep", {}).get("fits", {})
    for direction, tag in ((1, "pos"), (-1, "neg")):
        f = fits.get(str(direction))
        if f:
            ff[f"ff_coulomb_{tag}"] = round(f["coulomb"], 4)
            ff[f"ff_viscous_{tag}"] = round(f["viscous"], 4)
    steps = res.get("steps", {})
    m = [v["m_eq_V_per_mps2"] for v in steps.values()]
    if m:
        ff["ff_mass"] = round(float(np.mean(m)), 4)
    prof = res.get("sweep", {}).get("position_profile")
    if prof and "1" in prof and "-1" in prof:
        x = res["sweep"]["profile_x"]
        pp, pn = np.nan_to_num(np.array(prof["1"])), np.nan_to_num(np.array(prof["-1"]))
        ff["ff_profile_x"] = [round(v, 4) for v in x]
        ff["ff_profile_pos"] = [round(float(v), 4) for v in pp]
        ff["ff_profile_neg"] = [round(float(v), 4) for v in pn]
    return ff


def plot(res: dict, out: Path) -> list[str]:
    from .plots import BLUE, INK, MUTED, ORANGE, _save, _style
    import matplotlib.pyplot as plt
    _style()
    files = []
    sw = res.get("sweep") or {}
    if sw.get("profile"):
        fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.4), sharey=True)
        x = np.array(sw["profile_x"])
        for ax, direction in zip(axes, ("1", "-1")):
            for i, p in enumerate(sw["profile"].get(direction, [])):
                ax.plot(x, np.abs(p["u"]), color=SPEED_RAMP[min(i, len(SPEED_RAMP) - 1)], lw=1.0,
                        label=f"{p['speed']:g} m/s")
            ax.set_title(f"{'Positive' if direction == '1' else 'Negative'} direction", loc="left")
            ax.set_xlabel("Rail position s (m)")
        axes[0].set_ylabel("|u| at constant velocity (V)")
        axes[1].legend(ncol=2, fontsize=6)
        fig.tight_layout()
        files += _save(fig, out, "fig_friction_profile")
        fig, ax = plt.subplots(figsize=(3.5, 2.4))
        for direction, color, marker in (("1", BLUE, "o"), ("-1", ORANGE, "s")):
            lv = [x_ for x_ in sw["levels"] if str(x_["direction"]) == direction]
            v = np.array([x_["speed"] for x_ in lv])
            u = np.abs([x_["u_mean"] for x_ in lv])
            ax.errorbar(v, u, yerr=[x_["u_std"] for x_ in lv], color=color, marker=marker, ls="none", ms=4,
                        capsize=2, label=f"{'+' if direction == '1' else '-'} direction")
            f = sw.get("fits", {}).get(direction)
            if f:
                vv = np.linspace(0, max(v) * 1.05, 200)
                if "stribeck" in f:
                    s_ = f["stribeck"]
                    uu = s_["coulomb"] + (s_["static"] - s_["coulomb"]) * np.exp(-(vv / s_["v_s"]) ** 2) + s_["viscous"] * vv
                else:
                    uu = f["coulomb"] + f["viscous"] * vv
                ax.plot(vv, uu, color=color, lw=1.0)
        br = res.get("breakaway") or {}
        for direction, color in (("1", BLUE), ("-1", ORANGE)):
            if direction in br:
                ax.plot([0], [br[direction]["mean"]], marker="^", color=color, ms=6, ls="none")
        ax.set_xlabel("Cart speed |v| (m/s)")
        ax.set_ylabel("Friction (equivalent V)")
        ax.legend()
        files += _save(fig, out, "fig_friction_velocity")
    br = res.get("breakaway") or {}
    if br.get("points"):
        fig, ax = plt.subplots(figsize=(3.5, 2.2))
        for direction, color, marker in ((1, BLUE, "o"), (-1, ORANGE, "s")):
            pts = [p for p in br["points"] if p["direction"] == direction]
            ax.scatter([p["s"] for p in pts], [abs(p["u"]) for p in pts], color=color, marker=marker, s=14,
                       label=f"{'+' if direction > 0 else '-'} direction", edgecolor="white", linewidth=0.5)
        ax.set_xlabel("Rail position s (m)")
        ax.set_ylabel("Breakaway voltage (V)")
        ax.legend()
        files += _save(fig, out, "fig_breakaway_map")
    loops = res.get("reversal") or []
    if loops:
        fig, ax = plt.subplots(figsize=(3.5, 2.4))
        for i, lp in enumerate(loops[:6]):
            ax.plot(np.array(lp["s"]) * 1000, lp["u"], lw=0.8, color=SPEED_RAMP[min(2 + i, len(SPEED_RAMP) - 1)],
                    label=f"s = {lp['position']:.2f} m" if lp.get("position") is not None else None)
        ax.set_xlabel("Displacement (mm)")
        ax.set_ylabel("Command (V)")
        ax.legend(fontsize=6)
        files += _save(fig, out, "fig_reversal_loops")
    return files


__all__ = ["analyse", "suggest_feedforward"]
