"""Cleaned copies of recording sessions: angle zero per experiment and hand influence removed.

The pendulum encoder is read in software and sometimes misses pulses, so the angle zero shifts by a
few tenths of a degree between experiments (the hanging pendulum reads -0.3 to -0.8 deg instead of 0).
And the operator's hand still acts on some released experiments right after the detected release.
``fix_session`` writes ``<session>_fix`` next to a session folder, with every recording corrected:

1. **Zero of the angle** (every experiment). The offset is the experiment's *starting angle*, the
   angle at which the pendulum hung still before the experiment:
     * experiments that start hanging still (multisines from rest, friction experiments): the mean
       angle of the still samples at the start of the recording;
     * experiments released from an angle by hand: ``rest_angle``, measured by the GUI while the
       pendulum hung still before the operator lifted it.
   The starting angle is checked against the zero of the swing itself, after the release: the centre
   of the free oscillation (decay-corrected midpoints of successive peaks) for free decays, the
   offset of the swing equation fitted to the data where the cart moves (Savitzky-Golay derivatives;
   theta'' regressed on sin, cos, a cos and odd damping terms of the measured angle; the offset is
   -b_cos / b_sin).
     * starting angle missing, or not within ``near_zero_deg`` (2 deg) of 0 - the pendulum was not hanging
       still when it was taken, e.g. a rest angle measured while it was held: the offset of the *previous
       experiment* (in recording order) is used, and the record also starts at its first zero crossing (2.);
     * starting angle near 0 but more than ``tol_deg`` away from the check (twice that for the less precise
       swing-equation offset) - pulses lost while the pendulum was lifted: the swing's own zero is used;
     * the first experiment of a session without a usable starting angle: the swing's own zero.
   theta is shifted by the offset; the raw encoder angle ``phi`` is kept as recorded.
2. **Start at the first zero crossing** (experiments released from an angle - hand influence - and swing
   records whose starting angle is missing or not near 0). The start of the record (the accepted
   release) moves to the first zero crossing of the corrected angle after it, so the first pass to 0 is
   left out. The record then starts in motion: the loaders take the initial angle and rate from the data
   (``accepted_release.moving``).

Everything else is copied unchanged; the original folder is never modified. ``results/fix/`` in the new
folder has a table of every experiment (offset, its source, the checks, the time removed) and figures
of the start of every released experiment and of the zero of every experiment.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
from typing import Any, Iterable

import numpy as np

from .dataset import ANALYSIS_DIR, FIX_SUFFIX, OUTPUT_DIRS, release_index

DEG = 180.0 / math.pi
G = 9.81
SUFFIX = FIX_SUFFIX
REPORT_DIR = f"{ANALYSIS_DIR}/fix"     # <session>_fix/results/fix, next to the other results
SWING_SPLITS = ("id", "val", "test")


def _sg(x: np.ndarray, dt: float, deriv: int = 0, window: int = 21, order: int = 3) -> np.ndarray:
    from scipy.signal import savgol_filter
    w = min(window, (len(x) // 2) * 2 - 1)
    if w <= order:
        return np.gradient(x, dt) if deriv == 1 else (x if deriv == 0 else np.gradient(np.gradient(x, dt), dt))
    return savgol_filter(x, w, order, deriv=deriv, delta=dt, mode="interp")


def released_from_angle(spec: dict) -> bool:
    """True for experiments the operator starts by releasing the pendulum from an angle."""
    ia = spec.get("initial_angle")
    return isinstance(ia, (int, float)) and not isinstance(ia, bool) and ia != 0


def still_start(theta: np.ndarray, k_end: int, dt: float, max_p2p_deg: float = 0.15,
                min_s: float = 0.5) -> dict | None:
    """Mean of the still samples at the start (before ``k_end``): the longest still stretch from the first
    sample, at most 2 s, at least ``min_s``."""
    n = min(int(k_end), int(round(2.0 / dt)))
    n_min = max(10, int(round(min_s / dt)))
    if n < n_min:
        return None
    win = theta[:n]
    win = win[np.isfinite(win)]
    if len(win) < 10:
        return None
    # shorten from the end until the window is still (the program may already move the cart at its end)
    while len(win) >= n_min and np.ptp(win) * DEG > max_p2p_deg:
        win = win[: int(len(win) * 0.8)]
    if len(win) < n_min:
        return None
    return {"value": float(np.mean(win)), "n": int(len(win)), "p2p_deg": float(np.ptp(win) * DEG)}


def peak_centre(theta: np.ndarray, k_from: int, dt: float, min_prominence_deg: float = 0.2) -> dict | None:
    """Zero of a free oscillation: median of the decay-corrected midpoints (P_k + 2 V_k + P_k+1) / 4 of
    successive extrema after ``k_from``."""
    from scipy.signal import find_peaks
    th = _sg(np.nan_to_num(theta[k_from:]), dt, 0, 31, 3)
    if len(th) < 100:
        return None
    prom = math.radians(min_prominence_deg)
    pk, _ = find_peaks(th, prominence=prom)
    vl, _ = find_peaks(-th, prominence=prom)
    ext = np.sort(np.r_[pk, vl])
    if len(ext) < 3:
        return None
    v = th[ext]
    mids = v[:-2] / 4 + v[1:-1] / 2 + v[2:] / 4
    early = mids[: min(6, len(mids))]
    return {"value": float(np.median(mids)), "early": float(np.median(early)), "n": int(len(mids))}


def equation_centre(theta: np.ndarray, s: np.ndarray, dt: float, k_from: int, k_to: int | None = None) -> dict | None:
    """Offset c of theta_measured = theta + c from the swing equation
    theta'' = -(g/l) sin(theta) - (a/l) cos(theta) - damping(omega): with sin(th_m - c) ~ sin th_m - c cos th_m,
    regress theta_m'' on sin th_m, cos th_m, a cos th_m, omega, omega |omega|, tanh(omega / 0.05); c = -b_cos / b_sin."""
    th, sp = np.nan_to_num(theta), np.nan_to_num(s)
    om, al, a = _sg(th, dt, 1), _sg(th, dt, 2), _sg(sp, dt, 2)
    k_to = len(th) - 15 if k_to is None else k_to
    sl = slice(max(k_from, 15), k_to)
    if sl.stop - sl.start < 200:
        return None
    X = np.c_[np.sin(th[sl]), np.cos(th[sl]), a[sl] * np.cos(th[sl]), om[sl], om[sl] * np.abs(om[sl]),
              np.tanh(om[sl] / 0.05)]
    coef = np.linalg.lstsq(X, al[sl], rcond=None)[0]
    if coef[0] >= 0:
        return None
    return {"value": float(-coef[1] / coef[0]), "l": float(-G / coef[0]), "n": int(sl.stop - sl.start)}


def end_rest(theta: np.ndarray, dt: float, max_p2p_deg: float = 0.15) -> float | None:
    win = theta[-int(round(2.0 / dt)):]
    win = win[np.isfinite(win)]
    if len(win) > 20 and np.ptp(win) * DEG <= max_p2p_deg:
        return float(np.mean(win))
    return None


def first_zero_crossing(theta: np.ndarray, k0: int, dt: float) -> int | None:
    """First sample after ``k0`` at which the (zero-corrected) angle has crossed 0, i.e. the end of the first
    pass from the release angle to 0."""
    th = _sg(np.nan_to_num(theta), dt, 0, 11, 3)
    s0 = np.sign(th[k0])
    if s0 == 0:
        return k0
    after = np.flatnonzero(np.sign(th[k0 + 1:]) != s0)
    if not after.size:
        return None
    k = k0 + 1 + int(after[0])
    return k if abs(th[k - 1]) >= abs(th[k]) else k - 1


def fix_run(meta: dict, data: dict[str, np.ndarray], *, tol_deg: float = 0.05, previous: dict | None = None,
            near_zero_deg: float = 2.0) -> tuple[dict, dict, dict]:
    """Corrected copies of one recording's metadata and arrays, and what was done (``info``).

    ``previous``: the experiment recorded just before ({"file", "offset_deg"}); its offset is used when this
    experiment's starting angle is missing or not within ``near_zero_deg`` of 0 (the pendulum was not hanging
    still when it was taken), and such a swing record then also starts at its first zero crossing."""
    spec = meta["spec"]
    split = spec.get("split")
    dt = float(meta.get("dt", 0.01))
    theta = np.asarray(data["theta"], dtype=float)
    s = np.asarray(data["s"], dtype=float)
    t = np.asarray(data["t"], dtype=float)
    released = released_from_angle(spec) and split in SWING_SPLITS
    k0 = release_index(meta)
    if k0 is None:
        k0 = 0
    info: dict[str, Any] = {"name": f"{spec['id']}_r{int(meta.get('rep', 1)):02d}", "file": Path(meta.get("file", "")).stem,
                            "split": split, "kind": ("pump" if spec.get("startup") and (meta.get("plan") or {})
                                                     .get("startup") and spec.get("excitation", {}).get("type", "hold")
                                                     == "hold" else spec.get("excitation", {}).get("type", "hold")),
                            "released": bool(released), "initial_angle": spec.get("initial_angle")}
    # 1. starting angle
    if released:
        ra = meta.get("rest_angle")
        start = {"value": float(ra), "source": "rest angle before lifting"} if ra is not None else None
    else:
        st = still_start(theta, k0 if k0 > 10 else int(round(2.0 / dt)), dt)
        start = {"value": st["value"], "source": f"still start ({st['n']} samples)"} if st else None
    near_zero = start is not None and abs(start["value"]) * DEG <= near_zero_deg
    use_previous = not near_zero and previous is not None
    zero_guess = (start["value"] if near_zero else
                  math.radians(previous["offset_deg"]) if use_previous else 0.0)
    # checks: the swing's own zero after the release (after the first pass for released experiments)
    kz = first_zero_crossing(theta - zero_guess, k0, dt) if released else None
    k_check = (kz if kz is not None else k0) + int(round(0.3 / dt))
    free = info["kind"] == "hold"
    pc = peak_centre(theta, k_check, dt) if free else None
    eq = equation_centre(theta, s, dt, k_check)
    er = end_rest(theta, dt)
    check = (pc["value"], "free-oscillation centre") if pc else ((eq["value"], "swing-equation offset") if eq else
                                                                 ((er, "rest at the end") if er is not None else None))
    info.update(start_deg=None if start is None else start["value"] * DEG,
                start_source=None if start is None else start["source"],
                check_deg=None if check is None else check[0] * DEG, check_source=None if check is None else check[1],
                peak_centre_deg=None if pc is None else pc["value"] * DEG,
                peak_centre_early_deg=None if pc is None else pc["early"] * DEG,
                equation_deg=None if eq is None else eq["value"] * DEG, equation_l=None if eq is None else eq["l"],
                end_rest_deg=None if er is None else er * DEG)
    tol = tol_deg * (2.0 if check is not None and check[1] == "swing-equation offset" else 1.0)
    info["tol_deg"] = tol
    if near_zero and (check is None or abs(start["value"] - check[0]) * DEG <= tol + 1e-9):
        offset, source = start["value"], start["source"]
    elif use_previous:
        offset = math.radians(previous["offset_deg"])
        source = (f"previous experiment {previous['file']} (starting angle "
                  + ("missing)" if start is None else f"{start['value'] * DEG:+.2f} deg, not near 0)"))
    elif check is not None:
        offset, source = check[0], check[1] + (" (starting angle missing)" if start is None else
                                               f" (starting angle {start['value'] * DEG:+.2f} deg rejected)")
    else:
        offset, source = 0.0, "none found (not corrected)"
    info.update(offset_deg=offset * DEG, offset_source=source, start_near_zero=bool(near_zero),
                previous_file=previous["file"] if use_previous else None,
                disagreement_deg=None if (start is None or check is None) else (start["value"] - check[0]) * DEG)
    # drift within the record: the swing-equation offset of the first and the last third
    if eq is not None:
        n = len(theta)
        a = equation_centre(theta, s, dt, k_check, k_check + (n - k_check) // 3)
        b = equation_centre(theta, s, dt, n - (n - k_check) // 3)
        info["drift_deg"] = None if (a is None or b is None) else (b["value"] - a["value"]) * DEG
    else:
        info["drift_deg"] = None
    new_theta = theta - offset
    new_data = dict(data)
    new_data["theta"] = new_theta
    new_meta = json.loads(json.dumps(meta))
    if new_meta.get("rest_angle") is not None:
        new_meta["rest_angle"] = float(new_meta["rest_angle"] - offset)
    if isinstance(new_meta.get("release"), dict) and new_meta["release"].get("theta_hold") is not None:
        new_meta["release"]["theta_hold"] = float(new_meta["release"]["theta_hold"] - offset)
    # 2. start at the first zero crossing: hand influence (released experiments), or an uncertain start (starting
    #    angle missing or not near 0) of any swing record
    cut = split in SWING_SPLITS and (released or not near_zero)
    info.update(start_index=int(k0), new_start_index=None, removed_s=0.0, theta_release_deg=None,
                cut_reason=None if not cut else ("hand release" if released else "starting angle missing or not near 0"))
    if cut:
        kz = first_zero_crossing(new_theta, k0, dt)
        lo = max(0, k0 - 4)
        if released:
            info["theta_release_deg"] = float(np.mean(new_theta[lo:k0 + 1]) * DEG)
        if kz is not None:
            om = _sg(np.nan_to_num(new_theta), dt, 1)
            new_meta["accepted_release"] = {
                "index": int(kz), "t": float(t[kz]),
                "source": "fix_dataset: first zero crossing after the " + ("release" if released else
                                                                          "start (starting angle missing or not near 0)"),
                "moving": True, "original": meta.get("accepted_release") or {"index": int(k0), "source": "automatic"}}
            if released:
                new_meta["accepted_release"]["theta_release"] = info["theta_release_deg"] / DEG
            info.update(new_start_index=int(kz), removed_s=float(t[kz] - t[k0]),
                        omega_start_deg_s=float(om[kz] * DEG), theta_start_deg=float(new_theta[kz] * DEG))
        else:
            info["note"] = "no zero crossing after the start: start unchanged"
    new_meta["fix"] = {k: v for k, v in info.items() if k not in ("file",)}
    new_meta["fix"]["source_file"] = meta.get("file")
    return new_meta, new_data, info


def recorded_at(meta: dict, path: Path) -> str:
    """Sort key of the recording time: ``saved_utc``, else the time stamp at the end of the file name."""
    return str(meta.get("saved_utc") or Path(path).stem.rsplit("_", 1)[-1])


def recording_files(folder: Path) -> list[Path]:
    out = []
    for f in sorted(folder.glob("*.json")):
        if not f.with_suffix(".npz").is_file():
            continue
        try:
            meta = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if "spec" in meta:
            out.append(f)
    return out


def fix_session(src: Path, dst: Path | None = None, *, tol_deg: float = 0.05, figures: bool = True,
                overwrite: bool = False, log=print) -> dict:
    """Write the corrected copy of the session ``src`` to ``dst`` (default ``<src>_fix``)."""
    src = Path(src)
    dst = Path(dst) if dst else src.with_name(src.name + SUFFIX)
    if dst.resolve() == src.resolve():
        raise ValueError("the destination is the source folder")
    if dst.exists():
        if not overwrite:
            raise FileExistsError(f"{dst} exists (use overwrite)")
        for f in dst.glob("*"):                     # recordings and the fix report only; other results are kept
            if f.is_file():
                f.unlink()
        shutil.rmtree(dst / REPORT_DIR, ignore_errors=True)
    dst.mkdir(parents=True, exist_ok=True)
    files = recording_files(src)
    metas = {f: json.loads(f.read_text(encoding="utf-8")) for f in files}
    done: dict[Path, tuple] = {}
    previous = None
    for f in sorted(files, key=lambda f: recorded_at(metas[f], f)):     # in recording order: the previous experiment
        meta = metas[f]
        data = dict(np.load(f.with_suffix(".npz")))
        new_meta, new_data, info = fix_run(meta, data, tol_deg=tol_deg, previous=previous)
        previous = {"file": info["file"], "offset_deg": info["offset_deg"]}
        done[f] = (meta, data, new_meta, new_data, info)
    infos, examples = [], []
    for f in files:                                                     # report in file-name order
        meta, data, new_meta, new_data, info = done[f]
        new_meta["file"] = str(dst / f.with_suffix(".npz").name)
        np.savez_compressed(dst / f.with_suffix(".npz").name, **new_data)
        (dst / f.name).write_text(json.dumps(new_meta, indent=1), encoding="utf-8")
        infos.append(info)
        examples.append((info, np.asarray(data["t"], float), np.asarray(data["theta"], float), new_data["theta"]))
        log(f"  {info['file']}: offset {info['offset_deg']:+.3f} deg ({info['offset_source']})"
            + (f", start moved {info['removed_s']:.2f} s to the first zero crossing ({info['cut_reason']})"
               if info["new_start_index"] is not None else ""))
    for f in src.iterdir():                          # other session files (session.json, notes), not the analyses
        if f.is_file() and f.suffix not in (".json", ".npz") or (f.name == "session.json"):
            shutil.copy2(f, dst / f.name)
    summary = {"source": str(src), "destination": str(dst), "tol_deg": tol_deg, "recordings": infos}
    rep = dst / REPORT_DIR
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "fix_summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    (rep / "FIX_REPORT.md").write_text(report_text(summary), encoding="utf-8")
    if figures:
        plot_fix(examples, rep)
    log(f"{len(infos)} recordings -> {dst}")
    return summary


def _f(v, fmt="+.2f") -> str:
    return "–" if v is None else format(v, fmt)


def report_text(summary: dict) -> str:
    recs = summary["recordings"]
    tol = summary["tol_deg"]
    L = [f"# Fixed recordings: {Path(summary['destination']).name}", "",
         f"Source: `{summary['source']}`  ",
         f"Tolerance between the starting angle and the swing's zero: {tol} deg ({2 * tol} deg against the "
         "swing-equation offset)", "",
         "Every angle is shifted so that the experiment's starting angle (the pendulum hanging still) reads 0. "
         "Experiments released from an angle start at the first zero crossing after the release (the first pass is "
         "removed: hand influence). Angles in degrees.", "",
         "| recording | split | released | offset | offset from | starting angle | swing zero (check) | end rest | drift | removed (s) | θ at release | ω at new start (°/s) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in recs:
        L.append(f"| {r['file']} | {r['split']} | {'yes' if r['released'] else 'no'} | {_f(r['offset_deg'], '+.3f')} | "
                 f"{r['offset_source']} | {_f(r['start_deg'])} | {_f(r['check_deg'])} ({r['check_source'] or '–'}) | "
                 f"{_f(r['end_rest_deg'])} | {_f(r['drift_deg'])} | "
                 f"{_f(r['removed_s'], '.2f') if r.get('new_start_index') is not None else '–'} | "
                 f"{_f(r['theta_release_deg'])} | {_f(r.get('omega_start_deg_s'), '+.1f')} |")
    previous = [r for r in recs if r.get("previous_file")]
    rejected = [r for r in recs if not r.get("previous_file")
                and ("rejected" in r["offset_source"] or "missing" in r["offset_source"])]
    drift = [r for r in recs if r["drift_deg"] is not None and abs(r["drift_deg"]) > max(0.2, 2 * tol)]
    L += ["", f"Offsets: {min(r['offset_deg'] for r in recs):+.2f} to {max(r['offset_deg'] for r in recs):+.2f} deg "
          f"(median {np.median([r['offset_deg'] for r in recs]):+.2f}).", ""]
    if previous:
        L += ["**Starting angle missing or not near 0** (the pendulum was not hanging still when it was taken): the "
              "offset of the previous experiment is used, and the record starts at its first zero crossing: "
              + ", ".join(f"{r['file']} ({'missing' if r['start_deg'] is None else _f(r['start_deg'])}; offset of "
                          f"{r['previous_file']}, {_f(r['offset_deg'], '+.3f')}; "
                          f"{_f(r['removed_s'], '.2f') if r.get('new_start_index') is not None else '0'} s removed)"
                          for r in previous), ""]
    if rejected:
        L += ["**Starting angle not used** (near 0 but more than the tolerance away from the swing's own zero, or "
              "missing for the first experiment of the session; the swing's zero is used): " + ", ".join(f"{r['file']} ({_f(r['start_deg'])} vs {_f(r['check_deg'])})"
                                                    for r in rejected), ""]
    if drift:
        L += [f"**Zero drifts within the record** (swing-equation offset of the last third minus the first third above "
              f"{max(0.2, 2 * tol)} deg; pulses probably lost during the record, not corrected): "
              + ", ".join(f"{r['file']} ({r['drift_deg']:+.2f})" for r in drift), ""]
    L += ["Columns: *swing zero* is the free-oscillation centre (free decays) or the swing-equation offset (cart "
          "moving) after the release; *drift* the change of the swing-equation offset from the first to the last "
          "third of the record; *removed* the time from the release (or the start) to the first zero crossing.", ""]
    return "\n".join(L) + "\n"


def plot_fix(examples, out: Path) -> list[str]:
    """fix_starts.png: the first seconds of every released experiment (removed part shaded);
    fix_offsets.png: offset per experiment with its checks."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    files = []
    rel = [e for e in examples if e[0]["new_start_index"] is not None]
    if rel:
        cols = 4
        rows = math.ceil(len(rel) / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(14, 2.2 * rows), squeeze=False)
        for ax, (info, t, th_old, th_new) in zip(axes.flat, rel):
            k0, kz = info["start_index"], info["new_start_index"]
            tt = t - t[k0]
            sl = slice(max(0, k0 - 50), min(len(t), kz + int(4.0 / 0.01)))
            ax.axvspan(0.0, tt[kz], color="#f2a600", alpha=0.25, lw=0)
            ax.plot(tt[sl], th_old[sl] * DEG, color="#7a7a7a", lw=1.0, label="recorded")
            ax.plot(tt[sl], th_new[sl] * DEG, color="#257de0", lw=1.2, label="fixed")
            ax.plot([tt[kz]], [th_new[kz] * DEG], "o", color="#257de0", ms=4)
            ax.axhline(0.0, color="#404040", lw=0.6)
            ax.set_title(f"{info['file'][:24]}  (−{info['removed_s']:.2f} s"
                         + (", not near 0)" if info.get("cut_reason", "").startswith("starting angle") else ")"),
                         fontsize=8, loc="left")
            ax.tick_params(labelsize=7)
        for ax in list(axes.flat)[len(rel):]:
            ax.axis("off")
        axes.flat[0].legend(fontsize=7, loc="best")
        fig.supxlabel("time after the original release (s); shaded: removed (release to the first zero crossing)",
                      fontsize=9)
        fig.supylabel("θ (deg)", fontsize=9)
        fig.tight_layout()
        p = out / "fix_starts.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        files.append(str(p))
    infos = [e[0] for e in examples]
    fig, ax = plt.subplots(figsize=(max(8, 0.28 * len(infos)), 3.6))
    x = np.arange(len(infos))
    for key, mk, col, lab in (("start_deg", "o", "#257de0", "starting angle"),
                              ("check_deg", "s", "#f47230", "swing zero (check)"),
                              ("end_rest_deg", "^", "#7a7a7a", "rest at the end")):
        ys = [i[key] if i[key] is not None else np.nan for i in infos]
        ax.plot(x, ys, mk, color=col, ms=5, mfc="none" if key != "start_deg" else col, label=lab, ls="none")
    ax.plot(x, [i["offset_deg"] for i in infos], "_", color="#1f1f1f", ms=14, mew=2, label="offset used", ls="none")
    lo = min(i["offset_deg"] for i in infos)
    hi = max(i["offset_deg"] for i in infos)
    ax.set_ylim(lo - 0.4, hi + 0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([i["file"][:16] for i in infos], rotation=90, fontsize=6)
    ax.set_ylabel("zero offset (deg)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7, ncol=4, loc="upper left")
    fig.tight_layout()
    p = out / "fix_offsets.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    files.append(str(p))
    return files


def sessions_to_fix(paths: Iterable[str | Path], backend: str | None = "pokeys") -> list[Path]:
    """Session folders (with recordings directly inside) under ``paths``; ``_fix`` folders and analyses are
    skipped; with ``backend`` only sessions recorded with it."""
    out = []
    for p in map(Path, paths):
        cands = [p] + sorted(q for q in p.iterdir() if q.is_dir()) if p.is_dir() else []
        for c in cands:
            if c.name.endswith(SUFFIX) or set(OUTPUT_DIRS) & set(c.parts):
                continue
            files = recording_files(c)
            if not files:
                continue
            if backend:
                b = {json.loads(f.read_text(encoding="utf-8")).get("backend") for f in files}
                if b != {backend}:
                    continue
            out.append(c)
    seen, uniq = set(), []
    for c in out:
        if c.resolve() not in seen:
            seen.add(c.resolve())
            uniq.append(c)
    return uniq


__all__ = ["SUFFIX", "end_rest", "equation_centre", "first_zero_crossing", "fix_run", "fix_session", "peak_centre",
           "released_from_angle", "report_text", "sessions_to_fix", "still_start"]
