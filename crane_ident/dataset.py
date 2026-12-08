"""Turn saved experiment recordings (data/runs/<session>/*.npz + .json) into identification records.

Preprocessing of one swing record:

1. resample the logged angle theta and rail position s onto a uniform grid (the logged tick times
   are kept; on the rig they jitter by a fraction of a millisecond);
2. actual trolley acceleration a(t) = second derivative of s from a Savitzky-Golay filter
   (default 21 samples = 0.2 s, cubic) over the *whole* recording, so the release edge has no
   filter transient; the identification uses this measured acceleration, never the reference;
3. cut at the release sample (operator-accepted, else the automatic suggestion) and keep at most
   ``max_seconds``; theta0 = mean angle over the last samples before release (pole held still),
   omega0 = 0 (released from rest; from-rest experiments start hanging still). A record whose start
   was moved into the motion (``accepted_release.moving``, written by ``fix.py``: the first zero
   crossing after the release) takes theta0 and omega0 from the data at its start instead.

The angle sign is checked per session (folder) before step 1 (``theta_sign`` of ``PrepConfig``): the
swing equation needs theta'' = -(a/l) cos(theta) + ..., i.e. the load lags the cart. A session recorded
with the wrong rig setting ``theta_sign`` shows theta'' = +a/l instead (``joint.theta_sign_check``),
and its angle is negated (``"auto"``, the default; ``"keep"`` never changes it). Free decays alone
cannot show the sign (the unforced swing is symmetric), so a session without cart motion is kept.

A filter set with ``"decimate": k`` (Filter tab) decimates the uniform grid after step 1 (``filters.decimate``:
anti-alias low-pass, every k-th sample, the release sample kept), so the filters, the record and the models run
at the lower rate.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from typing import Iterable

import numpy as np

from .model import Record

KIND = {"hold": "free_decay", "multisine": "multisine", "pulse": "pulse"}
ANALYSIS_DIR = "results"        # analysis outputs live in <data folder>/results/<name>_<time>
OUTPUT_DIRS = (ANALYSIS_DIR, "analysis")   # output folders, never recordings ("analysis": the former name)


def data_folder(paths: Iterable[str | Path]) -> Path:
    """The folder that holds the given recordings: the folder itself for one session folder, the common
    parent for several (a file stands for its folder; different drives fall back to the first one)."""
    dirs = [Path(p).resolve() if Path(p).is_dir() else Path(p).resolve().parent for p in paths]
    if not dirs:
        raise ValueError("no recording folders given")
    try:
        return Path(os.path.commonpath([str(d) for d in dirs]))
    except ValueError:
        return dirs[0]


FIX_SUFFIX = "_fix"              # sessions cleaned by fix.py: <session>_fix


def analysis_dir(paths: Iterable[str | Path], name: str) -> Path:
    """Base name of the output folders of an analysis of the recordings in ``paths``: <data folder>/results/<name>
    (each run adds its time, ``run_dir``).
    Several cleaned sessions (``<session>_fix``) analysed together get ``<name>_fix``, so their results never
    replace those of the original recordings in the common parent folder."""
    paths = list(paths)
    folder = data_folder(paths)
    dirs = [Path(p).resolve() if Path(p).is_dir() else Path(p).resolve().parent for p in paths]
    if dirs and all(d.name.endswith(FIX_SUFFIX) for d in dirs) and not folder.name.endswith(FIX_SUFFIX):
        name += FIX_SUFFIX
    return folder / ANALYSIS_DIR / name


RUN_STAMP = "%Y%m%d_%H%M%S"                 # every analysis run: <data folder>/results/<name>_<time>


def run_stamp(when=None) -> str:
    from datetime import datetime
    return (when or datetime.now()).strftime(RUN_STAMP)


def run_dir(paths: Iterable[str | Path], name: str, stamp: str | None = None) -> Path:
    """New output folder of one analysis run: ``<data folder>/results/<name>_<YYYYMMDD_HHMMSS>`` (``_2``, ``_3`` ...
    appended if it exists already)."""
    base = analysis_dir(paths, name)
    out = base.with_name(f"{base.name}_{stamp or run_stamp()}")
    k = 2
    while out.exists():
        out = base.with_name(f"{base.name}_{stamp or run_stamp()}_{k}")
        k += 1
    return out


def run_dirs(paths: Iterable[str | Path], name: str, marker: str | None = None) -> list[Path]:
    """Earlier runs of ``name`` for these recordings, oldest first: ``<name>_<time>`` folders (and a ``<name>`` folder
    from before the time stamps), only those that contain ``marker`` when given."""
    import re
    base = analysis_dir(paths, name)
    if not base.parent.is_dir():
        return []
    pat = re.compile(re.escape(base.name) + r"(_\d{8}_\d{4,6}(_\d+)?)?$")
    found = [p for p in base.parent.iterdir() if p.is_dir() and pat.fullmatch(p.name)
             and (marker is None or (p / marker).is_file())]
    return sorted(found, key=lambda p: ((p / marker) if marker else p).stat().st_mtime)


def latest_run(paths: Iterable[str | Path], name: str, marker: str | None = None) -> Path | None:
    runs = run_dirs(paths, name, marker)
    return runs[-1] if runs else None


@dataclass
class PrepConfig:
    dt: float = 0.01
    sg_window: int = 21
    sg_order: int = 3
    max_seconds: float = 60.0
    theta0_samples: int = 5
    pre_release_s: float = 0.0          # >0 keeps samples before release (diagnostics only)
    # smoothing/differentiation filters (crane_ident/filters.py): {"theta": ..., "s": ...} or one filter for both;
    # None: Savitzky-Golay with sg_window, sg_order
    filter: dict | None = None
    theta_sign: str = "auto"            # "auto": negate the angle of a session recorded with the wrong sign; "keep"

    def filter_cfg(self) -> dict:
        """The filter set {"theta": ..., "s": ...}."""
        from .filters import normalize_set, savgol_set
        return normalize_set(self.filter) if self.filter else savgol_set(self.sg_window, self.sg_order)


def load_run(json_path: str | Path) -> dict:
    json_path = Path(json_path)
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    npz = json_path.with_suffix(".npz")
    data = dict(np.load(npz))
    return {"meta": meta, "data": data, "path": json_path}


def find_runs(paths: Iterable[str | Path], *, status=("ok", "manual_finish")) -> list[Path]:
    out = []
    for p in paths:
        p = Path(p)
        if p.is_dir():   # skip analysis outputs stored next to the recordings
            files = sorted(f for f in p.rglob("*.json")
                           if not set(OUTPUT_DIRS) & set(f.relative_to(p).parts[:-1]))
        else:
            files = [p]
        for f in files:
            if f.name in ("session.json",) or not f.with_suffix(".npz").is_file():
                continue
            try:
                meta = json.loads(f.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            if "spec" in meta and meta.get("status") in status:
                out.append(f)
    return out


def moving_start(meta: dict) -> bool:
    """True when the record starts in motion (start moved past the release, see ``fix.py``)."""
    return bool((meta.get("accepted_release") or {}).get("moving"))


def start_amplitude(record: Record, seconds: float = 1.5) -> float:
    """Swing amplitude at the start of a record [rad]: |theta0| for a release from rest, the largest |angle|
    in the first ``seconds`` (about one period) for a record that starts in motion."""
    n = max(1, int(round(seconds / record.dt)))
    return max(abs(record.theta0), float(np.max(np.abs(record.y[:n]))) if record.omega0 != 0.0 else 0.0)


def release_angle(record: Record) -> float:
    """Angle at the release [rad] (before a moved start: the angle the pendulum was released from)."""
    return float(record.meta.get("theta_release", record.theta0))


def release_index(meta: dict) -> int | None:
    acc = meta.get("accepted_release")
    if acc and acc.get("index") is not None:
        return int(acc["index"])
    rel = meta.get("release")
    if rel and rel.get("index_suggest") is not None:
        return int(rel["index_suggest"])
    return None


def acceleration(s: np.ndarray, dt: float, window: int = 21, order: int = 3) -> np.ndarray:
    from scipy.signal import savgol_filter
    w = min(window, (len(s) // 2) * 2 - 1)
    if w <= order:
        return np.gradient(np.gradient(s, dt), dt)
    return savgol_filter(s, w, order, deriv=2, delta=dt, mode="interp")


def to_record(run: dict, cfg: PrepConfig = PrepConfig(), theta_sign: float = 1.0) -> Record | None:
    """The identification record of one recording; ``theta_sign`` = -1 negates the recorded angle."""
    meta, d = run["meta"], run["data"]
    spec = meta["spec"]
    if spec.get("split") not in ("id", "val", "test"):
        return None
    k0 = release_index(meta)
    if k0 is None:
        return None
    t = np.asarray(d["t"], dtype=float)
    theta = theta_sign * np.asarray(d["theta"], dtype=float)
    s = np.asarray(d["s"], dtype=float)
    ok = np.isfinite(t) & np.isfinite(theta) & np.isfinite(s)
    if not ok.all():
        t, theta, s = t[ok], theta[ok], s[ok]
    if k0 >= len(t) - 10:
        return None
    t_rel = t[k0]
    grid = np.arange(t[0], t[-1] + 1e-9, cfg.dt)
    th_u = np.interp(grid, t, theta)
    s_u = np.interp(grid, t, s)
    from .filters import decimate, decimation, derivatives
    filt = cfg.filter_cfg()
    i0 = int(round((t_rel - grid[0]) / cfg.dt))
    k = decimation(filt)
    dt = cfg.dt * k
    if k > 1:           # decimation before the filters; the phase keeps the release sample on the grid
        phase = i0 % k
        th_u, s_u, grid = decimate(th_u, k, phase), decimate(s_u, k, phase), grid[phase::k]
        i0 = (i0 - phase) // k
    _, v_u, a_u = derivatives(s_u, dt, filt["s"])
    n = min(len(grid) - i0, int(round(cfg.max_seconds / dt)) + 1)
    lo = max(0, k0 - cfg.theta0_samples + 1)
    theta0, omega0 = float(np.mean(theta[lo:k0 + 1])), 0.0
    moving = moving_start(meta)
    # filtered angle and rate over the whole recording (no filter transient at the release): the starting
    # states of rollout windows, and of a record that starts in motion
    th_s, om_s, al_s = derivatives(th_u, dt, filt["theta"])
    if moving:          # starts in motion: angle and rate from the data at the start
        theta0, omega0 = float(th_s[i0]), float(om_s[i0])
    rep = int(meta.get("rep", 1))
    name = f"{spec['id']}_r{rep:02d}"
    excitation = spec.get("excitation", {}).get("type", "hold")
    refs = {}
    for key in ("s_ref", "a_ref", "volts"):         # servo references and motor voltage, kept for display only
        if key in d and len(d[key]) == len(ok):
            refs[key] = np.interp(grid, t, np.asarray(d[key], dtype=float)[ok])[i0:i0 + n].copy()
    extra = {"decimate": k, "dt_full": cfg.dt} if k > 1 else {}
    rec = Record(name=name, split=spec["split"], dt=dt, a=a_u[i0:i0 + n].copy(), y=th_u[i0:i0 + n].copy(),
                 theta0=theta0, omega0=omega0, kind=KIND.get(excitation, excitation), group=spec["id"],
                 s=s_u[i0:i0 + n].copy(), s_ref=refs.get("s_ref"), a_ref=refs.get("a_ref"),
                 theta_f=th_s[i0:i0 + n].copy(), omega_f=om_s[i0:i0 + n].copy(), alpha_f=al_s[i0:i0 + n].copy(),
                 v=v_u[i0:i0 + n].copy(), u=refs.get("volts"),
                 meta={"file": meta.get("file"), "title": spec.get("title", ""), "rep": rep,
                       "initial_angle": spec.get("initial_angle"), "release_t": float(t_rel),
                       "release_source": ("first zero crossing" if moving else "operator")
                       if meta.get("accepted_release") else "automatic",
                       "theta_release": theta_sign * float((meta.get("accepted_release") or {})
                                                           .get("theta_release", theta_sign * theta0)),
                       "theta_sign": theta_sign,
                       "s_range": [float(s_u[i0:i0 + n].min()), float(s_u[i0:i0 + n].max())],
                       "peak_abs_a": float(np.max(np.abs(a_u[i0:i0 + n]))),
                       "backend": meta.get("backend"), "plan": meta.get("plan", {}),
                       "cable_length_m": (meta.get("cable") or {}).get("length_m"), **extra})
    return rec


def session_theta_signs(runs_by_session: dict[str, list[dict]], cfg: PrepConfig = PrepConfig(),
                        log=print) -> dict[str, dict]:
    """Angle-sign check of every session (folder -> its runs; ``joint.theta_sign_check``) and the sign applied
    to its angle: -1 for a session recorded with the wrong ``theta_sign`` when ``cfg.theta_sign`` is "auto",
    else +1."""
    from .joint import theta_sign_check
    out = {}
    for folder, runs in runs_by_session.items():
        chk = theta_sign_check(runs, 0.5, cfg)
        sign = chk["sign"] if cfg.theta_sign == "auto" else 1.0
        out[folder] = {**chk, "applied": sign}
        name = Path(folder).name
        if chk["k_l"] is not None:
            log(f"session {name}: angle-sign check k*l = {chk['k_l']:+.2f} (expected about -1)"
                + ("  -> angle NEGATED (recorded with the wrong theta_sign)" if sign < 0 else
                   ("  -> REVERSED, not corrected (theta_sign keep)" if chk["sign"] < 0 else "")))
        else:
            log(f"session {name}: angle sign not checked (too little cart motion), kept as recorded")
    return out


def load_records(paths: Iterable[str | Path], cfg: PrepConfig = PrepConfig(), log=print,
                 signs: dict | None = None) -> list[Record]:
    """Identification records of every recording under ``paths``, the angle sign corrected per session
    (``session_theta_signs``). ``signs``, when given, receives the check of every session."""
    by_session: dict[str, list[dict]] = {}
    for f in find_runs(paths):
        try:
            run = load_run(f)
        except Exception as error:      # noqa: BLE001
            log(f"skip {f.name}: {error}")
            continue
        by_session.setdefault(str(f.parent), []).append(run)
    checks = session_theta_signs(by_session, cfg, log)
    if signs is not None:
        signs.update({Path(k).name: v for k, v in checks.items()})
    records = []
    for folder, runs in by_session.items():
        sign = checks[folder]["applied"]
        for run in runs:
            try:
                rec = to_record(run, cfg, sign)
            except Exception as error:      # noqa: BLE001
                log(f"skip {run['path'].name}: {error}")
                continue
            if rec is not None:
                records.append(rec)
    records.sort(key=lambda r: ({"id": 0, "val": 1, "test": 2}[r.split], r.group, r.name))
    return records


def estimate_l_eff(records: list[Record], max_deg: float = 6.0, log=print) -> dict:
    """Equivalent pendulum length l = g / omega_n0^2 from small-amplitude ID free decays."""
    from .identify import fit_damped_sine
    fits = []
    for r in records:
        if r.split == "id" and r.kind == "free_decay" and start_amplitude(r) * 180 / math.pi <= max_deg:
            try:
                fits.append({"record": r.name, **fit_damped_sine(r)})
            except Exception as error:   # noqa: BLE001
                log(f"l_eff fit failed on {r.name}: {error}")
    if not fits:
        return {}
    ls = np.array([f["l_eff"] for f in fits])
    return {"l_eff": float(np.median(ls)), "l_eff_std": float(ls.std(ddof=1)) if len(ls) > 1 else 0.0,
            "fits": fits}


__all__ = ["ANALYSIS_DIR", "FIX_SUFFIX", "OUTPUT_DIRS", "PrepConfig", "RUN_STAMP", "acceleration", "analysis_dir",
           "data_folder", "estimate_l_eff", "latest_run", "run_dir", "run_dirs", "run_stamp",
           "find_runs", "load_records", "load_run", "moving_start", "release_angle", "release_index", "session_theta_signs",
           "start_amplitude", "to_record"]
