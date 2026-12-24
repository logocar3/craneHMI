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

KIND = {"hold": "free_decay", "multisine": "multisine", "pulse": "pulse", "pump": "pump"}
# record kinds whose free decay after the excitation also counts as a free decay (length and decay fits)
FREE_TAIL_KINDS = ("pump",)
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
    t_free = excitation_end_time(meta, d)
    free_from = {"free_from_s": float(t_free - t_rel)} if t_free is not None and t_free > t_rel else {}
    t_up = startup_end_time(meta, d)
    if t_up is not None and t_up > t_rel:
        free_from["startup_end_s"] = float(t_up - t_rel)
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
    if excitation == "hold" and (meta.get("plan") or {}).get("startup"):
        excitation = "pump"         # pumped from rest, then held: the free decay of a pump, not a hand release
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
                       **recording_parameters(meta), **free_from, **extra})
    return rec


def startup_end_time(meta: dict, d) -> float | None:
    """Telemetry time at which the startup pump of a recording ended (``spec.startup``: the first ``traj`` segment
    of its program), None without a startup."""
    if not (meta.get("spec") or {}).get("startup") or not (meta.get("plan") or {}).get("startup"):
        return None
    ends = [ev.get("result", {}).get("end_k") for ev in meta.get("events") or []
            if ev.get("type") == "segment_done" and ev.get("kind") == "traj" and ev.get("tag", "excite") == "excite"
            and ev.get("index") == 0]
    if not ends or ends[0] is None or "k" not in d:
        return None
    k = np.asarray(d["k"], dtype=float)
    i = int(np.searchsorted(k, float(ends[0])))
    return float(np.asarray(d["t"], dtype=float)[min(i, len(k) - 1)])


def excitation_end_time(meta: dict, d) -> float | None:
    """Telemetry time at which the excitation trajectory of a recording ended (the rig's ``segment_done`` event of
    its ``traj`` segment), None without one."""
    ends = [ev.get("result", {}).get("end_k") for ev in meta.get("events") or []
            if ev.get("type") == "segment_done" and ev.get("kind") == "traj" and ev.get("tag", "excite") == "excite"]
    ends = [k for k in ends if k is not None]
    if not ends or "k" not in d:
        return None
    k = np.asarray(d["k"], dtype=float)
    i = int(np.searchsorted(k, float(ends[-1])))
    return float(np.asarray(d["t"], dtype=float)[min(i, len(k) - 1)])


def free_decay_part(record: Record, max_deg: float | None = None, min_seconds: float = 3.0) -> Record | None:
    """The free-decay part of a record: a free decay itself (if it starts at most ``max_deg`` degrees), the free
    swing after the excitation of a ``FREE_TAIL_KINDS`` record (from where its amplitude has fallen to ``max_deg``,
    starting in motion), else None. At least ``min_seconds`` long."""
    if record.kind == "free_decay":
        return record if max_deg is None or start_amplitude(record) * 180 / math.pi <= max_deg else None
    t0 = record.meta.get("free_from_s")
    if record.kind not in FREE_TAIL_KINDS or t0 is None:
        return None
    k = int(math.ceil(float(t0) / record.dt))
    n1 = max(1, int(round(1.5 / record.dt)))           # as start_amplitude: about one period
    if max_deg is not None:
        absy = np.abs(record.y[k:])
        if record.theta_f is not None:      # the starting angle comes from the filtered angle
            absy = np.maximum(absy, np.abs(record.theta_f[k:]))
        absy = absy * 180 / math.pi
        if len(absy) <= n1:
            return None
        ok = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(absy, n1).max(axis=1) <= max_deg)
        if not len(ok):
            return None
        k += int(ok[0])
    if (record.n - k) * record.dt < min_seconds:
        return None
    theta0 = float(record.theta_f[k] if record.theta_f is not None else record.y[k])
    if record.omega_f is not None:
        omega0 = float(record.omega_f[k])
    else:
        omega0 = float((record.y[min(k + 1, record.n - 1)] - record.y[max(k - 1, 0)]) / (2 * record.dt))
    cut = {f: getattr(record, f)[k:].copy() for f in ("s", "s_ref", "a_ref", "theta_f", "omega_f", "alpha_f", "v", "u")
           if getattr(record, f) is not None}
    return Record(name=f"{record.name}_free", split=record.split, dt=record.dt, a=record.a[k:].copy(),
                  y=record.y[k:].copy(), theta0=theta0, omega0=omega0 if omega0 != 0.0 else 1e-12, kind="free_decay",
                  group=record.group, meta={**record.meta, "free_part_of": record.name, "free_from_s": k * record.dt},
                  **cut)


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


def recording_files(folder: str | Path) -> list[Path]:
    """The recordings directly in ``folder`` (``<name>.json`` with its ``.npz``, any status)."""
    out = []
    for f in sorted(Path(folder).glob("*.json")):
        if f.name == "session.json" or not f.with_suffix(".npz").is_file():
            continue
        try:
            if "spec" in json.loads(f.read_text(encoding="utf-8")):
                out.append(f)
        except (OSError, json.JSONDecodeError):
            continue
    return out


# Physical parameters of a session, set by hand in the Data tab for every recording of a session (stored in each
# recording's JSON; the recorded signals never change). key: (label, unit, kind)
PARAMETERS = {
    "cable_length_m": ("Cable length (pivot to load)", "m", float),
    "pendulum_length_m": ("Pendulum length l (equivalent)", "m", float),
    "load_mass_kg": ("Load mass", "kg", float),
    "load": ("Load (description)", "", str),
}


def recording_parameters(meta: dict) -> dict:
    """The physical parameters of one recording (``PARAMETERS``; None where not set). The cable length is the one
    the hoist sensor measured unless it was set by hand."""
    par = meta.get("parameters") or {}
    out = {k: par.get(k) for k in PARAMETERS if k != "cable_length_m"}
    out["cable_length_m"] = (meta.get("cable") or {}).get("length_m")
    return out


def session_parameters(folder: str | Path) -> list[dict]:
    """``recording_parameters`` of every recording in ``folder``."""
    return [recording_parameters(json.loads(f.read_text(encoding="utf-8"))) for f in recording_files(folder)]


def session_cable(folder: str | Path) -> list[float | None]:
    """Cable length [m] of every recording in ``folder`` (None where none was recorded or set)."""
    return [p["cable_length_m"] for p in session_parameters(folder)]


def _cable_entry(old: dict | None, length_m: float | None, stamp: dict) -> dict | None:
    """The new ``cable`` entry: ``length_m`` set by hand (the sensor's measurement kept as ``measured``), or (None)
    back to the measurement."""
    measured = old.get("measured") if old and "set_by_hand" in old else old
    if length_m is None:
        return measured
    if old and "set_by_hand" in old and old.get("length_m") == float(length_m):
        return old                                          # unchanged: keep its time and note
    L = float(length_m)
    return {"length_m": L, "start_m": L, "min_m": L, "max_m": L, "measured": measured, "set_by_hand": stamp}


def apply_parameters(meta: dict, values: dict, note: str = "", time: str | None = None) -> None:
    """Set physical parameters (``PARAMETERS``) in the metadata of one recording, in place: only the keys in
    ``values`` change, a value of None clears it. See ``set_session_parameters``."""
    from datetime import datetime
    unknown = set(values) - set(PARAMETERS)
    if unknown:
        raise ValueError(f"unknown parameters {sorted(unknown)} (known: {sorted(PARAMETERS)})")
    stamp = {"time": time or datetime.now().isoformat(timespec="seconds"), "note": note}
    if "cable_length_m" in values:
        meta["cable"] = _cable_entry(meta.get("cable") or None, values["cable_length_m"], stamp)
    par = dict(meta.get("parameters") or {})
    changed = False
    for k, v in values.items():
        if k == "cable_length_m":
            continue
        v = None if v is None or v == "" else PARAMETERS[k][2](v)
        if par.get(k) != v:
            changed = True
            if v is None:
                par.pop(k, None)
            else:
                par[k] = v
    if changed:
        par["set_by_hand"] = stamp
    if any(k != "set_by_hand" for k in par):
        meta["parameters"] = par
    else:
        meta.pop("parameters", None)


def set_session_parameters(folder: str | Path, values: dict, note: str = "") -> list[Path]:
    """Set physical parameters (``PARAMETERS``) of every recording in ``folder``: only the keys in ``values``
    change, a value of None clears it. The cable length the hoist sensor measured is kept as ``cable["measured"]``
    and comes back when the cable length is cleared. Each change is stamped with the time and ``note``
    (``parameters["set_by_hand"]``, ``cable["set_by_hand"]``). Only the JSON metadata changes, never the recorded
    signals. Returns the files written."""
    from datetime import datetime
    unknown = set(values) - set(PARAMETERS)
    if unknown:
        raise ValueError(f"unknown parameters {sorted(unknown)} (known: {sorted(PARAMETERS)})")
    now = datetime.now().isoformat(timespec="seconds")
    written = []
    for f in recording_files(folder):
        meta = json.loads(f.read_text(encoding="utf-8"))
        before = json.dumps(meta, sort_keys=True)
        apply_parameters(meta, values, note, now)
        if json.dumps(meta, sort_keys=True) == before:
            continue
        f.write_text(json.dumps(meta, indent=1), encoding="utf-8")
        written.append(f)
    return written


def set_cable_length(folder: str | Path, length_m: float | None, note: str = "") -> list[Path]:
    """Cable length of every recording in ``folder`` (None: back to the measured value); see
    ``set_session_parameters``."""
    return set_session_parameters(folder, {"cable_length_m": length_m}, note)


def estimate_l_eff(records: list[Record], max_deg: float = 6.0, log=print) -> dict:
    """Equivalent pendulum length l = g / omega_n0^2 from small-amplitude ID free decays (and the free decays after
    the pumps, ``free_decay_part``)."""
    from .identify import fit_damped_sine
    fits = []
    for r in records:
        r = free_decay_part(r, max_deg) if r.split == "id" else None
        if r is not None:
            try:
                fits.append({"record": r.name, **fit_damped_sine(r)})
            except Exception as error:   # noqa: BLE001
                log(f"l_eff fit failed on {r.name}: {error}")
    if not fits:
        return {}
    ls = np.array([f["l_eff"] for f in fits])
    return {"l_eff": float(np.median(ls)), "l_eff_std": float(ls.std(ddof=1)) if len(ls) > 1 else 0.0,
            "fits": fits}


__all__ = ["ANALYSIS_DIR", "FIX_SUFFIX", "FREE_TAIL_KINDS", "excitation_end_time", "startup_end_time", "free_decay_part", "OUTPUT_DIRS", "PrepConfig", "RUN_STAMP", "acceleration", "analysis_dir", "apply_parameters",
           "data_folder", "estimate_l_eff", "latest_run", "run_dir", "run_dirs", "run_stamp",
           "find_runs", "load_records", "load_run", "moving_start", "recording_files", "release_angle", "release_index",
           "PARAMETERS", "recording_parameters", "session_cable", "session_parameters", "session_theta_signs",
           "set_cable_length", "set_session_parameters",
           "start_amplitude", "to_record"]
