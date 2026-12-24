"""Experiment browser of the Data tab: every recording of a session, one at a time, with the signals the
identification derives from it.

The recording is resampled onto the uniform grid of the identification (``PrepConfig.dt``) and differentiated with
the same filter as ``dataset.to_record`` (the analyses' filter, chosen in the Filter tab; ``filters.py``):

* angle theta, angular speed omega = theta', angular acceleration theta'' (used for Omega, the start of moving
  records and the swing-equation checks of the fix);
* cart position s, speed s' and acceleration a = s'' (the input of the swing models), with the servo references;
* the commanded voltage u (the input of the joint cart + swing model).

Each signal is shown raw, filtered, or both: *raw* are the recorded samples at their own time stamps, with the
derivatives as plain finite differences (encoder steps and timing jitter show up there); *filtered* is the
value of the analyses' filter on the identification grid (tune it in the Filter tab).

Vertical lines mark the detected release (grey), the start the identification uses (blue: the accepted release, or
the first zero crossing of a fixed record) and the end of the analysis window (``max_seconds`` after the start); the
part used by the swing identification is shaded.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from .dataset import PrepConfig, release_index
from .results_viewer import BLUE, MEASURED, MUTED
from .plot_popout import enable as _enable_plot_popout

_enable_plot_popout()   # 'Open in a new window' in the right-click menu of every plot

DEG = 180.0 / math.pi
INK = "#1f1f1f"
ORANGE = "#f47230"
RAW = "#b9b9b9"                    # recorded samples (light grey, under the filtered line)
USED = (37, 125, 224, 28)          # shading of the identification window
SIGNALS = (  # key, label, unit
    ("theta", "θ", "deg"), ("omega", "ω = θ'", "rad/s"), ("alpha", "θ''", "rad/s²"),
    ("s", "s", "m"), ("v", "s'", "m/s"), ("a", "a = s''", "m/s²"), ("u", "u", "V"))
DEFAULT_SHOWN = ("theta", "omega", "alpha", "s", "a", "u")


def experiment_files(folder: Path) -> list[Path]:
    """Recording metadata files directly in ``folder`` (with their .npz), in recording order."""
    out = []
    for f in sorted(Path(folder).glob("*.json")):
        if f.name == "session.json" or not f.with_suffix(".npz").is_file():
            continue
        try:
            meta = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if "spec" in meta:
            out.append((str(meta.get("saved_utc") or f.stem.rsplit("_", 1)[-1]), f, meta))
    return [(f, meta) for _, f, meta in sorted(out, key=lambda x: x[0])]


def filtered_signal(x: np.ndarray, dt: float, cfg: dict, signal: str) -> dict[str, np.ndarray]:
    """One signal ("theta" or "s") through its filter (filters.py): smoothed value and two derivatives."""
    from .filters import derivatives
    x_s, d1, d2 = derivatives(x, dt, cfg)
    if signal == "theta":
        return {"theta": x_s * DEG, "omega": d1, "alpha": d2}
    return {"s": x_s, "v": d1, "a": d2}


def filtered(th: np.ndarray, s: np.ndarray, dt: float, cfg_set: dict) -> dict[str, np.ndarray]:
    """Angle and cart position through their filters (``{"theta": ..., "s": ...}``, or one filter for both)."""
    from .filters import normalize_set
    st = normalize_set(cfg_set)
    return {**filtered_signal(th, dt, st["theta"], "theta"), **filtered_signal(s, dt, st["s"], "s")}


def filter_grid(t: np.ndarray, th: np.ndarray, s: np.ndarray, dt: float, cfg_set: dict,
                phase: int = 0) -> dict[str, Any]:
    """The full-rate grid (times ``t``, angle ``th`` [rad], position ``s``) decimated as the filter set says
    (``filters.decimate``, from sample ``phase``) and filtered: ``t``, ``dt``, the angle on that grid ``th_grid``
    [deg] (what the models are compared with), ``s_grid`` and the filtered signals."""
    from .filters import decimate, decimation
    k = decimation(cfg_set)
    if k > 1:
        t, th, s, dt = t[phase % k::k], decimate(th, k, phase), decimate(s, k, phase), dt * k
    return {"t": t, "dt": dt, "th_grid": th * DEG, "s_grid": s, **filtered(th, s, dt, cfg_set)}


def derive(meta: dict, data: dict[str, np.ndarray], prep: PrepConfig = PrepConfig()) -> dict[str, Any]:
    """The signals of one recording on the identification grid (decimated when the filter set says so), with the
    markers (times from the first sample). ``full`` keeps the undecimated grid for re-filtering."""
    from .filters import decimation
    t = np.asarray(data["t"], dtype=float)
    ok = np.isfinite(t) & np.isfinite(np.asarray(data["theta"], float)) & np.isfinite(np.asarray(data["s"], float))
    t = t[ok]
    grid = np.arange(t[0], t[-1] + 1e-9, prep.dt)
    th = np.interp(grid, t, np.asarray(data["theta"], dtype=float)[ok])
    s = np.interp(grid, t, np.asarray(data["s"], dtype=float)[ok])
    fcfg = prep.filter_cfg()
    k0 = release_index(meta)
    raw_t = np.asarray(data["t"], dtype=float)
    # decimation phase that keeps the start sample of the record on the grid (as dataset.to_record)
    phase = (int(round((raw_t[k0] - grid[0]) / prep.dt)) if k0 is not None and 0 <= k0 < len(raw_t) else 0)
    k = decimation(fcfg)
    gd = grid[phase % k::k] if k > 1 else grid

    def on_grid(key):
        if key not in data or len(data[key]) != len(ok):
            return None
        return np.interp(gd, t, np.asarray(data[key], dtype=float)[ok])

    # filtered: on the (decimated) uniform grid, with the configured filter (theta itself smoothed for display;
    # the identification compares the models with the unfiltered angle on the grid)
    fg = filter_grid(grid - grid[0], th, s, prep.dt, fcfg, phase)
    dt = fg.pop("dt")
    out = {**fg, "u": on_grid("volts"), "s_ref": on_grid("s_ref"), "v_ref": on_grid("v_ref"), "a_ref": on_grid("a_ref"),
           "full": {"t": grid - grid[0], "th": th, "s": s, "dt": prep.dt, "phase": phase}}
    # raw: the recorded samples at their own time stamps; derivatives as plain finite differences
    t0 = grid[0]
    rt = t
    rth = np.asarray(data["theta"], dtype=float)[ok]
    rs = np.asarray(data["s"], dtype=float)[ok]
    keep = np.r_[True, np.diff(rt) > 0]                 # finite differences need increasing time stamps
    rt, rth, rs = rt[keep], rth[keep], rs[keep]
    r_om = np.gradient(rth, rt)
    r_v = np.gradient(rs, rt)
    out["raw"] = {"t": rt - t0, "theta": rth * DEG, "omega": r_om, "alpha": np.gradient(r_om, rt), "s": rs, "v": r_v,
                  "a": np.gradient(r_v, rt),
                  "u": (np.asarray(data["volts"], dtype=float)[ok][keep] if "volts" in data
                        and len(data["volts"]) == len(ok) else None)}
    out["filter"] = {"cfg": fcfg, "dt": dt,
                     "raw_dt_ms": (float(np.median(np.diff(rt))) * 1e3, float(np.ptp(np.diff(rt))) * 1e3)}
    k0 = release_index(meta)
    acc = meta.get("accepted_release") or {}
    orig = (acc.get("original") or {}).get("index") if acc.get("original") else None
    rel = meta.get("release") or {}
    k_detect = orig if orig is not None else rel.get("index_suggest")
    raw_t = np.asarray(data["t"], dtype=float)

    def t_of(k):
        return None if k is None or not (0 <= int(k) < len(raw_t)) else float(raw_t[int(k)] - t0)

    out["t_release"] = t_of(k_detect)
    out["t_start"] = t_of(k0)
    out["t_end"] = None if out["t_start"] is None else min(float(out["t"][-1]), out["t_start"] + prep.max_seconds)
    out["moving"] = bool(acc.get("moving"))
    return out


def describe(meta: dict, d: dict) -> str:
    spec = meta.get("spec", {})
    exc = spec.get("excitation", {}) or {}
    parts = [f"<b>{Path(meta.get('file', '')).stem or spec.get('id', '?')}</b>",
             f"{spec.get('id', '?')} · split <b>{spec.get('split', '?')}</b> · {exc.get('type', 'hold')}"
             + (" after a startup pump" if isinstance(spec.get("startup"), dict) else ""),
             str(spec.get("title", "")),
             f"status {meta.get('status', '?')} · {len(d['t'])} samples on the {d['t'][1] - d['t'][0]:g} s grid "
             f"({d['t'][-1]:.1f} s)"]
    ia = spec.get("initial_angle")
    if ia not in (None, 0, "rest"):
        parts.append(f"released by hand from {ia}°" + (f", rest angle {meta['rest_angle'] * DEG:+.2f}°"
                                                     if meta.get("rest_angle") is not None else ""))
    acc = meta.get("accepted_release") or {}
    if d["t_start"] is not None:
        k = int(np.argmin(np.abs(d["t"] - d["t_start"])))         # the start sample on the (filtered) grid
        state = (f", in motion: θ₀ = {d['theta'][k]:+.2f}°, ω₀ = {d['omega'][k] * DEG:+.1f}°/s (filtered data)"
                 if d["moving"] else f", from rest: θ₀ = {d['th_grid'][k]:+.2f}°, ω₀ = 0")
        parts.append(f"identification starts at {d['t_start']:.2f} s ({acc.get('source', 'detected release')})"
                     + state)
    fix = meta.get("fix")
    if fix:
        parts.append(f"fixed: angle offset {fix.get('offset_deg', 0):+.3f}° from {fix.get('offset_source', '?')}"
                     + (f"; {fix['removed_s']:.2f} s removed ({fix.get('cut_reason') or 'hand release'})"
                        if fix.get("new_start_index") is not None else ""))
    return "<br>".join(p for p in parts if p)


class ExperimentBrowser(QtWidgets.QWidget):
    """List of the experiments of one session and the derived signals of the selected one."""

    def __init__(self, parent=None):
        super().__init__(parent)
        pg.setConfigOptions(antialias=True, background="w", foreground="#404040")
        self.folder: Path | None = None
        self.items: list[tuple[Path, dict]] = []
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        self.title = QtWidgets.QLabel("Click a session above to list its experiments.")
        self.title.setWordWrap(True)
        lv.addWidget(self.title)
        self.list = QtWidgets.QTableWidget()
        self.list.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.list.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.list.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.list.itemSelectionChanged.connect(self._draw)
        lv.addWidget(self.list, 1)
        split.addWidget(left)

        right = QtWidgets.QWidget()
        rv = QtWidgets.QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Show:"))
        self.checks: dict[str, QtWidgets.QCheckBox] = {}
        for key, lab, unit in SIGNALS:
            cb = QtWidgets.QCheckBox(f"{lab} [{unit}]")
            cb.setChecked(key in DEFAULT_SHOWN)
            cb.toggled.connect(self._draw)
            self.checks[key] = cb
            row.addWidget(cb)
        row.addSpacing(12)
        row.addWidget(QtWidgets.QLabel("Data:"))
        self.mode = QtWidgets.QComboBox()
        self.mode.addItems(["raw + filtered", "raw only", "filtered only"])
        self.mode.setToolTip("raw: the recorded samples at their own time stamps, derivatives as finite differences;\n"
                             "filtered: the analyses' filter (Filter tab) on the identification grid")
        self.mode.currentIndexChanged.connect(self._draw)
        row.addWidget(self.mode)
        self.zoom = QtWidgets.QCheckBox("zoom to the start")
        self.zoom.setToolTip("Show the first seconds around the release and the start of the identification")
        self.zoom.toggled.connect(self._draw)
        row.addWidget(self.zoom)
        row.addStretch(1)
        rv.addLayout(row)
        self.info = QtWidgets.QLabel()
        self.info.setWordWrap(True)
        self.info.setTextFormat(QtCore.Qt.RichText)
        rv.addWidget(self.info)
        self.plots = pg.GraphicsLayoutWidget()
        rv.addWidget(self.plots, 1)
        split.addWidget(right)
        split.setSizes([430, 1100])
        lay.addWidget(split)
        self.set_filter(None)

    def set_filter(self, cfg: dict | None):
        """Filter of the 'filtered' signals: ``cfg``, or the analyses' filter (settings/filter_settings.json)."""
        from .filters import load_settings, normalize_set
        self.prep = PrepConfig(filter=normalize_set(cfg) if cfg else load_settings())
        self._draw()

    def set_session(self, folder: Path | None):
        if folder is not None and self.folder is not None and Path(folder) == self.folder:
            return
        self.folder = Path(folder) if folder else None
        self.items = experiment_files(self.folder) if self.folder else []
        self.title.setText(f"<b>{self.folder.name}</b>: {len(self.items)} experiments, in recording order"
                           if self.folder else "Click a session above to list its experiments.")
        cols = ["Experiment", "Split", "Kind", "Status", "Start", "Offset (°)"]
        self.list.blockSignals(True)
        self.list.clear()
        self.list.setColumnCount(len(cols))
        self.list.setHorizontalHeaderLabels(cols)
        self.list.setRowCount(len(self.items))
        for i, (f, meta) in enumerate(self.items):
            spec = meta.get("spec", {})
            acc = meta.get("accepted_release") or {}
            fix = meta.get("fix") or {}
            vals = [f.stem, spec.get("split", ""), (spec.get("excitation") or {}).get("type", "hold")
                    + (" (pump start)" if isinstance(spec.get("startup"), dict) else ""),
                    meta.get("status", ""), "moving" if acc.get("moving") else "rest",
                    f"{fix['offset_deg']:+.3f}" if "offset_deg" in fix else "–"]
            for j, v in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(str(v))
                if j == 0:
                    it.setToolTip(str(spec.get("title", "")))
                self.list.setItem(i, j, it)
        self.list.resizeColumnsToContents()
        self.list.blockSignals(False)
        if self.items:
            self.list.selectRow(0)
        else:
            self._draw()

    def _draw(self, *_):
        self.plots.clear()
        rows = {i.row() for i in self.list.selectedIndexes()}
        if not rows or not self.items:
            self.info.setText("")
            return
        f, meta = self.items[min(rows)]
        try:
            d = derive(meta, dict(np.load(f.with_suffix(".npz"))), self.prep)
        except Exception as error:      # noqa: BLE001 - shown to the user
            self.info.setText(f"<span style='color:#7a0000'>Cannot read {f.name}: {error}</span>")
            return
        fl = d["filter"]
        from .filters import describe_set as describe_filter, load_settings
        active = load_settings()
        self.info.setText(describe(meta, d) + "<br>"
                          f"<span style='color:#6b6b6b'>raw: {len(d['raw']['t'])} recorded samples, median step "
                          f"{fl['raw_dt_ms'][0]:.2f} ms (jitter {fl['raw_dt_ms'][1]:.2f} ms), derivatives as finite "
                          f"differences · filtered: resampled to {fl['dt']:g} s, {describe_filter(fl['cfg'])}"
                          + (" (the analyses' filter; change it in the Filter tab)" if fl["cfg"] == active else
                             " <b>(not the analyses' filter)</b>") + "</span>")
        shown = [s for s in SIGNALS if self.checks[s[0]].isChecked()]
        first = None
        t = d["t"]
        for r, (key, lab, unit) in enumerate(shown):
            p = self.plots.addPlot(row=r, col=0)
            p.showGrid(x=True, y=True, alpha=0.15)
            p.getAxis("left").setWidth(62)
            p.getAxis("left").enableAutoSIPrefix(False)
            p.getAxis("bottom").enableAutoSIPrefix(False)
            ref = {"s": "s_ref", "v": "v_ref", "a": "a_ref"}.get(key)
            show_raw, show_filt = self.mode.currentIndex() in (0, 1), self.mode.currentIndex() in (0, 2)
            if (ref and d.get(ref) is not None) or (show_raw and show_filt):
                p.addLegend(offset=(-10, 5))
            if r < len(shown) - 1:
                p.getAxis("bottom").setStyle(showValues=False)
            else:
                p.setLabel("bottom", "t [s] from the first sample")
            if d["t_start"] is not None and d["t_end"] is not None:
                p.addItem(pg.LinearRegionItem((d["t_start"], d["t_end"]), movable=False, brush=pg.mkBrush(*USED),
                                              pen=pg.mkPen(None)))
            y, raw = d.get(key), d["raw"].get(key)
            if show_raw and raw is not None:
                p.plot(d["raw"]["t"], raw, pen=pg.mkPen(RAW, width=1.0),
                       name="raw" + (" (finite differences)" if key in ("omega", "alpha", "v", "a") else ""))
            if show_filt and y is not None:
                p.plot(t, y, pen=pg.mkPen(INK if key in ("a", "u", "s", "v") else BLUE, width=1.5),
                       name="filtered" if key != "u" else "on the grid")
            if show_raw and show_filt and y is not None and key in ("omega", "alpha", "v", "a"):
                lo, hi = np.nanpercentile(y, [0.5, 99.5])     # finite differences dwarf the signal: fit to it
                if hi - lo > 1e-6:                             # (not for a signal that is ~0, e.g. a cart at rest)
                    pad = 0.25 * (hi - lo)
                    p.setYRange(lo - pad, hi + pad, padding=0)
            if ref and d.get(ref) is not None:
                p.plot(t, d[ref], pen=pg.mkPen(ORANGE, width=1.0, style=QtCore.Qt.DashLine), name="servo reference")
            if key == "theta":
                p.addItem(pg.InfiniteLine(pos=0.0, angle=0, pen=pg.mkPen(MUTED, width=0.8)))
            for tm, col, style in ((d["t_release"], MEASURED, QtCore.Qt.DashLine),
                                   (d["t_start"], BLUE, QtCore.Qt.SolidLine)):
                if tm is not None:
                    p.addItem(pg.InfiniteLine(pos=tm, angle=90, pen=pg.mkPen(col, width=1.2, style=style)))
            p.setLabel("left", f"{lab} [{unit}]")
            if first is None:
                first = p
            else:
                p.setXLink(first)
        if first is not None:
            if self.zoom.isChecked() and d["t_start"] is not None:
                lo = max(0.0, min(d["t_start"], d["t_release"] if d["t_release"] is not None else d["t_start"]) - 1.5)
                first.setXRange(lo, min(float(t[-1]), d["t_start"] + 6.0), padding=0.01)
            else:
                first.setXRange(0.0, float(t[-1]), padding=0.01)
