"""Filter tab of igor_gui.py: choose and tune the smoothing/differentiation filters of the analyses, one for the
angle phi and one for the cart position x.

Left: for each signal the filter type (``filters.FILTERS``) and its parameters; the buttons update the plots,
revert, and save both filters for the analyses (``settings/filter_settings.json``, read by ``analyze.py lab`` and
``joint``). Right: any recorded experiment with the raw samples (finite differences, grey), the filters being tuned
(blue) and, for comparison, the saved filters (orange, dashed): the angle, its two derivatives, the cart position,
its speed and acceleration, and the residual of the angle (measured on the grid minus smoothed). A good angle filter
leaves white noise of about the encoder resolution there; a too strong one leaves the swing itself.

The filtering runs in a background thread with a progress bar, so slow settings do not block the window; *Update*
recomputes, or tick *update automatically*.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Callable

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from . import filters
from .data_viewer import derive, experiment_files, filter_grid, filtered_signal
from .dataset import PrepConfig
from .plot_popout import enable as _enable_plot_popout
from .results_viewer import BLUE, MUTED

_enable_plot_popout()

DEG = 180.0 / math.pi
RAW = "#b9b9b9"
SAVED = "#f47230"
ENCODER_STEP_DEG = 360.0 / 16384          # about 0.022 deg per count
PANELS = (("theta", "θ [deg]", "theta"), ("omega", "ω = θ' [rad/s]", "theta"), ("alpha", "θ'' [rad/s²]", "theta"),
          ("s", "x [m]", "s"), ("v", "x' [m/s]", "s"), ("a", "a = x'' [m/s²]", "s"), ("resid", "θ − θ̂ [deg]", "theta"))
DEFAULT_PANELS = ("theta", "omega", "alpha", "a", "resid")


class FilterEditor(QtWidgets.QGroupBox):
    """Type and parameters of the filter of one signal."""
    changed = QtCore.Signal()

    def __init__(self, title: str, parent=None):
        super().__init__(title, parent)
        lay = QtWidgets.QVBoxLayout(self)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Filter"))
        self.kind = QtWidgets.QComboBox()
        for key, f in filters.FILTERS.items():
            self.kind.addItem(f.title, key)
        row.addWidget(self.kind, 1)
        b = QtWidgets.QPushButton("Defaults")
        b.setToolTip("default parameters of this filter type")
        b.clicked.connect(lambda: self.set_config({"kind": self.kind.currentData()}))
        row.addWidget(b)
        lay.addLayout(row)
        self.summary = QtWidgets.QLabel()
        self.summary.setWordWrap(True)
        self.summary.setStyleSheet(f"color: {MUTED}")
        lay.addWidget(self.summary)
        self.stack = QtWidgets.QStackedWidget()
        self.fields: dict[str, dict[str, QtWidgets.QAbstractSpinBox]] = {}
        for key, f in filters.FILTERS.items():
            page = QtWidgets.QWidget()
            pf = QtWidgets.QFormLayout(page)
            pf.setContentsMargins(0, 0, 0, 0)
            self.fields[key] = {}
            for prm in f.params:
                if prm.kind == "int":
                    w = QtWidgets.QSpinBox()
                    w.setRange(int(prm.lo), int(prm.hi))
                    w.setSingleStep(int(prm.step))
                    w.setValue(int(prm.default))
                else:
                    w = QtWidgets.QDoubleSpinBox()
                    w.setDecimals(prm.decimals)
                    w.setRange(prm.lo, prm.hi)
                    w.setSingleStep(prm.step)
                    w.setValue(prm.default)
                w.setToolTip(prm.help)
                w.setKeyboardTracking(False)
                w.valueChanged.connect(self._value_changed)
                lab = QtWidgets.QLabel(prm.label)
                lab.setToolTip(prm.help)
                pf.addRow(lab, w)
                self.fields[key][prm.name] = w
            self.stack.addWidget(page)
        lay.addWidget(self.stack)
        self.kind.currentIndexChanged.connect(self._kind_changed)
        self._kind_changed()

    def config(self) -> dict:
        key = self.kind.currentData()
        return filters.normalize({"kind": key, "params": {n: w.value() for n, w in self.fields[key].items()}})

    def set_config(self, cfg: dict):
        cfg = filters.normalize(cfg)
        was = self.blockSignals(True)
        self.kind.setCurrentIndex(self.kind.findData(cfg["kind"]))
        for n, w in self.fields[cfg["kind"]].items():
            w.blockSignals(True)
            w.setValue(cfg["params"][n])
            w.blockSignals(False)
        self.blockSignals(was)
        self._kind_changed()

    def _kind_changed(self, *_):
        self.stack.setCurrentIndex(self.kind.currentIndex())
        self.summary.setText(filters.FILTERS[self.kind.currentData()].summary)
        self.changed.emit()

    def _value_changed(self, *_):
        key = self.kind.currentData()
        for prm in filters.FILTERS[key].params:      # window lengths are odd
            w = self.fields[key][prm.name]
            if prm.odd and w.value() % 2 == 0:
                w.blockSignals(True)
                w.setValue(w.value() + 1)
                w.blockSignals(False)
        self.changed.emit()


class _JobSignals(QtCore.QObject):
    progress = QtCore.Signal(int, int, int, str)     # request id, step, steps, label
    done = QtCore.Signal(int, object)
    failed = QtCore.Signal(int, str)


class _Job(QtCore.QRunnable):
    def __init__(self, rid: int, fn):
        super().__init__()
        self.rid, self.fn = rid, fn
        self.signals = _JobSignals()

    def run(self):
        try:
            res = self.fn(lambda i, n, label: self.signals.progress.emit(self.rid, i, n, label))
            self.signals.done.emit(self.rid, res)
        except Exception as error:      # noqa: BLE001 - shown to the user
            self.signals.failed.emit(self.rid, f"{type(error).__name__}: {error}")


class FilterTab(QtWidgets.QWidget):
    saved = QtCore.Signal(dict)                  # the filters now used by the analyses
    use_in_identify = QtCore.Signal(str)         # the filters as text, for the Identify forms

    def __init__(self, sessions: Callable[[], list[Path]], parent=None):
        super().__init__(parent)
        pg.setConfigOptions(antialias=True, background="w", foreground="#404040")
        self.sessions = sessions
        self.base: dict | None = None            # the experiment: raw data and the saved filters' output
        self.base_key = None
        self.cur: dict | None = None             # output of the filters being tuned
        self.shown_cfg = None                    # filters of the plotted result
        self.rid = 0
        self.pool = QtCore.QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self._jobs: dict[int, _Job] = {}
        self._auto_timer = QtCore.QTimer(self, singleShot=True, interval=300)
        self._auto_timer.timeout.connect(self.update_plots)
        lay = QtWidgets.QHBoxLayout(self)
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        lay.addWidget(split)

        # ---- left: two editors, update, save
        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        intro = QtWidgets.QLabel(
            "The filters that smooth the measured signals and give their derivatives, one for the <b>angle φ</b> "
            "(angular speed: damping-law range Ω, start of moving records, joint model) and one for the <b>cart "
            "position x</b> (cart speed and acceleration: input of the swing models, joint model). <b>Save</b> makes "
            "them the filters of every following analysis (<code>settings/filter_settings.json</code>); the "
            "analyses record them and the documents name them.")
        intro.setWordWrap(True)
        lv.addWidget(intro)
        box = QtWidgets.QGroupBox("Decimation (before both filters)")
        bl = QtWidgets.QHBoxLayout(box)
        self.decim = QtWidgets.QComboBox()
        for k in range(1, filters.DECIMATE_MAX + 1):
            self.decim.addItem("none (100 Hz)" if k == 1 else f"by {k} ({100.0 / k:.3g} Hz)", k)
        self.decim.setToolTip(
            "Reduce the 100 Hz grid by k before filtering: zero-phase anti-alias low-pass (noise above the new "
            "Nyquist frequency is removed, not folded back), then every k-th sample. The filters then run on the "
            "coarser grid, so a window of N samples spans k times longer and the derivatives - above all the cart "
            "acceleration - are much less noisy. The records and the swing models use the lower rate too (faster "
            "fits); the joint model ignores it (its servo replica runs at the 100 Hz tick).")
        self.decim.currentIndexChanged.connect(lambda *_: self._changed())
        bl.addWidget(self.decim, 1)
        lv.addWidget(box)
        self.editors = {"theta": FilterEditor("Angle φ"), "s": FilterEditor("Cart position x")}
        for ed in self.editors.values():
            ed.changed.connect(self._changed)
            lv.addWidget(ed)
        b = QtWidgets.QPushButton("Same filter for x as for φ")
        b.clicked.connect(lambda: self.editors["s"].set_config(self.editors["theta"].config()))
        lv.addWidget(b)
        box = QtWidgets.QGroupBox("Settings as text (for the Identify forms, --filter)")
        bl = QtWidgets.QVBoxLayout(box)
        self.spec = QtWidgets.QLineEdit()
        self.spec.setToolTip("Both filters as one line. Copy it into the 'filter' field of an Identify form (or "
                             "--filter on the command line), or paste a line here and press Apply text.")
        self.spec.returnPressed.connect(self._apply_spec)
        bl.addWidget(self.spec)
        row = QtWidgets.QHBoxLayout()
        for text, slot, tip in (("Copy", self._copy_spec, "copy the line to the clipboard"),
                                ("Apply text", self._apply_spec, "set both editors from the line (e.g. pasted)"),
                                ("Use in Identify", self._use_spec,
                                 "put the line into the 'filter' field of both Identify forms and open the tab")):
            b = QtWidgets.QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            row.addWidget(b)
        bl.addLayout(row)
        self.cli = QtWidgets.QLabel()
        self.cli.setWordWrap(True)
        self.cli.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.cli.setStyleSheet(f"color: {MUTED}")
        bl.addWidget(self.cli)
        lv.addWidget(box)
        row = QtWidgets.QHBoxLayout()
        self.b_update = QtWidgets.QPushButton("Update plots")
        self.b_update.clicked.connect(self.update_plots)
        row.addWidget(self.b_update)
        self.auto = QtWidgets.QCheckBox("update automatically")
        self.auto.setToolTip("recompute after every change of a parameter")
        self.auto.toggled.connect(lambda on: on and self._changed())
        row.addWidget(self.auto)
        lv.addLayout(row)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setTextVisible(True)
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setFormat("")
        lv.addWidget(self.progress)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Revert to saved")
        b.clicked.connect(self._revert)
        row.addWidget(b)
        self.b_save = QtWidgets.QPushButton("Save for the analyses")
        self.b_save.setStyleSheet("font-weight: bold")
        self.b_save.clicked.connect(self._save)
        row.addWidget(self.b_save)
        lv.addLayout(row)
        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(QtCore.Qt.RichText)
        lv.addWidget(self.status)
        self.metrics = QtWidgets.QLabel()
        self.metrics.setWordWrap(True)
        self.metrics.setTextFormat(QtCore.Qt.RichText)
        lv.addWidget(self.metrics)
        lv.addStretch(1)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(left)
        split.addWidget(scroll)

        # ---- right: experiment and plots
        right = QtWidgets.QWidget()
        rv = QtWidgets.QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        r1 = QtWidgets.QHBoxLayout()
        r1.addWidget(QtWidgets.QLabel("Session"))
        self.session = QtWidgets.QComboBox()
        self.session.setMinimumWidth(220)
        self.session.currentIndexChanged.connect(self._session_changed)
        r1.addWidget(self.session)
        r1.addWidget(QtWidgets.QLabel("Experiment"))
        self.exp = QtWidgets.QComboBox()
        self.exp.setMinimumWidth(260)
        self.exp.currentIndexChanged.connect(lambda *_: self.update_plots())
        r1.addWidget(self.exp)
        self.raw = QtWidgets.QCheckBox("raw")
        self.raw.setChecked(True)
        self.raw.setToolTip("the recorded samples; derivatives as finite differences")
        self.cmp = QtWidgets.QCheckBox("saved filters")
        self.cmp.setChecked(True)
        self.cmp.setToolTip("the filters the analyses use now, for comparison (orange, dashed)")
        self.zoom = QtWidgets.QCheckBox("zoom to the start")
        for cb in (self.raw, self.cmp, self.zoom):
            cb.toggled.connect(self._draw)
            r1.addWidget(cb)
        r1.addStretch(1)
        rv.addLayout(r1)
        r2 = QtWidgets.QHBoxLayout()
        r2.addWidget(QtWidgets.QLabel("Show:"))
        self.checks = {}
        for key, lab, _ in PANELS:
            cb = QtWidgets.QCheckBox(lab)
            cb.setChecked(key in DEFAULT_PANELS)
            cb.toggled.connect(self._draw)
            self.checks[key] = cb
            r2.addWidget(cb)
        r2.addStretch(1)
        rv.addLayout(r2)
        self.plots = pg.GraphicsLayoutWidget()
        rv.addWidget(self.plots, 1)
        split.addWidget(right)
        split.setSizes([400, 1200])

        self._revert(update=False)
        self.refresh_sessions()

    # ------------------------------------------------------------------ configuration
    def current(self) -> dict:
        return filters.normalize_set({**{k: ed.config() for k, ed in self.editors.items()},
                                      "decimate": self.decim.currentData()})

    def set_config(self, cfg_set: dict, update: bool = True):
        st = filters.normalize_set(cfg_set)
        for k, ed in self.editors.items():
            ed.blockSignals(True)
            ed.set_config(st[k])
            ed.blockSignals(False)
        self.decim.blockSignals(True)
        self.decim.setCurrentIndex(self.decim.findData(filters.decimation(st)))
        self.decim.blockSignals(False)
        self._changed(update=update)

    def _copy_spec(self):
        QtWidgets.QApplication.clipboard().setText(self.spec.text())

    def _apply_spec(self):
        try:
            cfg = filters.parse_spec(self.spec.text())
        except ValueError as error:
            QtWidgets.QMessageBox.warning(self, "Filter text", str(error))
            return
        self.set_config(cfg)

    def _use_spec(self):
        self.use_in_identify.emit(filters.set_to_spec(self.current()))

    def _changed(self, update: bool = True):
        saved = filters.load_settings()
        cur = self.current()
        text = filters.set_to_spec(cur)
        if not self.spec.hasFocus():
            self.spec.setText(text)
        self.cli.setText(f'command line: --filter "{text}"')
        same = cur == saved
        lines = [f"<b>Analyses use:</b> {filters.describe_set(saved)}"]
        if not same:
            lines.append(f"<span style='color:#a35a00'><b>Not saved:</b> {filters.describe_set(cur)}</span>")
        if self.shown_cfg is not None and self.shown_cfg != cur:
            lines.append("<span style='color:#a35a00'>The plots show an earlier setting: <b>Update plots</b>.</span>")
        self.status.setText("<br>".join(lines))
        self.b_save.setEnabled(not same)
        self.b_update.setStyleSheet("font-weight: bold" if self.shown_cfg != cur else "")
        if update and self.auto.isChecked():
            self._auto_timer.start()

    def _revert(self, *_, update=True):
        self.set_config(filters.load_settings(), update=False)
        if update:
            self.update_plots()

    def _save(self):
        path = filters.save_settings(self.current())
        self.base_key = None                    # the saved filters changed: recompute the comparison
        self.saved.emit(self.current())
        self._changed(update=False)
        self.update_plots()
        self.status.setText(self.status.text() + f"<br><span style='color:{MUTED}'>saved to {path.name}</span>")

    # ------------------------------------------------------------------ data
    def refresh_sessions(self):
        cur = self.session.currentData()
        self.session.blockSignals(True)
        self.session.clear()
        for f in self.sessions():
            if experiment_files(f):
                self.session.addItem(f.name, str(f))
        i = self.session.findData(cur) if cur else -1
        self.session.setCurrentIndex(i if i >= 0 else (0 if self.session.count() else -1))
        self.session.blockSignals(False)
        self._session_changed()

    def showEvent(self, ev):
        super().showEvent(ev)
        if not self.session.count():
            self.refresh_sessions()

    def _session_changed(self, *_):
        folder = self.session.currentData()
        self.exp.blockSignals(True)
        cur = self.exp.currentText()
        self.exp.clear()
        items = experiment_files(Path(folder)) if folder else []
        for f, meta in items:
            self.exp.addItem(f"{f.stem}  ({meta['spec'].get('split', '')})", str(f))
        i = self.exp.findText(cur)
        if i < 0:       # prefer a swing record
            i = next((k for k, (f, meta) in enumerate(items) if meta["spec"].get("split") == "id"), 0)
        self.exp.setCurrentIndex(i if items else -1)
        self.exp.blockSignals(False)
        self.update_plots()

    # ------------------------------------------------------------------ background computation
    def update_plots(self):
        f = self.exp.currentData()
        if not f:
            self.base = self.cur = None
            self._draw()
            return
        self.rid += 1
        rid, cfg, saved = self.rid, self.current(), filters.load_settings()
        key = (f, json.dumps(saved, sort_keys=True))
        base = self.base if key == self.base_key else None

        def work(report):
            steps = (0 if base is not None else 1) + 2
            i = 0
            b = base
            if b is None:
                report(i, steps, "loading the experiment, saved filters")
                meta = json.loads(Path(f).read_text(encoding="utf-8"))
                data = dict(np.load(Path(f).with_suffix(".npz")))
                b = derive(meta, data, PrepConfig(filter=saved))
                i += 1
            dt = b["filter"]["dt"]
            out, ms = {}, {}
            if filters.decimation(cfg) != filters.decimation(saved):    # another grid: decimate and filter anew
                report(i, steps, f"decimating and filtering: {filters.describe_set(cfg)}")
                t0 = time.perf_counter()
                full = b["full"]
                out = filter_grid(full["t"], full["th"], full["s"], full["dt"], cfg, full["phase"])
                ms["theta"] = ms["s"] = (time.perf_counter() - t0) * 1e3 / 2
                i += 2
            else:
                out = {"t": b["t"], "th_grid": b["th_grid"], "dt": dt}
                for sig, x, label in (("theta", np.radians(b["th_grid"]), "angle φ"),
                                      ("s", b["s_grid"], "position x")):
                    report(i, steps, f"filtering the {label}: {filters.FILTERS[cfg[sig]['kind']].title}")
                    t0 = time.perf_counter()
                    if cfg[sig] == saved[sig]:      # the saved filter's output is already there
                        keys = ("theta", "omega", "alpha") if sig == "theta" else ("s", "v", "a")
                        out.update({k: b[k] for k in keys})
                    else:
                        out.update(filtered_signal(x, dt, cfg[sig], sig))
                    ms[sig] = (time.perf_counter() - t0) * 1e3
                    i += 1
            report(steps, steps, "drawing")
            return {"base": b, "key": key, "cur": out, "cfg": cfg, "ms": ms}

        job = _Job(rid, work)
        job.signals.progress.connect(self._on_progress)
        job.signals.done.connect(self._on_done)
        job.signals.failed.connect(self._on_failed)
        self._jobs[rid] = job
        self.progress.setRange(0, 3)
        self.progress.setValue(0)
        self.progress.setFormat("queued")
        self.pool.start(job)

    def _on_progress(self, rid, i, n, label):
        if rid != self.rid:
            return
        self.progress.setRange(0, n)
        self.progress.setValue(i)
        self.progress.setFormat(f"{label}  (%p%)")

    def _on_done(self, rid, res):
        self._jobs.pop(rid, None)
        if rid != self.rid:                  # a newer request is running
            return
        self.base, self.base_key, self.cur, self.shown_cfg = res["base"], res["key"], res["cur"], res["cfg"]
        self.ms = res["ms"]
        self._draw()
        self.progress.setValue(self.progress.maximum())
        self.progress.setFormat(f"done: angle {self.ms['theta']:.0f} ms, position {self.ms['s']:.0f} ms")
        self._changed(update=False)

    def _on_failed(self, rid, message):
        self._jobs.pop(rid, None)
        if rid == self.rid:
            self.progress.setFormat("failed")
            self.metrics.setText(f"<span style='color:#7a0000'>{message}</span>")

    def wait(self, msecs: int = 30000) -> bool:
        """Wait for the background computation and deliver its result (tests, scripts)."""
        ok = self.pool.waitForDone(msecs)
        QtCore.QCoreApplication.processEvents()
        return ok

    # ------------------------------------------------------------------ plots
    def _draw(self, *_):
        self.plots.clear()
        d, cur = self.base, self.cur
        if d is None or cur is None:
            self.metrics.setText("")
            return
        saved = filters.load_settings()
        cfg = self.shown_cfg or self.current()
        cur = dict(cur)
        cur["resid"] = cur["th_grid"] - cur["theta"]
        ref = None
        if self.cmp.isChecked() and cfg != saved:
            ref = {k: d[k] for k in ("theta", "omega", "alpha", "s", "v", "a")}
            ref["resid"] = d["th_grid"] - ref["theta"]
        other_grid = filters.decimation(cfg) != filters.decimation(saved)
        differs = {"theta": other_grid or cfg["theta"] != saved["theta"], "s": other_grid or cfg["s"] != saved["s"]}
        t, tc = d["t"], cur["t"]
        k = slice(25, -25) if len(tc) > 100 else slice(None)
        r = cur["resid"][k]
        q = ENCODER_STEP_DEG / math.sqrt(12.0)
        self.metrics.setText(
            f"<b>On this experiment</b> (grid {cur['dt']:g} s)<br>"
            f"angle residual θ − θ̂: RMS {np.sqrt(np.mean(r ** 2)):.4f}° (quantisation noise of one encoder step "
            f"{q:.4f}°), max {np.max(np.abs(r)):.3f}°<br>"
            f"peak |ω| {np.max(np.abs(cur['omega'][k])):.3f} rad/s, peak |θ''| {np.max(np.abs(cur['alpha'][k])):.2f} "
            f"rad/s²<br>peak |x'| {np.max(np.abs(cur['v'][k])):.3f} m/s, peak |a| {np.max(np.abs(cur['a'][k])):.3f} m/s²"
            + ("" if ref is None else
               f"<br><span style='color:{SAVED}'>saved filters: angle residual RMS "
               f"{np.sqrt(np.mean(ref['resid'][k] ** 2)):.4f}°, peak |a| {np.max(np.abs(ref['a'][k])):.3f} m/s²</span>"))
        shown = [(key, lab, sig) for key, lab, sig in PANELS if self.checks[key].isChecked()]
        first = None
        for i, (key, lab, sig) in enumerate(shown):
            p = self.plots.addPlot(row=i, col=0)
            p.showGrid(x=True, y=True, alpha=0.15)
            p.getAxis("left").setWidth(62)
            p.getAxis("left").enableAutoSIPrefix(False)
            p.setLabel("left", lab)
            if i == 0:
                p.addLegend(offset=(-10, 5))
            if i < len(shown) - 1:
                p.getAxis("bottom").setStyle(showValues=False)
            else:
                p.setLabel("bottom", "t [s] from the first sample")
            raw = d["raw"].get(key)
            if self.raw.isChecked() and raw is not None:
                p.plot(d["raw"]["t"], raw, pen=pg.mkPen(RAW, width=1.0), name="raw" if i == 0 else None)
            if ref is not None and differs[sig]:
                p.plot(t, ref[key], pen=pg.mkPen(SAVED, width=1.3, style=QtCore.Qt.DashLine),
                       name="saved filter" if i == 0 else None)
            p.plot(tc, cur[key], pen=pg.mkPen(BLUE, width=1.6), name="this filter" if i == 0 else None)
            if key in ("omega", "alpha", "v", "a", "resid") and self.raw.isChecked():
                lo, hi = np.nanpercentile(cur[key][k], [0.5, 99.5])
                if key == "resid":
                    lo, hi = min(lo, -2 * q), max(hi, 2 * q)
                if hi - lo > 1e-9:
                    pad = 0.25 * (hi - lo)
                    p.setYRange(lo - pad, hi + pad, padding=0)
            if key in ("theta", "resid"):
                p.addItem(pg.InfiniteLine(pos=0.0, angle=0, pen=pg.mkPen(MUTED, width=0.8)))
            if d["t_start"] is not None:
                p.addItem(pg.InfiniteLine(pos=d["t_start"], angle=90, pen=pg.mkPen(BLUE, width=1.0)))
            if first is None:
                first = p
            else:
                p.setXLink(first)
        if first is not None:
            if self.zoom.isChecked() and d["t_start"] is not None:
                first.setXRange(max(0.0, d["t_start"] - 1.5), min(float(t[-1]), d["t_start"] + 6.0), padding=0.01)
            else:
                first.setXRange(0.0, float(t[-1]), padding=0.01)
