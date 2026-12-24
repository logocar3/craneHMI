"""Operator GUI for the identification experiments (PySide6 + pyqtgraph).

The rig runs in its own process (``ProcessRig``); this window sends commands, shows the live
signals, guides the operator through each experiment (big instruction panel), and lets the
operator confirm or correct the automatically suggested release instant of the last record.
STOP (button, Esc, Space) always writes 0 V.

The heartbeat is sent from the GUI thread on purpose: it tells the rig that STOP would be served. So nothing slow may
run in this thread while the rig moves: experiments are planned and files written by the runner's worker threads
(``Runner(background=True)``), results are loaded when no experiment runs, the plots are redrawn at a lower rate than
the telemetry is read, and a pause of the thread above ``STALL_S`` is logged.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from .experiments import COL, Runner, initial_angle, load_protocol
from .hw import CHAT_SAC_ROOT, IGOR_ROOT, resolve_config_path
from .rig import MODES, ProcessRig
from .settings import RUNS_DIR, Calibration, load_settings, save_settings
from .dataset import ANALYSIS_DIR, PARAMETERS, analysis_dir, data_folder, latest_run, recording_parameters
from .results_viewer import ResultsViewer, default_roots
from .settings_form import SettingsForm
from .hardware_form import HardwareConfigForm, read_config, set_hoist_reference
from .plot_popout import enable as _enable_plot_popout

_enable_plot_popout()   # 'Open in a new window' in the right-click menu of every plot

DEG = 180.0 / math.pi
COLORS = {"idle": ("#f2f2f2", "#1f1f1f"), "action": ("#fff1c2", "#5a3d00"), "go": ("#bff0c8", "#0b4d1b"),
          "measure": ("#cfe3fb", "#0e3a73"), "busy": ("#e6e6e6", "#1f1f1f"), "ok": ("#dcf5e0", "#0b4d1b"),
          "fault": ("#ffd0d0", "#7a0000")}
WINDOW_S = 30.0
PLOT_INTERVAL_S = 0.08         # live plots at about 12 Hz (telemetry and instructions follow every tick)
STALL_S = 0.4                  # a longer pause of the GUI thread is logged (heartbeat timeout: 1 s)


class InstructionPanel(QtWidgets.QFrame):
    def __init__(self):
        super().__init__()
        self.setFrameShape(QtWidgets.QFrame.StyledPanel)
        lay = QtWidgets.QVBoxLayout(self)
        self.title = QtWidgets.QLabel("Not connected")
        self.title.setWordWrap(True)
        f = self.title.font()
        f.setPointSize(24)
        f.setBold(True)
        self.title.setFont(f)
        self.text = QtWidgets.QLabel("")
        self.text.setWordWrap(True)
        f2 = self.text.font()
        f2.setPointSize(14)
        self.text.setFont(f2)
        self.value = QtWidgets.QLabel("")
        f3 = self.value.font()
        f3.setPointSize(44)
        f3.setBold(True)
        self.value.setFont(f3)
        self.value.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        top = QtWidgets.QHBoxLayout()
        left = QtWidgets.QVBoxLayout()
        left.addWidget(self.title)
        left.addWidget(self.text)
        top.addLayout(left, 3)
        top.addWidget(self.value, 1)
        lay.addLayout(top)
        self.setMinimumHeight(220)
        self._last = None

    def show_instruction(self, ins: dict):
        key = (ins.get("title"), ins.get("text"), ins.get("color"), ins.get("value"))
        if key == self._last:
            return
        self._last = key
        bg, fg = COLORS.get(ins.get("color", "idle"), COLORS["idle"])
        self.setStyleSheet(f"QFrame {{ background: {bg}; border-radius: 8px; }} QLabel {{ color: {fg}; }}")
        self.title.setText(ins.get("title", ""))
        self.text.setText(ins.get("text", ""))
        self.value.setText(ins.get("value", ""))


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, settings_path: Path | None = None):
        super().__init__()
        self.setWindowTitle("Gantry crane identification - igor_ident")
        settings_warnings: list[str] = []
        self.settings = load_settings(settings_path, settings_warnings)
        self.settings_path = settings_path
        self.cal = Calibration()
        self.protocol = load_protocol()
        self.rig: ProcessRig | None = None
        self.runner: Runner | None = None
        self.session_dir: Path | None = None
        self.buf = np.zeros((0, len(COL)))
        self.status: dict = {}
        self.last_hb = 0.0
        self._last_tick: float | None = None
        self._plot_t = 0.0
        self._results_pending = False
        self.proc: QtCore.QProcess | None = None
        self._build()
        self.log(f"CHAT_SAC code: {CHAT_SAC_ROOT}")
        stamp = IGOR_ROOT / "DEPLOYED.json"
        if stamp.is_file():
            try:
                d = json.loads(stamp.read_text(encoding="utf-8"))
                self.log(f"Deployed {d.get('deployed')}: igor_ident {d.get('igor_ident_commit') or '?'}, "
                         f"CHAT_SAC {d.get('chat_sac_commit') or '?'}")
            except (OSError, ValueError):
                pass
        for warning in settings_warnings:
            self.log(f"WARNING: {warning}")
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(33)
        self._refresh_calibration()
        self._refresh_tree()

    # ------------------------------------------------------------------ layout
    def _build(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)
        bar = QtWidgets.QHBoxLayout()
        self.backend = QtWidgets.QComboBox()
        self.backend.addItems(["sim", "pokeys"])
        self.backend.setCurrentText(self.settings.get("backend", "sim"))
        self.backend.setToolTip("sim: CHAT_SAC PS600 simulator with end stops and an emulated operator; "
                                "pokeys: the rig through the CHAT_SAC hardware configuration")
        self.cfg_label = QtWidgets.QLabel(str(resolve_config_path(self.settings["hardware_config"]).name))
        self.cfg_label.setToolTip(str(resolve_config_path(self.settings["hardware_config"])))
        b_cfg = QtWidgets.QPushButton("Hardware config…")
        b_cfg.clicked.connect(self._choose_config)
        self.b_connect = QtWidgets.QPushButton("Connect")
        self.b_connect.clicked.connect(self._connect)
        self.b_disconnect = QtWidgets.QPushButton("Disconnect")
        self.b_disconnect.clicked.connect(self._disconnect)
        self.b_reset = QtWidgets.QPushButton("Reset fault")
        self.b_reset.clicked.connect(lambda: self._send({"op": "reset_fault"}))
        self.b_stop = QtWidgets.QPushButton("STOP")
        self.b_stop.setMinimumSize(140, 48)
        self.b_stop.setStyleSheet("QPushButton { background: #d32f2f; color: white; font-size: 20px; font-weight: bold;"
                                  " border-radius: 6px; } QPushButton:pressed { background: #8e0000; }")
        self.b_stop.clicked.connect(self._stop)
        for key in (QtCore.Qt.Key_Escape, QtCore.Qt.Key_Space):
            sc = QtGui.QShortcut(QtGui.QKeySequence(key), self)
            sc.setContext(QtCore.Qt.ApplicationShortcut)
            sc.activated.connect(self._stop)
        self.status_label = QtWidgets.QLabel("disconnected")
        self.status_label.setMinimumWidth(420)
        for w in (QtWidgets.QLabel("Backend"), self.backend, self.cfg_label, b_cfg, self.b_connect, self.b_disconnect,
                  self.b_reset):
            bar.addWidget(w)
        bar.addStretch(1)
        bar.addWidget(self.status_label)
        bar.addWidget(self.b_stop)
        root.addLayout(bar)

        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        root.addWidget(split, 1)
        pg.setConfigOptions(antialias=True, background="w", foreground="#404040")
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self._tab_setup(), "1  Rail && pendulum")
        self.tabs.addTab(self._tab_experiments(), "2  Experiments")
        self.tabs.addTab(self._tab_analysis(), "3  Analysis")
        self.results_view = ResultsViewer(default_roots())
        self.tabs.addTab(self.results_view, "4  Results")
        self.tabs.addTab(self._tab_hardware(), "Hardware")
        self.tabs.addTab(self._tab_settings(), "Settings")
        split.addWidget(self.tabs)
        right = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(right)
        self.panel = InstructionPanel()
        rl.addWidget(self.panel)
        self.plot_theta = pg.PlotWidget(title="Swing angle θ (deg)")
        self.plot_s = pg.PlotWidget(title="Rail position s (m): measured / reference")
        self.plot_u = pg.PlotWidget(title="Command (V)")
        for p in (self.plot_theta, self.plot_s, self.plot_u):
            p.showGrid(x=True, y=True, alpha=0.25)
        self.plot_s.setXLink(self.plot_theta)
        self.plot_u.setXLink(self.plot_theta)
        # 1 px lines: wider antialiased ones take three times as long to draw (42 instead of 14 ms per redraw)
        self.c_theta = self.plot_theta.plot(pen=pg.mkPen("#257de0", width=1))
        self.c_s = self.plot_s.plot(pen=pg.mkPen("#7a7a7a", width=1))
        self.c_sref = self.plot_s.plot(pen=pg.mkPen("#f47230", width=1, style=QtCore.Qt.DashLine))
        self.c_u = self.plot_u.plot(pen=pg.mkPen("#6a4ce2", width=1))
        rl.addWidget(self.plot_theta, 3)
        rl.addWidget(self.plot_s, 2)
        rl.addWidget(self.plot_u, 1)
        # last record review
        box = QtWidgets.QGroupBox("Last record - drag the green line to correct the release instant")
        bl = QtWidgets.QVBoxLayout(box)
        self.plot_last = pg.PlotWidget()
        self.plot_last.showGrid(x=True, y=True, alpha=0.25)
        self.c_last = self.plot_last.plot(pen=pg.mkPen("#257de0", width=1.5))
        self.rel_line = pg.InfiniteLine(angle=90, movable=True, pen=pg.mkPen("#008a17", width=2))
        self.det_line = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen("#f47230", width=1,
                                                                               style=QtCore.Qt.DashLine))
        self.plot_last.addItem(self.rel_line)
        self.plot_last.addItem(self.det_line)
        bl.addWidget(self.plot_last)
        row = QtWidgets.QHBoxLayout()
        self.last_info = QtWidgets.QLabel("")
        b_acc = QtWidgets.QPushButton("Accept release at the green line")
        b_acc.clicked.connect(self._accept_release)
        b_zoom = QtWidgets.QPushButton("Zoom to release")
        b_zoom.clicked.connect(self._zoom_release)
        row.addWidget(self.last_info, 1)
        row.addWidget(b_zoom)
        row.addWidget(b_acc)
        bl.addLayout(row)
        rl.addWidget(box, 2)
        split.addWidget(right)
        split.setSizes([520, 900])
        self.log_box = QtWidgets.QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumBlockCount(3000)
        self.log_box.setMaximumHeight(140)
        root.addWidget(self.log_box)
        self.resize(1600, 1000)

    def _cable_box(self) -> QtWidgets.QGroupBox:
        """Manual cable moves and the cable-length measurement (hardware configuration, section hoist)."""
        g = QtWidgets.QGroupBox("Cable (pendulum length)")
        grid = QtWidgets.QGridLayout(g)
        note = QtWidgets.QLabel("Set the cable before the sequence: the experiments never move it; its measured "
                                "length is saved with every experiment. Configure the hoist (sensor, scale, sign, "
                                "output channel, limits) in the Hardware tab.")
        note.setWordWrap(True)
        grid.addWidget(note, 0, 0, 1, 4)
        self.cable_label = QtWidgets.QLabel("cable: not connected")
        self.cable_label.setStyleSheet("font-family: Consolas; font-size: 13px")
        grid.addWidget(self.cable_label, 1, 0, 1, 4)
        grid.addWidget(QtWidgets.QLabel("Voltage"), 2, 0)
        self.cable_volts = QtWidgets.QDoubleSpinBox()
        self.cable_volts.setRange(0.05, 10.0)
        self.cable_volts.setValue(1.0)
        self.cable_volts.setSingleStep(0.1)
        self.cable_volts.setSuffix(" V")
        self.cable_volts.setToolTip("At most hoist.manual_max_voltage")
        grid.addWidget(self.cable_volts, 2, 1)
        grid.addWidget(QtWidgets.QLabel("For"), 2, 2)
        self.cable_duration = QtWidgets.QDoubleSpinBox()
        self.cable_duration.setRange(0.05, 60.0)
        self.cable_duration.setValue(0.5)
        self.cable_duration.setSingleStep(0.1)
        self.cable_duration.setSuffix(" s")
        self.cable_duration.setToolTip("At most safety.max_manual_duration_s of the hardware configuration")
        grid.addWidget(self.cable_duration, 2, 3)
        self.cable_buttons = []
        for col, (text, sign) in enumerate((("longer", 1.0), ("shorter", -1.0))):
            send = QtWidgets.QPushButton(f"Send: {text}")
            send.setToolTip("Drive the cable for the time above (rig idle only)")
            send.clicked.connect(lambda _=False, k=sign: self._send_cable(k, self.cable_duration.value()))
            hold = QtWidgets.QPushButton(f"Hold: {text}")
            hold.setToolTip("Drives the cable while pressed; 0 V on release")
            hold.pressed.connect(lambda k=sign: self._send_cable(k, self._max_manual_s()))
            hold.released.connect(lambda: self._send({"op": "hoist_stop", "reason": "button released"}))
            grid.addWidget(send, 3, 2 * col, 1, 2)
            grid.addWidget(hold, 4, 2 * col, 1, 2)
            self.cable_buttons += [send, hold]
        grid.addWidget(QtWidgets.QLabel("Measured length"), 5, 0)
        self.cable_measured = QtWidgets.QDoubleSpinBox()
        self.cable_measured.setRange(0.0, 10.0)
        self.cable_measured.setDecimals(4)
        self.cable_measured.setSingleStep(0.001)
        self.cable_measured.setSuffix(" m")
        self.cable_measured.setToolTip("Measure the cable (pivot to load) and enter it here")
        grid.addWidget(self.cable_measured, 5, 1)
        b = QtWidgets.QPushButton("Set cable length")
        b.setToolTip("The cable is this long now: stores the reference (hoist.ref_counts, ref_length_m) in the "
                     "hardware configuration file")
        b.clicked.connect(lambda: self._send({"op": "set_hoist_length", "length_m": self.cable_measured.value()}))
        grid.addWidget(b, 5, 2, 1, 2)
        self.cable_buttons.append(b)
        # live length and the coefficient check: tape measurements against the configured counts -> metres line
        self.plot_cable = pg.PlotWidget(title="Cable length (m), last 30 s", background="w")
        self.plot_cable_cal = pg.PlotWidget(title="Check: length (m) vs raw counts", background="w")
        for p in (self.plot_cable, self.plot_cable_cal):
            p.showGrid(x=True, y=True, alpha=0.25)
            p.setMinimumHeight(180)
        self.plot_cable_cal.setLabel("bottom", "raw counts")
        self.plot_cable_cal.addLegend(offset=(5, 5))
        self.c_cable = self.plot_cable.plot(pen=pg.mkPen("#008a17", width=2))
        self.c_cal_cfg = self.plot_cable_cal.plot(pen=pg.mkPen("#7a7a7a", width=2), name="configured")
        self.c_cal_fit = self.plot_cable_cal.plot(pen=pg.mkPen("#f47230", width=1.5, style=QtCore.Qt.DashLine),
                                                  name="fit to tape")
        self.c_cal_pts = self.plot_cable_cal.plot(pen=None, symbol="o", symbolSize=9, symbolBrush="#257de0",
                                                  name="tape")
        self.c_cal_now = self.plot_cable_cal.plot(pen=None, symbol="+", symbolSize=14, symbolPen="#008a17",
                                                  name="now")
        grid.addWidget(self.plot_cable, 6, 0, 1, 2)
        grid.addWidget(self.plot_cable_cal, 6, 2, 1, 2)
        b_add = QtWidgets.QPushButton("Add check point")
        b_add.setToolTip("Measure the cable with a tape, enter it in 'Measured length', then add the point. Move the "
                         "cable and repeat: two or more points far apart show if meters_per_count and sign are right.")
        b_add.clicked.connect(self._add_cable_point)
        b_clear = QtWidgets.QPushButton("Clear points")
        b_clear.clicked.connect(self._clear_cable_points)
        self.b_cable_apply = QtWidgets.QPushButton("Put fit in Hardware tab")
        self.b_cable_apply.setToolTip("Fill hoist.sign, meters_per_count, ref_counts and ref_length_m in the Hardware "
                                      "tab from the fit (not saved: check them there and press Save, then reconnect)")
        self.b_cable_apply.clicked.connect(self._apply_cable_fit)
        self.b_cable_apply.setEnabled(False)
        grid.addWidget(b_add, 7, 0, 1, 2)
        grid.addWidget(b_clear, 7, 2)
        grid.addWidget(self.b_cable_apply, 7, 3)
        self.cable_check = QtWidgets.QLabel("Check: no points yet.")
        self.cable_check.setStyleSheet("font-family: Consolas; font-size: 12px")
        self.cable_check.setWordWrap(True)
        self.cable_check.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        grid.addWidget(self.cable_check, 8, 0, 1, 4)
        self.cable_buttons.append(b_add)
        self.cable_points: list[dict] = []
        self._cable_fit: dict | None = None
        for w in self.cable_buttons:
            w.setEnabled(False)
        return g

    # -- cable coefficient check ------------------------------------------------------------------------------
    def _hoist_coeffs(self) -> dict | None:
        h = (self.status or {}).get("hoist") or {}
        if "meters_per_count" not in h:
            return None
        return {k: h[k] for k in ("meters_per_count", "sign", "ref_counts", "ref_length_m")}

    def _add_cable_point(self):
        raw = (self.status or {}).get("cable_raw")
        if raw is None:
            self.log("Cable check: no raw cable reading (connect, hoist enabled)")
            return
        tape = float(self.cable_measured.value())
        self.cable_points.append({"raw": int(raw), "tape": tape, "computed": (self.status or {}).get("cable")})
        self.log(f"Cable check point {len(self.cable_points)}: tape {tape:.4f} m at raw {int(raw):,}")
        self._update_cable_check()

    def _clear_cable_points(self):
        self.cable_points = []
        self._update_cable_check()

    def _update_cable_check(self):
        """Redraw the check plot and describe how well the configured coefficients match the tape."""
        pts = self.cable_points
        cfg = self._hoist_coeffs()
        raw_now = (self.status or {}).get("cable_raw")
        len_now = (self.status or {}).get("cable")
        xs = [p["raw"] for p in pts] + ([raw_now] if raw_now is not None else [])
        self.c_cal_pts.setData([p["raw"] for p in pts], [p["tape"] for p in pts])
        self.c_cal_now.setData([raw_now] if raw_now is not None and len_now is not None else [],
                               [len_now] if raw_now is not None and len_now is not None else [])
        lines = []
        if xs and cfg:
            lo, hi = min(xs), max(xs)
            pad = max(1.0, 0.1 * (hi - lo))
            gx = np.array([lo - pad, hi + pad], dtype=float)
            slope_cfg = cfg["sign"] * cfg["meters_per_count"]
            self.c_cal_cfg.setData(gx, cfg["ref_length_m"] + slope_cfg * (gx - cfg["ref_counts"]))
            lines.append(f"configured: sign {cfg['sign']:+d}, meters_per_count {cfg['meters_per_count']:.6g}, "
                         f"ref {cfg['ref_counts']:,} counts = {cfg['ref_length_m']:.4f} m")
            if pts:
                err = [1000 * (cfg["ref_length_m"] + slope_cfg * (p["raw"] - cfg["ref_counts"]) - p["tape"])
                       for p in pts]
                lines.append("configured - tape [mm]: " + ", ".join(f"{e:+.1f}" for e in err)
                             + f"   (rms {math.sqrt(sum(e * e for e in err) / len(err)):.1f} mm)")
        else:
            self.c_cal_cfg.setData([], [])
        self._cable_fit = None
        raws = np.array([p["raw"] for p in pts], dtype=float)
        if len(pts) >= 2 and np.ptp(raws) > 0:
            tapes = np.array([p["tape"] for p in pts])
            a, b = np.polyfit(raws, tapes, 1)
            resid = 1000 * (a * raws + b - tapes)
            gx = np.array([raws.min(), raws.max()])
            self.c_cal_fit.setData(gx, a * gx + b)
            ref = int(raws[-1])
            self._cable_fit = {"sign": 1 if a >= 0 else -1, "meters_per_count": float(f"{abs(a):.6g}"), "ref_counts": ref,
                               "ref_length_m": round(float(a * ref + b), 6)}
            f = self._cable_fit
            text = (f"fit to tape:  sign {f['sign']:+d}, meters_per_count {f['meters_per_count']:.6g}"
                    + (f"   (rms residual {math.sqrt(np.mean(resid ** 2)):.1f} mm)" if len(pts) > 2 else ""))
            if cfg:
                if f["sign"] != cfg["sign"]:
                    text += "\n  -> SIGN IS WRONG: the length goes the other way than configured"
                if cfg["meters_per_count"] > 0:
                    rel = 100 * (f["meters_per_count"] - cfg["meters_per_count"]) / cfg["meters_per_count"]
                    text += f"\n  -> meters_per_count {'OK' if abs(rel) < 1 else 'off'}: fit is {rel:+.2f} % vs configured"
            lines.append(text)
        else:
            self.c_cal_fit.setData([], [])
            lines.append("Add points at two or more cable lengths (far apart) to check meters_per_count and sign;"
                         " one point checks only the offset ('Set cable length' fixes that).")
        self.cable_check.setText("\n".join(lines))
        self.b_cable_apply.setEnabled(self._cable_fit is not None)

    def _apply_cable_fit(self):
        if not self._cable_fit:
            return
        missing = self.hw_form.edit_values("hoist", self._cable_fit)
        if missing:
            self.log(f"Cable fit: the Hardware tab has no {', '.join(missing)} (older CHAT_SAC?)")
        self.log("Cable fit put in the Hardware tab (" + ", ".join(f"{k}={v}" for k, v in self._cable_fit.items())
                 + "): review it there, press Save, then Disconnect/Connect.")

    def _max_manual_s(self) -> float:
        try:
            return float(read_config(resolve_config_path(self.settings["hardware_config"])).safety.max_manual_duration_s)
        except Exception:                   # noqa: BLE001 - a broken file: the rig refuses anyway
            return 5.0

    def _send_cable(self, sign: float, duration: float):
        self._send({"op": "hoist", "volts": sign * self.cable_volts.value(), "duration_s": duration})

    def _show_cable(self, status: dict):
        hoist = status.get("hoist")
        connected = self.rig is not None and status.get("mode") not in (None, "disconnected")
        if not connected:
            text = "cable: not connected"
        elif not hoist:
            text = "cable: no hoist in the hardware configuration (Hardware tab, hoist.enabled)"
        else:
            length = status.get("cable")
            text = "cable: no measurement" if length is None else f"cable length {length:.4f} m"
            if status.get("cable_raw") is not None:
                text += f"   (raw {status['cable_raw']:,})"
            if hoist.get("moving"):
                text += f"   moving {hoist.get('volts', 0.0):+.2f} V"
            if length is not None and not hoist["min_length_m"] <= length <= hoist["max_length_m"]:
                text += f"   outside {hoist['min_length_m']:g}..{hoist['max_length_m']:g} m"
            self.cable_volts.setMaximum(max(0.05, float(hoist.get("manual_max_voltage", 3.0))))
        self.cable_label.setText(text)
        ok = bool(connected and hoist and status.get("mode") == "idle")
        for w in self.cable_buttons:
            w.setEnabled(ok)

    def _tab_hardware(self):
        self.hw_form = HardwareConfigForm(resolve_config_path(self.settings["hardware_config"]),
                                          on_open=self._choose_config)
        self.hw_form.saved.connect(lambda path: self.log(f"Hardware configuration saved to {path}; "
                                                         "the rig uses it from the next Connect."))
        return self.hw_form

    def _tab_setup(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        g = QtWidgets.QGroupBox("Rail calibration (no limit switches, incremental encoder)")
        gl = QtWidgets.QVBoxLayout(g)
        self.cal_label = QtWidgets.QLabel("")
        self.cal_label.setWordWrap(True)
        gl.addWidget(self.cal_label)
        for text, name, tip in (
                ("Full rail calibration (both end stops)", "rail_full",
                 "Creeps to the -x end stop (s = 0), then to the +x end stop (s = L); saves L as the new default"),
                ("Home left end only (use saved length)", "rail_left",
                 "Creeps to the -x end stop and uses the saved rail length; for every new session"),
                ("Go to centre", "center", ""),
                ("Direction check (sign + breakaway voltage)", "direction_check",
                 "Open-loop voltage ramps + and − until the cart moves 2 mm: checks that +V moves the encoder "
                 "toward +x and measures the breakaway voltage (homing.max_voltage must be well above it). "
                 "Run it once after connecting a new setup, before the first homing.")):
            b = QtWidgets.QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, n=name: self._procedure(n))
            gl.addWidget(b)
        jog = QtWidgets.QHBoxLayout()
        for d in (-0.05, -0.01, 0.01, 0.05):
            b = QtWidgets.QPushButton(f"{d * 100:+.0f} cm")
            b.clicked.connect(lambda _=False, d=d: self._send({"op": "program", "tag": "jog", "segments": [
                {"kind": "move", "target": d, "relative": True, "speed": 0.05, "accel": 0.2, "label": "jog"}]}))
            jog.addWidget(b)
        gl.addLayout(jog)
        mv = QtWidgets.QHBoxLayout()
        self.move_to = QtWidgets.QDoubleSpinBox()
        self.move_to.setRange(0.0, 3.0)
        self.move_to.setDecimals(3)
        self.move_to.setSingleStep(0.01)
        self.move_to.setSuffix(" m")
        b = QtWidgets.QPushButton("Move to s")
        b.clicked.connect(lambda: self._send({"op": "program", "tag": "move", "segments": [
            {"kind": "move", "target": self.move_to.value(), "label": "move"}]}))
        mv.addWidget(self.move_to)
        mv.addWidget(b)
        gl.addLayout(mv)
        lay.addWidget(g)
        g2 = QtWidgets.QGroupBox("Pendulum")
        g2l = QtWidgets.QVBoxLayout(g2)
        b = QtWidgets.QPushButton("Pendulum zero (pole hanging at rest)")
        b.clicked.connect(lambda: self._procedure("pole_zero"))
        g2l.addWidget(b)
        g2l.addWidget(QtWidgets.QLabel("Sign check: push the pendulum tip toward +s (away from the s = 0 end stop):\n"
                                       "θ must become positive. Otherwise tick the box and reconnect."))
        self.flip = QtWidgets.QCheckBox("Invert θ sign (settings.theta_sign = -1)")
        self.flip.setChecked(float(self.settings.get("theta_sign", 1)) < 0)
        self.flip.toggled.connect(self._flip_sign)
        g2l.addWidget(self.flip)
        lay.addWidget(g2)
        lay.addWidget(self._cable_box())
        g3 = QtWidgets.QGroupBox("Simulation")
        g3l = QtWidgets.QVBoxLayout(g3)
        self.sim_op = QtWidgets.QCheckBox("Emulate the operator in simulation (stop, set angle, release)")
        self.sim_op.setChecked(bool(self.settings["sim"].get("auto_operator", True)))
        self.sim_op.toggled.connect(lambda v: setattr(self.runner, "sim_operator", v and self._backend() == "sim")
                                    if self.runner else None)
        g3l.addWidget(self.sim_op)
        lay.addWidget(g3)
        lay.addStretch(1)
        scroll = QtWidgets.QScrollArea()      # the cable plots need room: scroll rather than squeeze
        scroll.setWidgetResizable(True)
        scroll.setWidget(w)
        return scroll

    def _tab_experiments(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        srow = QtWidgets.QHBoxLayout()
        self.session_label = QtWidgets.QLabel("Session: new (created at start)")
        b_new = QtWidgets.QPushButton("New session")
        b_new.clicked.connect(self._new_session)
        b_cont = QtWidgets.QPushButton("Continue session…")
        b_cont.setToolTip("Choose an existing session folder: already recorded runs are skipped")
        b_cont.clicked.connect(self._continue_session)
        b_prot = QtWidgets.QPushButton("Protocol…")
        b_prot.clicked.connect(self._choose_protocol)
        srow.addWidget(self.session_label, 1)
        for b in (b_new, b_cont, b_prot):
            srow.addWidget(b)
        lay.addLayout(srow)
        prow = QtWidgets.QHBoxLayout()
        self.param_edit: dict[str, QtWidgets.QDoubleSpinBox] = {}
        for key, text, decimals, step, top, tip in (
                ("load_mass_kg", "Mass", 3, 0.05, 1000.0, "Load mass."),
                ("cable_length_m", "Length", 4, 0.005, 10.0,
                 "Length from the pivot to the load. Not set: the length the hoist sensor measures, if there is one.")):
            e = QtWidgets.QDoubleSpinBox()
            e.setRange(0.0, top)
            e.setDecimals(decimals)
            e.setSingleStep(step)
            e.setSuffix(f" {PARAMETERS[key][1]}")
            e.setSpecialValueText("not set")
            e.setKeyboardTracking(False)          # a half-typed number is never saved with a recording
            e.setToolTip(tip + " Saved with every recording from now on; recordings already made are changed in "
                               "igor_gui.py, Data tab (Set session parameters).")
            e.valueChanged.connect(self._parameters_changed)
            self.param_edit[key] = e
            prow.addWidget(QtWidgets.QLabel(text))
            prow.addWidget(e, 1)
        lay.addLayout(prow)
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderLabels(["Experiment", "Split", "θ0", "Excitation", "Done"])
        self.tree.setRootIsDecorated(False)
        self.tree.itemChanged.connect(self._tree_changed)
        lay.addWidget(self.tree, 1)
        grid = QtWidgets.QGridLayout()
        buttons = [("Start campaign (ticked)", self._start_campaign), ("Start selected only", self._start_selected),
                   ("Finish experiment now", lambda: self.runner and self.runner.finish_manual()),
                   ("Skip experiment", lambda: self.runner and self.runner.skip()),
                   ("Redo last record", lambda: self.runner and self.runner.redo()),
                   ("Next (accept record)", lambda: self.runner and self.runner.accept()),
                   ("Resume after fault", lambda: self.runner and self.runner.resume())]
        for i, (text, fn) in enumerate(buttons):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            grid.addWidget(b, i // 2, i % 2)
        lay.addLayout(grid)
        self.auto_adv = QtWidgets.QCheckBox("Auto-advance to the next experiment after saving")
        self.auto_adv.setChecked(True)
        self.auto_adv.toggled.connect(lambda v: setattr(self.runner, "auto_advance", v) if self.runner else None)
        lay.addWidget(self.auto_adv)
        self.plan_label = QtWidgets.QLabel("")
        self.plan_label.setWordWrap(True)
        lay.addWidget(self.plan_label)
        return w

    def _tab_analysis(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.addWidget(QtWidgets.QLabel("Analysis runs in a separate process (analyze.py) on the chosen session folders. "
                                       "Results go next to the data, to a new <data folder>/results/<name>_<time> per run."))
        row = QtWidgets.QHBoxLayout()
        self.ana_dirs = QtWidgets.QLineEdit(str(RUNS_DIR))
        b = QtWidgets.QPushButton("Folders…")
        b.clicked.connect(self._choose_ana_dirs)
        row.addWidget(self.ana_dirs, 1)
        row.addWidget(b)
        lay.addLayout(row)
        self.ana_backend = QtWidgets.QComboBox()
        self.ana_backend.addItems(["pokeys", "sim", "(all)"])
        lay.addWidget(self.ana_backend)
        for text, args in (("Friction analysis", ["friction"]),
                           ("Identification + figures + paper section (PDF)", ["lab", "--pdf"]),
                           ("Quick identification (reduced iterations)", ["lab", "--quick"]),
                           ("Synthetic benchmark (manuscript check)", ["synthetic"])):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(lambda _=False, a=args: self._analyze(a))
            lay.addWidget(b)
        b = QtWidgets.QPushButton("Apply friction feed-forward from the last friction analysis")
        b.clicked.connect(self._apply_ff)
        lay.addWidget(b)
        b = QtWidgets.QPushButton("Open results folder")
        b.setToolTip("<data folder>/results of the chosen folders (results/ for the synthetic benchmark)")
        b.clicked.connect(self._open_results_folder)
        lay.addWidget(b)
        self.ana_log = QtWidgets.QPlainTextEdit()
        self.ana_log.setReadOnly(True)
        lay.addWidget(self.ana_log, 1)
        return w

    def _tab_settings(self):
        self.settings_form = SettingsForm(self.settings)
        self.settings_form.applied.connect(self._apply_settings)
        return self.settings_form

    def _refresh_settings_form(self):
        self.settings_form.set_settings(self.settings)

    # ------------------------------------------------------------------ helpers
    def log(self, msg: str):
        self.log_box.appendPlainText(f"{time.strftime('%H:%M:%S')}  {msg}")

    def _backend(self):
        return self.backend.currentText()

    def _send(self, cmd):
        if self.rig is None:
            self.log("Not connected")
            return
        self.rig.send(cmd)

    def _refresh_calibration(self):
        e = self.cal.get(self._backend())
        rail = e.get("rail")
        pole = e.get("pole")
        txt = []
        if rail:
            txt.append(f"Saved rail ({rail.get('method')}): length {rail['length']:.4f} m, left end x = "
                       f"{rail['x_left']:.5f} m  [{rail.get('timestamp')}]")
        else:
            txt.append("No rail calibration saved: run the full rail calibration.")
        if pole:
            txt.append(f"Pendulum zero: {pole['theta_offset'] * DEG:+.3f}°  [{pole.get('timestamp')}]")
        txt.append("Positions are stored in raw encoder coordinates: they stay valid while the PoKeys keeps "
                   "its counters. After a power cycle home the left end again and redo the pendulum zero.")
        self.cal_label.setText("\n".join(txt))
        if rail:
            self.move_to.setRange(0.0, float(rail["length"]))

    def _refresh_tree(self):
        self.tree.blockSignals(True)
        self.tree.clear()
        done = {}
        if self.runner:
            for m in self.runner.saved:
                if m.get("status") in ("ok", "manual_finish"):
                    done[m["spec"]["id"]] = done.get(m["spec"]["id"], 0) + 1
        for spec in self.protocol["experiments"]:
            th = initial_angle(spec)
            ex = spec.get("excitation", {})
            up = spec.get("startup") if isinstance(spec.get("startup"), dict) else None
            start_txt = (f"pump ~{float(up.get('target_deg', 15)):.0f}°" if up else
                         "rest" if th is None else f"{th:+.0f}°")
            it = QtWidgets.QTreeWidgetItem([spec["id"], spec.get("split", ""), start_txt,
                                            ex.get("type", "") + (f" {ex.get('signal')}" if ex.get("signal") else ""),
                                            f"{done.get(spec['id'], 0)}/{spec.get('repeats', 1)}"])
            it.setToolTip(0, spec.get("title", ""))
            it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
            it.setCheckState(0, QtCore.Qt.Checked if spec.get("enabled", True) else QtCore.Qt.Unchecked)
            it.setData(0, QtCore.Qt.UserRole, spec["id"])
            self.tree.addTopLevelItem(it)
        for c in range(5):
            self.tree.resizeColumnToContents(c)
        self.tree.blockSignals(False)

    def _tree_changed(self, item, col):
        sid = item.data(0, QtCore.Qt.UserRole)
        for spec in self.protocol["experiments"]:
            if spec["id"] == sid:
                spec["enabled"] = item.checkState(0) == QtCore.Qt.Checked

    # ------------------------------------------------------------------ actions
    def _choose_config(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "CHAT_SAC hardware configuration",
                                                        str(resolve_config_path(self.settings["hardware_config"]).parent),
                                                        "JSON (*.json)")
        if path:
            try:
                rel = os.path.relpath(path, IGOR_ROOT)
            except ValueError:
                rel = path
            self.settings["hardware_config"] = rel
            self.cfg_label.setText(Path(path).name)
            self.cfg_label.setToolTip(path)
            if hasattr(self, "hw_form"):
                self.hw_form.load(Path(path))
            self._refresh_settings_form()
            self.log("Hardware config changed: saved; reconnect to use it.")
            save_settings(self.settings, self.settings_path)

    def _connect(self):
        if self.rig is not None:
            return
        self.settings["backend"] = self._backend()
        self.cal = Calibration()
        try:
            self.rig = ProcessRig(self.settings, self.cal.get(self._backend()))
        except Exception as error:        # noqa: BLE001
            self.log(f"Cannot start the rig process: {error}")
            return
        self.rig.send({"op": "connect"})
        self.runner = Runner(self.rig, self.settings, self.protocol, backend=self._backend(), calibration=self.cal,
                             session_dir=self.session_dir, sim_operator=self.sim_op.isChecked() and self._backend() == "sim",
                             log=self.log, auto_advance=self.auto_adv.isChecked(), background=True)
        self.runner.on_saved = self._on_saved
        self._parameters_changed()
        self.backend.setEnabled(False)
        self._refresh_calibration()
        self.status = {"mode": "disconnected"}
        self._connecting = True
        self.log(f"Connecting ({self._backend()})...")

    def _on_connected(self):
        e = self.cal.get(self._backend())
        if e.get("rail"):
            self.log(f"Loaded saved calibration (rail {e['rail']['length']:.4f} m from {e['rail'].get('timestamp')}). "
                     "If the PoKeys was power-cycled: 'Home left end only' and 'Pendulum zero'.")
        else:
            self.log("No saved rail calibration: run 'Full rail calibration'.")

    def _report_connect_failed(self, ev):
        self.log(f"CONNECTION FAILED: {ev.get('message')}")
        for line in ev.get("diagnosis") or []:
            self.log("    " + line)
        self.log("Fix the cause, then Disconnect and Connect again. The hardware config is "
                 f"{resolve_config_path(self.settings['hardware_config'])}.")

    def _log_trace(self, trace: str, n: int = 12):
        lines = [ln for ln in trace.rstrip().splitlines() if ln.strip()]
        for line in lines[-n:]:
            self.log("    | " + line)

    def _report_process_exit(self, events):
        events = list(events)
        for _ in range(5):             # the last words of the process may arrive just after it ended
            try:
                _, late, _ = self.rig.poll()
            except Exception:          # noqa: BLE001
                break
            events += late
            if any(ev["type"] == "process_error" for ev in events):
                break
            time.sleep(0.1)
        from .diagnose import exit_reason
        self.log(f"THE RIG PROCESS EXITED ({exit_reason(self.rig.exitcode)}).")
        errors = [ev for ev in events if ev["type"] in ("process_error", "connect_failed", "error")]
        for ev in errors[-2:]:
            self.log(f"Last error: {ev.get('message')}")
            for line in ev.get("diagnosis") or []:
                self.log("    " + line)
            if ev.get("trace"):
                self._log_trace(ev["trace"])
        if not any(ev["type"] == "process_error" for ev in errors):
            tail = [ln for ln in self.rig.log_tail(40) if ln.strip()]
            if len(tail) > 1:
                cause = next((ln for ln in reversed(tail) if not ln.startswith(" ")), None)
                if cause:
                    self.log(f"Cause: {cause}")
                self.log("Rig process log (end):")
                for line in tail[-12:]:
                    self.log("    | " + line)
            else:
                self.log("The process left no Python error: it was killed or crashed natively before logging "
                         "(see the exit code). Start the GUI from a console (python crane_gui.py) to see its "
                         "output.")
        if self.rig.log_path:
            self.log(f"Full log: {self.rig.log_path}")
        self.log("Press Connect to start the rig process again.")

    def _rig_ready(self) -> bool:
        if self.runner is None:
            self.log("Connect first")
            return False
        if self.status.get("mode", "disconnected") == "disconnected":
            self.log("The rig is not connected (see the connection error above): check the device, then "
                     "Disconnect and Connect again.")
            return False
        return True

    def _disconnect(self):
        if self.rig is None:
            return
        if self.runner and self.runner.recording:
            self.runner.stop("disconnect")
        self.rig.send({"op": "disconnect"})
        self.rig.close()
        self.rig = None
        self._close_runner()
        self._connecting = False
        self.backend.setEnabled(True)
        self._show_cable({})
        self.panel.show_instruction({"title": "Not connected", "color": "idle"})

    def _close_runner(self):
        """Drop the runner after its files are written (the rig is already closed: waiting is safe)."""
        if self.runner is not None:
            self.runner.close()
        self.runner = None

    def _busy(self) -> bool:
        """An experiment or a procedure is running on the rig."""
        return self.runner is not None and (self.runner.current is not None or self.runner._proc is not None)

    def _stop(self):
        if self.runner:
            self.runner.stop("STOP pressed")
        elif self.rig:
            self.rig.send({"op": "stop", "reason": "STOP pressed"})
        self.log("STOP")

    def _procedure(self, name):
        if not self._rig_ready():
            return
        self.runner.procedure(name)

    def _flip_sign(self, on):
        self.settings["theta_sign"] = -1 if on else 1
        self._apply_settings(self.settings, quiet=True)
        self._refresh_settings_form()
        self.log("θ sign changed, applied and saved; redo the pendulum zero.")

    def _new_session(self):
        self.session_dir = None
        if self.runner:
            self.runner.session_dir = None
            self.runner.saved = []
        self.session_label.setText("Session: new (created at start)")
        self._refresh_tree()

    def _continue_session(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Session folder", str(RUNS_DIR))
        if not path:
            return
        self.session_dir = Path(path)
        saved = []
        for f in sorted(self.session_dir.glob("*.json")):
            try:
                saved.append(json.loads(f.read_text(encoding="utf-8")))
            except json.JSONDecodeError:
                pass
        if self.runner:
            self.runner.session_dir = self.session_dir
            self.runner.saved = saved
        self.session_label.setText(f"Session: {self.session_dir.name} ({len(saved)} records)")
        if saved:
            self._show_parameters(sorted(saved, key=lambda m: str(m.get("saved_utc") or ""))[-1])
        self._refresh_tree()

    def _parameters_changed(self, *_):
        """Mass and length of the Experiments tab, for the recordings saved from now on (0: not set)."""
        if self.runner:
            self.runner.parameters = {k: e.value() for k, e in self.param_edit.items() if e.value() > 0}

    def _show_parameters(self, meta: dict):
        """Fill in the mass and length entered for ``meta`` (a recording); what was not entered stays as it is."""
        par = recording_parameters(meta)
        if "set_by_hand" not in (meta.get("cable") or {}):       # measured by the hoist, not entered
            par["cable_length_m"] = None
        for key, e in self.param_edit.items():
            if par.get(key):
                e.setValue(float(par[key]))

    def _check_parameters(self):
        missing = [PARAMETERS[k][0].split(" (")[0].lower() for k, e in self.param_edit.items() if e.value() <= 0
                   and not (k == "cable_length_m" and (self.status or {}).get("cable") is not None)]
        if missing:
            self.log(f"Note: {' and '.join(missing)} not set, so not saved with the recordings (fields above the "
                     "experiment list)")

    def _choose_protocol(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Protocol", str(IGOR_ROOT / "protocols"), "YAML (*.yaml)")
        if path:
            self.protocol = load_protocol(path)
            if self.runner:
                self.runner.protocol = self.protocol
            self._refresh_tree()

    def _start_campaign(self):
        if not self._rig_ready():
            return
        if self.runner.start():
            self._check_parameters()
            self.session_dir = self.runner.session_dir
            self.session_label.setText(f"Session: {self.session_dir.name}")

    def _start_selected(self):
        if self.runner is None:
            return
        ids = {it.data(0, QtCore.Qt.UserRole) for it in self.tree.selectedItems()}
        items = [it for it in self.runner.items(only_enabled=False) if it[0]["id"] in ids]
        if items and self.runner.start(items):
            self._check_parameters()
            self.session_dir = self.runner.session_dir
            self.session_label.setText(f"Session: {self.session_dir.name}")

    def _on_saved(self, meta):
        self._refresh_tree()
        d = self.runner.last_arrays         # from memory: the file is still being written
        t, th = d["t"], d["theta"] * DEG
        self.c_last.setData(t - t[0] if len(t) else t, th)
        self._last_meta = meta
        self._last_t0 = t[0] if len(t) else 0.0
        rel = meta.get("release") or {}
        if rel:
            self.rel_line.setValue(rel["t_suggest"] - self._last_t0)
            self.det_line.setValue(t[rel["index_detect"]] - self._last_t0)
        self.last_info.setText(f"{Path(meta['file']).name}: {meta['status']} - {meta.get('reason', '')}")
        self._last_t = t

    def _zoom_release(self):
        if getattr(self, "_last_meta", None) and self._last_meta.get("release"):
            x = self.rel_line.value()
            self.plot_last.setXRange(x - 0.5, x + 1.0)
            self.plot_last.enableAutoRange(axis="y")

    def _accept_release(self):
        meta = getattr(self, "_last_meta", None)
        if not meta or self.runner is None:
            return
        t = self._last_t - self._last_t0
        idx = int(np.searchsorted(t, self.rel_line.value(), side="right") - 1)
        self.runner.set_release(meta, max(0, idx))
        self.log(f"Release of {Path(meta['file']).name} set to sample {idx} (t = {t[max(0, idx)]:.3f} s)")

    def _choose_ana_dirs(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder with recordings", str(RUNS_DIR))
        if path:
            self.ana_dirs.setText(path)

    def _ana_paths(self) -> list[str]:
        return [p.strip() for p in self.ana_dirs.text().split(";") if p.strip()] or [str(RUNS_DIR)]

    def _open_results_folder(self):
        folder = data_folder(self._ana_paths()) / ANALYSIS_DIR
        if not folder.is_dir():
            self.ana_log.appendPlainText(f"No analysis in {folder.parent} yet; opening results/")
            folder = IGOR_ROOT / "results"
        if sys.platform == "win32" and folder.is_dir():
            os.startfile(str(folder))

    def _analyze(self, args):
        if self.proc is not None and self.proc.state() != QtCore.QProcess.NotRunning:
            self.ana_log.appendPlainText("An analysis is already running")
            return
        full = [str(IGOR_ROOT / "analyze.py")] + args
        if args[0] != "synthetic":
            full += ["--runs"] + self._ana_paths()
            if self.ana_backend.currentText() != "(all)":
                full += ["--backend", self.ana_backend.currentText()]
        self.proc = QtCore.QProcess(self)
        self.proc.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(
            lambda: self.ana_log.appendPlainText(bytes(self.proc.readAllStandardOutput()).decode(errors="replace").rstrip()))
        self.proc.finished.connect(lambda code, _s, a=args: self._analysis_finished(code, a))
        self.ana_log.appendPlainText("$ python " + " ".join(full))
        self.proc.start(sys.executable, full)

    def _analysis_finished(self, code: int, args: list[str]):
        self.ana_log.appendPlainText(f"--- finished ({code})")
        if code == 0 and args[0] in ("lab", "synthetic"):
            if args[0] == "lab":                        # <data folder>/results/lab_<time> (lab_sim, lab_mixed)
                self.results_view.add_root(data_folder(self._ana_paths()) / ANALYSIS_DIR)
            if self._busy():
                self._results_pending = True
                self.ana_log.appendPlainText("The '4  Results' tab loads them when the running experiments end")
            else:
                self._load_results()

    def _load_results(self):
        self._results_pending = False
        self.results_view.rescan(newest=True)
        folder = self.results_view.data.folder.name if self.results_view.data else "?"
        self.ana_log.appendPlainText(f"Results '{folder}' loaded in the '4  Results' tab")

    def _apply_ff(self):
        run = latest_run(self._ana_paths(), "friction", "friction_results.json")      # the newest friction run
        p = (run or analysis_dir(self._ana_paths(), "friction")) / "friction_results.json"
        if not p.is_file():
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "friction_results.json",
                                                            str(data_folder(self._ana_paths())),
                                                            "JSON (*.json)")
            if not path:
                return
            p = Path(path)
        ff = json.loads(p.read_text(encoding="utf-8")).get("feedforward", {})
        if not ff:
            self.log("No feed-forward values in the friction results")
            return
        self.settings["servo"].update(ff)
        self._apply_settings(self.settings, quiet=True)
        self._refresh_settings_form()
        self.log(f"Servo feed-forward updated from {p.name} and applied: {', '.join(k for k in ff)}")

    def _apply_settings(self, data: dict, quiet: bool = False):
        """Save and push the settings to the running rig (live; hardware config / backend need a reconnect)."""
        old = self.settings
        self.settings = data
        save_settings(self.settings, self.settings_path)
        if self.runner is not None:
            self.runner.settings = self.settings
        if self.rig is not None:
            self.rig.send({"op": "set_settings", "settings": self.settings})
        if quiet:
            return
        from .settings_help import NOT_LIVE
        pending = [k for k in NOT_LIVE if SettingsForm._lookup(old, k, None) != SettingsForm._lookup(data, k, None)]
        msg = "Settings saved" + (" and applied to the running rig" if self.rig is not None else "")
        if pending and self.rig is not None:
            msg += "; reconnect for: " + ", ".join(sorted(pending))
        self.log(msg + ".")

    # ------------------------------------------------------------------ periodic update
    def _tick(self):
        if self._results_pending and not self._busy():
            self._load_results()
        if self.rig is None:
            self._last_tick = None
            return
        now = time.perf_counter()
        if self._last_tick is not None and now - self._last_tick > STALL_S:
            self.log(f"NOTE: the GUI was blocked for {now - self._last_tick:.2f} s (heartbeat timeout "
                     f"{float(self.settings['limits']['heartbeat_timeout_s']):g} s)")
        self._last_tick = now
        if now - self.last_hb > 0.2:
            self.rig.send({"op": "heartbeat"})
            self.last_hb = now
        rows, events, status = self.rig.poll()
        if not self.rig.alive():
            self._report_process_exit(events)
            self.rig = None
            self._close_runner()
            self.backend.setEnabled(True)
            return
        for ev in events:
            if ev["type"] == "connected":
                self._connecting = False
                self._on_connected()
            elif ev["type"] == "connect_failed":
                self._connecting = False
                self._report_connect_failed(ev)
            elif ev["type"] == "warning":
                self.log(f"WARNING: {ev.get('message')}")
            elif ev["type"] == "error" and ev.get("trace"):
                self._log_trace(ev["trace"])
            if ev["type"] in ("connected", "disconnected", "fault", "home_done", "breakaway", "calibration_applied",
                              "fault_reset", "stopped", "settings_applied", "barrier", "hoist_started",
                              "hoist_stopped", "hoist_reference", "error"):
                if ev["type"] == "fault":
                    QtWidgets.QApplication.beep()
                self.log(f"[rig] {ev['type']}: " + ", ".join(f"{k}={v}" for k, v in ev.items()
                                                              if k not in ("type", "k", "info")))
            if ev["type"] == "hoist_reference":
                path = resolve_config_path(self.settings["hardware_config"])
                try:
                    set_hoist_reference(path, ev["ref_counts"], ev["ref_length_m"])
                    self.hw_form.show_hoist_reference(ev["ref_counts"], ev["ref_length_m"])
                    self.log(f"Cable length {ev['ref_length_m']:.4f} m stored in {path.name}")
                except Exception as error:     # noqa: BLE001
                    self.log(f"Could not store the cable length in {path.name}: {error}")
            if ev["type"] == "calibration_applied":
                self.cal = Calibration()
                if self.runner:
                    self.runner.cal = self.cal
                self._refresh_calibration()
        self.status = status or self.status
        self._show_cable(self.status or {})
        if self.runner:
            self.runner.update(rows, events, status)
            self.panel.show_instruction(self.runner.instruction)
            plan = getattr(self.runner, "_plan", None)
            if plan and self.runner.current:
                self.plan_label.setText(f"Current: {self.runner.current[0]['id']} r{self.runner.current[1]} - "
                                        f"start s = {plan['s0']:.3f} m; plan {plan['plan']}")
        if len(rows):
            self.buf = np.concatenate([self.buf, rows])
            t = self.buf[:, COL["t"]]
            self.buf = self.buf[t >= t[-1] - WINDOW_S]
        if len(rows) and now - self._plot_t >= PLOT_INTERVAL_S:
            self._plot_t = now
            b = self.buf
            t = b[:, COL["t"]]
            self.c_theta.setData(t, b[:, COL["theta"]] * DEG)
            self.c_s.setData(t, b[:, COL["s"]])
            self.c_sref.setData(t, b[:, COL["s_ref"]], connect="finite")
            self.c_u.setData(t, b[:, COL["volts"]])
            cable = b[:, COL["cable"]]
            if np.isfinite(cable).any():
                self.c_cable.setData(t, cable, connect="finite")
                if now - getattr(self, "_cable_check_t", 0.0) > 0.2:
                    self._cable_check_t = now
                    self._update_cable_check()
            last = b[-1]
            mode = MODES[int(last[COL["mode"]])] if int(last[COL["mode"]]) < len(MODES) else "?"
            seg = (self.status.get("segment") or {})
            per = b[-50:, COL["period_ms"]]
            self.status_label.setText(
                f"{mode}{' (' + seg.get('kind', '') + ')' if seg else ''}   s = {last[COL['s']]:.4f} m   "
                f"θ = {last[COL['theta']] * DEG:+.2f}°   u = {last[COL['volts']]:+.2f} V   "
                + (f"cable = {last[COL['cable']]:.4f} m   " if np.isfinite(last[COL["cable"]]) else "") +
                f"period {np.mean(per):.1f}/{np.max(per):.1f} ms" + (f"   FAULT: {self.status.get('fault')}"
                                                                      if self.status.get("mode") == "fault" else ""))

    def closeEvent(self, ev):
        if self.rig is not None:
            self._disconnect()
        if self.proc is not None and self.proc.state() != QtCore.QProcess.NotRunning:
            self.proc.kill()
        ev.accept()


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Gantry-crane identification experiments (operator GUI)")
    ap.add_argument("--settings", type=Path)
    ap.add_argument("--smoke", type=float, help="close after N seconds (tests)")
    args = ap.parse_args(argv)
    app = QtWidgets.QApplication(sys.argv[:1])
    win = MainWindow(args.settings)
    win.show()
    if args.smoke:
        QtCore.QTimer.singleShot(int(args.smoke * 1000), win.close)
    return app.exec()


__all__ = ["MainWindow", "main"]
