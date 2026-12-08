"""PySide6 operator GUI for the hardware control process (PoKeys57U rig or simulated rig).

The GUI never touches the I/O and never imports torch. It starts (or attaches to)
``hardware_controller.py``, sends commands over local UDP through
``ControllerClient`` and plots the telemetry the controller streams back. The
controller owns all safety logic; closing the GUI stops motion (and, if this
GUI started the controller, offers to shut it down) but never kills a process.
"""
from __future__ import annotations

from dataclasses import fields
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from .client import (
    ControllerClient, TelemetryBuffer, bundle_summary, controller_arguments, describe_bundle, export_arguments,
    launch_detached, mode_name, parse_numbers, sway_degrees,
)
from .config import (
    BACKENDS, CONNECTIONS, HOIST_MODE_CHOICES, INDUSTRIAL_CHANNELS, OUTPUT_MODES, POLE_ZERO_MODES, SENSOR_SOURCES, HardwareConfig,
    load_hardware_config, save_hardware_config,
)
from .protocol import REFERENCE_PROGRAMS, TEST_PROFILES

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "hardware_pokeys57industrial.json"
PLOT_SECONDS = 10.0
MODE_COLORS = {"idle": "#91a3ba", "policy": "#66ddc6", "manual": "#f2c14e", "test": "#f2c14e",
               "fault": "#ff6b6b", "disconnected": "#6d7e91", "offline": "#6d7e91"}

# Config form metadata: choices, optional (blank = None) fields and tooltips.
CHOICES = {("", "backend"): BACKENDS, ("encoders", "cart_source"): SENSOR_SOURCES,
           ("encoders", "pole_source"): SENSOR_SOURCES, ("encoders", "pole_zero"): POLE_ZERO_MODES,
           ("hoist", "source"): SENSOR_SOURCES, ("hoist", "output_mode"): HOIST_MODE_CHOICES,
           ("output", "mode"): OUTPUT_MODES, ("device", "connection"): CONNECTIONS}
OPTIONAL_INT = {("device", "serial"), ("output", "direction_pin"), ("output", "enable_pin"),
                ("output", "industrial_enable_output")}
OPTIONAL_STR = {("device", "address")}
SECTION_TITLES = {"device": "PoKeys device", "encoders": "Sensors (cart / pole)", "output": "Command output",
                  "hoist": "Cable hoist (pendulum length)",
                  "failsafe": "PoKeys failsafe", "safety": "Safety limits", "loop": "Control loop",
                  "simulation": "Simulated rig", "network": "GUI link"}
TOOLTIPS = {
    ("device", "connection"): "usb for a PoKeys57U; udp (or tcp) for a network PoKeys such as the 57E or 57Industrial.",
    ("device", "address"): "IPv4 address of a network PoKeys (e.g. 192.168.88.208). Use 'Search network' in the "
                           "PoKeys I/O tab to find it.",
    ("device", "serial"): "Serial number of the PoKeys (e.g. 508); blank = do not check.",
    ("device", "timeout_ms"): "Wait at most this long for each USB reply. A dead device must never hang the loop.",
    ("encoders", "cart_source"): "fastN/ultrafast: configured by this tool (pins 1-2 / 5-6 / 15-16 / 8,12). "
                                 "encoderN: encoder N as set up in the PoKeys configuration application. "
                                 "aiN: PoKeys57Industrial analog input. adcN: PoKeys57 analog pin. "
                                 "Use the PoKeys I/O tab to find which one moves.",
    ("encoders", "pole_source"): "Same choices as the cart source; use 'Detect pole' in the PoKeys I/O tab.",
    ("encoders", "cart_meters_per_count"): "Cart travel per encoder count (4x decoding). PS600: 0.18 m / 4096.",
    ("encoders", "cart_sign"): "+1 or -1 so that x increases in the direction a positive voltage drives the cart.",
    ("encoders", "pole_counts_per_rev"): "Counts per pole revolution after 4x decoding (4096-line encoder = 16384).",
    ("encoders", "pole_sign"): "+1 or -1 so that phi increases when the pole tip moves toward +x.",
    ("encoders", "pole_zero"): "Pole position when you press 'Zero encoders' (normally hanging at rest).",
    ("output", "mode"): "pwm_linear: PWM -> filter -> level shifter gives the bipolar voltage. "
                        "pwm_sign_magnitude: PWM magnitude plus a direction pin.",
    ("output", "pwm_channel"): "PWM1..PWM6 = pins 22, 21, 20, 19, 18, 17.",
    ("output", "volts_at_duty_0"): "Amplifier command (V) measured with a multimeter at 0 % duty.",
    ("output", "volts_at_duty_1"): "Amplifier command (V) measured at 100 % duty.",
    ("output", "direction_pin"): "Digital output pin for the sign (sign-magnitude mode). Blank = none.",
    ("output", "enable_pin"): "Digital output pin that enables the amplifier. Blank = none.",
    ("output", "invert"): "Flip the command sign at the output stage (if +V drives the cart toward -x).",
    ("output", "analog_channel"): "PoKeys57Industrial analog output 1..8 (analog_out mode).",
    ("output", "analog_max_counts"): "Raw value of full scale on the analog output (calibrate with a multimeter).",
    ("output", "volts_at_analog_0"): "Amplifier command (V) measured with raw value 0.",
    ("output", "volts_at_analog_max"): "Amplifier command (V) measured with raw value analog_max_counts.",
    ("output", "industrial_enable_output"): "PoKeys57Industrial digital output 1..8 that enables the amplifier.",
    ("output", "pendl_max_power_pct"): "pendl_analog: MATLAB 'maximum power' = saturation at this % of 10 V "
                                       "(a clamp, not a gain). The safety caps apply as well.",
    ("output", "mode"): "pwm_linear / pwm_sign_magnitude: PWM + external circuit. analog_out: 57Industrial unsigned "
                        "output with two-point calibration. pendl_analog: the original MATLAB interface (0x3F, AOUT1-4 "
                        "signed int16, +-10 V, 0 V = 0x0000). none: monitor only.",
    ("hoist", "enabled"): "A hoist sets the cable length: one more sensor and one more output channel. Map it in "
                          "the PoKeys I/O tab; move it by hand in the Test / manual tab.",
    ("hoist", "output_mode"): "How the cable is driven. same: like the cart (output.mode). pwm_linear: PWM channel + "
                              "filter. analog_out: 57Industrial AO. pendl_analog: Pendl AOUT (+-10 V). none: no cable "
                              "output (measure only). The volt calibration of the mode is the one in the Command "
                              "output section (volts_at_duty_0/1, volts_at_analog_0/max, pendl_max_power_pct).",
    ("hoist", "source"): "Input that measures the cable (encoder or analog input); 'Detect: move the cable' in the "
                         "PoKeys I/O tab finds it.",
    ("hoist", "meters_per_count"): "Cable length per count of the cable input (drum circumference / counts per turn).",
    ("hoist", "sign"): "+1 or -1 so that the measured length grows when the cable is let out.",
    ("hoist", "ref_counts"): "Raw count of the cable input at the reference length; set by 'Set cable length'.",
    ("hoist", "ref_length_m"): "Cable (pendulum) length at ref_counts; set by 'Set cable length' in Test / manual.",
    ("hoist", "output_channel"): "Channel that drives the cable in its output mode: PWM channel, 57Industrial AO or "
                                 "Pendl AOUT number (in the cart's mode, not the cart's own channel).",
    ("hoist", "invert"): "Flip the cable command so that a positive voltage lets the cable out (longer).",
    ("hoist", "manual_max_voltage"): "Cap on |V| of manual cable moves.",
    ("hoist", "min_length_m"): "Manual moves stop at this length when shortening (needs a set reference).",
    ("hoist", "max_length_m"): "Manual moves stop at this length when lengthening.",
    ("failsafe", "timeout_s"): "PoKeys drives the PWM to 0 V and the enable pin off when USB is silent this long.",
    ("safety", "soft_x_limit"): "Fault and 0 V when |x| exceeds this (m). Keep it inside the end stops.",
    ("safety", "max_voltage"): "Cap on |V| during policy runs.",
    ("safety", "manual_max_voltage"): "Cap on |V| for manual voltage and test moves.",
    ("safety", "heartbeat_timeout_s"): "Motion stops if the GUI is silent this long.",
    ("safety", "start_requires_rest"): "Policy start needs a hanging, still pole (training started that way).",
    ("loop", "control_dt"): "Must equal the policy's control period (10 ms for the PS600 policies).",
    ("simulation", "friction_scale"): "Fraction of the fitted friction; the policies trained on about 0.44-0.55.",
}


def _format_float(value) -> str:
    return "—" if value is None or (isinstance(value, float) and not math.isfinite(value)) else f"{value:+.4f}"


try:
    from PySide6 import QtCore, QtGui, QtWidgets
    import pyqtgraph as pg
    QT_AVAILABLE = True
    QT_IMPORT_ERROR = ""
except ImportError as error:              # pragma: no cover - depends on the environment
    QtCore = QtGui = QtWidgets = pg = None
    QT_AVAILABLE = False
    QT_IMPORT_ERROR = str(error)


if QT_AVAILABLE:
    STYLE = """
        QMainWindow, QWidget { background:#0e1624; color:#dbe6f3; font-size:12px; }
        QLabel#brand { font-size:22px; font-weight:700; color:#f3f7ff; }
        QLabel#muted { color:#91a3ba; }
        QLabel#warning { color:#f2c14e; }
        QLabel#readout { font-family:Consolas; font-size:13px; color:#dbe6f3; }
        QLabel#mode { font-size:14px; font-weight:700; padding:4px 10px; border-radius:4px; background:#18263a; }
        QTabWidget::pane { border:1px solid #304158; }
        QTabBar::tab { background:#18263a; padding:9px 16px; border:1px solid #304158; }
        QTabBar::tab:selected { background:#24443e; color:#76e3cd; }
        QGroupBox { border:1px solid #304158; border-radius:5px; margin-top:12px; padding:14px 10px 8px; font-weight:600; }
        QGroupBox::title { subcontrol-origin:margin; left:12px; padding:0 5px; }
        QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit { background:#152236; border:1px solid #3a4d67; border-radius:3px; padding:4px; selection-background-color:#315b6c; }
        QPushButton { background:#253c54; border:1px solid #3d5974; border-radius:4px; padding:6px 12px; }
        QPushButton:hover { background:#31516e; }
        QPushButton:disabled { color:#6d7e91; background:#172536; }
        QPushButton#primary { background:#4abfa8; border-color:#4abfa8; color:#071e22; font-weight:700; }
        QPushButton#primary:disabled { background:#223936; border-color:#324a47; color:#718782; }
        QPushButton#stop { background:#c0392b; border:2px solid #ff8a7a; color:white; font-size:18px; font-weight:800; padding:8px 26px; }
        QPushButton#stop:hover { background:#e04b3c; }
        QSlider::groove:horizontal { height:6px; background:#344760; }
        QSlider::handle:horizontal { background:#f2c14e; width:15px; margin:-5px 0; border-radius:5px; }
        QScrollArea { border:0; }
    """

    class CartPoleView(QtWidgets.QWidget):
        """Live cart-pole drawing: rails, soft limits, cart, pole and the x reference."""

        def __init__(self, parent=None):
            super().__init__(parent)
            self.setMinimumSize(320, 170)
            self.x, self.phi, self.reference = 0.0, math.pi, None
            self.rail, self.soft_limit = 0.5, 0.42
            self.caption = "Waiting for the controller"

        def set_state(self, x, phi, reference, caption, *, rail=0.5, soft_limit=0.42):
            self.x = float(x) if math.isfinite(x) else 0.0
            self.phi = float(phi) if math.isfinite(phi) else math.pi
            self.reference = None if reference is None or not math.isfinite(reference) else float(reference)
            self.caption, self.rail, self.soft_limit = caption, float(rail), float(soft_limit)
            self.update()

        def paintEvent(self, event):
            painter = QtGui.QPainter(self)
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
            painter.fillRect(self.rect(), QtGui.QColor("#121d2e"))
            width, height = self.width(), self.height()
            left, right, baseline = 30.0, width - 30.0, height * 0.45

            def to_px(x):
                return left + (x + self.rail) / (2 * self.rail) * (right - left)

            painter.setPen(QtGui.QColor("#b8c6d9"))
            painter.drawText(14, 20, self.caption)
            painter.setPen(QtGui.QPen(QtGui.QColor("#55657e"), 3))
            painter.drawLine(QtCore.QPointF(left, baseline + 14), QtCore.QPointF(right, baseline + 14))
            for rail in (left, right):
                painter.drawLine(QtCore.QPointF(rail, baseline - 8), QtCore.QPointF(rail, baseline + 26))
            painter.setPen(QtGui.QPen(QtGui.QColor("#ff6b6b"), 1, QtCore.Qt.PenStyle.DotLine))
            for limit in (-self.soft_limit, self.soft_limit):
                painter.drawLine(QtCore.QPointF(to_px(limit), baseline - 30), QtCore.QPointF(to_px(limit), baseline + 26))
            rod = min(height * 0.38, width * 0.2)     # fits both hanging and upright
            if self.reference is not None:
                target = to_px(self.reference)
                painter.setPen(QtGui.QPen(QtGui.QColor("#f2c14e"), 2, QtCore.Qt.PenStyle.DashLine))
                painter.drawLine(QtCore.QPointF(target, baseline - rod), QtCore.QPointF(target, baseline + 26))
            cart = to_px(max(-self.rail, min(self.rail, self.x)))
            tip = QtCore.QPointF(cart + rod * math.sin(self.phi), baseline - rod * math.cos(self.phi))
            painter.setPen(QtGui.QPen(QtGui.QColor("#5dd5bf"), 3))
            painter.setBrush(QtGui.QColor("#5dd5bf"))
            painter.drawRoundedRect(QtCore.QRectF(cart - 18, baseline - 11, 36, 22), 3, 3)
            painter.setPen(QtGui.QPen(QtGui.QColor("#5dd5bf"), 5))
            painter.drawLine(QtCore.QPointF(cart, baseline), tip)
            painter.drawEllipse(tip, 5, 5)

    class HardwareWindow(QtWidgets.QMainWindow):
        """Operator window: controller process, policy runs, manual/test moves and hardware configuration."""

        def __init__(self, *, config_path: str | Path | None = None, port: int | None = None,
                     project_root: str | Path | None = None, client: ControllerClient | None = None):
            super().__init__()
            self.project_root = Path(project_root or PROJECT_ROOT).resolve()
            self.config_path = Path(config_path or DEFAULT_CONFIG).expanduser().resolve()
            self.config = self._read_config(self.config_path)
            if port is not None:
                self.config = self.config.with_section("network", command_port=int(port))
            self.client = client or ControllerClient(self.config.network.command_port)
            self.buffer = TelemetryBuffer(int(PLOT_SECONDS / self.config.loop.control_dt) * 3)
            self.status: dict[str, Any] | None = None
            self.job = None
            self.export_job = None
            self._export_output: Path | None = None
            self._closing = self._disposed = self._plots_closed = False
            self._form: dict[tuple[str, str], QtWidgets.QWidget] = {}
            self._reference_editing = False
            self._reward_ranges: list | None = None       # trained ranges of the loaded policy's reward inputs
            self._reward_rows: list[tuple] = []           # (label, slider, spin) per input
            self._reward_editing = False
            self._last_link_alive = None
            self.confirm_shutdown = self._ask_shutdown
            self.setWindowTitle("PS600 hardware loop")
            self.resize(1380, 940)
            self.setMinimumSize(1080, 720)
            self._build()
            self._config_to_form(self.config)
            self.poll_timer = QtCore.QTimer(self)
            self.poll_timer.timeout.connect(self._poll)
            self.poll_timer.start(30)
            self.plot_timer = QtCore.QTimer(self)
            self.plot_timer.timeout.connect(self._refresh_plots)
            self.plot_timer.start(100)

        # ------------------------------------------------------------------ helpers
        @staticmethod
        def _button(text, function, primary=False, tooltip=""):
            button = QtWidgets.QPushButton(text)
            button.setMinimumHeight(30)
            button.clicked.connect(function)
            if primary:
                button.setObjectName("primary")
            if tooltip:
                button.setToolTip(tooltip)
            return button

        @staticmethod
        def _spin(minimum, maximum, value, *, decimals=3, step=0.01, suffix="", tooltip=""):
            spin = QtWidgets.QDoubleSpinBox()
            spin.setRange(minimum, maximum)
            spin.setDecimals(decimals)
            spin.setSingleStep(step)
            spin.setValue(value)
            if suffix:
                spin.setSuffix(suffix)
            if tooltip:
                spin.setToolTip(tooltip)
            return spin

        def _read_config(self, path: Path) -> HardwareConfig:
            try:
                return load_hardware_config(path) if path.is_file() else HardwareConfig()
            except (OSError, ValueError) as error:
                self._pending_error = f"Could not read {path}: {error}; using defaults"
                return HardwareConfig()

        def _console_line(self, text: str, level: str = "info") -> None:
            tag = {"error": "[error] ", "warning": "[warning] "}.get(level, "")
            self.console.appendPlainText(time.strftime("%H:%M:%S ") + tag + text)
            if self.follow.isChecked():
                self.console.verticalScrollBar().setValue(self.console.verticalScrollBar().maximum())

        def _error(self, message: str) -> None:
            self._console_line(str(message), "error")
            self.statusBar().showMessage(str(message), 15000)

        def _send(self, cmd: str, **args) -> int | None:
            try:
                return self.client.send(cmd, **args)
            except (OSError, ValueError) as error:
                self._error(f"Could not send {cmd}: {error}")
                return None

        # ------------------------------------------------------------------ layout
        def _build(self):
            pg.setConfigOptions(antialias=True, background="#111b2b", foreground="#c9d5e6")
            self.setStyleSheet(STYLE)
            body = QtWidgets.QWidget()
            self.setCentralWidget(body)
            layout = QtWidgets.QVBoxLayout(body)
            header = QtWidgets.QHBoxLayout()
            brand = QtWidgets.QLabel("PS600 / HARDWARE LOOP")
            brand.setObjectName("brand")
            header.addWidget(brand)
            self.mode_label = QtWidgets.QLabel("OFFLINE")
            self.mode_label.setObjectName("mode")
            header.addWidget(self.mode_label)
            self.link_label = QtWidgets.QLabel("Controller not running")
            self.link_label.setObjectName("muted")
            header.addWidget(self.link_label, 1)
            self.fault_label = QtWidgets.QLabel("")
            self.fault_label.setObjectName("warning")
            self.fault_label.setWordWrap(True)
            header.addWidget(self.fault_label, 2)
            self.stop_button = QtWidgets.QPushButton("STOP")
            self.stop_button.setObjectName("stop")
            self.stop_button.setToolTip("Output to 0 V immediately (Esc or Space)")
            self.stop_button.clicked.connect(self._stop)
            header.addWidget(self.stop_button)
            layout.addLayout(header)
            for key in ("Escape", "Space"):
                shortcut = QtGui.QShortcut(QtGui.QKeySequence(key), self)
                shortcut.setContext(QtCore.Qt.ShortcutContext.ApplicationShortcut)
                shortcut.activated.connect(self._stop)
            layout.addWidget(self._build_process_bar())
            splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
            self.tabs = QtWidgets.QTabWidget()
            self.tabs.addTab(self._build_run_tab(), "Run policy")
            self.tabs.addTab(self._build_test_tab(), "Test / manual")
            self.tabs.addTab(self._build_io_tab(), "PoKeys I/O")
            self.tabs.addTab(self._build_config_tab(), "Hardware configuration")
            # a tab's widgets get their style when first shown: fit the scrolling columns then
            self.tabs.currentChanged.connect(lambda _: QtCore.QTimer.singleShot(0, lambda: self._fit_column(None)))
            splitter.addWidget(self.tabs)
            splitter.addWidget(self._build_console())
            splitter.setStretchFactor(0, 5)
            splitter.setStretchFactor(1, 1)
            layout.addWidget(splitter, 1)
            QtGui.QShortcut(QtGui.QKeySequence("Ctrl+Q"), self, activated=self.close)
            self.statusBar().showMessage("Start or attach to the controller process.")
            if getattr(self, "_pending_error", None):
                self._error(self._pending_error)

        def _build_process_bar(self):
            box = QtWidgets.QGroupBox("Controller process")
            row = QtWidgets.QHBoxLayout(box)
            row.addWidget(QtWidgets.QLabel("Rig"))
            self.backend_combo = QtWidgets.QComboBox()
            self.backend_combo.addItem("Simulation", "sim")
            self.backend_combo.addItem("PoKeys57U", "pokeys")
            self.backend_combo.setToolTip("Which rig the controller drives. Takes effect when the controller starts "
                                          "or when the configuration is applied.")
            self.backend_combo.currentIndexChanged.connect(self._backend_changed)
            row.addWidget(self.backend_combo)
            self.start_button = self._button("Start controller", self._start_controller, True,
                                             "Launch hardware_controller.py as an independent process")
            self.connect_button = self._button("Connect", lambda: self._send("connect"),
                                               tooltip="Open the rig (PoKeys or simulation) with the output at 0 V")
            self.disconnect_button = self._button("Disconnect", lambda: self._send("disconnect"))
            self.reset_button = self._button("Reset fault", lambda: self._send("reset_fault"))
            self.shutdown_button = self._button("Shut down controller", lambda: self._send("shutdown"),
                                                tooltip="0 V, release the device and exit the controller process")
            for button in (self.start_button, self.connect_button, self.disconnect_button, self.reset_button,
                           self.shutdown_button):
                row.addWidget(button)
            row.addStretch()
            row.addWidget(self._button("Open recordings", self._open_records))
            return box

        def _build_console(self):
            box = QtWidgets.QWidget()
            layout = QtWidgets.QVBoxLayout(box)
            layout.setContentsMargins(0, 0, 0, 0)
            bar = QtWidgets.QHBoxLayout()
            label = QtWidgets.QLabel("Controller log")
            label.setObjectName("muted")
            bar.addWidget(label)
            bar.addStretch()
            self.follow = QtWidgets.QCheckBox("Follow output")
            self.follow.setChecked(True)
            bar.addWidget(self.follow)
            bar.addWidget(self._button("Clear view", lambda: self.console.clear()))
            layout.addLayout(bar)
            self.console = QtWidgets.QPlainTextEdit()
            self.console.setReadOnly(True)
            self.console.setMaximumBlockCount(2000)
            self.console.setFont(QtGui.QFont("Consolas", 9))
            layout.addWidget(self.console)
            return box

        def _plot(self, title, left, unit=""):
            plot = pg.PlotWidget(title=title)
            plot.setLabel("left", left, units=unit or None)
            plot.showGrid(x=True, y=True, alpha=0.15)
            plot.setMinimumHeight(110)
            plot.addLegend(offset=(-10, 6))
            return plot

        def _build_run_tab(self):
            page = QtWidgets.QWidget()
            outer = QtWidgets.QHBoxLayout(page)
            controls = QtWidgets.QVBoxLayout()
            outer.addLayout(controls, 0)

            policy = QtWidgets.QGroupBox("Policy")
            grid = QtWidgets.QGridLayout(policy)
            self.policy_path = QtWidgets.QLineEdit()
            self.policy_path.setPlaceholderText("Exported bundle (.npz)")
            grid.addWidget(self.policy_path, 0, 0, 1, 2)
            grid.addWidget(self._button("Browse…", self._browse_policy), 0, 2)
            grid.addWidget(self._button("Load into controller", self._load_policy, True), 1, 0)
            grid.addWidget(self._button("Export from snapshot…", self._export_snapshot,
                                        tooltip="Convert a training snapshot (runs/<run>/snapshots/*.json) into a bundle"),
                           1, 1, 1, 2)
            self.policy_label = QtWidgets.QLabel("No policy loaded")
            self.policy_label.setObjectName("muted")
            self.policy_label.setWordWrap(True)
            self.policy_label.setMaximumWidth(380)
            grid.addWidget(self.policy_label, 2, 0, 1, 3)
            controls.addWidget(policy)

            reference = QtWidgets.QGroupBox("Cart reference x_ref")
            grid = QtWidgets.QGridLayout(reference)
            limit = self.config.safety.soft_x_limit
            self.ref_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
            self.ref_slider.setRange(int(-limit * 1000), int(limit * 1000))
            self.ref_slider.setToolTip("Drag to choose x_ref (mm); released = applied when 'Apply on release' is on")
            self.ref_slider.valueChanged.connect(lambda value: self.ref_spin.setValue(value / 1000.0))
            self.ref_slider.sliderPressed.connect(lambda: setattr(self, "_reference_editing", True))
            self.ref_slider.sliderReleased.connect(self._slider_released)
            grid.addWidget(self.ref_slider, 0, 0, 1, 3)
            self.ref_spin = self._spin(-limit, limit, 0.0, decimals=3, step=0.01, suffix=" m")
            self.ref_spin.valueChanged.connect(self._reference_value_changed)
            self.ref_spin.editingFinished.connect(lambda: setattr(self, "_reference_editing", False))
            grid.addWidget(self.ref_spin, 1, 0)
            grid.addWidget(self._button("Apply", self._apply_reference, True), 1, 1)
            self.apply_on_release = QtWidgets.QCheckBox("Apply on release")
            self.apply_on_release.setChecked(True)
            grid.addWidget(self.apply_on_release, 1, 2)
            self.ref_warning = QtWidgets.QLabel("")
            self.ref_warning.setObjectName("warning")
            self.ref_warning.setWordWrap(True)
            grid.addWidget(self.ref_warning, 2, 0, 1, 3)
            grid.addWidget(QtWidgets.QLabel("Program"), 3, 0)
            self.program_combo = QtWidgets.QComboBox()
            for name in REFERENCE_PROGRAMS:
                self.program_combo.addItem(name)
            self.program_combo.setToolTip("manual: only Apply changes x_ref · random: new target every period · "
                                          "square: ±amplitude · sequence: cycle the listed values")
            grid.addWidget(self.program_combo, 3, 1, 1, 2)
            grid.addWidget(QtWidgets.QLabel("Period"), 4, 0)
            self.program_period = self._spin(0.5, 3600, 6.0, decimals=1, step=0.5, suffix=" s")
            grid.addWidget(self.program_period, 4, 1, 1, 2)
            grid.addWidget(QtWidgets.QLabel("Amplitude"), 5, 0)
            self.program_amplitude = self._spin(0.0, limit, 0.2, decimals=3, step=0.01, suffix=" m")
            grid.addWidget(self.program_amplitude, 5, 1, 1, 2)
            grid.addWidget(QtWidgets.QLabel("Values"), 6, 0)
            self.program_values = QtWidgets.QLineEdit("0.2, -0.2, 0.0")
            self.program_values.setToolTip("Sequence program: metres, comma separated")
            grid.addWidget(self.program_values, 6, 1, 1, 2)
            grid.addWidget(self._button("Apply program", self._apply_program), 7, 0, 1, 3)
            controls.addWidget(reference)

            # Reward inputs (environment.reward_inputs) the policy observes: live tuning knobs.
            self.reward_box = QtWidgets.QGroupBox("Policy tuning inputs")
            self.reward_box.setToolTip("Values the policy observes (environment.reward_inputs), e.g. input1 = "
                                       "pole sway limit in degrees. Only values inside the trained range are accepted")
            self.reward_grid = QtWidgets.QGridLayout(self.reward_box)
            # A fixed pool of rows (environment.reward_inputs allows at most 8), shown and configured per
            # policy; widgets are never deleted at runtime.
            self._reward_pool = []
            for index in range(8):
                label = QtWidgets.QLabel(f"input{index + 1}")
                slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
                slider.setRange(0, 1000)
                spin = self._spin(0.0, 1.0, 0.0, decimals=3, step=0.01)
                slider.valueChanged.connect(lambda value, i=index: self._reward_slider_moved(i, value))
                slider.sliderPressed.connect(lambda: setattr(self, "_reward_editing", True))
                slider.sliderReleased.connect(self._reward_slider_released)
                spin.valueChanged.connect(lambda value, i=index: self._reward_spin_changed(i, value))
                spin.editingFinished.connect(lambda: setattr(self, "_reward_editing", False))
                self.reward_grid.addWidget(label, 2 * index, 0, 1, 3)
                self.reward_grid.addWidget(slider, 2 * index + 1, 0, 1, 2)
                self.reward_grid.addWidget(spin, 2 * index + 1, 2)
                for widget in (label, slider, spin):
                    widget.setVisible(False)
                self._reward_pool.append((label, slider, spin))
            self.reward_apply_on_release = QtWidgets.QCheckBox("Apply on release")
            self.reward_apply_on_release.setChecked(True)
            self.reward_grid.addWidget(self._button("Apply", self._apply_reward_inputs, True), 16, 0, 1, 2)
            self.reward_grid.addWidget(self.reward_apply_on_release, 16, 2)
            self.reward_box.setVisible(False)
            controls.addWidget(self.reward_box)

            run = QtWidgets.QGroupBox("Run")
            grid = QtWidgets.QGridLayout(run)
            grid.addWidget(QtWidgets.QLabel("Duration"), 0, 0)
            self.run_duration = self._spin(0, 86400, 0, decimals=1, step=5, suffix=" s",
                                           tooltip="0 = run until Stop")
            self.run_duration.setSpecialValueText("until stop")
            grid.addWidget(self.run_duration, 0, 1)
            self.skip_rest = QtWidgets.QCheckBox("Skip rest check")
            self.skip_rest.setToolTip("Start even if the pole is not hanging still (the policy never trained that way)")
            grid.addWidget(self.skip_rest, 0, 2)
            self.start_policy_button = self._button("Start policy", self._start_policy, True)
            grid.addWidget(self.start_policy_button, 1, 0, 1, 2)
            grid.addWidget(self._button("Stop", self._stop), 1, 2)
            self.run_readout = QtWidgets.QLabel("")
            self.run_readout.setObjectName("readout")
            grid.addWidget(self.run_readout, 2, 0, 1, 3)
            controls.addWidget(run)
            controls.addStretch()

            right = QtWidgets.QVBoxLayout()
            outer.addLayout(right, 1)
            self.run_view = CartPoleView()
            right.addWidget(self.run_view, 2)
            self.position_plot = self._plot("Cart position", "x", "m")
            self.x_curve = self.position_plot.plot(pen=pg.mkPen("#66ddc6", width=2), name="x")
            self.ref_curve = self.position_plot.plot(pen=pg.mkPen("#f2c14e", width=2, style=QtCore.Qt.PenStyle.DashLine),
                                                     name="x_ref")
            self.sway_plot = self._plot("Pole sway from hanging", "sway", "°")
            self.sway_curve = self.sway_plot.plot(pen=pg.mkPen("#3987e5", width=2), name="sway")
            self.volt_plot = self._plot("Command", "V", "V")
            self.volt_curve = self.volt_plot.plot(pen=pg.mkPen("#d95926", width=2), name="volts")
            self.timing_plot = self._plot("Loop timing", "ms")
            self.period_curve = self.timing_plot.plot(pen=pg.mkPen("#9085e9", width=1), name="period")
            self.io_curve = self.timing_plot.plot(pen=pg.mkPen("#199e70", width=1), name="USB I/O")
            for plot in (self.sway_plot, self.volt_plot, self.timing_plot):
                plot.setXLink(self.position_plot)
            for plot in (self.position_plot, self.sway_plot, self.volt_plot, self.timing_plot):
                right.addWidget(plot, 2)
            return page

        def _scroll_column(self, outer) -> QtWidgets.QVBoxLayout:
            """A left column that scrolls instead of squeezing its boxes on small screens."""
            holder = QtWidgets.QWidget()
            column = QtWidgets.QVBoxLayout(holder)
            column.setContentsMargins(0, 0, 0, 0)
            scroll = QtWidgets.QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
            scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            scroll.setWidget(holder)
            outer.addWidget(scroll, 0)
            if not hasattr(self, "_scroll_columns"):
                self._scroll_columns = []
            self._scroll_columns.append((scroll, holder))
            return column

        def _fit_column(self, column: QtWidgets.QVBoxLayout) -> None:
            """Size the scroll areas to their content width (again once shown: the stylesheet adds padding)."""
            for scroll, holder in getattr(self, "_scroll_columns", ()):
                width = max(holder.minimumSizeHint().width(), min(holder.sizeHint().width(), 460))
                scroll.setMinimumWidth(width + scroll.verticalScrollBar().sizeHint().width() + 6)

        def showEvent(self, event):
            super().showEvent(event)
            QtCore.QTimer.singleShot(0, lambda: self._fit_column(None))

        def _build_test_tab(self):
            page = QtWidgets.QWidget()
            outer = QtWidgets.QHBoxLayout(page)
            controls = self._scroll_column(outer)
            cap = self.config.safety.manual_max_voltage

            manual = QtWidgets.QGroupBox("Voltage send")
            grid = QtWidgets.QGridLayout(manual)
            grid.addWidget(QtWidgets.QLabel("Voltage"), 0, 0)
            self.manual_volts = self._spin(-cap, cap, 0.5, decimals=2, step=0.1, suffix=" V",
                                           tooltip="Capped by safety.manual_max_voltage")
            grid.addWidget(self.manual_volts, 0, 1)
            grid.addWidget(QtWidgets.QLabel("For"), 1, 0)
            self.manual_duration = self._spin(0.05, self.config.safety.max_manual_duration_s, 0.5, decimals=2,
                                              step=0.1, suffix=" s")
            grid.addWidget(self.manual_duration, 1, 1)
            grid.addWidget(self._button("Send", self._send_manual, True), 2, 0)
            self.hold_button = QtWidgets.QPushButton("Hold to send")
            self.hold_button.setMinimumHeight(30)
            self.hold_button.setToolTip("Sends the voltage while pressed; 0 V on release")
            self.hold_button.pressed.connect(self._hold_pressed)
            self.hold_button.released.connect(self._stop)
            grid.addWidget(self.hold_button, 2, 1)
            controls.addWidget(manual)
            controls.addWidget(self._build_hoist_box())

            test = QtWidgets.QGroupBox("Test move (open loop)")
            grid = QtWidgets.QGridLayout(test)
            grid.addWidget(QtWidgets.QLabel("Profile"), 0, 0)
            self.test_profile = QtWidgets.QComboBox()
            for name in TEST_PROFILES:
                self.test_profile.addItem(name)
            grid.addWidget(self.test_profile, 0, 1)
            grid.addWidget(QtWidgets.QLabel("Amplitude"), 1, 0)
            self.test_amplitude = self._spin(-cap, cap, 1.0, decimals=2, step=0.1, suffix=" V")
            grid.addWidget(self.test_amplitude, 1, 1)
            grid.addWidget(QtWidgets.QLabel("Duration"), 2, 0)
            self.test_duration = self._spin(0.05, self.config.safety.max_manual_duration_s, 2.0, decimals=2,
                                            step=0.5, suffix=" s")
            grid.addWidget(self.test_duration, 2, 1)
            grid.addWidget(QtWidgets.QLabel("Period"), 3, 0)
            self.test_period = self._spin(0.05, 60, 1.0, decimals=2, step=0.1, suffix=" s")
            grid.addWidget(self.test_period, 3, 1)
            grid.addWidget(self._button("Start test move", self._start_test, True), 4, 0, 1, 2)
            controls.addWidget(test)

            tools = QtWidgets.QGroupBox("Sensors and USB")
            grid = QtWidgets.QGridLayout(tools)
            grid.addWidget(self._button("Zero encoders", self._zero_encoders,
                                        tooltip="Cart at the rail centre, pole hanging at rest, then press"), 0, 0, 1, 2)
            grid.addWidget(QtWidgets.QLabel("Latency samples"), 1, 0)
            self.latency_samples = QtWidgets.QSpinBox()
            self.latency_samples.setRange(10, 2000)
            self.latency_samples.setValue(200)
            grid.addWidget(self.latency_samples, 1, 1)
            grid.addWidget(self._button("Measure USB latency", self._measure_latency), 2, 0, 1, 2)
            self.latency_label = QtWidgets.QLabel("")
            self.latency_label.setObjectName("readout")
            self.latency_label.setWordWrap(True)
            grid.addWidget(self.latency_label, 3, 0, 1, 2)
            controls.addWidget(tools)
            controls.addStretch()
            self._fit_column(controls)

            right = QtWidgets.QVBoxLayout()
            outer.addLayout(right, 1)
            self.test_view = CartPoleView()
            right.addWidget(self.test_view, 2)
            self.sensor_readout = QtWidgets.QLabel("")
            self.sensor_readout.setObjectName("readout")
            right.addWidget(self.sensor_readout)
            checklist = QtWidgets.QLabel(
                "<b>Bring-up checklist</b><ol>"
                "<li>Measure USB latency (expect a few ms per read + write).</li>"
                "<li>Cart at the centre, pole hanging still → <i>Zero encoders</i>.</li>"
                "<li>Push the cart by hand: x must increase toward the side a <b>positive</b> voltage drives it.</li>"
                "<li>Move the pole tip toward +x: phi must increase (sway readout goes positive).</li>"
                "<li>Send +0.5 V for 0.3 s: the cart must move toward +x. If not, set <i>output.invert</i>.</li>"
                "<li>Check the PWM calibration with a multimeter: 0 V command must read 0 V at the amplifier.</li>"
                "<li>Unplug USB while idle: the failsafe must hold 0 V and drop the enable line.</li>"
                "<li>First policy runs: low voltage cap, soft limits well inside the end stops, hand on the E-stop.</li>"
                "</ol>")
            checklist.setWordWrap(True)
            checklist.setObjectName("muted")
            right.addWidget(checklist, 1)
            return page

        def _build_hoist_box(self):
            """Manual cable moves and the cable-length measurement (hoist section of the configuration)."""
            hoist = self.config.hoist
            box = QtWidgets.QGroupBox("Cable (pendulum length)")
            grid = QtWidgets.QGridLayout(box)
            self.hoist_readout = QtWidgets.QLabel("cable: not configured (hoist.enabled)")
            self.hoist_readout.setObjectName("readout")
            grid.addWidget(self.hoist_readout, 0, 0, 1, 2)
            grid.addWidget(QtWidgets.QLabel("Voltage"), 1, 0)
            self.hoist_volts = self._spin(0.05, hoist.manual_max_voltage, min(1.0, hoist.manual_max_voltage),
                                          decimals=2, step=0.1, suffix=" V", tooltip="Capped by hoist.manual_max_voltage")
            grid.addWidget(self.hoist_volts, 1, 1)
            grid.addWidget(QtWidgets.QLabel("For"), 2, 0)
            self.hoist_duration = self._spin(0.05, self.config.safety.max_manual_duration_s, 0.5, decimals=2,
                                             step=0.1, suffix=" s")
            grid.addWidget(self.hoist_duration, 2, 1)
            self.hoist_buttons = []
            for row, (text, sign) in enumerate((("longer", 1.0), ("shorter", -1.0))):
                send = self._button(f"Send: {text}", lambda _=False, k=sign: self._send_hoist(k),
                                    tooltip="Drive the cable for the time above (cart idle only)")
                hold = QtWidgets.QPushButton(f"Hold: {text}")
                hold.setMinimumHeight(30)
                hold.setToolTip("Drives the cable while pressed; 0 V on release")
                hold.pressed.connect(lambda k=sign: self._hold_hoist(k))
                hold.released.connect(self._stop)
                grid.addWidget(send, 3 + row, 0)
                grid.addWidget(hold, 3 + row, 1)
                self.hoist_buttons += [send, hold]
            grid.addWidget(QtWidgets.QLabel("Measured length"), 5, 0)
            self.hoist_set_length = self._spin(0.0, 10.0, hoist.ref_length_m, decimals=4, step=0.001, suffix=" m",
                                               tooltip="Measure the cable (pivot to load) and enter it here")
            grid.addWidget(self.hoist_set_length, 5, 1)
            set_button = self._button("Set cable length", self._set_hoist_length,
                                      tooltip="The cable is this long now: stores the reference (ref_counts, "
                                              "ref_length_m) in the configuration form; save it to keep it")
            grid.addWidget(set_button, 6, 0, 1, 2)
            self.hoist_buttons.append(set_button)
            return box

        def _send_hoist(self, sign: float):
            self._send("hoist_voltage", volts=sign * self.hoist_volts.value(), duration_s=self.hoist_duration.value())

        def _hold_hoist(self, sign: float):
            self._send("hoist_voltage", volts=sign * self.hoist_volts.value(),
                       duration_s=self.config.safety.max_manual_duration_s)

        def _set_hoist_length(self):
            self._send("set_hoist_length", length_m=self.hoist_set_length.value())

        def _show_hoist(self, status: dict[str, Any]) -> None:
            hoist = status.get("hoist")
            if not hasattr(self, "hoist_readout"):
                return
            if not hoist:
                self.hoist_readout.setText("cable: not configured (hoist.enabled)")
                return
            length = hoist.get("length_m")
            text = "cable: no measurement" if length is None else f"cable length {length:.4f} m"
            if hoist.get("raw") is not None:
                text += f"  (raw {hoist['raw']:,})"
            if hoist.get("moving"):
                text += f"  · moving {hoist.get('volts', 0.0):+.2f} V"
            if length is not None and not hoist["min_length_m"] <= length <= hoist["max_length_m"]:
                text += f"  · outside {hoist['min_length_m']:g}..{hoist['max_length_m']:g} m"
            self.hoist_readout.setText(text)

        def _build_config_tab(self):
            page = QtWidgets.QWidget()
            outer = QtWidgets.QVBoxLayout(page)
            bar = QtWidgets.QHBoxLayout()
            self.config_label = QtWidgets.QLabel(str(self.config_path))
            self.config_label.setObjectName("muted")
            bar.addWidget(self.config_label, 1)
            for text, function in (("Load…", self._load_config), ("Save", self._save_config),
                                   ("Save as…", self._save_config_as), ("Defaults", self._defaults)):
                bar.addWidget(self._button(text, function))
            bar.addWidget(self._button("Apply to controller", self._apply_config, True,
                                       "Send this configuration to the running controller (idle only)"))
            outer.addLayout(bar)
            self.config_error = QtWidgets.QLabel("")
            self.config_error.setObjectName("warning")
            self.config_error.setWordWrap(True)
            outer.addWidget(self.config_error)
            scroll = QtWidgets.QScrollArea()
            scroll.setWidgetResizable(True)
            holder = QtWidgets.QWidget()
            columns = QtWidgets.QHBoxLayout(holder)
            column_layouts = [QtWidgets.QVBoxLayout() for _ in range(3)]
            for layout in column_layouts:
                columns.addLayout(layout, 1)
            general = QtWidgets.QGroupBox("General")
            form = QtWidgets.QFormLayout(general)
            self._add_field(form, "", "backend", self.config.backend)
            self._add_field(form, "", "record_dir", self.config.record_dir)
            column_layouts[0].addWidget(general)
            placement = {"device": 0, "encoders": 0, "output": 1, "hoist": 1, "failsafe": 1, "safety": 2, "loop": 2,
                         "simulation": 2, "network": 2}
            for section, column in placement.items():
                box = QtWidgets.QGroupBox(SECTION_TITLES[section])
                form = QtWidgets.QFormLayout(box)
                value = getattr(self.config, section)
                for item in fields(value):
                    self._add_field(form, section, item.name, getattr(value, item.name))
                if section == "output":
                    self.duty_preview = QtWidgets.QLabel("")
                    self.duty_preview.setObjectName("readout")
                    form.addRow("Duty preview", self.duty_preview)
                column_layouts[column].addWidget(box)
            for layout in column_layouts:
                layout.addStretch()
            scroll.setWidget(holder)
            outer.addWidget(scroll, 1)
            return page

        def _add_field(self, form, section: str, name: str, value):
            key = (section, name)
            if key in CHOICES:
                widget = QtWidgets.QComboBox()
                widget.addItems(list(CHOICES[key]))
                widget.currentIndexChanged.connect(self._form_changed)
            elif isinstance(value, bool):
                widget = QtWidgets.QCheckBox()
                widget.toggled.connect(self._form_changed)
            elif key in OPTIONAL_INT:
                widget = QtWidgets.QLineEdit()
                widget.setPlaceholderText("none")
                widget.textChanged.connect(self._form_changed)
            elif isinstance(value, int):
                widget = QtWidgets.QSpinBox()
                widget.setRange(-1_000_000, 1_000_000)
                widget.valueChanged.connect(self._form_changed)
            elif isinstance(value, float):
                widget = QtWidgets.QDoubleSpinBox()
                widget.setRange(-1e7, 1e7)
                widget.setDecimals(12 if 0 < abs(value) < 1e-3 else 6)   # never round a calibration away
                widget.setSingleStep(abs(value) / 10 if value else 0.1)
                widget.valueChanged.connect(self._form_changed)
            else:
                widget = QtWidgets.QLineEdit()
                widget.textChanged.connect(self._form_changed)
            tooltip = TOOLTIPS.get(key)
            if tooltip:
                widget.setToolTip(tooltip)
            widget.setMaximumWidth(240 if isinstance(widget, QtWidgets.QLineEdit) else 160)
            self._form[key] = widget
            label = name.replace("_", " ")
            form.addRow(label, widget)


        # ------------------------------------------------------------------ PoKeys I/O tab
        def _build_io_tab(self):
            page = QtWidgets.QWidget()
            outer = QtWidgets.QHBoxLayout(page)
            left = self._scroll_column(outer)

            find = QtWidgets.QGroupBox("Find PoKeys on the network")
            grid = QtWidgets.QGridLayout(find)
            grid.addWidget(self._button("Search network", self._discover,
                                        tooltip="Broadcast the PoKeys discovery request (UDP 20055) on this PC's networks"),
                           0, 0)
            grid.addWidget(self._button("Use selected", self._use_discovered, True,
                                        tooltip="Put the address and serial of the selected device in the configuration"),
                           0, 1)
            self.discovery_table = QtWidgets.QTableWidget(0, 4)
            self.discovery_table.setHorizontalHeaderLabels(["Address", "Serial", "Type", "Firmware"])
            self.discovery_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
            self.discovery_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
            self.discovery_table.setMaximumHeight(140)
            self.discovery_table.horizontalHeader().setStretchLastSection(True)
            grid.addWidget(self.discovery_table, 1, 0, 1, 2)
            self.discovery_label = QtWidgets.QLabel("Not searched yet. The PC must be on the PoKeys subnet.")
            self.discovery_label.setObjectName("muted")
            self.discovery_label.setWordWrap(True)
            grid.addWidget(self.discovery_label, 2, 0, 1, 2)
            left.addWidget(find)

            mapping = QtWidgets.QGroupBox("Map PoKeys I/O to the controller")
            form = QtWidgets.QGridLayout(mapping)
            self.map_cart = QtWidgets.QComboBox()
            self.map_pole = QtWidgets.QComboBox()
            for combo in (self.map_cart, self.map_pole):
                combo.addItems(list(SENSOR_SOURCES))
                combo.setMaximumWidth(150)
            form.addWidget(QtWidgets.QLabel("Cart position"), 0, 0)
            form.addWidget(self.map_cart, 0, 1)
            form.addWidget(self._button("Detect: move the cart", lambda: self._start_detect("cart"),
                                        tooltip="Press, then push the cart by hand for 3 s; the input that changes "
                                                "most is selected"), 0, 2)
            form.addWidget(QtWidgets.QLabel("Pole angle"), 1, 0)
            form.addWidget(self.map_pole, 1, 1)
            form.addWidget(self._button("Detect: swing the pole", lambda: self._start_detect("pole")), 1, 2)
            form.addWidget(QtWidgets.QLabel("Command output"), 2, 0)
            self.map_output = QtWidgets.QComboBox()
            self.map_output.addItem("none (monitor only)", ("none", None))
            for channel in range(1, 5):
                self.map_output.addItem(f"Pendl AOUT{channel} (MATLAB interface, signed ±10 V)",
                                        ("pendl_analog", channel))
            for channel in range(1, INDUSTRIAL_CHANNELS + 1):
                self.map_output.addItem(f"57Industrial analog output AO{channel}", ("analog_out", channel))
            for channel, pin in enumerate((22, 21, 20, 19, 18, 17), start=1):
                self.map_output.addItem(f"PWM{channel} (pin {pin}) + filter", ("pwm_linear", channel))
            self.map_output.setToolTip("Where the amplifier command voltage comes from. Calibrate the volts in the "
                                       "Hardware configuration tab (multimeter) before enabling the amplifier.")
            form.addWidget(self.map_output, 2, 1, 1, 2)
            form.addWidget(QtWidgets.QLabel("Cable length"), 3, 0)
            self.map_hoist = QtWidgets.QComboBox()
            self.map_hoist.addItem("none (no hoist)")
            self.map_hoist.addItems(list(SENSOR_SOURCES))
            self.map_hoist.setMaximumWidth(150)
            form.addWidget(self.map_hoist, 3, 1)
            form.addWidget(self._button("Detect: move the cable", lambda: self._start_detect("hoist"),
                                        tooltip="Press, then wind the cable (or turn the drum) for 3 s"), 3, 2)
            form.addWidget(QtWidgets.QLabel("Cable output"), 4, 0)
            self.map_hoist_mode = QtWidgets.QComboBox()
            self.map_hoist_mode.addItems(list(HOIST_MODE_CHOICES))
            self.map_hoist_mode.setMaximumWidth(150)
            self.map_hoist_mode.setToolTip(TOOLTIPS[("hoist", "output_mode")])
            form.addWidget(self.map_hoist_mode, 4, 1)
            self.map_hoist_channel = QtWidgets.QSpinBox()
            self.map_hoist_channel.setRange(1, INDUSTRIAL_CHANNELS)
            self.map_hoist_channel.setValue(2)
            self.map_hoist_channel.setPrefix("channel ")
            self.map_hoist_channel.setToolTip("Channel in the cable's output mode (PWM channel, AO or AOUT number); "
                                              "in the cart's mode not the cart's own channel")
            form.addWidget(self.map_hoist_channel, 4, 2)
            self.detect_label = QtWidgets.QLabel("")
            self.detect_label.setObjectName("warning")
            self.detect_label.setWordWrap(True)
            form.addWidget(self.detect_label, 5, 0, 1, 3)
            form.addWidget(self._button("Use mapping in configuration", self._use_mapping, True,
                                        tooltip="Copy this mapping into the Hardware configuration form"), 6, 0, 1, 2)
            form.addWidget(self._button("Apply to controller", self._apply_config,
                                        tooltip="Send the configuration to the controller (idle only); it reconnects"),
                           6, 2)
            left.addWidget(mapping)
            hint = QtWidgets.QLabel(
                "<b>How to map</b><ol>"
                "<li>Set connection <i>udp</i>, address and serial (or <i>Search network → Use selected</i>), "
                "output <i>none</i>, then Start controller and Connect.</li>"
                "<li>The table shows every counter and input live; rows that change light up.</li>"
                "<li>Press <i>Detect</i> and move the cart (or swing the pole) by hand.</li>"
                "<li>Choose the command output, <i>Use mapping</i>, check scale/sign in Hardware configuration, "
                "<i>Apply to controller</i>.</li></ol>"
                "Encoders 1-25 are read as set up in the PoKeys configuration application.")
            hint.setWordWrap(True)
            hint.setObjectName("muted")
            left.addWidget(hint)
            left.addStretch()
            self._fit_column(left)

            right = QtWidgets.QVBoxLayout()
            outer.addLayout(right, 1)
            self.io_device_label = QtWidgets.QLabel("Live I/O appears here while the controller is connected and idle.")
            self.io_device_label.setObjectName("muted")
            right.addWidget(self.io_device_label)
            self.io_table = QtWidgets.QTableWidget(0, 4)
            self.io_table.setHorizontalHeaderLabels(["Input (source name)", "Raw value", "Change (last 2 s)", "Mapped"])
            self.io_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
            self.io_table.verticalHeader().setVisible(False)
            self.io_table.verticalHeader().setDefaultSectionSize(22)
            self.io_table.setWordWrap(False)
            header = self.io_table.horizontalHeader()
            header.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Stretch)
            for column in (1, 2, 3):
                header.setSectionResizeMode(column, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
            self.io_table.setFont(QtGui.QFont("Consolas", 9))
            right.addWidget(self.io_table, 1)
            self._io_history: list[tuple[float, dict[str, int]]] = []
            self._io_rows: dict[str, int] = {}
            self._detect: dict[str, Any] | None = None
            return page

        @staticmethod
        def io_channels(io: dict[str, Any]) -> list[tuple[str, int, str]]:
            """Flatten an I/O snapshot into (source name, raw value, description) rows."""
            rows = []
            for index, value in enumerate(io.get("encoders") or []):
                if index == 25:
                    rows.append(("ultrafast", value, "ultra-fast encoder (pins 8/12)"))
                else:
                    note = f" = fast{index + 1} when fast encoders are on" if index < 3 else ""
                    rows.append((f"encoder{index + 1}", value, f"encoder {index + 1}{note}"))
            industrial = io.get("industrial") or {}
            for index, value in enumerate(industrial.get("analog_inputs") or []):
                rows.append((f"ai{index + 1}", value, f"57Industrial analog input {index + 1}"))
            for index, value in enumerate(industrial.get("digital_inputs") or []):
                rows.append((f"di{index + 1}", int(bool(value)), f"57Industrial digital input {index + 1} (not mappable)"))
            pendl = io.get("pendl") or {}
            for index, value in enumerate(pendl.get("analog_inputs_v") or []):
                rows.append((f"pendl_ai{index + 1}", int(round(value * 1000)),
                             f"Pendl analog input {index + 1} in mV (from the last 0x3F reply; not mappable)"))
            for index, value in enumerate(pendl.get("encoders") or []):
                rows.append((f"pendl_enc{index + 1}", value, f"Pendl 0x3F encoder {index + 1} (diagnostic only)"))
            for index, value in enumerate(pendl.get("counts") or []):
                rows.append((f"aout{index + 1}", value, f"Pendl AOUT{index + 1} command counts (sent)"))
            for index, value in enumerate(io.get("adc") or []):
                rows.append((f"adc{41 + index}", value, f"PoKeys57 analog pin {41 + index}"))
            return rows

        def _update_io(self, io: dict[str, Any]) -> None:
            if not hasattr(self, "io_table"):
                return
            device = io.get("device") or {}
            errors = [f"{key}: {value}" for key, value in io.items() if key.endswith("_error")]
            self.io_device_label.setText(
                f"{device.get('hw_name', '?')} · serial {device.get('serial', '?')} · firmware {device.get('firmware', '?')}"
                + (" · " + " · ".join(errors) if errors else ""))
            rows = self.io_channels(io)
            now = time.monotonic()
            values = {name: value for name, value, _ in rows}
            self._io_history.append((now, values))
            self._io_history = [item for item in self._io_history if now - item[0] <= 2.0]
            oldest = self._io_history[0][1]
            mapped = {self.config.encoders.cart_source: "cart", self.config.encoders.pole_source: "pole"}
            if self.config.hoist.enabled:
                mapped[self.config.hoist.source] = "cable"
            if self.io_table.rowCount() != len(rows):
                self.io_table.setRowCount(len(rows))
                self._io_rows = {}
            for row, (name, value, description) in enumerate(rows):
                self._io_rows[name] = row
                change = value - oldest.get(name, value)
                tag = mapped.get(name) or mapped.get(f"fast{name[7:]}" if name in ("encoder1", "encoder2", "encoder3") else "", "")
                cells = (f"{name:<10} {description}", f"{value:,}", f"{change:+,}" if change else "", tag)
                for column, text in enumerate(cells):
                    item = self.io_table.item(row, column)
                    if item is None:
                        item = QtWidgets.QTableWidgetItem()
                        self.io_table.setItem(row, column, item)
                    item.setText(text)
                    item.setBackground(QtGui.QColor("#4a3d12") if change else QtGui.QColor("#152236"))
            if self._detect is not None:
                self._detect_step(now, values)

        def _start_detect(self, kind: str) -> None:
            if not self._io_history:
                self.detect_label.setText("No live I/O yet: start the controller and connect (idle).")
                return
            self._detect = {"kind": kind, "start": time.monotonic(), "baseline": dict(self._io_history[-1][1]),
                            "peak": {}}
            what = {"cart": "push the cart along the rail", "pole": "swing the pole by hand",
                    "hoist": "wind the cable (or turn the drum) by hand"}[kind]
            self.detect_label.setText(f"Detecting: {what} now (3 s)…")

        def _detect_step(self, now: float, values: dict[str, int]) -> None:
            detect = self._detect
            for name, value in values.items():
                if name.startswith(("di", "pendl_", "aout")):
                    continue
                change = abs(value - detect["baseline"].get(name, value))
                detect["peak"][name] = max(detect["peak"].get(name, 0), change)
            if now - detect["start"] < 3.0:
                return
            self._detect = None
            taken = {"cart": {self.map_pole.currentText()}, "pole": {self.map_cart.currentText()},
                     "hoist": {self.map_cart.currentText(), self.map_pole.currentText()}}[detect["kind"]]
            ranked = sorted(((change, name) for name, change in detect["peak"].items() if name not in taken),
                            reverse=True)
            if not ranked or ranked[0][0] < 3:
                self.detect_label.setText("Nothing changed. Is the encoder powered and wired, and set up in the PoKeys "
                                          "configuration application?")
                return
            change, name = ranked[0]
            combo = {"cart": self.map_cart, "pole": self.map_pole, "hoist": self.map_hoist}[detect["kind"]]
            combo.setCurrentText(name)
            runner = f"; next: {ranked[1][1]} ({ranked[1][0]:,})" if len(ranked) > 1 and ranked[1][0] >= 3 else ""
            self.detect_label.setText(f"{detect['kind'].capitalize()}: {name} changed by {change:,}{runner}. "
                                      "Check it, then 'Use mapping in configuration'.")

        def _use_mapping(self) -> None:
            cart, pole = self.map_cart.currentText(), self.map_pole.currentText()
            if cart == pole:
                self._error("Cart and pole must use different inputs")
                return
            mode, channel = self.map_output.currentData()
            self._form[("encoders", "cart_source")].setCurrentText(cart)
            self._form[("encoders", "pole_source")].setCurrentText(pole)
            hoist = self.map_hoist.currentIndex() > 0
            self._form[("hoist", "enabled")].setChecked(hoist)
            if hoist:
                self._form[("hoist", "source")].setCurrentText(self.map_hoist.currentText())
                self._form[("hoist", "output_channel")].setValue(self.map_hoist_channel.value())
                self._form[("hoist", "output_mode")].setCurrentText(self.map_hoist_mode.currentText())
            self._form[("output", "mode")].setCurrentText(mode)
            if mode in ("analog_out", "pendl_analog"):
                self._form[("output", "analog_channel")].setValue(channel)
            elif mode == "pwm_linear":
                self._form[("output", "pwm_channel")].setValue(channel)
            self._form_changed()
            cable = (f", cable = {self.map_hoist.currentText()} on {self.map_hoist_mode.currentText()} channel "
                     f"{self.map_hoist_channel.value()}"
                     if hoist else "")
            self._console_line(f"Mapping: cart = {cart}, pole = {pole}, output = {self.map_output.currentText()}"
                               f"{cable}. Check scales and signs, then Apply to controller.")
            self.tabs.setCurrentIndex(self.tabs.count() - 1)

        def _sync_mapping_from_config(self, config: HardwareConfig) -> None:
            if not hasattr(self, "map_cart"):
                return
            self.map_cart.setCurrentText(config.encoders.cart_source)
            self.map_pole.setCurrentText(config.encoders.pole_source)
            if config.hoist.enabled:
                self.map_hoist.setCurrentText(config.hoist.source)
            else:
                self.map_hoist.setCurrentIndex(0)
            self.map_hoist_channel.setValue(config.hoist.output_channel)
            self.map_hoist_mode.setCurrentText(config.hoist.output_mode)
            out = config.output
            channel = (out.analog_channel if out.mode in ("analog_out", "pendl_analog")
                       else out.pwm_channel if out.uses_pwm else None)
            for index in range(self.map_output.count()):
                if self.map_output.itemData(index) == (out.mode if out.mode != "pwm_sign_magnitude" else "pwm_linear",
                                                       channel):
                    self.map_output.setCurrentIndex(index)
                    break

        def _discover(self) -> None:
            from .pokeys import discover_network
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
            try:
                found = discover_network(0.8)
            except OSError as error:
                found = []
                self._error(f"Network search failed: {error}")
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()
            self._discovered = found
            self.discovery_table.setRowCount(len(found))
            for row, item in enumerate(found):
                for column, text in enumerate((item["address"], str(item["serial"]), item["hw_name"], item["firmware"])):
                    self.discovery_table.setItem(row, column, QtWidgets.QTableWidgetItem(text))
            if found:
                self.discovery_table.selectRow(0)
            self.discovery_label.setText(f"{len(found)} device(s) found." if found else
                                         "No PoKeys answered. Check that this PC is on the PoKeys subnet "
                                         "(e.g. 192.168.88.x) and that the firewall allows UDP 20055.")

        def _use_discovered(self) -> None:
            found = getattr(self, "_discovered", [])
            row = self.discovery_table.currentRow()
            if not 0 <= row < len(found):
                self._error("Search the network and select a device first")
                return
            item = found[row]
            self._form[("device", "connection")].setCurrentText("udp")
            self._form[("device", "address")].setText(item["address"])
            self._form[("device", "serial")].setText(str(item["serial"]))
            self._form[("", "backend")].setCurrentText("pokeys")
            self.backend_combo.setCurrentIndex(self.backend_combo.findData("pokeys"))
            self._form_changed()
            self._console_line(f"Using {item['hw_name']} at {item['address']} (serial {item['serial']}); "
                               "save or apply the configuration")

        # ------------------------------------------------------------------ config form
        def _config_to_form(self, config: HardwareConfig) -> None:
            self._loading_form = True
            try:
                data = config.to_dict()
                for (section, name), widget in self._form.items():
                    value = data[name] if not section else data[section][name]
                    if isinstance(widget, QtWidgets.QComboBox):
                        widget.setCurrentText(str(value))
                    elif isinstance(widget, QtWidgets.QCheckBox):
                        widget.setChecked(bool(value))
                    elif isinstance(widget, QtWidgets.QSpinBox):
                        widget.setValue(int(value))
                    elif isinstance(widget, QtWidgets.QDoubleSpinBox):
                        widget.setValue(float(value))
                    else:
                        widget.setText("" if value is None else str(value))
                index = self.backend_combo.findData(config.backend)
                self.backend_combo.blockSignals(True)
                self.backend_combo.setCurrentIndex(max(0, index))
                self.backend_combo.blockSignals(False)
            finally:
                self._loading_form = False
            self._sync_mapping_from_config(config)
            self._form_changed()

        def _form_to_config(self) -> HardwareConfig:
            data = HardwareConfig().to_dict()
            for (section, name), widget in self._form.items():
                if isinstance(widget, QtWidgets.QComboBox):
                    value = widget.currentText()
                elif isinstance(widget, QtWidgets.QCheckBox):
                    value = widget.isChecked()
                elif isinstance(widget, QtWidgets.QSpinBox):
                    value = widget.value()
                elif isinstance(widget, QtWidgets.QDoubleSpinBox):
                    value = widget.value()
                else:
                    text = widget.text().strip()
                    if (section, name) in OPTIONAL_STR:
                        value = text or None
                    elif (section, name) in OPTIONAL_INT:
                        if not text:
                            value = None
                        else:
                            try:
                                value = int(text)
                            except ValueError:
                                raise ValueError(f"{section}.{name} must be a whole number or blank") from None
                    else:
                        value = text
                if section:
                    data[section][name] = value
                else:
                    data[name] = value
            return HardwareConfig.from_dict(data)

        def _form_changed(self, *args) -> None:
            if getattr(self, "_loading_form", False) or not hasattr(self, "config_error"):
                return
            try:
                config = self._form_to_config()
            except (ValueError, TypeError) as error:
                self.config_error.setText(f"Invalid: {error}")
                return
            self.config_error.setText("")
            out = config.output
            parts = []
            if out.mode == "none":
                parts.append("No output mapped: monitoring only")
            if out.mode == "pendl_analog":
                from .pokeys import pendl_voltage_to_counts
                for volts in (-out.amplifier_voltage_limit, -1.0, 0.0, 1.0, out.amplifier_voltage_limit):
                    command = -volts if out.invert else volts
                    counts = pendl_voltage_to_counts(command, out.pendl_max_power_pct)
                    wire = counts.to_bytes(2, "little", signed=True).hex(" ").upper()
                    parts.append(f"{volts:+.1f} V → AOUT{out.analog_channel} = {counts} → {wire}")
                parts.append("signed int16, ±10 V full scale (calibration fields unused)")
            for volts in ((-out.amplifier_voltage_limit, 0.0, out.amplifier_voltage_limit)
                          if out.mode not in ("none", "pendl_analog") else ()):
                duty, negative = out.duty_for_volts(volts)
                if out.mode == "analog_out":
                    parts.append(f"{volts:+.1f} V → AO{out.analog_channel} = {round(duty * out.analog_max_counts)}")
                else:
                    parts.append(f"{volts:+.1f} V → {100 * duty:.1f} %" + (" (dir −)" if negative else ""))
            if out.uses_pwm:
                parts.append(f"period {out.pwm_period_counts} counts on pin {out.pwm_pin}")
            self.duty_preview.setText("\n".join(parts))

        def _backend_changed(self) -> None:
            widget = self._form.get(("", "backend"))
            if widget is not None:
                widget.setCurrentText(self.backend_combo.currentData())

        def _load_config(self):
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load hardware configuration",
                                                            str(self.config_path.parent), "JSON (*.json)")
            if not path:
                return
            try:
                config = load_hardware_config(path)
            except (OSError, ValueError) as error:
                self._error(f"Could not load {path}: {error}")
                return
            self.config_path = Path(path).resolve()
            self.config_label.setText(str(self.config_path))
            self.config = config
            self._config_to_form(config)
            self._console_line(f"Loaded configuration {self.config_path}")

        def _save_config(self, path: Path | None = None):
            try:
                config = self._form_to_config()
                save_hardware_config(config, path or self.config_path)
            except (OSError, ValueError) as error:
                self._error(f"Could not save the configuration: {error}")
                return False
            self.config = config
            if path is not None:
                self.config_path = Path(path).resolve()
                self.config_label.setText(str(self.config_path))
            self._console_line(f"Saved configuration {path or self.config_path}")
            return True

        def _save_config_as(self):
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save hardware configuration",
                                                            str(self.config_path), "JSON (*.json)")
            if path:
                self._save_config(Path(path))

        def _defaults(self):
            self._config_to_form(HardwareConfig())
            self._console_line("Form reset to defaults (not saved)")

        def _apply_config(self):
            try:
                config = self._form_to_config()
            except ValueError as error:
                self._error(f"Configuration not applied: {error}")
                return
            self.config = config
            self._send("set_config", config=config.to_dict())

        # ------------------------------------------------------------------ process
        def _session_config(self) -> Path:
            config = self._form_to_config()
            self.config = config
            path = self.project_root / "gui_jobs" / "hardware_session_config.json"
            save_hardware_config(config, path)
            return path

        def _start_controller(self):
            if self.client.is_alive():
                self._console_line("A controller already answers on this port; attached to it")
                return
            if self.job is not None and self.job.running():
                self._console_line("The controller process is starting…")
                return
            try:
                path = self._session_config()
                port = self.config.network.command_port
                self.client.set_target(port)
                arguments = controller_arguments(config=path, backend=self.config.backend, port=port,
                                                 policy=self.policy_path.text().strip() or None)
                log = self.project_root / "gui_jobs" / f"hardware_controller_{os.urandom(6).hex()}.log"
                self.job = launch_detached(arguments, project_root=self.project_root, log_path=log, kind="controller")
            except (OSError, ValueError) as error:
                self._error(f"Could not start the controller: {error}")
                return
            self._console_line(f"Started controller PID {self.job.pid} ({self.config.backend}). Log: {self.job.log_path}")
            QtCore.QTimer.singleShot(1200, lambda: self._send("connect") if self.client.is_alive() else None)

        def _open_records(self):
            folder = Path(self.config.record_dir)
            folder = folder if folder.is_absolute() else self.project_root / folder
            folder.mkdir(parents=True, exist_ok=True)
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(folder)))

        # ------------------------------------------------------------------ policy
        def _browse_policy(self):
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Choose a policy bundle",
                                                            str(self.project_root / "hardware_policies"),
                                                            "Policy bundle (*.npz)")
            if path:
                self.policy_path.setText(path)
                self._show_bundle(path)

        def _show_bundle(self, path):
            try:
                self.policy_label.setText(describe_bundle(bundle_summary(path)))
            except (OSError, ValueError) as error:
                self.policy_label.setText(f"Not a valid bundle: {error}")

        def _load_policy(self):
            path = self.policy_path.text().strip()
            if not path:
                self._error("Choose a policy bundle first")
                return
            self._send("load_policy", path=str(Path(path).expanduser().resolve()))

        def _export_snapshot(self):
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Choose a training snapshot", str(self.project_root / "runs"),
                "Snapshot pointer or actor (*.json *.pt)")
            if not path:
                return
            snapshot = Path(path)
            run = snapshot.parent.parent.name if snapshot.parent.name == "snapshots" else snapshot.parent.name
            output = self.project_root / "hardware_policies" / f"{run}_{snapshot.stem}.npz"
            log = self.project_root / "gui_jobs" / f"hardware_export_{os.urandom(6).hex()}.log"
            try:
                self.export_job = launch_detached(export_arguments(snapshot=snapshot, output=output),
                                                  project_root=self.project_root, log_path=log, kind="export")
            except (OSError, ValueError) as error:
                self._error(f"Could not start the export: {error}")
                return
            self._export_output = output
            self._console_line(f"Exporting {snapshot} → {output} (log {log})")

        def _check_export(self):
            job = self.export_job
            if job is None or job.running():
                return
            self.export_job = None
            code = job.process.returncode
            try:
                tail = job.log_path.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1:]
            except OSError:
                tail = []
            if code == 0 and self._export_output is not None and self._export_output.is_file():
                self.policy_path.setText(str(self._export_output))
                self._show_bundle(self._export_output)
                self._console_line(f"Export finished: {self._export_output}")
            else:
                self._error(f"Export failed (exit {code}). {' '.join(tail)} See {job.log_path}")

        # ------------------------------------------------------------------ run controls
        def _stop(self):
            self._send("stop")

        def _reference_value_changed(self, value):
            self._reference_editing = True
            self.ref_slider.blockSignals(True)
            self.ref_slider.setValue(int(round(value * 1000)))
            self.ref_slider.blockSignals(False)
            self._update_reference_warning(value)

        def _update_reference_warning(self, value):
            policy = (self.status or {}).get("policy") or {}
            trained = policy.get("reference_range")
            if isinstance(trained, (int, float)) and abs(value) > trained + 1e-9:
                self.ref_warning.setText(f"Outside the trained range ±{trained:.3f} m: the policy never saw such targets.")
            else:
                self.ref_warning.setText("")

        def _slider_released(self):
            self._reference_editing = False
            if self.apply_on_release.isChecked():
                self._apply_reference()

        def _apply_reference(self):
            self._reference_editing = False
            self._send("set_reference", x_ref=round(self.ref_spin.value(), 4))

        def _apply_program(self):
            mode = self.program_combo.currentText()
            args: dict[str, Any] = {"mode": mode}
            if mode != "manual":
                args.update(period_s=self.program_period.value(), amplitude=self.program_amplitude.value())
            if mode == "sequence":
                try:
                    args["values"] = parse_numbers(self.program_values.text())
                except ValueError as error:
                    self._error(f"Sequence values: {error}")
                    return
            self._send("reference_program", **args)

        def _start_policy(self):
            extra = {"reward_inputs": self._reward_values()} if self._reward_rows else {}
            self._send("start_policy", duration_s=self.run_duration.value(), reference=round(self.ref_spin.value(), 4),
                       skip_rest_check=self.skip_rest.isChecked(), **extra)

        # ------------------------------------------------------------------ reward inputs (tuning)
        def _rebuild_reward_rows(self, ranges):
            """Show one slider + spin box per reward input of the loaded policy (the box hides when it has none)."""
            ranges = list(ranges or ())[:len(self._reward_pool)]
            self._reward_ranges = ranges or None
            self._reward_rows = self._reward_pool[:len(ranges)]
            for index, (label, slider, spin) in enumerate(self._reward_pool):
                shown = index < len(ranges)
                for widget in (label, slider, spin):
                    widget.setVisible(shown)
                if not shown:
                    continue
                low, high = ranges[index]
                label.setText(f"input{index + 1}  [{low:g} … {high:g}]")
                slider.setEnabled(high > low)
                spin.blockSignals(True)
                spin.setRange(low, high)
                spin.setSingleStep(max((high - low) / 100.0, 0.001))
                spin.setValue(0.5 * (low + high))
                spin.blockSignals(False)
                self._set_reward_slider(index, spin.value())
            self.reward_box.setVisible(bool(self._reward_rows))

        def _set_reward_slider(self, index, value):
            low, high = self._reward_ranges[index]
            slider = self._reward_pool[index][1]
            slider.blockSignals(True)
            slider.setValue(int(round(1000 * (value - low) / (high - low))) if high > low else 0)
            slider.blockSignals(False)

        def _reward_slider_moved(self, index, value):
            if not self._reward_ranges or index >= len(self._reward_ranges):
                return
            low, high = self._reward_ranges[index]
            self._reward_pool[index][2].setValue(low + (high - low) * value / 1000.0)

        def _reward_spin_changed(self, index, value):
            if not self._reward_ranges or index >= len(self._reward_ranges):
                return
            self._reward_editing = True
            self._set_reward_slider(index, value)

        def _reward_slider_released(self):
            self._reward_editing = False
            if self.reward_apply_on_release.isChecked():
                self._apply_reward_inputs()

        def _reward_values(self) -> list[float]:
            return [round(spin.value(), 6) for _, _, spin in self._reward_rows]

        def _apply_reward_inputs(self):
            self._reward_editing = False
            if self._reward_rows:
                self._send("set_reward_inputs", values=self._reward_values())

        def _show_reward_inputs(self, status):
            policy = status.get("policy") or {}
            ranges = policy.get("reward_input_ranges")
            ranges = [tuple(float(v) for v in pair) for pair in ranges] if ranges else None
            if ranges != self._reward_ranges:
                self._rebuild_reward_rows(ranges)
            values = status.get("reward_inputs")
            if (not self._reward_rows or not isinstance(values, list) or len(values) != len(self._reward_rows)
                    or self._reward_editing or any(spin.hasFocus() for _, _, spin in self._reward_rows)):
                return
            for index, ((_, _, spin), value) in enumerate(zip(self._reward_rows, values)):
                spin.blockSignals(True)
                spin.setValue(float(value))
                spin.blockSignals(False)
                self._set_reward_slider(index, spin.value())

        def _send_manual(self):
            self._send("manual_voltage", volts=self.manual_volts.value(), duration_s=self.manual_duration.value())

        def _hold_pressed(self):
            self._send("manual_voltage", volts=self.manual_volts.value(),
                       duration_s=self.config.safety.max_manual_duration_s)

        def _start_test(self):
            self._send("test_move", profile=self.test_profile.currentText(), amplitude_v=self.test_amplitude.value(),
                       duration_s=self.test_duration.value(), period_s=self.test_period.value())

        def _zero_encoders(self):
            self._send("zero_encoders")

        def _measure_latency(self):
            self.latency_label.setText("Measuring…")
            self._send("measure_latency", samples=self.latency_samples.value())

        # ------------------------------------------------------------------ polling
        def _poll(self):
            if self._closing:
                return
            self.client.heartbeat()
            result = self.client.poll()
            if result.telemetry:
                self.buffer.extend(result.telemetry)
            for entry in result.logs:
                self._console_line(str(entry.get("message", "")), entry.get("level", "info"))
            for ack in result.acks:
                self._handle_ack(ack)
            if result.statuses:
                self._apply_status(result.statuses[-1])
            alive = self.client.is_alive()
            if alive != self._last_link_alive:
                self._last_link_alive = alive
                if not alive:
                    self.status = None
                    self.mode_label.setText("OFFLINE")
                    self.mode_label.setStyleSheet(f"color:{MODE_COLORS['offline']}")
                    self.link_label.setText(f"No controller on udp://127.0.0.1:{self.client.target[1]} — "
                                            "press Start controller")
                    self._update_buttons()
            self._check_export()

        def _handle_ack(self, ack: dict[str, Any]):
            cmd = ack.get("cmd")
            if cmd == "heartbeat" and ack.get("ok"):
                return
            if not ack.get("ok"):
                if cmd == "measure_latency":
                    self.latency_label.setText("")
                if cmd == "heartbeat" and ack.get("timeout"):
                    return
                self._error(f"{cmd}: {ack.get('error')}")
                return
            result = ack.get("result")
            if cmd == "measure_latency" and isinstance(result, dict):
                self.latency_label.setText(
                    "read {read_mean_ms:.2f} ms (max {read_max_ms:.2f})\nwrite {write_mean_ms:.2f} ms (max {write_max_ms:.2f})"
                    "\ncycle {cycle_mean_ms:.2f} ms (p99 {cycle_p99_ms:.2f}, max {cycle_max_ms:.2f})".format(**result))
            elif cmd == "load_policy" and isinstance(result, dict):
                self.policy_label.setText(describe_bundle(result))
            elif cmd == "set_hoist_length" and isinstance(result, dict):
                self._form[("hoist", "ref_counts")].setValue(int(result["ref_counts"]))
                self._form[("hoist", "ref_length_m")].setValue(float(result["ref_length_m"]))
                self._console_line(f"Cable reference: {result['ref_length_m']:.4f} m at raw {result['ref_counts']:,}. "
                                   "Save the configuration to keep it.")
            if cmd not in ("status", "heartbeat"):
                self.statusBar().showMessage(f"{cmd}: ok", 4000)

        def _apply_status(self, status: dict[str, Any]):
            self.status = status
            if status.get("io"):
                self._update_io(status["io"])
            mode = str(status.get("mode", "unknown"))
            self.mode_label.setText(mode.upper() + (" (ramping)" if status.get("ramping") else ""))
            self.mode_label.setStyleSheet(f"color:{MODE_COLORS.get(mode, '#dbe6f3')}")
            backend = status.get("backend", "?")
            info = status.get("backend_info") or {}
            device = info.get("device") or {}
            detail = f"{backend}" + (f" · {device.get('hw_name')} #{device.get('serial')}" if device.get("hw_name") else "")
            self.link_label.setText(f"Controller udp://127.0.0.1:{self.client.target[1]} · "
                                    f"{'connected' if status.get('connected') else 'not connected'} · {detail}")
            fault = status.get("fault")
            self.fault_label.setText(f"FAULT: {fault}" if fault else "")
            policy = status.get("policy")
            if policy:
                self.policy_label.setText(describe_bundle(policy))
            reference = status.get("reference")
            if isinstance(reference, (int, float)) and not self._reference_editing and not self.ref_spin.hasFocus():
                self.ref_spin.blockSignals(True)
                self.ref_spin.setValue(float(reference))
                self.ref_spin.blockSignals(False)
                self.ref_slider.blockSignals(True)
                self.ref_slider.setValue(int(round(float(reference) * 1000)))
                self.ref_slider.blockSignals(False)
                self._update_reference_warning(float(reference))
            self._show_reward_inputs(status)
            self._show_hoist(status)
            timing = status.get("timing") or {}
            if timing.get("period_mean_ms") is not None:
                self.statusBar().showMessage(
                    "loop {period_mean_ms:.2f} ms (max {period_max_ms:.1f}) · USB I/O {io_mean_ms:.2f} ms "
                    "(max {io_max_ms:.1f}) · late ticks {overruns} · ticks {ticks}".format(**timing))
            elapsed, duration = status.get("run_elapsed_s"), status.get("run_duration_s")
            run = ""
            if isinstance(elapsed, (int, float)):
                run = f"running {elapsed:.1f} s" + (f" / {duration:g} s" if duration else "")
            self._run_text = run
            self._update_buttons()

        def _update_buttons(self):
            status = self.status or {}
            alive = self.status is not None
            mode = status.get("mode")
            connected = bool(status.get("connected"))
            idle = mode == "idle" and not status.get("ramping")
            self.start_button.setEnabled(not alive)
            self.connect_button.setEnabled(alive and not connected and mode != "fault")
            self.disconnect_button.setEnabled(alive and connected and mode in ("idle", "fault"))
            self.reset_button.setEnabled(alive and mode == "fault")
            self.shutdown_button.setEnabled(alive)
            self.start_policy_button.setEnabled(alive and idle and bool(status.get("policy")))
            for button in getattr(self, "hoist_buttons", ()):          # cable: configured, connected, cart idle
                button.setEnabled(alive and connected and idle and bool(status.get("hoist")))

        def _refresh_plots(self):
            if self._closing or self._plots_closed:
                return
            data = self.buffer.window(PLOT_SECONDS)
            if len(data["t"]):
                t = data["t"]
                self.x_curve.setData(t, data["x"])
                ref = data["x_ref"]
                finite = np.isfinite(ref)
                self.ref_curve.setData(t[finite], ref[finite]) if finite.any() else self.ref_curve.setData([], [])
                self.sway_curve.setData(t, sway_degrees(data["phi"]))
                self.volt_curve.setData(t, data["volts"])
                self.period_curve.setData(t, data["period_ms"])
                self.io_curve.setData(t, data["io_ms"])
                end = float(t[-1])
                self.position_plot.setXRange(max(0.0, end - PLOT_SECONDS), max(2.0, end), padding=0.01)
            latest = self.buffer.latest()
            config = self.config
            if latest is None or self.status is None:
                caption = "Waiting for telemetry"
                self.run_view.set_state(0.0, math.pi, None, caption, soft_limit=config.safety.soft_x_limit)
                self.test_view.set_state(0.0, math.pi, None, caption, soft_limit=config.safety.soft_x_limit)
                return
            x, phi, ref, volts = latest["x"], latest["phi"], latest["x_ref"], latest["volts"]
            mode = mode_name(latest["mode"])
            sway = sway_degrees(phi) if math.isfinite(phi) else math.nan
            error = x - ref if math.isfinite(ref) else math.nan
            caption = (f"{mode}   x {x:+.4f} m   x_ref {_format_float(ref if math.isfinite(ref) else None)} m   "
                       f"sway {sway:+.1f}°   {volts:+.2f} V")
            self.run_view.set_state(x, phi, ref, caption, soft_limit=config.safety.soft_x_limit)
            self.test_view.set_state(x, phi, None, caption, soft_limit=config.safety.soft_x_limit)
            measurement = (self.status or {}).get("measurement") or {}
            raw = measurement.get("raw_counts")
            self.sensor_readout.setText(
                f"x {x:+.5f} m    phi {phi:+.4f} rad ({math.degrees(phi):+.1f}°)    sway {sway:+.2f}°\n"
                f"command {volts:+.3f} V    raw counts {raw if raw is not None else '— (simulation)'}")
            lines = [getattr(self, "_run_text", "")]
            if math.isfinite(error):
                lines.append(f"x - x_ref {error:+.4f} m")
            self.run_readout.setText("\n".join(line for line in lines if line))

        # ------------------------------------------------------------------ shutdown
        def _ask_shutdown(self) -> bool:
            answer = QtWidgets.QMessageBox.question(
                self, "Shut down the controller?",
                "This window started the controller process. Shut it down too (0 V, device released)?\n\n"
                "Choose No to keep it running for another GUI.",
                QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
                QtWidgets.QMessageBox.StandardButton.Yes)
            return answer == QtWidgets.QMessageBox.StandardButton.Yes

        def _close_plots(self):
            if self._plots_closed:
                return
            self._plots_closed = True
            plots = tuple(self.findChildren(pg.PlotWidget))
            for plot in plots:
                plot.setXLink(None)
                plot.setYLink(None)
            for plot in plots:
                plot.close()
                plot.deleteLater()

        def closeEvent(self, event):
            if not self._closing:
                self._closing = True
                self.poll_timer.stop()
                self.plot_timer.stop()
                if self.client.is_alive():
                    self._send("stop")
                    if self.job is not None and self.job.running() and self.confirm_shutdown():
                        self._send("shutdown")
                self.client.close()
            self._close_plots()
            event.accept()

        def dispose(self):
            """Idempotent finalizer: stop timers, release the socket, queue Qt destruction (never kills processes)."""
            if self._disposed:
                return
            self._disposed = True
            self.close()
            self._closing = True
            self.poll_timer.stop()
            self.plot_timer.stop()
            self.client.close()
            self._close_plots()
            self.deleteLater()

else:
    class HardwareWindow:                  # pragma: no cover - depends on the environment
        def __init__(self, *args, **kwargs):
            raise RuntimeError("The hardware GUI requires PySide6-Essentials and pyqtgraph. " + QT_IMPORT_ERROR)


def main(argv: list[str] | None = None) -> int:
    """Entry point used by hardware_gui.py."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Operate the PS600 cart-pole through the hardware control process.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Hardware configuration JSON")
    parser.add_argument("--port", type=int, help="Controller UDP port (default from the config)")
    args = parser.parse_args(argv)
    if not QT_AVAILABLE:
        parser.error("Install the GUI requirements (PySide6-Essentials and pyqtgraph). " + QT_IMPORT_ERROR)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    app.setApplicationName("PS600 hardware loop")
    app.setFont(QtGui.QFont("Segoe UI", 10))
    window = HardwareWindow(config_path=args.config, port=args.port)
    window.show()
    try:
        return app.exec()
    finally:
        window.dispose()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


__all__ = ["CHOICES", "HardwareWindow", "QT_AVAILABLE", "QT_IMPORT_ERROR", "main"]
