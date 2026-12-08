"""Standalone Qt interface for comparing recorded experiments with the plant.

Import and simulation jobs run away from the GUI thread. A remembered mapping
is only a draft: neither loading a file nor restarting this window accepts it.
This application never constructs or communicates with an RL learner.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import sys
import threading
from typing import Any

import numpy as np

from ..physics import DIRECTIONAL_FIELDS, DIRECTIONS, SimulatorConfig, directional_friction
from ..simulators.model_file import load_plant_model, save_plant_model
from .data import SignalMapping, load_mat, map_recording
from .preferences import MappingPreferences
from .identification import (DEFAULT_PARAMETERS, FITTABLE_PARAMETERS, IdentificationSettings,
                             identify_parameters)
from .simulation import FitOptions, compare_recording, estimate_initial_state, export_comparison

try:
    from PySide6 import QtCore, QtGui, QtWidgets
    import pyqtgraph as pg
    QT_AVAILABLE = True
except ImportError:
    QT_AVAILABLE = False


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PARAMETER_GROUPS = (
    ("Mechanics", (
        ("cart_mass", "Cart mass [kg]"), ("pole_mass", "Pendulum mass [kg]"),
        ("com_length", "Pivot to centre of mass [m]"), ("pole_length", "Drawing length [m]"),
        ("pole_inertia", "Inertia about pivot [kg m²]"), ("gravity", "Gravity [m/s²]"),
        ("position_limit", "Physical half travel [m]"))),
    ("Actuator and timing", (
        ("force_per_volt", "Command gain [N/V]"), ("force_limit", "Force limit [N]"),
        ("control_dt", "Control sample period [s]"), ("integration_substeps", "Integration substeps"),
        ("input_delay_samples", "Fixed input delay [samples]"))),
    ("Friction", (
        ("cart_static", "Cart static friction [N]"), ("cart_coulomb", "Cart Coulomb friction [N]"),
        ("cart_viscous", "Cart viscous friction [N s/m]"),
        ("pole_coulomb", "Pivot Coulomb friction [N m]"),
        ("pole_viscous", "Pivot viscous friction [N m s/rad]"),
        ("cart_positive_scale", "Positive direction multiplier"),
        ("cart_negative_scale", "Negative direction multiplier"),
        ("cart_smooth_speed", "Cart smoothing speed [m/s]"),
        ("pole_smooth_speed", "Pivot smoothing speed [rad/s]"))),
    ("Friction per direction", tuple(
        (f"{name}_{direction}", f"{text}, {direction} [{unit}]")
        for name, text, unit in (
            ("cart_static", "Cart static friction", "N"),
            ("cart_coulomb", "Cart Coulomb friction", "N"),
            ("cart_viscous", "Cart viscous friction", "N s/m"),
            ("pole_coulomb", "Pivot Coulomb friction", "N m"),
            ("pole_viscous", "Pivot viscous friction", "N m s/rad"))
        for direction in DIRECTIONS)),
    ("Age and sensing", (
        ("age_years", "Age [years]"),
        ("cart_coulomb_multiplier_20y", "Dry friction multiplier at 20 y"),
        ("cart_viscous_multiplier_20y", "Viscous multiplier at 20 y"),
        ("pole_friction_multiplier_20y", "Pivot multiplier at 20 y"),
        ("x_quantum", "Position resolution [m/count]"), ("angle_bins", "Angle counts per turn"),
        ("x_noise_std", "Position noise std [m]"), ("angle_noise_std", "Angle noise std [rad]"))),
)
# Shared friction inputs that have no effect once every direction is explicit.
SHARED_FRICTION_INPUTS = ("cart_static", "cart_coulomb", "cart_viscous", "pole_coulomb",
                          "pole_viscous", "cart_positive_scale", "cart_negative_scale")


def read_simulator_parameters(path: str | Path) -> SimulatorConfig:
    """Read a plant model file, a configuration's simulator section or a bare plant (no Torch)."""
    config = load_plant_model(path).config
    if not isinstance(config, SimulatorConfig):
        raise ValueError(f"{Path(path).name} describes a {type(config).__name__} plant; this fit tool models the PS600")
    return config


if QT_AVAILABLE:
    class _Worker(QtCore.QThread):
        completed = QtCore.Signal(object)
        failed = QtCore.Signal(str)
        progress = QtCore.Signal(float)

        def __init__(self, function, kind, context, parent):
            super().__init__(parent)
            self.function, self.kind, self.context = function, kind, context
            self.cancel_event = threading.Event()

        def run(self):
            try:
                result = self.function(self.cancel_event.is_set, self.progress.emit)
                if not self.cancel_event.is_set():
                    self.completed.emit(result)
            except Exception as error:
                if not self.cancel_event.is_set():
                    self.failed.emit(f"{type(error).__name__}: {error}")


    def _focused_wheel(base):
        """A widget class that ignores the mouse wheel unless it has keyboard focus.

        The pages scroll; without this, wheeling over a field while scrolling
        silently changes a parameter or signal mapping.
        """
        class Guarded(base):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)

            def wheelEvent(self, event):
                if self.hasFocus():
                    super().wheelEvent(event)
                else:
                    event.ignore()  # let the scroll area scroll instead
        Guarded.__name__ = base.__name__
        return Guarded

    SpinBox = _focused_wheel(QtWidgets.QSpinBox)
    DoubleSpinBox = _focused_wheel(QtWidgets.QDoubleSpinBox)
    ComboBox = _focused_wheel(QtWidgets.QComboBox)


    class FittingWindow(QtWidgets.QMainWindow):
        """Manual fitting workbench with an explicit import confirmation gate."""

        def __init__(self, *, data_path=None, config_path=None, settings_path=None,
                     restore_last=True):
            super().__init__()
            self.setWindowTitle("PS600 · Simulator fit to recorded data")
            self.resize(1460, 1000)
            if settings_path is None:
                base = QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.AppConfigLocation)
                settings_path = Path(base) / "simulator_fit_mapping.json"
            self.settings_path = Path(settings_path).expanduser()
            self.preferences = MappingPreferences(self.settings_path)
            self.recording = self.prepared = self.result = None
            self.accepted_mapping = None
            self.mapping_confirmed = False
            self._task = None
            self._closing = False
            self._plots_closed = False
            self._disposed = False
            self._updating = True
            self._revision = 0
            self._data_generation = 0
            self._result_revision = None
            self._build_ui()
            self.set_parameters(SimulatorConfig())
            self._updating = False
            self._refresh_actions()
            if config_path:
                self.load_parameters(config_path)
            if data_path:
                QtCore.QTimer.singleShot(0, lambda: self.open_data(data_path))
            elif restore_last:
                try:
                    previous = self.preferences.last_source_path()
                except (OSError, ValueError) as error:
                    self._message(f"Could not read remembered mapping: {error}", error=True)
                    previous = None
                if previous and Path(previous).is_file():
                    QtCore.QTimer.singleShot(0, lambda: self.open_data(previous))
                elif previous:
                    self._message("Last MAT file is unavailable. Import a file; remembered mapping choices will be offered.")

        def _build_ui(self):
            self.setStyleSheet("""
                QMainWindow, QWidget { background:#101927; color:#e1eaf5; font-size:12px; }
                QLineEdit, QComboBox, QDoubleSpinBox, QSpinBox, QPlainTextEdit, QTableWidget {
                    background:#17263a; border:1px solid #415774; border-radius:3px; padding:5px; }
                QPushButton { background:#253e57; border:1px solid #47637f; border-radius:4px; padding:8px 12px; }
                QPushButton:hover { background:#33516d; }
                QPushButton:disabled { color:#758396; background:#192638; border-color:#2a3a4c; }
                QPushButton[primary="true"] { background:#46bca9; color:#081b21; font-weight:600; }
                QPushButton[primary="true"]:disabled { background:#294941; color:#7b918d; }
                QGroupBox { border:1px solid #344b65; margin-top:12px; padding-top:11px; border-radius:4px; }
                QGroupBox::title { subcontrol-origin:margin; left:10px; padding:0 4px; }
                QTabWidget::pane { border:1px solid #344b65; }
                QTabBar::tab { background:#1c2c42; padding:10px 12px; }
                QTabBar::tab:selected { background:#25463f; color:#72dfcb; }
                QHeaderView::section { background:#233850; padding:5px; border:0; }
                QProgressBar { border:1px solid #344b65; text-align:center; }
                QProgressBar::chunk { background:#46bca9; }
                QToolTip { background:#233850; color:#e1eaf5; border:1px solid #61728b; }
            """)
            central = QtWidgets.QWidget(); self.setCentralWidget(central)
            outer = QtWidgets.QVBoxLayout(central)
            title = QtWidgets.QLabel("PS600 / SIMULATOR FIT")
            title.setStyleSheet("font-size:23px; font-weight:700; padding:3px 0;")
            outer.addWidget(title)
            subtitle = QtWidgets.QLabel("Replay a recorded input · edit the plant · compare measured and simulated responses")
            subtitle.setStyleSheet("color:#9eb2cb; padding-bottom:5px;"); outer.addWidget(subtitle)
            bar = QtWidgets.QHBoxLayout()
            self.file_edit = QtWidgets.QLineEdit(); self.file_edit.setReadOnly(True)
            self.file_edit.setPlaceholderText("Import a MATLAB .mat recording")
            self.import_button = QtWidgets.QPushButton("Import MAT…")
            self.import_button.clicked.connect(self._choose_data)
            bar.addWidget(self.file_edit, 1); bar.addWidget(self.import_button)
            outer.addLayout(bar)
            splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
            self.controls = QtWidgets.QTabWidget(); self.controls.setMinimumWidth(490)
            self._build_mapping_tab(); self._build_parameters_tab(); self._build_comparison_tab()
            self._build_identify_tab()
            splitter.addWidget(self.controls)
            right = QtWidgets.QWidget(); right_layout = QtWidgets.QVBoxLayout(right)
            right_layout.setContentsMargins(6, 0, 0, 0)
            self.result_label = QtWidgets.QLabel("Import data and confirm its signal mapping to begin.")
            self.result_label.setWordWrap(True); self.result_label.setStyleSheet("color:#73ddca; padding:4px;")
            right_layout.addWidget(self.result_label)
            self.plot_tabs = QtWidgets.QTabWidget(); right_layout.addWidget(self.plot_tabs, 1)
            self._build_plots()
            self.metrics_label = QtWidgets.QLabel("No comparison yet")
            self.metrics_label.setWordWrap(True); self.metrics_label.setStyleSheet("padding:8px; background:#17263a;")
            right_layout.addWidget(self.metrics_label)
            self.log = QtWidgets.QPlainTextEdit(); self.log.setReadOnly(True)
            self.log.setMaximumBlockCount(500); self.log.setMaximumHeight(110)
            self.log.setPlaceholderText("Import, conversion and comparison messages")
            right_layout.addWidget(self.log)
            splitter.addWidget(right); splitter.setSizes([530, 910]); splitter.setStretchFactor(1, 1)
            outer.addWidget(splitter, 1)
            actions = QtWidgets.QHBoxLayout()
            self.run_button = QtWidgets.QPushButton("Run comparison"); self.run_button.setProperty("primary", True)
            self.run_button.clicked.connect(self.run_comparison)
            self.identify_button = QtWidgets.QPushButton("Auto identify"); self.identify_button.setProperty("primary", True)
            self.identify_button.setToolTip("Fit the selected plant parameters (tab 4 · Identify) to the confirmed recording, "
                                            "over the time window and initial state of tab 3 · Compare.")
            self.identify_button.clicked.connect(self.auto_identify)
            self.cancel_button = QtWidgets.QPushButton("Cancel"); self.cancel_button.clicked.connect(self.cancel_job)
            self.export_button = QtWidgets.QPushButton("Save comparison…"); self.export_button.clicked.connect(self._save_comparison)
            self.progress = QtWidgets.QProgressBar(); self.progress.setRange(0, 100); self.progress.setValue(0)
            actions.addWidget(self.confirm_button); actions.addWidget(self.run_button)
            actions.addWidget(self.identify_button); actions.addWidget(self.cancel_button)
            actions.addWidget(self.export_button); actions.addWidget(self.progress, 1)
            outer.addLayout(actions)
            self.status_label = QtWidgets.QLabel("Ready · signal mappings always require confirmation")
            self.status_label.setWordWrap(True); outer.addWidget(self.status_label)

        @staticmethod
        def _scroll_page():
            scroll = QtWidgets.QScrollArea(); scroll.setWidgetResizable(True)
            content = QtWidgets.QWidget(); layout = QtWidgets.QVBoxLayout(content)
            scroll.setWidget(content)
            return scroll, layout

        @staticmethod
        def _combo(items):
            widget = ComboBox()
            for label, value in items:
                widget.addItem(label, value)
            return widget

        @staticmethod
        def _number(value=0.0, minimum=-1e9, maximum=1e9, decimals=8):
            widget = DoubleSpinBox(); widget.setDecimals(decimals)
            widget.setRange(minimum, maximum); widget.setValue(value)
            widget.setKeyboardTracking(False)
            # Steps scale with the value (0.002 -> 0.0001), so an arrow press
            # cannot jump a small parameter to its minimum as a fixed 0.01 did.
            widget.setStepType(QtWidgets.QAbstractSpinBox.StepType.AdaptiveDecimalStepType)
            return widget

        def _build_mapping_tab(self):
            scroll, layout = self._scroll_page(); self.controls.addTab(scroll, "1 · Data")
            self.data_info = QtWidgets.QLabel("No recording loaded"); self.data_info.setWordWrap(True)
            self.data_info.setMinimumHeight(36)
            layout.addWidget(self.data_info)
            self.mapping_status = QtWidgets.QLabel("Mapping not confirmed")
            self.mapping_status.setWordWrap(True); self.mapping_status.setStyleSheet("color:#f1bf6a;")
            self.mapping_status.setMinimumHeight(48)
            layout.addWidget(self.mapping_status)
            box = QtWidgets.QGroupBox("Choose each signal and its recorded units")
            grid = QtWidgets.QGridLayout(box)
            self.signal_combos = {}; self.unit_combos = {}
            role_units = {
                "time": [("seconds", "s"), ("milliseconds", "ms"), ("microseconds", "us")],
                "input": [("command V", "command_v"), ("motor V", "motor_v"), ("force N", "force_n"), ("normalised ±1", "normalized")],
                "position": [("metres", "m"), ("millimetres", "mm"), ("centimetres", "cm"), ("encoder counts", "counts")],
                "angle": [("radians", "rad"), ("degrees", "deg"), ("turns", "turns"), ("encoder counts", "counts")],
            }
            for row, (role, label) in enumerate((("time", "Time"), ("input", "Input"), ("position", "Cart x"), ("angle", "Angle φ"))):
                combo = ComboBox(); combo.setMinimumContentsLength(12)
                combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
                combo.addItem("Import a file first", None)
                unit = self._combo(role_units[role])
                self.signal_combos[role] = combo; self.unit_combos[role] = unit
                grid.addWidget(QtWidgets.QLabel(label), row, 0)
                grid.addWidget(combo, row, 1); grid.addWidget(unit, row, 2)
                combo.currentIndexChanged.connect(self._mapping_changed)
                unit.currentIndexChanged.connect(self._mapping_changed)
            grid.setColumnStretch(1, 1); layout.addWidget(box)
            box = QtWidgets.QGroupBox("Time and measurement conventions"); form = QtWidgets.QFormLayout(box)
            self.sample_dt = self._number(.002, 1e-6, 100, 9)
            form.addRow("Sample period if no time [s]", self.sample_dt)
            self.angle_zero = self._combo([("Zero is upright", "upright"), ("Zero is downward", "downward")])
            form.addRow("Recorded angle zero", self.angle_zero)
            self.amplifier_gain = self._number(3.5, 1e-9, 1e6)
            form.addRow("Motor V / command V", self.amplifier_gain)
            self.position_count_size = self._number(.18 / 4096, 1e-12, 1e6, 12)
            form.addRow("Metres per position count", self.position_count_size)
            self.angle_counts_per_turn = self._number(16384, 1, 1e12, 3)
            form.addRow("Angle counts per turn", self.angle_counts_per_turn)
            for widget in (self.sample_dt, self.amplifier_gain, self.position_count_size, self.angle_counts_per_turn):
                widget.valueChanged.connect(self._mapping_changed)
            self.angle_zero.currentIndexChanged.connect(self._mapping_changed)
            layout.addWidget(box)
            box = QtWidgets.QGroupBox("Calibration before unit conversion"); grid = QtWidgets.QGridLayout(box)
            for column, label in enumerate(("Signal", "Sign", "Scale", "Offset")):
                grid.addWidget(QtWidgets.QLabel(label), 0, column)
            self.conversions = {}
            for row, role in enumerate(("input", "position", "angle"), 1):
                sign = self._combo([("+", 1), ("−", -1)])
                scale = self._number(1); offset = self._number(0)
                self.conversions[role] = (sign, scale, offset)
                grid.addWidget(QtWidgets.QLabel(role.title()), row, 0)
                for col, widget in enumerate((sign, scale, offset), 1):
                    grid.addWidget(widget, row, col)
                sign.currentIndexChanged.connect(self._mapping_changed)
                scale.valueChanged.connect(self._mapping_changed); offset.valueChanged.connect(self._mapping_changed)
            note = QtWidgets.QLabel("Converted = (sign × scale × raw + offset), then units and angle reference. Offsets use the selected source units.")
            note.setWordWrap(True); grid.addWidget(note, 4, 0, 1, 4); layout.addWidget(box)
            self.remember_mapping = QtWidgets.QCheckBox("Remember this mapping after confirmation")
            self.remember_mapping.setChecked(True); layout.addWidget(self.remember_mapping)
            self.confirm_button = QtWidgets.QPushButton("Confirm mapping")
            self.confirm_button.setProperty("primary", True); self.confirm_button.clicked.connect(self.confirm_mapping)
            self.signal_table = QtWidgets.QTableWidget(0, 4)
            self.signal_table.setHorizontalHeaderLabels(["Signal", "Samples", "Min", "Max"])
            self.signal_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
            self.signal_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
            self.signal_table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
            self.signal_table.setMinimumHeight(170)
            self.signal_table.itemSelectionChanged.connect(self._table_preview)
            layout.addWidget(self.signal_table); layout.addStretch(1)

        def _build_parameters_tab(self):
            scroll, layout = self._scroll_page(); self.controls.addTab(scroll, "2 · Plant")
            bar = QtWidgets.QHBoxLayout()
            load = QtWidgets.QPushButton("Load parameters…"); load.clicked.connect(self._choose_parameters)
            save = QtWidgets.QPushButton("Save parameters…"); save.clicked.connect(self._save_parameters)
            reset = QtWidgets.QPushButton("Defaults"); reset.clicked.connect(lambda: self.set_parameters(SimulatorConfig()))
            bar.addWidget(load); bar.addWidget(save); bar.addWidget(reset); layout.addLayout(bar)
            self.calibration_label = QtWidgets.QLabel(); self.calibration_label.setWordWrap(True)
            layout.addWidget(self.calibration_label)
            self.param_widgets = {}; defaults = asdict(SimulatorConfig())  # all fields, including unset per-direction ones
            for title, fields in PARAMETER_GROUPS:
                box = QtWidgets.QGroupBox(title)
                per_direction = title == "Friction per direction"
                if per_direction:
                    grid = QtWidgets.QGridLayout(box)
                    self.directional_friction = QtWidgets.QCheckBox("Set friction separately per direction")
                    self.directional_friction.setToolTip(
                        "Unchecked: each value is the shared friction above (× direction multiplier for the cart); "
                        "the fields show the result.\n"
                        "Checked: these values are used directly (age zero; aging still applies) and the shared "
                        "friction values and direction multipliers are not used.\n"
                        "Cart: positive = moving / pushed toward +x. Pivot: positive = angle increasing (rightward).")
                    self.directional_friction.toggled.connect(self._settings_changed)
                    grid.addWidget(self.directional_friction, 0, 0, 1, 3)
                    for column, text in ((1, "Positive"), (2, "Negative")):
                        grid.addWidget(QtWidgets.QLabel(text), 1, column)
                else:
                    form = QtWidgets.QFormLayout(box)
                for index, (key, label) in enumerate(fields):
                    value = defaults[key]
                    if isinstance(value, int):
                        widget = SpinBox(); widget.setRange(0, 1_000_000)
                        widget.setKeyboardTracking(False); widget.setValue(value)
                    else:
                        widget = self._number(value or 0.0, 0, 1e9, 10 if key in ("control_dt", "x_quantum") else 8)
                    self.param_widgets[key] = widget
                    widget.setToolTip(key); widget.valueChanged.connect(self._settings_changed)
                    if per_direction:
                        row, column = 2 + index // 2, 1 + index % 2
                        if column == 1:
                            grid.addWidget(QtWidgets.QLabel(label.replace(", positive", "")), row, 0)
                        grid.addWidget(widget, row, column)
                        continue
                    form.addRow(label, widget)
                    if key == "pole_inertia":
                        self.auto_inertia = QtWidgets.QCheckBox("Compute uniform-rod inertia")
                        self.auto_inertia.toggled.connect(self._settings_changed)
                        form.addRow(self.auto_inertia)
                if title == "Friction":
                    self.friction_mode = self._combo([("Static + Coulomb + viscous", "stiction"), ("Smooth friction model", "smooth")])
                    self.friction_mode.currentIndexChanged.connect(self._settings_changed)
                    form.insertRow(0, "Friction model", self.friction_mode)
                if title == "Actuator and timing":
                    self.random_delay = QtWidgets.QCheckBox("Sample delay from a range for this run")
                    self.random_delay.toggled.connect(self._settings_changed); form.addRow(self.random_delay)
                    row = QtWidgets.QHBoxLayout()
                    self.delay_min = SpinBox(); self.delay_min.setRange(0, 10000)
                    self.delay_max = SpinBox(); self.delay_max.setRange(0, 10000)
                    self.delay_max.setValue(3)
                    for widget in (self.delay_min, self.delay_max):
                        widget.valueChanged.connect(self._settings_changed); row.addWidget(widget)
                    form.addRow("Delay range [samples]", row)
                layout.addWidget(box)
            layout.addStretch(1)

        def _build_comparison_tab(self):
            scroll, layout = self._scroll_page(); self.controls.addTab(scroll, "3 · Compare")
            box = QtWidgets.QGroupBox("Recorded time window"); form = QtWidgets.QFormLayout(box)
            self.start_time = self._number(0, 0, 1e9, 6)
            self.end_time = self._number(10, 0, 1e9, 6)
            form.addRow("Start [s]", self.start_time); form.addRow("End [s]", self.end_time)
            full = QtWidgets.QPushButton("Use full recording"); full.clicked.connect(self._full_window); form.addRow(full)
            layout.addWidget(box)
            box = QtWidgets.QGroupBox("Initial state at window start"); form = QtWidgets.QFormLayout(box)
            self.initial_controls = {}
            for key, label, value in (("x", "Cart x [m]", 0), ("phi", "Angle [deg, zero upright]", 180),
                                      ("velocity", "Cart velocity [m/s]", 0), ("omega", "Angular velocity [deg/s]", 0)):
                automatic = QtWidgets.QCheckBox("From measurements" if key in ("x", "phi") else "Estimate from measurements")
                automatic.setChecked(True); widget = self._number(value)
                row = QtWidgets.QVBoxLayout(); row.addWidget(automatic); row.addWidget(widget)
                form.addRow(label, row); self.initial_controls[key] = (automatic, widget)
                automatic.toggled.connect(self._settings_changed); widget.valueChanged.connect(self._settings_changed)
            self.velocity_window = self._number(.05, 1e-6, 100, 6)
            form.addRow("Velocity estimation window [s]", self.velocity_window)
            self.velocity_window.valueChanged.connect(self._settings_changed); layout.addWidget(box)
            box = QtWidgets.QGroupBox("Simulation output and input history"); form = QtWidgets.QFormLayout(box)
            self.comparison_output = self._combo([("Physical state", "state"), ("Quantised / noisy sensors", "sensor")])
            self.delay_history = self._combo([("Use recorded pre-window input", "recorded"),
                ("Assume zero before window", "zero"), ("Hold first input before window", "first_input")])
            self.seed = SpinBox(); self.seed.setRange(0, 2_147_483_647)
            form.addRow("Compare measured data with", self.comparison_output)
            form.addRow("Delay-queue history", self.delay_history); form.addRow("Reproducible seed", self.seed)
            self.comparison_output.currentIndexChanged.connect(self._settings_changed)
            self.delay_history.currentIndexChanged.connect(self._settings_changed)
            self.seed.valueChanged.connect(self._settings_changed); layout.addWidget(box)
            info = QtWidgets.QLabel("Recorded input is held between model control ticks. The model sample period stays independent of the recorded sample period. Angle errors use the shortest angular distance. Physical rail contact ends the compared segment.")
            info.setWordWrap(True); layout.addWidget(info); layout.addStretch(1)
            self.start_time.valueChanged.connect(self._settings_changed)
            self.end_time.valueChanged.connect(self._settings_changed)

        def _build_identify_tab(self):
            scroll, layout = self._scroll_page(); self.controls.addTab(scroll, "4 · Identify")
            intro = QtWidgets.QLabel(
                "Auto identify replays the recorded input and adjusts the checked parameters until the simulated "
                "cart position and angle match the measurements (window and initial state from 3 · Compare). "
                "Unchecked parameters keep their tab-2 values. The result is written into 2 · Plant and compared.")
            intro.setWordWrap(True); layout.addWidget(intro)
            labels = {key: label for _, fields in PARAMETER_GROUPS for key, label in fields}
            box = QtWidgets.QGroupBox("Parameters to identify"); grid = QtWidgets.QGridLayout(box)
            self.identify_checks = {}
            for index, name in enumerate(FITTABLE_PARAMETERS):
                check = QtWidgets.QCheckBox(labels.get(name, name)); check.setToolTip(name)
                check.setChecked(name in DEFAULT_PARAMETERS)
                self.identify_checks[name] = check
                grid.addWidget(check, index // 2, index % 2)
            layout.addWidget(box)
            box = QtWidgets.QGroupBox("Search"); form = QtWidgets.QFormLayout(box)
            self.identify_range = self._number(4.0, 1.01, 1000, 3)
            self.identify_range.setToolTip("A positive value v is searched within [v / factor, v × factor]; "
                                           "a zero value is searched from zero to a parameter-specific ceiling.")
            form.addRow("Search range factor (×/÷)", self.identify_range)
            self.identify_budget = SpinBox(); self.identify_budget.setRange(20, 100000)
            self.identify_budget.setValue(1500); self.identify_budget.setSingleStep(100)
            form.addRow("Maximum simulations", self.identify_budget)
            delay_row = QtWidgets.QHBoxLayout()
            self.identify_delay = QtWidgets.QCheckBox("Also identify input delay, 0 to"); self.identify_delay.setChecked(True)
            self.identify_delay_max = SpinBox(); self.identify_delay_max.setRange(0, 50); self.identify_delay_max.setValue(5)
            delay_row.addWidget(self.identify_delay); delay_row.addWidget(self.identify_delay_max); delay_row.addWidget(QtWidgets.QLabel("samples"))
            delay_row.addStretch(1); form.addRow(delay_row)
            self.identify_position_weight = self._number(1.0, 0, 1000, 3)
            self.identify_angle_weight = self._number(1.0, 0, 1000, 3)
            form.addRow("Position weight", self.identify_position_weight)
            form.addRow("Angle weight", self.identify_angle_weight)
            layout.addWidget(box)
            self.identify_report = QtWidgets.QPlainTextEdit(); self.identify_report.setReadOnly(True)
            self.identify_report.setPlaceholderText("Identified parameters appear here.")
            self.identify_report.setMinimumHeight(170); layout.addWidget(self.identify_report)
            self.undo_identify_button = QtWidgets.QPushButton("Restore parameters before identification")
            self.undo_identify_button.clicked.connect(self._undo_identification); layout.addWidget(self.undo_identify_button)
            note = QtWidgets.QLabel("Residuals are normalized by each measured signal's spread. Samples lost to an early rail "
                                    "contact count as large errors. Delay and gain/friction can trade off; use a recording "
                                    "with varied, non-saturating motion for well-determined values.")
            note.setWordWrap(True); note.setStyleSheet("color:#9eb2cb;"); layout.addWidget(note)
            layout.addStretch(1)
            self._parameters_before_identification = None
            self._identification_record = None
            self._compare_after_task = False

        def _identification_settings(self):
            parameters = tuple(name for name, check in self.identify_checks.items() if check.isChecked())
            delays = tuple(range(self.identify_delay_max.value() + 1)) if self.identify_delay.isChecked() else None
            return IdentificationSettings(parameters=parameters, relative_range=self.identify_range.value(),
                                          max_evaluations=self.identify_budget.value(), delay_candidates=delays,
                                          position_weight=self.identify_position_weight.value(),
                                          angle_weight=self.identify_angle_weight.value())

        def auto_identify(self):
            if not self.mapping_confirmed or self.accepted_mapping is None:
                self._message("Confirm the signal mapping before identifying parameters.", error=True); return False
            if self._task is not None: return False
            try:
                config, options = self.parameters(), self._options()
                if config.input_delay_range is not None:
                    raise ValueError("Turn off 'Sample delay from a range' before identifying; identification uses one fixed delay")
                settings = self._identification_settings()
                prepared = map_recording(self.recording, self.accepted_mapping, force_per_volt=config.force_per_volt,
                    voltage_limit=config.input_voltage_limit, position_limit=config.position_limit)
            except Exception as error:
                self._message(str(error), error=True); return False
            context = {"revision": self._revision, "data_generation": self._data_generation}
            self._start_job("identify", lambda cancelled, progress: identify_parameters(
                prepared, config, options, settings, cancelled=cancelled, progress=progress), context)
            self.result_label.setText(f"Identifying {len(settings.parameters)} parameter(s)"
                                      + (" and the input delay" if settings.delay_candidates else "")
                                      + f" · up to {settings.max_evaluations:,} simulations")
            self._message("Auto identification started. Cancel keeps the current parameters.")
            return True

        def _identified(self, result):
            self._parameters_before_identification = result.initial_config
            recording = Path(self.recording.path).name if self.recording is not None else ""
            self._identification_record = (result.config, result.record(recording))
            self.set_parameters(result.config)
            lines = result.summary_lines()
            before, after = result.initial_metrics, result.metrics
            def mm(metrics):
                value = metrics.get("position_rmse_m")
                return "—" if value is None else f"{1000 * value:.4g} mm"
            def deg(metrics):
                value = metrics.get("angle_rmse_deg")
                return "—" if value is None else f"{value:.4g}°"
            lines.insert(1, f"Position RMSE {mm(before)} → {mm(after)} · angle RMSE {deg(before)} → {deg(after)}")
            lines += [f"Warning: {warning}" for warning in result.warnings]
            self.identify_report.setPlainText("\n".join(lines))
            self._message("Auto identification finished; the identified parameters are now in 2 · Plant. Running a comparison.")
            for warning in result.warnings: self._message(str(warning), error=True)
            self._compare_after_task = True

        def _undo_identification(self):
            if self._parameters_before_identification is None or self._task is not None: return
            self.set_parameters(self._parameters_before_identification)
            self._parameters_before_identification = None
            self._identification_record = None
            self._message("Restored the parameters from before the last identification.")
            self._refresh_actions()

        def _new_plot(self, label, unit):
            plot = pg.PlotWidget(background="#101b2b")
            plot.showGrid(x=True, y=True, alpha=.18)
            plot.setLabel("left", label, units=unit); plot.setLabel("bottom", "Recorded time", units="s")
            plot.addLegend(offset=(8, 8)); plot.setClipToView(True); plot.setDownsampling(auto=True, mode="peak")
            return plot

        def _build_plots(self):
            page = QtWidgets.QWidget(); layout = QtWidgets.QVBoxLayout(page)
            self.position_plot = self._new_plot("Cart position", "m")
            self.angle_plot = self._new_plot("Angle (unwrapped)", "deg")
            self.input_plot = self._new_plot("Input", "V")
            for plot in (self.position_plot, self.angle_plot, self.input_plot): layout.addWidget(plot)
            self.angle_plot.setXLink(self.position_plot); self.input_plot.setXLink(self.position_plot)
            self.plot_tabs.addTab(page, "Measured vs simulator")
            page = QtWidgets.QWidget(); layout = QtWidgets.QVBoxLayout(page)
            self.position_error_plot = self._new_plot("Measured − simulated x", "m")
            self.angle_error_plot = self._new_plot("Shortest angle error", "deg")
            self.angle_error_plot.setXLink(self.position_error_plot)
            layout.addWidget(self.position_error_plot); layout.addWidget(self.angle_error_plot)
            self.plot_tabs.addTab(page, "Residuals")
            page = QtWidgets.QWidget(); layout = QtWidgets.QVBoxLayout(page)
            self.raw_combo = ComboBox(); self.raw_combo.currentIndexChanged.connect(self._draw_raw)
            self.raw_note = QtWidgets.QLabel("Raw preview does not accept a signal mapping.")
            self.raw_note.setWordWrap(True)
            self.raw_plot = self._new_plot("Raw value", "")
            self.raw_plot.setLabel("bottom", "Sample index")
            layout.addWidget(self.raw_combo); layout.addWidget(self.raw_note); layout.addWidget(self.raw_plot, 1)
            self.plot_tabs.addTab(page, "Raw signals")

        @staticmethod
        def _set_combo(combo, value):
            index = combo.findData(value)
            combo.setCurrentIndex(index if index >= 0 else 0)

        def _mapping(self):
            values = {f"{role}_key": combo.currentData() for role, combo in self.signal_combos.items()}
            values.update({f"{role}_unit": combo.currentData() for role, combo in self.unit_combos.items()})
            values.update(sample_dt=self.sample_dt.value(), angle_zero=self.angle_zero.currentData(),
                          amplifier_gain=self.amplifier_gain.value(), position_count_size=self.position_count_size.value(),
                          angle_counts_per_turn=self.angle_counts_per_turn.value())
            for role, (sign, scale, offset) in self.conversions.items():
                values.update({f"{role}_sign": sign.currentData(), f"{role}_scale": scale.value(), f"{role}_offset": offset.value()})
            return SignalMapping(**values)

        def _fill_mapping(self, mapping):
            values = asdict(mapping)
            for role, widget in self.signal_combos.items(): self._set_combo(widget, values[f"{role}_key"])
            for role, widget in self.unit_combos.items(): self._set_combo(widget, values[f"{role}_unit"])
            self._set_combo(self.angle_zero, mapping.angle_zero)
            for name in ("sample_dt", "amplifier_gain", "position_count_size", "angle_counts_per_turn"):
                getattr(self, name).setValue(values[name])
            for role, (sign, scale, offset) in self.conversions.items():
                self._set_combo(sign, values[f"{role}_sign"])
                scale.setValue(values[f"{role}_scale"]); offset.setValue(values[f"{role}_offset"])

        def _mapping_changed(self, *_):
            if self._updating: return
            self._revision += 1; self._data_generation += 1
            self.mapping_confirmed = False; self.accepted_mapping = self.prepared = None
            self.mapping_status.setText("Mapping changed · review and press Confirm mapping")
            self.mapping_status.setStyleSheet("color:#f1bf6a;")
            self.sample_dt.setEnabled(self.signal_combos["time"].currentData() is None)
            self.amplifier_gain.setEnabled(self.unit_combos["input"].currentData() == "motor_v")
            self.position_count_size.setEnabled(self.unit_combos["position"].currentData() == "counts")
            self.angle_counts_per_turn.setEnabled(self.unit_combos["angle"].currentData() == "counts")
            if self.result is not None: self.result_label.setText("Previous comparison · current signal mapping is NOT confirmed")
            self._refresh_actions()

        def confirm_mapping(self):
            if self.recording is None or self._task is not None: return False
            try:
                mapping = self._mapping(); config = self.parameters()
                prepared = map_recording(self.recording, mapping, force_per_volt=config.force_per_volt,
                    voltage_limit=config.input_voltage_limit, position_limit=config.position_limit)
            except Exception as error:
                self.mapping_confirmed = False; self.accepted_mapping = self.prepared = None
                self.mapping_status.setText("Mapping NOT confirmed · correct the error and confirm again")
                self.mapping_status.setStyleSheet("color:#f1bf6a;")
                self._message(str(error), error=True); self._refresh_actions(); return False
            self.accepted_mapping, self.prepared = mapping, prepared
            self.mapping_confirmed = True; self._revision += 1
            self.mapping_status.setText("Mapping confirmed · measured data ready")
            self.mapping_status.setStyleSheet("color:#73ddca;")
            remember_error = None
            if self.remember_mapping.isChecked():
                try: self.preferences.remember(self.recording, mapping)
                except (OSError, ValueError) as error: remember_error = str(error)
            self._updating = True
            self.start_time.setMaximum(float(prepared.time[-1])); self.end_time.setMaximum(float(prepared.time[-1]))
            self.start_time.setValue(0); self.end_time.setValue(float(prepared.time[-1]))
            self._updating = False
            self._update_initial_preview()
            self._draw_measurements(prepared)
            median_dt = float(np.median(np.diff(prepared.time)))
            self.data_info.setText(f"{len(prepared.time):,} samples · {prepared.time[-1]:.6g} s · median {1 / median_dt:.6g} Hz\nTime shown relative to the first imported sample.")
            self._message("Signal mapping confirmed. Edit plant parameters and run a comparison.")
            for warning in prepared.warnings: self._message(str(warning), error=True)
            if remember_error:
                self._message(f"Mapping confirmed for this session, but could not remember it: {remember_error}", error=True)
            self.plot_tabs.setCurrentIndex(0); self._refresh_actions(); return True

        def _choose_data(self):
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Import MATLAB recording", "", "MATLAB recording (*.mat);;All files (*)")
            if path: self.open_data(path)

        def open_data(self, path):
            if self._task is not None:
                self._message("Cancel or finish the current job before importing another file."); return
            self._data_generation += 1; self._revision += 1
            self.mapping_confirmed = False; self.accepted_mapping = self.prepared = None
            self.recording = self.result = None; self._result_revision = None
            self.file_edit.setText(str(Path(path).expanduser()))
            self.mapping_status.setText("Loading · mapping will require confirmation")
            self.metrics_label.setText("No comparison yet"); self._clear_fit_plots()
            self._updating = True
            self.raw_combo.clear(); self.raw_plot.clear(); self.signal_table.setRowCount(0)
            for combo in self.signal_combos.values():
                combo.clear(); combo.addItem("Loading…", None)
            self._updating = False
            self._start_job("import", lambda cancelled, progress: load_mat(path), {})

        def _loaded(self, recording):
            self.recording = recording
            self._updating = True
            for role, combo in self.signal_combos.items():
                combo.clear()
                combo.addItem("Generate from sample period" if role == "time" else "Not measured" if role in ("position", "angle") else "Choose input signal…", None)
                for key, signal in recording.signals.items(): combo.addItem(signal.label, key)
            self.raw_combo.clear(); self.signal_table.setRowCount(len(recording.signals))
            for row, (key, signal) in enumerate(recording.signals.items()):
                self.raw_combo.addItem(signal.label, key)
                values = np.asarray(signal.values); finite = values[np.isfinite(values)]
                cells = (signal.label, f"{len(values):,}", f"{finite.min():.8g}" if finite.size else "—", f"{finite.max():.8g}" if finite.size else "—")
                for column, text in enumerate(cells):
                    item = QtWidgets.QTableWidgetItem(text); item.setData(QtCore.Qt.UserRole, key)
                    item.setToolTip(f"{key}\nSource shape: {signal.source_shape}")
                    self.signal_table.setItem(row, column, item)
            try: mapping, source = self.preferences.prefill(recording)
            except (OSError, ValueError) as error:
                from .data import suggest_mapping
                mapping, source = suggest_mapping(recording), "Signal-name suggestions"
                self._message(f"Could not restore mapping: {error}", error=True)
            if self.preferences.last_error:
                self._message(self.preferences.last_error, error=True)
            self._fill_mapping(mapping); self._updating = False
            self._mapping_changed()
            self.mapping_status.setText(f"{source} · NOT confirmed. Review and press Confirm mapping.")
            self.data_info.setText(f"{Path(recording.path).name}\n{len(recording.signals)} selectable numeric signals")
            self._message(f"Imported {Path(recording.path).name}. {source}; confirmation is required.")
            for warning in recording.metadata.get("warnings", []): self._message(str(warning), error=True)
            self._draw_raw(); self.plot_tabs.setCurrentIndex(2); self.controls.setCurrentIndex(0)

        def parameters(self):
            values = {key: widget.value() for key, widget in self.param_widgets.items()}
            values["pole_inertia"] = None if self.auto_inertia.isChecked() else values["pole_inertia"]
            if not self.directional_friction.isChecked():
                values.update(dict.fromkeys(DIRECTIONAL_FIELDS))
            values["friction_mode"] = self.friction_mode.currentData()
            values["input_delay_range"] = [self.delay_min.value(), self.delay_max.value()] if self.random_delay.isChecked() else None
            return SimulatorConfig.from_dict(values)

        def set_parameters(self, config):
            old = self._updating; self._updating = True
            # Before the values: an unchecked box would overwrite explicit per-direction values.
            self.directional_friction.setChecked(
                any(getattr(config, key) is not None for key in DIRECTIONAL_FIELDS))
            for key, widget in self.param_widgets.items():
                value = getattr(config, key)
                if value is None:
                    value = (config.effective_pole_inertia if key == "pole_inertia"
                             else directional_friction(config, *key.rsplit("_", 1)))
                widget.setValue(value)
            self.auto_inertia.setChecked(config.pole_inertia is None)
            self._set_combo(self.friction_mode, config.friction_mode)
            self.random_delay.setChecked(config.input_delay_range is not None)
            low, high = config.input_delay_range or (config.input_delay_samples, config.input_delay_samples)
            self.delay_min.setValue(low); self.delay_max.setValue(high)
            self._updating = old; self._settings_changed()

        def _settings_changed(self, *_):
            self.param_widgets["pole_inertia"].setEnabled(not self.auto_inertia.isChecked())
            directional = self.directional_friction.isChecked()
            for key in DIRECTIONAL_FIELDS:
                self.param_widgets[key].setEnabled(directional)
            for key in SHARED_FRICTION_INPUTS:
                self.param_widgets[key].setEnabled(not directional)
            for widget in (self.delay_min, self.delay_max): widget.setEnabled(self.random_delay.isChecked())
            self.param_widgets["input_delay_samples"].setEnabled(not self.random_delay.isChecked())
            for automatic, value in self.initial_controls.values(): value.setEnabled(not automatic.isChecked())
            try:
                config = self.parameters()
                if not directional:
                    # Show what the shared values produce in each direction.
                    for key in DIRECTIONAL_FIELDS:
                        widget = self.param_widgets[key]
                        blocked = widget.blockSignals(True)
                        widget.setValue(directional_friction(config, *key.rsplit("_", 1)))
                        widget.blockSignals(blocked)
                self.calibration_label.setText(f"{config.sample_rate_hz:g} Hz · {config.force_per_volt:g} N/V · ±{config.input_voltage_limit:g} V · physical rails ±{config.position_limit:g} m")
            except ValueError as error:
                self.calibration_label.setText(f"Check parameters: {error}")
            if self._updating: return
            self._revision += 1
            self._update_initial_preview()
            if self.result is not None:
                self.result_label.setText("Settings changed · plots show the previous comparison. Run again to update.")
            self._refresh_actions()

        def _update_initial_preview(self):
            """Disabled automatic fields display the state that will be used."""
            if self.prepared is None:
                return
            try:
                state = estimate_initial_state(self.prepared, start_time=self.start_time.value(),
                                               velocity_window=self.velocity_window.value())
            except ValueError:
                return
            old = self._updating; self._updating = True
            for key, index in (("x", 0), ("velocity", 1), ("phi", 2), ("omega", 3)):
                automatic, widget = self.initial_controls[key]
                if automatic.isChecked():
                    value = state[index]
                    widget.setValue(float(np.rad2deg(value)) if key in ("phi", "omega") else float(value))
            self._updating = old

        def _options(self):
            initial = {}
            for key, (automatic, widget) in self.initial_controls.items():
                value = None if automatic.isChecked() else widget.value()
                if value is not None and key in ("phi", "omega"): value = np.deg2rad(value)
                initial["initial_" + key] = value
            return FitOptions(start_time=self.start_time.value(), end_time=self.end_time.value(),
                velocity_window=self.velocity_window.value(), comparison_output=self.comparison_output.currentData(),
                delay_history=self.delay_history.currentData(), seed=self.seed.value(), **initial)

        def _full_window(self):
            if self.prepared is not None:
                self.start_time.setValue(0); self.end_time.setValue(float(self.prepared.time[-1]))

        def run_comparison(self):
            if not self.mapping_confirmed or self.accepted_mapping is None:
                self._message("Confirm the signal mapping before running a comparison.", error=True); return False
            if self._task is not None: return False
            try:
                config, options = self.parameters(), self._options()
                prepared = map_recording(self.recording, self.accepted_mapping, force_per_volt=config.force_per_volt,
                    voltage_limit=config.input_voltage_limit, position_limit=config.position_limit)
            except Exception as error:
                self._message(str(error), error=True); return False
            context = {"revision": self._revision, "data_generation": self._data_generation}
            self._start_job("compare", lambda cancelled, progress: compare_recording(
                prepared, config, options, cancelled=cancelled, progress=progress), context)
            self.result_label.setText("Running comparison · recorded input drives a separate simulator")
            return True

        def _start_job(self, kind, function, context):
            task = _Worker(function, kind, context, self); self._task = task
            task.completed.connect(self._task_completed); task.failed.connect(self._task_failed)
            task.progress.connect(self._task_progress); task.finished.connect(self._task_finished)
            self.progress.setRange(0, 0 if kind == "import" else 100); self.progress.setValue(0)
            self._refresh_actions(); task.start()

        @QtCore.Slot(object)
        def _task_completed(self, value):
            task = self.sender()
            if self._closing or task is not self._task: return
            if task.kind == "import":
                self._loaded(value)
            elif task.kind == "identify":
                if task.context["data_generation"] == self._data_generation:
                    self._identified(value)
                else:
                    self.result_label.setText("Mapping changed while identifying · confirm it and run again")
            elif task.context["data_generation"] == self._data_generation:
                self.result = value; self._result_revision = task.context["revision"]
                self._draw_result(value)
                if self._revision != self._result_revision:
                    self.result_label.setText("Comparison completed for previous settings · run again to use current values")
            else:
                self.result_label.setText("Mapping changed while comparing · confirm it and run again")

        @QtCore.Slot(str)
        def _task_failed(self, message):
            if not self._closing:
                self._message(message, error=True)
                self.result_label.setText("Comparison/import failed · see the message below")

        @QtCore.Slot(float)
        def _task_progress(self, fraction):
            self.progress.setValue(max(0, min(100, round(fraction * 100))))

        @QtCore.Slot()
        def _task_finished(self):
            task = self.sender()
            if task is self._task:
                self._task = None; self.progress.setRange(0, 100)
                if task.cancel_event.is_set():
                    self._message("Job cancelled. Previous completed comparison is retained.")
                    self.result_label.setText("Cancelled · previous completed comparison" if self.result is not None else "Cancelled · no comparison yet")
                self._refresh_actions()
                if self._compare_after_task and not self._closing:
                    self._compare_after_task = False
                    self.run_comparison()
            task.deleteLater()
            if self._closing: QtCore.QTimer.singleShot(0, self.close)

        def cancel_job(self):
            if self._task is not None:
                self._task.cancel_event.set(); self._message("Cancelling…")

        def _refresh_actions(self):
            if not hasattr(self, "run_button"): return
            busy = self._task is not None
            self.import_button.setEnabled(not busy); self.confirm_button.setEnabled(self.recording is not None and not busy)
            self.run_button.setEnabled(self.mapping_confirmed and not busy)
            self.identify_button.setEnabled(self.mapping_confirmed and not busy)
            self.undo_identify_button.setEnabled(self._parameters_before_identification is not None and not busy)
            self.cancel_button.setEnabled(busy); self.export_button.setEnabled(self.result is not None and not busy)

        def _message(self, message, *, error=False):
            self.status_label.setText(message)
            self.status_label.setStyleSheet("color:#f1bf6a;" if error else "color:#a8bfd5;")
            self.log.appendPlainText(f"[{datetime.now().strftime('%H:%M:%S')}] {message}")

        def _clear_fit_plots(self):
            for plot in (self.position_plot, self.angle_plot, self.input_plot, self.position_error_plot, self.angle_error_plot): plot.clear()

        def _draw_measurements(self, prepared):
            self._clear_fit_plots()
            if prepared.position is not None: self.position_plot.plot(prepared.time, prepared.position, pen=pg.mkPen("#57d6bd", width=2), name="Measured")
            if prepared.angle is not None: self.angle_plot.plot(prepared.time, np.rad2deg(np.unwrap(prepared.angle)), pen=pg.mkPen("#57d6bd", width=2), name="Measured")
            self.input_plot.plot(prepared.time, prepared.input_voltage, pen=pg.mkPen("#8caeff", width=1.5), name="Recorded command")
            self.result_label.setText("Confirmed measured data · edit parameters and run a comparison")

        def _draw_result(self, result):
            self._clear_fit_plots()
            for plot, measured, simulated in ((self.position_plot, result.measured_position, result.simulated_position),
                                              (self.angle_plot, None if result.measured_angle is None else np.rad2deg(result.measured_angle), np.rad2deg(result.simulated_angle))):
                if measured is not None: plot.plot(result.time, measured, pen=pg.mkPen("#57d6bd", width=2), name="Measured")
                plot.plot(result.time, simulated, pen=pg.mkPen("#ffb45e", width=2), name="Simulated")
            self.input_plot.plot(result.time, result.input_voltage, pen=pg.mkPen("#8caeff", width=1.5), name="Recorded command")
            self.input_plot.plot(result.time, result.applied_voltage, pen=pg.mkPen("#e3c084", width=1.5, style=QtCore.Qt.DashLine), name="Applied after delay")
            if result.position_residual is not None: self.position_error_plot.plot(result.time, result.position_residual, pen=pg.mkPen("#f08bb4", width=1.5), name="Position residual")
            if result.angle_residual is not None: self.angle_error_plot.plot(result.time, np.rad2deg(result.angle_residual), pen=pg.mkPen("#f08bb4", width=1.5), name="Angle residual")
            metrics = result.metrics
            def metric(key, scale=1):
                value = metrics.get(key)
                return "—" if value is None else f"{value * scale:.6g}"
            self.metrics_label.setText(
                f"Position RMSE {metric('position_rmse_m', 1000)} mm  ·  MAE {metric('position_mae_m', 1000)} mm  ·  max {metric('position_max_abs_error_m', 1000)} mm\n"
                f"Angle RMSE {metric('angle_rmse_deg')}°  ·  MAE {metric('angle_mae_deg')}°  ·  max {metric('angle_max_abs_error_deg')}°\n"
                f"{metrics.get('samples_compared', len(result.time)):,} compared samples  ·  {metric('duration_s')} s  ·  {metric('coverage_fraction', 100)}% requested-window coverage")
            rail = metrics.get("rail_hit")
            self.result_label.setText(f"{'Stopped at physical rail' if rail else 'Comparison complete'} · measured in green, simulator in orange · {metric('simulated_steps')} model steps")
            self.plot_tabs.setCurrentIndex(0)
            self._message("Comparison completed. Errors are measured minus simulated; angle errors use the shortest arc.")
            for warning in result.warnings: self._message(str(warning), error=True)

        def _draw_raw(self, *_):
            if self._updating or self.recording is None: return
            signal = self.recording.signals.get(self.raw_combo.currentData())
            if signal is None: return
            self.raw_plot.clear()
            self.raw_plot.plot(np.arange(len(signal.values)), signal.values, pen=pg.mkPen("#8caeff", width=1.5), name="Raw samples")
            self.raw_note.setText(f"{signal.key}\nSource shape {signal.source_shape} · raw values; no physical meaning or units are accepted by this preview.")

        def _table_preview(self):
            items = self.signal_table.selectedItems()
            if items:
                self._set_combo(self.raw_combo, items[0].data(QtCore.Qt.UserRole)); self.plot_tabs.setCurrentIndex(2)

        def _choose_parameters(self):
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load simulator parameters", "", "Parameters (*.json *.yaml *.yml)")
            if path: self.load_parameters(path)

        def load_parameters(self, path):
            try:
                self.set_parameters(read_simulator_parameters(path))
                self._message(f"Loaded simulator parameters from {Path(path).name}. Current learner runs are unaffected.")
                return True
            except Exception as error:
                self._message(str(error), error=True); return False

        def _save_parameters(self):
            try: config = self.parameters()
            except ValueError as error:
                self._message(str(error), error=True); return
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save plant model for RL", "ps600_plant_model.json", "JSON (*.json);;YAML (*.yaml)")
            if not path: return
            try:
                target = save_plant_model(path, config, description=self._model_description(),
                                          identification=self._identification_for(config))
                self._message(f"Saved plant model to {target}. Train with it via  simulator: {{file: {target.name}}}  "
                              "in a research configuration, or  research_train.py --plant-model <file>.")
            except (OSError, ValueError) as error: self._message(str(error), error=True)

        def _identification_for(self, config):
            """Provenance of the last auto identification, if these are still its parameters."""
            if self._identification_record is None:
                return {}
            identified, record = self._identification_record
            return dict(record) if identified == config else {**record, "edited_after_identification": True}

        def _model_description(self):
            recording = Path(self.recording.path).name if self.recording is not None else ""
            if self._identification_record is not None:
                return f"PS600 plant identified from {recording}" if recording else "PS600 plant (identified)"
            return f"PS600 plant fitted manually to {recording}" if recording else "PS600 plant"

        def _save_comparison(self):
            if self.result is None: return
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save comparison", "simulator_comparison.csv", "CSV (*.csv)")
            if not path: return
            try:
                exported = export_comparison(self.result, Path(path))
                self._message(f"Saved comparison and its recorded settings: {exported}")
            except Exception as error: self._message(str(error), error=True)

        def _close_plots(self):
            """Release graphics items while their Qt scene and app still exist.

            Closing a parent widget does not call PlotWidget.close(). That
            method explicitly dismantles axes, menus and scene items in the
            order PySide requires; leaving them for interpreter shutdown can
            corrupt the heap after an otherwise successful GUI session.
            """
            if self._plots_closed:
                return
            self._plots_closed = True
            plots = (self.position_plot, self.angle_plot, self.input_plot,
                     self.position_error_plot, self.angle_error_plot, self.raw_plot)
            # Disconnect linked views before dismantling either endpoint.
            for plot in plots:
                plot.setXLink(None)
                plot.setYLink(None)
            for plot in plots:
                plot.close()
                plot.deleteLater()

        def closeEvent(self, event):
            self._closing = True
            if self._task is not None:
                self._task.cancel_event.set(); event.ignore()
                self._message("Stopping the background job before closing…")
            else:
                self._close_plots()
                event.accept()

        def dispose(self):
            """Finish owned jobs and queue destruction before QApplication dies.

            Normal window close waits asynchronously in closeEvent. Owners use
            this final cleanup when their event loop has stopped, including an
            application quit requested while a job was still running.
            """
            if self._disposed:
                return
            self._disposed = True
            self._closing = True
            task = self._task
            if task is not None:
                task.cancel_event.set()
                task.wait()
                self._task = None
                task.deleteLater()
            self.close()
            self.deleteLater()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare MAT measurements with the PS600 simulator; signal mappings always require confirmation.")
    parser.add_argument("--data", type=Path, help="MAT recording to import as an unconfirmed draft")
    parser.add_argument("--config", type=Path, help="Simulator JSON or research YAML containing a simulator section")
    parser.add_argument("--settings", type=Path, help="Mapping-preference JSON path (default: per-user application settings)")
    parser.add_argument("--no-restore", action="store_true", help="Do not reopen the last data file at startup")
    args = parser.parse_args(argv)
    if not QT_AVAILABLE:
        raise SystemExit("Install the fitting GUI dependencies: python -m pip install -r requirements-fitting.txt")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    app.setOrganizationName("GregorProject"); app.setApplicationName("PS600SimulatorFit")
    window = FittingWindow(data_path=args.data, config_path=args.config, settings_path=args.settings,
                           restore_last=not args.no_restore)
    window.show()
    try:
        return app.exec()
    finally:
        window.dispose()
        # processEvents() alone does not deliver DeferredDelete. Destroy our
        # windows and plots now, while QApplication and its graphics state live.
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


__all__ = ["QT_AVAILABLE", "read_simulator_parameters", "main"]
if QT_AVAILABLE: __all__.append("FittingWindow")
