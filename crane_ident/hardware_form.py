"""Hardware tab of the experiment GUI: the CHAT_SAC hardware configuration the rig connects with, edited as in
the PS600 hardware GUI (``CHAT_SAC/hardware_gui.py``, tab *Hardware configuration*): every section and field,
with the same choices and tooltips.

The form edits the JSON file of ``settings.hardware_config``; *Save* writes it and the rig uses it from the next
*Connect*. ``set_hoist_reference`` stores a measured cable length (the 'Set cable length' button of the
Rail & pendulum tab) in the file at once, without saving other edits of the form.
"""
from __future__ import annotations

from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Callable

from PySide6 import QtCore, QtWidgets

from .hw import HardwareConfig, load_config_checked  # noqa: F401  (puts CHAT_SAC on sys.path)
from cartpole_rl.hardware.config import save_hardware_config  # noqa: E402
from cartpole_rl.hardware.gui import CHOICES, OPTIONAL_INT, OPTIONAL_STR, SECTION_TITLES, TOOLTIPS  # noqa: E402

PLACEMENT = {"device": 0, "encoders": 0, "output": 1, "hoist": 2, "failsafe": 2, "safety": 2, "loop": 2,
             "simulation": 2, "network": 2}


def read_config(path: Path) -> HardwareConfig:
    """The configuration in ``path`` as written (no backend override); defaults when the file is missing."""
    return load_config_checked(path)[0] if Path(path).is_file() else HardwareConfig()


def set_hoist_reference(path: Path, ref_counts: int, ref_length_m: float) -> HardwareConfig:
    """Store the cable-length reference in the file ``path`` (the rest of the file unchanged)."""
    cfg = read_config(path).with_section("hoist", ref_counts=int(ref_counts), ref_length_m=float(ref_length_m))
    save_hardware_config(cfg, path)
    return cfg


class HardwareConfigForm(QtWidgets.QWidget):
    """Every field of a HardwareConfig, three columns, Open / Save / Save as / Reload."""

    saved = QtCore.Signal(str)              # path written

    def __init__(self, path: Path, on_open: Callable[[], None] | None = None, parent=None):
        super().__init__(parent)
        self.path = Path(path)
        self._form: dict[tuple[str, str], QtWidgets.QWidget] = {}
        self._loading = False
        outer = QtWidgets.QVBoxLayout(self)
        bar = QtWidgets.QHBoxLayout()
        self.path_label = QtWidgets.QLabel("")
        bar.addWidget(self.path_label, 1)
        for text, fn, tip in (("Open…", on_open, "Use another hardware configuration file (saved in the settings)"),
                              ("Reload", lambda: self.load(self.path), "Discard the edits: read the file again"),
                              ("Save as…", self._save_as, "Write the form to a new file and use it"),
                              ("Save", lambda: self.save(), "Write the form to the file; the rig uses it from the "
                                                           "next Connect")):
            if fn is None:
                continue
            b = QtWidgets.QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            bar.addWidget(b)
        outer.addLayout(bar)
        self.error = QtWidgets.QLabel("")
        self.error.setStyleSheet("color: #b00020")
        self.error.setWordWrap(True)
        outer.addWidget(self.error)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        holder = QtWidgets.QWidget()
        cols = QtWidgets.QHBoxLayout(holder)
        columns = [QtWidgets.QVBoxLayout() for _ in range(3)]
        for c in columns:
            cols.addLayout(c, 1)
        general = QtWidgets.QGroupBox("General")
        form = QtWidgets.QFormLayout(general)
        defaults = HardwareConfig()
        self._add(form, "", "backend", defaults.backend)
        self._add(form, "", "record_dir", defaults.record_dir)
        columns[0].addWidget(general)
        # The sections this CHAT_SAC version has (an older bundled copy may lack e.g. hoist; a newer one may
        # have more, placed in the last column).
        present = [f.name for f in fields(defaults) if is_dataclass(getattr(defaults, f.name))]
        order = [s for s in PLACEMENT if s in present] + [s for s in present if s not in PLACEMENT]
        for section in order:
            column = PLACEMENT.get(section, 2)
            box = QtWidgets.QGroupBox(SECTION_TITLES.get(section, section))
            form = QtWidgets.QFormLayout(box)
            value = getattr(defaults, section)
            for item in fields(value):
                self._add(form, section, item.name, getattr(value, item.name))
            columns[column].addWidget(box)
        for c in columns:
            c.addStretch()
        scroll.setWidget(holder)
        outer.addWidget(scroll, 1)
        self.load(self.path)

    # -- widgets ----------------------------------------------------------------------------------------------
    def _add(self, form, section: str, name: str, value):
        key = (section, name)
        if key in CHOICES:
            w = QtWidgets.QComboBox()
            w.addItems(list(CHOICES[key]))
            w.currentIndexChanged.connect(self._changed)
        elif isinstance(value, bool):
            w = QtWidgets.QCheckBox()
            w.toggled.connect(self._changed)
        elif key in OPTIONAL_INT or key in OPTIONAL_STR or isinstance(value, str):
            w = QtWidgets.QLineEdit()
            if key in OPTIONAL_INT or key in OPTIONAL_STR:
                w.setPlaceholderText("none")
            w.textChanged.connect(self._changed)
        elif isinstance(value, int):
            w = QtWidgets.QSpinBox()
            w.setRange(-2_000_000_000, 2_000_000_000)
            w.valueChanged.connect(self._changed)
        else:
            w = QtWidgets.QDoubleSpinBox()
            w.setRange(-1e7, 1e7)
            w.setDecimals(12 if 0 < abs(value) < 1e-3 else 6)    # never round a calibration away
            w.setSingleStep(abs(value) / 10 if value else 0.1)
            w.valueChanged.connect(self._changed)
        if TOOLTIPS.get(key):
            w.setToolTip(TOOLTIPS[key])
        self._form[key] = w
        form.addRow(name.replace("_", " "), w)

    def _changed(self, *_):
        if self._loading:
            return
        try:
            self.config()
            self.error.setText("")
        except (ValueError, TypeError) as error:
            self.error.setText(f"Invalid: {error}")
        self.path_label.setText(f"{self.path}  (edited, not saved)")

    # -- values -----------------------------------------------------------------------------------------------
    @staticmethod
    def _set_widget(w, value) -> None:
        if isinstance(w, QtWidgets.QComboBox):
            w.setCurrentText(str(value))
        elif isinstance(w, QtWidgets.QCheckBox):
            w.setChecked(bool(value))
        elif isinstance(w, QtWidgets.QSpinBox):
            w.setValue(int(value))
        elif isinstance(w, QtWidgets.QDoubleSpinBox):
            w.setValue(float(value))
        else:
            w.setText("" if value is None else str(value))

    def set_config(self, cfg: HardwareConfig) -> None:
        self._loading = True
        try:
            data = cfg.to_dict()
            for (section, name), w in self._form.items():
                self._set_widget(w, data[name] if not section else data[section][name])
        finally:
            self._loading = False
        self.error.setText("")

    def edit_values(self, section: str, values: dict) -> list[str]:
        """Put ``values`` into the form as unsaved edits (the operator reviews them and presses Save).
        Returns the names this version of the form does not have."""
        missing = []
        for name, value in values.items():
            w = self._form.get((section, name))
            if w is None:
                missing.append(f"{section}.{name}")
            else:
                self._set_widget(w, value)
        self._changed()
        return missing

    def config(self) -> HardwareConfig:
        data = HardwareConfig().to_dict()
        for (section, name), w in self._form.items():
            if isinstance(w, QtWidgets.QComboBox):
                value = w.currentText()
            elif isinstance(w, QtWidgets.QCheckBox):
                value = w.isChecked()
            elif isinstance(w, (QtWidgets.QSpinBox, QtWidgets.QDoubleSpinBox)):
                value = w.value()
            else:
                text = w.text().strip()
                if (section, name) in OPTIONAL_STR:
                    value = text or None
                elif (section, name) in OPTIONAL_INT:
                    try:
                        value = int(text) if text else None
                    except ValueError:
                        raise ValueError(f"{section}.{name} must be a whole number or blank") from None
                else:
                    value = text
            if section:
                data[section][name] = value
            else:
                data[name] = value
        return HardwareConfig.from_dict(data)

    def load(self, path: Path) -> None:
        self.path = Path(path)
        try:
            cfg, warnings = load_config_checked(self.path) if self.path.is_file() else (HardwareConfig(), [])
            self.set_config(cfg)
            self.path_label.setText(str(self.path) + ("" if self.path.is_file() else "  (missing: defaults)"))
            self.error.setText("\n".join("Warning: " + w for w in warnings))
        except (ValueError, OSError) as error:
            self.error.setText(f"Cannot read {self.path.name}: {error}")

    def save(self, path: Path | None = None) -> bool:
        try:
            cfg = self.config()
        except (ValueError, TypeError) as error:
            self.error.setText(f"Not saved: {error}")
            return False
        self.path = Path(path or self.path)
        save_hardware_config(cfg, self.path)
        self.path_label.setText(str(self.path))
        self.saved.emit(str(self.path))
        return True

    def _save_as(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save the hardware configuration as",
                                                        str(self.path.parent), "JSON (*.json)")
        if path:
            self.save(Path(path))

    def show_hoist_reference(self, ref_counts: int, ref_length_m: float) -> None:
        """Show a reference that ``set_hoist_reference`` already wrote to the file."""
        was = self._loading
        self._loading = True
        try:
            self._form[("hoist", "ref_counts")].setValue(int(ref_counts))
            self._form[("hoist", "ref_length_m")].setValue(float(ref_length_m))
        finally:
            self._loading = was


__all__ = ["HardwareConfigForm", "read_config", "set_hoist_reference"]
