"""Form editor for the rig settings: one field per setting, grouped by section, with tooltips.

Fields are typed from the default value: check box (bool), combo box (backend, θ sign), number
field (int/float, validated), comma-separated numbers (lists), text (paths). Changed fields are
highlighted until applied; settings marked ↻ only take effect on reconnect.
"""
from __future__ import annotations

import copy
from typing import Any

from PySide6 import QtCore, QtGui, QtWidgets

from .settings import DEFAULTS
from .settings_help import NOT_LIVE, SECTIONS, help_for

CHANGED_STYLE = "background: #fff1c2;"
INVALID_STYLE = "background: #ffd6d6;"


def _fmt(v: Any) -> str:
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        return f"{v:.10g}"
    if isinstance(v, list):
        return ", ".join(_fmt(x) for x in v)
    return str(v)


class _Field:
    def __init__(self, path: str, default: Any, form: "SettingsForm"):
        self.path, self.default = path, default
        label, unit, text = help_for(path)
        live = path not in NOT_LIVE
        self.label = QtWidgets.QLabel(f"{label}{f' [{unit}]' if unit else ''}{'' if live else '  ↻'}")
        tip = f"<b>{path}</b>{f' [{unit}]' if unit else ''}<br>{text}<br><i>Default: {_fmt(default)}</i>"
        if not live:
            tip += "<br><i>↻ takes effect on reconnect.</i>"
        self.label.setToolTip(tip)
        key = path.split(".")[-1]
        if isinstance(default, bool):
            self.w = QtWidgets.QCheckBox()
            self.w.toggled.connect(form._changed)
        elif key == "backend":
            self.w = QtWidgets.QComboBox()
            self.w.addItems(["sim", "pokeys"])
            self.w.currentTextChanged.connect(form._changed)
        elif key == "theta_sign":
            self.w = QtWidgets.QComboBox()
            self.w.addItems(["+1", "-1"])
            self.w.currentTextChanged.connect(form._changed)
        else:
            self.w = QtWidgets.QLineEdit()
            if isinstance(default, (int, float)):
                self.w.setAlignment(QtCore.Qt.AlignRight)
                self.w.setMaximumWidth(160)
            self.w.textChanged.connect(form._changed)
        self.w.setToolTip(tip)

    def set(self, v: Any):
        key = self.path.split(".")[-1]
        self.w.blockSignals(True)
        if isinstance(self.w, QtWidgets.QCheckBox):
            self.w.setChecked(bool(v))
        elif key == "theta_sign":
            self.w.setCurrentText("-1" if float(v) < 0 else "+1")
        elif isinstance(self.w, QtWidgets.QComboBox):
            self.w.setCurrentText(str(v))
        else:
            self.w.setText(_fmt(v))
        self.w.blockSignals(False)

    def get(self) -> Any:
        """Parsed value; raises ValueError when the text is not valid for the field type."""
        d = self.default
        key = self.path.split(".")[-1]
        if isinstance(self.w, QtWidgets.QCheckBox):
            return self.w.isChecked()
        if key == "theta_sign":
            return -1 if self.w.currentText() == "-1" else 1
        if isinstance(self.w, QtWidgets.QComboBox):
            return self.w.currentText()
        text = self.w.text().strip()
        if isinstance(d, int) and not isinstance(d, bool):
            return int(float(text))
        if isinstance(d, float):
            return float(text)
        if isinstance(d, list):
            return [float(x) for x in text.replace(";", ",").split(",") if x.strip()]
        return text


class SettingsForm(QtWidgets.QWidget):
    """``set_settings(dict)`` fills the form; ``settings()`` returns the edited dict (ValueError if invalid)."""

    applied = QtCore.Signal(dict)

    def __init__(self, settings: dict[str, Any], parent=None):
        super().__init__(parent)
        self._base = copy.deepcopy(settings)
        self.fields: dict[str, _Field] = {}
        lay = QtWidgets.QVBoxLayout(self)
        top = QtWidgets.QHBoxLayout()
        self.filter = QtWidgets.QLineEdit()
        self.filter.setPlaceholderText("Filter settings…")
        self.filter.textChanged.connect(self._filter)
        top.addWidget(self.filter, 1)
        lay.addLayout(top)
        info = QtWidgets.QLabel("Hover over a name for an explanation. Apply sends the values to the running rig at "
                                "once and saves settings/rig_settings.json; ↻ settings need a reconnect.")
        info.setWordWrap(True)
        lay.addWidget(info)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        inner = QtWidgets.QWidget()
        self._inner = QtWidgets.QVBoxLayout(inner)
        self.groups: dict[str, tuple[QtWidgets.QGroupBox, QtWidgets.QFormLayout]] = {}
        for section, title in SECTIONS.items():
            box = QtWidgets.QGroupBox(title)
            form = QtWidgets.QFormLayout(box)
            form.setFieldGrowthPolicy(QtWidgets.QFormLayout.ExpandingFieldsGrow)
            self.groups[section] = (box, form)
            defaults = DEFAULTS if section == "" else DEFAULTS[section]
            for key, default in defaults.items():
                if section == "" and isinstance(default, dict):
                    continue
                path = key if section == "" else f"{section}.{key}"
                f = _Field(path, default, self)
                self.fields[path] = f
                form.addRow(f.label, f.w)
            self._inner.addWidget(box)
        self._inner.addStretch(1)
        scroll.setWidget(inner)
        lay.addWidget(scroll, 1)
        row = QtWidgets.QHBoxLayout()
        self.status = QtWidgets.QLabel("")
        self.b_apply = QtWidgets.QPushButton("Apply and save")
        self.b_apply.setToolTip("Send the values to the running rig and save them as the defaults")
        self.b_apply.clicked.connect(self._apply)
        b_revert = QtWidgets.QPushButton("Revert")
        b_revert.setToolTip("Discard edits not yet applied")
        b_revert.clicked.connect(lambda: self.set_settings(self._base))
        b_def = QtWidgets.QPushButton("Defaults…")
        b_def.setToolTip("Fill in the built-in defaults of one section (not applied until you press Apply)")
        b_def.clicked.connect(self._defaults_menu)
        row.addWidget(self.status, 1)
        for b in (b_def, b_revert, self.b_apply):
            row.addWidget(b)
        lay.addLayout(row)
        self.set_settings(settings)

    # ------------------------------------------------------------------ data
    def set_settings(self, settings: dict[str, Any]):
        self._base = copy.deepcopy(settings)
        for path, f in self.fields.items():
            f.set(self._lookup(settings, path, f.default))
        self._changed()

    @staticmethod
    def _lookup(settings, path, default):
        node = settings
        for part in path.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def settings(self) -> dict[str, Any]:
        out = copy.deepcopy(self._base)
        bad = []
        for path, f in self.fields.items():
            try:
                v = f.get()
            except ValueError:
                bad.append(path)
                continue
            parts = path.split(".")
            node = out
            for part in parts[:-1]:
                node = node.setdefault(part, {})
            node[parts[-1]] = v
        if bad:
            raise ValueError("invalid value: " + ", ".join(bad))
        return out

    # ------------------------------------------------------------------ ui
    def _changed(self, *_):
        n_changed, n_bad = 0, 0
        for path, f in self.fields.items():
            try:
                v = f.get()
                ok = True
            except ValueError:
                ok = False
            base = self._lookup(self._base, path, f.default)
            if not ok:
                n_bad += 1
                f.w.setStyleSheet(INVALID_STYLE)
            elif v != base and not (isinstance(v, float) and isinstance(base, (int, float))
                                    and abs(v - base) <= 1e-12 * max(1.0, abs(base))):
                n_changed += 1
                f.w.setStyleSheet(CHANGED_STYLE)
            else:
                f.w.setStyleSheet("")
        self.status.setText(f"{n_bad} invalid field(s)" if n_bad else
                            (f"{n_changed} unapplied change(s)" if n_changed else "All settings applied"))
        self.b_apply.setEnabled(n_bad == 0)

    def _apply(self):
        try:
            data = self.settings()
        except ValueError as error:
            QtWidgets.QMessageBox.warning(self, "Invalid settings", str(error))
            return
        self.set_settings(data)
        self.applied.emit(data)

    def _filter(self, text):
        text = text.lower().strip()
        for section, (box, form) in self.groups.items():
            visible = 0
            for path, f in self.fields.items():
                if (path.split(".")[0] if "." in path else "") != section:
                    continue
                hit = not text or text in path.lower() or text in f.label.text().lower() or \
                    text in f.label.toolTip().lower()
                form.setRowVisible(f.w, hit)
                visible += hit
            box.setVisible(visible > 0)

    def _defaults_menu(self):
        menu = QtWidgets.QMenu(self)
        for section, title in SECTIONS.items():
            if section == "":
                continue
            menu.addAction(title, lambda s=section: self._fill_defaults(s))
        menu.exec(QtGui.QCursor.pos())

    def _fill_defaults(self, section):
        for path, f in self.fields.items():
            if path.startswith(section + "."):
                f.set(f.default)
        self._changed()


__all__ = ["SettingsForm"]
