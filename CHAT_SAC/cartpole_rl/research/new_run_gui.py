"""New-experiment editor for network architectures and state restarts.

The editor prepares a *future* experiment: it never talks to a running learner
and never overwrites its source file. Architecture and restart settings are
chosen when an experiment is created; they cannot be changed for a launched,
saved or resumed destination. The diagnostics panel reads status data only.

Pure helpers (``form_values``, ``merge_form_changes``, ``restart_status_lines``)
contain no Qt so they can be tested headlessly.
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import math
from pathlib import Path

from .algorithm_configs import ON_POLICY_ALGORITHMS
from .network_architectures import architecture_preview, format_preview, parse_widths_text

FORM_FIELDS = ("actor_hidden_sizes", "critic_hidden_sizes", "restart_enabled", "restart_probability",
               "restart_capacity", "restart_capture_every", "restart_warmup", "restart_min_remaining")
_RESTART_KEYS = {"restart_enabled": "enabled", "restart_probability": "probability",
                 "restart_capacity": "capacity", "restart_capture_every": "capture_every_transitions",
                 "restart_warmup": "warmup_transitions", "restart_min_remaining": "min_remaining_seconds"}


def form_values(values):
    """Extract the editable form fields from a parsed YAML mapping."""
    algorithm = values.get("algorithm", "sac")
    section = values.get(algorithm) or {}
    restarts = values.get("state_restarts") or {}
    from .restart_config import StateRestartConfig
    defaults = StateRestartConfig()
    def widths(name):
        value = section.get(name)
        return None if value is None else [int(item) for item in value]
    return {"algorithm": algorithm,
            "hidden_sizes": list(section.get("hidden_sizes") or [128, 128]),
            "actor_hidden_sizes": widths("actor_hidden_sizes"),
            "critic_hidden_sizes": widths("critic_hidden_sizes"),
            **{form: restarts.get(key, getattr(defaults, key)) for form, key in _RESTART_KEYS.items()}}


def merge_form_changes(values, baseline, current):
    """Write only form fields whose value changed since ``baseline``.

    Untouched YAML values (including later manual architecture edits) are
    left exactly as parsed; nothing else is rounded or rewritten.
    """
    import copy
    result = copy.deepcopy(values)
    algorithm = result.get("algorithm", "sac")
    changed = [name for name in FORM_FIELDS if current.get(name) != baseline.get(name)]
    for name in changed:
        value = current[name]
        if name in ("actor_hidden_sizes", "critic_hidden_sizes"):
            section = result.setdefault(algorithm, {})
            if value is None:
                section.pop(name, None)
            else:
                section[name] = list(value)
        else:
            result.setdefault("state_restarts", {})[_RESTART_KEYS[name]] = value
    return result, changed


def preview_configuration(text):
    """Strictly validate a YAML draft and describe its networks/restarts."""
    from .config import load_config_text
    config = load_config_text(text)
    settings = config.algorithm_config
    preview = architecture_preview(config.algorithm, settings, config.observation_dim,
                                   objectives=max(2, len(config.reward.objectives)))
    lines = [f"Algorithm: {config.algorithm}", format_preview(preview), ""]
    restarts = config.state_restarts
    if restarts.enabled:
        from .restart_config import history_steps, required_remaining_steps
        lines.append(f"State restarts: ENABLED · probability {restarts.probability:g} · capacity {restarts.capacity:,}")
        lines.append(f"  capture every {restarts.capture_every_transitions:,} aggregate transitions · "
                     f"warm-up {restarts.warmup_transitions:,} · up to {restarts.max_candidates_per_capture} copies/capture")
        lines.append(f"  priority exponent {restarts.priority_exponent:g} · visit penalty {restarts.visit_penalty:g} · "
                     f"uniform fraction {restarts.uniform_fraction:g} · min quality {restarts.min_quality:g}")
        for index, (simulator, environment, _) in enumerate(config.restart_profiles()):
            dt = simulator.control_dt
            horizon = int(round(environment.episode_seconds / dt))
            first = history_steps(history_length=environment.history_length, history_stride=environment.history_stride,
                                  reward_history_steps=environment.reward_history_steps)
            last = horizon - required_remaining_steps(restarts, success_hold_seconds=environment.success_hold_seconds,
                                                      control_dt=dt)
            lines.append(f"  profile {index + 1}: capturable elapsed time {first * dt:.3f}–{last * dt:.3f} s of "
                         f"{environment.episode_seconds:g} s")
        lines.append("  Evaluation, gates, ADR and best-policy selection always use ordinary starts.")
    else:
        lines.append("State restarts: disabled (ordinary resets only).")
    return config, "\n".join(lines)


def _fraction(value):
    return "—" if value is None else f"{100 * value:.1f}%"


def _number(value, digits=3):
    if value is None:
        return "—"
    return f"{value:.{digits}f}" if isinstance(value, float) and math.isfinite(value) else str(value)


def restart_status_lines(status):
    """Read-only text for the diagnostics panel from status.json content."""
    info = (status or {}).get("state_restarts")
    if not info:
        return ["State restarts are not enabled for the attached run (ordinary resets only)."]
    lines = [f"Learner transitions: {status.get('transitions', 0):,}",
             f"Archive: {info['archive_size']:,} / {info['capacity']:,} cells · "
             f"requested probability {info['probability']:g}",
             f"Starts after reset: normal {info['normal_starts']:,} · archive {info['archive_starts']:,} · "
             f"archive start fraction {_fraction(info.get('archive_start_episode_fraction'))}",
             f"Archive transition fraction: {_fraction(info.get('archive_transition_fraction'))} "
             "(suffixes are shorter than full episodes)", ""]
    for origin in ("normal", "archive"):
        row = info[origin]
        lines.append(f"{origin.capitalize()} starts: {row['episodes']:,} completed episodes · "
                     f"{row['transitions']:,} transitions · {row['successes']:,} successes "
                     f"({_fraction(row.get('success_rate'))}) · mean return {_number(row.get('mean_return'))}")
    lines.append("Archive returns cover only the remaining episode suffix.")
    lines.append(f"Context resets: {info.get('context_resets', 0)} · discarded partial episodes: "
                 f"{info.get('discarded_partial_episodes', 0)}")
    last = info.get("last_restart")
    if last:
        lines.append(f"Latest restart: archive #{last['archive_id']} from source episode {last['source_episode_id']} "
                     f"(captured at transition {last['source_transition']:,}), start {last['start_seconds']:.3f} s, "
                     f"remaining {last['remaining_seconds']:.3f} s, range v{last['source_range_version']}→"
                     f"v{last['current_range_version']}, learner transition {last['learner_transition']:,}")
    lines.append(f"Evaluation start distribution: {info.get('evaluation_start_distribution', 'normal_only')}")
    return lines


try:
    from PySide6 import QtCore, QtGui, QtWidgets
    QT_AVAILABLE = True
except ImportError:
    QT_AVAILABLE = False


if QT_AVAILABLE:
    class NetworkRestartEditor(QtWidgets.QDialog):
        """Networks and state restarts for the next experiment."""
        configuration_selected = QtCore.Signal(str)

        def __init__(self, config_path, *, project_root, parent=None):
            super().__init__(parent)
            self.setWindowTitle("Networks and state restarts · new experiment")
            self.setModal(False)
            self.resize(1280, 860)
            self.project_root = Path(project_root)
            self.source_path = Path(config_path).expanduser()
            self.saved_path = self.saved_digest = self.validated_digest = None
            self.locked = False
            self._baseline = {}
            self._syncing = False
            self._build()
            self.load_document(self.source_path)

        # -- layout ------------------------------------------------------
        def _build(self):
            outer = QtWidgets.QVBoxLayout(self)
            note = QtWidgets.QLabel(
                "Choose actor/critic widths and the restart distribution for a NEW experiment. "
                "Blank widths inherit hidden_sizes. Restarts change only training starts; "
                "evaluation always uses ordinary starts. A running learner is unaffected.")
            note.setWordWrap(True); outer.addWidget(note)
            self.source_label = QtWidgets.QLabel(); self.source_label.setWordWrap(True)
            outer.addWidget(self.source_label)
            splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
            left = QtWidgets.QWidget(); form = QtWidgets.QFormLayout(left)
            self.algorithm_label = QtWidgets.QLabel("—")
            self.shared_label = QtWidgets.QLabel("—")
            self.actor_edit = QtWidgets.QLineEdit(); self.actor_edit.setPlaceholderText("inherit hidden_sizes, e.g. 64, 64")
            self.critic_edit = QtWidgets.QLineEdit(); self.critic_edit.setPlaceholderText("inherit hidden_sizes, e.g. 256, 256")
            self.critic_title = QtWidgets.QLabel("Critic hidden layers")
            self.restart_check = QtWidgets.QCheckBox("Enable prioritized state restarts")
            self.probability_spin = QtWidgets.QDoubleSpinBox(); self.probability_spin.setRange(0.0, 0.999); self.probability_spin.setDecimals(3); self.probability_spin.setSingleStep(0.05)
            self.capacity_spin = QtWidgets.QSpinBox(); self.capacity_spin.setRange(1, 100000)
            self.capture_spin = QtWidgets.QSpinBox(); self.capture_spin.setRange(1, 2_000_000_000); self.capture_spin.setGroupSeparatorShown(True)
            self.warmup_spin = QtWidgets.QSpinBox(); self.warmup_spin.setRange(0, 2_000_000_000); self.warmup_spin.setGroupSeparatorShown(True)
            self.remaining_spin = QtWidgets.QDoubleSpinBox(); self.remaining_spin.setRange(0.001, 100000.0); self.remaining_spin.setDecimals(3); self.remaining_spin.setSuffix(" s")
            form.addRow("Algorithm", self.algorithm_label)
            form.addRow("Shared hidden_sizes", self.shared_label)
            form.addRow("Actor hidden layers", self.actor_edit)
            form.addRow(self.critic_title, self.critic_edit)
            form.addRow(self.restart_check)
            form.addRow("Archive-start probability", self.probability_spin)
            form.addRow("Archive capacity (cells)", self.capacity_spin)
            form.addRow("Capture every (aggregate transitions)", self.capture_spin)
            form.addRow("Warm-up transitions", self.warmup_spin)
            form.addRow("Minimum remaining time", self.remaining_spin)
            buttons = QtWidgets.QHBoxLayout()
            self.apply_button = QtWidgets.QPushButton("Apply form to YAML")
            self.apply_button.setToolTip("Writes only the form fields you changed; other YAML values stay as written.")
            self.apply_button.clicked.connect(self.apply_form)
            self.reload_button = QtWidgets.QPushButton("Reload form from YAML")
            self.reload_button.clicked.connect(self.reload_form)
            buttons.addWidget(self.apply_button); buttons.addWidget(self.reload_button)
            form.addRow(buttons)
            self.preview = QtWidgets.QPlainTextEdit(); self.preview.setReadOnly(True)
            self.preview.setMinimumHeight(260)
            form.addRow(self.preview)
            splitter.addWidget(left)
            self.editor = QtWidgets.QPlainTextEdit()
            self.editor.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.NoWrap)
            self.editor.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
            self.editor.textChanged.connect(self._document_changed)
            splitter.addWidget(self.editor); splitter.setSizes([520, 760])
            outer.addWidget(splitter, 1)
            row = QtWidgets.QHBoxLayout()
            self.validate_button = QtWidgets.QPushButton("Validate / preview"); self.validate_button.clicked.connect(self.validate_document)
            self.save_button = QtWidgets.QPushButton("Save copy…"); self.save_button.clicked.connect(self._choose_save)
            self.use_button = QtWidgets.QPushButton("Use for new experiment"); self.use_button.setObjectName("primary")
            self.use_button.clicked.connect(self.use_saved)
            for button in (self.validate_button, self.save_button, self.use_button):
                row.addWidget(button)
            row.addStretch()
            close = QtWidgets.QPushButton("Close"); close.clicked.connect(self.close); row.addWidget(close)
            outer.addLayout(row)
            self.message = QtWidgets.QLabel("Ready"); self.message.setWordWrap(True); outer.addWidget(self.message)
            for widget in (self.actor_edit, self.critic_edit):
                widget.textEdited.connect(self._form_changed)
            self.restart_check.toggled.connect(self._form_changed)
            for widget in (self.probability_spin, self.capacity_spin, self.capture_spin, self.warmup_spin, self.remaining_spin):
                widget.valueChanged.connect(self._form_changed)
            self._actions()

        # -- state -------------------------------------------------------
        def _digest(self):
            return hashlib.sha256(self.editor.toPlainText().encode("utf-8")).hexdigest()

        def _actions(self):
            validated = self.validated_digest is not None and self.validated_digest == self._digest()
            editable = not self.locked
            self.save_button.setEnabled(editable and validated)
            self.use_button.setEnabled(editable and validated and self.saved_path is not None
                                       and self.saved_digest == self.validated_digest)
            for widget in (self.actor_edit, self.critic_edit, self.restart_check, self.probability_spin,
                           self.capacity_spin, self.capture_spin, self.warmup_spin, self.remaining_spin,
                           self.apply_button, self.reload_button):
                widget.setEnabled(editable)
            self.editor.setReadOnly(not editable)

        def _message(self, text, *, error=False):
            self.message.setText(text)
            self.message.setStyleSheet("color:#f1bf6a;" if error else "color:#73ddca;")

        def set_locked(self, locked, reason=""):
            """A launched/saved/resumed destination makes this editor read-only."""
            self.locked = bool(locked)
            if self.locked:
                self._message(reason or "Read-only: the selected destination already has a run. Choose New experiment "
                              "to edit networks/restarts for a fresh run.", error=True)
            self._actions()

        def current_form(self):
            return {"actor_hidden_sizes": parse_widths_text(self.actor_edit.text()),
                    "critic_hidden_sizes": parse_widths_text(self.critic_edit.text()),
                    "restart_enabled": self.restart_check.isChecked(),
                    "restart_probability": round(self.probability_spin.value(), 6),
                    "restart_capacity": self.capacity_spin.value(),
                    "restart_capture_every": self.capture_spin.value(),
                    "restart_warmup": self.warmup_spin.value(),
                    "restart_min_remaining": round(self.remaining_spin.value(), 6)}

        def _set_form(self, values):
            self._syncing = True
            try:
                self.algorithm_label.setText(values["algorithm"])
                self.shared_label.setText(", ".join(str(item) for item in values["hidden_sizes"]))
                self.critic_title.setText("Value hidden layers" if values["algorithm"] in ON_POLICY_ALGORITHMS
                                         else "Critic hidden layers")
                self.actor_edit.setText("" if values["actor_hidden_sizes"] is None else ", ".join(map(str, values["actor_hidden_sizes"])))
                self.critic_edit.setText("" if values["critic_hidden_sizes"] is None else ", ".join(map(str, values["critic_hidden_sizes"])))
                self.restart_check.setChecked(bool(values["restart_enabled"]))
                self.probability_spin.setValue(float(values["restart_probability"]))
                self.capacity_spin.setValue(int(values["restart_capacity"]))
                self.capture_spin.setValue(int(values["restart_capture_every"]))
                self.warmup_spin.setValue(int(values["restart_warmup"]))
                self.remaining_spin.setValue(float(values["restart_min_remaining"]))
            finally:
                self._syncing = False
            # The baseline is the form as displayed, so untouched fields never merge.
            try:
                self._baseline = self.current_form()
            except ValueError:
                self._baseline = {}

        def _form_changed(self, *_):
            if self._syncing:
                return
            self.validated_digest = None
            self._message("Form edited · Apply form to YAML, then Validate.")
            self._actions()

        def _document_changed(self):
            if self._syncing:
                return
            self.validated_digest = None
            self.preview.setPlainText("Edited draft · validate again to update the preview.")
            self._actions()

        # -- operations --------------------------------------------------
        def load_document(self, path):
            try:
                path = Path(path).expanduser()
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeError) as error:
                self._message(f"Cannot open configuration: {error}", error=True); return False
            self.source_path = path; self.saved_path = self.saved_digest = None
            self.editor.setPlainText(text)
            self.source_label.setText(f"Source: {path}\nSaving creates a new file; this source remains unchanged.")
            self.reload_form()
            self._message("Configuration opened as a draft. Validate before saving or selecting it.")
            self._actions(); return True

        def reload_form(self):
            try:
                from .config_io import parse_config_text
                self._set_form(form_values(parse_config_text(self.editor.toPlainText())))
                return True
            except Exception as error:
                self._message(f"Cannot read the form fields from YAML: {error}", error=True); return False

        def apply_form(self):
            if self.locked:
                return False
            try:
                from .config_io import parse_config_text
                import yaml
                current = self.current_form()
                values, changed = merge_form_changes(parse_config_text(self.editor.toPlainText()), self._baseline, current)
            except Exception as error:
                self._message(f"Cannot apply the form: {error}", error=True); return False
            if not changed:
                self._message("No form fields changed; the YAML draft is unchanged.")
                return True
            cursor = self.editor.textCursor()
            cursor.beginEditBlock(); cursor.select(QtGui.QTextCursor.SelectionType.Document)
            cursor.insertText(yaml.safe_dump(values, sort_keys=False, allow_unicode=True))
            cursor.endEditBlock()
            self._baseline = current
            self._message(f"Applied {', '.join(changed)} to the YAML draft. Validate before saving.")
            return True

        def validate_document(self):
            try:
                _, text = preview_configuration(self.editor.toPlainText())
            except Exception as error:
                self.validated_digest = None
                self.preview.setPlainText(f"Invalid configuration:\n{error}")
                self._message(str(error), error=True); self._actions(); return False
            self.validated_digest = self._digest()
            self.preview.setPlainText(text)
            self._message("Valid. Parameter counts are computed from the actual observation schema.")
            self._actions(); return True

        def save_copy_to(self, path):
            if self.locked or self.validated_digest != self._digest():
                self._message("Validate the current draft before saving it.", error=True); return False
            path = Path(path).expanduser()
            if path.suffix.lower() not in (".yaml", ".yml"):
                self._message("Choose a .yaml or .yml filename.", error=True); return False
            try:
                with path.open("x", encoding="utf-8", newline="\n") as stream:
                    stream.write(self.editor.toPlainText().rstrip() + "\n")
            except OSError as error:
                self._message(f"Could not save a new configuration: {error}. Choose a new filename.", error=True); return False
            self.saved_path = path.resolve(); self.saved_digest = self.validated_digest
            self._message(f"Saved {path.name}. Use for new experiment selects it; training starts only with Start learner.")
            self._actions(); return True

        def _choose_save(self):
            name = self.project_root / "configs" / f"custom_networks_{datetime.now():%Y%m%d_%H%M%S}.yaml"
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save a new configuration copy", str(name), "YAML (*.yaml *.yml)")
            if path:
                self.save_copy_to(path)

        def use_saved(self):
            if not self.use_button.isEnabled():
                self._message("Validate and save the current draft before selecting it.", error=True); return False
            try:
                saved = self.saved_path.read_text(encoding="utf-8").rstrip()
                if saved != self.editor.toPlainText().rstrip():
                    raise ValueError("The saved copy changed outside the editor. Save the validated draft to a new file.")
            except (OSError, UnicodeError, ValueError) as error:
                self.saved_digest = None; self._actions(); self._message(str(error), error=True); return False
            self.configuration_selected.emit(str(self.saved_path))
            self._message(f"Selected {self.saved_path.name} for a new experiment. No learner was started.")
            return True

    class RestartDiagnosticsPanel(QtWidgets.QWidget):
        """Read-only origin statistics; never touches learner objects."""

        def __init__(self, parent=None):
            super().__init__(parent)
            layout = QtWidgets.QVBoxLayout(self)
            title = QtWidgets.QLabel("STATE RESTARTS · read-only training diagnostics")
            title.setStyleSheet("font-weight:700;")
            layout.addWidget(title)
            self.text = QtWidgets.QPlainTextEdit(); self.text.setReadOnly(True)
            layout.addWidget(self.text, 1)
            self.update_status(None)

        def update_status(self, status):
            self.text.setPlainText("\n".join(restart_status_lines(status)))


__all__ = ["form_values", "merge_form_changes", "preview_configuration", "restart_status_lines", "QT_AVAILABLE"]
if QT_AVAILABLE:
    __all__ += ["NetworkRestartEditor", "RestartDiagnosticsPanel"]
