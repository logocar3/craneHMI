"""Modeless YAML editing with explicit validation and new-file publication.

The editor prepares a future experiment. It never talks to a running learner
or overwrites the source configuration, including an attached run's config.
"""
from __future__ import annotations

from datetime import datetime
import hashlib
from pathlib import Path

from .schedule_preview import preview_text, stage_overview

try:
    from PySide6 import QtCore, QtGui, QtWidgets
    QT_AVAILABLE = True
except ImportError:
    QT_AVAILABLE = False


if QT_AVAILABLE:
    class ScheduleEditor(QtWidgets.QDialog):
        configuration_selected = QtCore.Signal(str)

        def __init__(self, config_path, *, project_root, parent=None):
            super().__init__(parent)
            self.setWindowTitle("Learning schedule · edit and validate YAML")
            self.setModal(False)
            self.resize(1320, 900)
            self.project_root = Path(project_root)
            self.source_path = Path(config_path).expanduser()
            self.saved_path = None
            self.validated_digest = None
            self.saved_digest = None
            self.config = self.report = None
            self._reveal_schedule = True
            self._build()
            self.load_document(self.source_path)

        def _build(self):
            outer = QtWidgets.QVBoxLayout(self)
            title = QtWidgets.QLabel("EDIT THE NEXT EXPERIMENT")
            title.setStyleSheet("font-size:20px; font-weight:700;")
            outer.addWidget(title)
            note = QtWidgets.QLabel("Use fixed stages or an adaptive range driven by independent distribution and frontier tests.\n"
                "Every parameter and gate is editable in YAML. Validate the effective values, save a copy, then select the next experiment.")
            note.setWordWrap(True); outer.addWidget(note)
            row = QtWidgets.QHBoxLayout()
            self.source_label = QtWidgets.QLabel(); self.source_label.setWordWrap(True)
            row.addWidget(self.source_label, 1)
            open_button = QtWidgets.QPushButton("Open YAML…"); open_button.clicked.connect(self._choose_document)
            row.addWidget(open_button)
            example_button = QtWidgets.QPushButton("Load custom example")
            example_button.clicked.connect(lambda: self.load_document(self.project_root / "configs/research_schedule_custom.yaml"))
            row.addWidget(example_button)
            convert_button = self.convert_button = QtWidgets.QPushButton("Convert legacy stages")
            convert_button.setToolTip("Turn an older fixed/friction/staged configuration into an editable explicit stage list in this draft. The original file and checkpoints stay unchanged.")
            convert_button.clicked.connect(self.convert_legacy)
            row.addWidget(convert_button)
            outer.addLayout(row)
            mode_row = QtWidgets.QHBoxLayout()
            mode_row.addWidget(QtWidgets.QLabel("Schedule mode"))
            self.mode_combo = QtWidgets.QComboBox()
            self.mode_combo.addItem("Fixed stages", "stages")
            self.mode_combo.addItem("Adaptive range", "adaptive")
            mode_row.addWidget(self.mode_combo)
            self.mode_template_button = QtWidgets.QPushButton("Insert mode template into draft")
            self.mode_template_button.setToolTip("Replace this draft's learning_schedule section with the selected template. Global simulator, reward and learner settings stay in the document. Undo restores the previous draft.")
            self.mode_template_button.clicked.connect(self.insert_mode_template)
            mode_row.addWidget(self.mode_template_button)
            hint = QtWidgets.QLabel("This changes the YAML draft when clicked; active learning is unaffected.")
            hint.setWordWrap(True)
            mode_row.addWidget(hint, 1)
            outer.addLayout(mode_row)

            splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
            self.editor = QtWidgets.QPlainTextEdit()
            self.editor.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.NoWrap)
            self.editor.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
            self.editor.setTabStopDistance(self.editor.fontMetrics().horizontalAdvance(" ") * 2)
            self.editor.setPlaceholderText("learning_schedule:\n  enabled: true\n  defaults: …\n  stages:\n    - name: My first stage\n      simulator: …")
            self.editor.textChanged.connect(self._document_changed)
            splitter.addWidget(self.editor)

            preview = QtWidgets.QWidget(); right = QtWidgets.QVBoxLayout(preview)
            right.setContentsMargins(4, 0, 0, 0)
            self.summary = QtWidgets.QLabel("Validate the YAML to inspect the effective stages.")
            self.summary.setWordWrap(True); right.addWidget(self.summary)
            self.table = QtWidgets.QTableWidget(0, 3)
            self.table.setHorizontalHeaderLabels(["Stage", "Simulator / episode changes", "Advance when"])
            self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
            self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
            self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
            self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
            self.table.setWordWrap(True)
            self.table.setMinimumHeight(210)
            self.table.itemSelectionChanged.connect(self._show_stage)
            right.addWidget(self.table)
            self.detail_title = QtWidgets.QLabel("Complete effective stage · selected from the validated draft")
            self.detail_title.setWordWrap(True); right.addWidget(self.detail_title)
            self.detail = QtWidgets.QPlainTextEdit(); self.detail.setReadOnly(True)
            self.detail.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.NoWrap)
            self.detail.setFont(self.editor.font()); right.addWidget(self.detail, 1)
            splitter.addWidget(preview); splitter.setSizes([660, 660])
            outer.addWidget(splitter, 1)
            buttons = QtWidgets.QHBoxLayout()
            self.validate_button = QtWidgets.QPushButton("Validate / preview")
            self.validate_button.clicked.connect(self.validate_document)
            self.save_button = QtWidgets.QPushButton("Save copy…")
            self.save_button.clicked.connect(self._choose_save)
            self.use_button = QtWidgets.QPushButton("Use for new experiment")
            self.use_button.setObjectName("primary")
            self.use_button.clicked.connect(self.use_saved)
            buttons.addWidget(self.validate_button); buttons.addWidget(self.save_button)
            buttons.addWidget(self.use_button); buttons.addStretch()
            close_button = QtWidgets.QPushButton("Close"); close_button.clicked.connect(self.close)
            buttons.addWidget(close_button); outer.addLayout(buttons)
            self.message = QtWidgets.QLabel("Ready"); self.message.setWordWrap(True)
            outer.addWidget(self.message)
            self._actions()

        def _digest(self):
            return hashlib.sha256(self.editor.toPlainText().encode("utf-8")).hexdigest()

        def _actions(self):
            validated = self.validated_digest is not None and self.validated_digest == self._digest()
            self.save_button.setEnabled(validated)
            self.use_button.setEnabled(validated and self.saved_digest == self.validated_digest and self.saved_path is not None)

        def _message(self, text, *, error=False):
            self.message.setText(text)
            self.message.setStyleSheet("color:#f1bf6a;" if error else "color:#73ddca;")

        def _document_changed(self):
            self.validated_digest = None
            self.config = self.report = None
            self.table.setRowCount(0); self.detail.clear()
            self.summary.setText("Edited draft · validate again to update the preview.")
            self._message("Changes are a draft. They do not change a running learner or the selected configuration.")
            self._sync_mode()
            self._actions()

        def _sync_mode(self):
            try:
                from .config_io import parse_config_text
                values = parse_config_text(self.editor.toPlainText())
                schedule = values.get("learning_schedule", {})
                mode = schedule.get("mode", "stages")
            except (ValueError, TypeError, AttributeError):
                return
            index = self.mode_combo.findData(mode)
            if index >= 0:
                self.mode_combo.setCurrentIndex(index)
            adaptive = mode == "adaptive"
            self.convert_button.setEnabled(not adaptive)
            self.table.setVisible(not adaptive)

        def insert_mode_template(self):
            try:
                from .config_io import parse_config_text
                import yaml
                values = parse_config_text(self.editor.toPlainText())
                mode = self.mode_combo.currentData()
                if mode == "adaptive":
                    from .adaptive_config import AdaptiveCurriculumConfig
                    adaptive = AdaptiveCurriculumConfig.from_dict({
                        "parameters": {"friction_scale": {"initial_range": [0., 0.], "allowed_range": [0., 1.],
                            "increase_step": .01, "decrease_step": .005}},
                        "fixed": {"simulator": {"input_delay_samples": 0, "input_delay_range": None}}})
                    section = {"enabled": True, "mode": "adaptive", "defaults": {}, "adaptive": adaptive.to_dict()}
                else:
                    section = {"enabled": True, "mode": "stages", "defaults": {},
                               "stages": [{"name": "My first condition", "simulator": {}, "randomization": {}}]}
                values["learning_schedule"] = section
                for legacy in ("curriculum", "staged_curriculum"):
                    values[legacy] = {**values.get(legacy, {}), "enabled": False}
                # A single cursor edit gives Undo the complete preceding draft.
                cursor = self.editor.textCursor()
                cursor.beginEditBlock(); cursor.select(QtGui.QTextCursor.SelectionType.Document)
                cursor.insertText(yaml.safe_dump(values, sort_keys=False, allow_unicode=True))
                cursor.endEditBlock()
                self._focus_schedule()
                self._message("Template inserted into this draft. Edit its bounds, increments, evaluation gates and fixed simulator settings, then Validate. Undo restores the previous schedule.")
                return True
            except Exception as error:
                self._message(f"Cannot insert template: {error}", error=True)
                return False

        def load_document(self, path):
            try:
                path = Path(path).expanduser()
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeError) as error:
                self._message(f"Cannot open configuration: {error}", error=True); return False
            self.source_path = path; self.saved_path = None; self.saved_digest = None
            self.editor.setPlainText(text)
            self._reveal_schedule = True
            if self.isVisible(): self._focus_schedule()
            self.source_label.setText(f"Source: {path}\nSaving creates a new file; this source remains unchanged.")
            self._message("Configuration opened as a draft. Validate before saving or selecting it.")
            self._actions(); return True

        def _focus_schedule(self):
            text = self.editor.toPlainText()
            position = next((text.find(key) for key in ("learning_schedule:", "staged_curriculum:", "curriculum:")
                             if text.find(key) >= 0), 0)
            cursor = self.editor.textCursor(); cursor.setPosition(position)
            self.editor.setTextCursor(cursor)
            self.editor.verticalScrollBar().setValue(self.editor.document().findBlock(position).blockNumber())
            self._reveal_schedule = False

        def showEvent(self, event):
            super().showEvent(event)
            if self._reveal_schedule: self._focus_schedule()

        def _choose_document(self):
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open research configuration", str(self.project_root / "configs"), "Configuration (*.yaml *.yml *.json)")
            if path: self.load_document(path)

        def convert_legacy(self):
            try:
                from .schedule_migration import convert_legacy_schedule
                import yaml
                config, _ = preview_text(self.editor.toPlainText())
                if config.learning_schedule.enabled:
                    self._message("This draft already has an explicit learning_schedule. Edit its stages directly.")
                    return False
                converted = convert_legacy_schedule(config)
                self.editor.setPlainText(yaml.safe_dump(converted.to_dict(), sort_keys=False, allow_unicode=True))
                self._focus_schedule()
            except Exception as error:
                self._message(f"Could not convert the legacy configuration: {error}", error=True); return False
            valid = self.validate_document()
            if valid:
                self._message("Legacy conditions converted into explicit stages in this draft. Review and save a new copy for a new experiment; checkpoints and the source are unchanged.")
            return valid

        def validate_document(self):
            try:
                config, report = preview_text(self.editor.toPlainText())
            except Exception as error:
                self.validated_digest = None; self.config = self.report = None
                self.table.setRowCount(0); self.detail.clear()
                self.summary.setText("Invalid configuration · correct the error below")
                self._message(str(error), error=True); self._actions(); return False
            self.config, self.report = config, report
            self.validated_digest = self._digest()
            adaptive = report["mode"] == "adaptive"
            condition = "adaptive range" if adaptive else f"{report['stage_count']} stage(s)"
            self.summary.setText(f"Valid · {condition} · {report['total_transitions']:,} aggregate transitions\n"
                                 f"{report['num_envs']} parallel environments · {report['mode']}")
            self.table.setVisible(not adaptive)
            self.convert_button.setEnabled(not adaptive)
            if adaptive:
                import yaml
                self.table.setRowCount(0)
                self.detail_title.setText("Adaptive rules and complete initial condition · ranges apply only at resets")
                self.detail.setPlainText(yaml.safe_dump({"adaptive": report["adaptive"],
                    "resolved_initial_condition": report["stages"][0]}, sort_keys=False, allow_unicode=True))
                self._message("Adaptive settings and all allowed bounds validated. Distribution and frontier tests control range updates; a separate fixed benchmark compares best policies.")
                self._actions(); return True
            self.table.setRowCount(len(report["stages"]))
            for row, stage in enumerate(report["stages"]):
                cells = stage_overview(stage, report["base_simulator"])
                for column, value in enumerate(cells):
                    item = QtWidgets.QTableWidgetItem((f"{row + 1}. " if column == 0 else "") + value)
                    item.setToolTip(value); self.table.setItem(row, column, item)
            self.table.resizeRowsToContents()
            if self.table.rowCount(): self.table.selectRow(0)
            self._message("All stages validated. The detail pane shows the values that will be used, including inherited settings.")
            self._actions(); return True

        def _show_stage(self):
            if self.report is None: return
            if self.report["mode"] == "adaptive": return
            row = self.table.currentRow()
            if not 0 <= row < len(self.report["stages"]): return
            import yaml
            stage = self.report["stages"][row]
            self.detail_title.setText(f"Stage {row + 1}: {stage['name']} · complete effective values")
            self.detail.setPlainText(yaml.safe_dump(stage, sort_keys=False, allow_unicode=True))

        def save_copy_to(self, path):
            if self.validated_digest != self._digest() or self.report is None:
                self._message("Validate the current draft before saving it.", error=True); return False
            path = Path(path).expanduser()
            if path.suffix.lower() not in (".yaml", ".yml"):
                self._message("Choose a .yaml or .yml filename for this configuration copy.", error=True); return False
            try:
                # Exclusive creation avoids overwriting an attached run's
                # original file or an independently edited configuration.
                with path.open("x", encoding="utf-8", newline="\n") as stream:
                    stream.write(self.editor.toPlainText().rstrip() + "\n")
            except OSError as error:
                self._message(f"Could not save a new configuration: {error}. Choose a new filename.", error=True); return False
            self.saved_path = path.resolve(); self.saved_digest = self.validated_digest
            self._message(f"Saved {path.name}. Use for new experiment selects this file; training starts only when you press Start learner.")
            self._actions(); return True

        def _choose_save(self):
            name = self.project_root / "configs" / f"custom_schedule_{datetime.now():%Y%m%d_%H%M%S}.yaml"
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save a new configuration copy", str(name), "YAML (*.yaml *.yml)")
            if path: self.save_copy_to(path)

        def use_saved(self):
            if not self.use_button.isEnabled():
                self._message("Validate and save the current draft before selecting it.", error=True); return False
            try:
                # A file changed outside this editor cannot be selected as if
                # it were the validated draft.
                saved = self.saved_path.read_text(encoding="utf-8").rstrip()
                if saved != self.editor.toPlainText().rstrip():
                    raise ValueError("The saved copy changed outside the editor. Save the validated draft to a new file.")
            except (OSError, UnicodeError, ValueError) as error:
                self.saved_digest = None; self._actions(); self._message(str(error), error=True); return False
            self.configuration_selected.emit(str(self.saved_path))
            self._message(f"Selected {self.saved_path.name} for a new experiment. No learner was started.")
            return True


__all__ = ["QT_AVAILABLE"]
if QT_AVAILABLE:
    __all__.append("ScheduleEditor")
