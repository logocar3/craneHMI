"""Study setup and progress views for the single-learner HPO supervisor."""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
import uuid

from .adaptive_gui import finite_number


def prepare_search_request(training_path, search_path, benchmark_path, output, device):
    """Validate a concrete launch without reserving, training or writing files."""
    from .config import load_config
    from .hpo_config import load_hpo_config
    from .benchmark_evaluation import fixed_benchmark_config, validate_benchmark_compatibility
    paths = [Path(value).expanduser().resolve() for value in (training_path, search_path)]
    training = load_config(paths[0])
    settings = load_hpo_config(paths[1])
    benchmark_path = Path(benchmark_path).expanduser().resolve() if str(benchmark_path).strip() else None
    benchmark = load_config(benchmark_path) if benchmark_path else fixed_benchmark_config(training)
    effective = replace(training, training=replace(training.training, device=device)).validate()
    settings.validate_for(effective)
    validate_benchmark_compatibility(effective, benchmark)
    destination = Path(output).expanduser().resolve()
    if destination.exists() and not destination.is_dir():
        raise ValueError("Study output must be a directory")
    if destination.is_dir() and not (destination / "study.json").is_file():
        unexpected = {path.name for path in destination.iterdir()} - {"learner.log", "console.log"}
        if unexpected:
            raise ValueError("Output already contains a different run. Choose a new study directory.")
    return {"training_path": str(paths[0]), "search_path": str(paths[1]),
            "benchmark_path": None if benchmark_path is None else str(benchmark_path),
            "output": str(destination), "device": device, "algorithm": training.algorithm,
            "budget": settings.budget_preview(effective), "search": settings.to_dict(),
            "benchmark": benchmark.to_dict(), "resume": (destination / "study.json").is_file()}


def study_summary(status):
    trial = finite_number(status.get("trial_number"))
    trial_label = "—" if trial is None else str(int(trial) + 1)
    steps = finite_number(status.get("transitions"))
    return (f"AUTOMATIC TUNING · {str(status.get('phase', status.get('status', 'waiting'))).upper()} · "
            f"trial {trial_label}/{status.get('trial_limit', '?')} · "
            f"{int(steps or 0):,} aggregate transitions · one learner at a time")


try:
    from PySide6 import QtCore, QtWidgets
    QT_AVAILABLE = True
except ImportError:
    QT_AVAILABLE = False


if QT_AVAILABLE:
    class SearchSetupDialog(QtWidgets.QDialog):
        launch_requested = QtCore.Signal(dict)

        def __init__(self, *, project_root, training_path, output, device="cpu", parent=None):
            super().__init__(parent)
            self.project_root = Path(project_root)
            self.request = None
            self.setWindowTitle("Automatic hyperparameter search · preview budget")
            self.setModal(False)
            self.resize(970, 760)
            outer = QtWidgets.QVBoxLayout(self)
            note = QtWidgets.QLabel("TPE proposes optimizer settings. Each candidate uses the same resource budgets and seed sets; "
                "held-out confirmation checks the selected winner. Only one learner runs at a time. "
                "Edit the search YAML to set trials, seeds, resource steps and parameter ranges.")
            note.setWordWrap(True); outer.addWidget(note)
            form = QtWidgets.QGridLayout()
            self.training_edit = QtWidgets.QLineEdit(str(training_path))
            self.search_edit = QtWidgets.QLineEdit(str(self.project_root / "configs/research_sac_hpo.yaml"))
            self.benchmark_edit = QtWidgets.QLineEdit()
            self.benchmark_edit.setPlaceholderText("Empty: freeze top-level training task; optional explicit fixed benchmark YAML")
            self.benchmark_edit.setToolTip("An example is configs/research_hpo_benchmark.yaml. Preview verifies the actual task and observation layout before launch.")
            self.output_edit = QtWidgets.QLineEdit(str(output))
            for row, (label, widget) in enumerate((("Training YAML", self.training_edit), ("Search YAML", self.search_edit),
                                                  ("Fixed benchmark YAML", self.benchmark_edit), ("Study directory", self.output_edit))):
                form.addWidget(QtWidgets.QLabel(label), row, 0)
                form.addWidget(widget, row, 1)
                browse = QtWidgets.QPushButton("Browse…")
                browse.clicked.connect(lambda checked=False, field=widget: self._browse(field))
                form.addWidget(browse, row, 2)
                widget.textChanged.connect(self._invalidate)
            choices = QtWidgets.QHBoxLayout()
            choices.addWidget(QtWidgets.QLabel("Training device"))
            self.device_combo = QtWidgets.QComboBox(); self.device_combo.addItems(["cpu", "cuda", "auto"])
            if self.device_combo.findText(device) < 0:
                self.device_combo.addItem(device)
            self.device_combo.setCurrentText(device)
            self.device_combo.currentTextChanged.connect(self._invalidate)
            choices.addWidget(self.device_combo)
            new_button = QtWidgets.QPushButton("New study directory")
            new_button.clicked.connect(self._new_directory)
            choices.addWidget(new_button); choices.addStretch()
            form.addLayout(choices, 4, 0, 1, 3)
            outer.addLayout(form)
            self.budget_label = QtWidgets.QLabel("Preview the maximum compute budget before starting.")
            self.budget_label.setWordWrap(True)
            outer.addWidget(self.budget_label)
            self.preview = QtWidgets.QPlainTextEdit(); self.preview.setReadOnly(True)
            self.preview.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.NoWrap)
            outer.addWidget(self.preview, 1)
            row = QtWidgets.QHBoxLayout()
            self.validate_button = QtWidgets.QPushButton("Validate / preview budget")
            self.validate_button.clicked.connect(self.validate_settings)
            row.addWidget(self.validate_button)
            self.launch_button = QtWidgets.QPushButton("Start / resume search")
            self.launch_button.setObjectName("primary"); self.launch_button.setEnabled(False)
            self.launch_button.clicked.connect(self.launch)
            row.addWidget(self.launch_button); row.addStretch()
            close = QtWidgets.QPushButton("Close"); close.clicked.connect(self.close); row.addWidget(close)
            outer.addLayout(row)
            self.message = QtWidgets.QLabel("No search started."); self.message.setWordWrap(True)
            outer.addWidget(self.message)

        def _invalidate(self, *_):
            self.request = None
            self.launch_button.setEnabled(False)
            self.message.setText("Settings changed; validate the budget and fixed benchmark again.")

        def _browse(self, field):
            if field is self.output_edit:
                path = QtWidgets.QFileDialog.getExistingDirectory(self, "Select study directory", field.text())
            else:
                path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Select YAML configuration",
                    field.text() or str(self.project_root / "configs"), "Configuration (*.yaml *.yml *.json)")
            if path:
                field.setText(path)

        def _new_directory(self):
            base = Path(self.output_edit.text()).expanduser().parent
            self.output_edit.setText(str(base / f"hpo_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"))

        def validate_settings(self):
            try:
                request = prepare_search_request(self.training_edit.text(), self.search_edit.text(),
                    self.benchmark_edit.text(), self.output_edit.text(), self.device_combo.currentText())
                budget = request["budget"]
                total = budget["maximum_search_transitions"] + budget["maximum_confirmation_transitions"]
                self.budget_label.setText(
                    f"Maximum {total:,} training transitions · {budget['trials']} candidates × {budget['training_seeds']} training seeds · "
                    f"resources/seed {budget['resource_steps_per_seed']}\n"
                    f"Up to {budget['maximum_tuning_episodes']:,} tuning episodes + {budget['confirmation_episodes']:,} confirmation episodes. "
                    "Pruning and early completion may use less. One concurrent learner.")
                import yaml
                self.preview.setPlainText(yaml.safe_dump({"algorithm": request["algorithm"], "budget": budget,
                    "search": request["search"], "fixed_benchmark": request["benchmark"]}, sort_keys=False, allow_unicode=True))
                self.request = request
                self.launch_button.setEnabled(True)
                self.message.setText("Valid. Start/resume acquires the run manager's single-learner slot. "
                    "Existing study inputs must match its saved identity. Stop saves progress for resume.")
                return True
            except Exception as error:
                self.request = None
                self.launch_button.setEnabled(False)
                self.message.setText(str(error))
                return False

        def launch(self):
            # Re-read files to catch edits made after the preview. No worker is
            # created by this dialog; the viewer owns the shared reservation.
            if not self.validate_settings():
                return False
            self.launch_requested.emit(self.request)
            return True


    class SearchProgressPanel(QtWidgets.QWidget):
        configuration_selected = QtCore.Signal(str)

        def __init__(self, parent=None):
            super().__init__(parent)
            self.run = None
            self._signature = None
            layout = QtWidgets.QVBoxLayout(self)
            self.summary = QtWidgets.QLabel("Attach a hyperparameter study to inspect candidates.")
            self.summary.setWordWrap(True); layout.addWidget(self.summary)
            self.detail = QtWidgets.QLabel(); self.detail.setWordWrap(True); layout.addWidget(self.detail)
            self.table = QtWidgets.QTableWidget(0, 5)
            self.table.setHorizontalHeaderLabels(["Trial", "State", "Success", "Boundary failures", "Search score"])
            self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
            self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
            self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
            self.table.verticalHeader().hide()
            layout.addWidget(self.table, 1)
            row = QtWidgets.QHBoxLayout()
            self.use_button = QtWidgets.QPushButton("Use winning configuration for a new run")
            self.use_button.setEnabled(False)
            self.use_button.clicked.connect(self.use_winner)
            row.addWidget(self.use_button)
            self.confirmation = QtWidgets.QLabel("Confirmation results appear after selecting a completed trial.")
            self.confirmation.setWordWrap(True); row.addWidget(self.confirmation, 1)
            layout.addLayout(row)

        def set_run(self, run):
            self.run = None if run is None else Path(run)
            self._signature = None
            self.table.setRowCount(0)
            self.use_button.setEnabled(False)
            self.confirmation.setText("Confirmation results appear after selecting a completed trial.")

        def update_status(self, status):
            if status.get("kind") != "hyperparameter_search":
                return
            self.summary.setText(study_summary(status))
            seed_steps = int(finite_number(status.get("active_seed_transitions")) or 0)
            seed_target = int(finite_number(status.get("resource_per_seed")) or 0)
            best = finite_number(status.get("best_trial"))
            best_label = "—" if best is None else str(int(best) + 1)
            self.detail.setText(f"Seed {status.get('active_seed', '—')} · "
                f"current seed step {seed_steps:,} / {seed_target:,} · best completed trial {best_label}\n"
                "Search chooses complete candidates on the fixed benchmark. Live optimizer and reward changes are disabled for this study.")
            if self.run is None:
                return
            self.use_button.setEnabled((self.run / "best_config.yaml").is_file())
            path = self.run / "trials.json"
            try:
                stat = path.stat()
                signature = (stat.st_mtime_ns, stat.st_size)
                if signature != self._signature:
                    rows = json.loads(path.read_text(encoding="utf-8"))
                    if not isinstance(rows, list):
                        raise ValueError("Trial summary must be a list")
                    self.table.setRowCount(len(rows))
                    for index, row in enumerate(rows):
                        metrics = row.get("metrics") or {}
                        success = finite_number(metrics.get("final_success_rate"))
                        boundary = finite_number(metrics.get("rail_hit_rate"))
                        score = finite_number(row.get("value"))
                        values = [str(int(row["number"]) + 1), str(row.get("state", "—")),
                                  "—" if success is None else f"{success:.1%}",
                                  "—" if boundary is None else f"{boundary:.1%}",
                                  "—" if score is None else f"{score:.6g}"]
                        for column, value in enumerate(values):
                            item = QtWidgets.QTableWidgetItem(value)
                            item.setToolTip(json.dumps(row.get("params", {}), indent=2))
                            self.table.setItem(index, column, item)
                    self._signature = signature
            except (OSError, ValueError, TypeError, KeyError):
                pass
            confirmation = self.run / "confirmation.json"
            try:
                saved = json.loads(confirmation.read_text(encoding="utf-8"))
                metrics = saved.get("metrics", saved.get("summary", {}))
                success = finite_number(metrics.get("final_success_rate"))
                self.confirmation.setText("Held-out confirmation complete" + (" · " + f"success {success:.1%}" if success is not None else "")
                    + ". See confirmation.json for seed results.")
            except (OSError, ValueError, TypeError, AttributeError):
                pass

        def use_winner(self):
            if self.run is not None and (self.run / "best_config.yaml").is_file():
                self.configuration_selected.emit(str(self.run / "best_config.yaml"))


__all__ = ["prepare_search_request", "study_summary", "QT_AVAILABLE"]
if QT_AVAILABLE:
    __all__ += ["SearchSetupDialog", "SearchProgressPanel"]
