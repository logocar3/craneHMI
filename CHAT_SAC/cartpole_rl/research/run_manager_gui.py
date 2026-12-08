"""A read-only run overview with explicit learner lifecycle actions."""
from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
import time

from PySide6 import QtCore, QtWidgets
from .algorithm_configs import ALGORITHM_NAMES, algorithm_label
from .run_retention import (
    FINISHED_RUN_RETENTION_HOURS, prune_finished_runs, prunable_runs, retention_state, save_run,
    saved_info, unflag_saved, validate_run_name,
)

RETENTION_REFRESH_SECONDS = 20.0

ALL_STATES, ACTIVE_STATES, INACTIVE_STATES = "All states", "Active / starting", "Not active"
ALL_ALGORITHMS = "All algorithms"
DATE_PRESETS = ("Any time", "Today", "Last 7 days", "Last 30 days", "Custom range")


def started_local(row):
    """A row's start time in local time, or None when it is unknown."""
    try:
        return datetime.fromisoformat(row.get("started_utc")).astimezone()
    except (ValueError, TypeError):
        return None


def algorithm_name(row):
    algorithm = row.get("algorithm", "unknown")
    return algorithm_label(algorithm) if algorithm in ALGORITHM_NAMES else str(algorithm)


def date_window(preset, *, today=None, first=None, last=None):
    """Inclusive local (first, last) dates for a preset; (None, None) means any time."""
    today = today or date.today()
    if preset == "Today":
        return today, today
    if preset == "Last 7 days":
        return today - timedelta(days=6), today
    if preset == "Last 30 days":
        return today - timedelta(days=29), today
    if preset == "Custom range":
        return first, last
    return None, None


def filter_runs(rows, *, text="", state=ALL_STATES, algorithm=ALL_ALGORITHMS, first=None, last=None):
    """Rows matching every filter. Text matches the folder name or full path,
    case-insensitively; a date window excludes runs with an unknown start."""
    needle = text.strip().lower()
    kept = []
    for row in rows:
        if needle and needle not in row["run_dir"].lower():
            continue
        active = bool(row.get("blocks_start"))
        if state == ACTIVE_STATES and not active or state == INACTIVE_STATES and active:
            continue
        if state not in (ALL_STATES, ACTIVE_STATES, INACTIVE_STATES) and row.get("manager_status") != state:
            continue
        if algorithm != ALL_ALGORITHMS and algorithm_name(row) != algorithm:
            continue
        if first is not None or last is not None:
            started = started_local(row)
            if started is None or (first is not None and started.date() < first) or (
                    last is not None and started.date() > last):
                continue
        kept.append(row)
    return kept


class SaveRunDialog(QtWidgets.QDialog):
    """Flag a run as saved (never auto-pruned) and optionally rename its folder."""

    def __init__(self, run_dir, parent=None):
        super().__init__(parent)
        run = Path(run_dir)
        info = saved_info(run) or {}
        self.setWindowTitle("Save run")
        layout = QtWidgets.QFormLayout(self)
        explanation = QtWidgets.QLabel(
            "A saved run keeps all its full learner checkpoints (it stays resumable). Unsaved runs lose them "
            f"{FINISHED_RUN_RETENTION_HOURS:g} h after finishing; actors, metrics and evaluations are always kept.")
        explanation.setWordWrap(True)
        layout.addRow(explanation)
        self.name = QtWidgets.QLineEdit(run.name)
        self.name.setToolTip("The run folder is renamed to this. Not possible while a learner uses the run.")
        self.note = QtWidgets.QPlainTextEdit(info.get("note", ""))
        self.note.setPlaceholderText("Optional note for later reference")
        self.note.setFixedHeight(80)
        self.error = QtWidgets.QLabel()
        self.error.setStyleSheet("color: #c0392b")
        self.error.setWordWrap(True)
        layout.addRow("Folder name", self.name)
        layout.addRow("Note", self.note)
        layout.addRow(self.error)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Save |
                                             QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)
        self.resize(520, 0)

    def _accept(self):
        try:
            validate_run_name(self.name.text())
        except ValueError as error:
            self.error.setText(str(error))
            return
        self.accept()

    def values(self):
        return self.name.text().strip(), self.note.toPlainText().strip()


class RunManagerDialog(QtWidgets.QDialog):
    def __init__(self, registry, *, attach, show_log, replay, start_prepared, renamed=None, parent=None):
        super().__init__(parent)
        self.registry = registry
        self.attach_callback, self.log_callback, self.replay_callback = attach, show_log, replay
        self.start_callback = start_prepared
        self.renamed_callback = renamed
        self._paths = []
        self.rows = []
        self._retention = {}  # run_dir -> (computed monotonic time, label)
        self.setWindowTitle("Learner run manager")
        self.resize(1120, 590)
        layout = QtWidgets.QVBoxLayout(self)
        self.summary = QtWidgets.QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        root = QtWidgets.QLabel(f"Runs folder: {self.registry.root}")
        root.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(root)
        layout.addLayout(self._build_filters())
        self.table = QtWidgets.QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Run", "Algorithm", "Process state", "PID", "Steps", "Started (local)",
                                              "Retention"])
        self.table.horizontalHeaderItem(6).setToolTip(
            f"Unsaved runs lose their full learner checkpoints {FINISHED_RUN_RETENTION_HOURS:g} h after their last "
            "activity (checked when a learner starts, or with 'Prune finished runs…'). Saved runs are kept.")
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSortingEnabled(False)
        self.table.verticalHeader().setVisible(False)
        for column in range(7):
            self.table.horizontalHeader().setSectionResizeMode(column, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.table.itemSelectionChanged.connect(self._buttons)
        layout.addWidget(self.table, 1)
        actions = QtWidgets.QHBoxLayout()
        self.attach_button = self._button("Attach selected", self._attach)
        self.log_button = self._button("Show log", self._log)
        self.replay_button = self._button("Replay latest policy", self._replay)
        self.stop_button = self._button("Stop selected learner", self._stop)
        for button in (self.attach_button, self.log_button, self.replay_button, self.stop_button):
            actions.addWidget(button)
        actions.addWidget(self._button("Add run folder…", self._add_folder))
        actions.addWidget(self._button("Refresh", self.refresh))
        layout.addLayout(actions)
        keep = QtWidgets.QHBoxLayout()
        self.save_button = self._button("Save / rename…", self._save)
        self.save_button.setToolTip("Flag the selected run as saved (never auto-pruned), rename its folder and add a note.")
        self.unsave_button = self._button("Remove saved flag", self._unsave)
        self.prune_button = self._button("Prune finished runs…", self._prune)
        self.prune_button.setToolTip(
            f"Delete full learner checkpoints of runs in the runs folder that finished at least "
            f"{FINISHED_RUN_RETENTION_HOURS:g} h ago and are not saved. Asks for confirmation first.")
        for button in (self.save_button, self.unsave_button):
            keep.addWidget(button)
        keep.addStretch()
        keep.addWidget(self.prune_button)
        layout.addLayout(keep)
        self.message = QtWidgets.QLabel("Stop is cooperative: the learner finishes its current update and saves a checkpoint.")
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        start = QtWidgets.QHBoxLayout()
        self.allow_parallel = QtWidgets.QCheckBox("Allow one additional parallel learner")
        self.allow_parallel.setToolTip("Explicitly permit this launch alongside existing learners. It uses additional CPU/GPU memory. This choice resets after starting.")
        self.allow_parallel.toggled.connect(self._buttons)
        start.addWidget(self.allow_parallel)
        start.addStretch()
        self.start_button = self._button("Start prepared learner", self._start)
        self.start_button.setObjectName("primary")
        start.addWidget(self.start_button)
        start.addWidget(self._button("Close", self.close))
        layout.addLayout(start)
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(1000)
        self.timer.timeout.connect(self.refresh)
        self.refresh()

    def _build_filters(self):
        row = QtWidgets.QHBoxLayout()
        self.filter_text = QtWidgets.QLineEdit()
        self.filter_text.setPlaceholderText("Filter by run name or path")
        self.filter_text.setClearButtonEnabled(True)
        self.filter_text.textChanged.connect(self._render)
        row.addWidget(self.filter_text, 2)
        self.filter_state = QtWidgets.QComboBox()
        self.filter_state.addItems([ALL_STATES, ACTIVE_STATES, INACTIVE_STATES])
        self.filter_state.setToolTip("Active / starting: learners holding a slot. "
                                     "The entries below it are the exact process states currently listed.")
        self.filter_algorithm = QtWidgets.QComboBox(); self.filter_algorithm.addItem(ALL_ALGORITHMS)
        self.filter_date = QtWidgets.QComboBox(); self.filter_date.addItems(DATE_PRESETS)
        self.filter_date.setToolTip("Filters on the run's start time (local). "
                                    "Runs with an unknown start are hidden while a date filter is set.")
        today = QtCore.QDate.currentDate()
        self.filter_from = QtWidgets.QDateEdit(today.addDays(-7)); self.filter_to = QtWidgets.QDateEdit(today)
        for label, widget in (("State", self.filter_state), ("Algorithm", self.filter_algorithm),
                              ("Started", self.filter_date), ("from", self.filter_from), ("to", self.filter_to)):
            row.addWidget(QtWidgets.QLabel(label)); row.addWidget(widget)
        for widget in (self.filter_from, self.filter_to):
            widget.setCalendarPopup(True); widget.setDisplayFormat("yyyy-MM-dd"); widget.setEnabled(False)
            widget.dateChanged.connect(self._render)
        for combo in (self.filter_state, self.filter_algorithm, self.filter_date):
            combo.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToContents)
            combo.currentIndexChanged.connect(self._render)
        row.addWidget(self._button("Clear filters", self.clear_filters))
        self.filter_count = QtWidgets.QLabel()
        row.addWidget(self.filter_count)
        self._all_rows = []
        return row

    def clear_filters(self):
        widgets = (self.filter_text, self.filter_state, self.filter_algorithm, self.filter_date)
        for widget in widgets:
            widget.blockSignals(True)
        self.filter_text.clear()
        for combo in widgets[1:]:
            combo.setCurrentIndex(0)
        for widget in widgets:
            widget.blockSignals(False)
        self._render()

    def filters(self):
        """The current filter values, as keyword arguments for filter_runs."""
        first, last = date_window(self.filter_date.currentText(),
                                  first=self.filter_from.date().toPython(), last=self.filter_to.date().toPython())
        if first is not None and last is not None and first > last:
            first, last = last, first
        return {"text": self.filter_text.text(), "state": self.filter_state.currentText(),
                "algorithm": self.filter_algorithm.currentText(), "first": first, "last": last}

    @staticmethod
    def _sync_choices(combo, fixed, values):
        """Offer the values present in the run list, keeping the current choice."""
        current = combo.currentText()
        wanted = list(fixed) + sorted(set(values) - set(fixed))
        if current not in wanted:
            wanted.append(current)  # a filter never silently resets while its runs are gone
        if [combo.itemText(index) for index in range(combo.count())] != wanted:
            combo.blockSignals(True)
            combo.clear(); combo.addItems(wanted); combo.setCurrentText(current)
            combo.blockSignals(False)

    @staticmethod
    def _button(text, callback):
        button = QtWidgets.QPushButton(text)
        button.setMinimumHeight(30)
        button.clicked.connect(callback)
        return button

    def selected(self):
        row = self.table.currentRow()
        item = self.table.item(row, 0) if row >= 0 else None
        return item.data(QtCore.Qt.ItemDataRole.UserRole) if item is not None else None

    def select_run(self, run_dir):
        target = str(Path(run_dir).resolve())
        if target not in self._paths and any(row["run_dir"] == target for row in self._all_rows):
            self.clear_filters()  # a run asked for by path is never hidden by a filter
        if target in self._paths:
            self.table.selectRow(self._paths.index(target))

    def refresh(self):
        try:
            self._all_rows = self.registry.list_runs()
        except Exception as error:
            self.message.setText(f"Run list could not refresh: {error}")
            self.start_button.setEnabled(False)
            return
        self._sync_choices(self.filter_state, (ALL_STATES, ACTIVE_STATES, INACTIVE_STATES),
                           [row["manager_status"] for row in self._all_rows])
        self._sync_choices(self.filter_algorithm, (ALL_ALGORITHMS,), [algorithm_name(row) for row in self._all_rows])
        self._render()

    def _render(self):
        """Show the rows that pass the filters; polling never reorders them."""
        custom = self.filter_date.currentText() == "Custom range"
        self.filter_from.setEnabled(custom); self.filter_to.setEnabled(custom)
        try:
            rows = filter_runs(self._all_rows, **self.filters())
            self.filter_count.setText(f"Showing {len(rows)} of {len(self._all_rows)}")
            chosen = self.selected()
            selected_path = chosen.get("run_dir") if chosen else None
            by_path = {row["run_dir"]: row for row in rows}
            # Polling never sorts the selected row out from under the user.
            paths = [path for path in self._paths if path in by_path]
            paths += [row["run_dir"] for row in rows if row["run_dir"] not in paths]
            self.rows = [by_path[path] for path in paths]
            self.table.blockSignals(True)
            if paths != self._paths:
                self.table.setRowCount(len(paths))
                self._paths = paths
            for index, row in enumerate(self.rows):
                started = started_local(row)
                started = started.strftime("%Y-%m-%d %H:%M:%S") if started is not None else "—"
                steps = row.get("transitions")
                values = [Path(row["run_dir"]).name, algorithm_name(row),
                          row["manager_status"], str(row.get("pid") or "—"),
                          f"{steps:,}" if isinstance(steps, int) else "—", started, self._retention_label(row)]
                for column, value in enumerate(values):
                    item = self.table.item(index, column)
                    if item is None:
                        item = QtWidgets.QTableWidgetItem(); self.table.setItem(index, column, item)
                    if item.text() != value:
                        item.setText(value)
                    item.setToolTip(row["run_dir"])
                    if column == 0:
                        item.setData(QtCore.Qt.ItemDataRole.UserRole, row)
            if selected_path in paths:
                self.table.selectRow(paths.index(selected_path))
            elif selected_path is not None:
                self.table.clearSelection(); self.table.setCurrentCell(-1, -1)
            self.table.blockSignals(False)
            active = sum(row["active"] for row in self._all_rows)
            unknown = sum(row["uncertain"] for row in self._all_rows)
            self.summary.setText(f"{active} learner(s) active or starting" +
                (f" · {unknown} process ownership check(s) unavailable" if unknown else "") +
                ". Default: one learner at a time. Attach to an existing run or stop it before starting another.")
            self._buttons()
        except Exception as error:
            self.table.blockSignals(False)
            self.message.setText(f"Run list could not refresh: {error}")
            self.start_button.setEnabled(False)

    def _buttons(self):
        selected = self.selected()
        for button in (self.attach_button, self.log_button):
            button.setEnabled(selected is not None)
        self.stop_button.setEnabled(bool(selected and selected.get("can_stop")))
        self.replay_button.setEnabled(bool(selected and
            (Path(selected["run_dir"]) / "snapshots" / "latest.json").is_file()))
        self.save_button.setEnabled(selected is not None)
        self.unsave_button.setEnabled(bool(selected and saved_info(selected["run_dir"]) is not None))
        blocked = any(row["blocks_start"] for row in self._all_rows)
        self.start_button.setEnabled(not blocked or self.allow_parallel.isChecked())

    def _invoke_selected(self, callback):
        row = self.selected()
        if row is not None:
            try:
                callback(Path(row["run_dir"]))
                self.hide()
            except Exception as error:
                self.message.setText(str(error))

    def _attach(self):
        self._invoke_selected(self.attach_callback)

    def _log(self):
        self._invoke_selected(self.log_callback)

    def _replay(self):
        self._invoke_selected(self.replay_callback)

    def _stop(self):
        row = self.selected()
        if row is None:
            return
        try:
            self.registry.request_stop(row["entry_id"])
            self.message.setText("Stop requested. Wait for the active process to exit after saving its checkpoint, then start the prepared learner.")
            self.refresh()
        except Exception as error:
            self.message.setText(str(error))

    def _start(self):
        allow_parallel = self.allow_parallel.isChecked()
        self.allow_parallel.setChecked(False)
        if self.start_callback(allow_parallel=allow_parallel):
            self.hide()
        self.refresh()

    def _retention_label(self, row, *, force=False):
        """Retention needs a small directory walk; refresh it every few seconds, not every poll."""
        key = row["run_dir"]
        cached = self._retention.get(key)
        now = time.monotonic()
        if force or cached is None or now - cached[0] > RETENTION_REFRESH_SECONDS:
            try:
                label = retention_state(row, self.registry.root)
            except Exception:  # noqa: BLE001 - a display label must never break the list
                label = "—"
            cached = self._retention[key] = (now, label)
        return cached[1]

    def _save(self):
        row = self.selected()
        if row is None:
            return
        old = Path(row["run_dir"])
        dialog = SaveRunDialog(old, self)
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        name, note = dialog.values()
        try:
            new = save_run(self.registry, old, name, note)
        except Exception as error:
            self.message.setText(f"Could not save the run: {error}")
            return
        self._retention.clear()
        if new != old and self.renamed_callback is not None:
            try:
                self.renamed_callback(old, new)
            except Exception as error:  # noqa: BLE001
                self.message.setText(f"Saved as {new.name}, but the viewer could not follow the rename: {error}")
        self.message.setText(f"Saved run '{new.name}'. Its full checkpoints will not be pruned.")
        self._paths = []  # the folder path changed: rebuild the rows
        self.refresh(); self.select_run(new)

    def _unsave(self):
        row = self.selected()
        if row is None:
            return
        answer = QtWidgets.QMessageBox.question(self, "Remove saved flag",
            f"Remove the saved flag from '{Path(row['run_dir']).name}'?\n\nIts full learner checkpoints are then "
            f"pruned {FINISHED_RUN_RETENTION_HOURS:g} h after the run's last activity.")
        if answer != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        unflag_saved(row["run_dir"])
        self._retention.clear()
        self.message.setText(f"'{Path(row['run_dir']).name}' is no longer saved.")
        self.refresh()

    def _prune(self):
        try:
            forgotten = self.registry.forget_missing_runs()
            candidates = prunable_runs(self.registry)
        except Exception as error:
            self.message.setText(f"Could not inspect runs: {error}")
            return
        forgotten_text = f" Forgot {forgotten} entr{'y' if forgotten == 1 else 'ies'} of deleted run folders." if forgotten else ""
        if not candidates:
            self.message.setText(f"Nothing to prune: no unsaved run finished more than "
                                 f"{FINISHED_RUN_RETENTION_HOURS:g} h ago still has full checkpoints." + forgotten_text)
            self.refresh()
            return
        total = sum(item["bytes"] for item in candidates)
        names = "\n".join(f"  {Path(item['run_dir']).name}  ({item['bytes'] / 2**30:.2f} GB)"
                          for item in candidates[:15])
        more = f"\n  … and {len(candidates) - 15} more" if len(candidates) > 15 else ""
        answer = QtWidgets.QMessageBox.question(self, "Prune finished runs",
            f"Delete the full learner checkpoints of {len(candidates)} finished, unsaved run(s), "
            f"freeing {total / 2**30:.2f} GB?\n\n{names}{more}\n\nActors, metrics, evaluations and logs are kept; "
            "these runs can no longer be resumed.")
        if answer != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        results = prune_finished_runs(self.registry)
        freed = sum(item["freed"] for item in results)
        errors = [item for item in results if item.get("error")]
        self._retention.clear()
        self.message.setText(f"Pruned {sum(bool(item['files']) for item in results)} run(s), freed {freed / 2**30:.2f} GB."
                             + (f" {len(errors)} run(s) could not be pruned: {errors[0]['error']}" if errors else ""))
        self.refresh()

    def _add_folder(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Add existing research run", str(self.registry.root))
        if path:
            try:
                self.registry.remember_run(path)
                self.refresh(); self.select_run(path)
            except Exception as error:
                self.message.setText(str(error))

    def showEvent(self, event):
        self.refresh(); self.timer.start()
        super().showEvent(event)

    def hideEvent(self, event):
        self.timer.stop()
        super().hideEvent(event)


__all__ = ["RunManagerDialog"]
