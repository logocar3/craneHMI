"""igor_ident main window: every function of the project in one place (``python igor_gui.py``).

Tabs
  Start         what to do in which order, one button per step
  Data          the recording sessions (backend, experiments per split, analyses already made); the
                selected sessions are what the analyses run on
  Identify      swing only (phi, ``analyze.py lab``), cart + swing (x + phi, ``analyze.py joint``), friction
                maps and the synthetic benchmark; every option of the command line as a form field
  Results φ     interactive viewer of the swing identifications (``results_viewer``)
  Results x+φ   interactive viewer of the joint identifications (``joint_viewer``)
  Transfer      a saved model with changed physical constants (length, load mass) simulated on other sessions
                and compared with them (``transfer_viewer``)
  Documents     method documents and the reports of every run: compile, open, edit
  Tools         operator GUI for the rig, rehearsal on the simulator, deployment to the lab PC, tests
  Help          the user manual, README and experiment guide

Scripts run as separate processes (the same commands as in a terminal; the command line is shown), so
the window stays responsive and a long identification can be stopped.
"""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import shutil
import sys

from PySide6 import QtCore, QtGui, QtWidgets

import numpy as np

from .dataset import (ANALYSIS_DIR, FIX_SUFFIX, OUTPUT_DIRS, PARAMETERS, recording_files, recording_parameters,
                      session_parameters, set_session_parameters)
from .hw import IGOR_ROOT
from .joint_viewer import JointViewer, JointWindow
from .data_viewer import ExperimentBrowser
from .filter_tab import FilterTab
from .fix_viewer import FixViewer
from .results_viewer import ResultsViewer, ResultsWindow, default_roots, record_folders
from .script_form import ProcessPanel, ScriptPanel, open_path, script_parser, subcommands
from .settings import RUNS_DIR
from .transfer_viewer import TransferViewer, TransferWindow

MUTED = "#6b6b6b"
ANALYZE = IGOR_ROOT / "analyze.py"
FIELD_ORDER = ("runs", "group", "backend", "filter", "decimate", "horizon", "overlap", "nn", "nn_optimizer", "nn_epochs",
               "nn_batch", "nn_lr", "nn_patience", "quick", "pdf", "K", "membership", "consequent", "ts_stop", "ts_stop_tol",
               "ts_stop_patience", "ts_max_iter", "H",
               "l", "no_l_detect", "l_finetune", "l_span", "l_iter", "inertia", "inertia_span", "inertia_iter",
               "out")
SPLIT_KEYS = ("id", "val", "test", "friction")

IDENTIFY = [   # (sub-command, title, description)
    ("lab", "Swing only (φ)",
     "<b>Swing damping models</b> driven by the <i>measured</i> cart acceleration: the manuscript's model. "
     "Fits constant, parametric, PI-TS (K rules) and neural (H units) damping laws, selects K and H on the "
     "validation records and writes the paper section, the model report and the pendulum document.<br>"
     "<b>Use it for</b> the manuscript's experimental section and the comparison of the damping models.<br>"
     "<b>Needs</b> swing experiments (id/val/test); friction experiments add the friction maps."),
    ("joint", "Cart + swing (x + φ)",
     "<b>Complete crane model</b>: the cart equation (mass, friction per direction with the rail ripple, "
     "pendulum reaction) and the swing equation, solved together and driven by the <i>commanded voltage</i> "
     "through an exact replica of the rig's servo. Compared on position, angle and voltage.<br>"
     "<b>Use it for</b> a simulator of the whole crane (controller design, RL, sim-to-real), the cart friction "
     "law, and to check that the damping law is not an artefact of the measured acceleration.<br>"
     "<b>Needs</b> recordings from the operator GUI, preferably with friction experiments. A full run takes "
     "about 20–30 min: start with <i>quick</i> ticked to check the data."),
    ("friction", "Friction maps",
     "Cart friction per direction and along the rail from the friction experiments, and the suggested "
     "servo feed-forward (apply it in the operator GUI, Analysis tab)."),
    ("synthetic", "Synthetic benchmark",
     "The manuscript benchmark (Tables I–II) on simulated data with a known damping law: checks the "
     "identification code. Needs no recordings; writes to results/synthetic_<time>."),
]


def _rich(text: str) -> QtWidgets.QLabel:
    lab = QtWidgets.QLabel(text)
    lab.setWordWrap(True)
    lab.setTextFormat(QtCore.Qt.RichText)
    lab.setOpenExternalLinks(True)
    return lab


def _python() -> str:
    return sys.executable


# ----------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------
def shared_analyses(bases: list[Path]) -> dict[str, list[str]]:
    """Analyses of several sessions, written to their common parent (``<base>/results/<name>_<time>``):
    session folder name -> ["<name> (<base>/results)", ...]."""
    out: dict[str, list[str]] = {}
    for base in bases:
        for d in OUTPUT_DIRS:
            for res in sorted((base / d).glob("*/*results.json")) if (base / d).is_dir() else []:
                if res.name not in ("results.json", "joint_results.json"):
                    continue
                for name in record_folders(res):
                    out.setdefault(name, []).append(f"{res.parent.name} ({base.name}/{d})")
    return out


def session_info(folder: Path, shared: dict[str, list[str]] | None = None) -> dict | None:
    """Summary of the recordings directly in ``folder`` (None when it has none). ``shared``: analyses
    of several sessions stored elsewhere (``shared_analyses``)."""
    counts = {k: 0 for k in SPLIT_KEYS}
    backends, stamps, n, bad, params, by_hand, set_par = set(), [], 0, 0, [], False, False
    for f in sorted(folder.glob("*.json")):
        if f.name == "session.json" or not f.with_suffix(".npz").is_file():
            continue
        try:
            meta = json.loads(f.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if "spec" not in meta:
            continue
        params.append(recording_parameters(meta))
        by_hand |= "set_by_hand" in (meta.get("cable") or {})
        set_par |= "set_by_hand" in (meta.get("parameters") or {})
        if meta.get("status") not in ("ok", "manual_finish"):
            bad += 1
            continue
        n += 1
        split = meta["spec"].get("split")
        if split in counts:
            counts[split] += 1
        backends.add(str(meta.get("backend", "?")))
        stamps.append(f.stat().st_mtime)
    if n == 0 and bad == 0:
        return None
    analyses = sorted({p.name for d in OUTPUT_DIRS if (folder / d).is_dir() for p in (folder / d).iterdir() if p.is_dir()})
    analyses += (shared or {}).get(folder.name, [])
    return {"folder": folder, "n": n, "bad": bad, "counts": counts, "backends": sorted(backends),
            "cable": cable_text([p["cable_length_m"] for p in params], by_hand),
            "l": cable_text([p["pendulum_length_m"] for p in params], set_par, missing=False),
            "load": load_text(params),
            "date": datetime.fromtimestamp(max(stamps)).strftime("%Y-%m-%d %H:%M") if stamps else "",
            "analyses": analyses}


def cable_text(cables: list, by_hand: bool = False, missing: bool = True) -> str:
    """A length of a session for the table: '0.500', '0.48 … 0.52', '0.500 (set)', '–' (none recorded)."""
    vals = sorted({round(float(c), 4) for c in cables if c is not None})
    if not vals:
        return "–"
    txt = f"{vals[0]:.3f}" if len(vals) == 1 else f"{vals[0]:.3f} … {vals[-1]:.3f}"
    if missing and any(c is None for c in cables):
        txt += " (some missing)"
    return txt + (" (set)" if by_hand else "")


def load_text(params: list[dict]) -> str:
    """Load of a session for the table: mass [kg] and description, e.g. '0.85 (steel cylinder)', '–'."""
    masses = sorted({float(p["load_mass_kg"]) for p in params if p.get("load_mass_kg") is not None})
    names = sorted({str(p["load"]) for p in params if p.get("load")})
    txt = " … ".join(f"{m:g}" for m in (masses[:1] + masses[-1:] if len(masses) > 1 else masses))
    if names:
        txt += (" " if txt else "") + f"({', '.join(names)})"
    return txt or "–"


class SessionParametersDialog(QtWidgets.QDialog):
    """Physical parameters (``dataset.PARAMETERS``) for every recording of the selected sessions (and of their
    ``_fix`` copies): cable length, equivalent pendulum length, load mass and description. Only the ticked
    parameters change; editing a value ticks it."""

    COLUMNS = (("cable_length_m", "cable (m)"), ("pendulum_length_m", "l (m)"), ("load_mass_kg", "load (kg)"),
               ("load", "load"))

    def __init__(self, folders: list[Path], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Set session parameters")
        self.setMinimumWidth(560)
        lay = QtWidgets.QVBoxLayout(self)
        current = {f: session_parameters(f) for f in folders}
        head = "".join(f"<th align=left>&nbsp;&nbsp;{t}</th>" for _, t in self.COLUMNS)
        rows = []
        for f, ps in current.items():
            cells = [cable_text([p["cable_length_m"] for p in ps]), cable_text([p["pendulum_length_m"] for p in ps]),
                     load_text([{**p, "load": None} for p in ps]),
                     ", ".join(sorted({str(p["load"]) for p in ps if p.get("load")})) or "–"]
            rows.append(f"<tr><td>{f.name}</td>" + "".join(f"<td>&nbsp;&nbsp;{c}</td>" for c in cells) + "</tr>")
        lay.addWidget(_rich(
            "Sets physical parameters in the metadata of <b>every recording</b> of the selected session(s); only the "
            "<b>ticked</b> ones change (editing a value ticks it). The recorded signals are not changed. The cable "
            "length the hoist sensor measured is kept with each recording (<code>cable.measured</code>): "
            "<i>measured</i> (the lowest value) goes back to it; for the other parameters the lowest value or an "
            "empty text clears them. The model files keep the load mass of their identification, and the Transfer "
            "tab uses these values (length from the cable or the session parameters, load masses).<br><br>"
            "<table><tr><th align=left>Session</th>" + head + "</tr>" + "".join(rows) + "</table>"))
        form = QtWidgets.QFormLayout()
        self.ticks: dict[str, QtWidgets.QCheckBox] = {}
        self.editors: dict[str, QtWidgets.QWidget] = {}
        cleared = {"cable_length_m": "measured", "pendulum_length_m": "– (not set)", "load_mass_kg": "– (not set)"}
        steps = {"cable_length_m": (4, 0.005, 10.0), "pendulum_length_m": (4, 0.005, 10.0),
                 "load_mass_kg": (3, 0.05, 1000.0)}
        for key, (label, unit, kind) in PARAMETERS.items():
            known = [p[key] for ps in current.values() for p in ps if p.get(key) not in (None, "")]
            if kind is float:
                dec, step, hi = steps.get(key, (4, 0.01, 1000.0))
                w = QtWidgets.QDoubleSpinBox()
                w.setRange(0.0, hi)
                w.setDecimals(dec)
                w.setSingleStep(step)
                w.setSuffix(f" {unit}")
                w.setSpecialValueText(cleared.get(key, "– (not set)"))
                w.setValue(float(np.median([float(v) for v in known])) if known else 0.0)
                w.valueChanged.connect(lambda *_, k=key: self.ticks[k].setChecked(True))
            else:
                w = QtWidgets.QLineEdit()
                w.setText(max(set(map(str, known)), key=list(map(str, known)).count) if known else "")
                w.setPlaceholderText("e.g. steel cylinder; empty: not set")
                w.textEdited.connect(lambda *_, k=key: self.ticks[k].setChecked(True))
            tick = QtWidgets.QCheckBox(label)
            self.ticks[key], self.editors[key] = tick, w
            form.addRow(tick, w)
        self.note = QtWidgets.QLineEdit()
        self.note.setPlaceholderText("optional, e.g. measured with a tape, load weighed")
        form.addRow("Note", self.note)
        lay.addLayout(form)
        fixes = [f.with_name(f.name + FIX_SUFFIX) for f in folders if not f.name.endswith(FIX_SUFFIX)]
        self.fixes = [f for f in fixes if f.is_dir() and f not in folders]
        self.with_fix = QtWidgets.QCheckBox("Also their fixed copies: " + ", ".join(f.name for f in self.fixes))
        self.with_fix.setChecked(True)
        self.with_fix.setVisible(bool(self.fixes))
        lay.addWidget(self.with_fix)
        box = QtWidgets.QDialogButtonBox()
        self.b_set = box.addButton("Set", QtWidgets.QDialogButtonBox.AcceptRole)
        box.addButton(QtWidgets.QDialogButtonBox.Cancel)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        lay.addWidget(box)

    def values(self) -> dict:
        """The ticked parameters (None: clear; cable length: back to the measured value)."""
        out = {}
        for key, tick in self.ticks.items():
            if not tick.isChecked():
                continue
            w = self.editors[key]
            if isinstance(w, QtWidgets.QDoubleSpinBox):
                out[key] = w.value() if w.value() > w.minimum() else None
            else:
                out[key] = w.text().strip() or None
        return out

    def targets(self, folders: list[Path]) -> list[Path]:
        return list(folders) + (self.fixes if self.with_fix.isChecked() else [])


class DataTab(QtWidgets.QWidget):
    selection_changed = QtCore.Signal(list)
    parameters_changed = QtCore.Signal()
    fix_requested = QtCore.Signal(list, bool)       # session folders, replace existing _fix copies

    def __init__(self, settings: QtCore.QSettings, parent=None):
        super().__init__(parent)
        self.qs = settings
        outer = QtWidgets.QVBoxLayout(self)
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        outer.addWidget(split)
        top = QtWidgets.QWidget()
        split.addWidget(top)
        lay = QtWidgets.QVBoxLayout(top)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(_rich("The recording sessions below <code>data/runs</code> and any folders you add. "
                            "<b>Select the sessions to analyse</b> (Ctrl/Shift for several); with none selected "
                            "the analyses use all of <code>data/runs</code>. Double-click opens a folder. "
                            "The experiments of the session you click are listed below: pick one to see its "
                            "signals and the derivatives the identification computes from them."))
        self.table = QtWidgets.QTableWidget()
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSortingEnabled(True)
        self.table.itemSelectionChanged.connect(self._selection)
        self.table.itemDoubleClicked.connect(lambda it: open_path(self._folder_of(it.row())))
        lay.addWidget(self.table, 1)
        row = QtWidgets.QHBoxLayout()
        for text, slot in (("Refresh", self.refresh), ("Add folder…", self._add_folder),
                           ("Remove added folder", self._remove_folder), ("Set session parameters…", self._set_parameters),
                           ("Fix selected sessions…", self._fix_selected),
                           ("Select rig sessions", self._select_rig),
                           ("Select fixed sessions", lambda: self._select_rig(fixed=True)),
                           ("Clear selection", self.table.clearSelection), ("Open data folder", lambda: open_path(RUNS_DIR))):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        self.using = _rich("")
        lay.addWidget(self.using)
        self.browser = ExperimentBrowser()
        split.addWidget(self.browser)
        split.setStretchFactor(0, 2)
        split.setStretchFactor(1, 5)
        self.table.currentCellChanged.connect(lambda row, *_: self.browser.set_session(
            self._folder_of(row) if 0 <= row < self.table.rowCount() and self.table.item(row, 0) else None))
        self.refresh()

    def extra_folders(self) -> list[Path]:
        v = self.qs.value("data/extra", [])
        v = [v] if isinstance(v, str) else (v or [])
        return [Path(p) for p in v if p]

    def candidates(self) -> list[Path]:
        out = []
        for base in [RUNS_DIR] + self.extra_folders():
            if not base.is_dir():
                continue
            out.append(base)
            out += sorted(p for p in base.iterdir() if p.is_dir() and p.name not in OUTPUT_DIRS)
        seen, uniq = set(), []
        for p in out:
            if p.resolve() not in seen:
                seen.add(p.resolve())
                uniq.append(p)
        return uniq

    def refresh(self):
        selected = {str(p) for p in self.selected()}
        bases = [b for b in [RUNS_DIR] + self.extra_folders() if b.is_dir()]
        shared = shared_analyses(bases)
        infos = [i for i in (session_info(p, shared) for p in self.candidates()) if i]
        cols = ["Session", "Backend", "Last recording", "Cable (m)", "l (m)", "Load (kg)", "Swing ID", "Val", "Test", "Friction", "Failed",
                "Analyses", "Folder"]
        self.table.setSortingEnabled(False)
        self.table.blockSignals(True)
        self.table.clear()
        self.table.setColumnCount(len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        self.table.setRowCount(len(infos))
        for i, info in enumerate(infos):
            c = info["counts"]
            vals = [info["folder"].name, ", ".join(info["backends"]), info["date"], info["cable"], info["l"],
                    info["load"], c["id"], c["val"],
                    c["test"],
                    c["friction"], info["bad"], ", ".join(info["analyses"]) or "–", str(info["folder"])]
            for j, v in enumerate(vals):
                it = QtWidgets.QTableWidgetItem()
                it.setData(QtCore.Qt.DisplayRole, v)
                if j == 0:
                    it.setData(QtCore.Qt.UserRole, str(info["folder"]))
                    it.setToolTip(str(info["folder"]))
                self.table.setItem(i, j, it)
        self.table.resizeColumnsToContents()
        self.table.setSortingEnabled(True)
        for i in range(self.table.rowCount()):
            if self.table.item(i, 0).data(QtCore.Qt.UserRole) in selected:
                self._add_row(i)
        self.table.blockSignals(False)
        self._selection()

    def _folder_of(self, row: int) -> Path:
        return Path(self.table.item(row, 0).data(QtCore.Qt.UserRole))

    def selected(self) -> list[Path]:
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        return [self._folder_of(r) for r in rows]

    def runs(self) -> list[str]:
        return [str(p) for p in self.selected()] or [str(RUNS_DIR)]

    def _selection(self):
        runs = self.runs()
        shown = ", ".join(Path(r).name for r in runs)
        self.using.setText(f"<b>Analyses run on:</b> {shown}" + ("" if self.selected() else
                                                                 " (all sessions; select rows to narrow it down)")
                           + ". Several sessions are analysed together (one model) unless <i>group</i> is set to "
                             "<i>per-folder</i> in the analysis form (one analysis per session).")
        self.selection_changed.emit(runs)

    def _select_rig(self, fixed: bool = False):
        """Select the rig sessions: the original recordings, or their cleaned copies (``<session>_fix``)."""
        self.table.blockSignals(True)
        self.table.clearSelection()
        for i in range(self.table.rowCount()):
            folder = self._folder_of(i)
            if (self.table.item(i, 1).text() == "pokeys" and folder not in (RUNS_DIR, *self.extra_folders())
                    and folder.name.endswith(FIX_SUFFIX) == fixed):
                self._add_row(i)
        self.table.blockSignals(False)
        self._selection()

    def _add_row(self, row: int):
        idx = self.table.model().index(row, 0)
        self.table.selectionModel().select(idx, QtCore.QItemSelectionModel.Select | QtCore.QItemSelectionModel.Rows)

    def _add_folder(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder with recording sessions", str(RUNS_DIR))
        if path:
            extra = [str(p) for p in self.extra_folders()]
            if path not in extra:
                self.qs.setValue("data/extra", extra + [path])
            self.refresh()

    def _set_parameters(self):
        """Physical parameters of every recording of the selected sessions (``dataset.set_session_parameters``)."""
        folders = [f for f in self.selected() if recording_files(f)]
        if not folders:
            QtWidgets.QMessageBox.information(self, "Set session parameters", "Select the session(s) whose "
                                              "parameters to set (rows with recordings).")
            return
        dlg = SessionParametersDialog(folders, self)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return
        values = dlg.values()
        if not values:
            self.using.setText(self.using.text() + "<br>No parameter ticked: nothing changed.")
            return
        written = set()
        for f in dlg.targets(folders):
            written.update(set_session_parameters(f, values, dlg.note.text().strip()))

        def txt(k, v):
            label, unit, _ = PARAMETERS[k]
            if v is None:
                return f"{label.lower()} {'back to measured' if k == 'cable_length_m' else 'cleared'}"
            return f"{label.lower()} {v:g} {unit}" if isinstance(v, float) else f"{label.lower()} '{v}'"
        self.refresh()
        self.using.setText(self.using.text() + f"<br><b>Set {', '.join(txt(k, v) for k, v in values.items())}</b> in "
                           f"{len(written)} recording(s) of " + ", ".join(f.name for f in dlg.targets(folders)) + ".")
        self.parameters_changed.emit()

    def _fix_selected(self):
        """Cleaned copies ``<session>_fix`` of the selected sessions (``fix_dataset.py``, run in the Tools tab)."""
        sel = [f for f in self.selected() if recording_files(f)]
        fixed = [f for f in sel if f.name.endswith(FIX_SUFFIX)]
        todo = [f for f in sel if not f.name.endswith(FIX_SUFFIX)]
        if not todo:
            QtWidgets.QMessageBox.information(
                self, "Fix sessions", "Select the recording session(s) to fix (rows with recordings)."
                + (f"\n\n{', '.join(f.name for f in fixed)} already are fixed copies." if fixed else ""))
            return
        exist = [f for f in todo if f.with_name(f.name + FIX_SUFFIX).is_dir()]
        text = ("Write a cleaned copy <session>_fix of:\n  " + "\n  ".join(f.name for f in todo)
                + "\n\nAngle zero per experiment, start of hand-released experiments at the first zero crossing. The "
                  "originals are not changed; the cable length set here is copied.")
        if fixed:
            text += f"\n\nSkipped (already fixed copies): {', '.join(f.name for f in fixed)}"
        if exist:
            text += ("\n\nThese already have a fixed copy, which will be REPLACED (its analyses in results/ are "
                     "kept):\n  " + "\n  ".join(f.name + FIX_SUFFIX for f in exist))
        if QtWidgets.QMessageBox.question(self, "Fix sessions", text) != QtWidgets.QMessageBox.Yes:
            return
        self.fix_requested.emit([str(f) for f in todo], bool(exist))

    def select_folders(self, folders: list[Path]):
        """Select exactly these sessions (rows) in the table."""
        want = {str(Path(f)) for f in folders}
        self.table.blockSignals(True)
        self.table.clearSelection()
        for i in range(self.table.rowCount()):
            if self.table.item(i, 0).data(QtCore.Qt.UserRole) in want:
                self._add_row(i)
        self.table.blockSignals(False)
        self._selection()

    def _remove_folder(self):
        sel = {str(p) for p in self.selected()}
        extra = [str(p) for p in self.extra_folders()]
        keep = [p for p in extra if p not in sel]
        if len(keep) == len(extra):
            QtWidgets.QMessageBox.information(self, "Remove folder", "Select an added folder (not data/runs) first.")
            return
        self.qs.setValue("data/extra", keep)
        self.refresh()


# ----------------------------------------------------------------------------------------------
# Identify
# ----------------------------------------------------------------------------------------------
class IdentifyTab(QtWidgets.QWidget):
    result_ready = QtCore.Signal(str, str)        # sub-command, output folder

    def __init__(self, parent=None):
        super().__init__(parent)
        parser = script_parser(ANALYZE)
        subs = subcommands(parser)
        lay = QtWidgets.QHBoxLayout(self)
        self.list = QtWidgets.QListWidget()
        self.list.setMaximumWidth(260)
        self.stack = QtWidgets.QStackedWidget()
        self.panels: dict[str, ScriptPanel] = {}
        for cmd, title, desc in IDENTIFY:
            it = QtWidgets.QListWidgetItem(f"{title}\n  analyze.py {cmd}")
            it.setData(QtCore.Qt.UserRole, cmd)
            self.list.addItem(it)
            panel = ScriptPanel(ANALYZE, subs[cmd], prefix=[cmd], intro=desc, order=FIELD_ORDER, cwd=IGOR_ROOT)
            if cmd in ("lab", "joint", "synthetic"):
                b = QtWidgets.QPushButton("Show results")
                b.clicked.connect(lambda _=False, c=cmd, p=panel: self._show(c, p))
                panel.extra_row.addWidget(b)
                b = QtWidgets.QPushButton("Open report PDF")
                b.clicked.connect(lambda _=False, c=cmd, p=panel: self._open_pdf(c, p))
                panel.extra_row.addWidget(b)
            panel.finished.connect(lambda code, c=cmd, p=panel: self._finished(c, p, code))
            self.panels[cmd] = panel
            self.stack.addWidget(panel)
        self.list.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.list.setCurrentRow(0)
        left = QtWidgets.QVBoxLayout()
        left.addWidget(self.list, 1)
        left.addWidget(_rich(f"<span style='color:{MUTED}'>Which one? φ only for the paper, x + φ for a complete "
                             "simulator and the cross-check; both if you can. See Help → user manual.</span>"))
        lay.addLayout(left)
        lay.addWidget(self.stack, 1)

    def show_command(self, cmd: str):
        for i in range(self.list.count()):
            if self.list.item(i).data(QtCore.Qt.UserRole) == cmd:
                self.list.setCurrentRow(i)

    def set_runs(self, runs: list[str]):
        for p in self.panels.values():
            p.form.set("runs", runs)

    def set_filter(self, spec: str) -> list[str]:
        """Put the filter text (Filter tab) into the 'filter' field of every form that has one."""
        done = []
        for cmd, p in self.panels.items():
            if p.form.set("filter", spec):
                done.append(cmd)
        return done

    def _finished(self, cmd: str, panel: ScriptPanel, code: int):
        if code == 0 and panel.proc.output is not None:
            self.result_ready.emit(cmd, str(panel.proc.output))

    def _show(self, cmd: str, panel: ScriptPanel):
        self.result_ready.emit(cmd, str(panel.proc.output) if panel.proc.output else "")

    def _open_pdf(self, cmd: str, panel: ScriptPanel):
        out = panel.proc.output
        if out is None:
            panel.proc.log.appendPlainText("Run the analysis first (or open the PDF from the Documents tab).")
            return
        name = {"lab": "pendulum_identification.pdf", "synthetic": "model_report.pdf",
                "joint": "system_identification.pdf"}[cmd]
        pdf = out / "report" / name
        if not open_path(pdf):
            panel.proc.log.appendPlainText(f"{pdf} does not exist: tick 'pdf' and run again, or compile it in the "
                                           "Documents tab.")


# ----------------------------------------------------------------------------------------------
# Documents
# ----------------------------------------------------------------------------------------------
REPORT_DOCS = ("pendulum_identification.tex", "system_identification.tex", "model_report.tex")


class DocumentsTab(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(_rich(
            "The method documents in <code>docs/</code> are yours to edit; their numbers come from the run's "
            "<code>report/</code> folder (<code>\\resultsdir</code> at the top). Every run copies its document into "
            "its <code>report/</code> folder, where it reads that run. <b>Compile</b> runs latexmk in the "
            "document's folder." + ("" if shutil.which("latexmk") else
                                    " <span style='color:#b00'>latexmk was not found on the PATH.</span>")))
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderLabels(["Document", "PDF", "Folder"])
        self.tree.itemDoubleClicked.connect(lambda it, _c: self._open_pdf(it))
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        split.addWidget(self.tree)
        self.proc = ProcessPanel(IGOR_ROOT)
        split.addWidget(self.proc)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        row = QtWidgets.QHBoxLayout()
        for text, slot in (("Compile", self._compile), ("Open PDF", lambda: self._open_pdf(self.tree.currentItem())),
                           ("Edit .tex", lambda: self._open(self.tree.currentItem(), "tex")),
                           ("Open folder", lambda: self._open(self.tree.currentItem(), "folder")),
                           ("Refresh", self.refresh)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        lay.addWidget(split, 1)
        self.proc.finished.connect(lambda _c: self.refresh())
        self.refresh()

    @staticmethod
    def _pdf_text(tex: Path) -> str:
        pdf = tex.with_suffix(".pdf")
        if not pdf.is_file():
            return "not compiled"
        stamp = datetime.fromtimestamp(pdf.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        return stamp + (" (older than .tex)" if pdf.stat().st_mtime < tex.stat().st_mtime else "")

    def _item(self, parent, tex: Path, label: str | None = None):
        it = QtWidgets.QTreeWidgetItem(parent, [label or tex.name, self._pdf_text(tex), str(tex.parent)])
        it.setData(0, QtCore.Qt.UserRole, str(tex))
        it.setToolTip(0, str(tex))
        return it

    def refresh(self):
        self.tree.clear()
        top = QtWidgets.QTreeWidgetItem(self.tree, ["Method documents (docs/, edit these)"])
        for name, label in (("pendulum_identification.tex", "Pendulum (swing only, φ)"),
                            ("system_identification.tex", "Complete system (cart + swing, x + φ)")):
            p = IGOR_ROOT / "docs" / name
            if p.is_file():
                it = self._item(top, p, f"{label}: {name}")
                it.setToolTip(0, f"reads data/runs/{ANALYSIS_DIR}/" + ("lab" if "pendulum" in name else "joint") +
                              "/report (a run over all of data/runs)")
        runs = QtWidgets.QTreeWidgetItem(self.tree, ["Reports of the runs"])
        reports = set()
        for root in (RUNS_DIR, IGOR_ROOT / "results"):
            if root.is_dir():
                for name in REPORT_DOCS:
                    reports |= set(root.rglob(f"report/{name}"))
                reports |= set(root.rglob("paper/experimental_section.tex"))
        by_run: dict[Path, list[Path]] = {}
        for tex in reports:
            by_run.setdefault(tex.parent.parent, []).append(tex)
        for run in sorted(by_run, key=lambda p: max(t.stat().st_mtime for t in by_run[p]), reverse=True):
            try:
                label = str(run.relative_to(IGOR_ROOT))
            except ValueError:
                label = str(run)
            node = QtWidgets.QTreeWidgetItem(runs, [label])
            for tex in sorted(by_run[run]):
                self._item(node, tex, f"{tex.parent.name}/{tex.name}")
        self.tree.expandAll()
        for c in range(3):
            self.tree.resizeColumnToContents(c)

    def _tex(self, it) -> Path | None:
        if it is None or not it.data(0, QtCore.Qt.UserRole):
            return None
        return Path(it.data(0, QtCore.Qt.UserRole))

    def _open_pdf(self, it):
        tex = self._tex(it)
        if tex and not open_path(tex.with_suffix(".pdf")):
            self.proc.log.appendPlainText(f"{tex.with_suffix('.pdf').name} not compiled yet: press Compile.")

    def _open(self, it, what: str):
        tex = self._tex(it)
        if tex:
            open_path(tex if what == "tex" else tex.parent)

    def _compile(self):
        tex = self._tex(self.tree.currentItem())
        if tex is None:
            self.proc.log.appendPlainText("Select a document first.")
            return
        exe = shutil.which("latexmk")
        if not exe:
            self.proc.log.appendPlainText("latexmk was not found on the PATH (install MiKTeX or TeX Live).")
            return
        self.proc.cwd = tex.parent
        self.proc.start(["-pdf", "-interaction=nonstopmode", "-halt-on-error", tex.name], program=exe,
                        label=tex.name)


# ----------------------------------------------------------------------------------------------
# Tools
# ----------------------------------------------------------------------------------------------
class ToolsTab(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QHBoxLayout(self)
        self.list = QtWidgets.QListWidget()
        self.list.setMaximumWidth(260)
        self.stack = QtWidgets.QStackedWidget()
        self._add("Operator GUI (rig)", self._operator_page())
        self.rehearse = ScriptPanel(IGOR_ROOT / "rehearse.py", script_parser(IGOR_ROOT / "rehearse.py"),
                                    intro="Runs the experiment protocol on the <b>simulated rig</b>, faster than real "
                                          "time, with an emulated operator. The recordings go to "
                                          "<code>data/runs/&lt;stamp&gt;_sim_rehearsal</code> and can be analysed "
                                          "like rig data (outputs named <code>lab_sim</code>).", cwd=IGOR_ROOT)
        self._add("Rehearsal on the simulator", self.rehearse)
        self.fix = ScriptPanel(IGOR_ROOT / "fix_dataset.py", script_parser(IGOR_ROOT / "fix_dataset.py"),
                               intro="Writes a cleaned copy <code>&lt;session&gt;_fix</code> of every rig session: the "
                                     "angle of every experiment shifted so that its starting angle (pendulum hanging "
                                     "still) reads 0 - the software encoder misses pulses - and, for experiments "
                                     "released by hand, the start moved to the first zero crossing (hand influence "
                                     "removed). The originals are not changed; <code>results/fix/</code> in each copy "
                                     "lists every correction. Then select the fixed sessions in the Data tab.",
                               cwd=IGOR_ROOT)
        self._add("Fix recordings (zero, hand)", self.fix)
        self.deploy = ScriptPanel(IGOR_ROOT / "deploy_gui.py", script_parser(IGOR_ROOT / "deploy_gui.py"),
                                  intro="Copies the code and the CHAT_SAC parts it needs into one self-contained "
                                        "folder for the lab PC. Only new or changed files are written; "
                                        "<code>data/</code>, <code>results/</code> and the machine fields of "
                                        "<code>settings/rig_settings.json</code> at the destination are kept. Tick "
                                        "<i>dry-run</i> to only list the changes.", cwd=IGOR_ROOT)
        self._add("Deploy to the lab PC", self.deploy)
        self._add("Tests", self._tests_page())
        self._add("Separate windows", self._windows_page())
        self.list.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.list.setCurrentRow(0)
        lay.addWidget(self.list)
        lay.addWidget(self.stack, 1)

    def _add(self, title: str, page: QtWidgets.QWidget):
        self.list.addItem(title)
        self.stack.addWidget(page)

    def show_page(self, page: QtWidgets.QWidget):
        self.list.setCurrentRow(self.stack.indexOf(page))

    @staticmethod
    def start_detached(script: str, *args: str) -> bool:
        ok = QtCore.QProcess.startDetached(_python(), [str(IGOR_ROOT / script), *args], str(IGOR_ROOT))
        return ok[0] if isinstance(ok, tuple) else bool(ok)

    def _operator_page(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.addWidget(_rich(
            "<h3>Operator GUI</h3>The window for the experiments: connect to the rig (PoKeys) or the simulator, "
            "rail calibration and pendulum zero, the guided campaign, the live signals, the servo settings and the "
            "friction feed-forward. It runs the rig in its own real-time process and has the <b>STOP</b> button "
            "(Esc, Space). It opens as a separate window so that nothing here can slow the rig down."))
        b = QtWidgets.QPushButton("Start the operator GUI")
        b.setMinimumHeight(48)
        b.clicked.connect(lambda: self.start_detached("crane_gui.py"))
        v.addWidget(b)
        v.addWidget(_rich(f"<span style='color:{MUTED}'>Settings: <code>settings/rig_settings.json</code>, edited in "
                          "the operator GUI's Settings tab. Experiment design: Help → experiments.</span>"))
        v.addStretch(1)
        return w

    def _tests_page(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.addWidget(_rich("<h3>Tests</h3>The test suite (<code>pytest tests -q</code>): models, identification, rig "
                          "simulation, viewers and documents. It takes a few minutes. <i>Filter</i> runs only the "
                          "tests whose names contain the words (pytest <code>-k</code>)."))
        row = QtWidgets.QHBoxLayout()
        self.k = QtWidgets.QLineEdit()
        self.k.setPlaceholderText("filter, e.g. joint or viewer (empty: all tests)")
        b = QtWidgets.QPushButton("Run tests")
        row.addWidget(QtWidgets.QLabel("Filter"))
        row.addWidget(self.k, 1)
        row.addWidget(b)
        v.addLayout(row)
        self.tests = ProcessPanel(IGOR_ROOT)
        v.addWidget(self.tests, 1)

        def run():
            args = ["-m", "pytest", "tests", "-q"] + (["-k", self.k.text().strip()] if self.k.text().strip() else [])
            self.tests.start(args, label="tests")
        b.clicked.connect(run)
        return w

    def _windows_page(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.addWidget(_rich("<h3>Separate windows</h3>The results viewers of this window as stand-alone windows, e.g. to "
                          "compare two result folders side by side."))
        for text, slot in (("Swing results viewer (φ)", self._results_window),
                           ("Cart + swing results viewer (x + φ)", self._joint_window),
                           ("Model transfer (other data, changed constants)", self._transfer_window),
                           ("Swing results viewer as its own program (results_gui.py)",
                            lambda: self.start_detached("results_gui.py"))):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(slot)
            v.addWidget(b)
        v.addStretch(1)
        self._windows: list[QtWidgets.QMainWindow] = []
        return w

    def _results_window(self):
        win = ResultsWindow(default_roots())
        win.show()
        self._windows.append(win)

    def _joint_window(self):
        win = JointWindow(default_roots())
        win.show()
        self._windows.append(win)

    def _transfer_window(self):
        win = TransferWindow(default_roots())
        win.show()
        self._windows.append(win)


# ----------------------------------------------------------------------------------------------
# Help
# ----------------------------------------------------------------------------------------------
HELP_DOCS = (("User manual: which analysis, options, outputs", "docs/USER_MANUAL.md"),
             ("README: overview and layout", "README.md"),
             ("Experiments: what to record and why", "docs/EXPERIMENTS.md"),
             ("Review notes (text)", "docs/GANTRY_CRANE_text.md"))


class HelpTab(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QHBoxLayout(self)
        left = QtWidgets.QVBoxLayout()
        self.list = QtWidgets.QListWidget()
        self.list.setMaximumWidth(300)
        for title, rel in HELP_DOCS:
            if (IGOR_ROOT / rel).is_file():
                it = QtWidgets.QListWidgetItem(title)
                it.setData(QtCore.Qt.UserRole, rel)
                self.list.addItem(it)
        left.addWidget(self.list, 1)
        b = QtWidgets.QPushButton("Open the manuscript (PDF)")
        b.clicked.connect(lambda: open_path(IGOR_ROOT / "docs" / "PI_TS_unknown_damping_manuscript.pdf"))
        left.addWidget(b)
        b = QtWidgets.QPushButton("Open in editor")
        b.clicked.connect(self._edit)
        left.addWidget(b)
        lay.addLayout(left)
        self.view = QtWidgets.QTextBrowser()
        self.view.setOpenExternalLinks(True)
        lay.addWidget(self.view, 1)
        self.list.currentRowChanged.connect(self._show)
        self.list.setCurrentRow(0)

    def _path(self) -> Path | None:
        it = self.list.currentItem()
        return IGOR_ROOT / it.data(QtCore.Qt.UserRole) if it else None

    def _show(self, *_):
        p = self._path()
        if p and p.is_file():
            self.view.setSearchPaths([str(p.parent)])
            self.view.setMarkdown(p.read_text(encoding="utf-8"))

    def _edit(self):
        p = self._path()
        if p:
            open_path(p)

    def show_doc(self, rel: str):
        for i in range(self.list.count()):
            if self.list.item(i).data(QtCore.Qt.UserRole) == rel:
                self.list.setCurrentRow(i)


# ----------------------------------------------------------------------------------------------
# Main window
# ----------------------------------------------------------------------------------------------
class HubWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("igor_ident: crane experiments, identification and results")
        self.qs = QtCore.QSettings("igor_ident", "igor_gui")
        self.tabs = QtWidgets.QTabWidget()
        self.setCentralWidget(self.tabs)
        self.data = DataTab(self.qs)
        self.identify = IdentifyTab()
        self.results = ResultsViewer(default_roots())
        self.joint = JointViewer(default_roots())
        self.fixes = FixViewer(default_roots())
        self.transfer = TransferViewer(default_roots(), sessions=lambda: self.data.candidates(),
                                       data_selection=lambda: self.data.selected())
        self.filter = FilterTab(lambda: self.data.candidates())
        self.filter.saved.connect(lambda _cfg: self.data.browser.set_filter(None))
        self.filter.use_in_identify.connect(self._filter_to_identify)
        self.docs = DocumentsTab()
        self.tools = ToolsTab()
        self.help = HelpTab()
        self.tabs.addTab(self._start_page(), "Start")
        for w, name in ((self.data, "Data"), (self.fixes, "Fix"), (self.filter, "Filter"), (self.identify, "Identify"),
                        (self.results, "Results φ"), (self.joint, "Results x + φ"), (self.transfer, "Transfer"),
                        (self.docs, "Documents"), (self.tools, "Tools"),
                        (self.help, "Help")):
            self.tabs.addTab(w, name)
        self.data.selection_changed.connect(self.identify.set_runs)
        self.data.parameters_changed.connect(self.transfer.refresh_sessions)
        self.data.fix_requested.connect(self._fix_sessions)
        self._fixing: list[Path] = []
        self.identify.set_runs(self.data.runs())
        self.identify.result_ready.connect(self._result_ready)
        self.tools.rehearse.finished.connect(lambda _c: self.data.refresh())
        self.tools.fix.finished.connect(self._fix_finished)
        self.statusBar().showMessage(f"igor_ident in {IGOR_ROOT} · Python {sys.version.split()[0]}")
        geo = self.qs.value("window/geometry")
        if geo is not None:
            self.restoreGeometry(geo)
        else:
            self.resize(1500, 950)

    def _start_page(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.addWidget(_rich("<h2>Laboratory validation of the PI-TS unknown-damping crane model</h2>"
                          "Record experiments on the PS600 rig, identify the swing damping (φ) or the complete crane "
                          "(x + φ), inspect the models and build the documents. The steps, in order:"))
        grid = QtWidgets.QGridLayout()
        steps = [
            ("1  Record experiments", "Operator GUI: rail calibration, pendulum zero, the guided campaign "
             "(rig or simulator).", lambda: self.tools.start_detached("crane_gui.py")),
            ("2  Look at the data", "Sessions, experiments per split, analyses made; choose what to analyse.",
             lambda: self.tabs.setCurrentWidget(self.data)),
            ("3a  Identify the swing (φ)", "Damping models driven by the measured cart acceleration: the "
             "manuscript's model and paper section.", lambda: self._go_identify("lab")),
            ("3b  Identify cart + swing (x + φ)", "Both equations from the commanded voltage: a complete simulator "
             "and the cross-check of the damping.", lambda: self._go_identify("joint")),
            ("4  View the results", "Interactive model comparison: predictions, laws, errors per record.",
             lambda: self.tabs.setCurrentWidget(self.results)),
            ("5  Test on other data", "A saved model with changed physical constants (cable length, load mass) "
             "simulated on other sessions and compared with them.", lambda: self.tabs.setCurrentWidget(self.transfer)),
            ("6  Documents", "Method documents and the reports of every run: compile, open, edit.",
             lambda: self.tabs.setCurrentWidget(self.docs)),
            ("Which identification?", "φ only or x + φ, what each needs, its options: the user manual.",
             self._go_manual),
            ("Tools", "Fix recordings (angle zero, hand influence), rehearsal on the simulator, deployment to the "
             "lab PC, tests.",
             lambda: self.tabs.setCurrentWidget(self.tools)),
        ]
        for i, (title, text, slot) in enumerate(steps):
            b = QtWidgets.QPushButton(title)
            b.setMinimumHeight(44)
            f = b.font()
            f.setPointSize(f.pointSize() + 2)
            b.setFont(f)
            b.clicked.connect(slot)
            grid.addWidget(b, i, 0)
            grid.addWidget(_rich(text), i, 1)
        grid.setColumnStretch(1, 1)
        v.addLayout(grid)
        v.addStretch(1)
        return w

    def _filter_to_identify(self, spec: str):
        done = self.identify.set_filter(spec)
        self.tabs.setCurrentWidget(self.identify)
        self.statusBar().showMessage(f"filter set in the {', '.join(done)} form(s): {spec}", 15000)

    def _go_identify(self, cmd: str):
        self.identify.show_command(cmd)
        self.tabs.setCurrentWidget(self.identify)

    def _go_manual(self):
        self.help.show_doc("docs/USER_MANUAL.md")
        self.tabs.setCurrentWidget(self.help)

    def _result_ready(self, cmd: str, folder: str):
        out = Path(folder) if folder else None
        if cmd == "joint":
            if out is not None:
                self.joint.add_root(out.parent)
            self.joint.rescan(select=out, newest=out is None)
            self.tabs.setCurrentWidget(self.joint)
        elif cmd in ("lab", "synthetic"):
            if out is not None:
                self.results.add_root(out.parent)
            self.results.rescan(select=out, newest=out is None)
            self.tabs.setCurrentWidget(self.results)
        if out is not None and cmd in ("lab", "synthetic", "joint"):
            self.transfer.add_root(out.parent)
        self.transfer.rescan()
        self.transfer.refresh_sessions()
        self.data.refresh()
        self.docs.refresh()

    def _fix_sessions(self, folders: list, overwrite: bool):
        """Run fix_dataset.py on the sessions chosen in the Data tab (Tools tab, Fix recordings: its log)."""
        panel = self.tools.fix
        if panel.proc.running():
            QtWidgets.QMessageBox.information(self, "Fix sessions", "A fix is running already (Tools tab).")
            return
        for key, val in (("runs", folders), ("backend", "all"), ("overwrite", overwrite)):
            panel.form.set(key, val)
        self.tools.show_page(panel)
        self.tabs.setCurrentWidget(self.tools)
        self._fixing = [Path(f) for f in folders]
        if not panel.run():
            self._fixing = []

    def _fix_finished(self, code: int):
        self.data.refresh()
        self.fixes.rescan(newest=True)
        done = [f.with_name(f.name + FIX_SUFFIX) for f in self._fixing]
        self._fixing = []
        if code == 0:
            if done:
                self.data.select_folders([f for f in done if f.is_dir()])
                self.transfer.refresh_sessions()
                self.statusBar().showMessage("Fixed copies selected in the Data tab: "
                                             + ", ".join(f.name for f in done), 15000)
            self.tabs.setCurrentWidget(self.fixes)

    def running(self) -> list[ProcessPanel]:
        panels = [p.proc for p in self.identify.panels.values()] + [self.tools.rehearse.proc, self.tools.deploy.proc,
                                                                    self.tools.fix.proc, self.tools.tests, self.docs.proc]
        return [p for p in panels if p.running()]

    def closeEvent(self, ev):
        busy = self.running()
        if busy and not getattr(self, "_force_close", False):
            ans = QtWidgets.QMessageBox.question(self, "Close", f"{len(busy)} task(s) still running. Stop them and "
                                                 "close?")
            if ans != QtWidgets.QMessageBox.Yes:
                ev.ignore()
                return
        if self.transfer.busy() and not busy and not getattr(self, "_force_close", False):
            if QtWidgets.QMessageBox.question(self, "Close", "A transfer simulation is running. Close anyway?")                     != QtWidgets.QMessageBox.Yes:
                ev.ignore()
                return
        for p in busy:
            p.stop()
        if self.transfer.busy():
            self.transfer.worker.wait(10000)
        self.qs.setValue("window/geometry", self.saveGeometry())
        ev.accept()


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="igor_ident: experiments, identification, results and documents")
    ap.add_argument("--tab", help="open this tab, e.g. Identify")
    ap.add_argument("--smoke", type=float, help="close after N seconds (tests)")
    args = ap.parse_args(argv)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    win = HubWindow()
    if args.tab:
        for i in range(win.tabs.count()):
            if win.tabs.tabText(i).lower().startswith(args.tab.lower()):
                win.tabs.setCurrentIndex(i)
    win.show()
    if args.smoke:
        win._force_close = True
        QtCore.QTimer.singleShot(int(args.smoke * 1000), win.close)
    return app.exec()


__all__ = ["DataTab", "DocumentsTab", "HelpTab", "HubWindow", "IdentifyTab", "ToolsTab", "main", "session_info"]
