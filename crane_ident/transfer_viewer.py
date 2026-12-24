"""Transfer tab: a saved model with changed physical constants, simulated on other recordings and compared.

Left, top to bottom:

1. *Model*      a run folder (or a model file) and its models; tick the ones to test. The models of every analysis
                are saved in ``<run>/models/<name>.json`` (``model_store``); older runs are read from their results.
2. *Data*       the recording sessions to simulate on (tick them, or take the Data tab's selection).
3. *Constants*  the pendulum length of the target records (as identified, one value, from the cable length, from
                the session's free decays, from the session parameters set in the Data tab), the load masses (given,
                or from the session parameters), how the damping law follows them (unchanged, torque
                at the pivot, force at the load, factor) and, for x + φ models, the cart friction.
4. *Simulate*   every ticked model on every record of the sessions, adjusted and (dotted) as identified;
                *Save comparison* writes it to ``<data folder>/results/transfer_<time>/``.

Right, as the Results tab: *Predictions* (measured vs. simulated signals of one record), *Per record* (error of
every record, against the record or the length used), *Summary* (mean errors per split and session, the constants
used) and *Damping laws* (as identified and as adjusted).
"""
from __future__ import annotations

from pathlib import Path
import traceback
from typing import Callable, Sequence

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from .model_store import MODELS_DIR, SavedModel, load_model, models_in, run_folders
from .plot_popout import enable as _enable_plot_popout
from .results_viewer import (BASE_MODELS, MEASURED, MUTED, ORANGE, RED, VIOLET, YELLOW, _plot, _ramp, _swatch,
                             default_roots)
from .transfer import (DAMPING_MODES, FRICTION_MODES, L_MODES, METRICS, Adjustment, ModelRun, Target, load_target,
                       run_models, save_comparison, session_summary, summary, target_key)

_enable_plot_popout()

DEG = 180.0 / np.pi
SPLIT_TXT = {"id": "ID", "val": "Val", "test": "Test", "friction": "Friction"}
PANELS = (   # key, label, unit, title
    ("theta", "θ", "deg", "Swing angle: measured and simulated (solid: adjusted, dotted: as identified)"),
    ("resid", "Δθ", "deg", "Angle residual: measured − simulated"),
    ("omega", "ω", "rad/s", "Angular speed: measured (filtered) and simulated"),
    ("s", "s", "m", "Cart position (x + φ models: simulated in closed loop)"),
    ("sresid", "Δs", "mm", "Position residual: measured − simulated (x + φ models)"),
    ("a", "a = s''", "m/s²", "Cart acceleration: measured (the input of φ models) and commanded"),
    ("u", "u", "V", "Motor voltage: recorded and simulated (x + φ models)"))
DEFAULT_PANELS = {"swing": ("theta", "resid", "s", "a"), "joint": ("theta", "resid", "s", "u")}
NOT_FOR = {"swing": ("sresid",), "joint": ("a",)}
R_RAMP = ["#f6a6a7", "#f07576", "#ec4647", "#b52e2f", "#7a1d1e"]


def _rich(text: str) -> QtWidgets.QLabel:
    lab = QtWidgets.QLabel(text)
    lab.setWordWrap(True)
    lab.setTextFormat(QtCore.Qt.RichText)
    return lab


def _combo(chars: int = 14) -> QtWidgets.QComboBox:
    """A combo box that does not widen to its longest item (the left column stays narrow)."""
    c = QtWidgets.QComboBox()
    c.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
    c.setMinimumContentsLength(chars)
    return c


def model_styles(models: Sequence[SavedModel]) -> dict[str, tuple[str, object]]:
    """Colour and line style per model (as the results viewers: fixed per model, PI-TS a blue ramp over K)."""
    out: dict[str, tuple[str, object]] = {}
    if not models:
        return out
    if models[0].family == "swing":
        from .identify import split_lfit
        bases = {m.name: split_lfit(m.name) for m in models}
        Ks = sorted({int(b.split("K")[-1]) for b, _ in bases.values() if b.startswith("tsnf_")})
        kc = dict(zip(Ks, _ramp(len(Ks))))
        for m in models:
            b, lfit = bases[m.name]
            if b in BASE_MODELS:
                st = (BASE_MODELS[b][1], BASE_MODELS[b][2])
            elif b.startswith("nn_H"):
                st = (RED, QtCore.Qt.DashDotLine)
            elif b.startswith("tsnf_"):
                st = (kc[int(b.split("K")[-1])],
                      QtCore.Qt.SolidLine if b.startswith("tsnf_learned") else QtCore.Qt.DashLine)
            else:
                st = (MUTED, QtCore.Qt.SolidLine)
            out[m.name] = (st[0], QtCore.Qt.DotLine) if lfit else st
        return out
    ts = sorted((m for m in models if m.name.startswith("ts_")), key=lambda m: int(m.name.split("K")[-1]))
    nn = sorted((m for m in models if m.name.startswith("nn_")), key=lambda m: int(m.name.split("H")[-1]))
    out.update({m.name: (c, QtCore.Qt.SolidLine) for m, c in zip(ts, _ramp(len(ts)))})
    idx = np.linspace(0, len(R_RAMP) - 1, len(nn)).round().astype(int) if len(nn) > 1 else [2]
    out.update({m.name: (R_RAMP[i], QtCore.Qt.DashDotDotLine) for m, i in zip(nn, idx)})
    for m in models:
        out.setdefault(m.name, ({"const": YELLOW, "parametric": VIOLET}.get(m.name, MUTED), QtCore.Qt.DashLine))
    return out


class _Worker(QtCore.QThread):
    """Runs ``fn(log)`` off the GUI thread; ``done`` carries its result."""

    message = QtCore.Signal(str)
    done = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self.fn = fn

    def run(self):
        try:
            self.done.emit(self.fn(self.message.emit))
        except Exception as error:      # noqa: BLE001 - shown to the user
            self.failed.emit(f"{type(error).__name__}: {error}\n{traceback.format_exc()}")


class TransferViewer(QtWidgets.QWidget):
    """Choose a model, the target sessions and the physical constants; simulate and compare."""

    def __init__(self, roots: Path | Sequence[Path] | None = None,
                 sessions: Callable[[], list[Path]] | None = None,
                 data_selection: Callable[[], list[Path]] | None = None, parent=None):
        super().__init__(parent)
        pg.setConfigOptions(antialias=True, background="w", foreground="#404040")
        self.roots = [Path(r) for r in ([roots] if isinstance(roots, (str, Path)) else (roots or default_roots()))]
        self._sessions_fn = sessions or self._default_sessions
        self._data_selection = data_selection
        self.models: list[SavedModel] = []
        self.styles: dict[str, tuple[str, object]] = {}
        self.target: Target | None = None
        self.runs: list[ModelRun] = []
        self.adj_used: Adjustment | None = None
        self.worker: _Worker | None = None
        self._files: list[Path] = []
        self._busy = False

        outer = QtWidgets.QHBoxLayout(self)
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        outer.addWidget(split)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(470)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        left = QtWidgets.QWidget()
        scroll.setWidget(left)
        lay = QtWidgets.QVBoxLayout(left)
        lay.addWidget(self._model_box(), 3)
        lay.addWidget(self._data_box(), 2)
        lay.addWidget(self._constants_box())
        row = QtWidgets.QHBoxLayout()
        self.b_sim = QtWidgets.QPushButton("Simulate")
        self.b_sim.setMinimumHeight(36)
        f = self.b_sim.font()
        f.setBold(True)
        self.b_sim.setFont(f)
        self.b_sim.clicked.connect(self.simulate)
        self.b_save = QtWidgets.QPushButton("Save comparison")
        self.b_save.setToolTip("Write the comparison to <data folder>/results/transfer_<time>/: settings, constants "
                               "and errors per record (JSON, CSV), simulated signals (NPZ) and the model files used")
        self.b_save.clicked.connect(self.save)
        self.b_save.setEnabled(False)
        row.addWidget(self.b_sim, 2)
        row.addWidget(self.b_save, 1)
        lay.addLayout(row)
        self.status = _rich("")
        lay.addWidget(self.status)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(110)
        self.log.setPlaceholderText("Log of the simulation")
        lay.addWidget(self.log)
        split.addWidget(scroll)

        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self._tab_predictions(), "Predictions")
        self.tabs.addTab(self._tab_records(), "Per record")
        self.tabs.addTab(self._tab_summary(), "Summary")
        self.tabs.addTab(self._tab_laws(), "Damping laws")
        self.tabs.currentChanged.connect(lambda _: self.redraw())
        split.addWidget(self.tabs)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setSizes([520, 1080])
        self.refresh_sessions()
        self.rescan()

    # ------------------------------------------------------------------ left: model
    def _model_box(self):
        box = QtWidgets.QGroupBox("1  Model")
        v = QtWidgets.QVBoxLayout(box)
        row = QtWidgets.QHBoxLayout()
        self.source = _combo(24)
        self.source.setToolTip("Run folders with identified models (newest first) and the model files you opened")
        self.source.currentIndexChanged.connect(self._source_changed)
        row.addWidget(self.source, 1)
        b = QtWidgets.QPushButton("Open model file…")
        b.clicked.connect(self._open_file)
        row.addWidget(b)
        b = QtWidgets.QPushButton("Reload")
        b.clicked.connect(lambda: self.rescan(self.source.currentData()))
        row.addWidget(b)
        v.addLayout(row)
        self.model_info = _rich("")
        v.addWidget(self.model_info)
        self.table = QtWidgets.QTableWidget()
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        self.table.itemChanged.connect(self._table_changed)
        v.addWidget(self.table, 1)
        row = QtWidgets.QHBoxLayout()
        for text, fn in (("Selected", self._check_selected), ("All", lambda: self._set_checked(m.name for m in self.models)),
                         ("None", lambda: self._set_checked([]))):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch(1)
        b = QtWidgets.QPushButton("Save ticked models…")
        b.setToolTip("Write the ticked models as model files (one JSON per model) into a folder of your choice")
        b.clicked.connect(self._save_models)
        row.addWidget(b)
        v.addLayout(row)
        return box

    def rescan(self, select: str | None = None):
        """Refresh the list of run folders; keep (or select) ``select``."""
        prev = select or self.source.currentData()
        self.source.blockSignals(True)
        self.source.clear()
        for f in run_folders(self.roots):
            self.source.addItem(self._label(f), f"folder:{f}")
        for f in self._files:
            self.source.addItem(f"model file: {f.name}", f"file:{f}")
        i = self.source.findData(prev) if prev else -1
        self.source.setCurrentIndex(max(i, 0))
        self.source.blockSignals(False)
        if self.source.count():
            self._source_changed()
        else:
            self.model_info.setText("No identified models below " + ", ".join(str(r) for r in self.roots)
                                    + ". Run an identification first, or open a model file.")

    def add_root(self, root: Path):
        root = Path(root)
        if not any(root.resolve() == r.resolve() or r.resolve() in root.resolve().parents for r in self.roots):
            self.roots.append(root)

    def select_run(self, folder: Path):
        """Show the models of the run ``folder`` (e.g. a new analysis)."""
        self.add_root(Path(folder).parent)
        self.rescan(f"folder:{Path(folder)}")

    def _label(self, folder: Path) -> str:
        for r in self.roots:
            try:
                return str(Path(r.name) / folder.relative_to(r))
            except ValueError:
                continue
        return str(folder)

    def _open_file(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Model file", str(self.roots[0]), "Model files (*.json)")
        if not path:
            return
        try:
            load_model(path)
        except Exception as error:      # noqa: BLE001
            QtWidgets.QMessageBox.warning(self, "Model file", f"Could not open {path}:\n{error}")
            return
        if Path(path) not in self._files:
            self._files.append(Path(path))
        self.rescan(f"file:{Path(path)}")

    def _source_changed(self, *_):
        data = self.source.currentData()
        if not data:
            return
        kind, path = data.split(":", 1)
        try:
            self.models = [load_model(path)] if kind == "file" else models_in(Path(path))
        except Exception as error:      # noqa: BLE001
            self.models = []
            self.model_info.setText(f"<span style='color:#7a0000'>Could not load: {error}</span>")
            return
        self.styles = model_styles(self.models)
        self._fill_models(kind, Path(path))
        self._family_changed()

    def _fill_models(self, kind: str, path: Path):
        ms = self.models
        if not ms:
            self.model_info.setText("No models in this folder.")
            self.table.setRowCount(0)
            return
        m0 = ms[0]
        src = m0.data.get("source") or {}
        fam = "swing only (φ), driven by the measured cart acceleration" if m0.family == "swing" else \
            "cart + swing (x + φ), driven by the servo in closed loop"
        stored = ("model file" if kind == "file" else
                  f"model files in <code>{MODELS_DIR}/</code>" if m0.path is not None else
                  "read from the results (run saved before the model files; <i>Save ticked models</i> writes them)")
        cable = f"{m0.cable:.3f} m" if m0.cable is not None else "not recorded"
        phys = m0.data.get("physical") or {}
        extra = ""
        if m0.family == "joint" and phys.get("m_eq") is not None:
            extra = " (per model: moving mass m_eq and pendulum reaction κ, see the tooltips)"
        self.model_info.setText(
            f"<b>{fam}</b><br>identified with l = <b>{m0.l:.4f} m</b>, cable length {cable}, load "
            f"{f'{m0.load_mass:g} kg' if m0.load_mass else 'not set'}{extra}; "
            f"data: {', '.join(src.get('sessions') or []) or '–'}"
            + (f" ({src.get('created')})" if src.get("created") else "") + f"<br><span style='color:{MUTED}'>{stored}"
            + "</span>")
        self._busy = True
        cols = ["Model", "Param.", "Val θ RMSE (°)", "Test θ RMSE (°)"]
        self.table.clear()
        self.table.setColumnCount(len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        self.table.setRowCount(len(ms))
        for i, m in enumerate(ms):
            color, qstyle = self.styles[m.name]
            it = QtWidgets.QTableWidgetItem(m.label)
            it.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.Unchecked)
            it.setIcon(_swatch(color, qstyle))
            it.setData(QtCore.Qt.UserRole, m.name)
            it.setToolTip(self._model_tip(m))
            if m.data.get("selected"):
                f = it.font()
                f.setBold(True)
                it.setFont(f)
            self.table.setItem(i, 0, it)
            met = m.data.get("metrics") or {}
            cells = [str(m.data.get("n_params", ""))]
            for s in ("val", "test"):
                x = met.get(s) or {}
                val = x.get("mean", x.get("rmse_theta_deg"))
                cells.append(f"{val:.3f}" if isinstance(val, (int, float)) else "–")
            for j, c in enumerate(cells, start=1):
                item = QtWidgets.QTableWidgetItem(c)
                item.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
                item.setFlags(QtCore.Qt.ItemIsEnabled)
                self.table.setItem(i, j, item)
        self.table.resizeColumnsToContents()
        self._busy = False
        self._check_selected()

    @staticmethod
    def _model_tip(m: SavedModel) -> str:
        lines = [f"<b>{m.label}</b>", f"<i>{m.name}</i>"]
        if m.family == "swing":
            law = m.data.get("law", {})
            lines.append(f"damping law {law.get('kind')}" + (f", K = {law['K']}" if "K" in law else "")
                         + (f", H = {law['H']}" if "H" in law else "") + f"; l = {m.l:.4f} m"
                         + (" (small-angle model)" if m.data["plant"].get("linear") else ""))
        else:
            ph = m.data.get("physical") or {}
            if ph.get("m_eq") is not None:
                lines.append(f"m_eq = {ph['m_eq']:.4g} V s²/m, κ = {ph['kappa']:.4g} V s², r = {ph['r']:.3f}, "
                             f"l = {m.l:.4f} m, delay {m.data.get('delay', 0)} samples")
        if m.path is not None:
            lines.append(str(m.path))
        return "<br>".join(lines)

    def checked(self) -> list[SavedModel]:
        names = set()
        for i in range(self.table.rowCount()):
            it = self.table.item(i, 0)
            if it is not None and it.checkState() == QtCore.Qt.Checked:
                names.add(it.data(QtCore.Qt.UserRole))
        return [m for m in self.models if m.name in names]

    def _set_checked(self, names):
        names = set(names)
        self._busy = True
        for i in range(self.table.rowCount()):
            it = self.table.item(i, 0)
            it.setCheckState(QtCore.Qt.Checked if it.data(QtCore.Qt.UserRole) in names else QtCore.Qt.Unchecked)
        self._busy = False
        self.redraw()

    def _check_selected(self):
        sel = [m.name for m in self.models if m.data.get("selected")]
        base = ["parametric"] if self.models and self.models[0].family == "joint" else ["nonlinear_const", "parametric"]
        self._set_checked(sel + [n for n in base if any(m.name == n for m in self.models)] or
                          [m.name for m in self.models[:1]])

    def _table_changed(self, item):
        if not self._busy and item.column() == 0:
            self.redraw()

    def _save_models(self):
        ms = self.checked()
        if not ms:
            QtWidgets.QMessageBox.information(self, "Save models", "Tick the models to save first.")
            return
        start = ms[0].folder / MODELS_DIR if ms[0].folder else self.roots[0]
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder for the model files", str(start))
        if not path:
            return
        files = [m.save(Path(path) / f"{m.name}.json") for m in ms]
        self.status.setText(f"{len(files)} model files written to {path}")

    # ------------------------------------------------------------------ left: data
    def _data_box(self):
        box = QtWidgets.QGroupBox("2  Data: sessions to simulate on")
        v = QtWidgets.QVBoxLayout(box)
        self.sessions = QtWidgets.QListWidget()
        self.sessions.setToolTip("Tick the sessions whose recordings the models are run on. Use fixed sessions "
                                 "(<session>_fix) for the angle zero; the cable length is shown when it was recorded.")
        v.addWidget(self.sessions, 1)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Use Data tab selection")
        b.setEnabled(self._data_selection is not None)
        b.clicked.connect(self._use_data_selection)
        row.addWidget(b)
        b = QtWidgets.QPushButton("Refresh")
        b.clicked.connect(self.refresh_sessions)
        row.addWidget(b)
        row.addStretch(1)
        v.addLayout(row)
        return box

    @staticmethod
    def _default_sessions() -> list[Path]:
        from .settings import RUNS_DIR
        return sorted(p for p in RUNS_DIR.iterdir() if p.is_dir()) if RUNS_DIR.is_dir() else []

    def refresh_sessions(self):
        ticked = {str(p) for p in self.ticked_sessions()}
        self.sessions.clear()
        for folder in self._sessions_fn():
            info = session_summary(folder)
            if info is None:
                continue
            c = info["counts"]
            parts = [f"{info['n']} rec.", " / ".join(f"{c[k]} {SPLIT_TXT[k]}" for k in SPLIT_TXT if c.get(k))]
            if info["cable"] is not None:
                parts.append(f"cable {info['cable']:.3f} m")
            if info["l"] is not None:
                parts.append(f"l {info['l']:.3f} m")
            if info["load_kg"] is not None:
                parts.append(f"load {info['load_kg']:g} kg")
            it = QtWidgets.QListWidgetItem(f"{folder.name}   ({', '.join(parts)}; {', '.join(info['backends'])})")
            it.setData(QtCore.Qt.UserRole, str(folder))
            it.setToolTip(str(folder))
            it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.Checked if str(folder) in ticked else QtCore.Qt.Unchecked)
            self.sessions.addItem(it)

    def ticked_sessions(self) -> list[Path]:
        return [Path(self.sessions.item(i).data(QtCore.Qt.UserRole)) for i in range(self.sessions.count())
                if self.sessions.item(i).checkState() == QtCore.Qt.Checked]

    def set_sessions(self, folders: Sequence[Path]):
        want = {str(Path(f)) for f in folders}
        for i in range(self.sessions.count()):
            it = self.sessions.item(i)
            it.setCheckState(QtCore.Qt.Checked if it.data(QtCore.Qt.UserRole) in want else QtCore.Qt.Unchecked)

    def _use_data_selection(self):
        sel = self._data_selection() if self._data_selection else []
        if not sel:
            self.status.setText("No sessions selected in the Data tab.")
            return
        self.set_sessions(sel)

    # ------------------------------------------------------------------ left: constants
    def _constants_box(self):
        box = QtWidgets.QGroupBox("3  Physical constants of the target recordings")
        form = QtWidgets.QFormLayout(box)
        form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)

        def spin(lo, hi, dec, step, unit, special=None, tip=""):
            s = QtWidgets.QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setDecimals(dec)
            s.setSingleStep(step)
            s.setSuffix(f" {unit}")
            if special:
                s.setSpecialValueText(special)
            s.setToolTip(tip)
            return s

        def combo(items, tip):
            c = _combo()
            for key, text in items:
                c.addItem(text, key)
            c.setToolTip(tip)
            return c
        self.l_mode = combo(L_MODES, "Pendulum length of the target records:<br>"
                            "<b>as identified</b>: the model's l;<br><b>one value</b>: the value on the right;<br>"
                            "<b>cable length</b>: l = l_id + (c − c_id), c the cable length recorded with each record "
                            "and c_id that of the identification (below);<br><b>free decays</b>: g/ω_n² from the "
                            "free decays of each target session, as the identification calibrates l;<br>"
                            "<b>session parameters</b>: the pendulum length set for the session in the Data tab "
                            "(<i>Set session parameters…</i>)")
        self.l_value = spin(0.05, 5.0, 4, 0.01, "m", tip="Pendulum length for 'one value'")
        self.l_value.setValue(0.5)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.l_mode, 1)
        row.addWidget(self.l_value)
        form.addRow("Length l", row)
        self.cable_model = spin(0.0, 5.0, 3, 0.01, "m", "from the model",
                                "Cable length during the identification (mode 'cable length'). 'from the model': the "
                                "cable length saved with the model (recordings with a cable sensor)")
        form.addRow("Cable at identification", self.cable_model)
        self.mass_model = spin(0.0, 100.0, 3, 0.05, "kg", "unknown", "Load mass during the identification")
        self.mass_target = spin(0.0, 100.0, 3, 0.05, "kg", "unknown",
                                "Load mass of the target recordings; only the ratio m′/m is used (1 when either is unknown)")
        self.mass_sessions = QtWidgets.QCheckBox("Unknown: from the session parameters")
        self.mass_sessions.setToolTip("A load mass left 'unknown' above is taken from the session parameters set in "
                                      "the Data tab: m from the model file (the identification sessions), m′ from "
                                      "each target record's session")
        self.mass_sessions.setChecked(True)
        self.mass_sessions.toggled.connect(self._modes_changed)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("m"))
        row.addWidget(self.mass_model)
        row.addWidget(QtWidgets.QLabel("→ m′"))
        row.addWidget(self.mass_target)
        form.addRow("Load mass", row)
        form.addRow("", self.mass_sessions)
        self.damping = combo(DAMPING_MODES, "How the identified damping law (a moment per unit of inertia, 1/s) "
                             "follows the new constants:<br><b>unchanged</b>;<br><b>torque at the pivot</b> (bearing "
                             "friction): ρ_d × m l² / (m′ l′²);<br><b>force at the load</b> (drag ∝ load speed): "
                             "ρ_d × m / m′;<br><b>factor</b>: ρ_d × the value on the right")
        self.damping_factor = spin(0.0, 100.0, 3, 0.05, "×", tip="Damping factor for '× factor'")
        self.damping_factor.setValue(1.0)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.damping, 1)
        row.addWidget(self.damping_factor)
        form.addRow("Swing damping", row)
        self.friction = combo(FRICTION_MODES, "Cart friction of x + φ models: unchanged, proportional to the moving "
                              "mass (Coulomb friction ∝ normal force), or × the value on the right")
        self.friction_factor = spin(0.0, 100.0, 3, 0.05, "×", tip="Friction factor for '× factor'")
        self.friction_factor.setValue(1.0)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.friction, 1)
        row.addWidget(self.friction_factor)
        self.friction_label = QtWidgets.QLabel("Cart friction (x + φ)")
        form.addRow(self.friction_label, row)
        self.identified = QtWidgets.QCheckBox("Also simulate as identified (dotted)")
        self.identified.setChecked(True)
        form.addRow(self.identified)
        self.const_note = _rich("")
        form.addRow(self.const_note)
        for w in (self.l_mode, self.damping, self.friction):
            w.currentIndexChanged.connect(self._modes_changed)
        self._modes_changed()
        return box

    def _modes_changed(self, *_):
        sessions = self.mass_sessions.isChecked()
        self.mass_model.setSpecialValueText("model file" if sessions else "unknown")
        self.mass_target.setSpecialValueText("sessions" if sessions else "unknown")
        self.l_value.setEnabled(self.l_mode.currentData() == "value")
        self.cable_model.setEnabled(self.l_mode.currentData() == "cable")
        self.damping_factor.setEnabled(self.damping.currentData() == "factor")
        joint = bool(self.models) and self.models[0].family == "joint"
        for w in (self.friction, self.friction_label):
            w.setEnabled(joint)
        self.friction_factor.setEnabled(joint and self.friction.currentData() == "factor")
        note = ("x + φ models: the moving mass and the pendulum reaction follow the load mass and the length; the "
                "angle-sensor offsets of the identification are not used (0).") if joint else \
            "φ models: the mass enters only through the damping rule."
        self.const_note.setText(f"<span style='color:{MUTED}'>{note}</span>")

    def _family_changed(self):
        self._modes_changed()
        fam = self.models[0].family if self.models else "swing"
        for key, cb in self.pred_checks.items():
            cb.setEnabled(key not in NOT_FOR[fam])
            cb.blockSignals(True)
            cb.setChecked(key in DEFAULT_PANELS[fam])
            cb.blockSignals(False)
        self._apply_panels()
        if self.target is not None and self.target.family != fam:
            self._clear_results()
        self.redraw()

    def adjustment(self) -> Adjustment:
        return Adjustment(l_mode=self.l_mode.currentData(), l_value=self.l_value.value(),
                          cable_model=self.cable_model.value() or None,
                          mass_model=self.mass_model.value() or None, mass_target=self.mass_target.value() or None,
                          mass_sessions=self.mass_sessions.isChecked(),
                          damping=self.damping.currentData(), damping_factor=self.damping_factor.value(),
                          friction=self.friction.currentData(), friction_factor=self.friction_factor.value())

    def set_adjustment(self, adj: Adjustment):
        for c, v in ((self.l_mode, adj.l_mode), (self.damping, adj.damping), (self.friction, adj.friction)):
            c.setCurrentIndex(max(c.findData(v), 0))
        self.l_value.setValue(adj.l_value or 0.5)
        self.cable_model.setValue(adj.cable_model or 0.0)
        self.mass_model.setValue(adj.mass_model or 0.0)
        self.mass_target.setValue(adj.mass_target or 0.0)
        self.mass_sessions.setChecked(adj.mass_sessions)
        self.damping_factor.setValue(adj.damping_factor)
        self.friction_factor.setValue(adj.friction_factor)

    # ------------------------------------------------------------------ simulate
    def busy(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def simulate(self):
        if self.busy():
            return
        models, folders = self.checked(), self.ticked_sessions()
        if not models or not folders:
            self.status.setText("<span style='color:#7a0000'>Tick at least one model and one session.</span>")
            return
        adj, identified = self.adjustment(), self.identified.isChecked()
        cached = self.target if self.target is not None and self.target.key == target_key(models[0], folders) else None
        self.log.clear()
        self.status.setText(f"Simulating {len(models)} model(s) on {len(folders)} session(s)…")

        def work(log):
            target = cached or load_target(models[0], folders, log)
            return target, run_models(models, target, adj, identified=identified, log=log), adj
        self.worker = _Worker(work, self)
        self.worker.message.connect(self.log.appendPlainText)
        self.worker.done.connect(self._done)
        self.worker.failed.connect(self._failed)
        self.worker.finished.connect(lambda: (self.b_sim.setEnabled(True), self.b_sim.setText("Simulate")))
        self.b_sim.setEnabled(False)
        self.b_sim.setText("Simulating…")
        self.worker.start()

    def run_now(self):
        """Simulate in the calling thread (tests, scripts)."""
        models, folders = self.checked(), self.ticked_sessions()
        adj = self.adjustment()
        target = self.target if self.target is not None and self.target.key == target_key(models[0], folders) else \
            load_target(models[0], folders, self.log.appendPlainText)
        self._done((target, run_models(models, target, adj, identified=self.identified.isChecked(),
                                       log=self.log.appendPlainText), adj))

    def _failed(self, text: str):
        self.status.setText("<span style='color:#7a0000'>Simulation failed: " + text.splitlines()[0] + "</span>")
        self.log.appendPlainText(text)

    def _done(self, result):
        self.target, self.runs, self.adj_used = result
        n = len(self.target.records)
        warn = sorted({w for r in self.runs for w in r.warnings})
        self.status.setText(f"<b>{n} records</b> of {len(self.target.folders)} session(s); {self.adj_used.describe()}"
                            + "".join(f"<br><span style='color:#a35a00'>{w}</span>" for w in warn))
        self.b_save.setEnabled(bool(self.runs))
        self._fill_records()
        self._fill_summary()
        self.redraw()

    def _clear_results(self):
        self.target, self.runs = None, []
        self.b_save.setEnabled(False)
        self.rec_combo.clear()

    def save(self):
        if not self.runs or self.target is None:
            return
        out = save_comparison(self.runs, self.target, self.adj_used)
        self.status.setText(self.status.text() + f"<br>Saved to <code>{out}</code>")
        self.log.appendPlainText(f"Comparison saved to {out}")
        return out

    # ------------------------------------------------------------------ right: tabs
    def _tab_predictions(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        row = QtWidgets.QHBoxLayout()
        b_prev, b_next = QtWidgets.QPushButton("◀"), QtWidgets.QPushButton("▶")
        for b in (b_prev, b_next):
            b.setMaximumWidth(36)
        self.rec_combo = QtWidgets.QComboBox()
        self.rec_combo.currentIndexChanged.connect(lambda _: self.redraw())
        b_prev.clicked.connect(lambda: self.rec_combo.setCurrentIndex(max(0, self.rec_combo.currentIndex() - 1)))
        b_next.clicked.connect(lambda: self.rec_combo.setCurrentIndex(
            min(self.rec_combo.count() - 1, self.rec_combo.currentIndex() + 1)))
        row.addWidget(QtWidgets.QLabel("Record"))
        row.addWidget(b_prev)
        row.addWidget(self.rec_combo, 1)
        row.addWidget(b_next)
        self.rec_filter = QtWidgets.QComboBox()
        self.rec_filter.addItem("all splits", None)
        for k, t in SPLIT_TXT.items():
            self.rec_filter.addItem(t, k)
        self.rec_filter.currentIndexChanged.connect(self._fill_records)
        row.addWidget(self.rec_filter)
        lay.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Show:"))
        self.pred_plots: dict[str, pg.PlotWidget] = {}
        self.pred_checks: dict[str, QtWidgets.QCheckBox] = {}
        vs = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        for key, lab, unit, title in PANELS:
            p = _plot(title, f"{lab} ({unit})")
            self.pred_plots[key] = p
            vs.addWidget(p)
            cb = QtWidgets.QCheckBox(f"{lab} [{unit}]")
            cb.setChecked(key in DEFAULT_PANELS["swing"])
            cb.toggled.connect(self._apply_panels)
            self.pred_checks[key] = cb
            row.addWidget(cb)
        row.addStretch(1)
        lay.addLayout(row)
        self.p_theta = self.pred_plots["theta"]
        for key, p in self.pred_plots.items():
            if key != "theta":
                p.setXLink(self.p_theta)
        for key in ("theta", "s", "a", "u"):
            self.pred_plots[key].addLegend(offset=(-10, 5))
        vs.setSizes([420 if key == "theta" else 190 for key in self.pred_plots])
        lay.addWidget(vs, 1)
        self.cursor_label = _rich(" ")
        lay.addWidget(self.cursor_label)
        self.vline = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen("#b0b0b0", width=1))
        self.p_theta.scene().sigMouseMoved.connect(self._mouse_moved)
        self._apply_panels()
        return w

    def _apply_panels(self, *_):
        shown = [k for k, *_ in PANELS if self.pred_checks[k].isChecked() and self.pred_checks[k].isEnabled()]
        for key, p in self.pred_plots.items():
            p.setVisible(key in shown)
            p.setLabel("bottom", "Time after release (s)" if shown and key == shown[-1] else "")

    def _tab_records(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        row = QtWidgets.QHBoxLayout()
        self.metric_box = QtWidgets.QComboBox()
        for k, t in METRICS:
            self.metric_box.addItem(t, k)
        self.metric_box.currentIndexChanged.connect(lambda _: self.redraw())
        self.xaxis = QtWidgets.QComboBox()
        self.xaxis.addItems(["record (grouped by session)", "pendulum length l used (m)"])
        self.xaxis.currentIndexChanged.connect(lambda _: self.redraw())
        row.addWidget(QtWidgets.QLabel("Error"))
        row.addWidget(self.metric_box)
        row.addWidget(QtWidgets.QLabel("against"))
        row.addWidget(self.xaxis)
        row.addWidget(QtWidgets.QLabel("Filled: adjusted, hollow: as identified; hover a dot for its record."))
        row.addStretch(1)
        lay.addLayout(row)
        self.p_rec = _plot("Error of every record (ticked models)")
        self.p_rec.addLegend(offset=(-10, 10))
        lay.addWidget(self.p_rec, 1)
        return w

    def _tab_summary(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.addWidget(_rich("<b>Mean error per split and session</b> (all simulated models, adjusted and as "
                            "identified; mean ± std over records)"))
        self.sum_table = QtWidgets.QTableWidget()
        self.sum_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.sum_table.verticalHeader().setVisible(False)
        lay.addWidget(self.sum_table, 3)
        lay.addWidget(_rich("<b>Constants used</b> per session (adjusted) and per model"))
        self.const_table = QtWidgets.QTableWidget()
        self.const_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.const_table.verticalHeader().setVisible(False)
        lay.addWidget(self.const_table, 2)
        return w

    def _tab_laws(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        self.p_law = _plot("Damping coefficient ρ_d(|ω|): as identified (dotted) and as adjusted (solid, one curve per "
                           "factor)", "ρ_d (1/s)", "Angular-speed magnitude |ω| (rad/s)")
        self.p_law.addLegend(offset=(-10, 10))
        lay.addWidget(self.p_law, 1)
        lay.addWidget(_rich(f"<span style='color:{MUTED}'>Dashed line: Ω, the end of the law's domain (constant "
                            "beyond); dotted line: the largest |ω| of the target records.</span>"))
        return w

    # ------------------------------------------------------------------ drawing
    def shown_runs(self) -> list[ModelRun]:
        keys = {m.key for m in self.checked()}
        return [r for r in self.runs if r.model.key in keys]

    def _pen(self, run: ModelRun, width: float | None = None):
        color, qstyle = self.styles.get(run.model.name, (MUTED, QtCore.Qt.SolidLine))
        if run.variant == "identified":
            return pg.mkPen(color, width=width or 1.3, style=QtCore.Qt.DotLine)
        return pg.mkPen(color, width=width or 2.0, style=qstyle)

    @staticmethod
    def _run_label(run: ModelRun) -> str:
        return run.model.label + ("" if run.variant == "adjusted" else " — as identified")

    def _fill_records(self, *_):
        if self.target is None:
            return
        want = self.rec_filter.currentData()
        prev = self.rec_combo.currentData()
        const = next((r.per_record for r in self.runs if r.variant == "adjusted"), {})
        self.rec_combo.blockSignals(True)
        self.rec_combo.clear()
        for r in self.target.records:
            if want and r.split != want:
                continue
            c = const.get(r.name, {})
            text = f"[{SPLIT_TXT.get(r.split, r.split)}] {r.name}  —  {r.kind or '–'}"
            if c:
                text += f", l = {c['l']:.3f} m" + (f", d × {c['damping_factor']:.3g}" if c["damping_factor"] != 1 else "")
            self.rec_combo.addItem(text, r.name)
        i = self.rec_combo.findData(prev)
        self.rec_combo.setCurrentIndex(max(i, 0))
        self.rec_combo.blockSignals(False)
        self.redraw()

    def redraw(self):
        if self._busy:
            return
        [self._draw_predictions, self._draw_records, self._fill_summary, self._draw_laws][self.tabs.currentIndex()]()

    def _draw_predictions(self):
        for p in self.pred_plots.values():
            p.clear()
            if p.plotItem.legend:
                p.plotItem.legend.clear()
        self._curves = []
        if self.target is None:
            self.p_theta.setTitle("Tick models and sessions, then press Simulate")
            return
        name = self.rec_combo.currentData()
        r = self.target.record(name) if name else None
        if r is None:
            return
        self.p_theta.addItem(self.vline, ignoreBounds=True)
        meas = self.target.measured(name)
        t = r.t
        self._t = t
        P = self.pred_plots
        grey = pg.mkPen(MEASURED, width=1.5)
        y = meas["theta"]
        P["theta"].plot(t, y * DEG, pen=grey, name="measured")
        self._curves.append(("measured", MEASURED, y * DEG))
        if meas.get("omega") is not None:
            P["omega"].plot(t, meas["omega"], pen=grey)
        if meas.get("s") is not None:
            P["s"].plot(t, meas["s"], pen=grey, name="measured")
        if meas.get("s_ref") is not None and np.isfinite(meas["s_ref"]).any():
            P["s"].plot(t, meas["s_ref"], pen=pg.mkPen(ORANGE, width=1.1, style=QtCore.Qt.DashLine), name="reference")
        if meas.get("a") is not None:
            P["a"].plot(t, meas["a"], pen=pg.mkPen(MEASURED, width=1.2), name="measured")
        if meas.get("a_ref") is not None and np.isfinite(meas["a_ref"]).any():
            P["a"].plot(t, meas["a_ref"], pen=pg.mkPen(ORANGE, width=1.1, style=QtCore.Qt.DashLine), name="commanded")
        if meas.get("u") is not None:
            P["u"].plot(t, meas["u"], pen=pg.mkPen(MEASURED, width=1.2), name="recorded")
        for run in self.shown_runs():
            pr = run.pred.get(name)
            if pr is None:
                continue
            row = run.per_record.get(name, {})
            label = self._run_label(run) + f"  ({row.get('rmse_theta_deg', float('nan')):.3f}°)"
            pen = self._pen(run)
            P["theta"].plot(t, pr["theta"] * DEG, pen=pen, name=label)
            P["resid"].plot(t, (y - pr["theta"]) * DEG, pen=self._pen(run, 1.1))
            self._curves.append((label, self.styles.get(run.model.name, (MUTED,))[0], pr["theta"] * DEG))
            if pr.get("omega") is not None:
                P["omega"].plot(t, pr["omega"], pen=pen)
            if pr.get("s") is not None:
                P["s"].plot(t, pr["s"], pen=pen)
                P["sresid"].plot(t, (meas["s"] - pr["s"]) * 1000.0, pen=self._pen(run, 1.1))
            if pr.get("u") is not None:
                P["u"].plot(t, pr["u"], pen=pen)
        for key in ("resid", "sresid"):
            P[key].addItem(pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen("#c2c2c2", width=1)))
        c = next((x.per_record.get(name) for x in self.runs if x.variant == "adjusted"), None) or {}
        title = f"{name}" + (f" — l = {c['l']:.3f} m ({c['l_how']})" if c else "")
        self.p_theta.setTitle(title)
        self.p_theta.enableAutoRange()

    def _mouse_moved(self, pos):
        if not getattr(self, "_curves", None) or not self.p_theta.sceneBoundingRect().contains(pos):
            return
        x = self.p_theta.plotItem.vb.mapSceneToView(pos).x()
        t = self._t
        if len(t) < 2 or x < t[0] or x > t[-1]:
            return
        k = min(max(int(round((x - t[0]) / (t[1] - t[0]))), 0), len(t) - 1)
        self.vline.setPos(t[k])
        parts = [f"t = {t[k]:.2f} s"] + [f"<span style='color:{c}'>■</span> {lab}: {yy[k]:+.3f}°"
                                         for lab, c, yy in self._curves if k < len(yy)]
        self.cursor_label.setText("&nbsp;&nbsp; ".join(parts))

    def _draw_records(self):
        p = self.p_rec
        p.clear()
        if p.plotItem.legend:
            p.plotItem.legend.clear()
        if self.target is None:
            return
        key = self.metric_box.currentData()
        by_l = self.xaxis.currentIndex() == 1
        recs = self.target.records
        x_of = {r.name: i for i, r in enumerate(recs)}
        runs = self.shown_runs()
        models = list(dict.fromkeys(r.model.key for r in runs))
        for run in runs:
            k = models.index(run.model.key)
            off = 0.0 if by_l else (k - (len(models) - 1) / 2) * min(0.12, 0.7 / max(len(models), 1))
            xs, ys, tips = [], [], []
            for name, row in run.per_record.items():
                v = row.get(key)
                if v is None or not np.isfinite(v):
                    continue
                xs.append(row["l"] if by_l else x_of[name] + off)
                ys.append(v)
                tips.append(f"{self._run_label(run)}\n{name}\nl = {row['l']:.3f} m: {v:.4g}")
            if not xs:
                continue
            color = self.styles.get(run.model.name, (MUTED,))[0]
            adjusted = run.variant == "adjusted"
            p.addItem(pg.ScatterPlotItem(x=xs, y=ys, size=10 if adjusted else 9, symbol="o" if adjusted else "t",
                                         brush=pg.mkBrush(color) if adjusted else pg.mkBrush(255, 255, 255, 0),
                                         pen=pg.mkPen("w" if adjusted else color, width=1.5), hoverable=True,
                                         data=tips, tip=lambda x, y, data: data, name=self._run_label(run)))
            if adjusted and not by_l:
                m = float(np.mean(ys))
                p.addItem(pg.PlotDataItem([-0.5, len(recs) - 0.5], [m, m], pen=pg.mkPen(color, width=1,
                                                                                         style=QtCore.Qt.DashLine)))
        p.setLabel("left", dict(METRICS)[key])
        if by_l:
            p.getAxis("bottom").setTicks(None)
            p.setLabel("bottom", "Pendulum length l used for the record (m)")
        else:
            groups: dict[str, list[int]] = {}
            for r in recs:
                groups.setdefault(self.target.session[r.name], []).append(x_of[r.name])
            p.getAxis("bottom").setTicks([[(float(np.mean(ix)), g) for g, ix in groups.items()],
                                          [(i, "") for i in range(len(recs))]])
            for ix in list(groups.values())[1:]:
                p.addItem(pg.InfiniteLine(pos=min(ix) - 0.5, angle=90, pen=pg.mkPen("#d9d9d9", width=1)))
            p.setLabel("bottom", "Records, grouped by session (dashed: mean of the adjusted model)")
        p.enableAutoRange()

    def _fill_summary(self):
        if self.target is None:
            self.sum_table.setRowCount(0)
            self.const_table.setRowCount(0)
            return
        joint = self.target.family == "joint"
        sums = [(run, summary(run)) for run in self.runs]
        splits = [s for s in SPLIT_TXT if any(s in sm["split"] for _, sm in sums)]
        sessions = list(dict.fromkeys(self.target.session[r.name] for r in self.target.records))
        cols = ["Model", "Variant", "θ RMSE (°), all"] + [f"θ {SPLIT_TXT[s]}" for s in splits] + \
               [f"θ {s}" for s in sessions] * (len(sessions) > 1) + ["θ fit (%)"] + \
               (["s RMSE (mm)", "u RMSE (V)"] if joint else [])
        t = self.sum_table
        t.clear()
        t.setColumnCount(len(cols))
        t.setHorizontalHeaderLabels(cols)
        t.setRowCount(len(sums))

        def fmt(d, k="rmse_theta_deg", f=".3f"):
            if not d or k not in d:
                return "–"
            return f"{d[k]:{f}} ± {d.get(k + '_std', 0.0):{f}}"
        for i, (run, sm) in enumerate(sums):
            cells = [self._run_label(run).split(" — ")[0], run.variant, fmt(sm["all"])]
            cells += [fmt(sm["split"].get(s)) for s in splits]
            if len(sessions) > 1:
                cells += [fmt(sm["session"].get(s)) for s in sessions]
            cells.append(fmt(sm["all"], "fit_theta_pct", ".1f"))
            if joint:
                cells += [fmt(sm["all"], "rmse_s_mm", ".2f"), fmt(sm["all"], "rmse_u_V", ".3f")]
            for j, c in enumerate(cells):
                it = QtWidgets.QTableWidgetItem(c)
                if j == 0:
                    it.setIcon(_swatch(*self.styles.get(run.model.name, (MUTED, QtCore.Qt.SolidLine))))
                else:
                    it.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
                t.setItem(i, j, it)
        t.resizeColumnsToContents()
        # constants: per session (first adjusted run) and per model (joint)
        def span(vals, f):
            lo, hi = min(vals), max(vals)
            return f"{lo:{f}}" if lo == hi else f"{lo:{f}} … {hi:{f}}"
        adj = [r for r in self.runs if r.variant == "adjusted"]
        rows = []
        if adj:
            sm = summary(adj[0])["session"]
            decay = self.target.decay or {}
            for s in sessions:
                recs = [v for v in adj[0].per_record.values() if v["session"] == s]
                cab = [v["cable_m"] for v in recs if v["cable_m"] is not None]
                hows = sorted({v["l_how"] for v in recs})
                l_txt = (f"{sm[s]['l']:.4f}" if sm[s]["l_min"] == sm[s]["l_max"]
                         else f"{sm[s]['l_min']:.4f} … {sm[s]['l_max']:.4f}")
                d = decay.get(s, {})
                loads = sorted({v["load_kg"] for v in recs if v.get("load_kg") is not None})
                ratios = [v.get("mass_ratio", 1.0) for v in recs]
                rows.append([s, str(len(recs)), f"{np.median(cab):.3f}" if cab else "–", l_txt, "; ".join(hows),
                             ", ".join(f"{m:g}" for m in loads) or "–", span(ratios, ".4g"),
                             f"{sm[s]['damping_factor']:.4g}",
                             (f"{d['l']:.4f} ({d['n']})" if d.get("l") else "–") if d else "not estimated"])
        cols = ["Session", "Records", "Cable (m)", "l used (m)", "How", "Load (kg)", "m′/m", "Damping ×",
                "l from free decays (n)"]
        if joint:
            n0 = len(cols)
            cols += ["Model", "m_eq (V s²/m)", "r", "friction ×"]
            rows = [row + [""] * 4 for row in rows]
            for run in adj:
                c = run.constants
                rng = c.get("m_eq_range") and {k: c[k + "_range"] for k in ("m_eq", "r", "friction_factor")}
                rows.append([""] * n0 + [run.model.name,
                                         f"{c['m_eq_identified']:.4g} → " + span(rng["m_eq"] if rng else [c["m_eq"]], ".4g"),
                                         f"{c['r_identified']:.3f} → " + span(rng["r"] if rng else [c["r"]], ".3f"),
                                         span(rng["friction_factor"] if rng else [c["friction_factor"]], ".4g")])
        ct = self.const_table
        ct.clear()
        ct.setColumnCount(len(cols))
        ct.setHorizontalHeaderLabels(cols)
        ct.setRowCount(len(rows))
        for i, row in enumerate(rows):
            for j, c in enumerate(row):
                ct.setItem(i, j, QtWidgets.QTableWidgetItem(c))
        ct.resizeColumnsToContents()

    def _draw_laws(self):
        p = self.p_law
        p.clear()
        if p.plotItem.legend:
            p.plotItem.legend.clear()
        runs = [r for r in self.shown_runs() if r.variant == "adjusted"]
        models = runs and [r.model for r in runs] or self.checked()
        if not models:
            return
        peak = 0.0
        if self.target is not None:
            for r in self.target.records:
                om = self.target.measured(r.name).get("omega")
                if om is not None and len(om):
                    peak = max(peak, float(np.nanmax(np.abs(om))))
        Omegas = []
        for m in models:
            try:
                law, pp = self._damping_law(m)
            except Exception:       # noqa: BLE001 - display only
                continue
            Om = float(getattr(law, "Omega", None) or m.data.get("Omega") or 2.0)
            Omegas.append(Om)
            z = np.linspace(1e-4, max(Om, peak) * 1.05, 600)
            rho = law.rho(np.atleast_2d(pp), z)[0]
            color, qstyle = self.styles.get(m.name, (MUTED, QtCore.Qt.SolidLine))
            p.plot(z, rho, pen=pg.mkPen(color, width=1.3, style=QtCore.Qt.DotLine), name=f"{m.label} — as identified")
            run = next((r for r in runs if r.model.key == m.key), None)
            if run is None:
                continue
            for f in sorted({round(v["damping_factor"], 6) for v in run.per_record.values()}):
                if f == 1.0:
                    continue
                p.plot(z, f * rho, pen=pg.mkPen(color, width=2.0, style=qstyle), name=f"{m.label} × {f:.3g}")
        for Om in sorted(set(Omegas)):
            p.addItem(pg.InfiniteLine(pos=Om, angle=90, pen=pg.mkPen(MUTED, width=1, style=QtCore.Qt.DashLine),
                                      label=f"Ω = {Om:.2f}", labelOpts={"position": 0.45, "color": MUTED}))
        if peak:
            p.addItem(pg.InfiniteLine(pos=peak, angle=90, pen=pg.mkPen(MUTED, width=1, style=QtCore.Qt.DotLine),
                                      label=f"max target |ω| = {peak:.2f}", labelOpts={"position": 0.6, "color": MUTED}))
        p.enableAutoRange()

    @staticmethod
    def _damping_law(m: SavedModel):
        if m.family == "swing":
            law, pp, _ = m.build_swing()
            return law, pp
        jm, pp = m.build_joint()
        return jm.damping, jm.parts(pp)["Pd"][0]


class TransferWindow(QtWidgets.QMainWindow):
    def __init__(self, roots=None):
        super().__init__()
        self.setWindowTitle("Model transfer - igor_ident")
        self.viewer = TransferViewer(roots)
        self.setCentralWidget(self.viewer)
        self.resize(1600, 950)


__all__ = ["TransferViewer", "TransferWindow", "model_styles"]
