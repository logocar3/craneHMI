"""Interactive viewer for the joint cart + swing identification (``analyze.py joint``).

Reads ``joint_results.json`` and ``joint_predictions.npz`` of a ``results/joint_<time>`` folder. Left: the
model table (objective J per split, test errors; tick a model to plot it). Right, one tab each:

* Simulation   - measured and closed-loop simulated angle, cart position and voltage of one record
* Laws         - identified cart friction g(|v|) in both directions and swing damping rho_d(|omega|)
* Objective    - J of every model on the identification, validation and test records (log scale)
* Per record   - error of every record of a split for the ticked models
* Summary      - SUMMARY.md and the angle-sign check of every session

Colours follow the model (fixed per family, never cycled): constant amber, parametric violet, PI-TS
a blue ramp over K, networks a red ramp over H; measured data are neutral grey.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from .results_viewer import BLUE, MEASURED, MUTED, VIOLET, YELLOW, _ramp
from .plot_popout import enable as _enable_plot_popout

_enable_plot_popout()   # 'Open in a new window' in the right-click menu of every plot

DEG = 180.0 / math.pi
SPLITS = (("id", "ID"), ("val", "Validation"), ("test", "Test"))
R_RAMP = ["#f6a6a7", "#f07576", "#ec4647", "#b52e2f", "#7a1d1e"]
STYLE = {"const": QtCore.Qt.DashLine, "parametric": QtCore.Qt.DashDotLine, "ts": QtCore.Qt.SolidLine,
         "nn": QtCore.Qt.DashDotDotLine}
FAMILY_TXT = {"const": "Coulomb+viscous / constant d", "parametric": "Stribeck / parametric d",
              "ts": "PI-TS", "nn": "neural"}
ERRORS = (("rmse_theta_deg", "angle RMSE (°)"), ("rmse_s_mm", "position RMSE (mm)"),
          ("rmse_u_V", "voltage RMSE (V)"), ("J", "objective J"))


class JointResults:
    """One saved joint identification."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.res: dict[str, Any] = json.loads((self.folder / "joint_results.json").read_text(encoding="utf-8"))
        npz = self.folder / "joint_predictions.npz"
        self.pred = dict(np.load(npz)) if npz.is_file() else {}
        self.models: dict[str, dict] = self.res["models"]
        self.records: list[dict] = self.res["records"]
        self.selected = {v["model"] for v in self.res.get("selection", {}).values()}
        self.colors = self._colors()

    def _colors(self) -> dict[str, str]:
        out = {}
        for fam in ("ts", "nn"):
            names = sorted((n for n, m in self.models.items() if m["family"] == fam),
                           key=lambda n: self.models[n].get("size") or 0)
            if not names:
                continue
            if fam == "ts":
                cols = _ramp(len(names))
            else:
                idx = np.linspace(0, len(R_RAMP) - 1, len(names)).round().astype(int) if len(names) > 1 else [2]
                cols = [R_RAMP[i] for i in idx]
            out.update(zip(names, cols))
        for n, m in self.models.items():
            out.setdefault(n, {"const": YELLOW, "parametric": VIOLET}.get(m["family"], BLUE))
        return out

    def series(self, model: str, record: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        keys = [f"{model}_{q}|{record}" for q in ("s", "theta", "u")]
        if all(k in self.pred for k in keys):
            return tuple(self.pred[k] for k in keys)
        return None

    def measured(self, record: str):
        keys = [f"measured_{q}|{record}" for q in ("s", "theta", "u")]
        if all(k in self.pred for k in keys):
            return tuple(self.pred[k] for k in keys)
        return None

    def time(self, rec: dict) -> np.ndarray:
        return np.arange(int(rec["n"])) * float(rec.get("dt", 0.01))


def _fmt(v, f=".4g") -> str:
    return "–" if v is None else format(v, f)


class JointViewer(QtWidgets.QWidget):
    """Browse the joint result folders below ``roots`` and plot the identified models."""

    def __init__(self, roots: Path | Sequence[Path], initial: Path | None = None, parent=None):
        super().__init__(parent)
        pg.setConfigOptions(antialias=True, background="w", foreground="#404040")
        self.roots = [Path(r) for r in ([roots] if isinstance(roots, (str, Path)) else roots)]
        self.data: JointResults | None = None
        lay = QtWidgets.QVBoxLayout(self)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("Joint results"))
        self.folder = QtWidgets.QComboBox()
        self.folder.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToContents)
        self.folder.currentIndexChanged.connect(self._folder_changed)
        top.addWidget(self.folder, 1)
        b = QtWidgets.QPushButton("Refresh")
        b.clicked.connect(lambda: self.rescan())
        top.addWidget(b)
        b = QtWidgets.QPushButton("Open folder…")
        b.clicked.connect(self._choose)
        top.addWidget(b)
        self.info = QtWidgets.QLabel("")
        self.info.setStyleSheet(f"color: {MUTED}")
        lay.addLayout(top)
        lay.addWidget(self.info)
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        lay.addWidget(split, 1)
        self.table = QtWidgets.QTableWidget()
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        self.table.itemChanged.connect(lambda *_: self.redraw())
        split.addWidget(self.table)
        self.tabs = QtWidgets.QTabWidget()
        split.addWidget(self.tabs)
        split.setStretchFactor(1, 3)
        split.setSizes([560, 1000])
        self._build_tabs()
        self.tabs.currentChanged.connect(lambda *_: self.redraw())
        self.rescan(select=initial)

    # ------------------------------------------------------------------ layout
    def _build_tabs(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        row = QtWidgets.QHBoxLayout()
        self.split_box = QtWidgets.QComboBox()
        for key, txt in SPLITS:
            self.split_box.addItem(txt, key)
        self.split_box.setCurrentIndex(2)
        self.split_box.currentIndexChanged.connect(self._fill_records)
        self.record_box = QtWidgets.QComboBox()
        self.record_box.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToContents)
        self.record_box.currentIndexChanged.connect(lambda *_: self.redraw())
        row.addWidget(QtWidgets.QLabel("Split"))
        row.addWidget(self.split_box)
        row.addWidget(QtWidgets.QLabel("Record"))
        row.addWidget(self.record_box, 1)
        v.addLayout(row)
        glw = pg.GraphicsLayoutWidget()
        self.p_th = glw.addPlot(row=0, col=0, title="Swing angle θ (°)")
        self.p_s = glw.addPlot(row=1, col=0, title="Cart position s (mm)")
        self.p_u = glw.addPlot(row=2, col=0, title="Voltage u (V)")
        for p in (self.p_s, self.p_u):
            p.setXLink(self.p_th)
        self.p_u.setLabel("bottom", "Time (s)")
        for p in (self.p_th, self.p_s, self.p_u):
            p.showGrid(x=True, y=True, alpha=0.15)
        self.p_th.addLegend(offset=(-10, 10))
        v.addWidget(glw, 1)
        self.tabs.addTab(w, "Simulation")

        glw = pg.GraphicsLayoutWidget()
        self.p_fp = glw.addPlot(row=0, col=0, title="Cart friction, + direction (equivalent V)")
        self.p_fn = glw.addPlot(row=0, col=1, title="Cart friction, − direction (equivalent V)")
        self.p_d = glw.addPlot(row=1, col=0, colspan=2, title="Swing damping ρ_d (1/s)")
        for p in (self.p_fp, self.p_fn):
            p.setLabel("bottom", "|v| (m/s)")
            p.getAxis("bottom").enableAutoSIPrefix(False)
        self.p_d.setLabel("bottom", "|ω| (rad/s)")
        for p in (self.p_fp, self.p_fn, self.p_d):
            p.showGrid(x=True, y=True, alpha=0.15)
        self.p_d.addLegend(offset=(-10, 10))
        self.tabs.addTab(glw, "Laws")

        self.p_obj = pg.PlotWidget(title="Objective J per model (○ ID, □ validation, △ test)")
        self.p_obj.setLogMode(y=True)
        self.p_obj.showGrid(y=True, alpha=0.15)
        self.tabs.addTab(self.p_obj, "Objective")

        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        row = QtWidgets.QHBoxLayout()
        self.pr_split = QtWidgets.QComboBox()
        for key, txt in SPLITS:
            self.pr_split.addItem(txt, key)
        self.pr_split.setCurrentIndex(2)
        self.pr_err = QtWidgets.QComboBox()
        for key, txt in ERRORS:
            self.pr_err.addItem(txt, key)
        for c in (self.pr_split, self.pr_err):
            c.currentIndexChanged.connect(lambda *_: self.redraw())
        row.addWidget(QtWidgets.QLabel("Split"))
        row.addWidget(self.pr_split)
        row.addWidget(QtWidgets.QLabel("Error"))
        row.addWidget(self.pr_err)
        row.addStretch(1)
        v.addLayout(row)
        self.p_rec = pg.PlotWidget()
        self.p_rec.showGrid(y=True, alpha=0.15)
        self.p_rec.addLegend(offset=(-10, 10))
        v.addWidget(self.p_rec, 1)
        self.tabs.addTab(w, "Per record")

        self.summary = QtWidgets.QTextBrowser()
        self.tabs.addTab(self.summary, "Summary")

    # ------------------------------------------------------------------ folders
    def add_root(self, root: Path):
        root = Path(root)
        if not any(root.resolve() == r.resolve() or r.resolve() in root.resolve().parents for r in self.roots):
            self.roots.append(root)

    def folders(self) -> list[Path]:
        return sorted({p.parent for r in self.roots if r.is_dir() for p in r.rglob("joint_results.json")},
                      key=lambda p: (p / "joint_results.json").stat().st_mtime, reverse=True)

    def _label(self, folder: Path) -> str:
        for r in self.roots:
            try:
                return str(Path(r.name) / folder.relative_to(r))
            except ValueError:
                continue
        return str(folder)

    def rescan(self, select: Path | None = None, newest: bool = False):
        folders = self.folders()
        if select is not None and (Path(select) / "joint_results.json").is_file() and Path(select) not in folders:
            folders.insert(0, Path(select))
        current = Path(select) if select else (None if newest else (self.data.folder if self.data else None))
        self.folder.blockSignals(True)
        self.folder.clear()
        for f in folders:
            self.folder.addItem(self._label(f), str(f))
        idx = self.folder.findData(str(current)) if current else -1
        self.folder.setCurrentIndex(idx if idx >= 0 else (0 if folders else -1))
        self.folder.blockSignals(False)
        self._folder_changed()

    def _choose(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder with joint_results.json",
                                                          str(self.roots[0] if self.roots else Path.cwd()))
        if path and (Path(path) / "joint_results.json").is_file():
            self.rescan(select=Path(path))
        elif path:
            self.info.setText(f"No joint_results.json in {path}")

    def _folder_changed(self, *_):
        f = self.folder.currentData()
        if not f:
            self.data = None
            self.info.setText("No joint results yet: run the cart + swing identification (analyze.py joint).")
            self.table.setRowCount(0)
            self.summary.clear()
            self.redraw()
            return
        try:
            self.data = JointResults(Path(f))
        except Exception as error:      # noqa: BLE001
            self.data = None
            self.info.setText(f"Cannot read {f}: {error}")
            return
        r = self.data.res
        n = {s: sum(x["split"] == s for x in self.data.records) for s, _ in SPLITS}
        self.info.setText(f"{len(self.data.records)} records (ID {n['id']}, validation {n['val']}, test {n['test']}) · "
                          f"l = {r['config']['l']:.4f} m · V = {r['V']:g} m/s · Ω = {r['Omega']:g} rad/s · "
                          f"delay {r['delay']} sample(s) · {r.get('seconds', 0) / 60:.1f} min · "
                          f"selected: {', '.join(sorted(self.data.selected)) or '–'}")
        self._fill_table()
        self._fill_records()
        self._fill_summary()

    # ------------------------------------------------------------------ table
    def _fill_table(self):
        d = self.data
        cols = ["Model", "Family", "n", "J ID", "J val", "J test", "θ test (°)", "s test (mm)", "u test (V)", "Iter."]
        self.table.blockSignals(True)
        self.table.clear()
        self.table.setColumnCount(len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        self.table.setRowCount(len(d.models))
        for i, (name, m) in enumerate(d.models.items()):
            mt = m.get("metrics", {})
            it = QtWidgets.QTableWidgetItem(name + ("  ★" if name in d.selected else ""))
            it.setData(QtCore.Qt.UserRole, name)
            it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.Checked if (name in d.selected or m["family"] in ("const", "parametric"))
                             else QtCore.Qt.Unchecked)
            pix = QtGui.QPixmap(12, 12)
            pix.fill(QtGui.QColor(d.colors[name]))
            it.setIcon(QtGui.QIcon(pix))
            if name in d.selected:
                it.setToolTip("selected by the validation rule")
            vals = [FAMILY_TXT.get(m["family"], m["family"]), str(m.get("n_params", "")),
                    _fmt(mt.get("id", {}).get("J")), _fmt(mt.get("val", {}).get("J")), _fmt(mt.get("test", {}).get("J")),
                    _fmt(mt.get("test", {}).get("rmse_theta_deg"), ".3f"), _fmt(mt.get("test", {}).get("rmse_s_mm"), ".2f"),
                    _fmt(mt.get("test", {}).get("rmse_u_V"), ".3f"),
                    str((m.get("fit") or {}).get("iterations", "–")) + (" (limit)" if m.get("hit_limit") else "")]
            self.table.setItem(i, 0, it)
            for j, v in enumerate(vals, 1):
                c = QtWidgets.QTableWidgetItem(v)
                c.setFlags(c.flags() & ~QtCore.Qt.ItemIsEditable)
                if j >= 2:
                    c.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
                if j == 9 and m.get("hit_limit"):
                    c.setToolTip("the fit stopped at the iteration limit (--max-iter)")
                self.table.setItem(i, j, c)
        self.table.resizeColumnsToContents()
        self.table.blockSignals(False)

    def ticked(self) -> list[str]:
        out = []
        for i in range(self.table.rowCount()):
            it = self.table.item(i, 0)
            if it is not None and it.checkState() == QtCore.Qt.Checked:
                out.append(it.data(QtCore.Qt.UserRole))
        return out

    def _fill_records(self, *_):
        self.record_box.blockSignals(True)
        self.record_box.clear()
        if self.data:
            split = self.split_box.currentData()
            for r in self.data.records:
                if r["split"] == split:
                    title = f"  ({r['kind']})" if r.get("kind") else ""
                    self.record_box.addItem(r["name"] + title, r["name"])
        self.record_box.blockSignals(False)
        self.redraw()

    def _fill_summary(self):
        d = self.data
        md = (d.folder / "SUMMARY.md").read_text(encoding="utf-8") if (d.folder / "SUMMARY.md").is_file() else ""
        sess = d.res.get("sessions") or {}
        if sess:
            md += "\n\n## Sessions\n\n| session | records | angle-sign check k·l | angle sign applied |\n|---|---|---|---|\n"
            for name, s in sess.items():
                kl = (s.get("theta_check") or {}).get("k_l")
                md += (f"| {name} | {s.get('records', '–')} | {_fmt(kl, '+.2f')} | "
                       f"{'negated' if s.get('theta_sign_applied', 1) < 0 else 'as recorded'} |\n")
        rep = d.folder / "report" / "system_identification.pdf"
        md += f"\n\nFolder: `{d.folder}`" + (f"\n\nSystem document: `{rep}`" if rep.is_file() else "")
        self.summary.setMarkdown(md)

    # ------------------------------------------------------------------ plots
    def redraw(self):
        tab = self.tabs.currentIndex()
        for p in (self.p_th, self.p_s, self.p_u, self.p_fp, self.p_fn, self.p_d, self.p_rec, self.p_obj):
            p.clear()
        if self.data is None:
            return
        [self._draw_sim, self._draw_laws, self._draw_objective, self._draw_records, lambda: None][tab]()

    def _pen(self, name: str, width: float = 1.6):
        fam = self.data.models[name]["family"]
        return pg.mkPen(self.data.colors[name], width=width, style=STYLE.get(fam, QtCore.Qt.SolidLine))

    def _draw_sim(self):
        rn = self.record_box.currentData()
        rec = next((r for r in self.data.records if r["name"] == rn), None)
        meas = self.data.measured(rn) if rn else None
        if rec is None or meas is None:
            return
        t = self.data.time(rec)
        s, th, u = meas
        grey = pg.mkPen(MEASURED, width=2.4)
        self.p_th.plot(t, th * DEG, pen=grey, name="measured")
        self.p_s.plot(t, s * 1000, pen=grey)
        self.p_u.plot(t, u, pen=pg.mkPen(MEASURED, width=1.4), connect="finite")
        for name in self.ticked():
            ser = self.data.series(name, rn)
            if ser is None:
                continue
            s_, th_, u_ = ser
            pm = self.data.models[name].get("per_record", {}).get(rn, {})
            label = f"{name} ({pm['rmse_theta_deg']:.2f}°)" if "rmse_theta_deg" in pm else name
            self.p_th.plot(t, th_ * DEG, pen=self._pen(name), name=label)
            self.p_s.plot(t, s_ * 1000, pen=self._pen(name))
            self.p_u.plot(t, u_, pen=self._pen(name, 1.2), connect="finite")

    def _draw_laws(self):
        from .joint import rebuild_model
        r = self.data.res
        z = np.linspace(0.0, r["V"], 300)
        w = np.linspace(1e-3, r["Omega"], 300)
        top = 0.0
        for name in self.ticked():
            try:
                model, p = rebuild_model(name, r)
                pr = model.parts(p)
                gp = model.friction.curve(pr["Pf"][0], z, True)
                gn = model.friction.curve(pr["Pf"][0], z, False)
                rho = np.asarray(model.damping.rho(pr["Pd"][0], w)[0], dtype=float)
            except Exception:           # noqa: BLE001  (an old or partial result: skip that model)
                continue
            self.p_fp.plot(z, gp, pen=self._pen(name))
            self.p_fn.plot(z, gn, pen=self._pen(name))
            self.p_d.plot(w, rho, pen=self._pen(name), name=name)
            top = max(top, float(np.max(rho[w > 0.1 * r["Omega"]])))
        if top > 0:     # a Coulomb term makes rho_d -> inf at omega -> 0
            self.p_d.setYRange(0.0, 1.5 * top)

    def _draw_objective(self):
        names = list(self.data.models)
        ax = self.p_obj.getAxis("bottom")
        ax.setTicks([[(i, n) for i, n in enumerate(names)]])
        for i, n in enumerate(names):
            m = self.data.models[n]
            col = self.data.colors[n]
            for split, sym in (("id", "o"), ("val", "s"), ("test", "t1")):
                v = m.get("metrics", {}).get(split, {}).get("J")
                if v is not None and v > 0:
                    brush = pg.mkBrush("w") if split == "id" else pg.mkBrush(col)
                    self.p_obj.plot([i], [v], pen=None, symbol=sym, symbolSize=10, symbolBrush=brush,
                                    symbolPen=pg.mkPen(col, width=1.5))

    def _draw_records(self):
        split = self.pr_split.currentData()
        key = self.pr_err.currentData()
        recs = [r["name"] for r in self.data.records if r["split"] == split]
        self.p_rec.getAxis("bottom").setTicks([[(i, n.split("@")[0]) for i, n in enumerate(recs)]])
        self.p_rec.setLabel("left", dict(ERRORS)[key])
        self.p_rec.setLogMode(y=(key == "J"))
        ticked = self.ticked()
        for k, name in enumerate(ticked):
            pr = self.data.models[name].get("per_record", {})
            xs, ys = [], []
            for i, rn in enumerate(recs):
                v = pr.get(rn, {}).get(key)
                if v is not None and (key != "J" or v > 0):
                    xs.append(i + 0.6 * (k - (len(ticked) - 1) / 2) / max(len(ticked), 1))
                    ys.append(v)
            col = self.data.colors[name]
            self.p_rec.plot(xs, ys, pen=None, symbol="o", symbolSize=8, symbolBrush=pg.mkBrush(col),
                            symbolPen=pg.mkPen("w", width=1), name=name)


class JointWindow(QtWidgets.QMainWindow):
    def __init__(self, roots, initial: Path | None = None):
        super().__init__()
        self.setWindowTitle("Joint cart + swing results - igor_ident")
        self.viewer = JointViewer(roots, initial)
        self.setCentralWidget(self.viewer)
        self.resize(1500, 900)


__all__ = ["JointResults", "JointViewer", "JointWindow"]
