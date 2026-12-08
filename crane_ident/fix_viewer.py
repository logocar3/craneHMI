"""Viewer for the fix reports of ``fix_dataset.py`` (``<session>_fix/results/fix/fix_summary.json``).

Left: one row per recording with the angle offset that was removed, where it came from (the starting
angle, or the swing's own zero when the starting angle was rejected), the zero drift within the record
and the time cut from the start (hand-released experiments, and records whose starting angle was missing or not
near 0, which take the previous experiment's offset). Rows where the starting angle was rejected
or the drift exceeds 0.2 deg are highlighted. Right, one tab each:

* Record    - the recorded angle before the fix (grey, dashed) and after it: the removed start in light
              grey, the kept record in blue, with the new start marked
* Overview  - the report's figures (fix_starts.png, fix_offsets.png)
* Report    - FIX_REPORT.md
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from .results_viewer import BLUE, MEASURED, MUTED
from .script_form import open_path
from .plot_popout import enable as _enable_plot_popout

_enable_plot_popout()   # 'Open in a new window' in the right-click menu of every plot

DEG = 180.0 / math.pi
SUMMARY = Path("results") / "fix" / "fix_summary.json"
DRIFT_FLAG_DEG = 0.2
FLAG_BG = "#fff1c2"
REMOVED = "#c8c8c8"


def _f(v, fmt: str = "{:+.2f}") -> str:
    return "–" if v is None else fmt.format(v)


def fix_folders(roots: Sequence[Path]) -> list[Path]:
    """Report folders (``<session>_fix/results/fix``) below ``roots``, newest first."""
    found = {p.parent for r in roots if Path(r).is_dir() for p in Path(r).rglob(SUMMARY.name)
             if p.parent.name == "fix"}
    return sorted(found, key=lambda p: (p / SUMMARY.name).stat().st_mtime, reverse=True)


class FixReport:
    """One fix report: the summary, and the session folder holding the fixed recordings."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.summary: dict[str, Any] = json.loads((self.folder / SUMMARY.name).read_text(encoding="utf-8"))
        self.session = self.folder.parent.parent
        self.recordings: list[dict] = self.summary.get("recordings", [])

    @staticmethod
    def rejected(r: dict) -> bool:
        """The starting angle was not used (rejected or missing): the swing's own zero was taken instead."""
        return r.get("offset_source") != r.get("start_source")

    @staticmethod
    def drifting(r: dict) -> bool:
        return r.get("drift_deg") is not None and abs(r["drift_deg"]) > DRIFT_FLAG_DEG

    def record(self, r: dict) -> dict[str, np.ndarray] | None:
        f = self.session / (r["file"] + ".npz")
        if not f.is_file():
            return None
        z = np.load(f)
        return {k: np.asarray(z[k], dtype=float) for k in ("t", "theta") if k in z.files}


class FixViewer(QtWidgets.QWidget):
    COLS = (("Recording", "file"), ("Split", "split"), ("Released", "released"), ("Offset (°)", "offset_deg"),
            ("Offset from", "offset_source"), ("Starting angle (°)", "start_deg"), ("Swing zero (°)", "check_deg"),
            ("Zero from", "check_source"), ("Drift (°)", "drift_deg"), ("Removed (s)", "removed_s"),
            ("θ at release (°)", "theta_release_deg"), ("ω at new start (°/s)", "omega_start_deg_s"))

    def __init__(self, roots: Path | Sequence[Path], parent=None):
        super().__init__(parent)
        pg.setConfigOptions(antialias=True, background="w", foreground="#404040")
        self.roots = [Path(r) for r in ([roots] if isinstance(roots, (str, Path)) else roots)]
        self.data: FixReport | None = None
        lay = QtWidgets.QVBoxLayout(self)

        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("Fixed session"))
        self.folder = QtWidgets.QComboBox()
        self.folder.setMinimumWidth(320)
        self.folder.currentIndexChanged.connect(self._folder_changed)
        top.addWidget(self.folder)
        for text, slot in (("Refresh", lambda: self.rescan()),
                           ("Open report", lambda: self.data and open_path(self.data.folder / "FIX_REPORT.md")),
                           ("Open folder", lambda: self.data and open_path(self.data.folder))):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(slot)
            top.addWidget(b)
        top.addStretch(1)
        lay.addLayout(top)
        self.info = QtWidgets.QLabel()
        self.info.setWordWrap(True)
        self.info.setTextFormat(QtCore.Qt.RichText)
        lay.addWidget(self.info)

        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.table = QtWidgets.QTableWidget()
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.itemSelectionChanged.connect(self._draw_record)
        split.addWidget(self.table)

        self.tabs = QtWidgets.QTabWidget()
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        self.rec_info = QtWidgets.QLabel()
        self.rec_info.setWordWrap(True)
        v.addWidget(self.rec_info)
        self.plot = pg.PlotWidget()
        self.plot.showGrid(x=True, y=True, alpha=0.15)
        self.plot.setLabel("left", "θ (°)")
        self.plot.setLabel("bottom", "t (s)")
        self.plot.addLegend(offset=(-10, 10))
        v.addWidget(self.plot, 1)
        self.tabs.addTab(w, "Record")
        self.images = QtWidgets.QWidget()
        self.images_lay = QtWidgets.QVBoxLayout(self.images)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.images)
        self.tabs.addTab(scroll, "Overview")
        self.report = QtWidgets.QTextBrowser()
        self.tabs.addTab(self.report, "Report")
        split.addWidget(self.tabs)
        split.setSizes([700, 800])
        lay.addWidget(split, 1)
        self.rescan()

    # ------------------------------------------------------------------ folders
    def add_root(self, root: Path):
        root = Path(root)
        if not any(root.resolve() == r.resolve() or r.resolve() in root.resolve().parents for r in self.roots):
            self.roots.append(root)

    def rescan(self, select: Path | None = None, newest: bool = False):
        folders = fix_folders(self.roots)
        if select is not None:
            select = Path(select)
            if (select / SUMMARY).is_file():      # a session folder: its report
                select = select / SUMMARY.parent
            if (select / SUMMARY.name).is_file() and select not in folders:
                folders.insert(0, select)
        current = select if select else (None if newest else (self.data.folder if self.data else None))
        self.folder.blockSignals(True)
        self.folder.clear()
        for f in folders:
            self.folder.addItem(f.parent.parent.name, str(f))
            self.folder.setItemData(self.folder.count() - 1, str(f), QtCore.Qt.ToolTipRole)
        idx = self.folder.findData(str(current)) if current else -1
        self.folder.setCurrentIndex(idx if idx >= 0 else (0 if folders else -1))
        self.folder.blockSignals(False)
        self._folder_changed()

    def _folder_changed(self, *_):
        f = self.folder.currentData()
        self.table.setRowCount(0)
        self.report.clear()
        self.plot.clear()
        self.rec_info.clear()
        while self.images_lay.count():
            item = self.images_lay.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        if not f:
            self.data = None
            self.info.setText("No fix reports yet: run <i>Tools → Fix recordings</i> (fix_dataset.py).")
            return
        try:
            self.data = d = FixReport(Path(f))
        except Exception as error:      # noqa: BLE001 - shown to the user
            self.data = None
            self.info.setText(f"<span style='color:#7a0000'>Cannot read {f}: {error}</span>")
            return
        recs = d.recordings
        n_rej = sum(d.rejected(r) for r in recs)
        n_drift = sum(d.drifting(r) for r in recs)
        n_cut = sum(r.get("new_start_index") is not None for r in recs)
        n_prev = sum(bool(r.get("previous_file")) for r in recs)
        offs = [r["offset_deg"] for r in recs if r.get("offset_deg") is not None]
        self.info.setText(
            f"<b>{d.session.name}</b> · from <code>{d.summary.get('source', '?')}</code> · {len(recs)} recordings · "
            f"offsets {min(offs):+.2f} … {max(offs):+.2f}°, median {float(np.median(offs)):+.2f}° · "
            f"starting angle not used in {n_rej} ({n_prev} with the previous experiment's offset) · start moved to "
            f"the first zero crossing in {n_cut} · drift above "
            f"{DRIFT_FLAG_DEG}° in {n_drift} (flagged, not corrected) · tolerance {d.summary.get('tol_deg', '?')}°. "
            f"<span style='background:{FLAG_BG}'>&nbsp;Highlighted&nbsp;</span> rows: starting angle not used or drift."
            if offs else f"<b>{d.session.name}</b> · no recordings in the report")
        self._fill_table()
        for name in ("fix_starts.png", "fix_offsets.png"):
            p = d.folder / name
            if p.is_file():
                lab = QtWidgets.QLabel()
                pix = QtGui.QPixmap(str(p))
                if pix.width() > 1400:
                    pix = pix.scaledToWidth(1400, QtCore.Qt.SmoothTransformation)
                lab.setPixmap(pix)
                self.images_lay.addWidget(lab)
        self.images_lay.addStretch(1)
        rep = d.folder / "FIX_REPORT.md"
        if rep.is_file():
            self.report.setMarkdown(rep.read_text(encoding="utf-8"))
        if recs:
            self.table.selectRow(0)

    def _fill_table(self):
        d = self.data
        self.table.setColumnCount(len(self.COLS))
        self.table.setHorizontalHeaderLabels([c for c, _ in self.COLS])
        self.table.setRowCount(len(d.recordings))
        for i, r in enumerate(d.recordings):
            flag = d.rejected(r) or d.drifting(r)
            for j, (_, key) in enumerate(self.COLS):
                v = r.get(key)
                if key == "released":
                    text = "yes" if v else "no"
                elif key == "removed_s":
                    text = _f(v, "{:.2f}") if r.get("new_start_index") is not None else "–"
                elif key == "offset_deg":
                    text = _f(v, "{:+.3f}")
                elif key in ("omega_start_deg_s",):
                    text = _f(v, "{:+.1f}")
                elif isinstance(v, float):
                    text = _f(v)
                else:
                    text = "–" if v is None else str(v)
                it = QtWidgets.QTableWidgetItem(text)
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    it.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
                if flag:
                    it.setBackground(QtGui.QColor(FLAG_BG))
                if j == 0:
                    it.setData(QtCore.Qt.UserRole, i)
                    tips = []
                    if d.rejected(r):
                        tips.append("starting angle not used: " + str(r.get("offset_source")))
                    if d.drifting(r):
                        tips.append(f"zero drift {r['drift_deg']:+.2f}° within the record (not corrected)")
                    it.setToolTip("\n".join(tips) or r["file"])
                self.table.setItem(i, j, it)
        self.table.resizeColumnsToContents()

    # ------------------------------------------------------------------ record plot
    def _draw_record(self):
        self.plot.clear()
        rows = {i.row() for i in self.table.selectedIndexes()}
        if not self.data or not rows:
            return
        r = self.data.recordings[self.table.item(min(rows), 0).data(QtCore.Qt.UserRole)]
        z = self.data.record(r)
        if not z or "theta" not in z:
            self.rec_info.setText(f"Recording {r['file']}.npz not found in {self.data.session}")
            return
        t = z["t"] - z["t"][0]
        th = z["theta"] * DEG
        off = r.get("offset_deg") or 0.0
        cut = r.get("new_start_index") is not None
        k1 = int(r.get("new_start_index") or 0)
        k0 = int(r.get("start_index") or 0)
        self.plot.addItem(pg.InfiniteLine(pos=0.0, angle=0, pen=pg.mkPen(MUTED, width=1)))
        self.plot.plot(t, th + off, pen=pg.mkPen(MEASURED, width=1.5, style=QtCore.Qt.DashLine),
                       name="before the fix (recorded)")
        if cut and k1 > 0:
            self.plot.plot(t[:k1 + 1], th[:k1 + 1], pen=pg.mkPen(REMOVED, width=2), name="removed start")
            self.plot.addItem(pg.InfiniteLine(pos=float(t[k1]), angle=90, pen=pg.mkPen(BLUE, width=1,
                                                                                      style=QtCore.Qt.DotLine)))
        self.plot.plot(t[k1:], th[k1:], pen=pg.mkPen(BLUE, width=2), name="after the fix (used)")
        if cut and k1 > 0:
            self.plot.setXRange(max(0.0, float(t[k0]) - 1.0), min(float(t[-1]), float(t[k1]) + 6.0), padding=0.02)
        else:
            self.plot.autoRange()
        txt = (f"<b>{r['file']}</b> ({r.get('split')}, {r.get('kind')}) · offset {off:+.3f}° from "
               f"{r.get('offset_source')} · swing zero {_f(r.get('check_deg'))}° ({r.get('check_source')})")
        if cut:
            txt += (f" · {_f(r.get('removed_s'), '{:.2f}')} s removed ({r.get('cut_reason', 'hand release')}): "
                    f"starts at the first zero crossing, "
                    f"ω = {_f(r.get('omega_start_deg_s'), '{:+.1f}')} °/s")
        if self.data.drifting(r):
            txt += f" · <span style='color:#7a4a00'>zero drift {r['drift_deg']:+.2f}° (not corrected)</span>"
        self.rec_info.setText(txt)


class FixWindow(QtWidgets.QMainWindow):
    def __init__(self, roots: Path | Sequence[Path]):
        super().__init__()
        self.setWindowTitle("Fixed recordings")
        self.setCentralWidget(FixViewer(roots))
        self.resize(1500, 900)
