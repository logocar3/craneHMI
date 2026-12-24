"""Interactive viewer for identification results (``<data folder>/results/<name>_<time>/results.json`` +
``predictions.npz``; the synthetic benchmark in ``results/synthetic_<time>``).

Used as the *Results* tab of the operator GUI and standalone (``python results_gui.py [folder]``).
It reads only what ``analyze.py`` saved, so it opens lab, rehearsal and synthetic results alike.

Left: the model table (RMSE per split; tick a model to plot it). Right, one tab each:

* Predictions   - measured vs. recursively predicted angle of one record, residual, trolley position
                  (measured and servo reference), acceleration (measured model input and commanded)
* Damping laws  - learned damping coefficient rho_d(|omega|) (or d(omega) = rho_d * omega)
* Memberships   - triangular memberships, local damping values and sensitivity I_j of one model
* RMSE vs K     - membership count and knot learning (validation / test, mean +- std over records)
* Per record    - RMSE of every record of a split for the ticked models (spread over repetitions)

Colours follow the model (fixed order, never cycled); PI-TS models use one blue ramp over K, with
dashed lines for fixed knots and solid lines for learned knots; measured data are neutral grey.
Right-click a plot to export it (PNG/SVG/CSV) or reset the view.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets
from .plot_popout import enable as _enable_plot_popout
from .identify import INERTIA_SUFFIX, split_lfit, variant_label

_enable_plot_popout()   # 'Open in a new window' in the right-click menu of every plot

DEG = 180.0 / math.pi
MEASURED = "#7a7a7a"
MUTED = "#6b6b6b"
INK = "#1f1f1f"
# validated categorical slots (same as plots.py): blue, orange, aqua, yellow, magenta, green, violet, red
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac",
                                                          "#008a17", "#6a4ce2", "#ec4647")
K_RAMP = ["#9cc4f3", "#5f9fea", "#257de0", "#1a5aa8", "#0e3a73", "#08264d"]
BASE_MODELS = {   # name: (label, colour, Qt pen style)
    "oracle_exact": ("Exact PI-TS (oracle)", GREEN, QtCore.Qt.DashLine),
    "oracle_local": ("Local small-angle (oracle d0)", MAGENTA, QtCore.Qt.DotLine),
    "local_logdec": ("Local, log-decrement d0", MAGENTA, QtCore.Qt.DotLine),
    "local_fitted": ("Local, fitted d", ORANGE, QtCore.Qt.DashDotLine),
    "nonlinear_const": ("Nonlinear, constant d", YELLOW, QtCore.Qt.DashLine),
    "parametric": ("Nonlinear, parametric friction", VIOLET, QtCore.Qt.DashDotDotLine),
}
SPLITS = (("id", "ID"), ("val", "Validation"), ("test", "Test"))
KIND_TXT = {"free_decay": "free decay", "multisine": "multisine", "pulse": "transport pulse", "pump": "resonant pump + free decay"}


# ----------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------
# Prediction tab panels (as the Data tab): key, label, unit, title
PRED_PANELS = (
    ("theta", "θ", "deg", "Swing angle: measured and recursive prediction"),
    ("resid", "Δθ", "deg", "Residual: measured − predicted"),
    ("omega", "ω = θ'", "rad/s", "Angular speed: measured (filtered) and predicted"),
    ("alpha", "θ''", "rad/s²", "Angular acceleration: measured (filtered) and predicted (derivative of ω)"),
    ("s", "s", "m", "Trolley position on the rail (s = 0 at the left end stop)"),
    ("v", "s'", "m/s", "Trolley speed (filtered)"),
    ("a", "a = s''", "m/s²", "Trolley acceleration: measured (model input) and commanded"),
    ("u", "u", "V", "Motor voltage (recorded; not a model input)"))
PRED_DEFAULT = ("theta", "resid", "s", "a")


def start_text(r: dict) -> str:
    """The record's initial state as the models start from it, e.g. 'from θ0 = +0.1°, ω0 = -56.8°/s (released at
    +13.0°, start at the first zero crossing)'. Results written before the start state was stored hold only the
    release angle (under ``theta0_deg``)."""
    if "release_angle_deg" not in r:
        return f"released at {r.get('theta0_deg', 0.0):+.1f}°"
    th0, om0, rel = r["theta0_deg"], r.get("omega0_deg_s", 0.0), r["release_angle_deg"]
    if r.get("start") == "moving":
        return (f"start in motion θ0 = {th0:+.1f}°, ω0 = {om0:+.1f}°/s"
                + (f" (released at {rel:+.1f}°)" if abs(rel - th0) > 0.05 else ""))
    return f"from rest at θ0 = {th0:+.1f}°"


def _ramp(n: int) -> list[str]:
    """n colours along the blue ramp (light -> dark), interpolated when n exceeds the ramp."""
    if n <= len(K_RAMP):
        idx = np.linspace(0, len(K_RAMP) - 1, n).round().astype(int) if n > 1 else [2]
        return [K_RAMP[i] for i in idx]
    rgb = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in K_RAMP], dtype=float)
    pos = np.linspace(0, 1, len(K_RAMP))
    out = []
    for x in np.linspace(0, 1, n):
        out.append("#" + "".join(f"{int(round(np.interp(x, pos, rgb[:, k]))):02x}" for k in range(3)))
    return out


class Results:
    """One saved identification: results.json, predictions.npz and the derived lookups."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.res: dict[str, Any] = json.loads((self.folder / "results.json").read_text(encoding="utf-8"))
        npz = self.folder / "predictions.npz"
        self.pred = dict(np.load(npz)) if npz.is_file() else {}
        self.cfg = self.res["config"]
        self.K_list = [int(k) for k in self.cfg["K_list"]]
        self.selected_K = self.res.get("selection", {}).get("K")
        self.selected_H = self.res.get("nn_selection", {}).get("H")
        self.records = self.res["records"]
        self.synthetic = bool(self.cfg.get("synthetic"))
        self.models = self.res["models"]
        self.names = self._order(list(self.models))
        k_colors = dict(zip(self.K_list, _ramp(len(self.K_list))))
        self.style: dict[str, tuple[str, str, Any, float]] = {}
        for n in self.names:
            base, lfit = split_lfit(n)
            if lfit:            # length fine-tuned: the colour of its model, dotted, labelled with the length
                continue
            if n in BASE_MODELS:
                label, color, style = BASE_MODELS[n]
                self.style[n] = (label, color, style, 2.0)
            elif n.startswith("nn_H"):
                H = int(n.split("H")[-1])
                chosen = H == self.selected_H
                label = f"Neural net, H={H}" + (" (selected)" if chosen else "")
                self.style[n] = (label, RED, QtCore.Qt.SolidLine if chosen else QtCore.Qt.DashDotLine,
                                 2.4 if chosen else 1.6)
            elif n.startswith("tsnf_"):
                K = int(n.split("K")[-1])
                learned = n.startswith("tsnf_learned")
                label = f"PI-TS {'learned' if learned else 'fixed'}, K={K}"
                if learned and K == self.selected_K:
                    label += " (selected)"
                self.style[n] = (label, k_colors.get(K, BLUE), QtCore.Qt.SolidLine if learned else QtCore.Qt.DashLine,
                                 2.6 if learned and K == self.selected_K else 1.8)
            else:
                self.style[n] = (n, MUTED, QtCore.Qt.SolidLine, 1.5)
        for n in self.names:
            base, lfit = split_lfit(n)
            if lfit:
                label, color, _, width = self.style.get(base, (base, MUTED, None, 1.5))
                self.style[n] = (label.replace(" (selected)", "") + variant_label(n, self.models[n]), color,
                                 QtCore.Qt.DashDotDotLine if n.endswith(INERTIA_SUFFIX) else QtCore.Qt.DotLine,
                                 max(width, 2.0))
        self.rmse = {n: {row["name"]: row for row in self.models[n].get("per_record", [])} for n in self.names}
        self._peak_id = None
        self._pos_cache: dict[str, dict] = {}
        self._sig_cache: dict[tuple[str, str], Any] = {}

    @staticmethod
    def _order(names: list[str]) -> list[str]:
        def key(n):
            base, lfit = split_lfit(n)
            if lfit:
                k = key(base)
                return (k[0], k[1], k[2] + 0.5)
            if n in BASE_MODELS:
                return (0, list(BASE_MODELS).index(n), 0)
            if n.startswith("nn_H"):
                return (0.5, 0, int(n.split("H")[-1]))
            if n.startswith("tsnf_fixed"):
                return (1, 0, int(n.split("K")[-1]))
            if n.startswith("tsnf_learned"):
                return (2, 0, int(n.split("K")[-1]))
            return (3, 0, 0)
        return sorted(names, key=key)

    # -- records -----------------------------------------------------------------------------------
    def dt(self, rec: dict) -> float:
        return float(rec["duration_s"]) / max(int(rec["n"]), 1)

    def measured(self, name: str):
        return self.pred.get(f"measured|{name}")

    def acc(self, name: str):
        return self.pred.get(f"acc|{name}")

    def prediction(self, model: str, name: str):
        return self.pred.get(f"{model}|{name}")

    def model_signal(self, model: str, rec: dict, key: str):
        """Predicted angular speed ("omega") or acceleration ("alpha", its time derivative) of a model; None for
        results saved before the speeds were."""
        om = self.pred.get(f"{model}~omega|{rec['name']}")
        if om is None or key == "omega":
            return om
        return np.gradient(om, self.dt(rec)) if len(om) > 2 else None

    def signal(self, rec: dict, key: str):
        """Measured signal of a record: "omega", "alpha" (filtered derivatives of the angle), "v" (filtered cart
        speed), "u" (motor voltage). Saved with the results (filtered over the whole recording); for older results
        filtered here with the run's filters, and the voltage read from the recording."""
        name = rec["name"]
        ck = (name, key)
        if ck in self._sig_cache:
            return self._sig_cache[ck]
        x = self.pred.get(f"{ {'omega': 'omega', 'alpha': 'alpha', 'v': 'vel', 'u': 'volts'}[key]}|{name}")
        if x is None:
            from .filters import derivatives, pick
            filt = self.res.get("config", {}).get("filter")
            dt = self.dt(rec)
            if key in ("omega", "alpha"):
                y = self.measured(name)
                if y is not None and len(y) >= 7:
                    x = derivatives(y, dt, pick(filt, "theta"))[1 if key == "omega" else 2]
            elif key == "v":
                s = self.position(rec).get("s")
                if s is not None and len(s) >= 7:
                    x = derivatives(s, dt, pick(filt, "s"))[1]
            else:
                x = self.position(rec).get("u")
        self._sig_cache[ck] = x
        return x

    def position(self, rec: dict) -> dict[str, Any]:
        """Trolley position of a record: {'s', 's_ref', 'a_ref', 'source'} (arrays may be None).

        Saved results contain it since the position was added to predictions.npz; for older results
        it is read from the original recording (meta.file, cut at the release instant), and for
        synthetic records without it, integrated twice from the acceleration (start at rest, s = 0).
        """
        name = rec["name"]
        if name in self._pos_cache:
            return self._pos_cache[name]
        out = {"s": self.pred.get(f"pos|{name}"), "s_ref": self.pred.get(f"posref|{name}"),
               "a_ref": self.pred.get(f"accref|{name}"), "u": self.pred.get(f"volts|{name}"),
               "source": "saved results"}
        if out["s"] is None:
            out.update(self._position_from_recording(rec) or {})
        elif out["u"] is None:              # results saved before the voltage was: from the recording
            out["u"] = (self._position_from_recording(rec) or {}).get("u")
        if out["s"] is None and self.acc(name) is not None and self.synthetic:
            a, dt = self.acc(name), self.dt(rec)
            v = np.concatenate([[0.0], np.cumsum(0.5 * (a[1:] + a[:-1]) * dt)])
            out.update(s=np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * dt)]),
                       source="integrated from the acceleration")
        self._pos_cache[name] = out
        return out

    def _position_from_recording(self, rec: dict) -> dict | None:
        from .hw import IGOR_ROOT
        meta = rec.get("meta", {})
        f, t_rel = meta.get("file"), meta.get("release_t")
        y = self.measured(rec["name"])
        if not f or t_rel is None or y is None:
            return None
        path = Path(f)
        for cand in ([path] if path.is_absolute() else [IGOR_ROOT / path, self.folder / path]):
            cand = cand.with_suffix(".npz")
            if cand.is_file():
                try:
                    z = np.load(cand)
                    t = np.asarray(z["t"], dtype=float)
                    grid = float(t_rel) + np.arange(len(y)) * self.dt(rec)
                    out = {"source": f"recording {cand.name}"}
                    for key, dst in (("s", "s"), ("s_ref", "s_ref"), ("a_ref", "a_ref"), ("volts", "u")):
                        out[dst] = np.interp(grid, t, np.asarray(z[key], dtype=float)) if key in z.files else None
                    return out
                except Exception:   # noqa: BLE001 - display only
                    return None
        return None

    def peak_id_speed(self) -> float | None:
        """Largest |omega| of the identification records (smoothed derivative of the measured angle)."""
        if self._peak_id is None:
            from scipy.signal import savgol_filter
            peak = 0.0
            for r in self.records:
                y = self.measured(r["name"])
                if r["split"] != "id" or y is None or len(y) < 25:
                    continue
                peak = max(peak, float(np.max(np.abs(savgol_filter(y, 21, 3, deriv=1, delta=self.dt(r))))))
            self._peak_id = peak or float("nan")
        return None if not math.isfinite(self._peak_id) else self._peak_id

    # -- damping laws ------------------------------------------------------------------------------
    def law(self, name: str):
        """(Law, p) rebuilt with the identification code, or (None, None) when the model has no law."""
        from .identify import law_from_result
        from .model import OracleLaw
        m = self.models[name]
        if name == "oracle_exact":
            return OracleLaw(), np.zeros(0)
        law = law_from_result(m, self.cfg)
        return (law, np.asarray(m["p"], dtype=float)) if law is not None else (None, None)

    def rho(self, name: str, z: np.ndarray):
        law, p = self.law(name)
        if law is None:
            return None
        if name == "oracle_exact":
            return law.rho_exact(z)
        return law.rho(np.atleast_2d(p), z)[0]

    def provenance(self) -> tuple[list[str], list[str]]:
        """(backends, recording folders) of the records; empty for the synthetic benchmark."""
        if self.synthetic:
            return [], []
        backends, folders = set(), set()
        for r in self.records:
            meta = r.get("meta", {})
            backends.add(str(meta.get("backend") or "unknown"))
            if meta.get("file"):
                folders.add(str(Path(meta["file"]).parent))
        return sorted(backends), sorted(folders)

    def banner(self) -> tuple[str, str] | None:
        """(html, kind) warning for results that are not laboratory measurements, else None."""
        if self.synthetic:
            return ("<b>Synthetic benchmark</b> (manuscript Section V): records generated from the hidden damping "
                    "law, not measurements.", "info")
        backends, folders = self.provenance()
        where = ", ".join(folders) or "unknown folder"
        if backends == ["pokeys"]:
            return None
        if backends == ["sim"] or self.res.get("calibration", {}).get("simulated"):
            return (f"<b>SIMULATED DATA - not laboratory results.</b> All {len(self.records)} records come from the "
                    f"simulator (backend 'sim', {where}). Record the campaign on the rig (backend 'pokeys') and run "
                    f"the identification with backend 'pokeys' to get laboratory results.", "warn")
        return (f"<b>Mixed data</b>: records from backends {', '.join(backends)} ({where}).", "warn")

    def summary_text(self) -> str:
        cal = self.res.get("calibration", {})
        n = {s: sum(r["split"] == s for r in self.records) for s, _ in SPLITS}
        parts = [f"<b>{self.folder.name}</b>"]
        if self.synthetic:
            parts.append("synthetic benchmark")
        elif cal.get("simulated"):
            parts.append("<span style='color:#a35a00'><b>simulated rehearsal data</b></span>")
        parts.append(f"{len(self.records)} records ({n['id']} ID / {n['val']} val / {n['test']} test)")
        backends, folders = self.provenance()
        if folders:
            parts.append(f"data: {', '.join(folders)} (backend {', '.join(backends)})")
        parts.append(f"l = {float(cal.get('l_eff', self.cfg['l'])):.4f} m")
        parts.append(f"Ω = {float(self.res['Omega']):.2f} rad/s")
        sel = self.res.get("selection", {})
        if sel:
            parts.append(f"selected K = {sel['K']} (validation minimum at K = {sel['argmin_K']})")
        if self.selected_H is not None:
            parts.append(f"selected network H = {self.selected_H}")
        if not self.pred:
            parts.append("<span style='color:#7a0000'>predictions.npz missing</span>")
        return " · ".join(parts)


# ----------------------------------------------------------------------------------------------
# Widgets
# ----------------------------------------------------------------------------------------------
def _pen(style_entry, width=None):
    _, color, qstyle, w = style_entry
    return pg.mkPen(color, width=width or w, style=qstyle)


def _plot(title: str = "", left: str = "", bottom: str = "") -> pg.PlotWidget:
    w = pg.PlotWidget(title=title)
    w.showGrid(x=True, y=True, alpha=0.15)
    for ax in ("left", "bottom"):
        w.getAxis(ax).enableAutoSIPrefix(False)     # keep the physical units, no "(x0.001)" rescaling
    if left:
        w.setLabel("left", left)
    if bottom:
        w.setLabel("bottom", bottom)
    return w


def _symbol(name: str) -> str:
    """Marker shape per model family (secondary encoding next to colour)."""
    name = split_lfit(name)[0]
    if name.startswith("tsnf_fixed"):
        return "s"
    if name.startswith("tsnf_learned"):
        return "o"
    if name.startswith("nn_H"):
        return "h"
    return {"oracle_exact": "star", "oracle_local": "t", "local_logdec": "t", "local_fitted": "t1",
            "nonlinear_const": "d", "parametric": "p"}.get(name, "o")


def _swatch(color: str, qstyle) -> QtGui.QIcon:
    pm = QtGui.QPixmap(28, 12)
    pm.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(pm)
    pen = QtGui.QPen(QtGui.QColor(color), 3)
    pen.setStyle(qstyle)
    p.setPen(pen)
    p.drawLine(1, 6, 27, 6)
    p.end()
    return QtGui.QIcon(pm)


def default_roots() -> list[Path]:
    """Where analyze.py writes: <data folder>/results/<name>_<time> below data/runs, and results/ (synthetic)."""
    from .hw import IGOR_ROOT
    return [IGOR_ROOT / "data" / "runs", IGOR_ROOT / "results"]


def record_folders(results_json: Path) -> set[str]:
    """Names of the recording folders an identification used (results.json: meta.file of its records;
    joint_results.json: their session)."""
    try:
        res = json.loads(results_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    out = set()
    for r in res.get("records", []):
        if r.get("meta", {}).get("file"):
            out.add(Path(r["meta"]["file"]).parent.name)
        if r.get("session"):                 # joint_results.json
            out.add(str(r["session"]))
    return out


def results_for(folder: Path, roots: Sequence[Path]) -> list[Path]:
    """Result folders that belong to the data folder ``folder``: those below it, and those elsewhere below
    ``roots`` made from its recordings (an analysis of several sessions is written to their common parent,
    e.g. data/runs/results/lab_fix, not into each session)."""
    folder = Path(folder)
    out = {p.parent for p in folder.rglob("results.json")} if folder.is_dir() else set()
    for r in roots:
        for p in (Path(r).rglob("results.json") if Path(r).is_dir() else []):
            if p.parent not in out and folder.name in record_folders(p):
                out.add(p.parent)
    return sorted(out, key=lambda f: (f / "results.json").stat().st_mtime, reverse=True)


class ResultsViewer(QtWidgets.QWidget):
    """Browse the result folders below ``root`` (one folder or several) and plot the identified models."""

    def __init__(self, root: Path | Sequence[Path], initial: Path | None = None, parent=None):
        super().__init__(parent)
        pg.setConfigOptions(antialias=True, background="w", foreground="#404040")
        self.roots = [Path(r) for r in ([root] if isinstance(root, (str, Path)) else root)]
        self.root = self.roots[0]
        self.data: Results | None = None
        self._busy = False
        lay = QtWidgets.QVBoxLayout(self)

        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("Results"))
        self.folder = QtWidgets.QComboBox()
        self.folder.setMinimumWidth(260)
        self.folder.setToolTip("Result folders (containing results.json) below "
                               + ", ".join(str(r) for r in self.roots))
        self.folder.currentIndexChanged.connect(self._folder_changed)
        top.addWidget(self.folder, 1)
        b = QtWidgets.QPushButton("Browse…")
        b.clicked.connect(self._browse)
        top.addWidget(b)
        b = QtWidgets.QPushButton("Reload")
        b.setToolTip("Rescan the results folder and reload the selected results")
        b.clicked.connect(lambda: self.rescan(self.data.folder if self.data else None))
        top.addWidget(b)
        lay.addLayout(top)
        self.info = QtWidgets.QLabel("No results loaded")
        self.info.setWordWrap(True)
        self.info.setTextFormat(QtCore.Qt.RichText)
        lay.addWidget(self.info)
        self.banner = QtWidgets.QLabel("")
        self.banner.setWordWrap(True)
        self.banner.setTextFormat(QtCore.Qt.RichText)
        self.banner.setVisible(False)
        lay.addWidget(self.banner)

        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        lay.addWidget(split, 1)
        left = QtWidgets.QWidget()
        ll = QtWidgets.QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        hint = QtWidgets.QLabel("Models (tick to plot). Angle RMSE in degrees, mean ± std over records; hover a "
                                "value for min/max and the 95 % CI, a model name for its fitted law.")
        hint.setWordWrap(True)
        ll.addWidget(hint)
        self.table = QtWidgets.QTableWidget()
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        self.table.itemChanged.connect(self._table_changed)
        ll.addWidget(self.table, 1)
        row = QtWidgets.QHBoxLayout()
        for text, fn in (("Default", self._check_default), ("PI-TS learned", lambda: self._check_prefix("tsnf_learned")),
                         ("PI-TS fixed", lambda: self._check_prefix("tsnf_fixed")),
                         ("Neural nets", lambda: self._check_prefix("nn_H")), ("None", lambda: self._check_prefix(""))):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        ll.addLayout(row)
        split.addWidget(left)

        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self._tab_predictions(), "Predictions")
        self.tabs.addTab(self._tab_laws(), "Damping laws")
        self.tabs.addTab(self._tab_memberships(), "Memberships")
        self.tabs.addTab(self._tab_rmse_k(), "RMSE vs K")
        self.tabs.addTab(self._tab_records(), "Per record")
        self.tabs.currentChanged.connect(lambda _: self.redraw())
        split.addWidget(self.tabs)
        split.setSizes([620, 980])
        self.rescan(initial)

    # ------------------------------------------------------------------ tabs
    def _tab_predictions(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        row = QtWidgets.QHBoxLayout()
        b_prev, b_next = QtWidgets.QPushButton("◀"), QtWidgets.QPushButton("▶")
        b_prev.setMaximumWidth(36)
        b_next.setMaximumWidth(36)
        self.rec_combo = QtWidgets.QComboBox()
        self.rec_combo.currentIndexChanged.connect(lambda _: self.redraw())
        b_prev.clicked.connect(lambda: self.rec_combo.setCurrentIndex(max(0, self.rec_combo.currentIndex() - 1)))
        b_next.clicked.connect(lambda: self.rec_combo.setCurrentIndex(
            min(self.rec_combo.count() - 1, self.rec_combo.currentIndex() + 1)))
        row.addWidget(QtWidgets.QLabel("Record"))
        row.addWidget(b_prev)
        row.addWidget(self.rec_combo, 1)
        row.addWidget(b_next)
        self.rec_split = QtWidgets.QComboBox()
        self.rec_split.addItems(["all splits", "ID", "Validation", "Test"])
        self.rec_split.currentIndexChanged.connect(self._fill_records)
        row.addWidget(self.rec_split)
        lay.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Show:"))
        self.pred_plots: dict[str, pg.PlotWidget] = {}
        self.pred_checks: dict[str, QtWidgets.QCheckBox] = {}
        vs = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        for key, lab, unit, title in PRED_PANELS:
            p = _plot(title, f"{lab} ({unit})")
            self.pred_plots[key] = p
            vs.addWidget(p)
            cb = QtWidgets.QCheckBox(f"{lab} [{unit}]")
            cb.setChecked(key in PRED_DEFAULT)
            cb.toggled.connect(self._apply_pred_panels)
            self.pred_checks[key] = cb
            row.addWidget(cb)
        row.addStretch(1)
        lay.addLayout(row)
        P = self.pred_plots
        self.p_theta, self.p_res, self.p_pos, self.p_acc = P["theta"], P["resid"], P["s"], P["a"]
        for key, p in P.items():
            if key != "theta":
                p.setXLink(self.p_theta)
        self.p_theta.addLegend(offset=(-10, 10))
        self.p_pos.addLegend(offset=(-10, 5))
        self.p_acc.addLegend(offset=(-10, 5))
        vs.setSizes([440 if key == "theta" else 200 for key in P])
        lay.addWidget(vs, 1)
        self._apply_pred_panels()
        self.cursor_label = QtWidgets.QLabel(" ")
        self.cursor_label.setTextFormat(QtCore.Qt.RichText)
        lay.addWidget(self.cursor_label)
        self.vline = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen("#b0b0b0", width=1))
        self.p_theta.addItem(self.vline, ignoreBounds=True)
        self.p_theta.scene().sigMouseMoved.connect(self._mouse_moved)
        return w

    def _apply_pred_panels(self, *_):
        """Show the ticked panels; the time axis is labelled on the lowest one."""
        shown = [k for k, _l, _u, _t in PRED_PANELS if self.pred_checks[k].isChecked()]
        for key, p in self.pred_plots.items():
            p.setVisible(key in shown)
            p.setLabel("bottom", "Time after release (s)" if shown and key == shown[-1] else "")

    def _tab_laws(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        row = QtWidgets.QHBoxLayout()
        self.law_mode = QtWidgets.QComboBox()
        self.law_mode.addItems(["coefficient ρ_d(|ω|)  [1/s]", "damping term d(ω) = ρ_d(|ω|)·ω  [rad/s²]"])
        self.law_mode.currentIndexChanged.connect(lambda _: self.redraw())
        row.addWidget(QtWidgets.QLabel("Show"))
        row.addWidget(self.law_mode)
        row.addStretch(1)
        lay.addLayout(row)
        self.p_law = _plot("Identified damping laws (ticked models)", "ρ_d (1/s)", "Angular-speed magnitude |ω| (rad/s)")
        self.p_law.addLegend(offset=(-10, 10))
        lay.addWidget(self.p_law, 1)
        note = QtWidgets.QLabel("Dotted line: largest angular speed in the identification records; beyond it the "
                                "curve is an extrapolation. Dashed line: Ω (end of the membership domain).")
        note.setWordWrap(True)
        lay.addWidget(note)
        return w

    def _tab_memberships(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        row = QtWidgets.QHBoxLayout()
        self.mf_model = QtWidgets.QComboBox()
        self.mf_model.currentIndexChanged.connect(lambda _: self.redraw())
        row.addWidget(QtWidgets.QLabel("Model"))
        row.addWidget(self.mf_model, 1)
        lay.addLayout(row)
        h = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        vs = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.p_mf = _plot("Triangular damping memberships μ_j(|ω|)", "grade")
        self.p_eta = _plot("Local damping values η_j at the knots ξ_j (the interpolant ρ_d)", "η (1/s)")
        self.p_sens = _plot("Sensitivity indicator I_j (eq. 26): how strongly the data constrain η_j", "I_j",
                            "Angular-speed magnitude |ω| (rad/s)")
        self.p_eta.setXLink(self.p_mf)
        for p in (self.p_mf, self.p_eta, self.p_sens):
            vs.addWidget(p)
        h.addWidget(vs)
        self.mf_table = QtWidgets.QTableWidget()
        self.mf_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.mf_table.verticalHeader().setVisible(False)
        h.addWidget(self.mf_table)
        h.setSizes([800, 280])
        lay.addWidget(h, 1)
        return w

    def _tab_rmse_k(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        self.p_k = _plot("Mean measured angle RMSE vs. membership count (bars: ± std over records)",
                         "RMSE (deg)", "Number of damping memberships K")
        self.p_k.addLegend(offset=(-10, 10))
        lay.addWidget(self.p_k, 1)
        return w

    def _tab_records(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        row = QtWidgets.QHBoxLayout()
        self.pr_split = QtWidgets.QComboBox()
        self.pr_split.addItems(["Test", "Validation", "ID"])
        self.pr_split.currentIndexChanged.connect(lambda _: self.redraw())
        row.addWidget(QtWidgets.QLabel("Split"))
        row.addWidget(self.pr_split)
        row.addWidget(QtWidgets.QLabel("Hover a dot for its record and value; repetitions of one experiment "
                                       "sit next to each other."))
        row.addStretch(1)
        lay.addLayout(row)
        self.p_rec = _plot("Recursive angle RMSE per record (ticked models)", "RMSE (deg)")
        self.p_rec.addLegend(offset=(-10, 10))
        lay.addWidget(self.p_rec, 1)
        return w

    # ------------------------------------------------------------------ loading
    def rescan(self, select: Path | None = None, newest: bool = False):
        """Refresh the folder list; open ``select``, else the newest results (``newest`` or nothing loaded yet),
        else keep the current folder."""
        folders = sorted({p.parent for r in self.roots if r.is_dir() for p in r.rglob("results.json")})
        if select is not None and Path(select).is_dir() and Path(select) not in folders:
            folders.append(Path(select))
        current = Path(select) if select else (None if newest else (self.data.folder if self.data else None))
        self.folder.blockSignals(True)
        self.folder.clear()
        for f in folders:
            self.folder.addItem(self._label(f), str(f))
        idx = 0
        if current is not None:
            for i in range(self.folder.count()):
                if Path(self.folder.itemData(i)).resolve() == Path(current).resolve():
                    idx = i
        elif folders:   # newest first by default
            idx = int(np.argmax([(f / "results.json").stat().st_mtime for f in folders]))
        self.folder.blockSignals(False)
        if self.folder.count():
            self.folder.setCurrentIndex(idx)
            self._folder_changed(idx)
        else:
            self.info.setText("No results.json below " + ", ".join(str(r) for r in self.roots)
                              + ". Run an identification first.")

    def add_root(self, root: Path):
        """Also list the results below ``root`` (e.g. a data folder outside the default roots)."""
        root = Path(root)
        if not any(root.resolve() == r.resolve() or r.resolve() in root.resolve().parents for r in self.roots):
            self.roots.append(root)

    def _label(self, folder: Path) -> str:
        for r in self.roots:
            try:
                return str(Path(r.name) / folder.relative_to(r))
            except ValueError:
                continue
        return str(folder)

    def _browse(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder with results.json", str(self.root))
        if path:
            if not (Path(path) / "results.json").is_file():
                found = results_for(Path(path), self.roots)
                if not found:
                    QtWidgets.QMessageBox.warning(self, "Results", f"No results.json in {path} and no identification "
                                                  "below the listed folders uses its recordings.")
                    return
                self.add_root(found[0].parent)
                self.rescan(found[0])
                if len(found) > 1:
                    self.info.setText(self.info.text() + f"<br>{len(found)} results use these recordings: "
                                      + ", ".join(self._label(f) for f in found) + " (choose in the list above).")
                return
            self.rescan(Path(path))

    def _folder_changed(self, idx):
        if idx < 0:
            return
        try:
            self.load(Path(self.folder.itemData(idx)))
        except Exception as error:   # noqa: BLE001 - shown to the user
            self.data = None
            self.info.setText(f"<span style='color:#7a0000'>Could not load: {error}</span>")

    def load(self, folder: Path):
        self.data = d = Results(folder)
        self.info.setText(d.summary_text())
        b = d.banner()
        self.banner.setVisible(b is not None)
        if b is not None:
            bg, fg, border = (("#fff1c2", "#5a3d00", "#f2a600") if b[1] == "warn" else ("#e3effc", "#0e3a73", "#9cc4f3"))
            self.banner.setStyleSheet(f"QLabel {{ background: {bg}; color: {fg}; border: 1px solid {border}; "
                                      f"border-radius: 4px; padding: 6px; }}")
            self.banner.setText(b[0])
        self._busy = True
        cols = ["Model", "Param."] + [lab for _, lab in SPLITS] + (["Test, noise-free"] if d.synthetic else [])
        self.table.clear()
        self.table.setColumnCount(len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        self.table.setRowCount(len(d.names))
        for i, n in enumerate(d.names):
            m = d.models[n]
            label, color, qstyle, _ = d.style[n]
            it = QtWidgets.QTableWidgetItem(label)
            it.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.Unchecked)
            it.setIcon(_swatch(color, qstyle))
            it.setData(QtCore.Qt.UserRole, n)
            it.setToolTip(self._law_tooltip(n))
            if n == f"tsnf_learned_K{d.selected_K}":
                f = it.font()
                f.setBold(True)
                it.setFont(f)
            self.table.setItem(i, 0, it)
            cells = [(str(m.get("n_params", "")), "number of fitted parameters")]
            for s, lab in SPLITS:
                x = m.get("split", {}).get(s)
                cells.append((f"{x['mean']:.3f} ± {x['std']:.3f}", self._split_tip(lab, x)) if x else ("–", ""))
            if d.synthetic:
                x = m.get("split", {}).get("test_true")
                cells.append((f"{x['mean']:.5f}", "test RMSE against the noise-free angle") if x else ("–", ""))
            for j, (c, tip) in enumerate(cells, start=1):
                item = QtWidgets.QTableWidgetItem(c)
                item.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
                item.setFlags(QtCore.Qt.ItemIsEnabled)
                item.setToolTip(tip)
                self.table.setItem(i, j, item)
        self.table.resizeColumnsToContents()
        self._busy = False
        self.mf_model.blockSignals(True)
        self.mf_model.clear()
        for n in d.names:
            if "xi" in d.models[n].get("law", {}):
                self.mf_model.addItem(d.style[n][0], n)
        sel = f"tsnf_learned_K{d.selected_K}"
        i = self.mf_model.findData(sel)
        self.mf_model.setCurrentIndex(max(i, 0))
        self.mf_model.blockSignals(False)
        self._fill_records()
        self._check_default()

    @staticmethod
    def _split_tip(label: str, x: dict) -> str:
        tip = (f"<b>{label}</b>: mean {x['mean']:.4f}°, std {x['std']:.4f}° over {x.get('n', '?')} records<br>"
               f"min {x.get('min', float('nan')):.4f}°, max {x.get('max', float('nan')):.4f}°")
        lo, hi = x.get("ci95_low"), x.get("ci95_high")
        if lo is not None and hi is not None and math.isfinite(lo) and math.isfinite(hi):
            tip += f"<br>95 % CI of the mean: [{lo:.4f}, {hi:.4f}]°"
        return tip

    def _law_tooltip(self, n: str) -> str:
        d = self.data
        m = d.models[n]
        law = m.get("law", {})
        lines = [f"<b>{d.style[n][0]}</b>", f"<i>{n}</i>"]
        if "xi" in law:
            lines.append("ξ = " + ", ".join(f"{x:.3f}" for x in law["xi"]) + " rad/s")
            lines.append("η = " + ", ".join(f"{x:.4f}" for x in law["eta"]) + " 1/s")
            if law.get("slope"):
                lines.append("s = " + ", ".join(f"{x:.4f}" for x in law["slope"]) + " (local slopes, linear rules)")
            if "sigma" in law:
                lines.append("σ = " + ", ".join(f"{x:.3f}" for x in law["sigma"]) + " rad/s (Gaussian, "
                             + ("fitted)" if law.get("learn_width") else "from the input range)"))
        elif "beta_v" in law:
            lines.append(f"β_v = {law['beta_v']:.4g} 1/s, β_q = {law['beta_q']:.4g} 1/rad, "
                         f"β_c = {law['beta_c']:.4g} rad/s², ε = {law['epsilon']:.4g} rad/s")
        elif "w1" in law and law.get("layers", 1) == 2:
            lines.append(f"two hidden layers of H = {law['H']} tanh units, {m.get('n_params', '?')} parameters; "
                         f"ρ_d = d_min + (d_max − d_min)·sig(b3 + w3·tanh(W2·tanh(w1·|ω|/Ω + b1) + b2))")
        elif "w1" in law:
            lines.append(f"one hidden layer, H = {law['H']} tanh units, {m.get('n_params', '?')} parameters; "
                         f"ρ_d = d_min + (d_max − d_min)·sig(b2 + Σ w2·tanh(w1·|ω|/Ω + b1))")
        elif "d" in law:
            lines.append(f"d = {law['d']:.5f} 1/s")
        fit = m.get("fit", {})
        if fit:
            lines.append(f"objective {fit.get('objective', float('nan')):.5g}, {fit.get('iterations', '?')} iterations, "
                         f"{fit.get('seconds', 0):.1f} s")
        return "<br>".join(lines)

    def _fill_records(self, *_):
        d = self.data
        if d is None:
            return
        want = {0: None, 1: "id", 2: "val", 3: "test"}[self.rec_split.currentIndex()]
        prev = self.rec_combo.currentData()
        self.rec_combo.blockSignals(True)
        self.rec_combo.clear()
        tag = dict(SPLITS)
        for r in d.records:
            if want and r["split"] != want:
                continue
            kind = KIND_TXT.get(r.get("kind", ""), r.get("kind", ""))
            self.rec_combo.addItem(f"[{tag.get(r['split'], r['split'])}] {r['name']}  —  {kind}, {start_text(r)}",
                                   r["name"])
        i = self.rec_combo.findData(prev)
        if i < 0:   # default: first test record
            i = next((k for k in range(self.rec_combo.count())
                      if self.rec_combo.itemText(k).startswith("[Test]")), 0)
        self.rec_combo.setCurrentIndex(i)
        self.rec_combo.blockSignals(False)
        self.redraw()

    # ------------------------------------------------------------------ model selection
    def checked(self) -> list[str]:
        out = []
        for i in range(self.table.rowCount()):
            it = self.table.item(i, 0)
            if it is not None and it.checkState() == QtCore.Qt.Checked:
                out.append(it.data(QtCore.Qt.UserRole))
        return out

    def set_checked(self, names):
        names = set(names)
        self._busy = True
        for i in range(self.table.rowCount()):
            it = self.table.item(i, 0)
            it.setCheckState(QtCore.Qt.Checked if it.data(QtCore.Qt.UserRole) in names else QtCore.Qt.Unchecked)
        self._busy = False
        self.redraw()

    def _check_default(self):
        d = self.data
        if d is None:
            return
        want = ["oracle_exact", "local_fitted", "parametric"]
        if d.selected_K:
            want += [f"tsnf_learned_K{d.selected_K}", f"tsnf_fixed_K{d.selected_K}"]
        if d.selected_H is not None:
            want.append(f"nn_H{d.selected_H}")
        self.set_checked([n for n in want if n in d.models])

    def _check_prefix(self, prefix: str):
        if self.data is None:
            return
        self.set_checked([n for n in self.data.names if prefix and n.startswith(prefix)])

    def _table_changed(self, item):
        if not self._busy and item.column() == 0:
            self.redraw()

    # ------------------------------------------------------------------ drawing
    def redraw(self):
        if self.data is None or self._busy:
            return
        tab = self.tabs.currentIndex()
        [self._draw_predictions, self._draw_laws, self._draw_memberships, self._draw_rmse_k, self._draw_records][tab]()

    def _draw_predictions(self):
        d = self.data
        for p in self.pred_plots.values():
            p.clear()
            if p.plotItem.legend:
                p.plotItem.legend.clear()
        self.p_theta.addItem(self.vline, ignoreBounds=True)
        self._pos = None
        name = self.rec_combo.currentData()
        rec = next((r for r in d.records if r["name"] == name), None)
        self._curves = []
        if rec is None:
            return
        y = d.measured(name)
        if y is None:
            self.cursor_label.setText("predictions.npz has no data for this record")
            return
        t = np.arange(len(y)) * d.dt(rec)
        self._t = t
        self.p_theta.plot(t, y * DEG, pen=pg.mkPen(MEASURED, width=1.5), name="measured")
        self._curves.append(("measured", MEASURED, y * DEG))
        for n in self.checked():
            yh = d.prediction(n, name)
            if yh is None:
                continue
            rm = d.rmse.get(n, {}).get(name, {}).get("rmse_meas_deg")
            label = d.style[n][0] + (f"  ({rm:.3f}°)" if rm is not None else "")
            self.p_theta.plot(t, yh * DEG, pen=_pen(d.style[n]), name=label)
            self.p_res.plot(t, (y - yh) * DEG, pen=_pen(d.style[n], width=1.2))
            self._curves.append((d.style[n][0], d.style[n][1], yh * DEG))
        pos = {k: (v[:len(t)] if isinstance(v, np.ndarray) else v) for k, v in d.position(rec).items()}

        def tt(v):     # time axis matching an array that may be shorter than the record
            return t[:len(v)]
        # angular speed and acceleration: measured (filtered) and every ticked model; cart speed, voltage
        missing = []
        for key in ("omega", "alpha"):
            p = self.pred_plots[key]
            x = d.signal(rec, key)
            if x is not None:
                p.plot(tt(x), x[:len(t)], pen=pg.mkPen(MEASURED, width=1.5))
            for n in self.checked():
                xh = d.model_signal(n, rec, key)
                if xh is None:
                    if d.prediction(n, name) is not None and n not in missing:
                        missing.append(n)
                    continue
                p.plot(tt(xh), xh[:len(t)], pen=_pen(d.style[n]))
        titles = {k: ti for k, _l, _u, ti in PRED_PANELS}
        for key in ("omega", "alpha"):
            self.pred_plots[key].setTitle(titles[key] + (" — model speeds not in these results (rerun the analysis)"
                                                         if missing else ""))
        for key in ("v", "u"):
            x = d.signal(rec, key)
            if x is not None:
                self.pred_plots[key].plot(tt(x), x[:len(t)], pen=pg.mkPen(MEASURED, width=1.3))
        if pos.get("s") is not None:
            self._pos = pos["s"]
            self.p_pos.plot(tt(pos["s"]), pos["s"], pen=pg.mkPen(MEASURED, width=1.5), name="measured")
            if pos.get("s_ref") is not None and np.isfinite(pos["s_ref"]).any():
                self.p_pos.plot(tt(pos["s_ref"]), pos["s_ref"],
                                pen=pg.mkPen(ORANGE, width=1.2, style=QtCore.Qt.DashLine), name="reference")
            self.p_pos.setTitle(f"Trolley position on the rail (s = 0 at the left end stop) — {pos['source']}")
        else:
            self.p_pos.setTitle("Trolley position: not available for this record")
        a = d.acc(name)
        if a is not None:
            self.p_acc.plot(t, a, pen=pg.mkPen(MEASURED, width=1.2), name="measured")
        if pos.get("a_ref") is not None and np.isfinite(pos["a_ref"]).any():
            self.p_acc.plot(tt(pos["a_ref"]), pos["a_ref"], pen=pg.mkPen(ORANGE, width=1.2, style=QtCore.Qt.DashLine),
                            name="commanded")
        self.p_res.addItem(pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen("#c2c2c2", width=1)))
        meta = rec.get("meta", {})
        title = f"{rec['name']} — {meta.get('title', '')}"
        if meta.get("release_source"):
            title += f" (release: {meta['release_source']})"
        self.p_theta.setTitle(title)
        self.p_theta.enableAutoRange()

    def _mouse_moved(self, pos):
        if not getattr(self, "_curves", None) or not self.p_theta.sceneBoundingRect().contains(pos):
            return
        x = self.p_theta.plotItem.vb.mapSceneToView(pos).x()
        t = self._t
        if x < t[0] or x > t[-1]:
            return
        k = int(round((x - t[0]) / max(t[1] - t[0], 1e-12))) if len(t) > 1 else 0
        k = min(max(k, 0), len(t) - 1)
        self.vline.setPos(t[k])
        parts = [f"t = {t[k]:.2f} s"]
        if getattr(self, "_pos", None) is not None and k < len(self._pos):
            parts.append(f"s = {self._pos[k]:.3f} m")
        for label, color, yy in self._curves:
            parts.append(f"<span style='color:{color}'>■</span> {label}: {yy[k]:+.3f}°")
        self.cursor_label.setText("&nbsp;&nbsp; ".join(parts))

    def _draw_laws(self):
        d = self.data
        self.p_law.clear()
        if self.p_law.plotItem.legend:
            self.p_law.plotItem.legend.clear()
        peak = d.peak_id_speed()
        Omega = float(d.res["Omega"])
        zmax = max(Omega, peak or 0.0) * 1.05
        z = np.linspace(1e-4, zmax, 700)
        term = self.law_mode.currentIndex() == 1
        self.p_law.setLabel("left", "d(ω) (rad/s²)" if term else "ρ_d (1/s)")
        for n in self.checked():
            r = d.rho(n, z)
            if r is None:
                continue
            self.p_law.plot(z, r * z if term else r, pen=_pen(d.style[n]), name=d.style[n][0])
        if peak:
            self.p_law.addItem(pg.InfiniteLine(pos=peak, angle=90, pen=pg.mkPen(MUTED, width=1, style=QtCore.Qt.DotLine),
                                               label=f"max ID |ω| = {peak:.2f}", labelOpts={"position": 0.55,
                                                                                         "color": MUTED}))
        self.p_law.addItem(pg.InfiniteLine(pos=Omega, angle=90, pen=pg.mkPen(MUTED, width=1, style=QtCore.Qt.DashLine),
                                           label=f"Ω = {Omega:.2f}", labelOpts={"position": 0.45, "color": MUTED}))
        self.p_law.enableAutoRange()

    def _draw_memberships(self):
        d = self.data
        for p in (self.p_mf, self.p_eta, self.p_sens):
            p.clear()
        n = self.mf_model.currentData()
        if not n:
            return
        law, p = d.law(n)
        m = d.models[n]
        xi = np.asarray(m["law"]["xi"])
        eta = np.asarray(m["law"]["eta"])
        K = len(xi)
        # one legend row above the curves (headroom up to 1.3), rebuilt for the column count of this K
        leg = self.p_mf.plotItem.legend
        if leg is not None:
            leg.scene().removeItem(leg) if leg.scene() else None
            self.p_mf.plotItem.legend = None
        self.p_mf.addLegend(offset=(10, 5), colCount=K)
        z = np.linspace(0, law.Omega, 801)
        mu = law.memberships(p, z)
        colors = _ramp(K)
        for j in range(K):
            self.p_mf.plot(z, mu[:, j], pen=pg.mkPen(colors[j], width=2), name=f"μ{j + 1}")
        self.p_eta.plot(xi, eta, pen=pg.mkPen(BLUE, width=2), symbol="o", symbolSize=9, symbolBrush=BLUE,
                        symbolPen=pg.mkPen("w", width=1.5))
        for x in xi:
            self.p_eta.addItem(pg.InfiniteLine(pos=x, angle=90, pen=pg.mkPen("#d9d9d9", width=1)))
        sens = np.asarray(m.get("sensitivity", []), dtype=float)
        if sens.size == K:
            self.p_sens.addItem(pg.BarGraphItem(x=np.arange(1, K + 1), height=sens, width=0.6, brushes=colors,
                                                pens=[pg.mkPen("w", width=2)] * K))
            self.p_sens.getAxis("bottom").setTicks([[(j + 1, f"μ{j + 1}") for j in range(K)]])
            self.p_sens.setLabel("bottom", "membership")
        self.p_mf.setTitle(f"Triangular damping memberships μ_j(|ω|) — {d.style[n][0]}")
        self.mf_table.clear()
        self.mf_table.setColumnCount(4)
        self.mf_table.setHorizontalHeaderLabels(["j", "ξ_j (rad/s)", "η_j (1/s)", "I_j"])
        self.mf_table.setRowCount(K)
        for j in range(K):
            vals = [str(j + 1), f"{xi[j]:.4f}", f"{eta[j]:.4f}", f"{sens[j]:.3g}" if sens.size == K else "–"]
            for c, v in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(v)
                it.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
                self.mf_table.setItem(j, c, it)
        self.mf_table.resizeColumnsToContents()
        for p in (self.p_mf, self.p_eta, self.p_sens):
            p.enableAutoRange()
        self.p_mf.setYRange(-0.03, 1.3)

    def _draw_rmse_k(self):
        d = self.data
        self.p_k.clear()
        if self.p_k.plotItem.legend:
            self.p_k.plotItem.legend.clear()
        Ks = np.array(d.K_list, dtype=float)
        for method, color, symbol in (("fixed", AQUA, "s"), ("learned", BLUE, "o")):
            for split, qstyle in (("val", QtCore.Qt.SolidLine), ("test", QtCore.Qt.DashLine)):
                rows = [d.models.get(f"tsnf_{method}_K{K}", {}).get("split", {}).get(split) for K in d.K_list]
                if not all(rows):
                    continue
                mean = np.array([r["mean"] for r in rows])
                std = np.array([r["std"] for r in rows])
                off = (-0.06 if method == "fixed" else 0.06) + (-0.02 if split == "val" else 0.02)
                label = f"{'Fixed' if method == 'fixed' else 'Learned'} knots, {'validation' if split == 'val' else 'test'}"
                self.p_k.plot(Ks + off, mean, pen=pg.mkPen(color, width=2, style=qstyle), symbol=symbol, symbolSize=9,
                              symbolBrush=color if split == "val" else "w", symbolPen=pg.mkPen(color, width=2),
                              name=label)
                if np.any(std > 0):
                    self.p_k.addItem(pg.ErrorBarItem(x=Ks + off, y=mean, height=2 * std, beam=0.06,
                                                     pen=pg.mkPen(color, width=1)))
                tips = [f"{label}\nK = {K}: {mm:.4f} ± {ss:.4f}°" for K, mm, ss in zip(d.K_list, mean, std)]
                self.p_k.addItem(pg.ScatterPlotItem(x=Ks + off, y=mean, size=16, pen=None, brush=(0, 0, 0, 0),
                                                    hoverable=True, data=tips, tip=lambda x, y, data: data))
        if d.selected_K:
            self.p_k.addItem(pg.InfiniteLine(pos=d.selected_K, angle=90,
                                             pen=pg.mkPen(MUTED, width=1, style=QtCore.Qt.DotLine),
                                             label=f"selected K = {d.selected_K}",
                                             labelOpts={"position": 0.95, "color": MUTED}))
        self.p_k.getAxis("bottom").setTicks([[(K, str(K)) for K in d.K_list]])
        self.p_k.enableAutoRange()

    def _draw_records(self):
        d = self.data
        self.p_rec.clear()
        if self.p_rec.plotItem.legend:
            self.p_rec.plotItem.legend.clear()
        split = {0: "test", 1: "val", 2: "id"}[self.pr_split.currentIndex()]
        recs = [r for r in d.records if r["split"] == split]
        if not recs:
            return
        x_of = {r["name"]: i for i, r in enumerate(recs)}
        models = self.checked()
        for k, n in enumerate(models):
            off = (k - (len(models) - 1) / 2) * min(0.12, 0.7 / max(len(models), 1))
            xs, ys, tips = [], [], []
            for r in recs:
                row = d.rmse.get(n, {}).get(r["name"])
                if row is None:
                    continue
                xs.append(x_of[r["name"]] + off)
                ys.append(row["rmse_meas_deg"])
                tips.append(f"{d.style[n][0]}\n{r['name']}: {row['rmse_meas_deg']:.4f}°")
            if not xs:
                continue
            _, color, _, _ = d.style[n]
            sp = pg.ScatterPlotItem(x=xs, y=ys, size=10, symbol=_symbol(n), brush=pg.mkBrush(color),
                                    pen=pg.mkPen("w", width=1.5),
                                    hoverable=True, data=tips, tip=lambda x, y, data: data, name=d.style[n][0])
            self.p_rec.addItem(sp)          # named scatter items join the legend automatically
            mean = float(np.mean(ys))
            self.p_rec.addItem(pg.PlotDataItem([-0.5, len(recs) - 0.5], [mean, mean],
                                               pen=pg.mkPen(color, width=1, style=QtCore.Qt.DashLine)))
        # group ticks (experiment id at the centre of its repetitions) and separators between experiments
        groups: dict[str, list[int]] = {}
        for r in recs:
            groups.setdefault(r.get("group", r["name"]), []).append(x_of[r["name"]])
        ticks = [(float(np.mean(ix)), g) for g, ix in groups.items()]
        self.p_rec.getAxis("bottom").setTicks([ticks, [(i, "") for i in range(len(recs))]])
        for ix in list(groups.values())[1:]:
            self.p_rec.addItem(pg.InfiniteLine(pos=min(ix) - 0.5, angle=90, pen=pg.mkPen("#d9d9d9", width=1)))
        self.p_rec.setLabel("bottom", f"{dict(SPLITS)[split]} records (grouped by experiment; dashed: mean)")
        self.p_rec.enableAutoRange()


class ResultsWindow(QtWidgets.QMainWindow):
    def __init__(self, root: Path | Sequence[Path], initial: Path | None = None):
        super().__init__()
        self.setWindowTitle("Identification results - igor_ident")
        self.viewer = ResultsViewer(root, initial)
        self.setCentralWidget(self.viewer)
        self.resize(1500, 900)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    initial = Path(argv[0]).resolve() if argv else None
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    win = ResultsWindow(default_roots(), initial)
    win.show()
    return app.exec()


__all__ = ["Results", "ResultsViewer", "ResultsWindow", "default_roots", "main"]
