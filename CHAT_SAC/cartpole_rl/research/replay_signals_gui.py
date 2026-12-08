"""Pop-out window plotting any recorded replay signals, synced to the Episode replay tab.

Left: every signal of the recording (``replay_signals``) in a searchable tree.
Its "At cursor" column follows the replay cursor; ticking column n puts the
signal on plot n. Right: stacked plots sharing one time axis, each with the
replay cursor and a legend holding the cursor values. The owner pushes the
episode, cursor time and zoom; the window asks for seeks and zoom changes
through signals and never touches the recording.
"""

from __future__ import annotations

from functools import partial
import math

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg

from .replay_signals import ReplaySignal


MAX_PLOTS = 6
DEFAULT_PLOTS = 4
VALUE_COLUMN = 1
FIRST_PLOT_COLUMN = 2
# Same opening view as the replay tab: position (and reference), angle, drive, reward.
DEFAULT_SELECTION = (("observation.x", "reference"), ("observation.phi",),
                     ("action_voltage", "applied_voltage"), ("reward",))
COLLAPSED_GROUPS = frozenset({"Policy observation", "Other recorded arrays"})
# Distinct on the dark plot background; a plot's n-th signal takes the n-th color.
PALETTE = ("#62dcc8", "#8cb8ff", "#ffcc81", "#f0efec", "#e88ad8", "#9be07a",
           "#ff8f70", "#b9a3ff", "#5fc4f0", "#e3d36b", "#ff7fa6", "#a8c7b5")
COMPARISON_NOTE = "Dashed: the comparison recording."


def _format(value: float) -> str:
    return "—" if not math.isfinite(value) else f"{value + 0.:+.5g}"   # + 0. turns -0 into 0


class ReplaySignalsWindow(QtWidgets.QWidget):
    seek_requested = QtCore.Signal(float)           # recorded time the user clicked
    x_range_changed = QtCore.Signal(float, float)   # time axis zoomed/panned here

    def __init__(self, parent=None, *, plot_count: int = DEFAULT_PLOTS):
        super().__init__(parent, QtCore.Qt.WindowType.Window)
        self.setWindowTitle("Replay signals")
        self.resize(1400, 860)
        self._signals: dict[str, ReplaySignal] = {}
        self._comparison: dict[str, ReplaySignal] = {}
        self._t = np.zeros(0)
        self._comparison_t: np.ndarray | None = None
        self._selection = [list(keys) for keys in DEFAULT_SELECTION]
        self._selection += [[] for _ in range(MAX_PLOTS - len(self._selection))]
        self._items: dict[str, QtWidgets.QTreeWidgetItem] = {}
        self._collapsed = set(COLLAPSED_GROUPS)
        self._plots, self._cursors, self._legends, self._entries = [], [], [], []
        self._time: float | None = None
        self._updating_tree = False
        self._applying_range = False
        self._range: tuple[float, float] | None = None   # last time range from the owner
        self._build(plot_count)

    # ----- layout -------------------------------------------------------------------------
    def _build(self, plot_count):
        layout = QtWidgets.QHBoxLayout(self); layout.setContentsMargins(6, 6, 6, 6)
        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal); layout.addWidget(splitter)
        left = QtWidgets.QWidget(); side = QtWidgets.QVBoxLayout(left); side.setContentsMargins(0, 0, 0, 0)
        self.filter_edit = QtWidgets.QLineEdit(); self.filter_edit.setPlaceholderText("Filter signals…")
        self.filter_edit.setClearButtonEnabled(True)
        self.filter_edit.textChanged.connect(lambda *_: self._apply_filter())
        side.addWidget(self.filter_edit)
        self.tree = QtWidgets.QTreeWidget(); self.tree.setUniformRowHeights(True)
        self.tree.setToolTip("Tick column n to show a signal in plot n. 'At cursor' follows the replay cursor.")
        self.tree.itemChanged.connect(self._item_changed)
        self.tree.itemExpanded.connect(lambda item: self._group_toggled(item, True))
        self.tree.itemCollapsed.connect(lambda item: self._group_toggled(item, False))
        side.addWidget(self.tree, 1)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Plots"))
        self.plot_count = QtWidgets.QSpinBox(); self.plot_count.setRange(1, MAX_PLOTS)
        self.plot_count.setValue(int(np.clip(plot_count, 1, MAX_PLOTS)))
        self.plot_count.valueChanged.connect(self._plot_count_changed)
        row.addWidget(self.plot_count)
        row.addStretch()
        clear = QtWidgets.QPushButton("Clear plots"); clear.clicked.connect(self.clear_plots); row.addWidget(clear)
        side.addLayout(row)
        self.link_range = QtWidgets.QCheckBox("Sync zoom with the replay tab"); self.link_range.setChecked(True)
        self.link_range.setToolTip("Zooming or panning time here zooms the replay tab's graphs, and the reverse.")
        side.addWidget(self.link_range)
        hint = QtWidgets.QLabel("Click a plot to move the replay cursor. Drag to pan, wheel to zoom, "
                                "right-click for plot options. " + COMPARISON_NOTE)
        hint.setWordWrap(True); hint.setObjectName("muted"); side.addWidget(hint)
        splitter.addWidget(left)
        right = QtWidgets.QWidget()
        self.plot_layout = QtWidgets.QVBoxLayout(right)
        self.plot_layout.setContentsMargins(0, 0, 0, 0); self.plot_layout.setSpacing(2)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0); splitter.setStretchFactor(1, 1)
        splitter.setSizes([500, 900])
        self._build_plots(self.plot_count.value())
        self._rebuild_tree()

    def _build_plots(self, count):
        self._close_plots()
        for index in range(count):
            plot = pg.PlotWidget()
            plot.setMinimumHeight(110)
            plot.showGrid(x=True, y=True, alpha=.15)
            plot.getAxis("left").setWidth(70)      # equal widths keep the shared time axis aligned
            plot.getAxis("left").enableAutoSIPrefix(False)   # mixed units: no silent ×0.001 rescaling
            plot.getPlotItem().vb.setAutoVisible(y=True)
            if index == count - 1:
                plot.setLabel("bottom", "Recorded time", units="s")
            legend = plot.addLegend(offset=(6, 4), labelTextSize="8pt", brush=pg.mkBrush(16, 27, 43, 210))
            cursor = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen("#dbe4f2", width=1))
            cursor.setZValue(20); plot.addItem(cursor, ignoreBounds=True)
            if self._plots:
                plot.setXLink(self._plots[0])
            else:
                plot.sigXRangeChanged.connect(self._own_range_changed)
            plot.scene().sigMouseClicked.connect(partial(self._plot_clicked, plot))
            self.plot_layout.addWidget(plot, 1)
            self._plots.append(plot); self._cursors.append(cursor); self._legends.append(legend)
            self._entries.append([])
        if self._time is not None:
            for cursor in self._cursors:
                cursor.setValue(self._time)

    def _close_plots(self):
        """Unlink every plot before closing any (see ResearchViewer._close_plots)."""
        for plot in self._plots:
            plot.setXLink(None)
        for plot in self._plots:
            self.plot_layout.removeWidget(plot)
            plot.close(); plot.deleteLater()
        self._plots, self._cursors, self._legends, self._entries = [], [], [], []

    # ----- data from the owner ------------------------------------------------------------
    def set_episodes(self, signals, t, comparison=None, comparison_t=None, *, title=""):
        """Show ``signals`` (ReplaySignal list) over times ``t``; ``comparison`` is drawn dashed."""
        self._signals = {signal.key: signal for signal in signals}
        self._t = np.asarray(t, dtype=np.float64).reshape(-1)
        self._comparison = {signal.key: signal for signal in comparison or ()}
        self._comparison_t = None if comparison_t is None else np.asarray(comparison_t, dtype=np.float64).reshape(-1)
        self.setWindowTitle("Replay signals" + (f" · {title}" if title else ""))
        self._rebuild_tree()
        for plot in range(len(self._plots)):
            self._redraw(plot)
        if not self.link_range.isChecked():
            self._range = None
        self._restore_range()
        if self._time is not None:
            self.set_cursor(self._time)

    def set_cursor(self, time_s: float):
        """Move the cursor of every plot and refresh the cursor values."""
        self._time = float(time_s)
        for cursor in self._cursors:
            cursor.setValue(self._time)
        if not self.isVisible() or not self._t.size:
            return
        index = self._index(self._t, self._time)
        compare = None if self._comparison_t is None else self._index(self._comparison_t, self._time)
        for plot in range(len(self._plots)):
            for key, _, _, label in self._entries[plot]:
                label.setText(self._legend_text(key, index, compare))
        self._updating_tree = True
        try:
            for key, item in self._items.items():
                parent = item.parent()
                if item.isHidden() or (parent is not None and not parent.isExpanded()):
                    continue
                item.setText(VALUE_COLUMN, _format(float(self._signals[key].values[index])))
        finally:
            self._updating_tree = False

    def set_x_range(self, low: float, high: float):
        """Follow the replay tab's time axis (when zoom sync is on)."""
        if not self.link_range.isChecked() or not self._plots or not (math.isfinite(low) and math.isfinite(high)):
            return
        self._range = (float(low), float(high))
        self._restore_range()

    def _restore_range(self):
        """Apply the owner's last time range, or the whole recording without one."""
        if self._range is not None:
            low, high, padding = *self._range, 0.
        elif self._t.size:
            low, high, padding = float(self._t[0]), max(float(self._t[-1]), float(self._t[0]) + .002), .01
        else:
            return
        self._applying_range = True
        try:
            self._plots[0].setXRange(low, high, padding=padding)
        finally:
            self._applying_range = False

    def selection(self) -> list[list[str]]:
        """Signal keys shown in each visible plot, in legend order."""
        return [list(keys) for keys in self._selection[:len(self._plots)]]

    def set_selection(self, plot: int, keys):
        self._selection[plot] = list(dict.fromkeys(keys))
        self._sync_checks(); self._redraw(plot)

    def clear_plots(self):
        self._selection = [[] for _ in range(MAX_PLOTS)]
        self._sync_checks()
        for plot in range(len(self._plots)):
            self._redraw(plot)

    # ----- tree ---------------------------------------------------------------------------
    def _rebuild_tree(self):
        count = len(self._plots)
        self._updating_tree = True
        try:
            self.tree.clear(); self._items = {}
            self.tree.setColumnCount(FIRST_PLOT_COLUMN + count)
            self.tree.setHeaderLabels(["Signal", "At cursor"] + [str(index + 1) for index in range(count)])
            header = self.tree.header(); header.setStretchLastSection(False)
            header.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Stretch)
            header.setSectionResizeMode(VALUE_COLUMN, QtWidgets.QHeaderView.ResizeMode.Fixed)
            self.tree.setColumnWidth(VALUE_COLUMN, 84)
            for column in range(FIRST_PLOT_COLUMN, FIRST_PLOT_COLUMN + count):
                header.setSectionResizeMode(column, QtWidgets.QHeaderView.ResizeMode.Fixed)
                self.tree.setColumnWidth(column, 30)
                self.tree.headerItem().setToolTip(column, f"Show in plot {column - FIRST_PLOT_COLUMN + 1}")
            groups = {}
            for signal in self._signals.values():
                group = groups.get(signal.group)
                if group is None:
                    group = groups[signal.group] = QtWidgets.QTreeWidgetItem(self.tree, [signal.group])
                    group.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled)
                    font = group.font(0); font.setBold(True); group.setFont(0, font)
                item = QtWidgets.QTreeWidgetItem(group, [signal.label + (f" [{signal.unit}]" if signal.unit else "")])
                item.setData(0, QtCore.Qt.ItemDataRole.UserRole, signal.key)
                item.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
                item.setTextAlignment(VALUE_COLUMN, QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
                finite = signal.values[np.isfinite(signal.values)]
                extent = f"{finite.min():+.5g} … {finite.max():+.5g}" if finite.size else "no finite values"
                item.setToolTip(0, "\n".join(part for part in (
                    item.text(0), signal.description, f"Range: {extent}" + (f" {signal.unit}" if signal.unit else ""),
                    "Drawn as a step over each control interval" if signal.step else "",
                    "Also in the comparison recording" if signal.key in self._comparison else "",
                    f"Key: {signal.key}") if part))
                self._items[signal.key] = item
            for name, group in groups.items():
                group.setExpanded(name not in self._collapsed)
            self._sync_checks()
            self._apply_filter()
        finally:
            self._updating_tree = False

    def _sync_checks(self):
        updating, self._updating_tree = self._updating_tree, True
        try:
            for key, item in self._items.items():
                for plot in range(len(self._plots)):
                    state = (QtCore.Qt.CheckState.Checked if key in self._selection[plot]
                             else QtCore.Qt.CheckState.Unchecked)
                    item.setCheckState(FIRST_PLOT_COLUMN + plot, state)
        finally:
            self._updating_tree = updating

    def _item_changed(self, item, column):
        if self._updating_tree or column < FIRST_PLOT_COLUMN:
            return
        key = item.data(0, QtCore.Qt.ItemDataRole.UserRole)
        plot = column - FIRST_PLOT_COLUMN
        if key is None or plot >= len(self._plots):
            return
        selected = self._selection[plot]
        if item.checkState(column) == QtCore.Qt.CheckState.Checked:
            if key not in selected:
                selected.append(key)
        elif key in selected:
            selected.remove(key)
        self._redraw(plot)

    def _group_toggled(self, item, expanded):
        if self._updating_tree or item.parent() is not None or self.filter_edit.text().strip():
            return
        (self._collapsed.discard if expanded else self._collapsed.add)(item.text(0))
        if expanded and self._time is not None:
            self.set_cursor(self._time)    # fill the values of rows that were hidden

    def _apply_filter(self):
        text = self.filter_edit.text().strip().lower()
        updating, self._updating_tree = self._updating_tree, True
        try:
            for group_index in range(self.tree.topLevelItemCount()):
                group = self.tree.topLevelItem(group_index)
                group_match = text in group.text(0).lower()
                visible = 0
                for child_index in range(group.childCount()):
                    child = group.child(child_index)
                    key = str(child.data(0, QtCore.Qt.ItemDataRole.UserRole))
                    match = not text or group_match or text in child.text(0).lower() or text in key.lower()
                    child.setHidden(not match); visible += match
                group.setHidden(visible == 0)
                group.setExpanded(bool(text) or group.text(0) not in self._collapsed)
        finally:
            self._updating_tree = updating
        if self._time is not None:
            self.set_cursor(self._time)

    # ----- plots --------------------------------------------------------------------------
    def _redraw(self, plot_index):
        plot, legend = self._plots[plot_index], self._legends[plot_index]
        for _, curve, compare, _ in self._entries[plot_index]:
            plot.removeItem(curve)
            if compare is not None:
                plot.removeItem(compare)
        legend.clear()
        entries = []
        keys = [key for key in self._selection[plot_index] if key in self._signals]
        for position, key in enumerate(keys):
            signal, color = self._signals[key], PALETTE[position % len(PALETTE)]
            curve = pg.PlotDataItem(pen=pg.mkPen(color, width=1.5))
            self._set_curve(curve, self._t, signal)
            plot.addItem(curve)
            compare, other = None, self._comparison.get(key)
            if other is not None and self._comparison_t is not None:
                compare = pg.PlotDataItem(pen=pg.mkPen(color, width=1.2, style=QtCore.Qt.PenStyle.DashLine))
                self._set_curve(compare, self._comparison_t, other)
                plot.addItem(compare)
            legend.addItem(curve, signal.label)
            entries.append((key, curve, compare, legend.items[-1][1]))
        self._entries[plot_index] = entries
        units = {self._signals[key].unit for key in keys}
        unit = next(iter(units)) if len(units) == 1 else ""
        plot.setLabel("left", f"Plot {plot_index + 1}" + (f" [{unit}]" if unit else ""))
        plot.enableAutoRange(axis="y")
        if self._time is not None:
            self.set_cursor(self._time)

    @staticmethod
    def _set_curve(curve, t, signal):
        """Interval values (commands, rewards, flags) are steps over the interval ending at their sample."""
        if not signal.step or t.size < 1:
            curve.setData(t, signal.values)
            return
        first = t[0] - (t[1] - t[0] if t.size > 1 else 1.)
        curve.setData(np.concatenate(([first], t)), signal.values, stepMode="center")

    def _legend_text(self, key, index, compare):
        signal = self._signals[key]
        text = f"{signal.label}: {_format(float(signal.values[index]))}" + (f" {signal.unit}" if signal.unit else "")
        other = self._comparison.get(key)
        if other is not None and compare is not None:
            text += f"  ·  cmp {_format(float(other.values[compare]))}"
        return text

    @staticmethod
    def _index(t, time_s):
        return int(np.clip(np.searchsorted(t, time_s, side="right") - 1, 0, t.size - 1))

    def _plot_clicked(self, plot, event):
        if event.button() != QtCore.Qt.MouseButton.LeftButton or event.double():
            return
        view = plot.getPlotItem().vb
        if not view.sceneBoundingRect().contains(event.scenePos()):
            return
        time_s = float(view.mapSceneToView(event.scenePos()).x())
        if math.isfinite(time_s):
            self.seek_requested.emit(time_s)

    def _own_range_changed(self, _view, x_range):
        if not self._applying_range and self.link_range.isChecked():
            self._range = (float(x_range[0]), float(x_range[1]))
            self.x_range_changed.emit(float(x_range[0]), float(x_range[1]))

    def _plot_count_changed(self, count):
        self._build_plots(count)
        self._rebuild_tree()
        for plot in range(count):
            self._redraw(plot)
        self._restore_range()

    def showEvent(self, event):
        super().showEvent(event)
        if self._time is not None:
            self.set_cursor(self._time)
