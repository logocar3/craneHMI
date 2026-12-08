"""Observer-only adaptive curriculum plots; never owns a learner or simulator."""
from __future__ import annotations

import csv
import io
import math
from pathlib import Path


def finite_number(value):
    if isinstance(value, bool):
        return None
    try:
        converted = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return converted if math.isfinite(converted) else None


def read_adaptive_history(path, *, limit=2000, maximum_bytes=2_000_000):
    """Read complete CSV records, including when a writer is mid-append."""
    path = Path(path)
    try:
        with path.open("rb") as stream:
            header = stream.readline()
            stream.seek(0, 2)
            size = stream.tell()
            start = max(len(header), size - maximum_bytes)
            stream.seek(start)
            if start > len(header):
                stream.readline()
            payload = stream.read()
    except OSError:
        return []
    # A partially written last record is not a new observation.
    end = payload.rfind(b"\n")
    if end < 0:
        return []
    text = (header + payload[:end + 1]).decode("utf-8", errors="replace")
    rows = []
    for row in csv.DictReader(io.StringIO(text)):
        step = finite_number(row.get("aggregate_transitions"))
        if step is None or step < 0:
            continue
        rows.append(row)
    return rows[-limit:]


def adaptive_summary(status):
    adaptive = status.get("adaptive")
    if not isinstance(adaptive, dict):
        return "Adaptive curriculum is not enabled for the attached run."
    ranges = adaptive.get("current_ranges", adaptive.get("bounds", {}))
    if "phase_index" in adaptive:
        # Phased schedule: name the phase, then every parameter's current range.
        def text(pair):
            parsed = ([finite_number(value) for value in pair]
                      if isinstance(pair, (tuple, list)) and len(pair) == 2 else [])
            return f"[{parsed[0]:g}, {parsed[1]:g}]" if len(parsed) == 2 and None not in parsed else "[?]"
        active = adaptive.get("active_parameter")
        phase = (f"phase {int(adaptive['phase_index']) + 1}/{adaptive.get('phase_count', '?')} "
                 f"{adaptive.get('phase_name', '')} · " + (f"adapting {active}" if active else "holding until passing"))
        listed = " · ".join(f"{key} ∈ {text(pair)}" for key, pair in ranges.items()) if isinstance(ranges, dict) else ""
        state = ("target qualified / frozen" if adaptive.get("frozen") else
                 "target qualified" if adaptive.get("target_qualified") else
                 "updates paused" if not adaptive.get("updates_enabled", True) else "adapting")
        step = finite_number(status.get("transitions"))
        return (f"{phase} · {listed} · range version {adaptive.get('range_version', '?')} · {state}"
                + (f" · step {int(step):,}" if step is not None else ""))
    name = str(adaptive.get("active_parameter", "parameter"))
    pair = ranges.get(name) if isinstance(ranges, dict) else None
    parsed = [finite_number(value) for value in pair] if isinstance(pair, (tuple, list)) and len(pair) == 2 else []
    bounds = f"{parsed[0]:g}, {parsed[1]:g}" if len(parsed) == 2 and None not in parsed else "?"
    step = finite_number(status.get("transitions"))
    state = ("target qualified / frozen" if adaptive.get("frozen") else
             "target qualified" if adaptive.get("target_qualified") else
             "maximum reached / awaiting qualification" if adaptive.get("at_target") else
             "updates paused" if not adaptive.get("updates_enabled", True) else "adapting")
    return (f"{name} ∈ [{bounds}] · range version {adaptive.get('range_version', '?')} · "
            f"{state} · step {int(step):,}" if step is not None else
            f"{name} ∈ [{bounds}] · range version {adaptive.get('range_version', '?')} · {state}")


try:
    from PySide6 import QtCore, QtWidgets
    import pyqtgraph as pg
    QT_AVAILABLE = True
except ImportError:
    QT_AVAILABLE = False


if QT_AVAILABLE:
    class AdaptivePanel(QtWidgets.QWidget):
        configuration_requested = QtCore.Signal()
        comparison_requested = QtCore.Signal()

        def __init__(self, parent=None, *, expandable=True):
            super().__init__(parent)
            self.run = None
            self._history_signature = None
            self._rows = []
            self._disposed = False
            self._comparison_running = False
            self._last_status = {}
            self._expanded_dialog = None
            self._expanded_panel = None
            layout = QtWidgets.QVBoxLayout(self)
            layout.setContentsMargins(6, 4, 6, 4)
            header = QtWidgets.QHBoxLayout()
            self.summary = QtWidgets.QLabel("Attach an adaptive run to inspect its range and independent tests.")
            self.summary.setWordWrap(True)
            header.addWidget(self.summary, 1)
            self.edit_button = QtWidgets.QPushButton("Edit adaptive YAML…")
            self.edit_button.setToolTip("Prepare and validate a new experiment; active training is unchanged.")
            self.edit_button.clicked.connect(self.configuration_requested.emit)
            header.addWidget(self.edit_button)
            self.compare_button = QtWidgets.QPushButton("Compare best + latest")
            self.compare_button.setToolTip("Evaluate two frozen actors on the same fixed full-range benchmark and identical seeds in an independent CPU process.")
            self.compare_button.setEnabled(False)
            self.compare_button.clicked.connect(self.comparison_requested.emit)
            header.addWidget(self.compare_button)
            if expandable:
                expand = QtWidgets.QPushButton("Expand charts")
                expand.clicked.connect(self.expand_charts)
                header.addWidget(expand)
            layout.addLayout(header)
            self.gates = QtWidgets.QLabel()
            self.gates.setWordWrap(True)
            layout.addWidget(self.gates)
            self.plots_tab = QtWidgets.QTabWidget()
            layout.addWidget(self.plots_tab, 1)
            self.range_plot = pg.PlotWidget(title="Sampling bounds for future episode resets")
            self.range_plot.addLegend(offset=(10, 10), colCount=3)
            self.upper_curve = self.range_plot.plot(pen=pg.mkPen("#66ddc6", width=2), name="Upper bound")
            self.lower_curve = self.range_plot.plot(pen=pg.mkPen("#8ea1b6", width=1), name="Fixed lower bound")
            self.increase_markers = self.range_plot.plot(pen=None, symbol="t1", symbolSize=10,
                symbolBrush="#66ddc6", name="Increase")
            self.decrease_markers = self.range_plot.plot(pen=None, symbol="t", symbolSize=10,
                symbolBrush="#ffbc72", name="Decrease")
            self.emergency_markers = self.range_plot.plot(pen=None, symbol="x", symbolSize=12,
                symbolPen=pg.mkPen("#ff7189", width=2), name="Emergency decrease")
            self.success_plot = pg.PlotWidget(title="Independent deterministic success; fixed benchmark is separate")
            self.success_plot.addLegend(offset=(10, 10), colCount=3)
            self.distribution_curve = self.success_plot.plot(pen=pg.mkPen("#66ddc6", width=2), name="Current distribution")
            self.frontier_curve = self.success_plot.plot(pen=pg.mkPen("#ffbc72", width=2), name="Current upper frontier")
            self.benchmark_curve = self.success_plot.plot(pen=pg.mkPen("#b49bff", width=2), name="Fixed full-range benchmark")
            self.high_line = pg.InfiniteLine(angle=0, pen=pg.mkPen("#4c927e", style=QtCore.Qt.PenStyle.DashLine))
            self.low_line = pg.InfiniteLine(angle=0, pen=pg.mkPen("#ab6875", style=QtCore.Qt.PenStyle.DashLine))
            self.success_plot.addItem(self.high_line); self.success_plot.addItem(self.low_line)
            self.rail_plot = pg.PlotWidget(title="Boundary failures in the two controller batches")
            self.rail_plot.addLegend(offset=(10, 10), colCount=2)
            self.distribution_rail_curve = self.rail_plot.plot(pen=pg.mkPen("#66ddc6", width=2), name="Distribution")
            self.frontier_rail_curve = self.rail_plot.plot(pen=pg.mkPen("#ffbc72", width=2), name="Frontier")
            self.emergency_line = pg.InfiniteLine(angle=0, pen=pg.mkPen("#ff7189", style=QtCore.Qt.PenStyle.DashLine))
            self.rail_plot.addItem(self.emergency_line)
            self.plots = (self.range_plot, self.success_plot, self.rail_plot)
            for plot, title in zip(self.plots, ("Range", "Success", "Boundary failures")):
                plot.setLabel("bottom", "Aggregate training transitions")
                plot.showGrid(x=True, y=True, alpha=.15)
                self.plots_tab.addTab(plot, title)
            self.success_plot.setLabel("left", "Successful episode fraction")
            self.rail_plot.setLabel("left", "Boundary-hit episode fraction")
            for plot in (self.success_plot, self.rail_plot):
                plot.setYRange(0, 1, padding=.04)
            self.event = QtWidgets.QLabel("No paired validation accepted yet.")
            self.event.setWordWrap(True)
            layout.addWidget(self.event)
            self.comparison = QtWidgets.QLabel()
            self.comparison.setWordWrap(True)
            self.comparison.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
            self.comparison.hide()
            layout.addWidget(self.comparison)

        def set_run(self, run):
            self.run = None if run is None else Path(run)
            self._history_signature = None
            self._rows = []
            self._comparison_running = False
            self.compare_button.setEnabled(False)
            self.comparison.clear(); self.comparison.hide()
            self.update_status({})
            self._render([])
            if self._expanded_panel is not None:
                self._expanded_panel.set_run(self.run)

        def update_status(self, status):
            self._last_status = status
            if self._expanded_panel is not None and self._expanded_dialog.isVisible():
                self._expanded_panel.update_status(status)
            adaptive = status.get("adaptive")
            self.summary.setText(adaptive_summary(status))
            if not isinstance(adaptive, dict):
                self.gates.clear()
                self.event.setText("Select learning_schedule.mode: adaptive in a new experiment's YAML.")
                return
            self.compare_button.setEnabled(not self._comparison_running and self.run is not None and
                (self.run / "best/latest.json").is_file() and (self.run / "snapshots/latest.json").is_file())
            self.range_plot.setLabel("left", str(adaptive.get("active_parameter", "Parameter")))
            allowed = adaptive.get("allowed_range", [])
            domain = f"Allowed {allowed}" if allowed else ""
            fresh = int(finite_number(adaptive.get("transitions_since_change")) or 0)
            required_fresh = adaptive.get("min_transitions_after_change", "?")
            self.gates.setText(
                f"{domain} · pass streak {adaptive.get('pass_streak', 0)}/{adaptive.get('required_passes', '?')} · "
                f"failure streak {adaptive.get('fail_streak', 0)}/{adaptive.get('required_failures', '?')} · "
                f"cooldown {adaptive.get('cooldown_remaining_evaluations', 0)} tests · "
                f"new transitions {fresh:,}/{required_fresh:,}" if isinstance(required_fresh, int) else
                f"{domain} · cooldown {adaptive.get('cooldown_remaining_evaluations', 0)} tests")
            decision = adaptive.get("last_decision") or {}
            identity = decision.get("evaluation_id", "")
            label = str(decision.get("action", "waiting")).replace("_", " ")
            if decision.get("classification") == "emergency":
                label = "emergency · " + label
            self.event.setText(f"{label.upper()} · {decision.get('reason', 'Waiting for complete distribution and frontier tests.')}"
                + (f"\nPolicy step {decision.get('evaluation_transition', '?')} · evaluation {identity}" if identity else ""))
            for line, key in ((self.high_line, "success_threshold_high"), (self.low_line, "success_threshold_low"),
                              (self.emergency_line, "max_rail_hit_rate_emergency")):
                number = finite_number(adaptive.get(key))
                line.setVisible(number is not None)
                if number is not None:
                    line.setValue(number)
            signature = None
            path = None if self.run is None else self.run / "adaptive_evaluations.csv"
            try:
                stat = path.stat() if path is not None else None
                if stat is not None:
                    signature = (stat.st_mtime_ns, stat.st_size)
            except OSError:
                pass
            signature = (signature, identity)
            if signature == self._history_signature:
                return
            self._history_signature = signature
            self._rows = read_adaptive_history(path) if path is not None else []
            # Status may precede its CSV flush or the run may only contain one
            # evaluation. Include that same identified event, never duplicate it.
            if identity and not any(row.get("evaluation_id") == identity for row in self._rows):
                pair = decision.get("new_range", (None, None))
                self._rows.append({**decision, **decision.get("metrics", {}), "lower": pair[0], "upper": pair[1]})
            self._render(self._rows)

        def comparison_started(self, output):
            self._comparison_running = True
            self.compare_button.setEnabled(False)
            self.comparison.setText(f"Evaluating frozen best and latest actors on the same task and seeds. Output: {output}")
            self.comparison.show()
            if self._expanded_panel is not None:
                self._expanded_panel.comparison_started(output)

        def comparison_finished(self, output, report=None, error=None):
            self._comparison_running = False
            if error:
                self.comparison.setText(f"Comparison failed: {error}")
            else:
                self.comparison.setText(f"Fixed-task comparison complete: {Path(output) / 'comparison.json'}")
                if isinstance(report, dict):
                    summaries = []
                    for row in report.get("rows", []):
                        if not isinstance(row, dict):
                            continue
                        success = finite_number(row.get("success_rate"))
                        rails = finite_number(row.get("boundary_violation_rate"))
                        if success is not None:
                            summaries.append(f"{row.get('role', 'actor')}: {success:.1%} success" +
                                (f", {rails:.1%} boundary failures" if rails is not None else ""))
                    if summaries:
                        self.comparison.setText(self.comparison.text() + "\n" + " · ".join(summaries))
            self.comparison.show()
            if self._expanded_panel is not None:
                self._expanded_panel.comparison_finished(output, report=report, error=error)

        def expand_charts(self):
            if self._expanded_dialog is None:
                dialog = QtWidgets.QDialog(self)
                dialog.setWindowTitle("Adaptive curriculum · independent validation")
                dialog.setModal(False); dialog.resize(1200, 700)
                layout = QtWidgets.QVBoxLayout(dialog)
                panel = AdaptivePanel(dialog, expandable=False)
                panel.configuration_requested.connect(self.configuration_requested.emit)
                panel.comparison_requested.connect(self.comparison_requested.emit)
                panel.set_run(self.run)
                layout.addWidget(panel)
                self._expanded_dialog, self._expanded_panel = dialog, panel
            self._expanded_panel.update_status(self._last_status)
            self._expanded_dialog.show(); self._expanded_dialog.raise_(); self._expanded_dialog.activateWindow()

        def _render(self, rows):
            def values(key, selected=None):
                pairs = [(finite_number(row.get("aggregate_transitions")), finite_number(row.get(key)))
                         for row in (rows if selected is None else selected)]
                return ([x for x, y in pairs if x is not None],
                        [float("nan") if y is None else y for x, y in pairs if x is not None])
            for curve, key in ((self.upper_curve, "upper"), (self.lower_curve, "lower"),
                (self.distribution_curve, "distribution_success_rate"), (self.frontier_curve, "frontier_success_rate"),
                (self.benchmark_curve, "benchmark_success_rate"),
                (self.distribution_rail_curve, "distribution_rail_hit_rate"),
                (self.frontier_rail_curve, "frontier_rail_hit_rate")):
                curve.setData(*values(key), connect="finite")
            increases = [row for row in rows if row.get("action") == "increase"]
            decreases = [row for row in rows if row.get("action") == "decrease" and row.get("classification") != "emergency"]
            emergencies = [row for row in rows if row.get("action") == "emergency_decrease" or
                           row.get("action") == "decrease" and row.get("classification") == "emergency"]
            for curve, events in ((self.increase_markers, increases), (self.decrease_markers, decreases),
                                  (self.emergency_markers, emergencies)):
                curve.setData(*values("upper", events))

        def dispose(self):
            if self._disposed:
                return
            self._disposed = True
            if self._expanded_panel is not None:
                self._expanded_panel.dispose()
                self._expanded_dialog.close()
            for plot in self.plots:
                plot.close()


__all__ = ["adaptive_summary", "read_adaptive_history", "QT_AVAILABLE"]
if QT_AVAILABLE:
    __all__.append("AdaptivePanel")
