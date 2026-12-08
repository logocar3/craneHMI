"""'Open in a new window' for every pyqtgraph plot of the GUIs.

``enable()`` adds two entries to the right-click menu of every plot's view box (once per process, before the
plots are created):

* *Open in a new window* - a copy of this plot in a maximised window, to zoom in over the whole display;
* *Open all plots of this panel in a new window* - when the plot shares its panel with others (e.g. the stacked
  signals of the Data tab): all of them, in the same arrangement, with their linked axes.

The copy is static: curves, scatter points (with their hover tips), bars, error bars, reference lines and shaded
regions, legend, axis labels and ticks, log scale, grid and the current view range. It does not follow later
changes of the original plot.
"""
from __future__ import annotations

from typing import Any

import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

_WINDOWS: list[QtWidgets.QWidget] = []          # keep the windows alive until they are closed
_ENABLED = False
_DATA_KEYS = ("pen", "shadowPen", "fillLevel", "fillOutline", "fillBrush", "symbol", "symbolSize", "symbolPen",
              "symbolBrush", "name", "connect", "stepMode", "antialias")


def _copy_item(item: Any) -> Any | None:
    """A new plot item equal to ``item`` (None for item types that are not copied)."""
    if isinstance(item, pg.PlotDataItem):
        x, y = item.getOriginalDataset()
        if x is None or y is None:
            return None
        return pg.PlotDataItem(x, y, **{k: item.opts[k] for k in _DATA_KEYS if k in item.opts})
    if isinstance(item, pg.ScatterPlotItem):
        spots = [{"pos": (p.pos().x(), p.pos().y()), "size": p.size(), "symbol": p.symbol(), "pen": p.pen(),
                  "brush": p.brush(), "data": p.data()} for p in item.points()]
        kw = {k: item.opts[k] for k in ("hoverable", "tip", "name", "pxMode") if k in item.opts}
        return pg.ScatterPlotItem(spots=spots, **kw)
    if isinstance(item, pg.BarGraphItem):
        return pg.BarGraphItem(**dict(item.opts))
    if isinstance(item, pg.ErrorBarItem):
        return pg.ErrorBarItem(**dict(item.opts))
    if isinstance(item, pg.InfiniteLine):
        return pg.InfiniteLine(pos=item.value(), angle=item.angle, pen=item.pen, movable=False)
    if isinstance(item, pg.LinearRegionItem):
        new = pg.LinearRegionItem(item.getRegion(), orientation=item.orientation, movable=False,
                                  brush=getattr(item, "brush", None))
        for ln in new.lines:
            ln.setPen(pg.mkPen(None))
        return new
    if isinstance(item, pg.TextItem):
        new = pg.TextItem(item.textItem.toPlainText(), anchor=getattr(item, "anchor", (0, 0)))
        new.setPos(item.pos())
        return new
    return None


def copy_plot(src: pg.PlotItem, dst: pg.PlotItem) -> None:
    """Copy the content and the look of ``src`` into the empty ``dst``."""
    ctrl = src.ctrl
    dst.setLogMode(x=ctrl.logXCheck.isChecked(), y=ctrl.logYCheck.isChecked())
    alpha = ctrl.gridAlphaSlider.value() / 255.0
    dst.showGrid(x=ctrl.xGridCheck.isChecked(), y=ctrl.yGridCheck.isChecked(), alpha=alpha)
    if src.titleLabel.isVisible() and src.titleLabel.text:
        dst.setTitle(src.titleLabel.text)
    for name in ("left", "bottom", "right", "top"):
        ax, nx = src.getAxis(name), dst.getAxis(name)
        if not ax.isVisible():
            dst.hideAxis(name)
            continue
        dst.showAxis(name)
        nx.enableAutoSIPrefix(getattr(ax, "autoSIPrefix", True))
        if ax.label.isVisible() and (ax.labelText or ax.labelUnits):
            dst.setLabel(name, ax.labelText, units=ax.labelUnits or None)
        if getattr(ax, "_tickLevels", None) is not None:
            nx.setTicks(ax._tickLevels)
        nx.setStyle(showValues=ax.style.get("showValues", True))
    if src.legend is not None:
        dst.addLegend(offset=(-10, 10))
    for item in src.items:
        new = _copy_item(item)
        if new is not None:
            dst.addItem(new)
    xr, yr = src.vb.viewRange()
    dst.vb.setRange(xRange=xr, yRange=yr, padding=0)


def _plot_of(view: pg.ViewBox) -> pg.PlotItem | None:
    parent = view.parentItem()
    return parent if isinstance(parent, pg.PlotItem) else None


def _panel_plots(plot: pg.PlotItem) -> list[pg.PlotItem]:
    """The plots of the panel (scene) of ``plot``, top to bottom, left to right."""
    scene = plot.scene()
    if scene is None:
        return [plot]
    plots = [it for it in scene.items() if isinstance(it, pg.PlotItem) and it.isVisible()]
    return sorted(plots, key=lambda p: (round(p.sceneBoundingRect().top()), p.sceneBoundingRect().left()))


class PopoutWindow(QtWidgets.QMainWindow):
    """A maximised window with copies of one or several plots."""

    def __init__(self, plots: list[pg.PlotItem], title: str = "Plot"):
        super().__init__()
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        self.setWindowTitle(title)
        pg.setConfigOptions(antialias=True)
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Show all data")
        b.clicked.connect(self.fit)
        row.addWidget(b)
        row.addWidget(QtWidgets.QLabel("Mouse wheel zooms, drag pans, right-drag zooms one axis; right-click for "
                                       "export. A copy: it does not follow the original."))
        row.addStretch(1)
        lay.addLayout(row)
        self.layout_widget = pg.GraphicsLayoutWidget()
        lay.addWidget(self.layout_widget, 1)
        self.setCentralWidget(w)
        self.copies: list[pg.PlotItem] = []
        rows: dict[int, int] = {}
        for src in plots:
            top = round(src.sceneBoundingRect().top())
            r = rows.setdefault(top, len(rows))
            c = sum(1 for p in self.copies if getattr(p, "_row", None) == r)
            dst = self.layout_widget.addPlot(row=r, col=c)
            dst._row = r
            copy_plot(src, dst)
            self.copies.append(dst)
        # links between the copies like between the originals
        index = {id(p): i for i, p in enumerate(plots)}
        for i, src in enumerate(plots):
            for axis, link in ((pg.ViewBox.XAxis, self.copies[i].setXLink), (pg.ViewBox.YAxis, self.copies[i].setYLink)):
                other = src.vb.linkedView(axis)
                j = index.get(id(other.parentItem())) if other is not None else None
                if j is not None and j != i:
                    link(self.copies[j])

    def fit(self):
        for p in self.copies:
            p.vb.enableAutoRange()
            p.vb.autoRange()


def open_window(plots: list[pg.PlotItem], title: str | None = None) -> PopoutWindow:
    if title is None:
        names = [p.titleLabel.text for p in plots if p.titleLabel.isVisible() and p.titleLabel.text]
        labels = [p.getAxis("left").labelText for p in plots if p.getAxis("left").labelText]
        title = " / ".join(names or labels) or "Plot"
    win = PopoutWindow(plots, title)
    _WINDOWS.append(win)
    win.destroyed.connect(lambda *_: _WINDOWS.remove(win) if win in _WINDOWS else None)
    win.showMaximized()
    return win


def enable() -> None:
    """Add the 'open in a new window' entries to the menu of every view box created from now on."""
    global _ENABLED
    if _ENABLED:
        return
    _ENABLED = True
    from pyqtgraph.graphicsItems.ViewBox.ViewBoxMenu import ViewBoxMenu
    original = ViewBoxMenu.__init__

    def init(self, view):
        original(self, view)
        self.addSeparator()
        one = self.addAction("Open in a new window (full screen)")
        many = self.addAction("Open all plots of this panel in a new window")

        def plot():
            v = self.view()
            return _plot_of(v) if v is not None else None

        def show_menu():                                # the panel entry only where there are several plots
            p = plot()
            many.setVisible(p is not None and len(_panel_plots(p)) > 1)
            one.setVisible(p is not None)

        self.aboutToShow.connect(show_menu)
        one.triggered.connect(lambda: plot() and open_window([plot()]))
        many.triggered.connect(lambda: plot() and open_window(_panel_plots(plot())))

    ViewBoxMenu.__init__ = init
