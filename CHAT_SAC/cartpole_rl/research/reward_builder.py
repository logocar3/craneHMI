"""Reward canvas (PySide6): build the reward from blocks wired to the output.

* Every **block** holds one equation (with completion and auto-correction).
  Under it: the range its values are expected in.
* Every block hangs on a **rope** that runs to the output Σ: the reward is the
  sum of everything wired to it. The rope's colour is the block's average
  value in the loaded episode (red negative, green positive, stronger = larger)
  and its label shows the number.
* **Right-click a rope** to put a modifier on it: × ÷ + − power √ log exp |·| …
* **Drag a block onto another** to combine them: multiply, add, subtract,
  divide, smaller/larger of. A new operation node is wired to both.
* **Variables** (side panel) are named expressions such as flags
  ("pole within ±5°"). Use them by name in any block, drag them onto the canvas
  as a block, or onto a block/rope to apply them as "only when".
* The **episode panel** loads a run's recorded episode and shows the same
  traces as the replay centre, with this reward recomputed on it.
* **Objective regions** (▭ rectangle, ◌ lasso) split the reward into a vector
  for multi-objective learners (D3PO): each region is one element of
  ``reward.objectives``, the sum of the block chains mostly inside it.

The canvas edits only the expression text; layout and variables are remembered
per compiled expression (see ``reward_graph``). Everything it writes is
checked by ``rewards.validate_reward``, the same check training uses.
"""
from __future__ import annotations

import base64
import json
import math
import re
import time
from pathlib import Path

import numpy as np

from .reward_blocks import TEMPLATES, pretty, simulator_context
from .reward_graph import (
    FLAG_SIGNALS, MODIFIERS, OPERATIONS, ORDERED, SIZES, VARIADIC, EpisodeEvaluator, Graph, Node, Region, Variable,
    autocorrect, check_region_name, check_text, check_variable_name, load_graph, merge, node_title,
    objective_dicts, open_graph_file, parse_range_flag, range_flag, remember, save_graph_file, sweep_stats,
    template_graph, vocabulary,
)
from .rewards import DEFAULT_REWARD_HISTORY_STEPS, MAX_REWARD_OBJECTIVES, RewardConfig

try:
    from PySide6 import QtCore, QtGui, QtWidgets
    QT_AVAILABLE = True
except ImportError:  # pragma: no cover - the model in reward_graph stays usable
    QT_AVAILABLE = False

MIME_TEMPLATE = "application/x-cartpole-reward-template"
MIME_VARIABLE = "application/x-cartpole-reward-variable"
DARK = dict(canvas="#0c1524", dots="#22324a", card="#15233a", card_border="#2d4260", text="#dbe6f3",
            muted="#8a99ad", plus="#3fbf7f", minus="#e5635a", neutral="#6f7f96", off="#56657a", accent="#76e3cd",
            warn="#f1bf6a", field="#0f1a2b", field_border="#34496a", op="#1f3150", select="#76e3cd",
            error="#ff8a7a", plot="#0f1a2b", grid="#223350", trace_x="#62dcc8", trace_phi="#8cb8ff",
            trace_u="#ffcc81", recorded="#8a99ad", selected="#f1977a")
LIGHT = dict(canvas="#f5f7fb", dots="#d3dbe6", card="#ffffff", card_border="#c9d3df", text="#1d2733",
             muted="#5f6f82", plus="#2e9d5b", minus="#cf4a40", neutral="#9aa6b5", off="#b3bcc8", accent="#167a68",
             warn="#9a6510", field="#f3f6fa", field_border="#c3cfdd", op="#e6edf7", select="#167a68",
             error="#c0392b", plot="#ffffff", grid="#e3e9f1", trace_x="#16917e", trace_phi="#2f6fd0",
             trace_u="#b7791f", recorded="#8794a6", selected="#d4572f")
# One colour per objective region (readable on both themes; drawn translucent).
REGION_COLOURS = ("#5aa9ff", "#f1a33c", "#b583ff", "#2fc4a8", "#ff7fa3", "#8fcf4a", "#e8d44d", "#7f93ff")
COLOUR_MODES = (("mean", "Average per step"), ("cursor", "Value at the cursor"), ("total", "Episode total"))
AVERAGE_OVER = (("1", "This episode"), ("5", "Last 5 episodes"), ("20", "Last 20 episodes"))


def fmt(value) -> str:
    """Signed, short: +0.0123, -10, +1.2e-05."""
    if value is None or not math.isfinite(value):
        return "—"
    if value == 0:
        return "0"
    return f"{value:+.3g}"


def _nice_ticks(low, high, count=4):
    span = high - low
    if not span > 0 or not math.isfinite(span):
        return []
    step = 10 ** math.floor(math.log10(span / count))
    for factor in (1, 2, 5, 10):
        if span / (step * factor) <= count:
            step *= factor
            break
    start = math.ceil(low / step) * step
    return [start + index * step for index in range(int((high - start) / step) + 1)]


if QT_AVAILABLE:

    _BACKGROUND = re.compile(r"QWidget\s*\{[^}]*background(?:-color)?\s*:\s*(#[0-9a-fA-F]{6})")

    def _theme(widget):
        """Dark or light, from a stylesheet background (the research viewer) or else the palette."""
        sheets, item = [], widget
        while item is not None:
            sheets.append(item.styleSheet())
            item = item.parentWidget()
        app = QtWidgets.QApplication.instance()
        sheets.append(app.styleSheet() if app is not None else "")
        for sheet in sheets:
            match = _BACKGROUND.search(sheet or "")
            if match:
                return DARK if QtGui.QColor(match.group(1)).lightness() < 128 else LIGHT
        return DARK if widget.palette().window().color().lightness() < 128 else LIGHT

    def value_colour(theme, value, scale):
        """Neutral grey for 0, toward green (positive) or red (negative) as |value| nears ``scale``."""
        neutral = QtGui.QColor(theme["neutral"])
        if value is None or not math.isfinite(value) or value == 0 or not scale:
            return neutral
        strength = min(1.0, abs(value) / scale) ** 0.5
        end = QtGui.QColor(theme["plus"] if value > 0 else theme["minus"])
        mix = 0.35 + 0.65 * strength
        return QtGui.QColor(round(neutral.red() + (end.red() - neutral.red()) * mix),
                            round(neutral.green() + (end.green() - neutral.green()) * mix),
                            round(neutral.blue() + (end.blue() - neutral.blue()) * mix))

    def _mono(size=10.0):
        font = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont)
        font.setPointSizeF(size)
        return font

    def _font(size=9.5, bold=False, italic=False):
        font = QtGui.QFont()
        font.setPointSizeF(size)
        font.setBold(bold)
        font.setItalic(italic)
        return font

    # ----------------------------------------------------------------------
    # Variable pictures
    # ----------------------------------------------------------------------

    def variable_pixmap(variable: Variable, theme, size=36) -> QtGui.QPixmap:
        """The variable's image; a drawn picture for angle/position flags; else its badge."""
        if variable.image:
            pixmap = QtGui.QPixmap()
            if pixmap.loadFromData(base64.b64decode(variable.image)):
                return pixmap.scaled(size, size, QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                                     QtCore.Qt.TransformationMode.SmoothTransformation)
        pixmap = QtGui.QPixmap(size, size)
        pixmap.fill(QtCore.Qt.GlobalColor.transparent)
        painter = QtGui.QPainter(pixmap)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        rect = QtCore.QRectF(1, 1, size - 2, size - 2)
        painter.setPen(QtGui.QPen(QtGui.QColor(theme["card_border"]), 1))
        painter.setBrush(QtGui.QColor(theme["field"]))
        painter.drawRoundedRect(rect, 6, 6)
        flag = parse_range_flag(variable.text)
        accent = QtGui.QColor(theme["warn"])
        if flag and flag[0] in ("phi", "abs(phi)", "sway") and flag[3]:
            signal, low, high, _ = flag
            centre = QtCore.QPointF(size / 2, size * 0.62 if signal != "sway" else size * 0.38)
            radius = size * 0.42
            hanging = signal == "sway"
            low = -high if signal == "abs(phi)" and high is not None else low
            low = -180.0 if low is None else max(low, -180.0)
            high = 180.0 if high is None else min(high, 180.0)
            fill = QtGui.QColor(accent)
            fill.setAlpha(150)
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(fill)
            # Qt angles: 0 = 3 o'clock, counter-clockwise. Upright = 90°, hanging = 270°.
            base = 270.0 if hanging else 90.0
            painter.drawPie(QtCore.QRectF(centre.x() - radius, centre.y() - radius, 2 * radius, 2 * radius),
                            round((base - high) * 16), round((high - low) * 16))
            painter.setPen(QtGui.QPen(QtGui.QColor(theme["text"]), 2))
            tip = QtCore.QPointF(centre.x(), centre.y() + (radius if hanging else -radius))
            painter.drawLine(centre, tip)
            painter.setBrush(QtGui.QColor(theme["text"]))
            painter.drawEllipse(centre, 2.5, 2.5)
        elif flag and flag[0] in ("x", "abs(x)", "abs(x - x_ref)"):
            signal, low, high, _ = flag
            limit = 0.5
            low = (-high if signal != "x" and high is not None else low)
            low = -limit if low is None else max(low, -limit)
            high = limit if high is None else min(high, limit)
            left, right = 4.0, size - 4.0

            def at(value):
                return left + (value + limit) / (2 * limit) * (right - left)

            fill = QtGui.QColor(accent)
            fill.setAlpha(150)
            painter.fillRect(QtCore.QRectF(at(low), size * 0.3, max(1.5, at(high) - at(low)), size * 0.3), fill)
            painter.setPen(QtGui.QPen(QtGui.QColor(theme["text"]), 2))
            painter.drawLine(QtCore.QPointF(left, size * 0.7), QtCore.QPointF(right, size * 0.7))
            painter.drawLine(QtCore.QPointF(at(0), size * 0.62), QtCore.QPointF(at(0), size * 0.78))
        else:
            painter.setPen(QtGui.QColor(theme["warn"]))
            painter.setFont(_font(size * 0.36 if len(variable.icon or "") <= 2 else size * 0.26, bold=True))
            painter.drawText(rect, QtCore.Qt.AlignmentFlag.AlignCenter, variable.icon or variable.name[:2])
        painter.end()
        return pixmap

    # ----------------------------------------------------------------------
    # Expression line with completion
    # ----------------------------------------------------------------------

    class _CompletionDelegate(QtWidgets.QStyledItemDelegate):
        """Word on the left, its meaning in grey on the right."""

        def paint(self, painter, option, index):
            super().paint(painter, option, index)
            description = index.data(QtCore.Qt.ItemDataRole.UserRole)
            if description:
                painter.save()
                painter.setPen(option.palette.color(QtGui.QPalette.ColorRole.PlaceholderText))
                painter.setFont(_font(8.5))
                rect = option.rect.adjusted(150, 0, -6, 0)
                painter.drawText(rect, int(QtCore.Qt.AlignmentFlag.AlignVCenter | QtCore.Qt.AlignmentFlag.AlignLeft),
                                 painter.fontMetrics().elidedText(description, QtCore.Qt.TextElideMode.ElideRight,
                                                                  rect.width()))
                painter.restore()

        def sizeHint(self, option, index):
            hint = super().sizeHint(option, index)
            return QtCore.QSize(max(hint.width(), 430), hint.height())

    class ExpressionLine(QtWidgets.QLineEdit):
        """Equation field: completion as you type (Ctrl+Space lists all), auto-correction on Enter."""

        def __init__(self, text="", parent=None, variables=()):
            super().__init__(text, parent)
            self._model = QtGui.QStandardItemModel(self)
            self.completer_ = QtWidgets.QCompleter(self._model, self)
            self.completer_.setWidget(self)
            self.completer_.setCaseSensitivity(QtCore.Qt.CaseSensitivity.CaseInsensitive)
            self.completer_.setFilterMode(QtCore.Qt.MatchFlag.MatchContains)
            self.completer_.setCompletionMode(QtWidgets.QCompleter.CompletionMode.PopupCompletion)
            self.completer_.setMaxVisibleItems(12)
            self.completer_.popup().setItemDelegate(_CompletionDelegate(self.completer_.popup()))
            self.completer_.activated[QtCore.QModelIndex].connect(self._insert_index)
            self.setFont(_mono(10))
            self.set_variables(variables)

        def set_variables(self, variables):
            self._model.clear()
            for word, description, is_function in vocabulary(variables):
                item = QtGui.QStandardItem(word + ("(" if is_function else ""))
                item.setData(description, QtCore.Qt.ItemDataRole.UserRole)
                item.setToolTip(description)
                self._model.appendRow(item)

        def _prefix(self):
            match = re.search(r"[A-Za-z_]\w*$", self.text()[:self.cursorPosition()])
            return match.group(0) if match else ""

        def _insert_index(self, index):
            self._insert(index.data())

        def _insert(self, completion):
            position, prefix, text = self.cursorPosition(), self._prefix(), self.text()
            closing = completion.endswith("(") and not text[position:].startswith("(")
            new = text[:position - len(prefix)] + completion + (")" if closing else "") + text[position:]
            self.setText(new)
            self.setCursorPosition(position - len(prefix) + len(completion))
            self.textEdited.emit(new)

        def keyPressEvent(self, event):
            popup = self.completer_.popup()
            if popup.isVisible() and event.key() in (QtCore.Qt.Key.Key_Enter, QtCore.Qt.Key.Key_Return,
                                                     QtCore.Qt.Key.Key_Tab, QtCore.Qt.Key.Key_Escape):
                event.ignore()
                return
            forced = (event.key() == QtCore.Qt.Key.Key_Space
                      and event.modifiers() & QtCore.Qt.KeyboardModifier.ControlModifier)
            if not forced:
                super().keyPressEvent(event)
            prefix = self._prefix()
            if not forced and len(prefix) < 1:
                popup.hide()
                return
            self.completer_.setCompletionPrefix(prefix)
            if self.completer_.completionCount() == 0 or (
                    self.completer_.completionCount() == 1 and self.completer_.currentCompletion().rstrip("(") == prefix):
                popup.hide()
                return
            rect = self.cursorRect()
            rect.setWidth(460)
            self.completer_.complete(rect)

    # ----------------------------------------------------------------------
    # Canvas items
    # ----------------------------------------------------------------------

    class NodeItem(QtWidgets.QGraphicsObject):
        """One block, modifier or operation; painted, edited through the view's overlay field."""

        def __init__(self, canvas, uid):
            super().__init__()
            self.canvas, self.uid = canvas, uid
            self.drop_target = False
            self.info = {}          # filled by the canvas: value, range, error, colour …
            self._press = None
            flags = QtWidgets.QGraphicsItem.GraphicsItemFlag
            self.setFlags(flags.ItemIsMovable | flags.ItemIsSelectable | flags.ItemSendsGeometryChanges)
            self.setAcceptHoverEvents(True)
            node = self.node
            self.setPos(node.x, node.y)
            self.setZValue(2)
            self.setCursor(QtCore.Qt.CursorShape.OpenHandCursor)

        @property
        def node(self) -> Node:
            return self.canvas.graph.nodes[self.uid]

        @property
        def size(self):
            return SIZES[self.node.kind]

        def boundingRect(self):
            width, height = self.size
            return QtCore.QRectF(-4, -4, width + 10, height + 8)

        def shape(self):
            path = QtGui.QPainterPath()
            width, height = self.size
            if self.node.kind == "op":
                path.addEllipse(QtCore.QRectF(0, 0, width, height))
            else:
                path.addRoundedRect(QtCore.QRectF(0, 0, width, height), 10, 10)
            return path

        # ports, in item coordinates
        def output_port(self):
            width, height = self.size
            return QtCore.QPointF(width, height / 2)

        def input_port(self, index=0, count=1):
            width, height = self.size
            if self.node.kind == "op":
                # Spread over the left half of the circle, first input on top.
                fraction = (index + 1) / (count + 1)
                radius = width / 2
                return QtCore.QPointF(radius - radius * math.sqrt(max(0.0, 1 - (2 * fraction - 1) ** 2)),
                                      height * fraction)
            return QtCore.QPointF(0, height / 2)

        def field_rect(self, field="text"):
            width, height = self.size
            if self.node.kind == "term":
                return QtCore.QRectF(12, 34, width - 24, 32) if field == "text" else QtCore.QRectF(12, 6, width - 120, 22)
            if self.node.kind == "mod":
                return QtCore.QRectF(40, 7, width - 50, height - 14)
            return QtCore.QRectF(0, 0, width, height)

        def paint(self, painter, option, widget=None):
            theme = self.canvas.theme
            node = self.node
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
            if not node.enabled:
                painter.setOpacity(0.55)
            selected = self.isSelected()
            border = QtGui.QColor(theme["select"] if (selected or self.drop_target) else theme["card_border"])
            pen = QtGui.QPen(border, 2.2 if (selected or self.drop_target) else 1)
            if self.drop_target:
                pen.setStyle(QtCore.Qt.PenStyle.DashLine)
            colour = self.info.get("colour") or QtGui.QColor(theme["neutral"])
            if node.kind == "term":
                self._paint_term(painter, theme, pen, colour)
            elif node.kind == "mod":
                self._paint_mod(painter, theme, pen, colour)
            else:
                self._paint_op(painter, theme, pen, colour)
            # output port
            painter.setOpacity(1.0 if node.enabled else 0.55)
            painter.setPen(QtGui.QPen(QtGui.QColor(theme["card"]), 1.5))
            painter.setBrush(colour)
            painter.drawEllipse(self.output_port(), 5, 5)
            region = self.info.get("region_colour")
            if region is not None:   # the objective this block counts towards
                painter.setOpacity(1.0)
                painter.setPen(QtGui.QPen(QtGui.QColor(theme["card"]), 1.5))
                painter.setBrush(region)
                painter.drawEllipse(QtCore.QPointF(0, 0), 4.5, 4.5)

        def _paint_term(self, painter, theme, pen, colour):
            node = self.node
            width, height = self.size
            painter.setPen(pen)
            painter.setBrush(QtGui.QColor(theme["card"]))
            painter.drawRoundedRect(QtCore.QRectF(0, 0, width, height), 10, 10)
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(colour)
            painter.drawRoundedRect(QtCore.QRectF(0, 0, 6, height), 3, 3)
            # header: name, variable pictures, value badge
            title = node_title(self.canvas.graph, self.uid) + ("" if node.enabled else "  (muted)")
            painter.setFont(_font(9.5, bold=True, italic=not node.enabled))
            painter.setPen(QtGui.QColor(theme["text"]))
            badge = self.info.get("badge", "")
            badge_width = painter.fontMetrics().horizontalAdvance(badge) + 8 if badge else 0
            pictures = self.info.get("pictures", [])
            title_width = width - 28 - badge_width - 22 * len(pictures)
            painter.drawText(QtCore.QRectF(14, 6, title_width, 22), int(QtCore.Qt.AlignmentFlag.AlignVCenter),
                             painter.fontMetrics().elidedText(title, QtCore.Qt.TextElideMode.ElideRight, int(title_width)))
            x = 14 + min(title_width, painter.fontMetrics().horizontalAdvance(title) + 6)
            for pixmap in pictures:
                painter.drawPixmap(QtCore.QRectF(x, 8, 18, 18), pixmap, QtCore.QRectF(pixmap.rect()))
                x += 21
            if badge:
                painter.setFont(_font(9, bold=True))
                painter.setPen(colour)
                painter.drawText(QtCore.QRectF(width - badge_width - 10, 6, badge_width, 22),
                                 int(QtCore.Qt.AlignmentFlag.AlignVCenter | QtCore.Qt.AlignmentFlag.AlignRight), badge)
            # the equation field
            field = self.field_rect()
            error = self.info.get("error")
            painter.setPen(QtGui.QPen(QtGui.QColor(theme["error"] if error else theme["field_border"]), 1))
            painter.setBrush(QtGui.QColor(theme["field"]))
            painter.drawRoundedRect(field, 5, 5)
            text = node.text.strip()
            variable = self.canvas.graph.variable(text)
            inner = field.adjusted(8, 0, -8, 0)
            if variable is not None:
                pixmap = variable_pixmap(variable, theme, 26)
                painter.drawPixmap(QtCore.QRectF(inner.x(), field.y() + 3, 26, 26), pixmap, QtCore.QRectF(pixmap.rect()))
                inner.setLeft(inner.left() + 32)
            painter.setFont(_mono(9.5))
            painter.setPen(QtGui.QColor(theme["text"] if text else theme["muted"]))
            shown = text or "type an equation…"
            painter.drawText(inner, int(QtCore.Qt.AlignmentFlag.AlignVCenter),
                             painter.fontMetrics().elidedText(shown, QtCore.Qt.TextElideMode.ElideRight, int(inner.width())))
            # expected range / problem
            painter.setFont(_font(8.3))
            line = QtCore.QRectF(12, 70, width - 24, 28)
            if error:
                painter.setPen(QtGui.QColor(theme["error"]))
                painter.drawText(line, int(QtCore.Qt.AlignmentFlag.AlignTop | QtCore.Qt.TextFlag.TextWordWrap),
                                 "⚠ " + error)
            else:
                painter.setPen(QtGui.QColor(theme["muted"]))
                painter.drawText(line, int(QtCore.Qt.AlignmentFlag.AlignTop | QtCore.Qt.TextFlag.TextWordWrap),
                                 self.info.get("range", ""))

        def _paint_mod(self, painter, theme, pen, colour):
            node = self.node
            width, height = self.size
            definition = MODIFIERS[node.op]
            painter.setPen(pen)
            painter.setBrush(QtGui.QColor(theme["op"]))
            painter.drawRoundedRect(QtCore.QRectF(0, 0, width, height), height / 2, height / 2)
            painter.setBrush(colour)
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.drawEllipse(QtCore.QRectF(5, 5, height - 10, height - 10))
            painter.setPen(QtGui.QColor("#ffffff"))
            painter.setFont(_font(10.5 if len(definition.symbol) <= 2 else 8, bold=True))
            painter.drawText(QtCore.QRectF(5, 5, height - 10, height - 10), QtCore.Qt.AlignmentFlag.AlignCenter,
                             definition.symbol)
            field = self.field_rect()
            error = self.info.get("error")
            if definition.value:
                painter.setPen(QtGui.QPen(QtGui.QColor(theme["error"] if error else theme["field_border"]), 1))
                painter.setBrush(QtGui.QColor(theme["field"]))
                painter.drawRoundedRect(field, 5, 5)
                variable = self.canvas.graph.variable(node.value.strip())
                if variable is not None:      # "only when" a flag: show its picture
                    pixmap = variable_pixmap(variable, theme, 20)
                    painter.drawPixmap(QtCore.QRectF(field.x() + 3, field.center().y() - 10, 20, 20), pixmap,
                                       QtCore.QRectF(pixmap.rect()))
                    field = field.adjusted(22, 0, 0, 0)
                painter.setFont(_mono(9.5))
                painter.setPen(QtGui.QColor(theme["text"]))
                painter.drawText(field.adjusted(6, 0, -4, 0), int(QtCore.Qt.AlignmentFlag.AlignVCenter),
                                 painter.fontMetrics().elidedText(node.value or "?", QtCore.Qt.TextElideMode.ElideRight,
                                                                  int(field.width() - 10)))
            else:
                painter.setFont(_font(9))
                painter.setPen(QtGui.QColor(theme["text"]))
                painter.drawText(field, int(QtCore.Qt.AlignmentFlag.AlignVCenter), definition.title)
            painter.setPen(QtGui.QPen(QtGui.QColor(theme["card"]), 1.5))
            painter.setBrush(colour)
            painter.drawEllipse(self.input_port(), 4, 4)

        def _paint_op(self, painter, theme, pen, colour):
            node = self.node
            width, height = self.size
            painter.setPen(pen)
            painter.setBrush(QtGui.QColor(theme["op"]))
            painter.drawEllipse(QtCore.QRectF(0, 0, width, height))
            painter.setPen(colour.lighter(130) if theme is DARK else colour.darker(120))
            symbol = OPERATIONS[node.op].symbol
            painter.setFont(_font(17 if len(symbol) == 1 else 10.5, bold=True))
            painter.drawText(QtCore.QRectF(0, 0, width, height), QtCore.Qt.AlignmentFlag.AlignCenter, symbol)
            count = len(node.inputs)
            painter.setFont(_font(7.5, bold=True))
            for index in range(count):
                point = self.input_port(index, count)
                painter.setPen(QtGui.QPen(QtGui.QColor(theme["card"]), 1.5))
                painter.setBrush(QtGui.QColor(theme["muted"]))
                painter.drawEllipse(point, 4, 4)
                if node.op in ORDERED:
                    painter.setPen(QtGui.QColor(theme["muted"]))
                    painter.drawText(QtCore.QRectF(point.x() + 5, point.y() - 8, 12, 12),
                                     QtCore.Qt.AlignmentFlag.AlignCenter, "ab"[index])

        # interaction ---------------------------------------------------
        def itemChange(self, change, value):
            if change == QtWidgets.QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
                node = self.canvas.graph.nodes.get(self.uid)
                if node is not None:
                    node.x, node.y = self.pos().x(), self.pos().y()
                    self.canvas.update_ropes(self.uid)
            return super().itemChange(change, value)

        def hoverEnterEvent(self, event):
            self.setToolTip(self.info.get("tooltip", ""))
            super().hoverEnterEvent(event)

        def mousePressEvent(self, event):
            if event.button() == QtCore.Qt.MouseButton.LeftButton:
                field = self._field_at(event.pos())
                if field and not (event.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier):
                    self.canvas.view.start_edit(self.uid, field)
                    event.accept()
                    return
                self._press = (self.pos(), self.canvas.snapshot())
                self.setCursor(QtCore.Qt.CursorShape.ClosedHandCursor)
            super().mousePressEvent(event)

        def _field_at(self, point):
            node = self.node
            if node.kind == "term" and self.field_rect("text").contains(point):
                return "text"
            if node.kind == "mod" and MODIFIERS[node.op].value and self.field_rect().contains(point):
                return "value"
            return None

        def mouseDoubleClickEvent(self, event):
            if self.node.kind == "term" and self.field_rect("name").contains(event.pos()):
                self.canvas.view.start_edit(self.uid, "name")
                return
            if self.node.kind == "op" and self.node.op in ORDERED:
                self.canvas.swap(self.uid)
                return
            super().mouseDoubleClickEvent(event)

        def mouseMoveEvent(self, event):
            super().mouseMoveEvent(event)
            if self._press is None or len(self.scene().selectedItems()) > 1:
                return
            target = None
            for item in self.scene().items(event.scenePos()):
                if isinstance(item, NodeItem) and item is not self:
                    target = item
                    break
            self.canvas.set_drop_target(target)

        def mouseReleaseEvent(self, event):
            super().mouseReleaseEvent(event)
            self.setCursor(QtCore.Qt.CursorShape.OpenHandCursor)
            if self._press is None:
                return
            start, snapshot = self._press
            self._press = None
            target = self.canvas.drop_target
            self.canvas.set_drop_target(None)
            if target is not None:
                self.setPos(start)
                self.canvas.combine_prompt(self.uid, target.uid, event.screenPos(), snapshot)
            elif self.pos() != start:
                self.canvas.moved(snapshot)

        def contextMenuEvent(self, event):
            if not self.isSelected():
                self.scene().clearSelection()
                self.setSelected(True)
            self.canvas.node_menu(self.uid, event.screenPos())
            event.accept()

    class OutputItem(QtWidgets.QGraphicsObject):
        """The sum: every rope ends here."""

        SIZE = 84.0

        def __init__(self, canvas):
            super().__init__()
            self.canvas = canvas
            self.label = ""
            self.colour = None
            flags = QtWidgets.QGraphicsItem.GraphicsItemFlag
            self.setFlags(flags.ItemIsMovable | flags.ItemSendsGeometryChanges)
            self.setPos(*canvas.graph.output)
            self.setZValue(2)
            self.setToolTip("The reward: the sum of everything wired here, each control step.")
            self._press = None

        def boundingRect(self):
            return QtCore.QRectF(-70, -4, self.SIZE + 140, self.SIZE + 46)

        def shape(self):
            path = QtGui.QPainterPath()
            path.addEllipse(QtCore.QRectF(0, 0, self.SIZE, self.SIZE))
            return path

        def input_port(self, index=0, count=1):
            return QtCore.QPointF(2, self.SIZE / 2)

        def paint(self, painter, option, widget=None):
            theme = self.canvas.theme
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
            colour = self.colour or QtGui.QColor(theme["neutral"])
            painter.setPen(QtGui.QPen(colour, 3))
            painter.setBrush(QtGui.QColor(theme["card"]))
            painter.drawEllipse(QtCore.QRectF(0, 0, self.SIZE, self.SIZE))
            painter.setPen(QtGui.QColor(theme["text"]))
            painter.setFont(_font(22, bold=True))
            painter.drawText(QtCore.QRectF(0, 6, self.SIZE, self.SIZE * 0.6), QtCore.Qt.AlignmentFlag.AlignCenter, "Σ")
            painter.setFont(_font(8.5))
            painter.setPen(QtGui.QColor(theme["muted"]))
            painter.drawText(QtCore.QRectF(0, self.SIZE * 0.58, self.SIZE, 18), QtCore.Qt.AlignmentFlag.AlignCenter,
                             "reward")
            if self.label:
                painter.setFont(_font(9, bold=True))
                painter.setPen(colour)
                painter.drawText(QtCore.QRectF(-70, self.SIZE + 4, self.SIZE + 140, 36),
                                 int(QtCore.Qt.AlignmentFlag.AlignHCenter | QtCore.Qt.AlignmentFlag.AlignTop
                                     | QtCore.Qt.TextFlag.TextWordWrap), self.label)

        def itemChange(self, change, value):
            if change == QtWidgets.QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
                self.canvas.graph.output = (self.pos().x(), self.pos().y())
                self.canvas.update_ropes(None)
            return super().itemChange(change, value)

        def mousePressEvent(self, event):
            self._press = (self.pos(), self.canvas.snapshot())
            super().mousePressEvent(event)

        def mouseReleaseEvent(self, event):
            super().mouseReleaseEvent(event)
            if self._press and self._press[0] != self.pos():
                self.canvas.moved(self._press[1])
            self._press = None

    class RopeItem(QtWidgets.QGraphicsPathItem):
        """The value flowing from ``child`` to its reader (or the output)."""

        def __init__(self, canvas, child):
            super().__init__()
            self.canvas, self.child = canvas, child
            self.label = QtWidgets.QGraphicsSimpleTextItem(self)
            self.label.setFont(_font(8.5, bold=True))
            self.setAcceptHoverEvents(True)
            self.setZValue(1)
            self.width, self.colour, self.muted, self.hover = 2.0, None, False, False
            self.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)

        def shape(self):
            stroker = QtGui.QPainterPathStroker()
            stroker.setWidth(14)
            return stroker.createStroke(self.path())

        def update_path(self):
            start, end = self.canvas.rope_ends(self.child)
            if start is None:
                return
            distance = max(abs(end.x() - start.x()), 40.0)
            sag = min(36.0, 0.12 * (abs(end.x() - start.x()) + abs(end.y() - start.y())))
            path = QtGui.QPainterPath(start)
            path.cubicTo(QtCore.QPointF(start.x() + distance * 0.5, start.y() + sag),
                         QtCore.QPointF(end.x() - distance * 0.5, end.y() + sag), end)
            self.setPath(path)
            middle = path.pointAtPercent(0.5)
            rect = self.label.boundingRect()
            self.label.setPos(middle.x() - rect.width() / 2, middle.y() + 5)
            self._restyle()

        def set_style(self, colour, width, label, muted, tooltip):
            self.colour, self.width, self.muted = colour, width, muted
            self.label.setText(label)
            self.label.setBrush(colour)
            self.setToolTip(tooltip)
            self.update_path()

        def _restyle(self):
            colour = self.colour or QtGui.QColor(self.canvas.theme["neutral"])
            pen = QtGui.QPen(colour, self.width + (2 if self.hover else 0))
            pen.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
            if self.muted:
                pen.setStyle(QtCore.Qt.PenStyle.DashLine)
                pen.setColor(QtGui.QColor(self.canvas.theme["off"]))
            self.setPen(pen)

        def hoverEnterEvent(self, event):
            self.hover = True
            self._restyle()

        def hoverLeaveEvent(self, event):
            self.hover = False
            self._restyle()

        def mousePressEvent(self, event):
            if event.button() == QtCore.Qt.MouseButton.LeftButton:
                self.canvas.select(self.child)
            event.accept()

        def contextMenuEvent(self, event):
            self.canvas.rope_menu(self.child, event.screenPos())
            event.accept()

    class RegionItem(QtWidgets.QGraphicsPathItem):
        """One objective of the vector reward: a translucent polygon behind the blocks.

        Only the right button reaches it (its menu); clicks and drags pass through
        to the canvas, so blocks inside stay easy to select and move.
        """

        def __init__(self, canvas, name, colour):
            super().__init__()
            self.canvas, self.name, self.colour = canvas, name, QtGui.QColor(colour)
            self.setZValue(-1)
            self.setAcceptedMouseButtons(QtCore.Qt.MouseButton.RightButton)
            self.header = RegionHeader(self)
            self.update_shape()

        @property
        def region(self) -> Region:
            return self.canvas.graph.region(self.name)

        def update_shape(self, offset=(0.0, 0.0)):
            region = self.region
            dx, dy = offset
            path = QtGui.QPainterPath()
            path.addPolygon(QtGui.QPolygonF([QtCore.QPointF(x + dx, y + dy) for x, y in region.points]))
            path.closeSubpath()
            self.setPath(path)
            fill = QtGui.QColor(self.colour)
            fill.setAlpha(30)
            self.setBrush(fill)
            pen = QtGui.QPen(self.colour, 1.8, QtCore.Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            self.setPen(pen)
            left, top, _, _ = region.bounds()
            self.header.setPos(left + dx, top + dy - self.header.HEIGHT - 2)

        def contextMenuEvent(self, event):
            self.canvas.region_menu(self.name, event.screenPos(), event.scenePos())
            event.accept()

    class RegionHeader(QtWidgets.QGraphicsObject):
        """The region's name tag: drag it to move the outline, double-click to rename."""

        HEIGHT = 22.0

        def __init__(self, region_item):
            super().__init__()
            self.region_item = region_item
            self.label = ""
            self.setZValue(3)
            self.setAcceptHoverEvents(True)
            self.setCursor(QtCore.Qt.CursorShape.SizeAllCursor)
            self.setToolTip("An objective of the vector reward: every block chain mostly inside belongs to it.\n"
                            "Drag to move the outline · double-click to rename · right-click for more")
            self._press = None

        def text(self):
            name = self.region_item.name
            return f"◆ {name}" + (f"   {self.label}" if self.label else "")

        def boundingRect(self):
            metrics = QtGui.QFontMetricsF(_font(9, bold=True))
            return QtCore.QRectF(0, 0, metrics.horizontalAdvance(self.text()) + 18, self.HEIGHT)

        def paint(self, painter, option, widget=None):
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
            rect = self.boundingRect()
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(self.region_item.colour)
            painter.drawRoundedRect(rect, 7, 7)
            painter.setPen(QtGui.QColor("#0c1524"))
            painter.setFont(_font(9, bold=True))
            painter.drawText(rect.adjusted(9, 0, -6, 0), QtCore.Qt.AlignmentFlag.AlignVCenter, self.text())

        def set_label(self, label):
            if label != self.label:
                self.prepareGeometryChange()
                self.label = label
                self.update()

        def mousePressEvent(self, event):
            if event.button() == QtCore.Qt.MouseButton.LeftButton:
                self._press = event.scenePos()
                event.accept()
                return
            super().mousePressEvent(event)

        def mouseMoveEvent(self, event):
            if self._press is not None:
                delta = event.scenePos() - self._press
                self.region_item.update_shape((delta.x(), delta.y()))
                return
            super().mouseMoveEvent(event)

        def mouseReleaseEvent(self, event):
            if self._press is not None and event.button() == QtCore.Qt.MouseButton.LeftButton:
                delta = event.scenePos() - self._press
                self._press = None
                if abs(delta.x()) + abs(delta.y()) > 0.5:
                    # Deferred: the move rebuilds the scene, which deletes this item.
                    canvas, name = self.region_item.canvas, self.region_item.name
                    QtCore.QTimer.singleShot(0, lambda: canvas.move_region(name, delta.x(), delta.y()))
                return
            super().mouseReleaseEvent(event)

        def mouseDoubleClickEvent(self, event):
            canvas, name = self.region_item.canvas, self.region_item.name
            QtCore.QTimer.singleShot(0, lambda: canvas.rename_region_prompt(name))
            event.accept()

        def contextMenuEvent(self, event):
            self.region_item.canvas.region_menu(self.region_item.name, event.screenPos(), event.scenePos())
            event.accept()

    class GraphScene(QtWidgets.QGraphicsScene):
        def __init__(self, canvas):
            super().__init__()
            self.canvas = canvas

        def drawBackground(self, painter, rect):
            theme = self.canvas.theme
            painter.fillRect(rect, QtGui.QColor(theme["canvas"]))
            step = 24
            painter.setPen(QtGui.QPen(QtGui.QColor(theme["dots"]), 2))
            left, top = int(rect.left()) - int(rect.left()) % step, int(rect.top()) - int(rect.top()) % step
            points = [QtCore.QPointF(x, y) for x in range(left, int(rect.right()) + step, step)
                      for y in range(top, int(rect.bottom()) + step, step)]
            if len(points) < 40000:
                painter.drawPoints(points)

    class GraphView(QtWidgets.QGraphicsView):
        """Zoom with Ctrl+wheel, pan with the middle button (or Space + drag), edit in place."""

        def __init__(self, canvas, scene):
            super().__init__(scene)
            self.canvas = canvas
            self.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
            self.setDragMode(QtWidgets.QGraphicsView.DragMode.RubberBandDrag)
            self.setTransformationAnchor(QtWidgets.QGraphicsView.ViewportAnchor.AnchorUnderMouse)
            self.setViewportUpdateMode(QtWidgets.QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
            self.setAcceptDrops(True)
            self.setMinimumHeight(220)
            self.editor = ExpressionLine("", self.viewport())
            self.editor.hide()
            self.editor.editingFinished.connect(self._finish_edit)
            self.editor.textEdited.connect(self._live_edit)
            self.editor.installEventFilter(self)
            self._editing = None        # (uid, field, original text, snapshot)
            self._pan = None
            self.draw_mode = None       # (kind "rect"|"lasso", region to redraw or None)
            self._draw_points = []
            self._draw_item = None

        # drawing objective regions ------------------------------------
        def start_drawing(self, kind, name=None):
            self._finish_edit()
            self.cancel_drawing()
            self.draw_mode = (kind, name)
            self.setDragMode(QtWidgets.QGraphicsView.DragMode.NoDrag)
            self.viewport().setCursor(QtCore.Qt.CursorShape.CrossCursor)
            self.setFocus()

        def cancel_drawing(self):
            if self._draw_item is not None and self._draw_item.scene() is self.scene():
                self.scene().removeItem(self._draw_item)
            self._draw_item = None
            self._draw_points = []
            if self.draw_mode is not None:
                self.draw_mode = None
                self.setDragMode(QtWidgets.QGraphicsView.DragMode.RubberBandDrag)
                self.viewport().unsetCursor()

        def _draw_path(self):
            kind = self.draw_mode[0]
            path = QtGui.QPainterPath()
            if kind == "rect" and len(self._draw_points) >= 2:
                path.addRect(QtCore.QRectF(self._draw_points[0], self._draw_points[-1]).normalized())
            elif self._draw_points:
                path.addPolygon(QtGui.QPolygonF(self._draw_points))
                if len(self._draw_points) > 2:
                    path.closeSubpath()
            self._draw_item.setPath(path)

        # editing in place ----------------------------------------------
        def start_edit(self, uid, field):
            self._finish_edit()
            item = self.canvas.items.get(uid)
            if item is None:
                return
            node = item.node
            text = {"text": node.text, "value": node.value, "name": node.name or ""}[field]
            self._editing = (uid, field, text, self.canvas.snapshot())
            rect = self.mapFromScene(item.mapToScene(item.field_rect(field))).boundingRect()
            scale = self.transform().m11()
            self.editor.setFont(_mono(max(7.0, 9.5 * scale)) if field != "name" else _font(max(7.0, 9.5 * scale), True))
            self.editor.set_variables(self.canvas.graph.variables)
            self.editor.setPlaceholderText({"text": "equation, e.g. cos(phi)", "value": "number or expression",
                                            "name": node_title(self.canvas.graph, uid)}[field])
            self.editor.setGeometry(rect.adjusted(-1, -1, 1, 1))
            self.editor.setText(text)
            self.editor.show()
            self.editor.setFocus()
            self.editor.selectAll() if field != "text" or not text else self.editor.end(False)

        def _live_edit(self, text):
            if self._editing and self._editing[1] != "name":
                uid, field = self._editing[:2]
                self.canvas.live_text(uid, field, text)

        def _finish_edit(self):
            if not self._editing:
                return
            uid, field, original, snapshot = self._editing
            self._editing = None
            text = self.editor.text()
            self.editor.hide()
            self.canvas.commit_text(uid, field, text, original, snapshot)

        def cancel_edit(self):
            if not self._editing:
                return
            uid, field, original, _ = self._editing
            self._editing = None
            self.editor.hide()
            self.canvas.live_text(uid, field, original)

        def eventFilter(self, watched, event):
            if (watched is self.editor and event.type() == QtCore.QEvent.Type.KeyPress
                    and event.key() == QtCore.Qt.Key.Key_Escape and not self.editor.completer_.popup().isVisible()):
                self.cancel_edit()
                return True
            return super().eventFilter(watched, event)

        # navigation ----------------------------------------------------
        def wheelEvent(self, event):
            if event.modifiers() & QtCore.Qt.KeyboardModifier.ControlModifier:
                self._finish_edit()
                factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
                scale = self.transform().m11() * factor
                if 0.2 <= scale <= 2.5:
                    self.scale(factor, factor)
                return
            super().wheelEvent(event)

        def mousePressEvent(self, event):
            if event.button() == QtCore.Qt.MouseButton.MiddleButton:
                self._pan = event.position()
                self.setCursor(QtCore.Qt.CursorShape.ClosedHandCursor)
                return
            self._finish_edit()
            if self.draw_mode is not None:
                if event.button() == QtCore.Qt.MouseButton.LeftButton:
                    point = self.mapToScene(event.position().toPoint())
                    self._draw_points = [point, point]
                    self._draw_item = QtWidgets.QGraphicsPathItem()
                    pen = QtGui.QPen(QtGui.QColor(self.canvas.theme["accent"]), 2, QtCore.Qt.PenStyle.DashLine)
                    pen.setCosmetic(True)
                    self._draw_item.setPen(pen)
                    self._draw_item.setZValue(5)
                    self.scene().addItem(self._draw_item)
                    self._draw_path()
                elif event.button() == QtCore.Qt.MouseButton.RightButton:
                    self.cancel_drawing()
                    self.canvas.drawing_cancelled()
                return
            super().mousePressEvent(event)

        def mouseMoveEvent(self, event):
            if self._pan is not None:
                delta = event.position() - self._pan
                self._pan = event.position()
                self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - int(delta.x()))
                self.verticalScrollBar().setValue(self.verticalScrollBar().value() - int(delta.y()))
                return
            if self.draw_mode is not None:
                if self._draw_points:
                    point = self.mapToScene(event.position().toPoint())
                    if self.draw_mode[0] == "rect":
                        self._draw_points[-1] = point
                    else:
                        last = self._draw_points[-1]
                        if math.hypot(point.x() - last.x(), point.y() - last.y()) * self.transform().m11() >= 4:
                            self._draw_points.append(point)
                    self._draw_path()
                return
            super().mouseMoveEvent(event)

        def mouseReleaseEvent(self, event):
            if self._pan is not None and event.button() == QtCore.Qt.MouseButton.MiddleButton:
                self._pan = None
                self.unsetCursor()
                return
            if self.draw_mode is not None:
                if event.button() == QtCore.Qt.MouseButton.LeftButton and self._draw_points:
                    kind, name = self.draw_mode
                    points = [(point.x(), point.y()) for point in self._draw_points]
                    self.cancel_drawing()
                    self.canvas.finish_region(kind, points, name)
                return
            super().mouseReleaseEvent(event)

        def mouseDoubleClickEvent(self, event):
            if self.draw_mode is not None:
                return
            if not any(isinstance(item, (NodeItem, RopeItem, OutputItem, RegionHeader))
                       for item in self.items(event.position().toPoint())):
                self.canvas.add_block(self.mapToScene(event.position().toPoint()), edit=True)
                return
            super().mouseDoubleClickEvent(event)

        def contextMenuEvent(self, event):
            if self.itemAt(event.pos()) is not None:
                super().contextMenuEvent(event)
                return
            self.canvas.canvas_menu(self.mapToScene(event.pos()), event.globalPos())

        def keyPressEvent(self, event):
            key, modifiers = event.key(), event.modifiers()
            control = modifiers & QtCore.Qt.KeyboardModifier.ControlModifier
            if key == QtCore.Qt.Key.Key_Escape and self.draw_mode is not None:
                self.cancel_drawing()
                self.canvas.drawing_cancelled()
            elif key in (QtCore.Qt.Key.Key_Delete, QtCore.Qt.Key.Key_Backspace):
                self.canvas.delete_selected()
            elif control and key == QtCore.Qt.Key.Key_D:
                self.canvas.duplicate_selected()
            elif key == QtCore.Qt.Key.Key_F and not control:
                self.canvas.fit()
            elif key == QtCore.Qt.Key.Key_M and not control:
                self.canvas.toggle_mute_selected()
            elif key in (QtCore.Qt.Key.Key_Return, QtCore.Qt.Key.Key_Enter, QtCore.Qt.Key.Key_F2):
                selected = self.canvas.selected()
                if len(selected) == 1:
                    node = self.canvas.graph.nodes[selected[0]]
                    if node.kind == "term" or (node.kind == "mod" and MODIFIERS[node.op].value):
                        self.start_edit(selected[0], "text" if node.kind == "term" else "value")
            else:
                super().keyPressEvent(event)

        # drops from the library and the variables --------------------
        def _accepts(self, event):
            mime = event.mimeData()
            return mime.hasFormat(MIME_TEMPLATE) or mime.hasFormat(MIME_VARIABLE)

        def dragEnterEvent(self, event):
            if self._accepts(event):
                event.acceptProposedAction()
            else:
                event.ignore()

        def dragMoveEvent(self, event):
            if not self._accepts(event):
                event.ignore()
                return
            event.acceptProposedAction()
            target = self._node_at(event.position().toPoint())
            if event.mimeData().hasFormat(MIME_VARIABLE):
                self.canvas.set_drop_target(self.canvas.items.get(target) if target else None)

        def dragLeaveEvent(self, event):
            self.canvas.set_drop_target(None)

        def _node_at(self, point):
            for item in self.items(point):
                if isinstance(item, NodeItem):
                    return item.uid
                if isinstance(item, RopeItem):
                    return item.child
            return None

        def dropEvent(self, event):
            self.canvas.set_drop_target(None)
            point = event.position().toPoint()
            position = self.mapToScene(point)
            mime = event.mimeData()
            if mime.hasFormat(MIME_VARIABLE):
                name = bytes(mime.data(MIME_VARIABLE)).decode("utf-8")
                target = self._node_at(point)
                if target is not None:
                    self.canvas.apply_flag(target, name)
                else:
                    self.canvas.add_block(position, text=name)
            elif mime.hasFormat(MIME_TEMPLATE):
                data = json.loads(bytes(mime.data(MIME_TEMPLATE)).decode("utf-8"))
                self.canvas.add_template(data["expression"], data.get("title", ""), position)
            event.acceptProposedAction()

    # ----------------------------------------------------------------------
    # Side panels
    # ----------------------------------------------------------------------

    class LibraryTree(QtWidgets.QTreeWidget):
        """Ready-made blocks: drag onto the canvas or double-click."""

        def __init__(self, canvas):
            super().__init__()
            self.canvas = canvas
            self.setHeaderHidden(True)
            self.setDragEnabled(True)
            self.setDragDropMode(QtWidgets.QAbstractItemView.DragDropMode.DragOnly)
            self.setIndentation(12)
            self.setMinimumWidth(170)
            basics = QtWidgets.QTreeWidgetItem(self, ["Basics"])
            for title, expression, help_text in (("Empty block", "", "A block with an empty equation"),
                                                 ("Constant", "1", "A fixed number each step")):
                self._entry(basics, title, expression, help_text)
            groups = {}
            for template in TEMPLATES:
                parent = groups.get(template.category)
                if parent is None:
                    parent = groups[template.category] = QtWidgets.QTreeWidgetItem(self, [template.category])
                self._entry(parent, template.title, template.expression, template.help)
            self.expandAll()
            self.itemDoubleClicked.connect(self._double_clicked)

        def _entry(self, parent, title, expression, help_text):
            item = QtWidgets.QTreeWidgetItem(parent, [title])
            item.setData(0, QtCore.Qt.ItemDataRole.UserRole, {"title": title, "expression": expression})
            item.setToolTip(0, f"{help_text}\n\n{expression or '(empty)'}\n\nDrag onto the canvas, or double-click.")

        def startDrag(self, actions):
            item = self.currentItem()
            data = item.data(0, QtCore.Qt.ItemDataRole.UserRole) if item else None
            if not data:
                return
            mime = QtCore.QMimeData()
            mime.setData(MIME_TEMPLATE, json.dumps(data).encode("utf-8"))
            mime.setText(data["expression"])
            drag = QtGui.QDrag(self)
            drag.setMimeData(mime)
            drag.exec(QtCore.Qt.DropAction.CopyAction)

        def _double_clicked(self, item):
            data = item.data(0, QtCore.Qt.ItemDataRole.UserRole)
            if data:
                self.canvas.add_template(data["expression"], data["title"], None)

    class VariableList(QtWidgets.QListWidget):
        def __init__(self, canvas):
            super().__init__()
            self.canvas = canvas
            self.setDragEnabled(True)
            self.setDragDropMode(QtWidgets.QAbstractItemView.DragDropMode.DragOnly)
            self.setIconSize(QtCore.QSize(30, 30))
            self.setWordWrap(True)
            self.itemDoubleClicked.connect(lambda item: canvas.edit_variable(item.data(QtCore.Qt.ItemDataRole.UserRole)))
            self.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
            self.customContextMenuRequested.connect(self._menu)

        def startDrag(self, actions):
            item = self.currentItem()
            if item is None:
                return
            name = item.data(QtCore.Qt.ItemDataRole.UserRole)
            mime = QtCore.QMimeData()
            mime.setData(MIME_VARIABLE, name.encode("utf-8"))
            mime.setText(name)
            drag = QtGui.QDrag(self)
            drag.setMimeData(mime)
            drag.setPixmap(item.icon().pixmap(30, 30))
            drag.exec(QtCore.Qt.DropAction.CopyAction)

        def _menu(self, point):
            item = self.itemAt(point)
            if item is None:
                return
            name = item.data(QtCore.Qt.ItemDataRole.UserRole)
            menu = QtWidgets.QMenu(self)
            menu.addAction("Edit…", lambda: self.canvas.edit_variable(name))
            menu.addAction("Add as a block", lambda: self.canvas.add_block(None, text=name))
            menu.addAction("Copy name", lambda: QtWidgets.QApplication.clipboard().setText(name))
            menu.addSeparator()
            menu.addAction("Delete", lambda: self.canvas.delete_variable(name))
            menu.exec(self.mapToGlobal(point))

    class VariableDialog(QtWidgets.QDialog):
        """A named expression: a flag from a range (with its picture) or any equation."""

        def __init__(self, canvas, variable: Variable | None = None, flag=True):
            super().__init__(canvas)
            self.canvas = canvas
            self.original = variable
            self.image = variable.image if variable else ""
            self.setWindowTitle("Edit variable" if variable else ("New flag" if flag else "New variable"))
            layout = QtWidgets.QVBoxLayout(self)
            parsed = parse_range_flag(variable.text) if variable else None
            self.mode = QtWidgets.QComboBox()
            self.mode.addItems(["Flag: 1 while a signal is in a range, else 0", "Any equation"])
            self.mode.setCurrentIndex(0 if (flag and variable is None) or parsed else 1)
            layout.addWidget(self.mode)
            form = QtWidgets.QFormLayout()
            self.name = QtWidgets.QLineEdit(variable.name if variable else "")
            self.name.setPlaceholderText("short name, e.g. upright")
            form.addRow("Name", self.name)
            self.signal = QtWidgets.QComboBox()
            for label, expression, degrees in FLAG_SIGNALS:
                self.signal.addItem(label, (expression, degrees))
            self.low_on, self.low = QtWidgets.QCheckBox("from"), QtWidgets.QDoubleSpinBox()
            self.high_on, self.high = QtWidgets.QCheckBox("to"), QtWidgets.QDoubleSpinBox()
            for spin in (self.low, self.high):
                spin.setRange(-1e6, 1e6)
                spin.setDecimals(4)
                spin.setSingleStep(1)
            self.low_on.setChecked(True)
            self.high_on.setChecked(True)
            self.low.setValue(-5)
            self.high.setValue(5)
            if parsed:
                signal, low, high, degrees = parsed
                index = next((i for i, (_, expr, deg) in enumerate(FLAG_SIGNALS) if expr == signal and deg == degrees), -1)
                if index >= 0:
                    self.signal.setCurrentIndex(index)
                self.low_on.setChecked(low is not None)
                self.high_on.setChecked(high is not None)
                if low is not None:
                    self.low.setValue(low)
                if high is not None:
                    self.high.setValue(high)
            bounds = QtWidgets.QHBoxLayout()
            for widget in (self.low_on, self.low, self.high_on, self.high):
                bounds.addWidget(widget)
            self.flag_rows = [QtWidgets.QLabel("Signal"), self.signal, QtWidgets.QLabel("Range"), bounds]
            form.addRow(self.flag_rows[0], self.signal)
            form.addRow(self.flag_rows[2], bounds)
            self.expression = ExpressionLine(variable.text if variable and not parsed else "", self,
                                             [item for item in canvas.graph.variables if item is not variable])
            self.expression.setPlaceholderText("e.g. (abs(phi) < 0.1) * (abs(x) < 0.2)")
            form.addRow("Equation", self.expression)
            self.note = QtWidgets.QLineEdit(variable.note if variable else "")
            self.note.setPlaceholderText("what it means, e.g. pole within ±5°")
            form.addRow("Meaning", self.note)
            icon_row = QtWidgets.QHBoxLayout()
            self.icon = QtWidgets.QLineEdit(variable.icon if variable else "")
            self.icon.setMaxLength(3)
            self.icon.setPlaceholderText("badge, e.g. ↑ or ok")
            self.icon.setMaximumWidth(120)
            choose = QtWidgets.QPushButton("Image…")
            choose.clicked.connect(self._choose_image)
            clear = QtWidgets.QPushButton("No image")
            clear.clicked.connect(self._clear_image)
            self.preview = QtWidgets.QLabel()
            icon_row.addWidget(self.icon)
            icon_row.addWidget(choose)
            icon_row.addWidget(clear)
            icon_row.addStretch()
            icon_row.addWidget(self.preview)
            form.addRow("Picture", icon_row)
            layout.addLayout(form)
            self.result_label = QtWidgets.QLabel()
            self.result_label.setWordWrap(True)
            layout.addWidget(self.result_label)
            buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                                 | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
            buttons.accepted.connect(self._accept)
            buttons.rejected.connect(self.reject)
            self.ok = buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok)
            layout.addWidget(buttons)
            for signal in (self.mode.currentIndexChanged, self.signal.currentIndexChanged, self.low.valueChanged,
                           self.high.valueChanged, self.low_on.toggled, self.high_on.toggled, self.name.textChanged,
                           self.expression.textChanged, self.icon.textChanged, self.note.textChanged):
                signal.connect(self._update)
            self._update()
            self.resize(560, 0)

        def _choose_image(self):
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Picture", "", "Images (*.png *.jpg *.jpeg *.svg *.bmp)")
            if path:
                image = QtGui.QImage(path)
                if image.isNull():
                    return
                image = image.scaled(96, 96, QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                                     QtCore.Qt.TransformationMode.SmoothTransformation)
                buffer = QtCore.QBuffer()
                buffer.open(QtCore.QIODevice.OpenModeFlag.WriteOnly)
                image.save(buffer, "PNG")
                self.image = base64.b64encode(bytes(buffer.data())).decode("ascii")
                self._update()

        def _clear_image(self):
            self.image = ""
            self._update()

        def text(self):
            if self.mode.currentIndex() == 1:
                return self.expression.text().strip()
            signal, degrees = self.signal.currentData()
            return range_flag(signal, self.low.value() if self.low_on.isChecked() else None,
                              self.high.value() if self.high_on.isChecked() else None, degrees)

        def variable(self):
            return Variable(self.name.text().strip(), self.text(), self.note.text().strip(), self.icon.text().strip(),
                            self.image)

        def _update(self):
            flag = self.mode.currentIndex() == 0
            for widget in (self.signal, self.low_on, self.low, self.high_on, self.high, self.flag_rows[0],
                           self.flag_rows[2]):
                widget.setVisible(flag)
            self.expression.setVisible(not flag)
            if not self.name.text().strip() and flag and self.original is None:
                signal = self.signal.currentData()[0]
                stem = re.sub(r"\W+", "_", signal.replace("abs(", "abs_")).strip("_")
                self.name.setPlaceholderText(f"e.g. {stem}_ok")
            problem = check_variable_name(self.name.text().strip(), self.canvas.graph.variables,
                                          current=self.original.name if self.original else "")
            try:
                text = self.text()
                if not problem:
                    others = [item for item in self.canvas.graph.variables if item is not self.original]
                    problem = check_text(text, others) if text else "Write an equation"
            except ValueError as error:
                text, problem = "", str(error)
            theme = _theme(self)
            self.result_label.setText(f"⚠ {problem}" if problem else f"{self.name.text().strip()} = {text}")
            self.result_label.setStyleSheet(f"color:{theme['error'] if problem else theme['muted']};")
            self.ok.setEnabled(not problem)
            if text:
                self.preview.setPixmap(variable_pixmap(Variable(self.name.text() or "v", text, "",
                                                                self.icon.text(), self.image), theme, 40))

        def _accept(self):
            if self.ok.isEnabled():
                self.accept()

    # ----------------------------------------------------------------------
    # Episode panel
    # ----------------------------------------------------------------------

    class TracePlot(QtWidgets.QWidget):
        """A small time plot in the replay-centre style: several curves and a draggable cursor."""

        cursorMoved = QtCore.Signal(int)

        def __init__(self, title, unit="", parent=None):
            super().__init__(parent)
            self.title, self.unit = title, unit
            self.time = None
            self.series = []            # (values, colour, width, label)
            self.cursor = None
            self.setMinimumHeight(110)
            self.setMouseTracking(True)
            self.setToolTip("Click or drag to move the cursor through the episode.")

        def set_data(self, time_values, series):
            self.time = None if time_values is None else np.asarray(time_values, dtype=np.float64)
            self.series = [item for item in series if item[0] is not None and len(item[0])]
            self.update()

        def set_cursor(self, index):
            self.cursor = index
            self.update()

        def _plot_rect(self):
            return QtCore.QRectF(self.rect()).adjusted(52, 20, -10, -20)

        def paintEvent(self, event):
            theme = _theme(self)
            painter = QtGui.QPainter(self)
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
            painter.fillRect(self.rect(), QtGui.QColor(theme["plot"]))
            painter.setFont(_font(8.5, bold=True))
            painter.setPen(QtGui.QColor(theme["text"]))
            title = self.title + (f" ({self.unit})" if self.unit else "")
            painter.drawText(QtCore.QPointF(8, 14), title)
            x = 14 + painter.fontMetrics().horizontalAdvance(title)
            painter.setFont(_font(8))
            for _, colour, _, label in self.series:
                if label:
                    painter.setPen(QtGui.QColor(colour))
                    text = "━ " + label
                    painter.drawText(QtCore.QPointF(x, 14), text)
                    x += painter.fontMetrics().horizontalAdvance(text) + 10
            plot = self._plot_rect()
            if self.time is None or not self.series or plot.width() < 20 or plot.height() < 20:
                painter.setPen(QtGui.QColor(theme["muted"]))
                painter.drawText(plot, QtCore.Qt.AlignmentFlag.AlignCenter, "No episode loaded")
                return
            time_values = self.time
            t0, t1 = float(time_values[0]), float(time_values[-1]) if time_values[-1] > time_values[0] else time_values[0] + 1
            stacked = np.concatenate([np.asarray(values, dtype=np.float64) for values, *_ in self.series])
            stacked = stacked[np.isfinite(stacked)]
            low, high = (float(stacked.min()), float(stacked.max())) if stacked.size else (-1.0, 1.0)
            if high - low < 1e-12:
                low, high = low - 1, high + 1
            pad = 0.06 * (high - low)
            low, high = low - pad, high + pad

            def to_x(value):
                return plot.left() + (value - t0) / (t1 - t0) * plot.width()

            def to_y(value):
                return plot.bottom() - (value - low) / (high - low) * plot.height()

            painter.setFont(_font(7.5))
            for tick in _nice_ticks(low, high, 4):
                y = to_y(tick)
                painter.setPen(QtGui.QPen(QtGui.QColor(theme["grid"]), 1))
                painter.drawLine(QtCore.QPointF(plot.left(), y), QtCore.QPointF(plot.right(), y))
                painter.setPen(QtGui.QColor(theme["muted"]))
                painter.drawText(QtCore.QRectF(0, y - 7, plot.left() - 5, 14),
                                 int(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter),
                                 f"{tick:.4g}")
            for tick in _nice_ticks(t0, t1, 6):
                x_position = to_x(tick)
                painter.setPen(QtGui.QPen(QtGui.QColor(theme["grid"]), 1))
                painter.drawLine(QtCore.QPointF(x_position, plot.top()), QtCore.QPointF(x_position, plot.bottom()))
                painter.setPen(QtGui.QColor(theme["muted"]))
                painter.drawText(QtCore.QRectF(x_position - 30, plot.bottom() + 2, 60, 14),
                                 QtCore.Qt.AlignmentFlag.AlignHCenter, f"{tick:.4g} s")
            if low < 0 < high:
                painter.setPen(QtGui.QPen(QtGui.QColor(theme["muted"]), 1, QtCore.Qt.PenStyle.DotLine))
                painter.drawLine(QtCore.QPointF(plot.left(), to_y(0)), QtCore.QPointF(plot.right(), to_y(0)))
            painter.setClipRect(plot.adjusted(-1, -1, 1, 1))
            columns = max(int(plot.width()), 2)
            for values, colour, width, _ in self.series:
                values = np.asarray(values, dtype=np.float64)
                count = min(len(values), len(time_values))
                if count < 2:
                    continue
                times, values = time_values[:count], values[:count]
                path = QtGui.QPainterPath()
                if count > 3 * columns:
                    # Envelope per pixel column keeps spikes visible.
                    bins = np.minimum(((times - t0) / (t1 - t0) * (columns - 1)).astype(int), columns - 1)
                    order = np.flatnonzero(np.diff(bins, prepend=-1))
                    lows = np.minimum.reduceat(values, order)
                    highs = np.maximum.reduceat(values, order)
                    first = True
                    for position, a, b in zip(order, lows, highs):
                        x_position = to_x(times[position])
                        for value in (a, b):
                            if first:
                                path.moveTo(x_position, to_y(value))
                                first = False
                            else:
                                path.lineTo(x_position, to_y(value))
                else:
                    path.moveTo(to_x(times[0]), to_y(values[0]))
                    for t, value in zip(times[1:], values[1:]):
                        path.lineTo(to_x(t), to_y(value))
                pen = QtGui.QPen(QtGui.QColor(colour), width)
                painter.setPen(pen)
                painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
                painter.drawPath(path)
            painter.setClipping(False)
            if self.cursor is not None and 0 <= self.cursor < len(time_values):
                x_position = to_x(time_values[self.cursor])
                painter.setPen(QtGui.QPen(QtGui.QColor(theme["text"]), 1))
                painter.drawLine(QtCore.QPointF(x_position, plot.top()), QtCore.QPointF(x_position, plot.bottom()))

        def _seek(self, event):
            if self.time is None or len(self.time) < 2:
                return
            plot = self._plot_rect()
            fraction = min(1.0, max(0.0, (event.position().x() - plot.left()) / plot.width()))
            value = self.time[0] + fraction * (self.time[-1] - self.time[0])
            self.cursorMoved.emit(int(np.clip(np.searchsorted(self.time, value), 0, len(self.time) - 1)))

        def mousePressEvent(self, event):
            if event.button() == QtCore.Qt.MouseButton.LeftButton:
                self._seek(event)

        def mouseMoveEvent(self, event):
            if event.buttons() & QtCore.Qt.MouseButton.LeftButton:
                self._seek(event)

    class EpisodePanel(QtWidgets.QWidget):
        """Pick a run and one of its recorded episodes; the canvas recomputes the reward on it."""

        episodesChanged = QtCore.Signal()
        cursorChanged = QtCore.Signal(int)
        modeChanged = QtCore.Signal()
        useReward = QtCore.Signal(str)

        def __init__(self, parent=None):
            super().__init__(parent)
            self._runs_loaded = False
            self._cache = {}                # path -> EpisodeReplay
            self._paths = []                # episodes of the selected run, newest first
            self.episode = None
            self.index = 0
            layout = QtWidgets.QVBoxLayout(self)
            layout.setContentsMargins(0, 4, 0, 0)
            top = QtWidgets.QHBoxLayout()
            top.addWidget(QtWidgets.QLabel("<b>Episode</b>"))
            self.run_combo = QtWidgets.QComboBox()
            self.run_combo.setMinimumContentsLength(12)
            self.run_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            self.run_combo.setToolTip("Run whose recorded episodes to use")
            self.run_combo.activated.connect(self._run_chosen)
            top.addWidget(self.run_combo, 2)
            self.episode_combo = QtWidgets.QComboBox()
            self.episode_combo.setMinimumContentsLength(16)
            self.episode_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            self.episode_combo.setToolTip("Recorded episode of the run, newest first")
            self.episode_combo.currentIndexChanged.connect(self._episode_chosen)
            top.addWidget(self.episode_combo, 3)
            self.older = self._tool("◀", "Older episode", lambda: self._step(1))
            self.newer = self._tool("▶", "Newer episode", lambda: self._step(-1))
            self.newest = self._tool("Newest", "Newest episode of the run (refreshes the list)", self.select_newest)
            self.browse = self._tool("Open file…", "Open any recorded episode (.npz)", self._open_file)
            for button in (self.older, self.newer, self.newest, self.browse):
                top.addWidget(button)
            layout.addLayout(top)
            # Second row, so the panel fits an embedded page (combos sized to a short width).
            top = QtWidgets.QHBoxLayout()
            top.addWidget(QtWidgets.QLabel("Average over"))
            self.average = QtWidgets.QComboBox()
            for key, label in AVERAGE_OVER:
                self.average.addItem(label, int(key))
            self.average.setToolTip("Rope numbers and colours average over this many episodes, ending at the selected one")
            self.average.currentIndexChanged.connect(lambda *_: self.episodesChanged.emit())
            top.addWidget(self.average)
            top.addWidget(QtWidgets.QLabel("Ropes show"))
            self.mode = QtWidgets.QComboBox()
            for key, label in COLOUR_MODES:
                self.mode.addItem(label, key)
            self.mode.setToolTip("What the rope colours and numbers show")
            self.mode.currentIndexChanged.connect(lambda *_: self.modeChanged.emit())
            top.addWidget(self.mode)
            for combo, length in ((self.average, 14), (self.mode, 22)):
                combo.setMinimumContentsLength(length)
                combo.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            self.use_reward = self._tool("Use its reward", "Load the reward this episode was recorded with onto the canvas",
                                         self._use_reward)
            top.addWidget(self.use_reward)
            top.addStretch()
            layout.addLayout(top)
            self.summary = QtWidgets.QLabel("No episode loaded: rope colours show typical values over many states. "
                                            "Pick a run above, or open an episode file.")
            self.summary.setWordWrap(True)
            layout.addWidget(self.summary)
            grid = QtWidgets.QGridLayout()
            grid.setSpacing(4)
            self.plots = [TracePlot("Cart position x", "m"), TracePlot("Pole angle φ from upright", "°"),
                          TracePlot("Command u", "V"), TracePlot("Reward per step")]
            for index, plot in enumerate(self.plots):
                plot.cursorMoved.connect(self.set_index)
                grid.addWidget(plot, index // 2, index % 2)
            layout.addLayout(grid, 1)
            play_row = QtWidgets.QHBoxLayout()
            self.play = self._tool("▶ Play", "Play the episode: the cursor moves, ropes follow in 'Value at the cursor'",
                                   self._toggle_play)
            self.play.setCheckable(True)
            play_row.addWidget(self.play)
            self.slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
            self.slider.setRange(0, 0)
            self.slider.valueChanged.connect(self.set_index)
            play_row.addWidget(self.slider, 1)
            self.time_label = QtWidgets.QLabel("")
            self.time_label.setMinimumWidth(150)
            play_row.addWidget(self.time_label)
            layout.addLayout(play_row)
            self._timer = QtCore.QTimer(self)
            self._timer.setInterval(33)
            self._timer.timeout.connect(self._advance)
            self._clock = None
            self._update_buttons()

        @staticmethod
        def _tool(text, tip, slot):
            button = QtWidgets.QPushButton(text)
            button.setToolTip(tip)
            button.clicked.connect(slot)
            return button

        def showEvent(self, event):
            super().showEvent(event)
            if not self._runs_loaded:
                QtCore.QTimer.singleShot(0, self.refresh_runs)

        # runs ------------------------------------------------------------
        def refresh_runs(self, select=None):
            self._runs_loaded = True
            current = select or self.run_combo.currentData()
            runs = []
            try:
                from .run_manager import RunRegistry
                runs = [Path(row["run_dir"]) for row in RunRegistry().list_runs(details=False)]
            except Exception:  # noqa: BLE001 - the registry is optional here
                runs = []
            if current and Path(current) not in runs:
                runs.insert(0, Path(current))
            runs = sorted(dict.fromkeys(runs), key=lambda path: path.name, reverse=True)
            self.run_combo.blockSignals(True)
            self.run_combo.clear()
            self.run_combo.addItem("Choose a run…", None)
            for run in runs:
                self.run_combo.addItem(run.name, str(run))
                self.run_combo.setItemData(self.run_combo.count() - 1, str(run), QtCore.Qt.ItemDataRole.ToolTipRole)
            self.run_combo.addItem("Browse for a run folder…", "__browse__")
            if current:
                index = self.run_combo.findData(str(current))
                self.run_combo.setCurrentIndex(max(index, 0))
            self.run_combo.blockSignals(False)
            if current and select:
                self._load_run(Path(current))

        def set_run(self, run):
            if run:
                self.refresh_runs(select=str(run))

        def _run_chosen(self, index):
            data = self.run_combo.itemData(index)
            if data == "__browse__":
                folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Run folder")
                if folder:
                    self.refresh_runs(select=folder)
                else:
                    self.run_combo.setCurrentIndex(0)
                return
            if data:
                self._load_run(Path(data))

        def _load_run(self, run):
            try:
                from .viewer import available_episodes
                paths = available_episodes(run)
            except Exception:  # noqa: BLE001 - fall back to a plain scan
                paths = sorted((path for folder in ("replays", "inspection", "evaluation")
                                for path in (run / folder).rglob("*.npz") if path.with_suffix(".json").is_file()),
                               key=lambda path: path.stat().st_mtime)
            self._paths = list(reversed(paths))[:400]
            self.episode_combo.blockSignals(True)
            self.episode_combo.clear()
            for path in self._paths:
                try:
                    relative = path.relative_to(run)
                except ValueError:
                    relative = path
                stamp = time.strftime("%d.%m %H:%M", time.localtime(path.stat().st_mtime)) if path.exists() else ""
                parts = relative.parts
                label = f"{stamp} · {parts[0]} · {path.stem}" if len(parts) > 1 else f"{stamp} · {path.stem}"
                self.episode_combo.addItem(label, str(path))
                self.episode_combo.setItemData(self.episode_combo.count() - 1, str(path),
                                               QtCore.Qt.ItemDataRole.ToolTipRole)
            if not self._paths:
                self.episode_combo.addItem("This run has no recorded episodes yet", None)
            self.episode_combo.blockSignals(False)
            self.episode_combo.setCurrentIndex(0)
            self._episode_chosen(0)

        def select_newest(self):
            run = self.run_combo.currentData()
            if run and run != "__browse__":
                self._load_run(Path(run))

        def _step(self, offset):
            index = self.episode_combo.currentIndex() + offset
            if 0 <= index < self.episode_combo.count():
                self.episode_combo.setCurrentIndex(index)

        def _open_file(self):
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Recorded episode", "", "Episode archive (*.npz)")
            if path:
                self.open_episode(Path(path))

        # episodes ----------------------------------------------------------
        def _load(self, path):
            from .replay import load_episode
            key = str(path)
            if key not in self._cache:
                if len(self._cache) > 40:
                    self._cache.pop(next(iter(self._cache)))
                self._cache[key] = load_episode(path)
            return self._cache[key]

        def _episode_chosen(self, index):
            path = self.episode_combo.itemData(index)
            if path:
                self.open_episode(Path(path), listed=True)
            else:
                self.episode = None
                self._update_buttons()
                self.episodesChanged.emit()

        def open_episode(self, path, *, listed=False):
            try:
                self.episode = self._load(path)
            except Exception as error:  # noqa: BLE001 - shown to the user
                self.summary.setText(f"⚠ Cannot open {Path(path).name}: {error}")
                return
            if not listed:
                self._paths = [Path(path)]
                self.episode_combo.blockSignals(True)
                self.episode_combo.clear()
                self.episode_combo.addItem(Path(path).name, str(path))
                self.episode_combo.blockSignals(False)
            count = self.episode.sample_count
            self.slider.blockSignals(True)
            self.slider.setRange(0, max(0, count - 1))
            self.slider.setValue(min(self.index, count - 1))
            self.slider.blockSignals(False)
            self.index = self.slider.value()
            self._update_buttons()
            self.episodesChanged.emit()

        def episodes(self):
            """The selected episode and the older ones that 'Average over' includes."""
            if self.episode is None:
                return []
            wanted = self.average.currentData() or 1
            result = [self.episode]
            start = self.episode_combo.currentIndex()
            for path in self._paths[start + 1:start + wanted]:
                try:
                    result.append(self._load(path))
                except Exception:  # noqa: BLE001 - skip unreadable recordings
                    continue
            return result

        def colour_mode(self):
            return self.mode.currentData() if self.episode is not None else "typical"

        def _update_buttons(self):
            has = self.episode is not None
            index = self.episode_combo.currentIndex()
            self.older.setEnabled(has and index < self.episode_combo.count() - 1)
            self.newer.setEnabled(has and index > 0)
            self.use_reward.setEnabled(has and isinstance((self.episode.metadata.get("reward") if has else None), dict))
            self.play.setEnabled(has)
            self.mode.setEnabled(has)
            self.average.setEnabled(has and len(self._paths) > 1)

        def _use_reward(self):
            reward = self.episode.metadata.get("reward") if self.episode is not None else None
            if isinstance(reward, dict) and reward.get("expression"):
                self.useReward.emit(reward["expression"])

        # cursor / playback -------------------------------------------------
        def set_index(self, index):
            if self.episode is None:
                return
            index = int(np.clip(index, 0, self.episode.sample_count - 1))
            self.index = index
            if self.slider.value() != index:
                self.slider.blockSignals(True)
                self.slider.setValue(index)
                self.slider.blockSignals(False)
            for plot in self.plots:
                plot.set_cursor(index)
            self.time_label.setText(f"t = {float(self.episode.arrays['t'][index]):.3f} s · step {index:,}")
            self.cursorChanged.emit(index)

        def _toggle_play(self, playing):
            if playing and self.episode is not None:
                if self.index >= self.episode.sample_count - 1:
                    self.set_index(0)
                self._clock = (time.perf_counter(), float(self.episode.arrays["t"][self.index]))
                self._timer.start()
                self.play.setText("❚❚ Pause")
            else:
                self._timer.stop()
                self.play.setChecked(False)
                self.play.setText("▶ Play")

        def _advance(self):
            if self.episode is None or self._clock is None:
                self._toggle_play(False)
                return
            started, at = self._clock
            target = at + time.perf_counter() - started
            index = self.episode.index_at(target)
            self.set_index(index)
            if index >= self.episode.sample_count - 1:
                self._toggle_play(False)

        # plots --------------------------------------------------------------
        def show_traces(self, reward=None, selected=None, selected_label=""):
            episode = self.episode
            if episode is None:
                for plot in self.plots:
                    plot.set_data(None, [])
                return
            arrays = episode.arrays
            time_values = arrays["t"]
            theme = _theme(self)
            measured = arrays["observation"]
            phi = np.degrees(np.arctan2(np.sin(measured[:, 1]), np.cos(measured[:, 1])))
            # A mostly hanging pole would flicker between ±180° from upright: measure it from hanging instead.
            hanging = float(np.median(np.abs(phi))) > 90
            if hanging:
                phi = np.where(phi > 0, phi - 180.0, phi + 180.0)
            self.plots[1].title = "Pole angle φ from hanging" if hanging else "Pole angle φ from upright"
            self.plots[0].set_data(time_values, [(measured[:, 0], theme["trace_x"], 1.5, "")])
            self.plots[1].set_data(time_values, [(phi, theme["trace_phi"], 1.5, "")])
            voltage = [(arrays["action_voltage"], theme["trace_u"], 1.5, "command")]
            if "applied_voltage" in arrays:
                voltage.append((arrays["applied_voltage"], theme["trace_x"], 1.0, "applied"))
            self.plots[2].set_data(time_values, voltage)
            series = [(np.asarray(arrays["reward"], dtype=np.float64), theme["recorded"], 1.0, "recorded")]
            if isinstance(reward, np.ndarray):
                series.append((reward, theme["accent"], 1.8, "this reward"))
            if isinstance(selected, np.ndarray):
                series.append((selected, theme["selected"], 1.5, selected_label))
            self.plots[3].set_data(time_values, series)
            for plot in self.plots:
                plot.set_cursor(self.index)
            self.set_index(self.index)

        def describe(self, reward, count):
            episode = self.episode
            if episode is None:
                return
            arrays = episode.arrays
            outcome = ("rail contact" if bool(arrays["terminated"][-1]) else
                       "time limit" if bool(arrays["truncated"][-1]) else "no end flag")
            recorded = float(np.sum(arrays["reward"], dtype=np.float64))
            parts = [f"<b>{episode.path.name}</b> · {episode.sample_count - 1:,} steps · "
                     f"{episode.duration:.2f} s · ended by {outcome}",
                     f"recorded return <b>{recorded:,.4g}</b>"]
            if isinstance(reward, np.ndarray):
                total = float(np.sum(reward))
                change = f" ({(total - recorded) / abs(recorded) * 100:+.0f} %)" if recorded else ""
                parts.append(f"this reward's return <b>{total:,.4g}</b>{change}")
            elif isinstance(reward, str):
                parts.append(f"⚠ this reward cannot be computed here: {reward}")
            if count > 1:
                parts.append(f"rope values average over {count} episodes")
            self.summary.setText(" · ".join(parts))

    # ----------------------------------------------------------------------
    # The canvas widget
    # ----------------------------------------------------------------------

    class RewardBuilder(QtWidgets.QWidget):
        """The reward canvas. ``expression()`` / ``set_expression()``; emits ``expressionChanged``.

        Regions drawn on it split the reward into a vector: ``objectives()`` /
        ``set_reward(expression, objectives)``; emits ``objectivesChanged``.
        """

        expressionChanged = QtCore.Signal(str)
        objectivesChanged = QtCore.Signal(list)     # [{"name", "expression"}, ...] (empty: scalar reward)

        def __init__(self, expression="", parent=None, *, show_text=True, run=None):
            super().__init__(parent)
            self.theme = DARK
            self.graph = Graph()
            self.simulator = simulator_context()
            self.history_steps = DEFAULT_REWARD_HISTORY_STEPS
            self.input_ranges = None
            self.episode_seconds = None
            self.items: dict[str, NodeItem] = {}
            self.ropes: dict[str, RopeItem] = {}
            self.output_item = None
            self.region_items: dict[str, RegionItem] = {}
            self.drop_target = None
            self._expression = "0"
            self._objectives: list[dict] = []
            self._undo, self._redo = [], []
            self._sweep: dict[str, object] = {}
            self._episode_stats = {}
            self._series = {}
            self.evaluator = EpisodeEvaluator()
            self._selected_uid = None

            layout = QtWidgets.QVBoxLayout(self)
            layout.setContentsMargins(0, 0, 0, 0)
            toolbar = QtWidgets.QHBoxLayout()
            self.undo_button = self._button("↶ Undo", "Undo (Ctrl+Z)", self.undo)
            self.redo_button = self._button("↷ Redo", "Redo (Ctrl+Y)", self.redo)
            add = self._button("＋ Block", "Add an empty block (or double-click the canvas)",
                               lambda: self.add_block(None, edit=True))
            tidy = self._button("Tidy up", "Arrange the blocks in columns, wired to the output on the right", self.tidy)
            fit = self._button("Fit", "Show everything (F)", self.fit)
            text_button = self._button("Edit as text…", "Type or paste the whole reward expression", self.edit_as_text)
            save = self._button("Save canvas…", "Save this canvas (layout and variables) to a file", self.save_file)
            load = self._button("Open canvas…", "Open a saved canvas", self.open_file)
            region = self._button("▭ Objective", "Split the reward into a vector: drag a rectangle around the blocks "
                                  "of one objective (Esc cancels). Each region is one element of reward.objectives.",
                                  lambda: self.draw_region("rect"))
            lasso = self._button("◌ Lasso", "Draw a free-hand outline around the blocks of one objective (Esc cancels)",
                                 lambda: self.draw_region("lasso"))
            for widget in (self.undo_button, self.redo_button, add, tidy, fit, text_button, save, load):
                toolbar.addWidget(widget)
            self.pop_out = self._button("⤢ Large window", "Edit in a large window", self._pop_out)
            self.pop_out.setVisible(False)
            toolbar.addWidget(self.pop_out)
            toolbar.addStretch()
            layout.addLayout(toolbar)
            # Second row: the vector-reward tools and the status (kept narrow enough for embedding).
            vector_row = QtWidgets.QHBoxLayout()
            vector_label = QtWidgets.QLabel("<b>Vector reward:</b>")
            vector_label.setToolTip("Each region drawn around blocks is one objective (reward.objectives), "
                                    "e.g. for D3PO. Without regions the reward is a single scalar.")
            for widget in (vector_label, region, lasso):
                vector_row.addWidget(widget)
            self.status = QtWidgets.QLabel()
            self.status.setWordWrap(True)
            self.status.setMinimumWidth(80)
            self.status.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Preferred)
            vector_row.addWidget(self.status, 1)
            layout.addLayout(vector_row)

            self.scene = GraphScene(self)
            self.view = GraphView(self, self.scene)
            library = QtWidgets.QWidget()
            library_layout = QtWidgets.QVBoxLayout(library)
            library_layout.setContentsMargins(0, 0, 0, 0)
            blocks_label = QtWidgets.QLabel("<b>Blocks</b> — drag onto the canvas")
            blocks_label.setWordWrap(True)
            library_layout.addWidget(blocks_label)
            self.library = LibraryTree(self)
            library_layout.addWidget(self.library, 1)
            side = QtWidgets.QWidget()
            side_layout = QtWidgets.QVBoxLayout(side)
            side_layout.setContentsMargins(0, 0, 0, 0)
            variables_label = QtWidgets.QLabel("<b>Variables</b> — drag onto the canvas, a block or a rope")
            variables_label.setWordWrap(True)
            side_layout.addWidget(variables_label)
            self.variable_list = VariableList(self)
            side_layout.addWidget(self.variable_list, 2)
            variable_buttons = QtWidgets.QHBoxLayout()
            variable_buttons.addWidget(self._button("＋ Flag…", "1 while a signal is inside a range (e.g. |φ| < 5°)",
                                                    lambda: self.edit_variable(None, flag=True)))
            variable_buttons.addWidget(self._button("＋ Variable…", "Name any equation and reuse it",
                                                    lambda: self.edit_variable(None, flag=False)))
            side_layout.addLayout(variable_buttons)
            # Always visible: the objectives of a vector reward (one per region).
            self.objective_title = QtWidgets.QLabel("<b>Objectives</b> (vector reward)")
            self.objective_title.setToolTip("One per region on the canvas, in order. Double-click to show it.")
            side_layout.addWidget(self.objective_title)
            self.objective_list = QtWidgets.QTreeWidget()
            self.objective_list.setHeaderLabels(["Objective", "Blocks", "Value"])
            self.objective_list.setRootIsDecorated(False)
            self.objective_list.setUniformRowHeights(True)
            self.objective_list.setMaximumHeight(200)
            self.objective_list.itemDoubleClicked.connect(
                lambda item, *_: self.focus_region(item.data(0, QtCore.Qt.ItemDataRole.UserRole)))
            side_layout.addWidget(self.objective_list, 1)
            self.objective_empty = QtWidgets.QLabel("None: the reward is one scalar. Draw ▭ Objective or ◌ Lasso "
                                                    "regions around blocks to split it into a vector.")
            self.objective_empty.setWordWrap(True)
            self.objective_empty.setStyleSheet("color:#8a99ad;")
            side_layout.addWidget(self.objective_empty)
            self.formula_title = QtWidgets.QLabel("<b>Reward</b> (what training uses)")
            side_layout.addWidget(self.formula_title)
            self.formula = QtWidgets.QPlainTextEdit()
            self.formula.setReadOnly(True)
            self.formula.setFont(_mono(9))
            self.formula.setMaximumHeight(140)
            side_layout.addWidget(self.formula, 1)
            copy = self._button("Copy expression", "Copy the reward expression", lambda: QtWidgets.QApplication.clipboard().setText(self.expression()))
            side_layout.addWidget(copy)
            for widget in (self.formula_title, self.formula, copy):
                widget.setVisible(show_text)
            self.splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
            self.splitter.addWidget(library)
            self.splitter.addWidget(self.view)
            self.splitter.addWidget(side)
            self.splitter.setStretchFactor(1, 1)
            self.splitter.setSizes([200, 900, 260])
            self.episode_panel = EpisodePanel()
            self.episode_panel.episodesChanged.connect(self._episodes_changed)
            self.episode_panel.cursorChanged.connect(lambda *_: self._cursor_moved())
            self.episode_panel.modeChanged.connect(self._apply_values)
            self.episode_panel.useReward.connect(lambda text: self.set_expression(text, record=True))
            self.vertical = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
            self.vertical.addWidget(self.splitter)
            self.vertical.addWidget(self.episode_panel)
            self.vertical.setStretchFactor(0, 3)
            self.vertical.setStretchFactor(1, 2)
            self.vertical.setSizes([520, 330])
            layout.addWidget(self.vertical, 1)

            for sequence, slot in ((QtGui.QKeySequence.StandardKey.Undo, self.undo),
                                   (QtGui.QKeySequence.StandardKey.Redo, self.redo)):
                shortcut = QtGui.QShortcut(QtGui.QKeySequence(sequence), self)
                shortcut.setContext(QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut)
                shortcut.activated.connect(slot)
            redo = QtGui.QShortcut(QtGui.QKeySequence("Ctrl+Y"), self)
            redo.setContext(QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut)
            redo.activated.connect(self.redo)
            self._value_timer = QtCore.QTimer(self)
            self._value_timer.setSingleShot(True)
            self._value_timer.setInterval(180)
            self._value_timer.timeout.connect(self._refresh_values)
            self.scene.selectionChanged.connect(self._selection_changed)
            if run:
                self.episode_panel.set_run(run)
            self.set_expression(expression or "0", emit=False)

        @staticmethod
        def _button(text, tip, slot):
            button = QtWidgets.QPushButton(text)
            button.setToolTip(tip)
            button.clicked.connect(slot)
            return button

        def showEvent(self, event):
            super().showEvent(event)
            theme = _theme(self)
            if theme is not self.theme:
                self.theme = theme
                self.scene.update()
                self._apply_values()

        # ---- public API --------------------------------------------------
        def expression(self) -> str:
            return self._expression

        def objectives(self) -> list[dict]:
            """The vector reward: one ``{"name", "expression"}`` per region (empty: a scalar reward)."""
            return [dict(item) for item in self._objectives]

        def set_expression(self, text, *, record=False, emit=True) -> bool:
            """A scalar reward (any objective regions are removed)."""
            return self.set_reward(text, (), record=record, emit=emit)

        def set_reward(self, expression, objectives=(), *, record=False, emit=True) -> bool:
            """Show ``expression`` split into ``objectives`` (``{name, expression}`` mappings or pairs)."""
            text = expression
            try:
                graph = load_graph((text or "0").strip() or "0", objectives=objectives or ())
            except ValueError as error:
                # Kept until a reward loads: a later validation of the empty canvas must not hide it.
                self._load_error = f"⚠ Cannot show this reward on the canvas: {error}"
                self._show_status(self._load_error, warning=True)
                return False
            self._load_error = ""
            if record:
                self._push_undo(self.snapshot())
            self.graph = graph
            self._rebuild()
            self._compile(emit=emit)
            QtCore.QTimer.singleShot(0, self.fit)
            return True

        def set_context(self, simulator=None, *, history_steps=None, input_ranges=None, episode_seconds=None, run=None):
            """Plant limits and rate (any object with control_dt, position_limit and input_voltage_limit)."""
            if simulator is not None:
                self.simulator = simulator_context(simulator.control_dt, simulator.position_limit,
                                                   simulator.input_voltage_limit)
            if history_steps is not None:
                self.history_steps = history_steps
            self.input_ranges = input_ranges
            self.episode_seconds = episode_seconds
            if run:
                self.episode_panel.set_run(run)
            self._sweep.clear()
            self._validate()
            self._value_timer.start()

        def set_embedded(self, embedded=True):
            """Inside another page: offer a large window and keep the canvas compact."""
            self.pop_out.setVisible(embedded)

        # ---- undo ------------------------------------------------------
        def snapshot(self):
            return self.graph.to_data()

        def _push_undo(self, snapshot):
            self._undo.append(snapshot)
            del self._undo[:-100]
            self._redo.clear()
            self._update_undo_buttons()

        def _update_undo_buttons(self):
            self.undo_button.setEnabled(bool(self._undo))
            self.redo_button.setEnabled(bool(self._redo))

        def undo(self):
            self.view.cancel_edit()
            if self._undo:
                self._redo.append(self.snapshot())
                self.graph = Graph.from_data(self._undo.pop())
                self._rebuild()
                self._compile()

        def redo(self):
            self.view.cancel_edit()
            if self._redo:
                self._undo.append(self.snapshot())
                self.graph = Graph.from_data(self._redo.pop())
                self._rebuild()
                self._compile()

        def edit(self, change, *, select=None):
            """Run ``change()`` on the graph as one undoable step."""
            snapshot = self.snapshot()
            try:
                result = change()
            except ValueError as error:
                self.graph = Graph.from_data(snapshot)
                self._show_status(f"⚠ {error}", warning=True)
                self._rebuild()
                return None
            self._push_undo(snapshot)
            self._rebuild(select=select if select is not None else result if isinstance(result, str) else None)
            self._compile()
            return result

        def moved(self, snapshot):
            self._push_undo(snapshot)
            remember(self.graph)
            if self.graph.regions:
                # Moving a block in or out of a region changes the vector reward.
                self._compile(record=False)

        # ---- scene ---------------------------------------------------------
        def _rebuild(self, select=None):
            self._load_error = ""          # the canvas now shows what it holds
            selected = set(self.selected()) if select is None else {select}
            self.scene.blockSignals(True)
            self.scene.clear()
            self.scene.blockSignals(False)
            self.items, self.ropes, self.drop_target = {}, {}, None
            self.view._draw_item = None              # removed with the scene
            self.region_items = {}
            for index, region in enumerate(self.graph.regions):
                item = RegionItem(self, region.name, REGION_COLOURS[index % len(REGION_COLOURS)])
                self.region_items[region.name] = item
                self.scene.addItem(item)
                self.scene.addItem(item.header)
            for uid in self.graph.nodes:
                item = NodeItem(self, uid)
                self.items[uid] = item
                self.scene.addItem(item)
            self.output_item = OutputItem(self)
            self.scene.addItem(self.output_item)
            for uid in self.graph.nodes:
                rope = RopeItem(self, uid)
                self.ropes[uid] = rope
                self.scene.addItem(rope)
                rope.update_path()
            for uid in selected:
                if uid in self.items:
                    self.items[uid].setSelected(True)
            self._update_variables()
            self._update_undo_buttons()
            self._apply_values()
            rect = self.scene.itemsBoundingRect().adjusted(-400, -300, 400, 300)
            self.scene.setSceneRect(rect)

        def rope_ends(self, child):
            item = self.items.get(child)
            if item is None:
                return None, None
            start = item.mapToScene(item.output_port())
            parent = self.graph.consumer(child)
            if parent is None:
                end = self.output_item.mapToScene(self.output_item.input_port())
            else:
                parent_item = self.items[parent]
                inputs = self.graph.nodes[parent].inputs
                end = parent_item.mapToScene(parent_item.input_port(inputs.index(child), len(inputs)))
            return start, end

        def update_ropes(self, uid):
            if uid is None:
                for rope in self.ropes.values():
                    if self.graph.consumer(rope.child) is None:
                        rope.update_path()
                return
            rope = self.ropes.get(uid)
            if rope is not None:
                rope.update_path()
            node = self.graph.nodes.get(uid)
            for child in (node.inputs if node else []):
                if child in self.ropes:
                    self.ropes[child].update_path()

        def selected(self):
            return [item.uid for item in self.scene.selectedItems() if isinstance(item, NodeItem)]

        def select(self, uid):
            self.scene.clearSelection()
            if uid in self.items:
                self.items[uid].setSelected(True)

        def set_drop_target(self, item):
            if item is self.drop_target:
                return
            if self.drop_target is not None and self.drop_target.scene() is self.scene:
                self.drop_target.drop_target = False
                self.drop_target.update()
            self.drop_target = item
            if item is not None:
                item.drop_target = True
                item.update()

        def fit(self):
            if not self.items:
                return
            rect = self.scene.itemsBoundingRect().adjusted(-30, -30, 30, 30)
            self.view.fitInView(rect, QtCore.Qt.AspectRatioMode.KeepAspectRatio)
            if self.view.transform().m11() > 1.0:
                self.view.resetTransform()
                self.view.centerOn(rect.center())

        def tidy(self):
            self.edit(self.graph.auto_layout)
            QtCore.QTimer.singleShot(0, self.fit)

        # ---- objective regions (vector reward) ------------------------------
        def region_colour(self, name):
            names = [region.name for region in self.graph.regions]
            if name not in names:
                return None
            return QtGui.QColor(REGION_COLOURS[names.index(name) % len(REGION_COLOURS)])

        def draw_region(self, kind, name=None):
            """Start drawing a rectangle/lasso region (``name``: redraw that region's outline)."""
            self.view.start_drawing(kind, name)
            shape = "a rectangle" if kind == "rect" else "a free-hand outline"
            target = f"the new outline of {name}" if name else "around the blocks of one objective"
            self._show_status(f"Drag {shape} {target} · Esc or right-click cancels")

        def drawing_cancelled(self):
            self._validate()

        def finish_region(self, kind, points, name=None):
            """Add a region (or redraw ``name``) from scene points; returns the region's name or None."""
            if kind == "rect":
                (x0, y0), (x1, y1) = points[0], points[-1]
                region = Region.rectangle(name or "", x0, y0, x1, y1)
            else:
                region = Region(name or "", [[float(x), float(y)] for x, y in points], "lasso")
            left, top, right, bottom = region.bounds()
            if right - left < 24 or bottom - top < 24 or len(region.points) < 3:
                self._show_status("⚠ Too small for a region: drag around the blocks of one objective", warning=True)
                return None
            if name is None:
                region.name = self.graph.new_region_name()

                def change():
                    if len(self.graph.regions) >= MAX_REWARD_OBJECTIVES:
                        raise ValueError(f"A vector reward has at most {MAX_REWARD_OBJECTIVES} objectives")
                    self.graph.regions.append(region)
            else:
                def change():
                    existing = self.graph.region(name)
                    existing.points, existing.kind = region.points, region.kind
            self.edit(change)
            return region.name

        def add_region(self, name, points, kind="lasso"):
            """API: add a region with explicit scene points (a rect takes two corners)."""
            error = check_region_name(name, self.graph.regions)
            if error:
                raise ValueError(error)
            region = (Region.rectangle(name, *points[0], *points[-1]) if kind == "rect"
                      else Region(name, [[float(x), float(y)] for x, y in points], kind))
            self.edit(lambda: self.graph.regions.append(region))
            return name

        def rename_region(self, name, new):
            error = check_region_name(new, self.graph.regions, current=name)
            if error:
                self._show_status(f"⚠ {error}", warning=True)
                return False
            self.edit(lambda: setattr(self.graph.region(name), "name", new))
            return True

        def rename_region_prompt(self, name):
            new, ok = QtWidgets.QInputDialog.getText(self, "Rename objective",
                                                     "Objective name (letters, digits and _):", text=name)
            if ok and new.strip() and new.strip() != name:
                self.rename_region(name, new.strip())

        def delete_region(self, name):
            self.edit(lambda: self.graph.regions.remove(self.graph.region(name)))

        def move_region(self, name, dx, dy):
            if self.graph.region(name) is not None:
                self.edit(lambda: self.graph.region(name).translate(dx, dy))

        def region_menu(self, name, screen_position, position=None):
            menu = QtWidgets.QMenu(self)
            if position is not None:
                menu.addAction("＋ Block here", lambda: self.add_block(position, edit=True))
                menu.addSeparator()
            menu.addAction(f"Rename {name}…", lambda: self.rename_region_prompt(name))
            menu.addAction("Redraw as a rectangle…", lambda: self.draw_region("rect", name))
            menu.addAction("Redraw free-hand…", lambda: self.draw_region("lasso", name))
            menu.addSeparator()
            menu.addAction("Delete region (blocks stay)", lambda: self.delete_region(name))
            menu.exec(screen_position)

        def _free_spot(self):
            if not self.graph.nodes:
                return QtCore.QPointF(40, 40)
            left = min(node.x for node in self.graph.nodes.values() if node.kind == "term") if any(
                node.kind == "term" for node in self.graph.nodes.values()) else 40
            bottom = max(node.y + node.size[1] for node in self.graph.nodes.values())
            return QtCore.QPointF(left, bottom + 30)

        # ---- edits ---------------------------------------------------------
        def add_block(self, position=None, *, text="", edit=False):
            point = position if position is not None else self._free_spot()

            def add():
                return self.graph.term(text, x=point.x(), y=point.y())

            uid = self.edit(add)
            if uid:
                self.view.ensureVisible(self.items[uid], 60, 60)
                if edit:
                    QtCore.QTimer.singleShot(0, lambda: self.view.start_edit(uid, "text"))
            return uid

        def add_template(self, expression, title, position):
            point = position if position is not None else self._free_spot()

            def add():
                if not expression:
                    return self.graph.term("", x=point.x(), y=point.y())
                roots = merge(self.graph, template_graph(expression, title), at=(point.x(), point.y()))
                return roots[0] if roots else None

            uid = self.edit(add)
            if uid:
                self.view.ensureVisible(self.items[uid], 60, 60)
                if not expression:
                    QtCore.QTimer.singleShot(0, lambda: self.view.start_edit(uid, "text"))

        def live_text(self, uid, field, text):
            node = self.graph.nodes.get(uid)
            if node is None:
                return
            if field == "text":
                node.text = text
            elif field == "value":
                node.value = text
            else:
                node.name = text
            if uid in self.items:
                self.items[uid].update()
            self._compile(record=False)

        def commit_text(self, uid, field, text, original, snapshot):
            node = self.graph.nodes.get(uid)
            if node is None:
                return
            notes = []
            if field in ("text", "value"):
                text, notes = autocorrect(text, self.graph.variables)
            self.live_text(uid, field, text.strip() if field != "name" else text.strip())
            if text.strip() != (original or "").strip():
                self._push_undo(snapshot)
                remember(self.graph)
            if notes:
                self._show_status("Auto-corrected: " + ", ".join(notes))
            self._apply_values()
            self.view.setFocus()

        def combine(self, source, target, op, *, source_first=True):
            return self.edit(lambda: self.graph.combine(source, target, op, source_first=source_first))

        def combine_prompt(self, source, target, screen_position, snapshot=None):
            graph = self.graph
            a_top, b_top = graph.chain_top(source), graph.chain_top(target)
            target_node = graph.nodes[target]
            a = node_title(graph, source)
            b = node_title(graph, target) if target_node.kind != "op" else OPERATIONS[target_node.op].title.lower()
            menu = QtWidgets.QMenu(self)
            header = menu.addAction(f"Combine «{a}» with «{b}»")
            header.setEnabled(False)
            menu.addSeparator()
            if target_node.kind == "op" and target_node.op in VARIADIC:
                symbol = OPERATIONS[target_node.op].symbol
                menu.addAction(f"{symbol}  Add as another input of this {symbol}",
                               lambda: self.combine(source, target, target_node.op))
                menu.addSeparator()
            menu.addAction(f"×  Multiply   ({a} × {b})", lambda: self.combine(source, target, "product"))
            menu.addAction(f"+  Add   ({a} + {b})", lambda: self.combine(source, target, "sum"))
            subtract = menu.addMenu("−  Subtract")
            subtract.addAction(f"{a} − {b}", lambda: self.combine(source, target, "difference"))
            subtract.addAction(f"{b} − {a}", lambda: self.combine(source, target, "difference", source_first=False))
            divide = menu.addMenu("÷  Divide")
            divide.addAction(f"{a} ÷ {b}", lambda: self.combine(source, target, "ratio"))
            divide.addAction(f"{b} ÷ {a}", lambda: self.combine(source, target, "ratio", source_first=False))
            menu.addAction("min  Smaller of the two", lambda: self.combine(source, target, "minimum"))
            menu.addAction("max  Larger of the two", lambda: self.combine(source, target, "maximum"))
            menu.addSeparator()
            menu.addAction("Just move it here", lambda: self._move_instead(source, target, snapshot))
            if a_top == b_top or b_top in graph.subtree(a_top) or a_top in graph.subtree(b_top):
                for action in menu.actions()[2:-2]:
                    action.setEnabled(False)
                header.setText("These blocks are already connected: detach one first (right-click its rope)")
            menu.exec(screen_position)

        def _move_instead(self, source, target, snapshot):
            item, other = self.items.get(source), self.items.get(target)
            if item is not None and other is not None:
                item.setPos(other.pos() + QtCore.QPointF(24, other.size[1] + 16))
                if snapshot is not None:
                    self.moved(snapshot)

        def insert_modifier(self, uid, op, value=None):
            return self.edit(lambda: self.graph.insert_modifier(uid, op, value))

        def apply_flag(self, uid, name):
            """Multiply what flows out of ``uid`` by a variable ("only when")."""
            top = self.graph.chain_top(uid)
            new = self.insert_modifier(top, "mul", name)
            if new:
                self._show_status(f"{node_title(self.graph, uid)} now counts only when {name} is 1")

        def swap(self, uid):
            self.edit(lambda: self.graph.swap_inputs(uid))

        def set_enabled(self, uids, enabled):
            def change():
                for uid in uids:
                    self.graph.nodes[uid].enabled = enabled
            self.edit(change)

        def toggle_mute_selected(self):
            uids = self.selected()
            if uids:
                self.set_enabled(uids, not all(self.graph.nodes[uid].enabled for uid in uids))

        def remove(self, uid):
            self.edit(lambda: self.graph.remove(uid))

        def detach(self, uid):
            def change():
                top = self.graph.chain_top(uid)
                self.graph.detach(top)
                self.graph.nodes[top].y += 40
            self.edit(change)

        def delete_selected(self):
            uids = self.selected()
            if not uids:
                return

            def change():
                for uid in uids:
                    if uid in self.graph.nodes:
                        self.graph.remove(uid)
            self.edit(change)

        def duplicate_selected(self):
            uids = self.selected()
            if len(uids) == 1:
                self.edit(lambda: self.graph.duplicate(uids[0]))

        def change_op(self, uid, op):
            node = self.graph.nodes[uid]

            def change():
                if node.kind == "op" and op not in VARIADIC and len(node.inputs) != 2:
                    raise ValueError(f"{OPERATIONS[op].title} needs exactly two inputs; this one has {len(node.inputs)}")
                node.op = op
                if node.kind == "mod" and MODIFIERS[op].value and not node.value:
                    node.value = MODIFIERS[op].default
            self.edit(change, select=uid)

        def rename(self, uid):
            self.view.start_edit(uid, "name")

        # ---- menus ---------------------------------------------------------
        def _modifier_menu(self, menu, uid):
            sub = menu.addMenu("Modify the value")
            for key, definition in MODIFIERS.items():
                label = f"{definition.symbol}   {definition.title}" + (" …" if definition.value else "")
                sub.addAction(label, lambda key=key: self._insert_and_edit(uid, key))
            only = menu.addMenu("Only when…")
            for variable in self.graph.variables:
                only.addAction(f"{variable.name}  ({variable.note or variable.text})",
                               lambda name=variable.name: self.apply_flag(uid, name))
            if self.graph.variables:
                only.addSeparator()
            only.addAction("New flag…", lambda: self._new_flag_for(uid))

        def _insert_and_edit(self, uid, key):
            new = self.insert_modifier(self.graph.chain_top(uid) if self.graph.nodes[uid].kind == "term" else uid, key)
            if new and MODIFIERS[key].value:
                QtCore.QTimer.singleShot(0, lambda: self.view.start_edit(new, "value"))

        def _new_flag_for(self, uid):
            name = self.edit_variable(None, flag=True)
            if name:
                self.apply_flag(uid, name)

        def rope_menu(self, child, screen_position):
            graph = self.graph
            node = graph.nodes[child]
            parent = graph.consumer(child)
            menu = QtWidgets.QMenu(self)
            title = menu.addAction(f"Rope from «{node_title(graph, child)}»")
            title.setEnabled(False)
            menu.addSeparator()
            sub = menu.addMenu("Add a modifier on this rope")
            for key, definition in MODIFIERS.items():
                sub.addAction(f"{definition.symbol}   {definition.title}" + (" …" if definition.value else ""),
                              lambda key=key: self._insert_on_rope(child, key))
            only = menu.addMenu("Only when…")
            for variable in graph.variables:
                only.addAction(f"{variable.name}  ({variable.note or variable.text})",
                               lambda name=variable.name: self._flag_on_rope(child, name))
            if graph.variables:
                only.addSeparator()
            only.addAction("New flag…", lambda: self._new_flag_on_rope(child))
            menu.addSeparator()
            mute = menu.addAction("Muted (counts as 0)")
            mute.setCheckable(True)
            mute.setChecked(not node.enabled)
            mute.toggled.connect(lambda checked: self.set_enabled([child], not checked))
            if parent is not None and graph.nodes[parent].kind == "op":
                menu.addAction(f"Detach from the {OPERATIONS[graph.nodes[parent].op].title.lower()} "
                               "(wire it to the output)", lambda: self.detach(child))
            menu.addAction("Show in the reward plot", lambda: self.select(child))
            menu.exec(screen_position)

        def _insert_on_rope(self, child, key):
            new = self.insert_modifier(child, key)
            if new and MODIFIERS[key].value:
                QtCore.QTimer.singleShot(0, lambda: self.view.start_edit(new, "value"))

        def _flag_on_rope(self, child, name):
            self.insert_modifier(child, "mul", name)

        def _new_flag_on_rope(self, child):
            name = self.edit_variable(None, flag=True)
            if name:
                self._flag_on_rope(child, name)

        def node_menu(self, uid, screen_position):
            graph = self.graph
            node = graph.nodes[uid]
            menu = QtWidgets.QMenu(self)
            if node.kind == "term":
                menu.addAction("Edit equation\tEnter", lambda: self.view.start_edit(uid, "text"))
                menu.addAction("Rename…", lambda: self.rename(uid))
                self._modifier_menu(menu, uid)
                others = [root for root in graph.roots() if root != graph.chain_top(uid)]
                if others:
                    combine = menu.addMenu("Combine with")
                    for other in others:
                        combine.addAction(node_title(graph, graph.subtree(other)[-1]) if graph.nodes[other].kind == "mod"
                                          else node_title(graph, other),
                                          lambda other=other: self.combine_prompt(uid, other, screen_position))
                menu.addAction("Duplicate\tCtrl+D", lambda: self.edit(lambda: graph.duplicate(uid)))
            elif node.kind == "mod":
                if MODIFIERS[node.op].value:
                    menu.addAction("Edit value\tEnter", lambda: self.view.start_edit(uid, "value"))
                change = menu.addMenu("Change to")
                for key, definition in MODIFIERS.items():
                    action = change.addAction(f"{definition.symbol}   {definition.title}",
                                              lambda key=key: self.change_op(uid, key))
                    action.setEnabled(key != node.op)
                self._modifier_menu(menu, uid)
                menu.addAction("Remove this modifier", lambda: self.remove(uid))
            else:
                change = menu.addMenu("Change to")
                for key, definition in OPERATIONS.items():
                    action = change.addAction(f"{definition.symbol}   {definition.title}",
                                              lambda key=key: self.change_op(uid, key))
                    action.setEnabled(key != node.op)
                if node.op in ORDERED:
                    menu.addAction("Swap a and b (double-click)", lambda: self.swap(uid))
                self._modifier_menu(menu, uid)
                menu.addAction("Remove the operation (keep its blocks)", lambda: self.remove(uid))
                menu.addAction("Delete with its blocks", lambda: self.edit(lambda: graph.remove_tree(uid)))
            menu.addSeparator()
            mute = menu.addAction("Muted (counts as 0)\tM")
            mute.setCheckable(True)
            mute.setChecked(not node.enabled)
            mute.toggled.connect(lambda checked: self.set_enabled([uid], not checked))
            if graph.consumer(graph.chain_top(uid)) is not None and graph.nodes[graph.consumer(graph.chain_top(uid))].kind == "op":
                menu.addAction("Detach (wire it to the output)", lambda: self.detach(uid))
            if node.kind == "term":
                menu.addAction("Delete (with its modifiers)\tDel", lambda: self.remove(uid))
            menu.exec(screen_position)

        def canvas_menu(self, position, screen_position):
            menu = QtWidgets.QMenu(self)
            menu.addAction("＋ Block here", lambda: self.add_block(position, edit=True))
            library = menu.addMenu("From the library")
            groups = {}
            for template in TEMPLATES:
                if template.category not in groups:
                    groups[template.category] = library.addMenu(template.category)
                groups[template.category].addAction(
                    template.title, lambda template=template: self.add_template(template.expression, template.title, position))
            if self.graph.variables:
                variables = menu.addMenu("Variable as a block")
                for variable in self.graph.variables:
                    variables.addAction(variable.name, lambda name=variable.name: self.add_block(position, text=name))
            menu.addSeparator()
            menu.addAction("▭ Objective region (rectangle)…", lambda: self.draw_region("rect"))
            menu.addAction("◌ Objective region (lasso)…", lambda: self.draw_region("lasso"))
            menu.addSeparator()
            menu.addAction("Tidy up", self.tidy)
            menu.addAction("Fit\tF", self.fit)
            menu.exec(screen_position)

        # ---- variables -------------------------------------------------
        def edit_variable(self, name, flag=True):
            """Create (name None) or edit a variable; returns its name, or None when cancelled."""
            original = self.graph.variable(name) if name else None
            dialog = VariableDialog(self, original, flag=flag)
            if not dialog.exec():
                return None
            variable = dialog.variable()

            def change():
                if original is None:
                    self.graph.variables.append(variable)
                    return
                index = self.graph.variables.index(original)
                self.graph.variables[index] = variable
                if variable.name != original.name:   # rename where it is used
                    pattern = re.compile(rf"(?<![\w.]){re.escape(original.name)}\b(?!\s*\()")
                    for node in self.graph.nodes.values():
                        node.text = pattern.sub(variable.name, node.text)
                        node.value = pattern.sub(variable.name, node.value)
                    for other in self.graph.variables:
                        other.text = pattern.sub(variable.name, other.text)

            self.edit(change)
            return variable.name

        def delete_variable(self, name):
            used = [node_title(self.graph, uid) for uid, node in self.graph.nodes.items()
                    if re.search(rf"(?<![\w.]){re.escape(name)}\b", node.text + " " + node.value)]
            if used:
                answer = QtWidgets.QMessageBox.question(
                    self, "Delete variable",
                    f"{name} is used by {', '.join(used[:4])}{' …' if len(used) > 4 else ''}.\n"
                    "Replace it there by its equation and delete it?")
                if answer != QtWidgets.QMessageBox.StandardButton.Yes:
                    return
            variable = self.graph.variable(name)

            def change():
                from .reward_graph import expand_variables
                for node in self.graph.nodes.values():
                    node.text = expand_variables(node.text, [variable]) if node.text else node.text
                    node.value = expand_variables(node.value, [variable]) if node.value else node.value
                self.graph.variables.remove(variable)
            self.edit(change)

        def _update_variables(self):
            self.variable_list.clear()
            for variable in self.graph.variables:
                item = QtWidgets.QListWidgetItem(QtGui.QIcon(variable_pixmap(variable, self.theme, 30)),
                                                 f"{variable.name}\n{variable.note or pretty(variable.text)}")
                item.setData(QtCore.Qt.ItemDataRole.UserRole, variable.name)
                item.setToolTip(f"{variable.name} = {variable.text}\n\nDrag onto the canvas (a block), onto a block or "
                                "rope (multiply: 'only when'), or type its name in any equation.")
                self.variable_list.addItem(item)
            if not self.graph.variables:
                item = QtWidgets.QListWidgetItem("No variables yet.\n＋ Flag… makes e.g. 'pole within ±5°'.")
                item.setFlags(QtCore.Qt.ItemFlag.NoItemFlags)
                self.variable_list.addItem(item)
            self.view.editor.set_variables(self.graph.variables)

        # ---- text ------------------------------------------------------------
        def edit_as_text(self):
            note = " Objective regions are removed." if self.graph.regions else ""
            text, ok = QtWidgets.QInputDialog.getMultiLineText(
                self, "Reward expression", f"The whole reward (the canvas is rebuilt from it).{note}", self.expression())
            if ok and text.strip() and text.strip() != self.expression():
                self.set_expression(text.strip(), record=True)

        def save_file(self):
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save canvas", "reward.canvas.json",
                                                            "Reward canvas (*.canvas.json *.json)")
            if path:
                save_graph_file(self.graph, path)
                self._show_status(f"Saved {path}")

        def open_file(self):
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open canvas", "", "Reward canvas (*.canvas.json *.json)")
            if not path:
                return
            try:
                graph = open_graph_file(path)
                graph.compile()
            except (OSError, ValueError, KeyError) as error:
                self._show_status(f"⚠ Cannot open {path}: {error}", warning=True)
                return
            self._push_undo(self.snapshot())
            self.graph = graph
            self._rebuild()
            self._compile()
            self.fit()

        def _pop_out(self):
            result = RewardBuilderDialog.edit_reward(self, self.expression(), self.objectives(),
                                                     simulator=self.simulator, history_steps=self.history_steps,
                                                     input_ranges=self.input_ranges,
                                                     episode_seconds=self.episode_seconds,
                                                     run=self.episode_panel.run_combo.currentData())
            if result is not None and result != (self.expression(), self.objectives()):
                self.set_reward(*result, record=True)

        # ---- compile, validate, values ------------------------------------
        def _compile(self, *, emit=True, record=True):
            try:
                expression = self.graph.compile()
                objectives = objective_dicts(self.graph)
            except ValueError as error:
                self._show_status(f"⚠ {error}", warning=True)
                self._value_timer.start()
                return
            changed = expression != self._expression
            objectives_changed = objectives != self._objectives
            self._expression = expression
            self._objectives = objectives
            text = expression
            if objectives:
                text += "\n\nObjectives (vector reward):\n" + "\n".join(
                    f"{item['name']} = {item['expression']}" for item in objectives)
            self.formula.setPlainText(text)
            valid = self._validate()
            if valid and record:
                remember(self.graph)
            if changed and emit:
                self.expressionChanged.emit(expression)
            if objectives_changed and emit:
                self.objectivesChanged.emit(self.objectives())
            self._value_timer.start()

        def _validate(self):
            from .rewards import RewardFunction, validate_reward
            if getattr(self, "_load_error", ""):
                self._show_status(self._load_error, warning=True)
                return False
            try:
                config = validate_reward(RewardConfig(expression=self._expression,
                                                      objectives=tuple(self._objectives or ())),
                                         self.simulator, history_steps=self.history_steps)
                needed = RewardFunction(config).required_history_steps
                for item in self._objectives:
                    try:
                        part = validate_reward(RewardConfig(expression=item["expression"]), self.simulator,
                                               history_steps=self.history_steps)
                    except ValueError as error:
                        raise ValueError(f"objective {item['name']}: {error}") from error
                    needed = max(needed, RewardFunction(part).required_history_steps)
                history = (f" · uses {needed} past sample{'s' if needed != 1 else ''} (capacity {self.history_steps})"
                           if needed else "")
                count = sum(node.kind == "term" for node in self.graph.nodes.values())
                vector = ""
                if self._objectives:
                    vector = f" · {len(self._objectives)} objective{'s' if len(self._objectives) != 1 else ''}"
                    outside = len(self.graph.unassigned_roots())
                    if outside:
                        vector += f" · {outside} block{'s' if outside != 1 else ''} outside every objective"
                self._show_status(f"✓ Valid reward · {count} block{'s' if count != 1 else ''}{vector}{history}")
                return True
            except ValueError as error:
                self._show_status(f"⚠ {error}", warning=True)
                return False

        def _show_status(self, text, warning=False):
            self.status.setText(text)
            self.status.setStyleSheet(f"color:{self.theme['warn'] if warning else self.theme['accent']};")

        def _episodes_changed(self):
            episodes = self.episode_panel.episodes()
            self.evaluator.set_episodes(episodes)
            self._series.clear()
            self._refresh_values()

        def _cursor_moved(self):
            if self.episode_panel.colour_mode() == "cursor":
                self._apply_values()

        def _series_of(self, text):
            if text not in self._series:
                self._series[text] = self.evaluator.series(text, 0)
            return self._series[text]

        def _refresh_values(self):
            texts = self.graph.node_texts()
            swept = {**texts, **{f"\0{item['name']}": item["expression"] for item in self._objectives}}
            missing = {uid: text for uid, text in swept.items() if text not in self._sweep}
            if missing:
                inputs = []
                for low_high in (self.input_ranges or ()):
                    try:
                        inputs.append((float(low_high[0]) + float(low_high[1])) / 2)
                    except (TypeError, ValueError, IndexError):
                        inputs.append(0.0)
                stats = sweep_stats(missing, self.simulator, inputs)
                for uid, text in missing.items():
                    self._sweep[text] = stats.get(uid)
            self._episode_stats = self.evaluator.stats(texts) if self.evaluator.episodes else {}
            self._apply_values()
            episode = self.episode_panel.episode
            if episode is not None:
                total = self._series_of(self._expression)
                selected_series, label = None, ""
                uid = self._selected_uid if self._selected_uid in texts else None
                if uid is not None:
                    selected_series = self._series_of(texts[uid])
                    label = node_title(self.graph, uid)
                self.episode_panel.show_traces(total, selected_series, label)
                self.episode_panel.describe(total, len(self.evaluator.episodes))
            else:
                self.episode_panel.show_traces()

        def _metric(self, uid, text):
            """(value, label, statistics text) of the value on ``uid``'s rope."""
            mode = self.episode_panel.colour_mode()
            sweep = self._sweep.get(text)
            if mode == "typical" or not self.evaluator.episodes:
                if sweep is None:
                    return None, "", "cannot be evaluated over typical states"
                return sweep.mean, f"typ. {fmt(sweep.mean)}", (
                    f"typical average {fmt(sweep.mean)}, range {fmt(sweep.low)} … {fmt(sweep.high)} "
                    "(over many states; load an episode for real values)")
            stats = self._episode_stats.get(uid)
            if stats is None or isinstance(stats, str):
                return None, "⚠", f"cannot be evaluated on this episode: {stats}"
            details = (f"episode average {fmt(stats.mean)} / step, min {fmt(stats.low)}, max {fmt(stats.high)}, "
                       f"total {fmt(stats.total)}")
            if mode == "cursor":
                series = self._series_of(text)
                index = self.episode_panel.index
                if isinstance(series, np.ndarray) and index < len(series):
                    value = float(series[index])
                    return value, f"now {fmt(value)}", details
                return None, "—", details
            if mode == "total":
                return stats.total, f"Σ {fmt(stats.total)}", details
            return stats.mean, f"avg {fmt(stats.mean)}", details

        def _value_label(self, text):
            """(value, label) of a whole expression, as the output badge shows it."""
            mode = self.episode_panel.colour_mode()
            if self.evaluator.episodes and mode != "typical":
                values = self.evaluator.values(text)
                if isinstance(values, str) or not values.size:
                    return None, "⚠"
                if mode == "cursor":
                    series = self._series_of(text)
                    index = self.episode_panel.index
                    if isinstance(series, np.ndarray) and index < len(series):
                        value = float(series[index])
                        return value, f"now {fmt(value)}"
                    return None, "—"
                if mode == "total":
                    value = float(np.sum(values))
                    return value, f"Σ {fmt(value)}"
                value = float(np.mean(values))
                return value, f"avg {fmt(value)} / step"
            sweep = self._sweep.get(text)
            return (None, "") if sweep is None else (sweep.mean, f"typ. {fmt(sweep.mean)}")

        def _apply_regions(self):
            """Region tags show their objective's value; blocks get their region's dot."""
            graph = self.graph
            membership = {}
            for root, name in graph.assignment().items():
                if name is not None:
                    for uid in graph.subtree(root):
                        membership[uid] = name
            for uid, item in self.items.items():
                name = membership.get(uid)
                item.info["region_colour"] = self.region_colour(name) if name else None
                if name:
                    item.info["tooltip"] = item.info.get("tooltip", "") + f"\n\nCounts towards objective {name}"
                item.update()
            counts = {}
            for root, name in graph.assignment().items():
                if name is not None:
                    counts[name] = counts.get(name, 0) + sum(graph.nodes[uid].kind == "term" for uid in graph.subtree(root))
            self.objective_list.clear()
            for name, text in graph.objectives():
                region = self.region_items.get(name)
                label = self._value_label(text)[1]
                if region is not None:
                    region.header.set_label(label)
                row = QtWidgets.QTreeWidgetItem([name, str(counts.get(name, 0)), label])
                row.setData(0, QtCore.Qt.ItemDataRole.UserRole, name)
                row.setForeground(0, QtGui.QBrush(self.region_colour(name)))
                row.setToolTip(0, f"{name} = {pretty(text)}")
                row.setToolTip(2, f"{name} = {pretty(text)}")
                self.objective_list.addTopLevelItem(row)
            outside = len(graph.unassigned_roots()) if graph.regions else 0
            if outside:
                row = QtWidgets.QTreeWidgetItem(["(outside every objective)", str(outside), ""])
                row.setToolTip(0, "Blocks wired to Σ outside every region: in the scalar reward only")
                self.objective_list.addTopLevelItem(row)
            has_objectives = bool(graph.regions)
            self.objective_list.setVisible(has_objectives)
            self.objective_empty.setVisible(not has_objectives)
            for column in range(3):
                self.objective_list.resizeColumnToContents(column)

        def focus_region(self, name):
            """Centre the view on one objective's region and select its blocks."""
            region = self.graph.region(name) if name else None
            if region is None:
                return
            left, top, right, bottom = region.bounds()
            rect = QtCore.QRectF(left, top, right - left, bottom - top).adjusted(-40, -40, 40, 40)
            self.view.fitInView(rect, QtCore.Qt.AspectRatioMode.KeepAspectRatio)
            if self.view.transform().m11() > 1.0:
                self.view.resetTransform()
                self.view.centerOn(rect.center())
            self.scene.clearSelection()
            for root, owner in self.graph.assignment().items():
                if owner == name:
                    for uid in self.graph.subtree(root):
                        if uid in self.items:
                            self.items[uid].setSelected(True)

        def _apply_values(self):
            if not self.items:
                for region in self.region_items.values():
                    region.header.set_label("")
                return
            graph = self.graph
            texts = graph.node_texts()
            metrics = {uid: self._metric(uid, text) for uid, text in texts.items()}
            values = [abs(value) for value, *_ in metrics.values() if value is not None and math.isfinite(value)]
            scale = max(values) if values else 0.0
            for uid, item in self.items.items():
                node = graph.nodes[uid]
                value, label, details = metrics.get(uid, (None, "", ""))
                colour = value_colour(self.theme, value, scale)
                error = ""
                if node.kind == "term":
                    error = check_text(node.text, graph.variables)
                elif node.kind == "mod" and MODIFIERS[node.op].value:
                    error = check_text(node.value or "?", graph.variables)
                if not error and node.kind == "term" and isinstance(self._episode_stats.get(uid), str):
                    error = self._episode_stats[uid]
                sweep = self._sweep.get(texts.get(uid))
                expected = f"expected {fmt(sweep.low)} … {fmt(sweep.high)}" if sweep else "expected range unknown"
                stats = self._episode_stats.get(uid)
                if stats is not None and not isinstance(stats, str):
                    expected += f"   ·   episode {fmt(stats.low)} … {fmt(stats.high)}"
                used = [graph.variable(name) for name in re.findall(r"[A-Za-z_]\w*", node.text)]
                pictures = [variable_pixmap(variable, self.theme, 18) for variable in dict.fromkeys(
                    v for v in used if v is not None and v.name != node.text.strip())]
                expression = texts.get(uid, "")
                item.info = {"colour": colour, "badge": label, "range": expected, "error": error,
                             "pictures": pictures[:3],
                             "tooltip": f"{node_title(graph, uid)}\n{pretty(expression)}\n\n{details}\n\n"
                                        "Click the equation to edit · drag onto another block to combine · "
                                        "right-click for more"}
                item.update()
                rope = self.ropes.get(uid)
                if rope is not None:
                    strength = min(1.0, abs(value) / scale) if value is not None and scale else 0.0
                    muted = not node.enabled
                    rope.set_style(colour, 2.0 + 4.0 * strength, "muted" if muted else label, muted,
                                   f"{node_title(graph, uid)} → "
                                   f"{'output' if graph.consumer(uid) is None else node_title(graph, graph.consumer(uid))}"
                                   f"\n{details}\n\nRight-click: add a modifier, 'only when', mute, detach")
            # the output
            total_value, total_label, total_details = self._metric("__total__", self._expression)
            if self.evaluator.episodes and self.episode_panel.colour_mode() != "typical":
                values = self.evaluator.values(self._expression)
                if isinstance(values, np.ndarray) and values.size:
                    mode = self.episode_panel.colour_mode()
                    if mode == "cursor":
                        series = self._series_of(self._expression)
                        index = self.episode_panel.index
                        total_value = float(series[index]) if isinstance(series, np.ndarray) else None
                        total_label = f"now {fmt(total_value)}"
                    elif mode == "total":
                        total_value = float(np.sum(values))
                        total_label = f"Σ {fmt(total_value)}"
                    else:
                        total_value = float(np.mean(values))
                        total_label = f"avg {fmt(total_value)} / step"
            self.output_item.colour = value_colour(self.theme, total_value, max(scale, abs(total_value or 0)))
            self.output_item.label = total_label
            self.output_item.update()
            if graph.regions:
                try:
                    self._apply_regions()
                except ValueError:      # an incomplete operation: the status line says why
                    pass

        def _selection_changed(self):
            try:
                selected = self.selected()
            except RuntimeError:     # the scene is being destroyed
                return
            self._selected_uid = selected[0] if len(selected) == 1 else None
            if self.episode_panel.episode is not None:
                self._value_timer.start()

    class RewardBuilderDialog(QtWidgets.QDialog):
        """Modal canvas: ``RewardBuilderDialog.edit(parent, text, **context) -> new text or None``."""

        def __init__(self, expression, parent=None, *, simulator=None, history_steps=None, input_ranges=None,
                     episode_seconds=None, run=None, title="Reward canvas", objectives=()):
            super().__init__(parent)
            self.setWindowTitle(title)
            self.setWindowFlag(QtCore.Qt.WindowType.WindowMaximizeButtonHint, True)
            layout = QtWidgets.QVBoxLayout(self)
            self.builder = RewardBuilder(expression, self, run=run)
            if objectives:
                self.builder.set_reward(expression, objectives, emit=False)
            self.builder.set_context(simulator, history_steps=history_steps, input_ranges=input_ranges,
                                     episode_seconds=episode_seconds)
            layout.addWidget(self.builder, 1)
            buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                                 | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
            buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).setText("Use this reward")
            buttons.accepted.connect(self.accept)
            buttons.rejected.connect(self.reject)
            layout.addWidget(buttons)
            self.resize(1480, 940)

        @classmethod
        def edit(cls, parent, expression, **context):
            dialog = cls(expression, parent, **context)
            return dialog.builder.expression() if dialog.exec() else None

        @classmethod
        def edit_reward(cls, parent, expression, objectives=(), **context):
            """``(expression, objectives)`` after editing, or None when cancelled."""
            dialog = cls(expression, parent, objectives=objectives, **context)
            return (dialog.builder.expression(), dialog.builder.objectives()) if dialog.exec() else None

    class RewardBuilderWindow(QtWidgets.QMainWindow):
        """Standalone window: open a configuration, edit its reward, save a copy."""

        def __init__(self, config_path=None, run=None):
            super().__init__()
            self.setWindowTitle("Reward canvas")
            self.config_path = Path(config_path) if config_path else None
            self.document = {}
            central = QtWidgets.QWidget()
            layout = QtWidgets.QVBoxLayout(central)
            self.source = QtWidgets.QLabel()
            self.source.setStyleSheet("color:#8a99ad;")
            layout.addWidget(self.source)
            self.builder = RewardBuilder("", central, run=run)
            layout.addWidget(self.builder, 1)
            buttons = QtWidgets.QHBoxLayout()
            open_button = QtWidgets.QPushButton("Open configuration…")
            open_button.clicked.connect(self._open)
            save = QtWidgets.QPushButton("Save configuration as…")
            save.setToolTip("Writes a new YAML file with this reward; the original stays unchanged")
            save.clicked.connect(self._save)
            buttons.addWidget(open_button)
            buttons.addWidget(save)
            buttons.addStretch()
            layout.addLayout(buttons)
            self.setCentralWidget(central)
            self.resize(1500, 960)
            if self.config_path:
                self.load(self.config_path)
            else:
                from .rewards import DEFAULT_REWARD_EXPRESSION
                self.builder.set_expression(DEFAULT_REWARD_EXPRESSION, emit=False)
                self.source.setText("Default reward — open a configuration to edit its reward.")

        def load(self, path):
            import yaml
            from .config import load_config
            path = Path(path)
            config = load_config(path)
            self.document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            self.config_path = path
            self.builder.set_reward(config.reward.expression, config.reward.to_dict().get("objectives", ()), emit=False)
            self.builder.set_context(config.simulator, history_steps=config.environment.reward_history_steps,
                                     input_ranges=config.environment.reward_inputs,
                                     episode_seconds=config.environment.episode_seconds)
            self.source.setText(f"Editing the reward of {path}")

        def _open(self):
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open configuration", str(self.config_path or ""),
                                                            "Configurations (*.yaml *.yml *.json)")
            if path:
                try:
                    self.load(path)
                except Exception as error:  # noqa: BLE001 - shown to the user
                    QtWidgets.QMessageBox.warning(self, "Cannot open", str(error))

        def _save(self):
            import yaml
            suggestion = (self.config_path.with_name(self.config_path.stem + "_reward.yaml")
                          if self.config_path else Path("reward.yaml"))
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save configuration as", str(suggestion),
                                                            "YAML (*.yaml *.yml)")
            if not path:
                return
            if self.config_path and Path(path).resolve() == self.config_path.resolve():
                QtWidgets.QMessageBox.warning(self, "Choose a new file", "Save to a new file; the original stays unchanged.")
                return
            document = dict(self.document)
            reward = {**(document.get("reward") or {}), "expression": self.builder.expression()}
            reward.pop("objectives", None)
            if self.builder.objectives():
                reward["objectives"] = self.builder.objectives()
            document["reward"] = reward
            Path(path).write_text(yaml.safe_dump(document, sort_keys=False, allow_unicode=True, width=110),
                                  encoding="utf-8")
            self.source.setText(f"Saved {path}")


def main(argv=None):
    import argparse
    import sys
    parser = argparse.ArgumentParser(description="Build a reward on a canvas of blocks")
    parser.add_argument("config", nargs="?", type=Path, help="configuration whose reward to edit")
    parser.add_argument("--run", type=Path, help="run folder whose recorded episodes to show")
    args = parser.parse_args(argv)
    if not QT_AVAILABLE:
        print("PySide6 is required: pip install -r requirements-research.txt", file=sys.stderr)
        return 2
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    window = RewardBuilderWindow(args.config, run=args.run)
    window.show()
    return app.exec()


__all__ = ["RewardBuilder", "RewardBuilderDialog", "RewardBuilderWindow", "ExpressionLine", "main"]
