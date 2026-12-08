"""A reward as a graph on a canvas: blocks, modifiers, operations and variables (no Qt).

* A **block** (``term``) holds any reward expression, e.g. ``cos(phi)``.
* A **modifier** (``mod``) changes one value: ``× 0.5``, ``+ 1``, ``√``, ``log`` …
  It sits on the rope between a node and whatever reads it.
* An **operation** (``op``) combines two or more values: sum, product,
  difference, ratio, minimum, maximum. Dropping one block on another makes one.
* Every node whose output is not read by another node is a **root**; its rope
  runs to the output, and the reward is the sum of all roots (top to bottom).
* **Variables** are named expressions (flags such as ``upright``) usable by name
  in any block; they are expanded when the reward is compiled.
* **Regions** (rectangles or lasso polygons) split the reward into a vector:
  every root chain belongs to the region holding most of its blocks, and each
  region's roots add up to one objective (``reward.objectives``). The scalar
  reward stays the sum of all roots.

The graph compiles to an ordinary ``reward.expression``; the expression stays
the single source of truth. Layout and variables are remembered per compiled
expression in a small JSON store, so reopening a reward restores its canvas.
"""
from __future__ import annotations

import ast
import copy
import difflib
import functools
from dataclasses import asdict, dataclass, field
import hashlib
import itertools
import json
import keyword
import math
import os
from pathlib import Path
import re
import time
from typing import Iterable

import numpy as np

from .reward_blocks import (
    Block, _function, auto_name, block_body, blocks_from_expression, format_number, simulator_context,
    sweep_values,
)
from .reward_history import HISTORY_ALIASES, HISTORY_FUNCTIONS, HISTORY_SIGNALS, WINDOW_FUNCTIONS
from .rewards import FUNCTION_ARITY, INPUT_VARIABLES, REFERENCE_COLUMNS, VARIABLES, _parse

# --------------------------------------------------------------------------
# Vocabulary
# --------------------------------------------------------------------------

GLOSSARY = {
    "x": "cart position (m)", "phi": "pole angle (rad), 0 = upright", "action": "command in [-1, 1]",
    "u": "command voltage (V)", "dt": "control period (s)", "position_limit": "rail half-length (m)",
    "voltage_limit": "largest command voltage (V)", "terminated": "1 on rail contact", "truncated": "1 at the time limit",
    "step": "control step in the episode", "t": "time in the episode (s)", "pi": "π",
    "sway": "pole angle from hanging (rad)", "x_ref": "tracking reference (m)",
    "target_reached": "1 on the step a reference is reached", "in_x": "1 within the position tolerance",
    "in_v": "1 within the speed tolerance", "in_sway": "1 within the sway tolerance",
    "in_phi_dot": "1 within the pole-rate tolerance", "targets_reached": "references reached so far",
    **{f"first_{name}": f"1 the first step the {name} tier holds" for name in ("x", "v", "sway", "phi_dot")},
    **{f"delta_{name}": f"+1 entering / -1 leaving the {name} tier" for name in ("x", "v", "sway", "phi_dot")},
    **{name: f"reward input {name[5:]} (0 if not configured)" for name in INPUT_VARIABLES},
    **{f"{signal}_prev": f"{signal} one sample ago" for signal in HISTORY_SIGNALS},
    **{f"{signal}_dot": f"rate of {signal} (per s)" for signal in HISTORY_SIGNALS},
    **{f"{signal}_ddot": f"second derivative of {signal}" for signal in HISTORY_SIGNALS},
}
FUNCTION_HELP = {
    "sin": "sin(value)", "cos": "cos(value)", "tanh": "tanh(value) — saturates to ±1", "abs": "abs(value)",
    "sqrt": "sqrt(value)", "exp": "exp(value)", "log": "log(value) — natural logarithm",
    "minimum": "minimum(a, b)", "maximum": "maximum(a, b)", "clip": "clip(value, low, high)",
    "where": "where(condition, if true, if false)", "past": "past(signal, samples) — earlier value",
    "deriv": "deriv(signal[, samples]) — rate per second", "deriv2": "deriv2(signal[, samples])",
    "rolling_mean": "rolling_mean(expression, samples)", "rolling_std": "rolling_std(expression, samples)",
    "rolling_min": "rolling_min(expression, samples)", "rolling_max": "rolling_max(expression, samples)",
    "trimmed_mean": "trimmed_mean(expression, samples, drop[, mode])",
    "trimmed_std": "trimmed_std(expression, samples, drop[, mode])",
}
FUNCTIONS = frozenset(FUNCTION_ARITY) | HISTORY_FUNCTIONS | WINDOW_FUNCTIONS
SCALE_NAMES = frozenset(("dt", "position_limit", "voltage_limit", "pi"))
RESERVED = frozenset(VARIABLES) | FUNCTIONS | frozenset(keyword.kwlist) | {"largest_abs", "largest", "smallest"}


def vocabulary(variables: Iterable["Variable"] = ()) -> list[tuple[str, str, bool]]:
    """(word, description, is_function) for completion, user variables first."""
    words = [(item.name, "variable: " + (item.note or item.text), False) for item in variables]
    words += [(name, GLOSSARY.get(name, ""), False) for name in sorted(VARIABLES)]
    words += [(name, FUNCTION_HELP.get(name, ""), True) for name in sorted(FUNCTIONS)]
    return words


# --------------------------------------------------------------------------
# Operations
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Operation:
    key: str
    symbol: str
    title: str
    value: bool = False        # modifier: takes a number/expression
    default: str = ""


MODIFIERS = {item.key: item for item in (
    Operation("mul", "×", "Multiply by", True, "0.5"),
    Operation("div", "÷", "Divide by", True, "2"),
    Operation("add", "+", "Add", True, "1"),
    Operation("sub", "−", "Subtract", True, "1"),
    Operation("pow", "xⁿ", "Power", True, "2"),
    Operation("sqrt", "√", "Square root"),
    Operation("log", "log", "Logarithm"),
    Operation("exp", "exp", "Exponential"),
    Operation("abs", "|·|", "Absolute value"),
    Operation("tanh", "tanh", "Saturate (tanh)"),
    Operation("neg", "±", "Flip sign"),
    Operation("min", "≤", "At most", True, "1"),
    Operation("max", "≥", "At least", True, "0"),
)}
OPERATIONS = {item.key: item for item in (
    Operation("sum", "+", "Add"),
    Operation("product", "×", "Multiply"),
    Operation("difference", "−", "Subtract"),
    Operation("ratio", "÷", "Divide"),
    Operation("minimum", "min", "Smaller of"),
    Operation("maximum", "max", "Larger of"),
)}
ORDERED = frozenset(("difference", "ratio"))      # input order matters
VARIADIC = frozenset(("sum", "product"))           # any number of inputs

SIZES = {"term": (300.0, 104.0), "mod": (150.0, 42.0), "op": (58.0, 58.0)}
OUTPUT_SIZE = 84.0

# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------

_uids = itertools.count(1)


def _uid(prefix="n") -> str:
    return f"{prefix}{next(_uids)}"


def _sequence(uid: str):
    digits = uid[1:]
    return (0, int(digits), uid) if digits.isdigit() else (1, 0, uid)


@dataclass
class Node:
    kind: str                         # term | mod | op
    text: str = ""                    # term: expression
    op: str = ""                      # mod: MODIFIERS key; op: OPERATIONS key
    value: str = ""                   # mod: number or expression
    inputs: list[str] = field(default_factory=list)
    x: float = 0.0
    y: float = 0.0
    enabled: bool = True              # False: counts as 0 (written 0 * …)
    name: str = ""
    uid: str = field(default_factory=_uid)
    rank: float | None = None         # place among the output's terms (default: creation order)

    @property
    def size(self) -> tuple[float, float]:
        return SIZES[self.kind]


@dataclass
class Variable:
    name: str
    text: str
    note: str = ""
    icon: str = ""                    # short badge (emoji or letters)
    image: str = ""                   # optional PNG, base64


REGION_KINDS = ("rect", "lasso")
_REGION_NAME = re.compile(r"[A-Za-z_]\w{0,31}")


@dataclass
class Region:
    """A closed polygon on the canvas (scene coordinates); one element of the vector reward."""

    name: str
    points: list[list[float]] = field(default_factory=list)
    kind: str = "rect"                # rect | lasso (only how it was drawn)

    @classmethod
    def rectangle(cls, name: str, x0: float, y0: float, x1: float, y1: float) -> "Region":
        left, right = sorted((float(x0), float(x1)))
        top, bottom = sorted((float(y0), float(y1)))
        return cls(name, [[left, top], [right, top], [right, bottom], [left, bottom]], "rect")

    def contains(self, x: float, y: float) -> bool:
        """Even-odd point-in-polygon test (also for a self-crossing lasso)."""
        points = self.points
        if len(points) < 3:
            return False
        inside = False
        j = len(points) - 1
        for i in range(len(points)):
            xi, yi = points[i]
            xj, yj = points[j]
            if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
                inside = not inside
            j = i
        return inside

    def bounds(self) -> tuple[float, float, float, float]:
        """(left, top, right, bottom)."""
        xs = [point[0] for point in self.points] or [0.0]
        ys = [point[1] for point in self.points] or [0.0]
        return min(xs), min(ys), max(xs), max(ys)

    def translate(self, dx: float, dy: float):
        self.points = [[point[0] + dx, point[1] + dy] for point in self.points]


def check_region_name(name: str, regions: Iterable[Region] = (), *, current: str = "") -> str:
    """'' if ``name`` can name a region (an objective), else why not."""
    if not isinstance(name, str) or not _REGION_NAME.fullmatch(name):
        return "Use letters, digits and _ (not starting with a digit), at most 32 characters"
    if any(item.name == name and name != current for item in regions):
        return f"{name} already exists"
    return ""


def _objective_pairs(objectives) -> list[tuple[str, str]]:
    """(name, expression) pairs from pairs, {name, expression} mappings or RewardObjective objects."""
    result = []
    for item in objectives or ():
        if isinstance(item, (tuple, list)):
            name, expression = item
        elif isinstance(item, dict):
            name, expression = item.get("name", ""), item.get("expression", "")
        else:
            name, expression = item.name, item.expression
        result.append((str(name), str(expression).strip()))
    return result


@dataclass
class Graph:
    nodes: dict[str, Node] = field(default_factory=dict)
    variables: list[Variable] = field(default_factory=list)
    output: tuple[float, float] = (900.0, 200.0)
    regions: list[Region] = field(default_factory=list)

    # ---- structure ------------------------------------------------------
    def add(self, node: Node) -> str:
        self.nodes[node.uid] = node
        return node.uid

    def term(self, text: str, **values) -> str:
        return self.add(Node("term", text=text, **values))

    def consumer(self, uid: str) -> str | None:
        for node in self.nodes.values():
            if uid in node.inputs:
                return node.uid
        return None

    def roots(self) -> list[str]:
        """Nodes wired to the output, in their order in the reward."""
        used = {item for node in self.nodes.values() for item in node.inputs}
        # Creation order, not position: moving a block never rewrites the expression.
        return [uid for uid in sorted(self.nodes, key=self._rank) if uid not in used]

    def _rank(self, uid: str):
        node = self.nodes[uid]
        return (node.rank if node.rank is not None else float(_sequence(uid)[1]), _sequence(uid))

    def _inherit(self, new: str, old: str):
        """``new`` takes the place of the output term ``old`` in the reward."""
        self.nodes[new].rank = self._rank(old)[0]

    def subtree(self, uid: str) -> list[str]:
        found, pending = [], [uid]
        while pending:
            item = pending.pop()
            found.append(item)
            pending.extend(self.nodes[item].inputs)
        return found

    def chain_top(self, uid: str) -> str:
        """The node whose rope carries ``uid``'s value after its modifiers."""
        while True:
            parent = self.consumer(uid)
            if parent is None or self.nodes[parent].kind != "mod":
                return uid
            uid = parent

    def variable(self, name: str) -> Variable | None:
        return next((item for item in self.variables if item.name == name), None)

    # ---- compiling -----------------------------------------------------
    def expand(self, text: str) -> str:
        return expand_variables(text, self.variables)

    def value_text(self, uid: str) -> str:
        """Expression of the value on ``uid``'s rope (its own mute ignored, muted inputs count 0)."""
        node = self.nodes[uid]
        if node.kind == "term":
            return self.expand(node.text.strip() or "0")
        inputs = [self.effective_text(item) for item in node.inputs]
        if node.kind == "mod":
            return _modifier_text(node.op, inputs[0] if inputs else "0", self.expand(node.value.strip() or "0"))
        return _operation_text(node.op, inputs)

    def effective_text(self, uid: str) -> str:
        text = self.value_text(uid)
        return text if self.nodes[uid].enabled else f"0 * {_operand(text, 60, right=True)}"

    def compile(self) -> str:
        parts = [self.effective_text(uid) for uid in self.roots() if not self._empty(uid)]
        return _join_sum(parts) if parts else "0"

    def _empty(self, uid):
        node = self.nodes[uid]
        return node.kind == "term" and not node.text.strip()

    # ---- regions (vector reward) ---------------------------------------
    def region(self, name: str) -> Region | None:
        return next((item for item in self.regions if item.name == name), None)

    def new_region_name(self) -> str:
        names = {item.name for item in self.regions}
        index = 1
        while f"objective{index}" in names:
            index += 1
        return f"objective{index}"

    def centre(self, uid: str) -> tuple[float, float]:
        node = self.nodes[uid]
        width, height = node.size
        return node.x + width / 2, node.y + height / 2

    def region_of(self, root: str) -> str | None:
        """The region holding most of ``root``'s chain (its subtree's node centres).

        A tie goes to a tied region that holds the root node itself, else to the
        first tied region; a chain outside every region belongs to none.
        """
        if not self.regions:
            return None
        counts = [0] * len(self.regions)
        for uid in self.subtree(root):
            x, y = self.centre(uid)
            for index, region in enumerate(self.regions):
                if region.contains(x, y):
                    counts[index] += 1
        best = max(counts)
        if best == 0:
            return None
        tied = [index for index, count in enumerate(counts) if count == best]
        if len(tied) > 1:
            x, y = self.centre(root)
            holding = [index for index in tied if self.regions[index].contains(x, y)]
            tied = holding or tied
        return self.regions[tied[0]].name

    def assignment(self) -> dict[str, str | None]:
        """Root uid -> region name (None: outside every region)."""
        return {uid: self.region_of(uid) for uid in self.roots()}

    def objectives(self) -> list[tuple[str, str]]:
        """(name, expression) per region, in region order; an empty region is ``0``.

        Empty without regions (a scalar reward).
        """
        if not self.regions:
            return []
        assigned = self.assignment()
        result = []
        for region in self.regions:
            parts = [self.effective_text(uid) for uid in self.roots()
                     if assigned[uid] == region.name and not self._empty(uid)]
            result.append((region.name, _join_sum(parts) if parts else "0"))
        return result

    def unassigned_roots(self) -> list[str]:
        """Non-empty roots outside every region (always empty without regions)."""
        if not self.regions:
            return []
        assigned = self.assignment()
        return [uid for uid in self.roots() if assigned[uid] is None and not self._empty(uid)]

    def node_texts(self) -> dict[str, str]:
        texts = {}
        for uid in self.nodes:
            try:
                texts[uid] = self.value_text(uid)
            except ValueError:
                pass
        return texts

    # ---- editing --------------------------------------------------------
    def _replace_input(self, parent: str | None, old: str, new: str):
        if parent is not None:
            inputs = self.nodes[parent].inputs
            inputs[inputs.index(old)] = new

    def detach(self, uid: str):
        """Unplug ``uid`` from the operation that reads it; a two-input operation collapses."""
        parent = self.consumer(uid)
        if parent is None:
            return
        node = self.nodes[parent]
        if node.kind == "mod":
            raise ValueError("Detach the block together with its modifiers (drag the last one)")
        node.inputs.remove(uid)
        if len(node.inputs) >= 2:
            return
        # One input left: it takes the operation's place.
        remaining = node.inputs[0] if node.inputs else None
        grand = self.consumer(parent)
        if remaining is not None:
            if grand is None:
                self._inherit(remaining, parent)
            self._replace_input(grand, parent, remaining)
            if grand is None:
                self.nodes[remaining].y = node.y
        elif grand is not None:
            self.nodes[grand].inputs.remove(parent)
        del self.nodes[parent]

    def combine(self, source: str, target: str, op: str, *, source_first=True) -> str:
        """Combine what flows out of two blocks' ropes with an operation; returns the new node.

        Dropping on an operation of the same variadic kind adds another input to it.
        """
        if op not in OPERATIONS:
            raise ValueError(f"Unknown operation {op!r}")
        target_node = self.nodes[target]
        a = self.chain_top(source)
        if target_node.kind == "op" and target_node.op == op and op in VARIADIC:
            if target in self.subtree(a) or a in self.subtree(target):
                raise ValueError("A block cannot be combined with itself")
            self.detach(a)
            target_node.inputs.append(a)
            return target
        b = self.chain_top(target)
        if a == b or b in self.subtree(a) or a in self.subtree(b):
            raise ValueError("These blocks are already connected; detach one first")
        self.detach(a)
        parent = self.consumer(b)
        inputs = [a, b] if source_first else [b, a]
        node = Node("op", op=op, inputs=inputs)
        top = self.nodes[b]
        width = max(self.nodes[a].x + self.nodes[a].size[0], top.x + top.size[0])
        node.x = width + 60
        node.y = (self.nodes[a].y + self.nodes[a].size[1] / 2 + top.y + top.size[1] / 2) / 2 - SIZES["op"][1] / 2
        self.add(node)
        if parent is None:
            self._inherit(node.uid, b)
        self._replace_input(parent, b, node.uid)
        return node.uid

    def insert_modifier(self, uid: str, op: str, value: str | None = None) -> str:
        """Put a modifier on ``uid``'s rope, between it and whatever reads it."""
        if op not in MODIFIERS:
            raise ValueError(f"Unknown modifier {op!r}")
        definition = MODIFIERS[op]
        parent = self.consumer(uid)
        source = self.nodes[uid]
        node = Node("mod", op=op, value=(definition.default if value is None else str(value)) if definition.value else "",
                    inputs=[uid])
        node.x = source.x + source.size[0] + 40
        node.y = source.y + source.size[1] / 2 - SIZES["mod"][1] / 2
        self.add(node)
        if parent is None:
            node.enabled, source.enabled = source.enabled, True
            self._inherit(node.uid, uid)
        self._replace_input(parent, uid, node.uid)
        # Make room: everything right of the source in its chain moves right.
        if parent is not None:
            for item in self._downstream(node.uid):
                self.nodes[item].x += SIZES["mod"][0] + 40
        return node.uid

    def _downstream(self, uid):
        found, parent = [], self.consumer(uid)
        while parent is not None:
            found.append(parent)
            parent = self.consumer(parent)
        return found

    def remove(self, uid: str):
        """Delete a node. A modifier hands its input on; a block takes its modifiers along;
        an operation leaves its inputs on the canvas (the first takes its place)."""
        node = self.nodes[uid]
        parent = self.consumer(uid)
        if node.kind == "mod":
            source = node.inputs[0] if node.inputs else None
            if source is not None:
                if parent is None:
                    self._inherit(source, uid)
                    if not node.enabled:
                        self.nodes[source].enabled = False
                self._replace_input(parent, uid, source)
            elif parent is not None:
                self.nodes[parent].inputs.remove(uid)
            del self.nodes[uid]
        elif node.kind == "op":
            inputs = list(node.inputs)
            if parent is not None and inputs:
                self._replace_input(parent, uid, inputs[0])
                inputs = inputs[1:]
            elif inputs:
                self._inherit(inputs[0], uid)
            elif parent is not None:
                self.nodes[parent].inputs.remove(uid)
            del self.nodes[uid]
            for offset, item in enumerate(inputs):
                self.nodes[item].y = node.y + offset * 30
        else:
            top = self.chain_top(uid)
            self.detach(top)
            for item in self.subtree(top):
                self.nodes.pop(item, None)

    def remove_tree(self, uid: str):
        top = self.chain_top(uid)
        self.detach(top)
        for item in self.subtree(top):
            self.nodes.pop(item, None)

    def duplicate(self, uid: str) -> str:
        mapping = {}
        for item in reversed(self.subtree(uid)):
            copy_ = copy.deepcopy(self.nodes[item])
            copy_.uid = _uid()
            copy_.inputs = [mapping[child] for child in copy_.inputs]
            copy_.x += 40
            copy_.y += 40 + max(SIZES["term"][1], 40)
            mapping[item] = self.add(copy_)
        return mapping[uid]

    def swap_inputs(self, uid: str):
        self.nodes[uid].inputs.reverse()

    # ---- layout ---------------------------------------------------------
    def auto_layout(self, *, origin=(40.0, 40.0)):
        if self.regions:
            self._layout_by_region(origin)
            return
        roots = self.roots()
        depth = {}
        for root in roots:
            pending = [(root, 0)]
            while pending:
                uid, level = pending.pop()
                depth[uid] = level
                pending.extend((child, level + 1) for child in self.nodes[uid].inputs)
        levels = max(depth.values(), default=0) + 1
        widths = [max((self.nodes[uid].size[0] for uid in depth if depth[uid] == level), default=0)
                  for level in range(levels)]
        gap = 70.0
        right = [0.0] * levels
        position = origin[0] + sum(widths) + gap * (levels - 1)
        for level in range(levels):
            right[level] = position
            position -= widths[level] + gap
        cursor = [origin[1]]

        def place(uid):
            node = self.nodes[uid]
            node.x = right[depth[uid]] - node.size[0]
            if not node.inputs:
                node.y = cursor[0]
                cursor[0] += node.size[1] + 22
                return
            centres = []
            for child in node.inputs:
                place(child)
                centres.append(self.nodes[child].y + self.nodes[child].size[1] / 2)
            node.y = sum(centres) / len(centres) - node.size[1] / 2

        for root in roots:
            place(root)
            cursor[0] += 14
        centres = [self.nodes[uid].y + self.nodes[uid].size[1] / 2 for uid in roots] or [origin[1] + 60]
        self.output = (right[0] + 150.0, (min(centres) + max(centres)) / 2 - OUTPUT_SIZE / 2)

    def _layout_by_region(self, origin):
        """Each region's blocks laid out on their own (its rectangle refitted), the regions in a
        grid of up to three columns, then the blocks outside every region; the output on the right."""
        assigned = self.assignment()
        groups = [[uid for uid, name in assigned.items() if name == region.name] for region in self.regions]
        groups.append([uid for uid, name in assigned.items() if name is None])
        cells = []          # (region or None, member uids, width, height)
        for index, roots in enumerate(groups):
            region = self.regions[index] if index < len(self.regions) else None
            inset = REGION_PADDING if region is not None else 0.0
            members = {uid for root in roots for uid in self.subtree(root)}
            if members:
                # The same nodes, laid out on their own at (0, 0): positions update in place.
                Graph(nodes={uid: self.nodes[uid] for uid in self.nodes if uid in members}).auto_layout(
                    origin=(inset, inset + (REGION_HEADER if region is not None else 0.0)))
                width = max(self.nodes[uid].x + self.nodes[uid].size[0] for uid in members) + inset
                height = max(self.nodes[uid].y + self.nodes[uid].size[1] for uid in members) + inset
            elif region is not None:
                width, height = 300.0, 120.0
            else:
                continue
            cells.append((region, members, width, height))
        columns = max(1, min(3, math.ceil(math.sqrt(len(cells)))))
        widths = [max((cell[2] for cell in cells[column::columns]), default=0.0) for column in range(columns)]
        lefts = [origin[0] + sum(widths[:column]) + BAND_GAP * column for column in range(columns)]
        top, row_height = origin[1], 0.0
        for index, (region, members, width, height) in enumerate(cells):
            column = index % columns
            if column == 0 and index:
                top += row_height + BAND_GAP
                row_height = 0.0
            left = lefts[column]
            for uid in members:
                self.nodes[uid].x += left
                self.nodes[uid].y += top
            if region is not None:
                region.points = Region.rectangle(region.name, left, top, left + width, top + height).points
                region.kind = "rect"
            row_height = max(row_height, height)
        bottom = top + row_height
        right_edge = max([origin[0] + 600.0] + [lefts[column] + widths[column] for column in range(columns)])
        self.output = (right_edge + 150.0, (origin[1] + bottom) / 2 - OUTPUT_SIZE / 2)

    # ---- persistence ----------------------------------------------------
    def to_data(self) -> dict:
        data = {"nodes": [asdict(node) for node in self.nodes.values()],
                "variables": [asdict(item) for item in self.variables], "output": list(self.output)}
        if self.regions:
            data["regions"] = [asdict(item) for item in self.regions]
        return data

    @classmethod
    def from_data(cls, data) -> "Graph":
        graph = cls()
        for item in data.get("nodes", []):
            node = Node(**{key: value for key, value in item.items() if key in Node.__dataclass_fields__})
            if node.kind not in SIZES:
                raise ValueError(f"Unknown node kind {node.kind!r}")
            graph.nodes[node.uid] = node
        for node in graph.nodes.values():
            if any(item not in graph.nodes for item in node.inputs):
                raise ValueError("Graph refers to a missing node")
        graph.variables = [Variable(**{key: value for key, value in item.items() if key in Variable.__dataclass_fields__})
                           for item in data.get("variables", [])]
        output = data.get("output") or (900.0, 200.0)
        graph.output = (float(output[0]), float(output[1]))
        for item in data.get("regions") or []:
            region = Region(**{key: value for key, value in item.items() if key in Region.__dataclass_fields__})
            if region.kind not in REGION_KINDS:
                raise ValueError(f"Unknown region kind {region.kind!r}")
            region.points = [[float(point[0]), float(point[1])] for point in region.points]
            if check_region_name(region.name, graph.regions):
                raise ValueError(f"Invalid region name {region.name!r}")
            graph.regions.append(region)
        _renumber(graph)
        return graph

    def copy(self) -> "Graph":
        return Graph.from_data(json.loads(json.dumps(self.to_data())))


def _renumber(graph: Graph):
    """Keep new uids clear of loaded ones."""
    global _uids
    numbers = [int(uid[1:]) for uid in graph.nodes if uid[1:].isdigit()]
    if numbers:
        current = next(_uids)
        _uids = itertools.count(max(current, max(numbers) + 1))


# --------------------------------------------------------------------------
# Expression text
# --------------------------------------------------------------------------

def _enclosed(text: str) -> bool:
    """True for ``(…)`` whose first bracket closes at the very end."""
    text = text.strip()
    if not (text.startswith("(") and text.endswith(")")):
        return False
    depth = 0
    for index, character in enumerate(text):
        depth += (character == "(") - (character == ")")
        if depth == 0 and index < len(text) - 1:
            return False
    return True


def _unwrap(text: str) -> str:
    text = text.strip()
    while _enclosed(text):
        text = text[1:-1].strip()
    return text


def _precedence(text: str) -> int:
    if _enclosed(text):
        return 100
    try:
        node = ast.parse(text.strip(), mode="eval").body
    except SyntaxError:
        return 0
    if isinstance(node, ast.BinOp):
        return 80 if isinstance(node.op, ast.Pow) else 50 if isinstance(node.op, (ast.Add, ast.Sub)) else 60
    if isinstance(node, ast.UnaryOp):
        return 70
    if isinstance(node, ast.Compare):
        return 40
    if isinstance(node, (ast.Name, ast.Constant, ast.Call)):
        return 100
    return 0


def _operand(text: str, level: int, *, right=False) -> str:
    precedence = _precedence(text)
    if precedence > level or (precedence == level and not right and level != 80):
        return text
    return f"({text})"


def _is_quotient(text: str) -> bool:
    if _enclosed(text):
        return False
    try:
        node = ast.parse(text.strip(), mode="eval").body
    except SyntaxError:
        return False
    return isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)


def _modifier_text(op: str, a: str, v: str) -> str:
    if op == "mul":
        left = f"({v})" if _is_quotient(v) else _operand(v, 60)
        return f"{left} * {_operand(a, 60, right=True)}"
    if op == "div":
        return f"{_operand(a, 60)} / {_operand(v, 60, right=True)}"
    if op == "add":
        return f"{_operand(a, 50)} + {_operand(v, 50, right=True)}"
    if op == "sub":
        return f"{_operand(a, 50)} - {_operand(v, 50, right=True)}"
    if op == "pow":
        return f"{_operand(a, 80)} ** {_operand(v, 80, right=True)}"
    if op in ("sqrt", "log", "exp", "abs", "tanh"):
        return f"{op}({a})"
    if op == "neg":
        return f"-1 * {_operand(a, 60, right=True)}"
    if op in ("min", "max"):
        return f"{'minimum' if op == 'min' else 'maximum'}({a}, {v})"
    raise ValueError(f"Unknown modifier {op!r}")


def _operation_text(op: str, inputs: list[str]) -> str:
    if not inputs:
        return "0"
    if op == "sum":
        return _join_sum(inputs)
    if op == "product":
        return " * ".join(_operand(text, 60, right=index > 0) for index, text in enumerate(inputs))
    if len(inputs) != 2:
        raise ValueError(f"{OPERATIONS[op].title} needs exactly two inputs")
    a, b = inputs
    if op == "difference":
        return f"{_operand(a, 50)} - {_operand(b, 50, right=True)}"
    if op == "ratio":
        return f"{_operand(a, 60)} / {_operand(b, 60, right=True)}"
    if op in ("minimum", "maximum"):
        return f"{op}({a}, {b})"
    raise ValueError(f"Unknown operation {op!r}")


def _negative_lead(text: str) -> str | None:
    """``10 * x`` for ``-10 * x``: text led by a negative number (so ``a + -10 * x`` reads ``a - 10 * x``)."""
    try:
        node = ast.parse(text.strip(), mode="eval").body
    except SyntaxError:
        return None
    lead = node
    while isinstance(lead, ast.BinOp) and isinstance(lead.op, (ast.Mult, ast.Div, ast.Add, ast.Sub)):
        lead = lead.left
    stripped = text.strip()
    if (isinstance(lead, ast.UnaryOp) and isinstance(lead.op, ast.USub) and isinstance(lead.operand, ast.Constant)
            and stripped.startswith("-") and (lead is node or isinstance(node, ast.BinOp))):
        return stripped[1:].lstrip()
    return None


def _join_sum(parts: list[str]) -> str:
    text = ""
    for index, part in enumerate(parts):
        if index == 0:
            text = part if _precedence(part) >= 50 else f"({part})"
            continue
        magnitude = _negative_lead(part)
        if magnitude is not None and magnitude.startswith("1 * ") and _precedence(magnitude[4:]) > 50:
            magnitude = magnitude[4:]          # - abs(x), not - 1 * abs(x)
        text += f" - {magnitude}" if magnitude is not None else f" + {_operand(part, 50, right=False)}"
    return text


_NAME = re.compile(r"(?<![\w.\"'])([A-Za-z_]\w*)\b(?!\s*\()")


def expand_variables(text: str, variables: Iterable[Variable], _stack=()) -> str:
    """Replace variable names by their (bracketed) expressions, recursively."""
    table = {item.name: item for item in variables}
    if not table:
        return text

    def replace(match):
        name = match.group(1)
        item = table.get(name)
        if item is None:
            return name
        if name in _stack:
            raise ValueError(f"Variable {name} refers to itself")
        inner = expand_variables(item.text.strip() or "0", table.values(), (*_stack, name))
        return inner if _precedence(inner) == 100 else f"({inner})"

    return _NAME.sub(replace, text)


def check_variable_name(name: str, variables: Iterable[Variable] = (), *, current: str = "") -> str:
    """'' if ``name`` can name a new variable, else why not."""
    if not re.fullmatch(r"[A-Za-z_]\w*", name or ""):
        return "Use letters, digits and _ (not starting with a digit)"
    if name in RESERVED:
        return f"{name} is already a reward word"
    if any(item.name == name and name != current for item in variables):
        return f"{name} already exists"
    return ""


# --------------------------------------------------------------------------
# Expression -> graph
# --------------------------------------------------------------------------

def _is_scale(factor) -> bool:
    """A factor built only from numbers, dt and limits, such as (dt / 0.02): a weight."""
    if factor.kind != "expr":
        return False
    try:
        names = _parse(factor.text)[1]
    except ValueError:
        return False
    return names <= SCALE_NAMES


def _chain(graph: Graph, block: Block) -> str:
    groups = [factor for factor in block.factors if factor.kind == "group" and factor.blocks]
    weight = block.sign * block.weight
    if len(groups) == 1:
        inner = [_chain(graph, item) for item in groups[0].blocks]
        base = inner[0] if len(inner) == 1 else graph.add(Node("op", op="sum", inputs=inner))
        scale = [factor for factor in block.factors if factor is not groups[0]]
        scale_text = block_body(Block(factors=scale)) if scale else ""
    elif block.factors:
        scale = [factor for factor in block.factors if _is_scale(factor)]
        body = [factor for factor in block.factors if not _is_scale(factor)] or scale
        scale = [] if body is scale else scale
        base = graph.term(_unwrap(block_body(Block(factors=body))))
        scale_text = block_body(Block(factors=scale)) if scale else ""
    else:   # a constant block: the number is the block
        base = graph.term(format_number(weight))
        weight = 1.0
        scale_text = ""
    top = base
    parts = ([format_number(weight)] if weight != 1 or not scale_text else []) + ([scale_text] if scale_text else [])
    if weight != 1 or scale_text:
        top = graph.add(Node("mod", op="mul", value=" * ".join(parts), inputs=[base]))
    graph.nodes[top].enabled = block.enabled
    graph.nodes[base].name = block.name
    return top


def graph_from_expression(expression: str) -> Graph:
    """A canvas layout equal in value to ``expression`` (ValueError when invalid)."""
    graph = Graph()
    for block in blocks_from_expression(expression):
        _chain(graph, block)
    graph.auto_layout()
    return graph


def template_graph(expression: str, name: str = "") -> Graph:
    graph = graph_from_expression(expression)
    roots = graph.roots()
    if name and roots:
        for uid in graph.subtree(roots[0]):
            if graph.nodes[uid].kind == "term":
                graph.nodes[uid].name = name
                break
    return graph


REGION_PADDING = 28.0
REGION_HEADER = 22.0
BAND_GAP = 60.0


def _equivalent(first: str, second: str) -> bool:
    """Same text, or the same values over representative states."""
    if first.strip() == second.strip():
        return True
    first_values, second_values = sweep_values([first, second], simulator_context())
    return (first_values is not None and second_values is not None
            and bool(np.allclose(first_values, second_values, rtol=1e-9, atol=1e-9)))


def graph_from_objectives(objectives, expression: str | None = None) -> Graph:
    """A canvas with one horizontal band per objective, each inside a rectangle region.

    When ``expression`` (the scalar reward) is not the sum of the objectives, one
    more block outside every region carries the difference, so the canvas keeps
    the scalar reward's value.
    """
    pairs = _objective_pairs(objectives)
    graph = Graph()
    top = 40.0
    for name, text in pairs:
        band = graph_from_expression(text or "0")
        before = set(graph.nodes)
        merge(graph, band, at=(40.0 + REGION_PADDING, top + REGION_PADDING + REGION_HEADER))
        added = [uid for uid in graph.nodes if uid not in before]
        for uid in added:
            graph.nodes[uid].rank = None     # creation order: the reward lists objectives band by band
        right = max(graph.nodes[uid].x + graph.nodes[uid].size[0] for uid in added)
        bottom = max(graph.nodes[uid].y + graph.nodes[uid].size[1] for uid in added)
        graph.regions.append(Region.rectangle(name, 40.0, top, right + REGION_PADDING, bottom + REGION_PADDING))
        top = bottom + REGION_PADDING + BAND_GAP
    if expression is not None and pairs:
        total = _join_sum([text or "0" for _, text in pairs])
        from .rewards import objectives_sum
        if (expression.strip() != objectives_sum([{"name": name, "expression": text or "0"} for name, text in pairs]).strip()
                and not _equivalent(expression, total)):
            graph.term(f"({expression.strip()}) - ({total})", x=40.0 + REGION_PADDING, y=top,
                       name="Not in any objective")
    if graph.regions:
        graph.auto_layout()             # the objectives in a grid, each inside its rectangle
    else:
        right = max([node.x + node.size[0] for node in graph.nodes.values()] + [600.0])
        bottom = max([node.y + node.size[1] for node in graph.nodes.values()] + [top])
        graph.output = (right + 150.0, (40.0 + bottom) / 2 - OUTPUT_SIZE / 2)
    return graph


def merge(graph: Graph, other: Graph, *, at=(0.0, 0.0)) -> list[str]:
    """Copy ``other``'s nodes into ``graph`` with their top-left corner at ``at``; returns the new roots."""
    if not other.nodes:
        return []
    left = min(node.x for node in other.nodes.values())
    top = min(node.y for node in other.nodes.values())
    mapping = {}
    for uid in other.nodes:
        mapping[uid] = _uid()
    for uid, node in other.nodes.items():
        clone = copy.deepcopy(node)
        clone.uid = mapping[uid]
        clone.inputs = [mapping[item] for item in node.inputs]
        clone.x += at[0] - left
        clone.y += at[1] - top
        graph.add(clone)
    return [mapping[uid] for uid in other.roots()]


@functools.lru_cache(maxsize=1)
def _template_titles() -> dict[str, str]:
    """Block equation (spaces removed) -> library title, so imported blocks get familiar names."""
    from .reward_blocks import TEMPLATES
    titles = {}
    for template in TEMPLATES:
        try:
            graph = graph_from_expression(template.expression)
        except ValueError:
            continue
        for node in graph.nodes.values():
            if node.kind == "term":
                titles.setdefault(re.sub(r"\s+", "", node.text), template.title)
    titles.pop("1", None)
    return titles


def node_title(graph: Graph, uid: str) -> str:
    """Name shown on a block: the user's name or an automatic one."""
    node = graph.nodes[uid]
    if node.name:
        return node.name
    if node.kind == "mod":
        return MODIFIERS[node.op].title
    if node.kind == "op":
        return OPERATIONS[node.op].title
    text = node.text.strip()
    if not text:
        return "New block"
    variable = graph.variable(text)
    if variable is not None:
        return variable.note or variable.name
    known = _template_titles().get(re.sub(r"\s+", "", text))
    if known:
        return known
    try:
        blocks = blocks_from_expression(text)
        if len(blocks) == 1:
            return auto_name(blocks[0])
    except ValueError:
        pass
    return "Block"


# --------------------------------------------------------------------------
# Range flags (variables)
# --------------------------------------------------------------------------

FLAG_SIGNALS = (
    # label, expression, degrees
    ("pole angle φ (deg, 0 = upright)", "phi", True),
    ("|pole angle| (deg)", "abs(phi)", True),
    ("pole sway from hanging (deg)", "sway", True),
    ("cart position x (m)", "x", False),
    ("|cart position| (m)", "abs(x)", False),
    ("distance to reference (m)", "abs(x - x_ref)", False),
    ("cart speed (m/s)", "x_dot", False),
    ("pole rate (deg/s)", "phi_dot", True),
    ("command voltage (V)", "u", False),
    ("time in episode (s)", "t", False),
)


def _threshold(value: float, degrees: bool) -> str:
    return f"{format_number(value)}/180*pi" if degrees else format_number(value)


def range_flag(signal: str, low: float | None, high: float | None, degrees=False) -> str:
    """1 while ``low <= signal <= high`` (either side may be open), else 0."""
    parts = []
    if low is not None:
        parts.append(f"({signal} >= {_threshold(low, degrees)})")
    if high is not None:
        parts.append(f"({signal} <= {_threshold(high, degrees)})")
    if not parts:
        raise ValueError("Give a lower bound, an upper bound or both")
    if low is not None and high is not None and low > high:
        raise ValueError("The lower bound is above the upper bound")
    return parts[0][1:-1] if len(parts) == 1 else " * ".join(parts)


_BOUND = r"(-?\d+(?:\.\d+)?(?:e-?\d+)?)(/180\*pi)?"


def parse_range_flag(text: str):
    """(signal, low, high, degrees) for a flag written by :func:`range_flag`, else None."""
    pattern = r"\(?(.+?) (>=|<=) " + _BOUND + r"\)?"
    parts = [part.strip() for part in (text or "").split(" * ")]
    if not 1 <= len(parts) <= 2:
        return None
    signal, low, high, degrees = None, None, None, None
    for part in parts:
        match = re.fullmatch(pattern, part)
        if not match:
            return None
        name, operator, number, scale = match.groups()
        if signal not in (None, name) or (degrees is not None and degrees != bool(scale)):
            return None
        signal, degrees = name, bool(scale)
        if operator == ">=":
            low = float(number)
        else:
            high = float(number)
    return signal, low, high, bool(degrees)


# --------------------------------------------------------------------------
# Auto-correction
# --------------------------------------------------------------------------

_SYMBOLS = (("−", "-"), ("–", "-"), ("×", "*"), ("·", "*"), ("÷", "/"), ("π", "pi"), ("φ", "phi"),
            ("θ", "phi"), ("≤", "<="), ("≥", ">="), ("≠", "!="), ("²", "**2"), ("³", "**3"), ("√", "sqrt"),
            ("^", "**"), ("’", ""), ("“", ""), ("”", ""))
ALIASES = {"fi": "phi", "ph": "phi", "theta": "phi", "angle": "phi", "position": "x", "pos": "x", "voltage": "u", "volt": "u",
           "Pi": "pi", "PI": "pi", "xdot": "x_dot", "phidot": "phi_dot", "udot": "u_dot", "theta_dot": "phi_dot",
           "omega": "phi_dot", "velocity": "x_dot", "speed": "x_dot", "time": "t", "done": "terminated",
           "reached": "target_reached", "ref": "x_ref", "reference": "x_ref", "limit": "position_limit"}
FUNCTION_ALIASES = {"ln": "log", "min": "minimum", "max": "maximum", "fabs": "abs", "if": "where",
                    "clamp": "clip", "pow": None, "mean": "rolling_mean", "std": "rolling_std", "d": "deriv",
                    "derivative": "deriv", "prev": "past", "cosine": "cos", "sine": "sin", "square_root": "sqrt"}


def known_words(variables: Iterable[Variable] = ()) -> list[str]:
    return sorted(set(VARIABLES) | FUNCTIONS | {item.name for item in variables})


def unknown_names(text: str, variables: Iterable[Variable] = ()) -> list[str]:
    known = set(known_words(variables)) | {"largest_abs", "largest", "smallest"}
    names = re.findall(r"(?<![\w.\"'])([A-Za-z_]\w*)", text or "")
    return [name for name in dict.fromkeys(names) if name not in known]


def suggestion(name: str, variables: Iterable[Variable] = ()) -> str | None:
    if name in ALIASES:
        return ALIASES[name]
    if FUNCTION_ALIASES.get(name):
        return FUNCTION_ALIASES[name]
    matches = difflib.get_close_matches(name, known_words(variables), n=1, cutoff=0.72)
    return matches[0] if matches else None


def check_text(text: str, variables: Iterable[Variable] = ()) -> str:
    """'' when ``text`` (with variables) is a valid reward expression, else a short message."""
    if not (text or "").strip():
        return ""
    unknown = unknown_names(text, variables)
    if unknown:
        hint = suggestion(unknown[0], variables)
        return f"Unknown word {unknown[0]!r}" + (f" — did you mean {hint}?" if hint else "")
    try:
        _parse(expand_variables(text, variables))
    except ValueError as error:
        return str(error)
    return ""


def autocorrect(text: str, variables: Iterable[Variable] = ()) -> tuple[str, list[str]]:
    """(corrected text, notes). Only a correction that makes the text valid is applied."""
    variables = list(variables)
    original = text or ""
    if not original.strip() or not check_text(original, variables):
        return original, []
    notes, fixed = [], original
    for symbol, replacement in _SYMBOLS:
        if symbol in fixed:
            fixed = fixed.replace(symbol, replacement)
            notes.append(f"{symbol} → {replacement or 'removed'}")
    while True:
        changed = re.sub(r"\|([^|]+)\|", r"abs(\1)", fixed, count=1)
        if changed == fixed:
            break
        notes.append("|…| → abs(…)")
        fixed = changed
    implicit = re.sub(r"(?<![\w.])(\d+(?:\.\d+)?)(?![eE][+-]?\d)(?=[A-Za-z_(])", r"\1 * ", fixed)
    implicit = re.sub(r"\)\s*\(", ") * (", implicit)
    implicit = re.sub(r"\b(sin|cos|tanh|abs|sqrt|exp|log)\s+([A-Za-z_]\w*|\d+(?:\.\d+)?)", r"\1(\2)", implicit)
    if implicit != fixed:
        notes.append("added the missing ×")
        fixed = implicit

    def rename(match):
        name = match.group(1)
        is_call = fixed[match.end():].lstrip().startswith("(")
        if name in known or name in ("largest_abs", "largest", "smallest"):
            return name
        hint = FUNCTION_ALIASES.get(name) if is_call else ALIASES.get(name)
        if hint is None:
            pool = sorted(FUNCTIONS) if is_call else [word for word in known if word not in FUNCTIONS]
            matches = difflib.get_close_matches(name, pool, n=1, cutoff=0.72)
            hint = matches[0] if matches else None
        if hint:
            notes.append(f"{name} → {hint}")
            return hint
        return name

    known = set(known_words(variables))
    fixed = re.sub(r"(?<![\w.\"'])([A-Za-z_]\w*)", rename, fixed)
    missing = fixed.count("(") - fixed.count(")")
    if missing > 0:
        fixed += ")" * missing
        notes.append(f"closed {missing} bracket(s)")
    fixed = re.sub(r"\s+", " ", fixed).strip()
    if check_text(fixed, variables):
        return original, []
    return fixed, notes


# --------------------------------------------------------------------------
# Values: sweep and recorded episodes
# --------------------------------------------------------------------------

@dataclass
class Stats:
    mean: float
    low: float
    high: float
    total: float = float("nan")

    @classmethod
    def of(cls, values: np.ndarray) -> "Stats":
        values = np.asarray(values, dtype=np.float64)
        return cls(float(np.mean(values)) + 0.0, float(np.min(values)) + 0.0, float(np.max(values)) + 0.0,
                   float(np.sum(values)) + 0.0)


def sweep_stats(texts: dict[str, str], simulator=None, inputs=()) -> dict[str, Stats]:
    """Typical values of each expression over representative states (no episode needed)."""
    simulator = simulator or simulator_context()
    keys = list(texts)
    result = {}
    for key, values in zip(keys, sweep_values([texts[key] for key in keys], simulator, inputs)):
        if values is not None:
            result[key] = Stats.of(values)
    return result


class EpisodeEvaluator:
    """Per-expression values over recorded episodes, cached by expression text."""

    def __init__(self, episodes=()):
        self.episodes = list(episodes)
        self._cache: dict[str, np.ndarray | str] = {}
        self._simulators = {}

    def set_episodes(self, episodes):
        self.episodes = list(episodes)
        self._cache.clear()
        self._simulators.clear()

    def _simulator(self, episode):
        from .replay import _episode_simulator
        key = id(episode)
        if key not in self._simulators:
            self._simulators[key] = _episode_simulator(episode)
        return self._simulators[key]

    def values(self, text: str) -> np.ndarray | str:
        """Concatenated per-step values over every episode (reset rows dropped), or an error message."""
        if text in self._cache:
            return self._cache[text]
        from .replay import _evaluate_recorded
        try:
            function = _function(text)
            parts = [_evaluate_recorded(episode, function, self._simulator(episode))[1:] for episode in self.episodes]
            result = np.concatenate(parts) if parts else np.zeros(0)
            if not np.all(np.isfinite(result)):
                result = "not finite on this episode (division by 0, log of a negative number …)"
        except Exception as error:  # noqa: BLE001 - shown on the block
            result = str(error)
        self._cache[text] = result
        return result

    def series(self, text: str, index: int = 0) -> np.ndarray | str:
        """Values on one episode, reset row included (it is 0)."""
        from .replay import _evaluate_recorded
        episode = self.episodes[index]
        try:
            return _evaluate_recorded(episode, _function(text), self._simulator(episode))
        except Exception as error:  # noqa: BLE001
            return str(error)

    def stats(self, texts: dict[str, str]) -> dict[str, Stats | str]:
        result = {}
        for key, text in texts.items():
            values = self.values(text)
            result[key] = values if isinstance(values, str) else Stats.of(values) if values.size else "empty episode"
        return result


# --------------------------------------------------------------------------
# Remembered layouts
# --------------------------------------------------------------------------

def store_directory() -> Path:
    configured = os.environ.get("CARTPOLE_REWARD_GRAPHS")
    return Path(configured) if configured else Path.home() / ".cartpole_rl" / "reward_graphs"


def _key(expression: str, objectives=()) -> str:
    text = expression.strip()
    pairs = _objective_pairs(objectives)
    if pairs:   # A scalar reward keeps the key it always had.
        text += "\n" + json.dumps(pairs, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


def objective_dicts(graph: Graph) -> list[dict]:
    """``graph.objectives()`` as ``reward.objectives`` entries."""
    return [{"name": name, "expression": text} for name, text in graph.objectives()]


def remember(graph: Graph, directory: Path | None = None) -> Path | None:
    """Save the canvas for its compiled expression and objectives; failures are silent (a convenience)."""
    try:
        expression = graph.compile()
        objectives = graph.objectives()
        directory = Path(directory or store_directory())
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{_key(expression, objectives)}.json"
        temporary = path.with_suffix(".tmp")
        record = {"expression": expression, "saved": time.time(), "graph": graph.to_data()}
        if objectives:
            record["objectives"] = objective_dicts(graph)
        temporary.write_text(json.dumps(record, indent=1), encoding="utf-8")
        os.replace(temporary, path)
        return path
    except (OSError, ValueError):
        return None


def recall(expression: str, directory: Path | None = None, objectives=()) -> Graph | None:
    """The remembered canvas whose compiled expression and objectives both match, else None."""
    path = Path(directory or store_directory()) / f"{_key(expression, objectives)}.json"
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        graph = Graph.from_data(record["graph"])
        if (graph.compile().strip() == expression.strip()
                and graph.objectives() == _objective_pairs(objectives)):
            return graph
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def load_graph(expression: str, directory: Path | None = None, objectives=()) -> Graph:
    """The remembered canvas of ``expression`` (and ``objectives``), or a fresh layout of it."""
    remembered = recall(expression, directory, objectives)
    if remembered is not None:
        return remembered
    if _objective_pairs(objectives):
        return graph_from_objectives(objectives, expression)
    return graph_from_expression(expression)


def save_graph_file(graph: Graph, path) -> Path:
    path = Path(path)
    record = {"expression": graph.compile(), "graph": graph.to_data()}
    if graph.regions:
        record["objectives"] = objective_dicts(graph)
    path.write_text(json.dumps(record, indent=1), encoding="utf-8")
    return path


def open_graph_file(path) -> Graph:
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    return Graph.from_data(record["graph"])


__all__ = ["Graph", "Node", "Variable", "Region", "Stats", "REGION_KINDS", "check_region_name",
           "graph_from_objectives", "objective_dicts", "MODIFIERS", "OPERATIONS", "ORDERED", "VARIADIC", "SIZES",
           "graph_from_expression", "template_graph", "merge", "node_title", "expand_variables", "autocorrect",
           "check_text", "check_variable_name", "range_flag", "parse_range_flag", "sweep_stats",
           "EpisodeEvaluator", "remember", "recall", "load_graph", "save_graph_file", "open_graph_file",
           "vocabulary", "FLAG_SIGNALS"]
