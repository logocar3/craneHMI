"""Block model behind the visual reward builder (no Qt).

A reward is a list of *blocks* that are added together. Each block is

    sign × weight × factor × factor × ...

and a factor is one of

* ``expr``  - any reward expression, e.g. ``abs(x - x_ref)``;
* ``gate``  - a condition that switches the block on or off, e.g. ``abs(phi) < 5/180*pi``;
* ``group`` - a bracket that holds its own list of blocks, e.g. the ``(...)`` in
  ``(dt / 0.02) * (...)``.

Muted blocks compile to ``0 * (...)``, the convention already used in the
configuration files to switch a term off without deleting it, so muting
survives a round trip through the text expression.

``blocks_from_expression`` reads any valid reward expression into blocks and
``compile_blocks`` writes blocks back; the result has the same value as the
original (up to floating-point reassociation), which the tests check
numerically on every configuration file. Training never uses this module: it
only edits the expression text that ``rewards.RewardConfig`` validates.
"""
from __future__ import annotations

import ast
import copy
from dataclasses import dataclass, field
import functools
import itertools
import math
import re
from types import SimpleNamespace
from typing import Iterator

import numpy as np

from .rewards import (INPUT_VARIABLES, REFERENCE_COLUMNS, RewardConfig, RewardFunction, _number, _parse)
from .reward_terms import _telescoping

_ids = itertools.count(1)
FACTOR_KINDS = ("expr", "gate", "group")


@dataclass
class Factor:
    kind: str = "expr"                       # expr | gate | group
    text: str = ""                           # expr/gate: expression text
    blocks: list["Block"] = field(default_factory=list)   # group: the bracket's blocks
    uid: int = field(default_factory=lambda: next(_ids))


@dataclass
class Block:
    sign: int = 1                            # +1 bonus, -1 penalty
    weight: float = 1.0                      # nonnegative magnitude
    factors: list[Factor] = field(default_factory=list)
    enabled: bool = True                     # False: compiled as 0 * (...)
    name: str = ""                           # user label; "" = automatic name
    uid: int = field(default_factory=lambda: next(_ids))

    @property
    def is_penalty(self) -> bool:
        return self.sign < 0


# --------------------------------------------------------------------------
# Expression -> blocks
# --------------------------------------------------------------------------

def _addends(node, sign=1):
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        return _addends(node.left, sign) + _addends(node.right, sign if isinstance(node.op, ast.Add) else -sign)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)) and _number(node) is None:
        return _addends(node.operand, -sign if isinstance(node.op, ast.USub) else sign)
    return [(sign, node)]


def _product(node):
    """(sign, factor nodes) of a product chain; ``w*a/b`` is read as ``w * (a/b)``."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        left_sign, left = _product(node.left)
        right_sign, right = _product(node.right)
        return left_sign * right_sign, left + right
    if (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)
            and isinstance(node.left, ast.BinOp) and isinstance(node.left.op, ast.Mult)):
        sign, factors = _product(node.left)
        return sign, factors[:-1] + [ast.BinOp(left=factors[-1], op=ast.Div(), right=node.right)]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)) and _number(node) is None:
        sign, factors = _product(node.operand)
        return (-sign if isinstance(node.op, ast.USub) else sign), factors
    return 1, [node]


def _is_gate(node) -> bool:
    if isinstance(node, ast.Compare):
        return True
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "where"
            and len(node.args) == 3 and _number(node.args[1]) == 1 and _number(node.args[2]) == 0)


def _is_group(node) -> bool:
    """A bracketed sum worth showing as blocks: (a + b + c), (delta_x + delta_v), but not (1 + cos(phi))."""
    addends = _addends(node)
    if len(addends) < 2 or _telescoping(addends):
        return False
    numeric = sum(_number(term) is not None for _, term in addends)
    return len(addends) >= 3 or numeric == 0


def _text(node) -> str:
    return ast.unparse(ast.fix_missing_locations(node))


def _block_from(sign, node) -> Block:
    inner_sign, nodes = _product(node)
    block = Block(sign=sign * inner_sign)
    for factor in nodes:
        value = _number(factor)
        if value is not None:
            if value == 0 and block.enabled:
                block.enabled = False
            else:
                block.weight *= value
        elif _is_gate(factor):
            block.factors.append(Factor("gate", _text(factor)))
        elif _is_group(factor):
            block.factors.append(Factor("group", blocks=[_block_from(s, n) for s, n in _addends(factor)]))
        else:
            block.factors.append(Factor("expr", _text(factor)))
    if block.weight < 0:
        block.sign, block.weight = -block.sign, -block.weight
    return block


def blocks_from_expression(expression: str) -> list[Block]:
    """Blocks equal in value to ``expression`` (raises ValueError for an invalid expression)."""
    tree, _ = _parse(expression)
    return [_block_from(sign, node) for sign, node in _addends(tree)]


# --------------------------------------------------------------------------
# Blocks -> expression
# --------------------------------------------------------------------------

def format_number(value: float) -> str:
    """Short exact text: 500, 0.0003, 1e-05, 2.5."""
    value = float(value)
    if value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    return repr(value)


def _needs_parentheses(text: str) -> bool:
    try:
        node = ast.parse(text.strip(), mode="eval").body
    except SyntaxError:
        return True
    # Sums, signs and comparisons need brackets; a quotient gets them for readability: (dt / 0.02).
    return isinstance(node, (ast.BinOp, ast.UnaryOp, ast.Compare)) and not (
        isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Pow)))


def factor_text(factor: Factor) -> str:
    if factor.kind == "group":
        return "(" + compile_blocks(factor.blocks) + ")"
    text = factor.text.strip() or "1"
    return f"({text})" if _needs_parentheses(text) else text


def block_body(block: Block, explicit_weight=False) -> str:
    """Unsigned product text: ``0.5 * (1 + cos(phi))``; a muted block gets a leading ``0 *``.

    ``explicit_weight`` keeps a weight of 1 so a negated body starts with a number:
    ``-1 * (abs(phi) < 0.1)``; NumPy and Torch cannot negate a comparison directly.
    """
    parts = [factor_text(factor) for factor in block.factors]
    if block.weight != 1 or not parts or explicit_weight:
        parts.insert(0, format_number(block.weight))
    if not block.enabled:
        parts.insert(0, "0")
    return " * ".join(parts)


def compile_blocks(blocks: list[Block]) -> str:
    if not blocks:
        return "0"
    text = ""
    for index, block in enumerate(blocks):
        body = block_body(block)
        if index == 0:
            text = "-" + block_body(block, explicit_weight=True) if block.sign < 0 else body
        else:
            text += (" - " if block.sign < 0 else " + ") + body
    return text


def signed_block_text(block: Block) -> str:
    """The block's own value as an expression (``0`` when muted)."""
    if not block.enabled:
        return "0"
    return ("-1 * " if block.sign < 0 else "") + "(" + block_body(block) + ")"


# --------------------------------------------------------------------------
# Navigation and edits
# --------------------------------------------------------------------------

def walk_blocks(blocks: list[Block], depth=0) -> Iterator[tuple[Block, list[Block], int]]:
    """(block, the list that holds it, nesting depth) for every block, outermost first."""
    for block in blocks:
        yield block, blocks, depth
        for factor in block.factors:
            if factor.kind == "group":
                yield from walk_blocks(factor.blocks, depth + 1)


def find_block(blocks, uid):
    for block, owner, _ in walk_blocks(blocks):
        if block.uid == uid:
            return block, owner
    return None, None


def find_factor(blocks, uid):
    for block, _, _ in walk_blocks(blocks):
        for factor in block.factors:
            if factor.uid == uid:
                return factor, block
    return None, None


def contains(block: Block, uid: int) -> bool:
    return any(item.uid == uid for item, _, _ in walk_blocks([block]))


def multiply_blocks(blocks, target_uid, source_uid) -> Block:
    """Replace target and source by one block, target × source (source is removed)."""
    target, _ = find_block(blocks, target_uid)
    source, source_owner = find_block(blocks, source_uid)
    if target is None or source is None or target is source:
        raise ValueError("Choose two different blocks to multiply")
    if contains(source, target_uid):
        raise ValueError("A block cannot be multiplied with a block inside its own bracket")
    named = bool(target.name or source.name)
    name = f"{block_name(target)} × {block_name(source)}"
    source_owner.remove(source)
    target.sign *= source.sign
    target.weight *= source.weight
    target.enabled = target.enabled and source.enabled
    target.factors.extend(source.factors)
    target.name = name if named else ""
    return target


def separate_factor(blocks, factor_uid) -> Block:
    """Take a factor out of its block into a new block right after it (multiplied -> added)."""
    factor, block = find_factor(blocks, factor_uid)
    if factor is None:
        raise ValueError("Factor not found")
    _, owner = find_block(blocks, block.uid)
    block.factors.remove(factor)
    if factor.kind == "group":
        # Taking a bracket out keeps its blocks, added at this level.
        new_blocks = copy.deepcopy(factor.blocks)
        index = owner.index(block) + 1
        owner[index:index] = new_blocks
        return new_blocks[0] if new_blocks else block
    new = Block(sign=1, weight=1.0, factors=[factor])
    owner.insert(owner.index(block) + 1, new)
    return new


def wrap_in_group(blocks, uids, outer_factor_text="") -> Block:
    """Put the chosen sibling blocks inside a bracket: ``w * (a + b)``; returns the new block."""
    chosen = [block for block in blocks if block.uid in set(uids)]
    if not chosen:
        raise ValueError("Choose blocks at the same level to put in a bracket")
    index = blocks.index(chosen[0])
    for block in chosen:
        blocks.remove(block)
    factors = [Factor("expr", outer_factor_text)] if outer_factor_text.strip() else []
    group = Block(factors=factors + [Factor("group", blocks=chosen)])
    blocks.insert(index, group)
    return group


def unwrap_group(blocks, uid) -> list[Block]:
    """Dissolve a block whose only non-weight factor is a bracket: distributes sign and weight."""
    block, owner = find_block(blocks, uid)
    groups = [factor for factor in (block.factors if block else []) if factor.kind == "group"]
    if block is None or len(groups) != 1:
        raise ValueError("Only a block with one bracket can be unwrapped")
    others = [factor for factor in block.factors if factor.kind != "group"]
    children = groups[0].blocks
    for child in children:
        child.sign *= block.sign
        child.weight *= block.weight
        child.enabled = child.enabled and block.enabled
        child.factors = copy.deepcopy(others) + child.factors
    index = owner.index(block)
    owner[index:index + 1] = children
    return children


def clone_block(block: Block) -> Block:
    """Deep copy with fresh ids."""
    def fresh(item: Block) -> Block:
        copied = Block(item.sign, item.weight, [], item.enabled, item.name)
        for factor in item.factors:
            copied.factors.append(Factor(factor.kind, factor.text, [fresh(child) for child in factor.blocks]))
        return copied
    return fresh(block)


def to_data(blocks) -> list[dict]:
    """Plain, JSON-ready snapshot (used for undo and for saving builder layouts)."""
    return [{"sign": block.sign, "weight": block.weight, "enabled": block.enabled, "name": block.name,
             "factors": [{"kind": factor.kind, "text": factor.text, "blocks": to_data(factor.blocks)}
                         for factor in block.factors]} for block in blocks]


def from_data(data) -> list[Block]:
    return [Block(int(item["sign"]), float(item["weight"]),
                  [Factor(factor["kind"], factor.get("text", ""), from_data(factor.get("blocks", [])))
                   for factor in item.get("factors", [])], bool(item.get("enabled", True)), item.get("name", ""))
            for item in data]


# --------------------------------------------------------------------------
# Plain-language names and display text
# --------------------------------------------------------------------------

_NAME_RULES = (
    (r"\bterminated\b", "Rail contact"),
    (r"\btruncated\b", "Time limit"),
    (r"\btarget_reached\b", "Target reached"),
    (r"\btargets_reached\b", "Targets reached so far"),
    (r"\bdelta_(x|v|sway|phi_dot)\b", "Tolerance band entered / left"),
    (r"\bfirst_(x|v|sway|phi_dot)\b", "First time in tolerance"),
    (r"\bin_(x|v|sway|phi_dot)\b", "Inside tolerance"),
    (r"\b(trimmed_std|rolling_std)\b", "Command smoothness (robust)"),
    (r"\b(u_dot|action_dot|u_ddot|action_ddot)\b|deriv2?\((u|action)", "Command rate"),
    (r"\bx_ref\b", "Tracking error"),
    (r"maximum\(abs\(x\)", "Soft rail wall"),
    (r"cos\(phi\)", "Upright"),
    (r"\bsway\b", "Pole sway"),
    (r"\b(phi_dot|phi_ddot)\b|deriv2?\(phi", "Pole rate"),
    (r"\b(x_dot|x_ddot)\b|deriv2?\(x", "Cart speed"),
    (r"\b(u|action)\b", "Control effort"),
    (r"\bphi\b", "Pole angle"),
    (r"\bx\b", "Cart position"),
    (r"\b(t|step)\b", "Time-dependent"),
    (r"\binput\d\b", "Reward input"),
)


def _all_text(block: Block) -> str:
    return " ".join(factor.text if factor.kind != "group" else compile_blocks(factor.blocks)
                    for factor in block.factors)


def auto_name(block: Block) -> str:
    """A readable default name derived from what the block measures."""
    gates = [factor for factor in block.factors if factor.kind == "gate"]
    groups = [factor for factor in block.factors if factor.kind == "group"]
    if groups:
        inner = sum(len(group.blocks) for group in groups)
        name = f"Bracket of {inner} block{'s' if inner != 1 else ''}"
        scale = [factor.text for factor in block.factors if factor.kind == "expr"]
        if scale:
            name += ", scaled by " + pretty(" * ".join(scale))
    else:
        text = " ".join(factor.text for factor in block.factors if factor.kind == "expr")
        if not text and gates:
            return ("Bonus" if block.sign > 0 else "Penalty") + " while " + pretty(gates[0].text)
        name = next((label for pattern, label in _NAME_RULES if re.search(pattern, text)), "")
        if not name:
            name = "Constant bonus per step" if block.sign > 0 else "Constant cost per step"
    if gates:
        name += " (gated)"
    return name


def block_name(block: Block) -> str:
    return block.name.strip() or auto_name(block)


_DEGREES = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*/\s*180\s*\*\s*pi\b|(?<![\w.])(\d+(?:\.\d+)?)\s*\*\s*pi\s*/\s*180\b")
_INPUT_DEGREES = re.compile(r"\b(input\d)\s*\*\s*pi\s*/\s*180\b")


def _unwrap_where(text: str) -> str:
    """``where(c, 1, 0)`` -> ``c`` for display."""
    try:
        node = ast.parse(text.strip(), mode="eval").body
    except SyntaxError:
        return text
    if _is_gate(node) and isinstance(node, ast.Call):
        return ast.unparse(node.args[0])
    return text


def pretty(text: str) -> str:
    """Display form: |x|, π, degrees and ≤/≥ (editing always uses the plain expression)."""
    result = _DEGREES.sub(lambda m: f"{m.group(1) or m.group(2)}°", _unwrap_where(text))
    result = _INPUT_DEGREES.sub(lambda m: f"{m.group(1)}°", result)
    for _ in range(4):  # innermost abs(...) first; nested ones resolve over iterations
        result = re.sub(r"\babs\(([^()]*)\)", r"|\1|", result)
    result = re.sub(r"\bpi\b", "π", result)
    result = re.sub(r"\bphi\b", "φ", result)
    return (result.replace("<=", "≤").replace(">=", "≥").replace("!=", "≠").replace("**2", "²")
            .replace("**", "^").replace(" * ", "·").replace("*", "·"))


def describe_gate(text: str) -> str:
    return "only when " + pretty(text)


# --------------------------------------------------------------------------
# Gate builder
# --------------------------------------------------------------------------

GATE_SIGNALS = (
    # label, expression, unit, degrees (value is entered in degrees and converted)
    ("|pole angle from upright| (deg)", "abs(phi)", "°", True),
    ("|pole sway from hanging| (deg)", "abs(sway)", "°", True),
    ("|cart position| (m)", "abs(x)", "m", False),
    ("|distance to reference| (m)", "abs(x - x_ref)", "m", False),
    ("|cart speed| (m/s)", "abs(x_dot)", "m/s", False),
    ("|pole rate| (deg/s)", "abs(phi_dot)", "°/s", True),
    ("|command voltage| (V)", "abs(u)", "V", False),
    ("time in episode (s)", "t", "s", False),
)
GATE_OPERATORS = ("<", "<=", ">", ">=")


def gate_expression(signal: str, operator: str, value: float | str, degrees: bool = False) -> str:
    """``abs(phi) < 5/180*pi``; a reward-input threshold such as ``input1`` stays symbolic."""
    if operator not in GATE_OPERATORS:
        raise ValueError(f"Comparison must be one of {', '.join(GATE_OPERATORS)}")
    if isinstance(value, str) and value.strip() in INPUT_VARIABLES:
        threshold = f"{value.strip()}*pi/180" if degrees else value.strip()
    else:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("Gate threshold must be finite")
        threshold = f"{format_number(number)}/180*pi" if degrees else format_number(number)
    return f"{signal} {operator} {threshold}"


def parse_gate(text: str):
    """(signal, operator, value, degrees) when ``text`` is a simple builder gate, else None."""
    match = re.fullmatch(r"\s*(.+?)\s*(<=|>=|<|>)\s*(.+?)\s*", text or "")
    if not match:
        return None
    signal, operator, threshold = match.groups()
    known = {expression: degrees for _, expression, _, degrees in GATE_SIGNALS}
    if signal not in known:
        return None
    for pattern, degrees in ((r"(input\d)\s*\*\s*pi\s*/\s*180", True), (r"(\d+(?:\.\d+)?)\s*/\s*180\s*\*\s*pi", True),
                             (r"(input\d)", False), (r"(-?\d+(?:\.\d+)?(?:e-?\d+)?)", False)):
        found = re.fullmatch(pattern, threshold)
        if found and degrees == known[signal]:
            value = found.group(1)
            return signal, operator, value if value.startswith("input") else float(value), degrees
    return None


# --------------------------------------------------------------------------
# Template library
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Template:
    category: str
    title: str
    expression: str            # a signed reward expression for one block
    help: str


TEMPLATES = (
    Template("Balance", "Upright bonus", "0.5 * (1 + cos(phi))",
             "1 when upright, 0 when hanging; a smooth swing-up incentive."),
    Template("Balance", "Near-upright bonus", "1 * (abs(phi) < 5/180*pi)",
             "Fixed bonus each step the pole is within 5° of upright."),
    Template("Balance", "Pole angle penalty", "-1 * abs(phi)", "Grows linearly with the angle from upright."),
    Template("Balance", "Pole rate penalty", "-0.001 * abs(phi_dot)", "Penalizes fast pole rotation (rad/s)."),
    Template("Balance", "Pole sway penalty", "-5 * abs(sway)",
             "Tracking: angle from hanging straight down (rad); keeps a hanging load still."),
    Template("Position & tracking", "Cart centering", "-1 * (x / position_limit)**2",
             "Quadratic cost of leaving the rail centre, 1 at the rail end."),
    Template("Position & tracking", "Soft rail wall", "-10 * maximum(abs(x) - 0.4, 0)",
             "Zero in the middle, grows once |x| exceeds 0.4 m."),
    Template("Position & tracking", "Tracking error", "-0.2 * abs(x - x_ref)",
             "Distance between the cart and the current reference (m)."),
    Template("Position & tracking", "Cart speed penalty", "-0.1 * abs(x_dot)", "Penalizes cart speed (m/s)."),
    Template("Effort & smoothness", "Voltage effort", "-0.001 * u**2", "Quadratic cost of the command voltage (V²)."),
    Template("Effort & smoothness", "Action effort", "-0.01 * action**2", "Same, on the normalized command [-1, 1]."),
    Template("Effort & smoothness", "Command rate", "-0.0001 * abs(u_dot)", "Penalizes fast voltage changes (V/s)."),
    Template("Effort & smoothness", "Robust smoothness", "-0.00001 * trimmed_std(u_dot, 10, 2)**2",
             "Variation of the voltage slope over 10 samples, ignoring the 2 largest spikes."),
    Template("Events", "Rail contact penalty", "-10 * terminated", "Once, on the step the cart hits the rail end."),
    Template("Events", "Target reached bonus", "500 * target_reached", "Tracking: once, when a reference is reached."),
    Template("Events", "Tolerance tiers", "100 * (delta_x + delta_v + delta_sway + delta_phi_dot)",
             "Pays each tolerance tier on entering it and takes it back on leaving."),
    Template("Events", "Living cost", "-0.01", "Small constant cost per step: finish sooner."),
    Template("Events", "Survival bonus", "1", "Constant bonus per step: stay alive longer."),
)


def template_block(template: Template) -> Block:
    blocks = blocks_from_expression(template.expression)
    if len(blocks) != 1:
        raise ValueError(f"Template {template.title!r} must be one block")
    blocks[0].name = template.title
    return blocks[0]


# --------------------------------------------------------------------------
# Contributions (what-if panel)
# --------------------------------------------------------------------------

def leaf_terms(blocks, outer=()) -> list[tuple[Block, str, int]]:
    """(block, expression, depth) for the innermost blocks; the expressions add up to the reward.

    A block with exactly one bracket is opened: each inner block's term carries
    the outer sign, weight and other factors. Blocks with several brackets are
    products of sums and stay one term.
    """
    result = []
    for block in blocks:
        groups = [factor for factor in block.factors if factor.kind == "group"]
        if len(groups) == 1 and block.enabled and groups[0].blocks:
            others = Block(block.sign, block.weight, [f for f in block.factors if f.kind != "group"])
            result += leaf_terms(groups[0].blocks, (*outer, signed_block_text(others)))
        else:
            own = signed_block_text(block)
            text = " * ".join([*(f"({item})" for item in outer), own]) if outer else own
            result.append((block, text, len(outer)))
    return result


@dataclass
class State:
    """One what-if sample. Angles in radians; rates per second."""
    x: float = 0.0
    phi: float = 0.0
    u: float = 0.0
    x_dot: float = 0.0
    phi_dot: float = 0.0
    u_dot: float = 0.0
    x_ref: float = 0.0
    step: int = 100
    terminated: bool = False
    target_reached: bool = False
    inputs: tuple = ()


def simulator_context(dt=0.002, position_limit=0.5, voltage_limit=10.0):
    return SimpleNamespace(control_dt=float(dt), position_limit=float(position_limit),
                           input_voltage_limit=float(voltage_limit))


def _history(states_x, states_phi, states_action, rates, simulator, lag):
    """Linear history with constant rates: deriv() returns the rate, windows see a steady slope."""
    times = np.arange(1, lag + 1) * simulator.control_dt
    x_rate, phi_rate, u_rate = (np.asarray(rate, dtype=np.float64)[..., None] for rate in rates)
    history = np.empty(np.broadcast(states_x, states_phi, states_action).shape + (lag, 4))
    history[..., 0] = np.asarray(states_x)[..., None] - x_rate * times
    angles = np.asarray(states_phi)[..., None] - phi_rate * times
    history[..., 1] = np.arctan2(np.sin(angles), np.cos(angles))
    history[..., 3] = np.asarray(states_action)[..., None] * simulator.input_voltage_limit - u_rate * times
    history[..., 2] = history[..., 3] / simulator.input_voltage_limit
    return history


def _reference(shape, x_ref=0.0, target_reached=0.0):
    columns = np.zeros(shape + (len(REFERENCE_COLUMNS),))
    columns[..., 0] = x_ref
    columns[..., 1] = target_reached
    return columns


@functools.lru_cache(maxsize=512)
def _function(expression: str) -> RewardFunction:
    return RewardFunction(RewardConfig(expression=expression))


def evaluate_terms(expressions, state: State, simulator) -> list[float | None]:
    """Value of each expression at ``state``; None where it cannot be evaluated (message lost)."""
    values = []
    inputs = np.asarray(tuple(state.inputs) or (0.0,), dtype=np.float64)
    action = state.u / simulator.input_voltage_limit
    for expression in expressions:
        try:
            function = _function(expression)
            lag = function.required_history_steps
            history = (None if not lag else
                       _history(state.x, state.phi, action, (state.x_dot, state.phi_dot, state.u_dot), simulator, lag))
            value = function.evaluate_numpy(
                x=state.x, phi=state.phi, action=action, step=state.step, simulator=simulator,
                terminated=float(state.terminated), reward_history=history,
                reward_reference=_reference((), state.x_ref, float(state.target_reached)),
                reward_inputs=inputs)
            values.append(float(value) + 0.0)  # no "-0"
        except (ValueError, TypeError, ZeroDivisionError, OverflowError):
            values.append(None)
    return values


def term_ranges(expressions, simulator, inputs=()) -> list[tuple[float, float] | None]:
    """(min, max) of each expression over representative states, events on and off."""
    return [None if values is None else (float(np.min(values)) + 0.0, float(np.max(values)) + 0.0)
            for values in sweep_values(expressions, simulator, inputs)]


def sweep_values(expressions, simulator, inputs=()) -> list[np.ndarray | None]:
    """Each expression over a grid of representative states, events on and off (None if it fails)."""
    x, phi, action, terminated, reached = np.meshgrid(
        np.linspace(-simulator.position_limit, simulator.position_limit, 9),
        np.linspace(-math.pi, math.pi, 25), np.linspace(-1, 1, 5), np.array([0.0, 1.0]), np.array([0.0, 1.0]),
        indexing="ij")
    x, phi, action, terminated, reached = (value.reshape(-1) for value in (x, phi, action, terminated, reached))
    # Rates follow the command axis: up to ±1 m/s, ±2π rad/s and ±100 V/s, so derivative terms have a range.
    rates = (action * 1.0, action * 2 * math.pi, action * 100.0)
    input_values = np.asarray(tuple(inputs) or (0.0,), dtype=np.float64)
    result = []
    for expression in expressions:
        try:
            function = _function(expression)
            lag = function.required_history_steps
            history = None if not lag else _history(x, phi, action, rates, simulator, lag)
            values = function.evaluate_numpy(
                x=x, phi=phi, action=action, step=100, simulator=simulator, terminated=terminated,
                reward_history=history, reward_reference=_reference(x.shape, 0.0, reached),
                reward_inputs=np.broadcast_to(input_values, x.shape + input_values.shape))
            values = np.broadcast_to(np.asarray(values, dtype=np.float64), x.shape)
            result.append(values if np.all(np.isfinite(values)) else None)
        except (ValueError, TypeError, ZeroDivisionError, OverflowError):
            result.append(None)
    return result


def balance_notes(ranges, names) -> dict[int, str]:
    """Warnings for blocks far larger or smaller than the others (index -> text).

    Each block is compared with the median size of the *other* blocks, so a
    couple of large event terms cannot hide each other.
    """
    spans = [None if item is None else max(abs(item[0]), abs(item[1])) for item in ranges]
    active = [(index, span) for index, span in enumerate(spans) if span]
    if len(active) < 2:
        return {}
    notes = {}
    for index, span in active:
        typical = float(np.median([other for position, other in active if position != index]))
        if span > 100 * typical:
            notes[index] = f"{span / typical:,.0f}× the other blocks: it dominates while it is active"
        elif span < typical / 100:
            notes[index] = "under 1 % of the other blocks: it may barely affect learning"
    return notes


def used_names(expression: str) -> frozenset:
    """Variables an expression reads (empty when it is invalid)."""
    try:
        return _parse(expression)[1]
    except ValueError:
        return frozenset()


def check_factor(text: str) -> str:
    """'' if ``text`` is a valid expression factor, else the error message."""
    try:
        _parse(text)
        return ""
    except ValueError as error:
        return str(error)


__all__ = ["Block", "Factor", "Template", "TEMPLATES", "State", "blocks_from_expression", "compile_blocks",
           "auto_name", "block_name", "pretty", "gate_expression", "parse_gate", "leaf_terms",
           "evaluate_terms", "term_ranges", "sweep_values", "multiply_blocks", "separate_factor", "wrap_in_group",
           "unwrap_group", "clone_block", "template_block", "simulator_context"]
