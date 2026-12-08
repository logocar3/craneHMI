"""Split a reward expression into additive terms for diagnostics.

The split is exact: the signed terms always add up to the original expression,
because only addition, subtraction and negation are flattened and
multiplication/division are distributed over them. The rules below only decide
*how far* to expand, so that the parts read as the reward's design components:

* The top-level sum is always split.
* A bracket inside a product, quotient or negation is expanded when any of its
  addends depends on the measured state (``x``, ``phi``, the command, terminal
  flags, comparisons of them, histories, ...). So ``w * (1 + cos(phi))``
  becomes ``w * 1`` and ``w * cos(phi)``. A bracket built only from constants,
  the clock, ``dt`` and limits, such as ``(dt / 0.02)`` or
  ``(0.25 + 0.75 * clip((t - 10) / 8, 0, 1))``, is a weight and stays whole.
* A difference of the same expression at different times, for example
  ``abs(phi_prev) - abs(phi)``, is a progress term and stays whole; split
  halves would be two large, cancelling bars.
* Function arguments (``where``, ``clip``, ...) and powers are never expanded.

Labels drop weight factors (constants of time, ``dt`` and limits) and mark
them with ``×w``; the full term is kept in ``expression``. Comparisons and
``where`` are never dropped, even when they use only time or ``dt``: they turn
the term on or off.

Training never uses this module; rewards are still evaluated as one expression.
"""

from __future__ import annotations

import ast
import copy
from dataclasses import dataclass

from .reward_history import HISTORY_ALIASES, HISTORY_FUNCTIONS, WINDOW_FUNCTIONS
from .rewards import RewardConfig, _parse

# Quantities that are fixed for a sample's state: constants, the clock and the
# physical/timing limits. A factor built only from these is a weight.
STATE_FREE_NAMES = frozenset(("dt", "position_limit", "voltage_limit", "pi", "t", "step"))
MAX_TERMS = 32
LABEL_CHARACTERS = 44


@dataclass(frozen=True)
class RewardTerm:
    """One signed additive part: ``sign * evaluate(expression)``."""
    sign: float
    expression: str     # unsigned term, a valid reward expression
    label: str          # compact display text, including the sign

    @property
    def signed_text(self) -> str:
        return ("− " if self.sign < 0 else "") + self.expression


def _state_dependent(node) -> bool:
    functions = {id(child.func) for child in ast.walk(node) if isinstance(child, ast.Call)}
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and id(child) not in functions and child.id not in STATE_FREE_NAMES:
            return True
        if isinstance(child, ast.Call) and child.func.id in (HISTORY_FUNCTIONS | WINDOW_FUNCTIONS):
            return True
    return False


def _addends(node, sign=1.0):
    """Immediate addends of a bracket, flattening only +, - and unary signs."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        right_sign = sign if isinstance(node.op, ast.Add) else -sign
        return _addends(node.left, sign) + _addends(node.right, right_sign)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _addends(node.operand, -sign if isinstance(node.op, ast.USub) else sign)
    return [(sign, node)]


class _Present(ast.NodeTransformer):
    """Map lagged signals to their current names (``phi_prev``/``past(phi, k)`` -> ``phi``)."""

    def visit_Name(self, node):
        request = HISTORY_ALIASES.get(node.id)
        return ast.Name(id=request[1], ctx=ast.Load()) if request and request[0] == "past" else node

    def visit_Call(self, node):
        if node.func.id == "past":
            return ast.Name(id=node.args[0].id, ctx=ast.Load())
        return self.generic_visit(node)


def _present_form(node) -> str:
    return ast.dump(_Present().visit(copy.deepcopy(node)))


def _telescoping(addends) -> bool:
    forms = [(sign, _present_form(node)) for sign, node in addends]
    return any(first[1] == second[1] and first[0] != second[0]
               for index, first in enumerate(forms) for second in forms[index + 1:])


def _expandable(addends) -> bool:
    return (len(addends) > 1 and any(_state_dependent(node) for _, node in addends)
            and not _telescoping(addends))


def _expand(node, top=False):
    """Signed additive terms of ``node`` as (sign, AST) pairs."""
    addends = _addends(node)
    if len(addends) > 1 or addends[0][0] < 0:
        if len(addends) > 1 and not top and not _expandable(addends):
            return [(1.0, node)]
        return [(sign * inner_sign, term) for sign, addend in addends
                for inner_sign, term in _expand(addend, top)]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        left, right = _expand(node.left), _expand(node.right)
        if len(left) * len(right) > MAX_TERMS:
            return [(1.0, node)]
        return [(ls * rs, ast.BinOp(left=lnode, op=ast.Mult(), right=rnode))
                for ls, lnode in left for rs, rnode in right]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return [(sign, ast.BinOp(left=term, op=ast.Div(), right=node.right))
                for sign, term in _expand(node.left)]
    return [(1.0, node)]


def _factors(node):
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return _factors(node.left) + _factors(node.right)
    return [node]


def _numeric(node) -> bool:
    """Built only from numbers (and pi), e.g. ``1 / 2``."""
    functions = {id(child.func) for child in ast.walk(node) if isinstance(child, ast.Call)}
    return all(child.id == "pi" for child in ast.walk(node)
               if isinstance(child, ast.Name) and id(child) not in functions)


def _gate(node) -> bool:
    """Contains a comparison or where(): it switches the term on/off, so never hide it."""
    return any(isinstance(child, ast.Compare) or isinstance(child, ast.Call) and child.func.id == "where"
               for child in ast.walk(node))


def _label(sign, node):
    """Shortest readable text: state factors, gates and plain numbers; weights noted as ×w."""
    factors = _factors(node)
    shown = [factor for factor in factors if _state_dependent(factor) or _numeric(factor) or _gate(factor)]
    suffix = " ×w" if shown and len(shown) < len(factors) else ""
    if shown:
        product = shown[0]
        for factor in shown[1:]:
            product = ast.BinOp(left=product, op=ast.Mult(), right=factor)
    text = ast.unparse(product if shown else node)
    limit = LABEL_CHARACTERS - len(suffix) - 2
    text = text if len(text) <= limit else text[:limit - 1] + "…"
    return ("− " if sign < 0 else "+ ") + text + suffix


def split_reward_terms(reward) -> list[RewardTerm]:
    """Signed additive terms whose sum equals ``reward`` exactly."""
    expression = reward.expression if isinstance(reward, RewardConfig) else str(reward)
    tree, _ = _parse(expression)
    terms = []
    for sign, node in _expand(tree, top=True):
        ast.fix_missing_locations(node)
        terms.append(RewardTerm(sign=sign, expression=ast.unparse(node), label=_label(sign, node)))
    return terms
