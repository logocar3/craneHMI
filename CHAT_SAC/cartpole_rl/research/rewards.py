"""Versioned, measured-state rewards shared by training and recorded replay.

Expressions are parsed into a small arithmetic AST and interpreted directly.
There is no Python ``eval``, attribute access, indexing, import or user code.
The NumPy and Torch paths use the same tree and variable definitions. Reward
inputs describe the resulting sample and the command for its preceding step.
Bounded history and rolling-statistic calls use only measured, causal samples.
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import re
from typing import Any, Mapping

import numpy as np

from .reward_history import (
    DEFAULT_REWARD_HISTORY_STEPS, HISTORY_ALIASES, HISTORY_FUNCTIONS,
    HISTORY_SIGNALS, WINDOW_FUNCTIONS, TRIM_MODES, HistoryValues,
    constant_numpy_history,
)


DEFAULT_REWARD_EXPRESSION = (
    "(dt / 0.02) * (0.5 * (1 + cos(phi)) * "
    "(1 - 0.5 * clip((x / position_limit)**2, 0, 1)) "
    "- 0.01 * action**2) - 10 * terminated"
)
REWARD_ENGINE_VERSION = 3
# Tracking task: x_ref is the reference the cart was tracking during the step (0 for swing-up),
# target_reached is 1 on the step that completed a reference, sway is the pole angle from hanging
# (wrapped to [-pi, pi], 0 = hanging straight down). in_x, in_v, in_sway and in_phi_dot are 1 when
# the step met the matching success tolerance (reference_position/velocity/angle/angular_velocity),
# exactly as the success check sees it: measured position and angle, true cart speed and pole rate.
# targets_reached counts the references reached so far in the episode, including this step
# (10*targets_reached pays +10 per sample after the first reference, +20 after the second, ...).
# first_x, first_v, first_sway and first_phi_dot are one-time versions of the cumulative chain
# in_x, in_x*in_v, in_x*in_v*in_sway, in_x*in_v*in_sway*in_phi_dot: each is 1 only on the first
# step the chain level holds for the current reference (a new reference re-arms them), e.g.
# 10*(first_x + first_v + first_sway + first_phi_dot) pays each tier once per reference.
# delta_x, delta_v, delta_sway and delta_phi_dot are the step changes of the same chain levels:
# +1 on the step a level starts to hold, -1 on the step it stops holding, 0 otherwise (a new
# reference starts from "not held"), e.g. 25*(delta_x + delta_v + delta_sway + delta_phi_dot) pays
# a tier on entering its tolerance band and takes it back on leaving, so an episode's sum of a
# delta is the level held at its last step (re-entering pays again, leaving costs again).
# reward_reference stores these per transition, in this column order. Older tracking recordings
# have only the first 2 (x_ref, target_reached), 6, 7 or 11 columns.
REFERENCE_COLUMNS = ("x_ref", "target_reached", "in_x", "in_v", "in_sway", "in_phi_dot", "targets_reached",
                     "first_x", "first_v", "first_sway", "first_phi_dot",
                     "delta_x", "delta_v", "delta_sway", "delta_phi_dot")
REFERENCE_WIDTHS = (2, 6, 7, 11, len(REFERENCE_COLUMNS))
GOAL_VARIABLES = frozenset(REFERENCE_COLUMNS[2:])
REFERENCE_VARIABLES = frozenset(REFERENCE_COLUMNS)
# Reward inputs (environment.reward_inputs): per-episode values the policy observes; 0 when not configured.
INPUT_VARIABLES = tuple(f"input{index}" for index in range(1, 9))
VARIABLES = frozenset(("x", "phi", "action", "u", "dt", "position_limit",
                       "voltage_limit", "terminated", "truncated", "step", "t", "pi", "sway")) | frozenset(INPUT_VARIABLES)     | REFERENCE_VARIABLES | HISTORY_ALIASES.keys()
WINDOW_VARIABLES = frozenset(HISTORY_SIGNALS) | HISTORY_ALIASES.keys() | {
    "dt", "position_limit", "voltage_limit", "pi"}
FUNCTION_ARITY = {
    "sin": 1, "cos": 1, "tanh": 1, "abs": 1, "sqrt": 1, "exp": 1, "log": 1,
    "minimum": 2, "maximum": 2, "clip": 3, "where": 3,
}


def _number(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _number(node.operand)
        if value is not None:
            return -value if isinstance(node.op, ast.USub) else value
    return None


def _history_call(node):
    return node.func.id, node.args[0].id, 1 if len(node.args) == 1 else node.args[1].value


def _lookback(node):
    if isinstance(node, ast.Name):
        request = HISTORY_ALIASES.get(node.id)
        return 0 if request is None else (2 if request[0] == "deriv2" else 1)
    if isinstance(node, ast.Call):
        if node.func.id in HISTORY_FUNCTIONS:
            function, _, lag = _history_call(node)
            return lag * (2 if function == "deriv2" else 1)
        if node.func.id in WINDOW_FUNCTIONS:
            return node.args[1].value - 1 + _lookback(node.args[0])
    return max((_lookback(child) for child in ast.iter_child_nodes(node)), default=0)


def _semantics_version(tree):
    version = 1
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and node.func.id in WINDOW_FUNCTIONS:
            return 3
        if ((isinstance(node, ast.Call) and node.func.id in HISTORY_FUNCTIONS)
                or isinstance(node, ast.Name) and node.id in HISTORY_ALIASES):
            version = 2
    return version


def _integer_argument(node, label, minimum):
    if (not isinstance(node, ast.Constant) or type(node.value) is not int
            or not minimum <= node.value <= 1e12):
        raise ValueError(f"{label} must be a constant integer >= {minimum}")
    return node.value


def _parse(expression, scale=1):
    """``scale``: the scalar of a vector reward may be as large as its objectives together."""
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("Reward expression must be nonempty text")
    if len(expression) > 4096 * scale:
        raise ValueError(f"Reward expression is too long (maximum {4096 * scale} characters)")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError(f"Invalid reward expression: {exc}") from exc
    if sum(1 for _ in ast.walk(tree)) > 256 * scale:
        raise ValueError(f"Reward expression is too complex (maximum {256 * scale} syntax nodes)")
    names = set()

    def check(node, depth=0, in_window=False):
        if depth > 32 + 8 * (scale - 1):
            raise ValueError("Reward expression is nested too deeply")
        if isinstance(node, ast.Expression):
            check(node.body, depth + 1, in_window)
        elif isinstance(node, ast.Constant):
            if (type(node.value) not in (int, float) or abs(node.value) > 1e12
                    or not math.isfinite(node.value)):
                raise ValueError("Reward constants must be finite numbers with magnitude <= 1e12")
        elif isinstance(node, ast.Name):
            if node.id not in VARIABLES:
                raise ValueError(f"Unknown reward variable: {node.id}")
            if in_window and node.id not in WINDOW_VARIABLES:
                raise ValueError(f"Window expressions cannot use {node.id}; use measured signals, derivatives, "
                                 "dt, physical limits and constants")
            names.add(node.id)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            check(node.operand, depth + 1, in_window)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
            if isinstance(node.op, ast.Pow):
                exponent = _number(node.right)
                if exponent is None or not -8 <= exponent <= 8:
                    raise ValueError("Reward powers require a constant exponent between -8 and 8")
            check(node.left, depth + 1, in_window)
            check(node.right, depth + 1, in_window)
        elif isinstance(node, ast.Compare):
            if len(node.ops) != 1 or not isinstance(node.ops[0], (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)):
                raise ValueError("Use single reward comparisons, for example where(abs(phi) < 0.1, 1, 0)")
            check(node.left, depth + 1, in_window)
            check(node.comparators[0], depth + 1, in_window)
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError("Reward calls must use an allowed arithmetic function")
            function = node.func.id
            if function in HISTORY_FUNCTIONS:
                arities = (2,) if function == "past" else (1, 2)
                if node.keywords or len(node.args) not in arities:
                    raise ValueError(f"Use {function}(signal, samples)" +
                                     ("" if function == "past" else " or " + function + "(signal)"))
                if not isinstance(node.args[0], ast.Name) or node.args[0].id not in HISTORY_SIGNALS:
                    raise ValueError(f"{function} signal must be x, phi, action or u")
                if len(node.args) == 2:
                    _integer_argument(node.args[1], function + " samples", 0 if function == "past" else 1)
                names.add(node.args[0].id)
                return
            if function in WINDOW_FUNCTIONS:
                if in_window:
                    raise ValueError("Nested rolling/trimmed windows are not supported; combine their results outside windows")
                trimmed = function.startswith("trimmed_")
                if node.keywords or len(node.args) not in ((3, 4) if trimmed else (2,)):
                    raise ValueError(f"Use {function}(expression, samples" +
                                     (", drop[, mode])" if trimmed else ")"))
                window = _integer_argument(node.args[1], function + " samples", 1)
                if trimmed:
                    drop = _integer_argument(node.args[2], function + " drop", 0)
                    if drop >= window:
                        raise ValueError("Trimming must leave at least one sample (drop < samples)")
                    if len(node.args) == 4:
                        mode = node.args[3]
                        if not isinstance(mode, ast.Constant) or type(mode.value) is not str or mode.value not in TRIM_MODES:
                            raise ValueError('Trim mode must be "largest_abs", "largest" or "smallest"')
                check(node.args[0], depth + 1, True)
                return
            if function not in FUNCTION_ARITY:
                raise ValueError("Reward calls must use an allowed arithmetic function")
            if node.keywords or len(node.args) != FUNCTION_ARITY[node.func.id]:
                raise ValueError(f"{node.func.id} requires {FUNCTION_ARITY[node.func.id]} positional argument(s)")
            for child in node.args:
                check(child, depth + 1, in_window)
        else:
            raise ValueError(f"Unsupported reward syntax: {type(node).__name__}")

    check(tree)
    return tree.body, frozenset(names)


MAX_REWARD_OBJECTIVES = 8
_OBJECTIVE_NAME = re.compile(r"[A-Za-z_]\w{0,31}")


@dataclass(frozen=True)
class RewardObjective:
    """One element of a vector reward: a name and its own reward expression."""

    name: str
    expression: str

    def validate(self):
        if not isinstance(self.name, str) or not _OBJECTIVE_NAME.fullmatch(self.name):
            raise ValueError(f"Reward objective name {self.name!r} must be an identifier of at most 32 characters")
        if not isinstance(self.expression, str):
            raise ValueError(f"Reward objective {self.name} needs an expression")
        try:
            _parse(self.expression)
        except ValueError as error:
            raise ValueError(f"Reward objective {self.name}: {error}") from error
        return self

    @classmethod
    def coerce(cls, value):
        if isinstance(value, RewardObjective):
            return value
        if not isinstance(value, Mapping) or set(value) - {"name", "expression"} or "expression" not in value:
            raise ValueError("Each reward objective must be a mapping with name and expression")
        return cls(name=value.get("name", ""), expression=value["expression"])


def objectives_sum(objectives) -> str:
    """The scalar reward that weights every objective equally (their plain sum)."""
    parts = [RewardObjective.coerce(item).expression.strip() or "0" for item in objectives]
    return " + ".join(f"({part})" for part in parts) if len(parts) > 1 else (parts[0] if parts else "0")


@dataclass(frozen=True)
class RewardConfig:
    """``expression`` is the scalar reward every algorithm logs and evaluates.

    ``objectives`` optionally splits the reward into a vector (one expression
    per element) for multi-objective learners such as D3PO. It is omitted from
    the canonical form when empty, so scalar configurations keep their identity.
    """

    expression: str = DEFAULT_REWARD_EXPRESSION
    revision: int = 0
    objectives: tuple[RewardObjective, ...] = ()

    def __post_init__(self):
        if self.objectives is None:          # YAML ``objectives: null`` means none
            object.__setattr__(self, "objectives", ())
        if isinstance(self.objectives, (list, tuple)):
            try:
                value = tuple(RewardObjective.coerce(item) for item in self.objectives)
            except ValueError:
                return    # validate() reports it
            object.__setattr__(self, "objectives", value)

    def validate(self):
        if isinstance(self.revision, bool) or not isinstance(self.revision, int) or self.revision < 0:
            raise ValueError("Reward revision must be a nonnegative integer")
        if not isinstance(self.objectives, tuple):
            raise ValueError("reward.objectives must be a list of {name, expression}")
        if len(self.objectives) > MAX_REWARD_OBJECTIVES:
            raise ValueError(f"reward.objectives allows at most {MAX_REWARD_OBJECTIVES} objectives")
        names = []
        for item in self.objectives:
            RewardObjective.coerce(item).validate()
            names.append(item.name)
        if len(set(names)) != len(names):
            raise ValueError("reward.objectives names must be unique")
        _parse(self.expression, self.parse_scale)
        return self

    @property
    def parse_scale(self) -> int:
        """Complexity allowance of the scalar expression: one objective's worth per objective."""
        return max(1, len(self.objectives)) if isinstance(self.objectives, tuple) else 1

    @property
    def objective_names(self) -> tuple[str, ...]:
        return tuple(item.name for item in self.objectives)

    def objective_configs(self) -> tuple["RewardConfig", ...]:
        """One scalar reward per objective (same revision)."""
        return tuple(RewardConfig(expression=item.expression, revision=self.revision) for item in self.objectives)

    def to_dict(self):
        result = asdict(self)
        if not self.objectives:
            result.pop("objectives")   # Scalar rewards keep their historical form.
        else:
            result["objectives"] = [{"name": item.name, "expression": item.expression} for item in self.objectives]
        return result

    @property
    def digest(self):
        # The digest identifies reward semantics; a new revision can deliberately
        # return to an earlier expression without changing its semantic identity.
        tree, _ = _parse(self.expression, self.parse_scale)
        version = _semantics_version(tree)
        value = {"engine_version": version, "expression": self.expression.strip()}
        if self.objectives:
            value["objectives"] = [[item.name, item.expression.strip()] for item in self.objectives]
            value["engine_version"] = max([version] + [_semantics_version(_parse(item.expression)[0])
                                                        for item in self.objectives])
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, Mapping) or set(value) - {"expression", "revision", "objectives"}:
            raise ValueError("Reward settings must contain only expression, revision and objectives")
        value = dict(value)
        if value.get("objectives") and "expression" not in value:
            # A vector-only reward: the scalar reward is the equal-weight sum.
            value["expression"] = objectives_sum(value["objectives"])
        if "objectives" in value and value["objectives"] is None:
            value["objectives"] = ()
        return cls(**value).validate()


def _config(value):
    if value is None:
        return RewardConfig()
    if isinstance(value, RewardConfig):
        return value.validate()
    if isinstance(value, RewardFunction):
        return value.config
    return RewardConfig.from_dict(value)


class RewardFunction:
    """Preparsed reward expression; reuse this object in the learner hot path."""

    def __init__(self, config=None):
        self.config = _config(config)
        self.tree, self.names = _parse(self.config.expression, self.config.parse_scale)
        self.engine_version = _semantics_version(self.tree)
        # Vector elements (empty for a scalar reward). The recorded history must
        # serve every objective too, so the lookback covers all of them.
        self.objective_functions = tuple(RewardFunction(item) for item in self.config.objective_configs())
        self.required_history_steps = max([_lookback(self.tree)] + [
            item.required_history_steps for item in self.objective_functions])

    def _interpret(self, node, values, call, history=None, offset=None):
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.Name):
            return values[node.id] if history is None else history.value(node.id, offset)
        if isinstance(node, ast.UnaryOp):
            value = self._interpret(node.operand, values, call, history, offset)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp):
            left, right = (self._interpret(node.left, values, call, history, offset),
                           self._interpret(node.right, values, call, history, offset))
            if isinstance(node.op, ast.Add): return left + right
            if isinstance(node.op, ast.Sub): return left - right
            if isinstance(node.op, ast.Mult): return left * right
            if isinstance(node.op, ast.Div): return left / right
            return left ** right
        if isinstance(node, ast.Compare):
            left, right = (self._interpret(node.left, values, call, history, offset),
                           self._interpret(node.comparators[0], values, call, history, offset))
            operator = node.ops[0]
            if isinstance(operator, ast.Lt): return left < right
            if isinstance(operator, ast.LtE): return left <= right
            if isinstance(operator, ast.Gt): return left > right
            if isinstance(operator, ast.GtE): return left >= right
            if isinstance(operator, ast.Eq): return left == right
            return left != right
        if node.func.id in HISTORY_FUNCTIONS:
            return history.temporal(*_history_call(node), offset=offset)
        if node.func.id in WINDOW_FUNCTIONS:
            window = node.args[1].value
            samples = self._interpret(node.args[0], values, call, history, history.offsets(window))
            drop = node.args[2].value if len(node.args) >= 3 else 0
            mode = node.args[3].value if len(node.args) == 4 else "largest_abs"
            return history.reduce_window(node.func.id, samples, window, drop, mode)
        return call(node.func.id, [self._interpret(child, values, call, history, offset) for child in node.args])

    @staticmethod
    def _values(x, phi, action, terminated, truncated, step, simulator, context=None, reference=None, sway=None):
        dt, position_limit, voltage_limit = ((simulator.control_dt, simulator.position_limit,
                                              simulator.input_voltage_limit) if context is None else context)
        columns = dict(zip(REFERENCE_COLUMNS, () if reference is None else reference))
        if "target_reached" in columns:
            # Tracking with reference_end_on_reach: an episode ended by reaching the reference is not a
            # failure, so `terminated` (used for rail penalties) stays 0 on that step.
            terminated = terminated * (1 - columns["target_reached"])
        return {"x": x, "phi": phi, "action": action, "u": action * voltage_limit,
                **{name: columns.get(name, 0.0 * x) for name in REFERENCE_COLUMNS},
                **{name: 0.0 * x for name in INPUT_VARIABLES},
                "sway": 0.0 * x if sway is None else sway,
                "terminated": terminated, "truncated": truncated, "step": step,
                "t": step * dt, "dt": dt,
                "position_limit": position_limit, "voltage_limit": voltage_limit,
                "pi": math.pi}

    def _check_inputs(self, inputs):
        width = inputs.shape[-1] if inputs.ndim else None
        if width is None or width > len(INPUT_VARIABLES):
            raise ValueError("reward_inputs needs a final dimension of 1 to 8 (input1 ...)")
        missing = self.names & frozenset(INPUT_VARIABLES[width:])
        if missing:
            raise ValueError(f"The reward uses {', '.join(sorted(missing))}, but only {width} reward input(s) "
                             "are configured (environment.reward_inputs)")

    def evaluate_numpy(self, *, x, phi, action, simulator, terminated=False, truncated=False, step=0,
                       reward_context=None, reward_history=None, reward_history_valid=None,
                       reward_reference=None, reward_inputs=None):
        extra = ()
        if reward_context is not None:
            context = np.asarray(reward_context, dtype=np.float64)
            if context.ndim < 1 or context.shape[-1] != 3:
                raise ValueError("reward_context needs a final dimension of 3: dt, position_limit, voltage_limit")
            if not np.all(np.isfinite(context)) or np.any(context <= 0):
                raise ValueError("reward_context values must be positive and finite")
            extra = tuple(context[..., index] for index in range(3))
        reference = ()
        if reward_reference is not None:
            reference = np.asarray(reward_reference, dtype=np.float64)
            self._check_reference_width(reference)
            reference = tuple(reference[..., index] for index in range(reference.shape[-1]))
        inputs = ()
        if reward_inputs is not None:
            inputs = np.asarray(reward_inputs, dtype=np.float64)
            self._check_inputs(inputs)
            inputs = tuple(inputs[..., index] for index in range(inputs.shape[-1]))
        arrays = np.broadcast_arrays(*[np.asarray(value) for value in
                                       (x, phi, action, terminated, truncated, step, *extra, *reference, *inputs)])
        count = 6 + len(extra)
        sway = None
        if "sway" in self.names:
            sway = np.arctan2(-np.sin(arrays[1]), -np.cos(arrays[1]))
        values = self._values(*arrays[:6], simulator, None if not extra else arrays[6:count],
                              None if not reference else arrays[count:count + len(reference)], sway)
        values.update(zip(INPUT_VARIABLES, arrays[count + len(reference):]))
        def call(name, args):
            return getattr(np, {"abs": "abs"}.get(name, name))(*args)
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                history = (None if self.engine_version == 1 else HistoryValues(
                    values, self.required_history_steps, reward_history, reward_history_valid))
                result = self._interpret(self.tree, values, call, history)
                shape = arrays[0].shape if history is None else history.shape
                result = np.broadcast_to(np.asarray(result, dtype=np.float64), shape).copy()
                if not np.all(np.isfinite(result)) or np.any(np.abs(result) > np.finfo(np.float32).max):
                    raise ValueError("Reward expression produced a nonfinite or out-of-range value")
        except (FloatingPointError, OverflowError, ZeroDivisionError, TypeError) as exc:
            raise ValueError(f"Reward expression is undefined for these samples: {exc}") from exc
        return result

    def _check_reference_width(self, reference):
        width = reference.shape[-1] if reference.ndim else None
        if width not in REFERENCE_WIDTHS:
            raise ValueError(f"reward_reference needs a final dimension of {len(REFERENCE_COLUMNS)}: "
                             + ", ".join(REFERENCE_COLUMNS))
        missing = self.names & frozenset(REFERENCE_COLUMNS[width:])
        if missing:
            raise ValueError(f"This data was recorded before the tracking reward variable(s) "
                             f"{', '.join(sorted(missing))} existed; it only has "
                             + ", ".join(REFERENCE_COLUMNS[:width]))

    def evaluate_torch(self, *, x, phi, action, simulator, terminated=False, truncated=False, step=0,
                       reward_context=None, reward_history=None, reward_history_valid=None,
                       reward_reference=None, reward_inputs=None):
        import torch
        reference = next((value for value in (x, phi, action) if torch.is_tensor(value)), None)
        if reference is None:
            raise TypeError("Torch reward evaluation requires tensor inputs")
        dtype = reference.dtype if reference.is_floating_point() else torch.float32
        def tensor(value):
            if torch.is_tensor(value):
                return value
            if isinstance(value, (bool, int, float)):
                # A device fill, not a host-to-device copy: no synchronization,
                # and allowed inside a CUDA graph recording of the SAC update.
                return torch.full((), value, dtype=dtype, device=reference.device)
            return torch.as_tensor(value, dtype=dtype, device=reference.device)
        extra = ()
        if reward_context is not None:
            context = tensor(reward_context).to(dtype=dtype, device=reference.device)
            if context.ndim < 1 or context.shape[-1] != 3:
                raise ValueError("reward_context needs a final dimension of 3: dt, position_limit, voltage_limit")
            torch._assert_async((torch.isfinite(context) & (context > 0)).all(),
                                "reward_context values must be positive and finite")
            extra = tuple(context[..., index] for index in range(3))
        targets = ()
        if reward_reference is not None:
            targets = tensor(reward_reference).to(dtype=dtype, device=reference.device)
            self._check_reference_width(targets)
            targets = tuple(targets[..., index] for index in range(targets.shape[-1]))
        inputs = ()
        if reward_inputs is not None:
            inputs = tensor(reward_inputs).to(dtype=dtype, device=reference.device)
            self._check_inputs(inputs)
            inputs = tuple(inputs[..., index] for index in range(inputs.shape[-1]))
        arrays = torch.broadcast_tensors(*[tensor(value) for value in
                                           (x, phi, action, terminated, truncated, step, *extra, *targets, *inputs)])
        count = 6 + len(extra)
        # Use the measurement precision for numeric flags and the episode clock.
        # Integer tensors multiplied by a Python float would otherwise silently
        # use Torch's default float32 even when measurements are float64.
        phi_value = arrays[1].to(dtype)
        sway = torch.atan2(-torch.sin(phi_value), -torch.cos(phi_value)) if "sway" in self.names else None
        values = self._values(*(value.to(dtype) for value in arrays[:6]), simulator,
                              None if not extra else arrays[6:count],
                              None if not targets else tuple(value.to(dtype) for value in arrays[count:count + len(targets)]),
                              sway)
        values.update(zip(INPUT_VARIABLES, (value.to(dtype) for value in arrays[count + len(targets):])))
        def call(name, args):
            if name == "where":
                return torch.where(tensor(args[0]).to(torch.bool), tensor(args[1]), tensor(args[2]))
            if name == "clip":
                return torch.minimum(torch.maximum(tensor(args[0]), tensor(args[1])), tensor(args[2]))
            if name in ("minimum", "maximum"):
                return getattr(torch, name)(tensor(args[0]), tensor(args[1]))
            return getattr(torch, name)(tensor(args[0]))
        try:
            history = (None if self.engine_version == 1 else HistoryValues(
                values, self.required_history_steps, reward_history, reward_history_valid, torch_backend=True))
            result = self._interpret(self.tree, values, call, history)
            shape = arrays[0].shape if history is None else history.shape
            result = torch.broadcast_to(tensor(result).to(dtype), shape)
        except (OverflowError, ZeroDivisionError, TypeError) as exc:
            raise ValueError(f"Reward expression is undefined for these samples: {exc}") from exc
        # Asynchronous assertion avoids a tensor-to-host synchronization on each
        # CUDA sample. The GUI/command path validates candidate expressions on
        # CPU before installing them; this also checks each actual training batch.
        try:
            torch._assert_async(torch.isfinite(result).all(), "Reward expression produced nonfinite values")
        except RuntimeError as exc:
            raise ValueError("Reward expression produced nonfinite values for these samples") from exc
        return result


def validate_reward(reward, simulator, *, maximum_steps=6000,
                    history_steps=DEFAULT_REWARD_HISTORY_STEPS):
    """Validate syntax and representative physical/terminal inputs before use.

    This is a probe, not a proof for every possible input. Actual samples are
    checked too. Division by x, phi, action, t, etc. therefore needs an explicit
    nonzero denominator; ``where`` evaluates both branches, like NumPy/Torch.
    """
    function = reward if isinstance(reward, RewardFunction) else RewardFunction(reward)
    if history_steps is not None:
        if isinstance(history_steps, bool) or not isinstance(history_steps, int) or history_steps < 0:
            raise ValueError("Reward history_steps must be a nonnegative integer or None")
        if function.required_history_steps > history_steps:
            raise ValueError(f"Reward needs {function.required_history_steps} past control samples; "
                             f"environment.reward_history_steps is {history_steps}. Increase it before "
                             "starting a new run, or use a shorter window/lag")
    if isinstance(maximum_steps, bool) or not isinstance(maximum_steps, int) or maximum_steps < 1:
        raise ValueError("Reward validation maximum_steps must be a positive integer")
    x, phi, action, step = np.meshgrid(
        np.linspace(-simulator.position_limit, simulator.position_limit, 9),
        np.linspace(-math.pi, math.pi, 17), np.linspace(-1, 1, 5),
        np.unique(np.array([0, 1, maximum_steps // 2, maximum_steps])), indexing="ij")
    if not function.required_history_steps:
        for terminated, truncated in ((False, False), (True, False), (False, True)):
            function.evaluate_numpy(x=x, phi=phi, action=action, step=step,
                                    terminated=terminated, truncated=truncated, simulator=simulator)
    else:
        lag = function.required_history_steps
        if lag > 1_048_576:
            raise ValueError("Reward lookback is too large for numeric validation; use a shorter lag/window")
        flat = tuple(value.reshape(-1) for value in (x, phi, action, step))
        sample_budget = max(1, 131072 // lag)
        if flat[0].size > sample_budget:
            indices = np.linspace(0, flat[0].size - 1, sample_budget, dtype=np.int64)
            flat = tuple(value[indices] for value in flat)
        xx, pp, aa, ss = flat
        history = constant_numpy_history(x=xx, phi=pp, action=aa, simulator=simulator, history_steps=lag)
        for terminated, truncated in ((False, False), (True, False), (False, True)):
            function.evaluate_numpy(x=xx, phi=pp, action=aa, step=ss,
                                    terminated=terminated, truncated=truncated,
                                    simulator=simulator, reward_history=history)
        zero = constant_numpy_history(x=0., phi=0., action=0., simulator=simulator, history_steps=lag)
        function.evaluate_numpy(x=0., phi=0., action=0., step=0, simulator=simulator, reward_history=zero)
        count = min(8, sample_budget)
        rates = np.linspace(-2., 2., count)
        times = np.arange(1, lag + 1) * simulator.control_dt
        xx = np.zeros(count); pp = np.full(count, math.pi - 0.001); aa = np.zeros(count)
        history = np.empty((count, lag, 4))
        history[..., 0] = np.clip(-rates[:, None] * times,
                                 -simulator.position_limit, simulator.position_limit)
        angles = pp[:, None] - rates[:, None] * times
        history[..., 1] = np.arctan2(np.sin(angles), np.cos(angles))
        history[..., 2] = np.clip(-rates[:, None] * times, -1., 1.)
        history[..., 3] = history[..., 2] * simulator.input_voltage_limit
        function.evaluate_numpy(x=xx, phi=pp, action=aa, step=lag,
                                simulator=simulator, reward_history=history)
    for item in function.objective_functions:
        try:
            validate_reward(item, simulator, maximum_steps=maximum_steps, history_steps=history_steps)
        except ValueError as error:
            name = function.config.objectives[function.objective_functions.index(item)].name
            raise ValueError(f"Reward objective {name}: {error}") from error
    return function.config


def relabel_batch_rewards(batch, reward, simulator, history_length=16):
    """Return a shallow-cloned batch with every sampled reward freshly scored.

    New replay stores raw measured reward inputs. Legacy buffers can recover x
    and phi from their final measured history frame; they cannot recover time.
    Time-dependent reward expressions must therefore reject a legacy buffer
    without step_count instead of guessing the missing episode clock.
    """
    import torch
    function = reward if isinstance(reward, RewardFunction) else RewardFunction(reward)
    measured = batch.get(("next", "reward_observation"), None)
    if measured is None:
        history = batch.get(("next", "observation"))
        if history.shape[-1] < history_length * 4:
            raise ValueError("Legacy replay history cannot reconstruct reward measurements")
        frame = history[..., 4 * (history_length - 1):4 * history_length]
        x, phi = frame[..., 0] * simulator.position_limit, torch.atan2(frame[..., 1], frame[..., 2])
    else:
        x, phi = measured[..., 0], measured[..., 1]
    step = batch.get(("next", "step_count"), None)
    if step is None:
        if function.names & {"step", "t"}:
            raise ValueError("This time-dependent reward needs replay step_count; clear the legacy buffer first")
        step = torch.zeros_like(x)
    else:
        step = step.squeeze(-1)
    value = function.evaluate_torch(
        x=x, phi=phi, action=batch.get("action").squeeze(-1), simulator=simulator,
        terminated=batch.get(("next", "terminated")).squeeze(-1),
        truncated=batch.get(("next", "truncated")).squeeze(-1), step=step,
        reward_context=batch.get(("next", "reward_context"), None),
        reward_reference=batch.get(("next", "reward_reference"), None),
        reward_inputs=batch.get(("next", "reward_inputs"), None),
        reward_history=batch.get(("next", "reward_history"), None),
        reward_history_valid=(None if batch.get(("next", "reward_history_valid"), None) is None
                              else batch.get(("next", "reward_history_valid")).squeeze(-1)))
    result = batch.clone(False)
    result.set("next", batch.get("next").clone(False))
    previous = batch.get(("next", "reward"))
    result.set(("next", "reward"), value.unsqueeze(-1).to(previous.dtype))
    result.set(("next", "reward_revision"), torch.full_like(
        previous, function.config.revision, dtype=torch.int64))
    return result


def relabel_batch_vector_rewards(batch, reward, simulator, history_length=16):
    """Freshly scored vector reward of every transition: shape ``[..., objectives]``.

    Each objective is scored exactly like :func:`relabel_batch_rewards` scores
    the scalar reward, from the same stored measurements.
    """
    import torch
    function = reward if isinstance(reward, RewardFunction) else RewardFunction(reward)
    if not function.objective_functions:
        raise ValueError("This reward has no objectives (reward.objectives)")
    columns = [relabel_batch_rewards(batch, item, simulator, history_length).get(("next", "reward"))
               for item in function.objective_functions]
    return torch.cat(columns, dim=-1)


__all__ = ["RewardConfig", "RewardObjective", "RewardFunction", "MAX_REWARD_OBJECTIVES", "objectives_sum",
           "relabel_batch_vector_rewards", "DEFAULT_REWARD_EXPRESSION",
           "REWARD_ENGINE_VERSION", "DEFAULT_REWARD_HISTORY_STEPS", "constant_numpy_history",
           "validate_reward", "relabel_batch_rewards"]
